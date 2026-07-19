+++
date = '2026-07-19T15:00:02+10:00'
draft = true
title = 'Torch Compile: What Models are Suited To Compilation?'
+++



## What not to compile:


Notice the pattern in what *doesn't* get marked: batch, heads, head dim and text length are constant across calls, so they stay static (cheap guards, no recompiles), and any dim that's currently size 1 is a broadcast axis - Dynamo specialises on 0/1 sizes to implement broadcasting, so marking one dynamic either errors out or forces a generic non-broadcast kernel. Every `shape[...] > 1` check above is drawing exactly that line.

Both jobs this hook does - the dynamic marking and that `replace(...)` at the end - only work because it runs in the eager seam *before* the compiled call - which is why the block loop can't just be swallowed into one giant graph. More on that in a second.

**Know what not to compile at all.** The single biggest win in this whole exercise wasn't a `torch.compile` setting - it was realising that the VAE decoder (the bit that upsamples a compressed latent back to full-resolution pixels) is bound by something `torch.compile` can't touch: memory bandwidth, not compute. Quick napkin math: an H100 does roughly 1,000 TFLOP/s in bf16 but only moves about 3.3 TB/s from HBM. Divide one by the other and you get the ridge point:

```
1000e12 FLOP/s ÷ 3.3e12 B/s  ≈  300 FLOPs per byte
```

Above that line you're compute-bound and Inductor's fusion genuinely helps. Below it, the GPU is just idling on HBM traffic and no amount of kernel fusion moves the bytes any faster. A projection matmul in a transformer block does on the order of a thousand-plus FLOPs per byte - deep in compute-bound territory. A norm or activation or residual-add in the decoder does about one FLOP per byte - almost pure bandwidth. Fusing five of those into one kernel saves a few memory round trips, sure, but the actual problem (moving a huge volume of activations through HBM) is still there.

The decoder makes this worse for compilation specifically, not just unhelpful: it decodes in overlapping tiles of different shapes, so a naive compile hits a fresh shape guard failure - and a fresh multi-second recompile - on nearly every tile. And its memory-saving trick is in-place buffer aliasing (writing an op's output directly into its input's storage), which is exactly the kind of thing that forces a graph break or fights a captured CUDA graph's memory pool. None of that is solved by compiling harder. It's solved with tiling and hand-managed workspace buffers, because the bottleneck is bytes, not instructions.

**Pick your compile mode with your eyes open.** `mode="reduce-overhead"` records the whole sequence of kernel launches as a replayable CUDA graph - great for launch-bound workloads, where the CPU can't issue kernels fast enough to keep the GPU busy. But what gets recorded is the *literal pointer arguments* of each kernel call:

```
recorded: matmul(A=0x7f2a...0000, B=0x7f2a...0800, out=0x7f2a...1000)
```

Replay reissues exactly those calls - there's no "read from a different address this time." Which is a problem the moment something mutates a parameter's contents in place without going through a normal forward-pass argument. Swap a LoRA adapter by writing new values into an existing weight's storage (`weight.copy_(new_values)`), and the guard checks the pointer, not the value - same address, guard passes, no recompile, no warning. But the replay might run with whatever bytes were at that address when the graph was captured, not the ones you just wrote. Silent wrong output, which is a much worse failure than a slow recompile.

I ended up skipping CUDA-graph-capturing modes entirely so I could keep swapping LoRAs live, and just took the smaller win from plain Inductor fusion (`mode=None`) instead. Turns out Hugging Face's own LoRA hot-swap feature in Diffusers landed on exactly the same call, independently. Worth saying plainly: this isn't a workaround for a bug. CUDA graphs are working as designed - designed around parameters that don't change between calls, and hot-swapping a weight breaks that assumption on purpose.

