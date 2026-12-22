+++
date = '2026-07-12T16:00:02+10:00'
draft = false
title = 'Effective Torch.compile With Diffusion Transformers: An LTX Study'
description = "How LTX makes torch.compile work on a big diffusion transformer: regional compilation, dynamic shapes and fewer graph breaks."
+++

# Torch Compile

With torch 2.0, `torch.compile` looks on the surface like a simple one-liner: wrap your model, get a speedup. Easy.

I've been itching to get back into working with ML models, so why not take the wonderful open-source [LTX](https://ltx.io/model/ltx-2-3) for a spin? It turns out compiling big, multi-modal models for inference isn't quite as straightforward as a one-liner.

Let's take a look at a few design decisions from LTX on how to compile:
- Regional compilation by targeting repetitive structures
- Reducing over-specialisation with dynamic shapes
- Working around python code to minimise graph breaks

> Note: PyTorch and Hugging Face **do have** published guides on compiling diffusion models, covering most of these techniques.
> The most interesting part of all of this to me is the journey through the code and the model, understanding design choices to make compilation more effective.

## First, let's refresh our memory on compilation

When normal Python and torch code runs, it runs in **eager mode**, stepping through the code line by line.

That's easy to understand and write, but it has a big problem: every operation means a new CUDA kernel launch - data gets retrieved from High Bandwidth Memory (HBM) and then put back. An operation like `x + attn_out * gate * mask` means _three_ kernel launches and round trips. This creates a bottleneck: we're spending more time fetching data than actually doing work.

`torch.compile` (Dynamo + Inductor under the hood) addresses this specifically. The first time your model runs with a given shape:

1. **Capture (Dynamo):** PyTorch's frontend intercepts the Python interpreter and steps through your forward pass, pulling the tensor operations into a graph - an **FX graph**. Standard Python (like logging calls, if statements, or `.shape[0]` lookups) cannot survive this.
2. **Lowering and Fusion (Inductor/Triton):** This is where the actual speedup lives. Inductor fuses the pointwise operations from `x + attn_out * gate * mask` into a single generated Triton kernel. The values stay tucked away in the GPU's registers for the whole chain, cutting out the HBM round trips.

Every call after the first: check the graph still fits, then launch the cached fused kernels.

### Compiling the FX Graph and Graph Breaks

Compiling the FX graph means turning that straight-line trace into something you can actually operate on - data, not code. `torch.fx.Graph` represents a chunk of your model as a directed graph: each node is one operation, each edge is a data dependency.

Take `vx = vx + attn_out * vgate * mask` - trace it, and it becomes something like:

```python
n1 = mul(attn_out, vgate)
n2 = mul(n1, mask)
n3 = add(vx, n2)        # edges: attn_out, vgate → n1 → n2 → n3
```

![What Dynamo Capture does](dynamo_capture.png)

Input data needs to retain their shape and dtype to be usable in the same graph again later, so Dynamo puts these down as **guards**. When guards fail, the graph get **recompiled**.

Remember how I mentioned standard Python can't survive the graphing process? Here's why: Python is highly dynamic, so we can't be sure the same order of operations will always run, even when the same 'block of code' is being run.

Take our previous example and drop an `if` statement into it:

```python
def vx(vgate, use_branch_two):
    n1 = attn_out * vgate
    if use_branch_two:
        n2 = n1 * -1 * mask
    else:
        n2 = n1 * mask
    return vx + n2
```
Now, depending on the value of `use_branch_two`, the graph will be different.

Whatever Dynamo can't fold into the graph as a tensor op - `use_branch_two` here - gets written down also as a **guard**: its value is checked at runtime before the cached graph gets reused. This introduces an important concept: **Graph Breaks**.

Whenever Dynamo encounters code that can't be traced at all, a 'graph break' occurs: the code runs as regular Python until tracing can pick up again, and whatever gets traced afterwards forms a separate graph. Nothing actually breaks, but it can get expensive - in creation of extra graphs and resultant additional latency.

Which brings me to the things actually worth spending time on.

# Graph Breaks and Optimisations in LTX's Diffusion Transformer

## Regional compilation by targeting repetitive structures

In DiTs and other transformer-based models, it's common to stack many layers of the same transformer block. Compiling graphs effectively as smaller blocks means one single, compact graph serves all of them. This cuts cold start time and allows us to keep serving them across many different weight-value modifications (repeated blocks, quantisation changes, LoRAs, guidance tricks, etc.).

Take a look at LTX. Its DiT contains 48 audio-visual dual-stream blocks, each composed of separate audio and video attention layers plus audio and video cross-attention layers:

![LTX High Level Model Arch](LTX_model_arch.png)

```python
class BasicAVTransformerBlock:
  def __init__(self, ...):
        # video path
        self.attn1 = Attention(video_dim, None, heads, d_head)                      # self
        self.attn2 = Attention(video_dim, context_dim, heads, d_head)               # text CA
        # ...

        # audio path
        self.audio_attn1 = Attention(audio_dim, None, audio_heads, audio_d_head)
        self.audio_attn2 = Attention(audio_dim, audio_context_dim, audio_heads, audio_d_head)
        # ...

        # audio <-> video: both run at audio head geometry (32 x 64)
        self.audio_to_video_attn = Attention(video_dim, audio_dim, audio_heads, audio_d_head)   # Q video
        self.video_to_audio_attn = Attention(audio_dim, video_dim, audio_heads, audio_d_head)   # Q audio
        # ...

class LTXModel(torch.nn.Module):
  def __init__(self, ...):
        # ...(hidden for brevity)...

        # -- 48 dual-stream blocks --
        self.transformer_blocks = torch.nn.ModuleList(
            BasicAVTransformerBlock(dim, heads, d_head, context_dim,
                                    audio_dim, audio_heads, audio_d_head, audio_context_dim,
                                    norm_eps)
            for _ in range(num_layers)
        )

        # ...(hidden for brevity)...
```

Naively, we could just compile the whole `LTXModel`. Under old PyTorch behaviour - without `inline_inbuilt_nn_modules=True` - the same `BasicAVTransformerBlock` would get made into 48 copies within one massive graph. Luckily, `inline_inbuilt_nn_modules=True` is now the default.

### `inline_inbuilt_nn_modules=False`: the old behaviour

To see why this flag matters, look at what older Dynamo did: it treated each block's `nn.Linear` weights as constants belonging to *that specific object* - baked straight into the traced graph, guarded on object identity:

```python
# guard: "is this literally the same nn.Linear instance as when I traced?"
def compiled_block_0(x):
    q = torch.addmm(BLOCK0_BIAS, x, BLOCK0_WEIGHT.T)   # weights burned in
    ...
```

Block 1 is architecturally identical to block 0, but it's a *different object* with different weight tensors. Its graph doesn't match the cache, so it pays the full trace-and-codegen cost all over again. Forty-something blocks later, I'm paying forty-something times for one computation.

### `inline_inbuilt_nn_modules=True`

With `inline_inbuilt_nn_modules=True`, compilation no longer bakes the weights in or guards on identity:

```python
# guards: shapes/dtypes/strides of x and the weights - no identity check at all
def compiled_block(x, weight, bias, ...):
    q = torch.addmm(bias, x, weight.T)
    ...
```

Now every block produces a byte-identical graph.

The biggest implication of this for me is that LoRAs and other techniques which swap the weight through the graph get in for free. Because weights are now graph *inputs* instead of baked-in constants, you can swap them, and the new tensor just flows through the existing compiled graph as long as shape and dtype match.

Hugging Face's Diffusers library supports the very same thing, through [compile_repeated_blocks()](https://huggingface.co/docs/diffusers/en/optimization/fp16). 

## Avoid Over-Specialisation: Handling Dynamic Input Lengths

It is common for ML models to have varying length inputs - text, time series, videos and images at different resolutions can all result in different input shapes.

In the last section, we mentioned the guards of a transformer block being on shapes, dtypes or strides - if the input shape is varying, that makes our compiled graph prone to failing the guards. The graph would _specialise_ in whatever shape inputs it first saw and guard on it:
- in an LLM's decoder transformer blocks, the decoding process grows in length, forcing recompile
- if text inputs are not padded in LLMs, every new request on the encoder will also have to recompile
- changing number of frames or resolutions for DiTs between requests would result in guard failures, again needing to recompile

The remedy is to tell Dynamo which dimensions can be dynamic, and should be able to handle varying dimensions: [torch._dynamo.mark_dynamic(tensor, dim)](https://docs.pytorch.org/docs/2.13/user_guide/torch_compiler/torch.compiler_dynamic_shapes.html).

> With the default `torch.compile(dynamic=None)`, that first guard failure isn't the end of the story: Dynamo notices the size changed and recompiles that dimension as dynamic (*automatic dynamic shapes*), so a third distinct length usually doesn't trigger yet another compile. What `mark_dynamic` saves you is that one throwaway compile - plus the cases where automatic dynamic doesn't kick in at all, such as when compiling with `dynamic=False`.

### Video Diffusion Transformers and Token Sequences

So where, concretely, does the varying dimension come from in LTX? A transformer doesn't see a video - it sees a sequence. Trace one request through:

1. A request arrives as a prompt (maybe with a conditioning image), plus the *target* duration and resolution of the video to generate - both chosen per request.
2. The pipeline allocates a **noise latent** at that target size, scaled down by the VAE's fixed compression factors: a small volume whose frame count, height and width are each a fixed fraction of the video you asked for.
3. The DiT *patchifies* that volume: it flattens it into one token per latent position, giving a sequence of length `frames * height * width`. A latent of 8 frames at 16 * 24 becomes 3,072 tokens; ask for double the width and you get 6,144.
4. The patchified sequence is run through the Q/K/V projections, so its length lands in every attention shape.

See here how the attention blocks in `BasicAVTransformerBlock` consume the patch outputs:

```python
x = patchify(latent)        # (batch, seq, video_dim) - (1, 3072, 4096)

# the Q projection: nn.Linear(video_dim, video_dim), weight (4096, 4096)
Q = x @ W_q.T               # (1, 3072, 4096) @ (4096, 4096) -> (1, 3072, 4096) - still (batch, seq, video_dim)
Q, K, V                     # same for K and V; each is then reshaped to (batch, seq, heads, d_head) and transposed to (batch, heads, seq, d_head)

scores = Q @ K.transpose(-2, -1)   # (batch, heads, seq, seq) - seq shows up twice
x = x + attn_out            # (batch, seq, video_dim) - into the next block, 48 times
```

Guards on the `BasicAVTransformerBlock` graphs record the *concrete* shapes seen at trace time. A graph traced at `seq=3072` guards on the literal 3072, so when a new request asks for more frames and produces 6,144 tokens, the guard fails and everything recompiles - even though the graph would have computed exactly the right thing. Valid at any length, guarded to one length: that gap is what `mark_dynamic` closes. 

The story repeats several times per block: the audio stream has its own sequence length set by the clip's duration, the text context's is set by the prompt, and the audio <-> video cross-attentions see two varying lengths at once.

### Video Diffusion Transformers' RoPE Vectors

There's one more place the sequence length shows up: RoPE encoding for position. In video DiT that "position" is a 3D coordinate `(f, y, x)` in the latent grid. LTX's RoPE handles this by interleaving the three axes across the head dimension's frequency pairs - some pairs encode *when* a token is, others *where* it is vertically or horizontally. Same relative-position property, per axis.

Concretely, the RoPE-relevant vectors are a pair of tensors, `rope_cos` and `rope_sin`. They're neither weights nor activations - they're lookup tables of per-token rotation angles, built *once per request* in the transformer's forward pass, before the block loop starts, and then handed to every `BasicAVTransformerBlock` as just another tensor argument:

```python
# in the transformer's forward - once, before the loop
rope_cos, rope_sin = build_rope_tables(latent_frames, latent_height, latent_width)
# one row of angles per token; the seq axis sits second-from-last: (1, 3072, d)

for block in self.transformer_blocks:       # BasicAVTransformerBlock, 48 times
    x = block(x, rope_cos, rope_sin, ...)   # the same tables, into every block
```

Inside each block they meet the attention exactly where the previous section left off - right after the projections:

```python
# inside BasicAVTransformerBlock's attention
Q = x @ W_q.T                       # (1, 3072, 4096), as before
Q = rotate(Q, rope_cos, rope_sin)   # element-wise: token i's Q rotated by token i's angles
K = rotate(K, rope_cos, rope_sin)   # same for K; V is left alone - position enters only via Q.K
```

That `rotate` is element-wise over the sequence axis - token *i*'s query gets token *i*'s angles, the implication here is that **the tables must have exactly one row per token**, so their **sequence axis is the same varying axis as `x`'s**. 

A 3,072-token request builds 3,072-row tables; ask for double the width and they come out at 6,144 rows. 

Similar to before, there isn't just one pair per request: the video tokens get tables sized by `frames * height * width`, while the audio stream gets its own pair sized by the clip's duration.

(One aside, because it can mislead: LTX's coordinates are absolute pixel-and-second positions normalised against a fixed maximum grid, so a token at a given pixel offset gets the same angles whether it sits in a 512- or 1024-pixel-wide video. But that fixes the *values* in the tables, not their *shapes*. There's still one row per token.)

### Annotating Dynamic Lengths

Now that we know where all the dynamic shapes are, let's look at how LTX marks them. `compile_transformer` swaps the model's per-block input processor for a `CompiledBlockPerturbationsProcessor` - a hook that runs in the eager block loop, right before each compiled block, on the very tensors about to cross into the trace:

```python
# ltx_core/model/transformer/compiling.py
# shapes: B = batch, T = tokens (the sequence length), H = attention heads,
#         D = embedding dim (D//2 = one frequency per rotation pair)
class CompiledBlockPerturbationsProcessor(BlockPerturbationsProcessor):
    def __call__(
        self,
        args: TransformerArgs,
        perturbations: BatchedPerturbationConfig,
        block_idx: int,
        self_attn_type: PerturbationType,
        cross_attn_type: PerturbationType,
    ) -> TransformerArgs:
        # x is (B, T, D) - T, the token/sequence dim, is the axis that
        # changes with every request's resolution and duration.
        torch._dynamo.mark_dynamic(args.x, 1)
        # Positional embeddings carry the same "position" axis T, second-from-last
        # regardless of rope type: split rope is (B, H, T, D//2) -- dim -2 == 2;
        # interleaved rope is (B, T, D) -- dim -2 == 1. Both work via the negative index.
        cos, sin = args.positional_embeddings
        torch._dynamo.mark_dynamic(cos, cos.ndim - 2)
        torch._dynamo.mark_dynamic(sin, sin.ndim - 2)
        if args.cross_positional_embeddings is not None:
            cross_cos, cross_sin = args.cross_positional_embeddings
            torch._dynamo.mark_dynamic(cross_cos, cross_cos.ndim - 2)
            torch._dynamo.mark_dynamic(cross_sin, cross_sin.ndim - 2)
        if args.self_attention_mask is not None:
            # Dense form is (B, 1, T, T) - queries x keys, dim 1 broadcasting over
            # heads; key-padding form (from the SP wrapper) is (B, 1, 1, T),
            # broadcasting over every query -- leave the size-1 query dim static
            # so Dynamo keeps the broadcast.
            if args.self_attention_mask.shape[2] > 1:
                torch._dynamo.mark_dynamic(args.self_attention_mask, 2)
            torch._dynamo.mark_dynamic(args.self_attention_mask, 3)
        if args.context_mask is not None:
            torch._dynamo.mark_dynamic(args.context_mask, 2)

        # `timesteps` / `embedded_timestep` are per-token when conditioning sets a
        # per-position denoise mask, in which case their dim 1 equals the seq length
        # and must vary with it. When they're a single timestep broadcast across the
        # sequence (dim 1 == 1), leaving them static lets Dynamo keep the size-1
        # broadcast.
        if args.timesteps.shape[1] > 1:
            torch._dynamo.mark_dynamic(args.timesteps, 1)
        if args.embedded_timestep.shape[1] > 1:
            torch._dynamo.mark_dynamic(args.embedded_timestep, 1)

        # `cross_scale_shift_timestep` is the cross-attn AdaLN scale/shift input
        # derived from the own-modality per-token timesteps (denoise_mask * sigma),
        # so its dim 1 equals the seq length when conditioning is per-token.
        # `cross_gate_timestep` is the cross-modality sigma scalar -- dim 1 is 1
        # and broadcasts, leave it static. Same guard pattern as `timesteps`.
        if args.cross_scale_shift_timestep is not None and args.cross_scale_shift_timestep.shape[1] > 1:
            torch._dynamo.mark_dynamic(args.cross_scale_shift_timestep, 1)
        # Perturbation handed over as data, not a decision (skip flags pinned
        # False -> no recompile) - more on this below.
        return replace(
            args,
            self_attn_perturbation_mask=perturbations.mask(self_attn_type, block_idx),
            self_attn_all_perturbed=False,
            cross_attn_perturbation_mask=perturbations.mask(cross_attn_type, block_idx),
            cross_attn_skip_all=False,
        )
```

## Minimise Graph Breaks: Architect Around Non-Compilable Code

Remember at the beginning, we mentioned that much of regular Python is not compatible with FX graphs. The code surrounding a model often includes plenty of logic that isn't strictly about building layers. 

In LTX, these are evident through:
- the `mark_dynamic` annotations we looked at in the section above
- logic to enable Spatio-Temporal Guidance (STG), which relies on block ID and whether references were provided

Since we already talked about Dynamic Lengths, let's quickly look at how the perturbations might cause graph breaks and how LTX works around it. 

### Spatio-Temporal Guidance (STG)

First, let's start with what the perturbations are *for*: guidance. 

Classifier-free guidance steers a sample by also predicting a *worse* version - the unconditional pass - and pushing the final prediction away from it. [Spatio-Temporal Guidance](https://arxiv.org/abs/2411.18664) (STG, which LTX uses - the video-domain descendant of [Perturbed-Attention Guidance](https://arxiv.org/abs/2403.17377)) applies the same idea one level down: run an extra pass with specific attention layers in specific blocks skipped, and steer away from that degraded prediction too. 

The cond, uncond and perturbed samples travel through the model as rows of one batch, so at every block the model faces a decision: for *this* row, at *this* block index, does this attention path run normally or get skipped?

Written the obvious way, that decision is Python control flow in the middle of the forward pass:

```python
# inside the block - the naive version
attn_out = self.attn1(x, ...)
if any_perturbed and not all_perturbed:   # some rows of this batch skip
    attn_out = blend(attn_out, x, batch_mask)
elif all_perturbed:                        # every row skips
    attn_out = x
```

Dynamo can trace through branches like these - but every branch it traces becomes a guard on that branch's outcome. In addition, booleans/integers used to indicate truthiness (if we should perturb) push Dynamo to specialise. 

All of this means these outcomes change constantly: the perturbed pass takes one path, the cond and uncond passes take another, and which blocks skip depends on the guidance config. Different outcome per call means a fresh compiled variant per call - now you're accumulating a pile of cached graphs and paying recompiles to grow it.

### Examples outside of LTX

LTX is far from unique here - the same handful of patterns show up across most LLM and diffusion codebases:

**Reading tensor _values_ back into Python** via `.item()`, `bool(tensor)`, `.tolist()`: Each one is a GPU-to-CPU sync that Dynamo can't trace through. 
    - Hugging Face's `generate()` does this on every decode step to check whether all sequences have hit EOS
    - Diffusers schedulers like `EulerDiscreteScheduler` locate the current step with `(schedule_timesteps == timestep).nonzero().item()` 
These are part of why the standard advice is to compile the DiT or UNet but leave the scheduler loop in eager.

**Ops whose output shape depends on tensor values**, such as `.nonzero()`, or boolean indexing like `x[mask]`, `torch.unique`. 
This is different from the dynamic shapes we marked earlier: there, shapes varied _between_ calls; here Dynamo can't know the shape even within a single call. 
An example is Mixtral's sparse MoE block, which routes tokens with `torch.where(expert_mask[expert_idx])` - how many tokens land on each expert is decided by the router at runtime.
Transformers' FlashAttention-2 path hits the same thing when it unpads variable-length batches with `nonzero` on the attention mask.

**Mutating Python state between calls.** 
The classic example here is the LLM KV cache: transformers' `DynamicCache` is a list of per-layer tensors that gets `torch.cat`'d longer on every decode step, that means an untraceable list mutation plus a new shape each call. 
This is exactly why `StaticCache` exists (preallocated to max length, updated in place with `index_copy_`): it's what makes compiled Llama and Gemma generation work.

**Kernels Dynamo can't see into.** Custom CUDA ops that aren't registered as proper custom ops are an automatic break at every call site. 
The `flash-attn` package's `flash_attn_func` was this for a long time - hence the advice to use SDPA when compiling transformers models - and Mamba-family models (Mamba, Jamba) hit it through mamba-ssm's selective-scan kernel.

**Incidental Python side effects**: logging, `print`, `warnings`, `tqdm`. Transformers models fire `logger.warning_once` from inside forward (the SDPA "falling back to manual attention" warning is one), splitting the graph mid-block.

# Conclusion: The Architecture that makes all of it work

Compiling repeated transformer blocks effectively, enabling dynamic shapes, and running perturbations without graph breaks all rally around one architectural choice: LTX compiles the transformer blocks directly, with only torch layers inside, while a wrapping `CompiledBlockPerturbationsProcessor` eagerly applies the graph-breaking logic:
- dynamic shapes get marked before the transformer blocks are called, not inside them
- the per-sample perturbation decision for each block is computed eagerly and handed across as a tensor mask, instead of an if/else inside the block. A tensor mask is cheap to hand across that seam, because guards check its shape and dtype but never its *values*.

## Does it pay off?

Some numbers from my own runs, comparing eager against compiled generation. Not bad :)

| mode/resolution | eager (s) | compiled (s) | delta |
|---|---|---|---|
| i2v 720p | 12.2 | 11.3-11.5 | -6.6% |
| i2v 1080p | 24.7-24.8 | 22.4-22.5 | -9.3% |
| flf2v 1080p | 25.9-26.3 | 23.5-24.0 | -9.1% to -9.4% |


## Further reading

**torch.compile**

- PyTorch, [Dynamo Deep-Dive](https://docs.pytorch.org/docs/stable/torch.compiler_dynamo_deepdive.html) - the authoritative walkthrough of frame interception, guards, specialisation, and graph breaks.
- PyTorch & Hugging Face, ["torch.compile and Diffusers: A Hands-On Guide to Peak Performance"](https://pytorch.org/blog/torch-compile-and-diffusers-a-hands-on-guide-to-peak-performance/) - the source for regional compilation as a named, shipped pattern, and for the "only compile the DiT, not the whole pipeline" recommendation.
- PyTorch, [Reducing torch.compile cold start compilation time with regional compilation](https://docs.pytorch.org/tutorials/recipes/regional_compilation.html) - the official recipe for compiling one repeated block instead of the whole model.
- PyTorch, [Dynamic Shapes docs](https://docs.pytorch.org/docs/stable/torch.compiler_dynamic_shapes.html) - the `mark_dynamic` API reference, plus automatic dynamic shapes.
- PyTorch, [PyTorch 2.5 release blog](https://pytorch.org/blog/pytorch2-5/) - where `inline_inbuilt_nn_modules` became the default.
- Horace He, ["Making Deep Learning Go Brrrr From First Principles"](https://horace.io/brrr_intro.html) - the memory-bandwidth-vs-compute argument behind kernel fusion.
- Hugging Face, [Diffusers "Accelerate inference" docs](https://huggingface.co/docs/diffusers/en/optimization/fp16) - `compile_repeated_blocks()`, dynamic shape compilation, and graph breaks in Diffusers.
- Hugging Face, [Transformers "Optimizing inference" docs](https://huggingface.co/docs/transformers/main/en/llm_optims) - static KV cache + torch.compile for LLM generation.
- Dao-AILab, [flash-attention PR #1139](https://github.com/Dao-AILab/flash-attention/pull/1139) - the custom-op registration that finally made `flash_attn_func` traceable (shipped in v2.7.0).

**LTX and guidance**

- Lightricks, [LTX-2 on GitHub](https://github.com/Lightricks/LTX-2) - the code every LTX claim in this post traces back to, in `packages/ltx-core/src/ltx_core/model/transformer/`.
- Lightricks, ["LTX-2: Efficient Joint Audio-Visual Foundation Model"](https://arxiv.org/abs/2601.03233) - the LTX-2 technical report; covers the dual-stream architecture and modality-aware CFG, though notably not the STG machinery, which lives only in the code.
- HaCohen et al., ["LTX-Video: Realtime Video Latent Diffusion"](https://arxiv.org/abs/2501.00103) - the LTX-Video (v1) paper; the source for the VAE's 32×32×8 compression, patchifying at patch size 1, and the fractional-coordinate RoPE.
- Hyung et al., ["Spatiotemporal Skip Guidance for Enhanced Video Diffusion Sampling"](https://arxiv.org/abs/2411.18664) - the STG paper behind LTX's perturbation masks.
- Ahn et al., ["Self-Rectifying Diffusion Sampling with Perturbed-Attention Guidance"](https://arxiv.org/abs/2403.17377) - PAG, the image-domain ancestor of STG.
- Ho & Salimans, ["Classifier-Free Diffusion Guidance"](https://arxiv.org/abs/2207.12598) - CFG, the idea both PAG and STG build on.

