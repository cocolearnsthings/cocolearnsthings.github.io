+++
date = '2026-07-20T19:36:00+10:00'
draft = false
title = 'Can this model fit?'
description = "Given a ML model, what GPU(s) can I fit it on?"
+++

A question I've asked myself a few times :) so I thought I'd note it down.

**The token/s calculations are ALMOST GUARANTEED TO BE INCORRECT, as we make plenty of assumptions and ignore lots of inference optimisations**

<!--more-->

## Constraints / Assumptions
- One GPU. No splitting a model across cards.
- Using weights, plus the KV cache and a draft model when you turn them on, to estimate amount of data being moved/computed. 
- Ignoring the implementation overheads of the KV Cache, 
- Ignoring activations when KV Cache is on, because we're assuming they are small when cache is in use (only a few new tokens each pass)
    - when KV Cache is off, we use the full context length to approximate the activations (likely overshooting)
- Ignoring framework overheads (Cuda context)
- Ignoring prefill: effects time to first token especially when input prompt is large
- KV implemented assuming hidden-size width
- Whole model is using a single precision
- Drafter acceptance rate is assumed to be constant
- MoE implications for token/s is ignored: assuming all parameters are read each step instead of just particular experts
- Hardware speed is using as advertised, in my experience this is the peak and typically not reached
- Only supporting a decoder-only language model


What we care about:

| Spec | What it limits |
|---|---|
| **Memory** | Whether the weights fit at all. A hard limit, not a speed. |
| **Memory bandwidth** | How fast the weights can be streamed through the chip. |
| **Compute** (FLOP/s at the precision you run) | How fast the matrix multiplies go once the data is there. |


{{< embed src="can-i-run-this-model/index.html" title="Can this model fit: a calculator that shows which Nvidia GPUs can hold a model and the fastest each one could decode it" height="1800" >}}
