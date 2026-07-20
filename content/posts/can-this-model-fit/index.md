+++
date = '2026-07-20T19:36:00+10:00'
draft = false
title = 'Can this model fit?'
description = "Given a ML model, what GPU(s) can I fit it on?"
+++

A question I've asked myself a few times :) so I thought I'd note it down.

<!--more-->

## Constraints
- One GPU. No splitting a model across cards, so the interconnect does not matter yet.
- Weights only estimation. Activations, the KV cache and the framework's own overhead all need memory too, we'll do them later
- A decoder-only language model generating one sequence at a time (batch 1).


What we care about:

| Spec | What it limits |
|---|---|
| **Memory** | Whether the weights fit at all. A hard limit, not a speed. |
| **Memory bandwidth** | How fast the weights can be streamed through the chip. |
| **Compute** (FLOP/s at the precision you run) | How fast the matrix multiplies go once the data is there. |

{{< embed src="can-i-run-this-model/index.html" title="Can this model fit: a calculator that shows which Nvidia GPUs can hold a model and the fastest each one could decode it" height="1600" >}}
