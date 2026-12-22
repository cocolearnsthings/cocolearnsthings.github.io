+++
date = '2026-08-08T12:00:00+11:00'
title = 'Math and GPUs'
description = "A series on how GPUs do matrix maths, starting from one LoRA question: is x @ (W + M @ N) faster than x @ W + (x @ M) @ N?"
+++

I did some work on LoRAs earlier in the year, and while deploying the models, an interesting GPU optimisation question came to mind. 

What would run faster?

```text
y = x @ (W + M @ N)
y = x @ W + (x @ M) @ N
```

Come with me as I dig into GPUs and how they math!

<!--more-->

1. [Part 1: The naive answer](part-1-the-naive-answer/)
2. [Part 2: Playing with kernels](part-2-optimising-kernels/)
3. Part 3: Back to LoRA (coming soon)
