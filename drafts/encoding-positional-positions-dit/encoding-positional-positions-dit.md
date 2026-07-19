+++
date = '2026-07-19T15:00:02+10:00'
draft = true
title = 'Encoding Positional Positions in Diffusion Transformers'
+++


Attention has no idea where anything is. Shuffle the tokens going into a transformer and, absent positional information, the attention scores come out identical - it's fundamentally a set operation, not a sequence operation. Everything the model knows about *where* a token sits has to be smuggled in.

For text, "where" is a single number: token 17 of the prompt. For a video diffusion transformer (DiT), a token has a place in time *and* space, and how that gets encoded is one of the more elegant corners of these models. So let's walk through rotary position embeddings (RoPE) from first principles, look at how a video becomes tokens at all, and then at how RoPE stretches from 1D text to 3D video in a model like [LTX](https://ltx.io/model/ltx-2-3).

### Rotary Positional Encodings 

RoPE is how most modern transformers - LLMs and DiTs alike - inject position awareness: in particular, information about each token's position relative to each other.

The cleanest way to understand RoPE is that it starts from a design spec. Attention scores are dot products between queries and keys, so: we want a function `f(x, m)` that stamps position `m` onto a vector `x`, such that when a query and key meet in attention,

```
⟨f(q, m), f(k, n)⟩  =  some function of (q, k, m−n) only
```

The absolute positions `m` and `n` must cancel, leaving only their difference. That's literally the spec the RoPE authors wrote down - and then solved for `f`. The solution is rotation: rotate `q` by angle `m·θ` and `k` by angle `n·θ`, and their dot product only feels the angle *difference*, `(m−n)·θ`. An absolute rotation per token yields *relative* position in the score. No `(seq, seq)` bias matrices to materialise, and every key is rotated once by its own fixed angle, which is why RoPE and KV caches get along so well in LLMs.

What does "rotating" a query vector actually mean, though? Say a token's query vector for one attention head is:

```
q = [q0, q1, q2, q3, q4, q5, q6, q7]        # 8 numbers
```

RoPE doesn't rotate this 8-dimensional vector as a whole - you can only really rotate in a 2D plane. Instead it groups the 8 numbers into 4 pairs and treats each pair as a point on a plane:

```
pair 0: (q0, q1)
pair 1: (q2, q3)
pair 2: (q4, q5)
pair 3: (q6, q7)
```

Each pair is an `(x, y)` coordinate, rotated by the classic formula:

```
x' = x·cos(α) − y·sin(α)
y' = x·sin(α) + y·cos(α)
```

So RoPE is really just 4 independent little 2D rotations - and each pair spins at its own speed. Pair `k` gets frequency `θ_k = 10000^(−2k/d)`:

```
pair 0: θ_0 = 10000^(0/8)  = 1.0        (fast)
pair 1: θ_1 = 10000^(−2/8) ≈ 0.1
pair 2: θ_2 = 10000^(−4/8) = 0.01
pair 3: θ_3 = 10000^(−6/8) ≈ 0.001     (slow)
```

Clock hands, basically: the fast pairs whip around and resolve fine-grained local position, the slow pairs barely move between neighbouring tokens and track coarse position across the whole sequence.

Notice what every one of those angles is: `m·θ_k`, a function of the token's *position index*. The entire positional signal is derived from counting - which is exactly what makes it a problem the moment the amount of stuff to count changes between requests.

### RoPE in Video DiTs

Everything above quietly assumed that a position is a single integer `m` - token 0, 1, 2, ... along one axis. For text that's exactly right. For video it isn't, and to see why, we have to back up and ask what a "token" even is in a video DiT.

#### First, how a video becomes tokens

Diffusion doesn't run in pixel space. A 5-second clip at 24fps and 1024×1536 is about 570 million pixel values (`121 × 1024 × 1536 × 3`) - attention over anything close to that is a non-starter. So the first step is a VAE encoder that compresses hard in both space and time: LTX's video VAE compresses 32× along each spatial axis and 8× temporally. Our clip becomes a latent grid of shape roughly `(16, 32, 48)` with ~128 channels per cell - about 3 million values, ~180× fewer. Each cell of that grid is a little learned summary of an 8-frame × 32×32-pixel chunk of the original video.

Then comes **patchification** - turning that grid into a token sequence. The classic image DiT recipe cuts the latent into `p×p` patches and linear-projects each patch to the model dimension; video DiTs generalise this to 3D patches of shape `(p_t, p_h, p_w)`. LTX uses a patch size of 1 - the VAE already did the compressing - so each latent grid cell becomes exactly one token:

```
tokens = frames × height × width = 16 × 32 × 48 = 24,576
```

Attention wants a flat sequence, so the grid gets flattened in raster order - frame by frame, row by row:

```
m = f·(32·48) + y·48 + x
```

But every token also keeps its 3D coordinate `(f, y, x)` from before the flattening. That coordinate is about to matter a lot.

|> Note: the text prompt enters through cross-attention and doesn't get rotated at all - "how far apart" a video token and a text token are isn't a meaningful quantity.

#### Why 1D RoPE breaks here

Suppose we ignored the coordinates and ran the 1D machinery from earlier on the flattened index `m`. The geometry falls apart immediately:

- Tokens 47 and 48 are neighbours in index - but token 47 is the *end* of one row and token 48 is the *start* of the next: same frame, opposite sides of the image.
- The same spot one frame later is `32·48 = 1,536` indices away - the same "distance" as a token half an image away in the same frame.

The flattened index measures storage order, not distance. But attention needs "one frame later" and "one pixel to the left" to be consistent, learnable relationships - a head that tracks motion wants to look at *the same place in the previous frame*, wherever that place is.

#### 3D RoPE: three clocks per token

The fix: never encode `m` at all - encode `(f, y, x)`. Split each head's dimensions into three chunks, roughly a third each for time, height and width, and run ordinary 1D RoPE *within each chunk*, using that axis's coordinate as the position:

```python
q_f, q_y, q_x = q.split([dim_f, dim_y, dim_x], dim=-1)
q = torch.cat([
    rope(q_f, pos=f),     # these pairs spin with time
    rope(q_y, pos=y),     # these with vertical position
    rope(q_x, pos=x),     # these with horizontal position
], dim=-1)
```

Because the attention dot product sums over dimensions, it now decomposes chunk by chunk: the time-chunk contributes a term that depends only on `Δf`, the height-chunk only on `Δy`, the width-chunk only on `Δx`. The relative-position property we derived for 1D carries over *per axis* - the score feels `(Δf, Δy, Δx)` and nothing else. Some pairs encode *when* a token is, others *where* it is vertically or horizontally, and each chunk still has its own fast-to-slow frequency ladder within it. Three sets of clock hands, one per axis.

#### Fractional coordinates

There's one more twist. Integer coordinates tie the encoding to a specific grid size: the token in the middle of a 32-cell-wide latent sits at `x = 16`, but in a 64-cell-wide latent the middle is `x = 32` - same *place* in the frame, completely different rotation angle. A model trained mostly at one resolution would see unfamiliar angles the moment you change it.

So LTX doesn't feed raw grid indices into the angle computation. Here's roughly what building the rotary tables looks like:

```python
f = torch.arange(latent_frames)   # tensor([0, 1, ..., 15])   - 16 values
y = torch.arange(latent_height)   # tensor([0, 1, ..., 31])   - 32 values
x = torch.arange(latent_width)    # tensor([0, 1, ..., 47])   - 48 values
coords = make_grid(f, y, x)              # (f*h*w, 3) - one coordinate per token
coords = coords / base_grid              # fractional: relative position, not token index
freqs = coords_to_angles(coords, dims)   # the per-axis frequency ladders
rope_cos, rope_sin = freqs.cos(), freqs.sin()
```

The angles come out as a pair of `cos`/`sin` lookup tables with one row per token, computed once per request and shared by every attention layer.

The fractional step is the LTX-specific part: it divides each coordinate by a fixed base grid size, so a token's position is expressed as *where it sits relative to the frame* rather than which index it landed on. A token halfway across the picture gets the same coordinate - and the same rotation angles - whether the video is 512 or 1024 pixels wide, which is what lets one set of weights generalise across resolutions. The angles interpolate smoothly between the ones seen in training instead of running off into unfamiliar territory.

#### Where is RoPE applied?

Inside every attention layer, on the Q and K vectors - after the projections, right before the dot product:

```python
Q = x @ W_q.T                       # (batch, seq, dim)
Q = rotate(Q, rope_cos, rope_sin)   # element-wise: token i's Q rotated by token i's angles
K = rotate(K, rope_cos, rope_sin)   # same for K
# V is left alone - position enters the score only through Q·K
```

Note that the tables themselves are built just once per request, before the block loop starts, and then handed to every transformer block as just another tensor argument - the same pair of tables, 48 times over in LTX's case.

![Transformer Block in LTX](transformer_block_in_ltx.png)

And that's the whole pipeline: count the grid, scale it, take `cos` and `sin`, rotate Q and K. No weights anywhere - which is what makes RoPE essentially free to compute, and also what makes it the most shape-dependent component in the model: change the resolution or duration and every table changes size. What *that* means for `torch.compile` is [its own story](/posts/torch-compile-graph-breaks-with-ltx/minimising-torch-compile-graph-breaks-with-ltx/).
