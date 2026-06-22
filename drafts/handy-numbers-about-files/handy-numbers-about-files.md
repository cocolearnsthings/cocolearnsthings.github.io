+++
date = '2026-06-22T12:00:00+11:00'
draft = true
title = 'Handy Numbers About Files for the Back of the Napkin'
description = "Rough sizes for Word documents, PowerPoint decks, JPEGs, PNGs and video, with the napkin maths and sources behind each one."
+++

I've had to do a few rough estimates based on file sizes lately, and these numbers have come in handy for the back of the napkin.

Of course, load and traffic that reflect your actual workload will always give better results. These are for when you don't have that yet.

## The napkin

| File | Rough size |
|---|---|
| Word document | 80 - 200kb typically when mostly text, in the MBs if bloated with photos or charts |
| PowerPoint deck | 800kb - 2 MB typical, could be a few hundred MB or more if images and videos are included. Embedded fonts may add ~a few hundred kb or more per font |
| JPEG, 1080p | ~ 500 KB |
| PNG, 1080p | 1 MB for a flat UI, 2.5 to 4 MB for a photo |
| Video, 1080p at 30 fps | 8 Mbps (youtube recommended bitrate) - 60 MB per minute in H.264, 30 MB in H.265 |

# References

## Word documents

Text is tiny. A few real `.docx` files to anchor that:

| Document | Size | Source |
|---|---|---|
| 15 pages, 4,500 words, plain text | 20 KB | [one writer's manuscript](https://forum.literatureandlatte.com/t/file-size-of-compiled-docx/153068) |
| 3 pages, formatted report | 22 KB | [published test document](https://sample-files.com/documents/docx/) |
| 50 pages, contents and styles | 66 KB | [published test document](https://sample-files.com/documents/docx/) |
| 100 pages, text | about 150 KB | [an estimate](https://www.wps.com/office-quick-solution/others/calculate-how-many-word-pages-fit-on-a-16-gb-flash-drive/), not a measurement |
| 6 pages with images | 10.7 MB | [published test document](https://sample-files.com/documents/docx/) |

Long documents work out to about 1.3 to 1.5 KB per page, which is where 280 KB for 200 pages comes from. Short ones carry a fixed overhead for styles and settings, so 10 pages lands at 20 to 60 KB.

Two collections of real documents give the typical size:

- [Govdocs1](https://digitalcorpora.org/corpora/file-corpora/files/), files collected from US government websites around 2009: across 76,616 `.doc` files the median is 79 KB and the 95th percentile is 1.4 MB. The mean is 0.4 MB, five times the median, because a few huge files drag it up. These figures come from a [per-extension index of the corpus](https://huggingface.co/datasets/Battam/agentic-env-index/blob/24415ef5191d6d4e200b8db6e444f2872b79cb94/cards/govdocs1-files.yaml). The mean is total bytes divided by file count.
- [NapierOne](https://arxiv.org/abs/2201.08154), files collected from gov.uk: across 5,000 `.docx` files the mean is 303 KB and the largest is 14.6 MB (Table 5 of the paper).

So 80 to 200 KB is a fair typical range for a document that is mostly text: it runs from the median of real documents up to a long one with no images.

## PowerPoint decks


| | Govdocs1 | NapierOne |
|---|---|---|
| Files | 49,701 `.ppt` | 4,215 `.pptx` |
| Median | 0.8 MB | not reported |
| Mean | 2.6 MB | 2.6 MB |
| 95th percentile | 9.8 MB | not reported |
| Largest | 424 MB | 118 MB |

Text-heavy decks with a handful of images: I'd expect 800 KB to a couple of MB. 

The tail end vary largely depending on videos and media which are included

Some PPTX include embedded font files.
Font files vary a lot. These are the sizes of the `.ttf` files in `/System/Library/Fonts/Supplemental` on my Mac:

```
Trebuchet MS       139 KB
Verdana            186 KB
Georgia            380 KB
Arial              773 KB
Times New Roman    825 KB
```

## JPEGs

Can be estimated using approx 1 to 2 bits per pixel, depending on how hard you compress and if the photo lends to compression well. Uncompressed is 24 bits per pixel.

[Wikipedia's JPEG article](https://en.wikipedia.org/wiki/JPEG) has the reference points: 10:1 compression is typical, which is 2.4 bits per pixel. Its sample image is 15:1 at quality 50 (1.6 bits per pixel), and it puts quality 25 at about 1 bit per pixel.

Taking 2 bits per pixel for a good-quality photo:

```
1080 × 1920            ≈ 2 million pixels
× 2 bits               = 4 million bits
÷ 8                    ≈ 500 KB
```

## PNGs

PNG compression is lossless, so the size depends on what is in the picture.

```
flat UI, diagrams      up to about 4 bits per pixel
photos                 10 to 16 bits per pixel
```

A [2021 comparison of lossless image formats](https://arxiv.org/abs/2108.02557) measured both: PNG averaged 11.5 bits per pixel on 14 photos and 4.6 on 10 illustrations.

For a 1080p photo saved as a PNG:

```
1080 × 1920            ≈ 2 million pixels
× 10 to 16 bits        = 20 to 33 million bits
÷ 8                    ≈ 2.5 to 4 MB
```

A flat screenshot at 4 bits per pixel is about 1 MB at the same resolution.

## Video

A video file has two layers. 

The container sets the file layout, this is small and is the wrapper: `.mp4` or QuickTime's `.mov`.

The codec is the compression inside. The codec matters much more when estimating size.

If you know the bitrate, the size is one line:

```
MB = Mbps × seconds ÷ 8
```
(Mbps is Mega bits per second)

If you don't know the bitrate, you can estimate it:

```
pixels per second = width × height × frame rate
bitrate           = pixels per second × bits per pixel
```

### H.264

Plays on everything. YouTube [recommends 8 Mbps](https://support.google.com/youtube/answer/1722171?hl=en) for 1080p uploads at 30 fps.

```
8 Mbps ÷ 30 fps        ≈ 0.27 Mb per frame
0.27 × 30 × 60 ÷ 8     ≈ 60 MB per minute
```

That works out to about 0.13 bits per pixel. Published rules of thumb for H.264 range from [0.1 to 0.2](https://streaminglearningcenter.com/encoding/what_is_data_rate_bits_per_pixel.html) depending on how much motion there is, so treat 60 MB as the middle of a wide range.

### H.265

The [2012 comparison of the two standards](https://www.semanticscholar.org/paper/Comparison-of-the-Coding-Efficiency-of-Video-Coding-Ohm-Sullivan/cdc979b5f02898494fdc219fafb27eddf3ad7e56) found H.265 needs roughly half the bitrate for the same perceived quality.

```
60 MB ÷ 2              ≈ 30 MB per minute    (1080p, 30 fps)
```

One catch: footage straight off a phone is about double these numbers, because the phone encodes in real time and spends more bits. An iPhone 12 Pro Max [measured](https://www.phonearena.com/news/8K-vs-4K-vs-1080p-video-resolution-difference_id132509) 117 MB per minute in H.264 and 62 MB in H.265 at 1080p and 30 fps. The halving still holds.
