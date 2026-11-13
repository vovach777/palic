# PALIC — open lossless image codec

**PALIC** is a small, fast lossless image codec for 8-bit RGB (PPM) images, released under the **MIT license**.

**HALIC**, a fast closed-source lossless image codec, was our benchmark and the target to beat. PALIC is our own independent codec: it contains no HALIC code, tables or data, and it does not read or write the HALIC format.

On screenshots PALIC already matches HALIC. PALIC is also the starting point of a line of codecs that now beats it (see [What's next](#whats-next-palic-3)).

## How it works

```
RGB ──► RCT (U = R−G, V = B−G, Y = G + ((U+V) >> 2)) ──► MED (LOCO-I) prediction ──► zigzag
     ──► symbol = bit width of the residual (0..9)  +  (width−1) raw mantissa bits
     ──► semi-static histogram per window of 2^w symbols ──► 4-way interleaved rANS64
```

- **Prediction:** MED (the LOCO-I / JPEG-LS median edge detector) on three planes after a reversible colour transform.
- **Modelling:** only the bit width of each residual is entropy-coded; the mantissa bits are raw. A new histogram every window lets the statistics follow the image: zeros and rare large jumps on screenshots, smooth noise on photos.
- **Entropy coding:**
  - 4-way interleaved rANS with 64-bit state and 32-bit renormalisation;
  - raw bits go into the rANS state;
  - the decoder needs no division; symbol search is two SSE compares and a popcount.
- **SIMD:** RCT and the inverse RCT run on SSSE3/AVX2 blocks of 16 pixels.

## Results

Real files, single thread, clang `-O3 -march=native`, 2026-11.

| set | PALIC | HALIC 0.7.2 | palic-3 preview |
|---|---|---|---|
| 12 screenshots ([`halic-wins-screen-p6`](https://github.com/vovach777/clic-palic2/tree/main/halic-wins-screen-p6), CC0) | **1.543 bpp** | 1.554 bpp | **1.291 bpp** |
| 25 photos (CLIC 2020 professional train, first 25 colour) | 9.920 bpp | 9.301 bpp | **9.212 bpp** |

Speed in MB/s:

| codec | screenshots, enc / dec | photos, enc / dec |
|---|---|---|
| PALIC | 165 / 145 | 76 / 85 |
| palic-3 preview | 1200 / 658 | 671 / 319 |

**What the numbers say:**
- The 12 screenshots are the images on which HALIC beat our earlier static-table codecs. PALIC's adaptive windows match HALIC on them.
- On photos PALIC is about 7% behind HALIC. This version has no context modelling.

## Build

```bash
cmake -S . -B build && cmake --build build --config Release   # -DLLR_ARCH=native|x86-64-v3|... (cl.exe: AVX|AVX2)
```

## Usage

```
palic c in.ppm out.lrn [-w 12..15] [-t 1|3]   # -w: window = 2^w symbols; -t 3: one thread per plane
palic d in.lrn out.ppm [-t 1|3]
palic bench [-w N] [-t T] a.ppm b.ppm ...     # compress + decompress + verify, prints bpp and MB/s
```

`p-conv` is a small tool for the SIMD PPM ↔ planar RCT conversion. `src/avx2.h` is the [SIMDe](https://github.com/simd-everywhere/simde) amalgamation (MIT).

## What's next: palic-3

PALIC is the first step of a line that is developed in [vovach777/plt2](https://github.com/vovach777/plt2) (branch `ctx5`):

1. **PALIC** (this repo): MED + bit-width symbols + windowed histograms + rANS.
2. **PALIC-2 (PLN2):** contexts and static tables trained on a photo corpus, coded with FSE (tANS). This is good compression, but FSE sets the limit: one table per context, table set-up cost, and a serial decode per symbol.
3. **Beyond FSE — Huffman (PLR):**
   - static canonical Huffman over 4-symbol "letters" (≤ 11-bit codes, one table lookup per 4 symbols);
   - raw low bits and Rice tails;
   - a vectorised MED wave decoder.

   Faster than FSE, and better than HALIC on photos.
4. **palic-3 (PLS):** PLR plus a screen mode. Per plane of a tile, a cheap detector picks between the photo coder and a screen coder: zero-pinned sparse raw bits and screen-trained tables. Result: 1.29 bpp on the screenshots above (−17% vs HALIC) while staying at PLR level on photos, at ~1200 MB/s encode.

The CLIC 2020 corpus compressed with these codecs is published in [vovach777/clic-palic2](https://github.com/vovach777/clic-palic2).

## License

MIT, see [LICENSE](LICENSE). HALIC is the property of its author and is mentioned here only for comparison.
