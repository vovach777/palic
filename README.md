# PALIC — open lossless image codec

**PALIC** is a small, fast lossless image codec for 8-bit RGB (PPM) images, released under the **MIT license**.

**HALIC**, a fast closed-source lossless image codec, was our benchmark and the target to beat. PALIC is our own independent codec: it contains no HALIC code, tables or data, and it does not read or write the HALIC format.

On screenshots PALIC beats HALIC by 10%; on photos it is 2% behind. PALIC is also the starting point of a line of codecs that beats HALIC on both (see [What's next](#whats-next-palic-3)).

## How it works

```
RGB ──► RCT (U = R−G, V = B−G, Y = G + ((U+V+2) >> 2), V −= U >> 2) ──► MED (LOCO-I) prediction ──► zigzag
    ──► chroma S = zU + zV  (+ zU inside 0..S, truncated binary)     luma zY
    ──► symbol = bit width (0..10)  +  (width−1) raw mantissa bits
    ──► tile order 64×64 ──► one exact histogram per tile ──► 4-way interleaved rANS64
```

- **Colour:** a reversible colour transform; the same one as in palic-3.
- **Prediction:** MED (the LOCO-I / JPEG-LS median edge detector) on U, V and Y, across the whole image.
- **Joint chroma:** U and V are coded as one plane of sums S = zU + zV, and zU follows as a few raw bits (a truncated binary code over 0..S). Where colour is flat, both residuals are zero at once, and one histogram sees that.
- **Modelling:** only the bit width of each value is entropy-coded; the mantissa bits are raw. The residuals are visited in tiles of 64×64 pixels, and every tile gets its own histogram: its exact symbol counts. 64 × 64 = 4096 = 2^12, so the counts already sum to the rANS precision and nothing is normalised. The tiles change only the order of the values: prediction runs across tile borders, so tiles have no seams.
- **Entropy coding:**
  - 4-way interleaved rANS with 64-bit state and 32-bit renormalisation;
  - raw bits go into the rANS state;
  - the encoder needs no division; the decoder finds a symbol with two SSE compares and a popcount.
- **Bands:** the image is cut into bands of about 2 MiB of RGB (whole 64-row tile rows, so 320 rows at width 2048), each with its own streams, indexed in the header, so bands are compressed and decompressed in parallel (`-t N`). The band height is stored in the file (`LRN3`); files with the older fixed 512-row bands (`LRN2`) still decode. The speed table below was measured with 512-row bands.
- **SIMD:** RCT and the inverse RCT run on SSSE3/AVX2 blocks of 16 pixels.

## Results

Real files, clang `-O3 -march=native`, one machine, 2026-11.

| set | PALIC | HALIC 0.7.2 | palic-3 preview |
|---|---|---|---|
| 12 screenshots ([`halic-wins-screen-p6`](https://github.com/vovach777/clic-palic2/tree/main/halic-wins-screen-p6), CC0) | **1.403 bpp** | 1.554 bpp | **1.291 bpp** |
| 25 photos (CLIC 2020 professional train, first 25 colour) | 9.506 bpp | 9.301 bpp | **9.212 bpp** |

Speed in MB/s (RGB bytes; PALIC with 1 and 2 threads, palic-3 single thread):

| codec | screenshots, enc / dec | photos, enc / dec |
|---|---|---|
| PALIC, `-t 1` | 267 / 282 | 179 / 191 |
| PALIC, `-t 2` | 545 / 536 | 299 / 311 |
| palic-3 preview | 1191 / 656 | 666 / 323 |

**What the numbers say:**
- The 12 screenshots are the images on which HALIC beat our earlier static-table codecs. PALIC's per-tile histograms and joint chroma beat HALIC on them by 10%.
- On photos PALIC is 2% behind HALIC. This version has no context modelling.

## Build

```bash
cmake -S . -B build && cmake --build build --config Release   # -DLLR_ARCH=native|x86-64-v3|... (cl.exe: AVX|AVX2)
```

Test of the decoder on corrupt input (it must report an error, never read outside its buffers):

```bash
ctest --test-dir build    # or, with the sanitizers:
g++ -std=c++17 -O1 -g -march=native -fsanitize=address,undefined -fno-sanitize-recover=all -pthread tests/corrupt_test.cpp -o corrupt_test && ./corrupt_test 100000
```

## Usage

```
palic c in.ppm out.lrn [-t N]           # -t N: N threads over bands (default 1)
palic d in.lrn out.ppm [-t N]
palic bench [-t N] a.ppm b.ppm ...      # compress + decompress + verify, prints bpp and MB/s
```

`p-conv` is a small tool for the SIMD PPM ↔ planar RCT conversion. `src/avx2.h` is the [SIMDe](https://github.com/simd-everywhere/simde) amalgamation (MIT).

## What's next: palic-3

PALIC is the first step of a line that is developed in [vovach777/plt2](https://github.com/vovach777/plt2) (branch `ctx5`):

1. **PALIC** (this repo): MED + bit-width symbols + per-tile histograms + rANS.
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
