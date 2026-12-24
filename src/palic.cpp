// PALIC — a small, fast lossless image codec for 8-bit RGB images (PPM P6).
//
// Pipeline:
//
//   RGB --> reversible colour transform (RCT):  U = R - G,  V = B - G,  Y = G + ((U + V + 2) >> 2),
//           then V -= U >> 2 (removes part of the U/V correlation; V stays within -255..255)
//       --> MED prediction (the LOCO-I / JPEG-LS median edge detector) on the whole image,
//           residual wrapped to 9 bits for U and V and to 8 bits for Y, then zigzag-mapped to
//           an unsigned value z
//       --> two coded planes:
//               chroma  S = zU + zV (0..1022), plus zU inside 0..S as a truncated binary code
//               luma    zY (0..255)
//       --> every value is split into a symbol and raw mantissa bits:
//               symbol   s = bit width of the value (0..10)
//               mantissa     the s-1 bits below its leading one (none for s <= 1)
//       --> the symbols are coded with 4-way interleaved rANS (64-bit state, 32-bit words);
//           the mantissa bits and the zU bits are pushed into the same rANS state as raw bits.
//
// Modelling is semi-static and local. The residuals are visited tile by tile (tiles of 64 x 64
// pixels, raster order inside a tile), and the stream is cut into windows of 4096 = 64 * 64
// values: a full tile is exactly one window. Each window carries its own histogram, which is the
// exact symbol count of the window: the frequencies add up to 4096 = 2^12 by construction, so
// nothing needs to be normalised. Tiles change only the order of the residuals; the prediction
// runs across tile borders, so tiles have no seams.
//
// Bands: the image is cut into bands of rows. A band is coded on its own: its first row is
// predicted like row 0 of an image (from the left), and it has its own streams and rANS states.
// The header indexes the streams of every band, so bands can be compressed and decompressed in
// parallel. The band height is a whole number of tile rows, stored in the header; the encoder
// picks about 2 MiB of RGB per band (see band_rows), so wider images get shorter bands. That
// bounds the decoder's scratch memory per thread.
//
// File format "LRN3" (all integers little-endian):
//
//   offset  size    field
//   0       4       magic "LRN3"
//   4       2       width
//   6       2       height
//   8       2       band: rows per band, a non-zero multiple of 64
//   10      8 * nb  index: for each of the nb = ceil(height / band) bands, the number of 32-bit
//                   words in its chroma stream, then in its luma stream
//   ...             the streams, band by band: chroma, then luma
//
// "LRN2" files have no band field (the index starts at offset 8) and bands of 512 rows. The
// decoder reads both; the encoder writes LRN3.
//
// A stream holds the four final rANS states (high word first), then the words the encoder
// emitted, in decoding order. Each window starts with its histogram, followed by its values.
// The histogram is coded through state A, the values round-robin through A, B, C, D.
//
// Usage:
//   palic c in.ppm out.lrn [-t N]              compress
//   palic d in.lrn out.ppm [-t N]              decompress
//   palic bench [-t N] a.ppm b.ppm ...         compress + decompress + verify, print bpp and MB/s
//
// -t N: N threads, each takes whole bands (default 1).

#include <smmintrin.h>  // SSE4.1

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "arena.hpp"
#include "rgb.hpp"  // conv::convert_to_plannar_line_8to16_48: 16 RGB pixels -> U, V, Y (SIMD)

namespace palic {

// Tiles of kTile x kTile pixels; a window is one full tile: W = 2^kWindowLog values.
constexpr int kTile = 64;
// Bands are coded independently; their height is a multiple of kTile and is stored in the file.
constexpr size_t kBandBytes = size_t(2) << 20;  // the encoder's target: RGB bytes per band
constexpr int kMaxBandRows = 0xFFFF / kTile * kTile;  // the header field is 16 bits
constexpr int kLrn2Band = 512;                        // LRN2 files: fixed, not stored

// The encoder's band height for an image of this width: at most kBandBytes of RGB, rounded down
// to whole tile rows, and at least one tile row.
static inline int band_rows(int width) {
    const size_t rows = kBandBytes / (3 * size_t(width)) / kTile * kTile;
    return int(std::max<size_t>(kTile, std::min<size_t>(rows, kMaxBandRows)));
}
constexpr int kWindowLog = 12;
constexpr uint32_t kWindow = 1u << kWindowLog;
static_assert(kTile * kTile == int(kWindow), "a full tile is one window");

// Number of symbols: S = zU + zV <= 1022, so the bit width of any value is 0..10.
constexpr int kNumSymbols = 11;

// rANS lower bound: the state is kept in [L, 2^63) between operations.
constexpr uint64_t L = uint64_t(1) << 31;

// Bit width of v: 0 for 0, 1 for 1, 2 for 2..3, and so on.
static inline uint32_t bit_width(uint32_t v) { return v ? 32 - __builtin_clz(v) : 0; }

static inline uint64_t mulhi64(uint64_t a, uint64_t b) {
#if defined(_MSC_VER) && !defined(__clang__)
    return __umulh(a, b);
#else
    return uint64_t((unsigned __int128)a * b >> 64);
#endif
}

// ============================================================================================
// rANS encoder
//
// The encoder runs backwards (last value first), so the decoder can read forwards. Emitted
// 32-bit words are written into a buffer from its end towards its start ("*--out = word"); when
// the encoder is done, the buffer is already in decoding order and needs no reversal.
// ============================================================================================

// Emit the low 32 bits of the state if the next operation would push it past 2^63.
static inline void enc_renorm(uint64_t& x, uint64_t x_max, uint32_t*& out) {
    if (x >= x_max) {
        *--out = uint32_t(x);
        x >>= 32;
    }
}

// Push n raw bits (n <= 16) into the state.
static inline void enc_bits(uint64_t& x, uint32_t value, int n, uint32_t*& out) {
    enc_renorm(x, uint64_t(1) << (63 - n), out);
    x = (x << n) | value;
}

// A symbol prepared for division-free encoding (as in ryg_rans Rans64EncSymbol):
// x / freq is computed as mulhi(x, rcp) >> shift.
struct EncSymbol {
    uint64_t rcp;    // fixed-point reciprocal of freq
    uint64_t x_max;  // renormalise when x >= x_max
    uint32_t bias;   // start (plus a correction when freq == 1)
    uint32_t cmpl;   // W - freq
    int shift;
};

static void enc_symbol_init(EncSymbol& s, uint32_t start, uint32_t freq) {
    s.x_max = uint64_t(freq) << (63 - kWindowLog);
    s.cmpl = kWindow - freq;
    if (freq < 2) {
        // freq == 1: x / 1 = x; rcp = 2^64 - 1 with shift 0 gives mulhi = x - 1, the bias fixes it.
        s.rcp = ~uint64_t(0);
        s.shift = 0;
        s.bias = start + kWindow - 1;
        return;
    }
    int shift = 0;  // ceil(log2(freq))
    while (freq > (1u << shift)) ++shift;
    // rcp = ceil(2^(shift + 63) / freq), computed with 64-bit divisions only.
    uint64_t x0 = freq - 1, x1 = uint64_t(1) << (shift + 31);
    const uint64_t t1 = x1 / freq;
    x0 += (x1 % freq) << 32;
    const uint64_t t0 = x0 / freq;
    s.rcp = t0 + (t1 << 32);
    s.shift = shift - 1;
    s.bias = start;
}

// Encode one value: its mantissa bits first, then its symbol (the decoder reads them in the
// opposite order).
static inline void enc_value(uint64_t& x, const EncSymbol* syms, uint32_t s, uint32_t z, uint32_t*& out) {
    if (s > 1) {
        const int n = int(s - 1);
        enc_bits(x, z - (1u << n), n, out);  // z without its leading one
    }
    const EncSymbol& e = syms[s];
    enc_renorm(x, e.x_max, out);
    const uint64_t q = mulhi64(x, e.rcp) >> e.shift;  // q = x / freq
    x = x + e.bias + q * e.cmpl;                       // x = (x / freq) * W + x % freq + start
}

// Truncated binary code of v in [0, m): with k = floor(log2 m) and u = 2^(k+1) - m, the values
// v < u take k bits and the others take k + 1 bits (as t = v + u). It is pushed before the value
// it belongs to, so the decoder reads it right after that value. One write of k or k + 1 bits:
// a long code keeps t >> 1 in its low k bits and t & 1 above them, so the decoder can look at
// the k-bit prefix first without a branch.
static inline void enc_split(uint64_t& x, uint32_t v, uint32_t m, uint32_t*& out) {
    const int k = int(bit_width(m)) - 1;
    const uint32_t u = (2u << k) - m;
    const uint32_t is_long = v >= u;
    const uint32_t t = v + u;
    const uint32_t code = is_long ? ((t >> 1) | ((t & 1) << k)) : v;
    enc_bits(x, code, k + int(is_long), out);
}

// ============================================================================================
// Window histogram
//
// The frequencies of one window add up to W. Each frequency is sent as a 1-bit flag "is zero"
// followed, if non-zero, by the value in just enough bits to hold what is left of W. The list
// stops as soon as nothing is left; the last symbol takes the remainder and is never sent.
// ============================================================================================

struct Histogram {
    uint32_t start[kNumSymbols + 1];  // cumulative frequencies
    uint32_t freq[kNumSymbols];
    // Decoder only: the upper bound of each symbol's slot, start[s + 1], for every symbol but the
    // last, then W. Stored XOR 0x8000 so that a signed 16-bit SIMD compare acts as an unsigned one.
    alignas(16) uint16_t bound[16];
};

// Written backwards, through state A, after the window's values.
static void enc_histogram(const Histogram& h, uint64_t& x, uint32_t*& out) {
    int m = 0;  // number of entries sent: up to the first one whose start reaches W
    while (m < kNumSymbols - 1 && h.start[m] < kWindow) ++m;
    for (int i = m - 1; i >= 0; --i) {
        const uint32_t f = h.freq[i];
        const uint32_t left = kWindow - h.start[i];  // what is left of W before this entry
        if (f) enc_bits(x, f, int(bit_width(left)), out);
        enc_bits(x, f == 0, 1, out);
    }
}

// ============================================================================================
// rANS decoder
// ============================================================================================

static inline void dec_renorm(uint64_t& x, const uint32_t*& in) {
    if (x < L) x = (x << 32) | *in++;
}

static inline uint32_t dec_bits(uint64_t& x, int n, const uint32_t*& in) {
    const uint32_t v = uint32_t(x) & ((1u << n) - 1);
    x >>= n;
    dec_renorm(x, in);
    return v;
}

static void dec_histogram(Histogram& h, uint64_t& x, const uint32_t*& in) {
    uint32_t left = kWindow, cum = 0;
    for (int i = 0; i < kNumSymbols - 1; ++i) {
        h.start[i] = cum;
        uint32_t f = 0;
        if (left && !dec_bits(x, 1, in)) {
            f = dec_bits(x, int(bit_width(left)), in);
            // bit_width(left) bits can hold more than left. The encoder never sends that; in a
            // corrupt stream it would wrap left through zero (and the next bit_width(left) would
            // be 32, a shift past the width of uint32_t in dec_bits).
            if (f > left) throw std::runtime_error("corrupt stream: bad histogram");
        }
        h.freq[i] = f;
        cum += f;
        left -= f;
    }
    h.start[kNumSymbols - 1] = cum;
    h.freq[kNumSymbols - 1] = left;
    for (int i = 0; i < 16; ++i) {
        const uint32_t b = i < kNumSymbols - 1 ? h.start[i + 1] : kWindow;
        h.bound[i] = uint16_t(b ^ 0x8000);
    }
}

// Decode one value (and, with SPLIT, its zU part). The symbol is found without a search loop:
// the slot r = x mod W is compared with all 16 bounds at once, and the symbol is the number of
// bounds <= r.
template <bool SPLIT>
static inline void dec_value(uint64_t& x, const Histogram& h, __m128i bound_lo, __m128i bound_hi,
                             const uint32_t*& in, uint16_t* dst, uint16_t* split) {
    const uint32_t r = uint32_t(x) & (kWindow - 1);
    const __m128i rv = _mm_set1_epi16(short(r ^ 0x8000));
    const __m128i gt = _mm_packs_epi16(_mm_cmpgt_epi16(bound_lo, rv), _mm_cmpgt_epi16(bound_hi, rv));
    const uint32_t s = 16 - __builtin_popcount(uint32_t(_mm_movemask_epi8(gt)));

    x = h.freq[s] * (x >> kWindowLog) + r - h.start[s];
    dec_renorm(x, in);

    uint32_t z = s;  // s = 0 -> z = 0, s = 1 -> z = 1
    if (s > 1) {
        const int n = int(s - 1);
        z = (1u << n) + dec_bits(x, n, in);
    }
    *dst = uint16_t(z);

    if (SPLIT) {  // truncated binary code of zU in [0, z], see enc_split
        const uint32_t m = z + 1;
        const int k = int(bit_width(m)) - 1;
        const uint32_t u = (2u << k) - m;
        const uint32_t prefix = uint32_t(x) & ((1u << k) - 1);  // x >= 2^31 holds k + 1 <= 10 bits
        const uint32_t is_long = prefix >= u;
        const uint32_t t = (prefix << 1) | (uint32_t(x >> k) & 1);
        *split = uint16_t(is_long ? t - u : prefix);
        x >>= k + int(is_long);
        dec_renorm(x, in);
    }
}

// ============================================================================================
// One plane: values <-> word stream
//
// Four interleaved states: value i of the plane goes to state A, B, C, D for i mod 4 = 0..3.
// W is a multiple of 4, so every window starts on A; the histogram goes through A just before
// the window's first value. With split != nullptr (chroma), split[i] in 0..z[i] goes with z[i].
// ============================================================================================

static std::vector<uint32_t> encode_plane(const uint16_t* zz, size_t n, const uint16_t* split) {
    const size_t num_windows = (n + kWindow - 1) / kWindow;

    // Output buffer, filled from the end. A value costs at most 34 bits (15 rANS + 9 mantissa +
    // 10 split), so two words per value is a safe upper bound. The buffer is not zeroed: pages
    // that are never written cost nothing.
    const size_t capacity = 2 * num_windows * kWindow + 16 * num_windows + 64;
    std::unique_ptr<uint32_t[]> buf(new uint32_t[capacity]);
    uint32_t* const end = buf.get() + capacity;
    uint32_t* out = end;

    uint64_t A = L, B = L, C = L, D = L;
    std::vector<uint8_t> sym(kWindow);
    std::vector<uint16_t> val(kWindow), spl(kWindow);

    for (size_t win = num_windows; win-- > 0;) {  // last window first
        // Values of this window; the last window is padded with zeros up to W.
        const size_t base = win * kWindow, count = std::min<size_t>(kWindow, n - base);
        for (size_t i = 0; i < count; ++i) {
            val[i] = zz[base + i];
            sym[i] = uint8_t(bit_width(val[i]));
            spl[i] = split ? split[base + i] : 0;
        }
        for (size_t i = count; i < kWindow; ++i) val[i] = sym[i] = spl[i] = 0;

        Histogram h{};
        for (size_t i = 0; i < kWindow; ++i) h.freq[sym[i]]++;
        for (int s = 0, c = 0; s < kNumSymbols; ++s) {
            h.start[s] = c;
            c += h.freq[s];
        }
        EncSymbol syms[kNumSymbols];
        for (int s = 0; s < kNumSymbols; ++s)
            if (h.freq[s]) enc_symbol_init(syms[s], h.start[s], h.freq[s]);

        if (split) {
            for (size_t i = kWindow; i > 0; i -= 4) {  // backwards: D, C, B, A
                enc_split(D, spl[i - 1], val[i - 1] + 1u, out);
                enc_value(D, syms, sym[i - 1], val[i - 1], out);
                enc_split(C, spl[i - 2], val[i - 2] + 1u, out);
                enc_value(C, syms, sym[i - 2], val[i - 2], out);
                enc_split(B, spl[i - 3], val[i - 3] + 1u, out);
                enc_value(B, syms, sym[i - 3], val[i - 3], out);
                enc_split(A, spl[i - 4], val[i - 4] + 1u, out);
                enc_value(A, syms, sym[i - 4], val[i - 4], out);
            }
        } else {
            for (size_t i = kWindow; i > 0; i -= 4) {
                enc_value(D, syms, sym[i - 1], val[i - 1], out);
                enc_value(C, syms, sym[i - 2], val[i - 2], out);
                enc_value(B, syms, sym[i - 3], val[i - 3], out);
                enc_value(A, syms, sym[i - 4], val[i - 4], out);
            }
        }
        enc_histogram(h, A, out);
    }

    // Final states, so that the decoder reads A, B, C, D (high word first).
    const uint64_t states[4] = {A, B, C, D};
    for (int i = 3; i >= 0; --i) {
        *--out = uint32_t(states[i]);
        *--out = uint32_t(states[i] >> 32);
    }
    if (out < buf.get()) std::abort();  // cannot happen, see the bound above
    return std::vector<uint32_t>(out, end);
}

// The most words the decoder can read inside one window: one per renormalisation, that is two per
// histogram entry, then up to three per value (symbol, mantissa bits, zU bits).
constexpr size_t kMaxWindowWords = 2 * (kNumSymbols - 1) + 3 * size_t(kWindow);

// zz (and split) must have room for n rounded up to a whole window: the last window decodes into
// the padding. The stream is in .. end; it must be followed by kMaxWindowWords spare words.
// A valid stream is read up to end exactly. A corrupt one can make renormalisation read on past
// end; the reads stay in the spare words for the rest of the window, and the check after the
// window stops the decoder there. So the inner loop needs no bounds check.
template <bool SPLIT>
static void decode_plane(const uint32_t* in, const uint32_t* end, size_t n, uint16_t* zz, uint16_t* split) {
    const size_t num_windows = (n + kWindow - 1) / kWindow;
    if (end - in < 8) throw std::runtime_error("corrupt stream: truncated");

    uint64_t st[4];
    for (auto& x : st) {
        x = (uint64_t(in[0]) << 32) | in[1];
        in += 2;
    }
    uint64_t A = st[0], B = st[1], C = st[2], D = st[3];

    Histogram h;
    for (size_t win = 0; win < num_windows; ++win) {
        dec_histogram(h, A, in);
        const __m128i bound_lo = _mm_load_si128((const __m128i*)h.bound);
        const __m128i bound_hi = _mm_load_si128((const __m128i*)(h.bound + 8));
        uint16_t* z = zz + win * kWindow;
        uint16_t* sp = SPLIT ? split + win * kWindow : nullptr;
        for (size_t i = 0; i < kWindow; i += 4) {
            dec_value<SPLIT>(A, h, bound_lo, bound_hi, in, z + i, sp + i);
            dec_value<SPLIT>(B, h, bound_lo, bound_hi, in, z + i + 1, sp + i + 1);
            dec_value<SPLIT>(C, h, bound_lo, bound_hi, in, z + i + 2, sp + i + 2);
            dec_value<SPLIT>(D, h, bound_lo, bound_hi, in, z + i + 3, sp + i + 3);
        }
        if (in > end) throw std::runtime_error("corrupt stream: read past its end");
    }
}

// ============================================================================================
// Tile order
//
// Tiles are visited in raster order, pixels in raster order inside a tile. All tiles of a tile
// row have the same height th, so the tile row starts at ty * kTile * width, and tile column x0
// of it at x0 * th. Row y of the image therefore lies in the stream as segments of up to kTile
// values, one per tile column.
// ============================================================================================

// Calls fn(x0, len, pos): pixels x0 .. x0 + len - 1 of image row y are the stream values
// pos .. pos + len - 1.
template <class F>
static inline void for_each_segment(int y, int width, int height, F fn) {
    const int ty = y / kTile, yy = y % kTile;
    const int th = std::min(kTile, height - ty * kTile);
    const size_t row0 = size_t(ty) * kTile * width;
    for (int x0 = 0; x0 < width; x0 += kTile) {
        const int tw = std::min(kTile, width - x0);
        fn(x0, tw, row0 + size_t(x0) * th + size_t(yy) * tw);
    }
}

// ============================================================================================
// Colour transform, one row at a time (SIMD, 16 pixels per block)
//
//   U = R - G,   V = B - G,   Y = G + ((U + V + 2) >> 2),   then V -= U >> 2
//
// Y is floor((R + 2G + B + 2) / 4), so it stays 0..255. The final step leaves V within -255..255:
// V - (U >> 2) <= 255 - G + ceil(G / 4) <= 255, and >= -G - ((255 - G) >> 2) >= -255.
//
// For rows of 16 pixels or more, the last block is shifted left to end exactly at the row end:
// it overlaps the previous block and recomputes a few pixels, but never reads or writes past
// the row.
// ============================================================================================

static void rct_row(const uint8_t* rgb, int width, int16_t* u, int16_t* v, int16_t* y) {
    if (width < 16) {
        for (int x = 0; x < width; ++x) {
            const int R = rgb[3 * x], G = rgb[3 * x + 1], B = rgb[3 * x + 2];
            const int U = R - G, V = B - G;
            u[x] = int16_t(U);
            v[x] = int16_t(V - (U >> 2));
            y[x] = int16_t(G + ((U + V + 2) >> 2));
        }
        return;
    }
    // The SIMD block gives U, V and Y0 = G + ((U + V) >> 2); finish the transform in place
    // (a separate pass over the row, so that overlapping tail blocks see untouched values).
    for (int x = 0; x < width; x += 16) {
        const int xs = std::min(x, width - 16);
        conv::convert_to_plannar_line_8to16_48(rgb + 3 * xs, u + xs, v + xs, y + xs);
    }
    for (int x = 0; x < width; ++x) {
        const int16_t s = int16_t(u[x] + v[x]);
        y[x] = int16_t(y[x] - (s >> 2) + ((s + 2) >> 2));  // round: (U + V) >> 2 -> (U + V + 2) >> 2
        v[x] = int16_t(v[x] - (u[x] >> 2));
    }
}

// pshufb masks that interleave 16 R, 16 G and 16 B bytes into 48 RGB bytes:
// kShuffle.m[block][channel] places the channel's bytes into output block 0, 1 or 2 (16 bytes each).
struct ShuffleMasks {
    alignas(16) uint8_t m[3][3][16];
};
static constexpr ShuffleMasks make_shuffle_masks() {
    ShuffleMasks s{};
    for (int block = 0; block < 3; ++block)
        for (int ch = 0; ch < 3; ++ch)
            for (int i = 0; i < 16; ++i) {
                const int j = 16 * block + i;  // output byte
                s.m[block][ch][i] = j % 3 == ch ? uint8_t(j / 3) : 0x80;
            }
    return s;
}
static constexpr ShuffleMasks kShuffle = make_shuffle_masks();

// Inverse RCT of 16 pixels: V += U >> 2, G = Y - ((U + V + 2) >> 2), R = U + G, B = V + G.
static inline void irct16(const int16_t* u, const int16_t* v, const int16_t* y, uint8_t* out) {
    const __m128i two = _mm_set1_epi16(2);
    const __m128i u0 = _mm_loadu_si128((const __m128i*)u), u1 = _mm_loadu_si128((const __m128i*)(u + 8));
    const __m128i y0 = _mm_loadu_si128((const __m128i*)y), y1 = _mm_loadu_si128((const __m128i*)(y + 8));
    const __m128i v0 = _mm_add_epi16(_mm_loadu_si128((const __m128i*)v), _mm_srai_epi16(u0, 2));
    const __m128i v1 = _mm_add_epi16(_mm_loadu_si128((const __m128i*)(v + 8)), _mm_srai_epi16(u1, 2));
    const __m128i g0 = _mm_sub_epi16(y0, _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(u0, v0), two), 2));
    const __m128i g1 = _mm_sub_epi16(y1, _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(u1, v1), two), 2));

    // Keep the low byte of each 16-bit lane (mod 256), then pack 2 x 8 lanes into 16 bytes.
    const __m128i ff = _mm_set1_epi16(255);
    auto pack = [&](__m128i lo, __m128i hi) {
        return _mm_packus_epi16(_mm_and_si128(lo, ff), _mm_and_si128(hi, ff));
    };
    const __m128i R = pack(_mm_add_epi16(u0, g0), _mm_add_epi16(u1, g1));
    const __m128i G = pack(g0, g1);
    const __m128i B = pack(_mm_add_epi16(v0, g0), _mm_add_epi16(v1, g1));

    for (int block = 0; block < 3; ++block) {
        const __m128i r = _mm_shuffle_epi8(R, _mm_load_si128((const __m128i*)kShuffle.m[block][0]));
        const __m128i g = _mm_shuffle_epi8(G, _mm_load_si128((const __m128i*)kShuffle.m[block][1]));
        const __m128i b = _mm_shuffle_epi8(B, _mm_load_si128((const __m128i*)kShuffle.m[block][2]));
        _mm_storeu_si128((__m128i*)(out + 16 * block), _mm_or_si128(_mm_or_si128(r, g), b));
    }
}

static void irct_row(const int16_t* u, const int16_t* v, const int16_t* y, int width, uint8_t* rgb) {
    if (width < 16) {
        for (int x = 0; x < width; ++x) {
            const int V = v[x] + (u[x] >> 2);
            const int g = y[x] - ((u[x] + V + 2) >> 2);
            rgb[3 * x] = uint8_t(u[x] + g);
            rgb[3 * x + 1] = uint8_t(g);
            rgb[3 * x + 2] = uint8_t(V + g);
        }
        return;
    }
    for (int x = 0; x < width; x += 16) {
        const int xs = std::min(x, width - 16);
        irct16(u + xs, v + xs, y + xs, rgb + 3 * xs);
    }
}

// ============================================================================================
// Prediction
//
// MED: with a = left, b = up, c = up-left, predict a + b - c clamped to [min(a, b), max(a, b)].
// Row 0 predicts from the left neighbour (0 for the first pixel); column 0 predicts from the
// pixel above. The residual wraps to 9 bits on U and V (their range is -255..255) and to 8 bits
// on Y, so the decoder reconstructs it with plain modular arithmetic.
// ============================================================================================

static inline int med(int a, int b, int c) {
    return std::clamp(a + b - c, std::min(a, b), std::max(a, b));
}

// Wrap a residual to 9 bits (NINE) or 8 bits, then zigzag: 0, -1, 1, -2, 2 ... -> 0, 1, 2, 3, 4 ...
// Branch-free and in 16-bit lanes, so that the row loop below vectorises.
template <bool NINE>
static inline uint16_t wrap_zigzag(int16_t e) {
    const int16_t r = NINE ? int16_t(int16_t(uint16_t(uint16_t(e) << 7)) >> 7)  // sign-extend from 9 bits
                           : int16_t(int8_t(e));                                 // sign-extend from 8 bits
    return uint16_t(uint16_t(uint16_t(r) << 1) ^ uint16_t(r >> 15));
}

// Encoder side: the whole row is known, so the loop has no carried dependency and the compiler
// vectorises it.
template <bool NINE>
static void predict_row(const int16_t* __restrict cur, const int16_t* __restrict up, bool first_row,
                        int width, uint16_t* __restrict z) {
    if (first_row) {
        z[0] = wrap_zigzag<NINE>(cur[0]);
        for (int x = 1; x < width; ++x) z[x] = wrap_zigzag<NINE>(int16_t(cur[x] - cur[x - 1]));
        return;
    }
    z[0] = wrap_zigzag<NINE>(int16_t(cur[0] - up[0]));
    for (int x = 1; x < width; ++x) {
        // MED written with ternaries on int16_t, which the compiler turns into SIMD min/max.
        const int16_t a = cur[x - 1], b = up[x], c = up[x - 1];
        const int16_t lo = a < b ? a : b, hi = a < b ? b : a;
        int16_t p = int16_t(a + b - c);
        p = p < lo ? lo : p;
        p = p > hi ? hi : p;
        z[x] = wrap_zigzag<NINE>(int16_t(cur[x] - p));
    }
}

// ============================================================================================
// Image
// ============================================================================================

struct Image {
    int width = 0, height = 0;
    UninitVector<uint8_t> rgb;  // interleaved, width * height * 3 bytes
};

static Image read_ppm(const char* path) {
    FILE* f = std::fopen(path, "rb");
    if (!f) throw std::runtime_error("cannot open input");
    // Next whitespace-separated header token, skipping # comments.
    auto token = [&]() {
        std::string s;
        int c;
        while ((c = std::fgetc(f)) != EOF) {
            if (c == '#') {
                while ((c = std::fgetc(f)) != '\n' && c != EOF) {}
                continue;
            }
            if (isspace(c)) {
                if (!s.empty()) break;
            } else {
                s += char(c);
            }
        }
        return s;
    };
    Image im;
    try {
        if (token() != "P6") throw std::runtime_error("only binary PPM (P6) is supported");
        im.width = std::stoi(token());
        im.height = std::stoi(token());
        if (std::stoi(token()) != 255) throw std::runtime_error("only maxval 255 is supported");
        im.rgb.resize(size_t(im.width) * im.height * 3);
        if (std::fread(im.rgb.data(), 1, im.rgb.size(), f) != im.rgb.size())
            throw std::runtime_error("truncated PPM");
    } catch (...) {
        std::fclose(f);
        throw;
    }
    std::fclose(f);
    return im;
}

// Run fn(i, worker) for i = 0 .. count - 1 on up to `threads` threads; each thread takes the next
// index. worker is 0 .. threads - 1 and no two threads share one.
// The first exception thrown is passed on to the caller.
template <class F>
static void parallel_for(int count, int threads, F fn) {
    threads = std::max(1, std::min(threads, count));
    if (threads == 1) {
        for (int i = 0; i < count; ++i) fn(i, 0);
        return;
    }
    std::atomic<int> next{0};
    std::exception_ptr error;
    std::mutex error_lock;
    auto worker = [&](int w) {
        for (int i; (i = next.fetch_add(1)) < count;) {
            try {
                fn(i, w);
            } catch (...) {
                std::lock_guard<std::mutex> g(error_lock);
                if (!error) error = std::current_exception();
            }
        }
    };
    std::vector<std::thread> pool;
    for (int t = 1; t < threads; ++t) pool.emplace_back(worker, t);
    worker(0);
    for (auto& t : pool) t.join();
    if (error) std::rethrow_exception(error);
}

static void put_u32(std::vector<uint8_t>& o, uint32_t v) {
    for (int k = 0; k < 4; ++k) o.push_back(uint8_t(v >> (8 * k)));
}

// ============================================================================================
// Compress
// ============================================================================================

// One band: rows y0 .. y0 + bh - 1 -> its chroma and luma streams.
static void compress_band(const Image& im, int y0, int bh, std::vector<uint32_t>& chroma,
                          std::vector<uint32_t>& luma) {
    const int width = im.width;
    const size_t n = size_t(width) * bh;

    // 1. RCT + prediction, row by row; the residuals of each row go straight to their places in
    //    tile order: S = zU + zV and zU for the chroma plane, zY for the luma plane.
    std::vector<uint16_t> S(n), zU(n), zY(n);
    std::vector<int16_t> rows[3][2];  // per plane: the current row and the one above
    for (auto& plane : rows)
        for (auto& r : plane) r.assign(width, 0);
    std::vector<uint16_t> zu(width), zv(width), zl(width);

    for (int y = 0; y < bh; ++y) {
        int16_t* cur[3];
        const int16_t* up[3];
        for (int c = 0; c < 3; ++c) {
            cur[c] = rows[c][y & 1].data();
            up[c] = rows[c][(y + 1) & 1].data();
        }
        rct_row(im.rgb.data() + size_t(y0 + y) * width * 3, width, cur[0], cur[1], cur[2]);
        predict_row<true>(cur[0], up[0], y == 0, width, zu.data());   // U, 9 bits
        predict_row<true>(cur[1], up[1], y == 0, width, zv.data());   // V, 9 bits
        predict_row<false>(cur[2], up[2], y == 0, width, zl.data());  // Y, 8 bits
        for_each_segment(y, width, bh, [&](int x0, int len, size_t pos) {
            for (int i = 0; i < len; ++i) S[pos + i] = uint16_t(zu[x0 + i] + zv[x0 + i]);
            std::memcpy(&zU[pos], &zu[x0], size_t(len) * 2);
            std::memcpy(&zY[pos], &zl[x0], size_t(len) * 2);
        });
    }

    // 2. Entropy-code the two planes.
    chroma = encode_plane(S.data(), n, zU.data());
    luma = encode_plane(zY.data(), n, nullptr);
}

std::vector<uint8_t> compress(const Image& im, int threads) {
    const int width = im.width, height = im.height;
    if (width < 1 || height < 1 || width > 65535 || height > 65535)
        throw std::runtime_error("image size must be 1..65535");
    const int band = band_rows(width);
    const int nb = (height + band - 1) / band;

    std::vector<std::vector<uint32_t>> streams(2 * size_t(nb));  // band b: chroma 2b, luma 2b + 1
    parallel_for(nb, threads, [&](int b, int) {
        const int y0 = b * band;
        compress_band(im, y0, std::min(band, height - y0), streams[2 * size_t(b)], streams[2 * size_t(b) + 1]);
    });

    // Header + index + streams.
    std::vector<uint8_t> out = {'L', 'R', 'N', '3',
                                uint8_t(width), uint8_t(width >> 8),
                                uint8_t(height), uint8_t(height >> 8),
                                uint8_t(band), uint8_t(band >> 8)};
    for (auto& s : streams) put_u32(out, uint32_t(s.size()));
    for (auto& s : streams) {
        const size_t at = out.size();
        out.resize(at + s.size() * 4);
        std::memcpy(out.data() + at, s.data(), s.size() * 4);
    }
    return out;
}

// ============================================================================================
// Decompress
// ============================================================================================

// One band: its chroma and luma streams -> rows y0 .. y0 + bh - 1 of im.rgb.
// ============================================================================================
// Decoder MED as a wave (from plt2 palic-2, PLN/PLR): the band is reconstructed in groups of 16 rows;
// lane k of a 16-wide vector is row y0 + k, and at step t lane k is at x = t - k (skew of 1 pixel per row:
// MED needs a, b, c only, all known one or two steps back). Residuals are skewed in and values out by
// 16 x 16 transposes. Same results as the row loop: band row 0 is predicted from the left (0 at x = 0),
// column 0 from above. NINE: U, V (int16, wrap to -256..255); else Y (& 255).
// ============================================================================================
#if defined(__clang__)
#define PALIC_WAVE 1
typedef int16_t v16s __attribute__((ext_vector_type(16)));
#define VSPL(T, x) ((T)(x))
#elif defined(__GNUC__) && __GNUC__ >= 12
#define PALIC_WAVE 1
typedef int16_t v16s __attribute__((vector_size(32)));
static inline v16s vspl_(int16_t e) { return v16s{e, e, e, e, e, e, e, e, e, e, e, e, e, e, e, e}; }
#define VSPL(T, x) (vspl_(int16_t(x)))
#endif
#if defined(PALIC_WAVE)
#define SV __builtin_shufflevector
static inline void tr16s(v16s* m) {
    for (int i = 0; i < 16; i++) if (!(i & 8)) { v16s a = m[i], b = m[i + 8];
        m[i] = SV(a, b, 0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23); m[i + 8] = SV(a, b, 8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31); }
    for (int i = 0; i < 16; i++) if (!(i & 4)) { v16s a = m[i], b = m[i + 4];
        m[i] = SV(a, b, 0, 1, 2, 3, 16, 17, 18, 19, 8, 9, 10, 11, 24, 25, 26, 27); m[i + 4] = SV(a, b, 4, 5, 6, 7, 20, 21, 22, 23, 12, 13, 14, 15, 28, 29, 30, 31); }
    for (int i = 0; i < 16; i++) if (!(i & 2)) { v16s a = m[i], b = m[i + 2];
        m[i] = SV(a, b, 0, 1, 16, 17, 4, 5, 20, 21, 8, 9, 24, 25, 12, 13, 28, 29); m[i + 2] = SV(a, b, 2, 3, 18, 19, 6, 7, 22, 23, 10, 11, 26, 27, 14, 15, 30, 31); }
    for (int i = 0; i < 16; i += 2) { v16s a = m[i], b = m[i + 1];
        m[i] = SV(a, b, 0, 16, 2, 18, 4, 20, 6, 22, 8, 24, 10, 26, 12, 28, 14, 30); m[i + 1] = SV(a, b, 1, 17, 3, 19, 5, 21, 7, 23, 9, 25, 11, 27, 13, 29, 15, 31); }
}
// img: tw x th, stride tw; z: residuals (zigzag) in raster order
// Eb, Ob: 16 rows of tw + 64 values; Tb: tw + 2 values. Contents on entry are arbitrary.
template <bool NINE>
static void recon_wave(int16_t* img, int tw, int th, const uint16_t* z, int16_t* Eb, int16_t* Ob, int16_t* Tb) {
    const int RS = tw + 64;   // padded rows [-32, tw + 32)
    std::memset(Eb, 0, size_t(RS) * 16 * 2);
    std::memset(Tb, 0, (size_t(tw) + 2) * 2);
    const v16s K = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, lane0 = K == 0;
    for (int y0 = 0; y0 < th; y0 += 16) {
        const int R = std::min(16, th - y0), steps = tw + R - 1;
        for (int k = 0; k < R; ++k) { const uint16_t* zr = z + size_t(y0 + k) * tw; int16_t* e = Eb + size_t(k) * RS + 32;
            for (int x = 0; x < tw; ++x) e[x] = int16_t(int(zr[x] >> 1) ^ -int(zr[x] & 1)); }
        for (int k = R; k < 16; ++k) std::fill(Eb + size_t(k) * RS, Eb + size_t(k + 1) * RS, int16_t(0));
        int16_t* Tp = Tb + 1;                                              // Tp[-1] = 0, Tp[tw] = 0
        if (y0) std::memcpy(Tp, img + size_t(y0 - 1) * tw, size_t(tw) * 2);
        const bool first = y0 == 0;
        v16s P1 = {}, P2 = {};
        for (int t0 = 0; t0 < steps; t0 += 16) {
            v16s m[16];
            for (int k = 0; k < 16; ++k) std::memcpy(&m[k], Eb + size_t(k) * RS + 32 + t0 - k, 32);
            tr16s(m);                                                             // m[j] = residuals of step t0 + j
            for (int j = 0; j < 16; ++j) {
                const int t = t0 + j, tb = std::min(t, tw), tc = std::min(t - 1, tw);
                v16s a = P1;
                v16s b = SV(P1, VSPL(v16s, Tp[tb]), 16, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14);
                v16s c = SV(P2, VSPL(v16s, Tp[tc]), 16, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14);
                if (first) { b = lane0 ? a : b; c = lane0 ? a : c; }               // band row 0: pred = left
                const v16s x0 = K == (int16_t)t; a = x0 ? b : a; c = x0 ? b : c;  // x = 0: pred = up
                const v16s mn = a < b ? a : b, mx = a < b ? b : a; v16s p = a + b - c; p = p < mn ? mn : p; p = p > mx ? mx : p;
                v16s v = p + m[j];
                if (NINE) v = ((v + (int16_t)256) & (int16_t)511) - (int16_t)256;
                else v = v & (int16_t)255;
                P2 = P1; P1 = v; m[j] = v;
            }
            tr16s(m);                                                             // m[k] = row k at x = t0 - k ..
            for (int k = 0; k < 16; ++k) std::memcpy(Ob + size_t(k) * RS + 32 + t0 - k, &m[k], 32);
        }
        for (int k = 0; k < R; ++k) std::memcpy(img + size_t(y0 + k) * tw, Ob + size_t(k) * RS + 32, size_t(tw) * 2);
    }
}
#undef SV
#endif

// Everything one worker needs for one band, carved out of its arena.
struct BandScratch {
    uint32_t *chroma, *luma;  // copies of the two streams, each followed by kMaxWindowWords zero words
    uint16_t *S, *zU, *zY;    // decoded planes in tile order, padded by one window
#if defined(PALIC_WAVE)
    uint16_t *ru, *rv, *rl;   // residuals in raster order
    int16_t *pu, *pv, *pl;    // reconstructed planes
    int16_t *Eb, *Ob, *Tb;    // recon_wave
#else
    int16_t* rows[3][2];      // per plane: the current row and the one above
    uint16_t *zu, *zv, *zl;   // one row of residuals
#endif

    BandScratch(Carver& c, int width, int bh, size_t chroma_len, size_t luma_len) {
        const size_t n = size_t(width) * bh;
        chroma = c.take<uint32_t>(chroma_len + kMaxWindowWords);
        luma = c.take<uint32_t>(luma_len + kMaxWindowWords);
        for (uint16_t** p : {&S, &zU, &zY}) *p = c.take<uint16_t>(n + kWindow);
#if defined(PALIC_WAVE)
        for (uint16_t** p : {&ru, &rv, &rl}) *p = c.take<uint16_t>(n);
        for (int16_t** p : {&pu, &pv, &pl}) *p = c.take<int16_t>(n);
        Eb = c.take<int16_t>(size_t(width + 64) * 16);
        Ob = c.take<int16_t>(size_t(width + 64) * 16);
        Tb = c.take<int16_t>(size_t(width) + 2);
#else
        for (auto& plane : rows)
            for (auto& r : plane) r = c.take<int16_t>(size_t(width) + 16);
        for (uint16_t** p : {&zu, &zv, &zl}) *p = c.take<uint16_t>(width);
#endif
    }
};

// A stream as it lies in the input.
struct Stream {
    const uint8_t* data;
    size_t len;  // words
};

static void load_stream(uint32_t* dst, const Stream& s) {
    std::memcpy(dst, s.data, s.len * 4);
    std::memset(dst + s.len, 0, kMaxWindowWords * 4);
}

static void decompress_band(const Stream& chroma, const Stream& luma, int width, int y0, int bh, uint8_t* out,
                            RawArena& arena) {
    Carver measure(nullptr);
    BandScratch(measure, width, bh, chroma.len, luma.len);
    uint8_t* base = arena.reserve(measure.used());
#if defined(PALIC_POISON)  // test hook: nothing may depend on what the arena held before
    Carver(base).take<uint8_t>(measure.used() - kRedZone);
    std::memset(base, 0xAB, measure.used() - kRedZone);
#endif
    Carver carve(base);
    const BandScratch m(carve, width, bh, chroma.len, luma.len);
    const size_t n = size_t(width) * bh;

    // 1. Entropy-decode the two planes (tile order, room for the padded last window).
    load_stream(m.chroma, chroma);
    load_stream(m.luma, luma);
    const uint16_t *S = m.S, *zU = m.zU, *zY = m.zY;
    decode_plane<true>(m.chroma, m.chroma + chroma.len, n, m.S, m.zU);
    decode_plane<false>(m.luma, m.luma + luma.len, n, m.zY, nullptr);

#if defined(PALIC_WAVE)
    // 2. Residuals from tile order to raster order, then MED as a wave per plane, then the inverse RCT by rows.
    uint16_t *ru = m.ru, *rv = m.rv, *rl = m.rl;
    for (int y = 0; y < bh; ++y)
        for_each_segment(y, width, bh, [&](int x0, int len, size_t pos) {
            const size_t o = size_t(y) * width + x0;
            for (int i = 0; i < len; ++i) { ru[o + i] = zU[pos + i]; rv[o + i] = uint16_t(S[pos + i] - zU[pos + i]); }
            std::memcpy(&rl[o], &zY[pos], size_t(len) * 2);
        });
    int16_t *pu = m.pu, *pv = m.pv, *pl = m.pl;
    recon_wave<true>(pu, width, bh, ru, m.Eb, m.Ob, m.Tb);
    recon_wave<true>(pv, width, bh, rv, m.Eb, m.Ob, m.Tb);
    recon_wave<false>(pl, width, bh, rl, m.Eb, m.Ob, m.Tb);
    for (int y = 0; y < bh; ++y) {
        const size_t o = size_t(y) * width;
        irct_row(pu + o, pv + o, pl + o, width, out + size_t(y0 + y) * width * 3);
    }
}
#else
    // 2. Undo the prediction and the RCT, row by row. Along a row every pixel needs its left
    //    neighbour, so each plane is a serial chain; the three planes run in the same loop to
    //    keep three independent chains in flight.
    for (auto& plane : m.rows)
        for (int16_t* r : plane) std::memset(r, 0, (size_t(width) + 16) * 2);
    uint16_t *zu = m.zu, *zv = m.zv, *zl = m.zl;

    auto unzigzag = [](uint16_t q) { return int(q >> 1) ^ -int(q & 1); };
    auto wrap9 = [](int v) { return int16_t(((v + 256) & 511) - 256); };  // to -256..255
    auto wrap8 = [](int v) { return v & 255; };                          // to 0..255

    for (int y = 0; y < bh; ++y) {
        // This row's residuals, gathered from tile order.
        for_each_segment(y, width, bh, [&](int x0, int len, size_t pos) {
            for (int i = 0; i < len; ++i) {
                zu[x0 + i] = zU[pos + i];
                zv[x0 + i] = uint16_t(S[pos + i] - zU[pos + i]);
            }
            std::memcpy(&zl[x0], &zY[pos], size_t(len) * 2);
        });

        int16_t* u = m.rows[0][y & 1];
        int16_t* v = m.rows[1][y & 1];
        int16_t* l = m.rows[2][y & 1];  // luma (Y)
        const int16_t* u_up = m.rows[0][(y + 1) & 1];
        const int16_t* v_up = m.rows[1][(y + 1) & 1];
        const int16_t* l_up = m.rows[2][(y + 1) & 1];

        // Column 0: predicted from the pixel above (0 on the band's first row).
        int a0, a1, a2;  // the left neighbours of the next pixel
        if (y == 0) {
            a0 = wrap9(unzigzag(zu[0]));
            a1 = wrap9(unzigzag(zv[0]));
            a2 = wrap8(unzigzag(zl[0]));
        } else {
            a0 = wrap9(u_up[0] + unzigzag(zu[0]));
            a1 = wrap9(v_up[0] + unzigzag(zv[0]));
            a2 = wrap8(l_up[0] + unzigzag(zl[0]));
        }
        u[0] = int16_t(a0);
        v[0] = int16_t(a1);
        l[0] = int16_t(a2);

        if (y == 0) {  // the band's first row: predicted from the left
            for (int x = 1; x < width; ++x) {
                a0 = wrap9(a0 + unzigzag(zu[x]));
                a1 = wrap9(a1 + unzigzag(zv[x]));
                a2 = wrap8(a2 + unzigzag(zl[x]));
                u[x] = int16_t(a0);
                v[x] = int16_t(a1);
                l[x] = int16_t(a2);
            }
        } else {
            for (int x = 1; x < width; ++x) {
                a0 = wrap9(med(a0, u_up[x], u_up[x - 1]) + unzigzag(zu[x]));
                a1 = wrap9(med(a1, v_up[x], v_up[x - 1]) + unzigzag(zv[x]));
                a2 = wrap8(med(a2, l_up[x], l_up[x - 1]) + unzigzag(zl[x]));
                u[x] = int16_t(a0);
                v[x] = int16_t(a1);
                l[x] = int16_t(a2);
            }
        }
        irct_row(u, v, l, width, out + size_t(y0 + y) * width * 3);
    }
}
#endif

// Decoder context: owns one scratch arena per worker and keeps them between calls, so a caller that
// decodes many images allocates only when an image needs more than any before it. One context must
// not be used from two threads at once.
class Decoder {
public:
    struct Size {
        int width, height;
        int band;       // rows per band
        size_t header;  // bytes before the stream index
        int bands() const { return (height + band - 1) / band; }
        size_t bytes() const { return size_t(width) * height * 3; }
    };

    static Size size_of(const uint8_t* d, size_t size) {
        const bool v3 = size >= 10 && std::memcmp(d, "LRN3", 4) == 0;
        if (!v3 && !(size >= 8 && std::memcmp(d, "LRN2", 4) == 0)) throw std::runtime_error("not a PALIC file");
        const Size s{d[4] | d[5] << 8, d[6] | d[7] << 8, v3 ? d[8] | d[9] << 8 : kLrn2Band, v3 ? size_t(10) : size_t(8)};
        if (s.width < 1 || s.height < 1) throw std::runtime_error("bad image size");
        if (s.band < kTile || s.band % kTile != 0) throw std::runtime_error("bad band height");
        return s;
    }

    // out: size_of(d, size).bytes() of interleaved RGB.
    void decode_into(const uint8_t* d, size_t size, uint8_t* out, size_t out_cap, int threads = 1) {
        const Size im = parse(d, size);
        if (out_cap < im.bytes()) throw std::runtime_error("output buffer too small");
        run(im, out, threads);
    }

    Image decode(const std::vector<uint8_t>& d, int threads = 1) {
        const Size s = parse(d.data(), d.size());  // the whole index is checked before the image is allocated
        Image im;
        im.width = s.width, im.height = s.height;
        im.rgb.resize(s.bytes());
        run(s, im.rgb.data(), threads);
        return im;
    }

    // Give the scratch memory back to the system.
    void release() noexcept { arenas_.clear(); }

private:
    Size parse(const uint8_t* d, size_t size) {
        const Size im = size_of(d, size);
        const size_t ns = 2 * size_t(im.bands());  // streams
        if (size < im.header + 4 * ns) throw std::runtime_error("truncated file");
        streams_.resize(ns);
        size_t at = im.header + 4 * ns;
        for (size_t i = 0; i < ns; ++i) {
            const uint8_t* p = d + im.header + 4 * i;
            const size_t len = p[0] | p[1] << 8 | p[2] << 16 | size_t(p[3]) << 24;
            if (len > (size - at) / 4) throw std::runtime_error("truncated file");
            if (len < 8) throw std::runtime_error("corrupt stream: truncated");  // four states, before any allocation
            streams_[i] = {d + at, len};
            at += len * 4;
        }
        return im;
    }

    void run(const Size& im, uint8_t* out, int threads) {
        const int nb = im.bands();
        const size_t workers = size_t(std::max(1, std::min(threads, nb)));
        while (arenas_.size() < workers) arenas_.emplace_back(new RawArena);

        // Size every arena for the largest band up front: any worker may get any band.
        size_t need = 0;
        for (int b = 0; b < nb; ++b) {
            Carver c(nullptr);
            BandScratch(c, im.width, std::min(im.band, im.height - b * im.band), streams_[2 * size_t(b)].len,
                        streams_[2 * size_t(b) + 1].len);
            need = std::max(need, c.used());
        }
        for (size_t w = 0; w < workers; ++w) arenas_[w]->reserve(need);

        parallel_for(nb, threads, [&](int b, int w) {
            const int y0 = b * im.band;
            decompress_band(streams_[2 * size_t(b)], streams_[2 * size_t(b) + 1], im.width, y0,
                            std::min(im.band, im.height - y0), out, *arenas_[size_t(w)]);
        });
    }

    std::vector<std::unique_ptr<RawArena>> arenas_;
    std::vector<Stream> streams_;
};

Image decompress(const std::vector<uint8_t>& d, int threads) { return Decoder().decode(d, threads); }

}  // namespace palic

// ============================================================================================
// Command line
// ============================================================================================

static std::vector<uint8_t> read_file(const char* path) {
    FILE* f = std::fopen(path, "rb");
    if (!f) throw std::runtime_error("cannot open input");
    std::vector<uint8_t> v;
    uint8_t buf[1 << 16];
    size_t k;
    while ((k = std::fread(buf, 1, sizeof buf, f)) > 0) v.insert(v.end(), buf, buf + k);
    std::fclose(f);
    return v;
}

template <class Bytes>
static void write_file(const char* path, const std::string& header, const Bytes& data) {
    FILE* f = std::fopen(path, "wb");
    if (!f) throw std::runtime_error("cannot open output");
    const bool ok = std::fwrite(header.data(), 1, header.size(), f) == header.size() &&
                    std::fwrite(data.data(), 1, data.size(), f) == data.size();
    if (std::fclose(f) != 0 || !ok) throw std::runtime_error("write failed");
}

// Compress and decompress every file (best of 3 runs), verify the round trip, print bpp and MB/s.
static int bench(const std::vector<const char*>& files, int threads) {
    using clock = std::chrono::steady_clock;
    double total_enc = 0, total_dec = 0;
    size_t total_px = 0, total_bytes = 0;
    bool all_ok = true;
    for (const char* fn : files) {
        const palic::Image im = palic::read_ppm(fn);
        double best_enc = 1e9, best_dec = 1e9;
        std::vector<uint8_t> packed;
        palic::Image back;
        for (int k = 0; k < 3; ++k) {
            const auto t0 = clock::now();
            packed = palic::compress(im, threads);
            const auto t1 = clock::now();
            back = palic::decompress(packed, threads);
            const auto t2 = clock::now();
            best_enc = std::min(best_enc, std::chrono::duration<double>(t1 - t0).count());
            best_dec = std::min(best_dec, std::chrono::duration<double>(t2 - t1).count());
        }
        const bool ok = back.rgb == im.rgb;
        const size_t px = size_t(im.width) * im.height;
        all_ok &= ok;
        total_px += px;
        total_bytes += packed.size();
        total_enc += best_enc;
        total_dec += best_dec;
        std::printf("%-28s %5dx%-5d %9zu B %7.4f bpp  enc %6.1f dec %6.1f MB/s %s\n", fn, im.width,
                    im.height, packed.size(), 8.0 * packed.size() / px, 3e-6 * px / best_enc,
                    3e-6 * px / best_dec, ok ? "ok" : "FAIL");
    }
    std::printf("TOTAL %zu files  %.4f bpp  enc %.1f  dec %.1f MB/s (RGB)  t=%d  %s\n", files.size(),
                8.0 * total_bytes / total_px, 3e-6 * total_px / total_enc, 3e-6 * total_px / total_dec,
                threads, all_ok ? "all ok" : "FAIL");
    return all_ok ? 0 : 3;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr,
                     "usage: palic c in.ppm out.lrn [-t N]\n"
                     "       palic d in.lrn out.ppm [-t N]\n"
                     "       palic bench [-t N] a.ppm b.ppm ...\n"
                     "       -t N: N threads over bands (default 1)\n");
        return 1;
    }
    const std::string mode = argv[1];
    int threads = 1;
    std::vector<const char*> files;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-t" && i + 1 < argc)
            threads = std::atoi(argv[++i]);
        else
            files.push_back(argv[i]);
    }

    try {
        if (mode == "c" && files.size() == 2) {
            write_file(files[1], "", palic::compress(palic::read_ppm(files[0]), threads));
            return 0;
        }
        if (mode == "d" && files.size() == 2) {
            const palic::Image im = palic::decompress(read_file(files[0]), threads);
            write_file(files[1], "P6\n" + std::to_string(im.width) + " " + std::to_string(im.height) + "\n255\n",
                       im.rgb);
            return 0;
        }
        if (mode == "bench" && !files.empty()) return bench(files, threads);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
    std::fprintf(stderr, "bad arguments\n");
    return 1;
}
