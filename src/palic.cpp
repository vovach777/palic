// PALIC — a small, fast lossless image codec for 8-bit RGB images (PPM P6).
//
// Pipeline (each of the three planes is coded independently):
//
//   RGB --> reversible colour transform (RCT):  U = R - G,  V = B - G,  Y = G + ((U + V) >> 2)
//       --> MED prediction (the LOCO-I / JPEG-LS median edge detector), residual wrapped
//           to 9 bits for U and V and to 8 bits for Y, then zigzag-mapped to an unsigned value z
//       --> z is split into a symbol and raw mantissa bits:
//               symbol   s = bit width of z (0..9)
//               mantissa     the s-1 bits of z below its leading one (none for s <= 1)
//       --> the symbols are coded with 4-way interleaved rANS (64-bit state, 32-bit words);
//           the mantissa bits are pushed into the same rANS state as raw bits.
//
// Modelling is semi-static: the plane is cut into windows of W = 2^w symbols, and each window
// carries its own histogram (quantised so that the frequencies add up to exactly W). The
// histogram follows the image: screenshots get windows full of zeros, photos get smooth noise.
//
// File format "LRN1" (all integers little-endian):
//
//   offset  size  field
//   0       4     magic "LRN1"
//   4       2     width
//   6       2     height
//   8       1     w, log2 of the window size (12..15)
//   9       3x4   number of 32-bit words in each plane stream (U, V, Y)
//   21      ...   the three plane streams, one after another
//
// A plane stream holds the four final rANS states (high word first), then the words the
// encoder emitted, in decoding order. Each window starts with its histogram, followed by its
// symbols. The histogram is coded through state A, the symbols round-robin through A, B, C, D.
//
// Usage:
//   palic c in.ppm out.lrn [-w 12..15] [-t 1|3]    compress
//   palic d in.lrn out.ppm [-t 1|3]                decompress
//   palic bench [-w N] [-t T] a.ppm b.ppm ...      compress + decompress + verify, print bpp and MB/s
//
// -t 3 codes the three planes on three threads.

#include <smmintrin.h>  // SSE4.1

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "rgb.hpp"  // conv::convert_to_plannar_line_8to16_48: 16 RGB pixels -> U, V, Y (SIMD)

namespace palic {

// Number of symbols: the residual wraps to 9 bits, so z < 512 and its bit width is 0..9.
constexpr int kNumSymbols = 10;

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
// The encoder runs backwards (last symbol first), so the decoder can read forwards. Emitted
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
    uint32_t cmpl;   // 2^w - freq
    int shift;
};

static void enc_symbol_init(EncSymbol& s, uint32_t start, uint32_t freq, int w) {
    s.x_max = (uint64_t(freq) << (63 - w));
    s.cmpl = (1u << w) - freq;
    if (freq < 2) {
        // freq == 1: x / 1 = x; rcp = 2^64 - 1 with shift 0 gives mulhi = x - 1, the bias fixes it.
        s.rcp = ~uint64_t(0);
        s.shift = 0;
        s.bias = start + (1u << w) - 1;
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
    x = x + e.bias + q * e.cmpl;                       // x = (x / freq) * 2^w + x % freq + start
}

// ============================================================================================
// Window histogram
//
// The frequencies of one window add up to W = 2^w. Each frequency is sent as a 1-bit flag
// "is zero" followed, if non-zero, by the value in just enough bits to hold what is left of W.
// The list stops as soon as nothing is left; the last symbol (9) takes the remainder and is
// never sent.
// ============================================================================================

struct Histogram {
    uint32_t start[kNumSymbols + 1];  // cumulative frequencies
    uint32_t freq[kNumSymbols];
    // Decoder only: the upper bound of each symbol's slot, start[s + 1], for symbols 0..8,
    // then W. Stored XOR 0x8000 so that a signed 16-bit SIMD compare acts as an unsigned one.
    alignas(16) uint16_t bound[16];
};

// Written backwards, through state A, after the window's symbols.
static void enc_histogram(const Histogram& h, int w, uint64_t& x, uint32_t*& out) {
    const uint32_t W = 1u << w;
    int m = 0;  // number of entries sent: up to the first one whose start reaches W
    while (m < kNumSymbols - 1 && h.start[m] < W) ++m;
    for (int i = m - 1; i >= 0; --i) {
        const uint32_t f = h.freq[i];
        const uint32_t left = W - h.start[i];  // what is left of W before this entry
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

static void dec_histogram(Histogram& h, int w, uint64_t& x, const uint32_t*& in) {
    const uint32_t W = 1u << w;
    uint32_t left = W, cum = 0;
    for (int i = 0; i < kNumSymbols - 1; ++i) {
        h.start[i] = cum;
        uint32_t f = 0;
        if (left && !dec_bits(x, 1, in)) f = dec_bits(x, int(bit_width(left)), in);
        h.freq[i] = f;
        cum += f;
        left -= f;
    }
    h.start[kNumSymbols - 1] = cum;
    h.freq[kNumSymbols - 1] = left;
    for (int i = 0; i < 16; ++i) {
        const uint32_t b = i < kNumSymbols - 1 ? h.start[i + 1] : W;
        h.bound[i] = uint16_t(b ^ 0x8000);
    }
}

// Decode one value. The symbol is found without a search loop: the slot r = x mod W is compared
// with all 16 bounds at once, and the symbol is the number of bounds <= r.
static inline void dec_value(uint64_t& x, const Histogram& h, __m128i bound_lo, __m128i bound_hi,
                             int w, const uint32_t*& in, uint16_t* dst) {
    const uint32_t r = uint32_t(x) & ((1u << w) - 1);
    const __m128i rv = _mm_set1_epi16(short(r ^ 0x8000));
    const __m128i gt = _mm_packs_epi16(_mm_cmpgt_epi16(bound_lo, rv), _mm_cmpgt_epi16(bound_hi, rv));
    const uint32_t s = 16 - __builtin_popcount(uint32_t(_mm_movemask_epi8(gt)));

    x = h.freq[s] * (x >> w) + r - h.start[s];
    dec_renorm(x, in);

    uint32_t z = s;  // s = 0 -> z = 0, s = 1 -> z = 1
    if (s > 1) {
        const int n = int(s - 1);
        z = (1u << n) + dec_bits(x, n, in);
    }
    *dst = uint16_t(z);
}

// ============================================================================================
// One plane: zigzag values <-> word stream
//
// Four interleaved states: value i of the plane goes to state A, B, C, D for i mod 4 = 0..3.
// W is a multiple of 4, so every window starts on A; the histogram goes through A just before
// the window's first value.
// ============================================================================================

static std::vector<uint32_t> encode_plane(const std::vector<uint16_t>& zz, int w) {
    const size_t W = size_t(1) << w, n = zz.size(), num_windows = (n + W - 1) / W;

    // Output buffer, filled from the end. A value costs at most 23 bits (8 raw + 15 rANS), so one
    // word per value is a safe upper bound with > 30% to spare. The buffer is not zeroed: pages
    // that are never written cost nothing.
    const size_t capacity = num_windows * W + 16 * num_windows + 64;
    std::unique_ptr<uint32_t[]> buf(new uint32_t[capacity]);
    uint32_t* const end = buf.get() + capacity;
    uint32_t* out = end;

    uint64_t A = L, B = L, C = L, D = L;
    std::vector<uint8_t> sym(W);
    std::vector<uint16_t> val(W);

    for (size_t win = num_windows; win-- > 0;) {  // last window first
        // Symbols of this window; the last window is padded with zeros up to W.
        const size_t base = win * W, count = std::min(W, n - base);
        for (size_t i = 0; i < count; ++i) {
            val[i] = zz[base + i];
            sym[i] = uint8_t(bit_width(val[i]));
        }
        for (size_t i = count; i < W; ++i) val[i] = sym[i] = 0;

        Histogram h{};
        for (size_t i = 0; i < W; ++i) h.freq[sym[i]]++;
        for (int s = 0, c = 0; s < kNumSymbols; ++s) {
            h.start[s] = c;
            c += h.freq[s];
        }
        EncSymbol syms[kNumSymbols];
        for (int s = 0; s < kNumSymbols; ++s)
            if (h.freq[s]) enc_symbol_init(syms[s], h.start[s], h.freq[s], w);

        for (size_t i = W; i > 0; i -= 4) {  // backwards: D, C, B, A
            enc_value(D, syms, sym[i - 1], val[i - 1], out);
            enc_value(C, syms, sym[i - 2], val[i - 2], out);
            enc_value(B, syms, sym[i - 3], val[i - 3], out);
            enc_value(A, syms, sym[i - 4], val[i - 4], out);
        }
        enc_histogram(h, w, A, out);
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

// zz must have room for n rounded up to a whole window: the last window decodes into the padding.
// The stream must be followed by a few spare words: renormalisation may read past its end.
static void decode_plane(const uint32_t* in, size_t n, int w, uint16_t* zz) {
    const size_t W = size_t(1) << w, num_windows = (n + W - 1) / W;

    uint64_t st[4];
    for (auto& x : st) {
        x = (uint64_t(in[0]) << 32) | in[1];
        in += 2;
    }
    uint64_t A = st[0], B = st[1], C = st[2], D = st[3];

    Histogram h;
    for (size_t win = 0; win < num_windows; ++win) {
        dec_histogram(h, w, A, in);
        const __m128i bound_lo = _mm_load_si128((const __m128i*)h.bound);
        const __m128i bound_hi = _mm_load_si128((const __m128i*)(h.bound + 8));
        uint16_t* z = zz + win * W;
        for (size_t i = 0; i < W; i += 4) {
            dec_value(A, h, bound_lo, bound_hi, w, in, z + i);
            dec_value(B, h, bound_lo, bound_hi, w, in, z + i + 1);
            dec_value(C, h, bound_lo, bound_hi, w, in, z + i + 2);
            dec_value(D, h, bound_lo, bound_hi, w, in, z + i + 3);
        }
    }
}

// ============================================================================================
// Colour transform, one row at a time (SIMD, 16 pixels per block)
//
// For rows of 16 pixels or more, the last block is shifted left to end exactly at the row end:
// it overlaps the previous block and recomputes a few pixels, but never reads or writes past
// the row.
// ============================================================================================

static void rct_row(const uint8_t* rgb, int width, int16_t* u, int16_t* v, int16_t* y) {
    if (width < 16) {
        for (int x = 0; x < width; ++x) {
            const int R = rgb[3 * x], G = rgb[3 * x + 1], B = rgb[3 * x + 2];
            u[x] = int16_t(R - G);
            v[x] = int16_t(B - G);
            y[x] = int16_t(G + ((R - G + B - G) >> 2));
        }
        return;
    }
    for (int x = 0; x < width; x += 16) {
        const int xs = std::min(x, width - 16);
        conv::convert_to_plannar_line_8to16_48(rgb + 3 * xs, u + xs, v + xs, y + xs);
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

// Inverse RCT of 16 pixels: G = Y - ((U + V) >> 2), R = U + G, B = V + G.
static inline void irct16(const int16_t* u, const int16_t* v, const int16_t* y, uint8_t* out) {
    const __m128i u0 = _mm_loadu_si128((const __m128i*)u), u1 = _mm_loadu_si128((const __m128i*)(u + 8));
    const __m128i v0 = _mm_loadu_si128((const __m128i*)v), v1 = _mm_loadu_si128((const __m128i*)(v + 8));
    const __m128i y0 = _mm_loadu_si128((const __m128i*)y), y1 = _mm_loadu_si128((const __m128i*)(y + 8));
    const __m128i g0 = _mm_sub_epi16(y0, _mm_srai_epi16(_mm_add_epi16(u0, v0), 2));
    const __m128i g1 = _mm_sub_epi16(y1, _mm_srai_epi16(_mm_add_epi16(u1, v1), 2));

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
            const int g = y[x] - ((u[x] + v[x]) >> 2);
            rgb[3 * x] = uint8_t(u[x] + g);
            rgb[3 * x + 1] = uint8_t(g);
            rgb[3 * x + 2] = uint8_t(v[x] + g);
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
    std::vector<uint8_t> rgb;  // interleaved, width * height * 3 bytes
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

// Run fn(0), fn(1), fn(2), on three threads if threads >= 3.
template <class F>
static void for_each_plane(int threads, F fn) {
    if (threads >= 3) {
        std::thread t[3];
        for (int c = 0; c < 3; ++c) t[c] = std::thread(fn, c);
        for (auto& th : t) th.join();
    } else {
        for (int c = 0; c < 3; ++c) fn(c);
    }
}

static void put_u32(std::vector<uint8_t>& o, uint32_t v) {
    for (int k = 0; k < 4; ++k) o.push_back(uint8_t(v >> (8 * k)));
}

// ============================================================================================
// Compress
// ============================================================================================

std::vector<uint8_t> compress(const Image& im, int w, int threads) {
    const int width = im.width, height = im.height;
    if (width < 1 || height < 1 || width > 65535 || height > 65535)
        throw std::runtime_error("image size must be 1..65535");
    const size_t n = size_t(width) * height;

    // 1. RCT + prediction for the whole image -> three planes of zigzag residuals.
    //    Two rows of each plane are kept: the current one and the one above.
    std::vector<uint16_t> zz[3];
    for (auto& z : zz) z.resize(n);
    std::vector<int16_t> rows[3][2];
    for (auto& plane : rows)
        for (auto& r : plane) r.assign(width, 0);

    for (int y = 0; y < height; ++y) {
        int16_t* cur[3];
        const int16_t* up[3];
        for (int c = 0; c < 3; ++c) {
            cur[c] = rows[c][y & 1].data();
            up[c] = rows[c][(y + 1) & 1].data();
        }
        rct_row(im.rgb.data() + size_t(y) * width * 3, width, cur[0], cur[1], cur[2]);
        const size_t at = size_t(y) * width;
        predict_row<true>(cur[0], up[0], y == 0, width, zz[0].data() + at);   // U, 9 bits
        predict_row<true>(cur[1], up[1], y == 0, width, zz[1].data() + at);   // V, 9 bits
        predict_row<false>(cur[2], up[2], y == 0, width, zz[2].data() + at);  // Y, 8 bits
    }

    // 2. Entropy-code each plane.
    std::vector<uint32_t> streams[3];
    for_each_plane(threads, [&](int c) { streams[c] = encode_plane(zz[c], w); });

    // 3. Header + streams.
    std::vector<uint8_t> out = {'L', 'R', 'N', '1',
                                uint8_t(width), uint8_t(width >> 8),
                                uint8_t(height), uint8_t(height >> 8),
                                uint8_t(w)};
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

Image decompress(const std::vector<uint8_t>& d, int threads) {
    constexpr size_t kHeaderSize = 21;
    if (d.size() < kHeaderSize || std::memcmp(d.data(), "LRN1", 4) != 0)
        throw std::runtime_error("not an LRN1 file");

    Image im;
    im.width = d[4] | d[5] << 8;
    im.height = d[6] | d[7] << 8;
    const int w = d[8];
    if (w < 12 || w > 15) throw std::runtime_error("bad window size");
    const int width = im.width, height = im.height;
    const size_t n = size_t(width) * height;

    // 1. Split the streams. Each gets 8 spare zero words: the decoder renormalises ahead.
    size_t len[3], at = kHeaderSize;
    for (int c = 0; c < 3; ++c) {
        const uint8_t* p = d.data() + 9 + 4 * c;
        len[c] = p[0] | p[1] << 8 | p[2] << 16 | size_t(p[3]) << 24;
    }
    std::vector<uint32_t> streams[3];
    std::vector<uint16_t> zz[3];
    for (int c = 0; c < 3; ++c) {
        if (len[c] > (d.size() - at) / 4) throw std::runtime_error("truncated file");
        streams[c].assign(len[c] + 8, 0);
        std::memcpy(streams[c].data(), d.data() + at, len[c] * 4);
        at += len[c] * 4;
        zz[c].resize(n + (size_t(1) << w));  // room for the padded last window
    }

    // 2. Entropy-decode each plane.
    for_each_plane(threads, [&](int c) { decode_plane(streams[c].data(), n, w, zz[c].data()); });

    // 3. Undo the prediction and the RCT, row by row. Along a row every pixel needs its left
    //    neighbour, so each plane is a serial chain; the three planes run in the same loop to
    //    keep three independent chains in flight.
    im.rgb.resize(n * 3 + 48);  // spare bytes, trimmed below
    std::vector<int16_t> rows[3][2];
    for (auto& plane : rows)
        for (auto& r : plane) r.assign(width + 16, 0);

    auto unzigzag = [](uint16_t q) { return int(q >> 1) ^ -int(q & 1); };
    auto wrap9 = [](int v) { return int16_t(((v + 256) & 511) - 256); };  // to -256..255
    auto wrap8 = [](int v) { return v & 255; };                          // to 0..255

    for (int y = 0; y < height; ++y) {
        int16_t* u = rows[0][y & 1].data();
        int16_t* v = rows[1][y & 1].data();
        int16_t* l = rows[2][y & 1].data();  // luma (Y)
        const int16_t* u_up = rows[0][(y + 1) & 1].data();
        const int16_t* v_up = rows[1][(y + 1) & 1].data();
        const int16_t* l_up = rows[2][(y + 1) & 1].data();
        const size_t row = size_t(y) * width;
        const uint16_t *zu = zz[0].data() + row, *zv = zz[1].data() + row, *zl = zz[2].data() + row;

        // Column 0: predicted from the pixel above (0 on row 0).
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

        if (y == 0) {  // row 0: predicted from the left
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
        irct_row(u, v, l, width, im.rgb.data() + row * 3);
    }
    im.rgb.resize(n * 3);
    return im;
}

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

static void write_file(const char* path, const std::string& header, const std::vector<uint8_t>& data) {
    FILE* f = std::fopen(path, "wb");
    if (!f) throw std::runtime_error("cannot open output");
    const bool ok = std::fwrite(header.data(), 1, header.size(), f) == header.size() &&
                    std::fwrite(data.data(), 1, data.size(), f) == data.size();
    if (std::fclose(f) != 0 || !ok) throw std::runtime_error("write failed");
}

// Compress and decompress every file (best of 3 runs), verify the round trip, print bpp and MB/s.
static int bench(const std::vector<const char*>& files, int w, int threads) {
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
            packed = palic::compress(im, w, threads);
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
    std::printf("TOTAL %zu files  %.4f bpp  enc %.1f  dec %.1f MB/s (RGB)  w=%d t=%d  %s\n", files.size(),
                8.0 * total_bytes / total_px, 3e-6 * total_px / total_enc, 3e-6 * total_px / total_dec, w,
                threads, all_ok ? "all ok" : "FAIL");
    return all_ok ? 0 : 3;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr,
                     "usage: palic c in.ppm out.lrn [-w 12..15] [-t 1|3]\n"
                     "       palic d in.lrn out.ppm [-t 1|3]\n"
                     "       palic bench [-w 12..15] [-t 1|3] a.ppm b.ppm ...\n");
        return 1;
    }
    const std::string mode = argv[1];
    int w = 12, threads = 1;
    std::vector<const char*> files;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-w" && i + 1 < argc)
            w = std::atoi(argv[++i]);
        else if (a == "-t" && i + 1 < argc)
            threads = std::atoi(argv[++i]);
        else
            files.push_back(argv[i]);
    }
    w = std::clamp(w, 12, 15);

    try {
        if (mode == "c" && files.size() == 2) {
            write_file(files[1], "", palic::compress(palic::read_ppm(files[0]), w, threads));
            return 0;
        }
        if (mode == "d" && files.size() == 2) {
            const palic::Image im = palic::decompress(read_file(files[0]), threads);
            write_file(files[1], "P6\n" + std::to_string(im.width) + " " + std::to_string(im.height) + "\n255\n",
                       im.rgb);
            return 0;
        }
        if (mode == "bench" && !files.empty()) return bench(files, w, threads);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
    std::fprintf(stderr, "bad arguments\n");
    return 1;
}
