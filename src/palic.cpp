// palic (llrans) — PALIC as is, without contexts, on three planes: RCT (R-G, B-G, Y) -> MED -> zigzag ->
// symbol = bit_width(zz) (A10: 0..9) + (s-1) raw mantissa bits -> semi-static window of 2^SB symbols
// (histogram per window, packed like PALIC-1) -> 4-way interleaved rANS64 (32-bit renorm), raw bits
// go into the rANS state itself (PutBits). States are carried across windows: one flush per plane.
//
//   palic c in.ppm out.lrn [-w 12..15] [-t 1|3]      palic d in.lrn out.ppm [-t 1|3]
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <memory>
#include <smmintrin.h>
#include "rgb.hpp"

namespace llrans {
constexpr int NSYM = 10;                      // bit_width of zz < 512
constexpr uint64_t L = 1ull << 31;
static inline uint32_t bw(uint32_t v) { return v ? 32 - __builtin_clz(v) : 0; }

// ------------------------------------------------------------------ rANS64, words collected in reverse
struct Enc {
    uint64_t x = L;
    inline void renorm(uint64_t xmax, std::vector<uint32_t>& o) { if (x >= xmax) { o.push_back(uint32_t(x)); x >>= 32; } }
    inline void put(uint32_t start, uint32_t freq, int sb, std::vector<uint32_t>& o) {
        renorm(((L >> sb) << 32) * freq, o); x = ((x / freq) << sb) + (x % freq) + start;
    }
    // division-free put (ryg_rans Rans64EncSymbol): q = mulhi(x, rcp) >> shift == x / freq
    inline void put_sym(const struct Sym& s, std::vector<uint32_t>& o);
    inline void bits(uint32_t v, int n, std::vector<uint32_t>& o) {     // n <= 16
        renorm(((L >> 16) << 32) << (16 - n), o); x = (x << n) | v;
    }
};
static inline uint64_t mulhi64(uint64_t a, uint64_t b) {
#if defined(_MSC_VER) && !defined(__clang__)
    return __umulh(a, b);
#else
    return uint64_t((unsigned __int128)a * b >> 64);
#endif
}
struct Sym { uint64_t rcp, xmax; uint32_t bias, cmpl; int shift; };
static inline void sym_init(Sym& s, uint32_t start, uint32_t freq, int sb) {
    s.xmax = ((L >> sb) << 32) * freq; s.cmpl = (1u << sb) - freq;
    if (freq < 2) { s.rcp = ~0ull; s.shift = 0; s.bias = start + (1u << sb) - 1; return; }
    int sh = 0; while (freq > (1u << sh)) ++sh;
    uint64_t x0 = freq - 1, x1 = 1ull << (sh + 31), t1 = x1 / freq; x0 += (x1 % freq) << 32; uint64_t t0 = x0 / freq;
    s.rcp = t0 + (t1 << 32); s.shift = sh - 1; s.bias = start;
}
inline void Enc::put_sym(const Sym& s, std::vector<uint32_t>& o) {
    renorm(s.xmax, o); uint64_t q = mulhi64(x, s.rcp) >> s.shift; x = x + s.bias + q * s.cmpl;
}
struct Dec {
    uint64_t x;
    inline void renorm(const uint32_t*& p) { if (x < L) x = (x << 32) | *p++; }
};

struct Hist { uint32_t start[NSYM + 1], freq[NSYM]; alignas(16) uint16_t bound[16]; };

// histogram of one window: entries 0..NSYM-2 while symbols remain, the last one implied (PALIC-1 packing)
static void enc_hist(const Hist& h, int sb, Enc& e, std::vector<uint32_t>& o) {
    int m = 0; while (m < NSYM - 1 && (int(h.start[m]) < (1 << sb))) ++m;     // entries 0..m-1 are coded
    for (int i = m - 1; i >= 0; --i) {
        uint32_t f = h.freq[i], th = (1u << sb) - h.start[i];
        if (f) e.bits(f, int(bw(th)), o);
        e.bits(f == 0, 1, o);
    }
}
static inline uint32_t dbits(Dec& d, int n, const uint32_t*& p) { uint32_t v = uint32_t(d.x) & ((1u << n) - 1); d.x >>= n; d.renorm(p); return v; }
static void dec_hist(Hist& h, int sb, Dec& d, const uint32_t*& p) {
    uint32_t th = 1u << sb, cum = 0;
    for (int i = 0; i < NSYM - 1; ++i) {
        h.start[i] = cum; uint32_t f = 0;
        if (th) { if (!dbits(d, 1, p)) f = dbits(d, int(bw(th)), p); }
        h.freq[i] = f; cum += f; th -= f;
    }
    h.start[NSYM - 1] = cum; h.freq[NSYM - 1] = th;
    for (int i = 0; i < 16; ++i) h.bound[i] = uint16_t((i < NSYM - 1 ? h.start[i + 1] : (1u << sb)) ^ 0x8000);   // biased: signed compare = unsigned
}

// ------------------------------------------------------------------ one plane: zz[] -> words
// The 4 interleaved states: symbol i of a window (going down from W-1) uses state D, C, B, A, D, ... (W is a multiple of 4,
// so every window starts on D and the histogram is written through A). Words go to a buffer through a pointer (at most
// 23 bits per symbol: (s-1) <= 8 raw + <= 15 rANS; 1 word per symbol is reserved, the buffer is not zeroed, so untouched
// pages cost nothing) filled from the end, so the
// collected-in-reverse order needs no reversal.
struct WOut { uint32_t* p; };
static inline void renorm_o(uint64_t& x, uint64_t xmax, uint32_t*& o) { if (x >= xmax) { *--o = uint32_t(x); x >>= 32; } }
static inline void put1(uint64_t& x, const Sym* S, uint32_t s, uint32_t v, uint32_t*& o) {
    if (s > 1) { const int nb = int(s - 1); renorm_o(x, ((L >> 16) << 32) << (16 - nb), o); x = (x << nb) | (v - (1u << nb)); }
    const Sym& y = S[s]; renorm_o(x, y.xmax, o); const uint64_t q = mulhi64(x, y.rcp) >> y.shift; x = x + y.bias + q * y.cmpl;
}
static std::vector<uint32_t> enc_plane(const std::vector<uint16_t>& zz, int sb) {
    const size_t W = size_t(1) << sb, n = zz.size(), nw = (n + W - 1) / W;
    const size_t cap = nw * W + 16 * nw + 64;           // 1 word per symbol: > 30% margin over the 23-bit bound
    std::unique_ptr<uint32_t[]> buf(new uint32_t[cap]);
    uint32_t* const end = buf.get() + cap; uint32_t* o = end;
    uint64_t A = L, B = L, C = L, D = L;
    std::vector<uint8_t> sym(W); std::vector<uint16_t> val(W);
    for (size_t w = nw; w-- > 0;) {
        Hist h{}; const size_t b = w * W, e = std::min(W, n - b);
        for (size_t i = 0; i < e; ++i) { const uint16_t v = zz[b + i]; const uint32_t s = bw(v); val[i] = v; sym[i] = uint8_t(s); }
        for (size_t i = e; i < W; ++i) { val[i] = 0; sym[i] = 0; }
        for (size_t i = 0; i < W; ++i) h.freq[sym[i]]++;
        for (int i = 0, c = 0; i < NSYM; ++i) { h.start[i] = c; c += h.freq[i]; }
        Sym S[NSYM]; for (int i = 0; i < NSYM; ++i) if (h.freq[i]) sym_init(S[i], h.start[i], h.freq[i], sb);
        for (size_t i = W; i > 0; i -= 4) {
            put1(D, S, sym[i - 1], val[i - 1], o); put1(C, S, sym[i - 2], val[i - 2], o);
            put1(B, S, sym[i - 3], val[i - 3], o); put1(A, S, sym[i - 4], val[i - 4], o);
        }
        Enc ea; ea.x = A; std::vector<uint32_t> tmp; enc_hist(h, sb, ea, tmp); A = ea.x;
        for (uint32_t t : tmp) *--o = t;
    }
    const uint64_t R[4] = {A, B, C, D};
    for (int i = 3; i >= 0; --i) { *--o = uint32_t(R[i]); *--o = uint32_t(R[i] >> 32); }
    if (o < buf.get()) std::abort();                    // cannot happen: see the bound above
    return std::vector<uint32_t>(o, end);
}
static inline void get1(uint64_t& x, const Hist& h, __m128i b0, __m128i b1, uint32_t mask, int sb, const uint32_t*& p, uint16_t* dst) {
    const uint32_t r = uint32_t(x) & mask; const __m128i rv = _mm_set1_epi16(short(r ^ 0x8000));
    const uint32_t m = uint32_t(_mm_movemask_epi8(_mm_packs_epi16(_mm_cmpgt_epi16(b0, rv), _mm_cmpgt_epi16(b1, rv))));
    const uint32_t s = 16 - __builtin_popcount(m);
    x = h.freq[s] * (x >> sb) + r - h.start[s]; if (x < L) x = (x << 32) | *p++;
    uint32_t v = s;
    if (s > 1) { const int nb = int(s - 1); v = (uint32_t(x) & ((1u << nb) - 1)) + (1u << nb); x >>= nb; if (x < L) x = (x << 32) | *p++; }
    *dst = uint16_t(v);
}
// zz must have room for n rounded up to the window (the last window decodes into the padding)
static void dec_plane(const uint32_t* p, size_t n, int sb, uint16_t* zz) {
    const size_t W = size_t(1) << sb, nw = (n + W - 1) / W; Dec R[4];
    for (auto& r : R) { r.x = (uint64_t(p[0]) << 32) | p[1]; p += 2; }
    uint64_t A = R[0].x, B = R[1].x, C = R[2].x, D = R[3].x;
    Hist h; const uint32_t mask = uint32_t(W - 1);
    for (size_t w = 0; w < nw; ++w) {
        Dec da; da.x = A; dec_hist(h, sb, da, p); A = da.x;
        const __m128i b0 = _mm_load_si128((const __m128i*)h.bound), b1 = _mm_load_si128((const __m128i*)(h.bound + 8));
        uint16_t* z = zz + w * W;
        for (size_t i = 0; i < W; i += 4) {
            get1(A, h, b0, b1, mask, sb, p, z + i); get1(B, h, b0, b1, mask, sb, p, z + i + 1);
            get1(C, h, b0, b1, mask, sb, p, z + i + 2); get1(D, h, b0, b1, mask, sb, p, z + i + 3);
        }
    }
}

// ------------------------------------------------------------------ RCT rows (SIMD 16 px blocks, tail block overlapped)
static void rct_row(const uint8_t* rgb, int W, int16_t* u, int16_t* v, int16_t* y) {
    if (W < 16) { for (int x = 0; x < W; ++x) { int R = rgb[3 * x], G = rgb[3 * x + 1], B = rgb[3 * x + 2]; u[x] = int16_t(R - G); v[x] = int16_t(B - G); y[x] = int16_t(G + ((R - G + B - G) >> 2)); } return; }
    for (int x = 0; x < W; x += 16) { int xs = std::min(x, W - 16);   // last block overlaps the previous one (both in RGB and planes)
        conv::convert_to_plannar_line_8to16_48(rgb + 3 * xs, u + xs, v + xs, y + xs); }
}
alignas(16) static uint8_t SHUF[3][3][16];      // [out16 block][channel][byte] pshufb masks for R,G,B -> RGB interleave
static void init_shuf() { for (int o = 0; o < 3; ++o) for (int c = 0; c < 3; ++c) for (int i = 0; i < 16; ++i) { int j = 16 * o + i; SHUF[o][c][i] = j % 3 == c ? uint8_t(j / 3) : 0x80; } }
static inline void irct16(const int16_t* u, const int16_t* v, const int16_t* y, uint8_t* out) {
    __m128i R8, G8, B8;
    __m128i u0 = _mm_loadu_si128((const __m128i*)u), u1 = _mm_loadu_si128((const __m128i*)(u + 8));
    __m128i v0 = _mm_loadu_si128((const __m128i*)v), v1 = _mm_loadu_si128((const __m128i*)(v + 8));
    __m128i y0 = _mm_loadu_si128((const __m128i*)y), y1 = _mm_loadu_si128((const __m128i*)(y + 8));
    __m128i g0 = _mm_sub_epi16(y0, _mm_srai_epi16(_mm_add_epi16(u0, v0), 2)), g1 = _mm_sub_epi16(y1, _mm_srai_epi16(_mm_add_epi16(u1, v1), 2));
    const __m128i ff = _mm_set1_epi16(255);
    R8 = _mm_packus_epi16(_mm_and_si128(_mm_add_epi16(u0, g0), ff), _mm_and_si128(_mm_add_epi16(u1, g1), ff));
    G8 = _mm_packus_epi16(_mm_and_si128(g0, ff), _mm_and_si128(g1, ff));
    B8 = _mm_packus_epi16(_mm_and_si128(_mm_add_epi16(v0, g0), ff), _mm_and_si128(_mm_add_epi16(v1, g1), ff));
    for (int o = 0; o < 3; ++o)
        _mm_storeu_si128((__m128i*)(out + 16 * o), _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(R8, _mm_load_si128((const __m128i*)SHUF[o][0])),
                                                                             _mm_shuffle_epi8(G8, _mm_load_si128((const __m128i*)SHUF[o][1]))),
                                                                _mm_shuffle_epi8(B8, _mm_load_si128((const __m128i*)SHUF[o][2]))));
}
static void irct_row(const int16_t* u, const int16_t* v, const int16_t* y, int W, uint8_t* rgb) {
    if (W < 16) { for (int x = 0; x < W; ++x) { int g = y[x] - ((u[x] + v[x]) >> 2); rgb[3 * x] = uint8_t(u[x] + g); rgb[3 * x + 1] = uint8_t(g); rgb[3 * x + 2] = uint8_t(v[x] + g); } return; }
    for (int x = 0; x < W; x += 16) { int xs = std::min(x, W - 16); irct16(u + xs, v + xs, y + xs, rgb + 3 * xs); }
}

// ------------------------------------------------------------------ MED per plane; plane 0,1: 9-bit (R-G, B-G), plane 2: 8-bit (Y)
static inline int med(int a, int b, int c) { int mn = std::min(a, b), mx = std::max(a, b); return std::clamp(a + b - c, mn, mx); }
template <bool NINE> static inline uint16_t zz_of(int e) { e = NINE ? ((e + 256) & 511) - 256 : int(int8_t(e)); return uint16_t(e >= 0 ? 2 * e : -2 * e - 1); }


// encoder MED for one row: every input is known, so the interior loop has no branches and no carried dependency
// (vectorised by the compiler); row 0: pred = left (0 at x = 0); x = 0: pred = up.
template <bool NINE> static inline uint16_t zz_v(int16_t e) {
    const int16_t w = NINE ? int16_t(int16_t(uint16_t(uint16_t(e) << 7)) >> 7) : int16_t(int8_t(e));   // wrap to 9 / 8 bits
    return uint16_t(uint16_t(uint16_t(w) << 1) ^ uint16_t(w >> 15));
}
template <bool NINE> static void med_row_enc(const int16_t* __restrict cur, const int16_t* __restrict up, bool row0, int W, uint16_t* __restrict z) {
    if (row0) { z[0] = zz_v<NINE>(cur[0]); for (int x = 1; x < W; ++x) z[x] = zz_v<NINE>(int16_t(cur[x] - cur[x - 1])); return; }
    z[0] = zz_v<NINE>(int16_t(cur[0] - up[0]));
    for (int x = 1; x < W; ++x) {
        const int16_t a = cur[x - 1], b = up[x], c = up[x - 1];
        const int16_t mn = a < b ? a : b, mx = a < b ? b : a; int16_t p = int16_t(a + b - c);
        p = p < mn ? mn : p; p = p > mx ? mx : p;
        z[x] = zz_v<NINE>(int16_t(cur[x] - p));
    }
}
struct Img { int W, H; std::vector<uint8_t> rgb; };
static Img read_ppm(const char* fn) {
    FILE* f = std::fopen(fn, "rb"); if (!f) throw std::runtime_error("open");
    auto tok = [&]() { int c; std::string s; while ((c = std::fgetc(f)) != EOF) { if (c == '#') { while ((c = std::fgetc(f)) != '\n' && c != EOF) {} continue; } if (isspace(c)) { if (!s.empty()) break; } else s += char(c); } return s; };
    if (tok() != "P6") throw std::runtime_error("P6 only");
    Img im; im.W = std::stoi(tok()); im.H = std::stoi(tok()); if (std::stoi(tok()) != 255) throw std::runtime_error("maxval 255 only");
    im.rgb.resize(size_t(im.W) * im.H * 3); if (std::fread(im.rgb.data(), 1, im.rgb.size(), f) != im.rgb.size()) throw std::runtime_error("short");
    std::fclose(f); return im;
}

std::vector<uint8_t> compress(const Img& im, int sb, int threads) {
    const int W = im.W, H = im.H; const size_t n = size_t(W) * H;
    std::vector<uint16_t> zz[3]; for (auto& z : zz) z.resize(n);
    std::vector<int16_t> pl[3][2]; for (auto& p : pl) for (auto& r : p) r.assign(W, 0);
    for (int y = 0; y < H; ++y) {
        int16_t* P[3]; const int16_t* Q[3];
        for (int c = 0; c < 3; ++c) { P[c] = pl[c][y & 1].data(); Q[c] = pl[c][(y + 1) & 1].data(); }
        rct_row(im.rgb.data() + size_t(y) * W * 3, W, P[0], P[1], P[2]);
        for (int c = 0; c < 3; ++c) {
            uint16_t* z = zz[c].data() + size_t(y) * W; const int16_t *cur = P[c], *up = Q[c];
            if (c < 2) med_row_enc<true>(cur, up, y == 0, W, z); else med_row_enc<false>(cur, up, y == 0, W, z);
        }
    }
    std::vector<uint32_t> s[3];
    if (threads >= 3) { std::thread t[3]; for (int c = 0; c < 3; ++c) t[c] = std::thread([&, c] { s[c] = enc_plane(zz[c], sb); }); for (auto& x : t) x.join(); }
    else for (int c = 0; c < 3; ++c) s[c] = enc_plane(zz[c], sb);
    std::vector<uint8_t> o = {'L', 'R', 'N', '1', uint8_t(W), uint8_t(W >> 8), uint8_t(H), uint8_t(H >> 8), uint8_t(sb)};
    for (auto& v : s) for (int k = 0; k < 4; ++k) o.push_back(uint8_t(v.size() >> (8 * k)));
    for (auto& v : s) { size_t b = o.size(); o.resize(b + v.size() * 4); std::memcpy(o.data() + b, v.data(), v.size() * 4); }
    return o;
}
Img decompress(const std::vector<uint8_t>& d, int threads) {
    if (d.size() < 21 || std::memcmp(d.data(), "LRN1", 4)) throw std::runtime_error("not LRN1");
    Img im; im.W = d[4] | d[5] << 8; im.H = d[6] | d[7] << 8; int sb = d[8]; const int W = im.W, H = im.H; const size_t n = size_t(W) * H;
    size_t len[3], off = 21; for (int c = 0; c < 3; ++c) len[c] = d[9 + 4 * c] | d[10 + 4 * c] << 8 | d[11 + 4 * c] << 16 | size_t(d[12 + 4 * c]) << 24;
    std::vector<uint32_t> w[3]; std::vector<uint16_t> zz[3];
    for (int c = 0; c < 3; ++c) { w[c].assign(len[c] + 8, 0); std::memcpy(w[c].data(), d.data() + off, len[c] * 4); off += len[c] * 4; zz[c].resize(n + (size_t(1) << sb)); }
    if (threads >= 3) { std::thread t[3]; for (int c = 0; c < 3; ++c) t[c] = std::thread([&, c] { dec_plane(w[c].data(), n, sb, zz[c].data()); }); for (auto& x : t) x.join(); }
    else for (int c = 0; c < 3; ++c) dec_plane(w[c].data(), n, sb, zz[c].data());
    im.rgb.resize(n * 3 + 48);
    std::vector<int16_t> pl[3][2]; for (auto& p : pl) for (auto& r : p) r.assign(W + 16, 0);
    // decoder MED: the chain along x is serial, so the three planes run in one loop (three independent chains in flight)
    auto ez = [](uint16_t q) { return int(q >> 1) ^ -int(q & 1); };
    auto w9 = [](int v) { return int16_t(((v + 256) & 511) - 256); };
    for (int y = 0; y < H; ++y) {
        int16_t *u = pl[0][y & 1].data(), *v = pl[1][y & 1].data(), *yy = pl[2][y & 1].data();
        const int16_t *uu = pl[0][(y + 1) & 1].data(), *vu = pl[1][(y + 1) & 1].data(), *yu = pl[2][(y + 1) & 1].data();
        const uint16_t *z0 = zz[0].data() + size_t(y) * W, *z1 = zz[1].data() + size_t(y) * W, *z2 = zz[2].data() + size_t(y) * W;
        int a0, a1, a2;
        if (y == 0) { a0 = w9(ez(z0[0])); a1 = w9(ez(z1[0])); a2 = ez(z2[0]) & 255; }
        else { a0 = w9(uu[0] + ez(z0[0])); a1 = w9(vu[0] + ez(z1[0])); a2 = (yu[0] + ez(z2[0])) & 255; }
        u[0] = int16_t(a0); v[0] = int16_t(a1); yy[0] = int16_t(a2);
        if (y == 0) for (int x = 1; x < W; ++x) {
            a0 = w9(a0 + ez(z0[x])); a1 = w9(a1 + ez(z1[x])); a2 = (a2 + ez(z2[x])) & 255;
            u[x] = int16_t(a0); v[x] = int16_t(a1); yy[x] = int16_t(a2);
        } else for (int x = 1; x < W; ++x) {
            a0 = w9(med(a0, uu[x], uu[x - 1]) + ez(z0[x])); a1 = w9(med(a1, vu[x], vu[x - 1]) + ez(z1[x])); a2 = (med(a2, yu[x], yu[x - 1]) + ez(z2[x])) & 255;
            u[x] = int16_t(a0); v[x] = int16_t(a1); yy[x] = int16_t(a2);
        }
        irct_row(u, v, yy, W, im.rgb.data() + size_t(y) * W * 3);
    }
    im.rgb.resize(n * 3); return im;
}
}  // namespace llrans

static std::vector<uint8_t> slurp(const char* fn) { FILE* f = std::fopen(fn, "rb"); if (!f) throw std::runtime_error("open"); std::vector<uint8_t> v; uint8_t b[1 << 16]; size_t k; while ((k = std::fread(b, 1, sizeof b, f))) v.insert(v.end(), b, b + k); std::fclose(f); return v; }
int main(int argc, char** argv) {
    using namespace llrans; init_shuf();
    if (argc < 4) { std::fprintf(stderr, "usage: palic c in.ppm out.lrn [-w 12..15] [-t 1|3] | palic d in.lrn out.ppm [-t 1|3] | palic bench [-w N] [-t T] in.ppm...\n"); return 1; }
    std::string mode = argv[1]; int sb = 12, threads = 1; std::vector<const char*> pos;
    for (int i = 2; i < argc; ++i) { std::string a = argv[i]; if (a == "-w" && i + 1 < argc) sb = std::atoi(argv[++i]); else if (a == "-t" && i + 1 < argc) threads = std::atoi(argv[++i]); else pos.push_back(argv[i]); }
    sb = std::clamp(sb, 12, 15);
    try {
        if (mode == "c" && pos.size() == 2) { auto o = compress(read_ppm(pos[0]), sb, threads); FILE* f = std::fopen(pos[1], "wb"); std::fwrite(o.data(), 1, o.size(), f); std::fclose(f); return 0; }
        if (mode == "d" && pos.size() == 2) { Img im = decompress(slurp(pos[0]), threads); FILE* f = std::fopen(pos[1], "wb"); std::fprintf(f, "P6\n%d %d\n255\n", im.W, im.H); std::fwrite(im.rgb.data(), 1, im.rgb.size(), f); std::fclose(f); return 0; }
        if (mode == "bench") {
            double te = 0, td = 0; size_t px = 0, by = 0; bool ok = true;
            for (auto fn : pos) {
                Img im = read_ppm(fn); double be = 1e9, bd = 1e9; std::vector<uint8_t> o; Img r;
                for (int k = 0; k < 3; ++k) {
                    auto t0 = std::chrono::steady_clock::now(); o = compress(im, sb, threads); auto t1 = std::chrono::steady_clock::now(); r = decompress(o, threads); auto t2 = std::chrono::steady_clock::now();
                    be = std::min(be, std::chrono::duration<double>(t1 - t0).count()); bd = std::min(bd, std::chrono::duration<double>(t2 - t1).count());
                }
                bool g = r.rgb == im.rgb; ok &= g; size_t n = size_t(im.W) * im.H; px += n; by += o.size(); te += be; td += bd;
                std::printf("%-28s %5dx%-5d %9zu B %7.4f bpp  enc %6.1f dec %6.1f MB/s %s\n", fn, im.W, im.H, o.size(), 8.0 * o.size() / n, 3e-6 * n / be, 3e-6 * n / bd, g ? "ok" : "FAIL");
            }
            std::printf("TOTAL %zu files  %.4f bpp  enc %.1f  dec %.1f MB/s (RGB)  w=%d t=%d  %s\n", pos.size(), 8.0 * by / px, 3e-6 * px / te, 3e-6 * px / td, sb, threads, ok ? "all ok" : "FAIL");
            return ok ? 0 : 3;
        }
    } catch (const std::exception& e) { std::fprintf(stderr, "error: %s\n", e.what()); return 2; }
    std::fprintf(stderr, "bad arguments\n"); return 1;
}
