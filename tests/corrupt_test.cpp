// Decoder robustness test: corrupt .lrn data must give an error (an exception), never a read
// outside the buffers or other undefined behaviour. Build it with sanitizers to make it mean
// something:
//
//   g++ -std=c++17 -O1 -g -march=native -fsanitize=address,undefined -fno-sanitize-recover=all \
//       -pthread tests/corrupt_test.cpp -o corrupt_test && ./corrupt_test [iterations]
//
// The test compresses a few synthetic images, checks the round trip, then decodes
//   1. fixed corruptions: zeroed rANS states, an impossible histogram entry, every truncation of
//      a small file, a zero-length stream;
//   2. random corruptions (byte flips, zeroed and random runs, cut and grown streams), from a
//      fixed seed so that a failure can be repeated.
// It fails if a corrupt file decodes without an error where an error is required, if the round
// trip of a valid file differs, or (under the sanitizers) on any memory error.

#define main palic_cli_main
#include "../src/palic.cpp"
#undef main

#include <cinttypes>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

struct Rng {  // xorshift64*
    uint64_t s;
    uint64_t next() {
        s ^= s >> 12, s ^= s << 25, s ^= s >> 27;
        return s * 0x2545F4914F6CDD1Dull;
    }
    uint32_t below(uint32_t n) { return uint32_t(next() % n); }
};

palic::Image make_image(int w, int h, int kind, uint64_t seed) {
    palic::Image im;
    im.width = w, im.height = h;
    im.rgb.resize(size_t(w) * h * 3);
    Rng r{seed | 1};
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            uint8_t* p = &im.rgb[(size_t(y) * w + x) * 3];
            if (kind == 0) {  // noise
                for (int c = 0; c < 3; ++c) p[c] = uint8_t(r.next() >> 56);
            } else if (kind == 1) {  // smooth with a little noise
                const int v = (x * 3 + y * 5) / 4 + int(r.below(9)) - 4;
                p[0] = uint8_t(v), p[1] = uint8_t(v + 40), p[2] = uint8_t(200 - v);
            } else {  // flat blocks
                const int b = ((x / 13) ^ (y / 7)) & 3;
                p[0] = uint8_t(60 * b), p[1] = uint8_t(250 - 50 * b), p[2] = 128;
            }
        }
    return im;
}

// Result of one decode: 0 = decoded, 1 = runtime_error (corrupt input reported), 2 = other.
int try_decode(const std::vector<uint8_t>& d) {
    try {
        palic::decompress(d, 1);
        return 0;
    } catch (const std::bad_alloc&) {
        return 1;  // a corrupt header may ask for a huge image
    } catch (const std::runtime_error&) {
        return 1;
    } catch (...) {
        return 2;
    }
}

uint32_t get_u32(const std::vector<uint8_t>& d, size_t at) {
    return d[at] | d[at + 1] << 8 | d[at + 2] << 16 | uint32_t(d[at + 3]) << 24;
}
void set_u32(std::vector<uint8_t>& d, size_t at, uint32_t v) {
    for (int k = 0; k < 4; ++k) d[at + k] = uint8_t(v >> (8 * k));
}

// Offset of the first stream (band 0, chroma).
size_t first_stream(const std::vector<uint8_t>& d) {
    const int h = d[6] | d[7] << 8;
    const int band = d[8] | d[9] << 8;
    return 10 + 8 * size_t((h + band - 1) / band);
}

void fixed_cases(const std::vector<uint8_t>& good, const char* name) {
    const size_t at = first_stream(good);
    char what[160];

    {  // all four initial states of the chroma stream zeroed
        auto d = good;
        std::memset(&d[at], 0, 16);
        std::snprintf(what, sizeof what, "%s: zeroed states must be an error", name);
        check(try_decode(d) == 1, what);
    }
    {  // state A whose first histogram entry is "non-zero", frequency 8191 > 4096
        auto d = good;
        const uint64_t x = (uint64_t(1) << 62) | (0x1FFFu << 1);
        set_u32(d, at, uint32_t(x >> 32));
        set_u32(d, at + 4, uint32_t(x));
        std::snprintf(what, sizeof what, "%s: frequency above what is left must be an error", name);
        check(try_decode(d) == 1, what);
    }
    {  // zero-length first stream
        auto d = good;
        const uint32_t len = get_u32(d, 10);
        d.erase(d.begin() + long(at), d.begin() + long(at + 4 * size_t(len)));
        set_u32(d, 10, 0);
        std::snprintf(what, sizeof what, "%s: empty stream must be an error", name);
        check(try_decode(d) == 1, what);
    }
    // Every cut of the first stream: drop its last k words (the index says the stream is shorter).
    const uint32_t len = get_u32(good, 10);
    for (uint32_t k = 1; k <= len; ++k) {
        auto d = good;
        d.erase(d.begin() + long(at + 4 * size_t(len - k)), d.begin() + long(at + 4 * size_t(len)));
        set_u32(d, 10, len - k);
        std::snprintf(what, sizeof what, "%s: stream cut by %u words must be an error", name, k);
        check(try_decode(d) == 1, what);
    }
    // Every cut of the file itself.
    for (size_t k = 0; k < good.size(); ++k) {
        std::vector<uint8_t> d(good.begin(), good.begin() + long(k));
        std::snprintf(what, sizeof what, "%s: file cut to %zu bytes must be an error", name, k);
        check(try_decode(d) == 1, what);
    }
}

void random_cases(const std::vector<std::vector<uint8_t>>& seeds, long iterations) {
    Rng r{0x5EED1234ABCDull};
    long decoded = 0, errors = 0;
    for (long it = 0; it < iterations; ++it) {
        auto d = seeds[r.below(uint32_t(seeds.size()))];
        const int edits = 1 + int(r.below(4));
        for (int e = 0; e < edits; ++e) {
            const uint32_t pos = 8 + r.below(uint32_t(d.size() - 8));  // keep the magic and the size; hit band height too
            switch (r.below(6)) {
                case 0: d[pos] ^= uint8_t(1u << r.below(8)); break;
                case 1: d[pos] = uint8_t(r.next()); break;
                case 2: {
                    const size_t n = std::min<size_t>(1 + r.below(64), d.size() - pos);
                    std::memset(&d[pos], 0, n);
                    break;
                }
                case 3: {
                    const size_t n = std::min<size_t>(1 + r.below(64), d.size() - pos);
                    for (size_t i = 0; i < n; ++i) d[pos + i] = uint8_t(r.next());
                    break;
                }
                case 4: d.resize(pos); break;
                case 5: {  // change one index entry (stream cut or grown)
                    const int band = d.size() >= 10 ? d[8] | d[9] << 8 : 0;
                    if (band < 64 || band % 64) break;
                    const size_t ns = (first_stream(d) - 10) / 4;
                    const size_t at = 10 + 4 * r.below(uint32_t(ns));
                    if (at + 4 <= d.size()) set_u32(d, at, get_u32(d, at) + uint32_t(int(r.below(17)) - 8));
                    break;
                }
            }
            if (d.size() < 11) break;
        }
        const int res = try_decode(d);
        if (res == 2) check(false, "random corruption: unexpected exception type");
        res == 0 ? ++decoded : ++errors;
    }
    std::printf("random: %ld cases, %ld decoded (to garbage or unchanged), %ld reported as corrupt\n",
                iterations, decoded, errors);
}

}  // namespace

int main(int argc, char** argv) {
    const long iterations = argc > 1 ? std::atol(argv[1]) : 20000;
    const struct { int w, h, kind; } shapes[] = {
        {1, 1, 0}, {7, 3, 1}, {65, 1, 2}, {17, 64, 0}, {64, 64, 2}, {130, 70, 1}, {40, 600, 0},
    };
    std::vector<std::vector<uint8_t>> seeds;
    char name[64];
    for (const auto& s : shapes) {
        const palic::Image im = make_image(s.w, s.h, s.kind, uint64_t(s.w) * 1000 + s.h);
        const auto packed = palic::compress(im, 1);
        std::snprintf(name, sizeof name, "%dx%d kind %d", s.w, s.h, s.kind);
        const palic::Image back = palic::decompress(packed, 1);
        char what[96];
        std::snprintf(what, sizeof what, "%s: round trip", name);
        check(back.width == im.width && back.height == im.height && back.rgb == im.rgb, what);
        if (packed.size() <= 20000) fixed_cases(packed, name);
        seeds.push_back(packed);
    }
    {   // A header that claims a huge image over empty streams must fail before the image is allocated.
        std::vector<uint8_t> d = {'L', 'R', 'N', '2', 0xff, 0xff, 0xff, 0xff};
        d.resize(8 + 4 * 2 * 128);
        bool rejected = false;
        try {
            palic::decompress(d, 1);
        } catch (const std::bad_alloc&) {
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        check(rejected, "huge header over empty streams: rejected without allocating");
    }
    {   // One context over images of different sizes: growing, shrinking, after corrupt input, threaded.
        palic::Decoder dec;
        const int sizes[][2] = {{130, 70}, {7, 3}, {300, 1100}, {1, 1}, {65, 513}, {300, 1100}, {17, 64}};
        for (int round = 0; round < 2; ++round)
            for (const auto& wh : sizes) {
                const palic::Image im = make_image(wh[0], wh[1], round + 1, uint64_t(wh[0]) + wh[1]);
                auto packed = palic::compress(im, 1);
                check(dec.decode(packed, 3).rgb == im.rgb, "reused context: round trip");
                std::vector<uint8_t> out(im.rgb.size());
                dec.decode_into(packed.data(), packed.size(), out.data(), out.size(), 1);
                check(std::equal(out.begin(), out.end(), im.rgb.begin()), "reused context: decode_into");
                for (size_t i = packed.size() / 2; i < packed.size(); ++i) packed[i] = 0xff;
                try {
                    dec.decode(packed, 3);
                } catch (const std::runtime_error&) {
                }
            }
    }
    {   // Band height follows the width: about 2 MiB of RGB, whole tile rows, at least one.
        check(palic::band_rows(1) == palic::kMaxBandRows, "band rows: width 1 fits the 16-bit field");
        check(palic::band_rows(2048) == 320 && palic::band_rows(20000) == 64 && palic::band_rows(65535) == 64,
              "band rows by width");
        const palic::Image im = make_image(6000, 200, 1, 7);  // 64-row bands, four of them
        const auto packed = palic::compress(im, 2);
        check((packed[8] | packed[9] << 8) == 64, "band height is stored in the header");
        check(palic::decompress(packed, 3).rgb == im.rgb, "several short bands: round trip");
    }
    {   // LRN2 (no band field, 512-row bands) still decodes: for one band only the header differs.
        const palic::Image im = make_image(130, 70, 1, 11);
        auto d = palic::compress(im, 1);
        d[3] = '2';
        d.erase(d.begin() + 8, d.begin() + 10);
        check(palic::decompress(d, 1).rgb == im.rgb, "LRN2 file decodes");
    }
    {
        std::vector<uint8_t> d = palic::compress(make_image(17, 64, 0, 3), 1);
        for (const int band : {0, 1, 63, 65, 100}) {
            d[8] = uint8_t(band), d[9] = 0;
            check(try_decode(d) == 1, "band height that is not a multiple of 64 must be an error");
        }
    }
    random_cases(seeds, iterations);
    std::printf(failures ? "%d FAILED\n" : "all ok\n", failures);
    return failures ? 1 : 0;
}
