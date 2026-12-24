// Round-trip test over odd and edge sizes, adapted from pyr53/tests/test_roundtrip.cpp:
// every size x pixel pattern is compressed with 1 and 3 threads (the bytes must match) and decoded
// both by decompress() and by one reused Decoder into a caller buffer with guard bytes.

#define main palic_cli_main
#include "../src/palic.cpp"
#undef main

namespace {

constexpr int kPatterns = 4;
constexpr size_t kGuard = 64;

palic::Image make_pattern(int w, int h, int mode) {
    palic::Image im;
    im.width = w, im.height = h;
    im.rgb.resize(size_t(w) * h * 3);
    uint32_t rng = 0x12345678u ^ uint32_t(w * 131u + h * 977u + mode * 17u);
    auto next = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            uint8_t* p = &im.rgb[(size_t(y) * w + x) * 3];
            if (mode == 0) {  // flat
                p[0] = p[1] = p[2] = 128;
            } else if (mode == 1) {  // smooth gradient with edges
                p[0] = uint8_t(x * 3 + y * 2);
                p[1] = uint8_t((x ^ y) * 5);
                p[2] = uint8_t(x + y * 7 + ((x / 17) & 1) * 90);
            } else if (mode == 2) {  // noise: the largest streams
                const uint32_t v = next();
                p[0] = uint8_t(v), p[1] = uint8_t(v >> 8), p[2] = uint8_t(v >> 16);
            } else {  // checkerboard of opposite colours: U and V swing over their whole range
                const uint8_t v = ((x ^ y) & 1) ? 255 : 0;
                p[0] = v, p[1] = uint8_t(255 - v), p[2] = v;
            }
        }
    return im;
}

int checks = 0;
palic::Decoder reused;

bool check_one(int w, int h, int mode) {
    const palic::Image im = make_pattern(w, h, mode);
    auto fail = [&](const char* what) {
        std::fprintf(stderr, "FAIL %s: %dx%d pattern %d\n", what, w, h, mode);
        return false;
    };
    const auto packed = palic::compress(im, 1);
    if (palic::compress(im, 3) != packed) return fail("bytes depend on the thread count");

    const auto hdr = palic::Decoder::size_of(packed.data(), packed.size());
    if (hdr.width != w || hdr.height != h || hdr.band != palic::band_rows(w)) return fail("header");

    const palic::Image back = palic::decompress(packed, 1);
    if (back.width != w || back.height != h || back.rgb != im.rgb) return fail("round trip");

    for (const int threads : {1, 3}) {
        std::vector<uint8_t> out(im.rgb.size() + kGuard, 0x5A);
        reused.decode_into(packed.data(), packed.size(), out.data(), im.rgb.size(), threads);
        if (!std::equal(im.rgb.begin(), im.rgb.end(), out.begin())) return fail("decode_into");
        for (size_t i = im.rgb.size(); i < out.size(); ++i)
            if (out[i] != 0x5A) return fail("decode_into wrote past the image");
    }
    ++checks;
    return true;
}

}  // namespace

int main() {
    const int sizes[][2] = {
        // small and odd
        {1, 1}, {2, 1}, {1, 2}, {5, 3}, {17, 17}, {33, 17}, {60, 59}, {200, 5}, {5, 200}, {701, 333}, {1001, 776},
        // SIMD row blocks of 16 pixels
        {15, 9}, {16, 9}, {31, 9}, {32, 9},
        // tile and window edges
        {63, 63}, {64, 64}, {65, 65}, {128, 128}, {129, 127},
        // band edges: 320 rows at width 2048; 128 rows at 5461, 64 rows from 5462
        {2048, 319}, {2048, 320}, {2048, 321}, {2048, 641}, {5461, 129}, {5462, 129}, {6000, 64}, {6000, 65},
        // the format's limits; width 1 takes a second band only above 65472 rows
        {65535, 1}, {1, 65535}, {1, 65473},
    };
    for (const auto& s : sizes)
        for (int mode = 0; mode < kPatterns; ++mode)
            if (!check_one(s[0], s[1], mode)) return 1;

    reused.release();  // the context must work again after giving its memory back
    if (!check_one(257, 131, 1)) return 1;

    std::printf("ALL %d ROUNDTRIP CHECKS PASSED\n", checks);
    return 0;
}
