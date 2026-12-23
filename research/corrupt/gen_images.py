#!/usr/bin/env python3
"""Synthetic P6 test images of awkward sizes for the PALIC round-trip check.

usage: gen_images.py OUTDIR
Kinds: noise, smooth (photo-like), flat (screenshot-like), gradient.
"""
import os, random, sys, math

def ppm(path, w, h, px):
    with open(path, "wb") as f:
        f.write(b"P6\n%d %d\n255\n" % (w, h))
        f.write(bytes(px))

def make(kind, w, h, seed):
    r = random.Random(seed)
    out = bytearray(w * h * 3)
    if kind == "flat":
        rects = [(r.randrange(w), r.randrange(h), r.randrange(1, w + 1), r.randrange(1, h + 1),
                  (r.randrange(256), r.randrange(256), r.randrange(256))) for _ in range(12)]
    for y in range(h):
        for x in range(w):
            i = 3 * (y * w + x)
            if kind == "noise":
                c = (r.randrange(256), r.randrange(256), r.randrange(256))
            elif kind == "gradient":
                c = ((x * 255) // max(1, w - 1), (y * 255) // max(1, h - 1), ((x + y) * 7) & 255)
            elif kind == "smooth":
                v = 128 + 60 * math.sin(x / 17.0) * math.cos(y / 23.0) + r.gauss(0, 6)
                c = tuple(max(0, min(255, int(v + d))) for d in (0, 25 * math.sin(y / 40.0), -30))
            else:  # flat
                c = (240, 240, 240)
                for (rx, ry, rw, rh, col) in rects:
                    if rx <= x < rx + rw and ry <= y < ry + rh:
                        c = col
                if (x * 7 + y * 3) % 97 == 0:
                    c = (0, 0, 0)
            out[i:i + 3] = bytes(c)
    return out

SIZES = [(1, 1), (7, 3), (65, 1), (1, 600), (17, 64), (130, 513), (203, 1100), (640, 480), (1031, 1025)]
KINDS = ["noise", "smooth", "flat", "gradient"]

def main():
    od = sys.argv[1]
    os.makedirs(od, exist_ok=True)
    n = 0
    for (w, h) in SIZES:
        for k in KINDS:
            if w * h > 300000 and k == "noise":
                pass
            ppm(os.path.join(od, f"{k}_{w}x{h}.ppm"), w, h, make(k, w, h, n))
            n += 1

if __name__ == "__main__":
    main()
