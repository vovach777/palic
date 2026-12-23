#!/usr/bin/env python3
"""Make corrupt .lrn files from a valid one.

usage: mutate.py MODE IN.lrn OUT.lrn [ARG]
  zero_states   zero the four initial rANS states of the first (chroma) stream
  zero_body     zero the whole first stream (states and data)
  truncate N    keep only N words of the first stream (index rewritten to N)
  hist_over     set state A so that the first histogram entry is "non-zero" with
                frequency 2^13 - 1 > 4096 (exercises the f > left path)
"""
import struct, sys

def main():
    mode, src, dst = sys.argv[1], sys.argv[2], sys.argv[3]
    d = bytearray(open(src, "rb").read())
    w, h = struct.unpack_from("<HH", d, 4)
    nb = (h + 511) // 512
    at = 8 + 8 * nb  # first stream (band 0 chroma)
    n0 = struct.unpack_from("<I", d, 8)[0]
    if mode == "zero_states":
        d[at:at + 16] = bytes(16)
    elif mode == "zero_body":
        d[at:at + 4 * n0] = bytes(4 * n0)
    elif mode == "truncate":
        k = int(sys.argv[4])
        del d[at + 4 * k: at + 4 * n0]
        struct.pack_into("<I", d, 8, k)
    elif mode == "hist_over":
        # State A, high word first. The decoder reads the low bit first: 0 = "non-zero",
        # then bit_width(4096) = 13 bits of frequency; all ones gives 8191 > 4096.
        x = (1 << 62) | (0x1FFF << 1) | 0
        struct.pack_into("<II", d, at, x >> 32, x & 0xFFFFFFFF)
    else:
        sys.exit("unknown mode")
    open(dst, "wb").write(d)

if __name__ == "__main__":
    main()
