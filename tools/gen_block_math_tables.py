#!/usr/bin/env python3
"""Update kExpTab and kLogTab in libs/veclift/include/veclift/math_tables.hpp.

Entry i of kExpTab (i = 0..127) holds 2^(i/128): `sbits`, the bits of the
double s nearest it, minus i << 45 (exp_tab adds k << 45 for k = 128 q + i,
which puts q in the exponent), and `tail`, (2^(i/128) - s) / s rounded to a
double. Entry i of kLogTab holds {inv_c, log_hi, log_lo} for
c_i = 1 + (i + 0.5)/128. Values come from mpmath at 200 bits, so the file is
the same on every machine. Run with no arguments from the repository root.
"""
import pathlib
import re
import struct

import mpmath

OUT = (
    pathlib.Path(__file__).resolve().parent.parent
    / "libs/veclift/include/veclift/math_tables.hpp"
)


def bits(d):
    return struct.unpack("<Q", struct.pack("<d", d))[0]


def main():
    mpmath.mp.prec = 200
    exp_lines = []
    for i in range(128):
        v = mpmath.power(2, mpmath.mpf(i) / 128)
        s = float(v)
        tail = float((v - s) / s)
        sb = (bits(s) - (i << 45)) & 0xFFFFFFFFFFFFFFFF
        t = "0.0" if tail == 0 else float.hex(tail)
        exp_lines.append(f"    {{{t}, 0x{sb:016x}ULL}},")

    log_lines = []
    for i in range(128):
        ci = mpmath.mpf(1) + (mpmath.mpf(i) + mpmath.mpf("0.5")) / 128
        inv_c = float(mpmath.mpf(1) / ci)
        lc = mpmath.log(ci)
        lc_hi = float(lc)
        lc_lo = float(lc - mpmath.mpf(lc_hi))
        log_lines.append(
            f"    {{{float.hex(inv_c)}, {float.hex(lc_hi)}, {float.hex(lc_lo)}}},"
        )

    text = OUT.read_text()
    text, n1 = re.subn(
        r"(alignas\(64\) inline constexpr ExpTabEntry kExpTab\[128\] = \{\n).*?(\n\};)",
        r"\1" + "\n".join(exp_lines) + r"\2",
        text,
        flags=re.S,
    )
    text, n2 = re.subn(
        r"(alignas\(64\) inline constexpr LogTabEntry kLogTab\[128\] = \{\n).*?(\n\};)",
        r"\1" + "\n".join(log_lines) + r"\2",
        text,
        flags=re.S,
    )
    if n1 != 1 or n2 != 1:
        raise RuntimeError(f"Expected 1 match each for kExpTab/kLogTab, got {n1}/{n2}")
    OUT.write_text(text)


if __name__ == "__main__":
    main()
