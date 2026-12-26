#!/usr/bin/env python3
"""Attribute the shipped library's size by demangled symbol.

The README's binary-size table used to be hand-made, which meant it went
stale the moment a kernel was added -- and silently, because nothing
recomputes it. This does, so it can be regenerated with the artifact it
describes.

It has to run BEFORE tools/build_wheel.sh strips the library: the shipped
.so exports 762 symbols and carries no static symbol table, so the table
cannot be rebuilt from anything a user or CI ever downloads.

  tools/binary_size.py LIB [--markdown]

Attribution is by symbol name, first match wins, so the order of RULES is
the definition of each bucket. Symbols the rules do not claim land in
"unattributed" rather than being spread over the others.
"""
import collections
import pathlib
import platform
import re
import subprocess
import sys

# First match wins. Ordered most specific to least: a density is also a
# stan::math symbol, and Eigen appears inside both.
RULES = (
    ("embedded stanc3 (all OCaml)", re.compile(r"^caml|^camlStanc|_ocaml")),
    ("densities and distribution functions",
     re.compile(r"_lpdf|_lpmf|_cdf|_lcdf|_lccdf|_rng\b|stanli::.*densit")),
    ("SUNDIALS", re.compile(r"^_?(N_V|CV|IDA|SUNLin|SUNMat|SUNNonlin|ARK)")),
    ("Eigen (out-of-line)", re.compile(r"Eigen::")),
    ("Boost, NUTS, libc\\+\\+",
     re.compile(r"boost::|stanli::(nuts|walnuts)|^_?std::|__cxx")),
    ("stan-math, everything else", re.compile(r"stan::math::|stan::")),
    ("veclift JIT", re.compile(r"veclift::")),
    ("stanli itself", re.compile(r"stanli::")),
)


_MACHO_TEXT_SECT_RE = re.compile(
    r"sectname\s+__text\s+segname\s+__TEXT\s+addr\s+(0x[0-9a-fA-F]+)\s+size\s+(0x[0-9a-fA-F]+)"
)
_MACHO_TEXT_SYM_RE = re.compile(
    r"^\s*([0-9a-fA-F]+)\s+\(__TEXT,__text\)\s+.*?\s(\S+)\s*$"
)


def _demangle_names(names):
    """Demangle C++ symbols via c++filt, falling back to raw names on failure."""
    if not names:
        return []
    try:
        out = subprocess.run(["c++filt"],
                             input="\n".join(names) + "\n",
                             capture_output=True, text=True)
    except OSError:
        return list(names)
    if out.returncode != 0:
        return list(names)
    demangled = out.stdout.splitlines()
    return demangled if len(demangled) == len(names) else list(names)


def _select_macho_arch(lib):
    """Return a single arch flag target for fat Mach-O binaries, or None."""
    try:
        lipo = subprocess.run(["lipo", "-archs", str(lib)],
                              capture_output=True, text=True)
    except OSError:
        return None
    if lipo.returncode != 0:
        return None
    archs = lipo.stdout.split()
    if len(archs) <= 1:
        return None
    host = platform.machine()
    host_alias = {"AMD64": "x86_64", "aarch64": "arm64"}.get(host, host)
    return host_alias if host_alias in archs else archs[0]


def _macho_symbol_sizes(lib):
    """Compute (size, demangled name) for Mach-O __TEXT,__text symbols.

    Apple's nm does not emit ELF-style symbol sizes, so infer contiguous
    ranges from sorted unique addresses in `nm -n -m` bounded by the
    `__TEXT,__text` section size from `otool -l`. For universal (fat)
    binaries, select a single architecture slice for both commands so
    symbols and bounds never mix slices.
    """
    arch = _select_macho_arch(lib)
    arch_args = ["-arch", arch] if arch else []
    try:
        nm_out = subprocess.run(["nm", *arch_args, "-n", "-m", str(lib)],
                                capture_output=True, text=True)
        ot_out = subprocess.run(["otool", *arch_args, "-l", str(lib)],
                                capture_output=True, text=True)
    except OSError:
        return []
    if nm_out.returncode != 0 or ot_out.returncode != 0:
        return []
    sect_matches = _MACHO_TEXT_SECT_RE.findall(ot_out.stdout)
    if len(sect_matches) != 1:
        return []
    text_addr = int(sect_matches[0][0], 16)
    text_size = int(sect_matches[0][1], 16)
    text_end = text_addr + text_size
    if text_size <= 0:
        return []
    entries = []
    seen_addrs = set()
    for line in nm_out.stdout.splitlines():
        sym_match = _MACHO_TEXT_SYM_RE.match(line)
        if not sym_match:
            continue
        addr = int(sym_match.group(1), 16)
        if addr < text_addr or addr >= text_end or addr in seen_addrs:
            continue
        seen_addrs.add(addr)
        entries.append((addr, sym_match.group(2)))
    if not entries:
        return []
    entries.sort(key=lambda pair: pair[0])
    sizes = []
    raw_names = []
    for idx, (addr, sym) in enumerate(entries):
        nxt = entries[idx + 1][0] if idx + 1 < len(entries) else text_end
        if nxt > addr:
            sizes.append(nxt - addr)
            raw_names.append(sym)
    return list(zip(sizes, _demangle_names(raw_names)))


def symbol_sizes(lib):
    """(size, demangled name) for every sized symbol in the object."""
    out = subprocess.run(["nm", "--print-size", "--demangle", str(lib)],
                         capture_output=True, text=True)
    if out.returncode or not out.stdout.strip():
        # Apple's nm spells the long options differently.
        out = subprocess.run(["nm", "-S", "-C", str(lib)],
                             capture_output=True, text=True)
    rows = []
    for line in out.stdout.splitlines():
        parts = line.split(maxsplit=3)
        if len(parts) < 4:
            continue
        try:
            size = int(parts[1], 16)
        except ValueError:
            continue
        if size:
            rows.append((size, parts[3]))
    if not rows:
        rows = _macho_symbol_sizes(lib)
    return rows


def attribute(rows):
    buckets = collections.Counter()
    for size, name in rows:
        for label, pattern in RULES:
            if pattern.search(name):
                buckets[label] += size
                break
        else:
            buckets["unattributed"] += size
    return buckets


def main(argv):
    if not argv:
        raise SystemExit(__doc__)
    lib = pathlib.Path(argv[0])
    rows = symbol_sizes(lib)
    if not rows:
        raise SystemExit(
            f"{lib}: no sized symbols. Already stripped? This has to run "
            "before tools/build_wheel.sh strips the library.")
    buckets = attribute(rows)
    total = sum(buckets.values())
    on_disk = lib.stat().st_size
    lines = [f"Attributed {total / 1048576:.2f} MB of symbols in a "
             f"{on_disk / 1048576:.2f} MB library.", "",
             "| | | |", "| --- | ---: | ---: |"]
    for label, size in buckets.most_common():
        lines.append(f"| {label} | {size / 1048576:.2f} MB | "
                     f"{100.0 * size / total:.1f}% |")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
