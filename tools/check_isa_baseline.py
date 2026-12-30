#!/usr/bin/env python3
"""Fail when a binary contains instructions beyond the x86-64 baseline.

CPUID-guarded rdrand/rdseed, tzcnt (which decodes as rep bsf on older CPUs),
the CET shadow-stack no-ops, and non-FMA AVX/AVX2 instructions confined
strictly to the dedicated .stanli_avx2 / __stanli_avx2 section (and, when
unstripped, strictly to the explicitly allowlisted CPUID-guarded kernel
symbols in stanli::avx2::) are allowed. FMA instructions are rejected
everywhere.
"""

import argparse
import re
import shutil
import subprocess
import sys

PREFIXES = {
    "lock", "rep", "repz", "repnz", "repe", "repne", "notrack", "bnd", "data16",
    "addr32", "rex64", "cs", "ds", "es", "ss", "fs", "gs", "xacquire", "xrelease",
}
VEX_EXCLUDED = {
    "verr", "verw", "vmcall", "vmclear", "vmfunc", "vmlaunch", "vmload", "vmmcall",
    "vmptrld", "vmptrst", "vmread", "vmresume", "vmrun", "vmsave", "vmwrite",
    "vmxoff", "vmxon",
}
FMA_PREFIXES = ("vfmadd", "vfmsub", "vfnmadd", "vfnmsub", "vfmaddsub", "vfmsubadd")
AVX512_MASK_RE = re.compile(
    r"^k(?:mov|and|andn|or|xor|xnor|not|add|shiftl|shiftr|test|ortest|unpck)[bwdq]?$"
)
AVX512_KREG_RE = re.compile(r"%k[0-7]\b")
EXTENSIONS = {
    "bmi1": {"andn", "bextr", "blsi", "blsmsk", "blsr"},
    "bmi2": {"bzhi", "mulx", "pdep", "pext", "rorx", "sarx", "shlx", "shrx"},
    "lzcnt": {"lzcnt"},
    "popcnt": {"popcnt"},
    "movbe": {"movbe"},
    "adx": {"adcx", "adox"},
    "cx16": {"cmpxchg16b"},
    "sse3": {
        "addsubpd", "addsubps", "haddpd", "haddps", "hsubpd", "hsubps", "movddup",
        "movshdup", "movsldup", "lddqu", "fisttp",
    },
    "ssse3": {
        "pshufb", "phaddw", "phaddd", "phaddsw", "phsubw", "phsubd", "phsubsw",
        "pmaddubsw", "pmulhrsw", "psignb", "psignw", "psignd", "pabsb", "pabsw",
        "pabsd", "palignr",
    },
    "sse4.1": {
        "blendpd", "blendps", "blendvpd", "blendvps", "pblendvb", "pblendw", "dpps",
        "dppd", "extractps", "insertps", "movntdqa", "mpsadbw", "packusdw",
        "pcmpeqq", "pextrb", "pextrd", "pextrq", "pinsrb", "pinsrd", "pinsrq",
        "pmaxsb", "pmaxsd", "pmaxud", "pmaxuw", "pminsb", "pminsd", "pminud",
        "pminuw", "pmovsxbw", "pmovsxbd", "pmovsxbq", "pmovsxwd", "pmovsxwq",
        "pmovsxdq", "pmovzxbw", "pmovzxbd", "pmovzxbq", "pmovzxwd", "pmovzxwq",
        "pmovzxdq", "pmuldq", "pmulld", "ptest", "roundpd", "roundps", "roundsd",
        "roundss", "phminposuw",
    },
    "sse4.2": {"pcmpgtq", "pcmpestri", "pcmpestrm", "pcmpistri", "pcmpistrm", "crc32"},
    "aes": {"aesenc", "aesenclast", "aesdec", "aesdeclast", "aesimc", "aeskeygenassist"},
    "pclmul": {"pclmulqdq"},
    "sha": {
        "sha1rnds4", "sha1nexte", "sha1msg1", "sha1msg2", "sha256rnds2",
        "sha256msg1", "sha256msg2",
    },
}
LOOKUP = {m: ext for ext, names in EXTENSIONS.items() for m in names}
ROW = re.compile(r"^\s*([0-9a-f]+):\s*(.*)$")
RAW_BYTES = re.compile(r"^(?:[0-9a-f]{2}\s*)+$")
SYMBOL = re.compile(r"^[0-9a-f]+ <(.*)>:$")
SECTION = re.compile(r"^Disassembly of section ([^:]+):$")
ALLOWED_AVX2_SECTIONS = frozenset({".stanli_avx2", "__stanli_avx2", "__TEXT,__stanli_avx2"})


def mnemonic_and_operands(text):
    fields = text.split("\t")
    if len(fields) > 1 and RAW_BYTES.match(fields[0]):
        fields = fields[1:]
    tokens = " ".join(fields).split()
    while tokens and tokens[0] in PREFIXES:
        tokens = tokens[1:]
    if not tokens:
        return "", ""
    return tokens[0].lower(), " ".join(tokens[1:])


def classify(mnemonic, operands):
    if mnemonic.startswith("v") and mnemonic not in VEX_EXCLUDED:
        if (
            "zmm" in operands
            or "%k" in operands
            or "{" in operands
            or re.search(r"[xy]mm(1[6-9]|2\d|3[01])\b", operands)
        ):
            return "avx512"
        if mnemonic.startswith(FMA_PREFIXES):
            return "fma"
        return "avx"
    if AVX512_MASK_RE.match(mnemonic) or AVX512_KREG_RE.search(operands):
        return "avx512"
    if mnemonic in LOOKUP:
        return LOOKUP[mnemonic]
    if mnemonic[-1:] in "bwlq" and mnemonic[:-1] in LOOKUP:
        return LOOKUP[mnemonic[:-1]]
    return None


ALLOWED_AVX_EXTENSIONS = frozenset({"avx"})
GUARDED_AVX2_KERNELS = frozenset(
    {
        "exp_tab_vec",
        "gp_sq_dist",
        "gp_iso_eval_arg",
        "dgemm_into",
        "dgemv_into",
        "cholesky_lower_inplace",
    }
)
_MANGLED_AVX2_RE = re.compile(r"^_Z(?:NK?)?6stanli4avx2(\d+)([a-z0-9_]+)E.+")
_DEMANGLED_AVX2_RE = re.compile(r"^stanli::avx2::([A-Za-z0-9_]+)(?:[<(.\s]|$)")
_C_AVX2_RE = re.compile(r"^_?stanli_avx2_([A-Za-z0-9_]+?)(?:\.|$)")


def is_guarded_avx2_symbol(symbol):
    if not symbol:
        return False
    # Handle Mach-O's extra leading underscore alongside ELF symbols.
    mangled = symbol[1:] if symbol.startswith("__Z") else symbol
    m = _MANGLED_AVX2_RE.match(mangled)
    if m:
        length = int(m.group(1))
        name = m.group(2)
        return len(name) == length and name in GUARDED_AVX2_KERNELS
    m = _DEMANGLED_AVX2_RE.match(symbol)
    if m:
        return m.group(1) in GUARDED_AVX2_KERNELS
    m = _C_AVX2_RE.match(symbol)
    if m:
        return m.group(1) in GUARDED_AVX2_KERNELS
    return False


def scan_lines_with_count(lines):
    hits = {}
    row_count = 0
    section = None
    symbol = None
    for line in lines:
        line = line.rstrip("\n")
        sec = SECTION.match(line)
        if sec:
            section = sec.group(1).strip()
            symbol = None
            continue
        sym = SYMBOL.match(line)
        if sym:
            symbol = sym.group(1)
            continue
        row = ROW.match(line)
        if not row:
            continue
        mnemonic, operands = mnemonic_and_operands(row.group(2))
        if not mnemonic:
            continue
        row_count += 1
        extension = classify(mnemonic, operands)
        if extension:
            in_avx2_section = section in ALLOWED_AVX2_SECTIONS
            stripped_or_guarded = (
                symbol is None
                or symbol == ""
                or symbol == section
                or is_guarded_avx2_symbol(symbol)
            )
            if (
                extension in ALLOWED_AVX_EXTENSIONS
                and in_avx2_section
                and stripped_or_guarded
            ):
                continue
            hits.setdefault(extension, []).append(
                (int(row.group(1), 16), line.strip(), symbol)
            )
    return hits, row_count


def scan_lines(lines):
    hits, _ = scan_lines_with_count(lines)
    return hits


def find_objdump():
    return (
        shutil.which("llvm-objdump")
        or shutil.which("objdump")
        or sys.exit("no objdump found")
    )


def scan_file_with_count(path, objdump):
    with subprocess.Popen(
        [objdump, "-d", "--no-show-raw-insn", path],
        stdout=subprocess.PIPE,
        text=True,
        errors="replace",
        bufsize=1 << 20,
    ) as process:
        hits, row_count = scan_lines_with_count(process.stdout)
    if process.returncode != 0:
        raise RuntimeError(f"{objdump} failed on {path}")
    return hits, row_count


def scan_file(path, objdump):
    hits, _ = scan_file_with_count(path, objdump)
    return hits



def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--objdump")
    parser.add_argument("--examples", type=int, default=5)
    parser.add_argument("binaries", nargs="+")
    args = parser.parse_args(argv)
    objdump = args.objdump or find_objdump()
    failed = False
    for path in args.binaries:
        hits, row_count = scan_file_with_count(path, objdump)
        if row_count == 0:
            failed = True
            print(f"{path}: no instructions decoded")
            continue
        if not hits:
            print(f"{path}: x86-64 baseline")
            continue
        failed = True
        total = sum(len(rows) for rows in hits.values())
        print(f"{path}: {total} instructions beyond the x86-64 baseline")
        for extension, rows in sorted(hits.items()):
            print(f"  {extension}: {len(rows)}")
            for address, text, symbol in rows[: args.examples]:
                print(f"    {text}" + (f"  in {symbol}" if symbol else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
