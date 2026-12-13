#!/usr/bin/env python3
"""Fail when a binary contains instructions beyond the x86-64 baseline.

CPUID-guarded rdrand/rdseed, tzcnt (which decodes as rep bsf on older CPUs)
and the CET shadow-stack no-ops are allowed.

A runtime built with -DSTANLI_AVX2_KERNELS=ON carries AVX2 copies of some
kernels that are selected at run time. For that build pass the linker map
(--map) and the pattern naming the AVX2 objects (--allow-object): newer
instructions are then allowed only inside input sections from those objects,
and, because that code must never run unless the CPU has been checked, no
load-time initializer may point into it.
"""

import argparse
import bisect
import re
import shutil
import struct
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
    if mnemonic in LOOKUP:
        return LOOKUP[mnemonic]
    if mnemonic[-1:] in "bwlq" and mnemonic[:-1] in LOOKUP:
        return LOOKUP[mnemonic[:-1]]
    return None


def scan_lines(lines):
    hits = {}
    symbol = None
    for line in lines:
        line = line.rstrip("\n")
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
        extension = classify(mnemonic, operands)
        if extension:
            hits.setdefault(extension, []).append(
                (int(row.group(1), 16), line.strip(), symbol)
            )
    return hits


def find_objdump():
    return (
        shutil.which("llvm-objdump")
        or shutil.which("objdump")
        or sys.exit("no objdump found")
    )


def scan_file(path, objdump):
    with subprocess.Popen(
        [objdump, "-d", "--no-show-raw-insn", path],
        stdout=subprocess.PIPE,
        text=True,
        errors="replace",
        bufsize=1 << 20,
    ) as process:
        hits = scan_lines(process.stdout)
    if process.returncode != 0:
        raise RuntimeError(f"{objdump} failed on {path}")
    return hits


# A GNU ld map line for an input section: the section name may share the line
# with its address and size, or sit alone on the line before.
MAP_SECTION = re.compile(r"^\s+(?:\S+\s+)?0x([0-9a-f]+)\s+0x([0-9a-f]+)\s+(\S+)")


def allowed_ranges(map_lines, object_pattern):
    """Sorted (start, end) of input sections that came from matching objects.

    Sections the linker discarded are listed at address 0 and are skipped.
    """
    pattern = re.compile(object_pattern)
    ranges = []
    for line in map_lines:
        row = MAP_SECTION.match(line)
        if not row:
            continue
        start, size = int(row.group(1), 16), int(row.group(2), 16)
        if start and size and pattern.search(row.group(3).rsplit("/", 1)[-1]):
            ranges.append((start, start + size))
    return sorted(ranges)


def in_ranges(ranges, address):
    index = bisect.bisect_right([start for start, _ in ranges], address) - 1
    return index >= 0 and ranges[index][0] <= address < ranges[index][1]


def split_hits(hits, ranges):
    """Return (allowed, leaks), each shaped like scan_lines' result."""
    allowed, leaks = {}, {}
    for extension, rows in hits.items():
        for row in rows:
            target = allowed if in_ranges(ranges, row[0]) else leaks
            target.setdefault(extension, []).append(row)
    return allowed, leaks


ELF_MAGIC = b"\x7fELF"
ELFCLASS64 = 2
ELFDATA2LSB = 1
SHN_UNDEF = 0
SHN_XINDEX = 0xFFFF
SHT_SYMTAB = 2
SHT_RELA = 4
SHT_NOBITS = 8
SHT_DYNSYM = 11
SHT_INIT_ARRAY = 14
SHT_PREINIT_ARRAY = 16
SHT_RELR = 19

R_X86_64_NONE = 0
R_X86_64_64 = 1
R_X86_64_RELATIVE = 8
R_X86_64_IRELATIVE = 37

EHDR_FMT = "<16sHHIQQQIHHHHHH"
SHDR_FMT = "<IIQQQQIIQQ"
RELA_FMT = "<QQq"
SYM_FMT = "<IBBHQQ"


def _read_exact(handle, offset, size, what):
    if offset < 0 or size < 0:
        raise ValueError(f"invalid {what} bounds")
    handle.seek(offset)
    data = handle.read(size)
    if len(data) != size:
        raise ValueError(f"truncated ELF while reading {what}")
    return data


def _parse_elf64_sections(handle):
    ehdr = struct.unpack(EHDR_FMT, _read_exact(handle, 0, 64, "ELF header"))
    ident = ehdr[0]
    if ident[:4] != ELF_MAGIC:
        raise ValueError("not an ELF file")
    if ident[4] != ELFCLASS64 or ident[5] != ELFDATA2LSB:
        raise ValueError("expected little-endian ELF64 binary")
    shoff, shentsize, shnum, shstrndx = ehdr[6], ehdr[11], ehdr[12], ehdr[13]
    if shoff == 0:
        raise ValueError("ELF binary has no section header table")
    if shentsize < 64:
        raise ValueError(f"invalid ELF64 section header size {shentsize}")
    if shnum == 0 or shstrndx == SHN_XINDEX:
        sh0 = struct.unpack(SHDR_FMT, _read_exact(handle, shoff, 64, "section header 0"))
        if shnum == 0:
            shnum = sh0[5]
        if shstrndx == SHN_XINDEX:
            shstrndx = sh0[6]
    if shnum == 0 or shstrndx >= shnum:
        raise ValueError("invalid ELF64 section header table metadata")
    raw_shdrs = _read_exact(handle, shoff, shnum * shentsize, "section header table")
    sections = []
    for i in range(shnum):
        base = i * shentsize
        sh = struct.unpack(SHDR_FMT, raw_shdrs[base : base + 64])
        sections.append({
            "sh_name": sh[0],
            "sh_type": sh[1],
            "sh_flags": sh[2],
            "sh_addr": sh[3],
            "sh_offset": sh[4],
            "sh_size": sh[5],
            "sh_link": sh[6],
            "sh_info": sh[7],
            "sh_addralign": sh[8],
            "sh_entsize": sh[9],
        })
    shstr_sec = sections[shstrndx]
    shstrtab = _read_exact(
        handle, shstr_sec["sh_offset"], shstr_sec["sh_size"], ".shstrtab"
    )
    for sec in sections:
        off = sec["sh_name"]
        if off >= len(shstrtab):
            sec["name"] = ""
        else:
            end = shstrtab.find(b"\x00", off)
            raw_name = shstrtab[off:] if end == -1 else shstrtab[off:end]
            sec["name"] = raw_name.decode("utf-8", errors="replace")
    return sections


def _is_init_array_section(sec):
    name = sec["name"]
    if name in (".init_array", ".preinit_array"):
        return True
    if name.startswith((".init_array.", ".preinit_array.")):
        return True
    if sec["sh_type"] == SHT_PREINIT_ARRAY:
        return True
    return False


def _load_symtab(handle, sections, symtab_idx, cache):
    if symtab_idx in cache:
        return cache[symtab_idx]
    if symtab_idx <= 0 or symtab_idx >= len(sections):
        symtab_idx = next(
            (i for i, s in enumerate(sections) if s["sh_type"] == SHT_DYNSYM),
            None,
        )
        if symtab_idx is None:
            symtab_idx = next(
                (i for i, s in enumerate(sections) if s["sh_type"] == SHT_SYMTAB),
                None,
            )
        if symtab_idx is None:
            raise ValueError("R_X86_64_64 relocation has no associated symbol table")
    sec = sections[symtab_idx]
    entsize = sec["sh_entsize"] or 24
    if entsize < 24 or sec["sh_size"] % entsize != 0:
        raise ValueError(f"invalid symbol table entry size {entsize}")
    data = _read_exact(handle, sec["sh_offset"], sec["sh_size"], sec["name"] or "symtab")
    entry = (data, entsize, sec["sh_size"] // entsize)
    cache[symtab_idx] = entry
    return entry


def init_array_targets(path):
    """Return addresses that load-time initializers (.init_array, .preinit_array)
    point at, parsed directly from the ELF64 binary.

    Handles .rela.dyn (R_X86_64_RELATIVE, R_X86_64_IRELATIVE, R_X86_64_64),
    .relr.dyn (SHT_RELR packed relative relocations), and static non-PIE
    entries stored directly in the initializer section bytes. Raises ValueError
    or OSError if the ELF64 binary cannot be read or parsed.
    """
    with open(path, "rb") as handle:
        sections = _parse_elf64_sections(handle)
        init_sections = [
            sec for sec in sections
            if _is_init_array_section(sec) and sec["sh_size"] > 0
        ]
        if not init_sections:
            return []

        slot_raw = {}
        init_ranges = []
        for sec in init_sections:
            size = sec["sh_size"]
            if size % 8 != 0:
                raise ValueError(
                    f"section {sec['name']!r} size {size} is not a multiple of 8"
                )
            if sec["sh_type"] == SHT_NOBITS:
                raw = b"\x00" * size
            else:
                raw = _read_exact(handle, sec["sh_offset"], size, sec["name"])
            base = sec["sh_addr"]
            for i, (val,) in enumerate(struct.iter_unpack("<Q", raw)):
                slot_raw[base + i * 8] = val
            init_ranges.append((base, base + size))

        min_init = min(low for low, _ in init_ranges)
        max_init = max(high for _, high in init_ranges)
        targets = []
        relocated_slots = set()
        symtab_cache = {}

        for sec in sections:
            if sec["sh_type"] == SHT_RELA and sec["sh_size"] > 0:
                entsize = sec["sh_entsize"] or 24
                if entsize < 24 or sec["sh_size"] % entsize != 0:
                    raise ValueError(f"invalid RELA entry size {entsize}")
                raw = _read_exact(handle, sec["sh_offset"], sec["sh_size"], sec["name"] or "RELA")
                if entsize == 24:
                    entries = struct.iter_unpack(RELA_FMT, raw)
                else:
                    entries = (
                        struct.unpack(RELA_FMT, raw[off : off + 24])
                        for off in range(0, len(raw), entsize)
                    )
                for r_offset, r_info, r_addend in entries:
                    if not (min_init <= r_offset < max_init and r_offset in slot_raw):
                        continue
                    r_type = r_info & 0xFFFFFFFF
                    if r_type == R_X86_64_NONE:
                        continue
                    relocated_slots.add(r_offset)
                    if r_type in (R_X86_64_RELATIVE, R_X86_64_IRELATIVE):
                        targets.append(r_addend & 0xFFFFFFFFFFFFFFFF)
                    elif r_type == R_X86_64_64:
                        r_sym = r_info >> 32
                        sym_data, sym_entsize, sym_count = _load_symtab(
                            handle, sections, sec["sh_link"], symtab_cache
                        )
                        if r_sym >= sym_count:
                            raise ValueError(
                                f"R_X86_64_64 symbol index {r_sym} out of range ({sym_count})"
                            )
                        sym_off = r_sym * sym_entsize
                        _, _, _, st_shndx, st_value, _ = struct.unpack(
                            SYM_FMT, sym_data[sym_off : sym_off + 24]
                        )
                        if st_shndx != SHN_UNDEF:
                            targets.append((st_value + r_addend) & 0xFFFFFFFFFFFFFFFF)
                    else:
                        raise ValueError(
                            f"unsupported relocation type {r_type} at 0x{r_offset:x} "
                            "in load-time initializer section"
                        )
            elif sec["sh_type"] == SHT_RELR and sec["sh_size"] > 0:
                entsize = sec["sh_entsize"] or 8
                if entsize != 8 or sec["sh_size"] % 8 != 0:
                    raise ValueError(f"invalid RELR entry size {entsize}")
                raw = _read_exact(handle, sec["sh_offset"], sec["sh_size"], sec["name"] or "RELR")
                where = 0
                for (entry,) in struct.iter_unpack("<Q", raw):
                    if (entry & 1) == 0:
                        where = entry
                        if min_init <= where < max_init and where in slot_raw:
                            relocated_slots.add(where)
                            targets.append(slot_raw[where])
                        where += 8
                    else:
                        bitmap = entry >> 1
                        if where + 63 * 8 > min_init and where < max_init:
                            bit_idx = 0
                            while bitmap:
                                if bitmap & 1:
                                    addr = where + bit_idx * 8
                                    if addr in slot_raw:
                                        relocated_slots.add(addr)
                                        targets.append(slot_raw[addr])
                                bitmap >>= 1
                                bit_idx += 1
                        where += 63 * 8

        for addr, val in slot_raw.items():
            if addr not in relocated_slots and val not in (0, 0xFFFFFFFFFFFFFFFF):
                targets.append(val)

        return targets


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--objdump")
    parser.add_argument("--examples", type=int, default=5)
    parser.add_argument("--map", help="linker map of the single binary checked")
    parser.add_argument("--allow-object", default="avx2",
                        help="pattern for objects whose code may use newer "
                        "instructions (with --map)")
    parser.add_argument("binaries", nargs="+")
    args = parser.parse_args(argv)
    objdump = args.objdump or find_objdump()
    if args.map and len(args.binaries) != 1:
        parser.error("--map describes one binary")
    ranges = None
    if args.map:
        with open(args.map, errors="replace") as map_file:
            ranges = allowed_ranges(map_file, args.allow_object)
        if not ranges:
            parser.error(f"no input sections from objects matching "
                         f"{args.allow_object!r} in {args.map}")
    failed = False
    for path in args.binaries:
        hits = scan_file(path, objdump)
        if ranges is not None:
            allowed, hits = split_hits(hits, ranges)
            count = sum(len(rows) for rows in allowed.values())
            print(f"{path}: {count} instructions beyond the baseline, all inside "
                  f"objects matching {args.allow_object!r}")
            try:
                targets = init_array_targets(path)
            except (OSError, ValueError) as exc:
                failed = True
                print(f"  load-time initializer check failed: {exc}")
            else:
                bad = [t for t in targets if in_ranges(ranges, t)]
                if bad:
                    failed = True
                    print(f"  {len(bad)} load-time initializers point into the "
                          "AVX2 objects; they would run on every CPU")
        if not hits:
            if ranges is None:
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
