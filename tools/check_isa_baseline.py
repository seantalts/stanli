#!/usr/bin/env python3
"""Fail when a binary contains instructions beyond the x86-64 baseline.

CPUID-guarded rdrand/rdseed, tzcnt (which decodes as rep bsf on older CPUs)
and the CET shadow-stack no-ops are allowed.

A runtime built with -DSTANLI_AVX2_KERNELS=ON carries AVX2 copies of some
kernels that are selected at run time. For that build pass the linker map
(--map) and the pattern naming the AVX2 objects (--allow-object): newer
instructions are then allowed only inside input sections from those objects,
and, because that code must never run unless the CPU has been checked, no
load-time initializer or IFUNC resolver may point into it.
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


# ELF64 constants (System V gABI and the x86-64 psABI).
ELF_MAGIC = b"\x7fELF"
ELFCLASS64 = 2
ELFDATA2LSB = 1
EV_CURRENT = 1
EM_X86_64 = 62
ET_EXEC = 2
ET_DYN = 3
PT_LOAD = 1
PT_DYNAMIC = 2
PN_XNUM = 0xFFFF
SHN_UNDEF = 0
SHN_XINDEX = 0xFFFF
SHT_SYMTAB = 2
SHT_STRTAB = 3
SHT_RELA = 4
SHT_NOBITS = 8
SHT_REL = 9
SHT_DYNSYM = 11
SHT_INIT_ARRAY = 14
SHT_PREINIT_ARRAY = 16
SHT_RELR = 19
SHF_ALLOC = 0x2
STT_GNU_IFUNC = 10

DT_NULL = 0
DT_PLTRELSZ = 2
DT_HASH = 4
DT_SYMTAB = 6
DT_RELA = 7
DT_RELASZ = 8
DT_RELAENT = 9
DT_SYMENT = 11
DT_INIT = 12
DT_REL = 17
DT_PLTREL = 20
DT_JMPREL = 23
DT_INIT_ARRAY = 25
DT_INIT_ARRAYSZ = 27
DT_PREINIT_ARRAY = 32
DT_PREINIT_ARRAYSZ = 33
DT_RELRSZ = 35
DT_RELR = 36
DT_RELRENT = 37

R_X86_64_NONE = 0
R_X86_64_64 = 1
R_X86_64_GLOB_DAT = 6
R_X86_64_JUMP_SLOT = 7
R_X86_64_RELATIVE = 8
R_X86_64_IRELATIVE = 37

EHDR_FMT = "<16sHHIQQQIHHHHHH"
PHDR_FMT = "<IIQQQQQQ"
SHDR_FMT = "<IIQQQQIIQQ"
DYN_FMT = "<qQ"
RELA_FMT = "<QQq"
SYM_FMT = "<IBBHQQ"
EHDR_SIZE, PHDR_SIZE, SHDR_SIZE = 64, 56, 64
DYN_SIZE, RELA_SIZE, RELR_SIZE, SYM_SIZE = 16, 24, 8, 24
MASK64 = (1 << 64) - 1


class Elf64:
    """A strictly validated little-endian x86-64 ELF64 executable or shared
    library. Every malformation raises ValueError, and every read is checked
    against the file size before it is made."""

    def __init__(self, handle):
        self.handle = handle
        handle.seek(0, 2)
        self.size = handle.tell()
        ehdr = struct.unpack(EHDR_FMT, self.read(0, EHDR_SIZE, "ELF header"))
        (ident, self.e_type, machine, version, _, phoff, shoff, _, ehsize,
         phentsize, phnum, shentsize, shnum, shstrndx) = ehdr
        if ident[:4] != ELF_MAGIC:
            raise ValueError("not an ELF file")
        if ident[4] != ELFCLASS64 or ident[5] != ELFDATA2LSB:
            raise ValueError("expected a little-endian ELF64 binary")
        if ident[6] != EV_CURRENT or version != EV_CURRENT:
            raise ValueError("unknown ELF version")
        if machine != EM_X86_64:
            raise ValueError(f"e_machine {machine} is not x86-64 ({EM_X86_64})")
        if self.e_type not in (ET_EXEC, ET_DYN):
            raise ValueError(f"e_type {self.e_type} is not ET_EXEC or ET_DYN")
        if ehsize < EHDR_SIZE:
            raise ValueError(f"e_ehsize {ehsize} is smaller than the ELF64 header "
                             f"({EHDR_SIZE} bytes)")
        # Section names, or None when e_shstrndx is SHN_UNDEF: a dynamic
        # binary may drop its section name table, since ld.so never reads it.
        self.names = None
        self.sections = self._sections(shoff, shentsize, shnum, shstrndx)
        if phnum == PN_XNUM:
            if not self.sections:
                raise ValueError("e_phnum is PN_XNUM but there is no section 0")
            phnum = self.sections[0]["sh_info"]
        self.segments = []
        if phnum:
            if phentsize != PHDR_SIZE:
                raise ValueError(f"invalid ELF64 program header size {phentsize}")
            raw = self.read(phoff, phnum * PHDR_SIZE, "program header table")
            for p_type, _, p_offset, p_vaddr, _, p_filesz, p_memsz, _ in (
                struct.iter_unpack(PHDR_FMT, raw)
            ):
                if p_type in (PT_LOAD, PT_DYNAMIC):
                    if p_filesz > p_memsz:
                        raise ValueError("segment p_filesz exceeds p_memsz")
                    self.check(p_offset, p_filesz, "segment")
                    self.segments.append((p_type, p_offset, p_vaddr, p_filesz))

    def check(self, offset, size, what):
        if offset < 0 or size < 0 or offset + size > self.size:
            raise ValueError(f"{what} [{offset:#x}, +{size:#x}) lies outside the "
                             f"{self.size:#x}-byte file")

    def read(self, offset, size, what):
        self.check(offset, size, what)
        self.handle.seek(offset)
        data = self.handle.read(size)
        if len(data) != size:
            raise ValueError(f"short read of {what}")
        return data

    def _sections(self, shoff, shentsize, shnum, shstrndx):
        if shoff == 0:
            if shnum or shstrndx:
                raise ValueError("section header counts without a section table")
            return []
        if shentsize != SHDR_SIZE:
            raise ValueError(f"invalid ELF64 section header size {shentsize}")
        sh0 = struct.unpack(SHDR_FMT, self.read(shoff, SHDR_SIZE, "section header 0"))
        if shnum == 0:
            shnum = sh0[5]
        if shstrndx == SHN_XINDEX:
            shstrndx = sh0[6]
        if shnum == 0:
            raise ValueError("section header table has no entries")
        raw = self.read(shoff, shnum * SHDR_SIZE, "section header table")
        keys = ("sh_name", "sh_type", "sh_flags", "sh_addr", "sh_offset",
                "sh_size", "sh_link", "sh_info", "sh_addralign", "sh_entsize")
        sections = [dict(zip(keys, sh)) for sh in struct.iter_unpack(SHDR_FMT, raw)]
        if shstrndx == SHN_UNDEF:
            return sections
        if not shstrndx < shnum or sections[shstrndx]["sh_type"] != SHT_STRTAB:
            raise ValueError(f"e_shstrndx {shstrndx} does not name a SHT_STRTAB section")
        strtab = self.section_bytes(sections[shstrndx], "section name table")
        for sec in sections:
            start = sec["sh_name"]
            end = strtab.find(b"\x00", start)
            if start >= len(strtab) or end < 0:
                raise ValueError(f"section name offset {start} is not a NUL-terminated "
                                 "string in the section name table")
            sec["name"] = strtab[start:end].decode("utf-8", errors="replace")
        self.names = True
        return sections

    def section_bytes(self, sec, what):
        if sec["sh_type"] == SHT_NOBITS:
            raise ValueError(f"{what} is SHT_NOBITS and has no file contents")
        return self.read(sec["sh_offset"], sec["sh_size"], what)

    def dynamic(self):
        """The PT_DYNAMIC entries as {tag: value}, or None for a static binary."""
        found = [seg for seg in self.segments if seg[0] == PT_DYNAMIC]
        if not found:
            return None
        if len(found) > 1:
            raise ValueError("more than one PT_DYNAMIC segment")
        _, offset, _, filesz = found[0]
        tags = {}
        for tag, value in struct.iter_unpack(
            DYN_FMT, self.read(offset, filesz - filesz % DYN_SIZE, "PT_DYNAMIC")
        ):
            if tag == DT_NULL:
                return tags
            if tag in DYNAMIC_TAGS and tag in tags:
                raise ValueError(f"PT_DYNAMIC repeats tag {tag}")
            tags[tag] = value
        raise ValueError("PT_DYNAMIC has no DT_NULL terminator")

    def vread(self, vaddr, size, what):
        """Read size bytes at a link-time virtual address through PT_LOAD."""
        for p_type, p_offset, p_vaddr, p_filesz in self.segments:
            if p_type == PT_LOAD and p_vaddr <= vaddr and vaddr + size <= p_vaddr + p_filesz:
                return self.read(p_offset + vaddr - p_vaddr, size, what)
        raise ValueError(f"{what} at {vaddr:#x} (+{size:#x}) is not in a file-backed "
                         "PT_LOAD segment")


DYNAMIC_TAGS = {
    DT_PLTRELSZ, DT_HASH, DT_SYMTAB, DT_RELA, DT_RELASZ, DT_RELAENT, DT_SYMENT, DT_INIT,
    DT_REL, DT_PLTREL, DT_JMPREL, DT_INIT_ARRAY, DT_INIT_ARRAYSZ,
    DT_PREINIT_ARRAY, DT_PREINIT_ARRAYSZ, DT_RELRSZ, DT_RELR, DT_RELRENT,
}


def decode_relr(words):
    """Addresses relocated by a SHT_RELR table (gABI packed relative relocs)."""
    addresses = []
    where = None
    for word in words:
        if word & 1 == 0:
            addresses.append(word)
            where = word + 8
            continue
        if where is None:
            raise ValueError("RELR table starts with a bitmap and no base address")
        bitmap, slot = word >> 1, where
        while bitmap:
            if bitmap & 1:
                addresses.append(slot)
            bitmap >>= 1
            slot += 8
        where += 63 * 8
    return addresses


def _sized_table(dyn, addr_tag, size_tag, ent_tag, entsize, what):
    """(vaddr, size) of a dynamic table, or None, checking its entry size."""
    if addr_tag not in dyn:
        if size_tag in dyn and dyn[size_tag]:
            raise ValueError(f"{what} size given without its address")
        return None
    if size_tag not in dyn:
        raise ValueError(f"{what} address given without its size")
    if ent_tag is not None and dyn.get(ent_tag) != entsize:
        raise ValueError(f"{what} entry size {dyn.get(ent_tag)} is not {entsize}")
    if dyn[size_tag] % entsize:
        raise ValueError(f"{what} size {dyn[size_tag]} is not a multiple of {entsize}")
    return dyn[addr_tag], dyn[size_tag]


class _Symbols:
    """Symbol lookups by index, read on demand from one symbol table of
    count entries (None when only the end of its PT_LOAD bounds it)."""

    def __init__(self, read_entry, count):
        self.read_entry = read_entry
        self.count = count
        self.cache = {}

    def __call__(self, index):
        if self.count is not None and index >= self.count:
            raise ValueError(f"symbol index {index} is out of range for a "
                             f"{self.count}-entry symbol table")
        if index not in self.cache:
            _, info, _, shndx, value, _ = struct.unpack(SYM_FMT, self.read_entry(index))
            self.cache[index] = (info & 0xF, shndx, value)
        return self.cache[index]


def _relocation_targets(relas, symbols, slots, relocated):
    """Targets of RELA entries: what an initializer slot will hold and the
    resolver of every IFUNC, since the loader calls those on every CPU."""
    targets = []
    for r_offset, r_info, r_addend in relas:
        r_type, r_sym = r_info & 0xFFFFFFFF, r_info >> 32
        in_slot = r_offset in slots
        if r_type == R_X86_64_NONE:
            continue
        if in_slot:
            relocated.add(r_offset)
        if r_type in (R_X86_64_RELATIVE, R_X86_64_IRELATIVE):
            # RELATIVE: the slot holds base + addend. IRELATIVE: the loader
            # calls the resolver at base + addend.
            if in_slot or r_type == R_X86_64_IRELATIVE:
                targets.append(r_addend & MASK64)
            continue
        symbol = None
        if r_sym:
            if symbols is None:
                raise ValueError(f"relocation type {r_type} at {r_offset:#x} has no "
                                 "symbol table")
            symbol = symbols(r_sym)
            # Whatever the relocation type, binding to a defined IFUNC makes
            # the loader call its resolver at st_value.
            if symbol[1] != SHN_UNDEF and symbol[0] == STT_GNU_IFUNC:
                targets.append(symbol[2])
        if r_type in (R_X86_64_64, R_X86_64_GLOB_DAT, R_X86_64_JUMP_SLOT):
            # ld.so resolves symbol 0 (STN_UNDEF, local) to this module with
            # value 0. An import is defined in another module; the slot of an
            # IFUNC holds whatever its resolver returns.
            kind, shndx, value = symbol or (None, None, 0)
            if in_slot and shndx != SHN_UNDEF and kind != STT_GNU_IFUNC:
                addend = r_addend if r_type == R_X86_64_64 else 0
                targets.append((value + addend) & MASK64)
        elif in_slot:
            raise ValueError(f"unsupported relocation type {r_type} at {r_offset:#x} "
                             "in a load-time initializer array")
    return targets


def _dynamic_symbol_count(elf, dyn):
    """Entries in the DT_SYMTAB table: from the SHT_DYNSYM section at that
    address, else from DT_HASH's nchain, else bounded by the single PT_LOAD
    segment containing DT_SYMTAB so an out-of-range index cannot land in a
    later segment."""
    for sec in elf.sections:
        if sec["sh_type"] == SHT_DYNSYM and sec["sh_addr"] == dyn[DT_SYMTAB]:
            if sec["sh_entsize"] != SYM_SIZE or sec["sh_size"] % SYM_SIZE:
                raise ValueError(f"SHT_DYNSYM section has entry size "
                                 f"{sec['sh_entsize']} and size {sec['sh_size']}")
            return sec["sh_size"] // SYM_SIZE
    if DT_HASH in dyn:
        _, nchain = struct.unpack("<II", elf.vread(dyn[DT_HASH], 8, "DT_HASH header"))
        return nchain
    symtab = dyn[DT_SYMTAB]
    for p_type, _, p_vaddr, p_filesz in elf.segments:
        if p_type == PT_LOAD and p_vaddr <= symtab < p_vaddr + p_filesz:
            return (p_vaddr + p_filesz - symtab) // SYM_SIZE
    raise ValueError(f"DT_SYMTAB at {symtab:#x} is not inside any PT_LOAD segment")


def _dynamic_targets(elf, dyn):
    """Initializers that ld.so runs, found as ld.so finds them: through
    PT_DYNAMIC, whatever the sections are called."""
    if DT_REL in dyn:
        raise ValueError("DT_REL relocations are not used on x86-64")
    for tag, size in ((DT_RELAENT, RELA_SIZE), (DT_RELRENT, RELR_SIZE),
                      (DT_SYMENT, SYM_SIZE)):
        if tag in dyn and dyn[tag] != size:
            raise ValueError(f"dynamic tag {tag} gives entry size {dyn[tag]}, "
                             f"not {size}")
    # glibc runs DT_PREINIT_ARRAY only for the main program, which may be
    # ET_EXEC or a PIE (ET_DYN). ld refuses to put one in a shared library,
    # so reading it whenever it is present loses nothing.
    arrays = [
        _sized_table(dyn, DT_INIT_ARRAY, DT_INIT_ARRAYSZ, None, 8, "DT_INIT_ARRAY"),
        _sized_table(dyn, DT_PREINIT_ARRAY, DT_PREINIT_ARRAYSZ, None, 8,
                     "DT_PREINIT_ARRAY"),
    ]
    slots = {}
    for table in arrays:
        if not table or not table[1]:
            continue
        raw = elf.vread(*table, "initializer array")
        for i, (value,) in enumerate(struct.iter_unpack("<Q", raw)):
            slots[table[0] + 8 * i] = value

    rela_tables = [_sized_table(dyn, DT_RELA, DT_RELASZ, DT_RELAENT, RELA_SIZE, "DT_RELA")]
    if DT_JMPREL in dyn:
        if dyn.get(DT_PLTREL) != DT_RELA:
            raise ValueError(f"DT_PLTREL {dyn.get(DT_PLTREL)} is not DT_RELA")
        plt = _sized_table(dyn, DT_JMPREL, DT_PLTRELSZ, None, RELA_SIZE, "DT_JMPREL")
        rela = rela_tables[0]
        # Older linkers let DT_RELASZ cover .rela.plt too; read it only once.
        if not (rela and rela[0] <= plt[0] and plt[0] + plt[1] <= rela[0] + rela[1]):
            rela_tables.append(plt)
    symbols = None
    if DT_SYMTAB in dyn:
        if DT_SYMENT not in dyn:
            raise ValueError("DT_SYMTAB given without DT_SYMENT")
        symbols = _Symbols(lambda i: elf.vread(dyn[DT_SYMTAB] + i * SYM_SIZE,
                                               SYM_SIZE, "dynamic symbol"),
                           _dynamic_symbol_count(elf, dyn))
    relocated = set()
    targets = [dyn[DT_INIT]] if dyn.get(DT_INIT) else []
    for table in filter(None, rela_tables):
        relas = struct.iter_unpack(RELA_FMT, elf.vread(*table, "relocation table"))
        targets += _relocation_targets(relas, symbols, slots, relocated)
    relr = _sized_table(dyn, DT_RELR, DT_RELRSZ, DT_RELRENT, RELR_SIZE, "DT_RELR")
    if relr:
        words = (w for (w,) in struct.iter_unpack("<Q", elf.vread(*relr, "RELR table")))
        for address in decode_relr(words):
            if address in slots:  # the slot holds base + its stored value
                relocated.add(address)
                targets.append(slots[address])
    return targets, slots, relocated


def _static_targets(elf):
    """Initializers of a static executable, which has no PT_DYNAMIC: its
    startup code runs .preinit_array and .init_array as the linker laid them
    out, and applies the allocated relocation sections (.rela.iplt)."""
    if elf.e_type != ET_EXEC:
        raise ValueError("ET_DYN binary has no PT_DYNAMIC segment")
    if not elf.sections:
        raise ValueError("static executable has no section headers")
    if elf.names is None:
        raise ValueError("static executable has no section name table (e_shstrndx "
                         "is SHN_UNDEF)")
    names = (".init_array", ".preinit_array")
    slots = {}
    targets = []
    for sec in elf.sections:
        if sec["name"] == ".init" and sec["sh_size"]:
            targets.append(sec["sh_addr"])
        if sec["sh_size"] == 0 or not (
            sec["name"] in names or sec["name"].startswith(tuple(n + "." for n in names))
        ):
            continue
        if sec["sh_size"] % 8:
            raise ValueError(f"section {sec['name']!r} size {sec['sh_size']} is not a "
                             "multiple of 8")
        raw = elf.section_bytes(sec, sec["name"])
        for i, (value,) in enumerate(struct.iter_unpack("<Q", raw)):
            slots[sec["sh_addr"] + 8 * i] = value

    relocated = set()
    for sec in elf.sections:
        kind = sec["sh_type"]
        if kind not in (SHT_RELA, SHT_REL, SHT_RELR) or not sec["sh_flags"] & SHF_ALLOC:
            continue  # --emit-relocs keeps link-time relocations; nothing applies them
        if kind == SHT_REL:
            raise ValueError("SHT_REL relocations are not used on x86-64")
        entsize = RELA_SIZE if kind == SHT_RELA else RELR_SIZE
        if sec["sh_entsize"] != entsize or sec["sh_size"] % entsize:
            raise ValueError(f"section {sec['name']!r} has entry size "
                             f"{sec['sh_entsize']} and size {sec['sh_size']}, expected "
                             f"multiples of {entsize}")
        raw = elf.section_bytes(sec, sec["name"])
        if kind == SHT_RELR:
            for address in decode_relr(w for (w,) in struct.iter_unpack("<Q", raw)):
                if address in slots:
                    relocated.add(address)
                    targets.append(slots[address])
            continue
        symbols = None
        if sec["sh_link"]:
            if sec["sh_link"] >= len(elf.sections):
                raise ValueError(f"section {sec['name']!r} sh_link {sec['sh_link']} "
                                 "is out of range")
            symtab = elf.sections[sec["sh_link"]]
            if symtab["sh_type"] not in (SHT_SYMTAB, SHT_DYNSYM):
                raise ValueError(f"section {sec['name']!r} sh_link does not name a "
                                 "symbol table")
            if symtab["sh_entsize"] != SYM_SIZE or symtab["sh_size"] % SYM_SIZE:
                raise ValueError(f"symbol table {symtab['name']!r} has entry size "
                                 f"{symtab['sh_entsize']}")

            def entry(i, symtab=symtab):
                return elf.read(symtab["sh_offset"] + i * SYM_SIZE, SYM_SIZE, "symbol")

            symbols = _Symbols(entry, symtab["sh_size"] // SYM_SIZE)
        targets += _relocation_targets(struct.iter_unpack(RELA_FMT, raw), symbols,
                                       slots, relocated)
    return targets, slots, relocated


def load_time_targets(path):
    """Addresses that run when the binary is loaded, before any CPU check:
    DT_INIT, every initializer array entry, and every IFUNC resolver.

    A dynamically linked binary is read through PT_DYNAMIC, as ld.so reads
    it; section headers are used only for a static executable. Raises
    ValueError for a malformed ELF and OSError for an unreadable file.
    """
    with open(path, "rb") as handle:
        elf = Elf64(handle)
        dyn = elf.dynamic()
        if dyn is None:
            targets, slots, relocated = _static_targets(elf)
        else:
            targets, slots, relocated = _dynamic_targets(elf, dyn)
    # A slot that no relocation touches holds an absolute address; 0 and -1
    # are the conventional terminators.
    targets += [value for address, value in slots.items()
                if address not in relocated and value not in (0, MASK64)]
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
                targets = load_time_targets(path)
            except (OSError, ValueError) as exc:
                failed = True
                print(f"  load-time initializer check failed: {exc}")
            else:
                bad = [t for t in targets if in_ranges(ranges, t)]
                if bad:
                    failed = True
                    print(f"  {len(bad)} load-time initializers or IFUNC resolvers "
                          "point into the AVX2 objects; they would run on every CPU")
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
