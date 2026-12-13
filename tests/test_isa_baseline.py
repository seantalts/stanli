"""The Linux x86-64 runtime must not use instructions beyond the x86-64 baseline."""

import importlib.util
import os
import pathlib
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "check_isa_baseline", ROOT / "tools/check_isa_baseline.py"
)
check = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check)

LLVM_ROWS = [
    "  401000: \tvfmadd231sd\t%xmm1, %xmm2, %xmm0",
    "  401005: \tvaddpd\t%ymm1, %ymm2, %ymm3",
    "  40100a: \tvpaddd\t%zmm1, %zmm2, %zmm3",
    "  40100f: \tpopcntq\t%rdi, %rax",
    "  401014: \tlzcntq\t%rdi, %rax",
    "  401019: \tandnq\t%rdi, %rsi, %rax",
    "  40101e: \tshlxq\t%rdi, %rsi, %rax",
    "  401023: \tpshufb\t%xmm1, %xmm0",
    "  401028: \tpminsd\t%xmm1, %xmm0",
    "  40102d: \tpcmpgtq\t%xmm1, %xmm0",
    "  401032: \tmovbeq\t(%rdi), %rax",
    "  401037: \tlock\tcmpxchg16b\t(%rdi)",
    "  40103c: \taesenc\t%xmm1, %xmm0",
    "  401041: \tmovddup\t%xmm1, %xmm0",
    "  401046: \troundsd\t$9, %xmm1, %xmm0",
]
GNU_ROWS = [
    "  401000:\tc4 e2 f1 b9 c2    \tvfmadd231sd %xmm2,%xmm1,%xmm0",
    "  401005:\tf3 48 0f b8 c7    \tpopcnt %rdi,%rax",
    "  40100a:\tc4 e2 f0 f2 c6    \tandn  %rsi,%rcx,%rax",
    "  40100f:\tf0 48 0f c7 0f    \tlock cmpxchg16b (%rdi)",
]
ALLOWED_ROWS = [
    "  401000: \ttzcntq\t%rdi, %rax",
    "  401004: \tendbr64",
    "  401008: \trdsspq\t%rax",
    "  40100c: \tincsspq\t%rax",
    "  401010: \trdrand\t%eax",
    "  401014: \trdseed\t%eax",
    "  401018: \tcpuid",
    "  40101c: \txgetbv",
    "  401020: \tmovsd\t(%rdi), %xmm0",
    "  401024: \tmulsd\t%xmm1, %xmm0",
    "  401028: \tcvtsi2sd\t%rdi, %xmm0",
    "  40102c: \tcmpxchgq\t%rsi, (%rdi)",
    "  401030: \tlock\tcmpxchgq\t%rsi, (%rdi)",
    "  401034: \tsqrtsd\t%xmm1, %xmm0",
    "  401038: \tpxor\t%xmm0, %xmm0",
    "  40103c: \tshlq\t%rax",
]
CONTROL_SOURCE = """
double dot(const double *a, const double *b, int n) {
  double s = 0;
  for (int i = 0; i < n; i++) s += a[i] * b[i];
  return s;
}
unsigned bits(unsigned long x) {
  return __builtin_popcountl(x) + __builtin_clzl(x | 1);
}
"""


def classes(rows):
    return set(check.scan_lines(rows))


def find_tool(*names):
    for name in names:
        path = shutil.which(name)
        if path:
            return path
    for path in ("/opt/homebrew/opt/llvm/bin/" + n for n in names):
        if pathlib.Path(path).exists():
            return path
    return None


class ScanLinesTest(unittest.TestCase):
    def test_llvm_rows_are_each_flagged(self):
        for row in LLVM_ROWS:
            with self.subTest(row=row):
                self.assertTrue(classes([row]), row)

    def test_gnu_rows_with_raw_bytes_are_flagged(self):
        for row in GNU_ROWS:
            with self.subTest(row=row):
                self.assertTrue(classes([row]), row)

    def test_baseline_and_guarded_rows_pass(self):
        for row in ALLOWED_ROWS:
            with self.subTest(row=row):
                self.assertFalse(classes([row]), row)

    def test_extension_names(self):
        by_row = {r: classes([r]) for r in LLVM_ROWS}
        self.assertEqual(by_row[LLVM_ROWS[0]], {"fma"})
        self.assertEqual(by_row[LLVM_ROWS[1]], {"avx"})
        self.assertEqual(by_row[LLVM_ROWS[2]], {"avx512"})
        self.assertEqual(by_row[LLVM_ROWS[3]], {"popcnt"})
        self.assertEqual(by_row[LLVM_ROWS[4]], {"lzcnt"})
        self.assertEqual(by_row[LLVM_ROWS[5]], {"bmi1"})
        self.assertEqual(by_row[LLVM_ROWS[6]], {"bmi2"})

    def test_hits_carry_address_and_text(self):
        hits = check.scan_lines(LLVM_ROWS[3:4])["popcnt"]
        self.assertEqual(hits[0][0], 0x40100F)
        self.assertIn("popcntq", hits[0][1])


MAP_LINES = [
    " .text         0x0000000000001000      0x200 /build/CMakeFiles/rt.dir/executor.cpp.o",
    " .text         0x0000000000000000       0x40 /build/avx2/matrix_fns_avx2_init.o",
    " .text.hot",
    "                0x0000000000002000      0x100 /build/avx2/matrix_fns_avx2_init.o",
    " .text         0x0000000000003000       0x80 /build/avx2/matrix_solve_avx2_init.o",
]


class AllowedObjectsTest(unittest.TestCase):
    def test_ranges_cover_matching_objects_in_both_map_layouts(self):
        ranges = check.allowed_ranges(MAP_LINES, "avx2")
        # The section whose name sits on its own line, and the one that does
        # not; the discarded section at address 0 and the baseline object
        # are left out.
        self.assertEqual(ranges, [(0x2000, 0x2100), (0x3000, 0x3080)])

    def test_instruction_inside_an_avx2_object_is_allowed_outside_is_a_leak(self):
        ranges = check.allowed_ranges(MAP_LINES, "avx2")
        hits = check.scan_lines([
            "  002010: \tvaddpd\t%ymm1, %ymm2, %ymm3",
            "  001010: \tvaddpd\t%ymm1, %ymm2, %ymm3",
            "  003080: \tvaddpd\t%ymm1, %ymm2, %ymm3",
        ])
        allowed, leaks = check.split_hits(hits, ranges)
        self.assertEqual([r[0] for r in allowed["avx"]], [0x2010])
        self.assertEqual([r[0] for r in leaks["avx"]], [0x1010, 0x3080])

    def test_address_just_before_a_range_is_outside(self):
        ranges = [(0x2000, 0x2100)]
        self.assertFalse(check.in_ranges(ranges, 0x1FFF))
        self.assertTrue(check.in_ranges(ranges, 0x2000))
        self.assertFalse(check.in_ranges(ranges, 0x2100))


class ControlBinaryTest(unittest.TestCase):
    def build(self, flags):
        compiler = find_tool("clang")
        objdump = find_tool("llvm-objdump", "objdump")
        self.assertTrue(compiler and objdump,
                        "clang and objdump (or llvm-objdump) must be on PATH")
        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp, "t.c")
            obj = pathlib.Path(tmp, "t.o")
            src.write_text(CONTROL_SOURCE)
            subprocess.run(
                [compiler, "--target=x86_64-linux-gnu", "-O3", "-c", *flags,
                 str(src), "-o", str(obj)],
                check=True,
            )
            return check.scan_file(str(obj), objdump)

    def test_baseline_object_passes(self):
        self.assertFalse(self.build(["-march=x86-64"]))

    def test_v3_object_is_flagged(self):
        found = self.build(["-march=x86-64-v3"])
        self.assertIn("fma", found)
        self.assertIn("popcnt", found)

    def test_cli_exit_status(self):
        compiler = find_tool("clang")
        objdump = find_tool("llvm-objdump", "objdump")
        self.assertTrue(compiler and objdump,
                        "clang and objdump (or llvm-objdump) must be on PATH")
        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp, "t.c")
            src.write_text(CONTROL_SOURCE)
            status = {}
            for name, flag in (("ok", "-march=x86-64"), ("bad", "-march=x86-64-v3")):
                obj = pathlib.Path(tmp, name + ".o")
                subprocess.run(
                    [compiler, "--target=x86_64-linux-gnu", "-O3", "-c", flag,
                     str(src), "-o", str(obj)],
                    check=True,
                )
                status[name] = subprocess.run(
                    ["python3", str(ROOT / "tools/check_isa_baseline.py"),
                     "--objdump", objdump, str(obj)],
                    capture_output=True, text=True,
                )
            self.assertEqual(status["ok"].returncode, 0, status["ok"].stdout)
            self.assertEqual(status["bad"].returncode, 1)
            self.assertIn("fma", status["bad"].stdout)



def section_headers(sections, data_offset, shstrndx_override=None):
    """Lay out section contents and a .shstrtab after data_offset.

    Returns (body, shdrs, shstrndx). Each section dict may hold name,
    sh_type, sh_flags, sh_addr, sh_link, sh_entsize, data, and sh_offset or
    sh_size to override the laid-out values.
    """
    shstrtab = bytearray(b"\x00")
    body = bytearray()
    shdrs = [(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)]
    for sec in list(sections) + [{"name": ".shstrtab", "sh_type": check.SHT_STRTAB}]:
        name_off = len(shstrtab)
        shstrtab.extend(sec["name"].encode() + b"\x00")
        if sec["name"] == ".shstrtab":
            sec = dict(sec, data=bytes(shstrtab))
        while (data_offset + len(body)) % 8:
            body.append(0)
        data = sec.get("data", b"")
        offset = data_offset + len(body)
        body.extend(data)
        shdrs.append((
            name_off, sec["sh_type"], sec.get("sh_flags", 0), sec.get("sh_addr", 0),
            sec.get("sh_offset", offset), sec.get("sh_size", len(data)),
            sec.get("sh_link", 0), 0, 8, sec.get("sh_entsize", 0),
        ))
    while (data_offset + len(body)) % 8:
        body.append(0)
    shstrndx = len(shdrs) - 1 if shstrndx_override is None else shstrndx_override
    return bytes(body), shdrs, shstrndx


def pack_ehdr(e_type, phoff, phnum, shoff, shnum, shstrndx, machine=62, ehsize=64):
    e_ident = b"\x7fELF" + bytes([2, 1, 1]) + b"\x00" * 9
    return struct.pack(
        "<16sHHIQQQIHHHHHH", e_ident, e_type, machine, 1, 0, phoff, shoff, 0, ehsize,
        56 if phnum else 0, phnum, 64, shnum, shstrndx,
    )


def build_elf64(sections, e_type=2, machine=62, shstrndx=None, extended=False,
                ehsize=64):
    """A static ELF64 binary (no program headers) holding the given sections.

    With extended=True, e_shnum is 0 and e_shstrndx is SHN_XINDEX, and the
    real values live in section 0 as the gABI's extended numbering says.
    """
    body, shdrs, real_shstrndx = section_headers(sections, 64, shstrndx)
    shoff = 64 + len(body)
    shnum, e_shstrndx = len(shdrs), real_shstrndx
    if extended:
        shdrs[0] = (0, 0, 0, 0, 0, shnum, real_shstrndx, 0, 0, 0)
        shnum, e_shstrndx = 0, check.SHN_XINDEX
    ehdr = pack_ehdr(e_type, 0, 0, shoff, shnum, e_shstrndx, machine, ehsize)
    return ehdr + body + b"".join(struct.pack("<IIQQQQIIQQ", *s) for s in shdrs)


PT_INTERP = 3
DT_FLAGS_1, DF_1_PIE = 0x6FFFFFFB, 0x08000000  # elf.h
BASE = 0x10000  # link-time address of file offset 0, so vaddrs differ from offsets


def build_dynamic_elf(blobs, dynamic, sections=(), e_type=3, load_filesz=None,
                      shstrndx=None, interp=None):
    """A dynamically linked ELF64 binary: one PT_LOAD mapping the whole file
    at BASE and a PT_DYNAMIC segment, plus a PT_INTERP segment over the blob
    named interp if given.

    blobs is a list of (name, make) where make(addr) returns the bytes of
    that blob given the vaddr of every blob; the size must not depend on
    addr. dynamic(addr) returns (tag, value) pairs; DT_NULL is appended.
    Sections refer to blobs by name with "blob" and become section headers.
    """
    phnum = 3 if interp else 2
    phoff, header = 64, 64 + phnum * 56
    sizes = {}
    dummy = {name: 0 for name, _ in blobs}
    dummy["_DYNAMIC"] = 0
    for name, make in blobs:
        sizes[name] = len(make(dummy))
    offsets, cursor = {}, header
    for name, _ in blobs:
        cursor += -cursor % 8
        offsets[name] = cursor
        cursor += sizes[name]
    cursor += -cursor % 8
    ndyn = len(dynamic(dummy)) + 1
    offsets["_DYNAMIC"] = cursor
    cursor += ndyn * 16
    addr = {name: BASE + off for name, off in offsets.items()}

    image = bytearray(cursor)
    for name, make in blobs:
        data = make(addr)
        image[offsets[name] : offsets[name] + len(data)] = data
    dyn = b"".join(struct.pack("<qQ", t, v) for t, v in dynamic(addr) + [(0, 0)])
    image[offsets["_DYNAMIC"] : offsets["_DYNAMIC"] + len(dyn)] = dyn

    shdr_sections = [
        dict(s, sh_addr=addr[s["blob"]], sh_offset=offsets[s["blob"]],
             sh_size=sizes[s["blob"]], sh_flags=s.get("sh_flags", check.SHF_ALLOC))
        for s in sections
    ]
    body, shdrs, shstrndx = section_headers(shdr_sections, cursor, shstrndx)
    shoff = cursor + len(body)
    total = shoff + len(shdrs) * 64
    filesz = cursor if load_filesz is None else load_filesz
    phdrs = (
        struct.pack("<IIQQQQQQ", check.PT_LOAD, 5, 0, BASE, BASE, filesz, filesz, 0x1000)
        + struct.pack("<IIQQQQQQ", check.PT_DYNAMIC, 6, offsets["_DYNAMIC"],
                      addr["_DYNAMIC"], addr["_DYNAMIC"], ndyn * 16, ndyn * 16, 8)
    )
    if interp:
        phdrs += struct.pack("<IIQQQQQQ", PT_INTERP, 4, offsets[interp], addr[interp],
                             addr[interp], sizes[interp], sizes[interp], 1)
    image[0:64] = pack_ehdr(e_type, phoff, phnum, shoff, len(shdrs), shstrndx)
    image[64:header] = phdrs
    image += body + b"".join(struct.pack("<IIQQQQIIQQ", *s) for s in shdrs)
    assert len(image) == total
    return bytes(image)


def pack_rela(r_offset, r_sym, r_type, r_addend):
    return struct.pack("<QQq", r_offset, (r_sym << 32) | r_type, r_addend)


def pack_sym(st_value, st_shndx=1, st_name=0, st_info=0x12, st_other=0, st_size=0):
    return struct.pack("<IBBHQQ", st_name, st_info, st_other, st_shndx, st_value, st_size)


def qwords(*values):
    return lambda addr: struct.pack(f"<{len(values)}Q", *values)


def rela_table(dt_rela, dt_relasz=check.DT_RELASZ, entsize=24):
    return [(dt_rela[0], dt_rela[1]), (dt_relasz, dt_rela[2]),
            (check.DT_RELAENT, entsize)]


# Addresses in the linker map that _run_cli_with_map writes: 0x1000-0x1200 is
# baseline code and 0x2000-0x2100 comes from an AVX2 object.
CLEAN, AVX2 = 0x1040, 0x2010
R_X86_64_PC32 = 2
LEAK_MESSAGE = "1 load-time initializers or IFUNC resolvers point into the AVX2 objects"


class LoadTimeTargetsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = self._tmp.name
        self.addCleanup(self._tmp.cleanup)

    def write(self, name, data):
        path = pathlib.Path(self.tmp, name)
        path.write_bytes(data)
        return path

    def static_elf(self, name, sections, **kwargs):
        return self.write(name, build_elf64(sections, **kwargs))

    def dynamic_elf(self, name, blobs, dynamic, **kwargs):
        return self.write(name, build_dynamic_elf(blobs, dynamic, **kwargs))

    def run_cli(self, elf_path, *, strip_path=False):
        fake_objdump = pathlib.Path(self.tmp, "fake_objdump.py")
        fake_objdump.write_text(
            f"#!{sys.executable}\n"
            "print('0000000000002010 <avx2_fn>:')\n"
            "print('  2010: \tvaddpd\t%ymm1, %ymm2, %ymm3')\n"
        )
        fake_objdump.chmod(fake_objdump.stat().st_mode | stat.S_IEXEC)
        map_file = pathlib.Path(self.tmp, "test.map")
        map_file.write_text(
            " .text 0x0000000000001000 0x200 /build/base.o\n"
            " .text 0x0000000000002000 0x100 /build/avx2/kernel_avx2.o\n"
        )
        env = dict(os.environ)
        if strip_path:
            # No readelf or other binutils: the check must not depend on them.
            empty_bin = pathlib.Path(self.tmp, "empty_bin")
            empty_bin.mkdir(exist_ok=True)
            env["PATH"] = str(empty_bin)
        return subprocess.run(
            [sys.executable, str(ROOT / "tools/check_isa_baseline.py"),
             "--objdump", str(fake_objdump), "--map", str(map_file), str(elf_path)],
            capture_output=True, text=True, env=env,
        )

    def assert_leak(self, path, targets):
        self.assertEqual(check.load_time_targets(str(path)), targets)
        res = self.run_cli(path)
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn(LEAK_MESSAGE, res.stdout)

    def assert_clean(self, path, targets):
        self.assertEqual(check.load_time_targets(str(path)), targets)
        res = self.run_cli(path)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

    def assert_malformed(self, path, message):
        with self.assertRaisesRegex(ValueError, message):
            check.load_time_targets(str(path))
        res = self.run_cli(path)
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn("load-time initializer check failed", res.stdout)

    # Dynamically linked binaries, read through PT_DYNAMIC.

    def relative_dso(self, name, target, e_type=3, init_tags=None, pie=False, **kwargs):
        blobs = [
            ("init", qwords(0)),
            ("rela", lambda a: pack_rela(a["init"], 0, check.R_X86_64_RELATIVE, target)),
            ("interp", lambda a: b"/lib64/ld-linux-x86-64.so.2\x00"),
        ]

        def dynamic(a):
            tags = init_tags or (check.DT_INIT_ARRAY, check.DT_INIT_ARRAYSZ)
            flags = [(DT_FLAGS_1, DF_1_PIE)] if pie else []
            return [(tags[0], a["init"]), (tags[1], 8)] + flags + rela_table(
                (check.DT_RELA, a["rela"], 24))

        return self.dynamic_elf(name, blobs, dynamic, e_type=e_type,
                                interp="interp" if pie else None, **kwargs)

    def test_dynamic_relative_clean_and_leak(self):
        self.assert_clean(self.relative_dso("clean.so", CLEAN), [CLEAN])
        self.assert_leak(self.relative_dso("leak.so", AVX2), [AVX2])

    def test_dynamic_checks_without_binutils_on_path(self):
        res = self.run_cli(self.relative_dso("leak.so", AVX2), strip_path=True)
        self.assertEqual(res.returncode, 1)
        self.assertIn(LEAK_MESSAGE, res.stdout)

    def test_preinit_array_counts_for_every_main_program(self):
        tags = (check.DT_PREINIT_ARRAY, check.DT_PREINIT_ARRAYSZ)
        self.assert_leak(self.relative_dso("exe", AVX2, e_type=2, init_tags=tags), [AVX2])
        # A PIE is ET_DYN, with PT_INTERP and DF_1_PIE; ld.so runs its
        # DT_PREINIT_ARRAY like an ET_EXEC's.
        self.assert_leak(self.relative_dso("pie", AVX2, init_tags=tags, pie=True), [AVX2])
        # ld refuses DT_PREINIT_ARRAY in a shared library, so any ET_DYN that
        # has one is read the same way rather than guessed to be a library.
        self.assert_leak(self.relative_dso("lib.so", AVX2, init_tags=tags), [AVX2])

    def test_empty_preinit_array_is_not_read(self):
        path = self.dynamic_elf(
            "empty", [("pad", qwords(0))],
            lambda a: [(check.DT_PREINIT_ARRAY, BASE + (1 << 30)),
                       (check.DT_PREINIT_ARRAYSZ, 0)], e_type=2)
        self.assert_clean(path, [])

    def test_dynamic_without_section_name_table(self):
        # e_shstrndx is SHN_UNDEF: ld.so never reads section names, so the
        # binary is still checked through PT_DYNAMIC.
        dynsym = [{"name": ".dynsym", "sh_type": check.SHT_DYNSYM, "blob": "init",
                   "sh_entsize": 24}]
        path = self.relative_dso("noshstr.so", AVX2, sections=dynsym, shstrndx=0)
        self.assert_leak(path, [AVX2])

    def renamed_dso(self, name, renamed_in_dt_init_array):
        # Two SHT_INIT_ARRAY sections whose relocated slots point into AVX2
        # code: the one that objcopy renamed avx2_init_array before linking,
        # which DT_INIT_ARRAY does not cover, and one renamed after linking.
        blobs = [
            ("init", qwords(0)),
            ("avx2_init", qwords(0)),
            ("rela", lambda a: (
                pack_rela(a["init"], 0, check.R_X86_64_RELATIVE, CLEAN)
                + pack_rela(a["avx2_init"], 0, check.R_X86_64_RELATIVE, AVX2))),
        ]
        run = "avx2_init" if renamed_in_dt_init_array else "init"
        sections = [
            {"name": ".init_array", "sh_type": check.SHT_INIT_ARRAY, "blob": "init"},
            {"name": "avx2_init_array", "sh_type": check.SHT_INIT_ARRAY,
             "blob": "avx2_init"},
            {"name": ".rela.dyn", "sh_type": check.SHT_RELA, "blob": "rela",
             "sh_entsize": 24},
        ]
        return self.dynamic_elf(
            name, blobs,
            lambda a: [(check.DT_INIT_ARRAY, a[run]), (check.DT_INIT_ARRAYSZ, 8)]
            + rela_table((check.DT_RELA, a["rela"], 48)),
            sections=sections,
        )

    def test_pre_link_avx2_init_array_is_not_run(self):
        self.assert_clean(self.renamed_dso("prelink.so", False), [CLEAN])

    def test_section_renamed_after_link_is_still_run(self):
        self.assert_leak(self.renamed_dso("postlink.so", True), [AVX2])

    def test_dynamic_ignores_emit_relocs_sections(self):
        # ld --emit-relocs keeps a non-allocated .rela.init_array; ld.so
        # applies only DT_RELA, so its AVX2 addend is not a target.
        blobs = [
            ("init", qwords(0)),
            ("rela", lambda a: pack_rela(a["init"], 0, check.R_X86_64_RELATIVE, CLEAN)),
            ("emit", lambda a: pack_rela(a["init"], 0, check.R_X86_64_RELATIVE, AVX2)),
        ]
        sections = [{"name": ".rela.init_array", "sh_type": check.SHT_RELA,
                     "blob": "emit", "sh_flags": 0, "sh_entsize": 24}]
        path = self.dynamic_elf(
            "emit.so", blobs,
            lambda a: [(check.DT_INIT_ARRAY, a["init"]), (check.DT_INIT_ARRAYSZ, 8)]
            + rela_table((check.DT_RELA, a["rela"], 24)),
            sections=sections,
        )
        self.assert_clean(path, [CLEAN])

    def symbol_dso(self, name, symbols, relas, jmprel=(), bound=None, relaent=24,
                   shstrndx=None):
        """bound picks how the size of the dynamic symbol table is known:
        "section" (a SHT_DYNSYM section), "hash" (DT_HASH) or None. With no
        relas, DT_RELA is left out and DT_RELAENT is relaent."""
        hash_words = struct.pack("<4I", 1, len(symbols), 0, 0) + bytes(4 * len(symbols))
        blobs = [
            ("init", qwords(0, 0)),
            ("dynsym", lambda a: b"".join(symbols)),
            ("rela", lambda a: b"".join(r(a) for r in relas)),
            ("plt", lambda a: b"".join(r(a) for r in jmprel)),
            ("hash", lambda a: hash_words),
        ]
        sections = []
        if bound == "section":
            sections = [{"name": ".dynsym", "sh_type": check.SHT_DYNSYM,
                         "blob": "dynsym", "sh_entsize": 24}]

        def dynamic(a):
            tags = [(check.DT_INIT_ARRAY, a["init"]), (check.DT_INIT_ARRAYSZ, 16),
                    (check.DT_SYMTAB, a["dynsym"]), (check.DT_SYMENT, 24)]
            if relas:
                tags += rela_table((check.DT_RELA, a["rela"], 24 * len(relas)))
            else:
                tags.append((check.DT_RELAENT, relaent))
            if bound == "hash":
                tags.append((check.DT_HASH, a["hash"]))
            if jmprel:
                tags += [(check.DT_JMPREL, a["plt"]), (check.DT_PLTRELSZ, 24 * len(jmprel)),
                         (check.DT_PLTREL, check.DT_RELA)]
            return tags

        return self.dynamic_elf(name, blobs, dynamic, sections=sections,
                                shstrndx=shstrndx)

    def test_dynamic_r_x86_64_64_resolves_defined_and_skips_imports(self):
        symbols = [pack_sym(0, st_shndx=0), pack_sym(0x2000), pack_sym(0x2050, st_shndx=0)]
        relas = [
            lambda a: pack_rela(a["init"], 1, check.R_X86_64_64, 0x20),
            lambda a: pack_rela(a["init"] + 8, 2, check.R_X86_64_64, 0),
        ]
        self.assert_leak(self.symbol_dso("abs64.so", symbols, relas), [0x2020])

    def test_ifunc_resolvers_are_targets_anywhere(self):
        ifunc = 0x10 | check.STT_GNU_IFUNC  # STB_GLOBAL, STT_GNU_IFUNC
        symbols = [pack_sym(0, st_shndx=0), pack_sym(AVX2, st_info=ifunc)]
        # A GLOB_DAT outside any initializer against a defined IFUNC: ld.so
        # calls the resolver at st_value, not st_value + addend.
        relas = [lambda a: pack_rela(BASE + 0x8000, 1, check.R_X86_64_GLOB_DAT, 0x40)]
        self.assert_leak(self.symbol_dso("ifunc.so", symbols, relas), [AVX2])
        # An IRELATIVE in .rela.plt: the resolver is at r_addend.
        jmprel = [lambda a: pack_rela(BASE + 0x8000, 0, check.R_X86_64_IRELATIVE, AVX2)]
        self.assert_leak(
            self.symbol_dso("irel.so", symbols[:1], [], jmprel=jmprel), [AVX2])

    def test_ifunc_resolver_behind_any_symbol_relocation(self):
        ifunc = 0x10 | check.STT_GNU_IFUNC
        symbols = [pack_sym(0, st_shndx=0), pack_sym(AVX2, st_info=ifunc)]
        # R_X86_64_PC32 in DT_RELA (text relocation against a local IFUNC)
        # and R_X86_64_JUMP_SLOT in DT_JMPREL both bind the IFUNC.
        relas = [lambda a: pack_rela(BASE + 0x8000, 1, R_X86_64_PC32, 0)]
        self.assert_leak(self.symbol_dso("pc32.so", symbols, relas), [AVX2])
        jmprel = [lambda a: pack_rela(BASE + 0x8000, 1, check.R_X86_64_JUMP_SLOT, 0)]
        self.assert_leak(self.symbol_dso("jslot.so", symbols, [], jmprel=jmprel), [AVX2])
        # An IFUNC-bound initializer slot holds what the resolver returns,
        # which cannot be known here; the resolver itself is the target.
        relas = [lambda a: pack_rela(a["init"], 1, check.R_X86_64_64, 0)]
        self.assert_leak(self.symbol_dso("slot.so", symbols, relas), [AVX2])

    def test_dynamic_symbol_index_is_bounded(self):
        symbols = [pack_sym(0, st_shndx=0), pack_sym(CLEAN)]
        # The rela blob follows dynsym, so an unbounded index 2 would read
        # the relocation itself as a symbol.
        for bound in ("section", "hash"):
            with self.subTest(bound=bound):
                ok = [lambda a: pack_rela(a["init"], 1, check.R_X86_64_64, 0)]
                self.assert_clean(
                    self.symbol_dso(f"ok-{bound}.so", symbols, ok, bound=bound), [CLEAN])
                bad = [lambda a: pack_rela(a["init"], 2, check.R_X86_64_64, 0)]
                self.assert_malformed(
                    self.symbol_dso(f"bad-{bound}.so", symbols, bad, bound=bound),
                    "symbol index 2 is out of range for a 2-entry")
        # The SHT_DYNSYM bound needs no section names.
        ok = [lambda a: pack_rela(a["init"], 1, check.R_X86_64_64, 0)]
        self.assert_clean(self.symbol_dso("ok-noname.so", symbols, ok, bound="section",
                                          shstrndx=0), [CLEAN])
        bad = [lambda a: pack_rela(a["init"], 2, check.R_X86_64_64, 0)]
        self.assert_malformed(
            self.symbol_dso("bad-noname.so", symbols, bad, bound="section", shstrndx=0),
            "symbol index 2 is out of range")
        # Neither: bounded to the single PT_LOAD segment containing DT_SYMTAB.
        far = [lambda a: pack_rela(a["init"], 1 << 20, check.R_X86_64_64, 0)]
        self.assert_malformed(self.symbol_dso("far.so", symbols, far),
                              "out of range")

    def test_symbol_zero_resolves_to_this_module(self):
        # glibc resolves STN_UNDEF to the module itself with value 0, so an
        # R_X86_64_64 slot holds base + addend; outside a slot it is ignored.
        symbols = [pack_sym(0, st_shndx=0)]
        relas = [lambda a: pack_rela(a["init"], 0, check.R_X86_64_64, AVX2),
                 lambda a: pack_rela(BASE + 0x8000, 0, check.R_X86_64_GLOB_DAT, 0)]
        self.assert_leak(self.symbol_dso("sym0.so", symbols, relas), [AVX2])

    def test_relaent_is_checked_without_dt_rela(self):
        symbols = [pack_sym(0, st_shndx=0)]
        jmprel = [lambda a: pack_rela(BASE + 0x8000, 0, check.R_X86_64_IRELATIVE, CLEAN)]
        self.assert_clean(self.symbol_dso("plt.so", symbols, [], jmprel=jmprel), [CLEAN])
        self.assert_malformed(
            self.symbol_dso("relaent.so", symbols, [], jmprel=jmprel, relaent=16),
            "entry size 16, not 24")

    def test_irelative_in_initializer_slot(self):
        symbols = [pack_sym(0, st_shndx=0)]
        relas = [lambda a: pack_rela(a["init"], 0, check.R_X86_64_IRELATIVE, AVX2)]
        self.assert_leak(self.symbol_dso("islot.so", symbols, relas), [AVX2])

    def relr_dso(self, name, init_values, relr_words):
        count = len(relr_words({"init": 0}))
        blobs = [("init", qwords(*init_values)),
                 ("relr", lambda a: struct.pack(f"<{count}Q", *relr_words(a)))]
        return self.dynamic_elf(
            name, blobs,
            lambda a: [(check.DT_INIT_ARRAY, a["init"]),
                       (check.DT_INIT_ARRAYSZ, 8 * len(init_values)),
                       (check.DT_RELR, a["relr"]), (check.DT_RELRSZ, 8 * count),
                       (check.DT_RELRENT, 8)],
        )

    def test_relr_address_and_bitmap(self):
        # Slots 0-3. The address word relocates slot 0; the bitmap 0b101 then
        # relocates slots 1 and 3 and leaves slot 2 alone.
        path = self.relr_dso(
            "relr.so", (0x1010, 0x1020, 0, 0x2080),
            lambda a: (a["init"], (0b101 << 1) | 1))
        self.assert_leak(path, [0x1010, 0x1020, 0x2080])

    def test_relr_relocates_slots_that_raw_reading_would_skip(self):
        # A RELR-relocated slot holding 0 becomes the load base: it is a
        # target, unlike an unrelocated 0 terminator.
        path = self.relr_dso("zero.so", (0, 0), lambda a: (a["init"],))
        self.assertEqual(check.load_time_targets(str(path)), [0])
        path = self.relr_dso("none.so", (0, 0), lambda a: (BASE + 0x8000,))
        self.assertEqual(check.load_time_targets(str(path)), [])

    def test_decode_relr_bitmap_chain(self):
        words = [0x1000, (1 << 1) | 1 | (1 << 63), 1 | (1 << 2)]
        # Base 0x1000; first bitmap covers 0x1008.. and its bit 62 is
        # 0x1008 + 62 * 8; the second covers from 0x1008 + 63 * 8 onward.
        self.assertEqual(check.decode_relr(words), [
            0x1000, 0x1008, 0x1008 + 62 * 8, 0x1008 + 63 * 8 + 8])

    def test_dynamic_slot_without_relocation_reads_raw(self):
        # A non-PIE dynamic executable stores absolute addresses.
        path = self.dynamic_elf(
            "nonpie", [("init", qwords(0, CLEAN, AVX2, 2**64 - 1))],
            lambda a: [(check.DT_INIT_ARRAY, a["init"]), (check.DT_INIT_ARRAYSZ, 32)],
            e_type=2)
        self.assert_leak(path, [CLEAN, AVX2])

    def test_dt_init_is_a_target(self):
        path = self.dynamic_elf("init.so", [("pad", qwords(0))],
                                lambda a: [(check.DT_INIT, AVX2)])
        self.assert_leak(path, [AVX2])

    # Static executables, read through section headers.

    def test_static_init_array_raw_values(self):
        init = {"name": ".init_array", "sh_type": check.SHT_INIT_ARRAY,
                "sh_addr": 0x404000,
                "data": struct.pack("<QQQQ", 0, CLEAN, AVX2, 2**64 - 1)}
        self.assert_leak(self.static_elf("static", [init]), [CLEAN, AVX2])

    def test_static_extended_section_numbering(self):
        init = {"name": ".init_array", "sh_type": check.SHT_INIT_ARRAY,
                "sh_addr": 0x404000, "data": struct.pack("<Q", AVX2)}
        self.assert_leak(self.static_elf("ext", [init], extended=True), [AVX2])

    def test_static_preinit_and_renamed_sections(self):
        sections = [
            {"name": ".preinit_array", "sh_type": check.SHT_PREINIT_ARRAY,
             "sh_addr": 0x404000, "data": struct.pack("<Q", AVX2)},
            {"name": "avx2_init_array", "sh_type": check.SHT_INIT_ARRAY,
             "sh_addr": 0x405000, "data": struct.pack("<Q", AVX2)},
        ]
        self.assert_leak(self.static_elf("pre", sections), [AVX2])

    def test_static_relocations_need_alloc_and_a_symbol_table(self):
        init = {"name": ".init_array", "sh_type": check.SHT_INIT_ARRAY,
                "sh_addr": 0x404000, "data": struct.pack("<Q", CLEAN)}
        emit = {"name": ".rela.init_array", "sh_type": check.SHT_RELA, "sh_entsize": 24,
                "data": pack_rela(0x404000, 0, check.R_X86_64_RELATIVE, AVX2)}
        self.assert_clean(self.static_elf("emit", [init, emit]), [CLEAN])
        iplt = {"name": ".rela.iplt", "sh_type": check.SHT_RELA, "sh_entsize": 24,
                "sh_flags": check.SHF_ALLOC,
                "data": pack_rela(0x408000, 0, check.R_X86_64_IRELATIVE, AVX2)}
        self.assert_leak(self.static_elf("iplt", [init, iplt]), [AVX2, CLEAN])
        # R_X86_64_64 with sh_link 0: no symbol table is guessed.
        abs64 = dict(iplt, data=pack_rela(0x404000, 1, check.R_X86_64_64, 0))
        self.assert_malformed(self.static_elf("nolink", [init, abs64]),
                              "no symbol table")
        # sh_link naming a section that is not a symbol table (.init_array).
        self.assert_malformed(self.static_elf("badlink", [init, dict(abs64, sh_link=1)]),
                              "does not name a symbol table")

    # Malformed binaries always fail.

    def test_not_elf(self):
        self.assert_malformed(self.write("junk", b"not an elf binary at all"),
                              "lies outside|not an ELF")
        self.assert_malformed(self.write("junk64", b"\0" * 64), "not an ELF")

    def test_header_size(self):
        self.assert_malformed(self.static_elf("ehsize", [], ehsize=52), "e_ehsize 52")

    def test_static_needs_section_names(self):
        init = {"name": ".init_array", "sh_type": check.SHT_INIT_ARRAY,
                "data": struct.pack("<Q", AVX2)}
        self.assert_malformed(self.static_elf("noshstr", [init], shstrndx=0),
                              "no section name table")

    def test_wrong_machine(self):
        self.assert_malformed(self.static_elf("arm", [], machine=183), "x86-64")

    def test_bad_shstrndx(self):
        init = {"name": ".init_array", "sh_type": check.SHT_INIT_ARRAY,
                "data": struct.pack("<Q", 0)}
        self.assert_malformed(self.static_elf("big", [init], shstrndx=9), "SHT_STRTAB")
        self.assert_malformed(self.static_elf("notstr", [init], shstrndx=1), "SHT_STRTAB")

    def test_unterminated_section_name(self):
        data = bytearray(build_elf64([]))
        # The last section name in .shstrtab is ".shstrtab\0"; drop its NUL by
        # shrinking the table's sh_size by one.
        shoff = struct.unpack_from("<Q", data, 0x28)[0]
        size_field = shoff + 64 + 32
        struct.pack_into("<Q", data, size_field, struct.unpack_from("<Q", data, size_field)[0] - 1)
        self.assert_malformed(self.write("unterminated", bytes(data)), "NUL-terminated")

    def test_out_of_bounds_section_offset(self):
        init = {"name": ".init_array", "sh_type": check.SHT_INIT_ARRAY,
                "data": struct.pack("<Q", 0), "sh_offset": 1 << 40}
        self.assert_malformed(self.static_elf("oob", [init]), "outside")

    def test_out_of_bounds_dynamic_address(self):
        path = self.dynamic_elf(
            "oob.so", [("init", qwords(0))],
            lambda a: [(check.DT_INIT_ARRAY, BASE + (1 << 30)), (check.DT_INIT_ARRAYSZ, 8)])
        self.assert_malformed(path, "PT_LOAD")

    def test_zero_entry_sizes(self):
        init = {"name": ".init_array", "sh_type": check.SHT_INIT_ARRAY,
                "data": struct.pack("<Q", 0)}
        rela = {"name": ".rela.dyn", "sh_type": check.SHT_RELA, "sh_entsize": 0,
                "sh_flags": check.SHF_ALLOC,
                "data": pack_rela(0, 0, check.R_X86_64_RELATIVE, CLEAN)}
        self.assert_malformed(self.static_elf("zero", [init, rela]), "entry size")
        blobs = [("init", qwords(0)),
                 ("rela", lambda a: pack_rela(a["init"], 0, check.R_X86_64_RELATIVE, 0))]
        path = self.dynamic_elf(
            "zero.so", blobs,
            lambda a: [(check.DT_INIT_ARRAY, a["init"]), (check.DT_INIT_ARRAYSZ, 8)]
            + rela_table((check.DT_RELA, a["rela"], 24), entsize=0))
        self.assert_malformed(path, "entry size")

    def test_leading_relr_bitmap(self):
        path = self.relr_dso("lead.so", (0,), lambda a: ((0b1 << 1) | 1,))
        self.assert_malformed(path, "bitmap")

    def test_et_dyn_without_pt_dynamic(self):
        self.assert_malformed(self.static_elf("dyn", [], e_type=3), "PT_DYNAMIC")


if __name__ == "__main__":
    unittest.main()
