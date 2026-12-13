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



def build_elf64(sections, e_type=3):
    """Build a minimal valid little-endian ELF64 binary from a list of section dicts.

    Each dict may contain: name, sh_type, sh_flags (0), sh_addr (0),
    sh_link (0), sh_info (0), sh_addralign (8), sh_entsize (0), data (b"").
    """
    shstrtab = bytearray(b"\x00")
    name_offsets = []
    for sec in sections:
        name_offsets.append(len(shstrtab))
        shstrtab.extend(sec["name"].encode("utf-8") + b"\x00")
    shstrtab_name_off = len(shstrtab)
    shstrtab.extend(b".shstrtab\x00")

    body = bytearray()
    header_size = 64
    shdrs = [
        # Section 0: SHT_NULL
        (0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    ]

    for sec, name_off in zip(sections, name_offsets):
        while (header_size + len(body)) % 8 != 0:
            body.append(0)
        data = sec.get("data", b"")
        sh_offset = header_size + len(body)
        body.extend(data)
        shdrs.append((
            name_off,
            sec["sh_type"],
            sec.get("sh_flags", 0),
            sec.get("sh_addr", 0),
            sh_offset,
            len(data),
            sec.get("sh_link", 0),
            sec.get("sh_info", 0),
            sec.get("sh_addralign", 8),
            sec.get("sh_entsize", 0),
        ))

    # Append .shstrtab as the final section
    while (header_size + len(body)) % 8 != 0:
        body.append(0)
    shstr_offset = header_size + len(body)
    body.extend(shstrtab)
    shstrndx = len(shdrs)
    shdrs.append((
        shstrtab_name_off,
        3,  # SHT_STRTAB
        0,
        0,
        shstr_offset,
        len(shstrtab),
        0,
        0,
        1,
        0,
    ))

    while (header_size + len(body)) % 8 != 0:
        body.append(0)
    shoff = header_size + len(body)

    e_ident = b"\x7fELF" + bytes([2, 1, 1]) + b"\x00" * 9
    ehdr = struct.pack(
        "<16sHHIQQQIHHHHHH",
        e_ident,
        e_type,
        62,  # EM_X86_64
        1,   # EV_CURRENT
        0,   # e_entry
        0,   # e_phoff
        shoff,
        0,   # e_flags
        64,  # e_ehsize
        0,   # e_phentsize
        0,   # e_phnum
        64,  # e_shentsize
        len(shdrs),
        shstrndx,
    )
    raw_shdrs = b"".join(struct.pack("<IIQQQQIIQQ", *s) for s in shdrs)
    return ehdr + bytes(body) + raw_shdrs


def pack_rela(r_offset, r_sym, r_type, r_addend):
    return struct.pack("<QQq", r_offset, (r_sym << 32) | r_type, r_addend)


def pack_sym(st_value, st_shndx=1, st_name=0, st_info=0x12, st_other=0, st_size=0):
    return struct.pack("<IBBHQQ", st_name, st_info, st_other, st_shndx, st_value, st_size)


class InitArrayTargetsTest(unittest.TestCase):
    def _write_elf(self, tmp, name, sections, e_type=3):
        p = pathlib.Path(tmp, name)
        p.write_bytes(build_elf64(sections, e_type=e_type))
        return p

    def _run_cli_with_map(self, tmp, elf_path, *, strip_readelf=False):
        fake_objdump = pathlib.Path(tmp, "fake_objdump.py")
        fake_objdump.write_text(
            f"#!{sys.executable}\n"
            "print('0000000000002010 <avx2_fn>:')\n"
            "print('  2010: \tvaddpd\t%ymm1, %ymm2, %ymm3')\n"
        )
        fake_objdump.chmod(fake_objdump.stat().st_mode | stat.S_IEXEC)

        map_file = pathlib.Path(tmp, "test.map")
        map_file.write_text(
            " .text 0x0000000000001000 0x200 /build/base.o\n"
            " .text 0x0000000000002000 0x100 /build/avx2/kernel_avx2.o\n"
        )
        env = dict(os.environ)
        if strip_readelf:
            # Point PATH to an empty directory so readelf cannot be found.
            empty_bin = pathlib.Path(tmp, "empty_bin")
            empty_bin.mkdir(exist_ok=True)
            env["PATH"] = str(empty_bin)
        return subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools/check_isa_baseline.py"),
                "--objdump",
                str(fake_objdump),
                "--map",
                str(map_file),
                str(elf_path),
            ],
            capture_output=True,
            text=True,
            env=env,
        )

    def test_clean_init_array_relative_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            elf = self._write_elf(tmp, "clean.so", [
                {
                    "name": ".init_array",
                    "sh_type": check.SHT_INIT_ARRAY,
                    "sh_addr": 0x4000,
                    "data": struct.pack("<Q", 0),
                },
                {
                    "name": ".rela.dyn",
                    "sh_type": check.SHT_RELA,
                    "sh_entsize": 24,
                    "data": pack_rela(0x4000, 0, check.R_X86_64_RELATIVE, 0x1040),
                },
            ])
            self.assertEqual(check.init_array_targets(str(elf)), [0x1040])
            res = self._run_cli_with_map(tmp, elf)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

    def test_avx2_init_array_relative_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            elf = self._write_elf(tmp, "bad_rel.so", [
                {
                    "name": ".init_array",
                    "sh_type": check.SHT_INIT_ARRAY,
                    "sh_addr": 0x4000,
                    "data": struct.pack("<Q", 0),
                },
                {
                    "name": ".rela.dyn",
                    "sh_type": check.SHT_RELA,
                    "sh_entsize": 24,
                    "data": pack_rela(0x4000, 0, check.R_X86_64_RELATIVE, 0x2010),
                },
            ])
            self.assertEqual(check.init_array_targets(str(elf)), [0x2010])
            res = self._run_cli_with_map(tmp, elf)
            self.assertEqual(res.returncode, 1)
            self.assertIn("1 load-time initializers point into the AVX2 objects", res.stdout)

    def test_avx2_init_array_irelative_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            elf = self._write_elf(tmp, "bad_irel.so", [
                {
                    "name": ".init_array",
                    "sh_type": check.SHT_INIT_ARRAY,
                    "sh_addr": 0x4000,
                    "data": struct.pack("<Q", 0),
                },
                {
                    "name": ".rela.dyn",
                    "sh_type": check.SHT_RELA,
                    "sh_entsize": 24,
                    "data": pack_rela(0x4000, 0, check.R_X86_64_IRELATIVE, 0x2040),
                },
            ])
            self.assertEqual(check.init_array_targets(str(elf)), [0x2040])
            res = self._run_cli_with_map(tmp, elf)
            self.assertEqual(res.returncode, 1)
            self.assertIn("1 load-time initializers point into the AVX2 objects", res.stdout)

    def test_avx2_init_array_r_x86_64_64_via_dynsym_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Section 1 = .init_array, Section 2 = .dynsym, Section 3 = .rela.dyn (sh_link=2)
            dynsym = (
                pack_sym(0, st_shndx=0)       # sym 0: STN_UNDEF
                + pack_sym(0x2000, st_shndx=1)  # sym 1: defined in DSO
                + pack_sym(0x2050, st_shndx=0)  # sym 2: external SHN_UNDEF (ignored)
            )
            rela = (
                pack_rela(0x4000, 1, check.R_X86_64_64, 0x20)
                + pack_rela(0x4008, 2, check.R_X86_64_64, 0)
            )
            elf = self._write_elf(tmp, "bad_abs64.so", [
                {
                    "name": ".init_array",
                    "sh_type": check.SHT_INIT_ARRAY,
                    "sh_addr": 0x4000,
                    "data": struct.pack("<QQ", 0, 0),
                },
                {
                    "name": ".dynsym",
                    "sh_type": check.SHT_DYNSYM,
                    "sh_entsize": 24,
                    "data": dynsym,
                },
                {
                    "name": ".rela.dyn",
                    "sh_type": check.SHT_RELA,
                    "sh_link": 2,
                    "sh_entsize": 24,
                    "data": rela,
                },
            ])
            self.assertEqual(check.init_array_targets(str(elf)), [0x2020])
            res = self._run_cli_with_map(tmp, elf)
            self.assertEqual(res.returncode, 1)
            self.assertIn("1 load-time initializers point into the AVX2 objects", res.stdout)

    def test_avx2_init_array_relr_even_and_bitmap_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 4 slots at 0x4000, 0x4008, 0x4010, 0x4018.
            # RELR entry 0 (even): 0x4000 -> relocates 0x4000 (target 0x1010), advances where to 0x4008.
            # RELR entry 1 (odd bitmap): bit 0 -> 0x4008 (0x1020), bit 2 -> 0x4018 (0x2080).
            # bitmap = (1 << 0) | (1 << 2) = 0b101; encoded odd word = (bitmap << 1) | 1.
            init_data = struct.pack("<QQQQ", 0x1010, 0x1020, 0, 0x2080)
            relr_data = struct.pack("<QQ", 0x4000, (0b101 << 1) | 1)
            elf = self._write_elf(tmp, "bad_relr.so", [
                {
                    "name": ".init_array",
                    "sh_type": check.SHT_INIT_ARRAY,
                    "sh_addr": 0x4000,
                    "data": init_data,
                },
                {
                    "name": ".relr.dyn",
                    "sh_type": check.SHT_RELR,
                    "sh_entsize": 8,
                    "data": relr_data,
                },
            ])
            self.assertEqual(
                check.init_array_targets(str(elf)), [0x1010, 0x1020, 0x2080]
            )
            res = self._run_cli_with_map(tmp, elf)
            self.assertEqual(res.returncode, 1)
            self.assertIn("1 load-time initializers point into the AVX2 objects", res.stdout)

    def test_avx2_preinit_array_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            elf = self._write_elf(tmp, "bad_preinit.so", [
                {
                    "name": ".preinit_array",
                    "sh_type": check.SHT_PREINIT_ARRAY,
                    "sh_addr": 0x4000,
                    "data": struct.pack("<Q", 0),
                },
                {
                    "name": ".rela.dyn",
                    "sh_type": check.SHT_RELA,
                    "sh_entsize": 24,
                    "data": pack_rela(0x4000, 0, check.R_X86_64_RELATIVE, 0x2030),
                },
            ])
            self.assertEqual(check.init_array_targets(str(elf)), [0x2030])
            res = self._run_cli_with_map(tmp, elf)
            self.assertEqual(res.returncode, 1)
            self.assertIn("1 load-time initializers point into the AVX2 objects", res.stdout)

    def test_non_pie_static_init_array_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Non-PIE ET_EXEC (e_type=2): no relocations, raw pointers in .init_array
            # Include 0 and -1 sentinels to verify they are ignored.
            init_data = struct.pack("<QQQQ", 0, 0x1050, 0x2060, 0xFFFFFFFFFFFFFFFF)
            elf = self._write_elf(
                tmp,
                "static_non_pie",
                [{
                    "name": ".init_array",
                    "sh_type": check.SHT_INIT_ARRAY,
                    "sh_addr": 0x404000,
                    "data": init_data,
                }],
                e_type=2,
            )
            self.assertEqual(check.init_array_targets(str(elf)), [0x1050, 0x2060])
            res = self._run_cli_with_map(tmp, elf)
            self.assertEqual(res.returncode, 1)
            self.assertIn("1 load-time initializers point into the AVX2 objects", res.stdout)

    def test_renamed_avx2_init_array_is_not_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            # objcopy --rename-section .init_array=avx2_init_array preserves SHT_INIT_ARRAY
            # but the dynamic loader never runs avx2_init_array at load time.
            elf = self._write_elf(tmp, "renamed.so", [
                {
                    "name": "avx2_init_array",
                    "sh_type": check.SHT_INIT_ARRAY,
                    "sh_addr": 0x4000,
                    "data": struct.pack("<Q", 0),
                },
                {
                    "name": ".rela.dyn",
                    "sh_type": check.SHT_RELA,
                    "sh_entsize": 24,
                    "data": pack_rela(0x4000, 0, check.R_X86_64_RELATIVE, 0x2010),
                },
            ])
            self.assertEqual(check.init_array_targets(str(elf)), [])
            res = self._run_cli_with_map(tmp, elf)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

    def test_missing_readelf_on_path_still_checks_and_catches_leak(self):
        with tempfile.TemporaryDirectory() as tmp:
            elf = self._write_elf(tmp, "no_readelf.so", [
                {
                    "name": ".init_array",
                    "sh_type": check.SHT_INIT_ARRAY,
                    "sh_addr": 0x4000,
                    "data": struct.pack("<Q", 0),
                },
                {
                    "name": ".rela.dyn",
                    "sh_type": check.SHT_RELA,
                    "sh_entsize": 24,
                    "data": pack_rela(0x4000, 0, check.R_X86_64_RELATIVE, 0x2010),
                },
            ])
            res = self._run_cli_with_map(tmp, elf, strip_readelf=True)
            self.assertEqual(res.returncode, 1)
            self.assertNotIn("skipped", res.stdout)
            self.assertIn("1 load-time initializers point into the AVX2 objects", res.stdout)

    def test_corrupt_or_non_elf_fails_loudly_instead_of_skipping(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_file = pathlib.Path(tmp, "not_an_elf.bin")
            bad_file.write_bytes(b"not an elf binary at all")
            with self.assertRaises(ValueError):
                check.init_array_targets(str(bad_file))
            res = self._run_cli_with_map(tmp, bad_file, strip_readelf=True)
            self.assertEqual(res.returncode, 1)
            self.assertIn("load-time initializer check failed", res.stdout)

if __name__ == "__main__":
    unittest.main()
