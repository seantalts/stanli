#!/usr/bin/env python3
"""tools/build_cran_tarball.py without a compiler, R or deps/: the runtime
source lists, the -MM output parser, the DESCRIPTION rewrite, the
Makevars templates and lint, and configure's choice of flags."""
import os
import pathlib
import stat
import subprocess
import sys
import tempfile
import time
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import build_cran_tarball as cran

MANIFEST = """
# a comment
set(STANLI_MATRIX_KERNEL_SOURCES
  runtime/kernels/matrix_a.cpp
  runtime/kernels/matrix_b.cpp)
set(STANLI_RUNTIME_SOURCES
  runtime/src/one.cpp
  ${STANLI_MATRIX_KERNEL_SOURCES}
  # a comment
  runtime/src/two.cpp)
set(STANLI_IR_SOURCES
  runtime/src/ir.cpp
  runtime/src/one.cpp)
set(STANLI_JIT_SOURCES runtime/src/jit_helpers.cpp)
set(STANLI_CAPI_SOURCES
  runtime/src/capi.cpp
  runtime/src/stanc_embed_c.cpp)
set(STANLI_FIXED_NVECTOR_SOURCES
  runtime/kernels/fixed_n1.c)
"""

VECLIFT_CMAKE = """
add_library(veclift STATIC
  src/ir.cpp
  # a comment
  src/exec.cpp)
target_include_directories(veclift PUBLIC include)
"""

DESCRIPTION = """Package: stanli
Type: Package
Title: The Stan Language Interpreter
Version: 0.37.0
Authors@R: person("Sean", "Talts", email = "someone@example.com",
                  role = c("aut", "cre"))
Description: Compile and sample. Sampling starts at once on a bytecode
    virtual machine; a just-in-time compiler turns the model into native
    machine code in the background, and chains switch to it mid-run with
    identical finite results. The runtime library is downloaded
    on first use rather than bundled; see stanli_install(). The bundled
    'inst/js/stanc.js' is built from source; inst/js/stanc.js.src records its
    revision.
License: BSD_3_clause + file LICENSE
Imports: utils, tools, jsonlite,
    QuickJSR (>= 1.8.1)
NeedsCompilation: yes
"""


class InventoryTest(unittest.TestCase):
    def test_lists_that_no_list_names_are_compiled(self):
        cxx, c = cran.runtime_sources(MANIFEST)
        self.assertEqual(cxx, [
            "runtime/src/one.cpp", "runtime/kernels/matrix_a.cpp",
            "runtime/kernels/matrix_b.cpp", "runtime/src/two.cpp",
            "runtime/src/ir.cpp", "runtime/src/jit_helpers.cpp",
            "runtime/src/capi.cpp"])
        self.assertEqual(c, ["runtime/kernels/fixed_n1.c"])

    def test_unknown_variable_is_an_error(self):
        for ref in ("${NOPE}", "${STANLI_IR_SOURCES}"):
            text = MANIFEST.replace("${STANLI_MATRIX_KERNEL_SOURCES}", ref)
            with self.subTest(ref=ref), \
                    self.assertRaises(cran.PackagingError):
                cran.runtime_sources(text)

    def test_anything_but_set_lists_is_an_error(self):
        for extra in ("if(WIN32)\nendif()",
                      "list(APPEND STANLI_IR_SOURCES runtime/src/x.cpp)",
                      "set(STANLI_X runtime/src/x.hpp)"):
            with self.subTest(extra=extra), \
                    self.assertRaises(cran.PackagingError):
                cran.runtime_sources(MANIFEST + extra)

    def test_an_unsupported_command_after_many_lists_fails_fast(self):
        # A whole-file regex backtracked for minutes on this input.
        lists = "".join(f"set(STANLI_L{i}\n  runtime/src/f{i}.cpp\n)\n"
                        for i in range(200))
        text = lists + "list(APPEND STANLI_L0 runtime/src/x.cpp)\n"
        start = time.monotonic()
        with self.assertRaises(cran.PackagingError):
            cran.runtime_sources(text)
        self.assertLess(time.monotonic() - start, 1.0)

    def test_repository_sources_are_all_accounted_for(self):
        cxx, c = cran.runtime_sources((REPO / cran.SOURCES).read_text())
        self.assertIn("runtime/src/capi.cpp", cxx)
        self.assertIn("runtime/src/walnuts.cpp", cxx)
        # The package compiles the native JIT.
        self.assertIn("runtime/src/jit_veclift.cpp", cxx)
        self.assertIn("runtime/src/jit_helpers.cpp", cxx)
        veclift = cran.veclift_sources(
            (REPO / cran.VECLIFT / "CMakeLists.txt").read_text())
        self.assertIn("libs/veclift/src/codegen.cpp", veclift)
        self.assertIn("libs/veclift/src/exec.cpp", veclift)
        self.assertGreaterEqual(len(c), 1)
        for path in cxx + c + veclift:
            self.assertTrue((REPO / path).is_file(), path)
            self.assertNotIn(path, cran.EXCLUDED_SOURCES)
        self.assertEqual(
            cran.unaccounted_sources(REPO, cxx + c + veclift), [])
        for path in cran.EXCLUDED_SOURCES:
            self.assertTrue((REPO / path).is_file(), path)
        # A source that is both listed and in a bundle would be compiled
        # twice and define its symbols twice.
        bundled = cran.bundled_sources(REPO, cxx)
        self.assertIn("runtime/src/program_transform.cpp", bundled)
        self.assertEqual(sorted(set(bundled) & set(cxx)), [])
        self.assertEqual(len(bundled), len(set(bundled)))

    def test_veclift_sources(self):
        self.assertEqual(cran.veclift_sources(VECLIFT_CMAKE),
                         ["libs/veclift/src/ir.cpp",
                          "libs/veclift/src/exec.cpp"])
        with self.assertRaises(cran.PackagingError):
            cran.veclift_sources("add_library(other STATIC src/a.cpp)")

    def test_new_veclift_sources_are_unaccounted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "libs/veclift/src").mkdir(parents=True)
            (root / "libs/veclift/tests").mkdir()
            for name in ("src/ir.cpp", "src/new.cpp", "tests/t.cpp"):
                (root / "libs/veclift" / name).write_text("")
            # The tests are not part of the library.
            self.assertEqual(
                cran.unaccounted_sources(root, ["libs/veclift/src/ir.cpp"]),
                ["libs/veclift/src/new.cpp"])

    def test_bundle_members_are_accounted_for(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "runtime/kernels").mkdir(parents=True)
            (root / "runtime/src").mkdir()
            for name in ("kernels/a.cpp", "src/b.cpp", "src/c.cpp"):
                (root / "runtime" / name).write_text("")
            (root / "runtime/kernels/unity_x.cpp").write_text(
                '// #include "c.cpp"\n#include "a.cpp"\n'
                '#include "../src/b.cpp"  // NOLINT\n')
            compiled = ["runtime/kernels/unity_x.cpp"]
            self.assertEqual(cran.bundled_sources(root, compiled),
                             ["runtime/kernels/a.cpp", "runtime/src/b.cpp"])
            self.assertEqual(cran.unaccounted_sources(root, compiled),
                             ["runtime/src/c.cpp"])


class DepfileTest(unittest.TestCase):
    def test_continuations_escapes_and_rules(self):
        text = ("runtime/src/a.o: runtime/src/a.cpp \\\n"
                "  /x/y\\ z.hpp include/stan/math.hpp \\\n"
                "  b.h\n"
                "c.o: c.c d.h\n")
        self.assertEqual(cran.parse_depfile(text), [
            "runtime/src/a.cpp", "/x/y z.hpp", "include/stan/math.hpp",
            "b.h", "c.c", "d.h"])

    def test_hash_and_dollar_escapes(self):
        self.assertEqual(cran.parse_depfile("a.o: /p/a\\#b/c$$d.h\n"),
                         ["/p/a#b/c$d.h"])

    def test_phony_targets_are_skipped(self):
        self.assertEqual(cran.parse_depfile("a.o: a.c b.h\nb.h:\n"),
                         ["a.c", "b.h"])


class StagedPathTest(unittest.TestCase):
    def test_mapping(self):
        root = pathlib.Path("/r")
        mapping = [(root / "deps/math/stan", "include/stan"),
                   (root / "runtime", "runtime")]
        self.assertEqual(
            cran.staged_path(root / "deps/math/stan/math/rev.hpp", mapping),
            "include/stan/math/rev.hpp")
        self.assertEqual(
            cran.staged_path(root / "runtime/src/a.cpp", mapping),
            "runtime/src/a.cpp")
        self.assertIsNone(
            cran.staged_path(root / "deps/math/lib/eigen/Core", mapping))


class DescriptionTest(unittest.TestCase):
    def test_rewrite(self):
        fields = dict(cran.read_dcf(cran.cran_description(DESCRIPTION)))
        self.assertIn("RcppParallel (>= 6.2.0)", fields["Imports"])
        # Imported for StanHeaders.dll, which holds SUNDIALS on Windows.
        self.assertIn("StanHeaders (>= 2.32.5)", fields["Imports"])
        for package in ("RcppParallel", "StanHeaders"):
            self.assertIn(f"importFrom({package}, ", cran.NAMESPACE_IMPORTS)
        self.assertIn("QuickJSR (>= 1.8.1)", fields["Imports"])
        for package in cran.LINKING_TO:
            self.assertIn(package, fields["LinkingTo"])
        self.assertEqual(fields["SystemRequirements"], "C++20")
        self.assertTrue(fields["Authors@R"].startswith("c(person(\"Sean\""))
        self.assertIn('"Stan Development Team", role = "cph"',
                      fields["Authors@R"])
        self.assertIn('person("Gael", "Guennebaud", role = "cph"',
                      fields["Authors@R"])
        self.assertIn('person("Benoit", "Jacob", role = "cph"',
                      fields["Authors@R"])
        self.assertNotIn("Eigen authors", fields["Authors@R"])
        self.assertIn("inst/COPYRIGHTS", fields["Copyright"])
        self.assertEqual(fields["License"], "BSD_3_clause + file LICENSE")
        self.assertEqual(fields["Version"], "0.37.0")
        description = fields["Description"]
        words = " ".join(description.split())
        self.assertIn("compiled into the package", words)
        self.assertIn("On ARM64 and x86-64", words)
        self.assertIn("stanli_runtime_info()", words)
        self.assertNotIn("downloaded on first use", words)
        self.assertNotIn("Cranelift", words)
        self.assertIn("inst/js/stanc.js.src", words)
        for line in description.split("\n")[1:]:
            self.assertTrue(line.startswith("    "), line)

    def test_description_sentences_are_required(self):
        text = DESCRIPTION.replace("downloaded\n    on first use", "fetched")
        with self.assertRaises(cran.PackagingError):
            cran.cran_description(text)

    def test_builtin_runtime_is_defined(self):
        self.assertIn("-DSTANLI_BUILTIN_RUNTIME", cran.DEFINES)

    def test_jit_is_chosen_by_the_header(self):
        self.assertIn("-DSTANLI_JIT_IF_SUPPORTED", cran.DEFINES)
        self.assertNotIn("-DSTANLI_HAS_JIT", cran.DEFINES)
        self.assertNotIn("-DSTANLI_HAS_JIT=1", cran.DEFINES)
        self.assertIn("veclift/include", cran.STAGED_INCLUDES)
        header = (REPO / "runtime/include/stanli/stanli_jit.h").read_text()
        self.assertIn("STANLI_JIT_IF_SUPPORTED", header)

    def test_existing_requirements_are_kept(self):
        text = DESCRIPTION + "SystemRequirements: pandoc\n"
        fields = dict(cran.read_dcf(cran.cran_description(text)))
        self.assertEqual(fields["SystemRequirements"], "pandoc, C++20")

    def test_provenance_sentence_is_required(self):
        text = DESCRIPTION.replace("inst/js/stanc.js.src", "elsewhere")
        with self.assertRaises(cran.PackagingError):
            cran.cran_description(text)

    def test_repository_description(self):
        text = (REPO / "r/DESCRIPTION").read_text()
        fields = dict(cran.read_dcf(cran.cran_description(text)))
        self.assertIn("LinkingTo", fields)


def filled_templates() -> dict[str, str]:
    values = {
        "STANLI_CPPFLAGS": "-Iinclude \\\n  " + " ".join(cran.DEFINES),
        "STANLI_OBJECTS": cran.objects_value(
            ["runtime/src/a.cpp", "runtime/kernels/b.cpp"],
            ["runtime/kernels/c.c"]),
    }
    return {name: cran.fill((cran.CRAN_TEMPLATES / name).read_text(), values)
            for name in ("Makevars.in", "Makevars.win.in")}


class MakevarsTest(unittest.TestCase):
    def test_templates_are_portable(self):
        for name, text in filled_templates().items():
            self.assertEqual(cran.lint_makevars(text), [], name)

    def test_templates_are_filled(self):
        filled = filled_templates()
        self.assertNotIn("@STANLI_CPPFLAGS@", filled["Makevars.in"])
        self.assertIn("@STANLI_ARCH_CPPFLAGS@", filled["Makevars.in"])
        self.assertIn("@STANLI_FP_CXXFLAGS@", filled["Makevars.in"])
        self.assertIn("PKG_LIBS = @STANLI_LIBS@", filled["Makevars.in"])
        self.assertNotIn("@", filled["Makevars.win.in"])
        for text in filled.values():
            self.assertIn("CXX_STD = CXX20", text)
            self.assertIn("runtime/kernels/b.o \\\n  runtime/kernels/c.o",
                          text)
            self.assertIn("bridge.o", text)

    def test_lint_finds_gnu_make_and_bad_flags(self):
        bad = ("SRC = $(wildcard *.cpp)\n"
               "X := 1\n"
               "PKG_LIBS += -lfoo\n"
               "ifeq ($(OS),Windows_NT)\n"
               "endif\n"
               "%.o: %.cpp\n"
               "PKG_CXXFLAGS = -O3 -march=native \\\n"
               "  -ffp-contract=off -DOK=1\n")
        problems = cran.lint_makevars(bad)
        for expected in ("GNU make function", "GNU make assignment",
                         "GNU make directive", "pattern rule", "-O3",
                         "-march=native", "-ffp-contract=off"):
            self.assertTrue(any(expected in p for p in problems),
                            (expected, problems))
        self.assertFalse(any("-DOK" in p for p in problems))

    def test_lint_ignores_backticks_and_comments(self):
        text = ("# $(shell nope) -O3\n"
                "PKG_LIBS = `Rscript -e 'cat(\"-fopenmp\")'` -lm\n")
        self.assertEqual(cran.lint_makevars(text), [])


class CapiHeaderTest(unittest.TestCase):
    def test_forwarder_reaches_the_r_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp)
            header = src / cran.CAPI_HEADER
            header.parent.mkdir(parents=True)
            header.write_text(cran.capi_forwarder())
            (src / cran.CAPI_COPY).write_text("/* capi */\n")
            self.assertEqual(cran.unstaged_includes(src), {})
            name = cran.INCLUDE_LINE.search(header.read_text()).group(2)
            self.assertEqual((header.parent / name).resolve(),
                             (src / cran.CAPI_COPY).resolve())

    def test_r_copy_matches_the_runtime_header(self):
        self.assertEqual((REPO / "r/src" / cran.CAPI_COPY).read_bytes(),
                         (REPO / cran.CAPI_HEADER).read_bytes())


class EigenCopyrightTest(unittest.TestCase):
    def test_reads_the_holders_of_each_notice_form(self):
        text = ("// Copyright (C) 2008-2014 Gael Guennebaud <g@x.org>\n"
                "// Copyright (C) 2009 Mark Borgerding mark a borgerding net\n"
                "/* Copyright 2017 The TensorFlow Authors. All Rights "
                "Reserved.\n"
                " * Copyright (c) 1994 by Xerox Corporation.  All rights "
                "reserved.\n"
                "// Copyright (C) 2015 Juraj Oršulić, University of Zagreb\n"
                "// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS\n")
        self.assertEqual(cran.eigen_copyright_holders(text), {
            "Gael Guennebaud", "Mark Borgerding", "The TensorFlow Authors",
            "Xerox Corporation", "Juraj Oršulić"})

    def test_unlisted_ignores_case_accents_and_spacing(self):
        copyrights = "Juraj Orsulic, NVIDIA Corporation, Gael Guennebaud"
        self.assertEqual(
            cran.unlisted_holders({"Juraj Oršulić", "NVIDIA CORPORATION",
                                   "Gael  Guennebaud", "Benoit Jacob"},
                                  copyrights),
            ["Benoit Jacob"])

    def test_the_template_names_its_bundled_holders(self):
        copyrights = (cran.CRAN_TEMPLATES / "COPYRIGHTS").read_text()
        for holder in ("Gael Guennebaud", "Benoit Jacob", "MPL 2.0",
                       "Eigen/src/Core/Fill.h", "eigen-STAN_CHANGES.md"):
            self.assertIn(holder, copyrights)


class PragmaTest(unittest.TestCase):
    def test_comments_out_what_r_cmd_check_reports(self):
        text = ('#pragma GCC diagnostic push\n'
                '  #pragma GCC diagnostic ignored "-Wshadow"\n'
                '#pragma clang diagnostic ignored "-Wc11-extensions"\n'
                '#pragma warning(disable : 4100)\n')
        self.assertEqual(
            cran.SUPPRESSING_PRAGMA.sub(r"// \1", text),
            '#pragma GCC diagnostic push\n'
            '//   #pragma GCC diagnostic ignored "-Wshadow"\n'
            '// #pragma clang diagnostic ignored "-Wc11-extensions"\n'
            '#pragma warning(disable : 4100)\n')


class UnstagedIncludesTest(unittest.TestCase):
    def test_reports_only_staged_trees_and_quoted_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp)
            (src / "include/stan").mkdir(parents=True)
            (src / "include/stan/a.hpp").write_text(
                '#include <stan/b.hpp>\n#include <vector>\n'
                '#include <Eigen/Dense>\n#include "local.h"\n'
                '#include <boost/math/tools/config.hpp>\n'
                '#include "stan/a.hpp"\n')
            found = cran.unstaged_includes(src)
        self.assertEqual(sorted(found), ["Eigen/Dense", "local.h",
                                         "stan/b.hpp"])

    def test_reads_eigen_headers_without_a_suffix(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp)
            (src / "include/Eigen/src/Core/arch/SSE").mkdir(parents=True)
            (src / "include/Eigen/src/Core/arch/SSE/PacketMath.h").touch()
            (src / "include/Eigen/Core").write_text(
                '#include "src/Core/arch/SSE/PacketMath.h"\n'
                '#include "src/Core/arch/AltiVec/PacketMath.h"\n'
                '#include "src/Core/Missing.h"\n')
            found = cran.unstaged_includes(src)
        # AltiVec is a CPU whose SIMD code the package does not ship.
        self.assertEqual(found, {"src/Core/Missing.h": ["include/Eigen/Core"]})


class ConfigureTest(unittest.TestCase):
    def run_configure(self, machine: str, linker_option: str = "",
                      fp_option: str = "") -> str:
        """linker_option is what the fake compiler does when asked to link
        with -Wl,--no-keep-memory, and fp_option what it does when asked to
        compile with -ffp-contract=off: "" rejects it, "ok" accepts it and
        "warn" accepts it with a message. "fused" accepts it but writes a
        fused multiply-add, as when a later flag (-ffast-math) wins."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            (tmp / "bin").mkdir()
            cc = tmp / "cc"
            link = {"": "exit 1", "ok": "exit 0",
                    "warn": "echo 'ld: warning: ignored'; exit 0"}
            # The assembly that the compiler writes to its -o file.
            asm = {"": "exit 1", "ok": "echo 'ret' > \"$out\"; exit 0",
                   "warn": "echo 'warning: ignored'; "
                           "echo 'ret' > \"$out\"; exit 0",
                   "fused": "echo 'fmadd d0, d1, d0, d2' > \"$out\"; exit 0"}
            cc.write_text(
                "#!/bin/sh\n"
                f'case "$*" in *-dumpmachine*) echo {machine}; exit 0 ;; esac\n'
                f'case "$*" in *--no-keep-memory*) {link[linker_option]} ;; esac\n'
                'out=; prev=\n'
                'for a in "$@"; do [ "$prev" = -o ] && out=$a; prev=$a; done\n'
                f'case "$*" in *-ffp-contract=off*) {asm[fp_option]} ;; esac\n'
                "exit 1\n")
            r = tmp / "bin/R"
            r.write_text(f'#!/bin/sh\ncase "$*" in *CPICFLAGS*) echo -fpic ;;'
                         ' *CXX20PICFLAGS*) echo -fpic ;;'
                         ' *CXX20STD*) echo -std=gnu++20 ;;'
                         ' *CXX20FLAGS*) echo -O2 ;;'
                         f' *) echo {cc} ;; esac\n')
            # Stands in for Rscript tools/ldflags.R: a quoted path with a
            # space, characters that sed treats specially, and "#" and "$",
            # which make does.
            rscript = tmp / "bin/Rscript"
            rscript.write_text(
                "#!/bin/sh\necho \"'/a b/x&y|z#w\\$v.a' -ltbb\"\n")
            for script in (cc, r, rscript):
                script.chmod(script.stat().st_mode | stat.S_IEXEC)
            pkg = tmp / "pkg"
            (pkg / "src").mkdir(parents=True)
            (pkg / "src/Makevars.in").write_text(
                "PKG_CPPFLAGS = -Iinclude @STANLI_ARCH_CPPFLAGS@\n"
                "PKG_CXXFLAGS = @STANLI_FP_CXXFLAGS@\n"
                "PKG_LIBS = @STANLI_LIBS@\n")
            subprocess.run(["sh", str(cran.CRAN_TEMPLATES / "configure")],
                           cwd=pkg, check=True, capture_output=True,
                           env={**os.environ, "R_HOME": str(tmp)})
            self.assertEqual(sorted(p.name for p in pkg.iterdir()), ["src"])
            return (pkg / "src/Makevars").read_text()

    LIBS = "PKG_CXXFLAGS = \nPKG_LIBS = '/a b/x&y|z\\#w$$v.a' -ltbb\n"

    def test_x86_keeps_boost_default(self):
        self.assertEqual(self.run_configure("x86_64-pc-linux-gnu"),
                         "PKG_CPPFLAGS = -Iinclude \n" + self.LIBS)

    def test_other_targets_turn_promotion_off(self):
        self.assertEqual(
            self.run_configure("aarch64-unknown-linux-gnu"),
            "PKG_CPPFLAGS = -Iinclude "
            "-DBOOST_MATH_PROMOTE_DOUBLE_POLICY=false\n" + self.LIBS)

    def test_cpus_without_shipped_simd_code_turn_eigen_simd_off(self):
        self.assertEqual(
            self.run_configure("powerpc64le-unknown-linux-gnu"),
            "PKG_CPPFLAGS = -Iinclude "
            "-DBOOST_MATH_PROMOTE_DOUBLE_POLICY=false "
            "-DEIGEN_DONT_VECTORIZE\n" + self.LIBS)

    def test_gnu_ld_links_without_keeping_memory(self):
        self.assertEqual(
            self.run_configure("x86_64-pc-linux-gnu", "ok"),
            "PKG_CPPFLAGS = -Iinclude \n" +
            self.LIBS.replace("-ltbb", "-ltbb -Wl,--no-keep-memory"))

    def test_a_compiler_that_takes_it_compiles_without_contraction(self):
        self.assertEqual(
            self.run_configure("aarch64-unknown-linux-gnu", fp_option="ok"),
            "PKG_CPPFLAGS = -Iinclude "
            "-DBOOST_MATH_PROMOTE_DOUBLE_POLICY=false "
            "-DSTANLI_FP_CONTRACT_OFF\n" +
            self.LIBS.replace("PKG_CXXFLAGS = ",
                              "PKG_CXXFLAGS = -ffp-contract=off"))

    def test_a_later_flag_that_fuses_keeps_the_jit_off(self):
        self.assertEqual(
            self.run_configure("aarch64-unknown-linux-gnu", fp_option="fused"),
            "PKG_CPPFLAGS = -Iinclude "
            "-DBOOST_MATH_PROMOTE_DOUBLE_POLICY=false\n" +
            self.LIBS.replace("PKG_CXXFLAGS = ",
                              "PKG_CXXFLAGS = -ffp-contract=off"))

    def test_a_compiler_that_warns_does_not_get_the_fp_option(self):
        self.assertEqual(
            self.run_configure("x86_64-pc-linux-gnu", fp_option="warn"),
            "PKG_CPPFLAGS = -Iinclude \n" + self.LIBS)

    def test_a_linker_that_warns_does_not_get_the_option(self):
        self.assertEqual(self.run_configure("x86_64-pc-linux-gnu", "warn"),
                         "PKG_CPPFLAGS = -Iinclude \n" + self.LIBS)


if __name__ == "__main__":
    unittest.main()
