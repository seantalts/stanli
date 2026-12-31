#!/usr/bin/env python3
"""tools/build_cran_tarball.py without a compiler, R or deps/: the runtime
source lists, the -MM output parser, the DESCRIPTION rewrite, the
Makevars templates and lint, and configure's choice of flags."""
from __future__ import annotations

import os
import pathlib
import shutil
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
add_library(veclift_blas STATIC
  src/blas.cpp)
target_include_directories(veclift PUBLIC include)
"""

DESCRIPTION = """Package: stanli
Type: Package
Title: The Stan Language Interpreter
Version: 0.37.0
Authors@R: person("Sean", "Talts", email = "someone@example.com",
                  role = c("aut", "cre"))
Description: Compile and sample. Sampling starts at once on a direct IR
    walker; a just-in-time compiler turns the model into native
    machine code in the background, and chains switch to it mid-run with
    identical finite results. Prebuilt binaries and the CRAN source package
    compile the runtime into the package; see stanli_runtime_info(). The bundled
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
        self.assertIn("runtime/kernels/constrain.cpp", bundled)
        self.assertIn("runtime/src/stanlir_interp_udf.cpp", bundled)
        self.assertEqual(sorted(set(bundled) & set(cxx)), [])
        self.assertEqual(len(bundled), len(set(bundled)))

    def test_veclift_sources(self):
        self.assertEqual(cran.veclift_sources(VECLIFT_CMAKE),
                         ["libs/veclift/src/ir.cpp",
                          "libs/veclift/src/exec.cpp",
                          "libs/veclift/src/blas.cpp"])
        with self.assertRaises(cran.PackagingError):
            cran.veclift_sources("add_library(other STATIC src/a.cpp)")
        with self.assertRaises(cran.PackagingError):
            cran.veclift_sources("add_library(veclift STATIC src/ir.cpp)")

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

    def test_duplicate_bundle_member_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "runtime/src").mkdir(parents=True)
            (root / "runtime/src/shared.cpp").write_text("int f() { return 1; }\n")
            (root / "runtime/src/a.cpp").write_text('#include "shared.cpp"\n')
            (root / "runtime/src/b.cpp").write_text('#include "shared.cpp"\n')
            with self.assertRaises(cran.PackagingError) as ctx:
                cran.bundled_sources(
                    root, ["runtime/src/a.cpp", "runtime/src/b.cpp"])
            self.assertIn("shared.cpp", str(ctx.exception))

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

    def test_ordinary_tu_nested_cpp_includes_are_accounted_for(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "runtime/src").mkdir(parents=True)
            for name in ("main.cpp", "part.cpp", "nested.cpp", "orphan.cpp"):
                (root / "runtime/src" / name).write_text("")
            (root / "runtime/src/main.cpp").write_text(
                '#include "part.cpp"  // NOLINT\n')
            (root / "runtime/src/part.cpp").write_text(
                '#include "nested.cpp"\n')
            compiled = ["runtime/src/main.cpp"]
            self.assertEqual(
                cran.bundled_sources(root, compiled),
                ["runtime/src/part.cpp", "runtime/src/nested.cpp"])
            self.assertEqual(cran.unaccounted_sources(root, compiled),
                             ["runtime/src/orphan.cpp"])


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

    def test_apple_clang_sdk_settings_metadata_filter(self):
        self.assertTrue(cran.is_sdk_metadata(pathlib.Path(
            "/Applications/Xcode.app/Contents/Developer/Platforms/"
            "MacOSX.platform/Developer/SDKs/MacOSX.sdk/SDKSettings.json")))
        self.assertFalse(cran.is_sdk_metadata(
            pathlib.Path("/repo/runtime/include/SDKSettings.json")))
        self.assertFalse(cran.is_sdk_metadata(pathlib.Path(
            "/Applications/Xcode.app/Contents/Developer/Platforms/"
            "MacOSX.platform/Developer/SDKs/MacOSX.sdk/usr/include/math.h")))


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
        self.assertIn('"Sun Microsystems, Inc.", role = "cph"',
                      fields["Authors@R"])
        self.assertNotIn("Guennebaud", fields["Authors@R"])
        self.assertNotIn("Eigen authors", fields["Authors@R"])
        self.assertIn("RcppEigen", fields["LinkingTo"])
        self.assertIn("inst/COPYRIGHTS", fields["Copyright"])
        self.assertIn("FDLIBM", fields["Copyright"])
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
        text = DESCRIPTION.replace("Prebuilt binaries and the CRAN source package\n    compile the runtime", "The runtime is fetched")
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

    def test_suggests_drops_promoted_imports_and_keeps_others(self):
        text = (DESCRIPTION +
                "Suggests: V8, RcppParallel (>= 5.0.0), StanHeaders (>= 2.0),\n"
                "    testthat (>= 3.0.0)\n")
        fields = dict(cran.read_dcf(cran.cran_description(text)))
        self.assertIn("RcppParallel (>= 6.2.0)", fields["Imports"])
        self.assertIn("StanHeaders (>= 2.32.5)", fields["Imports"])
        suggests = [s.strip() for s in fields["Suggests"].replace("\n", " ").split(",")]
        self.assertEqual(suggests, ["V8", "testthat (>= 3.0.0)"])

    def test_repository_description(self):
        text = (REPO / "r/DESCRIPTION").read_text()
        fields = dict(cran.read_dcf(cran.cran_description(text)))
        self.assertIn("LinkingTo", fields)

    def test_fdlibm_attribution_files(self):
        for rel in ("tools/cran/fdlibm-LICENSE.txt", "THIRD_PARTY_LICENSES.md"):
            notice = (REPO / rel).read_text()
            self.assertIn("Copyright (C) 1993 by Sun Microsystems, Inc.",
                          notice, rel)
            self.assertIn(
                "Developed at SunPro, a Sun Microsystems, Inc. business.",
                notice, rel)
            self.assertIn(
                "Developed at SunSoft, a Sun Microsystems, Inc. business.",
                notice, rel)
            self.assertIn("From FDLIBM s_erf.c and s_log1p.c:", notice, rel)
            self.assertIn("From FDLIBM e_lgamma_r.c and e_log.c:", notice, rel)
            self.assertIn("provided that this notice\n * is preserved.",
                          notice, rel)
        copyrights = (REPO / "tools/cran/COPYRIGHTS").read_text()
        self.assertIn("inst/licenses/fdlibm-LICENSE.txt", copyrights)
        self.assertIn("Sun Microsystems, Inc.", copyrights)
        for rel in ("runtime/include/stanli/block_math_special.hpp",
                    "runtime/include/stanli/block_math_prim.hpp",
                    "libs/veclift/include/veclift/math_tables.hpp",
                    "libs/veclift/include/veclift/math.hpp"):
            header = (REPO / rel).read_text()
            self.assertIn("Copyright (C) 1993 by Sun Microsystems, Inc.",
                          header, rel)
            self.assertIn("provided that this notice", header, rel)
        prim = (REPO / "runtime/include/stanli/block_math_prim.hpp").read_text()
        self.assertIn(
            "Developed at SunPro, a Sun Microsystems, Inc. business.", prim)
        self.assertIn(
            "Developed at SunSoft, a Sun Microsystems, Inc. business.", prim)

    def test_check_bundled_stanc_js_validates_v4_provenance_without_git(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "repo"
            for rel in ("tools/check_bundled_stanc_js.sh",
                        "tools/stanc_embed/provenance.sh",
                        "tools/stanc_embed/build_js.sh",
                        "tools/stanc_embed/fix_static_newline.sh",
                        "tools/stanc_embed/install_overlay.sh",
                        "deps/pins.env",
                        "r/inst/js/stanc.js",
                        "r/inst/js/stanc.js.src"):
                dest = root / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(REPO / rel, dest)
            for rel in ("compiler/js", "compiler/ocaml"):
                shutil.copytree(REPO / rel, root / rel)
            # Passes without any .git directory or network access.
            ok = subprocess.run(
                ["bash", "tools/check_bundled_stanc_js.sh"],
                cwd=root, capture_output=True, text=True)
            self.assertEqual(ok.returncode, 0, ok.stderr)

            src_file = root / "r/inst/js/stanc.js.src"
            original = src_file.read_text()
            self.assertNotIn("stanli_src_sha=", original)
            self.assertNotIn("stanli_src_repo=", original)

            for field, bad_val in (
                ("format", "stanli-portable-stancjs-v3"),
                ("producer_inputs_sha256", "0" * 64),
                ("stanc3_src_sha", "0" * 40),
                ("artifact_sha256", "f" * 64),
            ):
                with self.subTest(field=field):
                    src_file.write_text(
                        "\n".join(
                            f"{field}={bad_val}"
                            if line.startswith(f"{field}=") else line
                            for line in original.splitlines()) + "\n")
                    proc = subprocess.run(
                        ["bash", "tools/check_bundled_stanc_js.sh"],
                        cwd=root, capture_output=True, text=True)
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertIn(field, proc.stderr)

            # Rejects legacy stanli_src_sha field if re-introduced.
            src_file.write_text(original + "stanli_src_sha=" + "0" * 40 + "\n")
            proc = subprocess.run(
                ["bash", "tools/check_bundled_stanc_js.sh"],
                cwd=root, capture_output=True, text=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("stanli_src_sha", proc.stderr)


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
        self.assertEqual(sorted(found), ["local.h", "stan/b.hpp"])

    def test_guarded_out_stubs_enforce_guard_and_have_no_unstaged_includes(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp)
            for dest, guard in cran.GUARDED_OUT_HEADERS.items():
                out = src / dest
                out.parent.mkdir(parents=True, exist_ok=True)
                stub = cran.guarded_out_stub(dest, guard)
                self.assertIn(f"#ifndef {guard}\n", stub)
                self.assertIn("#error", stub)
                out.write_text(stub)
            self.assertEqual(cran.unstaged_includes(src), {})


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
            # Stands in for Rscript tools/ldflags.R <machine>: records the
            # target triple passed by configure and prints a quoted path with
            # a space, characters that sed treats specially, and "#" and "$",
            # which make does.
            rscript = tmp / "bin/Rscript"
            arg_log = tmp / "ldflags_arg"
            rscript.write_text(
                "#!/bin/sh\n"
                f'printf "%s" "$2" > "{arg_log}"\n'
                "echo \"'/a b/x&y|z#w\\$v.a' -ltbb\"\n")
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
            self.assertEqual(arg_log.read_text(), machine)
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

    def test_apple_silicon_enables_accelerate(self):
        for triple in ("arm64-apple-darwin24.0.0",
                       "aarch64-apple-darwin23.6.0"):
            with self.subTest(triple=triple):
                self.assertEqual(
                    self.run_configure(triple),
                    "PKG_CPPFLAGS = -Iinclude "
                    "-DBOOST_MATH_PROMOTE_DOUBLE_POLICY=false "
                    "-DSTANLI_ACCELERATE=1\n" +
                    self.LIBS.replace("-ltbb", "-ltbb -framework Accelerate"))

    def test_intel_macos_keeps_accelerate_off(self):
        self.assertEqual(self.run_configure("x86_64-apple-darwin23.6.0"),
                         "PKG_CPPFLAGS = -Iinclude \n" + self.LIBS)

    def test_emscripten_disables_threads_and_promotion(self):
        self.assertEqual(
            self.run_configure("wasm32-unknown-emscripten"),
            "PKG_CPPFLAGS = -Iinclude "
            "-DBOOST_MATH_PROMOTE_DOUBLE_POLICY=false "
            "-USTAN_THREADS\n" + self.LIBS)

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


def _ar_archive(members: list[tuple[str, bytes]]) -> bytes:
    """Build a minimal Unix ar archive from (name, body) pairs."""
    out = bytearray(b"!<arch>\n")
    for name, body in members:
        header = (
            f"{name:<16}{'0':<12}{'0':<6}{'0':<6}{'100644':<8}"
            f"{len(body):<10}`\n"
        ).encode("ascii")
        assert len(header) == 60
        out += header
        out += body
        if len(body) % 2:
            out += b"\n"
    return bytes(out)


WASM_OBJ = b"\x00asm\x01\x00\x00\x00"
ELF_OBJ = b"\x7fELF\x02\x01\x01\x00"
BC_OBJ = b"BC\xc0\xde\x00\x00\x00\x00"
BC_WRAP_OBJ = b"\xde\xc0\x17\x0b\x00\x00\x00\x00"


@unittest.skipUnless(shutil.which("Rscript"), "Rscript not installed")
class LdflagsTest(unittest.TestCase):
    SCRIPT = cran.CRAN_TEMPLATES / "ldflags.R"

    def _make_fake_stan_headers(self, lib_root: pathlib.Path,
                                archive: bytes | None) -> pathlib.Path:
        pkg = lib_root / "StanHeaders"
        (pkg / "lib").mkdir(parents=True)
        (pkg / "DESCRIPTION").write_text(
            "Package: StanHeaders\nVersion: 2.39.1\n")
        lib_path = pkg / "lib/libStanHeaders.a"
        if archive is not None:
            lib_path.write_bytes(archive)
        return lib_path

    def _run_ldflags(self, target: str | None = None, *,
                     r_libs: list[pathlib.Path] = (),
                     webr_root: pathlib.Path | None = None,
                     keep_host_libs: bool = False
                     ) -> subprocess.CompletedProcess[str]:
        cmd = ["Rscript", str(self.SCRIPT)]
        if target is not None:
            cmd.append(target)
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
        if keep_host_libs:
            env.update(os.environ)
        else:
            env["R_LIBS_SITE"] = ""
            env["R_LIBS_USER"] = ""
        if r_libs:
            joined = os.pathsep.join(str(p) for p in r_libs)
            if keep_host_libs and os.environ.get("R_LIBS"):
                joined = joined + os.pathsep + os.environ["R_LIBS"]
            env["R_LIBS"] = joined
        elif not keep_host_libs:
            env["R_LIBS"] = ""
        if webr_root is not None:
            env["WEBR_ROOT"] = str(webr_root)
        else:
            env.pop("WEBR_ROOT", None)
        return subprocess.run(cmd, capture_output=True, text=True, env=env)

    def _assert_lib_selected(self, stdout: str, path: pathlib.Path,
                             *, resolve: bool = False) -> None:
        out = stdout.strip()
        if os.name == "nt":
            self.assertEqual(pathlib.Path(out).resolve(), path.resolve())
        else:
            expected = path.resolve() if resolve else path
            self.assertEqual(out, f"'{expected}'")

    def test_emscripten_omits_host_archive_and_skips_rcppparallel(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib_root = pathlib.Path(tmp) / "host-lib"
            self._make_fake_stan_headers(
                lib_root, _ar_archive([("cvodea.o/", ELF_OBJ)]))
            proc = self._run_ldflags("wasm32-unknown-emscripten",
                                     r_libs=[lib_root])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout, "")
            self.assertIn("omitting host archive", proc.stderr)

    def test_emscripten_prefers_wasm_archive_over_host_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            host_root = pathlib.Path(tmp) / "host-lib"
            wasm_root = pathlib.Path(tmp) / "wasm-lib"
            self._make_fake_stan_headers(
                host_root, _ar_archive([("cvodea.o/", ELF_OBJ)]))
            wasm_lib = self._make_fake_stan_headers(
                wasm_root, _ar_archive([("/", b""), ("//", b""),
                                        ("cvodea.o/", WASM_OBJ)]))
            proc = self._run_ldflags("wasm32-unknown-emscripten",
                                     r_libs=[host_root, wasm_root])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self._assert_lib_selected(proc.stdout, wasm_lib, resolve=True)

    def test_emscripten_finds_webr_root_wasm_library_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            host_root = pathlib.Path(tmp) / "host-lib"
            self._make_fake_stan_headers(
                host_root, _ar_archive([("cvodea.o/", ELF_OBJ)]))
            webr = pathlib.Path(tmp) / "webr"
            direct = webr / "wasm/lib/libStanHeaders.a"
            direct.parent.mkdir(parents=True)
            direct.write_bytes(_ar_archive([("cvodea.o/", WASM_OBJ)]))
            proc = self._run_ldflags("wasm32-unknown-emscripten",
                                     r_libs=[host_root], webr_root=webr)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self._assert_lib_selected(proc.stdout, direct)

            direct.unlink()
            r_lib = (webr / "wasm/R-4.6.0/lib/R/library/"
                     "StanHeaders/lib/libStanHeaders.a")
            r_lib.parent.mkdir(parents=True)
            r_lib.write_bytes(_ar_archive([("cvodea.o/", WASM_OBJ)]))
            proc = self._run_ldflags("wasm32-unknown-emscripten",
                                     r_libs=[host_root], webr_root=webr)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self._assert_lib_selected(proc.stdout, r_lib)

    def test_emscripten_rejects_llvm_bitcode_and_wrapper_archives(self):
        for obj in (BC_OBJ, BC_WRAP_OBJ):
            with self.subTest(magic=obj[:4]), \
                    tempfile.TemporaryDirectory() as tmp:
                bc_root = pathlib.Path(tmp) / "bc-lib"
                self._make_fake_stan_headers(
                    bc_root, _ar_archive([("cvodea.o/", obj)]))
                proc = self._run_ldflags("wasm32-unknown-emscripten",
                                         r_libs=[bc_root])
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertEqual(proc.stdout, "")

    def test_emscripten_handles_bsd_symdef_and_gnu_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            bsd_root = pathlib.Path(tmp) / "bsd-lib"
            symdef_name = b"__.SYMDEF SORTED\x00\x00\x00\x00"
            obj_name = b"cvodea.o\x00\x00\x00\x00"
            bsd_lib = self._make_fake_stan_headers(
                bsd_root,
                _ar_archive([
                    (f"#1/{len(symdef_name)}", symdef_name + b"\x00" * 4),
                    (f"#1/{len(obj_name)}", obj_name + WASM_OBJ),
                ]))
            proc = self._run_ldflags("wasm32-unknown-emscripten",
                                     r_libs=[bsd_root])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self._assert_lib_selected(proc.stdout, bsd_lib, resolve=True)

            gnu_root = pathlib.Path(tmp) / "gnu-lib"
            self._make_fake_stan_headers(
                gnu_root,
                _ar_archive([("/SYM64/", b"\x00" * 8), ("//", b"cvodea.o/\n"),
                             ("/0", ELF_OBJ)]))
            proc = self._run_ldflags("wasm32-unknown-emscripten",
                                     r_libs=[gnu_root])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout, "")

    def test_emscripten_handles_odd_padding_and_mixed_archives(self):
        with tempfile.TemporaryDirectory() as tmp:
            odd_root = pathlib.Path(tmp) / "odd-lib"
            odd_lib = self._make_fake_stan_headers(
                odd_root,
                _ar_archive([("/", b"\x01\x02\x03"), ("//", b"a.o/\n"),
                             ("a.o/", WASM_OBJ)]))
            proc = self._run_ldflags("wasm32-unknown-emscripten",
                                     r_libs=[odd_root])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self._assert_lib_selected(proc.stdout, odd_lib, resolve=True)

            mixed_root = pathlib.Path(tmp) / "mixed-lib"
            self._make_fake_stan_headers(
                mixed_root,
                _ar_archive([("a.o/", WASM_OBJ), ("b.o/", ELF_OBJ)]))
            proc = self._run_ldflags("wasm32-unknown-emscripten",
                                     r_libs=[mixed_root])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout, "")

            # Empty and metadata-only archives contain no wasm objects.
            for name, data in (
                ("empty", b"!<arch>\n"),
                ("meta-only", _ar_archive([("/", b"\x00\x00\x00\x00")])),
                ("truncated", _ar_archive([("a.o/", WASM_OBJ)])[:-3]),
            ):
                with self.subTest(case=name):
                    root = pathlib.Path(tmp) / f"{name}-lib"
                    self._make_fake_stan_headers(root, data)
                    proc = self._run_ldflags("wasm32-unknown-emscripten",
                                             r_libs=[root])
                    self.assertEqual(proc.returncode, 0, proc.stderr)
                    self.assertEqual(proc.stdout, "")

    def test_emscripten_falls_through_after_corrupt_headers(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_trailer_hdr = bytearray(
                (f"{'a.o/':<16}{'0':<12}{'0':<6}{'0':<6}{'100644':<8}"
                 f"{len(WASM_OBJ):<10}!!\n")[:60].encode("ascii"))
            bad_trailer_hdr[58:60] = b"!!"
            bad_trailer = b"!<arch>\n" + bytes(bad_trailer_hdr) + WASM_OBJ

            nul_hdr = bytearray(
                (f"{'a.o/':<16}{'0':<12}{'0':<6}{'0':<6}{'100644':<8}"
                 f"{len(WASM_OBJ):<10}`\n").encode("ascii"))
            nul_hdr[2] = 0
            nul_archive = b"!<arch>\n" + bytes(nul_hdr) + WASM_OBJ

            bad1 = pathlib.Path(tmp) / "bad-trailer"
            bad2 = pathlib.Path(tmp) / "bad-nul"
            good = pathlib.Path(tmp) / "good with space"
            self._make_fake_stan_headers(bad1, bad_trailer)
            self._make_fake_stan_headers(bad2, nul_archive)
            good_lib = self._make_fake_stan_headers(
                good, _ar_archive([("a.o/", WASM_OBJ)]))
            proc = self._run_ldflags("wasm32-unknown-emscripten",
                                     r_libs=[bad1, bad2, good])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self._assert_lib_selected(proc.stdout, good_lib, resolve=True)

    def test_emscripten_rejects_malformed_or_directory_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_root = pathlib.Path(tmp) / "bad-lib"
            self._make_fake_stan_headers(bad_root, b"not an archive")
            proc = self._run_ldflags("wasm32-unknown-emscripten",
                                     r_libs=[bad_root])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout, "")

            dir_root = pathlib.Path(tmp) / "dir-lib"
            dir_lib = self._make_fake_stan_headers(dir_root, None)
            dir_lib.mkdir()
            proc = self._run_ldflags("wasm32-unknown-emscripten",
                                     r_libs=[dir_root])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout, "")

    @unittest.skipIf(os.name == "nt", "POSIX shQuote output")
    def test_host_target_keeps_host_archive(self):
        has_rcpp_parallel = subprocess.run(
            ["Rscript", "-e",
             "quit(status = !requireNamespace('RcppParallel', quietly = TRUE))"],
            capture_output=True).returncode == 0
        if not has_rcpp_parallel:
            self.skipTest("RcppParallel not installed")
        with tempfile.TemporaryDirectory() as tmp:
            host_root = pathlib.Path(tmp) / "host-lib"
            host_lib = self._make_fake_stan_headers(
                host_root, _ar_archive([("cvodea.o/", ELF_OBJ)]))
            for target in ("x86_64-pc-linux-gnu", "", None):
                with self.subTest(target=target):
                    proc = self._run_ldflags(target, r_libs=[host_root],
                                             keep_host_libs=True)
                    self.assertEqual(proc.returncode, 0, proc.stderr)
                    self.assertTrue(
                        proc.stdout.startswith(f"'{host_lib.resolve()}' "),
                        proc.stdout)



class ArkodeStagingTest(unittest.TestCase):
    def test_sanitize_arkode_c_rewrites_and_fails_loudly(self):
        arkode = (
            'sprintf(err_type,"WARNING");\n'
            'sprintf(err_type,"ERROR");\n'
            'vsprintf(msg, msgfmt, ap);\n'
            '#ifndef NO_FPRINTF_OUTPUT\n'
            'STAN_SUNDIALS_FPRINTF(stderr, "err");\n'
            '#endif\n'
        )
        out = cran.sanitize_arkode_c("arkode.c", arkode)
        self.assertIn("#define SUNDIALS_STATIC_DEFINE 1", out)
        self.assertIn("#include <sundials/sundials_config.h>", out)
        self.assertIn("SUNDIALS_VERSION_MAJOR != 6 || SUNDIALS_VERSION_MINOR != 1", out)
        self.assertIn("#define STAN_SUNDIALS_FPRINTF(...) ((void)0)", out)
        self.assertIn("#define NO_FPRINTF_OUTPUT 1", out)
        self.assertIn("snprintf(err_type, sizeof(err_type), \"WARNING\");", out)
        self.assertIn("vsnprintf(msg, sizeof(msg), msgfmt, ap);", out)
        self.assertNotIn("vsprintf(", out)
        with self.assertRaises(cran.PackagingError):
            cran.sanitize_arkode_c("arkode.c", "/* missing expected */")
        with self.assertRaises(cran.PackagingError):
            cran.sanitize_arkode_c("arkode_adapt.c", "fprintf(fp, \"x\");")

        # Harmless string literals (including "//" and "printf") must pass.
        ok = 'const char *msg = "printf http://example.org";\n'
        self.assertIn(ok, cran.sanitize_arkode_c("arkode_adapt.c", ok))

        # "//" inside a string literal must not hide forbidden code after it.
        with self.assertRaises(cran.PackagingError):
            cran.sanitize_arkode_c(
                "arkode_adapt.c",
                'const char *u = "http://x"; fprintf(fp, "y");\n')

        # Nested #ifdef inside #ifndef NO_FPRINTF_OUTPUT stays suppressed,
        # while the #else branch IS checked.
        nested_ok = (
            '#ifndef NO_FPRINTF_OUTPUT\n'
            '#ifdef SUNDIALS_DEBUG\n'
            'fprintf(stderr, "dbg");\n'
            '#endif\n'
            'fprintf(stderr, "err");\n'
            '#endif\n'
        )
        self.assertIn("#define NO_FPRINTF_OUTPUT 1",
                      cran.sanitize_arkode_c("arkode_adapt.c", nested_ok))
        else_bad = (
            '#ifndef NO_FPRINTF_OUTPUT\n'
            'fprintf(stderr, "suppressed");\n'
            '#else\n'
            'fprintf(stderr, "exposed");\n'
            '#endif\n'
        )
        with self.assertRaises(cran.PackagingError):
            cran.sanitize_arkode_c("arkode_adapt.c", else_bad)

        # Full forbidden-symbol coverage (including __fprintf_chk/__vfprintf_chk).
        for bad_call in ('puts("x");', 'exit(1);', 'abort();',
                         'int r = rand();', 'srand(1);',
                         '__fprintf_chk(fp, 1, "x");',
                         '__vfprintf_chk(fp, 1, "x", ap);'):
            with self.subTest(bad_call=bad_call):
                with self.assertRaises(cran.PackagingError):
                    cran.sanitize_arkode_c("arkode_adapt.c", bad_call)

        # #else after #elif must still be audited conservatively.
        elif_else_bad = (
            '#ifndef NO_FPRINTF_OUTPUT\n'
            'fprintf(stderr, "suppressed");\n'
            '#elif defined(ALT)\n'
            'int ok = 1;\n'
            '#else\n'
            'fprintf(stderr, "exposed_after_elif");\n'
            '#endif\n'
        )
        with self.assertRaises(cran.PackagingError):
            cran.sanitize_arkode_c("arkode_adapt.c", elif_else_bad)

        # Backslash-newline line continuations must not hide comments or tokens.
        cont_bad = 'fp\\\nrintf(fp, "x");\n'
        with self.assertRaises(cran.PackagingError):
            cran.sanitize_arkode_c("arkode_adapt.c", cont_bad)
        cont_comment_bad = '/\\\n/ comment\nfprintf(fp, "x");\n'
        with self.assertRaises(cran.PackagingError):
            cran.sanitize_arkode_c("arkode_adapt.c", cont_comment_bad)
        cont_guard_bad = '#ifn\\\ndef NO_FPRINTF_OUTPUT\n#else\nfprintf(fp, "x");\n#endif\n'
        with self.assertRaises(cran.PackagingError):
            cran.sanitize_arkode_c("arkode_adapt.c", cont_guard_bad)

        io_src = "ark_mem->errfp                   = stderr;\n" + "".join(
            f'sprintf(name,"ARK_E{i}");\n' for i in range(30))
        io_out = cran.sanitize_arkode_c("arkode_io.c", io_src)
        self.assertIn("ark_mem->errfp                   = NULL;", io_out)
        self.assertNotIn('sprintf(name,', io_out)
        self.assertEqual(io_out.count('snprintf(name, 27, "ARK_E'), 30)

    def test_unstaged_includes_catches_arkode(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp)
            (src / "include/stan").mkdir(parents=True)
            (src / "include/stan/a.hpp").write_text("#include <arkode/arkode.h>\n")
            found = cran.unstaged_includes(src)
        self.assertEqual(sorted(found), ["arkode/arkode.h"])

    def test_trace_fails_on_missing_header_stderr_with_zero_exit(self):
        class FakeToolchain:
            cc = [sys.executable, "-c",
                  "import sys; sys.stderr.write('x.cpp:1:10: fatal error: arkode/arkode.h: No such file or directory\\n')"]
            cxx = cc

            def include_flags(self):
                return []

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(cran.PackagingError):
                cran.trace(["x.cpp"], pathlib.Path(tmp), [], FakeToolchain(), 1)

if __name__ == "__main__":
    unittest.main()
