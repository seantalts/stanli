#!/usr/bin/env python3
"""Every local checkout and compiler record agrees with deps/pins.env.

LocalDepsTests checks this checkout: each pinned repository under deps/ that
is present, deps/stanc3/stanc.src and stanc-pinned.src, and the stamps in the
embedded-compiler directory that this tree uses. An absent checkout passes,
because CI jobs fetch only what they need; a present one must be at its pin.
The other classes build drifted copies in temporary directories and check
that the checker names the artifact, both SHAs and the fix.

Usage: test_deps_pins.py [unittest arguments]. CTest sets
STANLI_EMBED_DIR to the directory of the embedded object the build links,
when it links one.
"""

import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))

import toolchain  # noqa: E402

A = "a" * 40
B = "b" * 40


def git(path, *args):
    return subprocess.run(
        ["git", "-C", str(path), "-c", "user.name=t", "-c", "user.email=t@example.com",
         "-c", "init.defaultBranch=main", *args],
        check=True, capture_output=True, text=True).stdout.strip()


def commit_repo(path):
    path.mkdir(parents=True, exist_ok=True)
    git(path, "init", "-q")
    # Distinct content: two repositories committed in the same second with
    # the same tree would otherwise share a SHA.
    (path / "f").write_text(f"{path}\n")
    git(path, "add", "-A")
    git(path, "commit", "-q", "-m", "x")
    return git(path, "rev-parse", "HEAD")


def local_embed_dir():
    configured = os.environ.get("STANLI_EMBED_DIR")
    if configured:
        return pathlib.Path(configured)
    # Without CMake's answer, ask the same provenance script CMake uses. The
    # bash on a Windows PATH may be WSL's, which cannot read Windows paths.
    if sys.platform == "win32":
        return None
    return toolchain.active_embed_dir()


class LocalDepsTests(unittest.TestCase):
    def test_present_checkouts_and_records_match_the_pins(self):
        embed = local_embed_dir()
        problems = toolchain.check_deps(embed_dir=embed)
        self.assertEqual(problems, [], "\n" + toolchain.format_problems(problems))


class CoverageTests(unittest.TestCase):
    def test_every_sha_pin_has_a_checkout_to_check(self):
        shas = {key for key in toolchain.pins() if key.endswith("_SHA")}
        checked = {key for _, key, _ in toolchain.CHECKOUTS}
        checked |= {key for _, _, key, _ in toolchain.COMPILER_RECORDS}
        self.assertEqual(shas - checked, set())
        self.assertLessEqual(checked, shas)

    def test_every_checkout_named_by_fetch_scripts_is_checked(self):
        paths = {path for path, _, _ in toolchain.CHECKOUTS}
        for name in ("deps/math", "deps/stan", "deps/fmt", "deps/cmdstan",
                     "deps/posteriordb", "deps/stanc3-src",
                     "deps/stanc3-upstream-src", "deps/bridgestan"):
            self.assertIn(name, paths)


class CheckoutTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = pathlib.Path(self.temp.name).resolve()
        self.head = commit_repo(self.root / "deps" / "math")
        self.pin = {key: A for _, key, _ in toolchain.CHECKOUTS}
        self.pin.update({key: A for _, _, key, _ in toolchain.COMPILER_RECORDS})
        self.pin["MATH_SHA"] = self.head
        self.pin["OCAML_VERSION"] = "5.5.2"

    def check(self, **kwargs):
        return toolchain.check_deps(self.root, self.pin, **kwargs)

    def test_a_checkout_at_its_pin_and_absent_checkouts_pass(self):
        self.assertEqual(self.check(), [])

    def test_a_drifted_checkout_names_both_shas_and_the_fix(self):
        git(self.root / "deps" / "math", "commit", "-q", "--allow-empty", "-m", "y")
        moved = git(self.root / "deps" / "math", "rev-parse", "HEAD")
        problems = self.check()
        self.assertEqual([(p["name"], p["key"], p["expected"], p["found"])
                          for p in problems],
                         [("deps/math", "MATH_SHA", self.head, moved)])
        message = toolchain.format_problems(problems)
        for text in ("deps/math", self.head, moved,
                     f"git -C deps/math checkout --detach {self.head}",
                     "./deps/fetch.sh"):
            self.assertIn(text, message)

    def test_uncommitted_edits_do_not_count_as_drift(self):
        (self.root / "deps" / "math" / "f").write_text("patched\n")
        self.assertEqual(self.check(), [])

    def test_a_plain_directory_inside_another_checkout_is_not_its_parents_head(self):
        # git searches upward: deps/stan inside a repository at the root
        # would otherwise report the root's HEAD.
        self.pin["STAN_SHA"] = commit_repo(self.root)
        (self.root / "deps" / "stan").mkdir()
        problems = self.check()
        self.assertEqual([p["name"] for p in problems], ["deps/stan"])
        self.assertIn("not a git checkout", problems[0]["found"])

    def test_a_plain_directory_is_reported(self):
        (self.root / "deps" / "fmt").mkdir()
        problems = self.check()
        self.assertEqual([p["name"] for p in problems], ["deps/fmt"])
        self.assertIn("not a git checkout", problems[0]["found"])

    def test_a_file_where_a_checkout_belongs_is_reported(self):
        (self.root / "deps" / "fmt").write_text("")
        self.assertEqual([p["found"] for p in self.check()],
                         ["present but not a directory"])

    @unittest.skipIf(sys.platform == "win32", "symlinks need privileges on Windows")
    def test_a_dangling_symlink_is_reported(self):
        (self.root / "deps" / "stan").symlink_to(self.root / "missing")
        self.assertEqual([p["name"] for p in self.check()], ["deps/stan"])

    @unittest.skipIf(sys.platform == "win32", "symlinks need privileges on Windows")
    def test_a_symlinked_checkout_is_checked_where_it_points(self):
        # Worktrees link deps/ entries to the main checkout's.
        elsewhere = self.root / "elsewhere"
        stan = commit_repo(elsewhere)
        (self.root / "deps" / "stan").symlink_to(elsewhere)
        self.pin["STAN_SHA"] = stan
        self.assertEqual(self.check(), [])
        self.pin["STAN_SHA"] = B
        self.assertEqual([p["found"] for p in self.check()], [stan])

    def test_cmdstan_submodules_are_checked(self):
        cmdstan = self.root / "deps" / "cmdstan"
        self.pin["CMDSTAN_SHA"] = commit_repo(cmdstan)
        commit_repo(cmdstan / "stan" / "lib" / "stan_math")
        self.pin["STAN_SHA"] = commit_repo(cmdstan / "stan")
        problems = self.check()
        self.assertEqual([p["name"] for p in problems],
                         ["deps/cmdstan/stan/lib/stan_math"])


class CompilerRecordTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = pathlib.Path(self.temp.name).resolve()
        self.stanc3 = self.root / "deps" / "stanc3"
        self.stanc3.mkdir(parents=True)
        self.pin = {"STANC3_SRC_SHA": A, "STANC3_UPSTREAM_SHA": B,
                    "OCAML_VERSION": "5.5.2"}
        self.pin.update({key: A for _, key, _ in toolchain.CHECKOUTS
                         if key not in self.pin})

    def check(self, **kwargs):
        return toolchain.check_deps(self.root, self.pin, **kwargs)

    def test_matching_records_pass(self):
        (self.stanc3 / "stanc").write_bytes(b"x")
        (self.stanc3 / "stanc.src").write_text(A + "\n")
        (self.stanc3 / "stanc-pinned").write_bytes(b"x")
        (self.stanc3 / "stanc-pinned.src").write_text(B + "\n")
        self.assertEqual(self.check(), [])

    def test_a_drifted_stanc_src_names_both_shas_and_the_fix(self):
        (self.stanc3 / "stanc").write_bytes(b"x")
        (self.stanc3 / "stanc.src").write_text(B + "\n")
        problems = self.check()
        self.assertEqual([(p["name"], p["expected"], p["found"]) for p in problems],
                         [("deps/stanc3/stanc.src", A, B)])
        self.assertIn("tools/dev_setup.sh --no-build",
                      toolchain.format_problems(problems))

    def test_a_drifted_stanc_pinned_src_is_reported(self):
        (self.stanc3 / "stanc-pinned.src").write_text(A + "\n")
        self.assertEqual([(p["name"], p["key"]) for p in self.check()],
                         [("deps/stanc3/stanc-pinned.src", "STANC3_UPSTREAM_SHA")])

    def test_a_stanc_without_a_record_is_reported(self):
        (self.stanc3 / "stanc.exe").write_bytes(b"x")
        problems = self.check()
        self.assertEqual([p["name"] for p in problems], ["deps/stanc3/stanc.src"])
        self.assertIn("has no", problems[0]["found"])

    def embed(self, key, sha, artifact="stanc_embed.o", stamp=True):
        directory = self.stanc3 / "embed" / key
        directory.mkdir(parents=True, exist_ok=True)
        (directory / artifact).write_bytes(b"o")
        if stamp:
            (directory / (artifact + ".stamp")).write_text(
                "format=stanli-stanc-embed-v3\n"
                f"stanc3_src_sha={sha}\n"
                "ocaml_version=5.5.2\n")
        return directory

    def test_the_active_embed_stamp_must_name_the_pin(self):
        active = self.embed("0" * 16, A)
        self.assertEqual(self.check(embed_dir=active), [])
        active = self.embed("1" * 16, B, artifact="stanli-compile")
        problems = self.check(embed_dir=active)
        self.assertEqual(
            [(p["name"], p["expected"], p["found"]) for p in problems],
            [(f"deps/stanc3/embed/{'1' * 16}/stanli-compile.stamp", A, B)])
        self.assertIn("tools/dev_setup.sh --embed", toolchain.format_problems(problems))

    def test_other_embed_keys_are_caches_and_are_not_checked(self):
        self.embed("1" * 16, B)
        active = self.embed("0" * 16, A)
        self.assertEqual(self.check(embed_dir=active), [])

    def test_an_embed_object_without_a_stamp_is_reported(self):
        active = self.embed("0" * 16, A, stamp=False)
        self.assertIn("no provenance stamp", self.check(embed_dir=active)[0]["found"])

    def test_an_embed_built_with_another_ocaml_is_reported(self):
        active = self.embed("0" * 16, A)
        self.pin["OCAML_VERSION"] = "5.5.3"
        self.assertEqual([p["key"] for p in self.check(embed_dir=active)],
                         ["OCAML_VERSION"])


class CommandLineTests(unittest.TestCase):
    def test_check_deps_fails_with_the_report(self):
        problem = dict(name="deps/fmt", key="FMT_SHA", expected=A, found=B,
                       fix="./deps/fetch.sh")
        with mock.patch.object(toolchain, "check_deps", lambda embed_dir: [problem]), \
                mock.patch("sys.stderr") as err:
            self.assertEqual(toolchain.main(["toolchain.py", "check-deps", "/x"]), 1)
        written = "".join(call.args[0] for call in err.write.call_args_list)
        for text in ("deps/fmt", A, B, "./deps/fetch.sh"):
            self.assertIn(text, written)

    def test_a_failure_to_find_the_embed_directory_is_an_error(self):
        with mock.patch.object(toolchain.stanc_provenance, "stanc_embed_dir",
                               side_effect=OSError("missing setup.env")):
            with self.assertRaises(OSError):
                toolchain.active_embed_dir()
        with mock.patch.object(toolchain.stanc_provenance, "stanc_embed_dir",
                               side_effect=OSError("missing setup.env")):
            self.assertEqual(
                toolchain.embed_dir().parts[-2:], ("embed", "unavailable")
            )


if __name__ == "__main__":
    if not shutil.which("git"):
        sys.exit("test_deps_pins.py needs git")
    unittest.main()
