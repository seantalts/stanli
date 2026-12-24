#!/usr/bin/env python3
"""Unit tests for tools/update_stanc3.py without touching OCaml or deps/."""
from __future__ import annotations

import contextlib
import io
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import update_stanc3 as u  # noqa: E402


PIN_SHA = "a" * 40
PIN_REPO = "https://github.com/example/stanc3.git"


def make_repo(root: pathlib.Path, *, with_build_bins: bool = True) -> u.Config:
    (root / "deps").mkdir(parents=True)
    (root / "deps/pins.env").write_text(
        f"STANC3_SRC_REPO={PIN_REPO}\n"
        f"STANC3_SRC_SHA={PIN_SHA}\n"
        "OPAM_SWITCH=stanc3-test\n"
    )
    stanc3_src = root / "deps/stanc3-src"
    stanc3_src.mkdir(parents=True)
    embed_dir = root / "deps/stanc3/embed/deadbeef01234567"
    embed_dir.mkdir(parents=True)
    (embed_dir / "stanc_embed.o").write_bytes(b"obj")
    (embed_dir / "stanli-compile").write_bytes(b"cli")
    (root / "r/inst/js").mkdir(parents=True)
    build_dir = root / "build-rel"
    build_dir.mkdir(parents=True)
    if with_build_bins:
        (build_dir / "dump_function_specs").write_bytes(b"reg")
        (build_dir / "stanli_check").write_bytes(b"chk")
    return u.Config(
        repo=root,
        stanc3_src=stanc3_src,
        build_dir=build_dir,
        jobs=4,
    )


class UpdateStanc3Test(unittest.TestCase):
    def test_full_write_pipeline_orchestration_delegates_to_build_scripts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            cfg = make_repo(root, with_build_bins=True)
            embed_dir = root / "deps/stanc3/embed/deadbeef01234567"

            calls: list[list[str]] = []

            def fake_run(cmd, *, cwd, env=None, capture=False):
                calls.append(list(cmd))
                if cmd[:3] == ["git", "-C", str(cfg.stanc3_src)] and "rev-parse" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, f"{PIN_SHA}\n", "")
                return subprocess.CompletedProcess(cmd, 0, "", "")

            @contextlib.contextmanager
            def forbid_worktree(repo, src, sha, switch):
                raise AssertionError("write mode should not create a separate worktree")
                yield  # pragma: no cover

            def fake_provenance(repo, expr):
                if expr == "stanc_embed_dir":
                    return str(embed_dir) + "\n"
                raise AssertionError(f"unexpected provenance expr: {expr}")

            with mock.patch.object(u, "_run", side_effect=fake_run), \
                    mock.patch.object(u, "_subst_worktree", side_effect=forbid_worktree), \
                    mock.patch.object(u, "_provenance_output", side_effect=fake_provenance), \
                    mock.patch.object(u, "_is_windows", return_value=False), \
                    contextlib.redirect_stdout(io.StringIO()):
                rc = u.run_pipeline(cfg)

            self.assertEqual(rc, 0)
            joined = [" ".join(c) for c in calls]
            # Step 2: no duplicate dune runtest outside build.sh
            self.assertFalse(any("dune runtest" in s for s in joined), joined)
            # Step 3: tools/stanc_embed/build.sh
            self.assertIn(
                f"bash tools/stanc_embed/build.sh {cfg.stanc3_src} stanc3-test",
                joined)
            # Step 4: gen_stdlib_mir.py (without --check)
            self.assertIn(f"{sys.executable} tools/stdlib_emit/gen_stdlib_mir.py", joined)
            # Step 5: both signature manifest generators + test
            self.assertTrue(any("generate_density_signature_model.py" in s and "--check" not in s
                                for s in joined))
            self.assertTrue(any("generate_builtin_signature_models.py" in s and "--check" not in s
                                for s in joined))
            self.assertIn(f"{sys.executable} tests/test_signature_manifests.py", joined)
            # Step 6: gen_stanc3_good_data.py --check
            self.assertIn(f"{sys.executable} tools/gen_stanc3_good_data.py --check", joined)
            # Step 7: build_js.sh + check + parity
            bundle = root / "r/inst/js/stanc.js"
            record = root / "r/inst/js/stanc.js.src"
            self.assertIn(
                f"bash tools/stanc_embed/build_js.sh --out {bundle} "
                f"--stamp {record} --src {cfg.stanc3_src} "
                "--switch stanc3-test --jobs 4",
                joined)
            self.assertIn("bash tools/check_bundled_stanc_js.sh", joined)
            self.assertTrue(any("tests/test_portable_stancjs.cjs" in s for s in joined))
            # Step 8: check_stanc3_bad.py
            self.assertTrue(any("tools/check_stanc3_bad.py" in s for s in joined))

    def test_windows_write_mode_runs_bad_model_tests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            cfg = make_repo(root, with_build_bins=False)
            cfg.skip_js = True
            embed_dir = root / "deps/stanc3/embed/deadbeef01234567"
            worktree = root / "wt/source"
            calls: list[list[str]] = []

            def fake_run(cmd, *, cwd, env=None, capture=False):
                calls.append(list(cmd))
                if cmd[:3] == ["git", "-C", str(cfg.stanc3_src)] and "rev-parse" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, f"{PIN_SHA}\n", "")
                return subprocess.CompletedProcess(cmd, 0, "", "")

            @contextlib.contextmanager
            def fake_worktree(repo, src, sha, switch):
                yield worktree

            with mock.patch.object(u, "_run", side_effect=fake_run), \
                    mock.patch.object(u, "_subst_worktree", side_effect=fake_worktree), \
                    mock.patch.object(u, "_provenance_output",
                                      lambda repo, expr: str(embed_dir) + "\n"), \
                    mock.patch.object(u, "_is_windows", return_value=True), \
                    contextlib.redirect_stdout(io.StringIO()):
                rc = u.run_pipeline(cfg)

            self.assertEqual(rc, 0)
            joined = [" ".join(c) for c in calls]
            self.assertIn(
                f"bash tools/stanc_embed/install_overlay.sh native {worktree}",
                joined)
            self.assertTrue(any(
                "dune runtest -j 4 --profile release test/integration/bad" in s
                for s in joined), joined)
            self.assertIn(
                f"bash tools/stanc_embed/build.sh {cfg.stanc3_src} stanc3-test",
                joined)

    def test_check_mode_skips_rebuilds_and_passes_check_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            cfg = make_repo(root, with_build_bins=False)
            cfg.check = True
            cfg.skip_js = True
            embed_dir = root / "deps/stanc3/embed/deadbeef01234567"
            worktree = root / "wt/source"
            calls: list[list[str]] = []

            def fake_run(cmd, *, cwd, env=None, capture=False):
                calls.append(list(cmd))
                if cmd[:3] == ["git", "-C", str(cfg.stanc3_src)] and "rev-parse" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, f"{PIN_SHA}\n", "")
                return subprocess.CompletedProcess(cmd, 0, "", "")

            @contextlib.contextmanager
            def fake_worktree(repo, src, sha, switch):
                yield worktree

            out = io.StringIO()
            with mock.patch.object(u, "_run", side_effect=fake_run), \
                    mock.patch.object(u, "_subst_worktree", side_effect=fake_worktree), \
                    mock.patch.object(u, "_provenance_output",
                                      lambda repo, expr: str(embed_dir) + "\n"), \
                    contextlib.redirect_stdout(out):
                rc = u.run_pipeline(cfg)

            self.assertEqual(rc, 0)
            joined = [" ".join(c) for c in calls]
            self.assertFalse(any("tools/stanc_embed/build.sh" in s for s in joined))
            self.assertIn(f"{sys.executable} tools/stdlib_emit/gen_stdlib_mir.py --check", joined)
            self.assertFalse(any("check_bundled_stanc_js.sh" in s for s in joined))
            self.assertFalse(any("check_stanc3_bad.py" in s for s in joined))
            self.assertIn("dump_function_specs not found", out.getvalue())
            self.assertIn("stanli_check not found", out.getvalue())

    def test_mismatched_stanc3_head_fails_fast(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            cfg = make_repo(root)
            bad_sha = "b" * 40

            def fake_run(cmd, *, cwd, env=None, capture=False):
                return subprocess.CompletedProcess(cmd, 0, f"{bad_sha}\n", "")

            with mock.patch.object(u, "_run", side_effect=fake_run), \
                    contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(u.PipelineError) as ctx:
                    u.run_pipeline(cfg)
            self.assertIn(bad_sha, str(ctx.exception))
            self.assertIn(PIN_SHA, str(ctx.exception))

    def test_good_data_failure_gives_actionable_guidance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            cfg = make_repo(root, with_build_bins=False)
            cfg.check = True
            cfg.skip_js = True
            embed_dir = root / "deps/stanc3/embed/deadbeef01234567"

            def fake_run(cmd, *, cwd, env=None, capture=False):
                if "gen_stanc3_good_data.py" in " ".join(cmd):
                    return subprocess.CompletedProcess(cmd, 1, "", "missing: x.stan\n")
                if cmd[:3] == ["git", "-C", str(cfg.stanc3_src)] and "rev-parse" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, f"{PIN_SHA}\n", "")
                return subprocess.CompletedProcess(cmd, 0, "", "")

            @contextlib.contextmanager
            def fake_worktree(repo, src, sha, switch):
                yield root / "wt/source"

            with mock.patch.object(u, "_run", side_effect=fake_run), \
                    mock.patch.object(u, "_subst_worktree", side_effect=fake_worktree), \
                    mock.patch.object(u, "_provenance_output",
                                      lambda repo, expr: str(embed_dir) + "\n"), \
                    contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(u.PipelineError) as ctx:
                    u.run_pipeline(cfg)
            self.assertIn("gen_stanc3_good_data.py", str(ctx.exception))
            self.assertIn("check_stanc3_good.py --record", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
