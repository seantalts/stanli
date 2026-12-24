#!/usr/bin/env python3
"""Orchestrate a stanc3 pin update or verify all derived artifacts.

Runs the full stanc3 update pipeline from a pinned deps/stanc3-src checkout:
  1. Verifies deps/stanc3-src HEAD matches STANC3_SRC_SHA in deps/pins.env.
  2. Runs `dune runtest src/stanc_embed test/integration/bad` in a clean
     temporary `dune subst` worktree (never mutating deps/stanc3-src).
  3. Builds (or checks) the embedded compiler via tools/stanc_embed/build.sh.
  4. Regenerates (or checks) runtime/stdlib/gen/stdlib_mir.inc.
  5. Regenerates (or checks) both signature manifests when dump_function_specs
     is present in --build-dir, and runs tests/test_signature_manifests.py.
  6. Checks tests/stanc3_good/data.json.gz against test/integration/good.
  7. Rebuilds (or checks) r/inst/js/stanc.js and r/inst/js/stanc.js.src from
     the same `dune subst` worktree, runs fix_static_newline.sh,
     check_bundled_stanc_js.sh, and tests/test_portable_stancjs.cjs.
  8. Runs tools/check_stanc3_bad.py when stanli_check is present in --build-dir.

Usage:
  python3 tools/update_stanc3.py [--check] [--skip-js] [--build-dir DIR]
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import os
import pathlib
import shlex
import shutil
import subprocess
import sys
import tempfile

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import toolchain  # noqa: E402


class PipelineError(RuntimeError):
    """Raised when a pipeline step fails with a user-facing diagnostic."""


@dataclasses.dataclass
class Config:
    repo: pathlib.Path = REPO
    stanc3_src: pathlib.Path = REPO / "deps" / "stanc3-src"
    build_dir: pathlib.Path = REPO / "build-rel"
    opam_switch: str | None = None
    jobs: int | None = None
    check: bool = False
    skip_js: bool = False


def _step(number: int, title: str) -> None:
    print(f"\n==> [{number}/8] {title}", flush=True)


def _find_exe(directory: pathlib.Path, name: str) -> pathlib.Path | None:
    for candidate in (directory / name, directory / f"{name}.exe"):
        if candidate.is_file():
            return candidate
    return None


def _run(cmd: list[str], *, cwd: pathlib.Path,
         env: dict[str, str] | None = None,
         capture: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd, cwd=cwd, env=env, text=True,
        capture_output=capture, check=False)


def _must(cmd: list[str], *, cwd: pathlib.Path,
          env: dict[str, str] | None = None,
          label: str = "") -> None:
    proc = _run(cmd, cwd=cwd, env=env, capture=False)
    if proc.returncode != 0:
        what = label or " ".join(cmd)
        raise PipelineError(f"{what} failed with exit code {proc.returncode}")


def _bash_script(repo: pathlib.Path, script: str, *,
                 capture: bool = True) -> subprocess.CompletedProcess[str]:
    return _run(["bash", "-euo", "pipefail", "-c", script],
                cwd=repo, capture=capture)


def _detect_jobs(repo: pathlib.Path, explicit: int | None) -> int:
    if explicit is not None:
        return max(1, explicit)
    proc = _bash_script(
        repo, "source tools/build_jobs.sh && stanli_detect_build_jobs")
    if proc.returncode == 0 and proc.stdout.strip().isdigit():
        return max(1, int(proc.stdout.strip()))
    return max(1, os.cpu_count() or 4)


def _provenance_output(repo: pathlib.Path, expr: str) -> str:
    proc = _bash_script(
        repo, f"source tools/stanc_embed/provenance.sh && {expr}")
    if proc.returncode != 0:
        raise PipelineError(
            f"provenance helper `{expr}` failed:\n{proc.stderr.strip()}")
    return proc.stdout


def _opam_shell(switch: str, worktree: pathlib.Path, command: str) -> str:
    return (
        f"eval \"$(opam env --switch={shlex.quote(switch)})\" && "
        f"cd {shlex.quote(str(worktree))} && {command}"
    )


def _verify_stanc3_head(stanc3_src: pathlib.Path, expected_sha: str) -> None:
    if not stanc3_src.is_dir():
        raise PipelineError(
            f"{stanc3_src} is missing; clone or fetch stanc3 at {expected_sha}")
    proc = _run(["git", "-C", str(stanc3_src), "rev-parse", "HEAD"],
                cwd=stanc3_src, capture=True)
    actual = proc.stdout.strip() if proc.returncode == 0 else "unknown"
    if actual != expected_sha:
        raise PipelineError(
            f"{stanc3_src} is at {actual}; deps/pins.env pins "
            f"STANC3_SRC_SHA={expected_sha}\n"
            f"  fix: git -C {stanc3_src} fetch origin {expected_sha} && "
            f"git -C {stanc3_src} checkout --detach {expected_sha}")


@contextlib.contextmanager
def _subst_worktree(repo: pathlib.Path, stanc3_src: pathlib.Path,
                    stanc3_sha: str, opam_switch: str):
    """Detached git worktree of stanc3_src with `dune subst` applied."""
    tmp_root = pathlib.Path(
        tempfile.mkdtemp(prefix="stanli-update-stanc3-"))
    worktree = tmp_root / "source"
    try:
        _must(["git", "-C", str(stanc3_src), "worktree", "add", "-q",
               "--detach", str(worktree), stanc3_sha],
              cwd=repo, label="git worktree add")
        _must(["bash", "-euo", "pipefail", "-c",
               _opam_shell(opam_switch, worktree, "dune subst")],
              cwd=repo, label="dune subst")
        yield worktree
    finally:
        _run(["git", "-C", str(stanc3_src), "worktree", "remove", "--force",
              str(worktree)], cwd=repo, capture=True)
        shutil.rmtree(tmp_root, ignore_errors=True)
        _run(["git", "-C", str(stanc3_src), "worktree", "prune"],
             cwd=repo, capture=True)


def run_pipeline(cfg: Config) -> int:
    pins = toolchain.parse_pins((cfg.repo / "deps" / "pins.env").read_text())
    stanc3_repo = pins["STANC3_SRC_REPO"]
    stanc3_sha = pins["STANC3_SRC_SHA"]
    opam_switch = cfg.opam_switch or pins["OPAM_SWITCH"]
    jobs = _detect_jobs(cfg.repo, cfg.jobs)

    # 1. Verify deps/stanc3-src HEAD matches STANC3_SRC_SHA.
    _step(1, f"Verify {cfg.stanc3_src} matches STANC3_SRC_SHA={stanc3_sha[:12]}")
    _verify_stanc3_head(cfg.stanc3_src, stanc3_sha)
    print(f"ok: {cfg.stanc3_src} is at {stanc3_sha}")

    with _subst_worktree(cfg.repo, cfg.stanc3_src, stanc3_sha,
                         opam_switch) as worktree:
        # 2. Run dune runtest src/stanc_embed test/integration/bad.
        _step(2, "Run dune runtest src/stanc_embed test/integration/bad")
        _must(["bash", "tools/stanc_embed/install_overlay.sh", "native",
               str(worktree)],
              cwd=cfg.repo, label="install native overlay")
        _must(["bash", "-euo", "pipefail", "-c",
               _opam_shell(
                   opam_switch, worktree,
                   f"dune runtest -j {jobs} --profile release "
                   "src/stanc_embed test/integration/bad")],
              cwd=cfg.repo,
              label="dune runtest src/stanc_embed test/integration/bad")

        # 3. Build or check embedded compiler via tools/stanc_embed/build.sh.
        if cfg.check:
            _step(3, "Check embedded stanc3 artifacts")
            embed_dir = pathlib.Path(
                _provenance_output(cfg.repo, "stanc_embed_dir").strip())
            for artifact in ("stanc_embed.o", "stanli-compile"):
                path = embed_dir / artifact
                proc = _bash_script(
                    cfg.repo,
                    "source tools/stanc_embed/provenance.sh && "
                    f"stanc_embed_artifact_matches {shlex.quote(str(path))} "
                    f"{shlex.quote(stanc3_sha)} {shlex.quote(opam_switch)}",
                    capture=True)
                if proc.returncode != 0:
                    raise PipelineError(
                        f"{path} is missing or stale; run "
                        f"tools/stanc_embed/build.sh {cfg.stanc3_src} "
                        f"{opam_switch}")
            print(f"ok: embedded compiler matches in {embed_dir}")
        else:
            _step(3, f"Build embedded compiler ({opam_switch})")
            _must(["bash", "tools/stanc_embed/build.sh",
                   str(cfg.stanc3_src), opam_switch],
                  cwd=cfg.repo, label="tools/stanc_embed/build.sh")
            embed_dir = pathlib.Path(
                _provenance_output(cfg.repo, "stanc_embed_dir").strip())

        stanli_compile = _find_exe(embed_dir, "stanli-compile")
        if stanli_compile is None:
            raise PipelineError(f"stanli-compile not found in {embed_dir}")

        # 4. Regenerate or check runtime/stdlib/gen/stdlib_mir.inc.
        _step(4, "Check stdlib MIR" if cfg.check else "Regenerate stdlib MIR")
        stdlib_env = dict(os.environ, STANLI_COMPILE=str(stanli_compile))
        stdlib_cmd = [sys.executable, "tools/stdlib_emit/gen_stdlib_mir.py"]
        if cfg.check:
            stdlib_cmd.append("--check")
        _must(stdlib_cmd, cwd=cfg.repo, env=stdlib_env,
              label="gen_stdlib_mir.py")

        # 5. Regenerate or check both signature manifests.
        _step(5, "Check signature manifests" if cfg.check
              else "Regenerate signature manifests")
        registry = _find_exe(cfg.build_dir, "dump_function_specs")
        if registry is not None:
            flag = ["--check"] if cfg.check else []
            for script in ("tools/generate_density_signature_model.py",
                           "tools/generate_builtin_signature_models.py"):
                _must([sys.executable, script,
                       "--stanc", str(stanli_compile),
                       "--registry", str(registry), *flag],
                      cwd=cfg.repo, label=script)
        else:
            print(f"[skip] dump_function_specs not found in {cfg.build_dir}; "
                  "pass --build-dir to regenerate/check signature fixtures")
        _must([sys.executable, "tests/test_signature_manifests.py"],
              cwd=cfg.repo, label="tests/test_signature_manifests.py")

        # 6. Check tests/stanc3_good/data.json.gz.
        _step(6, "Check tests/stanc3_good/data.json.gz")
        good_proc = _run(
            [sys.executable, "tools/gen_stanc3_good_data.py", "--check"],
            cwd=cfg.repo, capture=False)
        if good_proc.returncode != 0:
            raise PipelineError(
                "tests/stanc3_good/data.json.gz is out of date with "
                "test/integration/good/. New or changed .stan files require "
                "running `python3 tools/gen_stanc3_good_data.py` (and "
                "`python3 tools/check_stanc3_good.py --record` for new or "
                "changed CmdStan references).")

        # 7. Rebuild or check r/inst/js/stanc.js and r/inst/js/stanc.js.src.
        if cfg.skip_js:
            _step(7, "Skip bundled JavaScript compiler (--skip-js)")
        elif cfg.check:
            _step(7, "Check bundled r/inst/js/stanc.js and parity")
            _must(["bash", "tools/check_bundled_stanc_js.sh"],
                  cwd=cfg.repo, label="tools/check_bundled_stanc_js.sh")
            _must(["node", "tests/test_portable_stancjs.cjs",
                   "r/inst/js/stanc.js", str(stanli_compile)],
                  cwd=cfg.repo, label="tests/test_portable_stancjs.cjs")
        else:
            _step(7, "Rebuild r/inst/js/stanc.js and provenance from worktree")
            _must(["bash", "tools/stanc_embed/install_overlay.sh", "js",
                   str(worktree)],
                  cwd=cfg.repo, label="install js overlay")
            _must(["bash", "-euo", "pipefail", "-c",
                   _opam_shell(
                       opam_switch, worktree,
                       f"dune build -j {jobs} --profile release "
                       "src/stanli_stancjs/stanli_stancjs.bc.js")],
                  cwd=cfg.repo, label="dune build stanli_stancjs.bc.js")
            built_js = (worktree / "_build/default/src/stanli_stancjs/"
                        "stanli_stancjs.bc.js")
            if not built_js.is_file():
                raise PipelineError(f"dune did not produce {built_js}")
            bundle = cfg.repo / "r" / "inst" / "js" / "stanc.js"
            bundle.parent.mkdir(parents=True, exist_ok=True)
            tmp_bundle = bundle.with_name(f"stanc.js.tmp.{os.getpid()}")
            try:
                shutil.copyfile(built_js, tmp_bundle)
                os.chmod(tmp_bundle, 0o644)
                os.replace(tmp_bundle, bundle)
            finally:
                tmp_bundle.unlink(missing_ok=True)
            _must(["bash", "tools/stanc_embed/fix_static_newline.sh",
                   str(bundle)],
                  cwd=cfg.repo, label="fix_static_newline.sh")
            stamp_body = _provenance_output(
                cfg.repo,
                f"stanli_stancjs_expected_stamp "
                f"{shlex.quote(stanc3_repo)} {shlex.quote(stanc3_sha)} "
                f"{shlex.quote(opam_switch)}")
            artifact_sha = toolchain.sha256_file(bundle)
            record = cfg.repo / "r" / "inst" / "js" / "stanc.js.src"
            record.write_text(
                stamp_body.rstrip("\n") + f"\nartifact_sha256={artifact_sha}\n")
            _must(["bash", "tools/check_bundled_stanc_js.sh"],
                  cwd=cfg.repo, label="tools/check_bundled_stanc_js.sh")
            _must(["node", "tests/test_portable_stancjs.cjs",
                   str(bundle), str(stanli_compile)],
                  cwd=cfg.repo, label="tests/test_portable_stancjs.cjs")

    # 8. Run test_stanc3_bad if stanli_check exists in --build-dir.
    _step(8, "Run test_stanc3_bad")
    stanli_check = _find_exe(cfg.build_dir, "stanli_check")
    if stanli_check is not None:
        _must([sys.executable, "tools/check_stanc3_bad.py",
               "--build", str(cfg.build_dir),
               "--stanc3-src", str(cfg.stanc3_src)],
              cwd=cfg.repo, label="tools/check_stanc3_bad.py")
    else:
        print(f"[skip] stanli_check not found in {cfg.build_dir}; "
              "pass --build-dir to run test_stanc3_bad")

    print("\nupdate_stanc3: all steps completed successfully.")
    return 0


def parse_args(argv: list[str] | None = None) -> Config:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true",
                    help="verify artifacts without rebuilding or modifying "
                         "tracked files")
    ap.add_argument("--skip-js", action="store_true",
                    help="skip rebuilding/checking r/inst/js/stanc.js")
    ap.add_argument("--build-dir", type=pathlib.Path, default=REPO / "build-rel",
                    help="CMake build directory for dump_function_specs and "
                         "stanli_check (default: build-rel)")
    ap.add_argument("--stanc3-src", type=pathlib.Path,
                    default=REPO / "deps" / "stanc3-src",
                    help="stanc3 source checkout (default: deps/stanc3-src)")
    ap.add_argument("--opam-switch", default=None,
                    help="opam switch override (default: OPAM_SWITCH in "
                         "deps/pins.env)")
    ap.add_argument("--jobs", type=int, default=None,
                    help="parallel jobs for dune")
    args = ap.parse_args(argv)
    return Config(
        repo=REPO,
        stanc3_src=args.stanc3_src,
        build_dir=args.build_dir,
        opam_switch=args.opam_switch,
        jobs=args.jobs,
        check=args.check,
        skip_js=args.skip_js,
    )


def main(argv: list[str] | None = None) -> int:
    try:
        return run_pipeline(parse_args(argv))
    except PipelineError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
