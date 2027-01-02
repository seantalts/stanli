#!/usr/bin/env python3
"""Canonical Python provenance and build helpers for stanli's stanc3 artifacts.

Computes the exact same content-addressed keys, producer input hashes, and
artifact provenance stamps as ``tools/stanc_embed/provenance.sh`` without
spawning bash, and provides shared detached-worktree / overlay helpers for
Python orchestrators such as ``tools/update_stanc3.py``.

CLI usage:
  python3 tools/stanc_provenance.py key|dir|native-inputs|js-inputs
  python3 tools/stanc_provenance.py check-embed OBJECT [SRC_SHA] [OPAM_SWITCH]
  python3 tools/stanc_provenance.py check-js ARTIFACT SRC_REPO SRC_SHA OPAM_SWITCH
"""
from __future__ import annotations

import contextlib
import hashlib
import pathlib
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from typing import Iterator

REPO = pathlib.Path(__file__).resolve().parent.parent

EMBED_STAMP_FORMAT = "stanli-stanc-embed-v3"
STANCJS_STAMP_FORMAT = "stanli-portable-stancjs-v4"
_STANCJS_FIXED_SCRIPTS = (
    "tools/stanc_embed/build_js.sh",
    "tools/stanc_embed/fix_static_newline.sh",
    "tools/stanc_embed/install_overlay.sh",
    "tools/stanc_embed/provenance.sh",
)
_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")


def read_pins(root: pathlib.Path = REPO) -> dict[str, str]:
    """Parse ``deps/pins.env`` into a ``{KEY: value}`` dictionary."""
    pins: dict[str, str] = {}
    pins_path = pathlib.Path(root) / "deps" / "pins.env"
    for number, line in enumerate(pins_path.read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key, sep, value = stripped.partition("=")
        if not sep or not key.isidentifier():
            raise ValueError(f"pins file line {number} is not KEY=value: {stripped!r}")
        pins[key] = value
    return pins


def read_setup(key: str, root: pathlib.Path = REPO) -> str:
    """Return the first whitespace-delimited token for ``key`` in ``deps/pins.env``."""
    pins_path = pathlib.Path(root) / "deps" / "pins.env"
    prefix = f"{key}="
    for line in pins_path.read_text(encoding="utf-8").splitlines():
        if line.startswith(prefix):
            return line[len(prefix):].split(" ", 1)[0]
    return ""


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with pathlib.Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_stamp(path: pathlib.Path) -> dict[str, str]:
    fields: dict[str, str] = {}
    for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep:
            fields[key] = value
    return fields


def _shallow_files(root: pathlib.Path, *rel_dirs: str) -> list[str]:
    rels: list[str] = []
    for rel_dir in rel_dirs:
        base = root / rel_dir
        if not base.is_dir():
            raise FileNotFoundError(f"missing provenance input directory: {base}")
        for entry in base.iterdir():
            if entry.is_file():
                rels.append(f"{rel_dir}/{entry.name}")
    return rels


def _hash_input_list(root: pathlib.Path, rel_paths: list[str]) -> str:
    h = hashlib.sha256()
    for rel in rel_paths:
        digest = sha256_file(root / rel)
        h.update(f"{rel}\n{digest}\n".encode("utf-8"))
    return h.hexdigest()


def native_input_paths(root: pathlib.Path = REPO) -> list[str]:
    """Sorted relative paths contributing to the native embedded compiler hash."""
    root = pathlib.Path(root)
    paths = _shallow_files(root, "compiler/native", "compiler/ocaml", "tools/stanc_embed")
    return sorted(paths)


def stanc_embed_inputs_sha256(root: pathlib.Path = REPO) -> str:
    root = pathlib.Path(root)
    return _hash_input_list(root, native_input_paths(root))


def stanc_embed_key(root: pathlib.Path = REPO) -> str:
    """16-hex content key naming ``deps/stanc3/embed/<key>``."""
    root = pathlib.Path(root)
    payload = (
        f"stanc3_src_sha={read_setup('STANC3_SRC_SHA', root)}\n"
        f"producer_inputs_sha256={stanc_embed_inputs_sha256(root)}\n"
        f"ocaml_version={read_setup('OCAML_VERSION', root)}\n"
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def stanc_embed_dir(root: pathlib.Path = REPO) -> pathlib.Path:
    root = pathlib.Path(root)
    return root / "deps" / "stanc3" / "embed" / stanc_embed_key(root)


def stancjs_input_paths(root: pathlib.Path = REPO) -> list[str]:
    """Sorted relative paths contributing to the portable JS compiler hash."""
    root = pathlib.Path(root)
    paths = _shallow_files(root, "compiler/js", "compiler/ocaml")
    paths.extend(_STANCJS_FIXED_SCRIPTS)
    return sorted(paths)


def stancjs_inputs_sha256(root: pathlib.Path = REPO) -> str:
    root = pathlib.Path(root)
    return _hash_input_list(root, stancjs_input_paths(root))


def _run_text(cmd: list[str], *, cwd: pathlib.Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, check=False)


def opam_switch_exists(opam_switch: str) -> bool:
    if not shutil.which("opam"):
        return False
    proc = _run_text(["opam", "switch", "list", "--color=never", "--short"])
    if proc.returncode != 0:
        return False
    switches = {line.rstrip("\r") for line in proc.stdout.splitlines()}
    return opam_switch in switches


def opam_ocaml_version(opam_switch: str) -> str:
    proc = _run_text(["opam", "exec", f"--switch={opam_switch}", "--", "ocamlc", "-version"])
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"ocamlc -version failed for switch {opam_switch}")
    return proc.stdout.replace("\r", "").strip()


def opam_ocaml_target(opam_switch: str) -> str:
    proc = _run_text([
        "opam", "exec", f"--switch={opam_switch}", "--", "ocamlc", "-config-var", "target",
    ])
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"ocamlc target failed for switch {opam_switch}")
    return proc.stdout.replace("\r", "").strip()


def opam_package_version(opam_switch: str, package: str) -> str:
    proc = _run_text([
        "opam", "list", "--color=never", f"--switch={opam_switch}",
        "--installed", "--short", "--columns=version", package,
    ])
    if proc.returncode != 0:
        return ""
    return proc.stdout.replace("\r", "").strip()


def stanc_embed_expected_stamp(
    root: pathlib.Path = REPO,
    src_sha: str | None = None,
    opam_switch: str | None = None,
) -> str:
    root = pathlib.Path(root)
    sha = src_sha or read_setup("STANC3_SRC_SHA", root)
    switch = opam_switch or read_setup("OPAM_SWITCH", root)
    lines = [
        f"format={EMBED_STAMP_FORMAT}",
        f"stanc3_src_sha={sha}",
        f"producer_inputs_sha256={stanc_embed_inputs_sha256(root)}",
        f"ocaml_version={opam_ocaml_version(switch)}",
        f"ocaml_target={opam_ocaml_target(switch)}",
        f"dune_version={opam_package_version(switch, 'dune')}",
    ]
    return "\n".join(lines) + "\n"


def stanc_embed_artifact_matches(
    root: pathlib.Path,
    obj: pathlib.Path,
    src_sha: str | None = None,
    opam_switch: str | None = None,
) -> bool:
    """Validate an embedded object or ``stanli-compile`` binary against its stamp."""
    root = pathlib.Path(root)
    obj = pathlib.Path(obj)
    stamp = pathlib.Path(f"{obj}.stamp")
    if not obj.is_file() or not stamp.is_file():
        return False
    sha = src_sha or read_setup("STANC3_SRC_SHA", root)
    switch = opam_switch or read_setup("OPAM_SWITCH", root)
    if opam_switch_exists(switch):
        try:
            expected = stanc_embed_expected_stamp(root, sha, switch)
        except RuntimeError:
            return False
        return stamp.read_text(encoding="utf-8") == expected
    fields = parse_stamp(stamp)
    return (
        fields.get("format") == EMBED_STAMP_FORMAT
        and fields.get("stanc3_src_sha") == sha
        and fields.get("producer_inputs_sha256") == stanc_embed_inputs_sha256(root)
        and fields.get("ocaml_version") == read_setup("OCAML_VERSION", root)
        and bool(fields.get("ocaml_target"))
        and bool(fields.get("dune_version"))
    )


def stancjs_expected_stamp(
    root: pathlib.Path,
    src_repo: str,
    src_sha: str,
    opam_switch: str,
    artifact_sha: str = "",
) -> str:
    root = pathlib.Path(root)
    lines = [
        f"format={STANCJS_STAMP_FORMAT}",
        f"stanc3_src_repo={src_repo}",
        f"stanc3_src_sha={src_sha}",
        f"opam_switch={opam_switch}",
        f"ocaml_version={opam_ocaml_version(opam_switch)}",
        f"ocaml_target={opam_ocaml_target(opam_switch)}",
        f"dune_version={opam_package_version(opam_switch, 'dune')}",
        f"js_of_ocaml_version={opam_package_version(opam_switch, 'js_of_ocaml')}",
        f"esbuild_version={read_setup('ESBUILD_VERSION', root)}",
        f"producer_inputs_sha256={stancjs_inputs_sha256(root)}",
        "dune_profile=release",
        "dune_subst=1",
    ]
    if artifact_sha:
        lines.append(f"artifact_sha256={artifact_sha}")
    return "\n".join(lines) + "\n"


def stancjs_artifact_matches(
    root: pathlib.Path,
    artifact: pathlib.Path,
    src_repo: str,
    src_sha: str,
    opam_switch: str,
) -> bool:
    """Validate a portable JavaScript compiler artifact against its stamp."""
    root = pathlib.Path(root)
    artifact = pathlib.Path(artifact)
    stamp = pathlib.Path(f"{artifact}.stamp")
    if not artifact.is_file() or not stamp.is_file():
        return False
    actual_sha = sha256_file(artifact)
    if opam_switch_exists(opam_switch):
        try:
            expected = stancjs_expected_stamp(root, src_repo, src_sha, opam_switch, actual_sha)
        except RuntimeError:
            return False
        return stamp.read_text(encoding="utf-8") == expected
    fields = parse_stamp(stamp)
    return (
        fields.get("format") == STANCJS_STAMP_FORMAT
        and fields.get("stanc3_src_repo") == src_repo
        and fields.get("stanc3_src_sha") == src_sha
        and fields.get("opam_switch") == opam_switch
        and fields.get("ocaml_version") == read_setup("OCAML_VERSION", root)
        and bool(fields.get("ocaml_target"))
        and bool(fields.get("dune_version"))
        and bool(fields.get("js_of_ocaml_version"))
        and fields.get("esbuild_version") == read_setup("ESBUILD_VERSION", root)
        and fields.get("producer_inputs_sha256") == stancjs_inputs_sha256(root)
        and fields.get("dune_profile") == "release"
        and fields.get("dune_subst") == "1"
        and fields.get("artifact_sha256") == actual_sha
    )


def opam_shell_command(opam_switch: str, worktree: pathlib.Path, command: str) -> str:
    return (
        f'eval "$(opam env --switch={shlex.quote(opam_switch)})" && '
        f"cd {shlex.quote(str(worktree))} && {command}"
    )


def install_overlay(root: pathlib.Path, target: str, dest_src: pathlib.Path) -> pathlib.Path:
    """Copy stanli's OCaml overlay (``native`` or ``js``) into a stanc3 checkout."""
    root = pathlib.Path(root)
    dest_src = pathlib.Path(dest_src)
    if target == "native":
        local_dir = root / "compiler" / "native"
        stanc3_dir = dest_src / "src" / "stanc_embed"
    elif target == "js":
        local_dir = root / "compiler" / "js"
        stanc3_dir = dest_src / "src" / "stanli_stancjs"
    else:
        raise ValueError(f"unknown OCaml compiler target: {target}")
    if stanc3_dir.exists():
        shutil.rmtree(stanc3_dir)
    stanc3_dir.mkdir(parents=True)
    shared = root / "compiler" / "ocaml"
    for src in list(shared.glob("*.ml")) + list(shared.glob("*.mli")):
        shutil.copy2(src, stanc3_dir / src.name)
    for src in list(local_dir.glob("*.ml")) + [local_dir / "dune"]:
        shutil.copy2(src, stanc3_dir / src.name)
    return stanc3_dir


@contextlib.contextmanager
def subst_worktree(
    repo: pathlib.Path,
    stanc3_src: pathlib.Path,
    stanc3_sha: str,
    opam_switch: str,
    *,
    prefix: str = "stanli-stanc-worktree-",
    runner=None,
) -> Iterator[pathlib.Path]:
    """Yield a clean detached worktree of ``stanc3_src`` with ``dune subst`` run."""
    repo = pathlib.Path(repo)
    stanc3_src = pathlib.Path(stanc3_src)
    if not _SHA40_RE.match(stanc3_sha):
        raise ValueError(f"invalid STANC3_SRC_SHA: {stanc3_sha!r}")

    def default_run(cmd: list[str], *, cwd: pathlib.Path, capture: bool = False):
        return subprocess.run(cmd, cwd=cwd, text=True, capture_output=capture, check=False)

    run = runner or default_run

    def must(cmd: list[str], label: str) -> None:
        proc = run(cmd, cwd=repo, capture=False)
        if proc.returncode != 0:
            raise RuntimeError(f"{label} failed with exit code {proc.returncode}")

    tmp_root = pathlib.Path(tempfile.mkdtemp(prefix=prefix))
    worktree = tmp_root / "source"
    try:
        must(
            ["git", "-C", str(stanc3_src), "worktree", "add", "-q",
             "--detach", str(worktree), stanc3_sha],
            "git worktree add",
        )
        must(
            ["bash", "-euo", "pipefail", "-c",
             opam_shell_command(opam_switch, worktree, "dune subst")],
            "dune subst",
        )
        yield worktree
    finally:
        run(["git", "-C", str(stanc3_src), "worktree", "remove", "--force", str(worktree)],
            cwd=repo, capture=True)
        shutil.rmtree(tmp_root, ignore_errors=True)
        run(["git", "-C", str(stanc3_src), "worktree", "prune"], cwd=repo, capture=True)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print(__doc__, file=sys.stderr)
        return 2
    cmd = args[0]
    if cmd == "key" and len(args) == 1:
        print(stanc_embed_key(REPO))
        return 0
    if cmd == "dir" and len(args) == 1:
        print(stanc_embed_dir(REPO))
        return 0
    if cmd == "native-inputs" and len(args) == 1:
        print(stanc_embed_inputs_sha256(REPO))
        return 0
    if cmd == "js-inputs" and len(args) == 1:
        print(stancjs_inputs_sha256(REPO))
        return 0
    if cmd == "check-embed" and 2 <= len(args) <= 4:
        obj = pathlib.Path(args[1])
        src_sha = args[2] if len(args) >= 3 else None
        switch = args[3] if len(args) >= 4 else None
        return 0 if stanc_embed_artifact_matches(REPO, obj, src_sha, switch) else 1
    if cmd == "check-js" and len(args) == 5:
        artifact = pathlib.Path(args[1])
        return 0 if stancjs_artifact_matches(REPO, artifact, args[2], args[3], args[4]) else 1
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
