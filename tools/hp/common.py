"""Shared paths and the MIR source of the 80-digit reference.

The reference decodes stanli's versioned STANLI6: portable MIR produced by
`stanli-compile --passes none`. It checks the compiler's provenance stamp
before compiling so the reference never reads MIR from an unverified binary.
"""
import functools
import os
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
TOOLS = HERE.parent
REPO = TOOLS.parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(HERE))
import portable_mir  # noqa: E402
import toolchain  # noqa: E402
import verify_refs as v  # noqa: E402

PDB = REPO / "deps" / "posteriordb" / "posterior_database"
PIN_KEY = "STANC3_SRC_SHA"
COMPILE_FIX = "tools/dev_setup.sh --embed --no-build"


def _windows():
    return os.name == "nt"


def compiler_path(root=None, windows=None):
    """The host's stanli-compile executable for this tree.

    Prefers the content-addressed embed artifact (toolchain.stanli_compile()),
    then deps/stanc3/stanli-compile(.exe).
    """
    if windows is None:
        windows = _windows()
    suffix = ".exe" if windows else ""
    if root is None:
        return toolchain.resolve_stanli_compile(
            env_var=None, allow_fallback=False, windows=windows) if (
                toolchain.stanli_compile().is_file()) else (
                    REPO / "deps" / "stanc3" / ("stanli-compile" + suffix))
    return pathlib.Path(root) / "deps" / "stanc3" / ("stanli-compile" + suffix)


STANC = compiler_path()


def check_compiler(compiler, stamp, expected):
    """Raise RuntimeError unless compiler exists and its stamp names expected."""
    compiler, stamp = pathlib.Path(compiler), pathlib.Path(stamp)
    if not compiler.is_file():
        raise RuntimeError(f"{compiler} is missing; build it with {COMPILE_FIX}")
    try:
        found = (toolchain._stamp_fields(stamp).get("stanc3_src_sha")
                 or stamp.read_text().strip())
    except OSError:
        found = "no record"
    if found != expected:
        raise RuntimeError(
            f"{compiler} was built from {found}, not {PIN_KEY}={expected} in "
            f"deps/pins.env; rebuild it with {COMPILE_FIX}")
    return compiler


@functools.cache
def pinned_compiler():
    """compiler_path(), after checking that it matches the pinned build."""
    compiler = compiler_path()
    stamp = compiler.with_name(compiler.name + ".stamp")
    return check_compiler(compiler, stamp, toolchain.pins()[PIN_KEY])


def mir_text(code, compiler=None):
    """The `stanli-compile --passes none` STANLI6: output for Stan source code.

    The source is compiled as model.stan in a temporary directory, which is
    removed afterwards. compiler defaults to pinned_compiler().
    """
    compiler = pinned_compiler() if compiler is None else compiler
    if isinstance(code, str):
        code = code.encode()
    with tempfile.TemporaryDirectory() as d:
        (pathlib.Path(d) / "model.stan").write_bytes(code)
        r = subprocess.run([str(compiler), "--passes", "none", "model.stan"],
                           cwd=d, capture_output=True, text=True, timeout=300)
    if r.returncode:
        raise RuntimeError("stanli-compile failed: " + r.stderr[:300])
    return r.stdout


def compile_code(code, include_dir=None):
    """The decoded portable MIR Program of Stan source code."""
    prog = portable_mir.decode_program(mir_text(code))
    return portable_mir.attach_real_literals(prog, code, include_dir=include_dir)


def compile_mir(stan):
    """The decoded portable MIR Program of the .stan file at stan."""
    path = pathlib.Path(stan)
    return compile_code(path.read_bytes(), include_dir=path.parent)


def load_case(model, tmp, refs=None):
    if refs is None:
        refs, _ = v.replay_refs(v.native_platform(), "clang")
    stan, dj = v.model_files(model, refs[model], PDB, pathlib.Path(tmp))
    return stan, dj, refs[model]
