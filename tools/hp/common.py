"""Shared paths and the MIR source of the 80-digit reference.

The reference reads stanc3's S-expression MIR (`stanc --O0
--debug-optimized-mir`), not stanli's portable MIR, so that a bug in
portable_mir.ml cannot hide itself from the oracle. The compiler is
deps/stanc3/stanc (stanc.exe on Windows), the build of STANC3_SRC_SHA in
deps/pins.env. `pinned_stanc()` checks that build's record before the first
compile, so the reference never reads MIR from a compiler that the pins do
not name.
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
import toolchain  # noqa: E402
import verify_refs as v  # noqa: E402
from sexp import parse  # noqa: E402

PDB = REPO / "deps" / "posteriordb" / "posterior_database"
# stanli's stanc3 build and the record of the revision that it was built
# from, as toolchain.COMPILER_RECORDS lists them.
_BINARIES, _RECORD, PIN_KEY, STANC_FIX = toolchain.COMPILER_RECORDS[0]
STANC_RECORD = REPO / _RECORD


def _windows():
    return os.name == "nt"


def stanc_path(root, windows=None):
    """The host's stanc3 executable under root: stanc.exe on Windows and
    stanc elsewhere, as dev_setup.sh names it with $EXE_SUFFIX. A build with
    the other name, which may be stale, is never chosen in its place."""
    if windows is None:
        windows = _windows()
    suffix = ".exe" if windows else ""
    return pathlib.Path(root) / next(b for b in _BINARIES if pathlib.PurePath(b).suffix == suffix)


STANC = stanc_path(REPO)


def check_stanc(stanc, record, expected):
    """Raise RuntimeError unless stanc exists and record names expected."""
    stanc, record = pathlib.Path(stanc), pathlib.Path(record)
    if not stanc.is_file():
        raise RuntimeError(f"{stanc} is missing; build it with {STANC_FIX}")
    try:
        found = record.read_text().strip()
    except OSError:
        found = "no record"
    if found != expected:
        raise RuntimeError(
            f"{stanc} was built from {found}, not {PIN_KEY}={expected} in "
            f"deps/pins.env; rebuild it with {STANC_FIX}")
    return stanc


@functools.cache
def pinned_stanc():
    """stanc_path(REPO), after checking that it is the pinned build."""
    return check_stanc(stanc_path(REPO), STANC_RECORD, toolchain.pins()[PIN_KEY])


def mir_text(code, stanc=None):
    """The `--O0 --debug-optimized-mir` output of stanc for Stan source code.

    The source is compiled as model.stan in a temporary directory, which is
    removed afterwards. stanc defaults to pinned_stanc().
    """
    stanc = pinned_stanc() if stanc is None else stanc
    if isinstance(code, str):
        code = code.encode()
    with tempfile.TemporaryDirectory() as d:
        (pathlib.Path(d) / "model.stan").write_bytes(code)
        r = subprocess.run([str(stanc), "--O0", "--debug-optimized-mir", "model.stan"],
                           cwd=d, capture_output=True, text=True, timeout=300)
    if r.returncode:
        raise RuntimeError("stanc failed: " + r.stderr[:300])
    return r.stdout


def compile_code(code):
    """The parsed MIR of Stan source code."""
    return parse(mir_text(code))


def compile_mir(stan):
    """The parsed MIR of the .stan file at stan."""
    return compile_code(pathlib.Path(stan).read_bytes())


def load_case(model, tmp, refs=None):
    if refs is None:
        refs, _ = v.replay_refs(v.native_platform(), "clang")
    stan, dj = v.model_files(model, refs[model], PDB, pathlib.Path(tmp))
    return stan, dj, refs[model]
