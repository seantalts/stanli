"""What stanli_check, ref_driver and wasm_check.cjs report via --status-json,
and the evaluation points they share with tools/check_protocol.hpp.

One JSON record per line, flushed as written, so a run that crashed keeps
the records it finished:

  {"record": "compile", "ok": false, "stage": "stanc" | "data" | "model",
   "error": KIND, "message": str}
  {"record": "compile", "ok": true, "has_propto": bool,
   "write_array": {"section": "none"}
                | {"section": "graph", "columns": int,
                   "truncated": null | str}}
  {"record": "point", "point": int, "ok": false,
   "error": KIND, "message": str}
  {"record": "point", "point": int, "ok": true,
   "lp_grad": [str, ...],
   "wa": {"names": [str, ...], "values": [str, ...]},        (with --wa-values)
   "write_array": {"ok": true, "columns": int, "values": int,
                   "nonfinite": int}
                | {"ok": false, "error": KIND, "message": str}}

When --status-json PATH is given, stdout is kept strictly for model print()
output, eliminating print-vs-protocol framing collisions and U+2028 splitting
bugs by construction.

KIND is the C++ type of the exception: compile_error (stanli cannot lower the
model), mir_error (stanli cannot read the MIR), or the Stan Math classes
domain_error, out_of_range, invalid_argument and runtime_error.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import pathlib
import re
import subprocess
import tempfile


@dataclasses.dataclass
class CheckStatus:
    compile: dict | None = None
    points: dict = dataclasses.field(default_factory=dict)
    # A line of the file did not decode as a record: the run died while it
    # wrote one. The records before it are kept.
    torn: bool = False

    @property
    def has_propto(self):
        """Does the model MIR contain any propto (~ / _lupdf / _lupmf) call?"""
        return bool((self.compile or {}).get("has_propto", False))

    def write_array(self):
        return (self.compile or {}).get("write_array", {"section": "none"})

    def point_lp_grad(self, point):
        """lp_grad value strings for `point` when ok is True, else None."""
        rec = self.points.get(point)
        if not rec or rec.get("ok") is not True:
            return None
        return rec.get("lp_grad")

    def point_wa(self, point):
        """(names_list, values_list) for `point` when present, else None."""
        wa = (self.points.get(point) or {}).get("wa")
        if not wa or "names" not in wa or "values" not in wa:
            return None
        return (wa["names"], wa["values"])


def decode(raw):
    """Decode JSONL status bytes into a CheckStatus.

    Each line is decoded on its own and split only at a newline byte, so a
    U+2028 inside a message stays inside its record. A run that died while
    writing a record leaves it torn, perhaps in the middle of a UTF-8
    character. The first line that does not decode as a record sets `torn`
    and ends the reading; the records before it are kept.
    """
    status = CheckStatus()
    if not raw:
        return status
    for line in raw.split(b"\n"):
        if not line.strip():
            continue
        try:
            record = json.loads(line.decode("utf-8"))
        except ValueError:  # UnicodeDecodeError and JSONDecodeError
            status.torn = True
            break
        if not isinstance(record, dict) or "record" not in record:
            status.torn = True
            break
        if record["record"] == "compile":
            status.compile = record
        elif record["record"] == "point" and "point" in record:
            status.points[record["point"]] = record
        else:
            status.torn = True
            break
    return status


def status_from_text(raw):
    """Decode JSONL status text or bytes using `decode()`."""
    if not raw:
        return CheckStatus()
    data = raw.encode("utf-8", errors="replace") if isinstance(raw, str) else raw
    return decode(data)


def read(path):
    """The records in `path`; empty when the run wrote none."""
    path = pathlib.Path(path)
    if not path.exists():
        return CheckStatus()
    return decode(path.read_bytes())


def run_check(cmd, timeout=None, cwd=None, env=None):
    """Run a check driver with --status-json PATH. Returns (proc, CheckStatus)."""
    fd, path = tempfile.mkstemp(prefix="stanli_status_", suffix=".jsonl")
    os.close(fd)
    # A crash can tear stdout in the middle of a UTF-8 character too.
    kwargs = {"capture_output": True, "text": True, "encoding": "utf-8",
              "errors": "replace", "timeout": timeout}
    if cwd is not None:
        kwargs["cwd"] = cwd
    if env is not None:
        kwargs["env"] = env
    try:
        proc = subprocess.run([str(a) for a in cmd] + ["--status-json", path],
                              **kwargs)
        return proc, read(path)
    finally:
        pathlib.Path(path).unlink(missing_ok=True)


# Failures that mean stanli lacks something, as opposed to Stan Math
# rejecting the model's values.
UNSUPPORTED = frozenset({"compile_error", "mir_error"})


def accepted(lp_grad):
    """Did this engine accept the point (non-empty and not all NaN)?

    A unit_vector at the origin or s2_invgaussian returns a row of nan from
    CmdStan's log_prob without throwing; reading that all-nan row as a value
    would record a reference no engine can be held to.
    """
    if not lp_grad:
        return False
    values = [float(x) for x in lp_grad]
    return not all(v != v for v in values)


# --- evaluation points --------------------------------------------------------

def _mix(i):
    """The splitmix64 hash of index i, as a double in [0, 1)."""
    m = (1 << 64) - 1
    z = (i + 0x9E3779B97F4A7C15) & m
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & m
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & m
    z ^= z >> 31
    return float(z >> 11) * 2.0 ** -53


def eval_point(i, variant):
    """Coordinate i of evaluation point `variant`, as eval_point in
    tools/check_protocol.hpp computes it: 0 to 2 are the points with
    recorded CmdStan references, 3 and 4 are stanli_check's extra points."""
    if variant == 1:
        return 0.02 * float((i % 5) - 2)
    if variant == 2:
        return 0.0
    if variant in (3, 4):
        u = _mix(i)
        return -1.5 + 3.0 * u if variant == 3 else 0.1 + 0.8 * u
    return 0.1 + 0.05 * float(i % 7) - 0.15 * float(i % 3)


# --- JIT execution proof ------------------------------------------------------

JIT_SUMMARY_RE = re.compile(
    r"stanli_jit summary: compiled=(\d+) fallback=(\d+) "
    r"jit_runs=(\d+) interp_runs=(\d+)")
JIT_FALLBACK_RE = re.compile(r"stanli_jit: stanlir island fallback=(\w+)")


@dataclasses.dataclass(frozen=True)
class JitExecution:
    """Parsed STANLI_JIT_STATS=1 summary for a forced-JIT execution."""
    compiled: int
    fallbacks: int
    jit_runs: int
    interp_runs: int
    reasons: tuple[str, ...] = ()

    def validate(self, at, *, require_native=True):
        """Return list of proof violations (empty when native JIT ran cleanly)."""
        problems = []
        if require_native and self.compiled <= 0:
            problems.append(f"{at}: nothing compiled, so nothing was compared")
        if require_native and self.jit_runs <= 0:
            problems.append(f"{at}: jit_runs={self.jit_runs}, so no native runs executed")
        if self.fallbacks:
            detail = f" ({', '.join(self.reasons)})" if self.reasons else ""
            problems.append(f"{at}: {self.fallbacks} programs fell back to the interpreter{detail}")
        if self.interp_runs:
            problems.append(f"{at}: {self.interp_runs} runs were interpreted")
        return problems


def parse_jit_summary(stderr):
    """Parse the last `stanli_jit summary:` line in `stderr`, or None."""
    matches = list(JIT_SUMMARY_RE.finditer(stderr or ""))
    if not matches:
        return None
    compiled, fallbacks, jit_runs, interp_runs = (
        int(x) for x in matches[-1].groups())
    reasons = tuple(sorted(set(JIT_FALLBACK_RE.findall(stderr or ""))))
    return JitExecution(
        compiled=compiled,
        fallbacks=fallbacks,
        jit_runs=jit_runs,
        interp_runs=interp_runs,
        reasons=reasons,
    )


def classify_nonfinite_pair(want, got):
    """Classify a float pair when either value is non-finite.

    Returns None when both values are finite, "both_nan" / "both_pos_inf" /
    "both_neg_inf" when non-finite values match, or "mismatch" otherwise.
    """
    if math.isfinite(want) and math.isfinite(got):
        return None
    if math.isnan(want) and math.isnan(got):
        return "both_nan"
    if math.isinf(want) and math.isinf(got) and (want > 0) == (got > 0):
        return "both_pos_inf" if want > 0 else "both_neg_inf"
    return "mismatch"
