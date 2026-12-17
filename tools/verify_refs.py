#!/usr/bin/env python3
"""Differential corpus verification against committed CmdStan references.

tools/verify_sample.py runs CmdStan itself and records the exact lp and
gradient values it printed into docs/internal/artifacts/corpus-refs.json.gz. This script
replays stanli against those recorded values, which needs no CmdStan, no
C++ toolchain, and no 2 GB checkout: just a stanli_check binary and the
posteriordb model + data files. That is what lets the strongest oracle in
the project run in CI on every push, on every platform.

The primary references were generated on macOS arm64 with Apple's libm.
Other platforms' libm implementations round transcendentals differently,
so the cross-platform gate is deliberately looser than the 1e-10 the
generating rig holds itself to: 1e-9 relative. A value whose 80-digit
true value tests/ulp_ledger.json stores must also pass the default gate
against it with A = 0, or stay within its ledger bound for the platform
(TESTING.md, "The default tier"). Only tools/hp/hp_eval.py scores the
full condition scale A. Every bug class that has actually reached the
corpus (silent in-place corruption at 1.7e+05 relative, quadratic
recompute, dropped tape links) sits many orders of magnitude above it,
and honest cross-libm drift sits well below.

Every model is evaluated at all three deterministic points, and every
point carries its own recorded reference; see POINTS below. One
`stanli_check --points` run compiles the model once and evaluates them
all; a point that run cannot answer for, or a run that crashed or timed
out, is run again on its own (batch_points). STANLI_VERIFY_SINGLE_POINT=1
runs every point on its own.

Usage: tools/verify_refs.py PDB_DIR [--check BIN] [--max-rel X]
                            [--jobs N] [--timeout S] [model ...]
       tools/verify_refs.py PDB_DIR --wa-report [--filter SUBSTR]
       tools/verify_refs.py PDB_DIR --wa-headers CMDSTAN_DIR [model ...]
Exit nonzero if any referenced model fails to run at any point, changes
shape, or exceeds the gate.

       tools/verify_refs.py --corpus NAME [--model M ...] [--fixture-passes]
replays one of the local corpora in CORPORA, as CTest does.
--fixture-passes compiles with the O1 passes of the MIR fixtures
(tools/gen_fixtures.py O1_PASSES), which add function inlining and
partial evaluation to the shipping passes.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import dataclasses
import gzip
import json
import math
import os
import pathlib
import platform
import re
import struct
import subprocess
import sys
import tempfile
from fractions import Fraction

from corpus_inventory import (CorpusCase, corpus_cases, local_cases, materialize_data,
                              source_digest)
import toolchain
import check_status
from check_status import accepted, parse_status, parse_wa  # noqa: F401
import gen_fixtures
import importlib.util


def _hp_module(name):
    """Load a stdlib-only module from tools/hp by path, because putting
    tools/hp on sys.path would let its common.py shadow other modules."""
    spec = importlib.util.spec_from_file_location(
        f"hp_{name}", pathlib.Path(__file__).resolve().parent / "hp" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


hp_metrics = _hp_module("metrics")
hp_contract = _hp_module("contract")

REPO = pathlib.Path(__file__).resolve().parent.parent
N_SAMPLER_COLS = 7
REFS_PATH = REPO / "docs" / "internal" / "artifacts" / "corpus-refs.json.gz"
# The reference file's format. Bumping this is a hard break on purpose:
# load_refs refuses anything else rather than reading what it recognizes
# and silently skipping the rest, which for an oracle is the failure mode
# that matters. Schema 1 held one point per model; see load_refs.
SCHEMA = 2
# The deterministic unconstrained points stanli_check and ref_driver both
# know (eval_point in tools/check_protocol.hpp). Every model carries a
# recorded CmdStan reference at every one of them.
#
# It did not always: schema 1 recorded exactly one point per model,
# because the recorder walked the list and stopped at the first point
# both engines accept and put the model inside its support. That search
# actively selects AWAY from a point that crashes -- which is how
# reductions_allowed segfaulted at point 2 for a month while the corpus
# ran green at point 0, and 25 of the 120 corpus models carry a
# conditional whose other side only some point reaches. Evaluating the
# other two points closed the crash gap; recording them closes the rest,
# since a wrong-but-finite gradient at an unreferenced point has nothing
# to be wrong against. What a point with no reference is still held to,
# for the cases where recording is impossible, is in probe_point.
POINTS = (0, 1, 2)

# (model, point) pairs whose recorded reference is not enforced, because
# stanli is known to disagree with it and the bug is open. The reference
# itself is recorded from CmdStan regardless -- references describe
# CmdStan, not stanli -- so deleting an entry here is all it takes for the
# full three-point parity to bite once the fix lands.
#
# Nothing may be added here on an argument. Every entry names the live
# CmdStan run that settled it: tools/ref_driver.cpp compiled for that
# model and run at that point. Empty since the pow-at-zero derivative that
# held s2_ar_cov's two points was fixed.
QUARANTINED = {}

WRITE_ARRAY = "write_array"
WHOLE_MODEL = "the whole model"


@dataclasses.dataclass(frozen=True)
class Gap:
    """What a KNOWN_GAPS entry excuses, and why.

    WRITE_ARRAY excuses a write_array section that runs through the
    interpreter or fails; lp and the gradient are still compared at every
    point. WHOLE_MODEL excuses any failure short of a crash.
    """
    excuses: str
    reason: str

    def __post_init__(self):
        if self.excuses not in (WRITE_ARRAY, WHOLE_MODEL):
            raise ValueError(f"a gap excuses {WRITE_ARRAY!r} or "
                             f"{WHOLE_MODEL!r}, not {self.excuses!r}")


# Models stanli cannot run in full, mapped to what is excused. The
# references are recorded from CmdStan the same way every other model's
# are, so the only thing an entry suppresses is the failure; when the gap
# closes, the model matches its references, the replay reports GAP_CLOSED,
# and the run stays red until the entry is deleted. A crash is never
# excused: a segfault and a refusal are different bugs.
KNOWN_GAPS = {}

# Corpus models that run through the MIR interpreter, mapped to why. Any
# other model that reports an interpreted log density or write_array
# fails with INTERPRETER, and so does a listed model that no longer
# does, as INTERPRETED does for the local corpora.
CORPUS_INTERPRETED = {}

# (model, point) pairs excused from probe_point's finite-gradient rule,
# for points that carry no reference at all. Empty while every point is
# referenced -- pair_dev already counts NaN against NaN as agreement, so
# kronecker_gp at point 2 (435 of its 438 gradients nonfinite on BOTH
# engines, at the identical lp -187.85795069042379, because the all-zeros
# point makes its covariance degenerate outright) needs no entry: its
# reference records those nonfinite values and stanli reproduces them.
NONFINITE_GRAD_OK = {}

# Model-specific ill-conditioning and MISMATCH exceptions are declared once in
# tools/numerical_gates.py and re-exported here for callers and tests.
from numerical_gates import (ILL_CONDITIONED, ILL_CONDITIONED_GATE,
                             ILL_CONDITIONED_LP_GATE, MISMATCH_OUTPUTS,
                             Mismatch)


@dataclasses.dataclass(frozen=True)
class Floored:
    """lp/gradient value indices held to their own scaled-error gate."""
    indices: frozenset
    gate: float
    reason: str
    # The gate of index 0, the log density, where it differs from `gate`.
    lp_gate: float = None
    # Fixed gates of single indices (Mismatch.limits), which take precedence.
    limits: dict = dataclasses.field(default_factory=dict)

    def gate_of(self, index):
        if index in self.limits:
            return self.limits[index]
        return self.lp_gate if index == 0 and self.lp_gate else self.gate


def floored_outputs(model, pt, default):
    """The Floored values of one recorded point, or None."""
    if "values" not in pt:
        return None
    if model in ILL_CONDITIONED:
        lp_gate = ILL_CONDITIONED_LP_GATE.get(model)
        return Floored(frozenset(range(0 if lp_gate else 1, len(pt["values"]))),
                       gate_for(model, pt, default), ILL_CONDITIONED[model],
                       lp_gate and max(lp_gate, default))
    if pt.get("status") == "MISMATCH":
        mismatch = MISMATCH_OUTPUTS[model]
        return Floored(frozenset(mismatch.indices), gate_for(model, pt, default),
                       mismatch.reason,
                       limits={i: max(limit, default)
                               for i, limit in mismatch.limits.items()})
    return None


# The brms fixtures. Each platform in PLATFORM_REFS has its own CmdStan
# recording of every one of them.
BRMS_FIXTURES = frozenset(source.stem
                          for source in (REPO / "tests" / "brms").glob("*.stan"))
PLATFORM_REFS = {
    "Linux x86_64": REPO / "docs" / "internal" / "artifacts" / "corpus-refs-linux-x86_64.json.gz",
}
# Sparse platform recordings address documented cross-platform instability
# without changing the original point gates or output coverage. Select solely
# by the tested platform/compiler, before seeing any candidate values.
SPARSE_PLATFORM_REFS = {
    "Darwin x86_64": (REPO / "docs" / "internal" / "artifacts" / "corpus-refs-darwin-x86_64.json.gz",
                      "clang", frozenset({"kronecker_gp"})),
}
COMPILER_REFS = {
    ("Linux x86_64", "gcc"): REPO / "docs" / "internal" / "artifacts" / "corpus-refs-linux-x86_64-gcc.json.gz",
}


def load_refs(path=REFS_PATH):
    """(models, provenance) from the reference file, or a hard failure.

    The one reader of docs/internal/artifacts/corpus-refs.json.gz, shared by the replay, the
    recorder, the lite-build cross-check and the corpus scoreboard, so a
    schema change cannot land in one and not the others. `models` maps a
    model name to {"data", "primary", "points": {"0": {...}, ...}};
    `provenance` is the default recording rig. An entry's `recorded` block
    overrides it and preserves independently imported recording metadata.
    """
    blob = json.loads(gzip.decompress(path.read_bytes()))
    schema = blob.get("schema")
    if schema != SCHEMA:
        raise SystemExit(
            f"{path} is schema {schema!r}, and these tools read schema "
            f"{SCHEMA}. Schema 1 recorded one point per model and its "
            f"entries are not a subset of this format, so half-reading it "
            f"would gate on a fraction of the corpus while reporting a "
            f"full pass. Re-record with tools/verify_sample.py "
            f"--from-refs, or check out the commit that matches the file.")
    return blob["models"], blob["recorded"]


def native_platform():
    return f"{platform.system()} {platform.machine()}"


def replay_refs(target_platform, compiler=None):
    """Select independently recorded answers for the runtime's platform.

    The primary recording remains the cross-platform fallback. A platform
    supplement covers every brms fixture; compiler supplements replace
    the few answers where independent CmdStan builds differ. All use the
    same dependency pins. Sparse platform supplements preserve the original
    gates and output coverage for their declared models.
    Select before evaluation,
    never by proximity to the candidate. Keep this out of load_refs, which
    also serves the recorder.
    """
    refs, recorded = load_refs()
    refs = {name: {**ref, "recorded": ref.get("recorded", recorded)}
            for name, ref in refs.items()}
    sources = []
    if target_platform in PLATFORM_REFS:
        sources.append((PLATFORM_REFS[target_platform], True, None))
    if (target_platform, compiler) in COMPILER_REFS:
        sources.append((COMPILER_REFS[target_platform, compiler], False, None))
    if target_platform in SPARSE_PLATFORM_REFS:
        path, expected_compiler, models = SPARSE_PLATFORM_REFS[target_platform]
        if compiler != expected_compiler:
            raise SystemExit("sparse platform reference compiler mismatch")
        sources.append((path, False, models))
    for path, complete, sparse_models in sources:
        extra, rig = load_refs(path)
        if complete and set(extra) != BRMS_FIXTURES:
            raise SystemExit("platform references must cover every brms fixture")
        if sparse_models is not None:
            if set(extra) != sparse_models or not set(extra) <= set(refs):
                raise SystemExit("sparse platform references must cover their declared fixtures")
        elif not extra or not set(extra) <= BRMS_FIXTURES:
            raise SystemExit("compiler references must contain brms fixtures")
        for name, ref in extra.items():
            provenance = ref.get("recorded", rig)
            if provenance.get("platform") != target_platform:
                raise SystemExit(f"{name}: platform reference provenance mismatch")
            if not complete and provenance.get("compiler_family") != compiler:
                raise SystemExit(f"{name}: reference compiler mismatch")
            for pin in ("cmdstan", "stan", "math", "stanc3"):
                if provenance.get(pin) != refs[name]["recorded"].get(pin):
                    raise SystemExit(f"{name}: platform reference {pin} pin mismatch")
            if not all(ref.get(key) for key in ("source_sha256", "data_sha256")):
                raise SystemExit(f"{name}: platform reference input hashes are required")
            if set(ref.get("points", {})) != {str(p) for p in POINTS}:
                raise SystemExit(f"{name}: platform reference points are incomplete")
            if sparse_models is not None:
                original = refs[name]
                for key in ("data", "primary", "strict"):
                    if ref.get(key) != original.get(key):
                        raise SystemExit(f"{name}: sparse reference {key} metadata changed")
                for point, pt in ref["points"].items():
                    old = original["points"][point]
                    for key in ("status", "max_rel"):
                        if pt.get(key) != old.get(key):
                            raise SystemExit(f"{name}: sparse reference point gate changed")
                    for key in ("values", "wa"):
                        if (key in pt) != (key in old):
                            raise SystemExit(f"{name}: sparse reference output coverage changed")
                    if "values" in pt and len(pt["values"]) != len(old["values"]):
                        raise SystemExit(f"{name}: sparse reference output shape changed")
            for pt in ref["points"].values():
                if sparse_models is None and "values" in pt and "wa" not in pt:
                    raise SystemExit(f"{name}: platform reference outputs are incomplete")
                if "values" not in pt and pt.get("status") != "REJECTED_BOTH":
                    raise SystemExit(f"{name}: platform reference refusal is missing")
            refs[name] = {**ref, "recorded": provenance}
    return refs, recorded


def runtime_compiler(check_bin):
    """Read the compiler from the tested binary, not the host's toolchain."""
    proc = subprocess.run([str(check_bin), "--compiler"], capture_output=True,
                          text=True, timeout=10)
    compiler = proc.stdout.strip()
    if proc.returncode or compiler not in ("clang", "gcc", "msvc", "unknown"):
        raise SystemExit("cannot identify runtime compiler; rebuild stanli_check "
                         "or specify --reference-compiler for an external driver")
    return compiler


def recording_platform(ref):
    """The platform that recorded ref, as native_platform() names it.
    Imported references keep their rig's platform.platform() name, such as
    macOS-26.6.2-arm64-arm-64bit."""
    name = ref.get("recorded", {}).get("platform") or ""
    match = re.fullmatch(r"macOS-[\d.]+-(arm64|x86_64)-.*", name)
    return f"Darwin {match[1]}" if match else name


def default_check_bin():
    """The stanli_check to use when the caller names none.

    Every build recipe in the project configures build-rel; build/ is the
    older debug tree that only some checkouts keep. Prefer whichever
    exists, so the corpus tools run without a flag either way. Shared by
    every tool that shells out to stanli_check, because a default that
    disagrees between the recorder and the replay is a way to record
    references from one binary and gate on another.
    """
    for name in ("build-rel", "build"):
        p = REPO / name / "stanli_check"
        if p.exists():
            return p
    return REPO / "build-rel" / "stanli_check"


def model_files(model, ref, pdb, tmp):
    """(stan, data) for a reference entry, from whichever corpus has it.

    posteriordb data is a zip per dataset and several models share one, so
    it is unpacked into tmp; the models carried in the tree have their data
    next to them and need no unpacking.
    """
    case = local_cases().get(model)
    if case is not None:
        return case.source, case.data
    # Keep the dataset the oracle recorded even if PDB adds an earlier
    # posterior for the same model after the reference was generated.
    stan = pdb / "models" / "stan" / f"{model}.stan"
    dz = pdb / "data" / "data" / f"{ref['data']}.json.zip"
    if not stan.exists() or not dz.exists():
        return stan, dz
    return stan, materialize_data(CorpusCase(model, stan, dz, "posteriordb", {}), tmp)


def ulp_distance(a, b):
    if a == b:
        return 0
    ia, ib = (struct.unpack("<q", struct.pack("<d", v))[0] for v in (a, b))
    key = lambda i: (-(1 << 63)) - i if i < 0 else i
    return abs(key(ia) - key(ib))


def pair_dev(a, b, floor=1.0):
    """(rel, ulp) for one reference/stanli pair, nonfinite-safe.

    The deviation is scaled by the larger magnitude, or by floor when both
    are smaller, so values below floor are held to an absolute error.

    Both NaN, or the same infinity, is agreement (0, 0). A nonfinite
    value on one side only is an infinite relative deviation: the old
    arithmetic produced NaN here and Python's max() silently kept the
    running value, which hid dogs_log disagreeing with CmdStan at -inf
    for months.
    """
    if a != a and b != b:
        return (0.0, 0)
    if a == b:
        return (0.0, 0)
    if not (a - a == 0.0 and b - b == 0.0):
        return (float("inf"), math.inf)
    scale = max(abs(a), abs(b), floor)
    return (abs(a - b) / scale, ulp_distance(a, b))


# The ledger of true values (TESTING.md, "True values"). A value with a
# stored true value is held to it (default_truth_gate, below).
ULP_LEDGER_PATH = REPO / "tests" / "ulp_ledger.json"
# Schema 4 dropped "platforms", the bounds against CmdStan that the strict
# tier kept for each platform.
ULP_LEDGER_SCHEMA = 4
# The bound in scaled ULP that a true value allows when its entry's own
# bound is smaller.
DEFAULT_ULP_BOUND = 10


def scaled_ulp(a, b, scale):
    """ULPs between a and b, or |a-b| in ULPs of scale if that is fewer.

    For a gradient entry, scale is the largest CmdStan magnitude in the
    gradient. An entry that cancels to nearly zero is then judged against
    the size of the terms it came from, and not only against its own
    magnitude, where one rounding of a term can be 1e18 ULP. For lp and
    write_array values, scale is |a|. A scale of 0 counts the doubles
    between a and b. Both NaN or the same infinity is 0; a nonfinite value
    on one side only is inf.
    """
    if (a != a and b != b) or a == b:
        return 0
    if not (math.isfinite(a) and math.isfinite(b)):
        return math.inf
    ulps = ulp_distance(a, b)
    if scale > 0 and math.isfinite(scale):
        ulps = min(ulps, math.ceil(abs(a - b) / math.ulp(scale)))
    return ulps


# A ledger entry is one value's label ("lp", "grad[3]", "wa mu.2") or an
# output kind that covers every value of that kind with no entry of its own.
KIND_ENTRIES = ("grad", "wa")


def output_kind(label):
    if label == "lp":
        return "lp"
    return "grad" if label.startswith("grad[") else "wa"


def entry_kind(label):
    """The output kind of a ledger entry: its own kind for a kind entry."""
    return label if label in KIND_ENTRIES else output_kind(label)


# One value that fails a gate. status is "TRUTH_GATE" for a value too far
# from its true value and "ULP_GATE" for one too far from a value computed
# from the model's outputs (INDEPENDENT_VALUES), ulps the measured distance,
# entry the label of the entry that holds the value, and line the whole
# report of it.
GateFailure = collections.namedtuple("GateFailure", "status ulps entry line")
# A failing model lists at most this many of its failing values.
GATE_FAILURES_SHOWN = 50


def gate_status(failures):
    """TRUTH_GATE if any value is too far from its true value, else ULP_GATE."""
    return ("TRUTH_GATE" if any(f.status == "TRUTH_GATE" for f in failures)
            else "ULP_GATE")


def gate_detail(failures):
    """One line per failing value, in the order the replay found them. Of
    more than GATE_FAILURES_SHOWN values, the worst are listed, and the
    last line counts the others and gives the largest distance of each
    ledger entry over all the values."""
    worst = sorted(range(len(failures)), key=lambda i: failures[i].ulps,
                   reverse=True)[:GATE_FAILURES_SHOWN]
    lines = [failures[i].line for i in sorted(worst)]
    if len(failures) > len(lines):
        largest = {}
        for f in failures:
            key = (f.entry, "the computed value" if f.status == "ULP_GATE"
                   else "the true value")
            largest[key] = max(largest.get(key, 0), f.ulps)
        lines.append(f"{len(failures) - len(lines)} more failing values are "
                     f"not shown. The largest distance of each entry: "
                     + ", ".join(f"{entry} {ulps} from {against}"
                                 for (entry, against), ulps in largest.items()))
    return "\n    ".join(lines)


# True values (TESTING.md, "True values"). The ledger's "true_values" maps
# corpus -> model -> entry label -> {bound, method, platform, points}.
# `points` maps each point to {value label: {"value": the 80-digit value as
# a decimal string, "scale": the scale of its scaled ULP}}. An entry for one
# value has one label per point. A kind entry ("grad" or "wa") lists the
# values that it covered when it was measured. `bound` is the largest
# distance of stanli from the true value over the points, measured on
# `platform`. `method` is "fd" for a gradient entry (a full
# finite-difference gradient) and "direct" for lp and outputs.
#
# A value with a true value is held to the default contract
# (tools/hp/contract.py) with A = 0, or to within max(bound,
# DEFAULT_ULP_BOUND) scaled ULP of it on every platform (default_truth_gate).
# The ledger stores no condition scale, so a value that only a large A would
# pass needs a measured bound instead. It keeps the 1e-9 check against
# CmdStan unless truth_excused excuses it.
# tools/hp/ledger_accuracy.py --write-true-values writes the entries.
#
# An entry may also have "platform_bounds": {platform: bound}, for a
# platform whose libm puts stanli farther from the true value than
# `platform` does. That platform uses its own bound in place of
# max(bound, DEFAULT_ULP_BOUND). --truth-bounds-from writes them from the
# TRUTH_MEASURED lines of replay logs, and nothing lowers them.
TRUTH_KEYS = {"bound", "method", "platform", "points"}
TRUTH_OPTIONAL_KEYS = {"platform_bounds"}
# The platforms that CI replays the corpus on, as native_platform() names them.
PLATFORMS = ("Darwin arm64", "Darwin x86_64", "Linux aarch64", "Linux x86_64",
             "Windows AMD64", "Windows ARM64")


def truth_ulps(x, value, scale):
    """Scaled ULPs of stanli's x from the stored true value (a decimal
    string), in ULPs of scale. The same measure as ledger_accuracy.py."""
    return hp_metrics.ulps_from_truth(x, hp_metrics.exact(value), scale)


def truth_section(ledger, corpus):
    """{model: {entry label: true-value entry}} for one corpus."""
    return ledger.get("true_values", {}).get(corpus, {})


def truth_bound(entry, platform=None):
    """How far stanli may be from the true values of `entry` on `platform`."""
    own = entry.get("platform_bounds", {}).get(platform)
    return own if own is not None else max(entry["bound"], DEFAULT_ULP_BOUND)


def default_truth_gate(truth, point, got, measured=None, platform=None,
                       cmdstan_values=None):
    """A GateFailure for every value at `point` that fails the default
    contract (TESTING.md, "The default tier") and is farther from its true
    value than its entry allows on `platform`, or that stanli gave no value
    for.

    Scores every value with an 80-digit truth entry under tools/hp/contract.py
    with the condition scale A = 0:
        |y - t| <= max(K * U * S, |c - t|)   or   |y - c| <= 10 * ulp(c)
        S = max(|t|, F)
    with K = 20, U = 2^-53, floor F = stored['scale'] for gradient entries
    and 0 for lp/outputs. The ledger stores no A; tools/hp/hp_eval.py scores
    the full S = max(|t|, min(A, KAPPA_CAP * B), F). A value that fails the
    contract still passes within truth_bound(entry, platform), the ledger's
    measured bound (method error, or a platform's libm).

    got maps value labels to stanli's values, and cmdstan_values to
    CmdStan's. measured, when given, keeps for each entry label the largest
    distance of a value that the contract does not pass, so that the
    TRUTH_MEASURED lines name only the values that need the bound.
    """
    failed = []
    for label, entry in sorted((truth or {}).items()):
        allowed = truth_bound(entry, platform)
        for name, stored in sorted(entry["points"].get(str(point), {}).items()):
            if name not in got:
                failed.append(GateFailure(
                    "TRUTH_GATE", math.inf, label,
                    f"point {point}: {name} has a true value and stanli gave "
                    f"no value for it, allowed {allowed}"))
                continue
            x = got[name]
            ulps = truth_ulps(x, stored["value"], stored["scale"])
            floor = float(stored["scale"]) if output_kind(name) == "grad" else 0.0
            c = cmdstan_values.get(name) if cmdstan_values is not None else None
            res = hp_contract.check(x, stored["value"], A=0.0, floor=floor,
                                    cmdstan=c)
            if res["verdict"] in ("pass", "cmdstan"):
                continue
            if measured is not None:
                measured[label] = max(measured.get(label, 0.0), ulps)
            if ulps <= allowed:
                continue
            detail = (f"ratio {res['ratio']:.1f} > k={hp_contract.K}"
                      if "ratio" in res else res.get("reason", res["verdict"]))
            if "cmdstan_err" in res:
                detail += (f", |y-t|={res['err']:.2e} > |c-t|="
                           f"{res['cmdstan_err']:.2e}")
            failed.append(GateFailure(
                "TRUTH_GATE", ulps, label,
                f"point {point}: {name} (stanli {x!r}, true value "
                f"{stored['value'][:22]}) failed default contract ({detail}; "
                f"{ulps:.1f} scaled ULP from true value, ledger bound "
                f"{allowed})"))
    return failed


def truth_excused(truth, point, got, platform=None, cmdstan_values=None):
    """{value label: distance from its true value} for the values at
    `point` that may miss the 1e-9 limit against CmdStan.

    A value may when its own entry (not a kind entry) stores its true value
    and either the entry's bound on `platform` is at most DEFAULT_ULP_BOUND
    and stanli is within that bound of the true value here, or the value
    passes the default contract (with A = 0) against the true value: within
    k=20 * U * max(|t|, F) of it, or no farther from it than CmdStan is. A
    value that the contract passes only because it is within 10 ULP of CmdStan is not excused.
    """
    out = {}
    for label, entry in (truth or {}).items():
        allowed = truth_bound(entry, platform)
        stored = entry["points"].get(str(point), {}).get(label)
        if label in KIND_ENTRIES or stored is None or label not in got:
            continue
        ulps = truth_ulps(got[label], stored["value"], stored["scale"])
        if allowed <= DEFAULT_ULP_BOUND and ulps <= allowed:
            out[label] = ulps
            continue
        floor = (float(stored["scale"]) if output_kind(label) == "grad"
                 else 0.0)
        c = cmdstan_values.get(label) if cmdstan_values is not None else None
        res = hp_contract.check(got[label], stored["value"], A=0.0,
                                floor=floor, cmdstan=c)
        if res["verdict"] == "pass" or (
                res["verdict"] == "cmdstan"
                and res.get("reason") != "cmdstan_ulps"
                and "cmdstan_err" in res
                and res["err"] <= res["cmdstan_err"]):
            out[label] = ulps
    return out


def excuse_by_truth(model, point, ref, got, labels, excused, max_rel, floor,
                    notes):
    """`got` with each value of `excused` that misses max_rel against `ref`
    set to CmdStan's, for the scaled-error gate, and a note for each one.
    labels gives each position's value label."""
    scored = list(got)
    for i, (a, b) in enumerate(zip(ref, got)):
        label = labels[i]
        rel = pair_dev(a, b, floor)[0]
        if label in excused and rel >= max_rel:
            scored[i] = a
            if notes is not None:
                notes.append(
                    f"TRUE VALUE EXCUSES {model} point {point}: {label} "
                    f"(stanli {b!r}, CmdStan {a!r}) is {rel:.2e} from CmdStan "
                    f"({scaled_ulp(a, b, abs(a))} ULP of its own size), over "
                    f"{max_rel:.0e}, and {excused[label]:.1f} scaled ULP from "
                    f"its true value")
    return scored


def truth_problems(ledger):
    """Why the "true_values" of a ledger are malformed, if they are."""
    problems = []
    for corpus, models in ledger.get("true_values", {}).items():
        for model, entries in models.items():
            for label, entry in entries.items():
                where = f"true_values {corpus} {model} {label}"
                if not isinstance(entry, dict) or not (
                        TRUTH_KEYS <= set(entry)
                        <= TRUTH_KEYS | TRUTH_OPTIONAL_KEYS):
                    problems.append(f"{where} needs "
                                    f"{', '.join(sorted(TRUTH_KEYS))}, and "
                                    f"may have "
                                    f"{', '.join(sorted(TRUTH_OPTIONAL_KEYS))}")
                    continue
                problems += [f"{where} {why}" for why in
                             platform_bound_problems(entry.get("platform_bounds"))]
                bound = entry["bound"]
                if isinstance(bound, bool) or not isinstance(bound, int) \
                        or bound < 0:
                    problems.append(f"{where} needs a bound that is an "
                                    f"integer of 0 or more")
                want = "fd" if entry_kind(label) == "grad" else "direct"
                if entry["method"] != want:
                    problems.append(f"{where} needs method {want!r}")
                points = entry["points"]
                if not (isinstance(points, dict) and points
                        and set(points) <= {str(p) for p in POINTS}):
                    problems.append(f"{where} needs points among "
                                    f"{', '.join(map(str, POINTS))}")
                    continue
                for point, values in points.items():
                    if not (isinstance(values, dict) and values):
                        problems.append(f"{where} point {point} has no values")
                        continue
                    for name, stored in values.items():
                        if not (name == label or (label in KIND_ENTRIES
                                                  and output_kind(name) == label)):
                            problems.append(f"{where} point {point} lists "
                                            f"{name}, which {label} does not cover")
                        if not truth_value_ok(stored):
                            problems.append(f"{where} point {point} {name} needs "
                                            f"a finite decimal value and a "
                                            f"positive finite scale")
    return problems


def platform_bound_problems(bounds):
    """Why a true-value entry's platform_bounds are malformed, if they are.
    A missing one is fine."""
    if bounds is None:
        return []
    if not (isinstance(bounds, dict) and bounds):
        return ["needs platform_bounds that map platforms to bounds"]
    problems = []
    for name, bound in bounds.items():
        if name not in PLATFORMS:
            problems.append(f"has a platform bound for {name!r}, which is not "
                            f"one of {', '.join(PLATFORMS)}")
        if isinstance(bound, bool) or not isinstance(bound, int) \
                or bound <= DEFAULT_ULP_BOUND:
            problems.append(f"needs a platform bound for {name} that is an "
                            f"integer over {DEFAULT_ULP_BOUND}")
    return problems


def truth_value_ok(stored):
    if not (isinstance(stored, dict) and set(stored) == {"value", "scale"}
            and isinstance(stored["value"], str)
            and isinstance(stored["scale"], float)
            and math.isfinite(stored["scale"]) and stored["scale"] > 0):
        return False
    try:
        return hp_metrics.exact(stored["value"]) is not None
    except ArithmeticError:
        return False


def load_ulp_ledger(path=ULP_LEDGER_PATH):
    if not path.exists():
        return {"schema": ULP_LEDGER_SCHEMA, "true_values": {}}
    ledger = json.loads(path.read_text())
    if ledger.get("schema") != ULP_LEDGER_SCHEMA:
        raise SystemExit(f"{path} is schema {ledger.get('schema')!r}, "
                         f"these tools read {ULP_LEDGER_SCHEMA}")
    if set(ledger) - {"schema", "true_values"}:
        raise SystemExit(f"{path} has keys other than schema and true_values")
    ledger.setdefault("true_values", {})
    problems = truth_problems(ledger)
    if problems:
        raise SystemExit(f"{path}: " + "; ".join(problems[:5]))
    return ledger


def run_check(cmd, timeout=None):
    """(process, CheckStatus) for one stanli_check run.

    The status file holds what the run found out beyond the values on
    stdout; see tools/check_status.py.
    """
    fd, path = tempfile.mkstemp(prefix="stanli_status_", suffix=".jsonl")
    os.close(fd)
    # A crash can tear stdout in the middle of a UTF-8 character too.
    kwargs = {"capture_output": True, "text": True, "encoding": "utf-8",
              "errors": "replace", "cwd": REPO, "timeout": timeout}
    try:
        proc = subprocess.run([str(a) for a in cmd] + ["--status-json", path],
                              **kwargs)
        return proc, check_status.read(path)
    finally:
        pathlib.Path(path).unlink(missing_ok=True)


# STANLI_VERIFY_SINGLE_POINT=1 runs every point in a stanli_check process
# of its own, as the replay did before batch_points, to time or bisect it.
SINGLE_POINT_ENV = "STANLI_VERIFY_SINGLE_POINT"


def batch_points(stan, dj, check_bin, wanted, timeout, args=(), no_wa=False):
    """{point: (process, CheckStatus)} from ONE `stanli_check --points` run.

    wanted maps each point to the reference recorded there, and args and
    no_wa are as in check_point. The model is compiled once instead of
    once per point, which is most of the cost of a replay. Each result
    reads exactly as a separate `--point k` run of the same command would:

      * stdout is what the run printed before any point (the model's
        transformed data prints, check_status.prelude), then point k's
        block, without the WANAMES/WAVALS lines when that point would not
        have asked for them (--wa-values goes on the run when any point
        needs it, and only changes what is printed);
      * the status holds the compile record and point k's record;
      * stderr is empty and the exit status 0. Neither can be attributed
        to one point, which is why only a point that check_point would
        pass without reading them is answered here (batch_settles).

    A point missing from the result runs alone through check_point, which
    is what keeps a failure's detail -- its exit status, signal and last
    line of stderr -- the same as before. A run that times out, exits
    nonzero, failed to compile, or left a status file it cannot read is
    not trusted at all: every point runs alone, and so is one whose status
    file holds a torn record. Neither is a run whose
    framing is in doubt (check_status.strict_points: a model print that
    reads as `POINT k`, a block that does not end with its result), or
    one where a block's result line and the point's status record
    disagree about whether evaluation threw. The run gets the per-point
    timeout, since it does all that any one point's run does and more, so
    a point that would time out alone cannot pass here.
    """
    want_wa = {k: "values" in pt and not no_wa for k, pt in wanted.items()}
    points = list(wanted)
    cmd = ([str(check_bin), str(stan), str(dj),
            "--points", ",".join(str(k) for k in points)]
           + [str(a) for a in args]
           + (["--wa-values"] if any(want_wa.values()) else []))
    try:
        proc, status = run_check(cmd, timeout)
    except (subprocess.TimeoutExpired, ValueError, KeyError, TypeError):
        # ValueError covers json.JSONDecodeError: a status file that a
        # crash tore anywhere but at its last line.
        return {}
    blocks = check_status.strict_points(proc.stdout, points)
    if (proc.returncode != 0 or status.torn
            or not (status.compile or {}).get("ok")
            or blocks is None or set(status.points) != set(points)):
        return {}
    kinds = {k: parse_status(text)[:1] for k, text in blocks.items()}
    if any((kinds[k] == ["OK"]) != (status.points[k].get("ok") is True)
           for k in points):
        return {}
    ran, head = {}, check_status.prelude(proc.stdout)
    for k in points:
        text = blocks[k]
        if not want_wa[k]:
            text = "".join(line for line in check_status.lines(
                               text, keepends=True)
                           if not line.startswith(("WANAMES", "WAVALS")))
        single = subprocess.CompletedProcess(cmd, 0, head + text, "")
        if batch_settles(wanted[k], kinds[k]):
            ran[k] = (single, check_status.CheckStatus(
                compile=status.compile, points={k: status.points[k]}))
    return ran


def batch_settles(pt, kind):
    """Can check_point score this point from its batch block alone, given
    the first field of the block's result line? Yes for an OK line, and
    for a rejection where the reference records one; any other result
    fails the point, and its detail needs the process of a run of its
    own."""
    return kind == ["OK"] or (kind == ["EVAL_FAIL"] and "values" not in pt)


def corpus_models(pdb, wanted=(), contains="", excluded=()):
    """Unique shared-corpus (model, data-name) pairs."""
    wanted, excluded = set(wanted), set(excluded)
    for model, case in corpus_cases(pdb, include_language=True).items():
        if (model in excluded or (wanted and model not in wanted)
                or (contains and contains not in model)):
            continue
        yield model, case.metadata.get("data_name")


def corpus_input(pdb, tmp, model, data_name):
    stan, data = model_files(model, {"data": data_name}, pdb, tmp)
    return (stan, data) if stan.exists() and data.exists() else None


def cmdstan_header(cmdstan, work, stan, data):
    """One CmdStan CSV header, less the seven sampler columns."""
    local = work / stan.name
    local.write_bytes(stan.read_bytes())
    exe = work / stan.stem
    built = subprocess.run(["make", str(exe), f"STANC={toolchain.PINNED_STANC}"],
                           cwd=cmdstan,
                           capture_output=True, text=True)
    if built.returncode != 0:
        lines = built.stderr.strip().splitlines()
        return None, "build failed: " + (lines[-1][:120] if lines else "")
    csv = work / f"{stan.stem}.csv"
    run = subprocess.run(
        [str(exe), "sample", "num_warmup=2", "num_samples=1", "data",
         f"file={data}", "output", f"file={csv}"],
        cwd=work, capture_output=True, text=True)
    if not csv.exists():
        return None, "run failed: " + (run.stdout + run.stderr).strip()[-160:]
    for line in csv.read_text().splitlines():
        if line and not line.startswith("#"):
            return line.split(",")[N_SAMPLER_COLS:], ""
    return None, "no header in csv"


def check_wa_headers(pdb, check_bin, cmdstan, models, excluded=()):
    """Compare write_array columns with a live CmdStan, model by model."""
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="stanli_hdr_"))
    ok, bad, skipped = [], [], []
    selected = list(corpus_models(pdb, models, excluded=excluded))
    if not selected:
        print("no corpus models selected", file=sys.stderr)
        return 2
    runnable = 0
    for model, data_name in selected:
        inputs = corpus_input(pdb, tmp, model, data_name)
        if inputs is None:
            continue
        runnable += 1
        stan, data = inputs
        ours, status = run_check([check_bin, stan, data, "--columns"])
        if ours.returncode != 0:
            skipped.append((model, ours.stdout.strip()[:110]))
            continue
        if status.compile is None:
            skipped.append((model, "stanli_check wrote no status record"))
            continue
        work = tmp / model
        work.mkdir()
        theirs, why = cmdstan_header(cmdstan, work, stan, data)
        if theirs is None:
            skipped.append((model, why))
            continue
        got = ours.stdout.strip().split(",")
        truncated = status.write_array().get("truncated") is not None
        ref = theirs[:len(got)] if truncated else theirs
        if got == ref:
            ok.append((model, len(got), truncated))
        else:
            first = next((i for i in range(max(len(got), len(ref)))
                          if i >= len(got) or i >= len(ref) or got[i] != ref[i]),
                         0)
            bad.append((model, len(got), len(ref), first,
                        got[first:first + 4], ref[first:first + 4]))
    print(f"\n== {len(ok)} match, {len(bad)} differ, {len(skipped)} skipped ==")
    for model, n, truncated in ok:
        print(f"  MATCH   {model:44s} {n:6d} cols"
              + ("  (prefix)" if truncated else ""))
    for model, no, nr, first, got, ref in bad:
        print(f"  DIFFER  {model:44s} ours {no} cols, cmdstan {nr}; "
              f"first difference at {first}\n      ours    {got}\n      cmdstan {ref}")
    for model, why in skipped:
        print(f"  skip    {model:44s} {why}")
    if runnable == 0 or not (ok or bad):
        print("no selected model was checked", file=sys.stderr)
        return 2
    return 1 if bad else 0


def fail_detail(proc, got):
    """Why a stanli_check run did not print OK.

    Say HOW it died, not just that it did: a negative returncode is a
    signal (ldaK5's 49 GB compile came back as a bare RUN_FAIL because
    the OOM killer leaves no stdout).
    """
    detail = " ".join(got[:3])
    if not detail:
        detail = (f"killed by signal {-proc.returncode}"
                  if proc.returncode < 0
                  else f"exit {proc.returncode}, no output")
    err = proc.stderr.strip().splitlines()
    if err:
        detail += " | " + err[-1][:120]
    return detail


def crash_detail(proc, status, record):
    """How a stanli_check --point run crashed, or "" when it did not, read
    from its exit status and status file alone. See check_point."""
    if proc.returncode < 0:
        detail = f"killed by signal {-proc.returncode}"
    elif status.torn:
        detail = f"exit {proc.returncode} with a torn status record"
    elif (proc.returncode != 0 and record is None
          and (status.compile or {}).get("ok") is not False):
        detail = f"exit {proc.returncode} with no point record"
    else:
        return ""
    err = proc.stderr.strip().splitlines()
    return detail + (" | " + err[-1][:120] if err else "")


def probe_point(model, stan, dj, check_bin, point, timeout, opts=None):
    """Evaluate a point with no recorded reference. (status, detail).

    No CmdStan values means no parity check, so the bar here is only what
    the run can be held to on its own evidence:

      * It must not crash. A signal, a torn status file, or a nonzero
        exit with no point record (crash_detail, as in check_point) is a
        hard failure, whatever stdout printed before it. This is the whole reason the extra points are run: a
        SIGSEGV is not a numerical disagreement anyone needs a reference
        to adjudicate.
      * A clean rejection passes. stanli_check prints EVAL_FAIL only when
        evaluation THREW, which is how a model outside its declared
        support at this point reports itself (an ODE solution dipping
        below a lower bound, say). CmdStan's ref_driver throws in the
        same place, and the recorder counts both engines refusing a point
        as agreement rather than a stanli failure -- REJECTED_BOTH in
        verify_sample.py. Only one engine is present here, so the
        rejection is accepted, not confirmed.
      * An lp of -inf passes for the same reason: a zero density is a
        value both engines produce and agree on (bernoulli_lccdf(1|theta)
        is log(0) by definition, and stanli_check deliberately prints
        nonfinite values rather than refusing them so the two drivers
        stay comparable). +inf or NaN does not pass -- no reference in
        the corpus was recorded that way, and a NaN lp is exactly what an
        unwritten register reads as.
      * A finite lp must come with finite gradients. lp finite next to a
        nonfinite gradient is the shape a dropped tape link takes, and
        spotting it needs no reference. NONFINITE_GRAD_OK and QUARANTINED
        carry the (model, point) pairs excused from this, each with the
        CmdStan run that settled it.

    Every point of every model is referenced today, so this runs only for
    a quarantined point or a reference file with a gap in it.

    COMPILE_FAIL is a failure here rather than a rejection: compiling does
    not depend on the evaluation point, so a model that compiled at its
    recorded point must compile at every other one.
    """
    try:
        proc, status = run_check(
            [str(check_bin), str(stan), str(dj), "--point", str(point)]
            + (list(opts.args) if opts else []), timeout)
    except subprocess.TimeoutExpired:
        return ("POINT_TIMEOUT", "")
    # A crash is decided before stdout is read, exactly as in check_point:
    # a model's print can spell a result line.
    record = status.points.get(point)
    crash = crash_detail(proc, status, record)
    if crash:
        return ("CRASH", crash)
    got = parse_status(proc.stdout)
    if (record is not None and record.get("ok") is False
            and got[:1] != ["EVAL_FAIL"]):
        # The status record says evaluation threw, whatever stdout says.
        got = ["EVAL_FAIL"]
    kind = got[0] if got else ""
    if kind == "EVAL_FAIL":
        return ("OK", "")
    if kind != "OK":
        return ("POINT_COMPILE_FAIL" if kind == "COMPILE_FAIL" else "CRASH",
                fail_detail(proc, got))
    lp = float(got[1])
    if math.isnan(lp) or lp == math.inf:
        return ("POINT_NONFINITE_LP", f"lp {got[1]}")
    if lp == -math.inf:
        return ("OK", "")
    bad = sum(1 for x in got[2:] if not math.isfinite(float(x)))
    excused = ((model, point) in NONFINITE_GRAD_OK
               or (model, point) in QUARANTINED)
    if bad and not excused:
        return ("POINT_NONFINITE_GRAD",
                f"lp {got[1]} but {bad}/{len(got) - 2} gradients nonfinite")
    return ("OK", "")


def worst_pair(rv, gv, floor=1.0):
    """(worst relative deviation, worst ULP distance) over paired values."""
    worst, worst_ulp = 0.0, 0
    for a, b in zip(rv, gv):
        rel, ulp = pair_dev(a, b, floor)
        worst = max(worst, rel)
        worst_ulp = max(worst_ulp, ulp)
    return worst, worst_ulp


WA_MAX_REL = 1e-9


def density_interpreted(status):
    """Does anything but the write_array section run through the
    interpreter? A fallback that the section names as its own truncation
    belongs to it; any other one counts against the log density."""
    own = status.write_array().get("truncated")
    return any(note != own
               for note in (status.compile or {}).get("interpreter_fallbacks", []))


def score_density_values(model, point, rv, gv, floor, opts, floored, notes,
                         truth, truth_measured, truth_platform, failed,
                         max_rel):
    """Score density lp + gradient values for one point.

    Returns (status, worst, worst_ulp, where_or_detail).
    """
    labels = {("lp" if i == 0 else f"grad[{i}]"): (a, b)
              for i, (a, b) in enumerate(zip(rv, gv))}
    if truth:
        density_truth = {label: entry for label, entry in truth.items()
                         if entry_kind(label) != "wa"}
        got_density = {label: b for label, (_, b) in labels.items()}
        cmdstan_density = {label: a for label, (a, _) in labels.items()}
        failed += default_truth_gate(density_truth, point, got_density,
                                     truth_measured, truth_platform,
                                     cmdstan_density)
    # The scaled-error gate reads `scored`, in which the values that have
    # their own floor (floored_outputs) are set to CmdStan's after being
    # held to that floor here. Every ULP count still reads gv.
    scored = gv
    if floored:
        kept = [i for i in floored.indices if i < len(rv)]
        fworst = max([pair_dev(rv[i], gv[i])[0] for i in kept] or [0.0])
        for i in kept:
            dev = pair_dev(rv[i], gv[i])[0]
            if dev >= floored.gate_of(i):
                return ("GATE", dev, 0,
                        f"point {point}: {dev:.2e} at "
                        f"{density_label(i, opts)}, allowed "
                        f"{floored.gate_of(i):.1e} ({floored.reason})")
        if fworst >= WA_MAX_REL and notes is not None:
            lp_gate = (f", lp {floored.lp_gate:.1e}" if floored.lp_gate
                       else "")
            lp_gate += "".join(f", {density_label(i, opts)} {limit:.1e}"
                               for i, limit in sorted(floored.limits.items()))
            notes.append(f"FLOORED {model} point {point}: {fworst:.2e} over "
                         f"{len(kept)} values allowed {floored.gate:.1e}"
                         f"{lp_gate} ({floored.reason})")
        scored = [rv[i] if i in floored.indices else v for i, v in enumerate(gv)]
    excused = truth_excused(truth, point,
                            {label: b for label, (_, b) in labels.items()},
                            truth_platform,
                            cmdstan_values={label: a for label, (a, _) in labels.items()})
    if excused:
        scored = excuse_by_truth(model, point, rv, scored, list(labels),
                                 excused, max_rel, floor, notes)
    worst, worst_ulp = worst_pair(rv, scored, floor)[0], worst_pair(rv, gv, floor)[1]
    where = (worst_values(rv, scored, floor,
                          lambda i: density_label(i, opts))[0],
             worst_values(rv, gv, floor,
                          lambda i: density_label(i, opts))[1])
    return ("OK", worst, worst_ulp, where)


def check_point(model, stan, dj, check_bin, point, pt, timeout, no_wa,
                strict=False, opts=None, floored=None,
                notes=None, wa_gap=False, truth=None, truth_measured=None,
                failed=None, truth_platform=None, max_rel=WA_MAX_REL,
                lp_info=None, ran=None):
    """Replay one recorded point. (status, worst, worst_ulp, n, detail).

    ran, when given, is the (process, CheckStatus) of this point from
    batch_points, scored instead of running stanli_check again.

    The values that fail the true-value gate, or an INDEPENDENT_VALUES
    check, do not stop the replay of the point. Each one is added to the
    list `failed` as a GateFailure, and the point goes on to its other
    checks.

    truth, when given, is the model's entries in the ledger's true_values.
    Their values are held to the true value (default_truth_gate), with the
    bounds of truth_platform, and truth_measured keeps their distances from
    it. A value that truth_excused names is kept out of the worst deviation
    when it misses max_rel, and a note says so.

    strict (the reference's own "strict", or Replay.strict) makes a
    nonfinite lp, gradient or write_array value a failure even when CmdStan
    agrees.

    wa_gap (a WRITE_ARRAY gap, replayed with no_wa) lets the write_array
    section run through the interpreter, and nothing else
    (density_interpreted).

    floored (a Floored) holds some lp/gradient values to their own
    scaled-error gate, and keeps them out of the worst deviation that the
    caller gates; a nonzero deviation there is added to notes.

    A point whose entry has no `values` is one CmdStan itself refuses (it
    threw, or answered with a row of nan, which is how a unit_vector at
    the origin reports itself). The reference records the refusal, and
    stanli has to refuse it too, in either of the two spellings the
    recorder reads as one: EVAL_FAIL, which stanli_check prints when
    evaluation threw, or an OK line whose values are all nan. Accepting a
    point CmdStan rejects is a real disagreement, not a free pass -- it is
    the same asymmetry as one engine throwing, read from the other side.

    On a passing point, detail names the values with the worst scaled
    error and the worst ULP distance, for the gate replay_model applies.
    """
    cmd = [str(check_bin), str(stan), str(dj), "--point", str(point)]
    if opts:
        cmd += list(opts.args)
    want_wa = "values" in pt and not no_wa
    if want_wa:
        cmd.append("--wa-values")
    if ran is not None:
        proc, status = ran
    else:
        try:
            proc, status = run_check(cmd, timeout)
        except subprocess.TimeoutExpired:
            return ("TIMEOUT", 0.0, 0, 0, f"point {point}")
    record = status.points.get(point)
    # A crash first, decided without reading stdout: a model's print can
    # spell any result line, and a run that died after printing one has no
    # result at all. stanli_check exits 0 after an OK line, and writes the
    # point record before it exits 1 after EVAL_FAIL, so a nonzero exit
    # with no point record is a crash unless compilation failed.
    crash = crash_detail(proc, status, record)
    if crash:
        return ("CRASH", 0.0, 0, 0, f"point {point}: {crash}")
    got = parse_status(proc.stdout)
    if (record is not None and record.get("ok") is False
            and got[:1] != ["EVAL_FAIL"]):
        # Evaluation threw, whatever stdout seems to say: the status record
        # is structured, and a line of the message (or of an older
        # stanli_check that printed it unjoined) could read as a result,
        # OK or COMPILE_FAIL alike.
        got = ["EVAL_FAIL"] + check_status.one_line(
            record.get("message", "")).split()
    kind = got[0] if got else ""
    if "values" not in pt:
        if kind == "EVAL_FAIL":
            return ("OK", 0.0, 0, 0, "")
        if kind == "OK":
            if not accepted(got):
                return ("OK", 0.0, 0, 0, "")
            return ("POINT_NOT_REJECTED", 0.0, 0, 0,
                    f"point {point}: CmdStan rejects it, stanli returned "
                    f"lp {got[1]}")
        # Refusing for the wrong reason is not agreement: COMPILE_FAIL
        # says the model never ran, and a crash says nothing at all.
        return ("POINT_COMPILE_FAIL" if kind == "COMPILE_FAIL" else "CRASH",
                0.0, 0, 0, f"point {point}: {fail_detail(proc, got)}")
    if kind != "OK":
        # A death with nothing to say (a signal, or a nonzero exit and no
        # machine-readable line) is reported as a crash even here, where a
        # reference exists: "stanli disagrees with CmdStan" and "stanli
        # segfaulted" are different bugs and reading the first one for the
        # second is how reductions_allowed stayed green for a month.
        crashed = proc.returncode < 0 or not got
        return ("CRASH" if crashed else "RUN_FAIL", 0.0, 0, 0,
                f"point {point}: {fail_detail(proc, got)}")
    if status.compile is None:
        return ("CRASH", 0.0, 0, 0,
                f"point {point}: stanli_check wrote no status record")
    expected = opts.interpreted if opts else model in CORPUS_INTERPRETED
    interpreted = density_interpreted(status) if wa_gap else status.interpreted
    if interpreted != expected:
        parts = (status.compile["interpreter_fallbacks"]
                 or ["write_array section"])
        return ("INTERPRETER", 0.0, 0, 0,
                f"point {point}: " + (f"runs through the MIR interpreter: "
                                      f"{', '.join(parts)[:200]}"
                                      if not expected
                                      else "expected the MIR interpreter"))
    rv = [float(x) for x in pt["values"]]
    gv = [float(x) for x in got[1:]]
    if len(rv) != len(gv):
        return ("SHAPE_FAIL", 0.0, 0, 0,
                f"point {point}: {len(rv)} vs {len(gv)}")
    if strict and not all(math.isfinite(x) for x in rv + gv):
        return ("NONFINITE", 0.0, 0, 0, f"point {point}: lp/gradient is nonfinite")
    floor = opts.scale_floor if opts else 1.0
    d_status, worst, worst_ulp, where = score_density_values(
        model, point, rv, gv, floor, opts, floored, notes,
        truth, truth_measured, truth_platform, failed, max_rel)
    if d_status != "OK":
        return (d_status, worst, worst_ulp, len(rv), where)
    non_density_start = len(failed)
    for i, expected in (opts.independent if opts else {}).items():
        label = density_label(i, opts)
        wa = parse_wa(proc.stdout)
        want = expected([float(x) for x in wa[1]]) if wa else None
        apart = (math.inf if want is None or not math.isfinite(want)
                 else scaled_ulp(want, gv[i], 0))
        if apart > 2:
            failed.append(GateFailure(
                "ULP_GATE", apart, label,
                f"point {point}: {label} {gv[i]!r} is not within 2 ULP "
                f"of {want!r}, the value computed from the outputs"))
    n = len(rv)
    if want_wa:
        # The write_array reference: column names must match exactly, and
        # the values (constrained parameters, transformed parameters and
        # generated quantities at the same point) share the model's gate.
        #
        # A row is demanded even where the reference holds none. The
        # recorder drops the `wa` block whenever the two engines disagreed
        # about it, stanli's included, so a model whose write_array fails
        # outright records no reference and used to be replayed as if it
        # had no section at all. Every model has a row: the constrained
        # parameters are one.
        wa = parse_wa(proc.stdout)
        if wa is None:
            return ("WA_FAIL", worst, worst_ulp, n,
                    f"point {point}: no or failed write_array output")
        if truth:
            # CmdStan's row, when its columns are stanli's, supplies the
            # CmdStan term c in default_truth_gate.
            wa_truth = {label: entry for label, entry in truth.items()
                        if entry_kind(label) == "wa"}
            got_wa = {f"wa {c}": float(x) for c, x in
                      zip(wa[0].split(","), wa[1])}
            cmdstan_wa = None
            if ("wa" in pt and wa[0] == pt["wa"]["names"]
                    and len(wa[1]) == len(pt["wa"]["values"])):
                cols = wa[0].split(",")
                ref_vals = [float(x) for x in pt["wa"]["values"]]
                cmdstan_wa = {f"wa {c}": v for c, v in zip(cols, ref_vals)}
            failed += default_truth_gate(wa_truth, point, got_wa,
                                         truth_measured, truth_platform,
                                         cmdstan_wa)
        if "wa" not in pt:
            if lp_info is not None:
                lp_info.update(
                    has_propto=status.has_propto,
                    rv=rv,
                    gv=gv,
                    floor=floor,
                    n=n,
                    non_density_failed=list(failed[non_density_start:]),
                )
            return ("OK", worst, worst_ulp, n, where)
        names, vals = wa
        if names != pt["wa"]["names"]:
            return ("WA_NAMES_FAIL", worst, worst_ulp, n,
                    f"point {point}: got {names[:60]} "
                    f"want {pt['wa']['names'][:60]}")
        wref = [float(x) for x in pt["wa"]["values"]]
        wgot = [float(x) for x in vals]
        if len(wref) != len(wgot):
            return ("WA_SHAPE_FAIL", worst, worst_ulp, n,
                    f"point {point}: {len(wref)} vs {len(wgot)}")
        if strict and not all(math.isfinite(x) for x in wref + wgot):
            return ("WA_NONFINITE", worst, worst_ulp, n,
                    f"point {point}: write_array is nonfinite")
        columns = names.split(",")
        wscored = wgot
        excused = truth_excused(truth, point,
                                {f"wa {c}": b for c, b in zip(columns, wgot)},
                                truth_platform,
                                cmdstan_values={f"wa {c}": a for c, a in zip(columns, wref)})
        if excused:
            wscored = excuse_by_truth(model, point, wref, wgot,
                                      [f"wa {c}" for c in columns], excused,
                                      max_rel, floor, notes)
        wworst, wulp = worst_pair(wref, wscored, floor)[0], worst_pair(wref, wgot, floor)[1]
        n += len(wref)
        wwhere = (worst_values(wref, wscored, floor,
                               lambda i: column_label(columns[i], opts))[0],
                  worst_values(wref, wgot, floor,
                               lambda i: column_label(columns[i], opts))[1])
        where = tuple(b if dev > a_dev else a for a, b, a_dev, dev in
                      zip(where, wwhere, (worst, worst_ulp), (wworst, wulp)))
        worst, worst_ulp = max(worst, wworst), max(worst_ulp, wulp)
        if lp_info is not None:
            lp_info["wa"] = (wworst, wulp, wwhere)
    if lp_info is not None:
        lp_info.update(
            has_propto=status.has_propto,
            rv=rv,
            gv=gv,
            floor=floor,
            n=n,
            non_density_failed=list(failed[non_density_start:]),
        )
    return ("OK", worst, worst_ulp, n, where)


def density_label(index, opts):
    if index == 0:
        return "lp"
    labels = opts.grad_labels if opts else ()
    return f"grad[{index}]" + (f" {labels[index - 1]}" if index <= len(labels) else "")


def column_label(name, opts):
    case = opts.column_labels.get(name) if opts else None
    return name + (f" {case}" if case else "")


def worst_values(rv, gv, floor, label):
    """The values with the worst scaled error and worst ULP, each named
    and shown on both sides, so a failure on a platform nobody can run
    locally carries the numbers needed to diagnose it."""
    devs = [(pair_dev(a, b, floor), i) for i, (a, b) in enumerate(zip(rv, gv))]
    if not devs:
        return ("", "")
    rel = max(devs, key=lambda d: d[0][0])[1]
    ulp = max(devs, key=lambda d: d[0][1])[1]
    show = lambda i: f"{label(i)} (stanli {gv[i]!r}, CmdStan {rv[i]!r})"
    return (show(rel), show(ulp))


def check_model(model, ref, pdb, check_bin, tmp, timeout, max_rel,
                no_wa=False, opts=None, truth=None,
                truth_measured=None, truth_platform=None):
    """Replay one model, under whatever KNOWN_GAPS says about it.

    A WRITE_ARRAY gap replays lp and the gradient first, without the
    write_array, and any failure there is the model's result.
    """
    args = (model, ref, pdb, check_bin, tmp, timeout, max_rel)
    rest = (opts,)
    held = {"truth": truth, "truth_measured": truth_measured,
            "truth_platform": truth_platform}
    gap = KNOWN_GAPS.get(model)
    density = None
    if gap is not None and gap.excuses == WRITE_ARRAY:
        density = replay_model(*args, True, *rest, wa_gap=True, **held)
        if density[1] != "OK":
            return density
    result = replay_model(*args, no_wa, *rest, **held)
    if gap is None:
        return result
    _, status, rel, ulp, total, _, notes = result
    notes.append(f"KNOWN GAP {model}: {gap.reason}")
    if status == "CRASH":
        return result
    if status == "OK":
        return (model, "GAP_CLOSED", rel, ulp, total,
                f"{model} matches its references now "
                f"({gap.reason}); delete it from KNOWN_GAPS", notes)
    if density is not None:
        return density[:6] + (density[6] + notes,)
    return (model, "OK", 0.0, 0, total, "", notes)


def replay_model(model, ref, pdb, check_bin, tmp, timeout, max_rel,
                 no_wa=False, opts=None, wa_gap=False,
                 truth=None, truth_measured=None, truth_platform=None):
    """Replay every point of one model.

    wa_gap, truth, truth_measured and truth_platform are as in check_point,
    over all points.

    A value that fails the true-value gate or an INDEPENDENT_VALUES check
    does not stop the replay: the model fails with TRUTH_GATE if any value
    is too far from its true value, else ULP_GATE, and the detail lists
    every failing value of every point (gate_detail). Any other failure stops the replay at
    once, and its detail also lists the values that failed before it.

    Returns (model, status, max_rel, max_ulp, n_values, detail, notes).
    The deviation reported is the worst over the values held to the clean
    gate. The values that floored_outputs names are gated against their
    own floor (gate_for) and kept out of that number, so one documented
    deviation cannot become the corpus-wide "worst".

    The points run sequentially inside one pool task rather than as three
    tasks, because model_files unpacks the shared posteriordb data zip to
    one path per model and three workers writing it at once would race.
    A local corpus (opts) has its files already and runs them in parallel.
    """
    stan, dj = (opts.source, opts.data) if opts else model_files(model, ref,
                                                                 pdb, tmp)
    if not stan.exists() or not dj.exists():
        return (model, "MISSING_INPUT", 0.0, 0, 0, str(stan), [])
    for key, path in (("source_sha256", stan), ("data_sha256", dj)):
        if key in ref and ref[key] != source_digest(path):
            return (model, "INPUT_HASH_FAIL", 0.0, 0, 0, key, [])
    if model in BRMS_FIXTURES and not recording_platform(ref):
        return (model, "REFERENCE_INCOMPLETE", 0.0, 0, 0,
                "brms fixtures require recording platform provenance", [])
    if (ref.get("seed", 1234), ref.get("chain", 0)) != (1234, 0):
        return (model, "REFERENCE_INCOMPLETE", 0.0, 0, 0,
                "recorded with another RNG seed or chain than stanli_check's",
                [])
    strict = ref.get("strict", False) or bool(opts and opts.strict)
    if strict:
        if set(ref.get("points", {})) != {str(p) for p in POINTS}:
            return (model, "REFERENCE_INCOMPLETE", 0.0, 0, 0,
                    "all deterministic reference points are required", [])
        for pt in ref["points"].values():
            if "values" not in pt or "wa" not in pt:
                return (model, "REFERENCE_INCOMPLETE", 0.0, 0, 0,
                        "lp/gradient and write_array references are required", [])
    worst, worst_ulp, total, notes = 0.0, 0, 0, []
    if truth_measured is None:
        truth_measured = {}
    unnamed = [p for p, pt in ref["points"].items()
               if pt.get("status") == "MISMATCH" and model not in MISMATCH_OUTPUTS]
    if unnamed:
        return (model, "REFERENCE_INCOMPLETE", 0.0, 0, 0,
                f"points {', '.join(unnamed)} are recorded MISMATCH; name the "
                f"values that disagree in MISMATCH_OUTPUTS", [])
    floored = {int(p): floored_outputs(model, pt, max_rel)
               for p, pt in ref["points"].items()}
    point_failed = {point: [] for point in POINTS}
    failures = []
    over_gate = None
    point_lp = {point: {} for point in POINTS}

    def stop(status, detail):
        if over_gate is not None and status != "GATE":
            detail += "\n    " + over_gate[2]
        if failures:
            detail += "\n    " + gate_detail(failures)
        return (model, status, worst, worst_ulp, total, detail, notes)

    # Every referenced point is evaluated by one stanli_check run, which
    # compiles the model once (batch_points). A point that run cannot
    # settle runs alone below, exactly as it did before batching.
    referenced = {point: ref["points"][str(point)] for point in POINTS
                  if str(point) in ref["points"]
                  and (model, point) not in QUARANTINED}
    batched = {}
    if referenced and not os.environ.get(SINGLE_POINT_ENV, "").strip("0"):
        batched = batch_points(stan, dj, check_bin, referenced, timeout,
                               opts.args if opts else (), no_wa)
    done = {}
    if opts:
        # One dict per point: the workers would race on a shared one.
        point_truth = {point: {} for point in POINTS}
        with concurrent.futures.ThreadPoolExecutor(len(POINTS)) as pool:
            done = {point: pool.submit(
                        check_point, model, stan, dj, check_bin, point,
                        pt, timeout, no_wa, strict,
                        opts, floored=floored[point], notes=notes,
                        wa_gap=wa_gap, truth=truth,
                        truth_measured=point_truth[point],
                        failed=point_failed[point],
                        truth_platform=truth_platform, max_rel=max_rel,
                        lp_info=point_lp[point], ran=batched.get(point))
                    for point, pt in referenced.items()}
    for point in POINTS:
        pt = ref["points"].get(str(point))
        if (model, point) in QUARANTINED:
            # The reference is recorded and is not enforced: stanli is
            # known to disagree here. Say so on every run -- a quarantine
            # nobody sees is an exception that outlives its bug -- and
            # hold the point to what a point with no reference is held to,
            # so a crash here still fails.
            notes.append(f"QUARANTINE {model} point {point}: "
                         f"{QUARANTINED[(model, point)]}")
            status, detail = probe_point(model, stan, dj, check_bin, point,
                                         timeout, opts)
            if status != "OK":
                return stop(status, f"point {point}: {detail}")
            continue
        if pt is None:
            status, detail = probe_point(model, stan, dj, check_bin, point,
                                         timeout, opts)
            if status != "OK":
                return stop(status, f"point {point}: {detail}")
            notes.append(f"UNREFERENCED {model} point {point}: ran clean, "
                         f"but nothing compared it against CmdStan")
            continue
        if point in done:
            status, rel, ulp, n, detail = done[point].result()
            for label, got in point_truth[point].items():
                truth_measured[label] = max(truth_measured.get(label, 0.0), got)
        else:
            status, rel, ulp, n, detail = check_point(
                model, stan, dj, check_bin, point, pt, timeout, no_wa, strict,
                opts, floored=floored[point], notes=notes,
                wa_gap=wa_gap, truth=truth, truth_measured=truth_measured,
                failed=point_failed[point], truth_platform=truth_platform,
                max_rel=max_rel, lp_info=point_lp[point],
                ran=batched.get(point))
        total += n
        failures += point_failed[point]
        if status != "OK":
            return stop(status, detail)
        # A point with failing values skips the checks below: the scaled
        # error of such a value would stop the replay and hide the others.
        if not point_failed[point]:
            if rel >= max_rel:
                # The other points still run, so that one replay measures
                # every value's distance from its true value.
                if over_gate is None:
                    over_gate = (rel, ulp,
                                 f"point {point}: {rel:.2e} ({ulp} ulp) "
                                 f"over {n} values, allowed {max_rel:.1e}, "
                                 f"worst at {detail[0]}")
                continue
        if floored[point] is None:
            worst, worst_ulp = max(worst, rel), max(worst_ulp, ulp)
    # Stan's log_prob<propto=true> is defined up to an additive constant
    # independent of the parameters. Only when the model MIR actually uses
    # propto (~ / _lupdf / _lupmf), verify whether ONE constant offset C
    # derived from the first finite point makes ALL evaluated points pass the
    # exact same gate (lp(p) - lp(p0) == ref_lp(p) - ref_lp(p0)).
    evaluated = [p for p in POINTS if "rv" in point_lp[p]]
    if ((over_gate is not None or failures) and evaluated
            and all(point_lp[p]["has_propto"] for p in evaluated)):
        finite_pts = [
            p for p in evaluated
            if point_lp[p]["rv"] and math.isfinite(point_lp[p]["rv"][0])
            and math.isfinite(point_lp[p]["gv"][0])
        ]
        distinct_refs = {point_lp[p]["rv"][0] for p in finite_pts}
        if len(finite_pts) >= 2 and len(distinct_refs) >= 2:
            p0 = finite_pts[0]
            ref0 = point_lp[p0]["rv"][0]
            if truth and "lp" in truth:
                pt_t = truth["lp"].get("points", {}).get(str(p0), {}).get("lp")
                if pt_t and "value" in pt_t:
                    ref0 = float(hp_metrics.exact(pt_t["value"]))
            offset = point_lp[p0]["gv"][0] - ref0
            new_worst, new_ulp = 0.0, 0
            new_failures, new_over = [], None
            new_truth = {}
            all_ok = True
            for p in evaluated:
                info = point_lp[p]
                gv_s = list(info["gv"])
                if gv_s and math.isfinite(gv_s[0]):
                    gv_s[0] = gv_s[0] - offset
                pf = []
                st, rel, ulp, where = score_density_values(
                    model, p, info["rv"], gv_s, info["floor"], opts,
                    floored[p], None, truth, new_truth, truth_platform,
                    pf, max_rel)
                pf.extend(info["non_density_failed"])
                if "wa" in info:
                    wworst, wulp, wwhere = info["wa"]
                    where = tuple(b if dev > a_dev else a for a, b, a_dev, dev in
                                  zip(where, wwhere, (rel, ulp), (wworst, wulp)))
                    rel, ulp = max(rel, wworst), max(ulp, wulp)
                if st != "OK" or pf or rel >= max_rel:
                    all_ok = False
                    break
                if floored[p] is None:
                    new_worst = max(new_worst, rel)
                    new_ulp = max(new_ulp, ulp)
            if all_ok:
                worst, worst_ulp = new_worst, new_ulp
                failures, over_gate = new_failures, new_over
                for k in [
                    k for k in truth_measured
                    if k == "lp" or k.startswith("grad[")
                ]:
                    del truth_measured[k]
                for label, got in new_truth.items():
                    truth_measured[label] = got
    if over_gate is not None:
        worst, worst_ulp = over_gate[0], over_gate[1]
        return stop("GATE", over_gate[2])
    if failures:
        return (model, gate_status(failures), worst, worst_ulp, total,
                gate_detail(failures), notes)
    return (model, "OK", worst, worst_ulp, total, "", notes)


def short_wa(msg):
    match = re.search(r"unsupported (?:function |statement function )?([\w]+)",
                      msg)
    return (f"unsupported {match[1]}" if match
            else msg.split("|")[0].strip()[:80])


def wa_coverage(status, point):
    """(row status, detail, reason or None) for one model's write_array.

    The reason is what stops the section, for the report's tally.
    """
    section = status.write_array()
    if section["section"] == "none":
        return "NO_GQ_SECTION", "", None
    truncated = section.get("truncated")
    wa = status.points.get(point, {}).get("write_array")
    if wa is None:
        return "EMPTY", truncated or "", truncated or ""
    if not wa["ok"]:
        return "EMPTY", wa["message"], wa["message"]
    note = (f", {wa['nonfinite']}/{wa['values']} nonfinite"
            if wa["nonfinite"] else "")
    if section["section"] == "interpreted":
        return "COMPLETE", f"{wa['columns']} vars (interpreted){note}", None
    if truncated is not None:
        return "TRUNCATED", truncated + note, truncated
    return "COMPLETE", f"{wa['columns']} vars{note}", None


def check_wa_coverage(pdb, check_bin, models, contains, timeout, excluded=()):
    """Probe write_array at points 0--2 and report corpus coverage."""
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="stanli_wa_"))
    rows, reasons = [], collections.Counter()
    selected = list(corpus_models(pdb, models, contains, excluded))
    if not selected:
        print("no corpus models selected", file=sys.stderr)
        return 2
    runnable = 0
    for model, data_name in selected:
        inputs = corpus_input(pdb, tmp, model, data_name)
        if inputs is None:
            continue
        runnable += 1
        stan, data = inputs
        try:
            for point in (0, 1, 2):
                proc, status = run_check([check_bin, stan, data, "--point",
                                          point], timeout)
                if status.points.get(point, {}).get("ok"):
                    break
        except subprocess.TimeoutExpired:
            rows.append((model, "TIMEOUT", ""))
            continue
        if not status.points.get(point, {}).get("ok"):
            continue
        name, detail, reason = wa_coverage(status, point)
        rows.append((model, name, detail))
        if reason is not None:
            reasons[short_wa(reason)] += 1
    counts = collections.Counter(row[1] for row in rows)
    print(f"{len(rows)} compiling models")
    for name in ("COMPLETE", "TRUNCATED", "EMPTY", "NO_GQ_SECTION",
                 "TIMEOUT"):
        if counts[name]:
            print(f"  {counts[name]:4d}  {name}")
    if reasons:
        print("\nwhat stops the rest:")
        for reason, count in reasons.most_common(30):
            print(f"  {count:4d}  {reason}")
    print("\nper model:")
    for model, status, detail in sorted(rows, key=lambda row: (row[1], row[0])):
        print(f"  {status:14s} {model:44s} {detail[:110]}")
    if runnable == 0 or not rows:
        print("no selected model was checked", file=sys.stderr)
        return 2
    return 0


def gate_for(model, pt, default):
    """The threshold for the values of this recorded point that
    floored_outputs names.

    A point recorded as MISMATCH is one whose disagreement with CmdStan is
    documented and understood (kronecker_gp: two of 438 gradients flow
    through eigenvectors of a nearly degenerate covariance). Gating those
    values at the clean threshold would fail every run; ignoring them would
    let a real regression hide behind a known deviation. Gate them above
    what they were recorded at, so they can never get much worse unnoticed.

    A point recorded with no finite deviation at all -- one side nonfinite
    where the other is not, which pair_dev scores as infinite -- gets the
    clean gate and therefore fails. There is no threshold above infinity,
    and deriving one from the recording would turn "stanli was wrong here
    when this was recorded" into "stanli may be wrong here forever". Such
    a point passes only by being fixed, or by an entry in QUARANTINED that
    someone has to write down and delete.

    4x, not 2x: an ill-conditioned eigendecomposition amplifies ISA-level
    differences, and the deviation itself moves across platforms. Measured
    for kronecker_gp point 0: 7.1e-3 on arm64 (where the reference was
    recorded), 1.71e-2 on both x86_64 runners, identical to each other.

    And the model's Mismatch.floor, where the amplification is not
    proportional to the deviation: kronecker_gp's point 2 recorded 1.05e-3
    on arm64 and measured 8.2e-3 on x86_64 -- 7.8x where point 0 moved
    2.4x -- so a pure multiplier under-gates precisely its smallest
    recorded deviations. An ILL_CONDITIONED model's gradient gets
    ILL_CONDITIONED_GATE instead.
    """
    if model in ILL_CONDITIONED:
        return max(ILL_CONDITIONED_GATE, default)
    rel = pt.get("max_rel")
    if rel is None or pt.get("status") != "MISMATCH":
        return default
    return max(rel * 4.0, MISMATCH_OUTPUTS[model].floor, default)

# The corpora CTest replays: each is a set of models, one reference archive
# in the corpus schema, and how to run and gate them. Unlike the corpus
# above they need no posteriordb checkout.
FUNCTIONS = REPO / "tests" / "function_coverage"
FIXTURES = REPO / "tests" / "fixtures"
EMPTY_DATA = FUNCTIONS / "empty.json"
SIGNATURE_MANIFESTS = (FUNCTIONS / "builtin_signatures_manifest.json",
                       FUNCTIONS / "density_signatures_manifest.json")
# A signature model's case comments, one per case block in order. Case k
# reads parameter k and writes generated_quantities_result.k.
SIGNATURE_CASE = re.compile(r"// (\S+\(\S*=>\S+)$", re.MULTILINE)

# Fixtures whose replay must run through the MIR interpreter. None do: the
# *_fallback twins once held the interpreter path to CmdStan, and their
# callbacks, with locals sized at run time, now lower to StanLIR, which
# every fixture must use.
INTERPRETED = frozenset()


def nested_rate_gradient(outputs):
    gate, rate = outputs[:2]
    return 3.96 * (2 if gate > 0 else 1) - rate


# Gradient entries that must be within 2 ULP of a value computed from the
# model's own outputs: {model: {value index: function of the write_array
# row}}. This is a check against a true value. CmdStan differs from it by
# 14 to 16 ULP in the adjoint ODE sensitivity of the combined rate gradient,
# while both callback engines agree.
INDEPENDENT_VALUES = {name: {2: nested_rate_gradient}
                      for name in ("nested_callback_contexts",
                                   "nested_callback_contexts_fallback")}


@dataclasses.dataclass(frozen=True, eq=False)
class Replay:
    """How check_point runs and gates one model of a local corpus."""
    source: pathlib.Path
    data: pathlib.Path
    args: tuple = ()
    interpreted: bool = False
    scale_floor: float = 1.0
    strict: bool = False
    grad_labels: tuple = ()
    column_labels: dict = dataclasses.field(default_factory=dict)
    independent: dict = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class Corpus:
    refs: pathlib.Path
    # A function of a work directory giving name -> (source, data, gradient
    # labels[, manifest source hash]); None takes the models from the archive.
    models: object
    mir: bool = False
    scale_floor: float = 1.0
    strict: bool = True
    case_labels: bool = False
    # A function of a model's reference giving the reference to replay
    # against, or None for the recorded one.
    reference: object = None
    # Recorded before references carried provenance; nothing ties them to
    # a pin until they are re-recorded. recorded_on is the platform that
    # recorded them.
    unpinned: bool = False
    recorded_on: str = None


def own_data(stan, suffix=".json"):
    data = stan.with_name(stan.stem + suffix)
    return data if data.exists() else EMPTY_DATA


def manifest_models(manifest, directory):
    def models(_work):
        listed = json.loads(manifest.read_text())["models"]
        return {name: (directory / f"{name}.stan",
                       own_data(directory / f"{name}.stan"),
                       tuple(entry.get("gradient", ())))
                for name, entry in listed.items()}
    return models


def signature_models(work):
    """The generated signature models, checked against their manifests."""
    sys.path.insert(0, str(REPO / "harnesses"))
    from function_signature_common import CONTEXT_DATA
    # Concurrent replays each write their own seed: Windows refuses to
    # replace a file another process has open.
    seed = work / "context_seed.json"
    seed.write_text(json.dumps(CONTEXT_DATA) + "\n")
    models = {}
    for manifest in SIGNATURE_MANIFESTS:
        for model in json.loads(manifest.read_text())["models"]:
            source = REPO / model["file"]
            models[source.stem] = (source, seed, (), model["source_sha256"])
    return models


def signature_exact_lp(ref):
    """ref with each point's log density replaced by the exact value of the
    expression that a signature model adds, rounded once.

    A signature model's lp is std_normal on the probe plus twice the sum of
    its cases, -0.5 * sum(probe^2) + 2 * sum(t), and the recording keeps the
    probe and every case value t in its write_array row. CmdStan adds the 360
    to 1,440 case values in order, so its recorded lp carries the rounding of
    that sum; the exact value of the same expression from the same recorded
    doubles does not. A point without a row, or with a nonfinite case, keeps
    CmdStan's lp."""
    points = {}
    for key, point in ref["points"].items():
        wa = point.get("wa")
        values = point.get("values")
        if wa and values:
            row = dict(zip(wa["names"].split(","), map(float, wa["values"])))
            probe = [x for n, x in row.items() if n.startswith("probe.")]
            cases = [x for n, x in row.items()
                     if n.startswith("generated_quantities_result.")]
            if all(math.isfinite(x) for x in probe + cases):
                exact = (-Fraction(1, 2) * sum(Fraction(x) ** 2 for x in probe)
                         + 2 * sum(map(Fraction, cases)))
                point = dict(point, values=[float(exact)] + list(values[1:]))
        points[key] = point
    return dict(ref, points=points)


def fixture_models(names):
    def models(_work):
        return {name: (FIXTURES / f"{name}.stan",
                       own_data(FIXTURES / f"{name}.stan"), ())
                for name in names}
    return models


def replay_models(_work):
    found = {}
    for stan in sorted((FIXTURES / "cmdstan_replay").glob("*.stan")):
        found[stan.stem] = (stan, own_data(stan, ".data.json"), ())
    stan = FIXTURES / "viewc_zero_length_whole_assignment_resize.stan"
    found[stan.stem] = (stan, EMPTY_DATA, ())
    return found


def collection_models(collection):
    def models(_work):
        return {name: (case.source, case.data, ())
                for name, case in local_cases().items()
                if case.collection == collection}
    return models


CORPORA = {
    "functions": Corpus(FUNCTIONS / "references.json.gz",
                        manifest_models(FUNCTIONS / "manifest.json",
                                        FUNCTIONS)),
    # Library functions at sizes the unit-extent signature models cannot
    # reach: ordering and ties, rectangular algebra, zero extents, GLMs.
    "sized_functions": Corpus(FUNCTIONS / "sized_functions_references.json.gz",
                              None),
    "container_flow": Corpus(
        FUNCTIONS / "container_flow_references.json.gz",
        manifest_models(FUNCTIONS / "container_flow_manifest.json",
                        FUNCTIONS / "container_flow")),
    "signatures": Corpus(FUNCTIONS / "signature_references.json.gz",
                         signature_models, case_labels=True,
                         reference=signature_exact_lp),
    "fixtures": Corpus(FIXTURES / "references.json.gz", None, mir=True),
    # Lowering rewrites that only inlined O1 MIR reaches, so these also run
    # with --fixture-passes. isclose(rel 1e-9, abs 1e-12): the scaled
    # error with values below 1e-3 held to an absolute 1e-12.
    "cmdstan_replay": Corpus(FIXTURES / "cmdstan_replay" / "references.json.gz",
                             replay_models, scale_floor=1e-3, strict=False,
                             unpinned=True, recorded_on="Darwin arm64"),
    "oncobayes2": Corpus(REFS_PATH, collection_models("oncobayes2"),
                         strict=False),
}


def load_corpus_refs(corpus):
    models, recorded = load_refs(corpus.refs)
    if corpus.recorded_on:
        recorded = {"platform": corpus.recorded_on, **recorded}
    return ({model: {**ref, "recorded": ref.get("recorded", recorded)}
             for model, ref in models.items()}, recorded)


PINS = (("cmdstan", "CMDSTAN_SHA"), ("stan", "STAN_SHA"),
        ("math", "MATH_SHA"), ("stanc3", "STANC3_UPSTREAM_SHA"))


def pin_drift(recorded, required=("cmdstan", "stan", "math")):
    """Why a recording no longer matches deps/pins.env, or "".

    A reference describes one CmdStan build; after a pin bump it must be
    re-recorded rather than replayed against a toolchain nobody pins.
    """
    pins = toolchain.pins()
    for key, pin in PINS:
        if key not in recorded:
            if key in required:
                return f"recorded without its {key} revision"
        elif recorded[key] != pins[pin]:
            return (f"recorded against {key} {recorded[key][:12]}, "
                    f"deps/pins.env pins {pins[pin][:12]}; re-record it")
    return ""


def replay_corpus(name, selected, check_bin, passes, jobs, timeout):
    """Replay a local corpus against its archive. Exit status.

    Every value is held to 1e-9 scaled error against CmdStan; the local
    corpora store no true values.
    """
    corpus = CORPORA[name]
    refs, _ = load_corpus_refs(corpus)
    label = name + (" --fixture-passes" if passes else "")
    with tempfile.TemporaryDirectory(prefix=f"stanli_{name}_") as tmp:
        work = pathlib.Path(tmp)
        models = (corpus.models(work) if corpus.models
                  else fixture_models(sorted(refs))(work))
        missing = sorted(set(models) - set(refs))
        if missing:
            print("no reference recorded for: " + " ".join(missing))
            return 2
        if corpus.refs != REFS_PATH and set(refs) != set(models):
            print("references for models the corpus no longer has: "
                  + " ".join(sorted(set(refs) - set(models))))
            return 2
        unknown = sorted(set(selected) - set(models))
        if unknown:
            print(f"not in the {name} corpus: " + " ".join(unknown))
            return 2
        if passes and corpus.mir:
            print(f"the {name} corpus replays its build-generated MIR")
            return 2
        print(f"default tier ({label}): 1e-9 scaled error against CmdStan")
        failures, values = [], 0
        def one(model):
            source, data, labels, *manifest = models[model]
            ref = refs[model]
            if corpus.reference:
                ref = corpus.reference(ref)
            drift = pin_drift(ref["recorded"], () if corpus.unpinned else
                              ("cmdstan", "stan", "math"))
            if drift or "data_sha256" not in ref:
                return (model, "REFERENCE_INCOMPLETE", 0.0, 0, 0,
                        drift or "no data_sha256", [])
            if manifest and source.exists() and source_digest(source) != manifest[0]:
                return (model, "STALE_SOURCE", 0.0, 0, 0,
                        f"{source} disagrees with its manifest; rerun the "
                        "signature generators", [])
            if not source.exists():
                return (model, "MISSING_INPUT", 0.0, 0, 0,
                        f"{source} is not generated yet; build the "
                        "stanli_signature_models target", [])
            args = ()
            if corpus.mir:
                args = ("--mir", str(source.with_suffix(".mir")))
            elif passes:
                args = ("--passes", passes)
            columns = {}
            if corpus.case_labels:
                labels = tuple(SIGNATURE_CASE.findall(source.read_text()))
                columns = {f"generated_quantities_result.{k}": case
                           for k, case in enumerate(labels, 1)}
            opts = Replay(source, data, args, model in INTERPRETED,
                          corpus.scale_floor, corpus.strict, labels, columns,
                          INDEPENDENT_VALUES.get(model, {}))
            return check_model(model, ref, None, check_bin, work, timeout,
                               1e-9, opts=opts)

        leg = " with the fixture passes" if passes else ""
        with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
            for model, status, rel, ulp, n, detail, notes in pool.map(
                    one, selected or sorted(models)):
                for note in notes:
                    print(note)
                values += n
                if status != "OK":
                    failures.append(model)
                    print(f"{status} {model}{leg} {detail}")
                else:
                    print(f"PASS {model}{leg}: {n} values, worst {rel:.2e} "
                          f"({ulp} ulp)")
    count = len(selected or models)
    print(f"\n{count - len(failures)}/{count} {name} models match their "
          f"CmdStan references{leg} ({values} values compared)")
    if failures:
        print(f"{len(failures)} FAILED: " + " ".join(failures))
        return 1
    return 0


# A replay prints one TRUTH_MEASURED line for each true-value entry that is
# over its bound on this platform: a JSON object with the platform, model,
# entry label and the largest distance from the true value over the points
# that ran, at full precision. --truth-bounds-from reads them back.
TRUTH_MEASURED = "TRUTH_MEASURED "


def truth_measured_lines(model, truth, truth_measured, target_platform):
    return [TRUTH_MEASURED + json.dumps(
                {"platform": target_platform, "model": model, "label": label,
                 "measured": truth_measured[label]}, sort_keys=True)
            for label, entry in sorted((truth or {}).items())
            if truth_measured.get(label, 0.0)
            > truth_bound(entry, target_platform)]


def read_truth_measured(paths):
    """{(platform, model, label): largest distance} over the TRUTH_MEASURED
    lines of replay logs. A line may carry a prefix, such as the time stamp
    of a CI log."""
    found = {}
    for path in paths:
        for line in pathlib.Path(path).read_text(errors="replace").splitlines():
            at = line.find(TRUTH_MEASURED)
            if at < 0:
                continue
            row = json.loads(line[at + len(TRUTH_MEASURED):])
            key = (row["platform"], row["model"], row["label"])
            found[key] = max(found.get(key, 0.0), float(row["measured"]))
    return found


def add_truth_bounds(ledger, found, corpus="main"):
    """Raise the platform bounds of true-value entries to what replay logs
    measured: (changes, problems). A bound never goes down, so the larger of
    two logs of one platform (the GCC and the Clang build) stays. Nothing
    changes when there are problems."""
    truth = truth_section(ledger, corpus)
    changes, problems, new = [], [], {}
    for (platform_name, model, label), got in sorted(found.items()):
        entry = truth.get(model, {}).get(label)
        if entry is None:
            problems.append(f"{model} {label} has no true value")
            continue
        if platform_name not in PLATFORMS:
            problems.append(f"{model} {label}: {platform_name!r} is not one of "
                            f"{', '.join(PLATFORMS)}")
            continue
        if not math.isfinite(got):
            problems.append(f"{model} {label} on {platform_name}: stanli gave "
                            f"no finite value, so no bound holds it")
            continue
        bound = math.ceil(got)
        if bound <= truth_bound(entry, platform_name):
            continue
        new[model, label, platform_name] = bound
        changes.append(f"{model} {label}: {bound} on {platform_name} "
                       f"(was {truth_bound(entry, platform_name)})")
    if problems:
        return [], problems
    for (model, label, platform_name), bound in new.items():
        entry = truth[model][label]
        bounds = dict(entry.get("platform_bounds", {}), **{platform_name: bound})
        entry["platform_bounds"] = dict(sorted(bounds.items()))
    return changes, []


def write_truth_bounds(paths, path=ULP_LEDGER_PATH):
    """--truth-bounds-from: exit status."""
    ledger = load_ulp_ledger(path)
    found = read_truth_measured(paths)
    changes, problems = add_truth_bounds(ledger, found)
    if problems:
        print("\n".join(problems))
        print("ledger not updated")
        return 1
    print("\n".join(changes))
    path.write_text(json.dumps(ledger, indent=1, sort_keys=True) + "\n")
    load_ulp_ledger(path)
    print(f"{len(found)} TRUTH_MEASURED values read, {len(changes)} platform "
          f"bounds raised in {path.relative_to(REPO)}")
    return 0


def main_models(refs, cases):
    """The models of the main replay: every reference and every corpus case.
    A case with no reference fails the replay. Iterating the references
    alone left out the cases that never recorded one."""
    return sorted(set(refs) | set(cases))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdb", type=pathlib.Path, nargs="?")
    ap.add_argument("models", nargs="*")
    ap.add_argument("--corpus", choices=sorted(CORPORA),
                    help="replay a local corpus instead of the posteriordb one")
    ap.add_argument("--model", action="append", default=[],
                    help="with --corpus, replay only this model")
    ap.add_argument("--fixture-passes", action="store_true",
                    help="with --corpus, compile with the MIR fixtures' O1 "
                         "passes, which inline functions")
    ap.add_argument("--check", type=pathlib.Path,
                    default=default_check_bin())
    ap.add_argument("--max-rel", type=float, default=None,
                    help="gate on lp and gradients (default 1e-9)")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--target-platform", default=native_platform(),
                    help="runtime platform for reference selection (default: "
                         "native host); use 'WebAssembly wasm32' for the Node driver")
    ap.add_argument("--reference-compiler", choices=("clang", "gcc", "msvc", "unknown"),
                    help="external driver's C++ compiler; normally read from stanli_check")
    ap.add_argument("--no-wa", action="store_true",
                    help="replay lp and gradients only (the WASM check "
                         "driver has no write_array entry point yet)")
    ap.add_argument("--wa-report", action="store_true",
                    help="report structural write_array coverage")
    ap.add_argument("--wa-headers", type=pathlib.Path, metavar="CMDSTAN_DIR",
                    help="compare write_array headers with live CmdStan")
    ap.add_argument("--skip", default="",
                    help="comma-separated models to exclude (the wasm32 "
                         "build cannot fit nn_rbm1bJ100's compile in 4GB)")
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--per-model", action="store_true",
                    help="print each model's worst deviation and ULP")
    ap.add_argument("--filter", default="", metavar="SUBSTR",
                    help="with --wa-report, select model names containing this")
    ap.add_argument("--truth-bounds-from", type=pathlib.Path, nargs="+",
                    metavar="LOG",
                    help="raise the platform bounds of true values to the "
                         "TRUTH_MEASURED lines of replay logs, such as the "
                         "logs of a CI run, and replay nothing")
    args = ap.parse_intermixed_args()
    if args.truth_bounds_from:
        return write_truth_bounds(args.truth_bounds_from)
    if args.corpus:
        if args.pdb or args.models:
            ap.error("--corpus takes models with --model")
        return replay_corpus(args.corpus, args.model, args.check.resolve(),
                             gen_fixtures.O1_PASSES if args.fixture_passes
                             else None, args.jobs, args.timeout)
    if args.pdb is None:
        ap.error("the posteriordb checkout is required without --corpus")
    if args.max_rel is None:
        args.max_rel = 1e-9

    pdb = args.pdb / "posterior_database"
    if args.wa_headers and args.wa_report:
        ap.error("--wa-headers and --wa-report are separate modes")
    if args.filter and not args.wa_report:
        ap.error("--filter requires --wa-report")
    check_bin = args.check
    skip = set(filter(None, args.skip.split(",")))
    if args.models and all(model in skip for model in args.models):
        ap.error("--skip excludes every requested model")
    if args.wa_headers:
        try:
            toolchain.require_pinned_toolchain(args.wa_headers.resolve())
        except ValueError as exc:
            ap.error(str(exc))
        return check_wa_headers(pdb, check_bin, args.wa_headers.resolve(),
                                args.models, skip)
    if args.wa_report:
        return check_wa_coverage(pdb, check_bin, args.models, args.filter,
                                 args.timeout, skip)
    compiler = args.reference_compiler
    if compiler is None and (args.target_platform in PLATFORM_REFS or
                             args.target_platform in SPARSE_PLATFORM_REFS):
        compiler = runtime_compiler(check_bin)
    refs, recorded = replay_refs(args.target_platform, compiler)
    cases = corpus_cases(pdb, include_language=True)
    models = args.models or main_models(refs, cases)
    models = [m for m in models if m not in skip]
    missing = [m for m in models if m not in refs]
    if missing:
        print(f"no reference recorded for: {' '.join(missing)}")
        return 2
    drifted = [(m, pin_drift(refs[m]["recorded"])) for m in models]
    drifted = [(m, why) for m, why in drifted if why]
    if drifted:
        for model, why in drifted:
            print(f"REFERENCE_INCOMPLETE {model} {why}")
        return 2

    # Which CmdStan these values came from is part of reading the result:
    # the gate is 1e-9 against one specific build of one specific pin.
    print(f"references recorded against CmdStan "
          f"{recorded['cmdstan_version']} ({recorded['cmdstan'][:12]}), "
          f"math {recorded['math'][:12]}, on {recorded['platform']}")
    overrides = sum(refs[m]["recorded"] != recorded for m in models)
    if overrides:
        print(f"{overrides} models retain per-model recording provenance overrides")
    if compiler:
        print(f"runtime compiler: {compiler}; references selected before evaluation")
    if args.no_wa:
        print("true values off: --no-wa replays keep their own gates")
    else:
        print(f"default tier: PR #752 contract (k={hp_contract.K}, "
              f"kappa_max=2^19) + {args.max_rel:.0e} scaled error")
    # The true values do not depend on the platform, so they hold on every
    # platform.
    truth = ({} if args.no_wa
             else truth_section(load_ulp_ledger(), "main"))
    if not args.models and set(truth) - set(refs):
        print("true values for models with no reference: "
              + " ".join(sorted(set(truth) - set(refs))))
        return 2
    if truth:
        entries = sum(len(v) for v in truth.values())
        print(f"default true-value gate: {entries} ledger entries of "
              f"{len(truth)} models under PR #752 contract "
              f"(|y-t| <= max(k*U*S, |c-t|) or <= {DEFAULT_ULP_BOUND} "
              f"ULP of CmdStan, k={hp_contract.K}, kappa_max=2^19)")
    truth_measured = {m: {} for m in models}
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="stanli_refs_"))
    failures, values = [], 0
    worst_overall = ("", 0.0, 0)
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        futs = [pool.submit(check_model, m, refs[m], pdb, check_bin, tmp,
                            args.timeout, args.max_rel, args.no_wa,
                            truth=truth.get(m),
                            truth_measured=truth_measured[m],
                            truth_platform=args.target_platform)
                for m in models]
        for fut in concurrent.futures.as_completed(futs):
            model, status, rel, ulp, n, detail, notes = fut.result()
            for note in notes:
                print(note)
            for line in truth_measured_lines(model, truth.get(model),
                                             truth_measured[model],
                                             args.target_platform):
                print(line)
            values += n
            if status != "OK":
                failures.append((model, status, detail))
                print(f"{status} {model} {detail}")
                continue
            if args.per_model:
                print(f"{model}\t{rel:.2e}\t{ulp}")
            if rel > worst_overall[1]:
                worst_overall = (model, rel, ulp)

    ok = len(models) - len(failures)
    print(f"\n{ok}/{len(models)} models within {args.max_rel:.0e} of the "
          f"CmdStan references at all {len(POINTS)} evaluation points "
          f"({values} values compared)"
          + (f"; worst {worst_overall[0]} at {worst_overall[1]:.2e} "
             f"({worst_overall[2]} ulp)" if worst_overall[0] else ""))
    if failures:
        print(f"{len(failures)} FAILED: "
              + " ".join(m for m, _, _ in failures))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
