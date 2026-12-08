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
generating rig holds itself to: 1e-9 relative. On the platform that
recorded a reference, the ULP gate (TESTING.md, "The rule") also holds every
value to it. Every bug class that has actually reached the
corpus (silent in-place corruption at 1.7e+05 relative, quadratic
recompute, dropped tape links) sits many orders of magnitude above it,
and honest cross-libm drift sits well below.

Every model is evaluated at all three deterministic points, and every
point carries its own recorded reference; see POINTS below.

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

TIER_STRICT = "strict"
TIER_DEFAULT = "default"
TIER_FAST = "fast"


def resolve_tier(strict_flag=False, fast_math=False, env=None):
    """Return the active numerical tier (TESTING.md, 'Three tiers').

    strict_flag (--strict) or STANLI_STRICT=1 selects the strict tier (CmdStan
    evaluation order, 10-ULP ledger). --fast-math selects the fast tier.
    Otherwise the default tier applies (Pro-FMA / Cranelift JIT, judged under
    tools/hp/contract.py with k=20, kappa_max=2^19).
    """
    if strict_flag and fast_math:
        raise ValueError("--strict and --fast-math are separate modes")
    if fast_math:
        return TIER_FAST
    active_env = os.environ if env is None else env
    if strict_flag or active_env.get("STANLI_STRICT") == "1":
        return TIER_STRICT
    return TIER_DEFAULT

REPO = pathlib.Path(__file__).resolve().parent.parent
N_SAMPLER_COLS = 7
REFS_PATH = REPO / "docs" / "internal" / "artifacts" / "corpus-refs.json.gz"
# The reference file's format. Bumping this is a hard break on purpose:
# load_refs refuses anything else rather than reading what it recognizes
# and silently skipping the rest, which for an oracle is the failure mode
# that matters. Schema 1 held one point per model; see load_refs.
SCHEMA = 2
# The deterministic unconstrained points stanli_check and ref_driver both
# know (eval_point, defined identically in each). Every model carries a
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

# Models whose gradient entries are held to ILL_CONDITIONED_GATE instead of
# the clean gate, off the platforms whose recordings they match. lp and
# write_array keep the clean gate. Every entry factors an
# exponentiated-quadratic covariance that brms holds up with a 1e-12 jitter
# on the diagonal, and the smallest Cholesky pivot at the evaluation points
# is 3.7e-12 for i320_gp_expquad, 1.1e-12 for sw_gp and 1.8e-12 for
# s2_gp_by_gr against a diagonal of 1, so the factorization is singular to
# machine precision. Moving the GP covariates by one ulp on arm64 moves the
# latent-GP gradients at point 2 by 1.9e-7 and 4.7e-8 relative. stanli
# matches the arm64 recording to 4.4e-16 on arm64, and the Linux x86-64
# recording within the ULP gate there.
ILL_CONDITIONED = {
    "i320_gp_expquad": "cholesky_decompose of a jittered exp-quad "
                       "covariance whose smallest pivot is 3.7e-12",
    "s2_gp_by_gr": "cholesky_decompose of five jittered exp-quad "
                   "covariances whose smallest pivot is 1.8e-12",
    "sw_gp": "cholesky_decompose of a jittered exp-quad covariance whose "
             "smallest pivot is 1.1e-12",
    "examplemodels_gp_fit_multi_output":
        "cholesky_decompose of an exp-quad covariance of 101 points with a "
        "1e-9 jitter, condition number 5.6e10 at point 0",
}
# About 4x the largest gradient deviation measured against the arm64
# recording on another platform: 3.58e-7 for s2_gp_by_gr on macOS x86-64
# (main run 44727913083), and 4.15e-7 for it before the CmdStan 2.40
# refresh (tests/brms/README.md). The others: sw_gp 1.72e-7 on Linux
# aarch64, i320_gp_expquad 1.03e-7 on Linux x86-64 before that platform
# had its own recording.
# The Linux x86-64 CmdStan recording is within 5.7e-11 of the arm64 one on
# lp and 1.6e-16 on write_array for all three models.
ILL_CONDITIONED_GATE = 1.5e-6
# ILL_CONDITIONED models whose log density is held to its own gate as well,
# because the likelihood reads the ill-conditioned factor. For
# examplemodels_gp_fit_multi_output, 89 of the covariance's 101 eigenvalues
# sit at the jitter. At point 0, against an 80-digit evaluation, the macOS
# arm64 log density (stanli and CmdStan alike) is 7.3e-9 off and grad[1]
# 6.6e-8 off; Linux x86-64 measured grad[1] 3.9e-7 from the arm64 recording.
# Moving log(rho) by up to 2.4e-15 on arm64 moves the log density by up to
# 1.1e-8 and the gradient by up to 6.2e-7 (point 1) from the recording; Stan
# Math's true change over that step is below 1e-14. The lp gate is about 4x
# the largest of these.
ILL_CONDITIONED_LP_GATE = {"examplemodels_gp_fit_multi_output": 5e-8}

@dataclasses.dataclass(frozen=True)
class Mismatch:
    """The lp/gradient value indices of a MISMATCH model that disagree with
    CmdStan, why, and the smallest gate they get (see gate_for)."""
    indices: tuple
    reason: str
    floor: float = 0.0


# For each model with a point recorded MISMATCH, the values that disagree
# with CmdStan. Only these values get the MISMATCH gate of gate_for; the
# rest of the point keeps the clean gate.
MISMATCH_OUTPUTS = {
    # The floor is 4x the largest deviation measured on another platform,
    # 8.2e-3 at point 2 on x86_64 (CI run 32637919029), because the
    # amplification is not proportional to the deviation that arm64
    # recorded (1.05e-3 at that point).
    "kronecker_gp": Mismatch(
        (1, 2), "the two gradient entries that flow through eigenvectors_sym "
                "of a covariance with eigenvalue gaps down to 6.5e-17",
        floor=4.0 * 8.2e-3),
    "stanguide_ode_adjoint": Mismatch(
        (1, 2, 5), "the gradient entries of y0 and theta come from the "
                   "adjoint ODE solve at the guide's tolerances of 1e-6; "
                   "solved at 1e-11 the two engines agree to 1e-10, and "
                   "at 1e-6 both are up to 4.4e-5 from that solution "
                   "(NOTES in tools/corpus.py)"),
}


@dataclasses.dataclass(frozen=True)
class Floored:
    """lp/gradient value indices held to their own scaled-error gate."""
    indices: frozenset
    gate: float
    reason: str
    # The gate of index 0, the log density, where it differs from `gate`.
    lp_gate: float = None

    def gate_of(self, index):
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
                       mismatch.reason)
    return None


# The brms fixtures. Each platform in PLATFORM_REFS has its own CmdStan
# recording of every one of them, so the ULP gate holds them there too.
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


def ulp_gated(model, ref, target_platform, everywhere=False):
    """Whether the ULP gate holds this model to its CmdStan reference.

    It does on the platform that recorded the reference, and on every
    platform for a corpus that says so (Corpus.ulp_everywhere). A sparse
    platform reference (SPARSE_PLATFORM_REFS) leaves the gates as they were
    and does not turn the ULP gate on.
    """
    sparse = SPARSE_PLATFORM_REFS.get(target_platform, ((), (), ()))[2]
    return everywhere or (model not in sparse
                          and recording_platform(ref) == target_platform)


def gated_models(refs, target_platform, everywhere=False):
    return {model for model, ref in refs.items()
            if ulp_gated(model, ref, target_platform, everywhere)}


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
        return (float("inf"), ulp_distance(a, b) if a == a and b == b else 0)
    scale = max(abs(a), abs(b), floor)
    return (abs(a - b) / scale, ulp_distance(a, b))


# The ULP gate (TESTING.md, "The rule"). Every value is held to
# DEFAULT_ULP_BOUND, counted by scaled_ulp, unless the ledger lists a
# larger bound measured for that model, output and platform. It applies
# where ulp_gated says, as well as the scaled-error gate. A value with a
# stored true value is held to that instead (truth_gate, below).
ULP_LEDGER_PATH = REPO / "tests" / "ulp_ledger.json"
ULP_LEDGER_SCHEMA = 3
# Each entry's "closer" says which engine is closer to the high-precision
# value of that output: "stanli" (a tie counts as stanli), "cmdstan" (stanli
# is farther), or "unknown" (no usable reference, one more than 1e6 scaled
# ULP from both engines, or not measured).
CLOSER = ("stanli", "cmdstan", "unknown")
DEFAULT_ULP_BOUND = 10
# A replay that measures no more than this fraction of a ledger bound says
# that the bound can be tightened.
ULP_TIGHTEN_FRACTION = 0.5
# --update-ulp-ledger lists values over the default one by one, unless one
# output kind of a model has more of them than this; then one entry covers
# the kind.
LEDGER_VALUE_ENTRIES_MAX = 8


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


def entry_measured(label, entries, measured):
    """The worst measurement that the ledger entry `label` covers."""
    if label in KIND_ENTRIES:
        return max([u for name, u in measured.items()
                    if output_kind(name) == label and name not in entries]
                   or [0])
    return measured.get(label, 0)


def density_ulps(rv, gv):
    """{label: scaled ULP} for one point's lp and gradient.

    lp is scored on its own magnitude, every gradient entry against the
    largest finite CmdStan gradient entry.
    """
    scale = max([abs(x) for x in rv[1:] if math.isfinite(x)] or [0.0])
    out = {}
    for i, (a, b) in enumerate(zip(rv, gv)):
        ulps = scaled_ulp(a, b, abs(a) if i == 0 else scale)
        if ulps:
            out["lp" if i == 0 else f"grad[{i}]"] = ulps
    return out


def write_array_ulps(names, wref, wgot):
    """{"wa COLUMN": scaled ULP} for one write_array row. Each value is
    scored on the magnitude of its CmdStan value, as lp is. Against a
    CmdStan value of exactly 0 that counts the doubles between the two."""
    out = {}
    for name, a, b in zip(names, wref, wgot):
        ulps = scaled_ulp(a, b, abs(a))
        if ulps:
            out[f"wa {name}"] = ulps
    return out


def ulp_bound(entries, label):
    """(bound, reason) for one value: its own ledger entry, else its
    output kind's, else the default."""
    entry = entries.get(label)
    if entry is None and output_kind(label) in KIND_ENTRIES:
        entry = entries.get(output_kind(label))
    if entry is None:
        return DEFAULT_ULP_BOUND, "default"
    return entry["bound"], entry["reason"]


# One value that fails the ULP gate or the true-value gate. status is
# "ULP_GATE" or "TRUTH_GATE", ulps the measured distance, entry the label of
# the ledger entry that holds the value, and line the whole report of it.
GateFailure = collections.namedtuple("GateFailure", "status ulps entry line")
# A failing model lists at most this many of its failing values.
GATE_FAILURES_SHOWN = 50


def ulp_gate(entries, ulps, point, values=None, skip=()):
    """A GateFailure for every value over its bound. The values in `skip`
    have a true value, and truth_gate holds them instead."""
    failed = []
    for label, ulps_here in ulps.items():
        if label in skip:
            continue
        bound, reason = ulp_bound(entries, label)
        if ulps_here > bound:
            shown = ""
            if values and label in values:
                shown = f" (stanli {values[label][1]!r}, CmdStan {values[label][0]!r})"
            entry = label if label in entries else output_kind(label)
            failed.append(GateFailure(
                "ULP_GATE", ulps_here, entry,
                f"point {point}: {label}{shown} is {ulps_here} scaled ULP "
                f"from CmdStan, allowed {bound} ({reason})"))
    return failed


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
            key = (f.entry, "CmdStan" if f.status == "ULP_GATE"
                   else "the true value")
            largest[key] = max(largest.get(key, 0), f.ulps)
        lines.append(f"{len(failures) - len(lines)} more failing values are "
                     f"not shown. The largest distance of each entry: "
                     + ", ".join(f"{entry} {ulps} from {against}"
                                 for (entry, against), ulps in largest.items()))
    return "\n    ".join(lines)


# True values (TESTING.md, "The rule"). The ledger's "true_values" maps
# corpus -> model -> entry label -> {bound, method, platform, points}. They
# do not depend on the platform, so they sit outside "platforms". `points`
# maps each point to {value label: {"value": the 80-digit value as a decimal
# string, "scale": the scale of its scaled ULP}}. An entry for one value has
# one label per point. A kind entry ("grad" or "wa") lists the values that it
# covered when it was measured. `bound` is the largest distance of stanli
# from the true value over the points, measured on `platform`. `method` is
# "fd" for a gradient entry (a full finite-difference gradient) and "direct"
# for lp and outputs.
#
# A value with a true value is held to within max(bound, DEFAULT_ULP_BOUND)
# scaled ULP of it on every platform, and not to CmdStan in ULP. It also
# passes when it is within DEFAULT_ULP_BOUND of CmdStan, or no farther from
# the true value than CmdStan is (truth_gate). It keeps
# the 1e-9 check against CmdStan unless truth_excused excuses it. tools/hp/ledger_accuracy.py --write-true-values writes the entries.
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


def no_farther_than_cmdstan(x, c, value):
    """True when stanli's x is at least as close to the stored true value
    (a decimal string) as CmdStan's c is, compared exactly. Both values
    must be finite, so a NaN or an infinity never passes this way."""
    if not (math.isfinite(x) and math.isfinite(c)):
        return False
    t = hp_metrics.exact(value)
    if t is None:
        return False
    return abs(Fraction(x) - t) <= abs(Fraction(c) - t)


def truth_section(ledger, corpus):
    """{model: {entry label: true-value entry}} for one corpus."""
    return ledger.get("true_values", {}).get(corpus, {})


def truth_labels(truth, point=None):
    """The value labels that one model's true values cover at `point`, or
    at any point, with the entry labels. These values are held to the true
    value and not to CmdStan."""
    labels = set(truth or {}) if point is None else set()
    for entry in (truth or {}).values():
        for at, values in entry["points"].items():
            if point is None or at == str(point):
                labels.update(values)
    return labels


def truth_bound(entry, platform=None):
    """How far stanli may be from the true values of `entry` on `platform`."""
    own = entry.get("platform_bounds", {}).get(platform)
    return own if own is not None else max(entry["bound"], DEFAULT_ULP_BOUND)


def truth_bound_source(label, entry, platform):
    """Where truth_bound(entry, platform) comes from, for a failure line."""
    if platform in entry.get("platform_bounds", {}):
        return (f"the bound of {label} on {platform} is "
                f"{entry['platform_bounds'][platform]}")
    return (f"the bound of {label} is {entry['bound']}, measured on "
            f"{entry['platform']}")


def truth_gate(truth, point, got, measured=None, platform=None,
               cmdstan_ulps=None, cmdstan_values=None):
    """A GateFailure for every value at `point` that is farther from its
    true value than its entry allows on `platform`, or that stanli gave no
    value for.

    got maps value labels to stanli's values. measured, when given, keeps
    the largest distance seen for each entry label.

    cmdstan_ulps, when given, maps value labels to their scaled ULP from
    CmdStan (density_ulps or write_array_ulps; a label that is missing is 0
    ULP from it). A value within DEFAULT_ULP_BOUND of CmdStan passes
    whatever its distance from the true value is, because the strict tier
    accepts it (TESTING.md, "True values"). It is not counted in measured,
    so --truth-bounds-from never raises a bound for it. Without
    cmdstan_ulps, every value is held to its true value.

    cmdstan_values, when given, maps value labels to CmdStan's values. The
    true value is the primary reference: a value that is farther from it
    than its bound still passes when it is no farther from it than
    CmdStan's value is (|stanli - t| <= |CmdStan - t|, both finite), so a
    replay does not fail because an earlier stanli build was closer to the
    true value, or because CmdStan is far from it. Such a value is not
    counted in measured either. A label without a CmdStan value is held to
    the bound alone.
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
            if (cmdstan_ulps is not None
                    and cmdstan_ulps.get(name, 0) <= DEFAULT_ULP_BOUND):
                continue
            x = got[name]
            ulps = truth_ulps(x, stored["value"], stored["scale"])
            c = (cmdstan_values or {}).get(name)
            if (ulps > allowed and c is not None
                    and no_farther_than_cmdstan(x, c, stored["value"])):
                continue
            if measured is not None:
                measured[label] = max(measured.get(label, 0.0), ulps)
            if ulps > allowed:
                failed.append(GateFailure(
                    "TRUTH_GATE", ulps, label,
                    f"point {point}: {name} (stanli {x!r}, true value "
                    f"{stored['value'][:22]}) is {ulps:.1f} scaled ULP "
                    f"from the true value, allowed {allowed} "
                    f"({truth_bound_source(label, entry, platform)})"))
    return failed


def default_truth_gate(truth, point, got, measured=None, platform=None,
                       cmdstan_values=None):
    """Default-tier true-value gate (TESTING.md, 'The default tier', PR #752).

    Scores every value with an 80-digit truth entry under tools/hp/contract.py:
        |y - t| <= max(K * U * S, |c - t|)   or   |y - c| <= 10 * ulp(c)
        S = max(|t|, min(A, KAPPA_CAP * B), F),   B = max(|t|, F)
    with K = 20, U = 2^-53, KAPPA_CAP = 2^19, floor F = stored['scale'] for
    gradient entries and 0 for lp/outputs. Also nests the strict ledger's
    measured truth_bound(entry, platform) so the default tier never fails a
    value accepted by the strict tier (e.g. method-error or platform libm
    bounds).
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
            if measured is not None:
                measured[label] = max(measured.get(label, 0.0), ulps)
            floor = float(stored["scale"]) if output_kind(name) == "grad" else 0.0
            A = float(stored.get("A", 0.0))
            c = cmdstan_values.get(name) if cmdstan_values is not None else None
            res = hp_contract.check(x, stored["value"], A=A, floor=floor,
                                    cmdstan=c)
            if res["verdict"] in ("pass", "cmdstan"):
                continue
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
                f"{ulps:.1f} scaled ULP from true value, strict bound "
                f"{allowed})"))
    return failed


def truth_excused(truth, point, got, platform=None, default_tier=False,
                  cmdstan_values=None):
    """{value label: distance from its true value} for the values at
    `point` that may miss the 1e-9 limit against CmdStan.

    In strict mode, a value may when its own entry (not a kind entry) stores
    its true value, the entry's bound on `platform` is at most
    DEFAULT_ULP_BOUND, and stanli is within that bound of the true value here.
    In default mode, a value with its own true-value entry is also excused when
    it passes the default contract against the true value (within k=20 * U * S,
    or strictly closer to the true value than CmdStan).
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
        elif default_tier:
            floor = (float(stored["scale"]) if output_kind(label) == "grad"
                     else 0.0)
            A = float(stored.get("A", 0.0))
            c = cmdstan_values.get(label) if cmdstan_values is not None else None
            res = hp_contract.check(got[label], stored["value"], A=A,
                                    floor=floor, cmdstan=c)
            if res["verdict"] == "pass" or (
                    res["verdict"] == "cmdstan"
                    and res.get("reason") != "strict"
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
                platform_entry = ledger["platforms"].get(
                    entry["platform"], {}).get(corpus, {}).get(model, {}).get(label)
                if platform_entry is None or platform_entry["closer"] != "stanli":
                    problems.append(f"{where} needs an entry with closer "
                                    f"stanli on {entry['platform']}")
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
        return {"schema": ULP_LEDGER_SCHEMA, "platforms": {}, "true_values": {}}
    ledger = json.loads(path.read_text())
    if ledger.get("schema") != ULP_LEDGER_SCHEMA:
        raise SystemExit(f"{path} is schema {ledger.get('schema')!r}, "
                         f"these tools read {ULP_LEDGER_SCHEMA}")
    if set(ledger) - {"schema", "platforms", "true_values"}:
        raise SystemExit(f"{path} has keys other than schema, platforms and "
                         f"true_values")
    ledger.setdefault("true_values", {})
    for platform_name, corpora in ledger["platforms"].items():
        for corpus, models in corpora.items():
            for model, entries in models.items():
                for label, entry in entries.items():
                    if not (isinstance(entry.get("bound"), int)
                            and entry["bound"] > DEFAULT_ULP_BOUND
                            and entry.get("reason")
                            and entry.get("closer") in CLOSER):
                        raise SystemExit(
                            f"{path}: {platform_name} {corpus} {model} {label} "
                            f"needs an integer bound over {DEFAULT_ULP_BOUND}, "
                            f"a reason and a closer of {', '.join(CLOSER)}")
    problems = truth_problems(ledger)
    if problems:
        raise SystemExit(f"{path}: " + "; ".join(problems[:5]))
    return ledger


def ulp_section(ledger, target_platform, corpus):
    """{model: entries} for this platform and corpus. A platform or corpus
    with no section has no exceptions."""
    return ledger["platforms"].get(target_platform, {}).get(corpus, {})


def keep_larger_bounds(target_platform, old, new):
    """A model's entries `new` after a run, with every entry of `old` that is
    larger or that `new` lacks, on a platform with compiler-specific
    references (COMPILER_REFS). An entry there must hold for every compiler,
    and one run sees only one of them."""
    if all(platform != target_platform for platform, _ in COMPILER_REFS):
        return new
    merged = {label: dict(entry) for label, entry in old.items()}
    for label, entry in new.items():
        if label not in merged or entry["bound"] > merged[label]["bound"]:
            merged[label] = entry
    return merged


def ledger_notes(model, entries, measured, truth=None, truth_measured=None):
    """Notes for ledger entries that this replay beats by a wide margin.

    An entry with true values gets a note only for its distance from the
    true value, and only when its bound is over the default.
    """
    notes = []
    for label, entry in sorted((truth or {}).items()):
        got = (truth_measured or {}).get(label)
        if got is not None and entry["bound"] > DEFAULT_ULP_BOUND \
                and got <= entry["bound"] * ULP_TIGHTEN_FRACTION:
            notes.append(f"TRUE VALUE {model} {label}: measured {got:.1f} "
                         f"from the true value, recorded bound "
                         f"{entry['bound']}; rerun with --update-ulp-ledger "
                         f"on {entry['platform']} to lower it")
    for label, entry in sorted(entries.items()):
        if label in (truth or {}):
            continue
        got = entry_measured(label, entries, measured)
        if got <= entry["bound"] * ULP_TIGHTEN_FRACTION:
            notes.append(f"ULP LEDGER {model} {label}: measured {got}, "
                         f"recorded bound {entry['bound']}; rerun with "
                         f"--update-ulp-ledger to tighten it")
    return notes


def updated_entries(old, measured, truth=frozenset()):
    """The ledger entries for one model after a replay that passed.

    Entries keep their reason and closer and can only go down: to the new
    measurement, or away once it is within the default. A value over its
    bound, or over the default with no entry, is an error: the gate fails
    it before this runs.

    truth is truth_labels() of the model. The gate does not hold those
    values to CmdStan, so their entries stay as they are.
    """
    new = {label: dict(entry) for label, entry in old.items() if label in truth}
    measured = {label: got for label, got in measured.items()
                if label not in truth}
    for label, got in measured.items():
        if got > ulp_bound(old, label)[0]:
            raise ValueError(f"{label} measured {got} over its bound")
    for label, entry in old.items():
        if label in truth:
            continue
        got = entry_measured(label, old, measured)
        if got > DEFAULT_ULP_BOUND:
            new[label] = {"bound": int(got), "reason": entry["reason"],
                          "closer": entry["closer"]}
    return new


def uncovered_bounds(measured, per_value=frozenset()):
    """{label: (bound, count note)} for the values over the default: one per
    value, or one per output kind when a kind has more than
    LEDGER_VALUE_ENTRIES_MAX of them and is not in per_value."""
    over = collections.defaultdict(dict)
    for label, got in measured.items():
        if got > DEFAULT_ULP_BOUND:
            over[output_kind(label)][label] = got
    bounds = {}
    for kind, values in over.items():
        if len(values) > LEDGER_VALUE_ENTRIES_MAX and kind not in per_value:
            bounds[kind] = (int(max(values.values())),
                            f"; {len(values)} {kind} values over "
                            f"{DEFAULT_ULP_BOUND}")
        else:
            bounds.update((label, (int(got), "")) for label, got in values.items())
    return bounds


# --add-ulp-entries gives a model new ledger entries, with the reasons that
# a person wrote. It is separate from --update-ulp-ledger, which only lowers
# bounds, because the ledger cannot tell a new model, or a value that moved
# for a known reason, from a regression: only the person who names the
# model can.
def first_entries(measured, reasons, target_platform, old=None,
                  truth=frozenset()):
    """(entries, problems) for a model named in the --add-ulp-entries file.

    reasons maps labels that the replay measured over the default to why:
    a reason string, or {"reason": str, "closer": one of CLOSER}; a string
    means closer "unknown". A reason for a single value keeps its kind's
    values in entries of their own, past LEDGER_VALUE_ENTRIES_MAX. Every such label needs a reason, unless `old`
    (the model's current entries) has an entry for that label that the
    measurement is within: that entry keeps its reason and closer, at the
    measured bound. A label with neither, or a reason for a label within
    the default, is a problem, and nothing may be written.

    truth is truth_labels() of the model. Those values are held to their
    true values, so their entries in `old` are kept as they are, and they
    need no reason.
    """
    old = old or {}
    given = {label: why if isinstance(why, dict)
             else {"reason": why, "closer": "unknown"}
             for label, why in reasons.items()}
    # Reasons that name single values of a kind ask for an entry per value
    # however many there are, so that each can store a true value.
    per_value = {output_kind(label) for label in given
                 if output_kind(label) != label}
    bounds = uncovered_bounds({label: got for label, got in measured.items()
                               if label not in truth}, per_value)
    kept = {label: {"bound": bound, "reason": old[label]["reason"],
                    "closer": old[label]["closer"]}
            for label, (bound, _) in bounds.items()
            if label not in reasons and label in old
            and bound <= old[label]["bound"]}
    kept.update({label: dict(entry) for label, entry in old.items()
                 if label in truth})
    problems = [f"{label} measured {bounds[label][0]} needs a reason"
                for label in sorted(set(bounds) - set(reasons) - set(kept))]
    problems += [f"{label} has a reason but is within {DEFAULT_ULP_BOUND}"
                 for label in sorted(set(reasons) - set(bounds))]
    entries = {label: {"bound": bound,
                       "reason": f"measured on {target_platform}; "
                                 f"{given[label]['reason']}{count}",
                       "closer": given[label]["closer"]}
               for label, (bound, count) in bounds.items() if label in given}
    return {**kept, **entries}, problems


def first_entry_models(reasons, models, gated):
    """Why the models named for first entries cannot have them, if any.
    gated is the set of models that the ULP gate holds on this platform."""
    return [f"{model} is not in this replay" if model not in models
            else f"{model} is not under the ULP gate here: its reference was "
                 f"recorded on another platform"
            for model in sorted(reasons) if model not in gated]


def first_entry_reason(why):
    """Whether `why` is a reason string or {"reason": str, "closer": ...}."""
    if isinstance(why, dict):
        if set(why) != {"reason", "closer"} or why["closer"] not in CLOSER:
            return False
        why = why["reason"]
    return isinstance(why, str) and bool(why)


def load_first_entry_reasons(path):
    """{model: {label: reason or {"reason", "closer"}}} from the
    --add-ulp-entries file."""
    reasons = json.loads(pathlib.Path(path).read_text())
    if not (isinstance(reasons, dict) and all(
            isinstance(labels, dict)
            and all(map(first_entry_reason, labels.values()))
            for labels in reasons.values())):
        raise SystemExit(
            f"{path} must map each model to {{label: reason}}, where a "
            f"reason is a string or {{\"reason\": string, \"closer\": "
            f"one of {', '.join(CLOSER)}}}")
    return reasons


def add_first_entries(ledger, target_platform, corpus, measured, reasons,
                      path=ULP_LEDGER_PATH):
    """Replace the entries of the models in `reasons`, or write nothing.

    Returns the problems that stopped the write, if any.
    """
    section = ledger["platforms"].setdefault(target_platform, {}).setdefault(
        corpus, {})
    truth = truth_section(ledger, corpus)
    problems, added = [], {}
    for model, labels in sorted(reasons.items()):
        entries, bad = first_entries(measured.get(model, {}), labels,
                                     target_platform, section.get(model),
                                     truth_labels(truth.get(model)))
        problems += [f"{model}: {problem}" for problem in bad]
        entries = keep_larger_bounds(target_platform, section.get(model, {}),
                                     entries)
        added[model] = dict(sorted(entries.items()))
    if problems:
        return problems
    section.update({model: entries for model, entries in added.items()
                    if entries})
    for model in [model for model, entries in added.items() if not entries]:
        section.pop(model, None)
    ledger["platforms"][target_platform][corpus] = dict(sorted(section.items()))
    path.write_text(json.dumps(ledger, indent=1, sort_keys=True) + "\n")
    return []


def write_ulp_ledger(ledger, target_platform, corpus, measured, ran,
                     path=ULP_LEDGER_PATH, truth_measured=None):
    """Ratchet this platform's section for the models that ran, which are
    the models that the ULP gate holds here.

    measured is {model: {label: worst scaled ULP over the points}}.
    truth_measured is {model: {entry label: worst distance from the true
    value}}. A true-value bound can only go down, and only on the platform
    that measured it.
    """
    section = ledger["platforms"].setdefault(target_platform, {}).setdefault(
        corpus, {})
    truth = truth_section(ledger, corpus)
    for model in ran:
        for label, entry in truth.get(model, {}).items():
            got = (truth_measured or {}).get(model, {}).get(label)
            if got is not None and entry["platform"] == target_platform:
                entry["bound"] = min(entry["bound"], math.ceil(got))
        old = section.get(model, {})
        entries = keep_larger_bounds(
            target_platform, old,
            updated_entries(old, measured.get(model, {}),
                            truth_labels(truth.get(model))))
        if entries:
            section[model] = dict(sorted(entries.items()))
        else:
            section.pop(model, None)
    ledger["platforms"][target_platform][corpus] = dict(sorted(section.items()))
    path.write_text(json.dumps(ledger, indent=1, sort_keys=True) + "\n")


def record_ulps(measured, ulps):
    if measured is not None:
        for label, got in ulps.items():
            measured[label] = max(measured.get(label, 0), got)


def run_check(cmd, timeout=None, strict_env=False):
    """(process, CheckStatus) for one stanli_check run.

    The status file holds what the run found out beyond the values on
    stdout; see tools/check_status.py. When strict_env is True, ensures
    STANLI_STRICT=1 is set in the child process environment.
    """
    fd, path = tempfile.mkstemp(prefix="stanli_status_", suffix=".jsonl")
    os.close(fd)
    kwargs = {"capture_output": True, "text": True, "cwd": REPO,
              "timeout": timeout}
    if strict_env and os.environ.get("STANLI_STRICT") != "1":
        kwargs["env"] = {**os.environ, "STANLI_STRICT": "1"}
    try:
        proc = subprocess.run([str(a) for a in cmd] + ["--status-json", path],
                              **kwargs)
        return proc, check_status.read(path)
    finally:
        pathlib.Path(path).unlink(missing_ok=True)


def parse_wa(out):
    """(names_csv, value_strings) from WANAMES/WAVALS lines, or None."""
    names, vals = None, None
    for line in out.splitlines():
        if line.startswith("WANAMES "):
            names = line[8:]
        elif line.startswith("WAVALS"):
            vals = line[6:].split()
    if names is None or vals is None or names.startswith("FAIL"):
        return None
    if vals and vals[0] == "FAIL":
        return None
    return (names, vals)


def parse_status(out):
    """Fields of the final machine-readable result line, or [].

    stanli_check and ref_driver both print it after any Stan print output,
    and a user `print("OK ...")` must not shadow it, so read backwards.
    """
    for line in reversed(out.splitlines()):
        fields = line.split()
        if fields and fields[0] in ("OK", "COMPILE_FAIL", "EVAL_FAIL", "DATA_FAIL"):
            return fields
    return []


def accepted(fields):
    """Did this engine accept the point, per its own way of saying no?

    The two spell a rejection differently. stanli_check prints EVAL_FAIL
    and no OK line when evaluation threw, and prints the values when it
    did not, so a point it cannot evaluate also arrives as OK with a row
    of nan. CmdStan's log_prob hands back that same row and only throws
    later, out of write_array, so ref_driver prints OK first. A
    unit_vector at the origin is one; s2_invgaussian is another, since
    its inverse-square link takes inv_sqrt of a linear predictor that no
    evaluation point keeps positive. Reading the all-nan row as a value
    would record a reference no engine can be held to.
    """
    if not fields or fields[0] != "OK":
        return False
    values = [float(x) for x in fields[1:]]
    return not (values and all(v != v for v in values))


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


def probe_point(model, stan, dj, check_bin, point, timeout,
                fast_math=False, opts=None, strict_env=False):
    """Evaluate a point with no recorded reference. (status, detail).

    No CmdStan values means no parity check, so the bar here is only what
    the run can be held to on its own evidence:

      * It must not crash. A signal, or a nonzero exit with none of
        stanli_check's machine-readable lines on stdout, is a hard
        failure. This is the whole reason the extra points are run: a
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
    kwargs = {"capture_output": True, "text": True, "cwd": REPO,
              "timeout": timeout}
    if strict_env and os.environ.get("STANLI_STRICT") != "1":
        kwargs["env"] = {**os.environ, "STANLI_STRICT": "1"}
    try:
        proc = subprocess.run(
            [str(check_bin), str(stan), str(dj), "--point", str(point)]
            + (["--fast-math"] if fast_math else [])
            + (list(opts.args) if opts else []),
            **kwargs)
    except subprocess.TimeoutExpired:
        return ("POINT_TIMEOUT", "")
    got = parse_status(proc.stdout)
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


# Fast mode (TESTING.md, "Fast mode"): lp and the gradient are held to
# FAST_MAX_REL, the gradient as a whole against its largest entry; every
# other output keeps the default gate.
FAST_MAX_REL = 1e-12
WA_MAX_REL = 1e-9
# Fast-mode points allowed past FAST_MAX_REL, each with the limit it is held
# to and the 80-digit reference result that justifies it.
FAST_HP_CHECKED = {
    "epinow2_estimate_infections": (
        1e-10, "point 0: the 14-day generation-time PMF tail loses 7 digits "
               "in double; fast is 8.651e-9 of the largest gradient entry "
               "from the 80-digit gradient, CmdStan 8.646e-9"),
    "hbayesdm_dd_hyperbolic": (
        1e-9, "points 0-2: Stan Math's +-20 bernoulli_logit cutoff puts "
              "CmdStan at 9.0e-12 (lp) and 1.9e-10 (grad) from the 80-digit "
              "reference; collapsed fast mode keeps the exact tail and is "
              "within 1.0e-15 (lp) and 2.1e-16 (grad), matching default mode"),
}


def fast_dev(rv, gv):
    """(worst deviation, worst ULP distance) under the fast-mode metric.

    Element 0 is lp, scored as pair_dev scores it. The rest is the
    gradient, scored as one vector: the largest absolute difference over
    the largest absolute entry on either side (at least 1). A coordinate
    that cancels to nearly zero is then judged against the gradient it
    belongs to and not against itself. A coordinate that is nonfinite on
    one side only, or in a different way, is an infinite deviation, as in
    pair_dev.
    """
    worst, worst_ulp = pair_dev(rv[0], gv[0]) if rv else (0.0, 0)
    diff, scale = 0.0, 1.0
    for a, b in zip(rv[1:], gv[1:]):
        rel, ulp = pair_dev(a, b)
        worst_ulp = max(worst_ulp, ulp)
        if rel == math.inf:
            return (math.inf, worst_ulp)
        if a - a == 0.0 and b - b == 0.0:
            diff = max(diff, abs(a - b))
            scale = max(scale, abs(a), abs(b))
    return (max(worst, diff / scale), worst_ulp)


def density_interpreted(status):
    """Does anything but the write_array section run through the
    interpreter? A fallback that the section names as its own truncation
    belongs to it; any other one counts against the log density."""
    own = status.write_array().get("truncated")
    return any(note != own
               for note in (status.compile or {}).get("interpreter_fallbacks", []))


def check_point(model, stan, dj, check_bin, point, pt, timeout, no_wa,
                strict=False, fast_math=False, opts=None, ulp_entries=None,
                measured=None, floored=None, notes=None, wa_gap=False,
                truth=None, truth_measured=None, failed=None,
                truth_platform=None, max_rel=WA_MAX_REL,
                default_tier=False, strict_env=False):
    """Replay one recorded point. (status, worst, worst_ulp, n, detail).

    The values that fail the ULP or the true-value gate do not stop the
    replay of the point. Each one is added to the list `failed` as a
    GateFailure, and the point goes on to its other checks.

    truth, when given, is the model's entries in the ledger's true_values.
    Their values are held to the true value (truth_gate), with the bounds
    of truth_platform, and not to CmdStan (ulp_gate), and truth_measured
    keeps their distances from it. A value that truth_excused names is
    kept out of the worst deviation when it misses max_rel, and a note
    says so.

    wa_gap (a WRITE_ARRAY gap, replayed with no_wa) lets the write_array
    section run through the interpreter, and nothing else
    (density_interpreted).

    ulp_entries, when not None, are the model's ULP ledger entries, and
    every value is held to its bound (ulp_gate). measured, when given,
    collects each value's scaled ULP distance, keeping the worst seen.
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
    if fast_math:
        cmd.append("--fast-math")
    if opts:
        cmd += list(opts.args)
    want_wa = "values" in pt and not no_wa
    if want_wa:
        cmd.append("--wa-values")
    try:
        proc, status = run_check(cmd, timeout, strict_env=strict_env)
    except subprocess.TimeoutExpired:
        return ("TIMEOUT", 0.0, 0, 0, f"point {point}")
    got = parse_status(proc.stdout)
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
    ulps = density_ulps(rv, gv)
    record_ulps(measured, ulps)
    held = truth_labels(truth, point)
    labels = {("lp" if i == 0 else f"grad[{i}]"): (a, b)
              for i, (a, b) in enumerate(zip(rv, gv))}
    if ulp_entries is not None:
        failed += ulp_gate(ulp_entries, ulps, point, labels, held)
    if truth:
        density_truth = {label: entry for label, entry in truth.items()
                         if entry_kind(label) != "wa"}
        got_density = {label: b for label, (_, b) in labels.items()}
        cmdstan_density = {label: a for label, (a, _) in labels.items()}
        if default_tier:
            failed += default_truth_gate(density_truth, point, got_density,
                                         truth_measured, truth_platform,
                                         cmdstan_density)
        else:
            failed += truth_gate(density_truth, point, got_density,
                                 truth_measured, truth_platform, ulps,
                                 cmdstan_density)
    # The scaled-error gate reads `scored`, in which the values that have
    # their own floor (floored_outputs) are set to CmdStan's after being
    # held to that floor here. Every ULP check still reads gv.
    scored = gv
    if floored:
        kept = [i for i in floored.indices if i < len(rv)]
        fworst = max([pair_dev(rv[i], gv[i])[0] for i in kept] or [0.0])
        for i in kept:
            dev = pair_dev(rv[i], gv[i])[0]
            if dev >= floored.gate_of(i):
                return ("GATE", dev, 0, len(rv),
                        f"point {point}: {dev:.2e} at "
                        f"{density_label(i, opts)}, allowed "
                        f"{floored.gate_of(i):.1e} ({floored.reason})")
        if fworst >= WA_MAX_REL and notes is not None:
            lp_gate = (f", lp {floored.lp_gate:.1e}" if floored.lp_gate
                       else "")
            notes.append(f"FLOORED {model} point {point}: {fworst:.2e} over "
                         f"{len(kept)} values allowed {floored.gate:.1e}"
                         f"{lp_gate} ({floored.reason})")
        scored = [rv[i] if i in floored.indices else v for i, v in enumerate(gv)]
    excused = truth_excused(truth, point,
                            {label: b for label, (_, b) in labels.items()},
                            truth_platform, default_tier=default_tier,
                            cmdstan_values={label: a for label, (a, _) in labels.items()})
    if excused:
        scored = excuse_by_truth(model, point, rv, scored, list(labels),
                                 excused, max_rel, floor, notes)
    if fast_math:
        worst, worst_ulp = fast_dev(rv, scored)[0], fast_dev(rv, gv)[1]
    else:
        worst, worst_ulp = worst_pair(rv, scored, floor)[0], worst_pair(rv, gv, floor)[1]
    where = (worst_values(rv, scored, floor,
                          lambda i: density_label(i, opts))[0],
             worst_values(rv, gv, floor,
                          lambda i: density_label(i, opts))[1])
    for i, expected in (opts.independent if opts else {}).items():
        label = density_label(i, opts)
        wa = parse_wa(proc.stdout)
        want = expected([float(x) for x in wa[1]]) if wa else None
        apart = math.inf if want is None else pair_dev(want, gv[i])[1]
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
            # CmdStan's row, when its columns are stanli's, lets a value
            # within DEFAULT_ULP_BOUND of CmdStan pass (truth_gate) or supplies
            # the CmdStan term c in default_truth_gate.
            wa_truth = {label: entry for label, entry in truth.items()
                        if entry_kind(label) == "wa"}
            got_wa = {f"wa {c}": float(x) for c, x in
                      zip(wa[0].split(","), wa[1])}
            near_cmdstan = None
            cmdstan_wa = None
            if ("wa" in pt and wa[0] == pt["wa"]["names"]
                    and len(wa[1]) == len(pt["wa"]["values"])):
                cols = wa[0].split(",")
                ref_vals = [float(x) for x in pt["wa"]["values"]]
                near_cmdstan = write_array_ulps(
                    cols, ref_vals, [float(x) for x in wa[1]])
                cmdstan_wa = {f"wa {c}": v for c, v in zip(cols, ref_vals)}
            if default_tier:
                failed += default_truth_gate(wa_truth, point, got_wa,
                                             truth_measured, truth_platform,
                                             cmdstan_wa)
            else:
                failed += truth_gate(wa_truth, point, got_wa,
                                     truth_measured, truth_platform,
                                     near_cmdstan, cmdstan_wa)
        if "wa" not in pt:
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
                                truth_platform, default_tier=default_tier,
                                cmdstan_values={f"wa {c}": a for c, a in zip(columns, wref)})
        if excused:
            wscored = excuse_by_truth(model, point, wref, wgot,
                                      [f"wa {c}" for c in columns], excused,
                                      max_rel, floor, notes)
        wworst, wulp = worst_pair(wref, wscored, floor)[0], worst_pair(wref, wgot, floor)[1]
        n += len(wref)
        wulps = write_array_ulps(columns, wref, wgot)
        record_ulps(measured, wulps)
        if ulp_entries is not None:
            labels = {f"wa {c}": (a, b) for c, a, b in zip(columns, wref, wgot)}
            failed += ulp_gate(ulp_entries, wulps, point, labels, held)
        if fast_math:
            # These outputs keep the default gate, so they are judged here
            # and kept out of the deviation the fast gate reads.
            if wworst >= WA_MAX_REL:
                return ("WA_GATE", worst, worst_ulp, n,
                        f"point {point}: write_array {wworst:.2e}, "
                        f"allowed {WA_MAX_REL:.1e}")
        else:
            wwhere = (worst_values(wref, wscored, floor,
                                   lambda i: column_label(columns[i], opts))[0],
                      worst_values(wref, wgot, floor,
                                   lambda i: column_label(columns[i], opts))[1])
            where = tuple(b if dev > a_dev else a for a, b, a_dev, dev in
                          zip(where, wwhere, (worst, worst_ulp), (wworst, wulp)))
            worst, worst_ulp = max(worst, wworst), max(worst_ulp, wulp)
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
                no_wa=False, fast_math=False, opts=None, ulp_entries=None,
                measured=None, truth=None, truth_measured=None,
                truth_platform=None, default_tier=False, strict_env=False):
    """Replay one model, under whatever KNOWN_GAPS says about it.

    A WRITE_ARRAY gap replays lp and the gradient first, without the
    write_array, and any failure there is the model's result.
    """
    args = (model, ref, pdb, check_bin, tmp, timeout, max_rel)
    rest = (fast_math, opts, ulp_entries, measured)
    held = {"truth": truth, "truth_measured": truth_measured,
            "truth_platform": truth_platform,
            "default_tier": default_tier, "strict_env": strict_env}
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
                 no_wa=False, fast_math=False, opts=None, ulp_entries=None,
                 measured=None, wa_gap=False, truth=None, truth_measured=None,
                 truth_platform=None, default_tier=False, strict_env=False):
    """Replay every point of one model.

    ulp_entries, measured, wa_gap, truth, truth_measured and truth_platform
    are as in check_point, over all points.

    A value that fails the ULP or the true-value gate does not stop the
    replay: the model fails with ULP_GATE, or TRUTH_GATE if any value is
    too far from its true value, and the detail lists every failing value
    of every point (gate_detail). Any other failure stops the replay at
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
    if measured is None:
        measured = {}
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

    def stop(status, detail):
        if over_gate is not None and status != "GATE":
            detail += "\n    " + over_gate[2]
        if failures:
            detail += "\n    " + gate_detail(failures)
        return (model, status, worst, worst_ulp, total, detail, notes)

    done = {}
    if opts:
        # One dict per point: the workers would race on a shared one.
        point_measured = {point: {} for point in POINTS}
        point_truth = {point: {} for point in POINTS}
        with concurrent.futures.ThreadPoolExecutor(len(POINTS)) as pool:
            done = {point: pool.submit(
                        check_point, model, stan, dj, check_bin, point,
                        ref["points"][str(point)], timeout, no_wa, strict,
                        fast_math, opts, ulp_entries,
                        point_measured[point], floored[point], notes, wa_gap,
                        truth, point_truth[point], point_failed[point],
                        truth_platform, max_rel, default_tier, strict_env)
                    for point in POINTS if str(point) in ref["points"]
                    and (model, point) not in QUARANTINED}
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
                                         timeout, fast_math, opts,
                                         strict_env=strict_env)
            if status != "OK":
                return stop(status, f"point {point}: {detail}")
            continue
        if pt is None:
            status, detail = probe_point(model, stan, dj, check_bin, point,
                                         timeout, fast_math, opts,
                                         strict_env=strict_env)
            if status != "OK":
                return stop(status, f"point {point}: {detail}")
            notes.append(f"UNREFERENCED {model} point {point}: ran clean, "
                         f"but nothing compared it against CmdStan")
            continue
        if point in done:
            status, rel, ulp, n, detail = done[point].result()
            for label, got in point_measured[point].items():
                measured[label] = max(measured.get(label, 0), got)
            for label, got in point_truth[point].items():
                truth_measured[label] = max(truth_measured.get(label, 0.0), got)
        else:
            status, rel, ulp, n, detail = check_point(
                model, stan, dj, check_bin, point, pt, timeout, no_wa, strict,
                fast_math, ulp_entries=ulp_entries,
                measured=measured, floored=floored[point], notes=notes,
                wa_gap=wa_gap, truth=truth, truth_measured=truth_measured,
                failed=point_failed[point], truth_platform=truth_platform,
                max_rel=max_rel, default_tier=default_tier,
                strict_env=strict_env)
        total += n
        failures += point_failed[point]
        if status != "OK":
            return stop(status, detail)
        # A point with failing values skips the checks below: the scaled
        # error of such a value would stop the replay and hide the others.
        if not point_failed[point]:
            # The values of a documented model that keep the clean gate get
            # the default-mode one in fast mode too.
            gate = (max(max_rel, WA_MAX_REL) if fast_math and floored[point]
                    else max_rel)
            if fast_math and model in FAST_HP_CHECKED:
                gate = max(gate, FAST_HP_CHECKED[model][0])
            if rel >= gate:
                # The other points still run, so that one replay measures
                # every value's distance from its true value.
                if over_gate is None:
                    over_gate = (rel, ulp,
                                 f"point {point}: {rel:.2e} ({ulp} ulp) "
                                 f"over {n} values, allowed {gate:.1e}, "
                                 f"worst at {detail[0]}")
                continue
        if floored[point] is None:
            worst, worst_ulp = max(worst, rel), max(worst_ulp, ulp)
    if over_gate is not None:
        worst, worst_ulp = over_gate[0], over_gate[1]
        return stop("GATE", over_gate[2])
    if failures:
        return (model, gate_status(failures), worst, worst_ulp, total,
                gate_detail(failures), notes)
    if ulp_entries or truth:
        notes += ledger_notes(model, ulp_entries or {}, measured, truth,
                              truth_measured)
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
# row}}. This is a check against a true value. The ledger holds the same
# entries to CmdStan, which differs by 14 to 16 ULP in the adjoint ODE
# sensitivity of the combined rate gradient, while both callback engines
# agree.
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
    # The ULP gate holds the models to their references on every platform,
    # and not only on the platform that recorded them.
    ulp_everywhere: bool = False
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
    "fixtures": Corpus(FIXTURES / "references.json.gz", None, mir=True,
                       ulp_everywhere=True),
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


def replay_corpus(name, selected, check_bin, passes, jobs, timeout,
                  target_platform=None, update_ledger=False, first_reasons=None,
                  strict_tier=False):
    """Replay a local corpus against its archive. Exit status.

    first_reasons is the --add-ulp-entries file's content, or None.
    When strict_tier is True (--strict or STANLI_STRICT=1), enforces the
    strict CmdStan 10-ULP ledger; otherwise runs under the default-tier
    contract (PR #752).
    """
    corpus = CORPORA[name]
    refs, _ = load_corpus_refs(corpus)
    target_platform = target_platform or native_platform()
    ledger_key = name + (" --fixture-passes" if passes else "")
    ledger = load_ulp_ledger()
    section = ulp_section(ledger, target_platform, ledger_key)
    measured = collections.defaultdict(dict)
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
        all_gated = gated_models({m: refs[m] for m in models}, target_platform,
                                 corpus.ulp_everywhere)
        if set(section) - all_gated:
            print("ULP ledger entries for models that this replay does not "
                  "gate: " + " ".join(sorted(set(section) - all_gated)))
            return 2
        gated = all_gated if strict_tier else set()
        if update_ledger and not gated:
            print(f"nothing in the {name} corpus is under the ULP gate on "
                  f"{target_platform}")
            return 2
        if first_reasons is not None:
            problems = first_entry_models(first_reasons,
                                          selected or sorted(models), gated)
            if problems:
                print("\n".join(problems))
                return 2
        if strict_tier:
            print(ulp_gate_banner(len(gated), section, target_platform,
                                  ledger_key))
        else:
            print(f"default tier ({ledger_key}): PR #752 contract "
                  f"(k={hp_contract.K}, kappa_max=2^19) + 1e-9 scaled error; "
                  f"strict 10-ULP CmdStan parity gate off (use --strict or "
                  f"STANLI_STRICT=1)")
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
                               1e-9, opts=opts,
                               ulp_entries=(section.get(model, {})
                                            if model in gated
                                            and model not in (first_reasons or {})
                                            else None),
                               measured=measured[model],
                               default_tier=not strict_tier,
                               strict_env=strict_tier)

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
        if update_ledger or first_reasons is not None:
            print("ULP ledger not updated: every model must pass first")
        return 1
    if update_ledger:
        write_ulp_ledger(ledger, target_platform, ledger_key, measured,
                         [m for m in selected or sorted(models) if m in gated])
        print(f"updated {ULP_LEDGER_PATH.relative_to(REPO)} for "
              f"{target_platform}, {ledger_key}")
    if first_reasons is not None:
        return report_first_entries(ledger, target_platform, ledger_key,
                                    measured, first_reasons)
    return 0


def report_first_entries(ledger, target_platform, corpus, measured, reasons):
    problems = add_first_entries(ledger, target_platform, corpus, measured,
                                 reasons)
    if problems:
        print("\n".join(problems))
        print("ULP ledger not updated: give every value over "
              f"{DEFAULT_ULP_BOUND} a reason, and no other")
        return 1
    print(f"wrote the entries of {len(reasons)} models to "
          f"{ULP_LEDGER_PATH.relative_to(REPO)} for {target_platform}, {corpus}")
    return 0


def ulp_gate_banner(gated, section, target_platform, corpus):
    if not gated:
        return (f"ULP gate off: no {corpus} reference was recorded on "
                f"{target_platform}")
    return (f"ULP gate: every value of {gated} {corpus} models within "
            f"{DEFAULT_ULP_BOUND} scaled ULP of CmdStan, {len(section)} models "
            f"with measured exceptions on {target_platform}")


def truth_gate_banner(truth, target_platform):
    entries = [entry for model in truth.values() for entry in model.values()]
    own = sum(target_platform in entry.get("platform_bounds", {})
              for entry in entries)
    return (f"true-value gate: {len(entries)} ledger entries of {len(truth)} "
            f"models within max(bound, {DEFAULT_ULP_BOUND}) scaled ULP of "
            f"their 80-digit values, or no farther from them than CmdStan, "
            f"on every platform; {own} of them have "
            f"their own bound on {target_platform}")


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
        print("ULP ledger not updated")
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
                    help="gate on lp and gradients (default 1e-9, or "
                         f"{FAST_MAX_REL:g} with --fast-math)")
    ap.add_argument("--strict", action="store_true",
                    help="replay under the strict tier (TESTING.md): set "
                         "STANLI_STRICT=1 for stanli_check and enforce the "
                         "10-ULP CmdStan parity ledger, except that a value "
                         "with a stored 80-digit true value is held to that "
                         "value and passes when it is no farther from it "
                         "than CmdStan; also selected when "
                         "STANLI_STRICT=1 is set in the environment")
    ap.add_argument("--fast-math", action="store_true",
                    help="replay with stanli_check --fast-math under the "
                         "fast-mode gate (TESTING.md): the gradient is "
                         "scored against its largest entry and the ULP "
                         "gate does not apply")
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
    ap.add_argument("--update-ulp-ledger", action="store_true",
                    help="after a passing replay, write the measured ULP "
                         "exceptions for this platform into "
                         f"{ULP_LEDGER_PATH.relative_to(REPO)}; existing "
                         "bounds only go down")
    ap.add_argument("--add-ulp-entries", type=pathlib.Path, metavar="REASONS",
                    help="after a passing replay, give the models in REASONS, "
                         "a JSON file of {model: {label: reason}}, new "
                         "ledger entries; a reason is a string or "
                         '{"reason": ..., "closer": "stanli", "cmdstan" or '
                         '"unknown"}, and a string means "unknown"; each '
                         "value over "
                         f"{DEFAULT_ULP_BOUND} needs a reason, or an "
                         "existing entry that it is within")
    ap.add_argument("--truth-bounds-from", type=pathlib.Path, nargs="+",
                    metavar="LOG",
                    help="raise the platform bounds of true values to the "
                         "TRUTH_MEASURED lines of replay logs, such as the "
                         "logs of a CI run, and replay nothing")
    args = ap.parse_intermixed_args()
    if args.truth_bounds_from:
        return write_truth_bounds(args.truth_bounds_from)
    if (args.update_ulp_ledger or args.add_ulp_entries) and (
            args.fast_math or args.no_wa):
        ap.error("--update-ulp-ledger and --add-ulp-entries measure the "
                 "strict build with write_array")
    if args.update_ulp_ledger and args.add_ulp_entries:
        ap.error("--update-ulp-ledger and --add-ulp-entries are separate runs")
    try:
        tier = resolve_tier(
            args.strict or args.update_ulp_ledger or bool(args.add_ulp_entries),
            args.fast_math)
    except ValueError as exc:
        ap.error(str(exc))
    strict_tier = tier == TIER_STRICT
    default_tier = tier == TIER_DEFAULT
    first_reasons = (load_first_entry_reasons(args.add_ulp_entries)
                     if args.add_ulp_entries else None)
    if args.corpus:
        if args.pdb or args.models:
            ap.error("--corpus takes models with --model")
        return replay_corpus(args.corpus, args.model, args.check.resolve(),
                             gen_fixtures.O1_PASSES if args.fixture_passes
                             else None, args.jobs,
                             args.timeout, args.target_platform,
                             args.update_ulp_ledger, first_reasons,
                             strict_tier=strict_tier)
    if args.pdb is None:
        ap.error("the posteriordb checkout is required without --corpus")
    if args.max_rel is None:
        args.max_rel = FAST_MAX_REL if args.fast_math else 1e-9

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
    if args.fast_math:
        print(f"fast mode: lp and gradient (against its largest entry) "
              f"within {args.max_rel:.0e}; other outputs within "
              f"{WA_MAX_REL:.0e}")
    if compiler:
        print(f"runtime compiler: {compiler}; references selected before evaluation")
    ledger = load_ulp_ledger()
    section = ulp_section(ledger, args.target_platform, "main")
    stale = set(section) - gated_models(refs, args.target_platform)
    if stale:
        print("ULP ledger entries for models that this replay does not gate: "
              + " ".join(sorted(stale)))
        return 2
    # Strict mode enforces the CmdStan 10-ULP ledger; default mode enforces
    # PR #752's default-tier contract (k=20, kappa_max=2^19) on true_values +
    # 1e-9 scaled error; fast mode and --no-wa keep their own gates.
    gated = (gated_models({m: refs[m] for m in models}, args.target_platform)
             if strict_tier and not args.no_wa else set())
    if args.update_ulp_ledger and not gated:
        print(f"no model of this replay is under the ULP gate on "
              f"{args.target_platform}")
        return 2
    if first_reasons is not None:
        problems = first_entry_models(first_reasons, models, gated)
        if problems:
            print("\n".join(problems))
            return 2
    if args.fast_math or args.no_wa:
        print("ULP gate off: fast mode and --no-wa replays keep their own gates")
    elif strict_tier:
        print(ulp_gate_banner(len(gated), section, args.target_platform, "main"))
    else:
        print(f"default tier: PR #752 contract (k={hp_contract.K}, "
              f"kappa_max=2^19) + {args.max_rel:.0e} scaled error; strict "
              f"10-ULP CmdStan parity gate off (use --strict or "
              f"STANLI_STRICT=1)")
    # The true values do not depend on the platform, so they hold on every
    # platform, also for the models that the ULP gate does not hold there.
    truth = ({} if args.fast_math or args.no_wa
             else truth_section(ledger, "main"))
    if not args.models and set(truth) - set(refs):
        print("true values for models with no reference: "
              + " ".join(sorted(set(truth) - set(refs))))
        return 2
    if truth:
        if default_tier:
            entries = sum(len(v) for v in truth.values())
            print(f"default true-value gate: {entries} ledger entries of "
                  f"{len(truth)} models under PR #752 contract "
                  f"(|y-t| <= max(k*U*S, |c-t|) or <= {DEFAULT_ULP_BOUND} "
                  f"ULP of CmdStan, k={hp_contract.K}, kappa_max=2^19)")
        else:
            print(truth_gate_banner(truth, args.target_platform))
    measured = {m: {} for m in models}
    truth_measured = {m: {} for m in models}
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="stanli_refs_"))
    failures, values = [], 0
    worst_overall = ("", 0.0, 0)
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        futs = [pool.submit(check_model, m, refs[m], pdb, check_bin, tmp,
                            args.timeout, args.max_rel, args.no_wa,
                            args.fast_math, None,
                            section.get(m, {}) if m in gated
                            and m not in (first_reasons or {}) else None,
                            measured[m], truth.get(m), truth_measured[m],
                            args.target_platform, default_tier, strict_tier)
                for m in models]
        for fut in concurrent.futures.as_completed(futs):
            model, status, rel, ulp, n, detail, notes = fut.result()
            for note in notes:
                print(note)
            if strict_tier:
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
        if args.update_ulp_ledger or first_reasons is not None:
            print("ULP ledger not updated: every model must pass first")
        return 1
    if args.update_ulp_ledger:
        write_ulp_ledger(ledger, args.target_platform, "main", measured,
                         [m for m in models if m in gated],
                         truth_measured=truth_measured)
        print(f"updated {ULP_LEDGER_PATH.relative_to(REPO)} for "
              f"{args.target_platform}, main")
    if first_reasons is not None:
        return report_first_entries(ledger, args.target_platform, "main",
                                    measured, first_reasons)
    return 0


if __name__ == "__main__":
    sys.exit(main())
