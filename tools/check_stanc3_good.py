#!/usr/bin/env python3
"""Replay every model in stanc3's test/integration/good against CmdStan.

Each model runs once through stanli_check at five points, and its log
density, gradient and write_array row are compared with CmdStan's answers
recorded in tests/stanc3_good/references.json.xz. A model where stanli
differs from CmdStan must have a matching entry in
tests/stanc3_good/ledger.json, and an entry that no longer matches fails
too, in either direction. Agreeing, including throwing the same error, needs
no entry.

Ordinary runs never touch CmdStan. `--record` rebuilds the references from
the pinned CmdStan. See tests/stanc3_good/README.md.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import lzma
import math
import os
import platform
import pathlib
import queue
import re
import subprocess
import sys
import tempfile
import time

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import check_batch  # noqa: E402
import check_status  # noqa: E402
from corpus_inventory import source_digest, stanc3_good_models  # noqa: E402
import toolchain  # noqa: E402
from verify_refs import pair_dev  # noqa: E402

SUITE = REPO / "tests" / "stanc3_good"
CORPUS = REPO / "deps" / "stanc3-src" / "test" / "integration" / "good"
DATA = SUITE / "data.json.gz"
REFERENCES = SUITE / "references.json.xz"
LEDGER = SUITE / "ledger.json"
NO_DATA_ALLOWLIST = SUITE / "no_data_allowlist.json"
OVERRIDES = SUITE / "overrides.json"
POINTS = (0, 1, 2, 3, 4)
MAX_REL = 1e-9
DECOMP_INVARIANTS = (
    "schur",
    "eigen",
    "eigenvectors",
    "svd",
    "svd_U",
    "svd_V",
)
DECOMP_TOL = 1e-9
TIMEOUT = 300.0
LEDGERED_TIMEOUT = 5.0
SCHEMA = 1

# Statuses where stanli does what CmdStan does, including throwing the same
# error; where there is no CmdStan answer to compare with; and the rest, which
# need a ledger entry. "points" is a model that ran on both sides with some
# points disagreeing.
AGREE_VALUES = ("verified",)
AGREE_ERRORS = ("rejected_both", "data_rejected")
NOT_CHECKABLE = ("cmdstan_timeout", "cmdstan_crashed", "data_unavailable",
                 "stanc_rejected")
DIVERGES = ("points", "data_message_mismatch", "unsupported",
            "one_side_threw", "timeout", "crashed")
POINT_VERDICTS = ("ok", "both_threw", "mismatch", "one_side_threw",
                  "message_mismatch", "wa_unsupported")
_RANK = {"points": 6, "data_message_mismatch": 6, "unsupported": 5,
         "one_side_threw": 2, "timeout": 1, "crashed": 0}
_AGREES_RANK = 9

def sha256(data):
    return hashlib.sha256(data).hexdigest()


def load_gz(path):
    """A .json.gz or .json.xz file."""
    raw = pathlib.Path(path).read_bytes()
    unpack = lzma.decompress if str(path).endswith(".xz") else gzip.decompress
    return json.loads(unpack(raw))


def write_xz(path, value):
    """xz: the references are 3x smaller than with gzip."""
    text = json.dumps(value, separators=(",", ":"), sort_keys=True,
                      allow_nan=False) + "\n"
    pathlib.Path(path).write_bytes(
        lzma.compress(text.encode(), preset=9 | lzma.PRESET_EXTREME))


def check_corpus(corpus=CORPUS):
    """The pinned stanc3 checkout, or an error. Never a skip."""
    if not corpus.is_dir():
        raise SystemExit(f"{corpus} is missing; run tools/dev_setup.sh")
    toolchain.require_stanc3_src(corpus)


def corpus_models(corpus=CORPUS):
    return stanc3_good_models(corpus)


def shard_models(models, shard):
    """The models of shard "index/count", or all of them for "".

    The shards take every count-th model. The slowest models are a few
    neighbours in the sorted list, so this puts them in different shards.
    """
    if not shard:
        return list(models)
    index, count = (int(x) for x in shard.split("/"))
    return list(models)[index::count]


def model_input(path, overrides, data, corpus=CORPUS):
    """(source path, data object or None) for one model."""
    override = overrides.get(path, {})
    source = (SUITE / override["source"] if "source" in override
              else corpus / path)
    if "data" in override:
        return source, json.loads((SUITE / override["data"]).read_text())
    # An entry CmdStan never accepted keeps its last rejected candidate. It
    # is still run: CmdStan's rejection is recorded and stanli has to reject
    # it the same way.
    return source, (data["models"].get(path) or {}).get("data")


def data_bytes(obj):
    return json.dumps(obj).encode()


# ---------------------------------------------------------------------------
# Process runner.


def run_process(argv, timeout):
    """(returncode, stdout, stderr) or None on timeout."""
    try:
        r = subprocess.run([str(a) for a in argv], capture_output=True,
                           text=True, encoding="utf-8", errors="replace",
                           timeout=timeout, cwd=REPO)
    except subprocess.TimeoutExpired:
        return None
    return r.returncode, r.stdout, r.stderr


# ---------------------------------------------------------------------------
# Comparison.


def message_core(message):
    """What stanli's message has to contain of CmdStan's.

    CmdStan wraps a message as "Exception: ... (in 'file', line N, ...)"
    and may nest it. The leading function name is dropped too: stanli may
    report the variant it called (dae_tol for dae).
    """
    text = message.replace(" | ", " ").replace("\n", " ")
    text = text.split("Exception: ")[-1]
    text = re.split(r" \(in '", text)[0]
    text = re.sub(r"^[\w:]+: ", "", text)
    return normalize(text)


def normalize(text):
    """Numbers and single element indices removed: the engines format
    numbers differently, and one side may name the element of a vectorized
    argument ("Scale parameter[2]") where the other's scalar overload does
    not. A multi-dimensional index ("[1, 1]") is kept. Boost names the type
    it evaluated in, which differs by platform, so the template argument of a
    boost::math function name and its parameter types are made uniform."""
    text = re.sub(
        r"(boost::math::\w+)<(long double|double|__float128)>\(([^)]*)\)",
        lambda m: f"{m[1]}<T>({re.sub(re.escape(m[2]), 'T', m[3])})",
        text or "")
    text = re.sub(r"-?\d+(\.\d+)?([eE][+-]?\d+)?", "N", text)
    text = text.replace("[N]", "")
    text = re.sub(r"\s+", " ", text).strip()
    return text.rstrip("!. ")


def messages_agree(cmdstan, stanli):
    core = message_core(cmdstan or "")
    got = normalize(stanli or "")
    return core in got if core else not got


def accepted(lp_grad):
    """Did this side return values? An all-NaN row counts as a refusal."""
    return bool(lp_grad) and check_status.accepted(lp_grad)


def compare_values(want, got, field, labels=None,
                   cmdstan_nan_zero_indices=None,
                   platform_nan_zero_indices=None,
                   truth_overrides=None,
                   skip_labels=None):
    """Mismatch descriptions for two lists of value strings."""
    if len(want) != len(got):
        return [f"{field} width CmdStan {len(want)}, stanli {len(got)}"]
    out = []
    seen_truth = set()
    for i, (a, b) in enumerate(zip(want, got)):
        fa, fb = float(a), float(b)
        label = labels[i] if labels else str(i)
        if skip_labels and label in skip_labels:
            continue
        if truth_overrides and label in truth_overrides:
            seen_truth.add(label)
            ft = float(truth_overrides[label])
            rel, _ = pair_dev(ft, fb)
            if rel > MAX_REL:
                out.append(f"{field}[{label}] stanli={b} "
                           f"truth={truth_overrides[label]} rel={rel:.17g}")
            continue
        if (cmdstan_nan_zero_indices and i >= 1 and
                i in cmdstan_nan_zero_indices and
                math.isnan(fa) and fb == 0.0):
            continue
        if (platform_nan_zero_indices and i >= 1 and
                i in platform_nan_zero_indices and
                ((math.isnan(fa) and fb == 0.0) or
                 (fa == 0.0 and math.isnan(fb)))):
            continue
        rel, _ = pair_dev(fa, fb)
        if rel > MAX_REL:
            out.append(f"{field}[{label}] stanli={b} CmdStan={a} "
                       f"rel={rel:.17g}")
    if truth_overrides:
        for label in sorted(set(truth_overrides) - seen_truth):
            out.append(f"{field} missing truth override column {label!r}")
    return out


def unsupported(record):
    """Is this stanli_check failure record stanli lacking a feature?

    The alternative is Stan Math rejecting the values, which on input
    CmdStan accepted is a disagreement and not a missing feature.
    """
    return record.get("error") in check_status.UNSUPPORTED


def _wa_unsupported(record):
    wa_meta = (record or {}).get("write_array")
    return bool(wa_meta) and not wa_meta.get("ok") and unsupported(wa_meta)


def _wa_map(wa):
    return {n: float(v) for n, v in zip(wa["names"], wa["values"])}


def _read_mat(m, prefix, is_complex, n=None):
    pat = re.compile(rf"^{re.escape(prefix)}\.(\d+)\.(\d+)"
                     + (r"\.(real|imag)$" if is_complex else r"$"))
    entries = {}
    rmax = cmax = 0
    labels = set()
    for k, v in m.items():
        mo = pat.match(k)
        if not mo:
            continue
        r, c = int(mo.group(1)) - 1, int(mo.group(2)) - 1
        rmax, cmax = max(rmax, r + 1), max(cmax, c + 1)
        labels.add(k)
        if is_complex:
            cur = entries.get((r, c), 0j)
            entries[(r, c)] = (complex(v, cur.imag) if mo.group(3) == "real"
                               else complex(cur.real, v))
        else:
            entries[(r, c)] = complex(v, 0.0)
    if not entries:
        return None, labels
    rows = n if n is not None else rmax
    cols = n if n is not None else cmax
    mat = [[entries.get((i, j), 0j) for j in range(cols)] for i in range(rows)]
    return mat, labels


def _read_vec(m, prefix, is_complex):
    pat = re.compile(rf"^{re.escape(prefix)}\.(\d+)"
                     + (r"\.(real|imag)$" if is_complex else r"$"))
    entries = {}
    n = 0
    labels = set()
    for k, v in m.items():
        mo = pat.match(k)
        if not mo:
            continue
        i = int(mo.group(1)) - 1
        n = max(n, i + 1)
        labels.add(k)
        if is_complex:
            cur = entries.get(i, 0j)
            entries[i] = (complex(v, cur.imag) if mo.group(2) == "real"
                          else complex(cur.real, v))
        else:
            entries[i] = complex(v, 0.0)
    if not entries:
        return None, labels
    return [entries.get(i, 0j) for i in range(n)], labels


def _mm(A, B):
    r, k, c = len(A), len(B), len(B[0])
    return [[sum(A[i][t] * B[t][j] for t in range(k)) for j in range(c)]
            for i in range(r)]


def _mh(A):
    r, c = len(A), len(A[0])
    return [[A[i][j].conjugate() for i in range(r)] for j in range(c)]


def _msub(A, B):
    return [[A[i][j] - B[i][j] for j in range(len(A[0]))]
            for i in range(len(A))]


def _mfrob(A):
    return math.sqrt(sum(abs(x) ** 2 for row in A for x in row))


def _meye(n):
    return [[1j * 0 + (1.0 if i == j else 0.0) for j in range(n)]
            for i in range(n)]


def _mdiff_diag(A):
    n = len(A)
    return math.sqrt(sum(abs(A[i][j]) ** 2 for i in range(n)
                         for j in range(n) if i != j))


def _multiset_close(a, b, tol):
    if len(a) != len(b):
        return False
    rem = list(b)
    for x in a:
        best = min(range(len(rem)), key=lambda i: abs(x - rem[i]))
        if abs(x - rem[best]) > tol:
            return False
        rem.pop(best)
    return True


def _col_rank(cols, tol=1e-7):
    """Numerical column rank via pivoted modified Gram-Schmidt (2 passes)."""
    if not cols:
        return 0
    n = len(cols[0])
    rem = [list(c) for c in cols]
    basis = []
    while rem:
        norms = [math.sqrt(sum(abs(x) ** 2 for x in v)) for v in rem]
        best = max(range(len(rem)), key=lambda i: norms[i])
        if norms[best] <= tol:
            break
        q = [x / norms[best] for x in rem.pop(best)]
        basis.append(q)
        for v in rem:
            for _ in range(2):
                dot = sum(q[i].conjugate() * v[i] for i in range(n))
                for i in range(n):
                    v[i] -= dot * q[i]
    return len(basis)


def _check_eigenspace_rank(V, ref_V, got_lams, ref_lams, name, tol, scale, errs):
    """Verify full-matrix and per-eigenvalue-cluster eigenvector span rank."""
    n = len(V)
    got_cols = [[V[i][j] for i in range(n)] for j in range(n)]
    ref_cols = [[ref_V[i][j] for i in range(n)] for j in range(n)]
    ref_rank = _col_rank(ref_cols)
    got_rank = _col_rank(got_cols)
    if got_rank < ref_rank:
        errs.append(
            f"decomp {name} rank-deficient eigenvectors "
            f"(rank {got_rank} < reference {ref_rank})")
        return
    cluster_tol = max(1e-7, tol * scale * 10.0)
    used = [False] * n
    for i in range(n):
        if used[i]:
            continue
        lam = ref_lams[i]
        ref_idx = [j for j in range(n) if abs(ref_lams[j] - lam) <= cluster_tol]
        for j in ref_idx:
            used[j] = True
        if len(ref_idx) <= 1:
            continue
        got_idx = [j for j in range(n) if abs(got_lams[j] - lam) <= cluster_tol]
        r_ref = _col_rank([ref_cols[j] for j in ref_idx])
        r_got = _col_rank([got_cols[j] for j in got_idx])
        if r_got < r_ref:
            errs.append(
                f"decomp {name} eigenspace cluster rank {r_got} < reference "
                f"{r_ref} for eigenvalue {lam}")


def _check_finite(A, name, errs):
    if any(not (math.isfinite(x.real) and math.isfinite(x.imag))
           for row in A for x in row):
        errs.append(f"decomp {name} contains non-finite value")
        return False
    return True


def verify_decomp_invariant(kind, ref_wa, got_wa, tol=DECOMP_TOL):
    """Check basis-invariant matrix decomposition properties.

    Returns (skip_labels, errors). Only the decomposition output columns are
    returned in skip_labels; inputs, lp, and lp_grad stay strictly compared.
    """
    rm, gm = _wa_map(ref_wa), _wa_map(got_wa)
    skip, errs = set(), []

    def check_unitary(U, name):
        n = len(U)
        err = _mfrob(_msub(_mm(_mh(U), U), _meye(n)))
        if err > tol * max(1.0, math.sqrt(n)):
            errs.append(f"decomp {name} not unitary (err={err:.3g})")

    def check_schur(A, U, T, name):
        if not (_check_finite(U, name + ".U", errs)
                and _check_finite(T, name + ".T", errs)):
            return
        n = len(A)
        scale = max(1.0, _mfrob(A))
        check_unitary(U, name + ".U")
        sub = math.sqrt(sum(abs(T[i][j]) ** 2 for i in range(n)
                            for j in range(i)))
        if sub > tol * scale:
            errs.append(f"decomp {name}.T not upper triangular ({sub:.3g})")
        rec = _mfrob(_msub(_mm(_mm(U, T), _mh(U)), A))
        if rec > tol * scale:
            errs.append(f"decomp {name} U*T*U^H != A ({rec:.3g})")

    def check_svd(A, U, s, V, ref_s, name):
        if not (_check_finite(U, name + ".U", errs)
                and _check_finite(V, name + ".V", errs)
                and _check_finite([s], name + ".s", errs)):
            return
        scale = max(1.0, _mfrob(A))
        check_unitary(U, name + ".U")
        check_unitary(V, name + ".V")
        s_real = [x.real for x in s]
        if any(abs(x.imag) > tol for x in s) or any(x < -tol for x in s_real):
            errs.append(f"decomp {name}.s invalid negative/complex entries")
        if any(s_real[i] + tol * scale < s_real[i + 1]
               for i in range(len(s_real) - 1)):
            errs.append(f"decomp {name}.s not non-increasing")
        if not _multiset_close(s, ref_s, tol * scale):
            errs.append(f"decomp {name}.s differs from reference")
        n = len(s)
        S = [[s[i] if i == j else 0j for j in range(n)] for i in range(n)]
        rec = _mfrob(_msub(_mm(_mm(U, S), _mh(V)), A))
        if rec > tol * scale:
            errs.append(f"decomp {name} U*diag(s)*V^H != A ({rec:.3g})")

    def check_svd_factor(A, Q, ref_Q, left, name):
        if not _check_finite(Q, name, errs):
            return
        gram = _mm(A, _mh(A)) if left else _mm(_mh(A), A)
        scale = max(1.0, _mfrob(gram))
        check_unitary(Q, name)
        got_d = _mm(_mm(_mh(Q), gram), Q)
        ref_d = _mm(_mm(_mh(ref_Q), gram), ref_Q)
        off = _mdiff_diag(got_d)
        if off > tol * scale:
            errs.append(f"decomp {name} Q^H*G*Q not diagonal ({off:.3g})")
        n = len(got_d)
        got_spec = [got_d[i][i].real for i in range(n)]
        ref_spec = [ref_d[i][i].real for i in range(n)]
        if any(got_spec[i] + tol * scale < got_spec[i + 1]
               for i in range(n - 1)):
            errs.append(f"decomp {name} singular spectrum not non-increasing")
        if any(abs(got_spec[i] - ref_spec[i]) > tol * scale
               for i in range(n)):
            errs.append(f"decomp {name} singular spectrum/order mismatch")

    if kind == "schur":
        A, _ = _read_mat(rm, "p_cmatrix", True)
        U, lu = _read_mat(gm, "transformed_param_cmatrix_tuple:1", True)
        T, lt = _read_mat(gm, "transformed_param_cmatrix_tuple:2", True)
        U0, l0 = _read_mat(gm, "transformed_param_cmatrix", True)
        skip |= lu | lt | l0
        if A is None or U is None or T is None or U0 is None:
            return skip, ["decomp schur missing expected matrices"]
        check_schur(A, U, T, "schur")
        if _check_finite(U0, "schur_u", errs):
            scale = max(1.0, _mfrob(A))
            check_unitary(U0, "schur_u")
            T0 = _mm(_mm(_mh(U0), A), U0)
            n = len(A)
            sub0 = math.sqrt(sum(abs(T0[i][j]) ** 2 for i in range(n)
                                 for j in range(i)))
            if sub0 > tol * scale:
                errs.append(f"decomp schur_u U^H*A*U not upper triangular "
                            f"({sub0:.3g})")
            if not _multiset_close([T0[i][i] for i in range(n)],
                                   [T[i][i] for i in range(n)], tol * scale):
                errs.append("decomp schur_u spectrum differs from T")
    elif kind == "eigen":
        A, _ = _read_mat(rm, "p_cmatrix", True)
        V, lv = _read_mat(gm, "tp_eigendec:1", True)
        ref_V, _ = _read_mat(rm, "tp_eigendec:1", True)
        d, ld = _read_vec(gm, "tp_eigendec:2", True)
        ref_d, _ = _read_vec(rm, "tp_eigendec:2", True)
        skip |= lv | ld
        if A is None or V is None or ref_V is None or d is None or ref_d is None:
            return skip, ["decomp eigen missing expected outputs"]
        if _check_finite(V, "eigen.V", errs) and _check_finite(
                [d], "eigen.d", errs):
            n = len(A)
            scale = max(1.0, _mfrob(A))
            for j in range(n):
                col = [V[i][j] for i in range(n)]
                nrm = math.sqrt(sum(abs(x) ** 2 for x in col))
                if abs(nrm - 1.0) > tol:
                    errs.append(f"decomp eigen.V col {j} norm={nrm:.3g}")
            D = [[d[i] if i == j else 0j for j in range(n)] for i in range(n)]
            rec = _mfrob(_msub(_mm(A, V), _mm(V, D)))
            if rec > tol * scale:
                errs.append(f"decomp eigen A*V != V*diag(d) ({rec:.3g})")
            if not _multiset_close(d, ref_d, tol * scale):
                errs.append("decomp eigen eigenvalues differ from reference")
            _check_eigenspace_rank(V, ref_V, d, ref_d, "eigen.V", tol, scale,
                                   errs)
    elif kind == "eigenvectors":
        A, _ = _read_mat(rm, "p_cmatrix", True)
        V, lv = _read_mat(gm, "transformed_param_matrix", True)
        ref_V, _ = _read_mat(rm, "transformed_param_matrix", True)
        skip |= lv
        if A is None or V is None or ref_V is None:
            return skip, ["decomp eigenvectors missing expected outputs"]
        if _check_finite(V, "eigenvectors.V", errs):
            n = len(A)
            scale = max(1.0, _mfrob(A))
            got_lams, ref_lams = [], []
            for j in range(n):
                rv = [ref_V[i][j] for i in range(n)]
                rav = [sum(A[i][k] * rv[k] for k in range(n))
                       for i in range(n)]
                ref_lams.append(sum(rv[i].conjugate() * rav[i]
                                    for i in range(n)))
                v = [V[i][j] for i in range(n)]
                nrm = math.sqrt(sum(abs(x) ** 2 for x in v))
                if abs(nrm - 1.0) > tol:
                    errs.append(f"decomp eigenvectors col {j} norm={nrm:.3g}")
                    continue
                av = [sum(A[i][k] * v[k] for k in range(n)) for i in range(n)]
                lam = sum(v[i].conjugate() * av[i] for i in range(n))
                got_lams.append(lam)
                res = math.sqrt(sum(abs(av[i] - lam * v[i]) ** 2
                                    for i in range(n)))
                if res > tol * scale:
                    errs.append(f"decomp eigenvectors col {j} residual "
                                f"{res:.3g}")
            if len(got_lams) == n:
                if not _multiset_close(got_lams, ref_lams, tol * scale):
                    errs.append(
                        "decomp eigenvectors Rayleigh spectrum differs from "
                        "reference")
                _check_eigenspace_rank(V, ref_V, got_lams, ref_lams,
                                       "eigenvectors.V", tol, scale, errs)
    elif kind == "svd":
        Ar, _ = _read_mat(rm, "p_matrix", False)
        Ur, lur = _read_mat(gm, "transformed_param_svd_tuple:1", False)
        sr, lsr = _read_vec(gm, "transformed_param_svd_tuple:2", False)
        Vr, lvr = _read_mat(gm, "transformed_param_svd_tuple:3", False)
        rsr, _ = _read_vec(rm, "transformed_param_svd_tuple:2", False)
        Ac, _ = _read_mat(rm, "p_cmatrix", True)
        Uc, luc = _read_mat(gm, "transformed_param_csvd_tuple:1", True)
        sc, lsc = _read_vec(gm, "transformed_param_csvd_tuple:2", False)
        Vc, lvc = _read_mat(gm, "transformed_param_csvd_tuple:3", True)
        rsc, _ = _read_vec(rm, "transformed_param_csvd_tuple:2", False)
        skip |= lur | lsr | lvr | luc | lsc | lvc
        if any(x is None for x in (Ar, Ur, sr, Vr, rsr, Ac, Uc, sc, Vc, rsc)):
            return skip, ["decomp svd missing expected outputs"]
        check_svd(Ar, Ur, sr, Vr, rsr, "svd_real")
        check_svd(Ac, Uc, sc, Vc, rsc, "svd_complex")
    elif kind in ("svd_U", "svd_V"):
        left = kind == "svd_U"
        Ar, _ = _read_mat(rm, "p_matrix", False)
        Qr, lr = _read_mat(gm, "transformed_param_matrix", False)
        rQr, _ = _read_mat(rm, "transformed_param_matrix", False)
        Ac, _ = _read_mat(rm, "p_cmatrix", True)
        Qc, lc = _read_mat(gm, "transformed_param_cmatrix", True)
        rQc, _ = _read_mat(rm, "transformed_param_cmatrix", True)
        skip |= lr | lc
        if any(x is None for x in (Ar, Qr, rQr, Ac, Qc, rQc)):
            return skip, [f"decomp {kind} missing expected outputs"]
        check_svd_factor(Ar, Qr, rQr, left, f"{kind}_real")
        check_svd_factor(Ac, Qc, rQc, left, f"{kind}_complex")
    else:
        return set(), [f"unknown decomp_invariant {kind!r}"]
    return skip, errs


def point_verdict(want, rec, section, cmdstan_nan_zero_indices=None,
                  lp_offset=0.0, platform_nan_zero_indices=None,
                  write_array_truth=None, decomp_invariant=None):
    """(verdict, details) for one point from its JSONL record."""
    if "threw" not in want and not accepted(want.get("lp_grad")):
        # An all-NaN row is how log_prob refuses without throwing.
        want = {"threw": ""}
    ok = rec.get("ok") if rec else None
    lp_grad = rec.get("lp_grad") if ok is True else None
    if "threw" in want:
        if ok is False:
            stanli_msg = rec.get("message", "")
            if messages_agree(want["threw"], stanli_msg):
                return "both_threw", []
            return "message_mismatch", [f"CmdStan: {want['threw']}",
                                        f"stanli: {stanli_msg}"]
        if ok is True and not accepted(lp_grad):
            if not lp_grad:
                return "one_side_threw", [
                    f"CmdStan threw: {want['threw']}",
                    "stanli returned ok without lp_grad"]
            if want["threw"]:
                return "one_side_threw", [
                    f"CmdStan threw: {want['threw']}",
                    "stanli returned all-NaN instead of throwing"]
            return "both_threw", []
        return "one_side_threw", [f"CmdStan threw: {want['threw']}",
                                  "stanli returned values"]
    if ok is not True or not lp_grad:
        msg = (rec or {}).get("message", "no output")
        return "one_side_threw", [f"stanli threw: {msg}",
                                  "CmdStan returned values"]
    if not accepted(lp_grad):
        return "one_side_threw", ["stanli returned all-NaN",
                                  "CmdStan returned values"]
    got_lp_grad = list(lp_grad)
    if lp_offset != 0.0 and got_lp_grad and math.isfinite(float(got_lp_grad[0])):
        got_lp_grad[0] = repr(float(got_lp_grad[0]) - lp_offset)
    details = compare_values(
        want["lp_grad"], got_lp_grad, "lp_grad",
        cmdstan_nan_zero_indices=cmdstan_nan_zero_indices,
        platform_nan_zero_indices=platform_nan_zero_indices)
    wa_want = want.get("wa")
    wa_got = rec.get("wa")
    wa_meta = rec.get("write_array")
    if (wa_got is None and wa_meta is None and (
            section.get("section") == "none" or section.get("columns") == 0)):
        wa_got = {"names": [], "values": []}
    if wa_want is not None:
        if "threw" in wa_want:
            if not wa_meta or wa_meta.get("ok") is not False:
                return "one_side_threw", [
                    f"CmdStan write_array threw: {wa_want['threw']}",
                    "stanli write_array did not"] + details
            msg = wa_meta.get("message", "")
            if not messages_agree(wa_want["threw"], msg):
                details.append(f"write_array messages: CmdStan "
                               f"{wa_want['threw']!r}, stanli {msg!r}")
                return ("mismatch" if len(details) > 1
                        else "message_mismatch"), details
        elif wa_got is None:
            why = (wa_meta or {}).get("message") or "no write_array output"
            if _wa_unsupported(rec):
                return ("mismatch" if details else "wa_unsupported"), [
                    f"stanli write_array unsupported: {why}"] + details
            return "one_side_threw", [f"stanli write_array threw: {why}",
                                      "CmdStan write_array returned values"
                                      ] + details
        elif wa_want["names"] != wa_got["names"]:
            details.append("write_array names differ: CmdStan "
                           f"{','.join(wa_want['names'])[:120]} stanli "
                           f"{','.join(wa_got['names'])[:120]}")
        else:
            skip_labels = None
            if decomp_invariant:
                skip_labels, inv_errs = verify_decomp_invariant(
                    decomp_invariant, wa_want, wa_got)
                details += inv_errs
            details += compare_values(wa_want["values"], wa_got["values"],
                                      "write_array", wa_want["names"],
                                      truth_overrides=write_array_truth,
                                      skip_labels=skip_labels)
    elif write_array_truth:
        for label in sorted(write_array_truth):
            details.append(
                f"write_array missing truth override column {label!r}")
    return ("mismatch" if details else "ok"), details


def classify(ref, run, unstable=(), status=None, cmdstan_nan_grad=None,
             write_array_truth=None, decomp_invariant=None):
    """(status, points, details) for one model.

    A `platform_dependent` override (`unstable`) maps point str -> list of
    `lp_grad` indices >= 1 where NaN <-> 0.0 variation is permitted across
    platforms (libm/long-double cancellation); lp, unlisted or non-zero
    values, and write_array are still checked strictly. For a point in
    `cmdstan_nan_grad` (mapping point str -> list of lp_grad indices >= 1),
    an exact 0.0 stanli gradient entry at a listed index counts as agreement
    where CmdStan produced NaN (e.g. erfc underflow to 0/0 on an unread
    transformed parameter), while lp, unlisted or non-zero values and
    write_array are still checked strictly. For a point in `write_array_truth`
    (mapping point str -> {col_name: true_value_str}), listed write_array
    columns are checked strictly (MAX_REL) against the stored mathematical
    true value instead of a catastrophically canceled CmdStan reference.

    status is one of the status groups above; points maps each non-ok point
    to its verdict when the status is "points". `run` is (returncode, stdout,
    stderr) or None for a timeout, and `status` the CheckStatus that run
    wrote.
    """
    records = status or check_status.CheckStatus()
    outcome = ref["outcome"]
    if outcome == "no_data":
        return "data_unavailable", {}, [ref.get("message", "")]
    if outcome == "timeout":
        return "cmdstan_timeout", {}, ["CmdStan did not finish"]
    if outcome == "crashed":
        return "cmdstan_crashed", {}, [ref.get("message", "")]
    if run is None:
        return "timeout", {}, ["stanli did not finish"]
    code, out, err = run
    if code not in (0, 1) or records.torn:
        tail = (err or out).strip().splitlines()[-1:] or [f"exit {code}"]
        return "crashed", {}, [f"exit {code}: {tail[0][:200]}"]
    comp = records.compile
    if outcome == "stanc_fail":
        if comp is not None and comp.get("ok") is False:
            return "stanc_rejected", {}, [ref["message"]]
        return "one_side_threw", {}, ["stanc rejects it, stanli compiled it"]
    if comp is not None and comp.get("ok") is False:
        msg = comp.get("message", "")
        if outcome == "data_fail":
            if messages_agree(ref["message"], msg):
                return "data_rejected", {}, [ref["message"]]
            if not unsupported(comp):
                return "data_message_mismatch", {}, [
                    f"CmdStan: {ref['message']}", f"stanli: {msg}"]
            return "unsupported", {}, [msg]
        if not unsupported(comp):
            return "one_side_threw", {}, [f"stanli rejects the data: {msg}"]
        return "unsupported", {}, [msg]
    if not records.points:
        tail = (err or out).strip().splitlines()[-1:] or [f"exit {code}"]
        return "crashed", {}, [f"exit {code}: {tail[0][:200]}"]
    if outcome == "data_fail":
        return "one_side_threw", {}, [
            f"CmdStan rejects the data: {ref['message']}",
            "stanli accepted it"]
    # Stan's log_prob<propto=true> is defined up to an additive constant.
    # If >= 2 accepted points with distinct reference lp share a constant
    # offset (e.g. Stage::Data pruning dropping -log(sqrt(2*pi)) in
    # lognormal_lupdf), verify lp(p) - lp(0) against ref_lp(p) - ref_lp(0).
    lp_pairs = []
    for k in POINTS:
        w = ref["points"][str(k)]
        rec = records.points.get(k) or {}
        gl_list = rec.get("lp_grad") if rec.get("ok") is True else None
        if ("threw" not in w and w.get("lp_grad")
                and accepted(w["lp_grad"])
                and gl_list and accepted(gl_list)):
            wl, gl = float(w["lp_grad"][0]), float(gl_list[0])
            if math.isfinite(wl) and math.isfinite(gl):
                lp_pairs.append((wl, gl))
    lp_offset = 0.0
    if (status is not None and status.has_propto
            and len(lp_pairs) >= 2 and len({w for w, _ in lp_pairs}) >= 2):
        w0, g0 = lp_pairs[0]
        if abs(g0 - w0) / max(1.0, abs(w0)) > 1e-9:
            cand = g0 - w0
            if all(not compare_values([repr(w)], [repr(g - cand)], "lp_grad")
                   for w, g in lp_pairs[1:]):
                lp_offset = cand
    section = records.write_array()
    verdicts, details = {}, []
    for k in POINTS:
        want = ref["points"][str(k)]
        if "values" in want.get("wa", {}) and "names" not in want["wa"]:
            want = dict(want, wa=dict(want["wa"], names=ref["wa_names"]))
        nan_zero = (set(cmdstan_nan_grad.get(str(k), ()))
                    if cmdstan_nan_grad else None)
        plat_nan_zero = (set(unstable.get(str(k), ()))
                         if isinstance(unstable, dict) else None)
        wa_truth = (write_array_truth.get(str(k))
                    if isinstance(write_array_truth, dict) else None)
        verdict, why = point_verdict(
            want, records.points.get(k), section,
            cmdstan_nan_zero_indices=nan_zero, lp_offset=lp_offset,
            platform_nan_zero_indices=plat_nan_zero,
            write_array_truth=wa_truth, decomp_invariant=decomp_invariant)
        verdicts[k] = verdict
        details += [f"point {k}: {w}" for w in why]
    bad = {str(k): v for k, v in verdicts.items()
           if v not in ("ok", "both_threw")}
    if bad:
        return "points", bad, details
    if all(v == "both_threw" for v in verdicts.values()):
        return "rejected_both", {}, [ref["points"]["0"].get(
            "threw", "log_prob returns NaN")]
    return "verified", {}, []


_LP_GRAD_RE = re.compile(r"^lp_grad\[(\d+)\]")
_REL_ERR_RE = re.compile(r"\brel=([^\s,]+)")


def _mismatch_allowed(msg, pattern):
    """Whether one point-mismatch detail matches an allowed_mismatches pattern.

    The special pattern "lp_grad[1:]" matches any gradient lane lp_grad[k]
    with integer k >= 1 and NEVER matches lp_grad[0] (the log density itself).
    """
    if pattern == "lp_grad[1:]":
        mo = _LP_GRAD_RE.match(msg)
        return mo is not None and int(mo.group(1)) >= 1
    return msg.startswith(pattern)


def ledger_verdict(status, points, entry, details=None):
    """None when the computed result matches the ledger, else a message."""
    if entry and "points" in entry:
        want = ("points", dict(entry["points"]))
    elif entry and "status" in entry:
        want = (entry["status"], {})
    else:
        want = None
    got = (status, points) if status in DIVERGES else None
    if entry and entry.get("decomp_invariant") and details:
        for d in details:
            _, sep, body = d.partition(": ")
            msg = body if sep else d
            if msg.startswith("decomp "):
                return f"REGRESSED: decomposition invariant failed: {d}"
    if want == got:
        if entry and entry.get("cause", "").startswith("UNTRIAGED"):
            return "ledger entry has no named cause"
        allowed = entry.get("allowed_mismatches") if entry else None
        if allowed and details:
            unexpected = []
            for d in details:
                _, sep, body = d.partition(": ")
                msg = body if sep else d
                if not any(_mismatch_allowed(msg, p) for p in allowed):
                    unexpected.append(d)
            if unexpected:
                return ("REGRESSED: unexpected mismatch outside "
                        f"allowed_mismatches: {unexpected[0]}")
        max_rel = entry.get("allowed_max_rel") if entry else None
        if max_rel is not None and details:
            for d in details:
                mo = _REL_ERR_RE.search(d)
                if mo is None:
                    return ("REGRESSED: mismatch lacks numeric rel= for "
                            f"allowed_max_rel={max_rel}: {d}")
                val = float(mo.group(1))
                if not (math.isfinite(val) and val <= float(max_rel)):
                    return (f"REGRESSED: mismatch rel={mo.group(1)} exceeds "
                            f"allowed_max_rel={max_rel}: {d}")
        return None
    describe = (lambda w: "agrees" if w is None
                else f"points {w[1]}" if w[0] == "points" else w[0])
    rank = (lambda w: _AGREES_RANK if w is None else _RANK.get(w[0], -1))
    if rank(got) > rank(want):
        kind = "improved; update the ledger entry"
    elif rank(got) < rank(want):
        kind = "REGRESSED"
    else:
        kind = "changed"
    return f"{kind}: ledger says {describe(want)}, now {describe(got)}"


# ---------------------------------------------------------------------------
# Replay.


def replay_one(path, ctx, worker=None, data_file=None):
    source, data = model_input(path, ctx["overrides"], ctx["data"])
    ref = ctx["refs"]["models"].get(path)
    entry = ctx["ledger"].get(path)
    if ref is None:
        return path, None, {}, [], "no reference; run --record"
    if ref["source_sha256"] != source_digest(source):
        return path, None, {}, [], "source changed; re-record"
    blob = None if data is None else data_bytes(data)
    if (sha256(blob) if blob else None) != ref.get("data_sha256"):
        return path, None, {}, [], "data changed; re-record"
    started = time.monotonic()
    run = None
    if ref["outcome"] in ("ok", "data_fail", "stanc_fail"):
        timeout = (LEDGERED_TIMEOUT if entry and entry.get("status") in
                   ("timeout",) else ctx["timeout"])
        if worker is not None:
            data_file.write_bytes(blob)
            resp, err_kind, detail = worker.request({
                "id": path,
                "model": str(source),
                "data": str(data_file),
                "points": list(POINTS),
                "wa_values": True,
                "jit_bits": False,
            }, timeout=timeout)
            if err_kind == "timeout":
                run = None
                records = check_status.CheckStatus()
            elif err_kind is not None:
                run = (1, "", detail)
                records = check_status.CheckStatus()
            else:
                run = (resp["returncode"], resp["stdout"], resp["stderr"])
                records = check_batch.status_from_text(
                    resp.get("status_jsonl", ""))
        else:
            with tempfile.TemporaryDirectory(prefix="stanc3_good_") as work:
                data_path = pathlib.Path(work) / "data.json"
                data_path.write_bytes(blob)
                status_file = pathlib.Path(work) / "status.jsonl"
                run = run_process([ctx["check"], source, data_path, "--points",
                                   ",".join(map(str, POINTS)), "--wa-values",
                                   "--status-json", status_file],
                                  timeout)
                records = check_status.read(status_file)
    else:
        records = check_status.CheckStatus()
    override = ctx["overrides"].get(path, {})
    status, points, details = classify(
        ref, run, override.get("platform_dependent"), records,
        override.get("cmdstan_nan_grad"),
        override.get("write_array_truth"),
        entry.get("decomp_invariant") if entry else None)
    problem = ledger_verdict(status, points, entry, details)
    ctx["seconds"][path] = time.monotonic() - started
    return path, status, points, details, problem


def replay(models, ctx, jobs, verbose=False, batch=False):
    failures, counts, groups = [], {}, dict.fromkeys(
        ("values", "errors", "not checkable", "ledgered"), 0)

    def handle(item):
        path, status, points, details, problem = item
        counts[status] = counts.get(status, 0) + 1
        ctx["results"][path] = (status, points, details)
        if problem:
            failures.append((path, problem, details))
        else:
            groups["values" if status in AGREE_VALUES
                   else "errors" if status in AGREE_ERRORS
                   else "not checkable" if status in NOT_CHECKABLE
                   else "ledgered"] += 1

    if batch:
        n_workers = max(1, min(jobs, len(models) or 1))
        with tempfile.TemporaryDirectory(prefix="stanc3_good_batch_") as work:
            slots = []
            slot_q = queue.Queue()
            for w in range(n_workers):
                slot = (check_batch.BatchWorker([ctx["check"], "--batch"],
                                                cwd=REPO),
                        pathlib.Path(work) / f"data_{w}.json")
                slots.append(slot)
                slot_q.put(slot)

            def run_batch(p):
                worker, data_file = slot_q.get()
                try:
                    return replay_one(p, ctx, worker=worker,
                                      data_file=data_file)
                finally:
                    slot_q.put((worker, data_file))

            try:
                with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
                    for item in pool.map(run_batch, models):
                        handle(item)
            finally:
                for worker, _ in slots:
                    worker.close()
    else:
        with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
            for item in pool.map(lambda p: replay_one(p, ctx), models):
                handle(item)
    for path, problem, details in failures:
        print(f"FAIL {path}: {problem}")
        for line in details[:12]:
            print(f"    {line}")
        if len(details) > 12:
            print(f"    ... {len(details) - 12} more")
    if verbose:
        print(", ".join(f"{k}={v}" for k, v in sorted(
            counts.items(), key=lambda kv: str(kv[0]))))
    print(f"{len(models)} models: {groups['values']} agree on values, "
          f"{groups['errors']} agree on errors, {groups['not checkable']} "
          f"not checkable, {groups['ledgered']} ledgered divergences, "
          f"{len(failures)} failures")
    return failures


def no_data_problems(refs, allowlist):
    """Fail loudly on any unlisted or stale no_data model."""
    actual = {p for p, r in refs["models"].items() if r.get("outcome") == "no_data"}
    allowed = allowlist.get("models", {})
    problems = [f"unlisted no_data model (add to no_data_allowlist.json): {p}"
                for p in sorted(actual - set(allowed))]
    problems += [f"stale no_data_allowlist.json entry: {p}"
                 for p in sorted(set(allowed) - actual)]
    problems += [f"no_data_allowlist.json entry {p} needs a named reason"
                 for p, reason in sorted(allowed.items())
                 if not isinstance(reason, str) or not reason.strip()
                 or reason.strip().startswith("UNTRIAGED")]
    return problems


def validate_ledger(ledger, known_models, statuses, point_verdicts,
                    valid_points=None, check_cause=False):
    """Validate ledger.json entries for both check_stanc3_good.py and
    gen_stanc3_good_data.py."""
    problems = []
    if not isinstance(ledger, dict):
        return ["ledger is not a JSON object"]
    for path in sorted(set(ledger) - set(known_models)):
        problems.append(f"ledger entry for unknown model: {path}")
    for path, entry in sorted(ledger.items()):
        if not isinstance(entry, dict):
            problems.append(f"ledger entry {path} is not an object")
            continue
        cause = entry.get("cause")
        if check_cause:
            if not isinstance(cause, str) or not cause.strip():
                problems.append(f"ledger entry {path} needs a non-empty cause")
            elif cause.startswith("UNTRIAGED"):
                problems.append(f"ledger entry {path} has UNTRIAGED cause")
        has_cause = "cause" in entry
        has_status = "status" in entry
        has_points = "points" in entry
        has_decomp = "decomp_invariant" in entry
        if not has_cause or (has_status and (has_points or has_decomp)) or not (
                has_status or has_points or has_decomp):
            problems.append(
                f"ledger entry {path} needs a cause and status or "
                "points/decomp_invariant")
            continue
        if has_status and entry["status"] not in statuses:
            problems.append(
                f"ledger entry {path}: unknown status {entry['status']!r}")
        if has_decomp and entry["decomp_invariant"] not in DECOMP_INVARIANTS:
            problems.append(
                f"ledger entry {path}: unknown decomp_invariant "
                f"{entry['decomp_invariant']!r}")
        if has_points:
            pts = entry["points"]
            if (not isinstance(pts, dict) or not pts
                    or (valid_points is not None
                        and not set(pts) <= valid_points)
                    or not set(pts.values()) <= set(point_verdicts)):
                problems.append(f"ledger entry {path}: invalid points {pts!r}")
        if "allowed_mismatches" in entry:
            am = entry["allowed_mismatches"]
            if (not isinstance(am, list) or not am
                    or any(not isinstance(p, str) or not p for p in am)):
                problems.append(
                    f"ledger entry {path}: allowed_mismatches must be a "
                    "non-empty list of non-empty strings")
            elif "lp_grad[" in am:
                problems.append(
                    f"ledger entry {path}: allowed_mismatches must not use "
                    "broad 'lp_grad[' (use 'lp_grad[1:]' to keep lp_grad[0] "
                    "strictly checked)")
        if "allowed_max_rel" in entry:
            mr = entry["allowed_max_rel"]
            if (isinstance(mr, bool) or not isinstance(mr, (int, float))
                    or not (math.isfinite(mr) and mr >= 0)):
                problems.append(
                    f"ledger entry {path}: allowed_max_rel must be a finite "
                    "non-negative number")
    return problems


def inventory_problems(models, refs, ledger, overrides, no_data_allowlist=None):
    known = set(models)
    problems = [f"reference for unknown model {p}"
                for p in sorted(set(refs["models"]) - known)]
    problems += [f"no reference for {p}" for p in sorted(known - set(refs["models"]))]
    problems += [f"override for unknown model {p}"
                 for p in sorted(set(overrides) - known)]
    if no_data_allowlist is not None:
        problems += no_data_problems(refs, no_data_allowlist)
    for path, entry in overrides.items():
        if "platform_dependent" in entry:
            pd = entry["platform_dependent"]
            if (not isinstance(pd, dict) or not pd or any(
                    not isinstance(idxs, list) or not idxs or any(
                        not isinstance(i, int) or i < 1 for i in idxs)
                    for idxs in pd.values())):
                problems.append(
                    f"override {path}: platform_dependent must map point str "
                    "to non-empty list of lp_grad indices >= 1")
        if "write_array_truth" in entry:
            wat = entry["write_array_truth"]
            ok_wat = isinstance(wat, dict) and bool(wat)
            if ok_wat:
                for pt_k, cols in wat.items():
                    if (not isinstance(pt_k, str) or pt_k not in {str(p) for p in POINTS}
                            or not isinstance(cols, dict) or not cols):
                        ok_wat = False
                        break
                    for col, val in cols.items():
                        if not isinstance(col, str) or not col or not isinstance(val, str):
                            ok_wat = False
                            break
                        try:
                            if not math.isfinite(float(val)):
                                ok_wat = False
                                break
                        except ValueError:
                            ok_wat = False
                            break
                    if not ok_wat:
                        break
            if not ok_wat:
                problems.append(
                    f"override {path}: write_array_truth must map point str "
                    "to non-empty dict of col_name -> finite numeric str")
        copy = entry.get("copy")
        if copy and path in known and (
                source_digest(SUITE / copy) != source_digest(CORPUS / path)):
            problems.append(f"override copy {copy} differs from upstream "
                            f"{path}; a changed source is a 'source' override")
    problems += validate_ledger(ledger, known, DIVERGES[1:],
                                POINT_VERDICTS[2:])
    return problems


def update_ledger(ledger, results):
    """Rewrite the ledger from this run, keeping causes that still apply."""
    out = {}
    for path, (status, points, details) in sorted(results.items()):
        if status not in DIVERGES:
            continue
        old = ledger.get(path, {})
        entry = ({"points": points} if status == "points"
                 else {"status": status})
        if {k: old.get(k) for k in entry} == entry and "cause" in old:
            entry["cause"] = old["cause"]
        elif status == "data_message_mismatch":
            entry["cause"] = "UNTRIAGED: " + " / ".join(details)[:400]
        elif status == "points" and set(points.values()) == {"wa_unsupported"}:
            entry["cause"] = details[0].split(": ", 1)[1][:300]
        elif status != "unsupported":
            entry["cause"] = "UNTRIAGED: " + "; ".join(details[:3])[:300]
        else:
            entry["cause"] = (details[0] if details else status)[:300]
        out[path] = entry
    return out


# ---------------------------------------------------------------------------
# Recording. Only this path touches CmdStan.


def check_record_scope(same_driver, args, recorded):
    """Exit unless this recording may keep the models it does not record.

    The references hold one ref_driver_sha256 for the whole corpus. When
    the driver changed, a recording of part of the corpus would stamp the
    new digest on rows that the old driver recorded, so --filter and
    --shard both need the whole corpus then.
    """
    if not same_driver and (args.filter or args.shard) and recorded:
        raise SystemExit("ref_driver.cpp or check_protocol.hpp changed: "
                         "re-record the whole corpus, without --filter "
                         "or --shard")


def record(models, ctx, args):
    import cmdstan_ref  # only --record touches CmdStan
    toolchain.require_pinned_toolchain(args.cmdstan, args.stanc)
    flags_file = args.ref_objs / "FLAGS"
    if flags_file.exists():
        flags = json.loads(flags_file.read_text())
        compile_flags = flags["compile"]
        link_tail = flags["link_tail"][:-2]  # drop the "-o ref" placeholder
    else:
        whole = cmdstan_ref.compile_cmd(args.cmdstan, "M", "D", "E")
        compile_flags = whole[:whole.index("-include")]
        link_tail = whole[whole.index("D") + 1:whole.index("-o")]
        flags = {}
    stanc_args = flags.get("stanc_args", [])
    default_opt = next((f for f in compile_flags if f.startswith("-O")), "")
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    driver = REPO / "tools" / "ref_driver.cpp"
    driver_o = cmdstan_ref.compile_driver_object(
        driver, compile_flags, work, name="ref_driver", run=must)

    def model_object(path, source):
        sha = sha256(source.read_bytes())
        model_ident = cmdstan_ref.driver_identity(
            driver, compile_flags, link_tail=tuple(link_tail),
            model_sha256=sha, extra=(("stanc_args", " ".join(stanc_args)),))
        local_key = model_ident.digest("model")[:24]
        for candidate in (args.ref_objs / sha, work / "objs" / local_key):
            status = candidate / "status"
            if status.exists():
                return candidate, status.read_text().strip()
        if not args.build_objects and (
                "source" not in ctx["overrides"].get(path, {})):
            # The large function-signature models need several GB each to
            # compile; building them here beside the prebuild swaps the
            # machine. Only adapted sources, which are small, build here.
            raise RuntimeError(f"{path}: no CmdStan object in {args.ref_objs}")
        obj = work / "objs" / local_key
        obj.mkdir(parents=True, exist_ok=True)
        r = run_process([args.stanc, *stanc_args, source,
                         f"--o={obj / 'model.hpp'}"], 600)
        if r is None or r[0]:
            status = "stanc_fail: " + (r[2] or r[1] if r else "timeout").strip()
        else:
            r = run_process([*compile_flags, "-x", "c++", "-c",
                             obj / "model.hpp", "-o", obj / "model.o"], 1800)
            status = ("ok" if r and not r[0] else
                      "cc_fail: " + ((r[2] if r else "timeout")[-2000:]))
        opt = next((f for f in compile_flags if f.startswith("-O")), "")
        (obj / "opt").write_text(opt + "\n")
        (obj / "status").write_text(status + "\n")
        return obj, status

    def record_one(path):
        source, data = model_input(path, ctx["overrides"], ctx["data"])
        entry = {"source_sha256": source_digest(source)}
        if data is None:
            given = ctx["data"]["models"].get(path, {})
            return path, dict(entry, outcome="no_data", message=strip_paths(
                first_line(given.get("note", "")) or "no data"))
        blob = data_bytes(data)
        entry["data_sha256"] = sha256(blob)
        obj, status = model_object(path, source)
        # Objects without an opt file were built with FLAGS as given.
        opt_file = obj / "opt"
        entry["cmdstan_opt"] = (opt_file.read_text().strip()
                                if opt_file.exists() else default_opt)
        if status.startswith("stanc_fail"):
            return path, dict(entry, outcome="stanc_fail",
                              message=strip_paths(first_line(
                                  status[len("stanc_fail: "):])))
        if status != "ok":
            raise RuntimeError(f"{path}: CmdStan build failed: {status}")
        exe_ident = cmdstan_ref.driver_identity(
            driver, compile_flags, link_tail=tuple(link_tail),
            model_sha256=obj.name)
        exe_key = exe_ident.digest("exe")[:16]
        exe = work / "bin" / f"{obj.name[:24]}-{exe_key}"
        if not exe.exists():
            cmdstan_ref.link_prebuilt_exe(
                obj / "model.o", driver_o, link_tail, exe,
                run=lambda cmd: subprocess.CompletedProcess(
                    cmd, 0 if must(cmd) is None else 0))
        with tempfile.TemporaryDirectory(prefix="stanc3_good_ref_") as tmp:
            data_file = pathlib.Path(tmp) / "data.json"
            data_file.write_bytes(blob)
            status_file = pathlib.Path(tmp) / "status.jsonl"
            r = run_process([exe, data_file, "--points",
                             ",".join(map(str, POINTS)),
                             "--status-json", status_file], args.ref_timeout)
            records = check_status.read(status_file)
        if r is None:
            return path, dict(entry, outcome="timeout")
        if records.compile is not None and records.compile.get("ok") is False:
            return path, dict(entry, outcome="data_fail",
                              message=strip_paths(
                                  records.compile.get("message", "")))
        if (records.torn or set(records.points) != set(POINTS)
                or r[0] not in (0, 1)):
            tail = (r[2] or r[1]).strip().splitlines()[-1:] or [f"exit {r[0]}"]
            return path, dict(entry, outcome="crashed",
                              message=strip_paths(
                                  f"exit {r[0]}: {tail[0][:300]}"))
        points = {}
        for k in POINTS:
            rec = records.points[k]
            if rec.get("ok") is not True:
                points[str(k)] = {"threw": strip_paths(
                    rec.get("message", "no output"))}
                continue
            pt = {"lp_grad": rec["lp_grad"]}
            wa = rec.get("wa")
            wa_meta = rec.get("write_array")
            if wa is not None:
                pt["wa"] = {"names": wa["names"], "values": wa["values"]}
            elif wa_meta is not None and wa_meta.get("ok") is False:
                pt["wa"] = {"threw": strip_paths(wa_meta.get("message", ""))}
            else:
                raise RuntimeError(f"{path}: no write_array output at {k}")
            points[str(k)] = pt
        named = [p["wa"] for p in points.values() if "names" in p.get("wa", {})]
        if named and all(w["names"] == named[0]["names"] for w in named):
            # One copy of the column names; they are most of the file.
            entry["wa_names"] = named[0]["names"]
            for w in named:
                del w["names"]
        return path, dict(entry, outcome="ok", points=points)

    done = 0
    known = set(corpus_models())
    models_out = {p: e for p, e in ctx["refs"]["models"].items() if p in known}
    prev_tc = ctx["refs"].get("toolchain", {})
    cur_commits = {
        key + "_commit": toolchain.git_head(args.cmdstan / sub)
        for key, sub in (("cmdstan", ""), ("stan", "stan"),
                         ("math", "stan/lib/stan_math"))
    }
    same_driver = (
        prev_tc.get("ref_driver_sha256") == cmdstan_ref.driver_digest(driver)
        and all(prev_tc.get(k) == v for k, v in cur_commits.items())
    )
    check_record_scope(same_driver, args, ctx["refs"]["models"])
    if same_driver and not args.all:
        models = [m for m in models if stale(m, ctx)]
    print(f"recording {len(models)} models", flush=True)

    def guarded(path):
        try:
            return record_one(path)
        except RuntimeError as error:
            return path, error

    errors = []
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        for path, entry in pool.map(guarded, models):
            if isinstance(entry, RuntimeError):
                errors.append(str(entry))
                print(f"NOT RECORDED {entry}", flush=True)
            else:
                models_out[path] = entry
            done += 1
            if done % 50 == 0:
                print(f"recorded {done}/{len(models)}", flush=True)
    if errors and not same_driver and ctx["refs"]["models"]:
        # A model that failed keeps the row that the old driver recorded.
        # Writing the new ref_driver_sha256 beside that row would make a
        # retry treat it as current and skip it, so keep the old file and
        # let the retry record the whole corpus again. A first recording
        # has no old rows, so it writes the rows that succeeded.
        print(f"left {REFERENCES.name} untouched: ref_driver.cpp or "
              "check_protocol.hpp changed and some models were not "
              "recorded; fix them and record the whole corpus again",
              flush=True)
        return errors
    stanc = pathlib.Path(args.stanc)
    provenance = {
        "stanc_sha256": toolchain.sha256_file(stanc),
        "stanc_version": run_process([stanc, "--version"], 30)[1].strip(),
        "stanc_args": stanc_args,
        "stanc3_src": toolchain.pins()["STANC3_SRC_SHA"],
        "compiler": run_process(["clang++", "--version"], 30)[1].splitlines()[0],
        "flags": [f for f in compile_flags[1:]
                  if not f.startswith(("-I", "-O"))],
        "ref_driver_sha256": cmdstan_ref.driver_digest(driver),
        "platform": f"{platform.system()} {platform.machine()}",
    }
    for key, sub in (("cmdstan", ""), ("stan", "stan"),
                     ("math", "stan/lib/stan_math")):
        provenance[key + "_commit"] = toolchain.git_head(args.cmdstan / sub)
    write_xz(REFERENCES, {"schema": SCHEMA, "toolchain": provenance,
                          "models": dict(sorted(models_out.items()))})
    ctx["refs"] = load_gz(REFERENCES)
    return errors


def strip_paths(message):
    """A message without the recording machine's directories."""
    return re.sub(r"(/[^\s'\"]+/)([^/\s'\"]+\.(stan|hpp))", r"\2", message)


def stale(path, ctx):
    """Whether a model's recorded inputs differ from the current ones."""
    ref = ctx["refs"]["models"].get(path)
    if ref is None:
        return True
    source, data = model_input(path, ctx["overrides"], ctx["data"])
    data_sha = None if data is None else sha256(data_bytes(data))
    return (ref["source_sha256"] != source_digest(source)
            or ref.get("data_sha256") != data_sha)


def first_line(text):
    lines = (text or "").strip().splitlines()
    return lines[0][:300] if lines else ""


def must(argv):
    r = subprocess.run([str(a) for a in argv], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(" ".join(map(str, argv[:3])) + " failed:\n"
                           + (r.stderr or r.stdout)[-3000:])


# ---------------------------------------------------------------------------


def main(argv=None):
    global REFERENCES, LEDGER
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", type=pathlib.Path, default=REPO / "build-rel")
    ap.add_argument("--shard", default="",
                    help="I/N: replay the models whose sorted index is I mod N")
    ap.add_argument("--filter", default="",
                    help="substring of the model path")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 8) - 4))
    ap.add_argument("--batch", action="store_true",
                    help="reuse persistent stanli_check --batch worker(s)")
    ap.add_argument("--timeout", type=float, default=TIMEOUT)
    ap.add_argument("--update-ledger", action="store_true",
                    help="rewrite the ledger from this run (whole corpus only)")
    ap.add_argument("--record", action="store_true",
                    help="record CmdStan references, then replay")
    ap.add_argument("--cmdstan", type=pathlib.Path, default=REPO / "deps/cmdstan")
    ap.add_argument("--stanc", type=pathlib.Path,
                    default=toolchain.PINNED_STANC)
    ap.add_argument("--ref-objs", type=pathlib.Path,
                    default=REPO.parent / "stanc3-ref-objs",
                    help="prebuilt CmdStan model objects, <sha>/model.o")
    ap.add_argument("--work", type=pathlib.Path,
                    default=REPO / "build-stanc3-ref",
                    help="recorder cache: objects it builds, driver, binaries")
    ap.add_argument("--build-objects", action="store_true",
                    help="with --record, compile missing CmdStan model "
                         "objects (several GB each for the largest models; "
                         "use a small --jobs)")
    ap.add_argument("--all", action="store_true",
                    help="with --record, re-record models whose inputs and "
                         "driver are unchanged too")
    ap.add_argument("--ref-timeout", type=float, default=600.0)
    ap.add_argument("--data", type=pathlib.Path, default=DATA)
    ap.add_argument("--references", type=pathlib.Path, default=REFERENCES)
    ap.add_argument("--ledger", type=pathlib.Path, default=LEDGER)
    ap.add_argument("--times", action="store_true",
                    help="print the slowest models")
    args = ap.parse_args(argv)
    REFERENCES, LEDGER = args.references, args.ledger

    check_corpus()
    models = corpus_models()
    data = load_gz(args.data)
    ledger = json.loads(LEDGER.read_text()) if LEDGER.exists() else {}
    overrides = json.loads(OVERRIDES.read_text())
    ctx = {"overrides": overrides, "data": data, "ledger": ledger,
           "check": next((p.resolve() for p in (
               args.build / "stanli_check", args.build / "stanli_check.exe")
               if p.exists()), args.build / "stanli_check"),
           "timeout": args.timeout, "seconds": {}, "results": {},
           "refs": (load_gz(REFERENCES) if REFERENCES.exists()
                    else {"models": {}})}
    selected = shard_models([m for m in models if args.filter in m],
                            args.shard)

    if args.record:
        args.cmdstan, args.stanc = args.cmdstan.resolve(), args.stanc.resolve()
        if record(selected, ctx, args):
            print("some models were not recorded; see NOT RECORDED above")
            return 1

    problems = []
    if ctx["refs"].get("schema", SCHEMA) != SCHEMA:
        problems.append("unknown reference schema")
    no_data_allowlist = (json.loads(NO_DATA_ALLOWLIST.read_text())
                         if NO_DATA_ALLOWLIST.exists() else {"models": {}})
    problems += inventory_problems(models, ctx["refs"], ledger, overrides,
                                   no_data_allowlist=no_data_allowlist)
    for p in problems:
        print("FAIL", p)
    if not ctx["check"].exists():
        print(f"FAIL no stanli_check at {ctx['check']}")
        return 1
    failures = replay(selected, ctx, args.jobs, args.times, batch=args.batch)
    if args.times:
        for path, sec in sorted(ctx["seconds"].items(),
                                key=lambda kv: -kv[1])[:15]:
            print(f"  {sec:6.2f}s {path}")
    if args.update_ledger:
        if args.filter or args.shard:
            print("--update-ledger needs the whole corpus")
            return 2
        LEDGER.write_text(json.dumps(update_ledger(ledger, ctx["results"]),
                                     indent=1, sort_keys=True) + "\n")
        print(f"wrote {LEDGER.relative_to(REPO)}")
        return 0
    return 1 if failures or problems else 0


if __name__ == "__main__":
    sys.exit(main())
