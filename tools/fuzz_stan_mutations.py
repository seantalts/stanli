#!/usr/bin/env python3
"""Seeded structural Stan-source mutation fuzzer with 4-way, FD, and metamorphic checking.

Generates valid mutated Stan programs exercising control-flow x feature
interactions:
  - adaptive while loops with break / continue and post-exit int/real mutations
  - static data ints localized into runtime-mutated locals under if (p > t)
  - static slices rewritten to runtime-bounded slices v[lo:hi]
  - bounded runtime-sized vector[k] / matrix[k, k] containers and linalg/MVN
  - for <-> while structural swaps
  - effectful user-defined _lp helpers in densities, ternaries, and && / ||
  - discrete integer densities on runtime-mutated local ints
  - runtime if / reject() guards and guarded domain expressions

Also supports semantics-preserving metamorphic checks comparing static seed
oracles against runtime-bounded / runtime-sliced / poisoned-tail /
for<->while mutants via libstanli's public C ABI.

Mutants are filtered through `stanli_check --emit-mir` (stanc3 frontend),
verified via `test_stanlir_fuzzer --corpus-manifest` (opt-JIT == unopt-JIT ==
opt-interp == unopt-interp, with STANLI_VERIFY_IR=1, STANLI_CPP_JIT_VERIFY=1,
and STANLI_POISON_SCRATCH=1), and optionally checked against central finite
differences and static-vs-runtime metamorphic oracles via libstanli's public
C ABI (`stanli_model_new_with_opts` / `stanli_grad` / `stanli_model_free`).

Python 3.9+, standard library only.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import ctypes
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Callable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stan_source

REPO = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Seed templates: compact, self-contained Stan programs exercising distinct
# baseline features so mutations create diverse interaction cells.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SeedModel:
    name: str
    code: str
    data: dict


BUILTIN_SEEDS: tuple[SeedModel, ...] = (
    SeedModel(
        name="seed_normal_loop",
        code="""\
data {
  int<lower=1> N;
  vector[N] y;
  vector[N] x;
}
parameters {
  real alpha;
  real beta;
  real<lower=0> sigma;
}
model {
  vector[N] mu = alpha + beta * x;
  for (n in 1:N) {
    target += normal_lpdf(y[n] | mu[n], sigma);
  }
  target += normal_lpdf(alpha | 0, 2);
  target += normal_lpdf(beta | 0, 2);
  target += exponential_lpdf(sigma | 1);
}
""",
        data={
            "N": 8,
            "y": [0.2, -0.5, 0.9, 1.1, -0.3, 0.4, -0.7, 0.1],
            "x": [-1.2, -0.8, -0.4, 0.0, 0.3, 0.7, 1.0, 1.3],
        },
    ),
    SeedModel(
        name="seed_slice_reductions",
        code="""\
data {
  int<lower=2> N;
  vector[N] a;
  vector[N] b;
}
parameters {
  vector[2] theta;
  real<lower=0> tau;
}
model {
  real s = sum(a[1:N] .* exp(b[1:N] * theta[1]));
  real m = mean(a[1:N] + theta[2]);
  real d = dot_product(a[1:N], b[1:N]);
  real lse = log_sum_exp(a[1:N] * theta[1] + b[1:N] * theta[2]);
  target += normal_lpdf(s | 0, tau + 5.0);
  target += normal_lpdf(m | theta[1], tau + 1.0);
  target += normal_lpdf(lse + 0.05 * d | theta[2], tau + 2.0);
  target += normal_lpdf(theta | 0, 1.5);
  target += exponential_lpdf(tau | 1);
}
""",
        data={
            "N": 6,
            "a": [0.1, -0.3, 0.5, -0.2, 0.4, 0.2],
            "b": [-0.2, 0.3, -0.1, 0.2, 0.1, -0.3],
        },
    ),
    SeedModel(
        name="seed_discrete_counts",
        code="""\
data {
  int<lower=1> N;
  array[N] int<lower=0> k;
  array[N] int<lower=0, upper=1> z;
  vector[N] x;
}
parameters {
  real a;
  real b;
}
model {
  for (n in 1:N) {
    real eta = a + b * x[n];
    target += poisson_log_lpmf(k[n] | eta);
    target += bernoulli_logit_lpmf(z[n] | eta);
  }
  target += normal_lpdf(a | 0, 2);
  target += normal_lpdf(b | 0, 2);
}
""",
        data={
            "N": 6,
            "k": [0, 2, 1, 3, 0, 1],
            "z": [0, 1, 0, 1, 0, 1],
            "x": [-0.8, -0.3, 0.0, 0.4, 0.7, 1.1],
        },
    ),
    SeedModel(
        name="seed_while_acc",
        code="""\
data {
  int<lower=2> N;
  vector[N] y;
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  int i = 1;
  real acc = 0.0;
  vector[N] buf = rep_vector(0.0, N);
  while (i <= N) {
    buf[i] = y[i] - mu;
    acc += buf[i] * buf[i];
    i += 1;
  }
  target += -0.5 * acc / (sigma * sigma) - N * log(sigma);
  target += normal_lpdf(mu | 0, 2);
  target += exponential_lpdf(sigma | 1);
}
""",
        data={"N": 6, "y": [0.3, -0.4, 0.7, -0.1, 0.2, 0.5]},
    ),
    SeedModel(
        name="seed_matrix_mvn",
        code="""\
data {
  int<lower=2> K;
  vector[K] y;
  matrix[K, K] S;
}
parameters {
  vector[K] mu;
  real<lower=0> scale;
}
model {
  matrix[K, K] Sigma = S * (scale + 0.5);
  matrix[K, K] L = cholesky_decompose(Sigma);
  target += multi_normal_cholesky_lpdf(y | mu, L);
  target += normal_lpdf(mu | 0, 2);
  target += exponential_lpdf(scale | 1);
}
""",
        data={
            "K": 3,
            "y": [0.2, -0.3, 0.4],
            "S": [
                [1.5, 0.2, -0.1],
                [0.2, 1.2, 0.15],
                [-0.1, 0.15, 1.1],
            ],
        },
    ),
    SeedModel(
        name="seed_tp_branch",
        code="""\
data {
  int<lower=2> N;
  vector[N] y;
}
parameters {
  real p;
  real q;
}
transformed parameters {
  real eff = p > 0 ? p + 0.5 * q : -p + 0.25 * q;
  vector[N] shifted;
  for (n in 1:N) {
    shifted[n] = y[n] - eff;
  }
}
model {
  target += normal_lpdf(shifted | 0, 1.2);
  target += normal_lpdf(p | 0, 1.5);
  target += normal_lpdf(q | 0, 1.5);
}
""",
        data={"N": 5, "y": [-0.5, 0.1, 0.4, -0.2, 0.8]},
    ),
    SeedModel(
        name="seed_log_mix",
        code="""\
data {
  int<lower=1> N;
  vector[N] y;
}
parameters {
  real<lower=0, upper=1> w;
  real mu1;
  real mu2;
  real<lower=0> sigma;
}
model {
  for (n in 1:N) {
    target += log_mix(
      w,
      normal_lpdf(y[n] | mu1, sigma),
      normal_lpdf(y[n] | mu2, sigma + 0.3)
    );
  }
  target += beta_lpdf(w | 2, 2);
  target += normal_lpdf(mu1 | -0.5, 1.5);
  target += normal_lpdf(mu2 | 0.5, 1.5);
  target += exponential_lpdf(sigma | 1);
}
""",
        data={"N": 6, "y": [-0.7, 0.8, -0.4, 0.6, 0.1, -0.2]},
    ),
    SeedModel(
        name="seed_binomial_hg",
        code="""\
data {
  int<lower=1> N;
  array[N] int<lower=1> trials;
  array[N] int<lower=0> succ;
}
parameters {
  real alpha;
  real<lower=0> phi;
}
model {
  for (n in 1:N) {
    target += binomial_logit_lpmf(succ[n] | trials[n], alpha);
    target += neg_binomial_2_log_lpmf(succ[n] | alpha, phi + 0.5);
  }
  target += normal_lpdf(alpha | 0, 1.5);
  target += exponential_lpdf(phi | 1);
}
""",
        data={"N": 5, "trials": [4, 5, 3, 6, 4], "succ": [1, 3, 2, 2, 0]},
    ),
    SeedModel(
        name="seed_runtime_stripmine_density",
        code="""\
data {
  int<lower=128> N;
  vector[N] y;
  vector[N] x;
}
parameters {
  real mu;
  real beta;
  real<lower=0> sigma;
}
model {
  int lo = 1;
  int hi = N - 1;
  if (mu > 0.0) {
    lo = 2;
    hi = N;
  }
  for (n in lo:hi) {
    target += normal_lpdf(y[n] | mu + beta * x[n], sigma);
  }
  target += normal_lpdf(y[lo:hi] | x[lo:hi] * beta + mu, sigma + 0.2);
  target += normal_lpdf(mu | 0, 2);
  target += normal_lpdf(beta | 0, 2);
  target += exponential_lpdf(sigma | 1);
}
""",
        data={
            "N": 140,
            "y": [round(math.sin(0.31 * i), 4) for i in range(140)],
            "x": [round(math.cos(0.19 * i), 4) for i in range(140)],
        },
    ),
)


# ---------------------------------------------------------------------------
# Minimal block-level Stan program representation and rewriting helpers.
# ---------------------------------------------------------------------------

BLOCK_ORDER = (
    "functions",
    "data",
    "transformed data",
    "parameters",
    "transformed parameters",
    "model",
    "generated quantities",
)

PARAM_SCALAR_RE = re.compile(
    r"^\s*real(?:\s*<[^>]*>)?\s+([A-Za-z_][A-Za-z0-9_]*)\s*;",
    re.MULTILINE,
)
PARAM_VEC_RE = re.compile(
    r"^\s*(?:vector|row_vector)(?:\s*<[^>]*>)?\s*\[\s*[^\]]+\s*\]\s*"
    r"([A-Za-z_][A-Za-z0-9_]*)\s*;",
    re.MULTILINE,
)
DATA_INT_RE = re.compile(
    r"^\s*int(?:\s*<[^>]*>)?\s+([A-Za-z_][A-Za-z0-9_]*)\s*;",
    re.MULTILINE,
)
DATA_VEC_RE = re.compile(
    r"^\s*(?:vector|row_vector)(?:\s*<[^>]*>)?\s*\[\s*([^\]]+)\s*\]\s*"
    r"([A-Za-z_][A-Za-z0-9_]*)\s*;",
    re.MULTILINE,
)
SIMPLE_FOR_RE = re.compile(
    r"\bfor\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s+in\s+"
    r"([^:()]+?)\s*:\s*([^()]+?)\s*\)\s*\{"
)
SIMPLE_WHILE_RE = re.compile(
    r"\bwhile\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*<=\s*([^()]+?)\s*\)\s*\{"
)


def render_blocks(blk: dict[str, str]) -> str:
    parts: list[str] = []
    for name in BLOCK_ORDER:
        body = blk.get(name)
        if body is None:
            continue
        stripped = body.strip("\n")
        if not stripped.strip() and name != "model":
            continue
        parts.append(f"{name} {{\n{stripped}\n}}\n")
    return "\n".join(parts)


def find_scalar_params(blk: dict[str, str]) -> list[str]:
    params_txt = blk.get("parameters", "")
    names = PARAM_SCALAR_RE.findall(params_txt)
    if names:
        return names
    vec_names = PARAM_VEC_RE.findall(params_txt)
    return [f"{v}[1]" for v in vec_names]


def find_data_ints(blk: dict[str, str], data: dict) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for name in DATA_INT_RE.findall(blk.get("data", "")):
        val = data.get(name)
        if isinstance(val, int) and not isinstance(val, bool) and val >= 1:
            out.append((name, val))
    return out


def find_data_vecs(blk: dict[str, str], data: dict) -> list[tuple[str, str, int]]:
    out: list[tuple[str, str, int]] = []
    for dim_expr, name in DATA_VEC_RE.findall(blk.get("data", "")):
        val = data.get(name)
        if isinstance(val, list) and len(val) >= 2 and all(
            isinstance(x, (int, float)) and not isinstance(x, bool) for x in val
        ):
            out.append((name, dim_expr.strip(), len(val)))
    return out


def fresh_name(prefix: str, tag: int) -> str:
    return f"fz_{prefix}_{tag}"


def _indent(text: str, spaces: int = 2) -> str:
    pad = " " * spaces
    return "\n".join(pad + line if line.strip() else "" for line in text.splitlines())


def _has_control_word(body: str, word: str) -> bool:
    return re.search(rf"\b{word}\b", body) is not None


def _pick_top_level_stmt_span(body: str, rng: random.Random) -> Optional[tuple[int, int]]:
    """Pick a safe single top-level simple statement span inside a block body.

    Avoids declarations (`int `, `real `, `vector[`, `matrix[`, `row_vector[`,
    `array[`) so wrapping the span in a `while`/`if` scope does not hide a
    binding used later in the block.
    """
    n = len(body)
    spans: list[tuple[int, int]] = []
    depth = 0
    start = 0
    i = 0
    while i < n:
        c = body[i]
        if c == '"':
            i = stan_source._skip_string(body, i)
            continue
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth = max(0, depth - 1)
            if depth == 0 and c == "}":
                stmt = body[start:i + 1].strip()
                if stmt and not _looks_like_decl(stmt):
                    spans.append((start, i + 1))
                start = i + 1
        elif c == ";" and depth == 0:
            stmt = body[start:i + 1].strip()
            if stmt and not _looks_like_decl(stmt):
                spans.append((start, i + 1))
            start = i + 1
        i += 1
    if not spans:
        return None
    return rng.choice(spans)


def _looks_like_decl(stmt: str) -> bool:
    return bool(
        re.match(
            r"^\s*(?:int|real|complex|vector|row_vector|matrix|array|"
            r"simplex|ordered|positive_ordered|unit_vector|corr_matrix|"
            r"cov_matrix|cholesky_factor_corr|cholesky_factor_cov|"
            r"tuple|profile|void|return)\b",
            stmt,
        )
    )


def _pick_param_expr(blk: dict[str, str], rng: random.Random) -> str:
    cands = find_scalar_params(blk)
    if not cands:
        return "0.1"
    return rng.choice(cands)


def _ensure_model(blk: dict[str, str]) -> str:
    blk.setdefault("model", "")
    return blk["model"]


def _append_model(blk: dict[str, str], snippet: str) -> None:
    cur = _ensure_model(blk).rstrip()
    blk["model"] = (cur + "\n" + _indent(snippet, 2) + "\n") if cur.strip() else (_indent(snippet, 2) + "\n")


# ---------------------------------------------------------------------------
# Structural mutation operators.
# ---------------------------------------------------------------------------

def mut_wrap_adaptive_while_break(
    blk: dict[str, str], data: dict, rng: random.Random, tag: int
) -> bool:
    """Wrap a model statement (or inject a loop) in while+break with post-break mutations."""
    model = blk.get("model")
    if not model:
        return False
    p = _pick_param_expr(blk, rng)
    it = fresh_name("it", tag)
    loc_i = fresh_name("li", tag)
    loc_r = fresh_name("lr", tag)
    cap = rng.choice([3, 4, 6, 8, 12])
    thresh = rng.choice(["0.0", "0.05", "-0.05", "0.15"])
    inner = rng.choice([
        f"{loc_r} += 0.25 * {p} + 0.1 * {loc_i};",
        f"{loc_r} += log1p(abs({p}) + {loc_i});",
        f"{loc_r} += {p} * {p} / ({loc_i} + 1.0);",
    ])
    post_int = rng.choice([
        f"{loc_i} += 1;",
        f"{loc_i} = {loc_i} + ({p} > {thresh} ? 1 : 0);",
    ])
    use_post = rng.choice([
        f"target += normal_lpdf({loc_r} | {p}, 1.5 + 0.1 * {loc_i});",
        f"target += poisson_log_lpmf({loc_i} | 0.2 * {p} + 0.1 * {loc_r});",
    ])
    span = _pick_top_level_stmt_span(model, rng)
    if span is not None and rng.random() < 0.6:
        s, e = span
        wrapped = model[s:e].strip()
        if not _has_control_word(wrapped, "break") and not _has_control_word(wrapped, "continue"):
            # Run wrapped statement at most once inside adaptive while with break.
            block = (
                f"\n  {{\n"
                f"    int {it} = 0;\n"
                f"    int {loc_i} = 1;\n"
                f"    real {loc_r} = 0.0;\n"
                f"    while ({it} < {cap}) {{\n"
                f"      {it} += 1;\n"
                f"      if ({it} == 1) {{\n"
                f"{_indent(wrapped, 8)}\n"
                f"      }}\n"
                f"      {inner}\n"
                f"      if ({p} > {thresh} && {it} >= 2) {{\n"
                f"        {post_int}\n"
                f"        break;\n"
                f"      }}\n"
                f"      {post_int}\n"
                f"      {loc_r} += 0.05 * {it};\n"
                f"    }}\n"
                f"    {use_post}\n"
                f"  }}\n"
            )
            blk["model"] = model[:s] + block + model[e:]
            return True
    snippet = (
        f"{{\n"
        f"  int {it} = 0;\n"
        f"  int {loc_i} = 0;\n"
        f"  real {loc_r} = 0.0;\n"
        f"  while ({it} < {cap}) {{\n"
        f"    {it} += 1;\n"
        f"    {inner}\n"
        f"    if ({p} > {thresh}) {{\n"
        f"      {post_int}\n"
        f"      break;\n"
        f"    }}\n"
        f"    {loc_i} += 1;\n"
        f"    {loc_r} += 0.03 * {it};\n"
        f"  }}\n"
        f"  {use_post}\n"
        f"}}"
    )
    _append_model(blk, snippet)
    return True


def mut_wrap_adaptive_while_continue(
    blk: dict[str, str], data: dict, rng: random.Random, tag: int
) -> bool:
    """Inject an adaptive while loop with continue and post-continue int/real updates."""
    if "model" not in blk:
        return False
    p = _pick_param_expr(blk, rng)
    it = fresh_name("cit", tag)
    loc_i = fresh_name("cli", tag)
    loc_r = fresh_name("clr", tag)
    cap = rng.choice([4, 5, 7, 10])
    thresh = rng.choice(["0.0", "0.1", "-0.1"])
    snippet = (
        f"{{\n"
        f"  int {it} = 0;\n"
        f"  int {loc_i} = 1;\n"
        f"  real {loc_r} = 0.0;\n"
        f"  while ({it} < {cap}) {{\n"
        f"    {it} += 1;\n"
        f"    if ({it} % 2 == 0 && {p} > {thresh}) {{\n"
        f"      {loc_i} += 1;\n"
        f"      continue;\n"
        f"    }}\n"
        f"    {loc_r} += 0.2 * {p} * {it} / ({loc_i} + 1.0);\n"
        f"    if ({it} >= {cap} - 1 && {p} < {thresh}) {{\n"
        f"      {loc_r} += 0.1 * {loc_i};\n"
        f"      break;\n"
        f"    }}\n"
        f"  }}\n"
        f"  target += normal_lpdf({loc_r} | 0.0, 1.5 + 0.1 * {loc_i});\n"
        f"  target += neg_binomial_2_log_lpmf({loc_i} | 0.1 * {p}, 2.0 + 0.1 * {loc_i});\n"
        f"}}"
    )
    _append_model(blk, snippet)
    return True


def mut_data_int_to_local_branch(
    blk: dict[str, str], data: dict, rng: random.Random, tag: int
) -> bool:
    """Copy a static data int into a runtime-mutated local int under if (p > t)."""
    if "model" not in blk:
        return False
    dints = find_data_ints(blk, data)
    p = _pick_param_expr(blk, rng)
    k = fresh_name("k", tag)
    acc = fresh_name("acc", tag)
    idx = fresh_name("idx", tag)
    if dints:
        dname, dval = rng.choice(dints)
        lo_init = dname
        max_hint = max(1, dval)
    else:
        lo_init = str(rng.choice([3, 4, 5]))
        max_hint = int(lo_init)
    thresh = rng.choice(["0.0", "0.08", "-0.08"])
    body_branch = rng.choice([
        f"if ({p} > {thresh}) {{\n    if ({k} > 1) {k} = {k} - 1;\n  }} else {{\n    if ({k} < {max_hint}) {k} = {k};\n  }}",
        f"if ({p} > {thresh}) {{\n    {k} = {k} > 2 ? {k} - 1 : 1;\n  }}",
    ])
    dvecs = find_data_vecs(blk, data)
    if dvecs:
        vname, _, vlen = rng.choice(dvecs)
        bound = f"{k} <= {vlen} ? {k} : {vlen}"
        loop_body = f"{acc} += {vname}[{idx}] * {p} + 0.05 * {idx};"
        init_k = f"int {k} = {vlen};"
    else:
        bound = k
        loop_body = f"{acc} += 0.1 * {idx} * {p};"
        init_k = f"int {k} = {lo_init};"
    snippet = (
        f"{{\n"
        f"  {init_k}\n"
        f"  {body_branch}\n"
        f"  real {acc} = 0.0;\n"
        f"  for ({idx} in 1:({bound})) {{\n"
        f"    {loop_body}\n"
        f"  }}\n"
        f"  target += normal_lpdf({acc} | 0.0, 2.0);\n"
        f"  target += poisson_log_lpmf({k} | 0.2 * {p});\n"
        f"}}"
    )
    _append_model(blk, snippet)
    return True


def mut_static_slice_to_runtime_slice(
    blk: dict[str, str], data: dict, rng: random.Random, tag: int
) -> bool:
    """Rewrite static v[1:N] slices or inject runtime-bounded slices v[lo:hi]."""
    model = blk.get("model")
    if not model:
        return False
    p = _pick_param_expr(blk, rng)
    dvecs = find_data_vecs(blk, data)
    if not dvecs:
        return False
    vname, dim_expr, vlen = rng.choice(dvecs)
    lo = fresh_name("lo", tag)
    hi = fresh_name("hi", tag)
    val = fresh_name("sv", tag)
    # Try rewriting an existing static slice v[1:N] -> v[lo:hi].
    static_re = re.compile(rf"\b{re.escape(vname)}\s*\[\s*1\s*:\s*{re.escape(dim_expr)}\s*\]")
    if static_re.search(model) and rng.random() < 0.65:
        decl = (
            f"  int {lo} = 1;\n"
            f"  int {hi} = {dim_expr};\n"
            f"  if ({p} > 0.0 && {dim_expr} >= 2) {{\n"
            f"    {lo} = 2;\n"
            f"  }} else if ({p} < -0.1 && {dim_expr} >= 2) {{\n"
            f"    {hi} = {dim_expr} - 1;\n"
            f"  }}\n"
        )
        new_model = static_re.sub(f"{vname}[{lo}:{hi}]", model)
        # Only prepend decl if we actually rewrote a slice; avoid breaking locals
        # by inserting at top of model block right before existing statements.
        blk["model"] = decl + new_model
        return True
    # Otherwise inject a fresh runtime-bounded composed slice expression.
    op_choice = rng.choice([
        f"sum({vname}[{lo}:{hi}] .* exp(0.2 * {p} * {vname}[{lo}:{hi}]))",
        f"mean({vname}[{lo}:{hi}] + {p})",
        f"log_sum_exp({vname}[{lo}:{hi}] + 0.3 * {p})",
        f"prod(1.0 + 0.02 * sin({vname}[{lo}:{hi}]) + 0.02 * tanh({p}))",
        f"dot_product({vname}[{lo}:{hi}], {vname}[{lo}:{hi}] * (1.0 + 0.1 * {p}))",
        f"normal_lpdf({vname}[{lo}:{hi}] | {p}, 1.5)",
    ])
    if vlen >= 3:
        hi_init = vlen - 1
    else:
        hi_init = vlen
    snippet = (
        f"{{\n"
        f"  int {lo} = 1;\n"
        f"  int {hi} = {hi_init};\n"
        f"  if ({p} > 0.0 && {vlen} >= 2) {{\n"
        f"    {lo} = 2;\n"
        f"    {hi} = {vlen};\n"
        f"  }}\n"
        f"  real {val} = {op_choice};\n"
        f"  target += normal_lpdf({val} | 0.0, 3.0);\n"
        f"}}"
    )
    _append_model(blk, snippet)
    return True


def mut_bounded_container_inject(
    blk: dict[str, str], data: dict, rng: random.Random, tag: int
) -> bool:
    """Inject bounded runtime-sized vector[k] / matrix[k, k] operations."""
    if "model" not in blk:
        return False
    p = _pick_param_expr(blk, rng)
    k = fresh_name("bk", tag)
    vec = fresh_name("bv", tag)
    mat = fresh_name("bm", tag)
    idx = fresh_name("bi", tag)
    jdx = fresh_name("bj", tag)
    cap = rng.choice([3, 4, 5])
    mode = rng.choice(["vector", "matrix_spd", "rep_ctor"])
    if mode == "vector":
        red = rng.choice([
            f"sum({vec})",
            f"mean({vec})",
            f"log_sum_exp({vec})",
            f"dot_self({vec})",
            f"normal_lpdf({vec} | {p}, 1.5)",
        ])
        snippet = (
            f"{{\n"
            f"  int {k} = {cap};\n"
            f"  if ({p} > 0.0) {k} = {cap - 1};\n"
            f"  vector[{k}] {vec};\n"
            f"  for ({idx} in 1:{k}) {{\n"
            f"    {vec}[{idx}] = 0.2 * {p} + 0.1 * {idx};\n"
            f"  }}\n"
            f"  target += normal_lpdf({red} | 0.0, 3.0);\n"
            f"}}"
        )
    elif mode == "rep_ctor":
        ctor_expr = rng.choice([
            f"sum(rep_vector(0.25 * {p}, {k}))",
            f"mean(rep_row_vector(0.25 * {p}, {k}))",
            f"sum(rep_matrix(0.1 * {p}, {k}, {k}))",
            f"sum(rep_matrix(rep_vector(0.15 * {p}, {k}), 3))",
            f"sum(ones_vector({k}) * {p} + zeros_vector({k}))",
            f"sum(diag_matrix(rep_vector(1.2 + 0.1 * {p} * {p}, {k})))",
        ])
        snippet = (
            f"{{\n"
            f"  int {k} = {cap};\n"
            f"  if ({p} > 0.0) {k} = {cap - 1};\n"
            f"  target += normal_lpdf({ctor_expr} | 0.0, 3.0);\n"
            f"}}"
        )
    else:
        linalg_expr = rng.choice([
            f"sum(cholesky_decompose({mat}))",
            f"log_determinant_spd({mat})",
            f"sum(inverse_spd({mat}))",
            f"multi_normal_lpdf({vec} | {vec} * 0.0, {mat})",
        ])
        snippet = (
            f"{{\n"
            f"  int {k} = {cap};\n"
            f"  if ({p} > 0.0) {k} = {cap - 1};\n"
            f"  matrix[{k}, {k}] {mat};\n"
            f"  vector[{k}] {vec};\n"
            f"  for ({idx} in 1:{k}) {{\n"
            f"    {vec}[{idx}] = 0.1 * {p};\n"
            f"    for ({jdx} in 1:{k}) {{\n"
            f"      {mat}[{idx}, {jdx}] = ({idx} == {jdx}) ? (1.5 + 0.1 * {p} * {p}) : 0.05;\n"
            f"    }}\n"
            f"  }}\n"
            f"  target += normal_lpdf({linalg_expr} | 0.0, 5.0);\n"
            f"}}"
        )
    _append_model(blk, snippet)
    return True


def mut_for_to_while_swap(
    blk: dict[str, str], data: dict, rng: random.Random, tag: int
) -> bool:
    """Rewrite a simple `for (i in lo:hi) { body }` into an equivalent while loop."""
    model = blk.get("model")
    if not model:
        return False
    matches = list(SIMPLE_FOR_RE.finditer(model))
    if not matches:
        return False
    rng.shuffle(matches)
    for m in matches:
        brace = m.end() - 1
        try:
            end = stan_source.find_closing(model, brace)
        except ValueError:
            continue
        body = model[brace + 1:end - 1]
        if _has_control_word(body, "continue") or _has_control_word(body, "return"):
            continue
        lv, lo_e, hi_e = m.group(1), m.group(2).strip(), m.group(3).strip()
        hi_tmp = fresh_name("hi", tag)
        replacement = (
            f"{{\n"
            f"  int {lv} = {lo_e};\n"
            f"  int {hi_tmp} = {hi_e};\n"
            f"  while ({lv} <= {hi_tmp}) {{\n"
            f"{_indent(body.strip(), 4)}\n"
            f"    {lv} += 1;\n"
            f"  }}\n"
            f"}}"
        )
        blk["model"] = model[:m.start()] + replacement + model[end:]
        return True
    return False


def mut_while_to_for_swap(
    blk: dict[str, str], data: dict, rng: random.Random, tag: int
) -> bool:
    """Rewrite a simple counted `while (i <= N) { ...; i += 1; }` into a for loop."""
    model = blk.get("model")
    if not model:
        return False
    matches = list(SIMPLE_WHILE_RE.finditer(model))
    if not matches:
        return False
    rng.shuffle(matches)
    for m in matches:
        brace = m.end() - 1
        try:
            end = stan_source.find_closing(model, brace)
        except ValueError:
            continue
        body = model[brace + 1:end - 1]
        lv, hi_e = m.group(1), m.group(2).strip()
        inc_re = re.compile(rf"(?:{re.escape(lv)}\s*\+=\s*1\s*;|{re.escape(lv)}\s*=\s*{re.escape(lv)}\s*\+\s*1\s*;)\s*$")
        if not inc_re.search(body):
            continue
        stripped_body = inc_re.sub("", body)
        if re.search(rf"\b{re.escape(lv)}\s*(?:\+|-|\*|/)?=", stripped_body):
            continue
        # Only swap when `lv` is initialized with `int lv = <expr>;` earlier.
        decl_re = re.compile(rf"\bint\s+{re.escape(lv)}\s*=\s*([^;]+);")
        dm = decl_re.search(model[:m.start()])
        if not dm:
            continue
        lo_e = dm.group(1).strip()
        # Use a fresh loop variable name so we don't shadow the outer `lv`.
        fv = fresh_name("fi", tag)
        new_body = re.sub(rf"\b{re.escape(lv)}\b", fv, stripped_body)
        replacement = (
            f"for ({fv} in ({lo_e}):({hi_e})) {{\n"
            f"{_indent(new_body.strip(), 2)}\n"
            f"}}"
        )
        blk["model"] = model[:m.start()] + replacement + model[end:]
        return True
    return False


def mut_inject_effectful_lp_helper(
    blk: dict[str, str], data: dict, rng: random.Random, tag: int
) -> bool:
    """Inject an effectful user-defined `_lp` helper called in densities/ternaries/&&."""
    if "model" not in blk:
        return False
    p = _pick_param_expr(blk, rng)
    fn = f"fz_helper_{tag}_lp"
    it = fresh_name("hi", tag)
    acc = fresh_name("ha", tag)
    n_arg = fresh_name("hn", tag)
    val = fresh_name("hv", tag)
    fn_def = (
        f"real {fn}(real x, int {n_arg}) {{\n"
        f"  real {acc} = 0.0;\n"
        f"  int {it} = 0;\n"
        f"  while ({it} < {n_arg}) {{\n"
        f"    {it} += 1;\n"
        f"    {acc} += 0.1 * x / ({it} + 1.0);\n"
        f"    if (x > 0.25 && {it} >= 2) break;\n"
        f"  }}\n"
        f"  target += -0.05 * {acc} * {acc};\n"
        f"  return {acc};\n"
        f"}}\n"
    )
    existing_fns = blk.get("functions", "").strip()
    blk["functions"] = (existing_fns + "\n\n" + fn_def) if existing_fns else fn_def
    call_site = rng.choice([
        f"real {val} = {fn}({p}, 3);\n  target += normal_lpdf({val} | {p}, 2.0);",
        f"real {val} = ({p} > 0.0) ? {fn}({p}, 3) : {fn}(-{p}, 2);\n  target += normal_lpdf({val} | 0.0, 2.0);",
        f"real {val} = 0.0;\n  if ({p} > -0.2 && {fn}({p}, 2) > -100.0) {{\n    {val} = 0.1 * {p};\n  }}\n  target += normal_lpdf({val} | 0.0, 2.0);",
        f"target += normal_lpdf(0.0 | {fn}({p}, 3), 2.0);",
    ])
    _append_model(blk, f"{{\n  {call_site}\n}}")
    return True


def mut_inject_runtime_if_reject_guard(
    blk: dict[str, str], data: dict, rng: random.Random, tag: int
) -> bool:
    """Inject runtime if / reject() guard and guarded log expression."""
    if "model" not in blk:
        return False
    p = _pick_param_expr(blk, rng)
    r = fresh_name("gr", tag)
    snippet = (
        f"{{\n"
        f"  real {r} = {p} * {p} + 0.5;\n"
        f"  if ({r} > 1e6) {{\n"
        f"    reject(\"fuzz guard triggered\");\n"
        f"  }}\n"
        f"  if ({p} > 0.0) {{\n"
        f"    target += normal_lpdf(log({r}) | 0.0, 2.0);\n"
        f"  }} else {{\n"
        f"    target += normal_lpdf(sqrt({r}) | 0.0, 2.0);\n"
        f"  }}\n"
        f"}}"
    )
    _append_model(blk, snippet)
    return True


def mut_inject_discrete_runtime_density(
    blk: dict[str, str], data: dict, rng: random.Random, tag: int
) -> bool:
    """Inject discrete integer densities on runtime-mutated local ints under control flow."""
    if "model" not in blk:
        return False
    p = _pick_param_expr(blk, rng)
    k = fresh_name("dk", tag)
    nt = fresh_name("dn", tag)
    dist = rng.choice([
        f"target += poisson_lpmf({k} | exp(0.2 * {p}));",
        f"target += binomial_lpmf({k} | {nt}, inv_logit({p}));",
        f"target += neg_binomial_2_log_lpmf({k} | 0.2 * {p}, 2.0 + 0.1 * {k});",
        f"target += bernoulli_lpmf({k} > 1 ? 1 : 0 | inv_logit({p}));",
        f"target += hypergeometric_lpmf({k} | 4, 3, {nt});",
    ])
    snippet = (
        f"{{\n"
        f"  int {k} = 1;\n"
        f"  int {nt} = 3;\n"
        f"  if ({p} > 0.0) {{\n"
        f"    {k} = 2;\n"
        f"    {nt} = 4;\n"
        f"  }}\n"
        f"  {dist}\n"
        f"}}"
    )
    _append_model(blk, snippet)
    return True


def mut_while_break_discrete_post(
    blk: dict[str, str], data: dict, rng: random.Random, tag: int
) -> bool:
    """Adaptive while+break mutating an int fed into a discrete density and loop."""
    if "model" not in blk:
        return False
    p = _pick_param_expr(blk, rng)
    it = fresh_name("wit", tag)
    k = fresh_name("wk", tag)
    acc = fresh_name("wa", tag)
    j = fresh_name("wj", tag)
    cap = rng.choice([4, 5, 6])
    snippet = (
        f"{{\n"
        f"  int {it} = 0;\n"
        f"  int {k} = 1;\n"
        f"  real {acc} = 0.0;\n"
        f"  while ({it} < {cap}) {{\n"
        f"    {it} += 1;\n"
        f"    if ({p} > 0.05 && {it} >= 2) {{\n"
        f"      {k} = {it};\n"
        f"      {acc} += 0.15 * {p};\n"
        f"      break;\n"
        f"    }}\n"
        f"    {k} = {it} + 1;\n"
        f"    if ({it} == 2 && {p} < -0.1) continue;\n"
        f"    {acc} += 0.08 * {p} * {it};\n"
        f"  }}\n"
        f"  target += poisson_lpmf({k} | exp(0.15 * {p}));\n"
        f"  for ({j} in 1:{k}) {{\n"
        f"    {acc} += 0.03 * {j} * {p};\n"
        f"  }}\n"
        f"  target += normal_lpdf({acc} | 0.0, 2.0);\n"
        f"}}"
    )
    _append_model(blk, snippet)
    return True


def mut_bounded_slice_and_linalg(
    blk: dict[str, str], data: dict, rng: random.Random, tag: int
) -> bool:
    """Bounded vector/matrix combined with runtime slice and SPD linalg."""
    if "model" not in blk:
        return False
    p = _pick_param_expr(blk, rng)
    k = fresh_name("bsk", tag)
    lo = fresh_name("bslo", tag)
    hi = fresh_name("bshi", tag)
    v = fresh_name("bsv", tag)
    m = fresh_name("bsm", tag)
    i = fresh_name("bsi", tag)
    j = fresh_name("bsj", tag)
    cap = rng.choice([3, 4, 5])
    expr_choice = rng.choice([
        f"sum(mdivide_left_spd({m}, {v}))",
        f"quad_form({m}, {v})",
        f"multi_normal_cholesky_lpdf({v} | {v} * 0.0, cholesky_decompose({m}))",
        f"sum({v}[{lo}:{hi}] .* exp(0.15 * {p}))",
    ])
    snippet = (
        f"{{\n"
        f"  int {k} = {cap};\n"
        f"  if ({p} > 0.0) {k} = {cap - 1};\n"
        f"  int {lo} = 1;\n"
        f"  int {hi} = {k};\n"
        f"  if ({p} < -0.1 && {k} >= 2) {lo} = 2;\n"
        f"  vector[{k}] {v};\n"
        f"  matrix[{k}, {k}] {m};\n"
        f"  for ({i} in 1:{k}) {{\n"
        f"    {v}[{i}] = 0.2 * {p} + 0.05 * {i};\n"
        f"    for ({j} in 1:{k}) {{\n"
        f"      {m}[{i}, {j}] = ({i} == {j}) ? (1.8 + 0.1 * {p} * {p}) : 0.04;\n"
        f"    }}\n"
        f"  }}\n"
        f"  target += normal_lpdf({expr_choice} | 0.0, 5.0);\n"
        f"}}"
    )
    _append_model(blk, snippet)
    return True


def mut_effectful_lp_in_loop(
    blk: dict[str, str], data: dict, rng: random.Random, tag: int
) -> bool:
    """Effectful _lp helper called inside a loop and a density argument."""
    if "model" not in blk:
        return False
    p = _pick_param_expr(blk, rng)
    fn = f"fz_loop_{tag}_lp"
    it = fresh_name("li", tag)
    acc = fresh_name("la", tag)
    fn_def = (
        f"real {fn}(real x, int k) {{\n"
        f"  real y = x;\n"
        f"  if (k > 1 && x > 0.0) {{\n"
        f"    target += -0.02 * x * x;\n"
        f"    y = 0.5 * x + 0.05 * k;\n"
        f"  }}\n"
        f"  return y;\n"
        f"}}\n"
    )
    existing_fns = blk.get("functions", "").strip()
    blk["functions"] = (existing_fns + "\n\n" + fn_def) if existing_fns else fn_def
    snippet = (
        f"{{\n"
        f"  real {acc} = 0.0;\n"
        f"  for ({it} in 1:4) {{\n"
        f"    {acc} += {fn}({p} + 0.05 * {it}, {it});\n"
        f"    target += normal_lpdf(0.0 | {fn}({p}, {it}), 2.0);\n"
        f"  }}\n"
        f"  target += normal_lpdf({acc} | 0.0, 3.0);\n"
        f"}}"
    )
    _append_model(blk, snippet)
    return True


def mut_bounded_int_index_multi(
    blk: dict[str, str], data: dict, rng: random.Random, tag: int
) -> bool:
    """Inject bounded/dynamic array[] int multi-index gather/scatter (incl. k==0)."""
    if "model" not in blk:
        return False
    p = _pick_param_expr(blk, rng)
    dvecs = find_data_vecs(blk, data)
    k = fresh_name("ik", tag)
    keep = fresh_name("keep", tag)
    buf = fresh_name("ibuf", tag)
    rhs = fresh_name("irhs", tag)
    idx = fresh_name("ii", tag)
    if dvecs:
        vname, dim_expr, vlen = rng.choice(dvecs)
        src_decl = ""
        src_name = vname
    else:
        vlen = rng.choice([4, 5, 6])
        dim_expr = str(vlen)
        src_name = fresh_name("isrc", tag)
        src_decl = f"  vector[{vlen}] {src_name} = rep_vector({p}, {vlen});\n"
    mode = rng.choice(["gather_density", "scatter_assign", "empty_slice"])
    if mode == "gather_density":
        snippet = (
            f"{{\n"
            f"{src_decl}"
            f"  array[{dim_expr}] int {keep} = rep_array(0, {dim_expr});\n"
            f"  int {k} = 0;\n"
            f"  for ({idx} in 1:{dim_expr}) {{\n"
            f"    if ({idx} % 2 == 1 || {p} > 0.0) {{ {k} += 1; {keep}[{k}] = {idx}; }}\n"
            f"  }}\n"
            f"  target += normal_lpdf({src_name}[{keep}[1:{k}]] | {p}, 1.5);\n"
            f"}}"
        )
    elif mode == "scatter_assign":
        snippet = (
            f"{{\n"
            f"{src_decl}"
            f"  vector[{dim_expr}] {buf} = {src_name};\n"
            f"  vector[{dim_expr}] {rhs} = rep_vector(0.25 * {p}, {dim_expr});\n"
            f"  array[{dim_expr}] int {keep} = rep_array(0, {dim_expr});\n"
            f"  int {k} = ({p} > 0.0) ? 0 : min(2, {vlen});\n"
            f"  for ({idx} in 1:{k}) {keep}[{idx}] = {idx};\n"
            f"  {buf}[{keep}[1:{k}]] = {rhs}[1:{k}];\n"
            f"  target += sum(square({buf}));\n"
            f"}}"
        )
    else:
        snippet = (
            f"{{\n"
            f"{src_decl}"
            f"  array[{dim_expr}] int {keep} = rep_array(0, {dim_expr});\n"
            f"  int {k} = 0;\n"
            f"  if ({p} > 0.0) {{ {k} = 1; {keep}[1] = 1; }}\n"
            f"  target += sum({src_name}[{keep}[1:{k}]]) + normal_lpdf({p} | 0.0, 2.0);\n"
            f"}}"
        )
    _append_model(blk, snippet)
    return True


MutatorFn = Callable[[dict[str, str], dict, random.Random, int], bool]

MUTATORS: tuple[tuple[str, MutatorFn], ...] = (
    ("while_break", mut_wrap_adaptive_while_break),
    ("while_continue", mut_wrap_adaptive_while_continue),
    ("while_break_discrete_post", mut_while_break_discrete_post),
    ("data_int_branch", mut_data_int_to_local_branch),
    ("runtime_slice", mut_static_slice_to_runtime_slice),
    ("bounded_container", mut_bounded_container_inject),
    ("bounded_slice_linalg", mut_bounded_slice_and_linalg),
    ("bounded_int_index_multi", mut_bounded_int_index_multi),
    ("for_to_while", mut_for_to_while_swap),
    ("while_to_for", mut_while_to_for_swap),
    ("effectful_lp_helper", mut_inject_effectful_lp_helper),
    ("effectful_lp_in_loop", mut_effectful_lp_in_loop),
    ("runtime_if_reject", mut_inject_runtime_if_reject_guard),
    ("discrete_runtime", mut_inject_discrete_runtime_density),
)


def apply_mutations(
    seed_model: SeedModel, rng: random.Random, max_steps: int, tag_base: int
) -> tuple[str, list[str]]:
    """Apply 1..max_steps structural mutations and return (stan_code, names)."""
    blk = stan_source.blocks(seed_model.code)
    steps = rng.randint(1, max(1, max_steps))
    applied: list[str] = []
    mut_list = list(MUTATORS)
    for s in range(steps):
        rng.shuffle(mut_list)
        for mname, fn in mut_list:
            if fn(blk, seed_model.data, rng, tag_base * 16 + s):
                applied.append(mname)
                break
    return render_blocks(blk), applied


# ---------------------------------------------------------------------------
# Semantics-preserving metamorphic mutators (static oracle vs runtime mutant).
# ---------------------------------------------------------------------------

POISON_SENTINELS: tuple[float, ...] = (
    -999.0,
    1.0e6,
    -1234.5,
    9876.5,
    -555.25,
    2.5e5,
)

DATA_VEC_TYPED_RE = re.compile(
    r"^\s*(vector|row_vector)(?:\s*<[^>]*>)?\s*\[\s*([^\]]+)\s*\]\s*"
    r"([A-Za-z_][A-Za-z0-9_]*)\s*;",
    re.MULTILINE,
)

LOCAL_VEC_DECL_RE = re.compile(
    r"^(\s*)vector\s*\[\s*([A-Za-z_][A-Za-z0-9_]*)\s*\]\s*"
    r"([A-Za-z_][A-Za-z0-9_]*)\b",
    re.MULTILINE,
)

LOCAL_MAT_DECL_RE = re.compile(
    r"^(\s*)matrix\s*\[\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*"
    r"([A-Za-z_][A-Za-z0-9_]*)\s*\]\s*([A-Za-z_][A-Za-z0-9_]*)\b",
    re.MULTILINE,
)


def _find_typed_data_vecs(
    blk: dict[str, str], data: dict
) -> list[tuple[str, str, str, int]]:
    """Return list of (kind, name, dim_expr, length) for flat numeric data vectors."""
    out: list[tuple[str, str, str, int]] = []
    for kind, dim_expr, name in DATA_VEC_TYPED_RE.findall(blk.get("data", "")):
        val = data.get(name)
        if isinstance(val, list) and len(val) >= 2 and all(
            isinstance(x, (int, float)) and not isinstance(x, bool) for x in val
        ):
            out.append((kind, name, dim_expr.strip(), len(val)))
    return out


def _make_poisoned_data_vec(
    orig: list[float], pad_l: int, pad_r: int, rng: random.Random
) -> list[float]:
    """Wrap `orig` with distinct sentinel values in prefix and suffix padding."""
    sentinels = list(POISON_SENTINELS)
    rng.shuffle(sentinels)
    prefix = [sentinels[i % len(sentinels)] for i in range(pad_l)]
    suffix = [sentinels[(pad_l + i) % len(sentinels)] for i in range(pad_r)]
    return prefix + list(orig) + suffix


def _append_data(blk: dict[str, str], decl: str) -> None:
    cur = blk.get("data", "").rstrip()
    blk["data"] = (cur + "\n" + _indent(decl, 2) + "\n") if cur.strip() else (_indent(decl, 2) + "\n")


def _prepend_model_decls(blk: dict[str, str], decls: str) -> None:
    cur = _ensure_model(blk).lstrip("\n")
    blk["model"] = _indent(decls.strip("\n"), 2) + "\n" + cur


def meta_runtime_slice_poisoned(
    seed_model: SeedModel, rng: random.Random, tag: int
) -> Optional[tuple[str, dict]]:
    """Rewrite static v[1:D] slices to runtime-bounded slices into poisoned data."""
    blk = stan_source.blocks(seed_model.code)
    model = blk.get("model")
    if not model or "data" not in blk:
        return None
    tvecs = _find_typed_data_vecs(blk, seed_model.data)
    if not tvecs:
        return None
    p = _pick_param_expr(blk, rng)
    new_data = dict(seed_model.data)
    rewritten_any = False
    decls: list[str] = []
    # Rewrite every vector that has a static v[1:D] slice in model.
    for v_idx, (kind, vname, dim_expr, _vlen) in enumerate(tvecs):
        static_re = re.compile(
            rf"\b{re.escape(vname)}\s*\[\s*1\s*:\s*{re.escape(dim_expr)}\s*\]"
        )
        if not static_re.search(model):
            continue
        pad_l = rng.choice([1, 2])
        pad_r = rng.choice([2, 3, 4])
        pvec = fresh_name(f"pv{v_idx}", tag)
        lo = fresh_name(f"lo{v_idx}", tag)
        hi = fresh_name(f"hi{v_idx}", tag)
        _append_data(blk, f"{kind}[{dim_expr} + {pad_l + pad_r}] {pvec};")
        new_data[pvec] = _make_poisoned_data_vec(
            new_data[vname], pad_l, pad_r, rng
        )
        # Ternary keeps these strictly declaration-only at the top of model.
        decls.append(f"int {lo} = (abs({p}) > 1e9) ? 1 : {1 + pad_l};")
        decls.append(
            f"int {hi} = (abs({p}) > 1e9) ? 1 : ({dim_expr} + {pad_l});"
        )
        model = static_re.sub(f"{pvec}[{lo}:{hi}]", model)
        rewritten_any = True
    if not rewritten_any:
        return None
    blk["model"] = model
    _prepend_model_decls(blk, "\n".join(decls))
    return render_blocks(blk), new_data


def meta_mixed_slice_poisoned(
    seed_model: SeedModel, rng: random.Random, tag: int
) -> Optional[tuple[str, dict]]:
    """Inject a zero-effect mixed-slice identity using poisoned padding.

    Combines a runtime-bounded slice into a prefix+suffix poisoned backing
    vector with IndexUpfrom (`v[2:]`) or IndexAll (`v[:]`), scalar ops, and
    reductions or densities, checked against an elementwise scalar loop.
    Any off-by-one extent, wrong length, or tail bleed corrupts lp and grad.
    """
    blk = stan_source.blocks(seed_model.code)
    if "model" not in blk or "data" not in blk:
        return None
    tvecs = _find_typed_data_vecs(blk, seed_model.data)
    if not tvecs:
        return None
    kind, vname, dim_expr, vlen = rng.choice(tvecs)
    p = _pick_param_expr(blk, rng)
    pad_l = rng.choice([1, 2])
    pad_r = rng.choice([2, 3, 4])
    pvec = fresh_name("mpv", tag)
    lo = fresh_name("mlo", tag)
    hi = fresh_name("mhi", tag)
    ref = fresh_name("mref", tag)
    expr = fresh_name("mexp", tag)
    idx = fresh_name("mi", tag)
    new_data = dict(seed_model.data)
    _append_data(blk, f"{kind}[{dim_expr} + {pad_l + pad_r}] {pvec};")
    new_data[pvec] = _make_poisoned_data_vec(
        new_data[vname], pad_l, pad_r, rng
    )
    variants = ["all_sum", "all_normal", "all_dot"]
    if vlen >= 3:
        variants.extend(["upfrom_sum", "upfrom_mean", "upfrom_dot"])
    mode = rng.choice(variants)
    if mode == "upfrom_sum":
        start = 2
        expr_rhs = f"sum({vname}[2:] + {pvec}[{lo}:{hi}])"
        loop_acc = f"{ref} += 2.0 * {vname}[{idx}];"
        diff_term = f"({p} * ({expr} - {ref}))"
    elif mode == "upfrom_mean":
        start = 2
        expr_rhs = f"mean({vname}[2:] + {pvec}[{lo}:{hi}])"
        loop_acc = f"{ref} += 2.0 * {vname}[{idx}] / ({dim_expr} - 1.0);"
        diff_term = f"({p} * ({expr} - {ref}))"
    elif mode == "upfrom_dot":
        start = 2
        expr_rhs = f"dot_product({pvec}[{lo}:{hi}] * {p}, {vname}[2:])"
        loop_acc = f"{ref} += ({vname}[{idx}] * {p}) * {vname}[{idx}];"
        diff_term = f"({expr} - {ref})"
    elif mode == "all_sum":
        start = 1
        expr_rhs = f"sum({vname}[:] + {pvec}[{lo}:{hi}])"
        loop_acc = f"{ref} += 2.0 * {vname}[{idx}];"
        diff_term = f"({p} * ({expr} - {ref}))"
    elif mode == "all_dot":
        start = 1
        expr_rhs = f"dot_product({pvec}[{lo}:{hi}] * {p}, {vname}[:])"
        loop_acc = f"{ref} += ({vname}[{idx}] * {p}) * {vname}[{idx}];"
        diff_term = f"({expr} - {ref})"
    else:  # all_normal
        start = 1
        expr_rhs = f"normal_lpdf({pvec}[{lo}:{hi}] | {p} + {vname}[:], 1.5)"
        loop_acc = f"{ref} += normal_lpdf({vname}[{idx}] | {p} + {vname}[{idx}], 1.5);"
        diff_term = f"({expr} - {ref})"
    snippet = (
        f"{{\n"
        f"  int {lo} = {start + pad_l};\n"
        f"  int {hi} = {dim_expr} + {pad_l};\n"
        f"  if (abs({p}) > 1e9) {{\n"
        f"    {lo} = 1;\n"
        f"    {hi} = 1;\n"
        f"  }}\n"
        f"  real {ref} = 0.0;\n"
        f"  for ({idx} in {start}:{dim_expr}) {{\n"
        f"    {loop_acc}\n"
        f"  }}\n"
        f"  real {expr} = {expr_rhs};\n"
        f"  target += {diff_term};\n"
        f"}}"
    )
    _append_model(blk, snippet)
    return render_blocks(blk), new_data


def meta_bounded_vector_container(
    seed_model: SeedModel, rng: random.Random, tag: int
) -> Optional[tuple[str, dict]]:
    """Rewrite static local vector[N] declarations in model to bounded vector[k]."""
    blk = stan_source.blocks(seed_model.code)
    model = blk.get("model")
    if not model:
        return None
    matches = list(LOCAL_VEC_DECL_RE.finditer(model))
    if not matches:
        return None
    p = _pick_param_expr(blk, rng)
    target_dim = matches[0].group(2)
    k = fresh_name("bvk", tag)
    # Rewrite matching local vector[D] declarations and rep_vector(..., D).
    new_model = re.sub(
        rf"\bvector\s*\[\s*{re.escape(target_dim)}\s*\]",
        f"vector[{k}]",
        model,
    )
    new_model = re.sub(
        rf"\brep_vector\s*\(([^,]+),\s*{re.escape(target_dim)}\s*\)",
        rf"rep_vector(\1, {k})",
        new_model,
    )
    if new_model == model:
        return None
    blk["model"] = new_model
    _prepend_model_decls(blk, f"int {k} = (abs({p}) > 1e9) ? 1 : {target_dim};")
    return render_blocks(blk), dict(seed_model.data)


def meta_bounded_matrix_container(
    seed_model: SeedModel, rng: random.Random, tag: int
) -> Optional[tuple[str, dict]]:
    """Rewrite static local matrix[K, K] declarations in model to matrix[k, k]."""
    blk = stan_source.blocks(seed_model.code)
    model = blk.get("model")
    if not model:
        return None
    matches = [
        m for m in LOCAL_MAT_DECL_RE.finditer(model)
        if m.group(2) == m.group(3)
    ]
    if not matches:
        return None
    p = _pick_param_expr(blk, rng)
    target_dim = matches[0].group(2)
    k = fresh_name("bmk", tag)
    new_model = re.sub(
        rf"\bmatrix\s*\[\s*{re.escape(target_dim)}\s*,\s*{re.escape(target_dim)}\s*\]",
        f"matrix[{k}, {k}]",
        model,
    )
    if new_model == model:
        return None
    blk["model"] = new_model
    _prepend_model_decls(blk, f"int {k} = (abs({p}) > 1e9) ? 1 : {target_dim};")
    return render_blocks(blk), dict(seed_model.data)


def meta_bounded_padded_local(
    seed_model: SeedModel, rng: random.Random, tag: int
) -> Optional[tuple[str, dict]]:
    """Allocate a runtime-bounded local vector with poisoned tail and slice it."""
    blk = stan_source.blocks(seed_model.code)
    if "model" not in blk or "data" not in blk:
        return None
    tvecs = _find_typed_data_vecs(blk, seed_model.data)
    if not tvecs:
        return None
    _kind, vname, dim_expr, vlen = rng.choice(tvecs)
    p = _pick_param_expr(blk, rng)
    pad_r = rng.choice([2, 3, 4])
    cap = fresh_name("bcap", tag)
    lo = fresh_name("blo", tag)
    hi = fresh_name("bhi", tag)
    buf = fresh_name("bbuf", tag)
    idx = fresh_name("bi", tag)
    ref = fresh_name("bref", tag)
    expr = fresh_name("bexp", tag)
    mode = rng.choice(["sum", "mean", "normal_lpdf"])
    if mode == "sum":
        expr_rhs = f"sum({buf}[{lo}:{hi}] + {p})"
        loop_acc = f"{ref} += {vname}[{idx}] + {p};"
    elif mode == "mean":
        expr_rhs = f"mean({buf}[{lo}:{hi}] + {p})"
        loop_acc = f"{ref} += ({vname}[{idx}] + {p}) / ({hi} * 1.0);"
    else:
        expr_rhs = f"normal_lpdf({buf}[{lo}:{hi}] | {p}, 1.5)"
        loop_acc = f"{ref} += normal_lpdf({vname}[{idx}] | {p}, 1.5);"
    snippet = (
        f"{{\n"
        f"  int {cap} = {dim_expr} + {pad_r};\n"
        f"  if (abs({p}) > 0.2) {cap} = {dim_expr};\n"
        f"  int {lo} = 1;\n"
        f"  int {hi} = {dim_expr};\n"
        f"  if (abs({p}) > 0.2 && {vlen} >= 2) {hi} = 1;\n"
        f"  vector[{cap}] {buf};\n"
        f"  for ({idx} in 1:{dim_expr}) {{\n"
        f"    {buf}[{idx}] = {vname}[{idx}];\n"
        f"  }}\n"
        f"  for ({idx} in ({dim_expr} + 1):{cap}) {{\n"
        f"    {buf}[{idx}] = {POISON_SENTINELS[tag % len(POISON_SENTINELS)]};\n"
        f"  }}\n"
        f"  real {ref} = 0.0;\n"
        f"  for ({idx} in 1:{hi}) {{\n"
        f"    {loop_acc}\n"
        f"  }}\n"
        f"  real {expr} = {expr_rhs};\n"
        f"  target += {expr} - {ref};\n"
        f"}}"
    )
    _append_model(blk, snippet)
    return render_blocks(blk), dict(seed_model.data)


def _iter_top_level_stmt_spans(body: str) -> list[tuple[int, int]]:
    """Return (start, end) spans of top-level statements inside a block body."""
    spans: list[tuple[int, int]] = []
    n = len(body)
    depth = 0
    start = 0
    i = 0
    while i < n:
        c = body[i]
        if c == '"':
            i = stan_source._skip_string(body, i)
            continue
        if c == "/" and i + 1 < n and body[i + 1] == "/":
            nl = body.find("\n", i + 2)
            i = n if nl < 0 else nl + 1
            continue
        if c == "/" and i + 1 < n and body[i + 1] == "*":
            end_c = body.find("*/", i + 2)
            i = n if end_c < 0 else end_c + 2
            continue
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth = max(0, depth - 1)
            if depth == 0 and c == "}":
                if body[start:i + 1].strip():
                    spans.append((start, i + 1))
                start = i + 1
        elif c == ";" and depth == 0:
            if body[start:i + 1].strip():
                spans.append((start, i + 1))
            start = i + 1
        i += 1
    return spans


def _is_control_stmt(stmt: str) -> bool:
    return bool(re.match(r"^\s*(?:if|else|for|while|profile)\b", stmt))


def _has_ternary(stmt: str) -> bool:
    return "?" in stmt


def _has_unsafe_materialize_ctx(stmt: str) -> bool:
    return stmt.lstrip().startswith("{") or "||" in stmt or "&&" in stmt


def _leading_indent(body: str, pos: int) -> str:
    line_start = body.rfind("\n", 0, pos) + 1
    # Take whitespace from the first non-blank line of the span.
    seg = body[line_start:pos + 1]
    if seg.strip():
        return re.match(r"^[ \t]*", body[line_start:]).group(0)
    m = re.match(r"^[\s\n]*?([ \t]*)\S", body[pos:])
    return m.group(1) if m else "  "


def meta_materialize_subexpr(
    seed_model: SeedModel, rng: random.Random, tag: int
) -> Optional[tuple[str, dict]]:
    """Hoist a slice or target RHS inside a top-level non-control statement.

    Never hoists out of `if`/`else`/`for`/`while` blocks or ternary arms, and
    always places the hoisted declaration immediately before the exact
    statement that uses it (preserving lexical scope and `lo`/`hi` ordering).
    """
    blk = stan_source.blocks(seed_model.code)
    model = blk.get("model")
    if not model:
        return None
    local = fresh_name("mat", tag)
    spans = _iter_top_level_stmt_spans(model)
    tvecs = _find_typed_data_vecs(blk, seed_model.data)
    tvec_dims = {name: (kind, dim_expr) for kind, name, dim_expr, _ in tvecs}

    # 1. Static slice v[1:D] inside a standalone non-control, non-ternary stmt.
    for s, e in spans:
        stmt = model[s:e]
        if (
            _is_control_stmt(stmt)
            or _has_ternary(stmt)
            or _has_unsafe_materialize_ctx(stmt)
        ):
            continue
        for kind, vname, dim_expr, _vlen in tvecs:
            static_re = re.compile(
                rf"\b{re.escape(vname)}\s*\[\s*1\s*:\s*{re.escape(dim_expr)}\s*\]"
            )
            if static_re.search(stmt):
                indent = _leading_indent(model, s)
                lead_ws = stmt[:len(stmt) - len(stmt.lstrip())]
                body_stmt = stmt[len(lead_ws):]
                decl = f"{lead_ws}{kind}[{dim_expr}] {local} = {vname}[1:{dim_expr}];\n{indent}"
                new_stmt = decl + static_re.sub(local, body_stmt)
                blk["model"] = model[:s] + new_stmt + model[e:]
                return render_blocks(blk), dict(seed_model.data)

    # 2. Runtime slice v[lo:hi] inside a standalone non-control, non-ternary stmt.
    rt_slice_re = re.compile(
        r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([A-Za-z_][A-Za-z0-9_]*)\s*\]"
    )
    for s, e in spans:
        stmt = model[s:e]
        if (
            _is_control_stmt(stmt)
            or _has_ternary(stmt)
            or _has_unsafe_materialize_ctx(stmt)
        ):
            continue
        for m in rt_slice_re.finditer(stmt):
            vname, lo_e, hi_e = m.group(1), m.group(2), m.group(3)
            if vname not in tvec_dims:
                continue
            kind, _ = tvec_dims[vname]
            indent = _leading_indent(model, s)
            lead_ws = stmt[:len(stmt) - len(stmt.lstrip())]
            body_stmt = stmt[len(lead_ws):]
            rel_s = m.start() - len(lead_ws)
            rel_e = m.end() - len(lead_ws)
            decl = f"{lead_ws}{kind}[({hi_e}) - ({lo_e}) + 1] {local} = {m.group(0)};\n{indent}"
            new_stmt = decl + body_stmt[:rel_s] + local + body_stmt[rel_e:]
            blk["model"] = model[:s] + new_stmt + model[e:]
            return render_blocks(blk), dict(seed_model.data)

    # 3. Standalone top-level `target += <expr>;` statement.
    tgt_re = re.compile(r"^([\s]*)target\s*\+=\s*([^;]+);$", re.DOTALL)
    cands: list[tuple[int, int, str, str]] = []
    for s, e in spans:
        stmt = model[s:e]
        if _is_control_stmt(stmt) or _has_unsafe_materialize_ctx(stmt):
            continue
        tm = tgt_re.match(stmt)
        if tm:
            cands.append((s, e, tm.group(1), tm.group(2).strip()))
    if not cands:
        return None
    s, e, lead_ws, rhs = rng.choice(cands)
    indent = _leading_indent(model, s)
    replacement = f"{lead_ws}real {local} = {rhs};\n{indent}target += {local};"
    blk["model"] = model[:s] + replacement + model[e:]
    return render_blocks(blk), dict(seed_model.data)


_STANDALONE_TARGET_PDF_RE = re.compile(
    r"^(\s*target\s*\+=\s*)([A-Za-z0-9_]+)_(lpdf|lpmf)\s*\("
)


def _match_standalone_target_pdf(stmt: str) -> Optional[tuple[str, str, str, int]]:
    """Match strictly `target += <dist>_(lpdf|lpmf)(<args>);` with no tail ops."""
    m = _STANDALONE_TARGET_PDF_RE.match(stmt)
    if not m:
        return None
    open_paren = m.end() - 1
    try:
        close_paren = stan_source.find_closing(stmt, open_paren)
    except ValueError:
        return None
    # Reject any trailing multiplier/expression such as `* x;` or `+ foo;`.
    tail = stmt[close_paren:].strip()
    if tail != ";":
        return None
    return m.group(1), m.group(2), m.group(3), m.end()


def meta_propto_diff(
    seed_model: SeedModel, rng: random.Random, tag: int
) -> Optional[tuple[str, dict]]:
    """Rewrite standalone top-level `target += _lpdf/_lpmf(...);` to `_lupdf/_lupmf`.

    Strictly skips:
      - calls nested inside `log_mix`/`log_sum_exp`/nonlinear expressions
      - calls with any trailing multiplier/expression (e.g. `* x;`)
      - calls inside `if`/`else`/`while`/`profile` control blocks
      - calls inside `for` loops (unless top-level? Strictly top-level additive
        only so parameter-dependent loop bounds can never break propto diff.)
    """
    blk = stan_source.blocks(seed_model.code)
    model = blk.get("model")
    if not model:
        return None
    cands: list[tuple[int, int, str, str, str, int]] = []
    for s, e in _iter_top_level_stmt_spans(model):
        stmt = model[s:e]
        if _is_control_stmt(stmt):
            continue
        parsed = _match_standalone_target_pdf(stmt)
        if parsed is not None:
            prefix, dist, kind, end_off = parsed
            cands.append((s, e, prefix, dist, kind, end_off))
    if not cands:
        return None
    if len(cands) == 1 or rng.random() < 0.7:
        chosen = set(range(len(cands)))
    else:
        chosen = {rng.randrange(len(cands))}
    parts: list[str] = []
    last = 0
    for idx, (s, e, prefix, dist, kind, end_off) in enumerate(cands):
        parts.append(model[last:s])
        stmt = model[s:e]
        if idx in chosen:
            new_kind = "lupdf" if kind == "lpdf" else "lupmf"
            parts.append(f"{prefix}{dist}_{new_kind}(" + stmt[end_off:])
        else:
            parts.append(stmt)
        last = e
    parts.append(model[last:])
    new_model = "".join(parts)
    if new_model == model:
        return None
    blk["model"] = new_model
    return render_blocks(blk), dict(seed_model.data)


def meta_for_to_while(
    seed_model: SeedModel, rng: random.Random, tag: int
) -> Optional[tuple[str, dict]]:
    """Semantics-preserving for -> while loop swap."""
    blk = stan_source.blocks(seed_model.code)
    data = dict(seed_model.data)
    if not mut_for_to_while_swap(blk, data, rng, tag):
        return None
    return render_blocks(blk), data


def meta_while_to_for(
    seed_model: SeedModel, rng: random.Random, tag: int
) -> Optional[tuple[str, dict]]:
    """Semantics-preserving while -> for loop swap."""
    blk = stan_source.blocks(seed_model.code)
    data = dict(seed_model.data)
    if not mut_while_to_for_swap(blk, data, rng, tag):
        return None
    return render_blocks(blk), data


def meta_bounded_int_index_multi(
    seed_model: SeedModel, rng: random.Random, tag: int
) -> Optional[tuple[str, dict]]:
    """Gather via bounded array[] int keep[1:nk] with poisoned tail indices."""
    blk = stan_source.blocks(seed_model.code)
    if "model" not in blk or "data" not in blk:
        return None
    tvecs = _find_typed_data_vecs(blk, seed_model.data)
    if not tvecs:
        return None
    _kind, vname, dim_expr, vlen = rng.choice(tvecs)
    p = _pick_param_expr(blk, rng)
    keep = fresh_name("idxk", tag)
    nk = fresh_name("ink", tag)
    idx = fresh_name("idi", tag)
    ref = fresh_name("idref", tag)
    got = fresh_name("idgot", tag)
    keep_len = vlen + 2
    keep_vals = list(range(1, vlen + 1)) + [0, 999999]
    new_data = dict(seed_model.data)
    new_data[keep] = keep_vals
    _append_data(blk, f"array[{keep_len}] int {keep};")
    snippet = (
        f"{{\n"
        f"  int {nk} = {dim_expr};\n"
        f"  if (abs({p}) > 0.2 && {vlen} >= 2) {nk} = 1;\n"
        f"  real {ref} = 0.0;\n"
        f"  for ({idx} in 1:{nk}) {ref} += {vname}[{keep}[{idx}]] + {p};\n"
        f"  real {got} = sum({vname}[{keep}[1:{nk}]] + {p});\n"
        f"  target += {got} - {ref};\n"
        f"}}"
    )
    _append_model(blk, snippet)
    return render_blocks(blk), new_data


def meta_bounded_empty_slice(
    seed_model: SeedModel, rng: random.Random, tag: int
) -> Optional[tuple[str, dict]]:
    """Exercise k==0 empty slices and empty bounded array[] int with poison tails."""
    blk = stan_source.blocks(seed_model.code)
    if "model" not in blk or "data" not in blk:
        return None
    tvecs = _find_typed_data_vecs(blk, seed_model.data)
    if not tvecs:
        return None
    _kind, vname, dim_expr, vlen = rng.choice(tvecs)
    p = _pick_param_expr(blk, rng)
    lo = fresh_name("elo", tag)
    hi = fresh_name("ehi", tag)
    ek = fresh_name("ek", tag)
    evec = fresh_name("evec", tag)
    ekeep = fresh_name("ekeep", tag)
    eref = fresh_name("eref", tag)
    snippet = (
        f"{{\n"
        f"  int {lo} = 2;\n"
        f"  int {hi} = 1;\n"
        f"  int {ek} = 0;\n"
        f"  real {eref} = 0.0;\n"
        f"  array[{dim_expr}] int {ekeep} = rep_array(0, {dim_expr});\n"
        f"  if (abs({p}) > 0.2 && {vlen} >= 2) {{\n"
        f"    {hi} = 2;\n"
        f"    {ek} = 1;\n"
        f"    {ekeep}[1] = 1;\n"
        f"    {eref} = {vname}[2] + {vname}[1];\n"
        f"  }}\n"
        f"  vector[{ek}] {evec} = rep_vector(0.0, {ek});\n"
        f"  target += (sum({vname}[{lo}:{hi}]) + sum({evec}) + sum({vname}[{ekeep}[1:{ek}]])) - {eref};\n"
        f"}}"
    )
    _append_model(blk, snippet)
    return render_blocks(blk), dict(seed_model.data)


DYNAMIC_META_OPS: frozenset[str] = frozenset({
    "meta_bounded_vector_container",
    "meta_bounded_matrix_container",
    "meta_bounded_padded_local",
    "meta_bounded_int_index_multi",
    "meta_bounded_empty_slice",
})


MetamorphicFn = Callable[[SeedModel, random.Random, int], Optional[tuple[str, dict]]]

METAMORPHIC_MUTATORS: tuple[tuple[str, MetamorphicFn], ...] = (
    ("meta_runtime_slice_poisoned", meta_runtime_slice_poisoned),
    ("meta_mixed_slice_poisoned", meta_mixed_slice_poisoned),
    ("meta_bounded_vector_container", meta_bounded_vector_container),
    ("meta_bounded_matrix_container", meta_bounded_matrix_container),
    ("meta_bounded_padded_local", meta_bounded_padded_local),
    ("meta_bounded_int_index_multi", meta_bounded_int_index_multi),
    ("meta_bounded_empty_slice", meta_bounded_empty_slice),
    ("meta_materialize_subexpr", meta_materialize_subexpr),
    ("meta_propto_diff", meta_propto_diff),
    ("meta_for_to_while", meta_for_to_while),
    ("meta_while_to_for", meta_while_to_for),
)

METAMORPHIC_MODE: dict[str, str] = {
    "meta_propto_diff": "propto_diff",
}


def generate_metamorphic_pair(
    seed_model: SeedModel, rng: random.Random, tag: int
) -> Optional[tuple[str, str, dict]]:
    """Pick a random applicable metamorphic mutator; return (op, code, data)."""
    mut_list = list(METAMORPHIC_MUTATORS)
    rng.shuffle(mut_list)
    for mname, fn in mut_list:
        res = fn(seed_model, rng, tag)
        if res is not None:
            mcode, mdata = res
            return mname, mcode, mdata
    return None


# ---------------------------------------------------------------------------
# Optional corpus seed loading from tests/fixtures/*.stan + *.json
# ---------------------------------------------------------------------------

KNOWN_FIXTURE_SKIPS: frozenset[str] = frozenset({
    "block_negative_extent",
    "gqconst",
    "interp_fallback_ode",
    "structured_ragged_matvec_mismatch",
    "view_island_flat_array",
    "view_matrix_ternary_mismatch",
    "viewc_cholesky_zero_rect",
    "viewc_eigen_zero_rect",
    "wapar_both_error",
    "wapar_lp_error",
})


def load_fixture_seeds(fixtures_dir: Path, max_seeds: int = 80) -> list[SeedModel]:
    seeds: list[SeedModel] = []
    if not fixtures_dir.is_dir():
        return seeds
    for stan_path in sorted(fixtures_dir.glob("*.stan")):
        if stan_path.stem in KNOWN_FIXTURE_SKIPS:
            continue
        json_path = stan_path.with_suffix(".json")
        if not json_path.is_file():
            continue
        try:
            text = stan_path.read_text(encoding="utf-8", errors="replace")
            if "STANLI-LIT: FAIL" in text:
                continue
            data = json.loads(json_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                continue
            blk = stan_source.blocks(text)
            if "model" not in blk or not find_scalar_params(blk):
                continue
            # Keep compact fixtures for fast fuzzing throughput.
            if len(text) > 4000:
                continue
            seeds.append(SeedModel(name=f"fx_{stan_path.stem}", code=text, data=data))
        except Exception:
            continue
        if len(seeds) >= max_seeds:
            break
    return seeds


def load_regression_seeds(repo_root: Path = REPO, max_seeds: int = 80) -> list[SeedModel]:
    """Load real regression & dynamic-E2E models as mutation seeds."""
    seeds: list[SeedModel] = []
    sources = (
        ("reg", repo_root / "tests" / "regressions"),
        ("dyn", repo_root / "tests" / "fixtures" / "dyn_e2e"),
    )
    for prefix, directory in sources:
        if not directory.is_dir():
            continue
        for stan_path in sorted(directory.glob("*.stan")):
            if stan_path.stem in KNOWN_FIXTURE_SKIPS:
                continue
            json_path = stan_path.with_suffix(".json")
            if not json_path.is_file():
                continue
            try:
                text = stan_path.read_text(encoding="utf-8", errors="replace")
                if "STANLI-LIT: FAIL" in text:
                    continue
                data = json.loads(json_path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    continue
                blk = stan_source.blocks(text)
                if "model" not in blk:
                    continue
                # Allow scalar or vector/row_vector params (e.g. issue1001, rbmi_mmrm).
                if not find_scalar_params(blk):
                    continue
                if len(text) > 8000:
                    continue
                seeds.append(SeedModel(name=f"{prefix}_{stan_path.stem}", code=text, data=data))
            except Exception:
                continue
            if len(seeds) >= max_seeds:
                return seeds
    return seeds


# ---------------------------------------------------------------------------
# Public C ABI central finite-difference gradient checker
# ---------------------------------------------------------------------------

STANLI_EVAL_INTERNAL_ERROR = 3


class StanliLib:
    """Thin ctypes wrapper over libstanli for central FD gradient checks."""

    def __init__(self, lib_path: Path):
        self.lib = ctypes.CDLL(str(lib_path))
        self.lib.stanli_model_new_with_opts.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self.lib.stanli_model_new_with_opts.restype = ctypes.c_void_p
        self.lib.stanli_model_free.argtypes = [ctypes.c_void_p]
        self.lib.stanli_model_free.restype = None
        self.lib.stanli_n_unconstrained.argtypes = [ctypes.c_void_p]
        self.lib.stanli_n_unconstrained.restype = ctypes.c_int64
        self.lib.stanli_grad.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self.lib.stanli_grad.restype = ctypes.c_int

    def check_model_fd(
        self,
        name: str,
        mir_text: str,
        data_json: str,
        seed: int,
        n_points: int = 2,
        eps: float = 1e-6,
        rel_tol: float = 1e-5,
    ) -> tuple[bool, Optional[str], int]:
        """Return (ok, failure_message, components_checked)."""
        err_buf = ctypes.create_string_buffer(2048)
        m = self.lib.stanli_model_new_with_opts(
            mir_text.encode("utf-8"),
            data_json.encode("utf-8"),
            None,
            err_buf,
            len(err_buf),
        )
        if not m:
            msg = err_buf.value.decode("utf-8", errors="replace").strip() or "model compile failed"
            return False, f"compile_fail: {msg}", 0
        try:
            p = int(self.lib.stanli_n_unconstrained(m))
            if p <= 0:
                return True, None, 0
            rng = random.Random(seed)
            checked = 0
            for _ in range(n_points):
                # Avoid tiny values near 0.0 where injected `p > 0` branches kink.
                theta = []
                for _i in range(p):
                    mag = rng.uniform(0.08, 0.45)
                    theta.append(mag if rng.random() < 0.5 else -mag)
                buf = (ctypes.c_double * p)(*theta)
                grad = (ctypes.c_double * p)()
                lp = ctypes.c_double()
                rc = self.lib.stanli_grad(
                    m, buf, 1, ctypes.byref(lp), grad, err_buf, len(err_buf)
                )
                if rc == STANLI_EVAL_INTERNAL_ERROR:
                    msg = err_buf.value.decode("utf-8", errors="replace")
                    return (
                        False,
                        f"STANLI_EVAL_INTERNAL_ERROR at theta={theta}: {msg}",
                        checked,
                    )
                if rc != 0:
                    continue
                if not math.isfinite(lp.value):
                    continue
                ad_g = [grad[i] for i in range(p)]
                for i in range(p):
                    ad_finite = math.isfinite(ad_g[i])
                    # Skip when |lp| is so large that IEEE-754 double roundoff
                    # overwhelms the O(eps) central-difference numerator.
                    ulp_noise = max(1.0, abs(lp.value)) * 2.220446049250313e-16 / eps
                    if ad_finite and ulp_noise > 1e-3 * max(1.0, abs(ad_g[i])):
                        continue
                    fd1, fd_err = _central_fd_one(self, m, theta, i, eps)
                    if fd_err is not None:
                        return False, fd_err, checked
                    if fd1 is None or not math.isfinite(fd1):
                        continue
                    if ad_finite:
                        passed, skipped = fd_check_pair(
                            ad_g[i], fd1, fd1, rel_tol, lp_abs=abs(lp.value), eps=eps
                        )
                        if passed and not skipped:
                            checked += 1
                            continue
                    # Step-halving kink check: if the point straddles a branch
                    # jump (e.g. `if (p > 0)`), fd(eps) and fd(eps/2) disagree.
                    # Also verifies consistent finite FD when AD is NaN/Inf.
                    fd2, fd_err2 = _central_fd_one(self, m, theta, i, eps * 0.5)
                    if fd_err2 is not None:
                        return False, fd_err2, checked
                    if fd2 is None or not math.isfinite(fd2):
                        continue
                    passed2, skipped2 = fd_check_pair(
                        ad_g[i], fd1, fd2, rel_tol, lp_abs=abs(lp.value), eps=eps
                    )
                    if not passed2:
                        return (
                            False,
                            f"FD mismatch on param[{i}] at theta={theta}: "
                            f"lp={lp.value:.12g} ad={ad_g[i]:.12g} "
                            f"fd({eps})={fd1:.12g} fd({eps * 0.5})={fd2:.12g}",
                            checked,
                        )
                    if not skipped2:
                        checked += 1
            return True, None, checked
        finally:
            self.lib.stanli_model_free(m)

    def check_propto_diff(
        self,
        name: str,
        oracle_mir: str,
        oracle_data_json: str,
        mutant_mir: str,
        mutant_data_json: str,
        seed: int,
        n_points: int = 2,
        rel_tol: float = 1e-9,
        abs_tol: float = 1e-10,
    ) -> tuple[bool, Optional[str], int]:
        """Check lp(p1)-lp(p2) == lupdf(p1)-lupdf(p2) and grad equality."""
        err_o = ctypes.create_string_buffer(2048)
        mo = self.lib.stanli_model_new_with_opts(
            oracle_mir.encode("utf-8"),
            oracle_data_json.encode("utf-8"),
            None,
            err_o,
            len(err_o),
        )
        if not mo:
            return True, None, 0
        try:
            err_m = ctypes.create_string_buffer(2048)
            mm = self.lib.stanli_model_new_with_opts(
                mutant_mir.encode("utf-8"),
                mutant_data_json.encode("utf-8"),
                None,
                err_m,
                len(err_m),
            )
            if not mm:
                return True, None, 0
            try:
                p_o = int(self.lib.stanli_n_unconstrained(mo))
                p_m = int(self.lib.stanli_n_unconstrained(mm))
                if p_o != p_m:
                    return (
                        False,
                        f"unconstrained dim mismatch: oracle={p_o} mutant={p_m}",
                        0,
                    )
                if p_o <= 0:
                    return True, None, 0
                rng = random.Random(seed)
                checked = 0
                for _ in range(max(1, n_points)):
                    p1 = [
                        (mag if rng.random() < 0.5 else -mag)
                        for mag in (rng.uniform(0.08, 0.45) for _i in range(p_o))
                    ]
                    p2 = [
                        (mag if rng.random() < 0.5 else -mag)
                        for mag in (rng.uniform(0.08, 0.45) for _i in range(p_o))
                    ]
                    if p1 == p2:
                        p2[0] = -p2[0]
                    vals = []
                    for pt in (p1, p2):
                        buf = (ctypes.c_double * p_o)(*pt)
                        go = (ctypes.c_double * p_o)()
                        gm = (ctypes.c_double * p_o)()
                        lpo = ctypes.c_double()
                        lpm = ctypes.c_double()
                        rco = self.lib.stanli_grad(
                            mo, buf, 1, ctypes.byref(lpo), go, err_o, len(err_o)
                        )
                        rcm = self.lib.stanli_grad(
                            mm, buf, 1, ctypes.byref(lpm), gm, err_m, len(err_m)
                        )
                        if rco == STANLI_EVAL_INTERNAL_ERROR:
                            msg = err_o.value.decode("utf-8", errors="replace")
                            return (
                                False,
                                f"oracle STANLI_EVAL_INTERNAL_ERROR at theta={pt}: {msg}",
                                checked,
                            )
                        if rcm == STANLI_EVAL_INTERNAL_ERROR:
                            msg = err_m.value.decode("utf-8", errors="replace")
                            return (
                                False,
                                f"mutant STANLI_EVAL_INTERNAL_ERROR at theta={pt}: {msg}",
                                checked,
                            )
                        if rco != rcm:
                            msg_o = err_o.value.decode("utf-8", errors="replace")
                            msg_m = err_m.value.decode("utf-8", errors="replace")
                            return (
                                False,
                                f"eval rc mismatch at theta={pt}: "
                                f"oracle={rco} ({msg_o}) mutant={rcm} ({msg_m})",
                                checked,
                            )
                        vals.append((rco, lpo.value, [go[i] for i in range(p_o)],
                                     lpm.value, [gm[i] for i in range(p_o)], pt))
                    if vals[0][0] != 0 or vals[1][0] != 0:
                        continue
                    ok, detail = compare_propto_pair(
                        vals[0][1], vals[0][2], vals[1][1], vals[1][2],
                        vals[0][3], vals[0][4], vals[1][3], vals[1][4],
                        rel_tol=rel_tol, abs_tol=abs_tol,
                    )
                    if not ok:
                        return (
                            False,
                            f"{detail} at p1={vals[0][5]} p2={vals[1][5]}",
                            checked,
                        )
                    checked += 1
                return True, None, checked
            finally:
                self.lib.stanli_model_free(mm)
        finally:
            self.lib.stanli_model_free(mo)

    def check_metamorphic_pair(
        self,
        name: str,
        oracle_mir: str,
        oracle_data_json: str,
        mutant_mir: str,
        mutant_data_json: str,
        seed: int,
        n_points: int = 2,
        rel_tol: float = 1e-9,
        abs_tol: float = 1e-10,
        require_checked: bool = False,
    ) -> tuple[bool, Optional[str], int]:
        """Compare (lp, grad) of oracle and mutant at random points."""
        err_o = ctypes.create_string_buffer(2048)
        mo = self.lib.stanli_model_new_with_opts(
            oracle_mir.encode("utf-8"),
            oracle_data_json.encode("utf-8"),
            None,
            err_o,
            len(err_o),
        )
        if not mo:
            if require_checked:
                msg = err_o.value.decode("utf-8", errors="replace")
                return False, f"oracle model creation failed: {msg}", 0
            return True, None, 0
        try:
            err_m = ctypes.create_string_buffer(2048)
            mm = self.lib.stanli_model_new_with_opts(
                mutant_mir.encode("utf-8"),
                mutant_data_json.encode("utf-8"),
                None,
                err_m,
                len(err_m),
            )
            if not mm:
                if require_checked:
                    msg = err_m.value.decode("utf-8", errors="replace")
                    return False, f"mutant model creation failed: {msg}", 0
                return True, None, 0
            try:
                p_o = int(self.lib.stanli_n_unconstrained(mo))
                p_m = int(self.lib.stanli_n_unconstrained(mm))
                if p_o != p_m:
                    return (
                        False,
                        f"unconstrained dim mismatch: oracle={p_o} mutant={p_m}",
                        0,
                    )
                if p_o <= 0:
                    if require_checked:
                        return False, f"oracle has zero unconstrained params ({p_o})", 0
                    return True, None, 0
                rng = random.Random(seed)
                checked = 0
                for _ in range(n_points):
                    theta = []
                    for _i in range(p_o):
                        mag = rng.uniform(0.08, 0.45)
                        theta.append(mag if rng.random() < 0.5 else -mag)
                    buf = (ctypes.c_double * p_o)(*theta)
                    grad_o = (ctypes.c_double * p_o)()
                    grad_m = (ctypes.c_double * p_o)()
                    lp_o = ctypes.c_double()
                    lp_m = ctypes.c_double()
                    rc_o = self.lib.stanli_grad(
                        mo, buf, 1, ctypes.byref(lp_o), grad_o, err_o, len(err_o)
                    )
                    rc_m = self.lib.stanli_grad(
                        mm, buf, 1, ctypes.byref(lp_m), grad_m, err_m, len(err_m)
                    )
                    if rc_o == STANLI_EVAL_INTERNAL_ERROR:
                        msg = err_o.value.decode("utf-8", errors="replace")
                        return (
                            False,
                            f"oracle STANLI_EVAL_INTERNAL_ERROR at theta={theta}: {msg}",
                            checked,
                        )
                    if rc_m == STANLI_EVAL_INTERNAL_ERROR:
                        msg = err_m.value.decode("utf-8", errors="replace")
                        return (
                            False,
                            f"mutant STANLI_EVAL_INTERNAL_ERROR at theta={theta}: {msg}",
                            checked,
                        )
                    if rc_o != rc_m:
                        msg_o = err_o.value.decode("utf-8", errors="replace")
                        msg_m = err_m.value.decode("utf-8", errors="replace")
                        return (
                            False,
                            f"eval rc mismatch at theta={theta}: "
                            f"oracle={rc_o} ({msg_o}) mutant={rc_m} ({msg_m})",
                            checked,
                        )
                    if rc_o != 0:
                        continue
                    g_o = [grad_o[i] for i in range(p_o)]
                    g_m = [grad_m[i] for i in range(p_o)]
                    ok, detail = compare_eval_results(
                        lp_o.value,
                        g_o,
                        lp_m.value,
                        g_m,
                        rel_tol=rel_tol,
                        abs_tol=abs_tol,
                    )
                    if not ok:
                        return False, f"{detail} at theta={theta}", checked
                    checked += 1
                if require_checked and checked == 0:
                    return False, "zero valid points checked", 0
                return True, None, checked
            finally:
                self.lib.stanli_model_free(mm)
        finally:
            self.lib.stanli_model_free(mo)


def compare_eval_results(
    lp_o: float,
    g_o: list[float],
    lp_m: float,
    g_m: list[float],
    rel_tol: float = 1e-9,
    abs_tol: float = 1e-10,
) -> tuple[bool, Optional[str]]:
    """Pure comparison helper for metamorphic (lp, grad) equality."""
    if len(g_o) != len(g_m):
        return False, f"grad length mismatch: oracle={len(g_o)} mutant={len(g_m)}"
    if math.isfinite(lp_o) != math.isfinite(lp_m):
        return (
            False,
            f"lp finiteness mismatch: oracle={lp_o:.12g} mutant={lp_m:.12g}",
        )
    if not math.isfinite(lp_o):
        if not (math.isnan(lp_o) and math.isnan(lp_m)) and lp_o != lp_m:
            return False, f"lp non-finite mismatch: oracle={lp_o} mutant={lp_m}"
    else:
        tol = abs_tol + rel_tol * max(1.0, abs(lp_o), abs(lp_m))
        diff = abs(lp_o - lp_m)
        if diff > tol:
            return (
                False,
                f"lp mismatch: oracle={lp_o:.15g} mutant={lp_m:.15g} "
                f"diff={diff:.3e} tol={tol:.3e}",
            )
    for i, (vo, vm) in enumerate(zip(g_o, g_m)):
        if math.isfinite(vo) != math.isfinite(vm):
            return (
                False,
                f"grad[{i}] finiteness mismatch: oracle={vo:.12g} mutant={vm:.12g}",
            )
        if not math.isfinite(vo):
            if not (math.isnan(vo) and math.isnan(vm)) and vo != vm:
                return False, f"grad[{i}] non-finite mismatch: oracle={vo} mutant={vm}"
            continue
        tol = abs_tol + rel_tol * max(1.0, abs(vo), abs(vm))
        diff = abs(vo - vm)
        if diff > tol:
            return (
                False,
                f"grad[{i}] mismatch: oracle={vo:.15g} mutant={vm:.15g} "
                f"diff={diff:.3e} tol={tol:.3e}",
            )
    return True, None


def _nonfinite_kind(v: float) -> str:
    if math.isfinite(v):
        return "finite"
    if math.isnan(v):
        return "nan"
    return "+inf" if v > 0 else "-inf"


def compare_propto_pair(
    lp_o1: float,
    g_o1: list[float],
    lp_o2: float,
    g_o2: list[float],
    lp_m1: float,
    g_m1: list[float],
    lp_m2: float,
    g_m2: list[float],
    rel_tol: float = 1e-9,
    abs_tol: float = 1e-10,
) -> tuple[bool, Optional[str]]:
    """Pure check: lp_o(p1)-lp_o(p2)==lp_m(p1)-lp_m(p2) and grad equality."""
    for label, lp_a, lp_b in (("p1", lp_o1, lp_m1), ("p2", lp_o2, lp_m2)):
        ka, kb = _nonfinite_kind(lp_a), _nonfinite_kind(lp_b)
        if ka != kb:
            return (
                False,
                f"propto {label} lp non-finite/kind mismatch: "
                f"oracle={lp_a:.12g} ({ka}) mutant={lp_b:.12g} ({kb})",
            )
    if math.isfinite(lp_o1) and math.isfinite(lp_o2):
        d_o = lp_o1 - lp_o2
        d_m = lp_m1 - lp_m2
        # Scale tolerance strictly against the difference magnitude, not a
        # huge constant absolute LP offset.
        tol = abs_tol + rel_tol * max(abs(d_o), abs(d_m), 1.0)
        diff = abs(d_o - d_m)
        if diff > tol:
            return (
                False,
                f"propto lp diff mismatch: oracle_diff={d_o:.15g} "
                f"mutant_diff={d_m:.15g} diff={diff:.3e} tol={tol:.3e}",
            )
    for label, go, gm in (("p1", g_o1, g_m1), ("p2", g_o2, g_m2)):
        if len(go) != len(gm):
            return False, f"propto {label} grad length mismatch: oracle={len(go)} mutant={len(gm)}"
        for i, (vo, vm) in enumerate(zip(go, gm)):
            ko, km = _nonfinite_kind(vo), _nonfinite_kind(vm)
            if ko != km:
                return (
                    False,
                    f"propto {label} grad[{i}] non-finite/kind mismatch: "
                    f"oracle={vo:.12g} ({ko}) mutant={vm:.12g} ({km})",
                )
            if ko != "finite":
                continue
            tol = abs_tol + rel_tol * max(1.0, abs(vo), abs(vm))
            diff = abs(vo - vm)
            if diff > tol:
                return (
                    False,
                    f"propto {label} grad[{i}] mismatch: oracle={vo:.15g} "
                    f"mutant={vm:.15g} diff={diff:.3e} tol={tol:.3e}",
                )
    return True, None


# ---------------------------------------------------------------------------
# Domain-rejection parity helper (propto x real active/data-only x interp/JIT).
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DomainRejectionCase:
    name: str
    active_code: str
    active_propto_code: str
    inactive_code: str
    inactive_propto_code: str
    data: dict
    active_theta: tuple[float, ...]
    inactive_theta: tuple[float, ...]
    inactive_data: Optional[dict] = None
    expected_msg: str = ""

    def code_for(self, propto: bool, active: bool) -> str:
        if active:
            return self.active_propto_code if propto else self.active_code
        return self.inactive_propto_code if propto else self.inactive_code

    def data_for(self, active: bool) -> dict:
        if not active and self.inactive_data is not None:
            return self.inactive_data
        return self.data

    def theta_for(self, active: bool) -> tuple[float, ...]:
        return self.active_theta if active else self.inactive_theta


DEFAULT_DOMAIN_REJECTION_CASES: tuple[DomainRejectionCase, ...] = (
    DomainRejectionCase(
        name="nan_input",
        active_code="parameters { real x; } model { target += normal_lpdf(x | 0, 1); }",
        active_propto_code="parameters { real x; } model { target += normal_lupdf(x | 0, 1); }",
        inactive_code="data { real d; } parameters { real x; } model { target += normal_lpdf(d | 0, 1); }",
        inactive_propto_code="data { real d; } parameters { real x; } model { target += normal_lupdf(d | 0, 1); }",
        data={},
        inactive_data={"d": float("nan")},
        active_theta=(float("nan"),),
        inactive_theta=(0.1,),
        expected_msg="is nan",
    ),
    DomainRejectionCase(
        name="non_pd_cov",
        active_code=(
            "data { matrix[1, 1] S; } parameters { vector[1] y; } "
            "model { target += multi_normal_lpdf(y | [0.0]', S); }"
        ),
        active_propto_code=(
            "data { matrix[1, 1] S; } parameters { vector[1] y; } "
            "model { target += multi_normal_lupdf(y | [0.0]', S); }"
        ),
        inactive_code=(
            "data { matrix[1, 1] S; } parameters { real x; } "
            "model { target += multi_normal_lpdf([0.1]' | [0.0]', S); }"
        ),
        inactive_propto_code=(
            "data { matrix[1, 1] S; } parameters { real x; } "
            "model { target += multi_normal_lupdf([0.1]' | [0.0]', S); }"
        ),
        data={"S": [[-1.0]]},
        active_theta=(0.1,),
        inactive_theta=(0.1,),
        expected_msg="not positive definite",
    ),
    DomainRejectionCase(
        name="asymmetric_cov",
        active_code=(
            "data { matrix[2, 2] S; } parameters { vector[2] y; } "
            "model { target += multi_normal_lpdf(y | [0.0, 0.0]', S); }"
        ),
        active_propto_code=(
            "data { matrix[2, 2] S; } parameters { vector[2] y; } "
            "model { target += multi_normal_lupdf(y | [0.0, 0.0]', S); }"
        ),
        inactive_code=(
            "data { matrix[2, 2] S; } parameters { real x; } "
            "model { target += multi_normal_lpdf([0.1, -0.1]' | [0.0, 0.0]', S); }"
        ),
        inactive_propto_code=(
            "data { matrix[2, 2] S; } parameters { real x; } "
            "model { target += multi_normal_lupdf([0.1, -0.1]' | [0.0, 0.0]', S); }"
        ),
        data={"S": [[1.0, 2.0], [0.0, 1.0]]},
        active_theta=(0.1, -0.1),
        inactive_theta=(0.1,),
        expected_msg="not symmetric",
    ),
    DomainRejectionCase(
        name="slice_lo_zero",
        active_code=(
            "data { int<lower=2> N; vector[N] y; int lo; } parameters { real mu; } "
            "model { target += normal_lpdf(y[lo:N] | mu, 1.0); }"
        ),
        active_propto_code=(
            "data { int<lower=2> N; vector[N] y; int lo; } parameters { real mu; } "
            "model { target += normal_lupdf(y[lo:N] | mu, 1.0); }"
        ),
        inactive_code=(
            "data { int<lower=2> N; vector[N] y; int lo; } parameters { real x; } "
            "model { target += normal_lpdf(y[lo:N] | 0.0, 1.0); }"
        ),
        inactive_propto_code=(
            "data { int<lower=2> N; vector[N] y; int lo; } parameters { real x; } "
            "model { target += normal_lupdf(y[lo:N] | 0.0, 1.0); }"
        ),
        data={"N": 4, "y": [0.1, 0.2, 0.3, 0.4], "lo": 0},
        active_theta=(0.1,),
        inactive_theta=(0.1,),
        expected_msg="out of range",
    ),
    DomainRejectionCase(
        name="slice_hi_oob",
        active_code=(
            "data { int<lower=2> N; vector[N] y; int hi; } parameters { real mu; } "
            "model { target += normal_lpdf(y[1:hi] | mu, 1.0); }"
        ),
        active_propto_code=(
            "data { int<lower=2> N; vector[N] y; int hi; } parameters { real mu; } "
            "model { target += normal_lupdf(y[1:hi] | mu, 1.0); }"
        ),
        inactive_code=(
            "data { int<lower=2> N; vector[N] y; int hi; } parameters { real x; } "
            "model { target += normal_lpdf(y[1:hi] | 0.0, 1.0); }"
        ),
        inactive_propto_code=(
            "data { int<lower=2> N; vector[N] y; int hi; } parameters { real x; } "
            "model { target += normal_lupdf(y[1:hi] | 0.0, 1.0); }"
        ),
        data={"N": 4, "y": [0.1, 0.2, 0.3, 0.4], "hi": 5},
        active_theta=(0.1,),
        inactive_theta=(0.1,),
        expected_msg="out of range",
    ),
    DomainRejectionCase(
        name="shape_mismatch",
        active_code=(
            "data { int<lower=2> N; vector[N] a; int<lower=2> M; vector[M] b; } "
            "parameters { real mu; } "
            "model { target += normal_lpdf(a + b | mu, 1.0); }"
        ),
        active_propto_code=(
            "data { int<lower=2> N; vector[N] a; int<lower=2> M; vector[M] b; } "
            "parameters { real mu; } "
            "model { target += normal_lupdf(a + b | mu, 1.0); }"
        ),
        inactive_code=(
            "data { int<lower=2> N; vector[N] a; int<lower=2> M; vector[M] b; } "
            "parameters { real x; } "
            "model { target += normal_lpdf(a + b | 0.0, 1.0); }"
        ),
        inactive_propto_code=(
            "data { int<lower=2> N; vector[N] a; int<lower=2> M; vector[M] b; } "
            "parameters { real x; } "
            "model { target += normal_lupdf(a + b | 0.0, 1.0); }"
        ),
        data={"N": 3, "a": [0.1, 0.2, 0.3], "M": 4, "b": [0.1, 0.2, 0.3, 0.4]},
        active_theta=(0.1,),
        inactive_theta=(0.1,),
        expected_msg="must match in size",
    ),
)


_INTERNAL_REJECTION_RE = re.compile(
    r"(?i)(?:internal|ssa dominance|cannot be compiled|syntax error|"
    r"semantic error|sigsegv|sigbus|sigabrt|\babort\b)"
)


def check_domain_rejection_matrix(
    cases: list[DomainRejectionCase] | tuple[DomainRejectionCase, ...],
    eval_fn: Callable[[DomainRejectionCase, bool, int, str], tuple[str, int, str]],
) -> tuple[bool, list[str]]:
    """Verify invalid cases reject semantically across propto x active x backend.

    `eval_fn(case, propto, active, backend)` returns `(stage, rc, message)` where
    `stage` is `'stanc_crash'`, `'compile'`, `'eval'`, or `'internal'`.
    Valid rejections are non-zero `rc` from `'compile'` or `'eval'` carrying
    the expected semantic message (never `STANLI_EVAL_INTERNAL_ERROR`, never
    `'stanc_crash'`/`'internal'`, and never compiler/internal failure markers).
    """
    failures: list[str] = []
    for case in cases:
        observed: dict[tuple[bool, int, str], tuple[str, int, str]] = {}
        for backend in ("interp", "jit"):
            for propto in (False, True):
                for active in (0, 1):
                    stage, rc, msg = eval_fn(case, propto, active, backend)
                    observed[(propto, active, backend)] = (stage, rc, msg)
                    if stage in ("stanc_crash", "internal"):
                        failures.append(
                            f"FAIL_DOMAIN_INTERNAL [{case.name}] "
                            f"propto={propto} active={active} backend={backend}: "
                            f"stage={stage} {msg}"
                        )
                    elif rc == 0:
                        failures.append(
                            f"FAIL_DOMAIN_ACCEPT [{case.name}] "
                            f"propto={propto} active={active} backend={backend}: "
                            f"invalid input was accepted (rc=0)"
                        )
                    elif stage == "eval" and rc == STANLI_EVAL_INTERNAL_ERROR:
                        failures.append(
                            f"FAIL_DOMAIN_INTERNAL [{case.name}] "
                            f"propto={propto} active={active} backend={backend}: {msg}"
                        )
                    elif _INTERNAL_REJECTION_RE.search(msg):
                        failures.append(
                            f"FAIL_DOMAIN_INTERNAL [{case.name}] "
                            f"propto={propto} active={active} backend={backend}: "
                            f"non-semantic error: {msg}"
                        )
                    elif case.expected_msg and case.expected_msg.lower() not in msg.lower():
                        failures.append(
                            f"FAIL_DOMAIN_INTERNAL [{case.name}] "
                            f"propto={propto} active={active} backend={backend}: "
                            f"expected {case.expected_msg!r}, got: {msg}"
                        )
        # Verify stage parity across propto={False,True} and backend={interp,jit}
        # for each active mode independently (data-only vs param-dependent).
        for active in (0, 1):
            slice_stages = {
                (p, b): observed[(p, active, b)][0]
                for p in (False, True)
                for b in ("interp", "jit")
            }
            if len(set(slice_stages.values())) > 1:
                failures.append(
                    f"FAIL_DOMAIN_PARITY [{case.name}] active={active} "
                    f"inconsistent stages: {slice_stages}"
                )
    return not failures, failures


def run_domain_rejection_parity(
    stanli_check: Path,
    lib_path: Path,
    cases: tuple[DomainRejectionCase, ...] = DEFAULT_DOMAIN_REJECTION_CASES,
    timeout_s: float = 60.0,
) -> tuple[bool, list[str]]:
    """Run DEFAULT_DOMAIN_REJECTION_CASES with real active vs data-only MIRs."""
    with tempfile.TemporaryDirectory(prefix="stanli-domain-parity-") as tmp:
        root = Path(tmp)
        mir_cache: dict[tuple[str, bool, int], tuple[str, str]] = {}
        for case in cases:
            for active in (0, 1):
                for propto in (False, True):
                    sp = root / f"{case.name}_a{active}_p{int(propto)}.stan"
                    sp.write_text(case.code_for(propto, bool(active)), encoding="utf-8")
                    status, payload = emit_mir(stanli_check, sp, 20.0)
                    if status == "crash":
                        mir_cache[(case.name, propto, active)] = ("stanc_crash", payload)
                    elif status != "ok":
                        mir_cache[(case.name, propto, active)] = ("compile", payload)
                    else:
                        mir_cache[(case.name, propto, active)] = ("ok", payload)

        script = (
            "import ctypes, json, os, sys\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "import fuzz_stan_mutations as fsm\n"
            "slib = fsm.StanliLib(sys.argv[2])\n"
            "req = json.loads(sys.stdin.read())\n"
            "out = []\n"
            "for item in req:\n"
            "  err = ctypes.create_string_buffer(2048)\n"
            "  m = slib.lib.stanli_model_new_with_opts(\n"
            "    item['mir'].encode(), item['data'].encode(), None, err, len(err))\n"
            "  if not m:\n"
            "    out.append(['compile', 1, err.value.decode('utf-8', 'replace')])\n"
            "    continue\n"
            "  try:\n"
            "    th = item['theta']\n"
            "    p = len(th)\n"
            "    buf = (ctypes.c_double * p)(*th)\n"
            "    lp = ctypes.c_double()\n"
            "    grad = (ctypes.c_double * p)()\n"
            "    rc = slib.lib.stanli_grad(m, buf, 1, ctypes.byref(lp), grad, err, len(err))\n"
            "    out.append(['eval', int(rc), err.value.decode('utf-8', 'replace')])\n"
            "  finally:\n"
            "    slib.lib.stanli_model_free(m)\n"
            "print(json.dumps({'backend_env': os.environ.get('STANLI_DISABLE_JIT', '0'), 'rows': out}))\n"
        )
        req_items = []
        keys = []
        for case in cases:
            for active in (0, 1):
                for propto in (False, True):
                    st, payload = mir_cache[(case.name, propto, active)]
                    if st != "ok":
                        continue
                    req_items.append({
                        "mir": payload,
                        "data": json.dumps(case.data_for(bool(active))),
                        "theta": list(case.theta_for(bool(active))),
                    })
                    keys.append((case.name, propto, active))
        req_json = json.dumps(req_items)
        results: dict[tuple[str, bool, int, str], tuple[str, int, str]] = {}
        for backend in ("interp", "jit"):
            env = os.environ.copy()
            env.setdefault("STANLI_VERIFY_IR", "1")
            env.setdefault("STANLI_POISON_SCRATCH", "1")
            if backend == "interp":
                env["STANLI_DISABLE_JIT"] = "1"
            else:
                env.pop("STANLI_DISABLE_JIT", None)
            try:
                proc = subprocess.run(
                    [sys.executable, "-c", script, str(Path(__file__).resolve().parent), str(lib_path)],
                    input=req_json,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
            except subprocess.TimeoutExpired:
                return False, [f"FAIL_DOMAIN_TIMEOUT backend={backend} after {timeout_s:.1f}s"]
            if proc.returncode != 0:
                return False, [
                    f"FAIL_DOMAIN_INTERNAL backend={backend} rc={proc.returncode}: "
                    f"{(proc.stderr or proc.stdout).strip()[-400:]}"
                ]
            payload_obj = json.loads(proc.stdout)
            expected_flag = "1" if backend == "interp" else "0"
            if payload_obj.get("backend_env") != expected_flag:
                return False, [
                    f"FAIL_DOMAIN_INTERNAL backend={backend} env mismatch: "
                    f"got STANLI_DISABLE_JIT={payload_obj.get('backend_env')!r}"
                ]
            for k, row in zip(keys, payload_obj["rows"]):
                results[(k[0], k[1], k[2], backend)] = (row[0], row[1], row[2])

        def _lookup(case: DomainRejectionCase, propto: bool, active: int, backend: str):
            st, payload = mir_cache[(case.name, propto, active)]
            if st != "ok":
                return (st, 1, payload)
            return results[(case.name, propto, active, backend)]

        return check_domain_rejection_matrix(cases, _lookup)


def _central_fd_one(
    slib: StanliLib, m: int, theta: list[float], idx: int, eps: float
) -> tuple[Optional[float], Optional[str]]:
    p = len(theta)
    orig = theta[idx]
    err_buf = ctypes.create_string_buffer(1024)
    try:
        theta[idx] = orig + eps
        b_hi = (ctypes.c_double * p)(*theta)
        lp_hi = ctypes.c_double()
        rc_hi = slib.lib.stanli_grad(
            m, b_hi, 1, ctypes.byref(lp_hi), None, err_buf, len(err_buf)
        )
        if rc_hi == STANLI_EVAL_INTERNAL_ERROR:
            msg = err_buf.value.decode("utf-8", errors="replace")
            return None, f"STANLI_EVAL_INTERNAL_ERROR at FD +{eps} param[{idx}] theta={theta}: {msg}"
        if rc_hi != 0:
            return None, None
        theta[idx] = orig - eps
        b_lo = (ctypes.c_double * p)(*theta)
        lp_lo = ctypes.c_double()
        rc_lo = slib.lib.stanli_grad(
            m, b_lo, 1, ctypes.byref(lp_lo), None, err_buf, len(err_buf)
        )
        if rc_lo == STANLI_EVAL_INTERNAL_ERROR:
            msg = err_buf.value.decode("utf-8", errors="replace")
            return None, f"STANLI_EVAL_INTERNAL_ERROR at FD -{eps} param[{idx}] theta={theta}: {msg}"
        if rc_lo != 0:
            return None, None
        return (lp_hi.value - lp_lo.value) / (2.0 * eps), None
    finally:
        theta[idx] = orig


def fd_check_pair(
    ad_val: float,
    fd_full: float,
    fd_half: float,
    rel_tol: float = 1e-5,
    lp_abs: float = 0.0,
    eps: float = 1e-6,
) -> tuple[bool, bool]:
    """Pure decision helper returning (passed, skipped_for_kink_or_roundoff)."""
    roundoff = max(1.0, lp_abs) * 2.220446049250313e-16 / eps
    if not math.isfinite(ad_val):
        if not (math.isfinite(fd_full) and math.isfinite(fd_half)):
            return True, True
        fd_scale = max(1.0, abs(fd_full), abs(fd_half))
        if roundoff > 1e-3 * fd_scale:
            return True, True
        if abs(fd_full - fd_half) > 1e-3 * fd_scale:
            return True, True
        # Consistent, finite FD derivative contradicts non-finite AD (NaN/Inf).
        return False, False
    if roundoff > 1e-3 * max(1.0, abs(ad_val)):
        return True, True
    scale = max(1.0, abs(ad_val), abs(fd_full))
    if abs(ad_val - fd_full) <= rel_tol * scale + 16.0 * roundoff:
        return True, False
    fd_scale = max(1.0, abs(fd_full), abs(fd_half))
    if abs(fd_full - fd_half) > 1e-3 * fd_scale:
        return True, True
    if abs(ad_val - fd_half) <= rel_tol * max(1.0, abs(ad_val), abs(fd_half)) + 32.0 * roundoff:
        return True, False
    return False, False


# ---------------------------------------------------------------------------
# Compilation, 4-way differential testing, and CLI
# ---------------------------------------------------------------------------

def emit_mir(
    stanli_check: Path, stan_path: Path, timeout_s: float
) -> tuple[str, str]:
    """Return (status, payload) where status is 'ok', 'rejected', or 'crash'."""
    try:
        proc = subprocess.run(
            [str(stanli_check), "--emit-mir", str(stan_path)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return "crash", f"timeout after {timeout_s:.1f}s"
    if proc.returncode < 0:
        err = (proc.stderr or proc.stdout).strip().splitlines()
        detail = err[-1] if err else ""
        return "crash", f"signal {-proc.returncode}" + (f": {detail}" if detail else "")
    if proc.returncode == 0 and proc.stdout.startswith("STANLI6:"):
        return "ok", proc.stdout
    if proc.returncode == 0:
        return "crash", "exit 0 without STANLI6 MIR header"
    err = (proc.stderr or proc.stdout).strip().splitlines()
    return "rejected", (err[-1] if err else f"rc={proc.returncode}")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stanli-check", default="", help="Path to stanli_check")
    ap.add_argument("--fuzzer", default="", help="Path to test_stanlir_fuzzer")
    ap.add_argument("--lib", default="", help="Path to libstanli.{dylib,so} for FD checks")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--target-valid", type=int, default=250,
                    help="Number of stanc3-valid mutated models to test")
    ap.add_argument("--max-attempts", type=int, default=0,
                    help="Max mutation attempts (default: 4 * target-valid)")
    ap.add_argument("--max-steps", type=int, default=3,
                    help="Max chained mutations per model")
    ap.add_argument("--max-seconds", type=int, default=600,
                    help="Wall-clock budget in seconds (0 = unlimited)")
    ap.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 2))
    ap.add_argument("--include-fixtures", action="store_true",
                    help="Also sample seed models from tests/fixtures/*.stan")
    ap.add_argument("--include-regressions", action="store_true", default=True,
                    help="Include tests/regressions/ and tests/fixtures/dyn_e2e/ as seeds (default: on)")
    ap.add_argument("--no-regressions", action="store_true",
                    help="Exclude tests/regressions/ and tests/fixtures/dyn_e2e/ seeds")
    ap.add_argument("--fixtures-dir", default=str(REPO / "tests" / "fixtures"))
    ap.add_argument("--out-dir", default="",
                    help="Directory to preserve failing reproducers (default: temp)")
    ap.add_argument("--emit-only", action="store_true",
                    help="Generate mutated .stan/.json files without compiling/running")
    ap.add_argument("--no-fd", action="store_true",
                    help="Skip central finite-difference checks")
    ap.add_argument("--fd-points", type=int, default=2)
    ap.add_argument("--metamorphic", action="store_true", default=True,
                    help="Enable static-vs-runtime metamorphic oracle checks (default: on when libstanli is available)")
    ap.add_argument("--no-metamorphic", action="store_true",
                    help="Skip static-vs-runtime metamorphic oracle checks")
    ap.add_argument("--meta-points", type=int, default=2)
    ap.add_argument("--meta-rel-tol", type=float, default=1e-9)
    ap.add_argument("--meta-abs-tol", type=float, default=1e-10)
    ap.add_argument("--check-domain-rejection", action="store_true",
                    help="Run real active vs data-only domain-rejection parity matrix")
    ap.add_argument("--per-model-timeout", type=float, default=20.0)
    ap.add_argument("--keep-all", action="store_true",
                    help="Keep all generated mutants in out-dir")
    ap.add_argument("--fd-worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--fd-manifest", default="", help=argparse.SUPPRESS)
    ap.add_argument("--meta-worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--meta-manifest", default="", help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def _run_fd_worker(
    lib_path: Path, manifest_path: Path, n_points: int, per_model_timeout: float
) -> int:
    """Internal subprocess entry point: run FD checks and stream JSONL events."""
    import signal as _signal

    slib = StanliLib(lib_path)
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    use_alarm = hasattr(_signal, "setitimer") and hasattr(_signal, "ITIMER_REAL")
    for entry in entries:
        name = entry["name"]
        mir_text = Path(entry["mir"]).read_text(encoding="utf-8")
        data_json = Path(entry["json"]).read_text(encoding="utf-8")
        print(json.dumps({"event": "start", "name": name}), flush=True)
        if use_alarm and per_model_timeout > 0:
            _signal.setitimer(_signal.ITIMER_REAL, per_model_timeout)
        try:
            ok, reason, comps = slib.check_model_fd(
                name,
                mir_text,
                data_json,
                seed=int(entry["seed"]),
                n_points=n_points,
            )
        finally:
            if use_alarm and per_model_timeout > 0:
                _signal.setitimer(_signal.ITIMER_REAL, 0.0)
        print(
            json.dumps(
                {
                    "event": "result",
                    "name": name,
                    "ok": ok,
                    "reason": reason,
                    "comps": comps,
                }
            ),
            flush=True,
        )
    return 0


def _allocate_phase_budget(
    remaining_s: Optional[float],
    phase: str,
    *,
    has_fd: bool,
    has_meta: bool,
) -> Optional[float]:
    """Split remaining wall-clock budget smoothly across remaining phases.

    Returns None when unbounded, 0.0 when already expired (never granting a
    fresh floor), and otherwise divides remaining_s evenly across the active
    remaining phases so an earlier phase cannot starve later ones.
    """
    if remaining_s is None:
        return None
    if remaining_s <= 0.0:
        return 0.0
    if phase == "4way":
        total = 1.0 + (1.0 if has_fd else 0.0) + (1.0 if has_meta else 0.0)
        return remaining_s / total
    if phase == "fd":
        total = 1.0 + (1.0 if has_meta else 0.0)
        return remaining_s / total
    return remaining_s


def _run_fd_checks_subprocess(
    lib_path: Path,
    valid_entries: list[tuple[str, Path, Path, str, str, dict, list[str]]],
    work_dir: Path,
    out_dir: Path,
    by_name: dict[str, tuple[str, dict, list[str]]],
    seed: int,
    n_points: int,
    per_model_timeout: float,
    remaining_s: Optional[float],
    env: dict[str, str],
) -> tuple[int, int, list[str], bool]:
    """Run central FD checks in an isolated timed subprocess."""
    fd_manifest = work_dir / "fd_manifest.json"
    payload = [
        {
            "name": name,
            "mir": str(mp),
            "json": str(jp),
            "seed": seed ^ ((idx + 1) * 0x9E3779B9),
        }
        for idx, (name, mp, jp, _mir, _code, _data, _ops) in enumerate(valid_entries)
    ]
    fd_manifest.write_text(json.dumps(payload), encoding="utf-8")
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--fd-worker",
        "--lib",
        str(lib_path),
        "--fd-manifest",
        str(fd_manifest),
        "--fd-points",
        str(n_points),
        "--per-model-timeout",
        str(per_model_timeout),
    ]
    fd_rc = 0
    raw_out = ""
    raw_err = ""
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=remaining_s,
        )
        fd_rc = proc.returncode
        raw_out = proc.stdout or ""
        raw_err = proc.stderr or ""
    except subprocess.TimeoutExpired as exc:
        fd_rc = 124
        out_s = exc.stdout or ""
        err_s = exc.stderr or ""
        raw_out = out_s.decode("utf-8", errors="replace") if isinstance(out_s, bytes) else out_s
        raw_err = err_s.decode("utf-8", errors="replace") if isinstance(err_s, bytes) else err_s

    checked_models = 0
    checked_comps = 0
    fd_fails: list[str] = []
    saved_repro = False
    last_started: Optional[str] = None
    finished: set[str] = set()
    for line in raw_out.splitlines():
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind = ev.get("event")
        if kind == "start":
            last_started = ev.get("name")
        elif kind == "result":
            name = ev.get("name", "")
            finished.add(name)
            checked_models += 1
            checked_comps += int(ev.get("comps", 0))
            if not ev.get("ok", True):
                reason = ev.get("reason") or "FD check failed"
                prefix = "FAIL_FD_COMPILE" if str(reason).startswith("compile_fail:") else "FAIL_FD"
                msg = f"{prefix} [model={name}] {reason}"
                print(msg, flush=True)
                fd_fails.append(msg)
                if name in by_name:
                    code, data, ops = by_name[name]
                    _save_repro(out_dir, name, code, data, ops, msg)
                    saved_repro = True

    if fd_rc != 0:
        culprit = last_started if (last_started and last_started not in finished) else None
        detail = f"signal {-fd_rc}" if fd_rc < 0 else (
            "timeout" if fd_rc == 124 else f"rc={fd_rc}"
        )
        msg = (
            f"FAIL_FD_ABNORMAL {detail}"
            + (f" [model={culprit}]" if culprit else "")
        )
        print(msg, flush=True)
        fd_fails.append(msg)
        crash_dir = out_dir / "repros" / (culprit or "_fd_crash")
        crash_dir.mkdir(parents=True, exist_ok=True)
        (crash_dir / "fd_output.txt").write_text(
            raw_out + ("\n" + raw_err if raw_err else ""), encoding="utf-8"
        )
        if culprit and culprit in by_name:
            code, data, ops = by_name[culprit]
            _save_repro(out_dir, culprit, code, data, ops, msg)
        else:
            shutil.copytree(work_dir, crash_dir / "work", dirs_exist_ok=True)
            (crash_dir / "meta.json").write_text(
                json.dumps({"rc": fd_rc, "cmd": cmd, "culprit": culprit}, indent=2),
                encoding="utf-8",
            )
        saved_repro = True

    return checked_models, checked_comps, fd_fails, saved_repro


def _save_repro(
    out_dir: Path, name: str, stan_code: str, data: dict, ops: list[str], reason: str
) -> None:
    repro_dir = out_dir / "repros" / name
    repro_dir.mkdir(parents=True, exist_ok=True)
    (repro_dir / f"{name}.stan").write_text(stan_code, encoding="utf-8")
    (repro_dir / f"{name}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    (repro_dir / "meta.json").write_text(
        json.dumps({"name": name, "mutations": ops, "reason": reason}, indent=2),
        encoding="utf-8",
    )


def _save_metamorphic_repro(
    out_dir: Path,
    name: str,
    op_name: str,
    oracle_code: str,
    oracle_data: dict,
    mutant_code: str,
    mutant_data: dict,
    reason: str,
) -> None:
    repro_dir = out_dir / "repros" / name
    repro_dir.mkdir(parents=True, exist_ok=True)
    (repro_dir / "oracle.stan").write_text(oracle_code, encoding="utf-8")
    (repro_dir / "oracle.json").write_text(json.dumps(oracle_data, indent=2), encoding="utf-8")
    (repro_dir / "mutant.stan").write_text(mutant_code, encoding="utf-8")
    (repro_dir / "mutant.json").write_text(json.dumps(mutant_data, indent=2), encoding="utf-8")
    (repro_dir / "meta.json").write_text(
        json.dumps(
            {
                "name": name,
                "kind": "metamorphic",
                "mutation": op_name,
                "reason": reason,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _run_metamorphic_worker(
    lib_path: Path,
    manifest_path: Path,
    n_points: int,
    per_model_timeout: float,
    rel_tol: float,
    abs_tol: float,
) -> int:
    """Internal subprocess entry point: run metamorphic checks and stream JSONL."""
    import signal as _signal

    slib = StanliLib(lib_path)
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    use_alarm = hasattr(_signal, "setitimer") and hasattr(_signal, "ITIMER_REAL")
    for entry in entries:
        name = entry["name"]
        oracle_mir = Path(entry["oracle_mir"]).read_text(encoding="utf-8")
        oracle_json = Path(entry["oracle_json"]).read_text(encoding="utf-8")
        mutant_mir = Path(entry["mutant_mir"]).read_text(encoding="utf-8")
        mutant_json = Path(entry["mutant_json"]).read_text(encoding="utf-8")
        print(json.dumps({"event": "start", "name": name}), flush=True)
        if use_alarm and per_model_timeout > 0:
            _signal.setitimer(_signal.ITIMER_REAL, per_model_timeout)
        try:
            mode = entry.get("mode", "equiv")
            if mode == "propto_diff":
                ok, reason, points = slib.check_propto_diff(
                    name,
                    oracle_mir,
                    oracle_json,
                    mutant_mir,
                    mutant_json,
                    seed=int(entry["seed"]),
                    n_points=n_points,
                    rel_tol=rel_tol,
                    abs_tol=abs_tol,
                )
            else:
                ok, reason, points = slib.check_metamorphic_pair(
                    name,
                    oracle_mir,
                    oracle_json,
                    mutant_mir,
                    mutant_json,
                    seed=int(entry["seed"]),
                    n_points=n_points,
                    rel_tol=rel_tol,
                    abs_tol=abs_tol,
                    require_checked=bool(entry.get("require_checked", False)),
                )
        finally:
            if use_alarm and per_model_timeout > 0:
                _signal.setitimer(_signal.ITIMER_REAL, 0.0)
        print(
            json.dumps(
                {
                    "event": "result",
                    "name": name,
                    "ok": ok,
                    "reason": reason,
                    "points": points,
                }
            ),
            flush=True,
        )
    return 0


def _run_metamorphic_checks_subprocess(
    lib_path: Path,
    meta_entries: list[tuple[str, str, Path, Path, Path, Path, str, dict, str, dict]],
    work_dir: Path,
    out_dir: Path,
    seed: int,
    n_points: int,
    rel_tol: float,
    abs_tol: float,
    per_model_timeout: float,
    remaining_s: Optional[float],
    env: dict[str, str],
) -> tuple[int, int, list[str], bool]:
    """Run static-vs-runtime metamorphic checks in an isolated timed subprocess."""
    meta_manifest = work_dir / "meta_manifest.json"
    by_name: dict[str, tuple[str, str, dict, str, dict]] = {}
    payload = []
    for idx, (
        name, op_name, o_mir_p, o_json_p, m_mir_p, m_json_p,
        o_code, o_data, m_code, m_data,
    ) in enumerate(meta_entries):
        payload.append(
            {
                "name": name,
                "op": op_name,
                "mode": METAMORPHIC_MODE.get(op_name, "equiv"),
                "require_checked": op_name in DYNAMIC_META_OPS,
                "oracle_mir": str(o_mir_p),
                "oracle_json": str(o_json_p),
                "mutant_mir": str(m_mir_p),
                "mutant_json": str(m_json_p),
                "seed": seed ^ ((idx + 1) * 0x85EBCA6B),
            }
        )
        by_name[name] = (op_name, o_code, o_data, m_code, m_data)
    meta_manifest.write_text(json.dumps(payload), encoding="utf-8")
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--meta-worker",
        "--lib",
        str(lib_path),
        "--meta-manifest",
        str(meta_manifest),
        "--meta-points",
        str(n_points),
        "--meta-rel-tol",
        str(rel_tol),
        "--meta-abs-tol",
        str(abs_tol),
        "--per-model-timeout",
        str(per_model_timeout),
    ]
    meta_rc = 0
    raw_out = ""
    raw_err = ""
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=remaining_s,
        )
        meta_rc = proc.returncode
        raw_out = proc.stdout or ""
        raw_err = proc.stderr or ""
    except subprocess.TimeoutExpired as exc:
        meta_rc = 124
        out_s = exc.stdout or ""
        err_s = exc.stderr or ""
        raw_out = out_s.decode("utf-8", errors="replace") if isinstance(out_s, bytes) else out_s
        raw_err = err_s.decode("utf-8", errors="replace") if isinstance(err_s, bytes) else err_s

    checked_pairs = 0
    checked_points = 0
    meta_fails: list[str] = []
    saved_repro = False
    last_started: Optional[str] = None
    finished: set[str] = set()
    for line in raw_out.splitlines():
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind = ev.get("event")
        if kind == "start":
            last_started = ev.get("name")
        elif kind == "result":
            name = ev.get("name", "")
            finished.add(name)
            checked_pairs += 1
            checked_points += int(ev.get("points", 0))
            if not ev.get("ok", True):
                reason = ev.get("reason") or "metamorphic check failed"
                op_name = by_name[name][0] if name in by_name else ""
                msg = f"FAIL_META [model={name}] [op={op_name}] {reason}"
                print(msg, flush=True)
                meta_fails.append(msg)
                if name in by_name:
                    op_name, o_code, o_data, m_code, m_data = by_name[name]
                    _save_metamorphic_repro(
                        out_dir, name, op_name, o_code, o_data, m_code, m_data, msg
                    )
                    saved_repro = True

    if meta_rc != 0:
        culprit = last_started if (last_started and last_started not in finished) else None
        detail = f"signal {-meta_rc}" if meta_rc < 0 else (
            "timeout" if meta_rc == 124 else f"rc={meta_rc}"
        )
        msg = (
            f"FAIL_META_ABNORMAL {detail}"
            + (f" [model={culprit}]" if culprit else "")
        )
        print(msg, flush=True)
        meta_fails.append(msg)
        crash_dir = out_dir / "repros" / (culprit or "_meta_crash")
        crash_dir.mkdir(parents=True, exist_ok=True)
        (crash_dir / "meta_output.txt").write_text(
            raw_out + ("\n" + raw_err if raw_err else ""), encoding="utf-8"
        )
        if culprit and culprit in by_name:
            op_name, o_code, o_data, m_code, m_data = by_name[culprit]
            _save_metamorphic_repro(
                out_dir, culprit, op_name, o_code, o_data, m_code, m_data, msg
            )
        else:
            shutil.copytree(work_dir, crash_dir / "work", dirs_exist_ok=True)
            (crash_dir / "meta.json").write_text(
                json.dumps({"rc": meta_rc, "cmd": cmd, "culprit": culprit}, indent=2),
                encoding="utf-8",
            )
        saved_repro = True

    return checked_pairs, checked_points, meta_fails, saved_repro


def _default_lib_path(fuzzer_path: Path) -> Optional[Path]:
    for cand in ("libstanli.dylib", "libstanli.so"):
        p = fuzzer_path.parent / cand
        if p.is_file():
            return p
    return None


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.fd_worker:
        if not args.lib or not args.fd_manifest:
            sys.exit("--fd-worker requires --lib and --fd-manifest")
        return _run_fd_worker(
            Path(args.lib).resolve(),
            Path(args.fd_manifest).resolve(),
            args.fd_points,
            args.per_model_timeout,
        )
    if args.meta_worker:
        if not args.lib or not args.meta_manifest:
            sys.exit("--meta-worker requires --lib and --meta-manifest")
        return _run_metamorphic_worker(
            Path(args.lib).resolve(),
            Path(args.meta_manifest).resolve(),
            args.meta_points,
            args.per_model_timeout,
            args.meta_rel_tol,
            args.meta_abs_tol,
        )
    t0 = time.monotonic()
    deadline = (t0 + args.max_seconds) if args.max_seconds > 0 else float("inf")

    rng = random.Random(args.seed)
    seeds = list(BUILTIN_SEEDS)
    if (args.include_regressions and not args.no_regressions) or args.include_fixtures:
        seeds.extend(load_regression_seeds(REPO))
    if args.include_fixtures:
        seeds.extend(load_fixture_seeds(Path(args.fixtures_dir)))

    tmp_root = Path(tempfile.mkdtemp(prefix="stanli-mutfuzz-"))
    out_dir = Path(args.out_dir).resolve() if args.out_dir else tmp_root
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = tmp_root / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    saved_repro = False

    try:
        if args.emit_only:
            count = 0
            for idx in range(args.target_valid):
                sm = rng.choice(seeds)
                code, ops = apply_mutations(sm, rng, args.max_steps, idx + 1)
                if not ops:
                    continue
                name = f"mut_{args.seed}_{idx:04d}_{sm.name}"
                (out_dir / f"{name}.stan").write_text(code, encoding="utf-8")
                (out_dir / f"{name}.json").write_text(json.dumps(sm.data), encoding="utf-8")
                count += 1
            print(f"fuzz_stan_mutations: emit_only generated={count} out_dir={out_dir}")
            return 0

        stanli_check = Path(args.stanli_check).resolve()
        fuzzer = Path(args.fuzzer).resolve()
        if not stanli_check.is_file():
            sys.exit(f"missing --stanli-check: {stanli_check}")
        if not fuzzer.is_file():
            sys.exit(f"missing --fuzzer: {fuzzer}")

        want_meta = bool(args.metamorphic) and not args.no_metamorphic
        lib_path: Optional[Path] = None
        if (not args.no_fd) or want_meta:
            if args.lib:
                cand_lib = Path(args.lib).resolve()
                if not cand_lib.is_file():
                    sys.exit(f"missing --lib: {args.lib}")
                lib_path = cand_lib
            else:
                lib_path = _default_lib_path(fuzzer)

        max_attempts = args.max_attempts or (args.target_valid * 4)
        valid_entries: list[tuple[str, Path, Path, str, str, dict, list[str]]] = []
        compiler_crashes: list[str] = []
        rejected_stanc = 0
        attempts = 0
        op_counts: dict[str, int] = {}
        mutator_attempts: dict[str, int] = {}
        mutator_refusals: dict[str, int] = {}

        # Generate and filter mutants through stanc3 in batches until target_valid.
        # Results are applied strictly in generation order so identical seeds
        # produce identical manifests regardless of worker scheduling.
        batch_size = max(16, args.jobs * 4)
        while len(valid_entries) < args.target_valid and attempts < max_attempts:
            if time.monotonic() >= deadline:
                print(
                    f"fuzz_stan_mutations: reached max_seconds={args.max_seconds} "
                    f"during generation (valid={len(valid_entries)})",
                    flush=True,
                )
                break
            batch = []
            while len(batch) < batch_size and attempts < max_attempts:
                idx = attempts
                attempts += 1
                sm = rng.choice(seeds)
                code, ops = apply_mutations(sm, rng, args.max_steps, idx + 1)
                if not ops:
                    continue
                name = f"mut_{args.seed}_{idx:04d}"
                sp = work_dir / f"{name}.stan"
                jp = work_dir / f"{name}.json"
                mp = work_dir / f"{name}.mir"
                sp.write_text(code, encoding="utf-8")
                jp.write_text(json.dumps(sm.data), encoding="utf-8")
                batch.append((name, sm, code, ops, sp, jp, mp))
            with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
                results = list(
                    pool.map(
                        lambda item: emit_mir(
                            stanli_check, item[4], args.per_model_timeout
                        ),
                        batch,
                    )
                )
            for (name, sm, code, ops, _sp, jp, mp), (status, payload) in zip(
                batch, results
            ):
                if status == "crash":
                    line = f"FAIL_COMPILER [model={name}] {payload}"
                    print(line, flush=True)
                    compiler_crashes.append(line)
                    _save_repro(out_dir, name, code, sm.data, ops, line)
                    saved_repro = True
                    continue
                for op in ops:
                    mutator_attempts[op] = mutator_attempts.get(op, 0) + 1
                if status != "ok":
                    rejected_stanc += 1
                    for op in ops:
                        mutator_refusals[op] = mutator_refusals.get(op, 0) + 1
                    continue
                if len(valid_entries) >= args.target_valid:
                    continue
                mp.write_text(payload, encoding="utf-8")
                valid_entries.append((name, mp, jp, payload, code, sm.data, ops))
                for op in ops:
                    op_counts[op] = op_counts.get(op, 0) + 1

        gen_s = time.monotonic() - t0
        print(
            f"fuzz_stan_mutations: seed={args.seed} attempts={attempts} "
            f"valid={len(valid_entries)} stanc_rejected={rejected_stanc} "
            f"compiler_crashes={len(compiler_crashes)} "
            f"gen_elapsed={gen_s:.2f}s ops={json.dumps(op_counts, sort_keys=True)} "
            f"mutator_attempts={json.dumps(mutator_attempts, sort_keys=True)} "
            f"mutator_refusals={json.dumps(mutator_refusals, sort_keys=True)}",
            flush=True,
        )
        if not valid_entries:
            print("FAIL: generated 0 stanc3-valid mutated models", file=sys.stderr)
            return 1

        manifest_path = work_dir / "manifest.tsv"
        by_name: dict[str, tuple[str, dict, list[str]]] = {}
        with manifest_path.open("w", encoding="utf-8") as fh:
            for name, mp, jp, _mir, code, data, ops in valid_entries:
                fh.write(f"{name}\t{mp}\t{jp}\n")
                by_name[name] = (code, data, ops)

        env = os.environ.copy()
        env.setdefault("STANLI_VERIFY_IR", "1")
        env.setdefault("STANLI_CPP_JIT_VERIFY", "1")
        env.setdefault("STANLI_POISON_SCRATCH", "1")

        fuzzer_cmd = [
            str(fuzzer),
            "--corpus-manifest",
            str(manifest_path),
            "--mutations",
            "0",
            "--seed",
            str(args.seed),
        ]
        has_fd = lib_path is not None and not args.no_fd
        has_meta = lib_path is not None and want_meta
        rem_4way = None if math.isinf(deadline) else (deadline - time.monotonic())
        remaining_s = _allocate_phase_budget(
            rem_4way, "4way", has_fd=has_fd, has_meta=has_meta
        )
        fuzzer_rc = 0
        fuzzer_output = ""
        fuzzer_lines: list[str] = []
        if remaining_s is not None and remaining_s <= 0.0:
            fuzzer_rc = 124
            print("FAIL: test_stanlir_fuzzer skipped (deadline expired)", flush=True)
        else:
            try:
                proc = subprocess.run(
                    fuzzer_cmd,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=remaining_s,
                )
                fuzzer_rc = proc.returncode
                fuzzer_output = proc.stdout + ("\n" + proc.stderr if proc.stderr else "")
                fuzzer_lines = fuzzer_output.splitlines()
            except subprocess.TimeoutExpired as exc:
                fuzzer_rc = 124
                out_s = exc.stdout or ""
                err_s = exc.stderr or ""
                if isinstance(out_s, bytes):
                    out_s = out_s.decode("utf-8", errors="replace")
                if isinstance(err_s, bytes):
                    err_s = err_s.decode("utf-8", errors="replace")
                fuzzer_output = out_s + ("\n" + err_s if err_s else "")
                fuzzer_lines = fuzzer_output.splitlines()
                print(f"FAIL: test_stanlir_fuzzer timed out after {remaining_s:.1f}s", flush=True)

        fail_re = re.compile(r"^FAIL \[model=([^\s\]]+)")
        four_way_fails: list[str] = []
        for line in fuzzer_lines:
            if line.startswith("FAIL ") or line.startswith("test_stanlir_fuzzer (corpus):"):
                print(line, flush=True)
            m = fail_re.match(line)
            if m:
                mname = m.group(1)
                four_way_fails.append(line)
                if mname in by_name:
                    code, data, ops = by_name[mname]
                    _save_repro(out_dir, mname, code, data, ops, line)
                    saved_repro = True

        # Preserve manifest, generated inputs, and full output on abnormal exit
        # (crash/signal/timeout or nonzero exit without per-model FAIL lines).
        if fuzzer_rc < 0 or fuzzer_rc == 124 or (fuzzer_rc != 0 and not four_way_fails):
            crash_dir = out_dir / "repros" / "_fuzzer_crash"
            crash_dir.mkdir(parents=True, exist_ok=True)
            (crash_dir / "fuzzer_output.txt").write_text(fuzzer_output, encoding="utf-8")
            (crash_dir / "meta.json").write_text(
                json.dumps({"rc": fuzzer_rc, "cmd": fuzzer_cmd}, indent=2),
                encoding="utf-8",
            )
            shutil.copytree(work_dir, crash_dir / "work", dirs_exist_ok=True)
            saved_repro = True
            print(
                f"FAIL_FUZZER_ABNORMAL rc={fuzzer_rc} saved={crash_dir}",
                flush=True,
            )

        # Central finite-difference gradient check in an isolated timed subprocess.
        fd_checked_models = 0
        fd_checked_comps = 0
        fd_fails: list[str] = []
        if has_fd:
            rem_fd = None if math.isinf(deadline) else (deadline - time.monotonic())
            fd_remaining = _allocate_phase_budget(
                rem_fd, "fd", has_fd=True, has_meta=has_meta
            )
            if fd_remaining is not None and fd_remaining <= 0.0:
                line = "FAIL_FD_ABNORMAL timeout (deadline expired before FD phase)"
                print(line, flush=True)
                fd_fails.append(line)
            else:
                fd_checked_models, fd_checked_comps, fd_fails, fd_saved = (
                    _run_fd_checks_subprocess(
                        lib_path=lib_path,
                        valid_entries=valid_entries,
                        work_dir=work_dir,
                        out_dir=out_dir,
                        by_name=by_name,
                        seed=args.seed,
                        n_points=args.fd_points,
                        per_model_timeout=args.per_model_timeout,
                        remaining_s=fd_remaining,
                        env=env,
                    )
                )
                saved_repro = saved_repro or fd_saved

        # Static-vs-runtime metamorphic oracle checks in an isolated subprocess.
        meta_checked_pairs = 0
        meta_checked_points = 0
        meta_fails: list[str] = []
        meta_op_counts: dict[str, int] = {}
        if lib_path is not None and want_meta:
            meta_dir = work_dir / "metamorphic"
            meta_dir.mkdir(parents=True, exist_ok=True)
            meta_rng = random.Random(args.seed ^ 0x517CC1B7)
            oracle_cache: dict[str, Optional[tuple[Path, Path]]] = {}
            meta_entries: list[
                tuple[str, str, Path, Path, Path, Path, str, dict, str, dict]
            ] = []
            meta_target = args.target_valid
            meta_max_attempts = max(meta_target * 3, 12)
            meta_attempts = 0
            while len(meta_entries) < meta_target and meta_attempts < meta_max_attempts:
                if time.monotonic() >= deadline:
                    break
                sm = meta_rng.choice(seeds)
                pair = generate_metamorphic_pair(sm, meta_rng, meta_attempts + 1)
                meta_attempts += 1
                if pair is None:
                    continue
                op_name, m_code, m_data = pair
                # Compile & cache oracle once per seed.
                if sm.name not in oracle_cache:
                    o_stan_p = meta_dir / f"oracle_{sm.name}.stan"
                    o_json_p = meta_dir / f"oracle_{sm.name}.json"
                    o_mir_p = meta_dir / f"oracle_{sm.name}.mir"
                    o_stan_p.write_text(sm.code, encoding="utf-8")
                    o_json_p.write_text(json.dumps(sm.data), encoding="utf-8")
                    o_status, o_payload = emit_mir(
                        stanli_check, o_stan_p, args.per_model_timeout
                    )
                    if o_status == "ok":
                        o_mir_p.write_text(o_payload, encoding="utf-8")
                        oracle_cache[sm.name] = (o_mir_p, o_json_p)
                    else:
                        oracle_cache[sm.name] = None
                        if o_status == "crash":
                            line = f"FAIL_COMPILER [model=oracle_{sm.name}] {o_payload}"
                            print(line, flush=True)
                            compiler_crashes.append(line)
                            _save_repro(out_dir, f"oracle_{sm.name}", sm.code, sm.data, ["oracle"], line)
                            saved_repro = True
                cached = oracle_cache[sm.name]
                if cached is None:
                    continue
                o_mir_p, o_json_p = cached
                m_name = f"meta_{args.seed}_{meta_attempts:04d}_{op_name}"
                m_stan_p = meta_dir / f"{m_name}.stan"
                m_json_p = meta_dir / f"{m_name}.json"
                m_mir_p = meta_dir / f"{m_name}.mir"
                m_stan_p.write_text(m_code, encoding="utf-8")
                m_json_p.write_text(json.dumps(m_data), encoding="utf-8")
                m_status, m_payload = emit_mir(
                    stanli_check, m_stan_p, args.per_model_timeout
                )
                if m_status == "crash":
                    line = f"FAIL_COMPILER [model={m_name}] {m_payload}"
                    print(line, flush=True)
                    compiler_crashes.append(line)
                    _save_metamorphic_repro(
                        out_dir, m_name, op_name, sm.code, sm.data, m_code, m_data, line
                    )
                    saved_repro = True
                    continue
                if m_status != "ok":
                    continue
                m_mir_p.write_text(m_payload, encoding="utf-8")
                meta_entries.append(
                    (m_name, op_name, o_mir_p, o_json_p, m_mir_p, m_json_p,
                     sm.code, sm.data, m_code, m_data)
                )
                meta_op_counts[op_name] = meta_op_counts.get(op_name, 0) + 1
            if meta_entries:
                rem_meta = (
                    None if math.isinf(deadline) else (deadline - time.monotonic())
                )
                meta_remaining = _allocate_phase_budget(
                    rem_meta, "meta", has_fd=has_fd, has_meta=True
                )
                if meta_remaining is not None and meta_remaining <= 0.0:
                    line = "FAIL_META_ABNORMAL timeout (deadline expired before meta phase)"
                    print(line, flush=True)
                    meta_fails.append(line)
                else:
                    meta_checked_pairs, meta_checked_points, meta_fails, meta_saved = (
                        _run_metamorphic_checks_subprocess(
                            lib_path=lib_path,
                            meta_entries=meta_entries,
                            work_dir=work_dir,
                            out_dir=out_dir,
                            seed=args.seed,
                            n_points=args.meta_points,
                            rel_tol=args.meta_rel_tol,
                            abs_tol=args.meta_abs_tol,
                            per_model_timeout=args.per_model_timeout,
                            remaining_s=meta_remaining,
                            env=env,
                        )
                    )
                    saved_repro = saved_repro or meta_saved
            if meta_target > 0 and meta_checked_pairs == 0 and not meta_fails and not compiler_crashes:
                line = (
                    f"FAIL_META_EMPTY no metamorphic pairs checked "
                    f"(target={meta_target}, generated={len(meta_entries)})"
                )
                print(line, flush=True)
                meta_fails.append(line)
            print(
                f"fuzz_stan_mutations: meta_ops={json.dumps(meta_op_counts, sort_keys=True)}",
                flush=True,
            )

        domain_fails: list[str] = []
        if args.check_domain_rejection and lib_path is not None:
            _dom_ok, domain_fails = run_domain_rejection_parity(
                stanli_check=stanli_check,
                lib_path=lib_path,
                timeout_s=max(30.0, args.per_model_timeout * len(DEFAULT_DOMAIN_REJECTION_CASES)),
            )
            for line in domain_fails:
                print(line, flush=True)

        total_s = time.monotonic() - t0
        print(
            f"fuzz_stan_mutations: DONE valid={len(valid_entries)} "
            f"compiler_crashes={len(compiler_crashes)} "
            f"4way_rc={fuzzer_rc} 4way_fails={len(four_way_fails)} "
            f"fd_models={fd_checked_models} fd_comps={fd_checked_comps} "
            f"fd_fails={len(fd_fails)} "
            f"meta_pairs={meta_checked_pairs} meta_points={meta_checked_points} "
            f"meta_fails={len(meta_fails)} "
            f"domain_fails={len(domain_fails)} elapsed={total_s:.2f}s",
            flush=True,
        )
        if args.keep_all and out_dir != tmp_root:
            shutil.copytree(work_dir, out_dir / "work", dirs_exist_ok=True)
        ok_all = (
            not compiler_crashes
            and fuzzer_rc == 0
            and not four_way_fails
            and not fd_fails
            and not meta_fails
            and not domain_fails
        )
        return 0 if ok_all else 1
    finally:
        if out_dir == tmp_root and (args.emit_only or args.keep_all or saved_repro):
            print(f"fuzz_stan_mutations: kept {tmp_root}", flush=True)
        else:
            shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
