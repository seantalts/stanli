#!/usr/bin/env python3
"""Seeded structural Stan-source mutation fuzzer with 4-way + FD checking.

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

Mutants are filtered through `stanli_check --emit-mir` (stanc3 frontend),
verified via `test_stanlir_fuzzer --corpus-manifest` (opt-JIT == unopt-JIT ==
opt-interp == unopt-interp, with STANLI_VERIFY_IR=1, STANLI_CPP_JIT_VERIFY=1,
and STANLI_POISON_SCRATCH=1), and optionally checked against central finite differences via libstanli's
public C ABI (`stanli_model_new_with_opts` / `stanli_grad` /
`stanli_model_free`).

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
            f"trace(inverse_spd({mat}))",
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


MutatorFn = Callable[[dict[str, str], dict, random.Random, int], bool]

MUTATORS: tuple[tuple[str, MutatorFn], ...] = (
    ("while_break", mut_wrap_adaptive_while_break),
    ("while_continue", mut_wrap_adaptive_while_continue),
    ("while_break_discrete_post", mut_while_break_discrete_post),
    ("data_int_branch", mut_data_int_to_local_branch),
    ("runtime_slice", mut_static_slice_to_runtime_slice),
    ("bounded_container", mut_bounded_container_inject),
    ("bounded_slice_linalg", mut_bounded_slice_and_linalg),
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
# Optional corpus seed loading from tests/fixtures/*.stan + *.json
# ---------------------------------------------------------------------------

KNOWN_FIXTURE_SKIPS: frozenset[str] = frozenset({
    "block_negative_extent",
    "gqconst",
    "interp_fallback_ode",
    "rectangular",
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
            return True, None, 0  # compile exclusions handled by 4-way fuzzer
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
                    if not math.isfinite(ad_g[i]):
                        continue
                    # Skip when |lp| is so large that IEEE-754 double roundoff
                    # overwhelms the O(eps) central-difference numerator.
                    ulp_noise = max(1.0, abs(lp.value)) * 2.220446049250313e-16 / eps
                    if ulp_noise > 1e-3 * max(1.0, abs(ad_g[i])):
                        continue
                    fd1, fd_err = _central_fd_one(self, m, theta, i, eps)
                    if fd_err is not None:
                        return False, fd_err, checked
                    if fd1 is None or not math.isfinite(fd1):
                        continue
                    passed, skipped = fd_check_pair(
                        ad_g[i], fd1, fd1, rel_tol, lp_abs=abs(lp.value), eps=eps
                    )
                    if passed and not skipped:
                        checked += 1
                        continue
                    # Step-halving kink check: if the point straddles a branch
                    # jump (e.g. `if (p > 0)`), fd(eps) and fd(eps/2) disagree.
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
    ap.add_argument("--fixtures-dir", default=str(REPO / "tests" / "fixtures"))
    ap.add_argument("--out-dir", default="",
                    help="Directory to preserve failing reproducers (default: temp)")
    ap.add_argument("--emit-only", action="store_true",
                    help="Generate mutated .stan/.json files without compiling/running")
    ap.add_argument("--no-fd", action="store_true",
                    help="Skip central finite-difference checks")
    ap.add_argument("--fd-points", type=int, default=2)
    ap.add_argument("--per-model-timeout", type=float, default=20.0)
    ap.add_argument("--keep-all", action="store_true",
                    help="Keep all generated mutants in out-dir")
    ap.add_argument("--fd-worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--fd-manifest", default="", help=argparse.SUPPRESS)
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
                msg = f"FAIL_FD [model={name}] {reason}"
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
    t0 = time.monotonic()
    deadline = (t0 + args.max_seconds) if args.max_seconds > 0 else float("inf")

    rng = random.Random(args.seed)
    seeds = list(BUILTIN_SEEDS)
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

        lib_path: Optional[Path] = None
        if not args.no_fd:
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
                if status != "ok":
                    rejected_stanc += 1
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
            f"gen_elapsed={gen_s:.2f}s ops={json.dumps(op_counts, sort_keys=True)}",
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
        remaining_s = None if math.isinf(deadline) else max(5.0, deadline - time.monotonic())
        fuzzer_rc = 0
        fuzzer_output = ""
        fuzzer_lines: list[str] = []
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
        if lib_path is not None and not args.no_fd:
            fd_remaining = (
                None
                if math.isinf(deadline)
                else max(1.0, deadline - time.monotonic())
            )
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

        total_s = time.monotonic() - t0
        print(
            f"fuzz_stan_mutations: DONE valid={len(valid_entries)} "
            f"compiler_crashes={len(compiler_crashes)} "
            f"4way_rc={fuzzer_rc} 4way_fails={len(four_way_fails)} "
            f"fd_models={fd_checked_models} fd_comps={fd_checked_comps} "
            f"fd_fails={len(fd_fails)} elapsed={total_s:.2f}s",
            flush=True,
        )
        if args.keep_all and out_dir != tmp_root:
            shutil.copytree(work_dir, out_dir / "work", dirs_exist_ok=True)
        ok_all = (
            not compiler_crashes
            and fuzzer_rc == 0
            and not four_way_fails
            and not fd_fails
        )
        return 0 if ok_all else 1
    finally:
        if out_dir == tmp_root and (args.emit_only or args.keep_all or saved_repro):
            print(f"fuzz_stan_mutations: kept {tmp_root}", flush=True)
        else:
            shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
