#!/usr/bin/env python3
"""Emit a structured multi-objective metrics.json scorecard for stanli.

Captures five dimensions without blending them into a weighted scalar:
  - performance: ARM64/x86-64 corpus median, geomean, worst-10 vs CmdStan,
    and basis-idiom geomean (loaded from external timing outputs when given).
  - simplicity: formatted non-comment LOC, max function LOC, and stripped
    .text/__TEXT bytes (via tools/binary_size.py, reported for visibility and
    binary-size guardrails).
  - build_cost: peak single-TU compile RSS, serial build time, tarball bytes,
    and header counts.
  - unity: OP_* opcodes, StanLIR OpKinds, StanLIR passes, AOT-vs-JIT mirror
    markers, and multi-tier dispatch symbols.
  - generalization: optional cycle-over-cycle generalization metrics.

All optional measurement inputs default to None so contributors can snapshot
partial local scorecards without requiring every host or build artifact.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import pathlib
import platform
import re
import subprocess
import sys
from typing import Any

TOOLS_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(TOOLS_DIR) not in sys.path:
  sys.path.insert(0, str(TOOLS_DIR))

import binary_size  # noqa: E402

SCHEMA_VERSION = 1

MAX_FAMILY_SHARE = 0.10
RECHECK_REGRESSION_PCT = 3.0
HARD_FAIL_REGRESSION_PCT = 5.0
MIN_PINNED_RECHECK_ROUNDS = 7

# Deterministic prefix-to-family map for known multi-variant corpus families.
# Entries are (prefix, family_name, require_underscore_boundary), checked in
# order before generic variant-suffix stripping.
MODEL_FAMILY_PREFIXES: tuple[tuple[str, str, bool], ...] = (
    ("ctsem_ctsm", "ctsem_ctsm", False),
    ("covid19imperial", "covid19imperial", True),
    ("eight_schools", "eight_schools", True),
    ("mcycle_gp", "mcycle_gp", False),
    ("radon", "radon", True),
)

# Generic right-anchored variant suffixes stripped iteratively for models not
# matched by an explicit prefix family above.
RE_VARIANT_SUFFIX = re.compile(
    r"(?:_post\d+_\d+|_post\d+|_v\d+|_\d{3,}|_noncentered|_centered|_full|_small)$"
)

SOURCE_EXTS = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx"}
SKIP_DIR_NAMES = {
    ".git",
    "build",
    "deps",
    "ext",
    "node_modules",
    "__pycache__",
}

# Patterns that match real repository mechanism definitions.
RE_OPTABLE_ENTRY = re.compile(r"^\s*X\(\s*(OP_[A-Z0-9_]+)\b")
RE_IR_OPS_MACRO = re.compile(
    r"#define\s+STANLI_IR_OPS\s*\(\s*X\s*\)(.*?)(?:\n\s*\n|\n(?!.*\\))",
    re.DOTALL,
)
RE_IR_OP_ENTRY = re.compile(r"\bX\(\s*([A-Za-z_][A-Za-z0-9_]*)\b")
RE_PASS_DECL = re.compile(
    r"^\s*(?:int|void|bool|PassStats)\s+(pass_[a-zA-Z0-9_]+)\s*\(",
    re.MULTILINE,
)
RE_MIRROR_GUARD = re.compile(
    r"\b(?:STANLI_FGLM_NEON|STANLI_BLOCK_MATH_AOT|STANLI_USE_AOT_MIRROR)\b"
)
RE_DISPATCH_TIER = re.compile(r"\b(?:kTier[A-Z][A-Za-z0-9_]*|STANLI_DISPATCH_[A-Z0-9_]+)\b")

# Conservative C/C++ function header matcher used only for max-function LOC
# tracking (not a full C++ parser).
RE_CONTROL_KW = re.compile(
    r"\b(?:if|else|for|while|switch|catch|return|sizeof|decltype|alignas|"
    r"namespace|class|struct|enum|union|typedef|using|template)\b"
)
RE_FUNC_SIG = re.compile(
    r"^[ \t]*(?:[A-Za-z_][A-Za-z0-9_:<>,~*& \t]+?)\s+"
    r"([A-Za-z_~][A-Za-z0-9_:]*)\s*\([^;]*\)\s*(?:const\s*)?(?:noexcept\s*)?"
    r"(?:override\s*)?(?:final\s*)?\{\s*$"
)


def strip_c_comments(text: str) -> list[str]:
  """Return non-blank code lines after stripping // and /* ... */ comments.

  Preserves string and character literals so comment markers inside quotes do
  not corrupt line counting.
  """
  out: list[str] = []
  i = 0
  n = len(text)
  buf: list[str] = []
  in_block = False
  in_str: str | None = None

  def flush_line() -> None:
    line = "".join(buf).strip()
    buf.clear()
    if line:
      out.append(line)

  while i < n:
    ch = text[i]
    nxt = text[i + 1] if i + 1 < n else ""
    if in_block:
      if ch == "*" and nxt == "/":
        in_block = False
        i += 2
        continue
      if ch == "\n":
        flush_line()
      i += 1
      continue
    if in_str is not None:
      buf.append(ch)
      if ch == "\\" and i + 1 < n:
        buf.append(nxt)
        i += 2
        continue
      if ch == in_str:
        in_str = None
      if ch == "\n":
        flush_line()
      i += 1
      continue
    if ch == "/" and nxt == "/":
      while i < n and text[i] != "\n":
        i += 1
      continue
    if ch == "/" and nxt == "*":
      in_block = True
      i += 2
      continue
    if ch in ('"', "'"):
      in_str = ch
      buf.append(ch)
      i += 1
      continue
    if ch == "\n":
      flush_line()
      i += 1
      continue
    buf.append(ch)
    i += 1
  flush_line()
  return out


def strip_c_comments_preserve_lines(text: str) -> list[str]:
  """Strip comments while keeping original 1-to-1 line count."""
  out: list[str] = []
  i = 0
  n = len(text)
  buf: list[str] = []
  in_block = False
  in_str: str | None = None

  while i < n:
    ch = text[i]
    nxt = text[i + 1] if i + 1 < n else ""
    if in_block:
      if ch == "*" and nxt == "/":
        in_block = False
        i += 2
        continue
      if ch == "\n":
        out.append("".join(buf))
        buf.clear()
      i += 1
      continue
    if in_str is not None:
      buf.append(ch)
      if ch == "\\" and i + 1 < n:
        buf.append(nxt)
        i += 2
        continue
      if ch == in_str:
        in_str = None
      if ch == "\n":
        out.append("".join(buf))
        buf.clear()
      i += 1
      continue
    if ch == "/" and nxt == "/":
      while i < n and text[i] != "\n":
        i += 1
      continue
    if ch == "/" and nxt == "*":
      in_block = True
      i += 2
      continue
    if ch in ('"', "'"):
      in_str = ch
      buf.append(ch)
      i += 1
      continue
    if ch == "\n":
      out.append("".join(buf))
      buf.clear()
      i += 1
      continue
    buf.append(ch)
    i += 1
  out.append("".join(buf))
  return out


def iter_source_files(root: pathlib.Path, subdirs: tuple[str, ...]) -> list[pathlib.Path]:
  files: list[pathlib.Path] = []
  for sub in subdirs:
    base = root / sub
    if not base.exists():
      continue
    for path in sorted(base.rglob("*")):
      if not path.is_file() or path.suffix not in SOURCE_EXTS:
        continue
      rel_parts = path.relative_to(root).parts
      if any(part in SKIP_DIR_NAMES or part.startswith("build-") for part in rel_parts):
        continue
      files.append(path)
  return files


_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")


def mask_c_literals_lines(lines: list[str]) -> list[str]:
  """Blank string, char, and C++ raw-string literal bodies across lines."""
  out: list[str] = []
  in_str: str | None = None
  raw_delim: str | None = None
  for line in lines:
    buf: list[str] = []
    i = 0
    n = len(line)
    while i < n:
      ch = line[i]
      if raw_delim is not None:
        end_tok = ")" + raw_delim + '"'
        if line.startswith(end_tok, i):
          buf.append(" " * len(end_tok))
          i += len(end_tok)
          raw_delim = None
          continue
        buf.append(" ")
        i += 1
        continue
      if in_str is not None:
        if ch == "\\" and i + 1 < n:
          buf.append("  ")
          i += 2
          continue
        if ch == in_str:
          in_str = None
        buf.append(" ")
        i += 1
        continue
      # Detect C++ raw string literal: R"delim( ... )delim"
      if ch == "R" and i + 1 < n and line[i + 1] == '"':
        prev = line[i - 1] if i > 0 else " "
        if not (prev.isalnum() or prev == "_"):
          paren = line.find("(", i + 2)
          if paren != -1 and paren - (i + 2) <= 16:
            cand_delim = line[i + 2 : paren]
            if not any(c in cand_delim for c in (" ", "\t", "\\", ")")):
              raw_delim = cand_delim
              buf.append(" " * (paren + 1 - i))
              i = paren + 1
              continue
      if ch == "'" and i > 0 and i + 1 < n:
        if line[i - 1] in _HEX_DIGITS and line[i + 1] in _HEX_DIGITS:
          # C++14 digit separator (e.g. 500'000.0 or 0xFF'00), not a char literal.
          buf.append(ch)
          i += 1
          continue
      if ch in ('"', "'"):
        in_str = ch
        buf.append(" ")
        i += 1
        continue
      buf.append(ch)
      i += 1
    out.append("".join(buf))
  return out


def scan_max_function_in_file(path: pathlib.Path, rel: str, text: str) -> dict[str, Any]:
  """Estimate the longest function body (non-blank, non-comment lines)."""
  lines = strip_c_comments_preserve_lines(text)
  masked_lines = mask_c_literals_lines(lines)
  best = {"loc": 0, "file": rel, "name": ""}
  i = 0
  total = len(lines)
  while i < total:
    line = lines[i]
    masked = masked_lines[i]
    m = RE_FUNC_SIG.match(masked)
    if m and not RE_CONTROL_KW.search(masked.split("(")[0]):
      name = m.group(1)
      depth = masked.count("{") - masked.count("}")
      j = i + 1
      code_lines = 1 if line.strip() else 0
      while j < total and depth > 0:
        cur = lines[j]
        cur_m = masked_lines[j]
        depth += cur_m.count("{") - cur_m.count("}")
        if cur.strip():
          code_lines += 1
        j += 1
      if code_lines > best["loc"]:
        best = {"loc": code_lines, "file": rel, "name": name}
      i = max(i + 1, j)
      continue
    i += 1
  return best


def measure_loc(
    repo: pathlib.Path,
    subdirs: tuple[str, ...] = ("runtime", "libs/veclift"),
) -> dict[str, Any]:
  """Measure non-comment, non-blank C/C++ LOC and max function length."""
  by_dir: dict[str, int] = {}
  per_file: list[tuple[int, str]] = []
  max_fn: dict[str, Any] = {"loc": 0, "file": "", "name": ""}
  total = 0
  for path in iter_source_files(repo, subdirs):
    rel = path.relative_to(repo).as_posix()
    text = path.read_text(encoding="utf-8", errors="replace")
    loc = len(strip_c_comments(text))
    total += loc
    parts = pathlib.PurePosixPath(rel).parts
    bucket = "/".join(parts[:2]) if len(parts) >= 2 else parts[0]
    by_dir[bucket] = by_dir.get(bucket, 0) + loc
    per_file.append((loc, rel))
    fn = scan_max_function_in_file(path, rel, text)
    if fn["loc"] > max_fn["loc"]:
      max_fn = fn
  per_file.sort(reverse=True)
  return {
      "total": total,
      "runtime": sum(v for k, v in by_dir.items() if k.startswith("runtime/")),
      "veclift": sum(v for k, v in by_dir.items() if k.startswith("libs/veclift")),
      "kernels": by_dir.get("runtime/kernels", 0),
      "by_dir": dict(sorted(by_dir.items())),
      "max_function_loc": max_fn,
      "top_files": [{"file": rel, "loc": loc} for loc, rel in per_file[:10]],
  }


def count_headers(repo: pathlib.Path) -> dict[str, int]:
  """Count local project headers under runtime/include and libs/veclift/include."""
  counts: dict[str, int] = {}
  for label, sub in (
      ("runtime_headers", "runtime/include"),
      ("veclift_headers", "libs/veclift/include"),
  ):
    base = repo / sub
    if base.is_dir():
      counts[label] = sum(
          1 for p in base.rglob("*") if p.is_file() and p.suffix in {".h", ".hpp", ".hxx"}
      )
    else:
      counts[label] = 0
  return counts


def measure_unity(repo: pathlib.Path) -> dict[str, Any]:
  """Count architectural surface area: opcodes, IR ops, passes, mirrors, tiers."""
  optable = repo / "runtime/include/stanli/optable.hpp"
  op_opcodes: set[str] = set()
  if optable.is_file():
    for line in optable.read_text(encoding="utf-8", errors="replace").splitlines():
      m = RE_OPTABLE_ENTRY.match(line)
      if m:
        op_opcodes.add(m.group(1))

  ir_ops_hdr = repo / "runtime/include/stanli/stanlir_ops.hpp"
  op_kinds: set[str] = set()
  if ir_ops_hdr.is_file():
    text = ir_ops_hdr.read_text(encoding="utf-8", errors="replace")
    # Collect every X(...) inside the STANLI_IR_OPS(...) definition block.
    m = RE_IR_OPS_MACRO.search(text)
    if m:
      for entry in RE_IR_OP_ENTRY.finditer(m.group(1)):
        op_kinds.add(entry.group(1))
    else:
      in_macro = False
      for line in text.splitlines():
        if line.startswith("#define STANLI_IR_OPS("):
          in_macro = True
          continue
        if in_macro:
          for entry in RE_IR_OP_ENTRY.finditer(line):
            op_kinds.add(entry.group(1))
          if not line.rstrip().endswith("\\"):
            break

  passes_hdr = repo / "runtime/include/stanli/stanlir_passes.hpp"
  pass_names: set[str] = set()
  if passes_hdr.is_file():
    text = passes_hdr.read_text(encoding="utf-8", errors="replace")
    for m in RE_PASS_DECL.finditer(text):
      pass_names.add(m.group(1))

  mirror_hits = 0
  mirror_files: list[str] = []
  tier_symbols: set[str] = set()
  for path in iter_source_files(repo, ("runtime", "libs/veclift")):
    text = path.read_text(encoding="utf-8", errors="replace")
    code = "\n".join(strip_c_comments(text))
    hits = RE_MIRROR_GUARD.findall(code)
    if hits:
      mirror_hits += len(hits)
      mirror_files.append(path.relative_to(repo).as_posix())
    tier_symbols.update(RE_DISPATCH_TIER.findall(code))

  # Count explicit AOT-vs-JIT mirror pairs (e.g. *_block / *_fused_kernels).
  aot_jit_pairs = 0
  kernels_dir = repo / "runtime/kernels"
  src_dir = repo / "runtime/src"
  if (kernels_dir / "fused_glm_gather.cpp").is_file() and (
      src_dir / "jit_fused_kernels.cpp"
  ).is_file():
    aot_jit_pairs += 1
  if (kernels_dir / "block_math.cpp").is_file() and (
      repo / "libs/veclift/include/veclift/math_formulas.hpp"
  ).is_file():
    aot_jit_pairs += 1

  return {
      "op_opcodes": len(op_opcodes),
      "stanlir_op_kinds": len(op_kinds),
      "stanlir_passes": len(pass_names),
      "aot_jit_mirrors": aot_jit_pairs,
      "mirror_guard_sites": mirror_hits,
      "mirror_guard_files": sorted(mirror_files),
      "dispatch_tiers": len(tier_symbols),
  }


def measure_text_bytes(lib: pathlib.Path) -> int | None:
  """Return __TEXT,__text (Mach-O) or .text (ELF) size in bytes."""
  if not lib.is_file():
    return None
  # Try ELF objdump first (exact .text section bytes).
  for cmd in (["objdump", "-h", str(lib)], ["size", "-A", str(lib)]):
    try:
      proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError:
      continue
    if proc.returncode != 0:
      continue
    for line in proc.stdout.splitlines():
      parts = line.split()
      if len(parts) >= 3 and parts[1] == ".text":
        try:
          return int(parts[2], 16)
        except ValueError:
          continue
      if len(parts) >= 2 and parts[0] == ".text":
        try:
          return int(parts[1])
        except ValueError:
          continue
  # Try Mach-O otool -l.
  try:
    proc = subprocess.run(["otool", "-l", str(lib)], capture_output=True, text=True, check=False)
    if proc.returncode == 0:
      in_text = False
      for line in proc.stdout.splitlines():
        s = line.strip()
        if s == "sectname __text":
          in_text = True
        elif in_text and s.startswith("size "):
          return int(s.split()[1], 16)
        elif in_text and s.startswith("sectname "):
          in_text = False
  except OSError:
    pass
  # Fallback to BSD `size` text column.
  try:
    proc = subprocess.run(["size", str(lib)], capture_output=True, text=True, check=False)
    if proc.returncode == 0:
      lines = proc.stdout.splitlines()
      if len(lines) >= 2:
        parts = lines[1].split()
        if parts:
          return int(parts[0])
  except (OSError, ValueError):
    pass
  return None


def measure_library(lib: pathlib.Path | None) -> dict[str, Any]:
  if lib is None or not lib.is_file():
    return {
        "path": None,
        "on_disk_bytes": None,
        "text_bytes": None,
        "symbol_buckets": None,
    }
  rows = binary_size.symbol_sizes(lib)
  buckets = dict(binary_size.attribute(rows)) if rows else None
  return {
      "path": str(lib),
      "on_disk_bytes": lib.stat().st_size,
      "text_bytes": measure_text_bytes(lib),
      "symbol_buckets": buckets,
  }


def model_family(name: str) -> str:
  """Map a corpus model name to its deterministic family identifier.

  Collapses multi-variant corpus families (``ctsem_ctsm*``,
  ``covid19imperial_*``, ``radon_*``, ``mcycle_gp*``, ``eight_schools_*``),
  groups ``brms_<subfamily>_*`` to ``brms_<subfamily>``, and strips common
  variant suffixes (``_100``, ``_400``, ``_v2``, ``_v3``, ``_post4_100``,
  ``_centered``, ``_noncentered``, ``_full``, ``_small``).
  """
  raw = str(name).strip()
  if raw.endswith(".stan"):
    raw = raw[:-5]
  if not raw:
    return raw
  for prefix, family, require_sep in MODEL_FAMILY_PREFIXES:
    if raw == prefix:
      return family
    if require_sep:
      if raw.startswith(prefix + "_"):
        return family
    elif raw.startswith(prefix):
      return family
  if raw.startswith("brms_"):
    parts = raw.split("_")
    if len(parts) >= 2 and parts[1]:
      return f"brms_{parts[1]}"
  cur = raw
  while True:
    nxt = RE_VARIANT_SUFFIX.sub("", cur)
    if not nxt or nxt == cur:
      break
    cur = nxt
  return cur


def cap_family_weights(
    family_base: dict[str, float],
    *,
    max_family_share: float = MAX_FAMILY_SHARE,
) -> dict[str, float]:
  """Compute baseline family weights capped at max_family_share, summing to 1.0.

  Uncapped weights are ``w_f = base_f / sum(base_all)``. Any family exceeding
  ``max_family_share`` is pinned to the cap and its excess weight is
  iteratively redistributed proportionally across remaining uncapped families
  until convergence. If ``len(family_base) * max_family_share <= 1.0``, returns
  uniform ``1 / len(family_base)`` weights so total weight remains 1.0.
  """
  if not family_base:
    return {}
  if not (math.isfinite(max_family_share) and max_family_share > 0.0):
    raise ValueError(
        f"max_family_share must be positive and finite (got {max_family_share!r})"
    )
  for fam, val in family_base.items():
    if not (math.isfinite(val) and val > 0.0):
      raise ValueError(f"family {fam!r} must have positive finite baseline (got {val!r})")

  n = len(family_base)
  cap = float(max_family_share)
  if n * cap <= 1.0 + 1e-12:
    return {fam: 1.0 / n for fam in family_base}
  if cap >= 1.0:
    total = sum(family_base.values())
    return {fam: val / total for fam, val in family_base.items()}

  capped: set[str] = set()
  weights: dict[str, float] = {}
  while True:
    remaining_budget = 1.0 - cap * len(capped)
    uncapped = [fam for fam in family_base if fam not in capped]
    if not uncapped:
      break
    uncapped_sum = sum(family_base[fam] for fam in uncapped)
    newly_capped: list[str] = []
    for fam in uncapped:
      w = remaining_budget * (family_base[fam] / uncapped_sum)
      if w > cap + 1e-15:
        newly_capped.append(fam)
      else:
        weights[fam] = w
    if not newly_capped:
      break
    for fam in newly_capped:
      capped.add(fam)
      weights[fam] = cap

  for fam in capped:
    weights[fam] = cap
  return weights


def compute_family_metrics(
    rows: list[dict[str, Any]],
    *,
    max_family_share: float = MAX_FAMILY_SHARE,
    recheck_pct: float = RECHECK_REGRESSION_PCT,
    hard_fail_pct: float = HARD_FAIL_REGRESSION_PCT,
) -> dict[str, Any]:
  """Compute family-deduplicated capped effective total, family geomean, and caps."""
  if not rows:
    raise ValueError("cannot compute family metrics on empty row list")

  by_family: dict[str, list[dict[str, Any]]] = {}
  for row in rows:
    fam = model_family(row["model"])
    by_family.setdefault(fam, []).append(row)

  has_timings = all(
      row.get("base_ms") is not None
      and row.get("cand_ms") is not None
      and math.isfinite(float(row["base_ms"]))
      and math.isfinite(float(row["cand_ms"]))
      and float(row["base_ms"]) > 0.0
      and float(row["cand_ms"]) > 0.0
      for row in rows
  )

  family_ratios: dict[str, float] = {}
  effective_total_delta_pct: float | None = None
  raw_total_ms: float | None = None
  raw_total_pct: float | None = None
  capped_families: list[str] = []
  weights: dict[str, float] | None = None

  if has_timings:
    family_base: dict[str, float] = {}
    family_cand: dict[str, float] = {}
    for fam, f_rows in by_family.items():
      base_f = sum(float(r["base_ms"]) for r in f_rows) / len(f_rows)
      cand_f = sum(float(r["cand_ms"]) for r in f_rows) / len(f_rows)
      family_base[fam] = base_f
      family_cand[fam] = cand_f
      family_ratios[fam] = cand_f / base_f

    weights = cap_family_weights(family_base, max_family_share=max_family_share)
    eff_ratio = sum(weights[fam] * family_ratios[fam] for fam in family_base)
    effective_total_delta_pct = round((eff_ratio - 1.0) * 100.0, 4) + 0.0

    raw_base_ms = sum(float(r["base_ms"]) for r in rows)
    raw_cand_ms = sum(float(r["cand_ms"]) for r in rows)
    raw_total_ms = round(raw_cand_ms - raw_base_ms, 4) + 0.0
    raw_total_pct = round((raw_cand_ms / raw_base_ms - 1.0) * 100.0, 4) + 0.0

    base_sum = sum(family_base.values())
    eff_cap = max(float(max_family_share), 1.0 / len(family_base))
    capped_families = sorted(
        fam
        for fam, b_val in family_base.items()
        if (b_val / base_sum) > eff_cap + 1e-12
    )
  else:
    for fam, f_rows in by_family.items():
      ratios_m = [max(1e-9, 1.0 + float(r["delta_pct"]) / 100.0) for r in f_rows]
      family_ratios[fam] = math.exp(sum(math.log(x) for x in ratios_m) / len(ratios_m))

  family_geomean_pct = (
      round(
          (
              math.exp(
                  sum(math.log(max(1e-9, r)) for r in family_ratios.values())
                  / len(family_ratios)
              )
              - 1.0
          )
          * 100.0,
          4,
      )
      + 0.0
  )

  models_gt_3pct = sorted(
      [
          {
              "model": str(r["model"]),
              "family": model_family(r["model"]),
              "delta_pct": round(float(r["delta_pct"]), 4),
              "verified": bool(r.get("verified", False)),
          }
          for r in rows
          if float(r["delta_pct"]) > recheck_pct
      ],
      key=lambda x: (-x["delta_pct"], x["model"]),
  )
  verified_deltas = [float(r["delta_pct"]) for r in rows if r.get("verified")]
  n_verified_gt_3pct = sum(1 for d in verified_deltas if d > recheck_pct)
  max_verified = round(max(verified_deltas), 4) if verified_deltas else None

  return {
      "n_families": len(by_family),
      "family_geomean_pct": family_geomean_pct,
      "effective_total_delta_pct": effective_total_delta_pct,
      "max_family_share": max_family_share if has_timings else None,
      "capped_families": capped_families,
      "raw_total_ms": raw_total_ms,
      "raw_total_pct": raw_total_pct,
      "n_gt_3pct": len(models_gt_3pct),
      "n_gt_5pct": sum(1 for r in rows if float(r["delta_pct"]) > hard_fail_pct),
      "models_gt_3pct": models_gt_3pct,
      "n_verified_gt_3pct": n_verified_gt_3pct,
      "max_verified_model_delta_pct": max_verified,
      "family_weights": weights,
  }


def _median(vals: list[float]) -> float:
  s = sorted(vals)
  mid = len(s) // 2
  return s[mid] if len(s) % 2 else 0.5 * (s[mid - 1] + s[mid])


def _summarize_rows(
    rows: list[dict[str, Any]],
    n_fail: int,
    path: pathlib.Path,
    *,
    max_family_share: float = MAX_FAMILY_SHARE,
) -> dict[str, Any]:
  if not rows:
    raise ValueError(f"no valid numeric delta rows found in {path} (n_fail={n_fail})")
  deltas = [float(r["delta_pct"]) for r in rows]
  median = _median(deltas)
  ratios = [max(1e-9, 1.0 + d / 100.0) for d in deltas]
  geomean = (math.exp(sum(math.log(r) for r in ratios) / len(ratios)) - 1.0) * 100.0
  fam = compute_family_metrics(rows, max_family_share=max_family_share)
  return {
      "median_pct": round(median, 4),
      "geomean_pct": round(geomean, 4),
      "family_geomean_pct": fam["family_geomean_pct"],
      "effective_total_delta_pct": fam["effective_total_delta_pct"],
      "max_family_share": fam["max_family_share"],
      "n_families": fam["n_families"],
      "capped_families": fam["capped_families"],
      "raw_total_ms": fam["raw_total_ms"],
      "raw_total_pct": fam["raw_total_pct"],
      "worst10_vs_cmdstan": None,
      "n_ok": len(deltas),
      "n_fail": n_fail,
      "n_gt_3pct": fam["n_gt_3pct"],
      "n_gt_5pct": fam["n_gt_5pct"],
      "models_gt_3pct": fam["models_gt_3pct"],
      "n_verified_gt_3pct": fam["n_verified_gt_3pct"],
      "max_verified_model_delta_pct": fam["max_verified_model_delta_pct"],
      "worst_delta_pct": round(max(deltas), 4),
      "source": str(path),
  }


def _summarize_deltas(deltas: list[float], n_fail: int, path: pathlib.Path) -> dict[str, Any]:
  rows = [
      {"model": f"model_{i}", "delta_pct": d, "base_ms": None, "cand_ms": None, "verified": False}
      for i, d in enumerate(deltas)
  ]
  return _summarize_rows(rows, n_fail, path)


def _resolve_arms(
    samples: dict[str, Any],
    base_arm: str | None,
    cand_arm: str | None,
) -> tuple[str, str]:
  arms = list(samples.keys())
  if base_arm is not None and cand_arm is not None:
    if base_arm == cand_arm:
      raise ValueError(f"base_arm and cand_arm must be distinct (got {base_arm!r})")
    return base_arm, cand_arm
  if len(arms) < 2:
    raise ValueError("need at least two distinct arms")
  if base_arm is not None:
    a_key = base_arm
    b_key = next((k for k in arms if k != a_key), "")
  elif cand_arm is not None:
    b_key = cand_arm
    a_key = next((k for k in arms if k != b_key), "")
  elif "base" in samples:
    a_key = "base"
    b_key = (
        "cand"
        if "cand" in samples
        else ("new" if "new" in samples else next((k for k in arms if k != a_key), ""))
    )
  else:
    a_key, b_key = arms[0], arms[1]
  if not a_key or not b_key or a_key == b_key:
    raise ValueError(f"cannot pick distinct arms from {arms}")
  return a_key, b_key


def _is_jsonl_input(path: pathlib.Path, raw: str, non_empty: list[str]) -> bool:
  if path.suffix.lower() == ".jsonl":
    return True
  # Try parsing the whole document as a single JSON object first so
  # pretty-printed summaries are never misclassified as JSONL.
  if raw.startswith("{"):
    try:
      obj = json.loads(raw)
      if isinstance(obj, dict):
        return "samples" in obj or "model" in obj
    except json.JSONDecodeError:
      pass
  return len(non_empty) >= 2 and non_empty[0].lstrip().startswith("{")


def _parse_abba_rows(
    path: pathlib.Path,
    *,
    base_arm: str | None = None,
    cand_arm: str | None = None,
    force_verified: bool = False,
) -> tuple[list[dict[str, Any]] | None, int, dict[str, Any] | None]:
  """Parse per-model ABBA rows from JSONL/TSV, or return a pre-summarized JSON dict."""
  raw = path.read_text(encoding="utf-8", errors="replace").strip()
  if not raw:
    raise ValueError(f"empty ABBA input: {path}")
  non_empty = [ln for ln in raw.splitlines() if ln.strip() and not ln.startswith("#")]
  if base_arm is not None and cand_arm is not None and base_arm == cand_arm:
    raise ValueError(f"base_arm and cand_arm must be distinct (got {base_arm!r})")

  # Per-model JSONL emitted by harnesses/ab_bench_corpus.py (results.jsonl).
  if _is_jsonl_input(path, raw, non_empty):
    rows: list[dict[str, Any]] = []
    n_fail = 0
    for idx, ln in enumerate(non_empty):
      try:
        rec = json.loads(ln)
      except json.JSONDecodeError:
        n_fail += 1
        continue
      if not isinstance(rec, dict):
        n_fail += 1
        continue
      status = str(rec.get("status", "")).lower()
      if status not in ("ok", "pass"):
        n_fail += 1
        continue
      samples = rec.get("samples")
      if not isinstance(samples, dict) or len(samples) < 2:
        n_fail += 1
        continue
      try:
        a_key, b_key = _resolve_arms(samples, base_arm, cand_arm)
      except ValueError:
        n_fail += 1
        continue
      sa = samples.get(a_key)
      sb = samples.get(b_key)
      if not isinstance(sa, list) or not isinstance(sb, list) or not sa or not sb:
        n_fail += 1
        continue
      try:
        fa = [float(x) for x in sa]
        fb = [float(x) for x in sb]
      except (TypeError, ValueError):
        n_fail += 1
        continue
      if not all(math.isfinite(x) and x > 0 for x in fa) or not all(
          math.isfinite(x) and x > 0 for x in fb
      ):
        n_fail += 1
        continue
      ma, mb = _median(fa), _median(fb)
      model_name = str(rec.get("model") or f"model_{idx}")
      # ab_bench_corpus.py records ns/grad in samples; convert to ms for raw_total_ms.
      unit_scale = 1.0 if rec.get("unit") == "ms" else 1e-6
      is_pinned_recheck = (
          rec.get("core") is not None
          and min(len(fa), len(fb)) >= MIN_PINNED_RECHECK_ROUNDS
      )
      is_verified = bool(force_verified or rec.get("verified") is True or is_pinned_recheck)
      rows.append({
          "model": model_name,
          "delta_pct": (mb / ma - 1.0) * 100.0,
          "base_ms": ma * unit_scale,
          "cand_ms": mb * unit_scale,
          "verified": is_verified,
      })
    return rows, n_fail, None

  # Single JSON summary object (compact or pretty-printed).
  if raw.startswith("{"):
    data = json.loads(raw)
    summary = {
        "median_pct": data.get("median_pct"),
        "geomean_pct": data.get("geomean_pct"),
        "family_geomean_pct": data.get("family_geomean_pct"),
        "effective_total_delta_pct": data.get("effective_total_delta_pct"),
        "max_family_share": data.get("max_family_share"),
        "n_families": data.get("n_families"),
        "capped_families": data.get("capped_families"),
        "raw_total_ms": data.get("raw_total_ms"),
        "raw_total_pct": data.get("raw_total_pct"),
        "worst10_vs_cmdstan": data.get("worst10_vs_cmdstan"),
        "n_ok": data.get("n_ok"),
        "n_fail": data.get("n_fail", 0),
        "n_gt_3pct": data.get("n_gt_3pct"),
        "n_gt_5pct": data.get("n_gt_5pct", 0),
        "models_gt_3pct": data.get("models_gt_3pct"),
        "n_verified_gt_3pct": data.get("n_verified_gt_3pct"),
        "max_verified_model_delta_pct": data.get("max_verified_model_delta_pct"),
        "worst_delta_pct": data.get("worst_delta_pct"),
        "source": str(path),
    }
    return None, 0, summary

  # Parse TSV rows: expect delta percentage column and/or base/cand timing columns.
  header = non_empty[0].split("\t")
  col = {name.strip().lower(): i for i, name in enumerate(header)}
  pct_col = None
  for candidate in ("delta_pct", "pct", "change_pct", "ratio_pct"):
    if candidate in col:
      pct_col = col[candidate]
      break
  base_ms_col = col.get("base_ms")
  cand_ms_col = col.get("cand_ms")
  time_scale = 1.0
  if base_ms_col is None or cand_ms_col is None:
    if "base_ns" in col and "cand_ns" in col:
      base_ms_col = col["base_ns"]
      cand_ms_col = col["cand_ns"]
      time_scale = 1e-6
    else:
      base_ms_col = None
      cand_ms_col = None
  if pct_col is None and (base_ms_col is None or cand_ms_col is None):
    raise ValueError(f"cannot find delta percentage column in {path}: {header}")
  model_col = col.get("model") if "model" in col else col.get("name")
  status_col = col.get("status")
  verified_col = col.get("verified")
  rows = []
  n_fail = 0
  for idx, ln in enumerate(non_empty[1:]):
    parts = ln.split("\t")
    if status_col is not None:
      if status_col >= len(parts) or parts[status_col].strip().upper() not in ("OK", "PASS"):
        n_fail += 1
        continue
    base_ms: float | None = None
    cand_ms: float | None = None
    if base_ms_col is not None and cand_ms_col is not None:
      if base_ms_col >= len(parts) or cand_ms_col >= len(parts):
        n_fail += 1
        continue
      try:
        b_val = float(parts[base_ms_col].strip()) * time_scale
        c_val = float(parts[cand_ms_col].strip()) * time_scale
      except ValueError:
        n_fail += 1
        continue
      if not (math.isfinite(b_val) and b_val > 0 and math.isfinite(c_val) and c_val > 0):
        n_fail += 1
        continue
      base_ms, cand_ms = b_val, c_val
    if pct_col is not None:
      if pct_col >= len(parts):
        n_fail += 1
        continue
      try:
        val = float(parts[pct_col].strip().rstrip("%"))
      except ValueError:
        n_fail += 1
        continue
      if not math.isfinite(val):
        n_fail += 1
        continue
    else:
      assert base_ms is not None and cand_ms is not None
      val = (cand_ms / base_ms - 1.0) * 100.0
    model_name = (
        parts[model_col].strip()
        if model_col is not None and model_col < len(parts) and parts[model_col].strip()
        else f"model_{idx}"
    )
    row_verified = force_verified
    if not row_verified and verified_col is not None and verified_col < len(parts):
      row_verified = parts[verified_col].strip().lower() in ("true", "1", "yes")
    rows.append({
        "model": model_name,
        "delta_pct": val,
        "base_ms": base_ms,
        "cand_ms": cand_ms,
        "verified": row_verified,
    })
  return rows, n_fail, None


def parse_abba_summary(
    path: pathlib.Path,
    *,
    base_arm: str | None = None,
    cand_arm: str | None = None,
    recheck_path: pathlib.Path | None = None,
    max_family_share: float = MAX_FAMILY_SHARE,
) -> dict[str, Any]:
  """Parse JSON summary, ab_bench_corpus.py JSONL records, or TSV deltas.

  When ``recheck_path`` is supplied (e.g. a pinned 7-round or 15-round recheck
  on flagged ``>+3%`` models), matching models are updated with the verified
  recheck timings before computing summary metrics.
  """
  rows, n_fail, summary = _parse_abba_rows(path, base_arm=base_arm, cand_arm=cand_arm)
  if summary is not None:
    return summary
  assert rows is not None
  if recheck_path is not None:
    recheck_rows, recheck_fail, recheck_summary = _parse_abba_rows(
        recheck_path, base_arm=base_arm, cand_arm=cand_arm, force_verified=True
    )
    n_fail += recheck_fail
    if recheck_rows:
      by_model = {r["model"]: r for r in recheck_rows}
      merged: list[dict[str, Any]] = []
      seen: set[str] = set()
      for r in rows:
        m = r["model"]
        seen.add(m)
        merged.append(by_model[m] if m in by_model else r)
      for r in recheck_rows:
        if r["model"] not in seen:
          merged.append(r)
      rows = merged
    elif recheck_summary is not None:
      res = _summarize_rows(rows, n_fail, path, max_family_share=max_family_share)
      if recheck_summary.get("max_verified_model_delta_pct") is not None:
        res["max_verified_model_delta_pct"] = recheck_summary["max_verified_model_delta_pct"]
      if recheck_summary.get("n_verified_gt_3pct") is not None:
        res["n_verified_gt_3pct"] = recheck_summary["n_verified_gt_3pct"]
      return res
  return _summarize_rows(rows, n_fail, path, max_family_share=max_family_share)


def load_json_optional(path: pathlib.Path | None) -> dict[str, Any] | None:
  if path is None:
    return None
  return json.loads(path.read_text(encoding="utf-8"))


def git_head_sha(repo: pathlib.Path) -> str | None:
  try:
    proc = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0:
      return proc.stdout.strip()
  except OSError:
    pass
  return None


def build_scorecard(
    repo: pathlib.Path,
    *,
    lib: pathlib.Path | None = None,
    abba_arm64: pathlib.Path | None = None,
    abba_x64: pathlib.Path | None = None,
    recheck_arm64: pathlib.Path | None = None,
    recheck_x64: pathlib.Path | None = None,
    base_arm: str | None = None,
    cand_arm: str | None = None,
    idioms_json: pathlib.Path | None = None,
    peak_tu_rss_mib: float | None = None,
    serial_build_sec: float | None = None,
    tarball_bytes: int | None = None,
    vendored_headers: int | None = None,
    idioms_improved: int | None = None,
    models_improved: int | None = None,
    net_concepts_delta: int | None = None,
    unlocked_deletions_loc: int | None = None,
    correctness_ok: bool | None = None,
) -> dict[str, Any]:
  loc = measure_loc(repo)
  unity = measure_unity(repo)
  lib_info = measure_library(lib)
  hdrs = count_headers(repo)

  arm64 = (
      parse_abba_summary(
          abba_arm64, base_arm=base_arm, cand_arm=cand_arm, recheck_path=recheck_arm64
      )
      if abba_arm64
      else None
  )
  x64 = (
      parse_abba_summary(
          abba_x64, base_arm=base_arm, cand_arm=cand_arm, recheck_path=recheck_x64
      )
      if abba_x64
      else None
  )
  idioms = load_json_optional(idioms_json)

  return {
      "schema_version": SCHEMA_VERSION,
      "meta": {
          "git_sha": git_head_sha(repo),
          "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
          "platform": platform.platform(),
      },
      "correctness": {
          "ok": correctness_ok,
      },
      "performance": {
          "arm64": arm64,
          "x86_64": x64,
          "idioms": idioms,
      },
      "simplicity": {
          "library": lib_info,
          "loc": loc,
      },
      "build_cost": {
          "peak_tu_rss_mib": peak_tu_rss_mib,
          "serial_build_sec": serial_build_sec,
          "tarball_bytes": tarball_bytes,
          "vendored_headers": vendored_headers,
          **hdrs,
      },
      "unity": unity,
      "generalization": {
          "idioms_improved": idioms_improved,
          "models_improved": models_improved,
          "net_concepts_delta": net_concepts_delta,
          "unlocked_deletions_loc": unlocked_deletions_loc,
      },
  }


def main(argv: list[str] | None = None) -> int:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--repo", type=pathlib.Path, default=pathlib.Path("."))
  ap.add_argument("--lib", type=pathlib.Path, default=None)
  ap.add_argument("--abba-arm64", type=pathlib.Path, default=None)
  ap.add_argument("--abba-x64", type=pathlib.Path, default=None)
  ap.add_argument("--recheck-arm64", type=pathlib.Path, default=None)
  ap.add_argument("--recheck-x64", type=pathlib.Path, default=None)
  ap.add_argument("--base-arm", default=None)
  ap.add_argument("--cand-arm", default=None)
  ap.add_argument("--idioms", type=pathlib.Path, default=None)
  ap.add_argument("--peak-tu-rss-mib", type=float, default=None)
  ap.add_argument("--serial-build-sec", type=float, default=None)
  ap.add_argument("--tarball-bytes", type=int, default=None)
  ap.add_argument("--vendored-headers", type=int, default=None)
  ap.add_argument("--idioms-improved", type=int, default=None)
  ap.add_argument("--models-improved", type=int, default=None)
  ap.add_argument("--net-concepts-delta", type=int, default=None)
  ap.add_argument("--unlocked-deletions-loc", type=int, default=None)
  ap.add_argument(
      "--correctness-ok",
      choices=("true", "false"),
      default=None,
      help="Explicit correctness gate result from verification suites.",
  )
  ap.add_argument("-o", "--output", type=pathlib.Path, default=None)
  args = ap.parse_args(argv)

  corr = None if args.correctness_ok is None else args.correctness_ok == "true"
  card = build_scorecard(
      args.repo.resolve(),
      lib=args.lib.resolve() if args.lib else None,
      abba_arm64=args.abba_arm64,
      abba_x64=args.abba_x64,
      recheck_arm64=args.recheck_arm64,
      recheck_x64=args.recheck_x64,
      base_arm=args.base_arm,
      cand_arm=args.cand_arm,
      idioms_json=args.idioms,
      peak_tu_rss_mib=args.peak_tu_rss_mib,
      serial_build_sec=args.serial_build_sec,
      tarball_bytes=args.tarball_bytes,
      vendored_headers=args.vendored_headers,
      idioms_improved=args.idioms_improved,
      models_improved=args.models_improved,
      net_concepts_delta=args.net_concepts_delta,
      unlocked_deletions_loc=args.unlocked_deletions_loc,
      correctness_ok=corr,
  )
  payload = json.dumps(card, indent=2, sort_keys=True) + "\n"
  if args.output:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload, encoding="utf-8")
  else:
    sys.stdout.write(payload)
  return 0


if __name__ == "__main__":
  sys.exit(main())
