#!/usr/bin/env python3
"""Emit a structured multi-objective metrics.json scorecard for stanli.

Captures five dimensions without blending them into a weighted scalar:
  - performance: ARM64/x86-64 corpus median, geomean, worst-10 vs CmdStan,
    and basis-idiom geomean (loaded from external timing outputs when given).
  - simplicity: stripped .text/__TEXT bytes, symbol-bucket attribution (reusing
    tools/binary_size.py), formatted non-comment LOC, and max function LOC.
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


def scan_max_function_in_file(path: pathlib.Path, rel: str, text: str) -> dict[str, Any]:
  """Estimate the longest function body (non-blank, non-comment lines)."""
  lines = strip_c_comments_preserve_lines(text)
  best = {"loc": 0, "file": rel, "name": ""}
  i = 0
  total = len(lines)
  while i < total:
    line = lines[i]
    m = RE_FUNC_SIG.match(line)
    if m and not RE_CONTROL_KW.search(line.split("(")[0]):
      name = m.group(1)
      depth = line.count("{") - line.count("}")
      j = i + 1
      code_lines = 1 if line.strip() else 0
      while j < total and depth > 0:
        cur = lines[j]
        depth += cur.count("{") - cur.count("}")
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


def parse_abba_summary(path: pathlib.Path) -> dict[str, Any]:
  """Parse either JSON or TSV output from harnesses/ab_bench_corpus.py."""
  raw = path.read_text(encoding="utf-8", errors="replace").strip()
  if not raw:
    raise ValueError(f"empty ABBA input: {path}")
  if raw.startswith("{"):
    data = json.loads(raw)
    return {
        "median_pct": data.get("median_pct"),
        "geomean_pct": data.get("geomean_pct"),
        "worst10_vs_cmdstan": data.get("worst10_vs_cmdstan"),
        "n_ok": data.get("n_ok"),
        "n_fail": data.get("n_fail", 0),
        "n_gt_5pct": data.get("n_gt_5pct", 0),
        "worst_delta_pct": data.get("worst_delta_pct"),
        "source": str(path),
    }

  # Parse TSV rows: expect header with model/delta/pct columns.
  lines = [ln for ln in raw.splitlines() if ln.strip() and not ln.startswith("#")]
  header = lines[0].split("\t")
  col = {name.strip().lower(): i for i, name in enumerate(header)}
  pct_col = None
  for candidate in ("delta_pct", "pct", "change_pct", "ratio_pct"):
    if candidate in col:
      pct_col = col[candidate]
      break
  if pct_col is None:
    raise ValueError(f"cannot find delta percentage column in {path}: {header}")
  deltas: list[float] = []
  n_fail = 0
  status_col = col.get("status")
  for ln in lines[1:]:
    parts = ln.split("\t")
    if status_col is not None and status_col < len(parts):
      if parts[status_col].strip().upper() not in ("OK", "PASS", ""):
        n_fail += 1
        continue
    if pct_col >= len(parts):
      continue
    try:
      deltas.append(float(parts[pct_col].strip().rstrip("%")))
    except ValueError:
      continue
  if not deltas:
    raise ValueError(f"no numeric delta rows found in {path}")
  deltas.sort()
  mid = len(deltas) // 2
  median = deltas[mid] if len(deltas) % 2 else 0.5 * (deltas[mid - 1] + deltas[mid])
  ratios = [max(1e-9, 1.0 + d / 100.0) for d in deltas]
  geomean = (math.exp(sum(math.log(r) for r in ratios) / len(ratios)) - 1.0) * 100.0
  return {
      "median_pct": round(median, 4),
      "geomean_pct": round(geomean, 4),
      "worst10_vs_cmdstan": None,
      "n_ok": len(deltas),
      "n_fail": n_fail,
      "n_gt_5pct": sum(1 for d in deltas if d > 5.0),
      "worst_delta_pct": round(max(deltas), 4),
      "source": str(path),
  }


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

  arm64 = parse_abba_summary(abba_arm64) if abba_arm64 else None
  x64 = parse_abba_summary(abba_x64) if abba_x64 else None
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
