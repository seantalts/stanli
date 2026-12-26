#!/usr/bin/env python3
"""Classify a Stroke-2 residual ablation or bail-out gap into a Stroke-1 proposal.

Diffs optional execution_manifest outputs, objdump/otool disassembly, perf stat
counters, and STANLI_CPP_JIT_WHY diagnostics. When delta_pct <= +1.0%, outputs
DELETE_NOW (immediate compression win). Otherwise classifies the regression into
one of the five Stroke-1 buckets documented in docs/hill-climbing.md:
  1. missing_lower_primitive
  2. codegen_or_regalloc
  3. pass_ordering_blind_spot
  4. allocation_or_buffer_overhead
  5. domain_specialization
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from typing import Any

BUCKET_MISSING_PRIMITIVE = "missing_lower_primitive"
BUCKET_CODEGEN_REGALLOC = "codegen_or_regalloc"
BUCKET_PASS_ORDERING = "pass_ordering_blind_spot"
BUCKET_ALLOC_BUFFER = "allocation_or_buffer_overhead"
BUCKET_DOMAIN_SPEC = "domain_specialization"

VERDICT_DELETE_NOW = "DELETE_NOW"
VERDICT_PROPOSAL = "STROKE_1_PROPOSAL"

RE_PERF_TEXT_ROW = re.compile(
    r"^\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s+([A-Za-z_][A-Za-z0-9_:\-/\.]+)"
)
RE_PERF_CSV_NUM = re.compile(r"^[0-9]+(?:\.[0-9]+)?$")
RE_ASM_OP = {
    "mov": re.compile(r"\b(?:v?mov\w*)\b"),
    "stack_spill": re.compile(r"(?:\[sp\b|\(%rsp\)|\(%rbp\)|-?\d+\(%rbp\))"),
    "call": re.compile(r"\b(?:bl|blr|call|callq)\b"),
    "fma": re.compile(r"\b(?:fmla|fmls|fmadd|fmsub|vfmadd\w*|vfmsub\w*)\b"),
    "vec_fp": re.compile(r"\b(?:fadd|fsub|fmul|fmla|vaddpd|vsubpd|vmulpd)\b"),
}


def parse_perf_stat(text: str) -> dict[str, float]:
  """Parse standard `perf stat` human text or `perf stat -x,` CSV output."""
  counters: dict[str, float] = {}
  for line in text.splitlines():
    s = line.strip()
    if not s or s.startswith("#"):
      continue
    # Match human-readable rows first so comma-grouped thousands like
    # `1,234,567 instructions` are never misread as CSV.
    m = RE_PERF_TEXT_ROW.match(s)
    if m:
      num_s = m.group(1).replace(",", "")
      try:
        counters[m.group(2)] = float(num_s)
      except ValueError:
        continue
      continue
    # True `perf stat -x,` CSV: `<plain_number>,<unit>,<event>,...`.
    if "," in s:
      parts = [p.strip() for p in s.split(",")]
      if len(parts) >= 3 and RE_PERF_CSV_NUM.match(parts[0]) and parts[2]:
        try:
          counters[parts[2]] = float(parts[0])
        except ValueError:
          continue
  return counters


def summarize_asm(text: str) -> dict[str, int]:
  counts = {k: 0 for k in RE_ASM_OP}
  counts["total_insns"] = 0
  for line in text.splitlines():
    s = line.strip()
    if not s or s.endswith(":") or s.startswith((".", "/")):
      continue
    counts["total_insns"] += 1
    for k, pat in RE_ASM_OP.items():
      if pat.search(s):
        counts[k] += 1
  return counts


def parse_manifest(text: str) -> dict[str, Any]:
  """Parse JSON execution_manifest output, falling back to plain lines."""
  s = text.strip()
  if not s:
    return {}
  if s.startswith("{"):
    try:
      return json.loads(s)
    except json.JSONDecodeError:
      pass
  return {"raw_lines": [ln.strip() for ln in s.splitlines() if ln.strip()]}


def _flatten_strings(obj: Any) -> str:
  if obj is None:
    return ""
  if isinstance(obj, str):
    return obj.lower()
  if isinstance(obj, dict):
    return " ".join(_flatten_strings(v) for v in obj.values())
  if isinstance(obj, list):
    return " ".join(_flatten_strings(v) for v in obj)
  return str(obj).lower()


def _counter(perf: dict[str, float], *names: str) -> float | None:
  for n in names:
    if n in perf:
      return perf[n]
    for k, v in perf.items():
      if k.endswith(n) or n in k:
        return v
  return None


def diagnose(
    *,
    name: str,
    delta_pct: float,
    base_manifest: dict[str, Any] | None = None,
    cand_manifest: dict[str, Any] | None = None,
    base_perf: dict[str, float] | None = None,
    cand_perf: dict[str, float] | None = None,
    base_asm: dict[str, int] | None = None,
    cand_asm: dict[str, int] | None = None,
    jit_why: str = "",
    unlocked_deletion: str = "",
    delete_threshold_pct: float = 1.0,
) -> dict[str, Any]:
  """Classify the residual gap into DELETE_NOW or a 5-bucket Stroke-1 proposal."""
  diff: dict[str, Any] = {}
  if base_perf is not None and cand_perf is not None:
    diff["perf"] = {
        k: round(cand_perf[k] - base_perf[k], 2)
        for k in sorted(set(base_perf) & set(cand_perf))
    }
  if base_asm is not None and cand_asm is not None:
    diff["asm"] = {
        k: cand_asm[k] - base_asm[k] for k in sorted(set(base_asm) & set(cand_asm))
    }
  if base_manifest is not None and cand_manifest is not None:
    diff["manifest_changed"] = base_manifest != cand_manifest

  if delta_pct <= delete_threshold_pct:
    return {
        "schema_version": 1,
        "name": name,
        "verdict": VERDICT_DELETE_NOW,
        "delta_pct": round(delta_pct, 3),
        "bucket": None,
        "confidence": "high",
        "evidence_summary": (
            f"delta {delta_pct:+.2f}% is within {delete_threshold_pct:.2f}% threshold"
        ),
        "diff": diff,
        "suggested_action": "Delete the specialization/mirror immediately (compression win).",
        "unlocked_deletion": unlocked_deletion,
    }

  why_l = jit_why.lower()
  cand_m_text = _flatten_strings(cand_manifest)
  base_m_text = _flatten_strings(base_manifest)
  signals: dict[str, tuple[int, str]] = {
      BUCKET_MISSING_PRIMITIVE: (0, ""),
      BUCKET_CODEGEN_REGALLOC: (0, ""),
      BUCKET_PASS_ORDERING: (0, ""),
      BUCKET_ALLOC_BUFFER: (0, ""),
      BUCKET_DOMAIN_SPEC: (0, ""),
  }

  def bump(bucket: str, pts: int, note: str) -> None:
    cur_pts, cur_note = signals[bucket]
    sep = "; " if cur_note else ""
    signals[bucket] = (cur_pts + pts, cur_note + sep + note)

  # 1. Allocation / buffer overhead signals.
  if any(
      tok in why_l or tok in cand_m_text
      for tok in ("alloc", "malloc", "heap", "scratch", "buffer", "tile_buf", "copy")
  ):
    bump(BUCKET_ALLOC_BUFFER, 3, "manifest/diagnostic mentions allocation, buffer, or copy")
  if base_perf and cand_perf:
    cm_b = _counter(base_perf, "cache-misses", "LLC-load-misses")
    cm_c = _counter(cand_perf, "cache-misses", "LLC-load-misses")
    if cm_b is not None and cm_c is not None and cm_b > 0 and cm_c > cm_b * 1.15:
      bump(BUCKET_ALLOC_BUFFER, 2, f"cache-misses rose {cm_b:.0f} -> {cm_c:.0f}")

  # 2. Pass-ordering blind spot signals.
  if any(
      tok in why_l
      for tok in (
          "fma",
          "contracted",
          "prior target",
          "existing target",
          "not matched",
          "pass order",
          "unmatched",
          "already holds",
      )
  ):
    bump(BUCKET_PASS_ORDERING, 4, "JIT diagnostic indicates pass-ordering or matcher blind spot")
  if "fused" in base_m_text and "fused" not in cand_m_text:
    bump(BUCKET_PASS_ORDERING, 2, "fusion present in baseline manifest disappeared in candidate")

  # 3. Missing lower-layer primitive signals.
  if any(
      tok in why_l
      for tok in (
          "unsupported",
          "fallback",
          "callout",
          "scalar",
          "no gather",
          "missing",
          "chunk_reduce",
          "contig check",
          "not eligible",
      )
  ):
    bump(BUCKET_MISSING_PRIMITIVE, 4, "JIT bail-out indicates unsupported lower-layer op/pattern")
  if base_asm and cand_asm:
    if cand_asm.get("call", 0) > base_asm.get("call", 0):
      bump(
          BUCKET_MISSING_PRIMITIVE,
          2,
          f"asm calls increased {base_asm['call']} -> {cand_asm['call']}",
      )
    if base_asm.get("vec_fp", 0) > cand_asm.get("vec_fp", 0):
      bump(
          BUCKET_MISSING_PRIMITIVE,
          1,
          f"vector fp ops dropped {base_asm['vec_fp']} -> {cand_asm['vec_fp']}",
      )

  # 4. Codegen / regalloc defect signals.
  if base_asm and cand_asm:
    mov_d = cand_asm.get("mov", 0) - base_asm.get("mov", 0)
    spill_d = cand_asm.get("stack_spill", 0) - base_asm.get("stack_spill", 0)
    if spill_d > 0:
      bump(BUCKET_CODEGEN_REGALLOC, 4, f"stack spills increased +{spill_d}")
    if mov_d >= 2:
      bump(BUCKET_CODEGEN_REGALLOC, 3, f"register movs increased +{mov_d}")
  if base_perf and cand_perf:
    ins_b = _counter(base_perf, "instructions")
    ins_c = _counter(cand_perf, "instructions")
    cyc_b = _counter(base_perf, "cycles")
    cyc_c = _counter(cand_perf, "cycles")
    if ins_b and ins_c and ins_c > ins_b * 1.05:
      bump(BUCKET_CODEGEN_REGALLOC, 2, f"instructions rose {ins_b:.0f} -> {ins_c:.0f}")
    if cyc_b and cyc_c and ins_b and ins_c and cyc_c > cyc_b * 1.05 and ins_c <= ins_b * 1.02:
      bump(BUCKET_CODEGEN_REGALLOC, 2, "cycles rose without proportional instruction increase")

  ranked = sorted(signals.items(), key=lambda kv: kv[1][0], reverse=True)
  top_bucket, (top_score, top_note) = ranked[0]
  if top_score == 0:
    top_bucket = BUCKET_DOMAIN_SPEC
    top_note = "no lower-layer gap, regalloc, pass-order, or buffer signal detected"
    confidence = "low"
  elif top_score >= 4:
    confidence = "high"
  else:
    confidence = "medium"

  actions = {
      BUCKET_MISSING_PRIMITIVE: (
          "Add the missing general primitive in veclift or StanLIR, then re-run ablation."
      ),
      BUCKET_CODEGEN_REGALLOC: (
          "Fix register hinting, operand aliasing, or instruction selection in veclift."
      ),
      BUCKET_PASS_ORDERING: (
          "Reorder or generalize the StanLIR pass matcher so the general path fires."
      ),
      BUCKET_ALLOC_BUFFER: (
          "Eliminate the temporary buffer/copy via in-register accumulation or scratch reuse."
      ),
      BUCKET_DOMAIN_SPEC: (
          "Keep explicitly as a documented domain specialization backed by ABBA evidence."
      ),
  }
  return {
      "schema_version": 1,
      "name": name,
      "verdict": VERDICT_PROPOSAL,
      "delta_pct": round(delta_pct, 3),
      "bucket": top_bucket,
      "confidence": confidence,
      "evidence_summary": top_note,
      "diff": diff,
      "suggested_action": actions[top_bucket],
      "unlocked_deletion": unlocked_deletion,
  }


def main(argv: list[str] | None = None) -> int:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--name", required=True)
  ap.add_argument("--delta-pct", type=float, required=True)
  ap.add_argument("--base-manifest", type=pathlib.Path, default=None)
  ap.add_argument("--cand-manifest", type=pathlib.Path, default=None)
  ap.add_argument("--base-perf", type=pathlib.Path, default=None)
  ap.add_argument("--cand-perf", type=pathlib.Path, default=None)
  ap.add_argument("--base-asm", type=pathlib.Path, default=None)
  ap.add_argument("--cand-asm", type=pathlib.Path, default=None)
  ap.add_argument("--jit-why", default="")
  ap.add_argument("--jit-why-file", type=pathlib.Path, default=None)
  ap.add_argument("--unlocked-deletion", default="")
  ap.add_argument("--delete-threshold-pct", type=float, default=1.0)
  ap.add_argument("-o", "--output", type=pathlib.Path, default=None)
  args = ap.parse_args(argv)

  why = args.jit_why
  if args.jit_why_file and args.jit_why_file.is_file():
    why = (why + "\n" + args.jit_why_file.read_text(encoding="utf-8", errors="replace")).strip()

  result = diagnose(
      name=args.name,
      delta_pct=args.delta_pct,
      base_manifest=(
          parse_manifest(args.base_manifest.read_text(encoding="utf-8", errors="replace"))
          if args.base_manifest
          else None
      ),
      cand_manifest=(
          parse_manifest(args.cand_manifest.read_text(encoding="utf-8", errors="replace"))
          if args.cand_manifest
          else None
      ),
      base_perf=(
          parse_perf_stat(args.base_perf.read_text(encoding="utf-8", errors="replace"))
          if args.base_perf
          else None
      ),
      cand_perf=(
          parse_perf_stat(args.cand_perf.read_text(encoding="utf-8", errors="replace"))
          if args.cand_perf
          else None
      ),
      base_asm=(
          summarize_asm(args.base_asm.read_text(encoding="utf-8", errors="replace"))
          if args.base_asm
          else None
      ),
      cand_asm=(
          summarize_asm(args.cand_asm.read_text(encoding="utf-8", errors="replace"))
          if args.cand_asm
          else None
      ),
      jit_why=why,
      unlocked_deletion=args.unlocked_deletion,
      delete_threshold_pct=args.delete_threshold_pct,
  )
  payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
  if args.output:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload, encoding="utf-8")
  else:
    sys.stdout.write(payload)
  return 0


if __name__ == "__main__":
  sys.exit(main())
