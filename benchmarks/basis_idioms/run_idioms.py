#!/usr/bin/env python3
"""Runner for the basis-idiom micro-suite and perturbation bail-out probes.

Wraps stanli-compile, bench_grad, execution_manifest --program, and
STANLI_CPP_JIT_WHY=1 output parsing into a single JSON report.

Usage:
  python3 benchmarks/basis_idioms/run_idioms.py --build-dir BUILD \
      --stanli-compile PATH [--family FAMILY] [--models ID1,ID2] \
      [--perturbations] [--json OUT] [--dry-run]
"""
import argparse
from collections import Counter
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
MANIFEST_PATH = HERE / "manifest.json"
if str(HERE) not in sys.path:
  sys.path.insert(0, str(HERE))
import generate_data  # noqa: E402

THREAD_ENV = {
    "STAN_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
}

_CPPJIT_BLOCK_RE = re.compile(
    r"cppjit-block:\s+op=(\d+)\s+fuse_commit=(\d+)\s+fuse_chunk=(\d+)\s+"
    r"targets=(\d+)\s+shadows=(\d+)\s+hoisted=(\d+)\s+runs=(\d+)\s+"
    r"iv=(-?\d+)\s+iv_in_memory=(\d+)\s+chunk_accs=(\d+)/(\d+)\s+chunk_scatter=(\d+)"
)
_OPCODE_RE = re.compile(r"\(OP_(\w+)\)")
_SECTION_RE = re.compile(r"\b(graph|runtime|interp|fallback|mixed)\b", re.IGNORECASE)
_BAILOUT_RE = re.compile(
    r"(bail(?:out)?|fallback(?!_ops=0\b|=0\b)|refuse|unsupported|cannot|decline|no_block)",
    re.IGNORECASE,
)
_FALLBACK_NONZERO_RE = re.compile(r"\bfallback_ops=([1-9]\d*)\b")
_JIT_FALLBACK_LINE_RE = re.compile(r"^stanli_jit:\s+\S+\s+fallback=([^\s]+)")
_JIT_STATS_LINE_RE = re.compile(
    r"^(?:stanli_jit summary:|stanli_jit:\s+\S+\s+compiled\b)"
)
_STATS_PREFIX_RE = re.compile(r"^cppjit(?:-(?:blockcount|native|op))?:")
_ZERO_FALLBACK_STATS_RE = re.compile(r"\bnative_ops=\d+.*\bfallback_ops=0\b")
_TIMING_RE = re.compile(
    r"([0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?)\s*(ns|us|ms|s)\b"
)
_UNIT_NS = {"ns": 1.0, "us": 1e3, "ms": 1e6, "s": 1e9}


def load_manifest(path=MANIFEST_PATH):
  return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def filter_entries(manifest, family=None, model_ids=None):
  models = manifest["models"]
  if family:
    wanted_families = {f.strip() for f in family.split(",") if f.strip()}
    models = [m for m in models if m["family"] in wanted_families]
  if model_ids:
    wanted_ids = {i.strip() for i in model_ids.split(",") if i.strip()}
    models = [m for m in models if m["id"] in wanted_ids]
  return models


def parse_timing_output(text):
  """Parse bench_grad --timed JSON (stanli-gradient-v3) or fallback text."""
  lines = [line.strip() for line in text.splitlines() if line.strip()]
  if lines:
    try:
      payload = json.loads(lines[-1])
      if isinstance(payload, dict) and payload.get("protocol") == "stanli-gradient-v3":
        points = payload.get("points", [])
        if points and points[0].get("finite"):
          p0 = points[0]
          iters = p0["iterations"]
          elapsed = p0["elapsed_ns"]
          values = p0.get("values") or []
          return {
              "timing_ns": (elapsed / iters) if iters > 0 else None,
              "lp": values[0] if values else None,
              "n_params": max(0, len(values) - 1) if values else None,
              "iterations": iters,
              "elapsed_ns": elapsed,
          }
        return {"timing_ns": None, "lp": None, "n_params": None, "finite": False}
    except (ValueError, KeyError, TypeError):
      pass
  return {"timing_ns": parse_timing_ns(text), "lp": None, "n_params": None}


def parse_timing_ns(text):
  """Extract per-call nanoseconds from bench_grad JSON or text stdout."""
  lines = [line.strip() for line in text.splitlines() if line.strip()]
  if lines:
    try:
      payload = json.loads(lines[-1])
      if isinstance(payload, dict) and payload.get("protocol") == "stanli-gradient-v3":
        points = payload.get("points", [])
        if points and points[0].get("finite") and points[0]["iterations"] > 0:
          return points[0]["elapsed_ns"] / points[0]["iterations"]
        return None
    except (ValueError, KeyError, TypeError):
      pass
  for line in text.splitlines():
    if "grad" in line.lower() or "per_eval" in line.lower() or "median" in line.lower():
      m = _TIMING_RE.search(line)
      if m:
        return float(m.group(1)) * _UNIT_NS[m.group(2)]
  m = _TIMING_RE.search(text)
  if m:
    return float(m.group(1)) * _UNIT_NS[m.group(2)]
  return None


def parse_execution_summary(program_text):
  """Summarize opcode counts and log_prob/write_array splits from execution_manifest --program."""
  at = program_text.find("program write_array")
  lp_text, wa_text = (program_text, "") if at < 0 else (program_text[:at], program_text[at:])
  lp_ops = dict(sorted(Counter(_OPCODE_RE.findall(lp_text)).items()))
  wa_ops = dict(sorted(Counter(_OPCODE_RE.findall(wa_text)).items()))
  for_count = len(re.findall(r"\bFor\.\d+\b", lp_text))
  call_count = sum(lp_ops.values())
  sections = sorted(set(s.lower() for s in _SECTION_RE.findall(lp_text[:512])))
  return {
      "lp_opcodes": lp_ops,
      "wa_opcodes": wa_ops,
      "lp_kernel_calls": call_count,
      "lp_for_ops": for_count,
      "header_hints": sections,
  }


def parse_why_output(stderr_text):
  """Parse STANLI_CPP_JIT_WHY=1 and STANLI_JIT_STATS=1 diagnostics."""
  blocks = []
  stats_lines = []
  reasons = []
  fallback_reasons = []
  for raw in stderr_text.splitlines():
    line = raw.strip()
    if not line:
      continue
    m = _CPPJIT_BLOCK_RE.search(line)
    if m:
      blocks.append({
          "op": int(m.group(1)),
          "fuse_commit": int(m.group(2)),
          "fuse_chunk": int(m.group(3)),
          "targets": int(m.group(4)),
          "shadows": int(m.group(5)),
          "hoisted": int(m.group(6)),
          "runs": int(m.group(7)),
          "iv": int(m.group(8)),
          "iv_in_memory": int(m.group(9)),
          "chunk_accs": int(m.group(10)),
          "chunk_acc_room": int(m.group(11)),
          "chunk_scatter": int(m.group(12)),
      })
      continue
    jf = _JIT_FALLBACK_LINE_RE.match(line)
    if jf:
      fallback_reasons.append(jf.group(1))
      reasons.append(line)
    elif _JIT_STATS_LINE_RE.match(line):
      stats_lines.append(line)
    elif _FALLBACK_NONZERO_RE.search(line):
      reasons.append(line)
    elif _ZERO_FALLBACK_STATS_RE.search(line) or line.startswith(
        ("cppjit-blockcount:", "cppjit-native:", "cppjit-op:")
    ):
      stats_lines.append(line)
    elif _BAILOUT_RE.search(line):
      reasons.append(line)
    elif _STATS_PREFIX_RE.match(line):
      stats_lines.append(line)
  return {
      "block_count": len(blocks),
      "fuse_commit_count": sum(b["fuse_commit"] for b in blocks),
      "fuse_chunk_count": sum(b["fuse_chunk"] for b in blocks),
      "blocks": blocks,
      "stats_lines": stats_lines,
      "fallback_reasons": fallback_reasons,
      "bailout_reasons": reasons,
  }


def compare_perturbation_pair(pair, base_rec, pert_rec, slowdown_threshold=1.3):
  """Compare base vs perturbed results to detect bail-out cliffs and errors."""
  base_status = base_rec.get("status", "ok")
  pert_status = pert_rec.get("status", "ok")
  pair_ok = base_status == "ok" and pert_status == "ok"
  base_ns = base_rec.get("timing_ns")
  pert_ns = pert_rec.get("timing_ns")
  ratio = (pert_ns / base_ns) if (base_ns and pert_ns and base_ns > 0) else None

  why_available = (
      "why" in base_rec
      and "why" in pert_rec
      and "why_error" not in base_rec
      and "why_error" not in pert_rec
  )
  exec_available = (
      "execution" in base_rec
      and "execution" in pert_rec
      and "execution_error" not in base_rec
      and "execution_error" not in pert_rec
  )
  diagnostics_incomplete = not (why_available and exec_available)

  new_reasons = []
  lost_block_fusion = False
  if why_available:
    base_why = base_rec["why"]
    pert_why = pert_rec["why"]
    base_blocks = base_why.get("block_count", 0)
    pert_blocks = pert_why.get("block_count", 0)
    base_commit = base_why.get(
        "fuse_commit_count",
        sum(b.get("fuse_commit", 0) for b in base_why.get("blocks", [])),
    )
    pert_commit = pert_why.get(
        "fuse_commit_count",
        sum(b.get("fuse_commit", 0) for b in pert_why.get("blocks", [])),
    )
    base_chunk = base_why.get(
        "fuse_chunk_count",
        sum(b.get("fuse_chunk", 0) for b in base_why.get("blocks", [])),
    )
    pert_chunk = pert_why.get(
        "fuse_chunk_count",
        sum(b.get("fuse_chunk", 0) for b in pert_why.get("blocks", [])),
    )
    if "fallback_reasons" in base_why or "fallback_reasons" in pert_why:
      base_fb = set(base_why.get("fallback_reasons", []))
      pert_fb = set(pert_why.get("fallback_reasons", []))
      base_other = {
          r for r in base_why.get("bailout_reasons", []) if not _JIT_FALLBACK_LINE_RE.match(r)
      }
      pert_other = {
          r for r in pert_why.get("bailout_reasons", []) if not _JIT_FALLBACK_LINE_RE.match(r)
      }
      new_reasons = sorted((pert_fb - base_fb) | (pert_other - base_other))
    else:
      new_reasons = sorted(
          set(pert_why.get("bailout_reasons", [])) - set(base_why.get("bailout_reasons", []))
      )
    lost_block_fusion = (
        pert_blocks < base_blocks
        or pert_commit < base_commit
        or pert_chunk < base_chunk
    )

  opcode_changed = False
  if exec_available:
    opcode_changed = base_rec["execution"].get("lp_opcodes") != pert_rec["execution"].get("lp_opcodes")

  bailout_triggered = bool(new_reasons or lost_block_fusion or opcode_changed)
  slowdown_cliff = ratio is not None and ratio > slowdown_threshold
  base_lp = base_rec.get("lp")
  pert_lp = pert_rec.get("lp")
  lp_diff = abs(pert_lp - base_lp) if (base_lp is not None and pert_lp is not None) else None
  report = {
      "id": pair["id"],
      "status": "ok" if pair_ok else "failed",
      "base_status": base_status,
      "perturbed_status": pert_status,
      "perturbation_type": pair["perturbation_type"],
      "expect_equivalent_lp": pair.get("expect_equivalent_lp", False),
      "base_ns": base_ns,
      "perturbed_ns": pert_ns,
      "slowdown_ratio": round(ratio, 4) if ratio is not None else None,
      "lp_diff": lp_diff,
      "diagnostics_incomplete": diagnostics_incomplete,
      "bailout_triggered": bailout_triggered,
      "lost_block_fusion": lost_block_fusion,
      "opcode_changed": opcode_changed,
      "new_reasons": new_reasons,
      "proposal_candidate": bool(pair_ok and not diagnostics_incomplete and slowdown_cliff and bailout_triggered),
  }
  for field in ("error", "why_error", "execution_error"):
    if field in base_rec:
      report[f"base_{field}"] = base_rec[field]
    if field in pert_rec:
      report[f"perturbed_{field}"] = pert_rec[field]
  return report


def _run_cmd(cmd, env=None, timeout=120):
  merged = os.environ.copy()
  merged.update(THREAD_ENV)
  if env:
    merged.update(env)
  return subprocess.run(cmd, env=merged, capture_output=True, text=True, timeout=timeout)


def _safe_run_cmd(cmd, env=None, timeout=120):
  """Run a command, converting timeouts and OS launch errors into failed results."""
  try:
    return _run_cmd(cmd, env=env, timeout=timeout)
  except subprocess.TimeoutExpired:
    return subprocess.CompletedProcess(
        args=cmd, returncode=-1, stdout="", stderr=f"timeout after {timeout}s"
    )
  except OSError as exc:
    return subprocess.CompletedProcess(
        args=cmd, returncode=-1, stdout="", stderr=f"launch error: {exc}"
    )


def _run_one(entry_id, stan_path, data_path, tmp_dir, args):
  mir_path = tmp_dir / f"{entry_id}.sexp"
  comp = _safe_run_cmd(
      [str(args.stanli_compile), "--output", str(mir_path), str(stan_path)],
      timeout=args.timeout,
  )
  if comp.returncode != 0:
    return {"id": entry_id, "status": "compile_failed", "error": comp.stderr.strip()[-400:]}

  record = {"id": entry_id, "status": "ok", "stan_file": str(stan_path)}
  if args.compile_only:
    return record

  if not args.skip_manifest and args.manifest_bin:
    mf = _safe_run_cmd(
        [str(args.manifest_bin), str(mir_path), str(data_path), "--program"],
        timeout=args.timeout,
    )
    if mf.returncode == 0:
      record["execution"] = parse_execution_summary(mf.stdout)
    else:
      record["execution_error"] = mf.stderr.strip()[-300:]

  if not args.skip_why and args.bench_bin:
    why = _safe_run_cmd(
        [str(args.bench_bin), str(mir_path), str(data_path), "1"],
        env={"STANLI_CPP_JIT_WHY": "1", "STANLI_JIT_STATS": "1"},
        timeout=args.timeout,
    )
    record["why"] = parse_why_output(why.stderr)
    if why.returncode != 0:
      record["why_error"] = why.stderr.strip()[-300:] or f"exit {why.returncode}"

  if args.bench_bin:
    bench = _safe_run_cmd(
        [
            str(args.bench_bin),
            str(mir_path),
            str(data_path),
            "--timed",
            "--warmup-ms",
            str(args.warmup_ms),
            "--measure-ms",
            str(args.measure_ms),
            "--points",
            "1",
        ],
        timeout=args.timeout,
    )
    if bench.returncode != 0:
      record["status"] = "bench_failed"
      record["error"] = bench.stderr.strip()[-400:]
    else:
      parsed = parse_timing_output(bench.stdout)
      record["timing_ns"] = parsed["timing_ns"]
      if parsed.get("lp") is not None:
        record["lp"] = parsed["lp"]
      if parsed.get("n_params") is not None:
        record["n_params"] = parsed["n_params"]
  return record


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--manifest", type=pathlib.Path, default=MANIFEST_PATH)
  ap.add_argument("--build-dir", type=pathlib.Path, default=None)
  ap.add_argument("--stanli-compile", type=pathlib.Path, default=None)
  ap.add_argument("--bench-bin", type=pathlib.Path, default=None)
  ap.add_argument("--manifest-bin", type=pathlib.Path, default=None)
  ap.add_argument("--family", default=None, help="Comma-separated family filter.")
  ap.add_argument("--models", default=None, help="Comma-separated model ID filter.")
  ap.add_argument("--perturbations", action="store_true", help="Also run semantic perturbation pairs.")
  ap.add_argument("--seed", type=int, default=generate_data.DEFAULT_SEED)
  ap.add_argument("--warmup-ms", type=int, default=100)
  ap.add_argument("--measure-ms", type=int, default=150)
  ap.add_argument("--timeout", type=float, default=120.0)
  ap.add_argument("--skip-manifest", action="store_true")
  ap.add_argument("--skip-why", action="store_true")
  ap.add_argument("--compile-only", action="store_true")
  ap.add_argument("--dry-run", action="store_true")
  ap.add_argument("--json", dest="json_out", type=pathlib.Path, default=None)
  args = ap.parse_args(argv)

  manifest = load_manifest(args.manifest)
  models = filter_entries(manifest, family=args.family, model_ids=args.models)
  pairs = manifest.get("perturbation_pairs", []) if args.perturbations else []

  if args.build_dir:
    if args.bench_bin is None:
      args.bench_bin = args.build_dir / "bench_grad"
    if args.manifest_bin is None:
      args.manifest_bin = args.build_dir / "execution_manifest"

  if args.dry_run:
    plan = {
        "schema_version": manifest["schema_version"],
        "models": [m["id"] for m in models],
        "perturbation_pairs": [p["id"] for p in pairs],
        "count_models": len(models),
        "count_pairs": len(pairs),
    }
    text = json.dumps(plan, indent=2)
    if args.json_out:
      args.json_out.parent.mkdir(parents=True, exist_ok=True)
      args.json_out.write_text(text + "\n", encoding="utf-8")
    else:
      print(text)
    return 0

  if not args.stanli_compile:
    ap.error("--stanli-compile is required unless --dry-run is set")

  results = []
  pair_reports = []
  base_dir = args.manifest.parent
  with tempfile.TemporaryDirectory(prefix="stanli-idioms-") as td:
    tmp_dir = pathlib.Path(td)
    for entry in models:
      data_path = tmp_dir / f"{entry['id']}.json"
      data = generate_data.generate_preset(
          entry["data_preset"], entry["data_params"], seed=args.seed, key=entry["id"]
      )
      generate_data.write_json(data_path, data)
      results.append(_run_one(entry["id"], base_dir / entry["stan_file"], data_path, tmp_dir, args))

    for pair in pairs:
      if "base_data_params" in pair and "perturbed_data_params" in pair:
        bdata = tmp_dir / f"{pair['id']}_base.json"
        pdata = tmp_dir / f"{pair['id']}_pert.json"
        generate_data.write_json(
            bdata, generate_data.generate_preset(pair["data_preset"], pair["base_data_params"], seed=args.seed, key=f"{pair['id']}:base")
        )
        generate_data.write_json(
            pdata, generate_data.generate_preset(pair["data_preset"], pair["perturbed_data_params"], seed=args.seed, key=f"{pair['id']}:perturbed")
        )
      else:
        bdata = pdata = tmp_dir / f"{pair['id']}.json"
        generate_data.write_json(
            bdata, generate_data.generate_preset(pair["data_preset"], pair["data_params"], seed=args.seed, key=pair["id"])
        )
      brec = _run_one(pair["base_id"], base_dir / pair["base_stan"], bdata, tmp_dir, args)
      prec = _run_one(pair["perturbed_id"], base_dir / pair["perturbed_stan"], pdata, tmp_dir, args)
      pair_reports.append(compare_perturbation_pair(pair, brec, prec))

  n_ok = sum(1 for r in results if r["status"] == "ok")
  n_pairs_ok = sum(1 for p in pair_reports if p["status"] == "ok")
  n_pairs_failed = len(pair_reports) - n_pairs_ok
  report = {
      "schema_version": manifest["schema_version"],
      "n_models": len(results),
      "n_ok": n_ok,
      "n_failed": len(results) - n_ok,
      "n_pairs": len(pair_reports),
      "n_pairs_ok": n_pairs_ok,
      "n_pairs_failed": n_pairs_failed,
      "models": results,
      "perturbation_pairs": pair_reports,
  }
  text = json.dumps(report, indent=2)
  if args.json_out:
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(text + "\n", encoding="utf-8")
  else:
    print(text)
  return 0 if (n_ok == len(results) and n_pairs_failed == 0) else 1


if __name__ == "__main__":
  sys.exit(main())
