#!/usr/bin/env python3
"""Verify dynamic-container JSONL execution evidence against tests/dyn_cases.json."""
import argparse
import json
import sys


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--phase", type=int, required=True)
    ap.add_argument("--evidence", action="append", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--require-telemetry", action="store_true")
    args = ap.parse_args()

    if not args.run_id or not args.run_id.strip():
        print("check_dyn_coverage: --run-id must be non-empty", file=sys.stderr)
        return 1

    with open(args.manifest, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    required = {
        c["id"]: c
        for c in manifest["cases"]
        if int(c["phase"]) <= args.phase
    }
    # Strictly keyed by (id, backend, config, run_id); duplicates are rejected.
    seen = {}
    by_case_backend = {}
    errors = []
    for path in args.evidence:
        with open(path, "r", encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as exc:
                    errors.append(f"MALFORMED JSON at {path}:{lineno}: {exc}")
                    continue
                if not isinstance(rec, dict):
                    errors.append(f"MALFORMED record at {path}:{lineno}")
                    continue
                cid = rec.get("id")
                backend = rec.get("backend")
                config = rec.get("config")
                run_id = rec.get("run_id")
                passed = rec.get("passed")
                checks = rec.get("oracle_checks")
                has_dyn_ops = "dyn_ops_executed" in rec
                dyn_ops = rec.get("dyn_ops_executed") if has_dyn_ops else 0
                has_dyn_kernels = "dyn_kernels_executed" in rec
                dyn_kernels = (
                    rec.get("dyn_kernels_executed") if has_dyn_kernels else 0
                )
                if (
                    not isinstance(cid, str)
                    or not cid
                    or not isinstance(backend, str)
                    or not backend
                    or not isinstance(config, str)
                    or not config
                    or not isinstance(run_id, str)
                    or not run_id
                    or not isinstance(passed, bool)
                    or not _is_int(checks)
                    or checks < 0
                    or not _is_int(dyn_ops)
                    or dyn_ops < 0
                    or not _is_int(dyn_kernels)
                    or dyn_kernels < 0
                ):
                    errors.append(f"MALFORMED record at {path}:{lineno}")
                    continue
                if args.require_telemetry and not has_dyn_ops:
                    errors.append(
                        f"MISSING telemetry field dyn_ops_executed at {path}:{lineno}"
                    )
                    continue
                if run_id != args.run_id:
                    errors.append(
                        f"STALE run_id for {cid} (backend={backend}, config={config}): "
                        f"got {run_id!r}, want {args.run_id!r}"
                    )
                    continue
                if args.config is not None and config != args.config:
                    continue
                full_key = (cid, backend, config, run_id)
                if full_key in seen:
                    errors.append(
                        f"DUPLICATE record for id={cid} backend={backend} "
                        f"config={config} run_id={run_id} at {path}:{lineno}"
                    )
                    continue
                entry = {
                    "config": config,
                    "run_id": run_id,
                    "passed": passed,
                    "oracle_checks": checks,
                    "dyn_ops_executed": dyn_ops,
                    "dyn_kernels_executed": dyn_kernels,
                    "note": rec.get("note", ""),
                }
                seen[full_key] = entry
                by_case_backend.setdefault((cid, backend), []).append(entry)

    for cid, spec in sorted(required.items()):
        want_backends = spec.get("backends", ["interp"])
        min_checks = int(spec.get("min_oracle_checks", 1))
        min_dyn_ops = int(spec.get("min_dyn_ops_executed", 0))
        min_dyn_kernels = int(spec.get("min_dyn_kernels_executed", 0))
        want_config = args.config if args.config is not None else spec.get("config")
        for backend in want_backends:
            matches = by_case_backend.get((cid, backend), [])
            if want_config is not None:
                matches = [m for m in matches if m["config"] == want_config]
            if not matches:
                cfg_desc = f", config={want_config}" if want_config is not None else ""
                errors.append(
                    f"MISSING case {cid} (backend={backend}{cfg_desc}, run_id={args.run_id})"
                )
                continue
            if len(matches) > 1:
                cfgs = sorted({m["config"] for m in matches})
                errors.append(
                    f"AMBIGUOUS case {cid} (backend={backend}, run_id={args.run_id}): "
                    f"multiple configs {cfgs}; pass --config"
                )
                continue
            rec = matches[0]
            if not rec["passed"]:
                errors.append(
                    f"FAILED case {cid} (backend={backend}, config={rec['config']}): "
                    f"{rec['note']}"
                )
            if rec["oracle_checks"] < min_checks:
                errors.append(
                    f"UNDER-CHECKED case {cid} (backend={backend}, config={rec['config']}): "
                    f"{rec['oracle_checks']} < {min_checks}"
                )
            if args.require_telemetry:
                if rec["dyn_ops_executed"] < min_dyn_ops:
                    errors.append(
                        f"NO-EXECUTION case {cid} (backend={backend}, config={rec['config']}): "
                        f"dyn_ops_executed={rec['dyn_ops_executed']} < {min_dyn_ops}"
                    )
                if rec["dyn_kernels_executed"] < min_dyn_kernels:
                    errors.append(
                        f"NO-KERNEL-EXECUTION case {cid} (backend={backend}, config={rec['config']}): "
                        f"dyn_kernels_executed={rec['dyn_kernels_executed']} < {min_dyn_kernels}"
                    )

    if errors:
        for e in errors:
            print(e, file=sys.stderr)
        print(
            f"check_dyn_coverage: {len(errors)} error(s) for phase {args.phase}",
            file=sys.stderr,
        )
        return 1

    print(
        f"check_dyn_coverage: OK ({len(required)} required phase-{args.phase} "
        f"case(s) verified, run_id={args.run_id})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
