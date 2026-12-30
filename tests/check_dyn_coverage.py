#!/usr/bin/env python3
"""Verify dynamic-container JSONL execution evidence against tests/dyn_cases.json."""
import argparse
import json
import sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--phase", type=int, required=True)
    ap.add_argument("--evidence", action="append", required=True)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--require-telemetry", action="store_true")
    args = ap.parse_args()

    with open(args.manifest, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    required = {
        c["id"]: c
        for c in manifest["cases"]
        if int(c["phase"]) <= args.phase
    }
    # Keyed by (id, backend) so distinct backends can never mask one another.
    seen = {}
    errors = []
    for path in args.evidence:
        with open(path, "r", encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                cid = rec.get("id")
                backend = rec.get("backend")
                config = rec.get("config")
                run_id = rec.get("run_id")
                passed = rec.get("passed")
                checks = rec.get("oracle_checks")
                dyn_ops = rec.get("dyn_ops_executed", 0)
                if (
                    not isinstance(cid, str)
                    or not isinstance(backend, str)
                    or not isinstance(config, str)
                    or not isinstance(run_id, str)
                    or not isinstance(passed, bool)
                    or not isinstance(checks, int)
                    or isinstance(checks, bool)
                    or not isinstance(dyn_ops, int)
                    or isinstance(dyn_ops, bool)
                ):
                    errors.append(f"MALFORMED record at {path}:{lineno}")
                    continue
                if args.run_id is not None and run_id != args.run_id:
                    errors.append(
                        f"STALE run_id for {cid}: got {run_id!r}, want {args.run_id!r}"
                    )
                    continue
                key = (cid, backend)
                if key in seen:
                    prev = seen[key]
                    prev["passed"] = prev["passed"] and passed
                    prev["oracle_checks"] += checks
                    prev["dyn_ops_executed"] += dyn_ops
                else:
                    seen[key] = {
                        "passed": passed,
                        "oracle_checks": checks,
                        "dyn_ops_executed": dyn_ops,
                        "note": rec.get("note", ""),
                    }

    for cid, spec in sorted(required.items()):
        want_backends = spec.get("backends", ["interp"])
        min_checks = int(spec.get("min_oracle_checks", 1))
        min_dyn_ops = int(spec.get("min_dyn_ops_executed", 0))
        for backend in want_backends:
            key = (cid, backend)
            if key not in seen:
                errors.append(f"MISSING case {cid} (backend={backend})")
                continue
            rec = seen[key]
            if not rec["passed"]:
                errors.append(
                    f"FAILED case {cid} (backend={backend}): {rec['note']}"
                )
            if rec["oracle_checks"] < min_checks:
                errors.append(
                    f"UNDER-CHECKED case {cid} (backend={backend}): "
                    f"{rec['oracle_checks']} < {min_checks}"
                )
            if args.require_telemetry and rec["dyn_ops_executed"] < min_dyn_ops:
                errors.append(
                    f"NO-EXECUTION case {cid} (backend={backend}): "
                    f"dyn_ops_executed={rec['dyn_ops_executed']} < {min_dyn_ops}"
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
        f"case(s) verified)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
