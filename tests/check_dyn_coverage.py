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
    args = ap.parse_args()

    with open(args.manifest, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    required = {
        c["id"]: c
        for c in manifest["cases"]
        if int(c["phase"]) <= args.phase
    }
    seen = {}
    for path in args.evidence:
        with open(path, "r", encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                cid = rec.get("id")
                if cid in seen:
                    # Merge: keep failure if any run failed, sum oracle_checks.
                    prev = seen[cid]
                    prev["passed"] = prev["passed"] and bool(rec.get("passed"))
                    prev["oracle_checks"] += int(rec.get("oracle_checks", 0))
                else:
                    seen[cid] = {
                        "passed": bool(rec.get("passed")),
                        "oracle_checks": int(rec.get("oracle_checks", 0)),
                        "note": rec.get("note", ""),
                    }

    errors = []
    for cid, spec in sorted(required.items()):
        if cid not in seen:
            errors.append(f"MISSING case {cid}")
            continue
        rec = seen[cid]
        if not rec["passed"]:
            errors.append(f"FAILED case {cid}: {rec['note']}")
        min_checks = int(spec.get("min_oracle_checks", 1))
        if rec["oracle_checks"] < min_checks:
            errors.append(
                f"UNDER-CHECKED case {cid}: {rec['oracle_checks']} < {min_checks}"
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
