#!/usr/bin/env python3
"""Verify ctest's PR -LE '^signature_refs_full_only$' filter selects exactly
every non-signature test plus the 10 smoke signature models."""
import json
import sys


def load(path):
    with open(path, encoding="utf-8") as f:
        inventory = json.load(f)["tests"]
    out = {}
    for t in inventory:
        labels = next(
            (p["value"] for p in t.get("properties", []) if p["name"] == "LABELS"),
            [],
        )
        cmd = t.get("command", [])
        models = [cmd[i + 1] for i in range(len(cmd) - 1) if cmd[i] == "--model"]
        out[t["name"]] = (labels, models)
    return out


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        sys.exit(f"usage: {sys.argv[0]} ctest-all.json ctest-pr.json")
    every, selected = (load(path) for path in args)
    sig_labels = {"signature_refs", "signature_refs_smoke", "signature_refs_full_only"}
    signatures = {n for n in every if n.startswith("signature_refs_")}
    omitted = set(every) - set(selected)
    problems = []
    all_models, smoke_models, full_models = [], [], []
    for name, (labels, models) in sorted(every.items()):
        bad_labels = set(labels) & sig_labels
        if name in signatures:
            has_smoke = "signature_refs_smoke" in labels
            has_full = "signature_refs_full_only" in labels
            if "signature_refs" not in labels or has_smoke == has_full:
                problems.append(f"{name} has invalid signature labels: {labels}")
            if not models:
                problems.append(f"{name} lists no --model arguments")
            all_models.extend(models)
            (smoke_models if has_smoke else full_models).extend(models)
        elif bad_labels:
            problems.append(f"{name} carries signature label(s): {sorted(bad_labels)}")
    expected_full = {
        n for n in signatures if "signature_refs_full_only" in every[n][0]
    }
    if len(all_models) != len(set(all_models)):
        problems.append("duplicate --model entries across signature_refs tests")
    if len(set(all_models)) != 74:
        problems.append(f"signature_refs covers {len(set(all_models))} models, not 74")
    if len(set(smoke_models)) != 10:
        problems.append(
            f"{len(set(smoke_models))} signature models carry signature_refs_smoke, not 10"
        )
    if len(set(full_models)) != 64:
        problems.append(
            f"{len(set(full_models))} signature models carry signature_refs_full_only, not 64"
        )
    if omitted != expected_full:
        problems.append(
            "omitted tests mismatch: " + ", ".join(sorted(omitted ^ expected_full))
        )
    if not (set(selected) - signatures):
        problems.append("-LE selects no non-signature tests")
    for problem in problems:
        print("error:", problem, file=sys.stderr)
    if problems:
        return 1
    print(
        f"Pull request: {len(set(selected) - signatures)} tests outside signature_refs, "
        f"and {len(set(smoke_models))} of the {len(set(all_models))} signature_refs models "
        f"(label signature_refs_smoke)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
