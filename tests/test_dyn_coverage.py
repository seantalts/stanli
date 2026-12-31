#!/usr/bin/env python3
"""Unit tests guarding tests/check_dyn_coverage.py and tests/dyn_cases.json."""
from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
MANIFEST = REPO / "tests" / "dyn_cases.json"
CHECKER = REPO / "tests" / "check_dyn_coverage.py"
BEGIN_CASE_RE = re.compile(r'\.begin_case\(\s*"([^"]+)"\s*,\s*"([^"]+)"')
RUN_WORKERS_RE = re.compile(r'\brun_workers\([^;]+?"([^"]+)"(?:\s*,\s*(true|false))?\s*\)')
ALLOWED_BACKENDS = {
    "interp", "interp-fuzz", "interp-jit-fuzz", "interp-mt", "jit", "jit-mt", "selftest",
}


def _make_record(spec: dict, backend: str, run_id: str, **overrides) -> dict:
    rec = {
        "id": spec["id"],
        "backend": backend,
        "config": "release",
        "run_id": run_id,
        "passed": True,
        "oracle_checks": max(1, int(spec.get("min_oracle_checks", 1))),
        "dyn_ops_executed": max(0, int(spec.get("min_dyn_ops_executed", 0))),
        "dyn_kernels_executed": max(0, int(spec.get("min_dyn_kernels_executed", 0))),
    }
    rec.update(overrides)
    return rec


def _run_checker(evidence_path: pathlib.Path, phase: int, run_id: str,
                 require_telemetry: bool = True) -> subprocess.CompletedProcess:
    cmd = [
        sys.executable, str(CHECKER),
        "--manifest", str(MANIFEST),
        "--phase", str(phase),
        "--evidence", str(evidence_path),
        "--run-id", run_id,
    ]
    if require_telemetry:
        cmd.append("--require-telemetry")
    return subprocess.run(cmd, capture_output=True, text=True)


class DynCoverageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        cls.cases = cls.manifest["cases"]

    def test_manifest_ids_unique_and_valid(self) -> None:
        ids = [c["id"] for c in self.cases]
        self.assertEqual(len(ids), len(set(ids)), "duplicate case IDs in dyn_cases.json")
        for c in self.cases:
            self.assertIn(int(c["phase"]), (1, 2, 3, 4))
            self.assertTrue(c.get("backends"), f"{c['id']} has empty backends")
            for b in c["backends"]:
                self.assertIn(b, ALLOWED_BACKENDS, f"{c['id']}: unknown backend {b!r}")
            self.assertGreaterEqual(int(c.get("min_oracle_checks", 0)), 1)

    def test_every_emitted_cpp_case_is_registered(self) -> None:
        all_cpp = []
        emitted: dict[str, str] = {}
        for cpp in sorted((REPO / "tests").glob("*.cpp")):
            text = cpp.read_text(encoding="utf-8", errors="ignore")
            all_cpp.append(text)
            for cid, backend in BEGIN_CASE_RE.findall(text):
                if cid.startswith(("p1.", "p2.", "p3.", "p4.")):
                    emitted[cid] = backend
            for cid, use_jit in RUN_WORKERS_RE.findall(text):
                if cid.startswith(("p1.", "p2.", "p3.", "p4.")):
                    emitted[cid] = "jit-mt" if use_jit == "true" else "interp-mt"
        corpus = "\n".join(all_cpp)
        by_id = {c["id"]: c for c in self.cases}
        missing = sorted(set(emitted) - set(by_id))
        self.assertEqual(missing, [], f"unregistered begin_case IDs: {missing}")
        stale = sorted(
            cid for cid, c in by_id.items()
            if int(c["phase"]) in (1, 2) and f'"{cid}"' not in corpus
        )
        self.assertEqual(stale, [], f"phase 1/2 manifest IDs not referenced by tests/*.cpp: {stale}")

    def test_checker_accepts_complete_evidence_and_rejects_gaps(self) -> None:
        run_id = "unit-test-run"
        with tempfile.TemporaryDirectory(prefix="dyn_cov_") as tmp:
            ev = pathlib.Path(tmp) / "ev.jsonl"
            all_recs = [
                _make_record(c, b, run_id)
                for c in self.cases
                for b in c["backends"]
            ]
            ev.write_text("\n".join(json.dumps(r) for r in all_recs) + "\n", encoding="utf-8")
            ok = _run_checker(ev, 4, run_id)
            self.assertEqual(ok.returncode, 0, ok.stderr)

            # Dropping a single case must fail.
            ev.write_text("\n".join(json.dumps(r) for r in all_recs[:-1]) + "\n", encoding="utf-8")
            miss = _run_checker(ev, 4, run_id)
            self.assertNotEqual(miss.returncode, 0)
            self.assertIn("MISSING case", miss.stderr)

            # Duplicate record must fail.
            ev.write_text(
                "\n".join(json.dumps(r) for r in (all_recs + [all_recs[0]])) + "\n",
                encoding="utf-8",
            )
            dup = _run_checker(ev, 4, run_id)
            self.assertNotEqual(dup.returncode, 0)
            self.assertIn("DUPLICATE record", dup.stderr)

            # Stale run_id must fail.
            stale_recs = [dict(r, run_id="old-run") for r in all_recs]
            ev.write_text("\n".join(json.dumps(r) for r in stale_recs) + "\n", encoding="utf-8")
            stale = _run_checker(ev, 4, run_id)
            self.assertNotEqual(stale.returncode, 0)
            self.assertIn("STALE run_id", stale.stderr)

            # Zero dyn_ops_executed on a required case must fail under --require-telemetry.
            dyn_idx = next(i for i, r in enumerate(all_recs) if r["dyn_ops_executed"] > 0)
            zero_recs = list(all_recs)
            zero_recs[dyn_idx] = dict(zero_recs[dyn_idx], dyn_ops_executed=0)
            ev.write_text("\n".join(json.dumps(r) for r in zero_recs) + "\n", encoding="utf-8")
            no_exec = _run_checker(ev, 4, run_id, require_telemetry=True)
            self.assertNotEqual(no_exec.returncode, 0)
            self.assertIn("NO-EXECUTION case", no_exec.stderr)


if __name__ == "__main__":
    unittest.main()
