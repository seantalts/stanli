"""Pure-Python unit tests for benchmarks/basis_idioms/."""
import io
import json
import math
import pathlib
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
  sys.path.insert(0, str(HERE))

import generate_data  # noqa: E402
import run_idioms  # noqa: E402

_BEAD_RE = re.compile(r"\bstanli-[a-z0-9]{4}\b")
_OLD_ARRAY_RE = re.compile(r"\b(?:real|int|vector\[[^\]]+\]|matrix\[[^\]]+\])\s+[A-Za-z_]\w*\s*\[")


class BasisIdiomsManifestTest(unittest.TestCase):
  def setUp(self):
    self.manifest = generate_data.load_manifest()

  def test_all_eight_families_covered(self):
    expected = {
        "runtime_loops",
        "runtime_containers",
        "glm_hierarchy",
        "scaling_ladder",
        "dense_linalg",
        "solvers_callbacks",
        "mixtures_hmm_ssm",
        "transforms",
    }
    declared = {f["id"] for f in self.manifest["families"]}
    used = {m["family"] for m in self.manifest["models"]}
    self.assertEqual(declared, expected)
    self.assertEqual(used, expected)
    self.assertGreaterEqual(len(self.manifest["models"]), 60)
    self.assertEqual(len(self.manifest["perturbation_pairs"]), 11)

  def test_unique_ids_and_files_exist(self):
    ids = [m["id"] for m in self.manifest["models"]]
    self.assertEqual(len(ids), len(set(ids)))
    pair_ids = [p["id"] for p in self.manifest["perturbation_pairs"]]
    self.assertEqual(len(pair_ids), len(set(pair_ids)))
    for m in self.manifest["models"]:
      p = HERE / m["stan_file"]
      self.assertTrue(p.is_file(), f"missing {p}")
      self.assertGreater(p.stat().st_size, 20)
    for pair in self.manifest["perturbation_pairs"]:
      self.assertTrue((HERE / pair["base_stan"]).is_file(), pair["id"])
      self.assertTrue((HERE / pair["perturbed_stan"]).is_file(), pair["id"])

  def test_no_deprecated_stan_syntax_or_bead_ids(self):
    for p in sorted(HERE.rglob("*")):
      if not p.is_file() or p.name.endswith(".pyc") or "__pycache__" in p.parts:
        continue
      text = p.read_text(encoding="utf-8")
      if p.name != "test_basis_idioms.py":
        self.assertIsNone(_BEAD_RE.search(text), f"bead ID found in {p}")
        self.assertNotIn("ssh linux", text, f"machine-specific ref in {p}")
      if p.suffix == ".stan":
        self.assertNotIn("<-", text, f"deprecated assignment in {p}")
        self.assertNotIn("increment_log_prob", text, f"deprecated fn in {p}")
        self.assertIsNone(_OLD_ARRAY_RE.search(text), f"old array syntax in {p}")


class GenerateDataTest(unittest.TestCase):
  def test_all_models_and_pairs_generate_valid_deterministic_data(self):
    manifest = generate_data.load_manifest()
    for m in manifest["models"]:
      d1 = generate_data.generate_preset(m["data_preset"], m["data_params"], seed=123, key=m["id"])
      d2 = generate_data.generate_preset(m["data_preset"], m["data_params"], seed=123, key=m["id"])
      self.assertEqual(d1, d2, m["id"])
      # JSON round-trip check
      self.assertEqual(json.loads(json.dumps(d1)), d1)
      # Spot-check invariants
      if "S" in d1:
        s = d1["S"]
        n = len(s)
        for i in range(n):
          self.assertGreater(s[i][i], 0.0)
          for j in range(n):
            self.assertEqual(s[i][j], s[j][i])
      if "ts" in d1:
        ts = d1["ts"]
        self.assertTrue(all(a < b for a, b in zip(ts, ts[1:])))
        self.assertGreater(ts[0], 0.0)
      if "start_idx" in d1:
        self.assertLessEqual(d1["start_idx"] + d1["seg_len"] - 1, d1["N"])
      if "i0" in d1:
        self.assertLessEqual(d1["i0"] + d1["br"] - 1, d1["R"])
        self.assertLessEqual(d1["j0"] + d1["bc"] - 1, d1["C"])
      if "y" in d1 and m["id"].startswith("glm_bernoulli"):
        self.assertTrue(set(d1["y"]).issubset({0, 1}))
      if "y" in d1 and m["id"].startswith("glm_poisson"):
        self.assertTrue(all(isinstance(v, int) and v >= 0 for v in d1["y"]))
      if "w" in d1 and m["data_preset"] != "csr_matvec":
        self.assertTrue(all(math.isfinite(v) and v > 0.0 for v in d1["w"]))

    with tempfile.TemporaryDirectory() as td:
      out = pathlib.Path(td)
      rc = generate_data.main(["--all", "--out-dir", str(out), "--seed", "77"])
      self.assertEqual(rc, 0)
      files = list(out.glob("*.json"))
      self.assertGreaterEqual(len(files), len(manifest["models"]))


class RunIdiomsTest(unittest.TestCase):
  def test_parse_why_output(self):
    sample = (
        "cppjit-block: op=12 fuse_commit=1 fuse_chunk=1 targets=2 shadows=0 "
        "hoisted=1 runs=2 iv=3 iv_in_memory=0 chunk_accs=2/8 chunk_scatter=0\n"
        "cppjit-blockcount: op=12 entries=1 check_fails=0\n"
        "cppjit-native: 12 #1\n"
        "cppjit: fn=log_prob native_ops=10 fallback_ops=0\n"
        "stanli_jit: log_prob compiled ops=40 code_bytes=512 compile_ms=1.234\n"
        "stanli_jit summary: compiled=1 fallback=0 jit_runs=2 compile_ms=1.234\n"
        "stanli_jit: log_prob fallback=below_threshold ops=12\n"
        "cppjit: fn=helper native_ops=4 fallback_ops=2\n"
        "cppjit: bailout on op=19 unsupported dynamic slice\n"
    )
    parsed = run_idioms.parse_why_output(sample)
    self.assertEqual(parsed["block_count"], 1)
    self.assertEqual(parsed["fuse_commit_count"], 1)
    self.assertEqual(parsed["fuse_chunk_count"], 1)
    self.assertEqual(parsed["blocks"][0]["fuse_chunk"], 1)
    self.assertEqual(parsed["blocks"][0]["chunk_accs"], 2)
    self.assertEqual(len(parsed["stats_lines"]), 5)
    self.assertEqual(parsed["fallback_reasons"], ["below_threshold"])
    self.assertEqual(
        parsed["bailout_reasons"],
        [
            "stanli_jit: log_prob fallback=below_threshold ops=12",
            "cppjit: fn=helper native_ops=4 fallback_ops=2",
            "cppjit: bailout on op=19 unsupported dynamic slice",
        ],
    )

  def test_parse_execution_summary(self):
    program = (
        "program log_prob graph\n"
        "  %1 = For.1 law=0 flags=0 aux=0\n"
        "  %2 = CallKernel.0 law=0 flags=0 aux=0 (OP_NORMAL_LPDF)\n"
        "program write_array\n"
        "  %3 = CallKernel.0 law=0 flags=0 aux=0 (OP_RNG)\n"
    )
    s = run_idioms.parse_execution_summary(program)
    self.assertEqual(s["lp_opcodes"], {"NORMAL_LPDF": 1})
    self.assertEqual(s["wa_opcodes"], {"RNG": 1})
    self.assertEqual(s["lp_for_ops"], 1)
    self.assertEqual(s["lp_kernel_calls"], 1)

  def test_compare_perturbation_pair_detects_cliff(self):
    pair = {"id": "p", "perturbation_type": "if_guard_wrap", "expect_equivalent_lp": True}
    base = {
        "timing_ns": 100.0,
        "why": {"block_count": 1, "bailout_reasons": []},
        "execution": {"lp_opcodes": {"NORMAL_LPDF": 1}},
    }
    pert = {
        "timing_ns": 180.0,
        "why": {"block_count": 0, "bailout_reasons": ["cppjit: decline guarded loop"]},
        "execution": {"lp_opcodes": {"NORMAL_LPDF": 1}},
    }
    rep = run_idioms.compare_perturbation_pair(pair, base, pert)
    self.assertEqual(rep["status"], "ok")
    self.assertTrue(rep["bailout_triggered"])
    self.assertTrue(rep["lost_block_fusion"])
    self.assertTrue(rep["proposal_candidate"])
    self.assertAlmostEqual(rep["slowdown_ratio"], 1.8)

  def test_compare_perturbation_pair_detects_fusion_flag_loss_and_errors(self):
    pair = {"id": "p", "perturbation_type": "prior_before_loop", "expect_equivalent_lp": False}
    base = {
        "status": "ok",
        "timing_ns": 100.0,
        "why": {"block_count": 1, "fuse_commit_count": 1, "fuse_chunk_count": 1, "bailout_reasons": []},
        "execution": {"lp_opcodes": {"NORMAL_LPDF": 1}},
    }
    pert = {
        "status": "ok",
        "timing_ns": 150.0,
        "why": {"block_count": 1, "fuse_commit_count": 1, "fuse_chunk_count": 0, "bailout_reasons": []},
        "execution": {"lp_opcodes": {"NORMAL_LPDF": 1}},
    }
    rep = run_idioms.compare_perturbation_pair(pair, base, pert)
    self.assertTrue(rep["lost_block_fusion"])
    self.assertTrue(rep["bailout_triggered"])
    self.assertTrue(rep["proposal_candidate"])

    failed_pert = {"status": "bench_failed", "error": "boom", "why_error": "exit 2"}
    frep = run_idioms.compare_perturbation_pair(pair, base, failed_pert)
    self.assertEqual(frep["status"], "failed")
    self.assertEqual(frep["perturbed_status"], "bench_failed")
    self.assertEqual(frep["perturbed_error"], "boom")
    self.assertEqual(frep["perturbed_why_error"], "exit 2")
    self.assertTrue(frep["diagnostics_incomplete"])
    self.assertFalse(frep["lost_block_fusion"])
    self.assertFalse(frep["opcode_changed"])
    self.assertFalse(frep["proposal_candidate"])

    # Probe failure with status=ok must NOT trigger false bailouts or proposal candidates.
    probe_err_pert = {
        "status": "ok",
        "timing_ns": 200.0,
        "why_error": "timeout after 120s",
        "execution_error": "manifest failed",
        "why": {"block_count": 0, "bailout_reasons": []},
    }
    prep = run_idioms.compare_perturbation_pair(pair, base, probe_err_pert)
    self.assertTrue(prep["diagnostics_incomplete"])
    self.assertFalse(prep["lost_block_fusion"])
    self.assertFalse(prep["opcode_changed"])
    self.assertFalse(prep["bailout_triggered"])
    self.assertFalse(prep["proposal_candidate"])
    self.assertEqual(prep["perturbed_why_error"], "timeout after 120s")
    self.assertEqual(prep["perturbed_execution_error"], "manifest failed")

    # Normalized fallback reasons ignore ops= changes across identical fallback causes.
    fb_base = {
        "status": "ok",
        "timing_ns": 100.0,
        "why": {
            "block_count": 0,
            "fallback_reasons": ["below_threshold"],
            "bailout_reasons": ["stanli_jit: log_prob fallback=below_threshold ops=10"],
        },
        "execution": {"lp_opcodes": {}},
    }
    fb_pert = {
        "status": "ok",
        "timing_ns": 150.0,
        "why": {
            "block_count": 0,
            "fallback_reasons": ["below_threshold"],
            "bailout_reasons": ["stanli_jit: log_prob fallback=below_threshold ops=12"],
        },
        "execution": {"lp_opcodes": {}},
    }
    fbrep = run_idioms.compare_perturbation_pair(pair, fb_base, fb_pert)
    self.assertEqual(fbrep["new_reasons"], [])
    self.assertFalse(fbrep["bailout_triggered"])

  def test_dry_run_and_family_filter(self):
    buf = io.StringIO()
    with redirect_stdout(buf):
      rc = run_idioms.main(["--dry-run", "--family", "runtime_loops", "--perturbations"])
    self.assertEqual(rc, 0)
    plan = json.loads(buf.getvalue())
    self.assertEqual(plan["count_models"], 7)
    self.assertEqual(plan["count_pairs"], 11)

  def test_parse_timing_v3_json(self):
    sample = (
        "some transformed data print\n"
        + json.dumps({
            "protocol": "stanli-gradient-v3",
            "warmup_iterations": 100,
            "warmup_elapsed_ns": 100000000,
            "points": [{
                "point": 0,
                "finite": True,
                "iterations": 1000,
                "elapsed_ns": 420500,
                "batch": 1,
                "values": [-12.5, 0.1, -0.2],
            }],
        })
    )
    parsed = run_idioms.parse_timing_output(sample)
    self.assertAlmostEqual(parsed["timing_ns"], 420.5)
    self.assertAlmostEqual(parsed["lp"], -12.5)
    self.assertEqual(parsed["n_params"], 2)

  def test_mocked_subprocess_run(self):
    seen_cmds = []

    def fake_run(cmd, env=None, timeout=120):
      seen_cmds.append((cmd, env))
      class Res:
        def __init__(self, rc=0, stdout="", stderr=""):
          self.returncode = rc
          self.stdout = stdout
          self.stderr = stderr
      exe = pathlib.Path(cmd[0]).name
      if exe == "stanli-compile":
        out = cmd[cmd.index("--output") + 1]
        pathlib.Path(out).write_text("(mir)", encoding="utf-8")
        return Res(0)
      if exe == "execution_manifest":
        return Res(0, stdout="program log_prob\n  %1 = CallKernel.0 (OP_NORMAL_LPDF)\n")
      if exe == "bench_grad":
        if env and env.get("STANLI_CPP_JIT_WHY") == "1":
          # Must pass positive N=1 (never --points 1 as argv[3]) and STANLI_JIT_STATS=1.
          self.assertEqual(cmd[3], "1")
          self.assertEqual(env.get("STANLI_JIT_STATS"), "1")
          return Res(0, stderr="cppjit-block: op=1 fuse_commit=1 fuse_chunk=1 targets=1 shadows=0 hoisted=0 runs=1 iv=0 iv_in_memory=0 chunk_accs=1/8 chunk_scatter=0\n")
        return Res(0, stdout="grad median: 420.5 ns\n")
      return Res(1, stderr="unexpected")

    with mock.patch.object(run_idioms, "_run_cmd", side_effect=fake_run):
      with tempfile.TemporaryDirectory() as td:
        out_json = pathlib.Path(td) / "out.json"
        rc = run_idioms.main([
            "--stanli-compile", "/fake/stanli-compile",
            "--bench-bin", "/fake/bench_grad",
            "--manifest-bin", "/fake/execution_manifest",
            "--models", "rt_loop_density",
            "--json", str(out_json),
        ])
        self.assertEqual(rc, 0)
        report = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertEqual(report["n_models"], 1)
        self.assertEqual(report["n_ok"], 1)
        self.assertAlmostEqual(report["models"][0]["timing_ns"], 420.5)
        self.assertEqual(report["models"][0]["why"]["block_count"], 1)

    # --compile-only must skip execution_manifest, WHY probe, and bench_grad.
    seen_cmds.clear()
    with mock.patch.object(run_idioms, "_run_cmd", side_effect=fake_run):
      with tempfile.TemporaryDirectory() as td:
        out_json = pathlib.Path(td) / "compile_only.json"
        rc = run_idioms.main([
            "--stanli-compile", "/fake/stanli-compile",
            "--bench-bin", "/fake/bench_grad",
            "--manifest-bin", "/fake/execution_manifest",
            "--models", "rt_loop_density",
            "--compile-only",
            "--json", str(out_json),
        ])
        self.assertEqual(rc, 0)
        self.assertEqual([pathlib.Path(c[0]).name for c, _ in seen_cmds], ["stanli-compile"])

  def test_timeout_launch_error_and_perturbation_failure_status(self):
    import subprocess

    def fake_run(cmd, env=None, timeout=120):
      exe = pathlib.Path(cmd[0]).name
      if exe == "stanli-compile":
        if "pert_prior_before_loop_alt" in cmd[-1]:
          raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout)
        out = cmd[cmd.index("--output") + 1]
        pathlib.Path(out).write_text("(mir)", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "", "")
      raise FileNotFoundError("missing binary")

    with mock.patch.object(run_idioms, "_run_cmd", side_effect=fake_run):
      with tempfile.TemporaryDirectory() as td:
        out_json = pathlib.Path(td) / "fail.json"
        rc = run_idioms.main([
            "--stanli-compile", "/fake/stanli-compile",
            "--bench-bin", "/fake/bench_grad",
            "--manifest-bin", "/fake/execution_manifest",
            "--models", "rt_loop_density",
            "--perturbations",
            "--json", str(out_json),
        ])
        self.assertEqual(rc, 1)
        report = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertEqual(report["n_models"], 1)
        self.assertEqual(report["n_failed"], 1)
        self.assertEqual(report["n_pairs"], 11)
        self.assertGreaterEqual(report["n_pairs_failed"], 1)
        self.assertIn("launch error", report["models"][0]["error"])
        p0 = next(p for p in report["perturbation_pairs"] if p["id"] == "prior_before_loop")
        self.assertEqual(p0["status"], "failed")
        self.assertEqual(p0["perturbed_status"], "compile_failed")
        self.assertIn("timeout", p0["perturbed_error"])


if __name__ == "__main__":
  unittest.main()
