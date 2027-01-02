"""Exercise workflow routing and the actual required-gate shell (needs PyYAML)."""
import ast
import fnmatch
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[1]


def workflow(name):
    # BaseLoader keeps the YAML 1.2 event key "on" from becoming a boolean.
    return yaml.load((ROOT / ".github/workflows" / name).read_text(),
                     Loader=yaml.BaseLoader)


def expression(value, context):
    """Evaluate the small boolean/comparison subset used by these CI guards."""
    value = " ".join(value.split())
    if value.startswith("${{"):
        value = value[3:-2].strip()
    value = re.sub(r"\b(?:github|needs|matrix|steps)\.[\w.-]+",
                   lambda match: repr(context[match[0]]), value)
    value = value.replace("&&", " and ").replace("||", " or ")
    value = re.sub(r"!(?!=)", " not ", value).strip()

    def visit(node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name) and node.id in ("true", "false"):
            return node.id == "true"
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return not visit(node.operand)
        if isinstance(node, ast.BoolOp):
            # Like GitHub, && and || return an operand, not a boolean.
            for item in node.values[:-1]:
                value = visit(item)
                if bool(value) != isinstance(node.op, ast.And):
                    return value
            return visit(node.values[-1])
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            left, right = visit(node.left), visit(node.comparators[0])
            if isinstance(node.ops[0], ast.Eq):
                return left == right
            if isinstance(node.ops[0], ast.NotEq):
                return left != right
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "always" and not node.args and not node.keywords:
                return True
            if node.func.id == "cancelled" and not node.args and not node.keywords:
                return False
            if node.func.id == "startsWith" and len(node.args) == 2:
                return visit(node.args[0]).startswith(visit(node.args[1]))
        raise AssertionError("Unsupported CI guard: " + ast.dump(node))

    return visit(ast.parse(value, mode="eval").body)


class Context(dict):
    """A guard context in which every unlisted need succeeded and the
    embedded compiler payload was not cached."""

    def __missing__(self, key):
        if re.fullmatch(r"needs\.[\w-]+\.result", key):
            return "success"
        if key == "needs.embed-probe.outputs.hit":
            return "false"
        raise KeyError(key)


def enabled(item, event, heavy="true", ref="refs/heads/main",
            mac_replay="false", san_pr="false", r_changed="false",
            cran_check="false", build="success"):
    return expression(item.get("if", "true"), Context({
        "github.event_name": event,
        "github.ref": ref,
        "needs.changes.outputs.heavy": heavy,
        "needs.changes.outputs.artifact_run": "",
        "needs.changes.outputs.mac_replay": mac_replay,
        "needs.changes.outputs.san_pr": san_pr,
        "needs.changes.outputs.r_changed": r_changed,
        "needs.changes.outputs.cran_check": cran_check,
        "matrix.runtime": "linux-x86_64",
        "matrix.plat": "manylinux_2_28_x86_64",
        "steps.bs-models.outputs.cache-hit": "true",
        "steps.build.outcome": build,
    }))


class CiPolicyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.jobs = workflow("wheels.yml")["jobs"]
        cls.bash = shutil.which("bash")
        if not cls.bash:
            raise RuntimeError("Bash is required to exercise the CI shell")

    def step(self, job, name):
        return next(step for step in self.jobs[job]["steps"]
                    if step.get("name") == name)

    def test_extra_configurations_are_post_submit(self):
        self.assertNotIn("schedule", workflow("wheels.yml")["on"])
        r_on = workflow("r.yml")["on"]
        self.assertNotIn("pull_request", r_on)
        self.assertEqual(r_on["push"]["branches"], ["main"])
        self.assertNotIn("tags", r_on["push"])
        self.assertNotIn("abi", workflow("r.yml")["jobs"])
        self.assertTrue(any("check_bundled_stanc_js.sh" in step.get("run", "")
                            for step in self.jobs["static_checks"]["steps"]))

        items = [self.jobs[name] for name in (
            "no-stdio", "wasm-webr", "r-platform-tests")]
        for item in items:
            for event in ("pull_request", "push", "workflow_dispatch"):
                with self.subTest(item=item.get("name", item.get("uses")), event=event):
                    self.assertEqual(enabled(item, event), event != "pull_request")
            for tag in ("refs/tags/v1.0.0", "refs/tags/npm-v1.0.0"):
                with self.subTest(item=item.get("name"), tag=tag):
                    self.assertFalse(enabled(item, "push", ref=tag))

        step_items = [self.step("build", name) for name in (
            "Install reference BridgeStan",
            "Restore BridgeStan sources and shared build objects",
            "Restore compiled BridgeStan conformance models",
            "Advance restored model timestamps past their sources",
            "Conformance against reference BridgeStan")]
        step_items += [self.step("r-tests", name) for name in (
            "Measure fresh-session time to first posterior",)]
        step_items += [step for job in ("build", "r-tests")
                       for step in self.jobs[job]["steps"]
                       if step.get("with", {}).get("name") in (
                           "r-first-posterior-linux",)]
        for item in step_items:
            for event in ("pull_request", "push", "workflow_dispatch"):
                with self.subTest(item=item.get("name", item.get("uses")), event=event):
                    self.assertEqual(enabled(item, event), event != "pull_request")

    def test_windows_wheel_and_prerequisites_follow_source_scope(self):
        self.assertNotIn("stanc-windows", self.jobs)
        self.assertNotIn("windows-compiler", self.jobs)
        for name in ("embed-probe", "stanc-embed-windows", "windows"):
            job = self.jobs[name]
            self.assertIn("changes", job["needs"])
            for heavy in ("true", "false"):
                with self.subTest(job=name, heavy=heavy):
                    self.assertEqual(enabled(job, "pull_request", heavy),
                                     heavy == "true")
                    for event in ("push", "workflow_dispatch"):
                        self.assertTrue(enabled(job, event, heavy))
                    for tag in ("refs/tags/v1.0.0", "refs/tags/npm-v1.0.0"):
                        self.assertFalse(enabled(job, "push", heavy, ref=tag))

    def test_wasm_runs_on_full_pull_requests_and_pages_only_on_main(self):
        wasm, build = self.jobs["wasm"], self.jobs["build"]
        self.assertIn("changes", wasm["needs"])
        self.assertIn("browser-compiler", wasm["needs"])
        # The same routing as the manylinux build: every full pull request,
        # never a docs-only or R-only one, every push and manual run, and no
        # tag.
        for event in ("pull_request", "push", "workflow_dispatch"):
            for heavy in ("true", "false"):
                with self.subTest(event=event, heavy=heavy):
                    self.assertEqual(enabled(wasm, event, heavy),
                                     enabled(build, event, heavy))
                    self.assertEqual(enabled(wasm, event, heavy),
                                     event != "pull_request" or heavy == "true")
        for tag in ("refs/tags/v1.0.0", "refs/tags/npm-v1.0.0"):
            self.assertFalse(enabled(wasm, "push", ref=tag))
        for name in ("Build stanli for WebAssembly",
                     "Smoke test the browser WASM runtime"):
            self.assertTrue(enabled(self.step("wasm", name), "pull_request"))

        # A pull request restores main's caches and saves none of them.
        pr = CacheBudgetTest.Run({"github.event_name": "pull_request",
                                  "github.ref": "refs/pull/1/merge"})
        caches = [step for step in wasm["steps"]
                  if step.get("uses", "").startswith("actions/cache")]
        self.assertTrue(any(step.get("id") == "compiler-cache" for step in caches))
        for step in caches:
            with self.subTest(step=step.get("name")):
                uses = step["uses"]
                self.assertFalse(uses.startswith("actions/cache@"), uses)
                if uses.startswith("actions/cache/save@"):
                    self.assertIn("github.ref == 'refs/heads/main'", step["if"])
                    self.assertFalse(expression(step["if"], pr))
                else:
                    self.assertTrue(uses.startswith("actions/cache/restore@"), uses)
        # The cleanup of superseded entries follows a save, which a pull
        # request skips.
        saves = {step["id"]: step for step in caches
                 if step["uses"].startswith("actions/cache/save@")}
        for step in wasm["steps"]:
            if step.get("uses") == CacheBudgetTest.DROP:
                save = re.search(r"steps\.([\w-]+)\.outcome == 'success'", step["if"])[1]
                self.assertIn(save, saves)
                self.assertFalse(expression(step["if"], CacheBudgetTest.Run(
                    pr, **{f"steps.{save}.outcome": "skipped"})))

        # The browser demo deploys only from a push to main.
        pages = self.jobs["pages"]
        self.assertIn("wasm", pages["needs"])
        self.assertTrue(enabled(pages, "push"))
        for event, ref in (("pull_request", "refs/pull/1/merge"),
                           ("pull_request", "refs/heads/main"),
                           ("workflow_dispatch", "refs/heads/main"),
                           ("push", "refs/heads/feature"),
                           ("push", "refs/tags/v1.0.0")):
            with self.subTest(pages=event, ref=ref):
                self.assertFalse(enabled(pages, event, ref=ref))

    def signature_smoke_models(self):
        text = (ROOT / "CMakeLists.txt").read_text()
        body = re.search(r"set\(STANLI_SIGNATURE_SMOKE_MODELS\s+([^)]*)\)", text)[1]
        return body.split()

    def signature_manifests(self):
        """{stem: functions} for each committed signature model."""
        models = {}
        for kind in ("builtin", "density"):
            path = ROOT / f"tests/function_coverage/{kind}_signatures_manifest.json"
            for model in json.loads(path.read_text())["models"]:
                models[Path(model["file"]).stem] = model["functions"]
        return models

    def test_signature_smoke_models_cover_each_kind_of_signature(self):
        smoke = self.signature_smoke_models()
        models = self.signature_manifests()
        self.assertEqual(len(models), 74)
        self.assertEqual(len(smoke), 10)
        self.assertEqual(len(set(smoke)), len(smoke))
        for stem in smoke:
            with self.subTest(stem=stem):
                self.assertIn(stem, models)
        self.assertEqual(sum(stem.startswith("builtin_") for stem in smoke), 5)
        self.assertEqual(sum(stem.startswith("density_") for stem in smoke), 5)
        # The manifests assign functions to models in order, so a
        # regenerated manifest can move them. Check what the subset covers.
        functions = {name for stem in smoke for name in models[stem]}
        for name in ("Phi", "abs", "add", "log", "log1m_exp",
                     "cholesky_decompose", "determinant", "eigenvalues_sym",
                     "dot_product", "qr_thin_Q", "quad_form",
                     "bernoulli_lpmf", "binomial_logit_glm_lpmf",
                     "normal_lpdf", "normal_lcdf", "lognormal_cdf",
                     "multi_normal_cholesky_lpdf", "wishart_lpdf",
                     "yule_simon_lpmf"):
            with self.subTest(function=name):
                self.assertIn(name, functions)
        for suffix in ("_cdf", "_lcdf", "_lccdf", "_lpdf", "_lpmf"):
            with self.subTest(suffix=suffix):
                self.assertTrue(any(name.endswith(suffix) for name in functions))

    def test_only_signature_models_carry_a_signature_refs_label(self):
        """The pull request win_amd64 run excludes only the tests labeled
        exactly signature_refs_full_only, keeping the 10 smoke models in one
        ctest run and omitting exactly the other 64 signature models. That
        holds only if nothing outside the signature batch block names a
        signature_refs label."""
        text = (ROOT / "CMakeLists.txt").read_text()
        start = text.index("set(STANLI_SIGNATURE_SMOKE_MODELS")
        end_marker = 'stanli_add_signature_batch("signature_refs_batch_${_shard}"'
        end = text.index("endforeach()", text.index(end_marker)) + len("endforeach()")
        block = text[start:end]
        self.assertIn("function(stanli_add_signature_batch TEST_NAME LABELS COST)", block)
        self.assertIn("--jobs 1 ${_model_args}", block)
        self.assertIn("signature_refs;signature_refs_smoke", block)
        self.assertIn("signature_refs;signature_refs_full_only", block)
        self.assertIn("density_signatures_09 density_signatures_14 density_signatures_16", block)

        def code(source):
            """The CMake source without comments or message() calls. Quoted
            strings stay, because a LABELS list is often quoted."""
            source = re.sub(r"#[^\n]*", "", source)
            return re.sub(r'message\((?:[^()"]|"(?:[^"\\]|\\.)*")*\)', "", source)

        files = subprocess.run(["git", "ls-files", "*CMakeLists.txt", "*.cmake"],
                               cwd=ROOT, capture_output=True, text=True,
                               check=True).stdout.split()
        files = [f for f in files if not f.startswith("deps/")]
        self.assertIn("CMakeLists.txt", files)
        for name in files:
            source = (ROOT / name).read_text()
            if name == "CMakeLists.txt":
                source = source[:start] + source[end:]
            with self.subTest(file=name):
                stray = [line.strip() for line in code(source).splitlines()
                         if re.search(r"signature_refs|STANLI_SIGNATURE_(LABELS|TEST)\b",
                                      line)]
                self.assertEqual(stray, [])

        models = self.signature_manifests()
        smoke = set(self.signature_smoke_models())
        self.assertEqual(len(models), 74)
        self.assertEqual(len(smoke), 10)
        self.assertLessEqual(smoke, set(models))
        self.assertEqual(len(set(models) - smoke), 64)

    def _fake_signature_inventory(self):
        smoke = set(self.signature_smoke_models())
        heavy = {"density_signatures_09", "density_signatures_14", "density_signatures_16"}
        all_stems = sorted(self.signature_manifests())
        inv = {}
        smoke_rest, full_rest = [], []
        for stem in all_stems:
            if stem in heavy:
                lbl = "signature_refs_smoke" if stem in smoke else "signature_refs_full_only"
                inv[f"signature_refs_{stem}"] = (["signature_refs", lbl], [stem])
            elif stem in smoke:
                smoke_rest.append(stem)
            else:
                full_rest.append(stem)
        for i in range(2):
            inv[f"signature_refs_smoke_{i}"] = (["signature_refs", "signature_refs_smoke"],
                                                smoke_rest[i::2])
        for i in range(16):
            inv[f"signature_refs_batch_{i}"] = (["signature_refs", "signature_refs_full_only"],
                                                full_rest[i::16])
        return inv

    def run_windows_tests(self, event, fail="", labels=None, extra_models=None):
        """Run the win_amd64 Tests step with a fake ctest, which ends its
        lines with CRLF like the native one; return its status and the ctest
        calls that ran tests."""
        step = self.step("windows", "Tests")
        inventory = self._fake_signature_inventory()
        inventory["test_cmdstan_replay"] = (["cmdstan"], [])
        for i in range(299):
            inventory[f"test_other_{i}"] = ([], [])
        for name, extra in (labels or {}).items():
            lbls, mods = inventory[name]
            inventory[name] = (lbls + extra, mods)
        for name, mods in (extra_models or {}).items():
            lbls, cur = inventory[name]
            inventory[name] = (lbls, cur + mods)
        with tempfile.TemporaryDirectory() as tmp:
            bin_dir = Path(tmp) / "bin"
            bin_dir.mkdir()
            (Path(tmp) / "build-rel").mkdir()
            (Path(tmp) / "tools").symlink_to(ROOT / "tools")
            log = Path(tmp) / "calls"
            tests = Path(tmp) / "tests.json"
            tests.write_text(json.dumps(inventory))
            (bin_dir / "cygpath").write_text("#!/bin/sh\necho /nonexistent\n")
            (bin_dir / "ctest").write_text(f"""#!{sys.executable}
import json, re, sys
args = sys.argv[1:]
if "--show-only=json-v1" not in args:
    with open({str(log)!r}, "a") as f:
        f.write(" ".join(args) + "\\n")
    sys.exit(8 if any(arg == {fail!r} for arg in args) else 0)
with open({str(tests)!r}) as f:
    inventory = json.load(f)
selected = []
for name, (labels, models) in inventory.items():
    if "-L" in args and not any(re.search(args[args.index("-L") + 1], label)
                                for label in labels):
        continue
    if "-LE" in args and any(re.search(args[args.index("-LE") + 1], label)
                             for label in labels):
        continue
    cmd = ["verify_refs.py", "--corpus", "signatures"]
    for m in models:
        cmd.extend(["--model", m])
    test = {{"name": name, "command": cmd if models else ["run", name], "properties": []}}
    if labels:
        test["properties"].append({{"name": "LABELS", "value": labels}})
    selected.append(test)
out = json.dumps({{"kind": "ctestInfo", "version": {{"major": 1, "minor": 0}},
                  "tests": selected}}, indent=2)
sys.stdout.buffer.write(out.replace("\\n", "\\r\\n").encode() + b"\\r\\n")
""")
            for tool in ("ctest", "cygpath"):
                (bin_dir / tool).chmod(0o755)
            env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}",
                       USERPROFILE=tmp)
            env.update({name: "true" if expression(value, {"github.event_name": event})
                        else "false" for name, value in step["env"].items()})
            result = subprocess.run([self.bash, "-e", "-o", "pipefail", "-c", step["run"]],
                                    env=env, capture_output=True, text=True, cwd=tmp)
            calls = log.read_text().splitlines() if log.exists() else []
        return result, calls

    def test_windows_pull_requests_run_every_test_but_most_signature_models(self):
        for event in ("push", "workflow_dispatch"):
            with self.subTest(event=event):
                result, calls = self.run_windows_tests(event)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(len(calls), 1)
                self.assertNotRegex(calls[0], r"(^|\s)-L")
                self.assertIn("--timeout 600", calls[0])

        result, calls = self.run_windows_tests("pull_request")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("300 tests outside signature_refs, and 10 of the 74 "
                      "signature_refs models", result.stdout)
        self.assertEqual(len(calls), 1)
        self.assertRegex(calls[0], r"--no-tests=error -LE \^signature_refs_full_only\$$")

        result, calls = self.run_windows_tests("pull_request",
                                               fail="^signature_refs_full_only$")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(len(calls), 1)

        for name, extra, ok in (
                ("test_cmdstan_replay", ["signature_refs"], False),
                ("test_cmdstan_replay", ["signature_refs_smoke"], False),
                ("test_cmdstan_replay", ["signature_refs_full_only"], False),
                ("test_cmdstan_replay", ["signature_refs_extra"], True),
                ("test_cmdstan_replay", ["not_signature_refs"], True),
                ("signature_refs_density_signatures_14", ["signature_refs_full_only"], False),
                ("signature_refs_density_signatures_14", ["signature_refs_smoke_slow"], True)):
            with self.subTest(test=name, label=extra):
                result, calls = self.run_windows_tests("pull_request",
                                                       labels={name: extra})
                if ok:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(len(calls), 1)
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(calls, [])

        result, calls = self.run_windows_tests(
            "pull_request",
            extra_models={"signature_refs_smoke_0": ["density_signatures_14"]})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("duplicate --model", result.stderr)
        self.assertEqual(calls, [])

        # The manylinux PR build uses the same signature smoke filter; main and
        # Intel macOS run every signature model.
        run = self.step("build", "Tests")
        self.assertEqual(run["env"]["SIGNATURE_SMOKE_ONLY"],
                         "${{ github.event_name == 'pull_request' }}")
        self.assertIn("check_ctest_signature_smoke.py", run["run"])
        self.assertIn("--no-tests=error -LE '^signature_refs_full_only$'", run["run"])
        mac_x64 = self.step("build-macos-x64", "Tests")["run"]
        self.assertIn("ctest --test-dir build-rel", mac_x64)
        self.assertNotRegex(mac_x64, r"\s-L")

    def test_windows_waits_for_the_compiler_only_when_it_is_not_cached(self):
        probe, embed, windows = (self.jobs[name] for name in (
            "embed-probe", "stanc-embed-windows", "windows"))
        self.assertEqual(probe["runs-on"], embed["runs-on"])
        self.assertEqual(probe["runs-on"], windows["runs-on"])
        self.assertIn("embed-probe", embed["needs"])
        self.assertEqual(sorted(windows["needs"]),
                         ["changes", "embed-probe", "stanc-embed-windows"])
        for hit in ("true", "false", ""):
            context = Context({"github.event_name": "pull_request",
                               "github.ref": "refs/pull/1/merge",
                               "needs.changes.outputs.heavy": "true",
                               "needs.embed-probe.outputs.hit": hit})
            self.assertEqual(expression(embed["if"], context), hit != "true")
        for probe_result, hit, embed_result, expected in (
                ("success", "false", "success", True),
                ("success", "true", "skipped", True),
                ("success", "false", "skipped", False),
                ("success", "", "skipped", False),
                ("success", "false", "failure", False),
                ("success", "false", "cancelled", False),
                ("failure", "", "skipped", False),
                ("skipped", "", "skipped", False)):
            with self.subTest(probe=probe_result, hit=hit, embed=embed_result):
                context = Context({"github.event_name": "pull_request",
                                   "github.ref": "refs/pull/1/merge",
                                   "needs.changes.outputs.heavy": "true",
                                   "needs.embed-probe.result": probe_result,
                                   "needs.embed-probe.outputs.hit": hit,
                                   "needs.stanc-embed-windows.result": embed_result})
                self.assertEqual(expression(windows["if"], context), expected)
        # The probe looks up, the builder saves, and windows restores the
        # same paths (the cache version) under the probe's key.
        lookup = self.step("embed-probe", "Look up the payload")
        save = self.step("stanc-embed-windows", "Save the payload for embed-probe")
        restore = self.step("windows", "Restore the embedded compiler and stock stanc")
        artifact = next(step for step in embed["steps"]
                        if step.get("with", {}).get("name") == "windows-embedded-compiler")
        self.assertEqual(lookup["with"]["lookup-only"], "true")
        self.assertEqual(restore["with"]["fail-on-cache-miss"], "true")
        for step in (lookup, save, restore):
            self.assertEqual(step["with"]["path"], artifact["with"]["path"])
        self.assertEqual(save["with"]["key"], "${{ needs.embed-probe.outputs.key }}")
        self.assertEqual(restore["with"]["key"], "${{ needs.embed-probe.outputs.key }}")
        download = self.step("windows", "Install the embedded compiler and stock stanc")
        for hit in ("true", "false", ""):
            context = {"needs.embed-probe.outputs.hit": hit}
            self.assertEqual(expression(restore["if"], context), hit == "true")
            self.assertEqual(expression(download["if"], context), hit != "true")
        names = [step.get("name") for step in windows["steps"]]
        self.assertGreater(names.index("Check compiler provenance"),
                           names.index("Install the embedded compiler and stock stanc"))
        self.assertNotIn("if", self.step("windows", "Check compiler provenance"))
        # Jobs after windows name their needs' results, because a skipped
        # stanc-embed-windows would otherwise skip them.
        job = self.jobs["r-platform-tests"]
        self.assertIn("!cancelled()", job["if"])
        for need in job["needs"]:
            self.assertIn(f"needs.{need}.result == 'success'", job["if"])

    def test_windows_wheel_keeps_compiler_and_cache_alignment(self):
        # The required wheel links a freshly built embedded compiler; release
        # publishers promote from a green main run through release-source.
        self.assertIn("stanc-embed-windows", self.jobs["windows"]["needs"])
        for publisher in ("publish", "runtime-release", "npm-publish"):
            self.assertEqual(self.jobs[publisher]["needs"], ["release-source"])

        # stanc-embed-windows and the x64 row of dev-setup-windows share the
        # same runner, MSYS2 packages, opam switch cache, and embed cache.
        dev_wf = workflow("dev-setup-windows.yml")
        self.assertIn("schedule", dev_wf["on"])
        self.assertNotIn("push", dev_wf["on"])
        self.assertNotIn("pull_request", dev_wf["on"])
        dev_job = dev_wf["jobs"]["dev-setup"]
        x64 = next(row for row in dev_job["strategy"]["matrix"]["include"]
                   if row["msystem"] == "CLANG64")
        embed_job = self.jobs["stanc-embed-windows"]
        self.assertEqual(embed_job["runs-on"], x64["os"])
        embed_msys = next(s for s in embed_job["steps"]
                          if s.get("id") == "msys2")["with"]
        dev_msys = next(s for s in dev_job["steps"]
                        if s.get("id") == "msys2")["with"]
        self.assertEqual(embed_msys["pacboy"], dev_msys["pacboy"])
        embed_stanc = self.cache_step(embed_job["steps"],
                                      "Restore the built compilers and source state")
        dev_stanc = self.cache_step(dev_job["steps"],
                                    "Restore built Stan compilers and source state")
        self.assertEqual(
            embed_stanc["with"]["key"],
            dev_stanc["with"]["key"]
            .replace("${{ matrix.os }}", x64["os"])
            .replace("${{ matrix.msystem }}", x64["msystem"]),
        )

    def test_core_correctness_and_install_checks_still_run_on_prs(self):
        for job in ("build", "browser-compiler"):
            self.assertTrue(enabled(self.jobs[job], "pull_request"))
            self.assertFalse(enabled(self.jobs[job], "pull_request", heavy="false"))
        for job, names in {
            "build": ("Tests", "Corpus verification against CmdStan references",
                      "Wheel", "Install the wheel and run the Python tests"),
            "r-tests": ("Build and check",
                        "Bundled portable compiler through V8 and the current runtime"),
            "browser-compiler": ("Native and JavaScript compilers emit identical bytes",
                                 "R compiler helper in webR"),
            "windows": ("Configure and build", "Tests", "Build the wheel",
                        "Install the wheel and run the Python tests"),
        }.items():
            for name in names:
                with self.subTest(job=job, step=name):
                    self.assertTrue(enabled(self.step(job, name), "pull_request"))
        # R ecosystem acceptance runs on main/manual runs and PRs touching r/**.
        eco = self.step("r-tests", "R ecosystem acceptance (no skips)")
        self.assertFalse(enabled(eco, "pull_request", r_changed="false"))
        self.assertTrue(enabled(eco, "pull_request", r_changed="true"))
        self.assertTrue(enabled(eco, "push"))
        self.assertTrue(enabled(eco, "workflow_dispatch"))
        self.assertNotIn("pull_request", workflow("rethinking.yml")["on"])
        self.assertEqual(workflow("rethinking.yml")["on"]["push"]["branches"], ["main"])
        self.assertNotIn("pull_request", workflow("dev-setup-windows.yml")["on"])

    def test_tests_that_skip_the_build_run_in_the_static_checks(self):
        # A Python test whose changes skip the native build must run in the
        # static checks, or a change to it would go untested.
        script = self.step("static_checks", "Check the benchmark and corpus tools")["run"]
        routing = self.step("changes", "Select the validation scope")["run"]
        for test in re.findall(r"tests/test_(\w+)\.py", routing.split("replays()")[0]):
            with self.subTest(test=test):
                self.assertRegex(script, rf"\b{test}\b")

    def test_the_corpus_replays_run_after_a_failed_ctest(self):
        # A failing test used to skip the replays, so each CI round gave
        # either the test results or the replay's measurements. They need
        # only the build; the failed test still fails the job.
        names = [step.get("name") for step in self.jobs["build"]["steps"]]
        for name in ("Restore posteriordb (models and data only)",
                     "Corpus verification against CmdStan references"):
            with self.subTest(step=name):
                step = self.step("build", name)
                self.assertGreater(names.index(name), names.index("Tests"))
                self.assertIn("!cancelled()", step["if"])
                self.assertTrue(enabled(step, "pull_request"))
                self.assertFalse(enabled(step, "pull_request", build="failure"))
        self.assertEqual(self.step("build", "Configure and build")["id"], "build")
        self.assertNotIn("continue-on-error", self.step("build", "Tests"))

    def test_differential_tests_run_in_their_own_job(self):
        # The oracle build has its own job, on exactly the events and
        # scopes of the build job. The gate, dev release, and release-source
        # require it.
        build, oracle = self.jobs["build"], self.jobs["oracle"]
        self.assertIn("changes", oracle["needs"])
        for event in ("pull_request", "push", "workflow_dispatch"):
            for heavy in ("true", "false"):
                with self.subTest(event=event, heavy=heavy):
                    self.assertEqual(enabled(oracle, event, heavy),
                                     enabled(build, event, heavy))
        self.assertFalse(enabled(oracle, "push", ref="refs/tags/v1.0.0"))
        self.assertEqual(oracle["container"]["image"],
                         "ghcr.io/seantalts/stanli-manylinux:2_28-x86_64")
        names = [step.get("name") for step in build["steps"]]
        self.assertNotIn("Developer-switch tests", names)
        self.assertNotIn("build-oracle", json.dumps(build))
        step = self.step("oracle", "Developer-switch tests")
        self.assertTrue(enabled(step, "pull_request"))
        self.assertIn("-L debug_switches", step["run"])
        self.assertNotIn("stan_math_oracle", step["run"])
        self.assertIn("ccache -s", self.jobs["oracle"]["steps"][-1]["run"])
        self.assertEqual(self.jobs["oracle"]["steps"][-1]["if"], "always()")
        self.assertIn("oracle", self.jobs["pr-gate"]["needs"])

    def test_sanitizers_need_only_the_jobs_whose_artifacts_they_use(self):
        # A matrix need waits for every leg, and the sanitizers use only
        # the stock stanc and the portable compiler.
        uploads = [name for name, job in self.jobs.items()
                   for step in job.get("steps", [])
                   if "upload-artifact" in step.get("uses", "")
                   and step.get("with", {}).get("name") == "stanc-linux-x86_64"]
        self.assertEqual(uploads, ["stanc-linux"])
        producer = self.jobs["stanc-linux"]
        self.assertEqual(producer["container"]["image"],
                         self.jobs["oracle"]["container"]["image"])
        for name, expected_needs in (
                ("asan-build", ["browser-compiler", "stanc-linux"]),
                ("asan", ["asan-build", "browser-compiler", "stanc-linux"]),
                ("tsan", ["browser-compiler"])):
            job = self.jobs[name]
            with self.subTest(job=name):
                self.assertEqual(sorted(job["needs"]), expected_needs)
                for event in ("pull_request", "push", "workflow_dispatch"):
                    for ref in ("refs/heads/main", "refs/tags/v1.0.0"):
                        if enabled(job, event, ref=ref):
                            if "stanc-linux" in expected_needs:
                                self.assertTrue(enabled(producer, event, ref=ref))
                            self.assertTrue(enabled(self.jobs["browser-compiler"],
                                                    event, ref=ref))
        # The nightly fuzz job downloads the same artifact from a main push.
        self.assertTrue(enabled(producer, "push"))
        # Pull requests do not consume stanc-linux (san-pr uses the portable
        # browser compiler), so PR runs must skip building it.
        self.assertFalse(enabled(producer, "pull_request", san_pr="true"))
        self.assertFalse(enabled(producer, "pull_request", san_pr="false"))
        # tsan caches compiled objects so main runs do not recompile from cold,
        # and selects its suite by CTest label rather than a hardcoded regex.
        tsan_uses = [step.get("uses", "") for step in self.jobs["tsan"]["steps"]]
        self.assertTrue(any(u.startswith("actions/cache/restore@") for u in tsan_uses))
        self.assertTrue(any(u.startswith("actions/cache/save@") for u in tsan_uses))
        tsan_build = self.step("tsan", "Build with -fsanitize=thread")["run"]
        tsan_ctest = self.step("tsan", "ctest")["run"]
        self.assertIn("--target stanli_tsan_tests", tsan_build)
        self.assertIn("-L tsan_threaded", tsan_ctest)
        self.assertIn('--parallel "$(nproc)"', tsan_ctest)
        self.assertIn("-LE no_tsan", tsan_ctest)
        self.assertNotIn("-R ", tsan_ctest)

    def test_san_pr_runs_on_selected_pull_requests_and_reuses_caches(self):
        asan_job = self.jobs["san-pr-asan"]
        tsan_job = self.jobs["san-pr-tsan"]
        for name, job in (("san-pr-asan", asan_job), ("san-pr-tsan", tsan_job)):
            with self.subTest(job=name):
                self.assertEqual(sorted(job["needs"]),
                                 ["browser-compiler", "changes"])
                for event in ("pull_request", "push", "workflow_dispatch"):
                    for selected in ("true", "false"):
                        active = event == "pull_request" and selected == "true"
                        self.assertEqual(enabled(job, event, san_pr=selected), active)
                        if active:
                            self.assertTrue(enabled(self.jobs["browser-compiler"],
                                                    event, san_pr=selected))
                for tag in ("refs/tags/v1.0.0", "refs/tags/npm-v1.0.0"):
                    self.assertFalse(enabled(job, "push", ref=tag, san_pr="true"))
                # main's cache is read-only; see
                # test_pull_requests_save_only_compiler_cache_deltas.
        asan_restore = self.cache_step(asan_job["steps"], "Restore the ASan compiler cache")
        asan_main = self.cache_step(self.jobs["asan-build"]["steps"], "Restore the compiler cache")
        tsan_restore = self.cache_step(tsan_job["steps"], "Restore the TSan compiler cache")
        tsan_main = self.cache_step(self.jobs["tsan"]["steps"], "Restore the compiler cache")
        for pr_cache, main_cache in ((asan_restore, asan_main),
                                     (tsan_restore, tsan_main)):
            self.assertTrue(pr_cache["uses"].startswith("actions/cache/restore@"))
            self.assertEqual(pr_cache["with"]["path"], main_cache["with"]["path"])
            for field in ("key", "restore-keys"):
                self.assertEqual(self.render(pr_cache["with"][field], {}),
                                 self.render(main_cache["with"][field], {}))
        asan_build = self.step("san-pr-asan", "Build san_pr targets under ASan+UBSan")["run"]
        asan_ctest = self.step("san-pr-asan", "ctest (ASan+UBSan san_pr)")["run"]
        tsan_build = self.step("san-pr-tsan", "Build tsan_threaded targets under TSan (JIT on)")["run"]
        tsan_ctest = self.step("san-pr-tsan", "ctest (TSan tsan_threaded)")["run"]
        self.assertIn("-DSTANLI_ENABLE_JIT=ON", asan_build)
        self.assertIn("--target stanli_san_pr_tests", asan_build)
        self.assertIn("-L san_pr", asan_ctest)
        self.assertIn("-DSTANLI_ENABLE_JIT=ON", tsan_build)
        self.assertIn("--target stanli_tsan_tests", tsan_build)
        self.assertIn("-L tsan_threaded", tsan_ctest)
        self.assertIn('--parallel "$(nproc)"', tsan_ctest)
        self.assertIn("-LE no_tsan", tsan_ctest)

    @staticmethod
    def render(text, context):
        """A key with its expressions evaluated and its hashes named."""
        context = dict({"steps.toolchain.outputs.id": "FP",
                        "matrix.plat": "manylinux_2_28_x86_64"}, **context)

        def value(match):
            inner = re.sub(r"hashFiles\(([^)]*)\)",
                           lambda call: repr("HASH(" + re.sub(r"\s+", "", call[1])
                                             .replace("'", "") + ")"),
                           match[1])
            return str(expression(inner, context))
        return re.sub(r"\$\{\{(.*?)\}\}", value, text).strip()

    DELTA_JOBS = {"build": ".ccache", "oracle": ".ccache-oracle",
                  "mac-replay": ".ccache", "windows": ".ccache",
                  "san-pr-asan": ".ccache", "san-pr-tsan": ".ccache"}

    def test_pull_requests_save_only_compiler_cache_deltas(self):
        # A pull request's own copy of a main key family would be restored
        # before main's newer entry, so pull requests save only a delta.
        pr = Context({"github.event_name": "pull_request",
                      "github.ref": "refs/pull/1/merge",
                      "needs.changes.outputs.heavy": "true",
                      "needs.changes.outputs.artifact_run": "",
                      "needs.changes.outputs.mac_replay": "true",
                      "needs.changes.outputs.san_pr": "true",
                      "needs.changes.outputs.cran_check": "true",
                      "matrix.plat": "manylinux_2_28_x86_64"})
        for name, job in self.jobs.items():
            if not expression(job.get("if", "true"), pr):
                continue
            for step in job.get("steps", []):
                uses, path = step.get("uses", ""), step.get("with", {}).get("path", "")
                if not path.startswith(".ccache"):
                    continue
                with self.subTest(job=name, step=step.get("name")):
                    self.assertFalse(uses.startswith("actions/cache@"))
                    if uses.startswith("actions/cache/save@") and not path.endswith("-delta"):
                        context = Context(pr)
                        context.update({key: "false" for key in re.findall(
                            r"steps\.[\w-]+\.outputs\.cache-hit", step.get("if", ""))})
                        self.assertFalse(expression(step.get("if", "true"), context))
        for name, ccache in self.DELTA_JOBS.items():
            with self.subTest(job=name):
                steps = self.jobs[name]["steps"]
                names = [step.get("name") for step in steps]
                snapshot = self.step(name, "Snapshot main's compiler cache")
                restore = self.step(name, "Restore this pull request's compiler cache delta")
                apply = self.step(name, "Apply the compiler cache delta")
                collect = self.step(name, "Collect the compiler cache delta")
                save = self.step(name, "Save this pull request's compiler cache delta")
                main_id = re.search(r"steps\.([\w-]+)\.outputs\.cache-primary-key",
                                    snapshot["env"]["MAIN_KEY"])[1]
                main = next(step for step in steps if step.get("id") == main_id)
                self.assertTrue(main["uses"].startswith("actions/cache/restore@"))
                self.assertEqual(main["with"]["path"], ccache)
                delta = ccache + "-delta"
                self.assertEqual(restore["with"]["path"], delta)
                self.assertEqual(save["with"]["path"], delta)
                self.assertEqual(restore["with"]["key"], save["with"]["key"])
                self.assertIn(f"snapshot {ccache} ", snapshot["run"])
                self.assertIn(f"apply {delta} {ccache}", apply["run"])
                self.assertIn(f"collect {ccache} ", collect["run"])
                self.assertIn(f" {delta} --output", collect["run"])
                build = next(i for i, step in enumerate(steps)
                             if "--build" in step.get("run", ""))
                self.assertLess(names.index(main["name"]), names.index(snapshot["name"]))
                self.assertLess(names.index(snapshot["name"]), names.index(restore["name"]))
                self.assertLess(names.index(restore["name"]), names.index(apply["name"]))
                self.assertLess(names.index(apply["name"]), build)
                # Right after the build, like the save of main's cache.
                between = steps[build + 1:names.index(collect["name"])]
                self.assertTrue(all(step.get("uses", "").startswith("actions/cache/save@")
                                    or step.get("uses") == CacheBudgetTest.DROP
                                    or step["name"] == self.TRIM for step in between),
                                between)
                self.assertLess(names.index(collect["name"]), names.index(save["name"]))
                for step in (restore, apply, collect, save):
                    self.assertIn("github.event_name == 'pull_request'", step["if"])
                # On main, the trim step uses the snapshot too.
                if ("wheels.yml", name) in self.TRIM_JOBS:
                    self.assertNotIn("if", snapshot)
                else:
                    self.assertIn("github.event_name == 'pull_request'", snapshot["if"])
                self.assertIn("steps.ccache-delta.outputs.cache-hit != 'true'", collect["if"])
                self.assertIn("steps.ccache-collect.outputs.files != '0'", save["if"])
                # The snapshot sits outside the workspace.
                self.assertIn('"$RUNNER_TEMP/', snapshot["run"])
        keys = set()
        for name in self.DELTA_JOBS:
            run = self.step(name, "Snapshot main's compiler cache")["run"]
            self.assertIn('key="ccache-delta-${MAIN_KEY#ccache-}"', run)
            keys.add(re.search(r'RUNNER_TEMP/([\w.-]+)"', run)[1])
        self.assertEqual(len(keys), len(self.DELTA_JOBS))

    TRIM = "Trim the compiler cache to the files this build used"
    # Jobs whose main build compiles every target that any reader of its
    # cache family builds, with the same flags, and their readers, by
    # (workflow, job).
    TRIM_JOBS = {
        ("wheels.yml", "build"): {("wheels.yml", "mac-replay"),
                                  ("wheels.yml", "build-macos-x64")},
        ("wheels.yml", "build-macos-x64"): {("wheels.yml", "build"),
                                            ("wheels.yml", "mac-replay")},
        ("wheels.yml", "windows"): set(),
        ("wheels.yml", "tsan"): {("wheels.yml", "san-pr-tsan")},
        ("wheels.yml", "asan-build"): {("wheels.yml", "san-pr-asan")},
    }
    FAMILY = {"build": "release-v4", "build-macos-x64": "release-v4",
              "windows": "release-v2", "tsan": "tsan-clang-o1-g1-v1",
              "asan-build": "asan-clang-o1-g1-v4"}

    def test_main_trims_only_caches_whose_saver_builds_everything(self):
        for path in sorted((ROOT / ".github/workflows").glob("*.yml")):
            for name, job in workflow(path.name)["jobs"].items():
                trims = [step for step in job.get("steps", [])
                         if "ccache_delta.py trim" in step.get("run", "")]
                with self.subTest(workflow=path.name, job=name):
                    expected = (path.name, name) in self.TRIM_JOBS
                    self.assertEqual(len(trims), 1 if expected else 0)
        for (source, name), readers in self.TRIM_JOBS.items():
            with self.subTest(workflow=source, job=name):
                job = workflow(source)["jobs"][name]
                steps = job["steps"]
                names = [step.get("name") for step in steps]
                trim = next(step for step in steps if step.get("name") == self.TRIM)
                snapshot = next(step for step in steps
                                if step.get("name") == "Snapshot main's compiler cache")
                save = steps[names.index(trim["name"]) + 1]
                self.assertTrue(save["uses"].startswith("actions/cache/save@"))
                self.assertEqual(save["with"]["path"], ".ccache")
                build = next(i for i, step in enumerate(steps)
                             if "--build" in step.get("run", ""))
                self.assertNotIn("if", snapshot)
                self.assertLess(names.index(snapshot["name"]), build)
                self.assertGreater(names.index(trim["name"]), build)
                snapshot_file = re.search(r'"\$RUNNER_TEMP/[\w.-]+"', snapshot["run"])[0]
                self.assertIn(f"trim .ccache {snapshot_file}", trim["run"])
                self.assertIn("ccache -c", trim["run"])
                # The trim runs exactly when the save after it runs.
                for event, ref, trims in (
                        ("pull_request", "refs/pull/1/merge", False),
                        ("push", "refs/heads/main", True),
                        ("workflow_dispatch", "refs/heads/feature", False)):
                    context = CacheBudgetTest.Run({"github.event_name": event,
                                                   "github.ref": ref,
                                                   "matrix.shard": "core-cpp"})
                    runs = expression(job.get("if", "true"), context)
                    self.assertEqual(bool(runs and expression(trim["if"], context)), trims)
                    self.assertEqual(bool(runs and expression(save["if"], context)), trims)
                # asan-build is a single producer job (no shard matrix).
                # Every restore of this family is the saver's or a listed reader's.
                marker = f"ccache-{self.FAMILY[name]}" if name not in (
                    "build", "build-macos-x64", "windows") else self.FAMILY[name]
                users = set()
                for path in sorted((ROOT / ".github/workflows").glob("*.yml")):
                    for other, job in workflow(path.name)["jobs"].items():
                        if any(marker in step.get("with", {}).get("key", "")
                               for step in job.get("steps", [])):
                            users.add((path.name, other))
                self.assertEqual(users, readers | {(source, name)})
                if name == "tsan":
                    def commands(step):
                        return [line for line in self.step(*step)["run"].splitlines()
                                if not line.lstrip().startswith("#")]
                    self.assertEqual(
                        commands(("tsan", "Build with -fsanitize=thread")),
                        commands(("san-pr-tsan",
                                  "Build tsan_threaded targets under TSan (JIT on)")))
        build_run = self.step("build", "Configure and build")["run"]
        self.assertIn("macosx_11_0_arm64) ccache_maxsize=700M", build_run)
        intel_run = self.step("build-macos-x64", "Configure and build")["run"]
        self.assertIn("CCACHE_MAXSIZE=700M", intel_run)

    def cache_step(self, steps, name):
        return next(step for step in steps if step.get("name") == name)

    def test_oracle_objects_have_their_own_cache_that_the_seed_fills(self):
        restore = self.cache_step(self.jobs["oracle"]["steps"],
                                  "Restore the oracle compiler cache")
        build = self.cache_step(self.jobs["build"]["steps"],
                                "Restore the compiler cache")
        seed_steps = workflow("clang-ccache-seed.yml")["jobs"]["seed"]["steps"]
        seed = self.cache_step(seed_steps, "Restore the oracle compiler cache")
        seed_rel = self.cache_step(seed_steps, "Restore the PR compiler cache")
        # The path is part of the cache version, so the seed and the job
        # must name the same directory, and it must not be build-rel's.
        self.assertEqual(restore["with"]["path"], seed["with"]["path"])
        self.assertNotEqual(restore["with"]["path"], build["with"]["path"])
        self.assertEqual(seed_rel["with"]["path"], build["with"]["path"])
        pr = {"github.event_name": "pull_request"}
        push = {"github.event_name": "push"}

        render = self.render

        # The PR key of the job is the key that the seed saves.
        self.assertEqual(render(restore["with"]["key"], pr),
                         render(seed["with"]["key"], pr))
        prefixes = [render(item["with"]["restore-keys"], context)
                    for item in (restore, build) for context in (pr, push)]
        for oracle in prefixes[:2]:
            for rel in prefixes[2:]:
                self.assertFalse(oracle.startswith(rel) or rel.startswith(oracle),
                                 (oracle, rel))
        self.assertEqual(render(seed_rel["with"]["key"], pr),
                         render(build["with"]["key"], pr))

    def scope(self, paths, main_diff=(), gh_fails=False,
              jobs="build (manylinux_2_28_x86_64)|developer-switch tests|portable browser compiler",
              artifacts="runtime-linux-x86_64 r-oracle-cli-linux-x86_64 browser-compilers"):
        """Run the classifier with git and gh replaced by fixtures.

        The fixture main run 101 at main-sha differs from the PR by main_diff.
        """
        script = self.jobs["changes"]["steps"][1]["run"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "git").write_text(
                '#!/usr/bin/env bash\ncase "$1" in\n'
                'fetch) ;;\n'
                'diff) if [ "$4" = fixture-base ]; then printf "%s" "$TEST_CHANGED_PATHS";'
                ' else printf "%s" "$TEST_MAIN_DIFF"; fi ;;\n'
                '*) exit 90 ;;\nesac\n')
            # gh prints what its --jq filter would select.
            (root / "gh").write_text(
                '#!/usr/bin/env bash\n[ -z "$TEST_GH_FAILS" ] || exit 1\ncase "$2" in\n'
                '*/workflows/wheels.yml/runs*) echo "101 main-sha" ;;\n'
                '*/runs/101/jobs*) echo "$TEST_JOBS" ;;\n'
                '*/runs/101/artifacts*) echo "$TEST_ARTIFACTS" ;;\n'
                '*) exit 91 ;;\nesac\n')
            for tool in ("git", "gh"):
                (root / tool).chmod(0o755)
            output = root / "output"
            env = dict(os.environ, PATH=tmp + os.pathsep + os.environ["PATH"],
                       GITHUB_EVENT_NAME="pull_request", BASE_SHA="fixture-base",
                       GITHUB_REPOSITORY="owner/repo",
                       RUNNER_TEMP=tmp, GITHUB_OUTPUT=str(output),
                       TEST_CHANGED_PATHS="".join(path + "\n" for path in paths),
                       TEST_MAIN_DIFF="".join(path + "\n" for path in main_diff),
                       TEST_GH_FAILS="1" if gh_fails else "",
                       TEST_JOBS=jobs, TEST_ARTIFACTS=artifacts)
            result = subprocess.run([self.bash, "-e", "-o", "pipefail", "-c", script],
                                    env=env, cwd=tmp, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            return dict(line.split("=", 1) for line in output.read_text().split())

    def test_changed_files_select_the_correct_validation_path(self):
        # (paths, heavy, mac_replay, san_pr)
        cases = [
            ([], "false", "false", "false"),
            (["AGENTS.md", "README.md", "docs/design.md"], "false", "false", "false"),
            (["notes/performance/results.json", "notes/probe.patch"], "false", "false", "false"),
            (["docs/internal/archive/plans/plan.md", "web/index.html"], "false", "false", "false"),
            (["web/index.html", "web/group_plots.mjs"], "false", "false", "false"),
            (["tools/hillclimb/scorecard.py", "docs/hill-climbing.md",
              "tests/test_hillclimb.py"], "false", "false", "false"),
            (["tests/test_hillclimb_scorecard.py"], "false", "false", "false"),
            (["runtime/src/executor.cpp"], "true", "true", "true"),
            (["libs/veclift/src/emit_x64.cpp"], "true", "true", "true"),
            (["tools/stdlib_emit/density_points.py"], "true", "false", "true"),
            (["compiler/ocaml/portable_mir.ml"], "true", "true", "true"),
            (["r/inst/js/stanc.js"], "true", "false", "false"),
            (["r/R/fit.R", "tests/fixtures/example.stan"], "true", "false", "false"),
            (["tests/fixtures/example.stan"], "true", "false", "false"),
            (["docs/internal/artifacts/corpus-refs.json.gz"], "true", "true", "false"),
            ([".github/workflows/wheels.yml"], "true", "true", "true"),
            (["README.md", "unknown/new-file"], "true", "false", "false"),
            (["python/stanli/__init__.py", "tests/test_python.py"], "true", "false", "false"),
            (["output/corpus-performance/benchmark-summary.tsv",
              "output/corpus-performance-vectorized/combined.json",
              "python/README.md", "tests/test_bench_select.py",
              "tools/publish_corpus_bench.py"], "false", "false", "false"),
            (["output/other/file.json"], "true", "false", "false"),
            (["tools/bench_select.py"], "true", "false", "false"),
            (["tests/test_check_protocol.py"], "false", "false", "false"),
        ]
        # Every path that can change a value of the macOS arm64 replay, or
        # the replay itself.
        for path in ("runtime/include/stanli/capi.h", "compiler/native/dune",
                     "CMakeLists.txt", "cmake/StanliEmbed.cmake",
                     "deps/pins.env", "deps/fetch.sh",
                     "tools/stanc_embed/install_overlay.sh",
                     "tools/stanli_check.cpp", "tools/stanc_process.cpp",
                     "tools/json_value.hpp",
                     "tests/cross_path.hpp",
                     "tests/env_helpers.hpp", "runtime/src/tbb_stub.cpp",
                     "tools/verify_refs.py", "tools/numerical_gates.py",
                     "tools/corpus_inventory.py",
                     "tools/check_status.py", "tools/toolchain.py",
                     "tools/gen_fixtures.py", "tools/hp/metrics.py",
                     "tests/ulp_ledger.json",
                     ".github/macos/build-ocaml-zstd.sh",
                     ".github/actions/stanc-embed/action.yml",
                     ".github/workflows/wheels.yml", "tools/dev_setup.sh",
                     "harnesses/conformance/build_stanc.sh"):
            san_pr = "true" if (path.startswith(("runtime/", "libs/",
                                                 "compiler/", "cmake/",
                                                 "tools/stdlib_emit/"))
                                or path in ("CMakeLists.txt",
                                            "deps/pins.env",
                                            ".github/workflows/wheels.yml")) else "false"
            cases.append(([path], "true", "true", san_pr))
        # The replay reads every local corpus as well as posteriordb, and
        # only some of their references store the hashes of their inputs.
        sys.path.insert(0, str(ROOT / "tools"))
        from corpus_inventory import LOCAL_COLLECTIONS
        for collection in LOCAL_COLLECTIONS + ("educational", "regressions"):
            cases.append(([f"tests/{collection}/model.stan"], "true", "true", "false"))
        def wants_cran(path):
            return (path.startswith(("tools/cran/", "r/")) or
                    path in ("tools/build_cran_tarball.py", "deps/pins.env",
                             "deps/fetch.sh", "cmake/StanliSources.cmake",
                             "CMakeLists.txt",
                             ".github/workflows/wheels.yml") or
                    (path.startswith("runtime/kernels/ode") and
                     path.endswith(".cpp")))
        for paths, heavy, mac_replay, san_pr in cases:
            r_changed = "true" if any(p.startswith("r/") for p in paths) else "false"
            cran_check = "true" if any(wants_cran(p) for p in paths) else "false"
            with self.subTest(paths=paths):
                self.assertEqual(self.scope(paths, main_diff=paths),
                                 {"heavy": heavy, "artifact_run": "",
                                  "mac_replay": mac_replay,
                                  "san_pr": san_pr,
                                  "r_changed": r_changed,
                                  "cran_check": cran_check})

    def test_r_only_changes_reuse_a_matching_main_run(self):
        reuse = {"heavy": "false", "artifact_run": "101",
                 "mac_replay": "false", "san_pr": "false", "r_changed": "true",
                 "cran_check": "true"}
        full = {"heavy": "true", "artifact_run": "",
                "mac_replay": "false", "san_pr": "false", "r_changed": "true",
                "cran_check": "true"}
        for paths in (["r/R/fit.R"], ["r/R/fit.R", "README.md", "r/tests/t.R"]):
            with self.subTest(paths=paths):
                self.assertEqual(self.scope(paths, main_diff=paths + ["docs/x.md"]),
                                 reuse)
        for name, kwargs in {
            "main differs outside r/": {"main_diff": ["r/R/fit.R", "runtime/src/a.cpp"]},
            "main differs in the bundled compiler": {"main_diff": ["r/inst/js/stanc.js"]},
            "lookup fails": {"gh_fails": True},
            "main build failed": {"jobs": "developer-switch tests|portable browser compiler"},
            "main differential tests failed": {"jobs": "build (manylinux_2_28_x86_64)|portable browser compiler"},
            "main compiler failed": {"jobs": "build (manylinux_2_28_x86_64)|developer-switch tests"},
            "artifact expired": {"artifacts": "runtime-linux-x86_64 browser-compilers"},
        }.items():
            with self.subTest(name):
                kwargs.setdefault("main_diff", ["r/R/fit.R"])
                self.assertEqual(self.scope(["r/R/fit.R"], **kwargs), full)

    def test_r_tests_run_on_main_artifacts_or_a_fresh_build(self):
        guard = self.jobs["r-tests"]["if"]
        for artifact_run, build, ref, expected in (
                ("101", "skipped", "refs/heads/main", True),
                ("", "skipped", "refs/heads/main", False),
                ("", "success", "refs/heads/main", True),
                ("", "failure", "refs/heads/main", False),
                ("", "success", "refs/tags/v1.0.0", False),
                ("101", "skipped", "refs/tags/v1.0.0", False)):
            with self.subTest(artifact_run=artifact_run, build=build, ref=ref):
                self.assertEqual(expression(guard, {
                    "github.ref": ref,
                    "needs.changes.outputs.artifact_run": artifact_run,
                    "needs.build.result": build,
                    "needs.browser-compiler.result": build}), expected)

    def gate(self, heavy, results, artifact_run="", mac_replay="false",
             san_pr="false", cran_check="false", probe_hit="false"):
        job = self.jobs["pr-gate"]
        # Every dependency belongs to this required status, including Windows,
        # R, and producer parity; a failed prerequisite still schedules it.
        self.assertEqual(set(job["needs"]), set(results))
        self.assertIn("always()", job["if"])
        step = job["steps"][0]
        context = {"needs.changes.outputs.heavy": heavy,
                   "needs.changes.outputs.artifact_run": artifact_run,
                   "needs.changes.outputs.mac_replay": mac_replay,
                   "needs.changes.outputs.san_pr": san_pr,
                   "needs.changes.outputs.cran_check": cran_check,
                   "needs.embed-probe.outputs.hit": probe_hit}
        context.update({"needs." + key + ".result": value
                        for key, value in results.items()})
        env = dict(os.environ)
        env.update({name: expression(value, context) for name, value in step["env"].items()})
        return subprocess.run([self.bash, "-e", "-o", "pipefail", "-c", step["run"]],
                              env=env, capture_output=True).returncode

    def test_required_gate_fails_closed(self):
        for heavy in ("true", "false"):
            expected = {"changes": "success", "static_checks": "success",
                        "build": "success" if heavy == "true" else "skipped",
                        "oracle": "success" if heavy == "true" else "skipped",
                        "mac-replay": "skipped", "san-pr-asan": "skipped",
                        "san-pr-tsan": "skipped",
                        "windows": "success" if heavy == "true" else "skipped",
                        "browser-compiler": "success" if heavy == "true" else "skipped",
                        "wasm": "success" if heavy == "true" else "skipped",
                        "r-tests": "success" if heavy == "true" else "skipped",
                        "cran-check": "skipped",
                        "stanc-embed-windows": "success" if heavy == "true" else "skipped",
                        "embed-probe": "success" if heavy == "true" else "skipped"}
            self.assertEqual(self.gate(heavy, expected), 0)
            for job in expected:
                for result in ("success", "failure", "cancelled", "skipped", ""):
                    if result == expected[job]:
                        continue
                    with self.subTest(heavy=heavy, job=job, result=result):
                        self.assertNotEqual(self.gate(heavy, dict(expected, **{job: result})), 0)
            for invalid_scope in ("", "unknown"):
                self.assertNotEqual(self.gate(invalid_scope, expected), 0)

    def test_required_gate_accepts_a_cached_windows_compiler(self):
        heavy = {"changes": "success", "static_checks": "success",
                 "build": "success", "oracle": "success",
                 "mac-replay": "skipped", "san-pr-asan": "skipped",
                 "san-pr-tsan": "skipped", "windows": "success",
                 "browser-compiler": "success", "wasm": "success",
                 "r-tests": "success", "cran-check": "skipped",
                 "stanc-embed-windows": "skipped", "embed-probe": "success"}
        self.assertEqual(self.gate("true", heavy, probe_hit="true"), 0)
        for hit in ("false", ""):
            self.assertNotEqual(self.gate("true", heavy, probe_hit=hit), 0)
        for result in ("failure", "cancelled", "skipped", ""):
            with self.subTest(result=result):
                self.assertNotEqual(self.gate(
                    "true", dict(heavy, **{"embed-probe": result}),
                    probe_hit="true"), 0)
        for result in ("failure", "cancelled", ""):
            with self.subTest(embed=result):
                self.assertNotEqual(self.gate(
                    "true", dict(heavy, **{"stanc-embed-windows": result}),
                    probe_hit="true"), 0)

    def test_required_gate_needs_the_mac_replay_when_it_was_selected(self):
        heavy = {"changes": "success", "static_checks": "success",
                 "build": "success", "oracle": "success",
                 "mac-replay": "success", "san-pr-asan": "skipped",
                 "san-pr-tsan": "skipped",
                 "windows": "success",
                 "browser-compiler": "success", "wasm": "success",
                 "r-tests": "success", "cran-check": "skipped",
                 "stanc-embed-windows": "success", "embed-probe": "success"}
        self.assertEqual(self.gate("true", heavy, mac_replay="true"), 0)
        for result in ("failure", "cancelled", "skipped", ""):
            with self.subTest(result=result):
                self.assertNotEqual(self.gate(
                    "true", dict(heavy, **{"mac-replay": result}),
                    mac_replay="true"), 0)
        # A replay that ran although nothing selected it, a scope that
        # claims a replay without the full build, or no answer at all.
        self.assertNotEqual(self.gate("true", heavy, mac_replay="false"), 0)
        for invalid in ("", "unknown"):
            self.assertNotEqual(self.gate("true", heavy, mac_replay=invalid), 0)
        docs = dict({name: "skipped" for name in heavy},
                    changes="success", static_checks="success")
        self.assertNotEqual(self.gate("false", docs, mac_replay="true"), 0)

    def test_required_gate_needs_san_pr_when_selected(self):
        heavy = {"changes": "success", "static_checks": "success",
                 "build": "success", "oracle": "success",
                 "mac-replay": "skipped", "san-pr-asan": "success",
                 "san-pr-tsan": "success",
                 "windows": "success",
                 "browser-compiler": "success", "wasm": "success",
                 "r-tests": "success", "cran-check": "skipped",
                 "stanc-embed-windows": "success", "embed-probe": "success"}
        self.assertEqual(self.gate("true", heavy, san_pr="true"), 0)
        for leg in ("san-pr-asan", "san-pr-tsan"):
            for result in ("failure", "cancelled", "skipped", ""):
                with self.subTest(leg=leg, result=result):
                    self.assertNotEqual(self.gate(
                        "true", dict(heavy, **{leg: result}),
                        san_pr="true"), 0)
        self.assertNotEqual(self.gate("true", heavy, san_pr="false"), 0)
        for invalid in ("", "unknown"):
            self.assertNotEqual(self.gate("true", heavy, san_pr=invalid), 0)
        docs = dict({name: "skipped" for name in heavy},
                    changes="success", static_checks="success")
        self.assertNotEqual(self.gate("false", docs, san_pr="true"), 0)

    def test_required_gate_needs_cran_check_when_selected(self):
        heavy = {"changes": "success", "static_checks": "success",
                 "build": "success", "oracle": "success",
                 "mac-replay": "skipped", "san-pr-asan": "skipped",
                 "san-pr-tsan": "skipped", "windows": "success",
                 "browser-compiler": "success", "wasm": "success",
                 "r-tests": "success", "cran-check": "success",
                 "stanc-embed-windows": "success", "embed-probe": "success"}
        self.assertEqual(self.gate("true", heavy, cran_check="true"), 0)
        for result in ("failure", "cancelled", "skipped", ""):
            with self.subTest(result=result):
                self.assertNotEqual(self.gate(
                    "true", dict(heavy, **{"cran-check": result}),
                    cran_check="true"), 0)
        self.assertNotEqual(self.gate("true", heavy, cran_check="false"), 0)
        for invalid in ("", "unknown"):
            self.assertNotEqual(self.gate("true", heavy, cran_check=invalid), 0)
        # R-only PRs select cran_check without a heavy build.
        r_only = dict({name: "skipped" for name in heavy},
                      changes="success", static_checks="success",
                      **{"r-tests": "success", "cran-check": "success"})
        self.assertEqual(self.gate("false", r_only, "101", cran_check="true"), 0)
        for result in ("failure", "cancelled", "skipped", ""):
            with self.subTest(r_only_result=result):
                self.assertNotEqual(self.gate(
                    "false", dict(r_only, **{"cran-check": result}), "101",
                    cran_check="true"), 0)

    def test_mac_replay_runs_on_selected_pull_requests_only(self):
        job = self.jobs["mac-replay"]
        self.assertIn("changes", job["needs"])
        for event in ("pull_request", "push", "workflow_dispatch"):
            for selected in ("true", "false"):
                with self.subTest(event=event, selected=selected):
                    self.assertEqual(
                        enabled(job, event, mac_replay=selected),
                        event == "pull_request" and selected == "true")
        build_leg = json.loads(re.search(
            r"\|\| '(\[.*?\])'", self.jobs["build"]["strategy"]["matrix"]["include"])[1])
        arm64 = next(leg for leg in build_leg if leg["plat"] == "macosx_11_0_arm64")
        self.assertEqual(job["runs-on"], arm64["os"])
        self.assertEqual(job["env"]["MACOSX_DEPLOYMENT_TARGET"], arm64["macos_target"])
        replay = self.step("mac-replay", "Corpus verification against CmdStan references")
        self.assertIn("python3 tools/verify_refs.py deps/posteriordb \\\n"
                      "  --check build-rel/stanli_check --jobs 4",
                      self.step("build", "Corpus verification against CmdStan references")["run"])
        self.assertEqual(replay["run"].strip(),
                         "python3 tools/verify_refs.py deps/posteriordb "
                         "--check build-rel/stanli_check --jobs 4")
        # main's arm64 cache is read and never written; see
        # test_pull_requests_save_only_compiler_cache_deltas.
        restore = self.cache_step(job["steps"], "Restore the compiler cache")
        self.assertTrue(restore["uses"].startswith("actions/cache/restore@"))
        build = self.cache_step(self.jobs["build"]["steps"], "Restore the compiler cache")
        self.assertEqual(restore["with"]["path"], build["with"]["path"])
        render = self.render
        main_context = {"github.event_name": "push", "matrix.plat": "macosx_11_0_arm64"}
        pr_context = {"github.event_name": "pull_request"}
        for field in ("key", "restore-keys"):
            self.assertEqual(render(restore["with"][field], pr_context),
                             render(build["with"][field], main_context))
        self.assertIn("CCACHE_MAXSIZE=700M",
                      self.step("mac-replay", "Configure and build stanli_check")["run"])
        self.assertIn("stanli_tests_replay_numerics",
                      self.step("mac-replay", "Configure and build stanli_check")["run"])
        self.assertNotIn("stanli_tests_math_full",
                         self.step("mac-replay", "Configure and build stanli_check")["run"])
        arm64_fast = self.step("mac-replay", "ARM64 NEON FMA and ULP checks")["run"]
        self.assertIn("test_stanlir_program_conformance", arm64_fast)
        self.assertIn("test_block_math_ulp", arm64_fast)
        self.assertIn("ccache_maxsize=700M", self.step("build", "Configure and build")["run"])

    def test_intel_mac_installs_nothing_with_homebrew(self):
        # Homebrew has no Intel macOS bottles, so brew install builds from
        # source and the job runs into its timeout.
        def system_steps(job):
            return [step for step in self.jobs[job]["steps"]
                    if step.get("name", "").startswith("System packages")]

        build_steps = system_steps("build")
        intel_steps = system_steps("build-macos-x64")
        replay_steps = system_steps("mac-replay")
        self.assertEqual(len(replay_steps), 1)
        self.assertEqual(len(intel_steps), 1)
        self.assertGreaterEqual(len(build_steps), 1)
        for step in build_steps + intel_steps + replay_steps:
            with self.subTest(step=step["name"]):
                self.assertEqual(step.get("timeout-minutes"), "10")

        intel = intel_steps[0]["run"]
        self.assertNotIn("brew install", intel)
        self.assertIn("shasum -a 256 -c", intel)
        self.assertIn("GITHUB_PATH", intel)
        context = {"matrix.container": "", "matrix.plat": "macosx_11_0_arm64",
                   "github.event_name": "push"}
        arm_runs = [step["run"] for step in build_steps
                    if expression(step.get("if", "true"), context)]
        self.assertEqual(len(arm_runs), 1)
        self.assertIn("brew install ccache", arm_runs[0])

    def test_linux_builds_preserve_compiler_warnings(self):
        for job_name, step_name in (
                ("build", "Configure and build"),
                ("asan-build", "Build with -fsanitize=address,signed-integer-overflow")):
            with self.subTest(job=job_name):
                run = self.step(job_name, step_name)["run"]
                self.assertIn("/usr/bin/time -v -o /tmp/time.out", run)
                self.assertNotIn("2>/tmp/build.err", run)

    def test_fuzz_nightly_enables_domain_rejection_parity(self):
        fuzz_path = ROOT / ".github/workflows/fuzz-nightly.yml"
        self.assertIn("--check-domain-rejection", fuzz_path.read_text())

    def test_fuzz_nightly_fetch_main_stanc_wiring(self):
        action = yaml.safe_load(
            (ROOT / ".github/actions/fetch-main-stanc/action.yml").read_text())
        fuzz = yaml.safe_load(
            (ROOT / ".github/workflows/fuzz-nightly.yml").read_text())
        declared_outputs = set(action.get("outputs", {}))
        self.assertIn("run-id", declared_outputs)
        self.assertIn("require-artifact", action.get("inputs", {}))
        lookup_run = action["runs"]["steps"][0]["run"]
        self.assertIn("--limit 15", lookup_run)
        self.assertIn("select(.expired | not)", lookup_run)
        self.assertIn("stanc-linux-x86_64", lookup_run)
        self.assertIn("$REQUIRE_ARTIFACT", lookup_run)
        steps = fuzz["jobs"]["stanlir-diff-fuzz"]["steps"]
        fetch_step = next(
            s for s in steps
            if s.get("uses") == "./.github/actions/fetch-main-stanc")
        self.assertEqual(fetch_step.get("id"), "wheels")
        self.assertEqual(
            fetch_step.get("with", {}).get("require-artifact"),
            "browser-compilers")
        dl_step = next(
            s for s in steps
            if s.get("uses") == "actions/download-artifact@v4"
            and s.get("with", {}).get("name") == "browser-compilers")
        run_id_expr = dl_step["with"]["run-id"]
        refs = re.findall(r"steps\.wheels\.outputs\.([\w-]+)", run_id_expr)
        self.assertTrue(refs, f"expected steps.wheels.outputs.* in {run_id_expr}")
        for name in refs:
            self.assertIn(name, declared_outputs)

    def test_required_gate_for_r_only_needs_the_r_tests(self):
        expected = {"changes": "success", "static_checks": "success",
                    "build": "skipped", "oracle": "skipped",
                    "mac-replay": "skipped", "san-pr-asan": "skipped",
                    "san-pr-tsan": "skipped",
                    "windows": "skipped",
                    "browser-compiler": "skipped", "wasm": "skipped",
                    "r-tests": "success", "cran-check": "skipped",
                    "stanc-embed-windows": "skipped", "embed-probe": "skipped"}
        self.assertEqual(self.gate("false", expected, "101"), 0)
        self.assertNotEqual(self.gate("true", expected, "101"), 0)
        for job in expected:
            for result in ("success", "failure", "cancelled", "skipped", ""):
                if result == expected[job]:
                    continue
                with self.subTest(job=job, result=result):
                    self.assertNotEqual(
                        self.gate("false", dict(expected, **{job: result}), "101"), 0)


class CacheBudgetTest(unittest.TestCase):
    """Only main saves the large caches. GitHub stores a cache under the ref
    of the run that saved it, and an entry under a branch or tag ref is
    readable only by later runs on that same ref."""

    # Compiler caches and toolchain downloads. Most entries are 50 MB to
    # 1.3 GB, and a branch run that misses saves a new one.
    LARGE = ("ccache-", "emsdk-", "stanc-toolchain-",
             "stanc-dune-", "windows-opam-", "windows-embed-v",
             "windows-dev-ccache-", "conformance-deps-")
    NOT_MAIN = (("workflow_dispatch", "refs/heads/feature"),
                ("push", "refs/tags/v1.0.0"))

    class Run(dict):
        """Every step succeeded and every cache missed."""

        def __missing__(self, key):
            if re.fullmatch(r"steps\.[\w-]+\.outputs\.cache-hit", key):
                return "false"
            if re.fullmatch(r"steps\.[\w-]+\.outcome", key):
                return "success"
            if re.fullmatch(r"needs\.[\w-]+\.result", key):
                return "success"
            if re.fullmatch(r"(?:steps|needs)\.[\w.-]+|matrix\.[\w-]+", key):
                return ""
            raise KeyError(key)

    def step_lists(self):
        """(source, job name, job, steps) for each workflow job and each
        composite action."""
        for path in sorted((ROOT / ".github/workflows").glob("*.yml")):
            for name, job in workflow(path.name)["jobs"].items():
                yield path.name, name, job, job.get("steps", [])
        for path in sorted((ROOT / ".github/actions").glob("*/action.yml")):
            action = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
            yield path.parent.name, "composite", {}, action["runs"].get("steps", [])

    def callers(self, action, name):
        """Every value that a workflow passes to input `name` of `action`."""
        for path in sorted((ROOT / ".github/workflows").glob("*.yml")):
            for job in workflow(path.name)["jobs"].values():
                for step in job.get("steps", []):
                    if step.get("uses") == f"./.github/actions/{action}":
                        yield step["with"][name]

    def literal_keys(self, key, steps, jobs, source):
        """Follow a key through inputs and outputs to its literal text."""
        match = re.fullmatch(r"\$\{\{ *inputs\.([\w-]+) *\}\}", key.strip())
        if match:
            return [self.literal_key(value, [], {})
                    for value in self.callers(source, match[1])]
        return [self.literal_key(key, steps, jobs)]

    def literal_key(self, key, steps, jobs):
        """Follow a key through step and job outputs to its literal text."""
        key = " ".join(key.split())
        for _ in range(4):
            match = re.match(r"\$\{\{ *(steps|needs)\.([\w-]+)\.outputs\.([\w-]+) *\}\}",
                             key)
            if not match:
                return key
            kind, owner, output = match.groups()
            rest = key[match.end():]
            if kind == "needs":
                job = jobs[owner]
                key = " ".join(job["outputs"][output].split()) + rest
                steps = job["steps"]
                continue
            step = next(step for step in steps if step.get("id") == owner)
            if output == "cache-primary-key":
                key = " ".join(step["with"]["key"].split()) + rest
                continue
            written = re.search(rf'echo "{re.escape(output)}=([^"]*)"', step.get("run", ""))
            self.assertIsNotNone(written, (owner, output))
            key = written[1] + rest
        return key

    def test_only_main_saves_large_caches(self):
        for source, name, job, steps in self.step_lists():
            jobs = workflow(source)["jobs"] if source.endswith(".yml") else {}
            for step in steps:
                uses = step.get("uses", "")
                trims = "ccache_delta.py trim" in step.get("run", "")
                if not (uses.startswith("actions/cache@")
                        or uses.startswith("actions/cache/save@") or trims):
                    continue
                with self.subTest(source=source, job=name, step=step.get("name")):
                    if not trims:
                        if step["with"]["path"].endswith("-delta"):
                            continue
                        keys = self.literal_keys(step["with"]["key"], steps, jobs, source)
                        self.assertTrue(keys)
                        for key in keys:
                            self.assertFalse(key.startswith("${{"), key)
                        if not any(key.startswith(self.LARGE)
                                   and not key.startswith("ccache-delta-")
                                   for key in keys):
                            continue
                        # A combined step saves on every ref that runs it.
                        self.assertFalse(uses.startswith("actions/cache@"), keys)
                    guards = step.get("if", "") + job.get("if", "")
                    self.assertIn("github.ref == 'refs/heads/main'", guards)
                    for event, ref in self.NOT_MAIN:
                        run = self.Run({"github.event_name": event, "github.ref": ref})
                        runs = (expression(job.get("if", "true"), run)
                                and expression(step.get("if", "true"), run))
                        self.assertFalse(runs, (event, ref))

    def test_pull_requests_still_save_the_compiler_toolchains(self):
        action = yaml.load((ROOT / ".github/actions/stanc-embed/action.yml").read_text(),
                           Loader=yaml.BaseLoader)
        steps = action["runs"]["steps"] + workflow("wheels.yml")["jobs"][
            "stanc-embed-windows"]["steps"]
        pr = self.Run({"github.event_name": "pull_request",
                       "github.ref": "refs/pull/1/merge",
                       "steps.stanc-toolchain.outputs.os": "Linux"})
        saves = [step for step in steps
                 if step.get("uses", "").startswith("actions/cache/save@")]
        self.assertEqual(len(saves), 5)
        for step in saves:
            with self.subTest(step=step["name"]):
                self.assertTrue(expression(step.get("if", "true"), pr))

    DROP = "./.github/actions/drop-superseded-caches"
    # Families whose main entry changes with pushes and whose readers also
    # restore by prefix. Each job that saves one deletes the entries that its
    # save supersedes (keeping entries another job read after the new save).
    DROPPED = ("ccache-", "windows-dev-ccache-")

    def test_main_deletes_the_entries_that_its_save_supersedes(self):
        covered = 0
        for source, name, job, steps in self.step_lists():
            if not source.endswith(".yml"):
                continue
            top = workflow(source)
            jobs = top["jobs"]
            for index, step in enumerate(steps):
                uses = step.get("uses", "")
                with self.subTest(source=source, job=name, step=step.get("name")):
                    if uses == self.DROP:
                        save = steps[index - 1]
                        self.assertTrue(save.get("uses", "").startswith("actions/cache/save@"))
                        self.assertEqual(step["with"]["key"], save["with"]["key"])
                        for key in self.literal_keys(save["with"]["key"], steps, jobs, source):
                            self.assertTrue(key.startswith(self.DROPPED), key)
                        restore = re.match(r"\$\{\{ steps\.([\w-]+)\.outputs\.cache-primary-key",
                                           save["with"]["key"])[1]
                        restore = next(item for item in steps if item.get("id") == restore)
                        self.assertIn("restore-keys", restore["with"])
                        self.assertEqual(step["if"],
                                         f"!cancelled() && steps.{save['id']}.outcome == 'success'")
                        # A job permissions block replaces the workflow's.
                        permissions = job.get("permissions", {})
                        self.assertEqual(permissions.get("actions"), "write")
                        for scope, level in top.get("permissions", {}).items():
                            if scope != "actions":
                                self.assertEqual(permissions.get(scope), level, scope)
                        continue
                    if not uses.startswith("actions/cache/save@"):
                        continue
                    if step["with"]["path"].endswith("-delta") or "-partial-" in step["with"]["key"]:
                        continue
                    keys = self.literal_keys(step["with"]["key"], steps, jobs, source)
                    if not all(key.startswith(self.DROPPED)
                               and not key.startswith("ccache-delta-") for key in keys):
                        continue
                    covered += 1
                    self.assertIn("github.ref == 'refs/heads/main'",
                                  step.get("if", "") + job.get("if", ""))
                    following = steps[index + 1] if index + 1 < len(steps) else {}
                    self.assertEqual(following.get("uses"), self.DROP)
        self.assertEqual(covered, 14)

    def drop_script(self):
        action = yaml.load((ROOT / ".github/actions/drop-superseded-caches/action.yml")
                           .read_text(), Loader=yaml.BaseLoader)
        [step] = action["runs"]["steps"]
        self.assertEqual(step["if"], "github.ref == 'refs/heads/main'")
        self.assertTrue(step["uses"].startswith("actions/github-script@"))
        return step["with"]["script"]

    def test_the_pruner_and_the_jobs_share_the_family_rule(self):
        spec = importlib.util.spec_from_file_location("prune", ROOT / "tools/prune_caches.py")
        prune = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(prune)
        script = self.drop_script()
        self.assertIn(f"/{prune.PARTIAL.pattern}/", script)
        self.assertIn(f"/{prune.HASH.pattern}/", script)

    def test_a_save_deletes_only_older_entries_of_its_family_on_main(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node is not installed")
        h1, h2, h3 = "1" * 64, "2" * 64, "3" * 64
        main = "refs/heads/main"

        def entry(id, key, created, ref=main, version="v1", accessed=None):
            return {"id": id, "key": key, "ref": ref, "version": version,
                    "created_at": created, "last_accessed_at": accessed or created,
                    "size_in_bytes": id * 1000000}

        saved = f"ccache-asan-{h3}-{h2}"
        entries = [
            entry(1, saved, "2026-12-12T10:00:00Z"),
            # Superseded: an older hash, and a partial save of the old hash.
            entry(2, f"ccache-asan-{h3}-{h1}", "2026-12-12T08:00:00Z"),
            entry(3, f"ccache-asan-{h3}-{h1}-partial-19876543210-1", "2026-12-12T07:00:00Z"),
            entry(4, f"ccache-asan-{h3}-{h1}-partial-19876543210", "2026-12-12T07:00:00Z"),
            # Another version, another ref, a newer entry, another family.
            entry(5, f"ccache-asan-{h3}-{h1}", "2026-12-12T08:00:00Z", version="v2"),
            entry(6, f"ccache-asan-{h3}-{h1}", "2026-12-12T08:00:00Z",
                  ref="refs/pull/1/merge"),
            entry(7, f"ccache-asan-{h3}-{h3}", "2026-12-12T11:00:00Z"),
            entry(8, f"ccache-asan-{h1}-{h1}", "2026-12-12T08:00:00Z"),
            # Read after the new entry existed: another job still uses it.
            entry(9, f"ccache-asan-{h3}-{h3[:40]}", "2026-12-12T08:00:00Z",
                  accessed="2026-12-12T10:30:00Z"),
        ]
        harness = """
const entries = JSON.parse(process.env.ENTRIES);
const deleted = [];
const github = {
  paginate: async (method, params) => method(params),
  rest: {actions: {
    getActionsCacheList: (params) => entries.filter(
      (e) => e.key.startsWith(params.key) && e.ref === params.ref),
    deleteActionsCacheById: async (params) => { deleted.push(params.cache_id); },
  }},
};
const context = {repo: {owner: 'o', repo: 'r'}};
const core = {info: () => {}, warning: (m) => { throw new Error(m); }};
(async () => {
""" + self.drop_script() + """
})().then(() => console.log(JSON.stringify(deleted.sort((a, b) => a - b))),
          (error) => { console.error(error); process.exit(1); });
"""
        result = subprocess.run([node, "-e", harness], capture_output=True, text=True,
                                env=dict(os.environ, KEY=saved,
                                         ENTRIES=json.dumps(entries)))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), [2, 3, 4])

    def test_emscripten_installs_at_a_fixed_path_without_a_cache(self):
        for name in ("wasm", "wasm-webr"):
            with self.subTest(job=name):
                steps = workflow("wheels.yml")["jobs"][name]["steps"]
                uses = [step.get("uses", "") for step in steps]
                self.assertIn("./.github/actions/emsdk", uses)
                self.assertFalse(any("setup-emsdk" in item for item in uses))
                self.assertFalse(any(step.get("with", {}).get("key", "").startswith("emsdk-")
                                     for step in steps))
        action = (ROOT / ".github/actions/emsdk/action.yml").read_text()
        self.assertIn('dir="$HOME/emsdk"', action)

    def test_the_cmdstan_submodules_are_shallow(self):
        script = (ROOT / "harnesses/conformance/fetch_cmdstan.sh").read_text()
        self.assertIn("submodule update --init --recursive --force -q --depth 1", script)

    def test_prune_runs_often_enough_to_follow_a_long_main_run(self):
        prune = workflow("prune-caches.yml")
        self.assertEqual([item["cron"] for item in prune["on"]["schedule"]],
                         ["*/20 * * * *"])


class NetworkRetryTest(unittest.TestCase):
    retry = ROOT / "tools/with_retry.sh"

    def run_retry(self, fail_times, attempts="3"):
        with tempfile.TemporaryDirectory() as tmp:
            counter = Path(tmp) / "count"
            counter.write_text("0")
            script = Path(tmp) / "flaky.sh"
            script.write_text(
                'n=$(( $(cat "$1") + 1 )); echo $n > "$1"\n'
                '[ "$n" -gt "$2" ]\n')
            result = subprocess.run(
                ["bash", str(self.retry), "bash", str(script), str(counter),
                 str(fail_times)],
                env=dict(os.environ, RETRY_ATTEMPTS=attempts, RETRY_DELAY="0"),
                capture_output=True, text=True)
            return result.returncode, int(counter.read_text())

    def test_retries_until_the_command_succeeds(self):
        self.assertEqual(self.run_retry(2), (0, 3))

    def test_gives_up_after_the_last_attempt_with_its_status(self):
        self.assertEqual(self.run_retry(5), (1, 3))

    def test_does_not_rerun_a_command_that_passed(self):
        self.assertEqual(self.run_retry(0), (0, 1))

    def dockerfile_run(self):
        text = (ROOT / ".github/manylinux/Dockerfile").read_text()
        match = re.search(r"^RUN (.*?)(?<!\\)\n", text, re.S | re.M)
        return match[1].replace("\\\n", " ")

    def test_dnf_install_in_the_image_is_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "dnf"
            fake.write_text(
                '#!/usr/bin/env bash\necho "dnf $*" >> "$DNF_LOG"\n'
                'if [ "$1" = install ]; then\n'
                '  n=$(( $(cat "$DNF_COUNT" 2>/dev/null || echo 0) + 1 ))\n'
                '  echo $n > "$DNF_COUNT"\n'
                '  [ "$n" -gt "$DNF_FAILURES" ]\n'
                'fi\n')
            fake.chmod(0o755)
            for failures, expected in ((2, 0), (99, 1)):
                log, count = Path(tmp) / "log", Path(tmp) / "count"
                log.write_text("")
                count.write_text("0")
                with self.subTest(failures=failures):
                    script = self.dockerfile_run().replace(
                        "sleep $((attempt * 15))", "true").replace(
                        "rm -rf /var/cache/dnf", "true")
                    result = subprocess.run(
                        ["bash", "-c", script],
                        env=dict(os.environ, PATH=tmp + os.pathsep + os.environ["PATH"],
                                 DNF_LOG=str(log), DNF_COUNT=str(count),
                                 DNF_FAILURES=str(failures)),
                        capture_output=True, text=True)
                    self.assertEqual(result.returncode, expected, result.stderr)
                    self.assertIn("install -y epel-release", log.read_text())

    def test_every_git_network_call_is_retried(self):
        files = [ROOT / "deps/fetch.sh", ROOT / "tools/build_web.sh"] + sorted(
            (ROOT / ".github/workflows").glob("*.yml"))
        network = re.compile(r"git (clone|(-C \S+ )?fetch)\b")
        for path in files:
            for number, line in enumerate(path.read_text().splitlines(), 1):
                code = line.split("#")[0]
                if "--no-tags --depth=1 origin" in code:
                    continue
                if network.search(code):
                    with self.subTest(file=path.name, line=number):
                        self.assertIn("with_retry.sh", code)


class RunawayJobTest(unittest.TestCase):
    workflows = sorted((ROOT / ".github/workflows").glob("*.yml"))

    def test_every_job_has_a_timeout(self):
        for path in self.workflows:
            for name, job in workflow(path.name)["jobs"].items():
                if "uses" in job:
                    continue
                with self.subTest(workflow=path.name, job=name):
                    self.assertIn("timeout-minutes", job)

    def test_every_ctest_run_has_a_per_test_timeout(self):
        calls = 0
        for path in self.workflows:
            text = path.read_text().replace("\\\n", " ")
            for line in text.splitlines():
                match = re.search(r"(?:^|[\s;&|])ctest\s.*", line.split("#")[0])
                if match and "--test-dir" in match[0]:
                    calls += 1
                    with self.subTest(workflow=path.name, line=line.strip()):
                        self.assertRegex(match[0], r"--timeout \d+")
        self.assertGreaterEqual(calls, 5)


class SetupRetryTest(unittest.TestCase):
    def test_msys2_setup_runs_a_second_time_after_a_failure(self):
        uses = 0
        for path in sorted((ROOT / ".github/workflows").glob("*.yml")):
            for name, job in workflow(path.name)["jobs"].items():
                steps = job.get("steps", [])
                for index, step in enumerate(steps):
                    if not step.get("uses", "").startswith("msys2/setup-msys2@"):
                        continue
                    uses += 1
                    if step.get("id", "").endswith("-retry"):
                        continue
                    with self.subTest(workflow=path.name, job=name):
                        retry = steps[index + 1]
                        self.assertEqual(step["continue-on-error"], "true")
                        self.assertEqual(retry["uses"], step["uses"])
                        self.assertEqual(retry["with"], step["with"])
                        self.assertEqual(
                            retry["if"], "steps.%s.outcome == 'failure'" % step["id"])
        self.assertGreaterEqual(uses, 4)


class NpmPublishTest(unittest.TestCase):
    def publish(self, view_output, view_status):
        step = next(item for item in workflow("wheels.yml")["jobs"]["npm-publish"]["steps"]
                    if item.get("name") == "Publish")
        version = json.loads((ROOT / "js/package.json").read_text())["version"]
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "log"
            fake = Path(tmp) / "npm"
            fake.write_text(
                '#!/usr/bin/env bash\necho "npm $*" >> "$NPM_LOG"\n'
                'if [ "$1" = view ]; then\n'
                '  printf "%s" "$NPM_VIEW"; exit "$NPM_VIEW_STATUS"\n'
                'fi\n')
            fake.chmod(0o755)
            result = subprocess.run(
                ["bash", "-e", "-o", "pipefail", "-c", step["run"]],
                cwd=ROOT, capture_output=True, text=True,
                env=dict(os.environ, PATH=tmp + os.pathsep + os.environ["PATH"],
                         NPM_LOG=str(log), NPM_VIEW_STATUS=str(view_status),
                         NPM_VIEW=view_output.replace("VERSION", version)))
            return result.returncode, log.read_text() if log.exists() else ""

    def test_rerun_of_a_published_version_skips_publish(self):
        status, log = self.publish("VERSION", 0)
        self.assertEqual(status, 0)
        self.assertIn("npm view", log)
        self.assertNotIn("npm publish", log)

    def test_unpublished_version_is_published(self):
        status, log = self.publish("", 1)
        self.assertEqual(status, 0)
        self.assertIn("npm publish", log)


class ReleasePromotionTest(unittest.TestCase):
    sha = "0123456789abcdef0123456789abcdef01234567"
    v_jobs = [
        "static project checks",
        "build (macosx_11_0_arm64)",
        "build (macosx_10_15_x86_64)",
        "build (manylinux_2_28_x86_64)",
        "build (manylinux_2_28_aarch64)",
        "developer-switch tests",
        "win_amd64",
        "ctest under AddressSanitizer and UBSan signed overflow (core-cpp)",
        "ctest under AddressSanitizer and UBSan signed overflow (core-models)",
        "ctest under AddressSanitizer and UBSan signed overflow (stanc3-good-even)",
        "ctest under AddressSanitizer and UBSan signed overflow (stanc3-good-odd)",
        "ctest under AddressSanitizer and UBSan signed overflow (signatures)",
        "threaded tests under ThreadSanitizer",
        "runtime without stdio",
        "wasm (browser build)",
        "webR runtime",
        "portable browser compiler",
        "R package against the runtime",
        "R ecosystem (darwin-arm64)",
        "R ecosystem (windows-x86_64)",
    ]
    v_artifacts = [
        "wheel-macosx_11_0_arm64",
        "wheel-macosx_10_15_x86_64",
        "wheel-manylinux_2_28_x86_64",
        "wheel-manylinux_2_28_aarch64",
        "wheel-win_amd64",
        "runtime-emscripten-wasm32",
        "cli-darwin-arm64",
        "cli-darwin-x86_64",
        "cli-linux-x86_64",
        "cli-linux-aarch64",
        "cli-windows-x86_64",
        "wasm",
        "browser-compilers",
    ]
    npm_jobs = [
        "static project checks",
        "wasm (browser build)",
        "portable browser compiler",
    ]
    npm_artifacts = ["wasm", "browser-compilers"]
    r_jobs = [
        "static project checks",
        "R package against the runtime",
        "R ecosystem (darwin-arm64)",
        "R ecosystem (windows-x86_64)",
    ]

    @classmethod
    def setUpClass(cls):
        cls.jobs = workflow("wheels.yml")["jobs"]
        cls.bash = shutil.which("bash")

    def test_r_tags_trigger_the_workflow(self):
        self.assertIn("r-v*", workflow("wheels.yml")["on"]["push"]["tags"])

    def test_tags_run_only_release_promotion_and_publish_jobs(self):
        v_active = {"release-source", "npm-publish", "runtime-release", "publish",
                    "publish-cran-source"}
        npm_active = {"release-source", "npm-publish"}
        r_active = {"release-source", "r-release", "publish-cran-source"}
        for name, job in self.jobs.items():
            for ref, active in (("refs/tags/v1.0.0", v_active),
                                ("refs/tags/npm-v1.0.0", npm_active),
                                ("refs/tags/r-v1.0.0.1", r_active)):
                with self.subTest(job=name, ref=ref):
                    ctx = Context({
                        "github.event_name": "push",
                        "github.ref": ref,
                        "needs.changes.outputs.heavy": "true",
                        "needs.changes.outputs.artifact_run": "",
                        "needs.changes.outputs.mac_replay": "false",
                        "needs.changes.outputs.san_pr": "false",
                        "needs.changes.outputs.cran_check": "false",
                        "needs.build.result": "skipped",
                        "needs.browser-compiler.result": "skipped",
                        "needs.release-source.result": "success",
                    })
                    self.assertEqual(expression(job.get("if", "true"), ctx),
                                     name in active)

    def test_publish_cran_source_requires_matching_release_job(self):
        job = self.jobs["publish-cran-source"]
        self.assertEqual(job["needs"], ["runtime-release", "r-release"])
        self.assertEqual(job["permissions"], {"contents": "write"})
        self.assertEqual(job.get("concurrency"), {
            "group": "publish-cran-source",
            "cancel-in-progress": "false",
        })
        pub_steps = [s for s in job["steps"]
                     if s.get("name") == "Publish orphan cran-source branch"]
        self.assertEqual(len(pub_steps), 1)
        pub_run = pub_steps[0]["run"]
        self.assertIn("--force-with-lease=", pub_run)
        self.assertNotIn("git push --force ", pub_run)
        self.assertIn("package_version(", pub_run)
        cases = (
            ("push", "refs/tags/v1.0.0", "success", "skipped", True),
            ("push", "refs/tags/v1.0.0", "failure", "skipped", False),
            ("push", "refs/tags/v1.0.0", "cancelled", "skipped", False),
            ("push", "refs/tags/v1.0.0", "skipped", "success", False),
            ("push", "refs/tags/r-v1.0.0.1", "skipped", "success", True),
            ("push", "refs/tags/r-v1.0.0.1", "skipped", "failure", False),
            ("push", "refs/tags/r-v1.0.0.1", "skipped", "cancelled", False),
            ("push", "refs/tags/r-v1.0.0.1", "success", "skipped", False),
            ("push", "refs/tags/npm-v1.0.0", "skipped", "skipped", False),
            ("push", "refs/heads/main", "skipped", "skipped", False),
            ("pull_request", "refs/pull/1/merge", "skipped", "skipped", False),
            ("workflow_dispatch", "refs/heads/main", "skipped", "skipped", False),
        )
        for event, ref, rt_res, r_res, expected in cases:
            with self.subTest(event=event, ref=ref, rt=rt_res, r=r_res):
                ctx = Context({
                    "github.event_name": event,
                    "github.ref": ref,
                    "needs.runtime-release.result": rt_res,
                    "needs.r-release.result": r_res,
                })
                self.assertEqual(expression(job["if"], ctx), expected)

    def test_publishers_download_promoted_artifacts_with_actions_read(self):
        for name in ("publish", "runtime-release", "npm-publish"):
            job = self.jobs[name]
            with self.subTest(job=name):
                self.assertEqual(job["needs"], ["release-source"])
                self.assertEqual(job["permissions"]["actions"], "read")
                downloads = [s for s in job["steps"]
                             if s.get("uses", "").startswith("actions/download-artifact@")]
                self.assertGreaterEqual(len(downloads), 1)
                for step in downloads:
                    self.assertEqual(step["with"]["run-id"],
                                     "${{ needs.release-source.outputs.run_id }}")
                    self.assertEqual(step["with"]["github-token"],
                                     "${{ github.token }}")

    def test_required_job_and_artifact_names_match_wheels_workflow(self):
        # Prevent silent drift if a matrix entry, job name, or artifact name
        # changes in wheels.yml.
        build_legs = json.loads(re.search(
            r"\|\| '(\[.*?\])'", self.jobs["build"]["strategy"]["matrix"]["include"])[1])
        r_plat_legs = self.jobs["r-platform-tests"]["strategy"]["matrix"]["include"]
        actual_jobs = set()
        for key, job in self.jobs.items():
            name = job.get("name", key)
            if key == "build":
                for leg in build_legs:
                    actual_jobs.add(name.replace("${{ matrix.plat }}", leg["plat"]))
            elif key == "r-platform-tests":
                for leg in r_plat_legs:
                    actual_jobs.add(name.replace("${{ matrix.runtime }}", leg["runtime"]))
            elif key == "asan":
                for shard in job["strategy"]["matrix"]["shard"]:
                    actual_jobs.add(name.replace("${{ matrix.shard }}", shard))
            else:
                actual_jobs.add(name)

        actual_artifacts = set()
        for key, job in self.jobs.items():
            for step in job.get("steps", []):
                if step.get("uses", "").startswith("actions/upload-artifact@"):
                    aname = step["with"]["name"]
                    if key == "build":
                        for leg in build_legs:
                            actual_artifacts.add(
                                aname.replace("${{ matrix.plat }}", leg["plat"])
                                     .replace("${{ matrix.runtime }}", leg["runtime"])
                                     .replace("${{ matrix.cli }}", leg["cli"]))
                    elif key == "r-platform-tests":
                        for leg in r_plat_legs:
                            actual_artifacts.add(
                                aname.replace("${{ matrix.runtime }}", leg["runtime"]))
                    else:
                        actual_artifacts.add(aname)

        for name in self.v_jobs + self.r_jobs:
            self.assertIn(name, actual_jobs)
        for name in self.v_artifacts:
            self.assertIn(name, actual_artifacts)

    def run_locator(self, ref, sequence):
        """Run release-source's script against a scripted sequence of gh states.

        Each item in sequence is (runs_list, {run_id: jobs_list}, {run_id: artifacts_list}).
        """
        script = next(s["run"] for s in self.jobs["release-source"]["steps"]
                      if s.get("name") == "Find a green main wheels run for this commit")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_file = root / "state.json"
            state_file.write_text(json.dumps(sequence))
            poll_file = root / "poll.txt"
            poll_file.write_text("0")
            fake_gh = root / "gh"
            fake_gh.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, re, sys\n"
                "path = sys.argv[2]\n"
                "seq = json.load(open(os.environ['TEST_STATE']))\n"
                "idx = int(open(os.environ['TEST_POLL']).read())\n"
                "if '/workflows/wheels.yml/runs' in path:\n"
                "    step = seq[min(idx, len(seq) - 1)]\n"
                "    open(os.environ['TEST_POLL'], 'w').write(str(idx + 1))\n"
                "    print(json.dumps({'workflow_runs': step[0]}))\n"
                "else:\n"
                "    step = seq[min(max(idx - 1, 0), len(seq) - 1)]\n"
                "    m = re.search(r'/runs/(\\d+)/(jobs|artifacts)', path)\n"
                "    rid, kind = m.group(1), m.group(2)\n"
                "    if kind == 'jobs':\n"
                "        print(json.dumps({'jobs': step[1][rid]}))\n"
                "    else:\n"
                "        print(json.dumps({'artifacts': step[2][rid]}))\n"
            )
            fake_gh.chmod(0o755)
            output = root / "output"
            env = dict(os.environ,
                       PATH=tmp + os.pathsep + os.environ["PATH"],
                       GITHUB_REPOSITORY="owner/repo",
                       GITHUB_SHA=self.sha,
                       GITHUB_REF=ref,
                       GITHUB_OUTPUT=str(output),
                       POLL_INTERVAL_SECONDS="0",
                       MAX_WAIT_SECONDS="5",
                       TEST_STATE=str(state_file),
                       TEST_POLL=str(poll_file))
            res = subprocess.run([self.bash, "-e", "-o", "pipefail", "-c", script],
                                 env=env, cwd=tmp, capture_output=True, text=True)
            out = {}
            if output.exists():
                out = dict(line.split("=", 1)
                           for line in output.read_text().splitlines() if "=" in line)
            return res.returncode, out, res.stdout + res.stderr

    def make_run(self, rid, status="completed", event="push", branch="main"):
        return {
            "id": rid,
            "event": event,
            "head_branch": branch,
            "head_sha": self.sha,
            "status": status,
            "html_url": f"https://example/runs/{rid}",
            "head_repository": {"full_name": "owner/repo"},
        }

    def ok_jobs(self, names):
        return [{"id": i + 1, "name": n, "status": "completed", "conclusion": "success"}
                for i, n in enumerate(names)]

    def ok_artifacts(self, names):
        return [{"name": n, "expired": False} for n in names]

    def test_v_tag_promotes_green_main_run_even_if_unrelated_jobs_failed(self):
        jobs = self.ok_jobs(self.v_jobs) + [
            {"id": 99, "name": "deploy the browser demo", "status": "completed", "conclusion": "failure"},
            {"id": 100, "name": "JIT tests under AddressSanitizer and UBSan signed overflow",
             "status": "completed", "conclusion": "failure"},
        ]
        code, out, _ = self.run_locator(
            "refs/tags/v0.34.0",
            [([self.make_run(500)], {"500": jobs}, {"500": self.ok_artifacts(self.v_artifacts)})],
        )
        self.assertEqual(code, 0)
        self.assertEqual(out, {"run_id": "500"})

    def test_v_tag_fails_when_required_job_failed_or_artifact_expired(self):
        bad_jobs = [dict(j, conclusion="failure") if j["name"] == "win_amd64" else j
                    for j in self.ok_jobs(self.v_jobs)]
        code, out, msg = self.run_locator(
            "refs/tags/v0.34.0",
            [([self.make_run(501)], {"501": bad_jobs}, {"501": self.ok_artifacts(self.v_artifacts)})],
        )
        self.assertNotEqual(code, 0)
        self.assertEqual(out, {})
        self.assertIn("win_amd64=failure", msg)

        asan_bad = [dict(j, conclusion="failure")
                    if j["name"] == "ctest under AddressSanitizer and UBSan signed overflow (core-cpp)"
                    else j for j in self.ok_jobs(self.v_jobs)]
        code, out, msg = self.run_locator(
            "refs/tags/v0.34.0",
            [([self.make_run(503)], {"503": asan_bad}, {"503": self.ok_artifacts(self.v_artifacts)})],
        )
        self.assertNotEqual(code, 0)
        self.assertEqual(out, {})
        self.assertIn("AddressSanitizer", msg)

        expired = [dict(a, expired=True) if a["name"] == "wheel-win_amd64" else a
                   for a in self.ok_artifacts(self.v_artifacts)]
        code, out, msg = self.run_locator(
            "refs/tags/v0.34.0",
            [([self.make_run(502)], {"502": self.ok_jobs(self.v_jobs)}, {"502": expired})],
        )
        self.assertNotEqual(code, 0)
        self.assertIn("wheel-win_amd64", msg)

    def test_npm_tag_requires_only_js_jobs_and_artifacts(self):
        code, out, _ = self.run_locator(
            "refs/tags/npm-v0.34.0",
            [([self.make_run(600)],
              {"600": self.ok_jobs(self.npm_jobs)},
              {"600": self.ok_artifacts(self.npm_artifacts)})],
        )
        self.assertEqual(code, 0)
        self.assertEqual(out, {"run_id": "600"})

    def test_r_tag_requires_only_r_jobs_and_no_artifacts(self):
        code, out, _ = self.run_locator(
            "refs/tags/r-v0.34.0.1",
            [([self.make_run(650)], {"650": self.ok_jobs(self.r_jobs)}, {"650": []})],
        )
        self.assertEqual(code, 0)
        self.assertEqual(out, {"run_id": "650"})

        bad_jobs = [dict(j, conclusion="failure")
                    if j["name"] == "R package against the runtime" else j
                    for j in self.ok_jobs(self.r_jobs)]
        code, out, msg = self.run_locator(
            "refs/tags/r-v0.34.0.1",
            [([self.make_run(651)], {"651": bad_jobs}, {"651": []})],
        )
        self.assertNotEqual(code, 0)
        self.assertEqual(out, {})
        self.assertIn("R package against the runtime=failure", msg)

    def test_in_progress_main_run_waits_then_promotes_or_fails_fast(self):
        in_prog = [dict(j, status="in_progress", conclusion=None) if j["name"] == "win_amd64" else j
                   for j in self.ok_jobs(self.v_jobs)]
        done = self.ok_jobs(self.v_jobs)
        code, out, _ = self.run_locator(
            "refs/tags/v0.34.0",
            [
                ([self.make_run(700, status="in_progress")],
                 {"700": in_prog}, {"700": self.ok_artifacts(self.v_artifacts[:-1])}),
                ([self.make_run(700, status="in_progress")],
                 {"700": done}, {"700": self.ok_artifacts(self.v_artifacts)}),
            ],
        )
        self.assertEqual(code, 0)
        self.assertEqual(out, {"run_id": "700"})

        failed_early = [dict(j, conclusion="failure") if j["name"] == "win_amd64" else j
                        for j in self.ok_jobs(self.v_jobs)]
        code, out, msg = self.run_locator(
            "refs/tags/v0.34.0",
            [([self.make_run(701, status="in_progress")],
              {"701": failed_early}, {"701": []})],
        )
        self.assertNotEqual(code, 0)
        self.assertIn("win_amd64=failure", msg)

    def test_non_main_or_missing_runs_fail_immediately(self):
        pr_run = self.make_run(800, event="pull_request", branch="main")
        other_branch = self.make_run(801, event="push", branch="feature")
        code, out, msg = self.run_locator(
            "refs/tags/v0.34.0",
            [([pr_run, other_branch], {}, {})],
        )
        self.assertNotEqual(code, 0)
        self.assertIn("No main wheels.yml run found", msg)


class RuntimeReleaseAssetsTest(unittest.TestCase):
    """runtime-release attaches the five CLI archives, the emscripten-wasm32
    runtime tarball for webR cross-builds, and one SHA256SUMS."""

    cli = ["stanli-cli-darwin-arm64.tar.gz", "stanli-cli-darwin-x86_64.tar.gz",
           "stanli-cli-linux-x86_64.tar.gz", "stanli-cli-linux-aarch64.tar.gz",
           "stanli-cli-windows-x86_64.zip"]
    wasm_runtime = "stanli-runtime-emscripten-wasm32.tar.gz"

    @classmethod
    def setUpClass(cls):
        cls.job = workflow("wheels.yml")["jobs"]["runtime-release"]

    def test_downloads_every_cli_artifact(self):
        downloads = [s for s in self.job["steps"]
                     if s.get("uses", "").startswith("actions/download-artifact@")]
        cli = [s for s in downloads if s["with"].get("pattern") == "cli-*"]
        self.assertEqual(len(cli), 1)
        self.assertEqual(cli[0]["with"]["path"], "cli")
        self.assertTrue(cli[0]["with"]["merge-multiple"])
        rt = [s for s in downloads if s["with"].get("path") == "runtime"]
        self.assertEqual(len(rt), 1)
        self.assertEqual(rt[0]["with"]["name"], "runtime-emscripten-wasm32")

    def attach(self, cli):
        step = next(s for s in self.job["steps"]
                    if s.get("name") == "Attach the assets")
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "runtime").mkdir()
            (tmp / "cli").mkdir()
            (tmp / "runtime" / self.wasm_runtime).write_text("wasm-rt")
            for name in cli:
                (tmp / "cli" / name).write_text(name)
            (tmp / "stanli_1.0.0.tar.gz").write_text("r source")
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            fake_gh(bin_dir)
            if not shutil.which("sha256sum"):
                (bin_dir / "sha256sum").write_text(
                    '#!/bin/sh\n[ "$1" = -- ] && shift\nexec shasum -a 256 "$@"\n')
                (bin_dir / "sha256sum").chmod(0o755)
            log = tmp / "log"
            result = subprocess.run(
                ["bash", "-e", "-o", "pipefail", "-c", step["run"]],
                cwd=tmp, capture_output=True, text=True,
                env=dict(os.environ,
                         PATH=str(bin_dir) + os.pathsep + os.environ["PATH"],
                         GITHUB_REF_NAME="v1.0.0", GH_LOG=str(log),
                         GH_VIEW="", GH_VIEW_STATUS="1"))
            sums = tmp / "SHA256SUMS"
            return (result.returncode,
                    log.read_text() if log.exists() else "",
                    sums.read_text() if sums.exists() else "")

    def test_checksums_cover_every_binary_asset_by_bare_name(self):
        status, log, sums = self.attach(self.cli)
        self.assertEqual(status, 0)
        expected = {name: hashlib.sha256(name.encode()).hexdigest()
                    for name in self.cli}
        expected[self.wasm_runtime] = hashlib.sha256(b"wasm-rt").hexdigest()
        found = {}
        for line in sums.splitlines():
            digest, name = line.split("  ", 1)
            found[name] = digest
        self.assertEqual(found, expected)
        lines = log.splitlines()
        upload = next(i for i, l in enumerate(lines)
                      if l.startswith("gh release upload"))
        publish = next(i for i, l in enumerate(lines)
                       if "--draft=false" in l)
        self.assertLess(upload, publish)
        for name in self.cli:
            self.assertIn("cli/" + name, lines[upload])
        self.assertIn("runtime/" + self.wasm_runtime, lines[upload])
        self.assertIn(" SHA256SUMS ", lines[upload])

    def test_a_missing_cli_archive_publishes_nothing(self):
        for missing in self.cli:
            with self.subTest(missing=missing):
                status, log, _ = self.attach([n for n in self.cli if n != missing])
                self.assertNotEqual(status, 0)
                self.assertNotIn("gh release upload", log)


def fake_gh(directory):
    fake = Path(directory) / "gh"
    fake.write_text(
        '#!/usr/bin/env bash\necho "gh $*" >> "$GH_LOG"\n'
        'case "$2" in\n'
        '  view) if [ "${4:-}" = "--json" ] && [ "${5:-}" = "assets" ]; then\n'
        '          [ "${GH_PIN_VIEW_STATUS:-0}" -eq 0 ] || exit "$GH_PIN_VIEW_STATUS"\n'
        '          if [ -n "${GH_ASSETS:-}" ]; then ls "$GH_ASSETS" | wc -l | tr -d " "\n'
        '          else printf "0"; fi\n'
        '          exit 0\n'
        '        fi\n'
        '        printf "%s" "$GH_VIEW"; exit "$GH_VIEW_STATUS" ;;\n'
        # gh release download TAG --dir DIR ...: copy GH_ASSETS into DIR,
        # or fail as gh does when no asset matches or download fails.
        '  download) [ "${GH_DOWNLOAD_STATUS:-0}" -eq 0 ] || exit "$GH_DOWNLOAD_STATUS"\n'
        '            [ -n "${GH_ASSETS:-}" ] || exit 1\n'
        '            cp "$GH_ASSETS"/* "$5"/ ;;\n'
        'esac\n')
    fake.chmod(0o755)


class RReleaseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.job = workflow("wheels.yml")["jobs"]["r-release"]

    def step(self, name):
        return next(item for item in self.job["steps"] if item.get("name") == name)

    def test_runs_after_release_source_with_write_access(self):
        self.assertEqual(self.job["needs"], ["release-source"])
        self.assertEqual(self.job["permissions"]["contents"], "write")

    def test_tests_use_the_downloaded_runtime_and_fail_on_skips(self):
        install = self.step("Install the matching runtime")
        self.assertIn("pip download", install["run"])
        self.assertIn("stanli==${base_version}", install["run"])
        self.assertIn("stanli/_bin/libstanli.so", install["run"])
        self.assertIn("STANLI_RUNTIME=", install["run"])
        step = self.step("Run the installed tests against that runtime")
        self.assertEqual(step["env"]["STANLI_REQUIRE_RUNTIME"], "1")
        self.assertIn("stop_on_failure = TRUE", step["run"])

    def check_tag(self, tag, version="0.33.0.1",
                  view="false false", view_status=0):
        step = self.step("The tag matches the R package version")
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "r").mkdir(parents=True)
            (tmp / "r/DESCRIPTION").write_text(
                f"Package: stanli\nVersion: {version}\nTitle: x\n")
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            fake_gh(bin_dir)
            log = tmp / "log"
            result = subprocess.run(
                ["bash", "-e", "-o", "pipefail", "-c", step["run"]],
                cwd=tmp, capture_output=True, text=True,
                env=dict(os.environ,
                         PATH=str(bin_dir) + os.pathsep + os.environ["PATH"],
                         GITHUB_REF_NAME=tag, GH_LOG=str(log), GH_VIEW=view,
                         GH_VIEW_STATUS=str(view_status)))
            return (result.returncode, result.stdout + result.stderr,
                    log.read_text() if log.exists() else "")

    def test_a_matching_tag_passes(self):
        status, out, log = self.check_tag("r-v0.33.0.1")
        self.assertEqual(status, 0, out)
        self.assertIn("gh release view v0.33.0", log)

    def test_each_mismatch_fails_with_a_message(self):
        for kwargs, message in (
                ({"tag": "r-v0.33.0.2"}, "but r/DESCRIPTION says 0.33.0.1"),
                ({"tag": "r-v0.33.0", "version": "0.33.0"}, "X.Y.Z.N with N >= 1"),
                ({"tag": "r-v0.33.0.0", "version": "0.33.0.0"}, "X.Y.Z.N with N >= 1"),
                ({"tag": "r-v0.33.0.1", "view": "", "view_status": 1},
                 "no GitHub release v0.33.0"),
                ({"tag": "r-v0.33.0.1", "view": "false true"}, "is a prerelease"),
                ({"tag": "r-v0.33.0.1", "view": "true false"}, "still a draft")):
            with self.subTest(**kwargs):
                status, out, _ = self.check_tag(**kwargs)
                self.assertNotEqual(status, 0)
                self.assertIn(message, out)

    CLI_ASSETS = RuntimeReleaseAssetsTest.cli + ["SHA256SUMS"]

    def publish(self, view="", view_status=1, assets=None,
                pin_view_status=0, download_status=0):
        """Runs the publish step; `assets` are the pinned release's CLI
        assets, or None when it has none."""
        step = self.step("Publish the R release")
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "stanli_0.33.0.1.tar.gz").write_text("")
            (tmp / "r").mkdir(parents=True)
            (tmp / "r/DESCRIPTION").write_text(
                "Package: stanli\nVersion: 0.33.0.1\n")
            env = {
                "GH_PIN_VIEW_STATUS": str(pin_view_status),
                "GH_DOWNLOAD_STATUS": str(download_status),
            }
            if assets is not None:
                (tmp / "pinned").mkdir()
                for name in assets:
                    (tmp / "pinned" / name).write_text(name)
                env["GH_ASSETS"] = str(tmp / "pinned")
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            fake_gh(bin_dir)
            log = tmp / "log"
            result = subprocess.run(
                ["bash", "-e", "-o", "pipefail", "-c", step["run"]],
                cwd=tmp, capture_output=True, text=True,
                env=dict(os.environ, **env,
                         PATH=str(bin_dir) + os.pathsep + os.environ["PATH"],
                         GITHUB_REF_NAME="r-v0.33.0.1", GH_LOG=str(log),
                         GH_VIEW=view, GH_VIEW_STATUS=str(view_status)))
            return result.returncode, log.read_text() if log.exists() else ""

    def test_the_latest_release_carries_the_pinned_cli_archives(self):
        status, log = self.publish(assets=self.CLI_ASSETS)
        self.assertEqual(status, 0)
        lines = log.splitlines()
        self.assertIn("gh release download v0.33.0", log)
        upload = next(line for line in lines
                      if line.startswith("gh release upload"))
        for name in self.CLI_ASSETS:
            self.assertIn("cli-assets/" + name, upload)
        edit = next(line for line in lines if line.startswith("gh release edit"))
        self.assertLess(lines.index(upload), lines.index(edit))

    def test_a_partial_set_of_cli_archives_publishes_nothing(self):
        status, log = self.publish(assets=self.CLI_ASSETS[1:])
        self.assertNotEqual(status, 0)
        self.assertNotIn("gh release upload", log)
        self.assertNotIn("gh release edit", log)

    def test_a_pinned_release_api_error_publishes_nothing(self):
        status, log = self.publish(assets=self.CLI_ASSETS, pin_view_status=1)
        self.assertNotEqual(status, 0)
        self.assertNotIn("gh release upload", log)
        self.assertNotIn("gh release edit", log)

    def test_a_pinned_cli_download_error_publishes_nothing(self):
        status, log = self.publish(assets=self.CLI_ASSETS, download_status=1)
        self.assertNotEqual(status, 0)
        self.assertNotIn("gh release upload", log)
        self.assertNotIn("gh release edit", log)

    def test_a_new_tag_gets_a_draft_that_is_then_published_as_latest(self):
        status, log = self.publish()
        self.assertEqual(status, 0)
        lines = log.splitlines()
        create = next(line for line in lines if line.startswith("gh release create"))
        for flag in ("r-v0.33.0.1", "--draft", "--generate-notes",
                     "--title stanli R 0.33.0.1"):
            self.assertIn(flag, create)
        upload = next(line for line in lines if line.startswith("gh release upload"))
        self.assertIn("stanli_0.33.0.1.tar.gz", upload)
        self.assertIn("--clobber", upload)
        edit = next(line for line in lines if line.startswith("gh release edit"))
        self.assertIn("--draft=false", edit)
        self.assertIn("--latest", edit)
        self.assertLess(lines.index(create), lines.index(upload))
        self.assertLess(lines.index(upload), lines.index(edit))

    def test_a_rerun_after_publishing_uploads_nothing(self):
        status, log = self.publish(view="false", view_status=0)
        self.assertEqual(status, 0)
        self.assertNotIn("gh release upload", log)


class CheckVersionsTest(unittest.TestCase):
    def run_check(self, python="0.33.0", runtime="0.33.0", js="0.33.0",
                  r="0.33.0"):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "tools").mkdir()
            shutil.copy(ROOT / "tools/check_versions.sh", tmp / "tools")
            (tmp / "python/stanli").mkdir(parents=True)
            (tmp / "python/stanli/__init__.py").write_text(
                f'__version__ = "{python}"\n')
            (tmp / "runtime/src").mkdir(parents=True)
            (tmp / "runtime/src/version.hpp").write_text(
                f'#define STANLI_VERSION "{runtime}"\n')
            (tmp / "js").mkdir(parents=True)
            (tmp / "js/package.json").write_text(
                json.dumps({"name": "@seantalts/stanli", "version": js}) + "\n")
            (tmp / "r").mkdir(parents=True)
            (tmp / "r/DESCRIPTION").write_text(
                f"Package: stanli\nVersion: {r}\n")
            result = subprocess.run(["bash", str(tmp / "tools/check_versions.sh")],
                                    capture_output=True, text=True)
            return result.returncode, result.stdout + result.stderr

    def test_the_current_tree_passes(self):
        result = subprocess.run(["bash", str(ROOT / "tools/check_versions.sh")],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_matching_versions_and_r_only_releases_pass(self):
        for r in ("0.33.0", "0.33.0.1", "0.33.0.12"):
            with self.subTest(r=r):
                status, out = self.run_check(r=r)
                self.assertEqual(status, 0, out)
                self.assertIn("r/DESCRIPTION " + r, out)

    def test_mismatches_fail(self):
        for kwargs in ({"runtime": "0.32.0"}, {"js": "0.32.0"}, {"r": "0.33.1"}, {"r": "0.32.0.1"},
                       {"r": "0.33.0.x"}, {"r": "0.33.0.0"}, {"r": "0.33.0."}):
            with self.subTest(**kwargs):
                status, _ = self.run_check(**kwargs)
                self.assertNotEqual(status, 0)


class MpmathRequiredTest(unittest.TestCase):
    def test_the_matrix_tests_install_and_require_mpmath(self):
        jobs = workflow("wheels.yml")["jobs"]
        for job_name in ("build", "build-macos-x64"):
            with self.subTest(job=job_name):
                steps = jobs[job_name]["steps"]
                names = [step.get("name") for step in steps]
                self.assertLess(names.index("Install mpmath"), names.index("Tests"))
                self.assertIn("mpmath", steps[names.index("Install mpmath")]["run"])
                self.assertEqual(
                    steps[names.index("Tests")]["env"]["STANLI_REQUIRE_MPMATH"], "1")



class SilentFailureGuardTest(unittest.TestCase):
    def test_tee_pipes_enable_pipefail(self):
        files = sorted((ROOT / ".github/workflows").glob("*.yml"))
        files += sorted((ROOT / ".github/actions").glob("*/action.yml"))
        tee_re = re.compile(r"\|\s*tee\b")
        for path in files:
            doc = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
            wf_shell = (doc.get("defaults", {}) or {}).get("run", {}).get("shell")
            if "jobs" in doc:
                containers = [(name, job.get("steps", []),
                               (job.get("defaults", {}) or {}).get("run", {}).get("shell") or wf_shell)
                              for name, job in doc["jobs"].items()]
            else:
                containers = [(path.parent.name, (doc.get("runs", {}) or {}).get("steps", []), wf_shell)]
            for owner, steps, default_shell in containers:
                for step in steps:
                    script = step.get("run", "")
                    if not tee_re.search(script):
                        continue
                    shell = step.get("shell") or default_shell
                    has_pipefail = (shell == "bash") or ("set -o pipefail" in script) or (
                        bool(re.search(r"set\s+-[a-zA-Z]*o\s+pipefail", script))
                    )
                    with self.subTest(file=str(path.relative_to(ROOT)), owner=owner,
                                      step=step.get("name")):
                        self.assertTrue(
                            has_pipefail,
                            f"{path.name}:{owner}/{step.get('name')} uses '| tee' without shell: bash / pipefail",
                        )

    def test_build_macos_x64_pipes_enable_pipefail(self):
        job = workflow("wheels.yml")["jobs"]["build-macos-x64"]
        default_shell = (job.get("defaults", {}) or {}).get("run", {}).get("shell")
        pipe_re = re.compile(r"\|\s*(?:tee|grep|awk|head|tail|sort|wc)\b")
        checked = 0
        for step in job.get("steps", []):
            script = step.get("run", "")
            if not pipe_re.search(script):
                continue
            checked += 1
            shell = step.get("shell") or default_shell
            has_pipefail = (shell == "bash") or bool(
                re.search(r"set\s+-[a-zA-Z]*o\s+pipefail", script)
            )
            with self.subTest(step=step.get("name")):
                self.assertTrue(
                    has_pipefail,
                    f"build-macos-x64/{step.get('name')} uses a pipe without shell: bash / pipefail",
                )
        self.assertGreaterEqual(checked, 1)

    def test_windows_pwsh_python_steps_check_exit_codes(self):
        doc = workflow("wheels.yml")
        cmd_re = re.compile(r"^\s*(?:python|wheeltest\\Scripts\\(?:pip|python))\b")
        for step in doc["jobs"]["windows"]["steps"]:
            if step.get("shell") != "pwsh":
                continue
            lines = step.get("run", "").splitlines()
            for idx, line in enumerate(lines):
                if not cmd_re.match(line):
                    continue
                next_line = lines[idx + 1] if idx + 1 < len(lines) else ""
                with self.subTest(step=step.get("name"), line=line.strip()):
                    self.assertIn(
                        "$LASTEXITCODE",
                        next_line,
                        f"Missing $LASTEXITCODE check after: {line.strip()}",
                    )

    def test_no_dead_density_oracle_flag(self):
        dead = ("STANLI_STAN_DENSITY_ORACLE", "stan_math_oracle", "STANLI_FUSED_ONLY")
        targets = (
            ".github/workflows/wheels.yml",
            ".github/workflows/clang-ccache-seed.yml",
            "CMakeLists.txt",
            "tools/build_wheel.sh",
            "tools/build_web.sh",
            "tools/dev_setup.sh",
            "tools/build_cran_tarball.py",
        )
        for rel in targets:
            content = (ROOT / rel).read_text(encoding="utf-8")
            for sym in dead:
                with self.subTest(file=rel, symbol=sym):
                    self.assertNotIn(sym, content)

    def test_main_push_concurrency_includes_sha(self):
        doc = workflow("wheels.yml")
        group = doc["concurrency"]["group"]
        self.assertIn("github.sha", group)
        self.assertIn("refs/heads/main", group)
        self.assertNotIn("dev-runtime-release", doc["jobs"])

    def test_asan_jobs_enable_jit_and_retired_jobs_absent(self):
        jobs = workflow("wheels.yml")["jobs"]
        self.assertNotIn("asan-jit", jobs)
        self.assertNotIn("jit-off", jobs)
        asan_build = next(
            s for s in jobs["asan-build"]["steps"]
            if s.get("name") == "Build with -fsanitize=address,signed-integer-overflow"
        )["run"]
        san_pr_build = next(
            s for s in jobs["san-pr-asan"]["steps"]
            if s.get("name") == "Build san_pr targets under ASan+UBSan"
        )["run"]
        self.assertNotIn("seed-asan", workflow("clang-ccache-seed.yml")["jobs"])
        self.assertIn("-DSTANLI_ENABLE_JIT=ON", asan_build)
        self.assertIn("--target stanli_check stanli_signature_models", asan_build)
        self.assertIn("-DSTANLI_ENABLE_JIT=ON", san_pr_build)

    def test_static_checks_verify_and_summarize_review_surface(self):
        steps = workflow("wheels.yml")["jobs"]["static_checks"]["steps"]
        check_step = next(s for s in steps
                          if s.get("name") == "Check the Human Review Surface manifest and generated files")
        self.assertIn("check_review_surface.py --check", check_step["run"])
        self.assertIn("test_review_surface.py", check_step["run"])
        diff_step = next(s for s in steps
                         if s.get("name") == "Summarize touched Human Review Surface")
        self.assertEqual(diff_step.get("if"), "github.event_name == 'pull_request'")
        self.assertEqual(
            diff_step.get("env", {}).get("PR_URL"),
            "${{ github.event.pull_request.html_url }}",
        )
        self.assertIn('check_review_surface.py --diff "$BASE_SHA...$HEAD_SHA"', diff_step["run"])
        self.assertIn('--pr-url "$PR_URL"', diff_step["run"])
        self.assertIn("--unshallow", diff_step["run"])
        self.assertIn("GITHUB_STEP_SUMMARY", diff_step["run"])

    def test_pages_deploy_serialized_and_guarded_on_main_head(self):
        pages = workflow("wheels.yml")["jobs"]["pages"]
        self.assertEqual(pages["concurrency"]["group"], "pages")
        self.assertEqual(pages["concurrency"]["cancel-in-progress"], "false")
        steps = pages["steps"]
        guard = next(s for s in steps if s.get("id") == "main-head")
        self.assertIn("commits/main", guard["run"])
        self.assertIn("stale=true", guard["run"])
        for s in steps:
            if s.get("uses", "").startswith(("actions/upload-pages-artifact@",
                                              "actions/deploy-pages@")) or (
                s.get("name") == "Wait for the artifact listing"
            ):
                with self.subTest(step=s.get("name") or s.get("uses")):
                    self.assertIn("steps.main-head.outputs.stale != 'true'",
                                  s.get("if", ""))

    def test_cmake_capi_exports_strip_comments_and_match_def(self):
        cmake_bin = shutil.which("cmake")
        if not cmake_bin:
            self.skipTest("cmake is not installed")
        cmake_text = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        match = re.search(
            r"(  file\(READ runtime/include/stanli/capi\.h _capi_h\).*?"
            r"  list\(JOIN _capi_names \",\" STANLI_CAPI_EXPORTS\))",
            cmake_text,
            re.S,
        )
        self.assertIsNotNone(match, "STANLI_CAPI_EXPORTS block not found in CMakeLists.txt")
        block = "\n".join(
            line for line in match.group(1).splitlines()
            if "CMAKE_CONFIGURE_DEPENDS" not in line
            and not line.strip().startswith("runtime/include/stanli/capi.h)")
        )
        block = block.replace("runtime/include/stanli/capi.h", "${INPUT_HEADER}")
        script_body = block + '\nmessage(STATUS "EXPORTS=${STANLI_CAPI_EXPORTS}")\n'

        def extract(header_path):
            with tempfile.TemporaryDirectory() as tmp:
                script = Path(tmp) / "extract.cmake"
                script.write_text(script_body, encoding="utf-8")
                res = subprocess.run(
                    [cmake_bin, f"-DINPUT_HEADER={header_path}", "-P", str(script)],
                    capture_output=True,
                    text=True,
                )
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            out_match = re.search(r"-- EXPORTS=(.*)", res.stdout + res.stderr)
            self.assertIsNotNone(out_match, res.stdout + res.stderr)
            return [s for s in out_match.group(1).strip().split(",") if s]

        def_symbols = set()
        for line in (ROOT / "tools/exported_symbols.def").read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith(";") or stripped == "EXPORTS":
                continue
            def_symbols.add(stripped.split()[0])

        exported = extract(ROOT / "runtime/include/stanli/capi.h")
        self.assertGreater(len(exported), 100)
        missing = sorted(s.lstrip("_") for s in exported if s.lstrip("_") not in def_symbols)
        self.assertEqual(missing, [], f"Extracted symbols absent from exported_symbols.def: {missing}")

        with tempfile.TemporaryDirectory() as tmp:
            fake_h = Path(tmp) / "fake_capi.h"
            fake_h.write_text(
                "/* prose mentioning stanli_fake_block_fn (x) */\n"
                "/** doc comment * with stanli_fake_doc_fn(x) **/\n"
                "// line comment stanli_fake_line_fn (y)\n"
                "int stanli_real_fn(void);\n",
                encoding="utf-8",
            )
            self.assertEqual(extract(fake_h), ["_stanli_real_fn"])

    def test_stanc_embed_build_sh_callers_use_positional_cli(self):
        build_sh = (ROOT / "tools/stanc_embed/build.sh").read_text(encoding="utf-8")
        self.assertIn(
            "# Usage: tools/stanc_embed/build.sh /path/to/stanc3-src [opam-switch]",
            build_sh,
        )
        self.assertIn("SRC=${1:?stanc3 source dir}", build_sh)
        self.assertIn("SWITCH=${2:-stanc3-552}", build_sh)
        self.assertIn("OUT_DIR=$(stanc_embed_dir)", build_sh)

        nightly_steps = workflow("stan-conformance-nightly.yml")["jobs"]["inventory"]["steps"]
        embed_step = next(
            s for s in nightly_steps if s.get("name") == "Build embedded stanc3 archive"
        )["run"]
        self.assertIn(
            'tools/stanc_embed/build.sh deps/stanc3-src "$OPAM_SWITCH"',
            embed_step,
        )
        self.assertNotIn("--switch", embed_step)
        self.assertNotIn("--out", embed_step)

        runtime_step = next(
            s for s in nightly_steps
            if s.get("name") == "Build the public stanli Python runtime"
        )["run"]
        self.assertIn("-DSTANLI_EMBED_STANC=ON", runtime_step)
        self.assertNotIn("STANLI_EMBED_STANC_DIR", runtime_step)

        # Ensure no workflow or helper script passes stale flags to build.sh.
        callers = sorted((ROOT / ".github/workflows").glob("*.yml")) + [
            ROOT / "tools/build_web.sh",
            ROOT / "tools/dev_setup.sh",
            ROOT / "tools/update_stanc3.py",
        ]
        for path in callers:
            text = path.read_text(encoding="utf-8")
            for lineno, line in enumerate(text.splitlines(), 1):
                if "tools/stanc_embed/build.sh" in line:
                    with self.subTest(file=str(path.relative_to(ROOT)), line=lineno):
                        self.assertNotIn("--switch", line)
                        self.assertNotIn("--out", line)

        # Also verify STANLI_EMBED_STANC_DIR is not referenced anywhere in workflows.
        for path in sorted((ROOT / ".github/workflows").glob("*.yml")):
            with self.subTest(file=str(path.relative_to(ROOT))):
                self.assertNotIn("STANLI_EMBED_STANC_DIR", path.read_text(encoding="utf-8"))

    def test_every_python_test_file_is_wired(self):
        cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        wf_text = "\n".join(
            p.read_text(encoding="utf-8")
            for p in sorted((ROOT / ".github/workflows").glob("*.yml"))
        )
        static_stems = set()
        for match in re.finditer(r"for test in (.*?);\s*do", wf_text, re.S):
            static_stems.update(
                re.findall(r"[a-z0-9_]+", match.group(1).replace("\\\n", " "))
            )
        wired_globs = set(re.findall(r"tests/test_[a-zA-Z0-9_*?\[\]]+\.py", wf_text))
        allow_unwired = set()
        orphans = []
        for path in sorted((ROOT / "tests").glob("test_*.py")):
            if path.name in allow_unwired:
                continue
            stem = path.stem[len("test_"):]
            rel = f"tests/{path.name}"
            if (
                path.name not in cmake
                and path.name not in wf_text
                and stem not in static_stems
                and not any(fnmatch.fnmatch(rel, pat) for pat in wired_globs)
            ):
                orphans.append(path.name)
        self.assertEqual(orphans, [], f"unwired Python tests: {orphans}")


class ReleaseNotesTest(unittest.TestCase):
    """Verify changelog extraction and predecessor tag selection in both
    runtime-release and r-release workflows."""

    @classmethod
    def setUpClass(cls):
        cls.jobs = workflow("wheels.yml")["jobs"]

    def _run_extractor(self, job_name, step_match, ver, tag, changelog, tags):
        job = self.jobs[job_name]
        checkout = next(
            s for s in job["steps"] if str(s.get("uses", "")).startswith("actions/checkout@")
        )
        self.assertEqual(
            str(checkout.get("with", {}).get("fetch-depth")),
            "0",
            f"{job_name} checkout must fetch full tag history",
        )
        step = next(
            s for s in job["steps"] if step_match in s.get("run", "")
        )
        m = re.search(
            r"python3 - \"\$ver\" \"\$GITHUB_REF_NAME\" > \"\$notes_file\" <<'PY'\n(.*?)\nPY",
            step["run"],
            re.S,
        )
        self.assertIsNotNone(m, f"release-notes python block not found in {job_name}")
        script = textwrap.dedent(m.group(1))
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            subprocess.run(["git", "init", "-q"], cwd=tmp, check=True)
            subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=tmp, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp, check=True)
            (tmp / "CHANGELOG.md").write_text(changelog, encoding="utf-8")
            subprocess.run(["git", "add", "CHANGELOG.md"], cwd=tmp, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=tmp, check=True)
            for t in tags:
                subprocess.run(["git", "tag", t], cwd=tmp, check=True)
            return subprocess.run(
                [sys.executable, "-c", script, ver, tag],
                cwd=tmp,
                capture_output=True,
                text=True,
            )

    def test_runtime_release_extraction_and_predecessor_policy(self):
        cl = (
            "# Changelog\n\n"
            "## 0.48.0\n\n- Fixed bug A.\n\n"
            "## 0.47.1\n\n- Maintenance fix.\n\n"
            "## 0.48.0-rc.2\n\n- RC2 note.\n"
        )
        # First release on stream omits compare link.
        r_first = self._run_extractor(
            "runtime-release", "release-notes.md", "0.48.0", "v0.48.0", cl, ["v0.48.0", "r-v0.47.0.1"]
        )
        self.assertEqual(r_first.returncode, 0, r_first.stderr)
        self.assertEqual(r_first.stdout.strip(), "- Fixed bug A.")

        # Stable release skips prerelease tags and picks previous stable tag.
        r_stable = self._run_extractor(
            "runtime-release",
            "release-notes.md",
            "0.48.0",
            "v0.48.0",
            cl,
            ["v0.47.0", "v0.48.0-rc.1", "v0.48.0-rc.2", "v0.48.0", "r-v0.47.9.1"],
        )
        self.assertEqual(r_stable.returncode, 0, r_stable.stderr)
        self.assertIn("compare/v0.47.0...v0.48.0", r_stable.stdout)

        # Maintenance release ignores higher v0.48.0 tag and picks v0.47.0.
        r_maint = self._run_extractor(
            "runtime-release",
            "release-notes.md",
            "0.47.1",
            "v0.47.1",
            cl,
            ["v0.47.0", "v0.47.1", "v0.48.0"],
        )
        self.assertEqual(r_maint.returncode, 0, r_maint.stderr)
        self.assertIn("compare/v0.47.0...v0.47.1", r_maint.stdout)

        # Prerelease compares against previous prerelease < current.
        r_pre = self._run_extractor(
            "runtime-release",
            "release-notes.md",
            "0.48.0-rc.2",
            "v0.48.0-rc.2",
            cl,
            ["v0.47.0", "v0.48.0-rc.1", "v0.48.0-rc.2", "v0.48.0"],
        )
        self.assertEqual(r_pre.returncode, 0, r_pre.stderr)
        self.assertIn("compare/v0.48.0-rc.1...v0.48.0-rc.2", r_pre.stdout)

        # Missing section exits nonzero so the step falls back to --generate-notes.
        r_miss = self._run_extractor(
            "runtime-release", "release-notes.md", "0.99.0", "v0.99.0", cl, ["v0.48.0"]
        )
        self.assertNotEqual(r_miss.returncode, 0)

    def test_r_release_uses_r_tag_stream_and_ignores_runtime_tags(self):
        cl = "## 0.48.0.2\n\n- R wrapper fix.\n"
        r_res = self._run_extractor(
            "r-release",
            "r-release-notes.md",
            "0.48.0.2",
            "r-v0.48.0.2",
            cl,
            ["v0.48.0", "v0.49.0", "r-v0.48.0.1", "r-v0.48.0.2", "r-v0.49.0.1"],
        )
        self.assertEqual(r_res.returncode, 0, r_res.stderr)
        self.assertIn("- R wrapper fix.", r_res.stdout)
        self.assertIn("compare/r-v0.48.0.1...r-v0.48.0.2", r_res.stdout)


if __name__ == "__main__":
    unittest.main()
