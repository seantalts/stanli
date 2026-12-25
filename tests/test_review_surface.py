"""Unit tests for the declarative Human Review Surface checker and generator."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools/check_review_surface.py"


class ReviewSurfaceTest(unittest.TestCase):
    def run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            capture_output=True, text=True,
        )

    def make_fixture(self, tmp: Path, entries: list[dict], files: dict[str, str],
                     max_loc: int = 500) -> Path:
        (tmp / "tools").mkdir(parents=True, exist_ok=True)
        for rel, body in files.items():
            target = tmp / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(body, encoding="utf-8")
        manifest = {
            "owner": "@example",
            "max_full_read_loc": max_loc,
            "categories": [
                {"id": "referees", "title": "Referees", "elevated": True},
                {"id": "release_and_governance", "title": "Governance", "elevated": True},
                {"id": "api_and_boundaries", "title": "API", "elevated": False},
            ],
            "entries": entries,
        }
        (tmp / "tools/review_surface.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        return tmp

    def test_repo_manifest_and_generated_files_are_in_sync(self):
        res = self.run_cli("--check")
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("review surface OK", res.stdout)

    def test_write_check_and_drift_detection(self):
        with tempfile.TemporaryDirectory() as td:
            root = self.make_fixture(
                Path(td),
                [{"path": "a.py", "category": "api_and_boundaries",
                  "invariant": "inv", "check": "chk"}],
                {"a.py": "x = 1\n"},
            )
            self.assertEqual(self.run_cli("--root", str(root), "--write").returncode, 0)
            self.assertEqual(self.run_cli("--root", str(root), "--check").returncode, 0)
            (root / ".github/CODEOWNERS").write_text("drifted\n", encoding="utf-8")
            res = self.run_cli("--root", str(root), "--check")
            self.assertEqual(res.returncode, 1)
            self.assertIn(".github/CODEOWNERS", res.stderr)

    def test_missing_and_duplicate_paths_fail(self):
        with tempfile.TemporaryDirectory() as td:
            root = self.make_fixture(
                Path(td),
                [{"path": "missing.py", "category": "api_and_boundaries",
                  "invariant": "inv", "check": "chk"}],
                {},
            )
            res = self.run_cli("--root", str(root), "--check")
            self.assertEqual(res.returncode, 1)
            self.assertIn("does not exist", res.stderr)

        with tempfile.TemporaryDirectory() as td:
            entry = {"path": "dup.py", "category": "api_and_boundaries",
                     "invariant": "inv", "check": "chk"}
            root = self.make_fixture(Path(td), [entry, entry], {"dup.py": "x = 1\n"})
            res = self.run_cli("--root", str(root), "--check")
            self.assertEqual(res.returncode, 1)
            self.assertIn("duplicate path", res.stderr)

    def test_large_file_requires_read_focus(self):
        with tempfile.TemporaryDirectory() as td:
            big = "line\n" * 10
            root = self.make_fixture(
                Path(td),
                [{"path": "big.py", "category": "api_and_boundaries",
                  "invariant": "inv", "check": "chk"}],
                {"big.py": big},
                max_loc=5,
            )
            res = self.run_cli("--root", str(root), "--check")
            self.assertEqual(res.returncode, 1)
            self.assertIn("read_focus", res.stderr)

            manifest_path = root / "tools/review_surface.json"
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            data["entries"][0]["read_focus"] = "main()"
            manifest_path.write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(self.run_cli("--root", str(root), "--write").returncode, 0)
            self.assertEqual(self.run_cli("--root", str(root), "--check").returncode, 0)
            doc = (root / "docs/review-surface.md").read_text(encoding="utf-8")
            self.assertIn(">5 *", doc)
            self.assertIn("main()", doc)

    def test_diff_elevates_referees_and_governance_and_handles_empty(self):
        with tempfile.TemporaryDirectory() as td:
            root = self.make_fixture(
                Path(td),
                [
                    {"path": "api.py", "category": "api_and_boundaries",
                     "invariant": "inv", "check": "check api"},
                    {"path": "ref.py", "category": "referees",
                     "invariant": "inv", "check": "check ref"},
                    {"path": "gov.yml", "category": "release_and_governance",
                     "invariant": "inv", "check": "check gov"},
                ],
                {"api.py": "x\n", "ref.py": "y\n", "gov.yml": "z\n"},
            )
            empty = self.run_cli("--root", str(root), "--diff-files", "unrelated.txt")
            self.assertEqual(empty.returncode, 0, empty.stderr)
            self.assertIn("No review-surface files touched.", empty.stdout)

            res = self.run_cli("--root", str(root), "--diff-files",
                               "api.py", "gov.yml", "ref.py")
            self.assertEqual(res.returncode, 0, res.stderr)
            elev_idx = res.stdout.index("Elevated Review")
            other_idx = res.stdout.index("Other Review-Surface Files")
            self.assertLess(elev_idx, other_idx)
            self.assertLess(res.stdout.index("`ref.py`"), other_idx)
            self.assertLess(res.stdout.index("`gov.yml`"), other_idx)
            self.assertGreater(res.stdout.index("`api.py`"), other_idx)

    def test_diff_uses_merge_base_on_diverging_branches(self):
        with tempfile.TemporaryDirectory() as td:
            root = self.make_fixture(
                Path(td),
                [
                    {"path": "ref.py", "category": "referees",
                     "invariant": "inv", "check": "check ref"},
                    {"path": "api.py", "category": "api_and_boundaries",
                     "invariant": "inv", "check": "check api"},
                ],
                {"ref.py": "v0\n", "api.py": "v0\n"},
            )
            env = {
                "GIT_AUTHOR_NAME": "Test", "GIT_AUTHOR_EMAIL": "t@example.com",
                "GIT_COMMITTER_NAME": "Test", "GIT_COMMITTER_EMAIL": "t@example.com",
            }
            def git(*args: str) -> None:
                subprocess.run(["git", "-C", str(root), *args], check=True,
                               capture_output=True, text=True, env=env)
            git("init", "-b", "main")
            git("add", "-A")
            git("commit", "-m", "base")
            git("checkout", "-b", "pr")
            (root / "api.py").write_text("pr change\n", encoding="utf-8")
            git("commit", "-am", "pr edit")
            git("checkout", "main")
            (root / "ref.py").write_text("upstream change\n", encoding="utf-8")
            git("commit", "-am", "upstream edit")
            res = self.run_cli("--root", str(root), "--diff", "main...pr")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("`api.py`", res.stdout)
            self.assertNotIn("`ref.py`", res.stdout)

    def test_diff_includes_removed_manifest_entry(self):
        with tempfile.TemporaryDirectory() as td:
            root = self.make_fixture(
                Path(td),
                [
                    {"path": "ref.py", "category": "referees",
                     "invariant": "inv", "check": "check ref"},
                    {"path": "api.py", "category": "api_and_boundaries",
                     "invariant": "inv", "check": "check api"},
                ],
                {"ref.py": "v0\n", "api.py": "v0\n"},
            )
            env = {
                "GIT_AUTHOR_NAME": "Test", "GIT_AUTHOR_EMAIL": "t@example.com",
                "GIT_COMMITTER_NAME": "Test", "GIT_COMMITTER_EMAIL": "t@example.com",
            }
            def git(*args: str) -> None:
                subprocess.run(["git", "-C", str(root), *args], check=True,
                               capture_output=True, text=True, env=env)
            git("init", "-b", "main")
            git("add", "-A")
            git("commit", "-m", "base")
            git("checkout", "-b", "pr")
            (root / "ref.py").unlink()
            manifest_path = root / "tools/review_surface.json"
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            data["entries"] = [e for e in data["entries"] if e["path"] != "ref.py"]
            manifest_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            git("add", "-A")
            git("commit", "-m", "remove ref")
            res = self.run_cli("--root", str(root), "--diff", "main...pr")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("`ref.py`", res.stdout)
            self.assertIn("removed from manifest", res.stdout)
            self.assertIn("Elevated Review", res.stdout)

    def test_diff_formats_clickable_github_pr_links(self):
        pr_url = "https://github.com/example/repo/pull/123"
        with tempfile.TemporaryDirectory() as td:
            root = self.make_fixture(
                Path(td),
                [
                    {"path": "ref.py", "category": "referees",
                     "invariant": "inv", "check": "check ref"},
                    {"path": "api.py", "category": "api_and_boundaries",
                     "invariant": "inv", "check": "check api"},
                ],
                {"ref.py": "v0\n", "api.py": "v0\n"},
            )
            res = self.run_cli(
                "--root", str(root),
                "--pr-url", pr_url + "/",
                "--diff-files", "tools/review_surface.json", "ref.py", "api.py",
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            for path in ("tools/review_surface.json", "ref.py", "api.py"):
                digest = hashlib.sha256(path.encode("utf-8")).hexdigest()
                with self.subTest(path=path):
                    self.assertIn(f"[`{path}`]({pr_url}/files#diff-{digest})", res.stdout)
            empty_url = self.run_cli(
                "--root", str(root), "--pr-url", "", "--diff-files", "ref.py",
            )
            self.assertEqual(empty_url.returncode, 0, empty_url.stderr)
            self.assertIn("| `ref.py` |", empty_url.stdout)


if __name__ == "__main__":
    unittest.main()
