"""Check which Actions cache entries tools/prune_caches.py would delete."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
H1, H2, H3 = "1" * 64, "2" * 64, "3" * 64
MAIN = "refs/heads/main"
NOW = "2026-11-18T12:00:00Z"


def entry(id, key, created, ref=MAIN, accessed=None, version="v1"):
    return {"id": id, "key": key, "ref": ref, "version": version,
            "createdAt": created, "lastAccessedAt": accessed or created,
            "sizeInBytes": id * 1000000}


ENTRIES = [
    # Superseded family member: only the newest survives.
    entry(1, f"ccache-asan-{H3}-{H1}", "2026-11-17T20:00:00Z"),
    entry(2, f"ccache-asan-{H3}-{H2}", "2026-11-18T09:00:00Z"),
    # An older entry in its 30-minute grace period is kept.
    entry(3, f"ccache-mac-{H1}", "2026-11-18T11:40:00Z"),
    entry(4, f"ccache-mac-{H2}", "2026-11-18T11:50:00Z"),
    # Keys without a hex suffix are never deleted.
    entry(5, "emsdk-Linux-X64-4.0.8-v1", "2026-11-10T00:00:00Z"),
    entry(6, "emsdk-Linux-X64-6.0.6-v1", "2026-11-17T00:00:00Z"),
    entry(7, "pdb-lite-abc-2", "2026-11-10T00:00:00Z"),
    entry(8, "pdb-lite-abc-2", "2026-11-17T00:00:00Z"),
    # A different version is a different restorer, not a newer copy.
    entry(9, f"deps-Linux-{H1}", "2026-11-17T00:00:00Z", version="a"),
    entry(10, f"deps-Linux-{H1}", "2026-11-18T00:00:00Z", version="b"),
    # Read after its newer sibling existed: another job still uses it.
    entry(11, f"R-4.6.2-1-{H1}", "2026-11-17T00:00:00Z",
          accessed="2026-11-18T06:00:00Z"),
    entry(12, f"R-4.6.2-1-{H2}", "2026-11-18T05:00:00Z"),
    # A partial seed joins its family in both orders.
    entry(13, f"clang-v6-{H3}-{H1}", "2026-11-17T00:00:00Z"),
    entry(14, f"clang-v6-{H3}-{H2}-partial-19876543210",
          "2026-11-18T01:00:00Z"),
    entry(15, f"clang-v6-{H1}-{H1}-partial-19876543210",
          "2026-11-17T00:00:00Z"),
    entry(16, f"clang-v6-{H1}-{H2}", "2026-11-18T01:00:00Z"),
    # A decimal run id alone is not a hex suffix.
    entry(17, "win-setup-ocaml-44205670876", "2026-11-10T00:00:00Z"),
    entry(18, "win-setup-ocaml-44213147532", "2026-11-17T00:00:00Z"),
    # Pull-request entries go once the pull request is closed or merged.
    entry(19, f"ccache-asan-{H3}-{H1}", "2026-11-18T11:59:00Z",
          ref="refs/pull/568/merge"),
    entry(20, f"ccache-asan-{H3}-{H1}", "2026-11-18T00:00:00Z",
          ref="refs/pull/576/merge"),
    entry(21, "emsdk-Linux-X64-6.0.6-v1", "2026-11-18T00:00:00Z",
          ref="refs/pull/568/merge"),
    # A branch's entries go once the branch is deleted, which GitHub does
    # when its pull request merges, or once no run has read them for 3 hours.
    entry(22, f"ccache-asan-{H3}-{H1}", "2026-11-01T00:00:00Z",
          ref="refs/heads/feature"),
    entry(23, f"ccache-asan-{H3}-{H1}", "2026-11-18T11:00:00Z",
          ref="refs/heads/fix/merged"),
    # Tags are left alone.
    entry(24, f"ccache-asan-{H3}-{H1}", "2026-11-01T00:00:00Z",
          ref="refs/tags/v0.28.1"),
    # setup-msys2 ends its keys in files:<hash>, with a colon before the hash.
    entry(25, f"msys2-pkgs-upd:true-conf:6cbf1072-files:{H1}",
          "2026-11-17T00:00:00Z"),
    entry(26, f"msys2-pkgs-upd:true-conf:6cbf1072-files:{H2}",
          "2026-11-18T00:00:00Z"),
    # Another package set (conf) or update setting is another family.
    entry(27, f"msys2-pkgs-upd:false-conf:6cbf1072-files:{H1}",
          "2026-11-16T00:00:00Z"),
    entry(28, f"msys2-pkgs-upd:true-conf:a29871b4-files:{H1}",
          "2026-11-16T00:00:00Z"),
    # A job that still restores the older entry keeps it.
    entry(29, f"msys2-pkgs-upd:true-conf:d9db5492-files:{H1}",
          "2026-11-17T00:00:00Z", accessed="2026-11-18T06:00:00Z"),
    entry(30, f"msys2-pkgs-upd:true-conf:d9db5492-files:{H2}",
          "2026-11-18T00:00:00Z"),
    # Within one open pull request, only the newest family member survives.
    entry(31, f"ccache-delta-manylinux-release-clang-v6-{H3}-{H1}",
          "2026-11-18T08:00:00Z", ref="refs/pull/576/merge"),
    entry(32, f"ccache-delta-manylinux-release-clang-v6-{H3}-{H2}",
          "2026-11-18T10:00:00Z", ref="refs/pull/576/merge"),
    # Each pull request is its own group, and main's newer entry does not
    # supersede a pull request's.
    entry(33, f"ccache-delta-manylinux-release-clang-v6-{H3}-{H1}",
          "2026-11-18T08:00:00Z", ref="refs/pull/577/merge"),
    entry(34, f"cargo-target-win_amd64-2026112520dd-{H1}",
          "2026-11-17T00:00:00Z", ref="refs/pull/577/merge"),
    entry(35, f"cargo-target-win_amd64-2026112520dd-{H2}",
          "2026-11-18T00:00:00Z"),
    # The grace period and a later read protect pull-request entries too.
    entry(36, f"ccache-delta-asan-clang-o1-g1-v3-{H3}-{H1}",
          "2026-11-18T11:40:00Z", ref="refs/pull/577/merge"),
    entry(37, f"ccache-delta-asan-clang-o1-g1-v3-{H3}-{H2}",
          "2026-11-18T11:50:00Z", ref="refs/pull/577/merge"),
    entry(38, f"ccache-delta-win_amd64-ucrt64-release-v2-{H3}-{H1}",
          "2026-11-17T00:00:00Z", ref="refs/pull/577/merge",
          accessed="2026-11-18T09:00:00Z"),
    entry(39, f"ccache-delta-win_amd64-ucrt64-release-v2-{H3}-{H2}",
          "2026-11-18T08:00:00Z", ref="refs/pull/577/merge"),
    # The rustc cache key (date and short hash) stays in the family, so a
    # new toolchain does not supersede the old one's entry.
    entry(40, f"cargo-target-win_amd64-2026100720dd-{H1}",
          "2026-11-16T00:00:00Z"),
    # The embedded compiler payload: its week is part of the family.
    entry(41, f"windows-embed-payload-v1-2.5.2-5.5.2-{H1[:40]}-2026-46-{H1}",
          "2026-11-16T00:00:00Z"),
    entry(42, f"windows-embed-payload-v1-2.5.2-5.5.2-{H1[:40]}-2026-47-{H1}",
          "2026-11-17T00:00:00Z"),
    entry(43, f"windows-embed-payload-v1-2.5.2-5.5.2-{H1[:40]}-2026-47-{H2}",
          "2026-11-18T00:00:00Z"),
    # The ASan job's partial keys also end in the run attempt.
    entry(45, f"ccache-asan-{H3}-{H1}-partial-19876543210-1",
          "2026-11-18T08:00:00Z"),
    # A branch entry that a run read within the last 3 hours stays.
    entry(44, f"ccache-asan-{H3}-{H2}", "2026-11-01T00:00:00Z",
          ref="refs/heads/feature", accessed="2026-11-18T09:30:00Z"),
]
PR_STATES = {"568": "closed", "576": "open", "577": "open"}
BRANCHES = {"feature": True, "fix/merged": False}


class PrunePlanTest(unittest.TestCase):
    def plan(self, *extra):
        with tempfile.TemporaryDirectory() as tmp:
            entries = Path(tmp) / "entries.json"
            states = Path(tmp) / "states.json"
            branches = Path(tmp) / "branches.json"
            entries.write_text(json.dumps(ENTRIES))
            states.write_text(json.dumps(PR_STATES))
            branches.write_text(json.dumps(BRANCHES))
            result = subprocess.run(
                [sys.executable, str(ROOT / "tools/prune_caches.py"),
                 "--dry-run", "--entries", str(entries),
                 "--pr-states", str(states), "--branches", str(branches),
                 "--now", NOW, *extra],
                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_deletes_exactly_the_superseded_and_dead_entries(self):
        deleted = {int(line.split()[1]) for line in self.plan().splitlines()
                   if line.startswith("delete ")}
        self.assertEqual(deleted, {1, 13, 15, 19, 21, 22, 23, 25, 31, 42, 45})

    def test_reports_the_total_freed(self):
        self.assertIn("would free 257.0 MB", self.plan())


if __name__ == "__main__":
    unittest.main()
