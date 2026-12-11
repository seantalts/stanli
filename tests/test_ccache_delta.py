"""Check which ccache files tools/ccache_delta.py carries between runs."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest


ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools/ccache_delta.py"), *map(str, args)],
        capture_output=True, text=True)
    if result.returncode != 0:
        raise AssertionError(result.stderr)
    return result.stdout


def write(root, relative, text, old=False):
    """Write a file; an old one looks like it came from a restored archive."""
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    if old:
        stamp = time.time() - 86400
        os.utime(path, (stamp, stamp))


def touch(root, relative):
    """What a ccache hit does to the files that it reads."""
    os.utime(root / relative, None)


def tree(root):
    if not root.exists():
        return {}
    return {str(path.relative_to(root)).replace("\\", "/"): path.read_text()
            for path in root.rglob("*") if path.is_file()}


class CcacheDeltaTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cache = self.root / "ccache"
        self.delta = self.root / "delta"
        self.snapshot = self.root / "snapshot.json"

    def tearDown(self):
        self.tmp.cleanup()

    def test_collects_new_and_resized_files_only(self):
        # The layout of ccache 4.x local storage.
        write(self.cache, "a/b/kept", "same", old=True)
        write(self.cache, "a/b/grown", "old", old=True)
        write(self.cache, "a/stats", "1", old=True)
        write(self.cache, "a/CACHEDIR.TAG", "tag", old=True)
        run("snapshot", self.cache, self.snapshot)
        write(self.cache, "a/b/grown", "older")
        write(self.cache, "a/b/kept", "SAME")
        write(self.cache, "c/d/new", "object")
        # Bookkeeping that must never be overlaid on another cache.
        write(self.cache, "a/stats", "22")
        write(self.cache, "c/stats", "1")
        write(self.cache, "c/d/stats", "1")
        write(self.cache, "c/CACHEDIR.TAG", "tag")
        write(self.cache, "ccache.conf", "max_size = 1G")
        write(self.cache, "c/d/new.lock", "")
        write(self.cache, "c/d/new.alive", "")
        write(self.cache, "c/d/x.tmp.123", "partial")
        write(self.cache, "tmp/inode-cache-64.v3", "inodes")
        write(self.cache, "tmp/.cleaned", "")
        write(self.delta, "stale", "from an older run")
        output = self.root / "github_output"
        printed = run("collect", self.cache, self.snapshot, self.delta,
                      "--output", output)
        self.assertEqual(tree(self.delta),
                         {"a/b/grown": "older", "c/d/new": "object"})
        self.assertIn("collected 2 files", printed)
        self.assertEqual(output.read_text(), "files=2\nbytes=11\n")

    def test_apply_overlays_the_delta(self):
        write(self.cache, "a/b/kept", "main")
        write(self.cache, "a/b/replaced", "main")
        write(self.delta, "a/b/replaced", "pull request")
        write(self.delta, "e/f/added", "pull request")
        run("apply", self.delta, self.cache)
        self.assertEqual(tree(self.cache), {"a/b/kept": "main",
                                            "a/b/replaced": "pull request",
                                            "e/f/added": "pull request"})

    def test_collects_only_the_delta_files_that_the_build_read(self):
        write(self.cache, "a/b/main", "main", old=True)
        run("snapshot", self.cache, self.snapshot)
        # An earlier push's delta, applied after the snapshot with its
        # archived mtimes.
        write(self.delta, "c/d/used", "pull request", old=True)
        write(self.delta, "c/d/unused", "pull request", old=True)
        run("apply", self.delta, self.cache)
        touch(self.cache, "c/d/used")
        write(self.cache, "e/f/compiled", "object")
        run("collect", self.cache, self.snapshot, self.delta)
        self.assertEqual(tree(self.delta), {"c/d/used": "pull request",
                                            "e/f/compiled": "object"})

    def test_trim_deletes_restored_files_that_the_build_did_not_read(self):
        write(self.cache, "a/b/used", "used", old=True)
        write(self.cache, "a/b/unused", "unused", old=True)
        write(self.cache, "a/b/grown", "old", old=True)
        write(self.cache, "a/stats", "1", old=True)
        write(self.cache, "a/CACHEDIR.TAG", "tag", old=True)
        write(self.cache, "ccache.conf", "", old=True)
        write(self.cache, "tmp/inode-cache-64.v3", "inodes", old=True)
        run("snapshot", self.cache, self.snapshot)
        touch(self.cache, "a/b/used")
        write(self.cache, "a/b/grown", "older")
        write(self.cache, "c/d/new", "object")
        # A new file with an old mtime is not the snapshot's to delete.
        write(self.cache, "c/d/new-old", "object", old=True)
        printed = run("trim", self.cache, self.snapshot)
        self.assertIn("trimmed 1 unused files", printed)
        self.assertEqual(set(tree(self.cache)), {
            "a/b/used", "a/b/grown", "a/stats", "a/CACHEDIR.TAG",
            "ccache.conf", "tmp/inode-cache-64.v3", "c/d/new", "c/d/new-old"})

    def test_missing_directories_are_empty(self):
        # Main's cache missed and the pull request has no delta yet.
        run("snapshot", self.cache, self.snapshot)
        self.assertIn("applied 0 files", run("apply", self.delta, self.cache))
        write(self.cache, "a/b/new", "object")
        run("collect", self.cache, self.snapshot, self.delta)
        self.assertEqual(tree(self.delta), {"a/b/new": "object"})

    def test_an_unchanged_cache_gives_an_empty_delta(self):
        write(self.cache, "a/b/kept", "same", old=True)
        run("snapshot", self.cache, self.snapshot)
        output = self.root / "github_output"
        run("collect", self.cache, self.snapshot, self.delta, "--output", output)
        self.assertEqual(tree(self.delta), {})
        self.assertTrue(self.delta.is_dir())
        self.assertEqual(output.read_text(), "files=0\nbytes=0\n")


if __name__ == "__main__":
    unittest.main()
