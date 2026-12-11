#!/usr/bin/env python3
"""Keep a pull request's ccache objects as a delta on top of main's cache.

A pull request restores main's compiler cache, then this delta: the files
that its own earlier runs added to that cache or changed. GitHub restores a
key from the pull request's own scope before main's, so saving the whole
cache from a pull request would hide every newer archive that main saves.

  snapshot CCACHE_DIR SNAPSHOT_FILE
      Record the time, and the relative path and size of every file in
      CCACHE_DIR.
  collect CCACHE_DIR SNAPSHOT_FILE DELTA_DIR [--output FILE]
      Empty DELTA_DIR, then copy into it every file that is new or whose
      size changed since the snapshot, and that was written or read after
      it. --output appends files=N and bytes=N to FILE (for $GITHUB_OUTPUT).
  apply DELTA_DIR CCACHE_DIR
      Copy the delta's files into CCACHE_DIR, replacing any that exist.
      Run it after the snapshot: the copies keep their old mtimes, so a
      delta file that the build does not read is not collected again.
  trim CCACHE_DIR SNAPSHOT_FILE
      Delete every file that the snapshot lists with the same size and that
      nothing wrote or read since. A main build that compiles the full
      target set then saves only the objects that its sources still use.

ccache (3.7 and 4.x) sets a file's mtime to the current time whenever a
hit reads it, and the cache actions keep mtimes, so a file older than the
snapshot was not used by the build that ran after it.

ccache's bookkeeping is never collected: the statistics and configuration
files, CACHEDIR.TAG, lock files and the top-level tmp/ directory, which
holds temporary files and the inode cache. A result or manifest file is
content-addressed, so overlaying it on another cache is safe.
"""
import argparse
import json
import os
import shutil
import sys
import time

SKIP_NAMES = {"stats", "ccache.conf", "CACHEDIR.TAG"}
SKIP_SUFFIXES = (".lock", ".alive")


def skipped(relative):
    parts = relative.split("/")
    name = parts[-1]
    return (parts[0] == "tmp" or name in SKIP_NAMES
            or name.endswith(SKIP_SUFFIXES) or ".tmp." in name)


def files(root):
    """Map each kept file's relative path (with /) to (size, mtime)."""
    found = {}
    for directory, _, names in os.walk(root):
        for name in names:
            path = os.path.join(directory, name)
            if not os.path.isfile(path) or os.path.islink(path):
                continue
            relative = os.path.relpath(path, root).replace(os.sep, "/")
            if not skipped(relative):
                stat = os.stat(path)
                found[relative] = (stat.st_size, stat.st_mtime)
    return found


def load(path):
    with open(path) as f:
        data = json.load(f)
    return data["time"], data["sizes"]


def copy(source_root, relative, target_root):
    # Keep the mtime: ccache evicts the least recently used files first.
    target = os.path.join(target_root, *relative.split("/"))
    os.makedirs(os.path.dirname(target), exist_ok=True)
    shutil.copy2(os.path.join(source_root, *relative.split("/")), target)


def snapshot(args):
    # Whole seconds, rounded down, in case a file system truncates mtimes.
    data = {"time": int(time.time()),
            "sizes": {relative: size for relative, (size, _)
                      in files(args.ccache_dir).items()}}
    with open(args.snapshot, "w") as f:
        json.dump(data, f)


def collect(args):
    since, before = load(args.snapshot)
    shutil.rmtree(args.delta_dir, ignore_errors=True)
    os.makedirs(args.delta_dir)
    count = size = 0
    for relative, (length, mtime) in sorted(files(args.ccache_dir).items()):
        if before.get(relative) != length and mtime >= since:
            copy(args.ccache_dir, relative, args.delta_dir)
            count += 1
            size += length
    print(f"collected {count} files, {size / 1e6:.1f} MB into "
          f"{args.delta_dir}")
    if args.output:
        with open(args.output, "a") as f:
            f.write(f"files={count}\nbytes={size}\n")


def apply(args):
    delta = files(args.delta_dir)
    for relative in delta:
        copy(args.delta_dir, relative, args.ccache_dir)
    size = sum(length for length, _ in delta.values())
    print(f"applied {len(delta)} files, {size / 1e6:.1f} MB "
          f"to {args.ccache_dir}")


def trim(args):
    since, before = load(args.snapshot)
    count = size = 0
    for relative, (length, mtime) in sorted(files(args.ccache_dir).items()):
        if before.get(relative) == length and mtime < since:
            os.remove(os.path.join(args.ccache_dir, *relative.split("/")))
            count += 1
            size += length
    print(f"trimmed {count} unused files, {size / 1e6:.1f} MB from "
          f"{args.ccache_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("snapshot")
    command.add_argument("ccache_dir")
    command.add_argument("snapshot")
    command.set_defaults(run=snapshot)
    command = commands.add_parser("collect")
    command.add_argument("ccache_dir")
    command.add_argument("snapshot")
    command.add_argument("delta_dir")
    command.add_argument("--output")
    command.set_defaults(run=collect)
    command = commands.add_parser("apply")
    command.add_argument("delta_dir")
    command.add_argument("ccache_dir")
    command.set_defaults(run=apply)
    command = commands.add_parser("trim")
    command.add_argument("ccache_dir")
    command.add_argument("snapshot")
    command.set_defaults(run=trim)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    sys.exit(main())
