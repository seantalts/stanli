#!/usr/bin/env python3
"""Delete superseded GitHub Actions cache entries.

Many cache keys end in a content hash, so every change to the hashed files
leaves the previous entry behind until LRU eviction removes it. That
eviction does not know which entries are current and has removed the main
Clang ccache that pull requests restore. This script deletes every entry
of a key family except the newest, on main and within each open pull
request, every entry that belongs to a closed or merged pull request, and
every entry of a branch that no longer exists or that no run has read for
3 hours. A workflow_dispatch run on a branch saves entries under that
branch, which only a later run on the same branch can read, and GitHub
deletes the branch when its pull request merges.

A family is the key without its trailing hex hash, which follows a `-` or a
`:`, and without a `-partial-<run id>` or `-partial-<run id>-<attempt>`
suffix. Keys without such a hash are never deleted. Within one ref (main
or one pull request), an entry is kept when it is less than 30 minutes
old, when a job read it after a newer family member existed (two jobs
share the prefix), or when its version differs from the newest member's
(a different set of paths). .github/actions/drop-superseded-caches applies
the same rule right after a job saves on main.
"""
import argparse
from datetime import datetime, timedelta, timezone
import json
import os
import re
import subprocess
import sys

MAIN = "refs/heads/main"
GRACE = timedelta(minutes=30)
BRANCH_IDLE = timedelta(hours=3)
# The seed ends partial keys in a run id, the ASan job in a run id and attempt.
PARTIAL = re.compile(r"-partial-[0-9]+(?:-[0-9]+)?$")
# setup-msys2 writes a colon before its hash (`...-files:<hash>`).
HASH = re.compile(r"[-:][0-9a-f]{16,}$")
PULL = re.compile(r"^refs/pull/([0-9]+)/merge$")
BRANCH = re.compile(r"^refs/heads/(.+)$")


def when(text):
    # Seconds are precise enough, and older Pythons reject 5-digit fractions.
    return datetime.strptime(text[:19], "%Y-%m-%dT%H:%M:%S").replace(
        tzinfo=timezone.utc)


def family(key):
    base = PARTIAL.sub("", key)
    stripped = HASH.sub("", base)
    return stripped if stripped != base else None


def plan(entries, pr_state, branch_exists, now):
    """Return (entry, reason) pairs to delete. pr_state maps a PR number to
    its state, and branch_exists a branch name to whether it exists."""
    doomed = []
    groups = {}
    for item in entries:
        ref = item["ref"]
        pull = PULL.match(ref)
        if pull and pr_state(pull[1]) == "closed":
            doomed.append((item, f"pull request {pull[1]} is closed"))
            continue
        if ref == MAIN or pull:
            name = family(item["key"])
            if name is not None:
                groups.setdefault((ref, name, item["version"]),
                                  []).append(item)
            continue
        match = BRANCH.match(ref)
        if match and not branch_exists(match[1]):
            doomed.append((item, f"branch {match[1]} is deleted"))
        elif match and now - when(item["lastAccessedAt"]) > BRANCH_IDLE:
            doomed.append((item, f"branch {match[1]} entry unread for 3 hours"))
    for members in groups.values():
        members.sort(key=lambda item: when(item["createdAt"]))
        newest = members[-1]
        for item in members[:-1]:
            if now - when(item["createdAt"]) < GRACE:
                continue
            if when(item["lastAccessedAt"]) > when(newest["createdAt"]):
                print(f"keep {item['id']} (read after newer entry) "
                      f"{item['key']}")
                continue
            doomed.append((item, f"superseded by {newest['id']}"))
    return doomed


def gh(*args):
    return subprocess.run(["gh", *args], check=True, capture_output=True,
                          text=True).stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--entries", help="cache list JSON instead of gh")
    parser.add_argument("--pr-states", help="PR number -> state JSON")
    parser.add_argument("--branches", help="branch name -> exists JSON")
    parser.add_argument("--now", help="ISO time instead of the clock")
    args = parser.parse_args()

    if args.entries:
        with open(args.entries) as f:
            entries = json.load(f)
    else:
        entries = json.loads(gh(
            "cache", "list", "-R", args.repo, "-L", "1000", "--json",
            "id,key,ref,version,createdAt,lastAccessedAt,sizeInBytes"))
    states = {}
    if args.pr_states:
        with open(args.pr_states) as f:
            states = json.load(f)

    def pr_state(number):
        if number not in states:
            try:
                states[number] = gh("api", f"repos/{args.repo}/pulls/{number}",
                                    "-q", ".state").strip()
            except subprocess.CalledProcessError as error:
                print(f"keep pull request {number}: {error.stderr.strip()}")
                states[number] = "unknown"
        return states[number]

    branches = {}
    if args.branches:
        with open(args.branches) as f:
            branches = json.load(f)

    def branch_exists(name):
        if name not in branches:
            result = subprocess.run(
                ["gh", "api", f"repos/{args.repo}/branches/{name}",
                 "--silent"], capture_output=True, text=True)
            # Only a 404 means deleted; any other failure keeps the entry.
            branches[name] = not (result.returncode != 0
                                  and "HTTP 404" in result.stderr)
        return branches[name]

    now = when(args.now) if args.now else datetime.now(timezone.utc)
    freed = 0
    for item, reason in plan(entries, pr_state, branch_exists, now):
        size = item["sizeInBytes"] / 1e6
        print(f"delete {item['id']} {size:.1f} MB {item['ref']} "
              f"{item['key']} ({reason})")
        if not args.dry_run:
            try:
                gh("cache", "delete", "-R", args.repo, str(item["id"]))
            except subprocess.CalledProcessError as error:
                print(f"  failed: {error.stderr.strip()}")
                continue
        freed += item["sizeInBytes"]
    verb = "would free" if args.dry_run else "freed"
    print(f"{verb} {freed / 1e6:.1f} MB")


if __name__ == "__main__":
    sys.exit(main())
