#!/usr/bin/env python3
"""Generate the MIR test corpus from its checked-in Stan sources."""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import pathlib
import re
import subprocess


REPO = pathlib.Path(__file__).resolve().parents[1]

# These are source-level lit corpora. The lit runner compiles them when each
# test runs, so also materializing their MIR in tests/fixtures only makes
# every ordinary build process a large duplicate corpus.
SOURCE_ONLY_PATTERN = re.compile(
    r"(?:builtin|density)_signatures_[0-9]+\.stan\Z")

# Fixtures all compile with the single shipping pipeline (stanc3's O1 optimizer
# has been retired, so --passes none and --passes o1 emit identical split MIR).


def fixture_sources(source_dir: pathlib.Path) -> list[pathlib.Path]:
    return [source for source in sorted(source_dir.glob("*.stan"))
            if SOURCE_ONLY_PATTERN.fullmatch(source.name) is None]


def generate(compiler: pathlib.Path, stan: pathlib.Path,
             output: pathlib.Path) -> None:
    completed = subprocess.run(
        [str(compiler), "--emit-mir", stan.relative_to(REPO).as_posix()],
        cwd=REPO,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    # The compiler's warnings are expected for many fixtures; show its
    # output only when it fails.
    if completed.returncode:
        raise RuntimeError(f"{stan}: {completed.stderr.decode(errors='replace')}")

    text = completed.stdout
    if output.exists() and output.read_bytes() == text:
        # The build rule also depends on this script and the compiler. Refresh
        # an unchanged output so make/ninja does not rerun the whole corpus on
        # every build after either input changes.
        output.touch()
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_bytes(text)
    temporary.replace(output)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stanli-check", type=pathlib.Path,
                        help="the stanli_check executable that compiles "
                        "each fixture (stanli_check --emit-mir)")
    parser.add_argument("--source-dir", default="tests/fixtures",
                        type=pathlib.Path)
    parser.add_argument("--output-dir", default="tests/fixtures",
                        type=pathlib.Path)
    parser.add_argument("--list-sources", action="store_true",
                        help="print the fixture sources and exit")
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()

    source_dir = (REPO / args.source_dir).resolve()
    output_dir = (REPO / args.output_dir).resolve()
    sources = fixture_sources(source_dir)
    if not sources:
        parser.error(f"no .stan fixtures found in {source_dir}")
    if args.list_sources:
        for source in sources:
            print(source)
        return 0

    if args.stanli_check is None or not args.stanli_check.is_file():
        parser.error(f"stanli_check not found: {args.stanli_check}")
    compiler = args.stanli_check.expanduser().resolve()

    # *.tmir.sexp is the stock stanc corpus that this one replaced.
    expected = {f"{stan.stem}.mir" for stan in sources}
    for stale in [*output_dir.glob("*.mir"), *output_dir.glob("*.tmir.sexp")]:
        if stale.name not in expected:
            stale.unlink()

    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        for done in [pool.submit(generate, compiler, stan,
                                 output_dir / f"{stan.stem}.mir")
                     for stan in sources]:
            done.result()
    print(f"generated {len(sources)} MIR fixtures in {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
