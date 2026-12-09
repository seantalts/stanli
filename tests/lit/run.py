#!/usr/bin/env python3
"""Run one source-level Stanli lit test.

Each marked ``.stan`` case carries its expectation and optional JSON data in
comments:

    // STANLI-LIT: PASS
    // STANLI-LIT-EXPECT: OK
    // STANLI-LIT-DATA: {"N": 3}

Known gaps use ``XFAIL``.  Matching XFAILs pass the CTest invocation; a changed
result fails it so the case must be reviewed and promoted when the gap closes.

A case can also assert the write_array column names at the check point,
comma separated:

    // STANLI-LIT-WANAMES: g:1,g:2.1,g:2.2
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import tempfile

PREFIX = "// STANLI-LIT: "
EXPECT_PREFIX = "// STANLI-LIT-EXPECT: "
DATA_PREFIX = "// STANLI-LIT-DATA: "
TIMEOUT_PREFIX = "// STANLI-LIT-TIMEOUT: "
# The legacy graph engine's pass dumps, which CHECK directives matched, were
# deleted with it. A case that still names them is refused.
REMOVED_PREFIXES = ("// STANLI-LIT-DUMP:", "// STANLI-LIT-CHECK")
WANAMES_PREFIX = "// STANLI-LIT-WANAMES:"


def directive(lines: list[str], prefix: str) -> str | None:
    values = [line[len(prefix):].strip() for line in lines
              if line.startswith(prefix)]
    if len(values) > 1:
        raise ValueError(f"duplicate {prefix.strip()} directive")
    return values[0] if values else None


def wa_names(stdout: str) -> str:
    for line in stdout.splitlines():
        if line == "WANAMES" or line.startswith("WANAMES "):
            return line[len("WANAMES"):].strip()
    return "no write_array row"


def result_line(completed: subprocess.CompletedProcess[str]) -> str:
    for line in reversed(completed.stdout.splitlines()):
        if line.startswith(("OK ", "COMPILE_FAIL ", "EVAL_FAIL ")):
            return line
    if completed.returncode < 0:
        return f"CRASH signal={-completed.returncode}"
    return f"NO_RESULT returncode={completed.returncode}"


def matches(expect: str, result: str, returncode: int) -> bool:
    if expect == "OK":
        return returncode == 0 and result.startswith("OK ")
    if expect == "CRASH":
        # POSIX reports a signal as a negative code; Windows reports an
        # exception status as a nonzero unsigned-looking value. In both cases
        # a crash has no stanli_check result line. A future checked rejection
        # produces EVAL_FAIL and deliberately stops matching this XFAIL.
        return returncode != 0 and result.startswith(("CRASH ", "NO_RESULT "))
    return returncode != 0 and expect in result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("case", type=pathlib.Path)
    parser.add_argument("stanli_check", type=pathlib.Path)
    parser.add_argument("--discover", action="store_true")
    parser.add_argument("--interp", action="store_true",
                        help="run the whole model through the MIR "
                        "interpreter (stanli_check --interp)")
    args = parser.parse_args()

    try:
        source_text = args.case.read_text(encoding="utf-8")
        lines = source_text.splitlines()
        status = directive(lines, PREFIX)
        expect = directive(lines, EXPECT_PREFIX)
        data_text = directive(lines, DATA_PREFIX) or "{}"
        timeout_text = directive(lines, TIMEOUT_PREFIX) or "30"
        want_names = directive(lines, WANAMES_PREFIX)
        if any(line.startswith(REMOVED_PREFIXES) for line in lines):
            raise ValueError("STANLI-LIT-DUMP and STANLI-LIT-CHECK were "
                             "removed with the graph engine's pass dumps")
        if status not in {"PASS", "XFAIL"}:
            raise ValueError("STANLI-LIT must be PASS or XFAIL")
        if not expect:
            raise ValueError("missing STANLI-LIT-EXPECT directive")
        data = json.loads(data_text)
        timeout = float(timeout_text)
        if timeout <= 0:
            raise ValueError("STANLI-LIT-TIMEOUT must be positive")
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"FAIL {args.case}: {error}")
        return 1

    if not args.stanli_check.is_file():
        print(f"FAIL missing stanli_check executable: {args.stanli_check}")
        return 1

    # The source and its data go to a temporary directory so a run never
    # dirties the checkout.
    with tempfile.TemporaryDirectory(prefix="stanli-lit-") as tmp:
        root = pathlib.Path(tmp)
        source = root / args.case.name
        data_path = root / f"{args.case.stem}.json"
        source.write_text(source_text, encoding="utf-8")
        data_path.write_text(json.dumps(data), encoding="utf-8")
        command = [str(args.stanli_check), str(source), str(data_path)]
        if args.interp:
            command.append("--interp")
        if want_names is not None:
            command.append("--wa-values")
        try:
            completed = subprocess.run(
                command,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            print(f"FAIL {args.case}: timed out after {timeout:g} seconds")
            return 1

    result = result_line(completed)

    if args.discover:
        print(f"{args.case}: {result}")
        return 0

    if want_names is not None and wa_names(completed.stdout) != want_names:
        print(f"FAIL {args.case}: write_array names "
              f"{wa_names(completed.stdout)!r}, expected {want_names!r}")
        return 1

    if matches(expect, result, completed.returncode):
        print(f"{status} {args.case}: {result}")
        return 0
    label = "FAIL" if status == "PASS" else "XPASS"
    print(f"{label} {args.case}: expected {expect!r}; got {result}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
