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
import math
import pathlib
import subprocess
import tempfile

PREFIX = "// STANLI-LIT: "
EXPECT_PREFIX = "// STANLI-LIT-EXPECT: "
DATA_PREFIX = "// STANLI-LIT-DATA: "
TIMEOUT_PREFIX = "// STANLI-LIT-TIMEOUT: "
ALLOW_NONFINITE_PREFIX = "// STANLI-LIT-ALLOW-NONFINITE"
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


def load_status(status_path: pathlib.Path) -> tuple[dict | None, list[dict]]:
    if not status_path.is_file():
        return None, []
    compile_rec = None
    points = []
    for raw in status_path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        rec = json.loads(raw)
        if rec.get("record") == "compile":
            compile_rec = rec
        elif rec.get("record") == "point":
            points.append(rec)
    return compile_rec, points


def wa_names(points: list[dict], stdout: str) -> str:
    if points:
        pt = points[0]
        wa_meta = pt.get("write_array") or {}
        if wa_meta.get("ok") is False:
            return f"FAIL {wa_meta.get('message', '')}".strip()
        wa = pt.get("wa")
        if isinstance(wa, dict) and isinstance(wa.get("names"), list):
            return ",".join(wa["names"])
        return "no write_array row"
    for line in stdout.splitlines():
        if line == "WANAMES" or line.startswith("WANAMES "):
            return line[len("WANAMES"):].strip()
    return "no write_array row"


def result_from_status(
    compile_rec: dict | None,
    points: list[dict],
    completed: subprocess.CompletedProcess[str],
    allow_nonfinite: bool,
) -> str:
    if completed.returncode < 0:
        return f"CRASH signal={-completed.returncode}"
    if compile_rec is not None and compile_rec.get("ok") is False:
        if completed.returncode == 0:
            return "MISSING_STATUS compile_ok=False"
        return f"COMPILE_FAIL {compile_rec.get('message', '').splitlines()[0] if compile_rec.get('message') else ''}".strip()
    if compile_rec is None or not points:
        if completed.returncode == 0:
            return "MISSING_STATUS"
        for line in reversed(completed.stdout.splitlines()):
            if line.startswith(("OK ", "COMPILE_FAIL ", "EVAL_FAIL ")):
                return line
        return f"NO_RESULT returncode={completed.returncode}"
    if compile_rec.get("ok") is not True:
        return f"MISSING_STATUS compile_ok={compile_rec.get('ok')!r}"
    for pt in points:
        if pt.get("ok") is not True:
            msg = str(pt.get("message", "")).splitlines()
            return f"EVAL_FAIL {msg[0] if msg else ''}".strip()
    for pt in points:
        wa_meta = pt.get("write_array")
        if isinstance(wa_meta, dict) and wa_meta.get("ok") is False:
            msg = str(wa_meta.get("message", "")).splitlines()
            return f"WA_FAIL {msg[0] if msg else ''}".strip()
    if not allow_nonfinite:
        for pt in points:
            vals = pt.get("lp_grad") or []
            for idx, raw in enumerate(vals):
                try:
                    fv = float(raw)
                except ValueError:
                    return f"NONFINITE_{'LP' if idx == 0 else f'GRAD[{idx - 1}]'} {raw}"
                if not math.isfinite(fv):
                    what = "LP" if idx == 0 else f"GRAD[{idx - 1}]"
                    return f"NONFINITE_{what} {raw}"
    first_vals = " ".join(str(x) for x in (points[0].get("lp_grad") or []))
    return f"OK {first_vals}".strip()


def matches(expect: str, result: str, returncode: int) -> bool:
    if expect == "OK":
        return returncode == 0 and result.startswith("OK ")
    if expect.startswith("WA_FAIL"):
        # stanli_check exits 0 when lp/grad evaluation succeeded and only
        # write_array threw; result_from_status surfaces that as WA_FAIL.
        return result.startswith("WA_FAIL") and expect in result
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
    args = parser.parse_args()

    try:
        source_text = args.case.read_text(encoding="utf-8")
        lines = source_text.splitlines()
        status = directive(lines, PREFIX)
        expect = directive(lines, EXPECT_PREFIX)
        data_text = directive(lines, DATA_PREFIX) or "{}"
        timeout_text = directive(lines, TIMEOUT_PREFIX) or "30"
        want_names = directive(lines, WANAMES_PREFIX)
        allow_nonfinite = any(line.startswith(ALLOW_NONFINITE_PREFIX) for line in lines)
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
        status_path = root / "status.jsonl"
        source.write_text(source_text, encoding="utf-8")
        data_path.write_text(json.dumps(data), encoding="utf-8")
        command = [str(args.stanli_check), str(source), str(data_path),
                   "--status-json", str(status_path)]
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
        try:
            compile_rec, points = load_status(status_path)
        except (OSError, json.JSONDecodeError) as error:
            print(f"FAIL {args.case}: malformed status JSON: {error}")
            return 1

    result = result_from_status(compile_rec, points, completed, allow_nonfinite)

    if args.discover:
        print(f"{args.case}: {result}")
        return 0

    if want_names is not None and wa_names(points, completed.stdout) != want_names:
        print(f"FAIL {args.case}: write_array names "
              f"{wa_names(points, completed.stdout)!r}, expected {want_names!r}")
        return 1

    if matches(expect, result, completed.returncode):
        print(f"{status} {args.case}: {result}")
        return 0
    label = "FAIL" if status == "PASS" else "XPASS"
    print(f"{label} {args.case}: expected {expect!r}; got {result}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
