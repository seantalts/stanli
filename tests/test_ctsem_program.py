"""ctsem's Kalman filter must stay a loop in the prepared program.

The numerical oracle cannot tell a retained loop from the same computation
unrolled over every row: the answers agree and only preparation time and
memory grow with the data. So this test reads the prepared log_prob program
that `execution_manifest --program` prints. The two entries share one model
and differ only in their data size, and both programs must hold the same
number of For loops and the same number of ops, under a fixed bound.
This replaces test_ctsem_engine.py, which read the legacy graph and ran only
in builds with developer switches.

Usage: test_ctsem_program.py STANLI_CHECK EXECUTION_MANIFEST
"""
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
# Measured 6308 ops (75 For loops) in the plain function of both entries
# on 2026-12-07. The bound leaves room for ordinary lowering changes; an
# unrolled filter would add ops for every row.
MAX_OPS = 8000


def log_prob_program(check, manifest, stan, work):
    mir = Path(work) / (stan.stem + ".mir")
    with mir.open("w") as out:
        subprocess.run([check, "--emit-mir", str(stan)], check=True,
                       stdout=out, stderr=subprocess.PIPE)
    text = subprocess.run([manifest, str(mir), str(stan.with_suffix(".json")),
                           "--program"],
                          check=True, text=True, capture_output=True).stdout
    sections = re.split(r"^(?=program )", text, flags=re.M)
    log_prob = [s for s in sections if s.startswith("program log_prob ")]
    assert len(log_prob) == 1, f"{stan.stem}: no log_prob program"
    return log_prob[0]


def plain_function(program):
    """The ops of the plain (value) function, which every run executes."""
    plain = int(re.search(r"^kind=\d+ plain=(\d+) ", program, re.M).group(1))
    parts = re.split(r"^(?=function \d+ )", program, flags=re.M)
    for part in parts:
        if part.startswith(f"function {plain} "):
            return [line for line in part.splitlines() if " = " in line]
    raise AssertionError("no plain function")


def main(check, manifest):
    directory = ROOT / "tests" / "ctsem"
    small = directory / "ctsem_ctsm.stan"
    large = directory / "ctsem_ctsm_400.stan"
    assert small.read_bytes() == large.read_bytes(), \
        "the two entries share one model"
    shapes = []
    with tempfile.TemporaryDirectory() as work:
        for stan in (small, large):
            ops = plain_function(log_prob_program(check, manifest, stan, work))
            loops = sum(" = For." in line for line in ops)
            assert loops >= 1, f"{stan.stem}: no For loop ({len(ops)} ops)"
            assert len(ops) <= MAX_OPS, \
                f"{stan.stem}: {len(ops)} ops, expected at most {MAX_OPS}"
            print(f"{stan.stem}: {loops} For loops, {len(ops)} ops")
            shapes.append((loops, len(ops)))
    assert shapes[0] == shapes[1], \
        f"the program grows with the data: {shapes[0]} then {shapes[1]}"


if __name__ == "__main__":
    main(*sys.argv[1:])
