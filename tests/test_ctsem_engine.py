"""ctsem's Kalman filter must lower to one retained loop at every data size.

The numerical oracle cannot tell a retained loop from the same computation
unrolled over every row: the answers agree and only preparation time and
memory grow with the data. The final log_prob graph is checked instead.

The loop computes its data-only body calls ahead: the StanLIR loop engine
records them in a table on the first evaluation and reads them back
afterwards. For the base entry the diagnostics must show the table pass on
with data-only calls, and the log density and gradient must equal a run
without the table pass bit for bit. (The post #4 entry is not run here: its
preparation takes several seconds.)
"""
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
STAGE = "log_prob:reduce"
MAX_OPS = 2000


def final_graph(check, stan, data):
    out = subprocess.run([check, str(stan), str(data), f"--dump-passes={STAGE}"],
                         check=True, text=True, capture_output=True).stdout
    lines = out.splitlines()
    first = lines.index(f";; {STAGE}")
    last = lines.index(f";; end {STAGE}", first)
    return lines[first + 1:last]


def first_gradient(check, stan, data, tables_off=False):
    env = dict(os.environ, STANLI_STRUCTURED_LOOP_DIAGNOSTICS="1")
    if tables_off:
        env["STANLI_NO_LOOP_TABLES"] = "1"
    run = subprocess.run([check, str(stan), str(data), "--point", "0"],
                         check=True, text=True, capture_output=True, env=env)
    return run.stdout.split(), run.stderr


def counter(stderr, line, name):
    return [int(m) for m in re.findall(rf"stanli_structured {line}:.*?\b{name}=(\d+)", stderr)]


def check_data_tables(check):
    directory = Path(__file__).resolve().parent / "ctsem"
    stan = directory / "ctsem_ctsm.stan"
    data = stan.with_suffix(".json")
    on, on_log = first_gradient(check, stan, data)
    off, off_log = first_gradient(check, stan, data, tables_off=True)
    on_tables = re.findall(r"stanli_structured stanlir: mode=gradient .*?tables=(\w+)", on_log)
    calls = counter(on_log, "stanlir", "data_only_calls")
    assert on_tables and all(t == "on" for t in on_tables), f"{stan.stem}: tables {on_tables}"
    assert calls and min(calls) > 0, f"{stan.stem}: no data-only calls ({calls})"
    off_tables = re.findall(r"stanli_structured stanlir: .*?tables=(\w+)", off_log)
    assert off_tables and all(t == "off" for t in off_tables), f"{stan.stem}: tables {off_tables} when off"
    assert on[0] == "OK" and len(on) > 2, f"{stan.stem}: {on[:2]}"
    assert on == off, f"{stan.stem}: the table pass changes the log density or gradient"
    print(f"{stan.stem}: data-only calls {calls}, bitwise equal to the table pass off")


def main(check):
    directory = ROOT / "tests" / "ctsem"
    small = directory / "ctsem_ctsm.stan"
    large = directory / "ctsem_ctsm_400.stan"
    assert small.read_bytes() == large.read_bytes(), "the two entries share one model"
    for stan in (small, large):
        graph = final_graph(check, stan, stan.with_suffix(".json"))
        ops = int(re.match(r"ops=(\d+) ", graph[0]).group(1))
        loops = sum(" = LOOP " in line for line in graph)
        assert loops == 1, f"{stan.stem}: {loops} retained loops, expected 1 ({ops} ops)"
        assert ops <= MAX_OPS, f"{stan.stem}: {ops} lowered ops, expected at most {MAX_OPS}"
        print(f"{stan.stem}: {loops} loop, {ops} ops")
    check_data_tables(check)


if __name__ == "__main__":
    main(*sys.argv[1:])
