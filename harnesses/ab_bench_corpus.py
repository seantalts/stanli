#!/usr/bin/env python3
"""Paired gradient timings of two or more bench_grad binaries over the corpus.

python3 harnesses/ab_bench_corpus.py PDB OUT_DIR --arm base=BIN --arm new=BIN \
    [--arm aa=BIN_COPY] [--rounds 7] [--filter SUBSTR] [--limit N] \
    [--arm-env new:STANLI_NO_JIT=1] [--pin-cores 0,2,4,6]

Uses the protocol of harnesses/corpus_bench.py (docs/benchmarks.md#how-we-measure):
MIR from the vectorizing stanc, bench_grad --timed at one evaluation point with
a 200 ms warmup and a 250 ms window, one fresh process per sample, one thread requested, one
process at a time (or one worker per core when --pin-cores is given, running all
rounds of each model sequentially on the same pinned core), the first arm
rotating each round. Nothing here compares against CmdStan. OUT_DIR/results.jsonl
holds one record per model (every sample, the order, the load average, the
density and gradient values); rerunning with the same OUT_DIR skips models
already recorded.
Binaries should be copies, so that no rebuild can change them mid-sweep.
--arm-env sets one environment variable for one arm, so a single binary can
be compared with a pass switched off.
"""
import argparse
import hashlib
import json
import os
import pathlib
import queue
import shutil
import sys
import threading
import time

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "harnesses"))
from corpus_bench import (PhaseFailure, Runner, STANLI_COMPILE,  # noqa: E402
                          parse_timing)
from corpus_inventory import corpus_cases, materialize_data  # noqa: E402


def rotation(arms, round_index):
    k = round_index % len(arms)
    return arms[k:] + arms[:k]


def parse_pin_cores(spec):
    """Parse a comma-separated list of unique non-negative CPU core IDs."""
    if spec is None or not str(spec).strip():
        raise ValueError("pin-cores must be a non-empty comma-separated list")
    cores = []
    seen = set()
    for token in str(spec).split(","):
        tok = token.strip()
        if not tok:
            raise ValueError(f"empty core id in pin-cores: {spec!r}")
        try:
            cid = int(tok, 10)
        except ValueError as exc:
            raise ValueError(f"invalid core id {tok!r} in pin-cores") from exc
        if cid < 0:
            raise ValueError(f"negative core id {cid} in pin-cores")
        if cid in seen:
            raise ValueError(f"duplicate core id {cid} in pin-cores")
        seen.add(cid)
        cores.append(cid)
    return cores


def pin_command(cmd, core, taskset_path=None):
    """Prefix a command with `taskset -c <core>` when pinning is available."""
    argv = list(cmd)
    if core is None or not taskset_path:
        return argv
    return [taskset_path, "-c", str(core), *argv]


def external_load(load_avg, active_workers):
    """Estimate non-harness load by subtracting active self-workers."""
    return max(0.0, float(load_avg) - max(0, int(active_workers)))


def wait_for_quiet(limit, log, minutes=30, active_workers_fn=None, log_lock=None,
                   stop_event=None):
    deadline = time.time() + minutes * 60
    while time.time() < deadline:
        if stop_event is not None and stop_event.is_set():
            return False
        raw = os.getloadavg()[0]
        active = active_workers_fn() if active_workers_fn else 0
        if external_load(raw, active) <= limit:
            return True
        entry = dict(paused_at=time.time(), load=raw, active_workers=active)
        if log_lock is not None:
            with log_lock:
                log.append(entry)
        else:
            log.append(entry)
        if stop_event is not None:
            if stop_event.wait(30):
                return False
        else:
            time.sleep(30)
    return True


def append_result(results_path, record, lock=None):
    """Append one JSONL record safely across worker threads."""
    line = json.dumps(record) + "\n"
    if lock is not None:
        with lock:
            with results_path.open("a") as out:
                out.write(line)
    else:
        with results_path.open("a") as out:
            out.write(line)


def load_done_models(results_path):
    """Read already-recorded model names from OUT_DIR/results.jsonl."""
    if not results_path.exists():
        return set()
    with results_path.open() as fh:
        return {json.loads(line)["model"] for line in fh if line.strip()}


def run_model_record(
    *,
    index,
    total,
    name,
    case,
    names,
    binaries,
    arm_env,
    rounds,
    warmup_ms,
    measure_ms,
    timeout,
    load_limit,
    runner,
    work,
    results,
    pauses,
    core=None,
    taskset_path=None,
    results_lock=None,
    log_lock=None,
    active_counter=None,
    active_lock=None,
    stop_event=None,
):
    """Compile and run all rotated rounds for one model on one optional core."""
    if stop_event is not None and stop_event.is_set():
        return None
    record = dict(model=name, status="failed", note="", samples={n: [] for n in names},
                  orders=[], values={}, load_before=os.getloadavg())
    if core is not None:
        record["core"] = core
    directory = work / name
    directory.mkdir(exist_ok=True)

    def _active_workers():
        if active_counter is None or active_lock is None:
            return 0
        with active_lock:
            return active_counter[0]

    try:
        if not wait_for_quiet(load_limit, pauses,
                              active_workers_fn=_active_workers,
                              log_lock=log_lock,
                              stop_event=stop_event):
            return None
        if active_counter is not None and active_lock is not None:
            with active_lock:
                active_counter[0] += 1
        try:
            record["load_before"] = os.getloadavg()
            source, mir, data_json = (directory / "model.stan", directory / "model.sexp",
                                      directory / "data.json")
            source.write_bytes(case.source.read_bytes())
            shutil.copyfile(materialize_data(case, directory), data_json)
            if stop_event is not None and stop_event.is_set():
                return None
            runner.require(f"{name}/mir",
                           pin_command([STANLI_COMPILE, "--output", mir, source],
                                       core, taskset_path),
                           timeout)
            for round_index in range(rounds):
                order = rotation(names, round_index)
                record["orders"].append(order)
                for arm in order:
                    if stop_event is not None and stop_event.is_set():
                        return None
                    raw_cmd = [*(["env", *arm_env[arm]] if arm_env[arm] else []),
                               binaries[arm], mir, data_json, "--timed", "--warmup-ms",
                               str(warmup_ms), "--measure-ms", str(measure_ms),
                               "--points", "1"]
                    event = runner.require(
                        f"{name}/gradient/{round_index}/{arm}",
                        pin_command(raw_cmd, core, taskset_path),
                        timeout)
                    timing = parse_timing(runner.text(event), warmup_ms, measure_ms, 1)
                    point = timing["points"][0]
                    record["samples"][arm].append(point["elapsed_ns"] / point["iterations"])
                    record["values"].setdefault(arm, point["values"])
            record["status"] = "ok"
        finally:
            if active_counter is not None and active_lock is not None:
                with active_lock:
                    active_counter[0] -= 1
    except (PhaseFailure, ValueError) as exc:
        if stop_event is not None and stop_event.is_set():
            return None
        record["note"] = str(exc)
    if stop_event is not None and stop_event.is_set():
        return None
    record["load_after"] = os.getloadavg()
    append_result(results, record, lock=results_lock)
    tag = f" [core {core}]" if core is not None else ""
    print(f"[{index + 1}/{total}]{tag} {name} {record['status']} {record['note'][:60]}",
          flush=True)
    return record


def run_parallel_pinned(pin_cores, pending, cases, runner, common):
    """Run pending models with one worker thread per core and clean interrupt teardown."""
    q = queue.Queue()
    for item in pending:
        q.put(item)
    results_lock = threading.Lock()
    log_lock = threading.Lock()
    active_lock = threading.Lock()
    active_counter = [0]
    stop_event = threading.Event()
    errors = []
    errors_lock = threading.Lock()

    def worker(core_id):
        while not stop_event.is_set():
            try:
                index, name = q.get_nowait()
            except queue.Empty:
                return
            try:
                run_model_record(
                    index=index,
                    name=name,
                    case=cases[name],
                    core=core_id,
                    results_lock=results_lock,
                    log_lock=log_lock,
                    active_counter=active_counter,
                    active_lock=active_lock,
                    stop_event=stop_event,
                    **common,
                )
            except Exception as exc:  # pragma: no cover - defensive
                with errors_lock:
                    errors.append((core_id, name, exc))
                stop_event.set()
            finally:
                q.task_done()

    threads = [
        threading.Thread(target=worker, args=(cid,), name=f"pin-core-{cid}", daemon=True)
        for cid in pin_cores
    ]
    for t in threads:
        t.start()
    try:
        while any(t.is_alive() for t in threads):
            for t in threads:
                t.join(timeout=0.5)
    except BaseException:
        stop_event.set()
        runner.kill_active()
        for t in threads:
            t.join(timeout=5.0)
        raise
    if errors:
        core_id, name, exc = errors[0]
        raise RuntimeError(f"worker on core {core_id} failed on {name}: {exc}") from exc


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pdb", type=pathlib.Path)
    ap.add_argument("output", type=pathlib.Path)
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--warmup-ms", type=int, default=200)
    ap.add_argument("--measure-ms", type=int, default=250)
    ap.add_argument("--timeout", type=float, default=120)
    ap.add_argument("--filter", default="")
    ap.add_argument("--models", default="",
                    help="file with one model name per line")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--load-limit", type=float, default=3.0)
    ap.add_argument("--arm-env", action="append", default=[],
                    metavar="ARM:VAR=VALUE")
    ap.add_argument("--pin-cores", default=None, metavar="CORES",
                    help="comma-separated CPU core IDs; runs one worker per core "
                         "with all rounds of each model pinned to the same core")
    args = ap.parse_args()
    pin_cores = parse_pin_cores(args.pin_cores) if args.pin_cores is not None else None
    taskset_path = shutil.which("taskset") if pin_cores else None
    if pin_cores and not taskset_path:
        print("ab_bench_corpus: taskset not found; running workers without CPU pinning",
              file=sys.stderr, flush=True)
    arms = [a.split("=", 1) for a in args.arm]
    names = [n for n, _ in arms]
    binaries = {n: pathlib.Path(b).resolve() for n, b in arms}
    arm_env = {n: [] for n in names}
    for setting in args.arm_env:
        arm, assignment = setting.split(":", 1)
        arm_env[arm].append(assignment)
    args.output.mkdir(parents=True, exist_ok=True)
    results = args.output / "results.jsonl"
    done = load_done_models(results)
    cases = corpus_cases(args.pdb, "all")
    wanted = set(pathlib.Path(args.models).read_text().split()) if args.models else None
    selected = [n for n in sorted(cases)
                if args.filter in n and (wanted is None or n in wanted)]
    if args.limit:
        selected = selected[:args.limit]
    runner = Runner(args.output)
    work = args.output / "work"
    work.mkdir(exist_ok=True)
    (args.output / "manifest.json").write_text(json.dumps(dict(
        arms={n: dict(path=str(b), sha256=hashlib.sha256(b.read_bytes()).hexdigest())
              for n, b in binaries.items()},
        arm_env=arm_env,
        rounds=args.rounds, warmup_ms=args.warmup_ms, measure_ms=args.measure_ms,
        thread_env="STAN_NUM_THREADS=1",
        pin_cores=pin_cores,
        started=time.ctime()), indent=1))
    pauses = []
    pending = [(index, name) for index, name in enumerate(selected) if name not in done]
    common = dict(
        total=len(selected),
        names=names,
        binaries=binaries,
        arm_env=arm_env,
        rounds=args.rounds,
        warmup_ms=args.warmup_ms,
        measure_ms=args.measure_ms,
        timeout=args.timeout,
        load_limit=args.load_limit,
        runner=runner,
        work=work,
        results=results,
        pauses=pauses,
        taskset_path=taskset_path,
    )
    if not pin_cores:
        for index, name in pending:
            run_model_record(index=index, name=name, case=cases[name], **common)
    else:
        run_parallel_pinned(pin_cores, pending, cases, runner, common)
    if pauses:
        (args.output / "pauses.json").write_text(json.dumps(pauses))


if __name__ == "__main__":
    main()
