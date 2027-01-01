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
sys.path.insert(0, str(REPO / "tools"))
import benchmark_points  # noqa: E402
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


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path):
    return _sha256_bytes(pathlib.Path(path).read_bytes())


def _inherited_stanli_env():
    """Return sorted snapshot of inherited STANLI_* / STAN_NUM_THREADS env vars."""
    return {
        k: v
        for k, v in sorted(os.environ.items())
        if k.startswith("STANLI_") or k == "STAN_NUM_THREADS"
    }


def compute_config_hash(arm_hashes, arm_env, rounds, warmup_ms, measure_ms,
                        point_mode, points_sha256="", pin_cores=None,
                        load_limit=None, compiler_sha256="", env_vars=None):
    """Digest identifying the exact binary, env, compiler, timing, and point settings."""
    payload = {
        "arms": dict(sorted(arm_hashes.items())),
        "arm_env": {k: list(v) for k, v in sorted(arm_env.items())},
        "rounds": int(rounds),
        "warmup_ms": int(warmup_ms),
        "measure_ms": int(measure_ms),
        "point_mode": str(point_mode),
        "points_sha256": str(points_sha256 or ""),
        "pin_cores": list(pin_cores) if pin_cores is not None else None,
        "load_limit": float(load_limit) if load_limit is not None else None,
        "compiler_sha256": str(compiler_sha256 or ""),
        "env_vars": dict(sorted((env_vars or {}).items())),
    }
    return _sha256_bytes(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode())


def compute_input_hash(stan_sha256, data_sha256, points_data=None):
    """Digest identifying a model's source, data, and evaluation points."""
    payload = {
        "stan_sha256": str(stan_sha256),
        "data_sha256": str(data_sha256),
        "points": points_data,
    }
    return _sha256_bytes(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode())


def load_latest_records(results_path):
    """Map model name -> latest JSONL record from OUT_DIR/results.jsonl.

    Truncates (with a warning) a single damaged trailing line left by an
    interrupted write so subsequent appends stay valid JSONL, while reporting
    filename:lineno for interior corruption.
    """
    latest = {}
    if not results_path.exists():
        return latest
    raw = results_path.read_bytes()
    non_empty = []
    offset = 0
    for lineno, chunk in enumerate(raw.splitlines(keepends=True), 1):
        if chunk.strip():
            non_empty.append((lineno, offset, chunk))
        offset += len(chunk)
    truncate_at = None
    for idx, (lineno, line_offset, chunk) in enumerate(non_empty):
        try:
            rec = json.loads(chunk.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            if idx == len(non_empty) - 1:
                print(f"ab_bench_corpus: truncating damaged trailing record at "
                      f"{results_path}:{lineno}: {exc}", file=sys.stderr, flush=True)
                truncate_at = line_offset
                break
            raise ValueError(f"{results_path}:{lineno}: corrupt JSONL record: {exc}") from exc
        latest[rec["model"]] = rec
    if truncate_at is not None:
        with results_path.open("r+b") as fh:
            fh.truncate(truncate_at)
    return latest


def load_done_models(results_path, expected_config_hash=None,
                     expected_input_hashes=None):
    """Return models whose latest record succeeded with matching hashes.

    Failed records are never treated as complete so rerunning retries them,
    and changed binary/env/timing/input/point hashes invalidate cached reuse.
    """
    latest = load_latest_records(results_path)
    done = set()
    for name, rec in latest.items():
        if rec.get("status") != "ok":
            continue
        if expected_config_hash is not None and rec.get("config_hash") != expected_config_hash:
            continue
        if expected_input_hashes is not None:
            want_in = expected_input_hashes.get(name)
            if want_in is None or rec.get("input_hash") != want_in:
                continue
        done.add(name)
    return done


def summarize_timing_points(timing):
    """Aggregate (ns_per_grad, values, finite_ids, dropped_ids) across finite points."""
    points = timing.get("points", [])
    finite_pts = [p for p in points if p.get("finite", True)]
    finite_ids = tuple(int(p.get("point", i)) for i, p in enumerate(points) if p.get("finite", True))
    dropped_ids = tuple(int(p.get("point", i)) for i, p in enumerate(points) if not p.get("finite", True))
    if not finite_pts:
        raise ValueError("timing returned no finite points")
    total_ns = sum(float(p["elapsed_ns"]) for p in finite_pts)
    total_iters = sum(int(p["iterations"]) for p in finite_pts)
    if total_iters <= 0:
        raise ValueError("timing returned non-positive iteration count")
    return total_ns / total_iters, finite_pts[0].get("values"), finite_ids, dropped_ids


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
    config_hash=None,
    input_hash=None,
    points_data=None,
    point_source="synthetic",
):
    """Compile and run all rotated rounds for one model on one optional core."""
    if stop_event is not None and stop_event.is_set():
        return None
    record = dict(model=name, status="failed", note="", samples={n: [] for n in names},
                  orders=[], values={}, load_before=os.getloadavg(),
                  point_source=point_source)
    if config_hash is not None:
        record["config_hash"] = config_hash
    if input_hash is not None:
        record["input_hash"] = input_hash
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
            if points_data is not None:
                pts_json = directory / "points.json"
                pts_json.write_text(json.dumps(points_data))
                point_args = ["--points-file", str(pts_json)]
                expected_points = len(points_data)
            else:
                point_args = ["--points", "1"]
                expected_points = 1
            if stop_event is not None and stop_event.is_set():
                return None
            runner.require(f"{name}/mir",
                           pin_command([STANLI_COMPILE, "--output", mir, source],
                                       core, taskset_path),
                           timeout)
            if rounds < 1:
                raise ValueError(f"rounds must be >= 1, got {rounds}")
            expected_finite_ids = None
            for round_index in range(rounds):
                order = rotation(names, round_index)
                record["orders"].append(order)
                for arm in order:
                    if stop_event is not None and stop_event.is_set():
                        return None
                    raw_cmd = [*(["env", *arm_env[arm]] if arm_env[arm] else []),
                               binaries[arm], mir, data_json, "--timed", "--warmup-ms",
                               str(warmup_ms), "--measure-ms", str(measure_ms),
                               *point_args]
                    event = runner.require(
                        f"{name}/gradient/{round_index}/{arm}",
                        pin_command(raw_cmd, core, taskset_path),
                        timeout)
                    timing = parse_timing(runner.text(event), warmup_ms, measure_ms,
                                          expected_points)
                    ns_per_grad, first_vals, finite_ids, dropped_ids = summarize_timing_points(timing)
                    if expected_finite_ids is None:
                        expected_finite_ids = finite_ids
                        record["finite_points"] = list(finite_ids)
                        record["dropped_points"] = list(dropped_ids)
                    elif finite_ids != expected_finite_ids:
                        raise ValueError(
                            f"finite point set mismatch on round {round_index} arm {arm}: "
                            f"{list(finite_ids)} != {list(expected_finite_ids)}")
                    record["samples"][arm].append(ns_per_grad)
                    if first_vals is not None:
                        record["values"].setdefault(arm, first_vals)
            for arm in names:
                if len(record["samples"][arm]) != rounds:
                    raise ValueError(
                        f"incomplete sample count for arm {arm}: "
                        f"{len(record['samples'][arm])} != {rounds}")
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


def run_parallel_pinned(pin_cores, pending, cases, runner, common,
                        per_model=None):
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
                model_kw = per_model.get(name, {}) if per_model else {}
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
                    **model_kw,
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
    ap.add_argument("--points-file", type=pathlib.Path,
                    default=benchmark_points.DEFAULT_PATH,
                    help="benchmark-points archive (defaults to committed posterior draws)")
    ap.add_argument("--synthetic", action="store_true",
                    help="use synthetic --points 1 instead of stored benchmark points")
    args = ap.parse_args()
    pin_cores = parse_pin_cores(args.pin_cores) if args.pin_cores is not None else None
    taskset_path = shutil.which("taskset") if pin_cores else None
    if pin_cores and not taskset_path:
        print("ab_bench_corpus: taskset not found; running workers without CPU pinning",
              file=sys.stderr, flush=True)
    arms = [a.split("=", 1) for a in args.arm]
    names = [n for n, _ in arms]
    binaries = {n: pathlib.Path(b).resolve() for n, b in arms}
    arm_hashes = {n: _sha256_file(b) for n, b in binaries.items()}
    arm_env = {n: [] for n in names}
    for setting in args.arm_env:
        arm, assignment = setting.split(":", 1)
        arm_env[arm].append(assignment)
    args.output.mkdir(parents=True, exist_ok=True)
    results = args.output / "results.jsonl"
    if args.rounds < 1:
        raise SystemExit("ab_bench_corpus: --rounds must be >= 1")
    cases = corpus_cases(args.pdb, "all")
    wanted = set(pathlib.Path(args.models).read_text().split()) if args.models else None
    if wanted is not None:
        unknown = sorted(wanted - set(cases))
        if unknown:
            raise SystemExit("ab_bench_corpus: unknown models: " + ", ".join(unknown))
    selected = [n for n in sorted(cases)
                if args.filter in n and (wanted is None or n in wanted)]
    if args.limit:
        selected = selected[:args.limit]
    point_mode = "synthetic" if args.synthetic else "benchmark_points"
    points_doc = None
    points_sha = ""
    if not args.synthetic:
        if not args.points_file.exists():
            raise SystemExit(
                f"ab_bench_corpus: points file not found: {args.points_file} "
                "(pass --synthetic to use synthetic point 0)")
        points_sha = _sha256_file(args.points_file)
        points_doc = benchmark_points.load(args.points_file)
    compiler_path = pathlib.Path(STANLI_COMPILE)
    compiler_sha = _sha256_file(compiler_path) if compiler_path.exists() else ""
    env_snapshot = _inherited_stanli_env()
    config_hash = compute_config_hash(
        arm_hashes, arm_env, args.rounds, args.warmup_ms, args.measure_ms,
        point_mode, points_sha, pin_cores=pin_cores,
        load_limit=args.load_limit, compiler_sha256=compiler_sha,
        env_vars=env_snapshot)
    runner = Runner(args.output)
    work = args.output / "work"
    work.mkdir(exist_ok=True)
    per_model = {}
    expected_input_hashes = {}
    for name in selected:
        case = cases[name]
        stan_sha = _sha256_file(case.source)
        mat_dir = work / name
        mat_dir.mkdir(exist_ok=True)
        data_sha = _sha256_file(materialize_data(case, mat_dir))
        pts_data = None
        pt_src = "synthetic"
        if points_doc is not None:
            entry = benchmark_points.entry_for(points_doc, name, stan_sha, data_sha)
            pts_data = benchmark_points.points_of(entry)
            pt_src = entry["source"]
        in_hash = compute_input_hash(stan_sha, data_sha, pts_data)
        expected_input_hashes[name] = in_hash
        per_model[name] = dict(
            config_hash=config_hash,
            input_hash=in_hash,
            points_data=pts_data,
            point_source=pt_src,
        )
    done = load_done_models(
        results,
        expected_config_hash=config_hash,
        expected_input_hashes=expected_input_hashes,
    )
    (args.output / "manifest.json").write_text(json.dumps(dict(
        arms={n: dict(path=str(b), sha256=arm_hashes[n])
              for n, b in binaries.items()},
        arm_env=arm_env,
        rounds=args.rounds, warmup_ms=args.warmup_ms, measure_ms=args.measure_ms,
        point_mode=point_mode,
        points_file=None if args.synthetic else str(args.points_file),
        points_sha256=points_sha or None,
        config_hash=config_hash,
        compiler_sha256=compiler_sha or None,
        env_vars=env_snapshot,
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
            run_model_record(index=index, name=name, case=cases[name],
                             **per_model[name], **common)
    else:
        run_parallel_pinned(pin_cores, pending, cases, runner, common,
                            per_model=per_model)
    if pauses:
        (args.output / "pauses.json").write_text(json.dumps(pauses))
    latest = load_latest_records(results)
    failed = [
        name for name in selected
        if name not in latest
        or latest[name].get("status") != "ok"
        or latest[name].get("config_hash") != config_hash
        or latest[name].get("input_hash") != expected_input_hashes[name]
    ]
    if failed:
        print(f"ab_bench_corpus: {len(failed)}/{len(selected)} models failed: "
              + ", ".join(failed), file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
