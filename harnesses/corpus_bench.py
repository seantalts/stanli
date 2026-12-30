#!/usr/bin/env python3
"""Paired, reproducible corpus benchmarks. See docs/benchmarks.md.

python3 harnesses/corpus_bench.py CMDSTAN PDB fresh.tsv [--corpus rethinking]
Measures source/setup costs and warm gradients. Setup plus a per-model gradient
count (from the Stanli reference run in the points file) is a proxy, not measured
HMC or sampling time.
A sibling fresh.tsv.run directory holds the frozen manifest and raw evidence.
--resume requires identical inputs, binaries and settings. Historical TSVs are
never appended to, and candidate-only refreshes cannot create paired results.
CmdStan builds finish before any timing: stanc and make run one at a time, gradient
drivers in parallel (--build-jobs). Builds are reused across runs from --build-cache;
--no-build-cache builds inside the run directory.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import pathlib
import platform
import re
import signal
import shutil
import shlex
from concurrent.futures import ThreadPoolExecutor, as_completed
import statistics
import subprocess
import sys
import time
import threading

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import benchmark_points
import loaded_models
import numerical_gates
import toolchain
from bench_build_cache import BuildCache, cache_key
from cmdstan_ref import compile_cmd
from corpus_inventory import COLLECTIONS, corpus_cases, materialize_data

PROTOCOL = "stanli-corpus-v6"
CACHE_STEM = "model"
DEFAULT_CACHE = pathlib.Path("~/.cache/stanli/corpus-bench")
BENCH = REPO / "build-rel/bench_grad"
STANC = toolchain.PINNED_STANC
STANLI_COMPILE = toolchain.stanli_compile()
COLS = ["model", "params", "stanli_compile_s", "stanli_prep_s",
        "cmdstan_stanc_s", "cmdstan_build_s", "stanli_ns_grad", "cmdstan_ns_grad",
        "stanli_ns_grad_mad", "cmdstan_ns_grad_mad", "paired_speedup",
        "paired_speedup_mad", "paired_rounds", "points_kept", "points_dropped",
        "point_source", "gradient_count",
        "stanli_estimated_s", "cmdstan_estimated_s", "run_id", "note"]
THREAD_ENV = {k: "1" for k in ("STAN_NUM_THREADS", "OMP_NUM_THREADS",
                               "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                               "VECLIB_MAXIMUM_THREADS")}


def row_line(row):
    # A quoted empty last cell is valid TSV without trailing whitespace.
    values = [str(row.get(c, "")) for c in COLS]
    output = io.StringIO()
    csv.writer(output, delimiter="\t", lineterminator="\n").writerow(values)
    line = output.getvalue()
    return line[:-2] + '\t""\n' if not values[-1] else line


def upgrade_header(fieldnames, rows):
    """Legacy serializer helper; new runs never upgrade historical artifacts."""
    if fieldnames == COLS:
        return None
    return "\t".join(COLS) + "\n" + "".join(row_line(rows[m]) for m in sorted(rows))


def sha(path):
    digest = hashlib.sha256()
    with pathlib.Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checkout_identity(path):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(path), *args])
    return dict(head=git("rev-parse", "HEAD").decode().strip(),
                tracked_diff_sha256=hashlib.sha256(git("diff", "HEAD", "--binary")).hexdigest())


def library_identity(cmdstan):
    # These ignored build products can change without changing a git diff.
    lib = cmdstan / "stan/lib/stan_math/lib"
    paths = set()
    for pattern in ("tbb/*.dylib", "tbb/*.so*", "sundials_*/lib/*.a"):
        paths.update(p for p in lib.glob(pattern) if p.is_file())
    for root in (cmdstan, cmdstan / "stan/lib/stan_math"):
        local = root / "make/local"
        if local.is_file():
            paths.add(local)
    return {str(p.relative_to(cmdstan)): sha(p) for p in sorted(paths)}


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def median_mad(values):
    median = statistics.median(values)
    return median, statistics.median(abs(value - median) for value in values)


def paired_order(round_index):
    return ("stanli", "cmdstan") if round_index % 2 == 0 else ("cmdstan", "stanli")


class PhaseFailure(RuntimeError):
    pass


class Runner:
    """Persist all commands and logs, including failures and censored timeouts."""
    def __init__(self, directory):
        self.directory = directory
        (directory / "logs").mkdir(exist_ok=True)
        self.events = directory / "events.jsonl"
        self.lock = threading.Lock()
        self.active = set()
        self.cancelled = False
        recorded = ([json.loads(line)["id"] for line in self.events.read_text().splitlines()]
                    if self.events.exists() else [])
        self.next_id = max(recorded, default=-1) + 1

    def kill_active(self):
        with self.lock:
            self.cancelled = True
            processes = list(self.active)
        for process in processes:
            try:
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
            except (ProcessLookupError, PermissionError):
                pass

    def run(self, phase, argv, timeout, cwd=None):
        with self.lock:
            event_id = self.next_id
            self.next_id += 1
        stdout = self.directory / "logs" / f"{event_id:06d}.stdout"
        stderr = self.directory / "logs" / f"{event_id:06d}.stderr"
        record = dict(id=event_id, phase=phase, argv=list(map(str, argv)),
                      cwd=str(cwd or REPO), timeout_s=timeout,
                      stdout=str(stdout.relative_to(self.directory)),
                      stderr=str(stderr.relative_to(self.directory)))
        start = time.perf_counter()
        record["load_average"] = list(os.getloadavg()) if hasattr(os, "getloadavg") else None
        with stdout.open("wb") as out, stderr.open("wb") as err:
            try:
                with self.lock:
                    cancelled = self.cancelled
                    if not cancelled:
                        process = subprocess.Popen(record["argv"], cwd=record["cwd"],
                            stdout=out, stderr=err, env={**os.environ, **THREAD_ENV},
                            start_new_session=(os.name == "posix"))
                        self.active.add(process)
                if cancelled:
                    record.update(status="interrupted", returncode=None)
                else:
                    # wait(timeout=...) polls with sleeps up to 50 ms on POSIX.
                    # A separate deadline lets waitpid observe short runs promptly.
                    expired = threading.Event()
                    def stop_at_deadline():
                        if process.poll() is None:
                            expired.set()
                            try:
                                if os.name == "posix":
                                    os.killpg(process.pid, signal.SIGKILL)
                                else:
                                    process.kill()
                            except ProcessLookupError:
                                pass
                    timer = threading.Timer(timeout, stop_at_deadline)
                    timer.daemon = True
                    timer.start()
                    try:
                        record["returncode"] = process.wait()
                        record["status"] = ("timeout" if expired.is_set() else
                            "ok" if process.returncode == 0 else "failed")
                    except BaseException:
                        if os.name == "posix":
                            os.killpg(process.pid, signal.SIGKILL)
                        else:
                            process.kill()
                        process.wait()
                        record["status"] = "interrupted"
                        raise
                    finally:
                        with self.lock:
                            self.active.discard(process)
                        timer.cancel()
                        timer.join()
            except OSError as exc:
                record.update(status="failed", returncode=None, error=str(exc))
            finally:
                record["elapsed_s"] = time.perf_counter() - start
                with self.lock, self.events.open("a") as events:
                    events.write(json.dumps(record, allow_nan=False) + "\n")
        return record

    def text(self, result, stream="stdout"):
        return (self.directory / result[stream]).read_text(errors="replace")

    def require(self, phase, argv, timeout, cwd=None):
        result = self.run(phase, argv, timeout, cwd)
        if result["status"] != "ok":
            raise PhaseFailure(f"{phase}: {result['status']} (event {result['id']})")
        return result


def parse_timing(text, warmup_ms, measure_ms, points):
    # Stan transformed-data print statements can precede the driver's JSON.
    lines = [line for line in text.splitlines() if line.strip()]
    try:
        result = json.loads(lines[-1])
        if result["protocol"] != "stanli-gradient-v3":
            raise ValueError("wrong timing protocol")
        for key in ("warmup_iterations", "warmup_elapsed_ns"):
            if type(result[key]) is not int or result[key] <= 0:
                raise ValueError(f"invalid {key}")
        if result["warmup_elapsed_ns"] < warmup_ms * 1e6:
            raise ValueError("warmup ended early")
        entries = result["points"]
        if not isinstance(entries, list) or len(entries) != points:
            raise ValueError(f"expected {points} points")
        for index, entry in enumerate(entries):
            if entry["point"] != index or type(entry["finite"]) is not bool:
                raise ValueError(f"invalid point {index}")
            if not entry["finite"]:
                if set(entry) != {"point", "finite"}:
                    raise ValueError(f"point {index} has measurements but is not finite")
                continue
            for key in ("iterations", "elapsed_ns", "batch"):
                if type(entry[key]) is not int or entry[key] <= 0:
                    raise ValueError(f"point {index}: invalid {key}")
            if entry["elapsed_ns"] < measure_ms * 1e6:
                raise ValueError(f"point {index}: measurement ended early")
            values = entry["values"]
            if not isinstance(values, list) or not values:
                raise ValueError(f"point {index}: missing density and gradient")
            if not all(type(v) in (int, float) and math.isfinite(v) for v in values):
                raise ValueError(f"point {index}: non-finite density or gradient")
        if not any(entry["finite"] for entry in entries):
            raise ValueError("no finite point")
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise PhaseFailure(f"invalid timing output: {exc}") from exc
    return result


def kept_points(pair):
    return [a["point"] for a, b in zip(pair["stanli"]["points"], pair["cmdstan"]["points"])
            if a["finite"] and b["finite"]]


def _scaled_diff(x, y):
    if not (math.isfinite(x) and math.isfinite(y)):
        return math.nan
    scale = max(abs(x), abs(y), 1.0)
    return abs(x - y) / scale


def check_pair(pair, gate=numerical_gates.DEFAULT):
    kept, dropped, finite_pairs, width = [], [], [], None
    for a, b in zip(pair["stanli"]["points"], pair["cmdstan"]["points"]):
        k = a["point"]
        if not a["finite"] and not b["finite"]:
            dropped.append(k)
            continue
        if a["finite"] != b["finite"]:
            bad, good = ("stanli", "cmdstan") if b["finite"] else ("cmdstan", "stanli")
            raise PhaseFailure(f"point {k} is non-finite in {bad} but finite in {good}")
        if len(a["values"]) != len(b["values"]):
            raise PhaseFailure(f"point {k}: density/gradient widths differ")
        finite_pairs.append((k, a["values"], b["values"]))
        kept.append(k)
        width = len(a["values"])
    if not finite_pairs:
        raise PhaseFailure("no point is finite in both engines")

    # Direct comparison first: preserves exact behavior for zero-offset models
    # and checks every gradient directly regardless of propto LP shifts.
    what = "density" if gate.lp_only else "density/gradient"
    direct_errors = []
    grad_errors = []
    first_direct_failure = None
    for k, av, bv in finite_pairs:
        lp_err = _scaled_diff(av[0], bv[0])
        if gate.lp_only:
            g_err = 0.0
            err = lp_err
        else:
            g_err = 0.0
            for x, y in zip(av[1:], bv[1:]):
                d = _scaled_diff(x, y)
                if not math.isfinite(d):
                    raise PhaseFailure(f"point {k}: {what} mismatch: non-finite scaled error")
                if d > g_err:
                    g_err = d
            if g_err > gate.limit:
                raise PhaseFailure(f"point {k}: {what} mismatch: scaled error {g_err:.3g} > {gate.limit:g}")
            err = lp_err if not math.isfinite(lp_err) else max(lp_err, g_err)
        grad_errors.append(g_err)
        direct_errors.append(err)
        if first_direct_failure is None and (not math.isfinite(err) or err > gate.limit):
            first_direct_failure = (k, err)

    if first_direct_failure is None:
        return dict(kept_points=kept, dropped_points=dropped, scaled_errors=direct_errors,
                    max_scaled_error=max(direct_errors), width=width, lp_comparison="direct")

    # Automatic Stage::Data propto pruning can drop data-only normalizing
    # constants (e.g. -0.5*log(2*pi) in lognormal) that Stan Math retains,
    # shifting lp by one additive constant across all points while leaving
    # gradients exact. Verify all pairwise within-engine lp differences
    # (independent of the constant offset and immune to single-anchor rounding)
    # only when >= 2 finite points have distinct finite reference LPs.
    distinct_refs = {bv[0] for _, _, bv in finite_pairs if math.isfinite(bv[0])}
    if len(finite_pairs) >= 2 and len(distinct_refs) >= 2:
        n_pts = len(finite_pairs)
        max_lp_diff = [0.0] * n_pts
        all_ok = True
        for i in range(n_pts):
            ai, bi = finite_pairs[i][1][0], finite_pairs[i][2][0]
            if not (math.isfinite(ai) and math.isfinite(bi)):
                all_ok = False
                break
            for j in range(i + 1, n_pts):
                aj, bj = finite_pairs[j][1][0], finite_pairs[j][2][0]
                if not (math.isfinite(aj) and math.isfinite(bj)):
                    all_ok = False
                    break
                d = _scaled_diff(aj - ai, bj - bi)
                if not math.isfinite(d) or d > gate.limit:
                    all_ok = False
                    break
                if d > max_lp_diff[i]:
                    max_lp_diff[i] = d
                if d > max_lp_diff[j]:
                    max_lp_diff[j] = d
            if not all_ok:
                break
        if all_ok:
            diff_errors = [
                max_lp_diff[idx] if gate.lp_only else max(max_lp_diff[idx], grad_errors[idx])
                for idx in range(n_pts)
            ]
            return dict(kept_points=kept, dropped_points=dropped, scaled_errors=diff_errors,
                        max_scaled_error=max(diff_errors), width=width,
                        lp_comparison="pairwise_differences")

    fk, ferr = first_direct_failure
    if not math.isfinite(ferr):
        raise PhaseFailure(f"point {fk}: {what} mismatch: non-finite scaled error")
    raise PhaseFailure(f"point {fk}: {what} mismatch: scaled error {ferr:.3g} > {gate.limit:g}")


def strip_values(pair):
    for engine in ("stanli", "cmdstan"):
        for point in pair[engine]["points"]:
            point.pop("values", None)


def mean_ns(result, kept):
    entries = {entry["point"]: entry for entry in result["points"]}
    return statistics.fmean(entries[k]["elapsed_ns"] / entries[k]["iterations"] for k in kept)


def summarize_pairs(pairs):
    times = {engine: [mean_ns(p[engine], kept_points(p)) for p in pairs]
             for engine in ("stanli", "cmdstan")}
    result = {}
    for engine, values in times.items():
        result[engine + "_ns_grad"], result[engine + "_ns_grad_mad"] = median_mad(values)
    result["paired_speedup"], result["paired_speedup_mad"] = median_mad(
        [c / s for s, c in zip(times["stanli"], times["cmdstan"])])
    result["paired_rounds"] = len(pairs)
    return result


def open_run(output, expected, resume):
    directory = output.with_suffix(output.suffix + ".run")
    manifest_path = directory / "manifest.json"
    if resume:
        if not manifest_path.exists():
            raise ValueError("--resume requires a versioned run manifest")
        manifest = json.loads(manifest_path.read_text())
        if manifest["identity"] != expected:
            raise ValueError("run identity changed: inputs, binaries or protocol settings differ")
    else:
        if output.exists() or directory.exists():
            raise ValueError("choose a fresh output path; historical or existing runs cannot be appended to")
        directory.mkdir(parents=True)
        manifest = {"identity": expected, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        manifest["run_id"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:16]
        atomic_json(manifest_path, manifest)
    return directory, manifest


def setup_phase(runner, setup, key, phase, argv, timeout, cwd=None):
    """Keep attempted setup events, including failures, separate from gradients."""
    event = runner.run(phase, argv, timeout, cwd)
    setup[key] = event
    if event["status"] != "ok":
        raise PhaseFailure(failure_note(phase, event))
    return event


def failure_note(phase, event):
    return f"{phase}: {event['status']} (event {event['id']})"


def stanli_compile(name, stan, work, runner, args, setup):
    work.mkdir(exist_ok=True)
    source, mir = work / f"{name}.stan", work / "model.sexp"
    source.write_bytes(stan.read_bytes())
    setup_phase(runner, setup, "stanli_compile", f"{name}/stanli-mir",
        [args.stanli_compile, "--model-only", "--output", mir, source],
        args.build_timeout)
    return mir, source


class CmdstanCache:
    def __init__(self, store, context, run_id):
        self.store, self.context, self.run_id = store, context, run_id

    def key(self, stan):
        return model_key(self.context, sha(stan))

    def driver_key(self, stan):
        return driver_key(self.context, sha(stan))


def model_key(context, stan_sha256):
    return cache_key(context["model"], stan_sha256)


def driver_key(context, stan_sha256):
    return cache_key(dict(model_key=model_key(context, stan_sha256), driver=context["driver"]),
                     stan_sha256)


def cached_events(name, key, meta):
    reused = dict(status="ok", returncode=0, cached=True, cache_key=key, cache_run_id=meta["run_id"])
    return {"cmdstan_stanc": dict(reused, phase=f"{name}/stanc-cpp", elapsed_s=meta["stanc_s"]),
            "cmdstan_build": dict(reused, phase=f"{name}/cmdstan-build", elapsed_s=meta["build_s"])}


class CmdstanJob:
    """One model's CmdStan build in stages, so a caller can serialize the timed ones.

    With a cache the build is two entries: the model (header and ordinary
    executable) and the gradient driver compiled against that header.
    """
    def __init__(self, name, stan, work, cache=None):
        self.name, self.stan, self.work, self.cache = name, stan, work, cache
        self.scratch = self.driver_scratch = None
        self.model_meta = self.driver_meta = None
        work.mkdir(parents=True, exist_ok=True)
        self.build = dict(setup={}, gradient=None, executable=None, gradient_failure=None,
                          build_failure=None, cache=dict(directory=None, hit=False))
        if cache is None:
            self.directory, self.stem = work, name
            (work / f"{name}.stan").write_bytes(stan.read_bytes())
            return
        self.key, self.driver_key = cache.key(stan), cache.driver_key(stan)
        self.model_meta = cache.store.lookup(self.key)
        self.driver_meta = cache.store.lookup(self.driver_key)
        self.stem = CACHE_STEM
        entry, driver = cache.store.entry(self.key), cache.store.entry(self.driver_key)
        info = dict(directory=str(cache.store.root), key=self.key, driver_key=self.driver_key,
                    hit=self.model_meta is not None and self.driver_meta is not None,
                    model_hit=self.model_meta is not None, driver_hit=self.driver_meta is not None)
        if self.model_meta is not None:
            info["run_id"] = self.model_meta["run_id"]
            self.build["setup"] = cached_events(name, self.key, self.model_meta)
            self.build["executable"] = entry / CACHE_STEM
            self.directory = entry
        else:
            self.scratch = self.directory = cache.store.scratch(self.key)
            (self.directory / f"{CACHE_STEM}.stan").write_bytes(stan.read_bytes())
        if self.driver_meta is not None:
            info["driver_run_id"] = self.driver_meta["run_id"]
            self.build["gradient"] = driver / "gradbench"
            self.build["driver_build_s"] = self.driver_meta["driver_build_s"]
        self.build["cache"] = info

    @property
    def hit(self):
        return self.build["cache"]["hit"]

    def stanc(self, runner, args):
        if self.model_meta is not None:
            return
        phase = f"{self.name}/stanc-cpp"
        event = self.build["setup"]["cmdstan_stanc"] = runner.run(
            phase, [args.stanc, f"{self.stem}.stan", f"--o={self.stem}.hpp", *shlex.split(args.stancflags)],
            args.build_timeout, self.directory)
        if event["status"] != "ok":
            self.build["gradient_failure"] = failure_note(phase, event)

    def header_ready(self):
        return (self.model_meta is not None
                or self.build["setup"].get("cmdstan_stanc", {}).get("status") == "ok")

    def driver(self, runner, args):
        if self.driver_meta is not None:
            return
        phase = f"{self.name}/gradient-driver-build"
        directory = self.directory
        if self.cache is not None:
            self.driver_scratch = directory = self.cache.store.scratch(self.driver_key)
            shutil.copyfile(self.directory / f"{self.stem}.hpp", directory / f"{self.stem}.hpp")
        event = runner.run(phase, driver_command(args.cmdstan.resolve(), f"{self.stem}.hpp",
                                                 REPO / "tools/bench_cmdstan_grad.cpp", "gradbench"),
                           args.build_timeout, directory)
        self.build["driver_build_s"] = event["elapsed_s"]
        if event["status"] == "ok":
            self.build["gradient"] = directory / "gradbench"
        else:
            self.build["gradient_failure"] = failure_note(phase, event)

    def make(self, runner, args):
        if self.model_meta is not None:
            return
        phase = f"{self.name}/cmdstan-build"
        executable = self.directory / self.stem
        event = self.build["setup"]["cmdstan_build"] = runner.run(
            phase, make_command(executable, args.stanc, args.stancflags), args.build_timeout,
            args.cmdstan.resolve())
        if event["status"] == "ok":
            self.build["executable"] = executable
        else:
            self.build["build_failure"] = failure_note(phase, event)

    def finish(self):
        """Publish complete builds into the cache; keep an incomplete one in the run."""
        build = self.build
        if self.cache is None:
            return build
        store = self.cache.store
        try:
            if build["gradient_failure"] or build["build_failure"]:
                if self.scratch is not None:
                    kept = self.work / "cmdstan-build"
                    shutil.rmtree(kept, ignore_errors=True)
                    shutil.move(str(self.scratch), kept)
                    if build["executable"]:
                        build["executable"] = kept / build["executable"].name
                    if build["gradient"] and self.driver_scratch is not None:
                        shutil.move(str(self.driver_scratch / "gradbench"), kept / "gradbench")
                        build["gradient"] = kept / "gradbench"
                return build
            created = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            if self.scratch is not None:
                setup = build["setup"]
                meta = dict(files=[f"{CACHE_STEM}.stan", f"{CACHE_STEM}.hpp", CACHE_STEM],
                            run_id=self.cache.run_id, key=self.key, created_utc=created,
                            stanc_s=setup["cmdstan_stanc"]["elapsed_s"],
                            build_s=setup["cmdstan_build"]["elapsed_s"],
                            executable_sha256=sha(self.scratch / CACHE_STEM))
                if not store.commit(self.scratch, self.key, meta):
                    build["cache"]["raced"] = True
                self.scratch = None
                build["executable"] = store.entry(self.key) / CACHE_STEM
            if self.driver_scratch is not None:
                (self.driver_scratch / f"{self.stem}.hpp").unlink()
                meta = dict(files=["gradbench"], run_id=self.cache.run_id, key=self.driver_key,
                            model_key=self.key, created_utc=created,
                            driver_build_s=build["driver_build_s"],
                            driver_sha256=sha(self.driver_scratch / "gradbench"))
                if not store.commit(self.driver_scratch, self.driver_key, meta):
                    build["cache"]["raced"] = True
                self.driver_scratch = None
                build["gradient"] = store.entry(self.driver_key) / "gradbench"
            return build
        finally:
            self.abort()

    def abort(self):
        for scratch in (self.scratch, self.driver_scratch):
            if scratch is not None:
                self.cache.store.discard(scratch)
        self.scratch = self.driver_scratch = None


def cmdstan_source_for(stan):
    """Return sibling `<stem>.cmdstan.stan` fallback when present."""
    p = pathlib.Path(stan)
    alt = p.with_name(f"{p.stem}.cmdstan.stan")
    return alt if alt.is_file() else p


def cmdstan_build(name, stan, work, runner, args, cache=None):
    """Build the CmdStan binaries for one model, or reuse the cached ones."""
    job = CmdstanJob(name, cmdstan_source_for(stan), work, cache)
    try:
        if not job.hit:
            job.stanc(runner, args)
            if job.header_ready():
                job.driver(runner, args)
                job.make(runner, args)
        return job.finish()
    except BaseException:
        job.abort()
        raise


def prebuild(inputs, directory, runner, args, cache=None):
    """Build every CmdStan binary before any timing starts; a failure stays with its model.

    The stanc and make durations are published, so those commands run one at a
    time with nothing else building. Only the unpublished gradient drivers run in parallel.
    """
    leaders, twins, seen = [], [], set()
    for name, (stan, _) in inputs.items():
        cs_stan = cmdstan_source_for(stan)
        try:
            key = cache.key(cs_stan) if cache else name
        except OSError:
            key = name
        (twins if key in seen else leaders).append(name)
        seen.add(key)

    builds, jobs = {}, {}

    def broken(name, exc):
        builds[name] = dict(setup={}, gradient=None, executable=None, build_failure=None,
                            gradient_failure=f"{name}/cmdstan-build: error ({exc})",
                            cache=dict(directory=str(cache.store.root) if cache else None, hit=False))

    def guarded(name, step):
        try:
            step(jobs[name])
        except Exception as exc:
            jobs.pop(name).abort()
            broken(name, exc)

    def report(name):
        build = builds[name]
        failed = build["gradient_failure"] or build["build_failure"]
        state = ("failed" if failed else "cached" if build["cache"]["hit"] else
                 "model cached, driver rebuilt" if build["cache"].get("model_hit") else "built")
        print(f"{name}: cmdstan build {state}", flush=True)

    pool = ThreadPoolExecutor(max_workers=args.build_jobs)
    try:
        for wave in (leaders, twins):
            for name in wave:
                try:
                    jobs[name] = CmdstanJob(name, cmdstan_source_for(inputs[name][0]), directory / name, cache)
                except Exception as exc:
                    broken(name, exc)
            misses = [n for n in wave if n in jobs and not jobs[n].hit]
            for name in misses:
                guarded(name, lambda job: job.stanc(runner, args))
            ready = [n for n in misses if n in jobs and jobs[n].header_ready()]
            for future in as_completed([pool.submit(guarded, n, lambda job: job.driver(runner, args))
                                        for n in ready]):
                future.result()
            for name in ready:
                if name in jobs:
                    guarded(name, lambda job: job.make(runner, args))
            for name in wave:
                if name in jobs:
                    guarded(name, lambda job: builds.__setitem__(name, job.finish()))
                report(name)
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        runner.kill_active()
        for job in jobs.values():
            job.abort()
        raise
    finally:
        pool.shutdown(wait=True)
    return {name: builds[name] for name in inputs}


def build_model(name, stan, data, work, runner, args, setup=None, build=None):
    setup = {} if setup is None else setup
    build = {} if build is None else build
    mir, source = stanli_compile(name, stan, work, runner, args, setup)
    if not build:
        build.update(cmdstan_build(name, stan, work, runner, args))
    if "cmdstan_stanc" in build["setup"]:
        setup["cmdstan_stanc"] = build["setup"]["cmdstan_stanc"]
    if build["gradient_failure"]:
        raise PhaseFailure(build["gradient_failure"])
    executables = {"stanli": [args.bench, mir, data], "cmdstan": [build["gradient"], data]}
    return executables, source


def driver_command(cmdstan, hpp, driver, gradient):
    return compile_cmd(cmdstan, hpp, driver, gradient, opt="-O3")


def make_command(exe, stanc, stancflags):
    return ["make", exe, f"STANC={stanc}", f"STANCFLAGS={stancflags}"]


def cache_context(args, expected):
    """Everything besides the .stan bytes that determines the CmdStan binaries.

    The driver and timer sources and the driver command belong to the driver
    entry only, so editing them leaves the header and ordinary executable cached.
    """
    cmdstan = args.cmdstan.resolve()
    sources = expected["sources"]
    return dict(
        model=dict(
            stanc_sha256=expected["executables"]["stanc"], stancflags=args.stancflags,
            toolchains={k: v for k, v in expected["toolchains"].items() if not k.startswith("stanli_")},
            cmdstan=str(cmdstan),
            make_command=list(map(str, make_command("{exe}", "{stanc}", args.stancflags)))),
        driver=dict(
            driver_sha256=sources["tools/bench_cmdstan_grad.cpp"],
            timer_sha256=sources["tools/benchmark_timer.hpp"],
            driver_command=list(map(str, driver_command(cmdstan, f"{CACHE_STEM}.hpp", "{driver}",
                                                        "gradbench")))))


def setup_estimates(row, setup, gradient_count):
    """Populate measured setup and total-sampling estimates only with all components."""
    for key in ("stanli_compile", "cmdstan_stanc", "cmdstan_build"):
        event = setup.get(key, {})
        if event.get("status") == "ok":
            elapsed = event["elapsed_s"]
            if not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError(f"invalid setup duration: {key}")
            row[key + "_s"] = elapsed
    for engine, fields in (("stanli", ("stanli_compile_s", "stanli_prep_s")),
                           ("cmdstan", ("cmdstan_stanc_s", "cmdstan_build_s"))):
        grad = row.get(engine + "_ns_grad")
        if grad is not None and all(field in row for field in fields):
            row[engine + "_estimated_s"] = (sum(row[field] for field in fields)
                                            + gradient_count * grad / 1e9)


def reference_inputs(inputs, document, points, directory):
    """Write each model's reference entry (and its points) to directory.

    Returns, per model, the point source, the gradient count and the paths of
    the frozen files. A model without reference points keeps the fixed points
    and the default gradient count.
    """
    found = {}
    directory = pathlib.Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if document["settings"]["points"] != points:
        raise ValueError(f"the points file holds {document['settings']['points']} points per model "
                         f"but --points is {points}")
    for name, (stan, data) in sorted(inputs.items()):
        entry = benchmark_points.entry_for(document, name, sha(stan), sha(data))
        reference = directory / f"{name}.reference.json"
        reference.write_bytes(benchmark_points.dumps(entry))
        vectors = benchmark_points.points_of(entry)
        frozen = None
        if vectors is not None:
            frozen = directory / f"{name}.points.json"
            frozen.write_text(json.dumps(vectors, allow_nan=False))
        found[name] = dict(source=entry["source"], gradient_count=benchmark_points.gradient_count(entry),
                           reference=reference, points=frozen)
    return found


def run_config(args):
    config = {k: str(v) if isinstance(v, pathlib.Path) else v for k, v in vars(args).items()
              if k not in ("resume", "output", "build_cache", "no_build_cache", "build_jobs",
                           "points_file")}
    for flag in ("allow_unpinned_cmdstan", "models"):
        if not config.get(flag):
            config.pop(flag, None)
    return config


def selected_models(names, substring, models):
    wanted = [m for m in models.split(",") if m]
    unknown = sorted(set(wanted) - set(names))
    if unknown:
        raise ValueError("models not in the corpus: " + ", ".join(unknown))
    return [n for n in names if substring in n and (not wanted or n in wanted)]


def measure_model(name, stan, data, directory, manifest, runner, args, build=None, reference=None):
    reference = reference or dict(source="fixed", gradient_count=benchmark_points.DEFAULT_GRADIENTS,
                                  reference=None, points=None)
    points = reference["points"]
    row = dict(model=name, run_id=manifest["run_id"], gradient_count=reference["gradient_count"],
               point_source=reference["source"])
    inputs = {"stan": sha(stan), "data": sha(data), "point_source": reference["source"],
              "gradient_count": reference["gradient_count"]}
    if reference["reference"]:
        inputs["reference_sha256"] = sha(reference["reference"])
    if points:
        inputs["points_sha256"] = sha(points)
    record = dict(model=name, inputs=inputs, row=row,
                  gradients=[], setup={}, preparation_s=[], status="failed")
    notes, build = [], {} if build is None else build
    source = directory / name / f"{name}.stan"
    try:
        commands, source = build_model(name, stan, data, directory / name, runner, args,
                                       record["setup"], build)
        record["executables"] = {engine: sha(command[0]) for engine, command in commands.items()}
        for round_index in range(args.rounds):
            pair = {}
            order = paired_order(round_index)
            for engine in order:
                event = runner.require(f"{name}/gradient/{round_index}/{engine}",
                    commands[engine] + ["--timed", "--warmup-ms", str(args.warmup_ms),
                                        "--measure-ms", str(args.measure_ms),
                                        *(["--points-file", str(points)] if points
                                          else ["--points", str(args.points)])],
                    args.gradient_timeout)
                pair[engine] = parse_timing(runner.text(event), args.warmup_ms, args.measure_ms,
                                             args.points)
                pair[engine]["event"] = event["id"]
            checked = check_pair(pair, numerical_gates.gate(name))
            strip_values(pair)
            record["gradients"].append(dict(pair, order=list(order), **checked))
        if any(g["kept_points"] != record["gradients"][0]["kept_points"] for g in record["gradients"]):
            raise PhaseFailure("points differ between rounds")
        first = record["gradients"][0]
        row.update(summarize_pairs(record["gradients"]))
        row["points_kept"] = len(first["kept_points"])
        row["points_dropped"] = len(first["dropped_points"])
        row["params"] = first["width"] - 1
        # Binding existing MIR excludes the separately measured source compiler.
        for i in range(args.rounds):
            event = runner.require(f"{name}/prepare/{i}",
                                   commands["stanli"] + ["--prep"],
                                   args.gradient_timeout)
            try:
                duration = float(runner.text(event).splitlines()[-1].split()[0])
                if not math.isfinite(duration) or duration < 0:
                    raise ValueError("non-finite or negative duration")
                record["preparation_s"].append(duration)
            except (IndexError, ValueError) as exc:
                raise PhaseFailure(f"invalid preparation output: {exc}") from exc
        row["stanli_prep_s"] = statistics.median(record["preparation_s"])
    except (PhaseFailure, ValueError) as exc:
        notes.append(str(exc))
    # An ordinary CmdStan executable is setup for the fixed-work proxy. Build
    # it independently of gradient/preparation success, without executing it.
    # Its failure must not discard already accepted gradient measurements.
    if record["setup"].get("cmdstan_stanc", {}).get("status") == "ok" and "cmdstan_build" in build["setup"]:
        record["setup"]["cmdstan_build"] = build["setup"]["cmdstan_build"]
        if build["build_failure"]:
            notes.append(build["build_failure"])
        else:
            try:
                record["cmdstan_executable_sha256"] = sha(build["executable"])
            except (OSError, ValueError) as exc:
                notes.append(str(exc))
    record["build_cache"] = build.get("cache")
    try:
        setup_estimates(row, record["setup"], reference["gradient_count"])
    except ValueError as exc:
        notes.append(str(exc))
    record["status"] = ("ok" if not notes else
                        "censored" if all(": timeout (event " in note for note in notes) else "failed")
    row["note"] = "; ".join(notes)
    atomic_json(directory / f"{name}.result.json", record)
    return record


def spread_warning(name, record, max_spread=loaded_models.DEFAULT_MAX_SPREAD):
    """A line that flags a model whose paired rounds disagree too much to trust, or None."""
    ratio = loaded_models.record_ratio(record)
    if ratio is None or not loaded_models.disagree(ratio, max_spread):
        return None
    return (f"{name}: the slowest paired round took {ratio:.2f} times as long as the fastest "
            f"(more than {1 + max_spread:g}); time it again")


def rerun_advice(output, events, records):
    """Which models to time again because of machine load or disagreeing rounds."""
    inputs = set(records)
    loads = loaded_models.measurement_loads(events, inputs)
    loaded = loaded_models.above(loads, loaded_models.DEFAULT_MAX_LOAD)
    spread = {name for name, ratio in loaded_models.measurement_ratios(records.values(), inputs).items()
              if loaded_models.disagree(ratio, loaded_models.DEFAULT_MAX_SPREAD)}
    if not loaded | spread:
        return None
    return (f"{len(loaded | spread)} models need a rerun ({len(loaded)} measured above load "
            f"{loaded_models.DEFAULT_MAX_LOAD:g}, {len(spread)} with a round spread above "
            f"{loaded_models.DEFAULT_MAX_SPREAD:.0%}): {','.join(sorted(loaded | spread))}\n"
            f"Time them again with --models \"$(python3 tools/loaded_models.py {output})\" "
            "and publish both runs; see docs/benchmarks.md.")


def write_summary(output, records):
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text("\t".join(COLS) + "\n" +
                         "".join(row_line(records[m]["row"]) for m in sorted(records)))
    temporary.replace(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmdstan", type=pathlib.Path)
    parser.add_argument("pdb", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument("--corpus", choices=[c for c in COLLECTIONS if c != "regressions"],
                        default="all")
    parser.add_argument("--filter", default="", help="time models whose names contain this")
    parser.add_argument("--models", default="", help="comma-separated exact model names to time")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--warmup-ms", type=int, default=20)
    parser.add_argument("--measure-ms", type=int, default=40,
                        help="measured window per evaluation point")
    parser.add_argument("--points", type=int, default=10,
                        help="evaluation points; gradient time is their mean")
    parser.add_argument("--points-file", type=pathlib.Path, default=benchmark_points.DEFAULT_PATH,
                        help="reference-run points and gradient counts (tools/gen_benchmark_points.py)")
    parser.add_argument("--gradient-timeout", type=float, default=60)
    parser.add_argument("--build-timeout", type=float, default=900)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--bench", type=pathlib.Path, default=BENCH)
    parser.add_argument("--stanc", "--cmdstan-stanc", type=pathlib.Path, default=STANC,
                        help="compiler for the CmdStan model header")
    parser.add_argument("--stancflags", default="", help="flags for CmdStan header generation")
    parser.add_argument("--stanli-compile", type=pathlib.Path, default=STANLI_COMPILE)
    parser.add_argument("--build-cache", type=pathlib.Path,
                        help="directory of reusable CmdStan builds "
                             f"(default: $STANLI_BENCH_CACHE or {DEFAULT_CACHE})")
    parser.add_argument("--no-build-cache", action="store_true",
                        help="build every CmdStan binary inside the run directory")
    parser.add_argument("--allow-unpinned-cmdstan", action="store_true",
                        help="measure against a CmdStan checkout other than the "
                             "CMDSTAN_SHA pinned in deps/pins.env")
    parser.add_argument("--build-jobs", type=int, default=8,
                        help="gradient driver builds to run at once before timing starts")
    args = parser.parse_args(argv)
    if args.build_cache and args.no_build_cache:
        parser.error("--build-cache and --no-build-cache are exclusive")
    if args.build_jobs < 1:
        parser.error("--build-jobs must be at least one")
    if args.rounds < 2 or args.rounds % 2:
        parser.error("--rounds must be even and at least two for balanced engine order")
    if not all(1 <= n <= 60000 for n in (args.warmup_ms, args.measure_ms)):
        parser.error("timing windows must be 1..60000 milliseconds")
    if not all(math.isfinite(n) and n > 0 for n in
               (args.gradient_timeout, args.build_timeout)):
        parser.error("phase timeouts must be finite and positive")
    if not 1 <= args.points <= 100:
        parser.error("--points must be 1..100")
    if args.gradient_timeout <= (args.warmup_ms + args.points * (args.measure_ms + 2)) / 1000:
        parser.error("gradient timeout must exceed warmup plus measurement")
    for key in ("cmdstan", "pdb", "output", "bench", "stanc", "stanli_compile", "points_file"):
        setattr(args, key, getattr(args, key).absolute())
    if os.getenv("STANLI_PROFILE_PREP", "0") != "0":
        parser.error("disable profiling for comparative measurements")
    # Compiler and runtime overrides change which code is measured. Require
    # explicit tool arguments rather than inherit a shell's experiment state.
    overrides = [k for k, v in os.environ.items() if v and
                 (k in ("STANC", "STANLI_COMPILE") or
                  k.startswith(("STANLI_NO_", "STANLI_PROFILE", "STANLI_LITE_",
                                "STANLI_BOUNDED_", "STANLI_STRUCTURED_",
                                "STANLI_ISLAND_",
                                "STANLI_WA_",
                                "STANLI_DEBUG_", "STANLI_DUMP_")))]
    if overrides:
        parser.error("unset benchmark environment overrides: " + ", ".join(sorted(overrides)))
    try:
        pin_check = toolchain.require_pinned_toolchain(
            args.cmdstan, args.stanc, args.allow_unpinned_cmdstan,
            stanc_declared=args.stanc != STANC.absolute())
    except ValueError as exc:
        parser.error(str(exc) + "\nOr pass --allow-unpinned-cmdstan to measure against "
                     "this one and record that in the manifest.")
    if args.no_build_cache:
        args.build_cache = None
    else:
        args.build_cache = pathlib.Path(args.build_cache or os.getenv("STANLI_BENCH_CACHE")
                                        or DEFAULT_CACHE).expanduser().absolute()
    # Resolve inputs in a separate temporary cache before freezing their identities.
    import tempfile
    with tempfile.TemporaryDirectory(prefix="stanli-bench-inputs-") as cache:
        inputs = {}
        cases = corpus_cases(args.pdb, args.corpus)
        try:
            names = selected_models(sorted(cases), args.filter, args.models)
        except ValueError as exc:
            parser.error(str(exc))
        for name in names:
            case = cases[name]
            data = pathlib.Path(cache) / f"{name}.json"
            shutil.copyfile(materialize_data(case, cache), data)
            inputs[name] = (case.source, data)
        if not inputs:
            parser.error("no models selected")
        try:
            document = benchmark_points.load(args.points_file)
            staged = reference_inputs(inputs, document, args.points, pathlib.Path(cache) / "points")
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        config = run_config(args)
        identities = {p.relative_to(REPO).as_posix(): sha(p) for p in (
            REPO / "harnesses/corpus_bench.py", REPO / "tools/benchmark_timer.hpp",
            REPO / "tools/bench_grad.cpp", REPO / "tools/bench_cmdstan_grad.cpp",
            REPO / "tools/cmdstan_ref.py", REPO / "tools/verify_refs.py",
            REPO / "tools/corpus_inventory.py", REPO / "tools/numerical_gates.py")}
        expected = dict(protocol=PROTOCOL, config=config,
                        machine=dict(platform=platform.platform(), host=platform.node(),
                                     processor=platform.processor(), logical_cpus=os.cpu_count()),
                        threads=THREAD_ENV, sources=identities,
                        stanli_source=checkout_identity(REPO),
                        executables={k: sha(getattr(args, k)) for k in
                                     ("bench", "stanc", "stanli_compile")},
                        toolchains={**({"unpinned": pin_check["mismatches"]}
                                       if pin_check["mismatches"] else {}),
                                    "cmdstan": checkout_identity(args.cmdstan),
                                    "stan": checkout_identity(args.cmdstan / "stan"),
                                    "math": checkout_identity(args.cmdstan / "stan/lib/stan_math"),
                                    "stanli_math": checkout_identity(REPO / "deps/math"),
                                    "stanli_stan": checkout_identity(REPO / "deps/stan"),
                                    "stanli_fmt": checkout_identity(REPO / "deps/fmt"),
                                    "libraries": library_identity(args.cmdstan),
                                    "clang_sha256": sha(shutil.which("clang++")),
                                    "build_environment": {k: os.getenv(k) for k in
                                        ("CC", "CXX", "CFLAGS", "CXXFLAGS", "CPPFLAGS", "LDFLAGS", "MAKEFLAGS")}},
                        inputs={m: {"stan": sha(s), "data": sha(d),
                                    **({"cmdstan_stan": sha(cmdstan_source_for(s))}
                                       if cmdstan_source_for(s) != s else {}),
                                    "collection": cases[m].collection,
                                    "point_source": staged[m]["source"],
                                    "gradient_count": staged[m]["gradient_count"],
                                    "reference_sha256": sha(staged[m]["reference"]),
                                    **({"points_sha256": sha(staged[m]["points"])}
                                       if staged[m]["points"] else {})}
                                for m, (s, d) in inputs.items()},
                        points_file_sha256=sha(args.points_file),
                        reference_settings=document["settings"])
        try:
            directory, manifest = open_run(args.output, expected, args.resume)
        except ValueError as exc:
            parser.error(str(exc))
        # Paths in raw commands remain valid after this process exits.
        (directory / "inputs").mkdir(exist_ok=True)
        for name, (stan, data) in inputs.items():
            copies = []
            for source, extension in ((stan, ".stan"), (data, ".json")):
                copied = directory / "inputs" / (name + extension)
                if copied.exists() and sha(copied) != sha(source):
                    parser.error(f"retained input was modified: {copied}")
                copied.write_bytes(source.read_bytes())
                copies.append(copied)
            cs_stan = cmdstan_source_for(stan)
            if cs_stan != stan:
                cs_copied = directory / "inputs" / (name + ".cmdstan.stan")
                if cs_copied.exists() and sha(cs_copied) != sha(cs_stan):
                    parser.error(f"retained input was modified: {cs_copied}")
                cs_copied.write_bytes(cs_stan.read_bytes())
            inputs[name] = tuple(copies)
        references = {}
        for name, item in staged.items():
            frozen = dict(item)
            for key, suffix in (("reference", ".reference.json"), ("points", ".points.json")):
                if item[key] is None:
                    continue
                copied = directory / "inputs" / (name + suffix)
                if copied.exists() and sha(copied) != sha(item[key]):
                    parser.error(f"retained input was modified: {copied}")
                copied.write_bytes(item[key].read_bytes())
                frozen[key] = copied
            references[name] = frozen
        runner, records = Runner(directory), {}
        for name in inputs:
            saved = directory / f"{name}.result.json"
            if args.resume and saved.exists():
                records[name] = json.loads(saved.read_text())
        pending = {name: copies for name, copies in inputs.items() if name not in records}
        cache = (CmdstanCache(BuildCache(args.build_cache), cache_context(args, expected),
                              manifest["run_id"]) if args.build_cache else None)
        started = time.perf_counter()
        builds = prebuild(pending, directory, runner, args, cache)
        with (directory / "build-prepass.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(
                started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), jobs=args.build_jobs,
                cache_directory=str(args.build_cache) if cache else None,
                wall_s=time.perf_counter() - started,
                models={name: dict(hit=build["cache"]["hit"], key=build["cache"].get("key"),
                                   model_hit=build["cache"].get("model_hit"),
                                   driver_hit=build["cache"].get("driver_hit"))
                        for name, build in builds.items()}), allow_nan=False) + "\n")
        for name, (stan, data) in inputs.items():
            if name not in records:
                print(f"{name}: paired gradient measurements", flush=True)
                records[name] = measure_model(name, stan, data, directory, manifest, runner, args,
                                              builds[name], references[name])
            write_summary(args.output, records)
            print(f"{name}: {records[name]['status']} {records[name]['row']['note']}", flush=True)
            warning = spread_warning(name, records[name])
            if warning:
                print(warning, flush=True)
        events = directory / "events.jsonl"
        advice = rerun_advice(args.output, events.read_text() if events.exists() else "", records)
        if advice:
            print(advice, flush=True)
        return int(any(r["status"] != "ok" for r in records.values()))


if __name__ == "__main__":
    raise SystemExit(main())
