#!/usr/bin/env python3
"""Repeatable StanLIR interpreter (STANLI_DISABLE_JIT=1) and WASM benchmark harness.

Supports two modes (Default compiler mode only):
  1. Single-build baseline measurement:
       python3 tools/bench_interp_wasm.py --native-bench build-rel/bench_grad \
           [--wasm-dir build-wasm] [--rounds 5] [--markdown-out ...] [--json-out ...] [--tsv-out ...]
  2. Paired ABBA comparison between two builds:
       python3 tools/bench_interp_wasm.py \
           --base-native base/bench_grad --new-native new/bench_grad \
           [--base-wasm base/build-wasm --new-wasm new/build-wasm] \
           [--rounds 5] [--regression-threshold 5.0] [--fail-on-regression]
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
import zipfile

REPO = Path(__file__).resolve().parent.parent
BENCH_WASM_CJS = REPO / "tools" / "bench_wasm.cjs"

THREAD_ENV = {
    "STAN_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
}


@dataclass(frozen=True)
class SuiteEntry:
    name: str
    tier: str
    model_name: str
    data_name: str


@dataclass(frozen=True)
class ResolvedCase:
    name: str
    tier: str
    model_name: str
    data_name: str
    stan_path: Path
    data_path: Path


# Curated posteriordb suite spanning tiny (<2 us JIT), medium (5-50 us JIT),
# and larger (>50 us JIT) models so interpreter and WASM changes can be
# tracked in minutes without running the full 400-model corpus.
DEFAULT_SUITE: tuple[SuiteEntry, ...] = (
    SuiteEntry("eight_schools-eight_schools_noncentered", "tiny",
               "eight_schools_noncentered", "eight_schools"),
    SuiteEntry("eight_schools-eight_schools_centered", "tiny",
               "eight_schools_centered", "eight_schools"),
    SuiteEntry("kidiq-kidscore_momhs", "tiny",
               "kidscore_momhs", "kidiq"),
    SuiteEntry("arK-arK", "tiny",
               "arK", "arK"),
    SuiteEntry("earnings-logearn_interaction", "tiny",
               "logearn_interaction", "earnings"),
    SuiteEntry("radon_mn-radon_variable_intercept_noncentered", "tiny",
               "radon_variable_intercept_noncentered", "radon_mn"),
    SuiteEntry("nes1972-nes", "medium",
               "nes", "nes1972"),
    SuiteEntry("wells_data-wells_daae_c_model", "medium",
               "wells_daae_c_model", "wells_data"),
    SuiteEntry("butterfly-multi_occupancy", "medium",
               "multi_occupancy", "butterfly"),
    SuiteEntry("radon_all-radon_pooled", "medium",
               "radon_pooled", "radon_all"),
    SuiteEntry("science_irt-grsm_latent_reg_irt", "large",
               "grsm_latent_reg_irt", "science_irt"),
    SuiteEntry("ecdc0401-covid19imperial_v2", "large",
               "covid19imperial_v2", "ecdc0401"),
    SuiteEntry("election88-election88_full", "large",
               "election88_full", "election88"),
)


def abba_order(round_index: int) -> tuple[str, str]:
    """Return interleaved arm execution order (AB, BA, AB, BA, ...)."""
    return ("base", "new") if round_index % 2 == 0 else ("new", "base")


def geomean(values: list[float]) -> float | None:
    positive = [v for v in values if v is not None and v > 0 and math.isfinite(v)]
    if not positive:
        return None
    return math.exp(sum(math.log(v) for v in positive) / len(positive))


def summarize_samples_ns(samples_ns: list[float]) -> dict:
    if not samples_ns:
        raise ValueError("cannot summarize empty sample list")
    us = [x / 1000.0 for x in samples_ns]
    return {
        "median_us": statistics.median(us),
        "min_us": min(us),
        "max_us": max(us),
        "samples_ns": list(samples_ns),
    }


def summarize_ab(base_samples_ns: list[float], new_samples_ns: list[float],
                 regression_threshold_pct: float = 5.0) -> dict:
    if len(base_samples_ns) != len(new_samples_ns):
        raise ValueError(
            f"unequal ABBA sample counts: base={len(base_samples_ns)}, "
            f"new={len(new_samples_ns)}"
        )
    base = summarize_samples_ns(base_samples_ns)
    new = summarize_samples_ns(new_samples_ns)
    paired_ratios = [b / n for b, n in zip(base_samples_ns, new_samples_ns)]
    paired_speedup = statistics.median(paired_ratios)
    median_ratio = base["median_us"] / new["median_us"]
    delta_pct = (1.0 / paired_speedup - 1.0) * 100.0
    regression = delta_pct > regression_threshold_pct
    return {
        "base": base,
        "new": new,
        "speedup": paired_speedup,
        "paired_speedup_median": paired_speedup,
        "median_ratio": median_ratio,
        "delta_pct": delta_pct,
        "regression": regression,
    }


def measure_wasm_sizes(wasm_dir: Path) -> dict:
    """Measure raw and gzip (level 9) byte sizes of stanli.wasm and stanli.js."""
    wasm_dir = Path(wasm_dir)
    wasm_path = wasm_dir / "stanli.wasm"
    js_path = wasm_dir / "stanli.js"
    if not wasm_path.is_file():
        raise FileNotFoundError(f"missing {wasm_path}")
    if not js_path.is_file():
        raise FileNotFoundError(f"missing {js_path}")
    wasm_raw = wasm_path.read_bytes()
    js_raw = js_path.read_bytes()
    return {
        "dir": str(wasm_dir),
        "wasm_bytes": len(wasm_raw),
        "wasm_gzip_bytes": len(gzip.compress(wasm_raw, compresslevel=9)),
        "js_bytes": len(js_raw),
        "js_gzip_bytes": len(gzip.compress(js_raw, compresslevel=9)),
    }


def compare_wasm_sizes(base_sizes: dict, new_sizes: dict,
                       size_threshold_pct: float = 5.0) -> dict:
    def _diff(key: str) -> dict:
        b = base_sizes[key]
        n = new_sizes[key]
        delta = n - b
        pct = (delta / b * 100.0) if b else 0.0
        return {"base": b, "new": n, "delta_bytes": delta, "delta_pct": pct}

    wasm_raw = _diff("wasm_bytes")
    wasm_gz = _diff("wasm_gzip_bytes")
    js_raw = _diff("js_bytes")
    js_gz = _diff("js_gzip_bytes")
    return {
        "wasm_bytes": wasm_raw,
        "wasm_gzip_bytes": wasm_gz,
        "js_bytes": js_raw,
        "js_gzip_bytes": js_gz,
        "regression": wasm_gz["delta_pct"] > size_threshold_pct,
    }


def parse_bench_grad_timed(stdout: str) -> tuple[float, int]:
    """Parse bench_grad --timed JSON output -> (ns_per_grad, n_params)."""
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    if not lines:
        raise ValueError("empty bench_grad --timed output")
    data = json.loads(lines[-1])
    if data.get("protocol") != "stanli-gradient-v3":
        raise ValueError(f"unexpected protocol: {data.get('protocol')!r}")
    points = data.get("points") or []
    finite = [p for p in points if p.get("finite")]
    if not finite:
        raise ValueError("no finite point in bench_grad --timed output")
    p0 = finite[0]
    ns_per_grad = float(p0["elapsed_ns"]) / float(p0["iterations"])
    values = p0.get("values") or []
    n_params = max(0, len(values) - 1)
    return ns_per_grad, n_params


def parse_bench_grad_prep(stdout: str) -> dict:
    """Parse bench_grad --prep stdout: <prep_s> <n_params> <rss_bytes> <first_grad_s>."""
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    if not lines:
        raise ValueError("empty bench_grad --prep output")
    parts = lines[-1].split()
    if len(parts) < 4:
        raise ValueError(f"unexpected bench_grad --prep line: {lines[-1]!r}")
    return {
        "prep_s": float(parts[0]),
        "n_params": int(parts[1]),
        "rss_bytes": int(parts[2]),
        "first_grad_s": float(parts[3]),
    }


def parse_bench_wasm_output(stdout: str) -> dict:
    """Parse tools/bench_wasm.cjs output (either --json or legacy table)."""
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    if not lines:
        raise ValueError("empty bench_wasm.cjs output")
    last = lines[-1]
    if last.startswith("{"):
        payload = json.loads(last)
        if payload.get("protocol") != "stanli-wasm-bench-v1":
            raise ValueError(f"unexpected wasm protocol: {payload.get('protocol')!r}")
        rows = payload.get("rows") or []
        if not rows:
            raise ValueError("no model rows in bench_wasm.cjs --json output")
        row = rows[0]
        return {
            "ns_per_grad": float(row["ns_per_grad"]),
            "n_params": int(row["params"]),
            "prep_s": float(row["prep_s"]) if row.get("prep_s") is not None else None,
            "first_grad_s": (float(row["first_grad_s"])
                             if row.get("first_grad_s") is not None else None),
        }
    # Legacy plain-text table fallback:
    # model           params   ns/gradient
    # <stem>              10           520
    # geomean                          520
    for line in lines:
        parts = line.split()
        if len(parts) == 3 and parts[0] not in ("model", "geomean"):
            return {
                "ns_per_grad": float(parts[2]),
                "n_params": int(parts[1]),
                "prep_s": None,
                "first_grad_s": None,
            }
    raise ValueError(f"could not parse bench_wasm.cjs output: {stdout!r}")


_JIT_SUMMARY_RE = re.compile(
    r"stanli_jit summary:.*\bcompiled=(\d+).*\bjit_runs=(\d+)"
)


def parse_jit_stats_ran(stderr: str) -> bool:
    """Return True if STANLI_JIT_STATS=1 stderr proves JIT compiled and ran."""
    for line in stderr.splitlines():
        m = _JIT_SUMMARY_RE.search(line)
        if m and int(m.group(1)) > 0 and int(m.group(2)) > 0:
            return True
    return False


def find_compiler(explicit: Path | None, native_hints: list[Path | None]) -> Path:
    if explicit is not None:
        cand = Path(explicit)
        if not cand.is_file():
            raise FileNotFoundError(f"explicit --compiler not found: {cand}")
        if not os.access(cand, os.X_OK):
            raise PermissionError(f"explicit --compiler is not executable: {cand}")
        return cand.resolve()
    candidates: list[Path] = []
    for hint in native_hints:
        if hint is not None:
            candidates.append(Path(hint).resolve().parent / "stanli-compile")
    candidates.append(REPO / "deps" / "stanc3" / "stanli-compile")
    candidates.append(REPO / "build-rel" / "stanli-compile")
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()
    raise FileNotFoundError(
        "could not locate executable stanli-compile; pass --compiler PATH")


def resolve_suite(pdb_dir: Path, models: list[str] | None = None,
                  tiers: list[str] | None = None,
                  filter_substr: str = "") -> list[ResolvedCase]:
    pdb = Path(pdb_dir)
    if (pdb / "posterior_database").is_dir():
        pdb = pdb / "posterior_database"
    posteriors_dir = pdb / "posteriors"
    models_dir = pdb / "models" / "stan"
    data_dir = pdb / "data" / "data"

    if models:
        entries: list[SuiteEntry] = []
        by_name = {e.name: e for e in DEFAULT_SUITE}
        by_model = {e.model_name: e for e in DEFAULT_SUITE}
        for name in models:
            if name in by_name:
                entries.append(by_name[name])
            elif name in by_model:
                entries.append(by_model[name])
            else:
                pfile = posteriors_dir / f"{name}.json"
                if not pfile.is_file():
                    raise FileNotFoundError(f"unknown posterior {name!r} in {posteriors_dir}")
                meta = json.loads(pfile.read_text())
                entries.append(SuiteEntry(name, "custom",
                                          meta["model_name"], meta["data_name"]))
    else:
        entries = list(DEFAULT_SUITE)

    if tiers:
        tier_set = set(tiers)
        entries = [e for e in entries if e.tier in tier_set]
    if filter_substr:
        entries = [e for e in entries
                   if filter_substr in e.name or filter_substr in e.model_name]

    resolved: list[ResolvedCase] = []
    for e in entries:
        stan_path = models_dir / f"{e.model_name}.stan"
        zip_path = data_dir / f"{e.data_name}.json.zip"
        json_path = data_dir / f"{e.data_name}.json"
        data_path = zip_path if zip_path.is_file() else json_path
        if not stan_path.is_file():
            raise FileNotFoundError(f"missing Stan model: {stan_path}")
        if not data_path.is_file():
            raise FileNotFoundError(f"missing data file: {data_path}")
        resolved.append(ResolvedCase(e.name, e.tier, e.model_name, e.data_name,
                                     stan_path, data_path))
    return resolved


_FILE_HASH_CACHE: dict[tuple[Path, int, int], str] = {}


def _file_sha256(path: Path) -> str:
    resolved = path.resolve()
    st = resolved.stat()
    cache_key = (resolved, st.st_mtime_ns, st.st_size)
    cached = _FILE_HASH_CACHE.get(cache_key)
    if cached is not None:
        return cached
    h = hashlib.sha256()
    with resolved.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    _FILE_HASH_CACHE[cache_key] = digest
    return digest


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _run_subprocess(cmd: list[str], *, context: str, env: dict | None = None,
                    timeout: float = 120.0, text: bool = True) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            cmd, env=env, capture_output=True, text=text, check=True, timeout=timeout,
        )
    except subprocess.CalledProcessError as exc:
        err = exc.stderr
        if isinstance(err, bytes):
            err = err.decode("utf-8", errors="replace")
        err = (err or "").strip()
        detail = f": {err}" if err else ""
        raise RuntimeError(f"{context} failed (exit {exc.returncode}){detail}") from exc
    except subprocess.TimeoutExpired as exc:
        err = exc.stderr
        if isinstance(err, bytes):
            err = err.decode("utf-8", errors="replace")
        err = (err or "").strip()
        detail = f": {err}" if err else ""
        raise RuntimeError(f"{context} timed out after {timeout}s{detail}") from exc
    except OSError as exc:
        raise RuntimeError(f"{context} could not start ({cmd[0]}): {exc}") from exc


def materialize_case(case: ResolvedCase, compiler: Path, work_dir: Path,
                     timeout: float) -> tuple[Path, Path]:
    case_dir = work_dir / case.name
    case_dir.mkdir(parents=True, exist_ok=True)
    data_key = _file_sha256(case.data_path)[:12]
    mir_key = hashlib.sha256(
        f"{_file_sha256(case.stan_path)}:{_file_sha256(compiler)}:--model-only".encode()
    ).hexdigest()[:12]
    mir_path = case_dir / f"{case.model_name}.{mir_key}.mir"
    data_path = case_dir / f"{case.data_name}.{data_key}.json"
    if not data_path.is_file():
        if case.data_path.suffix == ".zip":
            with zipfile.ZipFile(case.data_path) as archive:
                payload = archive.read(archive.namelist()[0])
        else:
            payload = case.data_path.read_bytes()
        _atomic_write_bytes(data_path, payload)
    if not mir_path.is_file():
        # Match the shipped compilation pipeline.
        proc = _run_subprocess(
            [str(compiler), "--model-only", str(case.stan_path)],
            context=f"{case.name} [compile]",
            timeout=timeout,
            text=False,
        )
        _atomic_write_bytes(mir_path, proc.stdout)
    return mir_path, data_path


def _probe_native_jit_available(bench_bin: Path, mir: Path, data: Path,
                                timeout: float,
                                *, context: str = "native_jit_probe") -> bool:
    """Probe JIT availability once via bench_grad <mir> <data> 1 with STANLI_JIT_STATS=1."""
    env = dict(os.environ, **THREAD_ENV)
    env.pop("STANLI_DISABLE_JIT", None)
    env["STANLI_JIT_STATS"] = "1"
    proc = _run_subprocess(
        [str(bench_bin), str(mir), str(data), "1"],
        context=context,
        env=env,
        timeout=timeout,
        text=True,
    )
    return parse_jit_stats_ran(proc.stderr)


def _run_native_timed(bench_bin: Path, mir: Path, data: Path,
                      disable_jit: bool, warmup_ms: int, measure_ms: int,
                      timeout: float, *, context: str = "native_timed") -> tuple[float, int]:
    env = dict(os.environ, **THREAD_ENV)
    env.pop("STANLI_JIT_STATS", None)
    if disable_jit:
        env["STANLI_DISABLE_JIT"] = "1"
    else:
        env.pop("STANLI_DISABLE_JIT", None)
    proc = _run_subprocess(
        [str(bench_bin), str(mir), str(data), "--timed",
         "--warmup-ms", str(warmup_ms), "--measure-ms", str(measure_ms),
         "--points", "1"],
        context=context,
        env=env,
        timeout=timeout,
        text=True,
    )
    return parse_bench_grad_timed(proc.stdout)


def _run_native_prep(bench_bin: Path, mir: Path, data: Path,
                     disable_jit: bool, timeout: float,
                     *, context: str = "native_prep") -> dict:
    env = dict(os.environ, **THREAD_ENV)
    if disable_jit:
        env["STANLI_DISABLE_JIT"] = "1"
    else:
        env.pop("STANLI_DISABLE_JIT", None)
    proc = _run_subprocess(
        [str(bench_bin), str(mir), str(data), "--prep"],
        context=context,
        env=env,
        timeout=timeout,
        text=True,
    )
    return parse_bench_grad_prep(proc.stdout)


def _run_wasm_timed(node_bin: str, wasm_dir: Path, mir: Path, data: Path,
                    measure_ms: int, timeout: float,
                    *, context: str = "wasm_timed") -> dict:
    mod_js = Path(wasm_dir) / "stanli.js"
    env = dict(os.environ, **THREAD_ENV)
    proc = _run_subprocess(
        [node_bin, str(BENCH_WASM_CJS),
         "--module", str(mod_js),
         "--mir", str(mir),
         "--data", str(data),
         "--target-ms", str(measure_ms),
         "--json"],
        context=context,
        env=env,
        timeout=timeout,
        text=True,
    )
    return parse_bench_wasm_output(proc.stdout)


def evaluate_regressions(report: dict, threshold_pct: float = 5.0,
                         wasm_size_threshold_pct: float = 5.0) -> list[str]:
    """Return human-readable regression notices from an ABBA comparison report."""
    if report.get("mode") != "abba":
        return []
    regressions: list[str] = []
    for row in report.get("models", []):
        name = row["model"]
        for metric_key, label in (
            ("native_interp", "native interpreter"),
            ("native_jit", "native JIT"),
            ("wasm", "WASM"),
        ):
            comp = row.get(metric_key)
            if comp and comp["delta_pct"] > threshold_pct:
                regressions.append(
                    f"{name} ({label}): {comp['delta_pct']:+.2f}% "
                    f"({comp['base']['median_us']:.2f} -> {comp['new']['median_us']:.2f} us, "
                    f"speedup {comp['speedup']:.3f}x)"
                )
    wsize = report.get("wasm_sizes")
    if wsize and wsize["wasm_gzip_bytes"]["delta_pct"] > wasm_size_threshold_pct:
        gz = wsize["wasm_gzip_bytes"]
        regressions.append(
            f"stanli.wasm gzip size: {gz['delta_pct']:+.2f}% "
            f"({gz['base']} -> {gz['new']} bytes)"
        )
    return regressions


def _fmt_us(us: float | None) -> str:
    if us is None or not math.isfinite(us):
        return "-"
    if us >= 100.0:
        return f"{us:.1f}"
    if us >= 10.0:
        return f"{us:.2f}"
    return f"{us:.3f}"


def _fmt_range(summary: dict | None) -> str:
    if not summary:
        return "-"
    return f"{_fmt_us(summary['min_us'])}..{_fmt_us(summary['max_us'])}"


def _fmt_bytes(n: int) -> str:
    return f"{n:,} B ({n / (1024 * 1024):.2f} MiB)"


def format_single_markdown(report: dict) -> str:
    has_native = report["metadata"].get("native_bench") is not None
    has_wasm = report["metadata"].get("wasm_dir") is not None
    lines: list[str] = []
    lines.append("# StanLIR Interpreter & WASM Benchmark Report (Single Build)")
    lines.append("")
    meta = report["metadata"]
    lines.append(f"- **Rounds:** {meta['rounds']} (warmup {meta['warmup_ms']} ms, measure {meta['measure_ms']} ms)")
    lines.append(f"- **Host:** {meta.get('host', 'unknown')}")
    if has_native:
        lines.append(f"- **Native binary:** `{meta['native_bench']}`")
    if has_wasm:
        lines.append(f"- **WASM dir:** `{meta['wasm_dir']}`")
    lines.append("")

    if has_wasm and report.get("wasm_sizes"):
        ws = report["wasm_sizes"]
        lines.append("## WASM Binary Size")
        lines.append("")
        lines.append("| Artifact | Raw size | Gzip size (level 9) |")
        lines.append("| --- | ---: | ---: |")
        lines.append(f"| `stanli.wasm` | {_fmt_bytes(ws['wasm_bytes'])} | {_fmt_bytes(ws['wasm_gzip_bytes'])} |")
        lines.append(f"| `stanli.js` | {_fmt_bytes(ws['js_bytes'])} | {_fmt_bytes(ws['js_gzip_bytes'])} |")
        lines.append("")

    lines.append("## Per-Model Latencies")
    lines.append("")
    headers = ["Tier", "Model", "Params"]
    align = ["---", "---", "---:"]
    if has_native:
        headers += ["JIT us/grad (min..max)", "Interp us/grad (min..max)",
                    "Interp/JIT", "Prep ms", "1st-grad us"]
        align += ["---:", "---:", "---:", "---:", "---:"]
    if has_wasm:
        headers += ["WASM us/grad (min..max)"]
        align += ["---:"]
        if has_native:
            headers += ["WASM/Interp"]
            align += ["---:"]
        headers += ["WASM prep ms"]
        align += ["---:"]

    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(align) + " |")

    for row in report["models"]:
        cols = [row["tier"], f"`{row['model']}`", str(row.get("params", "-"))]
        if has_native:
            jit = row.get("native_jit")
            interp = row.get("native_interp")
            prep = row.get("native_prep")
            ratio = (interp["median_us"] / jit["median_us"]
                     if jit and interp else None)
            cols += [
                (f"{_fmt_us(jit['median_us'])} ({_fmt_range(jit)})" if jit
                 else ("unavailable" if row.get("native_jit_available") is False else "-")),
                f"{_fmt_us(interp['median_us'])} ({_fmt_range(interp)})" if interp else "-",
                f"{ratio:.2f}x" if ratio is not None else "-",
                f"{prep['prep_median_ms']:.2f}" if prep else "-",
                _fmt_us(prep["first_grad_median_us"]) if prep else "-",
            ]
        if has_wasm:
            wasm = row.get("wasm")
            cols += [f"{_fmt_us(wasm['median_us'])} ({_fmt_range(wasm)})" if wasm else "-"]
            if has_native:
                interp = row.get("native_interp")
                w_ratio = (wasm["median_us"] / interp["median_us"]
                           if wasm and interp else None)
                cols += [f"{w_ratio:.2f}x" if w_ratio is not None else "-"]
            w_prep = row.get("wasm_prep_median_ms")
            cols += [f"{w_prep:.2f}" if w_prep is not None else "-"]
        lines.append("| " + " | ".join(cols) + " |")

    gm = report.get("geomean", {})
    gm_cols = ["**geomean**", "", ""]
    if has_native:
        gm_cols += [
            f"**{_fmt_us(gm.get('native_jit_us'))}**",
            f"**{_fmt_us(gm.get('native_interp_us'))}**",
            f"**{gm['interp_over_jit']:.2f}x**" if gm.get("interp_over_jit") else "-",
            "-",
            "-",
        ]
    if has_wasm:
        gm_cols += [f"**{_fmt_us(gm.get('wasm_us'))}**"]
        if has_native:
            gm_cols += [f"**{gm['wasm_over_interp']:.2f}x**" if gm.get("wasm_over_interp") else "-"]
        gm_cols += ["-"]
    lines.append("| " + " | ".join(gm_cols) + " |")
    lines.append("")
    return "\n".join(lines)


def format_ab_markdown(report: dict) -> str:
    meta = report["metadata"]
    has_native = meta.get("base_native") is not None and meta.get("new_native") is not None
    has_wasm = meta.get("base_wasm") is not None and meta.get("new_wasm") is not None
    lines: list[str] = []
    lines.append("# StanLIR Interpreter & WASM ABBA Comparison Report")
    lines.append("")
    lines.append(f"- **Rounds:** {meta['rounds']} (interleaved AB/BA, warmup {meta['warmup_ms']} ms, measure {meta['measure_ms']} ms)")
    lines.append(f"- **Regression threshold:** > {meta['regression_threshold_pct']:.1f}% slower")
    if has_native:
        lines.append(f"- **Base native:** `{meta['base_native']}`")
        lines.append(f"- **New native:** `{meta['new_native']}`")
    if has_wasm:
        lines.append(f"- **Base WASM:** `{meta['base_wasm']}`")
        lines.append(f"- **New WASM:** `{meta['new_wasm']}`")
    lines.append("")

    if has_wasm and report.get("wasm_sizes"):
        ws = report["wasm_sizes"]
        lines.append("## WASM Binary Size Delta")
        lines.append("")
        lines.append("| Artifact | Base | New | Delta |")
        lines.append("| --- | ---: | ---: | ---: |")
        for key, label in (
            ("wasm_bytes", "`stanli.wasm` (raw)"),
            ("wasm_gzip_bytes", "`stanli.wasm` (gzip)"),
            ("js_bytes", "`stanli.js` (raw)"),
            ("js_gzip_bytes", "`stanli.js` (gzip)"),
        ):
            d = ws[key]
            lines.append(
                f"| {label} | {_fmt_bytes(d['base'])} | {_fmt_bytes(d['new'])} | "
                f"{d['delta_bytes']:+,} B ({d['delta_pct']:+.2f}%) |"
            )
        lines.append("")

    def _emit_table(title: str, metric_key: str):
        lines.append(f"## {title}")
        lines.append("")
        lines.append("| Tier | Model | Base us (min..max) | New us (min..max) | Speedup (base/new) | Delta | Status |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | --- |")
        speedups: list[float] = []
        for row in report["models"]:
            comp = row.get(metric_key)
            if not comp:
                continue
            speedups.append(comp["speedup"])
            status = "REGRESSION" if comp["regression"] else "ok"
            lines.append(
                f"| {row['tier']} | `{row['model']}` | "
                f"{_fmt_us(comp['base']['median_us'])} ({_fmt_range(comp['base'])}) | "
                f"{_fmt_us(comp['new']['median_us'])} ({_fmt_range(comp['new'])}) | "
                f"{comp['speedup']:.3f}x | {comp['delta_pct']:+.2f}% | {status} |"
            )
        gm = geomean(speedups)
        if gm is not None:
            lines.append(f"| **geomean** | | | | **{gm:.3f}x** | | |")
        lines.append("")

    if has_native:
        _emit_table("Native Interpreter (`STANLI_DISABLE_JIT=1`)", "native_interp")
        if any(r.get("native_jit") for r in report["models"]):
            _emit_table("Native JIT", "native_jit")
        elif meta.get("include_jit") or any(
            r.get("native_jit_available") is False for r in report["models"]
        ):
            lines.append("## Native JIT")
            lines.append("")
            lines.append("Unavailable (JIT disabled or unsupported in at least one native binary).")
            lines.append("")
    if has_wasm:
        _emit_table("Browser WASM (Node)", "wasm")

    regs = report.get("regressions") or []
    if regs:
        lines.append("## Regressions")
        lines.append("")
        for r in regs:
            lines.append(f"- {r}")
        lines.append("")
    else:
        lines.append("## Regressions")
        lines.append("")
        lines.append("None.")
        lines.append("")
    return "\n".join(lines)


def format_tsv(report: dict) -> str:
    out = io.StringIO()
    writer = csv.writer(out, delimiter="\t", lineterminator="\n")
    if report["mode"] == "single":
        writer.writerow([
            "tier", "model", "params",
            "jit_median_us", "jit_min_us", "jit_max_us",
            "interp_median_us", "interp_min_us", "interp_max_us",
            "interp_over_jit", "prep_median_ms", "first_grad_median_us",
            "wasm_median_us", "wasm_min_us", "wasm_max_us",
            "wasm_over_interp", "wasm_prep_median_ms",
        ])
        for row in report["models"]:
            jit = row.get("native_jit")
            interp = row.get("native_interp")
            prep = row.get("native_prep")
            wasm = row.get("wasm")
            writer.writerow([
                row["tier"], row["model"], row.get("params", ""),
                f"{jit['median_us']:.4f}" if jit else "",
                f"{jit['min_us']:.4f}" if jit else "",
                f"{jit['max_us']:.4f}" if jit else "",
                f"{interp['median_us']:.4f}" if interp else "",
                f"{interp['min_us']:.4f}" if interp else "",
                f"{interp['max_us']:.4f}" if interp else "",
                f"{interp['median_us'] / jit['median_us']:.4f}" if (jit and interp) else "",
                f"{prep['prep_median_ms']:.4f}" if prep else "",
                f"{prep['first_grad_median_us']:.4f}" if prep else "",
                f"{wasm['median_us']:.4f}" if wasm else "",
                f"{wasm['min_us']:.4f}" if wasm else "",
                f"{wasm['max_us']:.4f}" if wasm else "",
                f"{wasm['median_us'] / interp['median_us']:.4f}" if (wasm and interp) else "",
                f"{row['wasm_prep_median_ms']:.4f}" if row.get("wasm_prep_median_ms") is not None else "",
            ])
    else:
        writer.writerow([
            "tier", "model", "metric",
            "base_median_us", "base_min_us", "base_max_us",
            "new_median_us", "new_min_us", "new_max_us",
            "speedup", "paired_speedup_median", "delta_pct", "regression",
        ])
        for row in report["models"]:
            for metric_key in ("native_interp", "native_jit", "wasm"):
                comp = row.get(metric_key)
                if not comp:
                    continue
                writer.writerow([
                    row["tier"], row["model"], metric_key,
                    f"{comp['base']['median_us']:.4f}",
                    f"{comp['base']['min_us']:.4f}",
                    f"{comp['base']['max_us']:.4f}",
                    f"{comp['new']['median_us']:.4f}",
                    f"{comp['new']['min_us']:.4f}",
                    f"{comp['new']['max_us']:.4f}",
                    f"{comp['speedup']:.4f}",
                    f"{comp['paired_speedup_median']:.4f}",
                    f"{comp['delta_pct']:.3f}",
                    "1" if comp["regression"] else "0",
                ])
    return out.getvalue()


def run_single_mode(args, cases: list[ResolvedCase], compiler: Path,
                    work_dir: Path) -> dict:
    native_bin = Path(args.native_bench).resolve() if args.native_bench else None
    wasm_dir = Path(args.wasm_dir).resolve() if args.wasm_dir else None
    wasm_sizes = measure_wasm_sizes(wasm_dir) if wasm_dir else None

    jit_available: bool | None = None
    model_rows: list[dict] = []
    for idx, case in enumerate(cases, 1):
        mir, data = materialize_case(case, compiler, work_dir, args.timeout)
        row: dict = {"tier": case.tier, "model": case.name, "model_name": case.model_name}
        n_params = None

        if native_bin is not None:
            if jit_available is None:
                jit_available = _probe_native_jit_available(
                    native_bin, mir, data, args.timeout,
                    context=f"{case.name} [native jit probe]")
            jit_samples: list[float] = []
            interp_samples: list[float] = []
            prep_s_list: list[float] = []
            fg_s_list: list[float] = []
            for r in range(args.rounds):
                if jit_available:
                    jit_ns, n_p = _run_native_timed(
                        native_bin, mir, data, False, args.warmup_ms, args.measure_ms,
                        args.timeout, context=f"{case.name} [native jit round {r + 1}]")
                    jit_samples.append(jit_ns)
                    n_params = n_p
                interp_ns, n_p = _run_native_timed(
                    native_bin, mir, data, True, args.warmup_ms, args.measure_ms,
                    args.timeout, context=f"{case.name} [native interp round {r + 1}]")
                interp_samples.append(interp_ns)
                if n_params is None:
                    n_params = n_p
                prep_rec = _run_native_prep(
                    native_bin, mir, data, True, args.timeout,
                    context=f"{case.name} [native prep round {r + 1}]")
                prep_s_list.append(prep_rec["prep_s"])
                if math.isfinite(prep_rec["first_grad_s"]):
                    fg_s_list.append(prep_rec["first_grad_s"])
            row["native_jit_available"] = jit_available
            row["native_jit"] = summarize_samples_ns(jit_samples) if jit_available else None
            row["native_interp"] = summarize_samples_ns(interp_samples)
            row["native_prep"] = {
                "prep_median_ms": statistics.median(prep_s_list) * 1000.0,
                "first_grad_median_us": (statistics.median(fg_s_list) * 1e6
                                         if fg_s_list else float("nan")),
            }

        if wasm_dir is not None:
            wasm_samples: list[float] = []
            wasm_prep_list: list[float] = []
            for r in range(args.rounds):
                wrec = _run_wasm_timed(
                    args.node, wasm_dir, mir, data, args.measure_ms, args.timeout,
                    context=f"{case.name} [wasm round {r + 1}]")
                wasm_samples.append(wrec["ns_per_grad"])
                if n_params is None:
                    n_params = wrec["n_params"]
                if wrec["prep_s"] is not None:
                    wasm_prep_list.append(wrec["prep_s"])
            row["wasm"] = summarize_samples_ns(wasm_samples)
            if wasm_prep_list:
                row["wasm_prep_median_ms"] = statistics.median(wasm_prep_list) * 1000.0

        row["params"] = n_params
        model_rows.append(row)
        if not args.quiet:
            print(f"[{idx}/{len(cases)}] {case.name} ok", file=sys.stderr, flush=True)

    gm: dict = {}
    if native_bin is not None:
        jit_vals = [r["native_jit"]["median_us"] for r in model_rows if r.get("native_jit")]
        jit_gm = geomean(jit_vals) if len(jit_vals) == len(model_rows) else None
        interp_gm = geomean([r["native_interp"]["median_us"] for r in model_rows])
        gm["native_jit_us"] = jit_gm
        gm["native_interp_us"] = interp_gm
        if jit_gm and interp_gm:
            gm["interp_over_jit"] = interp_gm / jit_gm
    if wasm_dir is not None:
        wasm_gm = geomean([r["wasm"]["median_us"] for r in model_rows])
        gm["wasm_us"] = wasm_gm
        if native_bin is not None and wasm_gm and gm.get("native_interp_us"):
            gm["wasm_over_interp"] = wasm_gm / gm["native_interp_us"]

    return {
        "protocol": "stanli-interp-wasm-bench-v1",
        "mode": "single",
        "metadata": {
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "host": f"{platform.machine()} {platform.system()} {platform.release()}",
            "rounds": args.rounds,
            "warmup_ms": args.warmup_ms,
            "measure_ms": args.measure_ms,
            "native_bench": str(native_bin) if native_bin else None,
            "wasm_dir": str(wasm_dir) if wasm_dir else None,
            "compiler": str(compiler),
        },
        "wasm_sizes": wasm_sizes,
        "models": model_rows,
        "geomean": gm,
    }


def run_ab_mode(args, cases: list[ResolvedCase], compiler: Path,
                work_dir: Path) -> dict:
    base_native = Path(args.base_native).resolve() if args.base_native else None
    new_native = Path(args.new_native).resolve() if args.new_native else None
    base_wasm = Path(args.base_wasm).resolve() if args.base_wasm else None
    new_wasm = Path(args.new_wasm).resolve() if args.new_wasm else None

    wasm_size_comp = (
        compare_wasm_sizes(
            measure_wasm_sizes(base_wasm),
            measure_wasm_sizes(new_wasm),
            size_threshold_pct=args.wasm_size_threshold,
        )
        if base_wasm and new_wasm else None
    )

    both_jit_available: bool | None = None
    model_rows: list[dict] = []
    for idx, case in enumerate(cases, 1):
        mir, data = materialize_case(case, compiler, work_dir, args.timeout)
        row: dict = {"tier": case.tier, "model": case.name, "model_name": case.model_name}
        n_params = None

        if base_native and new_native:
            arms = {"base": base_native, "new": new_native}
            if args.include_jit and both_jit_available is None:
                base_jit_ok = _probe_native_jit_available(
                    base_native, mir, data, args.timeout,
                    context=f"{case.name} [base native jit probe]")
                new_jit_ok = _probe_native_jit_available(
                    new_native, mir, data, args.timeout,
                    context=f"{case.name} [new native jit probe]")
                both_jit_available = base_jit_ok and new_jit_ok
            interp_samples = {"base": [], "new": []}
            jit_samples = {"base": [], "new": []}
            for r in range(args.rounds):
                for arm in abba_order(r):
                    ns, n_p = _run_native_timed(
                        arms[arm], mir, data, True, args.warmup_ms, args.measure_ms,
                        args.timeout, context=f"{case.name} [{arm} native interp round {r + 1}]")
                    interp_samples[arm].append(ns)
                    n_params = n_p
                    if args.include_jit and both_jit_available:
                        j_ns, _ = _run_native_timed(
                            arms[arm], mir, data, False, args.warmup_ms, args.measure_ms,
                            args.timeout, context=f"{case.name} [{arm} native jit round {r + 1}]")
                        jit_samples[arm].append(j_ns)
            row["native_interp"] = summarize_ab(
                interp_samples["base"], interp_samples["new"],
                regression_threshold_pct=args.regression_threshold,
            )
            if args.include_jit:
                row["native_jit_available"] = bool(both_jit_available)
                row["native_jit"] = (
                    summarize_ab(
                        jit_samples["base"], jit_samples["new"],
                        regression_threshold_pct=args.regression_threshold,
                    )
                    if both_jit_available else None
                )

        if base_wasm and new_wasm:
            warms = {"base": base_wasm, "new": new_wasm}
            wasm_samples = {"base": [], "new": []}
            for r in range(args.rounds):
                for arm in abba_order(r):
                    wrec = _run_wasm_timed(
                        args.node, warms[arm], mir, data, args.measure_ms, args.timeout,
                        context=f"{case.name} [{arm} wasm round {r + 1}]")
                    wasm_samples[arm].append(wrec["ns_per_grad"])
                    if n_params is None:
                        n_params = wrec["n_params"]
            row["wasm"] = summarize_ab(
                wasm_samples["base"], wasm_samples["new"],
                regression_threshold_pct=args.regression_threshold,
            )

        row["params"] = n_params
        model_rows.append(row)
        if not args.quiet:
            print(f"[{idx}/{len(cases)}] {case.name} ok", file=sys.stderr, flush=True)

    report = {
        "protocol": "stanli-interp-wasm-bench-v1",
        "mode": "abba",
        "metadata": {
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "host": f"{platform.machine()} {platform.system()} {platform.release()}",
            "rounds": args.rounds,
            "warmup_ms": args.warmup_ms,
            "measure_ms": args.measure_ms,
            "regression_threshold_pct": args.regression_threshold,
            "wasm_size_threshold_pct": args.wasm_size_threshold,
            "base_native": str(base_native) if base_native else None,
            "new_native": str(new_native) if new_native else None,
            "include_jit": bool(args.include_jit),
            "base_wasm": str(base_wasm) if base_wasm else None,
            "new_wasm": str(new_wasm) if new_wasm else None,
            "compiler": str(compiler),
        },
        "wasm_sizes": wasm_size_comp,
        "models": model_rows,
    }
    report["regressions"] = evaluate_regressions(
        report,
        threshold_pct=args.regression_threshold,
        wasm_size_threshold_pct=args.wasm_size_threshold,
    )
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    # Single-build mode
    ap.add_argument("--native-bench", type=Path, default=None,
                    help="Path to native bench_grad binary for single-build mode")
    ap.add_argument("--wasm-dir", type=Path, default=None,
                    help="Directory containing stanli.js and stanli.wasm for single-build mode")
    # Paired ABBA comparison mode
    ap.add_argument("--base-native", type=Path, default=None,
                    help="Base native bench_grad binary for ABBA mode")
    ap.add_argument("--new-native", type=Path, default=None,
                    help="New native bench_grad binary for ABBA mode")
    ap.add_argument("--base-wasm", type=Path, default=None,
                    help="Base WASM build directory for ABBA mode")
    ap.add_argument("--new-wasm", type=Path, default=None,
                    help="New WASM build directory for ABBA mode")
    ap.add_argument("--include-jit", action="store_true",
                    help="In native ABBA mode, also compare JIT latencies alongside interpreter")
    # Suite & timing options
    ap.add_argument("--pdb", type=Path, default=REPO / "deps" / "posteriordb",
                    help="Path to posteriordb checkout (default: deps/posteriordb)")
    ap.add_argument("--compiler", type=Path, default=None,
                    help="Path to stanli-compile binary (default: auto-detected)")
    ap.add_argument("--node", default="node",
                    help="Path to Node.js executable for WASM runs (default: node)")
    ap.add_argument("--models", default="",
                    help="Comma-separated list of posterior or model names to run")
    ap.add_argument("--tier", action="append", choices=("tiny", "medium", "large"),
                    default=None, help="Filter suite by tier (repeatable)")
    ap.add_argument("--filter", default="",
                    help="Substring filter over posterior/model names")
    ap.add_argument("--rounds", type=int, default=5,
                    help="Number of measurement rounds per model (default: 5)")
    ap.add_argument("--warmup-ms", type=int, default=150,
                    help="Warmup window in ms for native bench_grad (default: 150)")
    ap.add_argument("--measure-ms", type=int, default=200,
                    help="Measurement window in ms per round (default: 200)")
    ap.add_argument("--timeout", type=float, default=120.0,
                    help="Per-command timeout in seconds (default: 120)")
    ap.add_argument("--work-dir", type=Path, default=None,
                    help="Optional persistent directory for compiled MIR and extracted data")
    # Regression & outputs
    ap.add_argument("--regression-threshold", type=float, default=5.0,
                    help="Flag ABBA latency regressions slower than this %% (default: 5.0)")
    ap.add_argument("--wasm-size-threshold", type=float, default=5.0,
                    help="Flag ABBA gzip WASM size growth above this %% (default: 5.0)")
    ap.add_argument("--fail-on-regression", action="store_true",
                    help="Exit with code 1 if any regression exceeds threshold in ABBA mode")
    ap.add_argument("--markdown-out", type=Path, default=None,
                    help="Write Markdown report to this file")
    ap.add_argument("--json-out", type=Path, default=None,
                    help="Write full JSON report to this file")
    ap.add_argument("--tsv-out", type=Path, default=None,
                    help="Write TSV summary table to this file")
    ap.add_argument("--quiet", action="store_true",
                    help="Suppress progress lines on stderr")
    return ap


def validate_args(args: argparse.Namespace) -> str:
    single = args.native_bench is not None or args.wasm_dir is not None
    ab_native = args.base_native is not None or args.new_native is not None
    ab_wasm = args.base_wasm is not None or args.new_wasm is not None
    ab = ab_native or ab_wasm
    if single and ab:
        raise ValueError("cannot mix single-build flags (--native-bench/--wasm-dir) with ABBA flags")
    if not single and not ab:
        raise ValueError("specify --native-bench/--wasm-dir (single mode) or --base-*/--new-* (ABBA mode)")
    if ab_native and (args.base_native is None or args.new_native is None):
        raise ValueError("ABBA native mode requires both --base-native and --new-native")
    if ab_wasm and (args.base_wasm is None or args.new_wasm is None):
        raise ValueError("ABBA WASM mode requires both --base-wasm and --new-wasm")
    if args.rounds < 1:
        raise ValueError("--rounds must be >= 1")
    return "abba" if ab else "single"


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    try:
        mode = validate_args(args)
    except ValueError as exc:
        ap.error(str(exc))

    models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
    cases = resolve_suite(args.pdb, models=models, tiers=args.tier, filter_substr=args.filter)
    if not cases:
        raise SystemExit("no benchmark models matched selection")
    compiler = find_compiler(args.compiler, [args.native_bench, args.base_native, args.new_native])

    if args.work_dir is not None:
        args.work_dir.mkdir(parents=True, exist_ok=True)
        report = (run_ab_mode(args, cases, compiler, args.work_dir)
                  if mode == "abba"
                  else run_single_mode(args, cases, compiler, args.work_dir))
    else:
        with tempfile.TemporaryDirectory(prefix="stanli_interp_wasm_") as tmp:
            work_dir = Path(tmp)
            report = (run_ab_mode(args, cases, compiler, work_dir)
                      if mode == "abba"
                      else run_single_mode(args, cases, compiler, work_dir))

    md = format_ab_markdown(report) if mode == "abba" else format_single_markdown(report)
    print(md)
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md + "\n")
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n")
    if args.tsv_out is not None:
        args.tsv_out.parent.mkdir(parents=True, exist_ok=True)
        args.tsv_out.write_text(format_tsv(report))

    if mode == "abba" and args.fail_on_regression and report.get("regressions"):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
