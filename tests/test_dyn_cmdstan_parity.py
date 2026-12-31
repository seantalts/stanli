#!/usr/bin/env python3
"""End-to-end CmdStan parity suite for dynamic-container Stan models.

Modes:
  --record   Compile the real `.stan` fixtures in tests/fixtures/dyn_e2e/
             against the local pinned CmdStan checkout (deps/cmdstan) using
             tools/ref_driver.cpp and write tests/fixtures/dyn_cmdstan_refs.json.
  --replay   (Default; no CmdStan required) Compile and run every fixture
             through stanli_check (--points 0,1,2,3,4 --wa-values --status-json)
             and compare lp, every gradient entry, write_array column names &
             values, and runtime rejection categories against the pinned
             CmdStan reference JSON.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import pathlib
import subprocess
import sys
import tempfile
import time

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))

import check_status  # noqa: E402
import cmdstan_ref  # noqa: E402
import toolchain  # noqa: E402

FIXTURES_DIR = REPO / "tests" / "fixtures" / "dyn_e2e"
REGRESSIONS_DIR = REPO / "tests" / "regressions"
EXTRA_REGRESSION_MODELS = ("issue1001_slice_offset", "issue1010_keep_multi_index")
REFS_PATH = REPO / "tests" / "fixtures" / "dyn_cmdstan_refs.json"
DEFAULT_POINTS = (0, 1, 2, 3, 4)
ISSUE1010_SWEEP_M = (0.5, 1.5, 2.5, 3.5, 4.5)
REL_TOL = 1e-8
ABS_TOL = 1e-9


def _sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _discover_fixtures(fixtures_dir: pathlib.Path) -> list[tuple[str, pathlib.Path, pathlib.Path]]:
    out = []
    for stan in sorted(fixtures_dir.glob("*.stan")):
        data = stan.with_suffix(".json")
        if not data.is_file():
            raise SystemExit(f"missing matching data JSON for {stan}")
        out.append((stan.stem, stan, data))
    if fixtures_dir == FIXTURES_DIR and REGRESSIONS_DIR.is_dir():
        for stem in EXTRA_REGRESSION_MODELS:
            stan = REGRESSIONS_DIR / f"{stem}.stan"
            data = REGRESSIONS_DIR / f"{stem}.json"
            if stan.is_file() and data.is_file():
                out.append((stem, stan, data))
    if not out:
        raise SystemExit(f"no .stan fixtures found in {fixtures_dir}")
    return out


def _parse_jsonl_points(path: pathlib.Path) -> dict[int, dict]:
    pts: dict[int, dict] = {}
    if not path.is_file():
        return pts
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("{"):
            continue
        rec = json.loads(line)
        if rec.get("record") == "point":
            pts[int(rec["point"])] = rec
    return pts


def _compare_num(want_s: str, got_s: str, rel_tol: float, abs_tol: float) -> str | None:
    try:
        want = float(want_s)
        got = float(got_s)
    except ValueError:
        return None if want_s == got_s else f"non-numeric want={want_s} got={got_s}"
    if math.isnan(want) and math.isnan(got):
        return None
    if math.isinf(want) and math.isinf(got) and (want > 0) == (got > 0):
        return None
    if not math.isfinite(want) or not math.isfinite(got):
        return f"finiteness mismatch want={want_s} got={got_s}"
    tol = max(abs_tol, rel_tol * max(abs(want), abs(got)))
    diff = abs(got - want)
    if diff > tol:
        return f"want={want_s} got={got_s} diff={diff:.3e} tol={tol:.3e}"
    return None


def compare_point(ref_pt: dict, got_pt: dict, rel_tol: float = REL_TOL,
                  abs_tol: float = ABS_TOL) -> list[str]:
    errs: list[str] = []
    ref_ok = bool(ref_pt.get("ok"))
    got_ok = bool(got_pt.get("ok"))
    if ref_ok != got_ok:
        errs.append(
            f"ok mismatch: cmdstan={ref_ok} ({ref_pt.get('error', '')}: "
            f"{str(ref_pt.get('message', ''))[:100]}) vs "
            f"stanli={got_ok} ({got_pt.get('error', '')}: "
            f"{str(got_pt.get('message', ''))[:100]})"
        )
        return errs
    if not ref_ok:
        # Both rejected: ensure stanli did not fail with an internal error and
        # matches CmdStan's rejection class (domain_error vs out_of_range /
        # invalid_argument).
        rerr = str(ref_pt.get("error", "")).lower()
        gerr = str(got_pt.get("error", "")).lower()
        gmsg = str(got_pt.get("message", "")).lower()
        if "internal" in gerr or "internal error" in gmsg or "invariant" in gmsg:
            errs.append(f"stanli rejected with internal error: {got_pt.get('error')}: {got_pt.get('message')}")
        elif rerr and gerr != rerr:
            errs.append(
                f"rejection class mismatch: cmdstan={rerr} ({str(ref_pt.get('message', ''))[:80]}) "
                f"vs stanli={gerr} ({str(got_pt.get('message', ''))[:80]})"
            )
        return errs

    ref_lpg = ref_pt.get("lp_grad") or []
    got_lpg = got_pt.get("lp_grad") or []
    if len(ref_lpg) != len(got_lpg):
        errs.append(f"lp_grad len mismatch: cmdstan={len(ref_lpg)} stanli={len(got_lpg)}")
    else:
        for i, (w, g) in enumerate(zip(ref_lpg, got_lpg)):
            d = _compare_num(w, g, rel_tol, abs_tol)
            if d:
                label = "lp" if i == 0 else f"grad[{i - 1}]"
                errs.append(f"{label}: {d}")
                if len(errs) >= 6:
                    break

    ref_wa = ref_pt.get("wa")
    got_wa = got_pt.get("wa")
    if ref_wa is not None:
        if got_wa is None:
            meta = got_pt.get("write_array") or {}
            errs.append(f"write_array missing: {meta.get('message', 'no output')}")
        elif ref_wa.get("names") != got_wa.get("names"):
            errs.append(
                f"write_array names differ: cmdstan={ref_wa.get('names')[:8]} "
                f"stanli={got_wa.get('names')[:8]}"
            )
        else:
            rvals = ref_wa.get("values") or []
            gvals = got_wa.get("values") or []
            if len(rvals) != len(gvals):
                errs.append(f"write_array len mismatch: cmdstan={len(rvals)} stanli={len(gvals)}")
            else:
                for col, w, g in zip(ref_wa["names"], rvals, gvals):
                    d = _compare_num(w, g, rel_tol, abs_tol)
                    if d:
                        errs.append(f"wa[{col}]: {d}")
                        if len(errs) >= 10:
                            break
    return errs


def record_refs(fixtures_dir: pathlib.Path, out_path: pathlib.Path,
                cmdstan: pathlib.Path, points: tuple[int, ...], jobs: int) -> int:
    stanc = cmdstan / "bin" / "stanc"
    if not stanc.is_file():
        raise SystemExit(f"CmdStan stanc not found at {stanc}")
    toolchain.require_pinned_toolchain(cmdstan, stanc_path=stanc)
    driver = REPO / "tools" / "ref_driver.cpp"
    whole = cmdstan_ref.compile_cmd(cmdstan, "M", "D", "E", opt="-O1", sundials=True)
    compile_flags = whole[:whole.index("-include")]
    link_tail = whole[whole.index("D") + 1:whole.index("-o")]

    fixtures = _discover_fixtures(fixtures_dir)
    pt_arg = ",".join(map(str, points))
    t0 = time.monotonic()

    with tempfile.TemporaryDirectory(prefix="dyn_cmdstan_rec_") as tmp:
        work = pathlib.Path(tmp)

        def rec_one(item: tuple[str, pathlib.Path, pathlib.Path]) -> tuple[str, dict]:
            name, stan, data = item
            mdir = work / name
            mdir.mkdir(parents=True, exist_ok=True)
            hpp = mdir / f"{name}.hpp"
            st = subprocess.run([str(stanc), str(stan), f"--o={hpp}"],
                                capture_output=True, text=True)
            if st.returncode != 0:
                return name, {
                    "stan_sha256": _sha256_file(stan),
                    "data_sha256": _sha256_file(data),
                    "outcome": "stanc_fail",
                    "error": st.stderr.strip()[-400:],
                    "points": {},
                }
            exe = mdir / "ref"
            comp = subprocess.run(
                cmdstan_ref.compile_cmd(cmdstan, hpp, driver, exe, opt="-O1", sundials=True),
                capture_output=True, text=True,
            )
            if comp.returncode != 0:
                return name, {
                    "stan_sha256": _sha256_file(stan),
                    "data_sha256": _sha256_file(data),
                    "outcome": "build_fail",
                    "error": comp.stderr.strip()[-500:],
                    "points": {},
                }
            status_path = mdir / "status.jsonl"
            run = subprocess.run(
                [str(exe), str(data), "--points", pt_arg, "--status-json", str(status_path)],
                capture_output=True, text=True, timeout=60,
            )
            pts = _parse_jsonl_points(status_path)
            repo_prefix = str(REPO) + "/"
            for pt in pts.values():
                for key in ("message",):
                    if isinstance(pt.get(key), str):
                        pt[key] = pt[key].replace(repo_prefix, "")
                wa = pt.get("write_array")
                if isinstance(wa, dict) and isinstance(wa.get("message"), str):
                    wa["message"] = wa["message"].replace(repo_prefix, "")
            return name, {
                "stan_sha256": _sha256_file(stan),
                "data_sha256": _sha256_file(data),
                "outcome": ("ok" if (run.returncode == 0 and set(pts.keys()) == set(points))
                            else f"run_fail_rc_{run.returncode}_pts_{len(pts)}_{len(points)}"),
                "points": {str(k): v for k, v in sorted(pts.items())},
            }

        with ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
            results = list(ex.map(rec_one, fixtures))

    models = {}
    bad = 0
    for name, entry in results:
        models[name] = entry
        n_ok = sum(1 for p in entry["points"].values() if p.get("ok"))
        n_rej = sum(1 for p in entry["points"].values() if not p.get("ok"))
        tag = entry["outcome"]
        print(f"  RECORD {name:30s} {tag:12s} ok={n_ok} rej={n_rej}")
        if tag != "ok":
            print(f"    detail: {entry.get('error', '')[:200]}")
            bad += 1

    pins = toolchain.pins()
    payload = {
        "schema": 1,
        "points": list(points),
        "ref_driver_sha256": cmdstan_ref.driver_digest(driver)[:16],
        "recorded": {
            "cmdstan": pins["CMDSTAN_SHA"],
            "stan": pins["STAN_SHA"],
            "math": pins["MATH_SHA"],
            "stanc3": pins["STANC3_UPSTREAM_SHA"],
        },
        "models": models,
    }
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {out_path} ({len(models)} models, {bad} build/stanc errors, {time.monotonic() - t0:.1f}s)")
    return 1 if bad else 0


def replay_refs(fixtures_dir: pathlib.Path, refs_path: pathlib.Path,
                check_bin: pathlib.Path, only: str, timeout_s: float) -> int:
    if not refs_path.is_file():
        raise SystemExit(f"reference JSON not found: {refs_path}")
    if not check_bin.is_file():
        raise SystemExit(f"stanli_check not found: {check_bin}")
    refs = json.loads(refs_path.read_text(encoding="utf-8"))
    recorded = refs.get("recorded")
    if not isinstance(recorded, dict):
        raise SystemExit(
            f"{refs_path}: missing 'recorded' provenance block; re-run --record"
        )
    pins = toolchain.pins()
    pin_map = (
        ("cmdstan", "CMDSTAN_SHA"),
        ("stan", "STAN_SHA"),
        ("math", "MATH_SHA"),
        ("stanc3", "STANC3_UPSTREAM_SHA"),
    )
    for key, pin_key in pin_map:
        got_pin = recorded.get(key)
        if not isinstance(got_pin, str) or not got_pin:
            raise SystemExit(
                f"{refs_path}: missing recorded {key!r} pin; re-run --record"
            )
        if got_pin != pins[pin_key]:
            raise SystemExit(
                f"{refs_path}: recorded against {key} {got_pin[:12]}, "
                f"deps/pins.env pins {pins[pin_key][:12]}; re-run --record"
            )
    models_ref = refs["models"]
    points = refs.get("points", list(DEFAULT_POINTS))
    pt_arg = ",".join(map(str, points))
    fixtures = _discover_fixtures(fixtures_dir)

    passed = 0
    failed = 0
    total = 0
    t0 = time.monotonic()

    with tempfile.TemporaryDirectory(prefix="dyn_cmdstan_rep_") as tmp:
        work = pathlib.Path(tmp)
        for name, stan, data in fixtures:
            if only and only not in name:
                continue
            total += 1
            ref = models_ref.get(name)
            if ref is None:
                print(f"  FAIL {name:30s} missing from refs JSON")
                failed += 1
                continue
            if ref["stan_sha256"] != _sha256_file(stan) or ref["data_sha256"] != _sha256_file(data):
                print(f"  FAIL {name:30s} fixture changed; re-run --record")
                failed += 1
                continue
            if ref["outcome"] != "ok":
                print(f"  FAIL {name:30s} CmdStan reference outcome={ref['outcome']}")
                failed += 1
                continue
            ref_keys = {int(k) for k in ref["points"].keys()}
            if ref_keys != set(points):
                print(f"  FAIL {name:30s} point set mismatch: ref={sorted(ref_keys)} want={sorted(points)}")
                failed += 1
                continue

            status_path = work / f"{name}.jsonl"
            try:
                proc = subprocess.run(
                    [str(check_bin), str(stan), str(data), "--points", pt_arg,
                     "--wa-values", "--status-json", str(status_path)],
                    capture_output=True, text=True, timeout=timeout_s,
                )
            except subprocess.TimeoutExpired:
                print(f"  FAIL {name:30s} TIMEOUT({timeout_s:.0f}s)")
                failed += 1
                continue

            if proc.returncode != 0:
                print(f"  FAIL {name:30s} EXIT rc={proc.returncode}")
                failed += 1
                continue
            status = check_status.read(status_path)
            if status.compile is None or not status.compile.get("ok"):
                msg = (status.compile or {}).get("message") or proc.stderr.strip().splitlines()[-1:] or ["compile failed"]
                if isinstance(msg, list):
                    msg = msg[0]
                print(f"  FAIL {name:30s} COMPILE: {str(msg)[:120]}")
                failed += 1
                continue

            got_pts = _parse_jsonl_points(status_path)
            model_errs: list[str] = []
            want_keys = {int(k) for k in ref["points"].keys()}
            extra_keys = sorted(set(got_pts.keys()) - want_keys)
            if extra_keys:
                model_errs.append(f"unexpected extra points: {extra_keys}")
            for p_str, ref_pt in sorted(ref["points"].items(), key=lambda kv: int(kv[0])):
                p_idx = int(p_str)
                got_pt = got_pts.get(p_idx)
                if got_pt is None:
                    model_errs.append(f"pt{p_idx}: missing from stanli_check output")
                    continue
                for e in compare_point(ref_pt, got_pt):
                    model_errs.append(f"pt{p_idx}: {e}")
            if model_errs:
                print(f"  FAIL {name:30s} {model_errs[0][:120]}")
                failed += 1
            else:
                print(f"  PASS {name:30s} ({len(ref['points'])} pts)")
                passed += 1

    skipped = 0
    print(f"test_dyn_cmdstan_parity: {passed}/{total} PASS, {failed} FAIL ({time.monotonic() - t0:.1f}s)")
    if not only or "issue1010_keep_multi_index" in only:
        sweep_status = check_issue1010_param_sweep(check_bin)
        if sweep_status == "fail":
            failed += 1
        elif sweep_status == "skip":
            skipped += 1
    if skipped:
        print(f"test_dyn_cmdstan_parity: summary {passed}/{total} PASS, {failed} FAIL, {skipped} SKIP")
    return 1 if failed else 0


def check_issue1010_param_sweep(check_bin: pathlib.Path) -> str:
    """Verify issue1010_keep_multi_index at m=0.5..4.5 (nk=4..0) via libstanli."""
    import ctypes
    lib_candidates = (
        list(check_bin.parent.glob("libstanli.dylib"))
        + list(check_bin.parent.glob("libstanli.so"))
        + list(check_bin.parent.glob("stanli.dll"))
        + list(check_bin.parent.glob("libstanli.dll"))
    )
    stan = REGRESSIONS_DIR / "issue1010_keep_multi_index.stan"
    data_path = REGRESSIONS_DIR / "issue1010_keep_multi_index.json"
    if not lib_candidates or not stan.is_file() or not data_path.is_file():
        print("  SKIP issue1010_keep_multi_index m-sweep (libstanli not found)")
        return "skip"
    data = json.loads(data_path.read_text(encoding="utf-8"))
    ys = data["y"]
    mir_proc = subprocess.run([str(check_bin), "--emit-mir", str(stan)],
                              capture_output=True, text=True, timeout=15)
    if mir_proc.returncode != 0:
        print(f"  FAIL issue1010_sweep emit-mir: {mir_proc.stderr.strip()[:120]}")
        return "fail"
    try:
        lib = ctypes.CDLL(str(lib_candidates[0]))
    except OSError as exc:
        msg = str(exc).replace(str(lib_candidates[0]), "")
        san_tokens = (
            "undefined symbol: __asan_",
            "undefined symbol: __ubsan_",
            "undefined symbol: __tsan_",
            "undefined symbol: __msan_",
            "undefined symbol: __sanitizer_",
            "libasan.",
            "libubsan.",
            "libtsan.",
            "libclang_rt.asan",
            "libclang_rt.ubsan",
            "libclang_rt.tsan",
        )
        if any(tok in msg for tok in san_tokens):
            print("  SKIP issue1010_sweep (sanitizer-instrumented libstanli cannot be dlopened by Python)")
            return "skip"
        raise
    lib.stanli_model_new_with_opts.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_void_p,
        ctypes.c_char_p, ctypes.c_size_t,
    ]
    lib.stanli_model_new_with_opts.restype = ctypes.c_void_p
    lib.stanli_model_free.argtypes = [ctypes.c_void_p]
    lib.stanli_grad.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_char_p, ctypes.c_size_t,
    ]
    lib.stanli_grad.restype = ctypes.c_int
    err = ctypes.create_string_buffer(2048)
    m_handle = lib.stanli_model_new_with_opts(
        mir_proc.stdout.encode("utf-8"),
        json.dumps(data).encode("utf-8"),
        None, err, len(err),
    )
    if not m_handle:
        print(f"  FAIL issue1010_sweep COMPILE: {err.value.decode('utf-8', 'replace')[:120]}")
        return "fail"
    try:
        for m_val in ISSUE1010_SWEEP_M:
            kept = [v for v in ys if v > m_val]
            want_lp = sum(v - m_val for v in kept)
            want_g = -float(len(kept))
            q = (ctypes.c_double * 1)(m_val)
            g = (ctypes.c_double * 1)()
            lp = ctypes.c_double()
            rc = lib.stanli_grad(m_handle, q, 1, ctypes.byref(lp), g, err, len(err))
            if rc != 0:
                print(f"  FAIL issue1010_sweep m={m_val} nk={len(kept)} rc={rc}: "
                      f"{err.value.decode('utf-8', 'replace')[:120]}")
                return "fail"
            if abs(lp.value - want_lp) > 1e-11 or abs(g[0] - want_g) > 1e-11:
                print(f"  FAIL issue1010_sweep m={m_val} nk={len(kept)} "
                      f"lp={lp.value}!={want_lp} g={g[0]}!={want_g}")
                return "fail"
        print(f"  PASS issue1010_sweep m={ISSUE1010_SWEEP_M} (nk=4..0)")
        return "pass"
    finally:
        lib.stanli_model_free(m_handle)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--record", action="store_true", help="record CmdStan references")
    mode.add_argument("--replay", action="store_true", help="replay against pinned references (default)")
    ap.add_argument("--fixtures-dir", type=pathlib.Path, default=FIXTURES_DIR)
    ap.add_argument("--refs", type=pathlib.Path, default=REFS_PATH)
    ap.add_argument("--cmdstan", type=pathlib.Path, default=REPO / "deps" / "cmdstan")
    ap.add_argument("--stanli-check", type=pathlib.Path, default=REPO / "build-rel" / "stanli_check")
    ap.add_argument("--only", default="", help="substring filter on fixture name")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--timeout", type=float, default=30.0)
    args = ap.parse_args(argv)
    if args.record:
        return record_refs(args.fixtures_dir, args.refs, args.cmdstan, DEFAULT_POINTS, args.jobs)
    return replay_refs(args.fixtures_dir, args.refs, args.stanli_check, args.only, args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())
