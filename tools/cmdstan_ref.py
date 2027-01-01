#!/usr/bin/env python3
"""The one recipe for a CmdStan reference binary, and the comparison loop.

stanc emits the model header, clang++ compiles it against the CmdStan
checkout's stan-math and links tbb, plus CVODES when the model can reach
the stiff ODE solvers. Every verification harness and benchmark rig in
the tree needs exactly this; what they vary is the driver they compile
in, the optimization level, whether they need sundials and how they run
subprocesses, so those stay per-caller parameters.

-ffp-contract=off matches CmdStan's own build (stan-math's makefiles set
it); without it the reference binary forms FMAs and drifts a few ULP from
what CmdStan actually computes, which is the whole point of the binary.
"""
import dataclasses
import hashlib
import json
import os
import pathlib
import platform
import subprocess

import check_status  # noqa: F401
from check_status import accepted  # noqa: F401

# ref_driver.cpp includes this header, so a reference binary depends on it.
PROTOCOL = pathlib.Path(__file__).resolve().parent / "check_protocol.hpp"


def _plain(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def driver_digest(driver):
    """sha256 of a driver's source together with tools/check_protocol.hpp,
    independent of Git's Windows newline conversion. A cache of compiled
    drivers keys on this, so that a change to the shared header rebuilds."""
    h = hashlib.sha256()
    for path in (pathlib.Path(driver), PROTOCOL):
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


@dataclasses.dataclass(frozen=True)
class ReferenceBuildIdentity:
    """Content-addressed identity for cached reference driver/model artifacts."""
    compiler: str
    arch: str
    compile_flags: tuple[str, ...]
    driver_sha256: str
    protocol_sha256: str
    link_tail: tuple[str, ...] = ()
    model_sha256: str = ""
    extra: tuple[tuple[str, str], ...] = ()

    def payload(self, stage="driver"):
        data = {
            "stage": stage,
            "compiler": self.compiler,
            "arch": self.arch,
            "compile_flags": list(self.compile_flags),
            "driver_sha256": self.driver_sha256,
            "protocol_sha256": self.protocol_sha256,
        }
        if stage in ("exe", "link"):
            data["link_tail"] = list(self.link_tail)
            data["model_sha256"] = self.model_sha256
        elif stage == "model":
            data["model_sha256"] = self.model_sha256
        if self.extra:
            data["extra"] = dict(self.extra)
        return data

    def digest(self, stage="driver"):
        blob = json.dumps(self.payload(stage), sort_keys=True,
                          separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()


def _file_digest(path):
    return hashlib.sha256(
        pathlib.Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def driver_identity(driver, compile_flags, *, link_tail=(), model_sha256="",
                    extra=()):
    """Build a ReferenceBuildIdentity from compiler flags and driver inputs."""
    compiler = str(compile_flags[0]) if compile_flags else "clang++"
    arch = f"{platform.system()}-{platform.machine()}"
    return ReferenceBuildIdentity(
        compiler=compiler,
        arch=arch,
        compile_flags=tuple(str(f) for f in compile_flags),
        driver_sha256=_file_digest(driver),
        protocol_sha256=_file_digest(PROTOCOL),
        link_tail=tuple(str(f) for f in link_tail),
        model_sha256=model_sha256,
        extra=tuple((str(k), str(v)) for k, v in extra),
    )


def compile_driver_object(driver, compile_flags, cache_dir, *, name=None,
                          run=None, extra_identity=()):
    """Compile `driver` once atomically into `cache_dir`.

    Keyed on ReferenceBuildIdentity (driver, protocol, compiler, arch, and
    compile flags) so any flag change forces a fresh object build.
    """
    cache_dir = pathlib.Path(cache_dir)
    ident = driver_identity(driver, compile_flags, extra=extra_identity)
    digest = ident.digest("driver")[:16]
    out = cache_dir / f"{name or pathlib.Path(driver).stem}-{digest}.o"
    meta = out.with_suffix(out.suffix + ".id.json")
    if out.exists():
        return out
    cache_dir.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(f".{os.getpid()}.tmp")
    cmd = [*compile_flags, "-c", str(driver), "-o", str(part)]
    if run is None:
        subprocess.run(cmd, check=True)
    else:
        run(cmd)
    os.replace(part, out)
    meta_part = meta.with_suffix(meta.suffix + f".{os.getpid()}.tmp")
    meta_part.write_text(
        json.dumps(ident.payload("driver"), sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(meta_part, meta)
    return out


def link_prebuilt_exe(model_o, driver_o, link_tail, exe, *, run=_plain):
    """Link prebuilt `model_o` and `driver_o` into `exe` atomically."""
    exe = pathlib.Path(exe)
    exe.parent.mkdir(parents=True, exist_ok=True)
    part = exe.with_suffix(exe.suffix + ".part")
    res = run(["clang++", str(model_o), str(driver_o), *link_tail,
               "-o", str(part)])
    if res is not None and res.returncode == 0:
        os.replace(part, exe)
    else:
        part.unlink(missing_ok=True)
    return res


SUNDIALS_LIBS = ("arkode", "cvodes", "idas", "kinsol", "nvecserial")


def includes(cs):
    """The -I paths a stanc-generated model header needs."""
    math = cs / "stan" / "lib" / "stan_math"
    return [cs / "stan" / "src", math,
            next((cs / "stan" / "lib").glob("rapidjson_*")),
            next((math / "lib").glob("eigen_*")),
            next((math / "lib").glob("boost_*")),
            next((math / "lib").glob("sundials_*")) / "include",
            next((math / "lib").glob("tbb_*")) / "include"]


def compile_cmd(cs, hpp, driver, exe, opt="-O1", sundials=True):
    """clang++ argv compiling `driver` against the model header `hpp`."""
    math = cs / "stan" / "lib" / "stan_math"
    tbb = math / "lib" / "tbb"
    cmd = ["clang++", "-std=c++17", opt, "-ffp-contract=off", "-D_REENTRANT",
           "-DBOOST_DISABLE_ASSERTS"]
    cmd += [f"-I{i}" for i in includes(cs)]
    cmd += ["-include", str(hpp), str(driver),
            f"-L{tbb}", "-ltbb", f"-Wl,-rpath,{tbb}"]
    if sundials:
        # rk45 is header-only Boost odeint, but bdf/adams reach CVODES:
        # without these the link fails on those models and the row reads
        # as a coverage gap rather than a missing -l.
        sun = next((math / "lib").glob("sundials_*")) / "lib"
        cmd += [str(sun / f"libsundials_{n}.a") for n in SUNDIALS_LIBS]
    cmd += ["-o", str(exe)]
    return cmd


def _run_checked(cmd):
    return check_status.run_check(cmd)


def build_reference(cs, workdir, stan, driver, stanc, name="ref", opt="-O1",
                    sundials=True, run=_plain, trim=90):
    """stanc + compile in workdir; returns (exe, None) or (None, reason)."""
    hpp = workdir / f"{name}.hpp"
    if run([str(stanc), str(stan), f"--o={hpp}"]).returncode != 0:
        return None, "stanc_fail"
    exe = workdir / "ref"
    b = run(compile_cmd(cs, hpp, driver, exe, opt, sundials))
    if b.returncode != 0:
        return None, "ref_build_fail: " + b.stderr.strip()[-trim:]
    return exe, None


def compare_points(ref_exe, check_bin, stan, data, metric, n=3,
                   run=_run_checked):
    """Compare reference and stanli at n deterministic points.

    Returns (worst, n_compared, error), where error is None or a
    (kind, detail) pair the caller formats its own way.

    Both engines rejecting a point is agreement (the point is outside the
    support); one rejecting is a real disagreement. A unit_vector at the
    origin returns a row of nan from CmdStan's log_prob without throwing,
    so an all-nan reference row counts as a rejection.
    """
    worst, n_cmp = 0, 0
    for point in range(n):
        _, ref_status = run([str(ref_exe), str(data), "--point", str(point)])
        _, got_status = run([str(check_bin), str(stan), str(data), "--point",
                             str(point)])
        ref_compile_failed = (
            ref_status.compile is not None
            and ref_status.compile.get("ok") is False
        )
        got_compile_failed = (
            got_status.compile is not None
            and got_status.compile.get("ok") is False
        )
        if ref_status.torn or (not ref_compile_failed and point not in ref_status.points):
            return worst, n_cmp, ("ref_crashed", f"point {point}")
        if got_status.torn or (not got_compile_failed and point not in got_status.points):
            return worst, n_cmp, ("stanli_crashed", f"point {point}")
        rf = ref_status.point_lp_grad(point)
        gf = got_status.point_lp_grad(point)
        ref_ok = check_status.accepted(rf)
        got_ok = check_status.accepted(gf)
        if not ref_ok or not got_ok:
            if ref_ok != got_ok:
                return worst, n_cmp, ("one_side_threw", f"point {point}")
            continue
        a = [float(x) for x in rf]
        b = [float(x) for x in gf]
        if len(a) != len(b):
            return (worst, n_cmp,
                    ("shape_mismatch", f"cmdstan {len(a)}, stanli {len(b)}"))
        n_cmp += len(a)
        for x, y in zip(a, b):
            nf = check_status.classify_nonfinite_pair(x, y)
            if nf == "mismatch":
                return worst, n_cmp, ("nonfinite_mismatch", f"point {point}: {x!r} vs {y!r}")
            if nf is not None:
                continue
            d = metric(x, y)
            if not (d == d):
                return worst, n_cmp, ("nan_metric", f"point {point}: {x!r} vs {y!r}")
            worst = max(worst, d)
    return worst, n_cmp, None
