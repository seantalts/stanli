#!/usr/bin/env python3
"""The stanli command line: CmdStan's arguments, every method, CmdStan CSV
files, the summary and diagnose tools, and stanli_run's stdout unchanged.

usage: test_stanli_cli.py STANLI STANLI_RUN

When Rscript with cmdstanr is installed, cmdstanr::read_cmdstan_csv must
also read every file the methods write. When this interpreter has
CmdStanPy 2.0 or later, its from_csv() must load every method's files through
the _config.json files beside them.

tests/cmdstan_config/METHOD.json are the _config.json files that CmdStan
2.40's bernoulli example wrote with save_cmdstan_config=1; stanli's files
must have the same keys, nested the same way, with the same JSON types.
"""
import csv
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
STANLI = str(Path(sys.argv[1]).resolve())
STANLI_RUN = str(Path(sys.argv[2]).resolve())
VERSION = re.search(r'STANLI_VERSION "([^"]+)"',
                    (ROOT / "runtime/src/version.hpp").read_text()).group(1)

MODEL = """
data { int<lower=0> N; vector[N] y; }
parameters { real mu; real<lower=0> sigma; }
model { mu ~ normal(0, 5); sigma ~ lognormal(0, 1); y ~ normal(mu, sigma); }
generated quantities { real y_rep = normal_rng(mu, sigma); }
"""
DATA = {"N": 6, "y": [1.2, 0.4, -0.3, 2.1, 1.7, 0.9]}
NO_DATA_MODEL = """
parameters { real x; }
model { x ~ normal(1, 2); }
generated quantities { real z = normal_rng(x, 1); }
"""
SAMPLER = ["lp__", "accept_stat__", "stepsize__", "treedepth__",
           "n_leapfrog__", "divergent__", "energy__"]
PARAMS = ["mu", "sigma", "y_rep"]


def run(*args, binary=STANLI, rc=0, cwd=None):
    result = subprocess.run([binary, *map(str, args)], capture_output=True,
                            text=True, timeout=300, cwd=cwd)
    assert result.returncode == rc, (
        f"{args}: exit {result.returncode}, wanted {rc}\n{result.stderr}")
    return result


def fails(*args, rc=2, says=""):
    """A clear non-zero exit whose message contains `says`."""
    result = run(*args, rc=rc)
    assert says in result.stderr, (args, result.stderr)
    assert result.stdout == "", (args, result.stdout)


class CmdStanCsv:
    """A CmdStan CSV file: its `#` configuration, the blocks of comments
    between rows, its columns and its rows."""

    def __init__(self, path):
        self.path = Path(path)
        self.config = {}
        self.comments = []  # (rows before the comment, text)
        self.names = None
        self.rows = []
        for line in self.path.read_text().splitlines():
            if line.startswith("#"):
                match = re.match(r"#\s*([A-Za-z_]\w*) = (.*?)( \(Default\))?$",
                                 line)
                if match and match.group(1) not in self.config:
                    self.config[match.group(1)] = match.group(2)
                self.comments.append((len(self.rows), line))
            elif self.names is None:
                self.names = line.split(",")
            else:
                row = [float(x) for x in line.split(",")]
                assert len(row) == len(self.names), (path, line)
                self.rows.append(row)
        assert self.names, f"{path} has no header"

    def column(self, name):
        i = self.names.index(name)
        return [row[i] for row in self.rows]

    def comment_at(self, text):
        """The number of rows before the first comment containing text."""
        for rows, line in self.comments:
            if text in line:
                return rows
        raise AssertionError(f"{self.path}: no comment {text!r}")


def stdout_rows(text):
    records = list(csv.reader(io.StringIO(text)))
    return records[0], [[float(x) for x in r] for r in records[1:]]


def check_help_and_version():
    for flag in ("--version", "-V", "version"):
        assert run(flag).stdout == f"stanli {VERSION}\n"
    for flag in ("--help", "-h", "help"):
        text = run(flag).stdout
        for word in ("sample", "optimize", "variational", "pathfinder",
                     "laplace", "generate_quantities", "summary", "diagnose",
                     "--chains", "output file="):
            assert word in text, word
    print("PASS --help and --version")


def check_legacy_stdout(work):
    """stanli and stanli_run write stanli_run's plain CSV to stdout."""
    common = [work / "m.stan", work / "d.json", "--seed", "7", "--warmup",
              "60", "--samples", "30", "--chains", "2", "--save-warmup",
              "--thin", "3", "--sampler-stats"]
    a = run(*common, binary=STANLI_RUN)
    b = run(*common)
    assert a.stdout == b.stdout
    assert "#" not in a.stdout
    names, rows = stdout_rows(a.stdout)
    assert names == SAMPLER + PARAMS
    assert len(rows) == 2 * (20 + 10)
    names, _ = stdout_rows(run(*common[:-1]).stdout)
    assert names == PARAMS
    print("PASS legacy stdout (stanli == stanli_run, no # lines)")
    return common


def check_sample(work, legacy):
    """CmdStan syntax: two chains from id 3, saved and thinned warmup."""
    out = work / "nuts" / "out.csv"
    out.parent.mkdir()
    run(work / "m.stan", "sample", "num_samples=30", "num_warmup=60",
        "save_warmup=1", "thin=3", "num_chains=2", "adapt", "delta=0.8",
        "data", f"file={work / 'd.json'}", "random", "seed=7", "id=3",
        "output", f"file={out}", "refresh=0")
    files = [out.parent / "out_3.csv", out.parent / "out_4.csv"]
    configs = [out.parent / "out_3_config.json", out.parent / "out_4_config.json"]
    # Compare entry names, not Path objects: on MSYS2 Python 3.14 under
    # MSYSTEM, ntpath.sep is '/' while os.scandir joins with '\\', and
    # Path._from_dir_entry caches the raw mixed-separator string without
    # normalizing it in _str_normcase.
    got_entries = sorted(p.name for p in out.parent.iterdir())
    want_entries = sorted(p.name for p in files + configs)
    assert got_entries == want_entries, (
        f"unexpected entries in {out.parent}: got {got_entries}, "
        f"wanted {want_entries}")
    # The same chains as the stdout run of the same settings.
    _, expected = stdout_rows(run(*legacy, "--id", "3").stdout)
    got = []
    for chain, path in enumerate(files):
        f = CmdStanCsv(path)
        assert f.names == SAMPLER + PARAMS
        assert len(f.rows) == 20 + 10
        got += f.rows
        for key, value in {"stan_version_major": "2", "model": "m_model",
                           "method": "sample", "num_samples": "30",
                           "num_warmup": "60", "save_warmup": "true",
                           "thin": "3", "delta": "0.8", "seed": "7",
                           "id": str(3 + chain), "num_chains": "2",
                           "metric": "diag_e", "algorithm": "hmc",
                           "engine": "nuts", "max_depth": "10",
                           "stanli_version": VERSION}.items():
            assert f.config.get(key) == value, (path, key, f.config.get(key))
        assert re.match(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d UTC$",
                        f.config["start_datetime"])
        # The adaptation block sits between the 20 warmup rows and the draws.
        assert f.comment_at("Adaptation terminated") == 20
        lines = [line for _, line in f.comments]
        i = lines.index("# Adaptation terminated")
        step = float(lines[i + 1].split("=")[1])
        assert step == f.column("stepsize__")[20]
        assert lines[i + 2] == "# Diagonal elements of inverse mass matrix:"
        metric = [float(x) for x in lines[i + 3][2:].split(",")]
        assert len(metric) == 2 and all(m > 0 for m in metric)
        assert f.comment_at("Elapsed Time") == 30
        assert any("(Sampling)" in line for line in lines)
        assert all(math.isfinite(x) for row in f.rows for x in row)
    assert got == expected, "file and stdout runs of one seed differ"
    print("PASS sample: CmdStan syntax, 2 chains from id 3, saved warmup, "
          "thin, adaptation and timing blocks, same draws as stdout")
    return files


def check_metrics(work):
    for metric, header in (("dense_e", "# Elements of inverse mass matrix:"),
                           ("unit_e", "# No free parameters for unit metric")):
        out = work / f"{metric}.csv"
        run(work / "m.stan", work / "d.json", "sample", f"metric={metric}",
            "num_samples=20", "num_warmup=150", "output", f"file={out}")
        f = CmdStanCsv(out)
        lines = [line for _, line in f.comments]
        assert f.config["metric"] == metric
        assert header in lines, (metric, lines)
        if metric == "dense_e":
            i = lines.index(header)
            rows = [[float(x) for x in line[2:].split(",")]
                    for line in lines[i + 1:i + 3]]
            # Stan's covariance estimate is symmetric up to rounding.
            assert math.isclose(rows[0][1], rows[1][0], rel_tol=1e-12)
        assert len(f.rows) == 20
    # A metric file starts the chain there, with adaptation off, ignoring
    # CmdStan metadata fields alongside inv_metric.
    metric_file = work / "metric.json"
    metric_file.write_text(json.dumps(
        {"stepsize": 0.3, "metric_type": "diag_e",
         "inv_metric": [0.5, 0.25]}))
    out = work / "fixed_metric.csv"
    run(work / "m.stan", work / "d.json", "sample", "num_samples=10",
        "num_warmup=0", "adapt", "engaged=0", "algorithm=hmc",
        f"metric_file={metric_file}", "stepsize=0.3", "output",
        f"file={out}")
    f = CmdStanCsv(out)
    lines = [line for _, line in f.comments]
    # CmdStan writes the line even when adaptation is off.
    assert "# Adaptation terminated" in lines
    assert "# Step size = 0.29999999999999999" in lines
    assert "# 0.5, 0.25" in lines
    assert set(f.column("stepsize__")) == {0.3}
    metric_file.write_text(json.dumps({"inv_metric": [0.5]}))
    fails(work / "m.stan", work / "d.json", "sample", "num_warmup=10",
          f"metric_file={metric_file}", rc=1,
          says="holds 1 inverse metric values; this model needs 2")
    print("PASS sample: dense_e, unit_e, metric_file with adaptation off")


def check_fixed_param(work):
    out = work / "fp.csv"
    run(work / "m.stan", work / "d.json", "sample", "algorithm=fixed_param",
        "num_samples=5", "init=0", "output", f"file={out}")
    f = CmdStanCsv(out)
    assert f.names == ["lp__", "accept_stat__"] + PARAMS
    assert len(f.rows) == 5
    assert len({(r[2], r[3]) for r in f.rows}) == 1, "parameters moved"
    assert f.column("mu") == [0.0] * 5 and f.column("sigma") == [1.0] * 5
    assert len(set(f.column("y_rep"))) == 5
    # A JSON init holds constrained values: the parameters stay exactly there.
    init = work / "init.json"
    init.write_text(json.dumps({"mu": 0.75, "sigma": 2.5}))
    out = work / "fp_init.csv"
    run(work / "m.stan", work / "d.json", "sample", "algorithm=fixed_param",
        "num_samples=3", f"init={init}", "output", f"file={out}")
    f = CmdStanCsv(out)
    assert f.config["init"] == str(init)
    assert f.column("mu") == [0.75] * 3 and f.column("sigma") == [2.5] * 3
    # NUTS starts there too.
    out = work / "nuts_init.csv"
    run(work / "m.stan", work / "d.json", f"init={init}", "num_warmup=0",
        "num_samples=1", "adapt", "engaged=0", "algorithm=hmc", "max_depth=1",
        "stepsize=1e-9", "output", f"file={out}")
    f = CmdStanCsv(out)
    assert abs(f.column("mu")[0] - 0.75) < 1e-6
    assert abs(f.column("sigma")[0] - 2.5) < 1e-6
    print("PASS sample algorithm=fixed_param, init= from JSON")


def check_optimize(work):
    plain, jac = work / "opt.csv", work / "opt_jacobian.csv"
    run(work / "m.stan", work / "d.json", "optimize", "output", f"file={plain}")
    # check_laplace's run that optimizes first must start where this one
    # did, so both name the seed.
    run(work / "m.stan", work / "d.json", "optimize", "jacobian=1", "iter=500",
        "random", "seed=1", "output", f"file={jac}")
    a, b = CmdStanCsv(plain), CmdStanCsv(jac)
    assert a.names == ["lp__"] + PARAMS and len(a.rows) == 1
    assert a.config["method"] == "optimize" and a.config["jacobian"] == "false"
    assert b.config["jacobian"] == "true" and b.config["iter"] == "500"
    # The mode of sigma moves when the Jacobian of its log transform is in.
    assert abs(a.rows[0][2] - b.rows[0][2]) > 1e-3
    assert abs(a.column("mu")[0] - sum(DATA["y"]) / 6) < 0.1
    fails(work / "m.stan", work / "d.json", "optimize", "save_iterations=1",
          says="save_iterations=1 is not supported")
    fails(work / "m.stan", work / "d.json", "optimize", "algorithm=newton",
          says="algorithm must be one of: lbfgs")
    print("PASS optimize, jacobian=0 and 1")
    return jac


def check_variational(work):
    for algorithm in ("meanfield", "fullrank"):
        out = work / f"advi_{algorithm}.csv"
        run(work / "m.stan", work / "d.json", "variational",
            f"algorithm={algorithm}", "output_samples=40", "random", "seed=1",
            "output", f"file={out}")
        f = CmdStanCsv(out)
        assert f.names == ["lp__", "log_p__", "log_g__"] + PARAMS
        assert f.config["algorithm"] == algorithm
        assert len(f.rows) == 41
        assert f.rows[0][:3] == [0, 0, 0], "first row is the mean"
        # CmdStan's adaptation lines sit between the header and the mean.
        lines = [line for _, line in f.comments]
        at = lines.index("# Stepsize adaptation complete.")
        assert f.comments[at][0] == 0, "before the mean row"
        assert re.fullmatch(r"# eta = \d+(\.\d+)?", lines[at + 1]), lines
        assert set(f.column("lp__")) == {0}
        assert all(math.isfinite(x) for x in f.column("log_p__")[1:])
    print("PASS variational meanfield and fullrank")


def check_pathfinder(work):
    out = work / "pathfinder.csv"
    run(work / "m.stan", work / "d.json", "pathfinder", "num_draws=50",
        "random", "seed=1", "output", f"file={out}")
    f = CmdStanCsv(out)
    assert f.names == ["lp_approx__", "lp__", "path__"] + PARAMS
    assert len(f.rows) == 50 and set(f.column("path__")) == {1}
    fails(work / "m.stan", work / "d.json", "pathfinder", "num_paths=4",
          says="single-path Pathfinder only")
    print("PASS pathfinder")


def check_laplace(work, mode_csv):
    by_csv, by_json, auto = (work / "laplace_csv.csv", work / "laplace_json.csv",
                             work / "laplace_auto.csv")
    # One explicit seed for all three: the default comes from the clock.
    run(work / "m.stan", work / "d.json", "laplace", f"mode={mode_csv}",
        "draws=30", "random", "seed=1", "output", f"file={by_csv}")
    mode = CmdStanCsv(mode_csv)
    mode_json = work / "mode.json"
    mode_json.write_text(json.dumps({"mu": mode.column("mu")[0],
                                     "sigma": mode.column("sigma")[0]}))
    run(work / "m.stan", work / "d.json", "laplace", f"mode={mode_json}",
        "draws=30", "random", "seed=1", "output", f"file={by_json}")
    result = run(work / "m.stan", work / "d.json", "laplace", "draws=30",
                 "random", "seed=1", "output", f"file={auto}")
    assert "optimizing first" in result.stderr
    files = [CmdStanCsv(p) for p in (by_csv, by_json, auto)]
    for f in files:
        assert f.names == ["log_p__", "log_q__"] + PARAMS
        assert len(f.rows) == 30
    # One mode, one seed: the same draws, up to the CSV round trip.
    for f in files[1:]:
        for a, b in zip(files[0].rows, f.rows):
            assert all(abs(x - y) <= 1e-8 * (1 + abs(x)) for x, y in zip(a, b))
    print("PASS laplace with mode= (CSV and JSON) and without (optimizes)")


def check_generate_quantities(work, fitted):
    out = work / "gq" / "gq.csv"
    out.parent.mkdir()
    stem = fitted[0].parent / "out.csv"
    for _ in range(2):
        run(work / "m.stan", work / "d.json", "generate_quantities",
            f"fitted_params={stem}", "num_chains=2", "id=3", "random",
            "seed=11", "output", f"file={out}")
        first = [CmdStanCsv(out.parent / f"gq_{i}.csv") for i in (3, 4)]
        assert all(f.names == ["y_rep"] and len(f.rows) == 10 for f in first)
    assert first[0].rows != first[1].rows, "chains share an RNG stream"
    one = work / "gq_one.csv"
    run(work / "m.stan", work / "d.json", "generate_quantities",
        f"fitted_params={fitted[0]}", "random", "seed=11", "id=3", "output",
        f"file={one}")
    assert CmdStanCsv(one).rows == first[0].rows
    # A model without generated quantities has nothing to generate.
    plain = work / "plain.stan"
    plain.write_text(MODEL.split("generated quantities")[0])
    fails(plain, work / "d.json", "generate_quantities",
          f"fitted_params={fitted[0]}", rc=1, says="generates no quantities")
    print("PASS generate_quantities from a 2-chain fit (warmup rows skipped)")


def check_model_inputs(work):
    """Portable MIR runs as Stan source does, and paths may contain '='."""
    odd = work / "a=b"
    odd.mkdir()
    shutil.copy(work / "m.stan", odd / "m.stan")
    shutil.copy(work / "d.json", odd / "d.json")
    common = ["--seed", "5", "--warmup", "20", "--samples", "10"]
    want = run(work / "m.stan", work / "d.json", *common).stdout
    assert run(odd / "m.stan", odd / "d.json", *common).stdout == want
    source = ROOT / "tests/fixtures/gq_rng_stream.stan"
    mir = source.with_suffix(".mir")
    if not mir.exists():
        raise AssertionError(
            f"missing portable MIR fixture {mir}; build stanli_mir_fixtures first")
    empty = work / "empty.json"
    empty.write_text("{}")
    assert (run(mir, empty, *common).stdout ==
            run(source, empty, *common).stdout)
    print("PASS portable MIR input and paths containing '='")


def check_ergonomic(work):
    model = work / "nodata.stan"
    model.write_text(NO_DATA_MODEL)
    names, rows = stdout_rows(run(model, "--samples", "40", "--warmup", "40",
                                  "--seed", "3").stdout)
    assert names == ["x", "z"] and len(rows) == 40
    out = work / "ergo.csv"
    run(model, "--chains", "2", "--samples", "25", "--warmup", "50",
        "--delta", "0.9", "--max-depth", "6", "--metric", "dense_e",
        "--init", "0.5", "--seed", "4", "--refresh", "0", "--sig-figs", "6",
        "-o", out)
    for i in (1, 2):
        f = CmdStanCsv(work / f"ergo_{i}.csv")
        assert f.config["delta"] == "0.9" and f.config["max_depth"] == "6"
        assert f.config["metric"] == "dense_e" and f.config["init"] == "0.5"
        assert f.config["sig_figs"] == "6" and len(f.rows) == 25
        # Six significant digits.
        text = f.path.read_text().splitlines()[-30]
        assert all(len(x.lstrip("-").replace(".", "").lstrip("0")) <= 6 or
                   "e" in x for x in text.split(","))
    for method, header in (("optimize", "lp__"), ("variational", "lp__"),
                           ("pathfinder", "lp_approx__"),
                           ("laplace", "log_p__")):
        extra = [] if method == "optimize" else ["--samples", "5"]
        result = run(model, "--method", method, "--seed", "1", *extra)
        names, rows = stdout_rows(result.stdout)
        assert names[0] == header and "#" not in result.stdout
    print("PASS --flag syntax, a model without data, every method on stdout")


def check_summary_and_diagnose(work, files):
    result = run("summary", *files)
    for word in ("2 chains, 10 draws each", "Mean", "MCSE", "StdDev", "5%",
                 "ESS_bulk", "R_hat", "mu", "sigma", "y_rep", "lp__"):
        assert word in result.stdout, word
    table = work / "summary.csv"
    result = run("summary", *files, "--sig-figs", "3", "--percentiles",
                 "10,90", "--csv-file", table)
    assert "10%" in result.stdout and "90%" in result.stdout
    rows = list(csv.reader(table.open()))
    assert rows[0] == ["name", "Mean", "MCSE", "StdDev", "10%", "90%",
                       "ESS_bulk", "ESS_tail", "R_hat"]
    assert [r[0] for r in rows[1:]] == SAMPLER + PARAMS
    result = run("diagnose", *files)
    assert "Processing csv files" in result.stdout
    assert "divergent" in result.stdout and "R-hat" in result.stdout
    fails("summary", work / "missing.csv", rc=1, says="cannot read")
    bad = work / "bad.csv"
    bad.write_text("a,b\n1,2\n3\n")
    fails("diagnose", bad, rc=1, says="1 values in a row of 2 columns")
    fails("summary", rc=2, says="needs at least one")
    fails("summary", files[0], "--bogus", "1", says="unknown summary option")
    print("PASS summary (--sig-figs, --percentiles, --csv-file) and diagnose")


def check_errors(work):
    m, d = work / "m.stan", work / "d.json"
    for args, says in (
            ((m, d, "--bogus"), "unknown flag --bogus"),
            ((m, d, "sample", "bogus=1"), "unknown argument 'bogus'"),
            ((m, d, "sample", "algorithm=nuts"), "must be one of: hmc"),
            ((m, d, "sample", "metric=diag"), "must be one of: unit_e"),
            ((m, d, "sample", "num_samples=ten"), "must be an integer"),
            ((m, d, "sample", "adapt", "delta=1.5"), "delta must be"),
            ((m, d, "sample", "num_chains=0"), "chains must be an integer"),
            ((m, d, "optimize", "num_samples=10"),
             "it is an argument of method/sample"),
            ((m, d, "--method", "optimize", "--warmup", "10"),
             "--warmup applies to method sample"),
            ((m, d, "sample", "optimize"), "two methods given"),
            ((m, d, "--method", "nuts"), "unknown method 'nuts'"),
            ((m, d, "sample", "file=x.csv"), "'file' is ambiguous"),
            ((m, d, "--seed"), "--seed needs a value"),
            ((m, d, "random", "seed=-4"), "seed must be"),
            ((m, d, "init=-1"), "init must be a radius"),
            ((m, d, "init=nope.json"), "neither a radius nor"),
            ((m, d, "generate_quantities"), "needs fitted_params"),
            ((m, d, "--fast-math"), "--fast-math was removed"),
            ((m, d, "optimize", "--timings"), "apply to NUTS sampling"),
            ((m, d, "optimize", "--sampler-stats"),
             "--sampler-stats applies to method sample"),
            ((m,), "missing data for N, y")):
        fails(*args, rc=1 if says.startswith("missing data") else 2,
              says=says)
    fails(work / "missing.stan", d, rc=1, says="cannot read")
    fails(m, work / "missing.json", rc=1, says="cannot read")
    fails(m, d, "output", f"file={work / 'no' / 'dir.csv'}", rc=1,
          says="cannot write")
    fails(m, d, "sample", "num_warmup=5", "num_samples=5",
          "output", f"file={work / 'clash.csv'}",
          "--timings-json", work / "clash_config.json",
          rc=2, says="collides with another output")
    fails(m, d, "sample", "num_warmup=5", "num_samples=5",
          "output", f"file={work / 'clash.csv'}",
          "--timings-json", work / "clash.csv",
          rc=2, says="collides with another output")
    fails(rc=2, says="no model given")
    print("PASS clear errors for unknown, invalid and missing arguments")


def write_csv(path, config, names, rows):
    """A hand-written CmdStan CSV file."""
    lines = [f"# {k} = {v}" for k, v in config.items()]
    lines.append(",".join(names))
    lines += [",".join(map(str, r)) for r in rows]
    path.write_text("\n".join(lines) + "\n")
    return path


def check_warmup_rows_in_range(work):
    """The count of saved warmup rows cannot overflow or leave the file."""
    rows = [[-1.0, 0.1], [-1.5, 0.2], [-2.0, 0.3]]
    config = {"method": "sample", "save_warmup": "1", "thin": "2",
              "num_warmup": str(2**63 - 1)}
    huge = write_csv(work / "huge_warmup.csv", config, ["lp__", "x"], rows)
    # ceil((2^63 - 1) / 2) rows of warmup: more than the file holds.
    fails("summary", huge, rc=1, says="has no draws")
    fails("diagnose", huge, rc=1, says="has no draws")
    config["num_warmup"] = "-4"
    negative = write_csv(work / "negative_warmup.csv", config, ["lp__", "x"],
                         rows)
    fails("summary", negative, rc=1, says="unreadable num_warmup or thin")
    config.update(num_warmup="10", thin=str(2**63 - 1))
    thin = write_csv(work / "huge_thin.csv", config, ["lp__", "x"], rows)
    assert "1 chains, 2 draws each" in run("summary", thin).stdout
    # A generate_quantities input whose warmup claim exceeds its rows.
    config.update(num_warmup=str(2**63 - 1), thin="1")
    fitted = write_csv(work / "huge_fitted.csv", config,
                       ["lp__", "mu", "sigma"], [[-1, 0.5, 1.5]])
    out = work / "huge_gq.csv"
    run(work / "m.stan", work / "d.json", "generate_quantities",
        f"fitted_params={fitted}", "output", f"file={out}")
    assert CmdStanCsv(out).rows == []
    print("PASS saved warmup rows: no overflow, never past the last row")


def check_outputs_never_destroy_inputs(work):
    """An output file that names an input is refused before it is opened,
    and a failed load leaves an existing output file alone."""
    m, d = work / "m.stan", work / "d.json"
    mode = work / "alias" / "mode.csv"
    mode.parent.mkdir()
    run(m, d, "optimize", "output", f"file={mode}")
    before = mode.read_bytes()
    respelled = mode.parent / ".." / "alias" / "mode.csv"
    link = mode.parent / "link.csv"
    link.symlink_to(mode)
    for target in (mode, respelled, link):
        fails(m, d, "laplace", f"mode={mode}", "output", f"file={target}",
              says="is also an input of this run")
    fails(m, d, "generate_quantities", f"fitted_params={mode}", "output",
          f"file={mode}", says="is also an input of this run")
    fails(m, d, "optimize", "output", f"file={d}",
          says="is also an input of this run")
    fails(m, d, "--output", m, says="is also an input of this run")
    init = work / "alias" / "init.json"
    init.write_text(json.dumps({"mu": 0.5, "sigma": 1.5}))
    fails(m, d, f"init={init}", "--timings-json", init,
          says="is also an input of this run")
    metric = work / "alias" / "metric.json"
    metric.write_text(json.dumps({"inv_metric": [1.0, 1.0]}))
    fails(m, d, f"metric_file={metric}", "output", f"file={metric}",
          says="is also an input of this run")
    # Two chains write out_1.csv and out_2.csv; out_2.csv is the input.
    chain2 = mode.parent / "out_2.csv"
    chain2.write_bytes(before)
    fails(m, d, "sample", "algorithm=fixed_param", "num_chains=2",
          f"init={chain2}", "output", f"file={mode.parent / 'out.csv'}",
          says="is also an input of this run")
    assert mode.read_bytes() == before and chain2.read_bytes() == before
    fails("summary", mode, "--csv-file", mode, says="is also one of the CSV")
    assert mode.read_bytes() == before
    # The model cannot load without data, so the old file must survive.
    keep = work / "alias" / "keep.csv"
    for method in ("sample", "optimize", "variational", "pathfinder",
                   "laplace"):
        keep.write_text("keep me\n")
        fails(m, method, "output", f"file={keep}", rc=1,
              says="missing data for N, y")
        assert keep.read_text() == "keep me\n", method
    keep.write_text("keep me\n")
    fails(m, "generate_quantities", f"fitted_params={mode}", "output",
          f"file={keep}", rc=1, says="missing data for N, y")
    assert keep.read_text() == "keep me\n"
    print("PASS outputs never alias inputs; files open after the inputs load")


def check_close_errors(work, files):
    """A failed write or close is an error, read before fclose."""
    source = (ROOT / "tools/cli/cmdstan_csv.cpp").read_text()
    assert "ferror(f) |" not in source and "ferror(f) ||" not in source
    full = Path("/dev/full")
    if not full.exists():
        print("PASS close sequencing (no /dev/full here to fill)")
        return
    # summary prints its table to stdout before it writes the CSV table.
    result = run("summary", *files, "--csv-file", full, rc=1)
    assert "write to /dev/full failed" in result.stderr, result.stderr
    fails(work / "m.stan", work / "d.json", "optimize", "output",
          f"file={full}", "save_cmdstan_config=0", rc=1,
          says="write to /dev/full failed")
    print("PASS a full disk fails the run (/dev/full)")


def check_leading_rows_by_method(work):
    """ADVI's mean row and fixed_param's missing warmup are not draws."""
    m, d = work / "m.stan", work / "d.json"
    advi = work / "advi10.csv"
    run(m, d, "variational", "output_samples=10", "random", "seed=1", "output",
        f"file={advi}")
    assert len(CmdStanCsv(advi).rows) == 11
    assert "1 chains, 10 draws each" in run("summary", advi).stdout
    gq = work / "advi10_gq.csv"
    run(m, d, "generate_quantities", f"fitted_params={advi}", "output",
        f"file={gq}")
    assert len(CmdStanCsv(gq).rows) == 10
    fixed = work / "fixed_warmup.csv"
    run(m, d, "sample", "algorithm=fixed_param", "num_samples=5",
        "num_warmup=20", "save_warmup=1", "output", f"file={fixed}")
    assert len(CmdStanCsv(fixed).rows) == 5
    assert "1 chains, 5 draws each" in run("summary", fixed).stdout
    print("PASS variational's mean row and fixed_param's rows are read right")


def check_integer_ranges(work, files):
    """Integers beyond int's range are refused, never wrapped around."""
    m, d = work / "m.stan", work / "d.json"
    big = str(2**32 + 1)  # wraps to 1 as a 32-bit int
    for args, says in (
            (("sample", f"num_samples={big}"), "num_samples must be an integer"
             " from 0 to 2147483647"),
            (("sample", f"num_warmup={big}"), "num_warmup must be"),
            (("sample", f"thin={big}"), "thin must be"),
            (("--chains", big), "num_chains must be"),
            (("sample", "adapt", f"window={big}"), "window must be"),
            (("sample", f"max_depth={big}"), "max_depth must be"),
            (("sample", "algorithm=fixed_param", f"num_samples={big}"),
             "num_samples must be"),
            (("optimize", f"iter={big}"), "iter must be"),
            (("optimize", f"history_size={big}"), "history_size must be"),
            (("variational", f"output_samples={big}"),
             "output_samples must be"),
            (("pathfinder", f"num_draws={big}"), "num_draws must be"),
            (("laplace", f"draws={big}"), "draws must be"),
            (("generate_quantities", f"fitted_params={files[0]}",
              f"num_chains={big}"), "num_chains must be"),
            ((f"num_threads={big}",), "num_threads must be"),
            (("output", f"refresh={big}"), "refresh must be"),
            (("sample", "num_chains=2", "id=2147483647"),
             "id + num_chains - 1 must not exceed"),
            (("sample", "algorithm=fixed_param", "num_chains=2",
              "id=2147483647"), "id + num_chains - 1 must not exceed"),
            (("generate_quantities", f"fitted_params={files[0]}",
              "num_chains=2", "id=2147483647"),
             "id + num_chains - 1 must not exceed")):
        fails(m, d, *args, says=says)
    print("PASS integers outside int's range are usage errors")


def check_relative_names_with_equals(work):
    """Relative model and data names may contain '='."""
    here = work / "rel"
    here.mkdir()
    shutil.copy(work / "m.stan", here / "a=b.stan")
    shutil.copy(work / "d.json", here / "a=b.json")
    common = ["--seed", "5", "--warmup", "20", "--samples", "10"]
    want = run(work / "m.stan", work / "d.json", *common).stdout
    assert run("a=b.stan", "a=b.json", *common, cwd=here).stdout == want
    # A file that exists counts too, whatever its extension.
    shutil.copy(work / "d.json", here / "x=1.data")
    assert run("a=b.stan", "x=1.data", *common, cwd=here).stdout == want
    # An argument's own name keeps its meaning: data file=a=b.json.
    assert run("a=b.stan", "data", "file=a=b.json", *common,
               cwd=here).stdout == want
    # A missing .json is still a file name, and the error says so.
    result = run("a=b.stan", "y=2.json", rc=1, cwd=here)
    assert "cannot read" in result.stderr, result.stderr
    print("PASS relative a=b.stan and a=b.json are files, not arguments")


def check_small_delta(work):
    """Any target acceptance rate between 0 and 1, as the sampler takes."""
    m, d = work / "m.stan", work / "d.json"
    common = ["--seed", "2", "--warmup", "30", "--samples", "10"]
    names, rows = stdout_rows(run(m, d, *common, "--delta", "0.05").stdout)
    assert names == PARAMS and len(rows) == 10
    out = work / "delta.csv"
    run(m, d, "sample", "num_warmup=30", "num_samples=10", "adapt",
        "delta=0.05", "output", f"file={out}")
    assert CmdStanCsv(out).config["delta"] == "0.05"
    for bad in ("0", "1", "-0.5"):
        fails(m, d, "sample", "adapt", f"delta={bad}",
              says="delta must be a number > 0 and < 1")
    print("PASS adapt delta takes any value between 0 and 1")


def json_shape(value, path=""):
    """{key path: JSON type} for every leaf of a config JSON."""
    if isinstance(value, dict):
        out = {}
        for key, child in value.items():
            out.update(json_shape(child, f"{path}/{key}"))
        return out
    kind = type(value).__name__
    return {path: "number" if kind in ("int", "float") else kind}


# Keys that only one side writes. CmdStan's come from the C++ model it
# compiled (stanc_version, stancflags); stanli's from its own arguments.
CMDSTAN_ONLY = {"/stanc_version", "/stancflags"}
STANLI_ONLY = {"/stanli_version", "/threads_per_chain"}


def check_run_summary(work):
    """--summary and --diagnose read the sampling draws only, and the
    gradient count covers every chain."""
    # Generated quantities that draw no random numbers: those that do share
    # the sampler's RNG, as in CmdStan, so saving warmup rows (which runs
    # them) would change the later draws.
    m, d = work / "no_rng.stan", work / "d.json"
    m.write_text(MODEL.replace("normal_rng(mu, sigma)", "mu + 2 * sigma"))
    common = [m, d, "--seed", "13", "--chains", "2", "--warmup", "40",
              "--samples", "30", "--thin", "2", "--summary"]
    plain = run(*common, binary=STANLI_RUN)
    warm = run(*common, "--save-warmup", binary=STANLI_RUN)
    # Saved warmup rows go to the CSV: 20 more rows in each chain.
    _, rows = stdout_rows(plain.stdout)
    _, warm_rows = stdout_rows(warm.stdout)
    assert len(rows) == 2 * 15 and len(warm_rows) == 2 * (20 + 15)
    assert warm_rows[20:35] + warm_rows[55:] == rows
    # ... but not to the summary or the diagnostics.
    assert "Mean" in plain.stderr and "R-hat" in plain.stderr
    assert warm.stderr == plain.stderr, (plain.stderr, warm.stderr)
    # The summary's means are those of the sampling rows.
    names = stdout_rows(plain.stdout)[0]
    for name in ("mu", "sigma"):
        line = next(l for l in plain.stderr.splitlines()
                    if l.split() and l.split()[0] == name)
        mean = float(line.split()[1])
        values = [r[names.index(name)] for r in rows]
        # The table rounds to four decimals here.
        want = sum(values) / len(values)
        assert abs(mean - want) <= 5e-5 * max(1, abs(want)), (name, mean,
                                                              want)
    # Only warmup rows: the CSV has them, and there is nothing to summarize.
    only = run(m, d, "--seed", "13", "--warmup", "10", "--samples", "0",
               "--save-warmup", "--summary", binary=STANLI_RUN)
    assert len(stdout_rows(only.stdout)[1]) == 10
    assert "Mean" not in only.stderr and "R-hat" not in only.stderr
    # Negative counts are usage errors, before anything is allocated.
    for args, says in ((("--samples", "-1"), "num_samples must be"),
                       (("--warmup", "-1", "--save-warmup"),
                        "num_warmup must be"),
                       (("--thin", "0"), "thin must be"),
                       (("--max-depth", "0"), "max_depth must be")):
        result = run(m, d, *args, "--summary", binary=STANLI_RUN, rc=2)
        assert says in result.stderr, (args, result.stderr)
        assert result.stdout == ""
    # Two chains count the gradients of both: the sum of the same two
    # chains run one at a time.
    def gradients(*args):
        stderr = run(m, d, "--seed", "13", "--warmup", "40", "--samples",
                     "30", *args, binary=STANLI_RUN).stderr
        return int(re.search(r"(\d+) gradient evaluations", stderr).group(1))
    both = gradients("--chains", "2")
    first, second = gradients("--id", "1"), gradients("--id", "2")
    assert both == first + second, (both, first, second)
    print("PASS --summary skips saved warmup rows, negative counts are "
          "usage errors, gradient evaluations sum over chains")


def check_config_json(work, files):
    """CmdStan's _config.json beside every CSV file, in CmdStan's schema."""
    ref = ROOT / "tests" / "cmdstan_config"
    by_method = {
        "sample": files[0],
        "optimize": work / "opt.csv",
        "variational": work / "advi_meanfield.csv",
        "pathfinder": work / "pathfinder.csv",
        "laplace": work / "laplace_csv.csv",
        "generate_quantities": work / "gq" / "gq_3.csv",
        "fixed_param": work / "fp.csv",
    }
    for method, csv_file in by_method.items():
        config = csv_file.with_name(csv_file.stem + "_config.json")
        got = json.loads(config.read_text())
        want = json.loads((ref / f"{method}.json").read_text())
        got_shape = {k: v for k, v in json_shape(got).items()
                     if k not in STANLI_ONLY}
        want_shape = {k: v for k, v in json_shape(want).items()
                      if k not in CMDSTAN_ONLY}
        assert got_shape == want_shape, (method, set(got_shape.items()) ^
                                         set(want_shape.items()))
        # The run's own values, as the CSV's `#` lines record them.
        header = CmdStanCsv(csv_file).config
        assert got["random"]["seed"] == int(header["seed"]), method
        assert got["id"] == int(header["id"]), method
        assert got["model_name"] == header["model"] == "m_model"
        assert got["stanli_version"] == VERSION
        assert Path(got["output"]["file"]).name == csv_file.name, method
    # Two chains: one config per chain file, each a one-chain run with its
    # own id and file, which is how CmdStanPy 2.0 finds the chains.
    for chain, csv_file in zip((3, 4), files):
        got = json.loads(csv_file.with_name(
            f"out_{chain}_config.json").read_text())
        assert got["id"] == chain
        assert got["method"]["sample"]["num_chains"] == 1
        assert got["output"]["file"].endswith(f"out_{chain}.csv")
        assert got["method"]["sample"]["save_warmup"] is True
        assert got["random"]["seed"] == 7
    gq = json.loads((work / "gq" / "gq_4_config.json").read_text())
    assert gq["method"]["generate_quantities"]["fitted_params"].endswith(
        "out_4.csv")
    # save_cmdstan_config=0 writes only the CSV file.
    quiet = work / "quiet"
    quiet.mkdir()
    run(work / "m.stan", work / "d.json", "optimize", "output",
        f"file={quiet / 'o.csv'}", "save_cmdstan_config=0")
    assert sorted(p.name for p in quiet.iterdir()) == ["o.csv"]
    assert CmdStanCsv(quiet / "o.csv").config["save_cmdstan_config"] == "false"
    # The config file is an output: it must not overwrite an input.
    clash = work / "clash"
    clash.mkdir()
    data = clash / "o_config.json"
    data.write_text(json.dumps(DATA))
    fails(work / "m.stan", data, "optimize", "output",
          f"file={clash / 'o.csv'}", says="is also an input")
    assert json.loads(data.read_text()) == DATA
    print("PASS _config.json beside every CSV file, in CmdStan 2.40's schema")


def check_clock_seed(work):
    """Without a seed, the seed comes from the clock, as in CmdStan, and the
    run records it so that it can be repeated."""
    m, d = work / "m.stan", work / "d.json"
    short = ["--warmup", "20", "--samples", "5"]
    first = run(m, d, *short)
    found = re.search(r"seed=(\d+), from the clock", first.stderr)
    assert found, first.stderr
    seed = int(found.group(1))
    assert 0 <= seed < 2**32
    # The printed seed repeats the run.
    assert run(m, d, *short, "--seed", seed).stdout == first.stdout
    assert "from the clock" not in run(m, d, *short, "--seed", seed).stderr
    # Two runs at different times use different seeds.
    import time
    time.sleep(0.05)
    again = re.search(r"seed=(\d+)", run(m, d, *short).stderr)
    assert int(again.group(1)) != seed
    # A file records the chosen seed in its `#` lines and its config JSON,
    # marked (Default) as CmdStan marks it.
    out = work / "clock.csv"
    result = run(m, d, "sample", "num_warmup=20", "num_samples=5", "output",
                 f"file={out}", "refresh=0")
    assert "from the clock" not in result.stderr
    f = CmdStanCsv(out)
    assert "#   seed = " + f.config["seed"] + " (Default)" in [
        line for _, line in f.comments]
    seed = int(f.config["seed"])
    config = json.loads((work / "clock_config.json").read_text())
    assert config["random"]["seed"] == seed
    repeat = work / "repeat.csv"
    run(m, d, "sample", "num_warmup=20", "num_samples=5", "random",
        f"seed={seed}", "output", f"file={repeat}", "refresh=0")
    assert CmdStanCsv(repeat).rows == f.rows
    # seed=-1, CmdStan's spelling of the default, also reads the clock.
    explicit = work / "explicit.csv"
    run(m, d, "optimize", "random", "seed=-1", "output", f"file={explicit}")
    value = CmdStanCsv(explicit).config["seed"]
    assert value.isdigit(), value
    assert f"#   seed = {value}" in [l for _, l in CmdStanCsv(explicit).comments]
    fails(m, d, "random", "seed=-2", says="or -1 for a seed from the clock")
    fails(m, d, "--seed", "4294967296", says="seed must be")
    print("PASS no seed: a clock seed, printed or recorded, that repeats "
          "the run")


def check_cmdstanpy(work, files):
    """CmdStanPy 2.0's from_csv() loads every method's files."""
    require = os.environ.get("STANLI_REQUIRE_CMDSTANPY") == "1"
    try:
        import cmdstanpy
    except ImportError:
        if require:
            raise AssertionError(
                "STANLI_REQUIRE_CMDSTANPY=1 but cmdstanpy is not installed")
        print("SKIP CmdStanPy 2.0 from_csv (cmdstanpy is not installed)")
        return
    if int(cmdstanpy.__version__.split(".")[0]) < 2:
        if require:
            raise AssertionError(
                f"STANLI_REQUIRE_CMDSTANPY=1 but cmdstanpy is "
                f"{cmdstanpy.__version__}")
        print(f"SKIP CmdStanPy 2.0 from_csv (cmdstanpy is "
              f"{cmdstanpy.__version__})")
        return
    import warnings
    warnings.simplefilter("ignore", DeprecationWarning)
    nuts = files[0].parent
    for path in (files[0], str(files[0]), [str(f) for f in files],
                 str(nuts / "out_*.csv"), nuts,
                 nuts / "out_3_config.json"):
        fit = cmdstanpy.from_csv(path)
        assert type(fit).__name__ == "CmdStanMCMC", path
        assert fit.chains == 2 and fit.chain_ids == [3, 4], path
        # 20 saved warmup rows, then 10 draws, as the CSV files hold them.
        assert fit.draws().shape == (10, 2, len(SAMPLER + PARAMS)), path
        assert fit.draws(inc_warmup=True).shape[0] == 30, path
        assert fit.stan_variable("mu").shape == (20,), path
    for name, kind, shape in (("fp.csv", "CmdStanMCMC", (5,)),
                              ("opt.csv", "CmdStanMLE", ()),
                              ("advi_meanfield.csv", "CmdStanVB", (40,)),
                              ("pathfinder.csv", "CmdStanPathfinder", (50,)),
                              ("laplace_csv.csv", "CmdStanLaplace", (30,))):
        fit = cmdstanpy.from_csv(work / name)
        assert type(fit).__name__ == kind, (name, type(fit))
        assert fit.stan_variable("mu").shape == shape, name
    print(f"PASS CmdStanPy {cmdstanpy.__version__} from_csv() reads sample "
          "(a file, a list, a glob, a directory), fixed_param, optimize, "
          "variational, pathfinder and laplace")


def check_cmdstanr(work, sample_files):
    require = os.environ.get("STANLI_REQUIRE_CMDSTANR") == "1"
    rscript = shutil.which("Rscript")
    if not rscript:
        if require:
            raise AssertionError("STANLI_REQUIRE_CMDSTANR=1 but Rscript is missing")
        print("SKIP cmdstanr: no Rscript")
        return
    probe = subprocess.run([rscript, "-e",
                            "cat(requireNamespace('cmdstanr', quietly=TRUE))"],
                           capture_output=True, text=True, timeout=120)
    if probe.stdout.strip() != "TRUE":
        if require:
            raise AssertionError(
                "STANLI_REQUIRE_CMDSTANR=1 but cmdstanr is not installed")
        print("SKIP cmdstanr: not installed")
        return
    model_vars = "mu sigma y_rep"
    # The variables and draw counts that cmdstanr reads back. Which
    # sampler-side columns it keeps differs between its versions, so only
    # the model's own are compared.
    checks = {
        "sample": (sample_files, "x$post_warmup_draws", 10, 2),
        "warmup": (sample_files, "x$warmup_draws", 20, 2),
        "optimize": ([work / "opt.csv"], "x$point_estimates", 1, 1),
        "variational": ([work / "advi_meanfield.csv"], "x$draws", 40, 1),
        "pathfinder": ([work / "pathfinder.csv"], "x$draws", 50, 1),
        "laplace": ([work / "laplace_csv.csv"], "x$draws", 30, 1),
        "fixed_param": ([work / "fp.csv"], "x$post_warmup_draws", 5, 1),
    }
    for label, (files, expr, draws, chains) in checks.items():
        paths = ", ".join(json.dumps(str(p)) for p in files)
        code = (f"x <- cmdstanr::read_cmdstan_csv(c({paths})); d <- {expr}; "
                "v <- posterior::variables(d); "
                "cat(posterior::niterations(d), posterior::nchains(d), "
                "v[!grepl('__$', v)], length(x$step_size))")
        result = subprocess.run([rscript, "-e", code], capture_output=True,
                                text=True, timeout=120)
        assert result.returncode == 0, (label, result.stderr)
        got = result.stdout.split()
        assert got[:2] == [str(draws), str(chains)], (label, got)
        assert " ".join(got[2:5]) == model_vars, (label, got)
        if label == "sample":
            assert got[5] == "2", "one step size per chain"
    print("PASS cmdstanr::read_cmdstan_csv reads every method's CSV")


def check_dyn_method_matrix(work):
    fixtures = ROOT / "tests" / "fixtures" / "dyn_e2e"
    for name in ("issue1010_nk3", "all_four_blocks_wa_rng"):
        stan = fixtures / f"{name}.stan"
        data = fixtures / f"{name}.json"
        dwork = work / f"dyn_{name}"
        dwork.mkdir(exist_ok=True)
        draws = dwork / "sample.csv"
        run(stan, data, "sample", "num_warmup=20", "num_samples=15",
            "random", "seed=17", "output", f"file={draws}")
        assert draws.is_file() and draws.stat().st_size > 0, f"{name}: sample"
        run(stan, data, "sample", "algorithm=fixed_param", "num_samples=5",
            "random", "seed=17", "output", f"file={dwork / 'fp.csv'}")
        # issue1010_nk3 has an unbounded sigma -> 0 ridge (y[i] == mu[i]), so
        # only run L-BFGS optimize on finite-MAP models.
        if name != "issue1010_nk3":
            mode = dwork / "opt.csv"
            run(stan, data, "optimize", "iter=200", "random", "seed=17",
                "output", f"file={mode}")
            assert mode.is_file() and mode.stat().st_size > 0, f"{name}: optimize"
        run(stan, data, "variational", "output_samples=10", "random", "seed=17",
            "output", f"file={dwork / 'vi.csv'}")
        run(stan, data, "pathfinder", "num_draws=10", "random", "seed=17",
            "output", f"file={dwork / 'pf.csv'}")
        if name == "all_four_blocks_wa_rng":
            run(stan, data, "generate_quantities", f"fitted_params={draws}",
                "random", "seed=17", "output", f"file={dwork / 'gq.csv'}")
    # Dynamic-slice model with a strictly interior log-concave MAP for laplace.
    lap_stan = work / "dyn_laplace.stan"
    lap_data = work / "dyn_laplace.json"
    lap_stan.write_text(
        "data { int N; vector[N] y; array[N] int cond; }\n"
        "parameters { real mu; real<lower=0> sigma; }\n"
        "model {\n"
        "  array[N] int keep = rep_array(0, N);\n"
        "  int nk = 0;\n"
        "  for (i in 1:N) if (cond[i] || mu > 1e9) { nk += 1; keep[nk] = i; }\n"
        "  y[keep[1:nk]] ~ normal(mu, sigma);\n"
        "  mu ~ normal(0, 5);\n"
        "  sigma ~ lognormal(0, 1);\n"
        "}\n"
    )
    lap_data.write_text(json.dumps({
        "N": 6,
        "y": [0.2, 1.1, -0.5, 2.3, 0.9, -1.2],
        "cond": [1, 0, 1, 1, 0, 1],
    }))
    lap_mode = work / "dyn_laplace_opt.csv"
    run(lap_stan, lap_data, "optimize", "jacobian=1", "iter=200",
        "random", "seed=17", "output", f"file={lap_mode}")
    run(lap_stan, lap_data, "laplace", f"mode={lap_mode}", "draws=10",
        "random", "seed=17", "output", f"file={work / 'dyn_laplace.csv'}")
    print("PASS dynamic-container CLI method matrix (sample, fixed_param, optimize, variational, pathfinder, laplace, gq)")


def main():
    with tempfile.TemporaryDirectory(prefix="stanli_cli_") as directory:
        work = Path(directory)
        (work / "m.stan").write_text(MODEL)
        (work / "d.json").write_text(json.dumps(DATA))
        check_help_and_version()
        legacy = check_legacy_stdout(work)
        files = check_sample(work, legacy)
        check_metrics(work)
        check_fixed_param(work)
        mode = check_optimize(work)
        check_variational(work)
        check_pathfinder(work)
        check_laplace(work, mode)
        check_generate_quantities(work, files)
        check_model_inputs(work)
        check_ergonomic(work)
        check_summary_and_diagnose(work, files)
        check_errors(work)
        check_warmup_rows_in_range(work)
        check_outputs_never_destroy_inputs(work)
        check_close_errors(work, files)
        check_leading_rows_by_method(work)
        check_integer_ranges(work, files)
        check_relative_names_with_equals(work)
        check_small_delta(work)
        check_run_summary(work)
        check_config_json(work, files)
        check_clock_seed(work)
        check_cmdstanpy(work, files)
        check_cmdstanr(work, files)
        check_dyn_method_matrix(work)


if __name__ == "__main__":
    main()
