#!/usr/bin/env python3
"""Stamp the measured numbers into the docs, so they cannot go stale.

Every headline number in README.md, python/README.md and the demo page
(counts, bitwise counts, worst deviation, and current benchmark summaries)
is derived from recorded artifacts:

  docs/internal/artifacts/verification.json   written by tools/verify_sample.py
  output/corpus-performance/  one current full-corpus benchmark

The per-model tables in TESTING.md come from tools/testing_table.py, which
reads the CmdStan references, tests/ulp_ledger.json and the limits in
tools/verify_refs.py.

The docs carry <!--gen:key-->...<!--/gen--> markers; this script replaces
the marked spans with values computed from the artifacts.

  tools/gen_docs.py           rewrite the docs in place
  tools/gen_docs.py --check   exit 1 if any doc disagrees with the
                              artifacts (CI runs this)

The prose around the markers is hand-written; only the numbers move.
"""
import csv
import gzip
import json
import math
import pathlib
import re
import statistics
import sys
import textwrap
import warnings

import benchmark_charts
import testing_table
import toolchain
from corpus_inventory import local_cases
from corpus_table import (FIXED_GRADIENT_COUNT, render_catalog_sections, render_gates,
                          render_vectorized_sections)

REPO = pathlib.Path(__file__).resolve().parent.parent
# The demo page carries headline numbers too, and its markers are HTML
# comments, so the same substitution works there.
TARGETS = [REPO / "README.md", REPO / "r" / "README.md",
           REPO / "python" / "README.md", REPO / "web" / "index.html",
           REPO / "tests" / "rethinking" / "README.md",
           REPO / "docs" / "benchmarks.md", REPO / "docs" / "coverage.md",
           REPO / "docs" / "how-it-works.md", REPO / "docs" / "install-size.md",
           REPO / "runtime" / "stdlib" / "README.md", REPO / "TESTING.md"]
MARK = re.compile(r"(<!--gen:([a-z_]+)-->)(.*?)(<!--/gen-->)", re.S)


def current_benchmark():
    """Validated current table, rows, and manifest shared by public summaries.

    Validate the complete inventory, provenance, and measurement evidence
    before deriving any headline or browser-card value. Never fall back to
    historical measurements when a current artifact is missing or invalid.
    """
    directory = REPO / "output" / "corpus-performance"
    summary = directory / "benchmark-summary.tsv"
    records = directory / "model-results.json.gz"
    manifest_path = directory / "benchmark-manifest.json"
    catalog = render_catalog_sections(summary, records, manifest_path)
    with summary.open(newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    manifest = json.loads(manifest_path.read_text())
    return catalog, rows, manifest


def host_description(machine):
    """Chip, operating system, logical CPUs and memory of the machine that ran the default benchmark."""
    chip, memory = json.loads(
        (REPO / "output" / "corpus-performance" / "build-identity.json").read_text())["host"]
    return (chip, f"{chip}, {machine['platform']}, {machine['logical_cpus']} logical CPUs, "
                  f"{round(int(memory) / 2**30)} GiB RAM")


def cmdstan_pin():
    return toolchain.pins()["CMDSTAN_SHA"], toolchain.cmdstan_version()


def cmdstan_label(head, pin):
    sha, version = pin
    if head == sha:
        return f"{version}, `{head}`" if version else f"`{head}`"
    return f"`{head}` (not the pinned {version})" if version else f"`{head}`"


def paired_ratios(rows):
    """Per-model gradient speedups over CmdStan, for every measured model."""
    return [float(row["paired_speedup"]) for row in rows if row.get("paired_speedup")]


def geomean(values):
    """Geometric mean, or None when there are no values."""
    return statistics.geometric_mean(values) if values else None


def corpus_stats(rows):
    """Current per-model paired ratios; all source collections participate."""
    ratios = paired_ratios(rows)
    return (len(ratios), statistics.median(ratios) if ratios else None,
            sum(ratio >= 1.0 for ratio in ratios))


def total_sampling_ratios(rows):
    """CmdStan/Stanli ratio of setup plus each model's gradient count times its gradient time."""
    def total(row, fields):
        values = [row.get(field) for field in fields]
        if not all(values):
            return None
        count = int(row.get("gradient_count") or FIXED_GRADIENT_COUNT)
        return float(values[0]) + float(values[1]) + count * float(values[2]) / 1e9
    ratios = []
    for row in rows:
        stanli = total(row, ("stanli_compile_s", "stanli_prep_s", "stanli_ns_grad"))
        cmdstan = total(row, ("cmdstan_stanc_s", "cmdstan_build_s", "cmdstan_ns_grad"))
        if row.get("paired_speedup") and stanli and cmdstan:
            ratios.append(cmdstan / stanli)
    return ratios


def total_sampling_median(rows):
    """Median of total_sampling_ratios, or None when no model has both estimates."""
    ratios = total_sampling_ratios(rows)
    return statistics.median(ratios) if ratios else None


def compute():
    ver = json.loads((REPO / "docs" / "internal" / "artifacts" / "verification.json").read_text())
    # The same record holds every corpus, and the sentences about them say
    # different things: posteriordb is real posteriors, tests/regressions
    # is programs that once failed to lower, and the other local
    # collections are package output and teaching models. Split them here
    # so the posteriordb numbers stay posteriordb numbers.
    local = local_cases()
    lang = {k: v for k, v in ver.items()
            if k in local and local[k].collection == "regressions"}
    rethinking = {k for k, case in local.items() if case.collection == "rethinking"}
    rethinking_verified = sum(ver.get(k, {}).get("status") == "VERIFIED"
                             for k in rethinking)
    ver = {k: v for k, v in ver.items() if k not in local}
    references = json.loads(gzip.decompress((REPO / "docs/internal/artifacts/corpus-refs.json.gz").read_bytes()))["models"]
    verified = {k: v for k, v in ver.items() if v["status"] == "VERIFIED"}
    bitwise = sum(1 for v in verified.values() if v["max_ulp"] == 0)
    worst = max(v["max_rel"] for v in verified.values())
    n_total = len(ver)
    lang_verified = sum(1 for v in lang.values() if v["status"] == "VERIFIED")
    stdlib_dir = REPO / "runtime" / "stdlib"
    stdlib_files = sum(1 for _ in stdlib_dir.rglob("*.stanfunctions")) if stdlib_dir.is_dir() else 0

    catalog, benchmark_rows, manifest = current_benchmark()
    vectorized = render_vectorized_sections()
    hardware, host = host_description(manifest["identity"]["machine"])
    c_n, c_med, c_par = corpus_stats(benchmark_rows)
    t_med = total_sampling_median(benchmark_rows)
    c_geo = geomean(paired_ratios(benchmark_rows))
    t_geo = geomean(total_sampling_ratios(benchmark_rows))
    toolchains = manifest["identity"]["toolchains"]

    return {
        **testing_table.stats(),
        "benchmark_table": catalog["table"],
        "benchmark_table_notes": catalog["notes"],
        "benchmark_runs": catalog["runs"] + "\n\n" + vectorized["runs"],
        "benchmark_failures": catalog["failures"],
        "benchmark_gates": render_gates(),
        "benchmark_hardware": hardware,
        "benchmark_host": host,
        "benchmark_models": str(len(manifest["identity"]["inputs"])),
        "benchmark_cmdstan": cmdstan_label(toolchains["cmdstan"]["head"], cmdstan_pin()),
        "benchmark_stan_math": f"`{toolchains['math']['head']}`",
        "benchmark_source": f"`{manifest['identity']['stanli_source']['head']}`",
        "benchmark_date": manifest["started_utc"][:10],
        "benchmark_vectorized_summary": vectorized["summary"],
        "corpus_reference_models": str(len(references)),
        "corpus_reference_points": str(sum(len(row["points"]) for row in references.values())),
        "corpus_verified": f"{len(verified)}/{n_total}",
        "corpus_verified_of": f"{len(verified)} of {n_total}",
        "corpus_verified_n": str(len(verified)),
        "corpus_bitwise": str(bitwise),
        "corpus_worst": f"{worst:.1e}".replace("e-0", "e-"),
        "lang_verified": f"{lang_verified}/{len(lang)}",
        "lang_n": str(len(lang)),
        "rethinking_n": str(len(rethinking)),
        "rethinking_verified": f"{rethinking_verified}/{len(rethinking)}",
        "corpus_median": f"{c_med:.2f}x" if c_med is not None else "unavailable",
        "corpus_geomean": f"{c_geo:.2f}x" if c_geo is not None else "unavailable",
        "corpus_n_grad": str(c_n),
        "corpus_at_par": str(c_par),
        "corpus_total_median": f"{t_med:.0f}x" if t_med is not None else "unavailable",
        "corpus_total_geomean": f"{t_geo:.0f}x" if t_geo is not None else "unavailable",
        "stdlib_files": str(stdlib_files),
    }


def render_problems(path):
    """Markdown tables that PyPI would not render as tables.

    PyPI renders the long description with readme_renderer, which is
    stricter than GitHub about one thing that bit this file: a line
    starting with `<!--` opens a raw HTML block, and everything up to
    the `-->` is HTML, not markdown. A generated-value marker sitting on
    the same line as a table header therefore swallowed the header, and
    the delimiter row plus every data row rendered as literal pipes.
    twine check does not catch it: the page renders, it just renders
    wrong. Returns [] when readme_renderer[md] is not installed, so this
    is a CI check that a local run without it simply skips.
    """
    try:
        import readme_renderer.markdown
    except ImportError:
        return []
    text = path.read_text(encoding="utf-8")
    # A delimiter row, which is what makes the block above it a table:
    # every cell is dashes, optionally colon-anchored.
    delim = re.compile(r"\s*\|(\s*:?-+:?\s*\|)+\s*$")
    want = sum(1 for line in text.splitlines() if delim.match(line))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        html = readme_renderer.markdown.render(text)
    if html is None:
        # readme_renderer is present but its markdown extra is not, so
        # it renders nothing at all. Not a finding about the docs.
        return []
    got = html.count("<table")
    if got >= want:
        return []
    rel = path.relative_to(REPO)
    return [f"{rel}: {want} markdown table(s), "
            f"{got} rendered by readme_renderer (PyPI would show "
            f"literal pipes)"]


def line_start_markers(path):
    """Inline values whose marker starts a line, which GitHub renders as raw HTML."""
    if path.suffix != ".md":
        return []
    rel = path.relative_to(REPO)
    return [f"{rel}:{n}: an inline marker starts the line; put text before it"
            for n, line in enumerate(path.read_text().splitlines(), 1)
            if re.match(r"\s*<!--gen:[a-z_]+-->.+", line)]


def main():
    check = "--check" in sys.argv
    stats = compute()
    stale = []
    for path in TARGETS:
        text = path.read_text()
        rel = path.relative_to(REPO)

        def sub(m):
            key = m.group(2)
            if key not in stats:
                raise SystemExit(f"{rel}: unknown marker gen:{key}")
            value = stats[key]
            # A multi-line value is a markdown block, and a block cannot
            # begin on the marker's own line: `<!--` opens a raw HTML
            # block that runs through the `-->`, so a table header
            # sharing that line is eaten as HTML and the rows below it
            # render as literal pipes (see render_problems).
            block = "\n" in value
            had = m.group(3).strip("\n") if block else m.group(3)
            if had != value:
                short = (value[:40] + "...") if len(value) > 40 else value
                stale.append(f"{rel}: {key}: {had[:40]!r} -> {short!r}")
            body = f"\n{value}\n" if block else value
            return m.group(1) + body + m.group(4)

        new = MARK.sub(sub, text)
        if not check and new != text:
            path.write_text(new)
    for name, svg in benchmark_charts.render(current_benchmark()[1]).items():
        path = REPO / "docs" / name
        if not path.exists() or path.read_text() != svg:
            stale.append(f"docs/{name}: chart differs from the benchmark")
            if not check:
                path.write_text(svg)
    broken = [p for path in TARGETS
              for p in line_start_markers(path) + render_problems(path)]
    if broken:
        print("the rendered page would be wrong:")
        for b in broken:
            print(" ", b)
        return 1
    if check and stale:
        print("docs disagree with the measured artifacts "
              "(run tools/gen_docs.py):")
        for s in stale:
            print(" ", s)
        return 1
    for s in stale:
        print("updated", s)
    if not stale:
        print("docs already match the artifacts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
