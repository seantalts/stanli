#!/usr/bin/env python3
"""List the models of a corpus run whose timings should be measured again.

python3 tools/loaded_models.py RUN.tsv [--max-load 6] [--max-spread 0.25]

Prints a comma-separated list for `corpus_bench.py --models`. A model is listed
for either of two reasons:

- It was loaded: the 1-minute load average, recorded at the start of each of
  its measured commands (Stanli compile, gradient pairs and preparation), went
  above --max-load. Builds are left out: they run in parallel before any timing.
  A command whose load average is null (the platform has none) gives no
  evidence of load, so only the spread rule can list its model.
- Its rounds disagree: for Stanli or for CmdStan, the slowest paired round took
  more than 1 + --max-spread times as long as the fastest. A round's time is
  the mean over the kept points, as in the summary. Both engines are checked so
  that the choice of what to rerun does not favor either one. Any model whose
  paired rounds all passed and were summarized is checked, even if a later step
  such as the CmdStan build failed.
"""
import argparse
import copy
import json
import math
from pathlib import Path
import re
import statistics
import sys

DEFAULT_MAX_LOAD = 6.0
DEFAULT_MAX_SPREAD = 0.25
ENGINES = ("stanli", "cmdstan")
MEASURED = re.compile(r"(?P<model>.+)/(stanli-mir|gradient/\d+/(stanli|cmdstan)|prepare/\d+)")


def measurement_loads(events, models):
    """The highest 1-minute load average over each model's measured commands."""
    loads = {}
    for line in events.splitlines():
        event = json.loads(line)
        match = MEASURED.fullmatch(event.get("phase", ""))
        if not match or match["model"] not in models:
            continue
        load = event.get("load_average")
        if load is None:  # the platform records no load average
            continue
        if (not isinstance(load, list) or not load or type(load[0]) not in (int, float)
                or not math.isfinite(load[0]) or load[0] < 0):
            raise ValueError(f"Invalid load average recorded for event {event.get('id')}: {load!r}")
        model = match["model"]
        loads[model] = max(loads.get(model, load[0]), load[0])
    return loads


def above(loads, max_load):
    return {model for model, load in loads.items() if load > max_load}


def _round_ns(result, kept):
    entries = {entry["point"]: entry for entry in result["points"]}
    times = []
    for k in kept:
        elapsed, iterations = entries[k].get("elapsed_ns"), entries[k].get("iterations")
        if any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
               for value in (elapsed, iterations)):
            raise ValueError(f"Invalid gradient timing at point {k}: {elapsed} ns, {iterations} iterations")
        times.append(elapsed / iterations)
    return statistics.fmean(times)


def round_ratios(pairs):
    """For each engine, the slowest round's time over the fastest round's."""
    if len(pairs) < 2 or not pairs[0]["kept_points"]:
        return None
    ratios = {}
    for engine in ENGINES:
        times = [_round_ns(pair[engine], pair["kept_points"]) for pair in pairs]
        ratios[engine] = max(times) / min(times)
    return ratios


def record_ratio(record):
    """The larger of the two engines' round ratios, or None without two summarized rounds.

    The harness writes paired_rounds into the row only after every round passed,
    so a record whose later steps failed still has a ratio.
    """
    pairs = record.get("gradients") or []
    rounds = (record.get("row") or {}).get("paired_rounds")
    if rounds is None:
        return None
    if type(rounds) is not int:
        raise ValueError(f"Invalid paired_rounds for {record.get('model')}: {rounds!r}")
    if rounds != len(pairs):
        return None
    ratios = round_ratios(pairs)
    return None if ratios is None else max(ratios.values())


def disagree(ratio, max_spread):
    """Whether the slowest round took more than 1 + max_spread times as long as the fastest.

    The ratio is compared directly: subtracting one from it would turn 110 / 100
    into slightly more than 0.1 and flag a spread that equals the threshold.
    """
    return ratio > 1 + max_spread


def measurement_ratios(records, models):
    """The round ratio of each listed model that has one."""
    ratios = {}
    for record in records:
        ratio = record_ratio(record) if record["model"] in models else None
        if ratio is not None:
            ratios[record["model"]] = ratio
    return ratios


def flagged(loads, max_load, ratios=None, max_spread=None):
    """Models above the load threshold, and above the spread threshold if one is given."""
    models = above(loads, max_load)
    if max_spread is not None:
        models |= {model for model, ratio in ratios.items() if disagree(ratio, max_spread)}
    return models


def describe(max_load, max_spread=None):
    text = f"above the load threshold {max_load:g}"
    if max_spread is not None:
        text += f" or the round spread threshold {max_spread:g}"
    return text


def check_rerun_identity(primary, rerun):
    """A rerun differs from its primary run only in which models it selected."""
    first, second = copy.deepcopy(primary["identity"]), copy.deepcopy(rerun["identity"])
    inputs, rerun_inputs = first.pop("inputs"), second.pop("inputs")
    for identity in (first, second):
        identity["config"].pop("models", None)
    if first != second or any(inputs.get(model) != wanted for model, wanted in rerun_inputs.items()):
        raise ValueError(f"Rerun {rerun['run_id']} identity differs from primary run {primary['run_id']}")


def plan_substitutions(primary, primary_events, reruns, max_load, max_spread=None,
                       primary_records=()):
    """Which run supplies each model, decided by recorded load and round spread.

    reruns holds (manifest, events, records) for each rerun, in order. Without
    max_spread only the load counts, as in runs published before the spread
    rule existed. The first rerun must contain exactly the flagged models, and
    its results are used whatever they are, so the choice of what to rerun does
    not depend on which engine was faster. A later rerun may contain only models
    that are still flagged in the run that currently supplies them.
    """
    inputs = primary["identity"]["inputs"]
    loads = measurement_loads(primary_events, inputs)
    ratios = measurement_ratios(primary_records, inputs) if max_spread is not None else {}
    suppliers = {model: primary["run_id"] for model in inputs}
    for index, (manifest, events, records) in enumerate(reruns):
        check_rerun_identity(primary, manifest)
        wanted, current = set(manifest["identity"]["inputs"]), flagged(loads, max_load, ratios, max_spread)
        if (index == 0 and wanted != current) or not wanted <= current:
            raise ValueError(
                f"Rerun {manifest['run_id']} must contain exactly the models "
                f"{describe(max_load, max_spread)}"
                + (" in the primary run" if index == 0 else " in the run that supplies them"))
        rerun_loads = measurement_loads(events, wanted)
        rerun_ratios = measurement_ratios(records, wanted) if max_spread is not None else {}
        for model in wanted:
            suppliers[model] = manifest["run_id"]
            loads[model] = rerun_loads.get(model, 0.0)
            ratios.pop(model, None)
            if model in rerun_ratios:
                ratios[model] = rerun_ratios[model]
    return suppliers, sorted(model for model in flagged(loads, max_load, ratios, max_spread)
                             if suppliers[model] != primary["run_id"])


def threshold(text):
    """An argparse type for --max-load and --max-spread: a finite number above zero."""
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(f"must be a finite number above zero: {text!r}")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--max-load", type=threshold, default=DEFAULT_MAX_LOAD)
    parser.add_argument("--max-spread", type=threshold, default=DEFAULT_MAX_SPREAD)
    args = parser.parse_args(argv)
    run = Path(str(args.summary) + ".run")
    inputs = json.loads((run / "manifest.json").read_text())["identity"]["inputs"]
    loads = measurement_loads((run / "events.jsonl").read_text(), inputs)
    records = [json.loads(path.read_text()) for path in sorted(run.glob("*.result.json"))]
    ratios = measurement_ratios(records, inputs)
    loaded = above(loads, args.max_load)
    spread = {model for model, ratio in ratios.items() if disagree(ratio, args.max_spread)}
    print(",".join(sorted(loaded | spread)))
    report = (f"{len(loaded)} of {len(inputs)} models measured above load {args.max_load:g}; " if loads
              else "No load average was recorded, so only the round spread counts; ")
    print(report + f"{len(spread)} with a round spread above {args.max_spread:.0%}"
          + "".join(f"\n  {model}: rounds differ by {ratios[model] - 1:.0%}" for model in sorted(spread)),
          file=sys.stderr)


if __name__ == "__main__":
    main()
