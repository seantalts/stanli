"""SVG charts of the speedup over CmdStan, for docs/benchmarks.md.

Both charts are drawn from the validated benchmark rows that gen_docs.py
already reads, so they change only when the benchmark does. Each shows two
measures on one axis: the gradient speedup, and the speedup of the estimated
total sampling time. The kind of each model comes from
tools/model_categories.json.
"""

import json
import math
import pathlib
import statistics
import zlib
from collections import namedtuple
from xml.sax.saxutils import escape

REPO = pathlib.Path(__file__).resolve().parent.parent
LABELS = REPO / "tools" / "model_categories.json"

CATEGORIES = {
    "linear": "Linear regression",
    "glm": "GLMs",
    "multilevel": "Multilevel regression",
    "irt": "Item response theory",
    "mixture": "Mixtures and discrete latents",
    "sequential": "Time series and sequential",
    "dense": "Gaussian processes, dense algebra",
    "ode": "ODEs and solvers",
    "other": "Other",
}
MIN_CATEGORY_SIZE = 5

Point = namedtuple("Point", "model gradient total category")

STYLE = """
.bg{fill:#fcfcfb}.ink{fill:#0b0b0b}.ink2{fill:#52514e}.muted{fill:#898781}
.grid{stroke:#e1e0d9}.axis{stroke:#c3c2b7}.ref{stroke:#52514e}
.grad{fill:#2a78d6}.total{fill:#eb6834}.med{fill:#0b0b0b}.medline{stroke:#0b0b0b}
text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}
@media (prefers-color-scheme:dark){
.bg{fill:#1a1a19}.ink{fill:#f0efec}.ink2{fill:#c3c2b7}
.grid{stroke:#2c2c2a}.axis{stroke:#383835}.ref{stroke:#c3c2b7}
.grad{fill:#3987e5}.total{fill:#d95926}.med{fill:#f0efec}.medline{stroke:#f0efec}
}
""".strip()


def load_categories(path=LABELS):
    return json.loads(pathlib.Path(path).read_text())


def speedups(rows, categories):
    """A Point for each measured model.

    Every model in the benchmark needs a known category, measured or not,
    so that a model added to the corpus cannot go without one. `total` is
    None when either engine has no total sampling estimate.
    """
    missing = sorted(row["model"] for row in rows if row["model"] not in categories)
    if missing:
        raise ValueError("No category in tools/model_categories.json: " + ", ".join(missing))
    unknown = sorted({categories[row["model"]] for row in rows} - set(CATEGORIES))
    if unknown:
        raise ValueError("Unknown category: " + ", ".join(unknown))
    points = []
    for row in rows:
        if not row.get("paired_speedup"):
            continue
        stanli, cmdstan = row.get("stanli_estimated_s"), row.get("cmdstan_estimated_s")
        total = float(cmdstan) / float(stanli) if stanli and cmdstan else None
        points.append(Point(row["model"], float(row["paired_speedup"]), total,
                            categories[row["model"]]))
    return points


def fold_small(points, minimum=MIN_CATEGORY_SIZE):
    """Move the models of a category with too few measurements to 'other'."""
    counts = {}
    for point in points:
        counts[point.category] = counts.get(point.category, 0) + 1
    return [point if counts[point.category] >= minimum else point._replace(category="other")
            for point in points]


def times(value):
    return f"{value:.3g}x" if value < 1000 else f"{value:,.0f}x"


def _totals(points):
    return [point.total for point in points if point.total is not None]


def _log_scale(points, start, end):
    values = [point.gradient for point in points] + _totals(points)
    low, high = min(values) / 1.25, max(values) * 1.6
    span = math.log(high / low)

    def position(value):
        return start + (end - start) * math.log(value / low) / span

    ticks = [tick for tick in (0.25, 0.5, 1, 2, 5, 10, 100, 1000, 10000) if low <= tick <= high]
    return position, ticks


def _document(width, height, title, subtitle, body):
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{escape(title)}">',
        f"<style>{STYLE}</style>",
        f'<rect class="bg" width="{width}" height="{height}"/>',
        f'<text class="ink" x="16" y="26" font-size="15" font-weight="600">{escape(title)}</text>',
        f'<text class="ink2" x="16" y="45" font-size="12">{escape(subtitle)}</text>',
        *body,
        "</svg>", ""])


def _legend(y):
    return [
        f'<rect class="grad" x="16" y="{y - 9}" width="10" height="10" rx="2"/>',
        f'<text class="ink2" x="31" y="{y}" font-size="12">Gradient</text>',
        f'<circle class="total" cx="103" cy="{y - 4}" r="5"/>',
        f'<text class="ink2" x="113" y="{y}" font-size="12">Total sampling: setup, '
        f'1,000 warmup iterations and 1,000 draws</text>',
    ]


def render_by_model(points):
    """A gradient bar per model, sorted, with a dot for its total sampling."""
    points = sorted(points, key=lambda point: (point.gradient, point.model))
    width, height = 880, 440
    left, right, top, bottom = 56, 24, 84, 34
    y, ticks = _log_scale(points, height - bottom, top)
    step = (width - left - right) / len(points)
    bar = max(step * 0.7, 0.8)
    faster = sum(point.gradient >= 1 for point in points)
    median = statistics.median(point.gradient for point in points)
    body = _legend(68)
    for tick in ticks:
        body.append(f'<line class="grid" x1="{left}" x2="{width - right}" '
                    f'y1="{y(tick):.1f}" y2="{y(tick):.1f}"/>')
        body.append(f'<text class="muted" x="{left - 8}" y="{y(tick) + 4:.1f}" font-size="11" '
                    f'text-anchor="end">{times(tick)}</text>')
    for index, point in enumerate(points):
        a, b = sorted((y(1), y(point.gradient)))
        body.append(f'<rect class="grad" x="{left + index * step:.2f}" y="{a:.2f}" '
                    f'width="{bar:.2f}" height="{max(b - a, 0.8):.2f}"/>')
    for index, point in enumerate(points):
        if point.total is not None:
            body.append(f'<circle class="total" fill-opacity="0.8" r="1.7" '
                        f'cx="{left + index * step + bar / 2:.2f}" cy="{y(point.total):.2f}"/>')
    body.append(f'<line class="ref" x1="{left}" x2="{width - right}" '
                f'y1="{y(1):.1f}" y2="{y(1):.1f}"/>')
    medians = [("gradient", median)]
    if _totals(points):
        medians.append(("total sampling", statistics.median(_totals(points))))
    for name, value in medians:
        body.append(f'<line class="medline" stroke-dasharray="4 3" x1="{left}" '
                    f'x2="{width - right}" y1="{y(value):.1f}" y2="{y(value):.1f}"/>')
        body.append(f'<text class="ink" x="{left + 6}" y="{y(value) - 6:.1f}" font-size="12" '
                    f'font-weight="600">median {name} {times(value)}</text>')
    slowest, fastest = points[0], points[-1]
    body.append(f'<text class="ink2" x="{width - right}" y="{y(fastest.gradient) - 6:.1f}" '
                f'font-size="11" text-anchor="end">'
                f'{escape(fastest.model)} {times(fastest.gradient)}</text>')
    body.append(f'<text class="ink2" x="{left + 6}" y="{y(slowest.gradient) + 14:.1f}" '
                f'font-size="11">{escape(slowest.model)} {times(slowest.gradient)}</text>')
    body.append(f'<text class="muted" x="{(left + width - right) / 2:.0f}" y="{height - 10}" '
                f'font-size="11" text-anchor="middle">'
                f'{len(points)} models, ordered by gradient speedup</text>')
    return _document(
        width, height, "Speed of every model, Stanli against CmdStan",
        f"Times faster than CmdStan, log scale. The gradient is faster in {faster} "
        f"of {len(points)} models.", body)


def render_by_category(points):
    """A row per kind of model: both measures, a dot per model and a median."""
    groups = {}
    for point in fold_small(points):
        groups.setdefault(point.category, []).append(point)
    order = sorted(groups, key=lambda key: (
        -statistics.median(point.gradient for point in groups[key]), key))
    width, row = 880, 46
    left, right, top = 250, 150, 96
    height = top + row * len(order) + 40
    x, ticks = _log_scale(points, left, width - right)
    body = _legend(68)
    floor = top + row * len(order)
    for tick in ticks:
        body.append(f'<line class="grid" x1="{x(tick):.1f}" x2="{x(tick):.1f}" '
                    f'y1="{top - 6}" y2="{floor}"/>')
        body.append(f'<text class="muted" x="{x(tick):.1f}" y="{floor + 16}" font-size="11" '
                    f'text-anchor="middle">{times(tick)}</text>')
    body.append(f'<line class="ref" x1="{x(1):.1f}" x2="{x(1):.1f}" y1="{top - 6}" y2="{floor}"/>')
    columns = (width - right + 62, width - 12)
    for column, name in zip(columns, ("gradient", "total")):
        body.append(f'<text class="muted" x="{column}" y="{top - 12}" font-size="11" '
                    f'text-anchor="end">{name}</text>')
    for index, key in enumerate(order):
        members = sorted(groups[key])
        middle = top + row * index + row / 2
        body.append(f'<text class="ink" x="{left - 14}" y="{middle + 1:.1f}" font-size="13" '
                    f'text-anchor="end">{escape(CATEGORIES[key])}</text>')
        body.append(f'<text class="muted" x="{left - 14}" y="{middle + 14:.1f}" font-size="10" '
                    f'text-anchor="end">{len(members)} models</text>')
        lanes = (("grad", middle - 9, [(p.model, p.gradient) for p in members], columns[0]),
                 ("total", middle + 9,
                  [(p.model, p.total) for p in members if p.total is not None], columns[1]))
        for name, lane, values, column in lanes:
            if not values:
                continue
            for model, value in values:
                jitter = (zlib.crc32(model.encode()) % 1000 / 999 - 0.5) * 10
                body.append(f'<circle class="{name}" fill-opacity="0.5" '
                            f'cx="{x(value):.1f}" cy="{lane + jitter:.1f}" r="2.6"/>')
            median = statistics.median(value for _, value in values)
            body.append(f'<rect class="med" x="{x(median) - 1.5:.1f}" y="{lane - 8:.1f}" '
                        f'width="3" height="16" rx="1.5"/>')
            body.append(f'<text class="ink" x="{column}" y="{middle + 4:.1f}" font-size="13" '
                        f'font-weight="600" text-anchor="end">{times(median)}</text>')
    body.append(f'<text class="muted" x="{(left + width - right) / 2:.0f}" y="{height - 6}" '
                f'font-size="11" text-anchor="middle">times faster than CmdStan (log scale)</text>')
    return _document(
        width, height, "Speed by kind of model, Stanli against CmdStan",
        "Each dot is one model. The tall bars mark the medians, which are listed on the right.", body)


def render(rows, categories=None):
    """File name to SVG text for both charts."""
    points = speedups(rows, load_categories() if categories is None else categories)
    return {"benchmark-by-model.svg": render_by_model(points),
            "benchmark-by-category.svg": render_by_category(points)}
