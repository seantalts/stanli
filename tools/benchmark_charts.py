"""SVG charts of the gradient speedup over CmdStan, for docs/benchmarks.md.

Both charts are drawn from the validated benchmark rows that gen_docs.py
already reads, so they change only when the benchmark does. The kind of
each model comes from tools/model_categories.json.
"""

import json
import math
import pathlib
import statistics
import zlib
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

STYLE = """
.bg{fill:#fcfcfb}.ink{fill:#0b0b0b}.ink2{fill:#52514e}.muted{fill:#898781}
.grid{stroke:#e1e0d9}.axis{stroke:#c3c2b7}.ref{stroke:#52514e}
.fast{fill:#2a78d6}.slow{fill:#eb6834}.med{fill:#0b0b0b}.medline{stroke:#0b0b0b}
text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}
@media (prefers-color-scheme:dark){
.bg{fill:#1a1a19}.ink{fill:#f0efec}.ink2{fill:#c3c2b7}
.grid{stroke:#2c2c2a}.axis{stroke:#383835}.ref{stroke:#c3c2b7}
.fast{fill:#3987e5}.slow{fill:#d95926}.med{fill:#f0efec}.medline{stroke:#f0efec}
}
""".strip()


def load_categories(path=LABELS):
    return json.loads(pathlib.Path(path).read_text())


def speedups(rows, categories):
    """(model, speedup, category) for each measured model.

    Every model in the benchmark needs a known category, measured or not,
    so that a model added to the corpus cannot go without one.
    """
    missing = sorted(row["model"] for row in rows if row["model"] not in categories)
    if missing:
        raise ValueError("No category in tools/model_categories.json: " + ", ".join(missing))
    unknown = sorted({categories[row["model"]] for row in rows} - set(CATEGORIES))
    if unknown:
        raise ValueError("Unknown category: " + ", ".join(unknown))
    return [(row["model"], float(row["paired_speedup"]), categories[row["model"]])
            for row in rows if row.get("paired_speedup")]


def fold_small(points, minimum=MIN_CATEGORY_SIZE):
    """Move the models of a category with too few measurements to 'other'."""
    counts = {}
    for _, _, category in points:
        counts[category] = counts.get(category, 0) + 1
    return [(model, value, category if counts[category] >= minimum else "other")
            for model, value, category in points]


def times(value):
    return f"{value:.3g}x" if value < 1000 else f"{value:,.0f}x"


def _log_scale(points, start, end):
    low = min(value for _, value, _ in points) / 1.25
    high = max(value for _, value, _ in points) * 1.6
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


def _legend(x, y, faster, slower):
    return [
        f'<rect class="fast" x="{x}" y="{y - 9}" width="10" height="10" rx="2"/>',
        f'<text class="ink2" x="{x + 15}" y="{y}" font-size="12">Stanli faster ({faster})</text>',
        f'<rect class="slow" x="{x + 140}" y="{y - 9}" width="10" height="10" rx="2"/>',
        f'<text class="ink2" x="{x + 155}" y="{y}" font-size="12">CmdStan faster ({slower})</text>',
    ]


def render_by_model(points):
    """One bar per model, sorted, rising from the 1x line on a log axis."""
    points = sorted(points, key=lambda point: (point[1], point[0]))
    width, height = 880, 420
    left, right, top, bottom = 56, 24, 84, 34
    y, ticks = _log_scale(points, height - bottom, top)
    step = (width - left - right) / len(points)
    bar = max(step * 0.7, 0.8)
    faster = sum(value >= 1 for _, value, _ in points)
    median = statistics.median(value for _, value, _ in points)
    body = _legend(16, 68, faster, len(points) - faster)
    for tick in ticks:
        body.append(f'<line class="grid" x1="{left}" x2="{width - right}" '
                    f'y1="{y(tick):.1f}" y2="{y(tick):.1f}"/>')
        body.append(f'<text class="muted" x="{left - 8}" y="{y(tick) + 4:.1f}" font-size="11" '
                    f'text-anchor="end">{times(tick)}</text>')
    for index, (_, value, _) in enumerate(points):
        a, b = sorted((y(1), y(value)))
        body.append(f'<rect class="{"fast" if value >= 1 else "slow"}" '
                    f'x="{left + index * step:.2f}" y="{a:.2f}" '
                    f'width="{bar:.2f}" height="{max(b - a, 0.8):.2f}"/>')
    body.append(f'<line class="ref" x1="{left}" x2="{width - right}" '
                f'y1="{y(1):.1f}" y2="{y(1):.1f}"/>')
    body.append(f'<line class="medline" stroke-dasharray="4 3" x1="{left}" x2="{width - right}" '
                f'y1="{y(median):.1f}" y2="{y(median):.1f}"/>')
    body.append(f'<text class="ink" x="{left + 6}" y="{y(median) - 6:.1f}" font-size="12" '
                f'font-weight="600">median {times(median)}</text>')
    slowest, fastest = points[0], points[-1]
    body.append(f'<text class="ink2" x="{width - right}" y="{y(fastest[1]) - 6:.1f}" font-size="11" '
                f'text-anchor="end">{escape(fastest[0])} {times(fastest[1])}</text>')
    body.append(f'<text class="ink2" x="{left + 6}" y="{y(slowest[1]) + 14:.1f}" font-size="11">'
                f'{escape(slowest[0])} {times(slowest[1])}</text>')
    body.append(f'<text class="muted" x="{(left + width - right) / 2:.0f}" y="{height - 10}" '
                f'font-size="11" text-anchor="middle">{len(points)} models, slowest to fastest</text>')
    return _document(
        width, height, "Gradient speed of every model, Stanli against CmdStan",
        "Times faster than CmdStan, log scale. Bars above the 1x line are faster in Stanli.", body)


def render_by_category(points):
    """One row per kind of model: a dot per model and the median."""
    groups = {}
    for model, value, category in fold_small(points):
        groups.setdefault(category, []).append((model, value))
    order = sorted(groups, key=lambda key: (-statistics.median(v for _, v in groups[key]), key))
    width, row = 880, 36
    left, right, top = 250, 76, 92
    height = top + row * len(order) + 40
    x, ticks = _log_scale(points, left, width - right)
    faster = sum(value >= 1 for _, value, _ in points)
    body = _legend(16, 68, faster, len(points) - faster)
    floor = top + row * len(order)
    for tick in ticks:
        body.append(f'<line class="grid" x1="{x(tick):.1f}" x2="{x(tick):.1f}" y1="{top - 6}" y2="{floor}"/>')
        body.append(f'<text class="muted" x="{x(tick):.1f}" y="{floor + 16}" font-size="11" '
                    f'text-anchor="middle">{times(tick)}</text>')
    body.append(f'<line class="ref" x1="{x(1):.1f}" x2="{x(1):.1f}" y1="{top - 6}" y2="{floor}"/>')
    body.append(f'<text class="muted" x="{width - right + 10}" y="{top - 12}" font-size="11">median</text>')
    for index, key in enumerate(order):
        members = sorted(groups[key])
        middle = top + row * index + row / 2
        median = statistics.median(value for _, value in members)
        body.append(f'<text class="ink" x="{left - 14}" y="{middle + 1:.1f}" font-size="13" '
                    f'text-anchor="end">{escape(CATEGORIES[key])}</text>')
        body.append(f'<text class="muted" x="{left - 14}" y="{middle + 14:.1f}" font-size="10" '
                    f'text-anchor="end">{len(members)} models</text>')
        for model, value in members:
            jitter = (zlib.crc32(model.encode()) % 1000 / 999 - 0.5) * (row - 16)
            body.append(f'<circle class="{"fast" if value >= 1 else "slow"}" fill-opacity="0.55" '
                        f'cx="{x(value):.1f}" cy="{middle + jitter:.1f}" r="3"/>')
        body.append(f'<rect class="med" x="{x(median) - 1.5:.1f}" y="{middle - 13:.1f}" '
                    f'width="3" height="26" rx="1.5"/>')
        body.append(f'<text class="ink" x="{width - right + 10}" y="{middle + 4:.1f}" font-size="13" '
                    f'font-weight="600">{times(median)}</text>')
    body.append(f'<text class="muted" x="{(left + width - right) / 2:.0f}" y="{height - 6}" '
                f'font-size="11" text-anchor="middle">times faster than CmdStan (log scale)</text>')
    return _document(
        width, height, "Gradient speed by kind of model, Stanli against CmdStan",
        "Each dot is one model. The tall bar marks the median of the row.", body)


def render(rows, categories=None):
    """File name to SVG text for both charts."""
    points = speedups(rows, load_categories() if categories is None else categories)
    return {"benchmark-by-model.svg": render_by_model(points),
            "benchmark-by-category.svg": render_by_category(points)}
