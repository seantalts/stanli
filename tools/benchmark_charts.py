"""SVG charts of the speedup and wall-clock time saved over CmdStan, for docs/benchmarks.md.

All three charts are drawn from the validated benchmark rows that gen_docs.py
already reads, so they change only when the benchmark does. The first two show
gradient speedup and estimated total sampling speedup (with model kinds from
tools/model_categories.json); the third shows wall-clock seconds won or lost
per fit on a signed-log scale.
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
.grad{fill:#2a78d6}.total{fill:#eb6834}.loss{fill:#c93b3b}.med{fill:#0b0b0b}.medline{stroke:#0b0b0b}
.card{fill:#f4f3ef;stroke:#e1e0d9}
text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}
@media (prefers-color-scheme:dark){
.bg{fill:#1a1a19}.ink{fill:#f0efec}.ink2{fill:#c3c2b7}
.grid{stroke:#2c2c2a}.axis{stroke:#383835}.ref{stroke:#c3c2b7}
.grad{fill:#3987e5}.total{fill:#d95926}.loss{fill:#e05555}.med{fill:#f0efec}.medline{stroke:#f0efec}
.card{fill:#222220;stroke:#383835}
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
    """An SVG page with a title and one subtitle line, or a tuple of them."""
    lines = (subtitle,) if isinstance(subtitle, str) else subtitle
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{escape(title)}">',
        f"<style>{STYLE}</style>",
        f'<rect class="bg" width="{width}" height="{height}"/>',
        f'<text class="ink" x="16" y="26" font-size="15" font-weight="600">{escape(title)}</text>',
        *(f'<text class="ink2" x="16" y="{45 + 17 * i}" font-size="12">{escape(line)}</text>'
          for i, line in enumerate(lines)),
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


def _nice_ymax(peak):
    """Choose a clean upper y-axis limit and tick step with headroom above peak."""
    target = max(peak * 1.12, 1.0)
    for step in (1, 2, 5, 10, 20, 25, 50, 100):
        ymax = math.ceil(target / step) * step
        if ymax / step <= 7:
            return ymax, step
    step = 100
    return math.ceil(target / step) * step, step


def format_duration(seconds, signed=False, tick=False):
    """Human-readable wall-clock duration (ms, s, m, h)."""
    sign = ("+" if seconds > 0 else ("-" if seconds < 0 else "")) if signed else (
        "-" if seconds < 0 else "")
    a = abs(seconds)
    if a == 0:
        return "0s"
    if a < 0.1:
        return f"{sign}{a * 1000:.0f}ms"
    if a < 10:
        if tick and abs(a - round(a)) < 1e-6:
            return f"{sign}{int(round(a))}s"
        return f"{sign}{a:.2g}s"
    if a < 60:
        return f"{sign}{a:.0f}s"
    if a < 3600:
        minutes = a / 60
        if tick and abs(minutes - round(minutes)) < 1e-6:
            return f"{sign}{int(round(minutes))}m"
        return f"{sign}{minutes:.1f}m" if minutes < 10 else f"{sign}{minutes:.0f}m"
    hours = a / 3600
    if tick and abs(hours - round(hours)) < 1e-6:
        return f"{sign}{int(round(hours))}h"
    # One decimal up to 100h, so a total renders with the same precision
    # as the parts that it sums (5.5h + 19.3h = 24.8h, not 25h).
    return f"{sign}{hours:.1f}h" if hours < 100 else f"{sign}{hours:.0f}h"


def _symlog(value):
    return math.copysign(math.log1p(abs(value)), value)


def render_by_model(points):
    """Aligned log-scale histograms of gradient and total sampling speedup."""
    grads = [(p.gradient, p.model) for p in points]
    totals = [(p.total, p.model) for p in points if p.total is not None]
    all_vals = [v for v, _ in grads] + [v for v, _ in totals]
    lo_log = min(math.log10(min(all_vals) / 1.15), math.log10(0.75))
    hi_log = max(math.log10(max(all_vals) * 1.18), math.log10(2.0))
    span = hi_log - lo_log
    nbins = min(44, max(12, len(points) // 9 if len(points) >= 100 else 18))
    edges = [lo_log + i * span / nbins for i in range(nbins + 1)]

    def bin_counts(pairs):
        counts = [0] * nbins
        for value, _ in pairs:
            idx = int((math.log10(value) - lo_log) / span * nbins)
            counts[max(0, min(nbins - 1, idx))] += 1
        return counts

    width = 880
    left, right = 54, 28
    panels = [("grad", "Gradient evaluation speedup", grads)]
    if totals:
        panels.append(("total", "Total sampling speedup (setup + 1,000 warmup + 1,000 draws)", totals))
    panel_h, panel_gap, top0, bottom_pad = 152, 46, 84, 52
    height = top0 + len(panels) * panel_h + (len(panels) - 1) * panel_gap + bottom_pad

    def x_pos(value):
        return left + (math.log10(value) - lo_log) / span * (width - left - right)

    tick_candidates = (0.25, 0.5, 1, 2, 5, 10, 25, 100, 500, 1000, 5000, 10000)
    ticks = [t for t in tick_candidates if 10 ** lo_log <= t <= 10 ** hi_log]

    body = []
    last_bot = top0 + len(panels) * panel_h + (len(panels) - 1) * panel_gap
    for p_idx, (cls, label, pairs) in enumerate(panels):
        y_top = top0 + p_idx * (panel_h + panel_gap)
        y_bot = y_top + panel_h
        counts = bin_counts(pairs)
        ymax, ystep = _nice_ymax(max(counts))

        def y_pos(c, yt=y_top, yb=y_bot, ym=ymax):
            return yb - (c / ym) * (yb - yt)

        for tick in ticks:
            xx = x_pos(tick)
            body.append(f'<line class="{"ref" if tick == 1 else "grid"}" '
                        f'x1="{xx:.1f}" x2="{xx:.1f}" y1="{y_top}" y2="{y_bot}"/>')
        for tc in range(0, ymax + 1, ystep):
            ty = y_pos(tc)
            body.append(f'<line class="{"axis" if tc == 0 else "grid"}" '
                        f'x1="{left}" x2="{width - right}" y1="{ty:.1f}" y2="{ty:.1f}"/>')
            body.append(f'<text class="muted" x="{left - 8}" y="{ty + 4:.1f}" font-size="11" '
                        f'text-anchor="end">{tc}</text>')
        for i, c in enumerate(counts):
            if c == 0:
                continue
            x0 = left + (edges[i] - lo_log) / span * (width - left - right)
            x1 = left + (edges[i + 1] - lo_log) / span * (width - left - right)
            y0 = y_pos(c)
            body.append(f'<rect class="{cls}" x="{x0 + 0.8:.2f}" y="{y0:.2f}" '
                        f'width="{max(x1 - x0 - 1.6, 1.0):.2f}" '
                        f'height="{max(y_bot - y0, 0.8):.2f}" rx="1.2"/>')
        if 10 ** lo_log <= 1 <= 10 ** hi_log:
            x1ref = x_pos(1)
            body.append(f'<line class="ref" x1="{x1ref:.1f}" x2="{x1ref:.1f}" '
                        f'y1="{y_top}" y2="{y_bot}"/>')
        vals = [v for v, _ in pairs]
        med = statistics.median(vals)
        geo = statistics.geometric_mean(vals)
        xm = x_pos(med)
        body.append(f'<line class="medline" stroke-dasharray="4 3" x1="{xm:.1f}" x2="{xm:.1f}" '
                    f'y1="{y_top - 4}" y2="{y_bot}"/>')
        anchor = "end" if xm > width - right - 230 else "start"
        tx = xm - 6 if anchor == "end" else xm + 6
        body.append(f'<text class="ink" x="{tx:.1f}" y="{y_top + 11}" font-size="12" '
                    f'font-weight="600" text-anchor="{anchor}">median {times(med)}'
                    f'<tspan class="ink2" dx="5" font-size="11.5" font-weight="400">'
                    f'· geomean {times(geo)}</tspan></text>')
        faster = sum(v >= 1 for v in vals)
        best_val, best_model = max(pairs)
        body.append(f'<rect class="{cls}" x="{left}" y="{y_top - 22}" width="10" height="10" rx="2"/>')
        body.append(f'<text class="ink" x="{left + 15}" y="{y_top - 13}" font-size="12.5" '
                    f'font-weight="600">{escape(label)}</text>')
        body.append(f'<text class="ink2" x="{width - right}" y="{y_top - 13}" font-size="11.5" '
                    f'text-anchor="end">{faster}/{len(vals)} faster · max {escape(best_model)} '
                    f'{times(best_val)}</text>')

    for tick in ticks:
        xx = x_pos(tick)
        body.append(f'<text class="muted" x="{xx:.1f}" y="{last_bot + 17}" font-size="11" '
                    f'text-anchor="middle">{times(tick)}</text>')
    mid_y = (top0 + last_bot) / 2
    body.append(f'<text class="muted" x="14" y="{mid_y:.0f}" font-size="11" text-anchor="middle" '
                f'transform="rotate(-90 14 {mid_y:.0f})">Number of models</text>')
    body.append(f'<text class="muted" x="{(left + width - right) / 2:.0f}" y="{height - 12}" '
                f'font-size="11" text-anchor="middle">Times faster than CmdStan (log scale)</text>')
    return _document(
        width, height, f"Distribution of speedup over CmdStan across {len(points)} models",
        "Solid vertical line = 1x (same speed as CmdStan); dashed lines = medians, "
        "with geometric means beside them.", body)


def render_time_saved(rows):
    """Stacked histogram of wall-clock seconds won or lost per fit vs CmdStan."""
    items = []
    has_setup = False
    for r in rows:
        if not (r.get("cmdstan_estimated_s") and r.get("stanli_estimated_s")):
            continue
        cs = float(r["cmdstan_estimated_s"])
        st = float(r["stanli_estimated_s"])
        saved = cs - st
        if (r.get("cmdstan_stanc_s") and r.get("cmdstan_build_s")
                and r.get("stanli_compile_s") and r.get("stanli_prep_s")):
            has_setup = True
            cb = float(r["cmdstan_stanc_s"]) + float(r["cmdstan_build_s"])
            sb = float(r["stanli_compile_s"]) + float(r["stanli_prep_s"])
            comp_saved = cb - sb
            samp_saved = saved - comp_saved
        else:
            comp_saved = 0.0
            samp_saved = saved
        items.append((saved, comp_saved, samp_saved, cs, st, r["model"]))

    width, height = 880, 424
    left, right, top, bottom = 54, 28, 92, 52
    if not items:
        return _document(
            width, height, "Time saved per model, Stanli against CmdStan",
            "No total sampling estimates available.", [])

    s_vals = [x[0] for x in items]
    vmin = min(0.0, min(s_vals) * 1.25)
    vmax = max(10.0, max(s_vals) * 1.35)
    smin, smax = _symlog(vmin), _symlog(vmax)
    span = smax - smin
    nbins = min(36, max(12, len(items) // 11 if len(items) >= 100 else 18))
    edges = [smin + i * span / nbins for i in range(nbins + 1)]

    c_comp = [0] * nbins
    c_samp = [0] * nbins
    c_loss = [0] * nbins
    for saved, db, ds, _cs, _st, _m in items:
        b = max(0, min(nbins - 1, int((_symlog(saved) - smin) / span * nbins)))
        if saved < 0:
            c_loss[b] += 1
        elif has_setup and db >= ds:
            c_comp[b] += 1
        else:
            c_samp[b] += 1

    def x_pos(val):
        return left + (_symlog(val) - smin) / span * (width - left - right)

    totals_bin = [c_comp[i] + c_samp[i] + c_loss[i] for i in range(nbins)]
    ymax, ystep = _nice_ymax(max(totals_bin))

    def y_pos(c):
        return (height - bottom) - (c / ymax) * ((height - bottom) - top)

    wins = sum(1 for v in s_vals if v > 0)
    losses = sum(1 for v in s_vals if v < 0)
    n_comp_dom = sum(c_comp)
    n_samp_dom = sum(c_samp)

    body = []
    ly = 68
    lx = 16
    if has_setup:
        body.append(f'<rect class="grad" x="{lx}" y="{ly - 9}" width="10" height="10" rx="2"/>')
        body.append(f'<text class="ink2" x="{lx + 15}" y="{ly}" font-size="12">'
                    f'Mostly compile time saved ({n_comp_dom})</text>')
        lx += 226
        body.append(f'<rect class="total" x="{lx}" y="{ly - 9}" width="10" height="10" rx="2"/>')
        body.append(f'<text class="ink2" x="{lx + 15}" y="{ly}" font-size="12">'
                    f'Mostly sampling time saved ({n_samp_dom})</text>')
        lx += 232
    else:
        body.append(f'<rect class="total" x="{lx}" y="{ly - 9}" width="10" height="10" rx="2"/>')
        body.append(f'<text class="ink2" x="{lx + 15}" y="{ly}" font-size="12">'
                    f'Time saved ({wins})</text>')
        lx += 140
    if losses:
        body.append(f'<rect class="loss" x="{lx}" y="{ly - 9}" width="10" height="10" rx="2"/>')
        body.append(f'<text class="ink2" x="{lx + 15}" y="{ly}" font-size="12">'
                    f'Time lost ({losses})</text>')

    for tc in range(0, ymax + 1, ystep):
        yy = y_pos(tc)
        body.append(f'<line class="{"axis" if tc == 0 else "grid"}" '
                    f'x1="{left}" x2="{width - right}" y1="{yy:.1f}" y2="{yy:.1f}"/>')
        body.append(f'<text class="muted" x="{left - 8}" y="{yy + 4:.1f}" font-size="11" '
                    f'text-anchor="end">{tc}</text>')

    neg_ticks = (-18000, -3600, -600, -120, -30, -10, -3, -1)
    pos_ticks = (0, 1, 3, 10, 30, 120, 600, 3600, 18000)
    ticks = [t for t in neg_ticks if t >= vmin] + [t for t in pos_ticks if t <= vmax]
    for tick in ticks:
        xx = x_pos(tick)
        body.append(f'<line class="{"ref" if tick == 0 else "grid"}" '
                    f'x1="{xx:.1f}" x2="{xx:.1f}" y1="{top}" y2="{height - bottom}"/>')
        lbl = "0s" if tick == 0 else format_duration(tick, signed=(tick < 0), tick=True)
        body.append(f'<text class="muted" x="{xx:.1f}" y="{height - bottom + 17}" font-size="11" '
                    f'text-anchor="middle">{lbl}</text>')

    for i in range(nbins):
        x0 = left + (edges[i] - smin) / span * (width - left - right)
        x1 = left + (edges[i + 1] - smin) / span * (width - left - right)
        bw = max(x1 - x0 - 1.6, 1.0)
        base = 0
        for cnt, cls in ((c_loss[i], "loss"), (c_comp[i], "grad"), (c_samp[i], "total")):
            if cnt == 0:
                continue
            top_y = y_pos(base + cnt)
            bot_y = y_pos(base)
            body.append(f'<rect class="{cls}" x="{x0 + 0.8:.2f}" y="{top_y:.2f}" '
                        f'width="{bw:.2f}" height="{max(bot_y - top_y, 0.8):.2f}" rx="1"/>')
            base += cnt

    x0ref = x_pos(0)
    body.append(f'<line class="ref" x1="{x0ref:.1f}" x2="{x0ref:.1f}" '
                f'y1="{top}" y2="{height - bottom}"/>')

    med = statistics.median(s_vals)
    xm = x_pos(med)
    body.append(f'<line class="medline" stroke-dasharray="4 3" x1="{xm:.1f}" x2="{xm:.1f}" '
                f'y1="{top - 4}" y2="{height - bottom}"/>')
    anchor = "end" if xm > width - right - 180 else "start"
    tx = xm - 6 if anchor == "end" else xm + 6
    body.append(f'<text class="ink" x="{tx:.1f}" y="{top + 12}" font-size="12" '
                f'font-weight="600" text-anchor="{anchor}">median {format_duration(med, True)} saved</text>')

    tot_cs = sum(x[3] for x in items)
    tot_st = sum(x[4] for x in items)
    tot_saved = sum(s_vals)
    tot_comp = sum(x[1] for x in items)
    tot_samp = sum(x[2] for x in items)
    n_min = sum(1 for v in s_vals if v >= 60)
    pct = (100 * tot_saved / tot_cs) if tot_cs > 0 else 0.0
    max_item = max(items, key=lambda x: (x[0], x[5]))

    cw, ch = 398, 80
    cx = width - right - cw - 8
    cy = top + 8
    body.append(f'<rect class="card" x="{cx}" y="{cy}" width="{cw}" height="{ch}" rx="6"/>')
    body.append(f'<text class="ink" x="{cx + 12}" y="{cy + 22}" font-size="12.5" font-weight="600">'
                f'All {len(items)} models: {format_duration(tot_cs)} → {format_duration(tot_st)}'
                f' ({format_duration(tot_saved)} saved, {pct:.0f}%)</text>')
    if has_setup:
        line2 = (f'Time saved: {format_duration(tot_comp)} from skipping compile'
                 f' + {format_duration(tot_samp)} from faster sampling')
    else:
        line2 = f'CmdStan {format_duration(tot_cs)} → Stanli {format_duration(tot_st)}'
    body.append(f'<text class="ink2" x="{cx + 12}" y="{cy + 43}" font-size="11.5">'
                f'{escape(line2)}</text>')
    body.append(f'<text class="ink2" x="{cx + 12}" y="{cy + 64}" font-size="11.5">'
                f'{wins}/{len(items)} faster · {losses} slower · min {format_duration(min(s_vals), True)}'
                f' · {n_min} save ≥ 1m · max {format_duration(max_item[0], True)}</text>')

    # Label rightmost outlier above its bar if it sits cleanly below the summary card
    xm_max = x_pos(max_item[0])
    body.append(f'<text class="ink2" x="{min(xm_max, width - right):.1f}" '
                f'y="{height - bottom - 14}" font-size="10.5" text-anchor="end">'
                f'{escape(max_item[5])} {format_duration(max_item[0], True)}</text>')

    mid_y = (top + height - bottom) / 2
    body.append(f'<text class="muted" x="14" y="{mid_y:.0f}" font-size="11" text-anchor="middle" '
                f'transform="rotate(-90 14 {mid_y:.0f})">Number of models</text>')
    body.append(f'<text class="muted" x="{(left + width - right) / 2:.0f}" y="{height - 12}" '
                f'font-size="11" text-anchor="middle">'
                f'Wall-clock time saved per fit (signed log scale)</text>')
    return _document(
        width, height, "Time saved per model, Stanli against CmdStan",
        f"Wall-clock time won or lost per fit (setup + 1,000 warmup + 1,000 draws). "
        f"Faster on {wins} of {len(items)} models.", body)


def render_by_category(points):
    """A row per kind of model: both measures, a dot per model and a median."""
    groups = {}
    for point in fold_small(points):
        groups.setdefault(point.category, []).append(point)
    order = sorted(groups, key=lambda key: (
        -statistics.median(point.gradient for point in groups[key]), key))
    width, row = 880, 46
    left, right, top = 250, 150, 113
    height = top + row * len(order) + 40
    x, ticks = _log_scale(points, left, width - right)
    body = _legend(85)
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
    grads = [point.gradient for point in points]
    totals = _totals(points)
    overall = (f"All {len(points)} models: median gradient {times(statistics.median(grads))} "
               f"(geomean {times(statistics.geometric_mean(grads))})")
    if totals:
        overall += (f", median total sampling {times(statistics.median(totals))} "
                    f"(geomean {times(statistics.geometric_mean(totals))})")
    return _document(
        width, height, "Speed by kind of model, Stanli against CmdStan",
        (overall + ".",
         "Each dot is one model. The tall bars mark the medians, which are listed on the right."),
        body)


def render(rows, categories=None):
    """File name to SVG text for all three charts."""
    points = speedups(rows, load_categories() if categories is None else categories)
    return {"benchmark-by-model.svg": render_by_model(points),
            "benchmark-by-category.svg": render_by_category(points),
            "benchmark-time-saved.svg": render_time_saved(rows)}
