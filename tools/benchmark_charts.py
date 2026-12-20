"""SVG charts of the speedup and wall-clock time saved over CmdStan, for docs/benchmarks.md.

All three charts are drawn from the validated benchmark rows that gen_docs.py
already reads, so they change only when the benchmark does. The first two show
gradient speedup and estimated total sampling speedup (with model kinds from
tools/model_categories.json); the third plots total sampling speedup against
CmdStan wall-clock time on a log-log scale with constant Stanli-time iso-lines.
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

TIME_SAVED_STYLE = """
.iso{stroke:#b8b6aa}.halo{stroke:#fcfcfb}.meddot{fill:#0b0b0b;stroke:#fcfcfb}
@media (prefers-color-scheme:dark){
.iso{stroke:#4e4e4a}.halo{stroke:#1a1a19}.meddot{fill:#f0efec;stroke:#1a1a19}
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


def _document(width, height, title, subtitle, body, extra_style=""):
    """An SVG page with a title and one subtitle line, or a tuple of them."""
    lines = (subtitle,) if isinstance(subtitle, str) else subtitle
    css = f"{STYLE}\n{extra_style}" if extra_style else STYLE
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{escape(title)}">',
        f"<style>{css}</style>",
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


def _binned_median_curve(items, nbins=12, min_count=5):
    """Log-spaced binned (geometric_mean_x, median_y) points across CmdStan time.

    Adjacent bins with fewer than `min_count` models are merged so sparse tails
    do not jitter wildly.
    """
    if len(items) < min_count:
        return []
    pairs = [(cs, cs / st) for _saved, _comp, _samp, cs, st, _model in items]
    lx = [math.log10(x) for x, _y in pairs]
    lo, hi = min(lx), max(lx)
    if hi <= lo:
        return [(statistics.geometric_mean(x for x, _y in pairs),
                 statistics.median(y for _x, y in pairs), len(pairs))]
    bins = [[] for _ in range(nbins)]
    for x, y in pairs:
        idx = int((math.log10(x) - lo) / (hi - lo) * nbins)
        bins[max(0, min(nbins - 1, idx))].append((x, y))
    merged = []
    acc = []
    for bucket in bins:
        acc.extend(bucket)
        if len(acc) >= min_count:
            merged.append(acc)
            acc = []
    if acc:
        if merged:
            merged[-1].extend(acc)
        else:
            merged.append(acc)
    return [(statistics.geometric_mean(x for x, _y in grp),
             statistics.median(y for _x, y in grp), len(grp))
            for grp in merged]


def _iso_segment(t_stanli, lo_x, hi_x, lo_y, hi_y):
    """Clip constant Stanli-time line y = x / t_stanli to the plot box."""
    x0 = lo_x
    y0 = x0 / t_stanli
    if y0 < lo_y:
        y0 = lo_y
        x0 = y0 * t_stanli
    elif y0 > hi_y:
        return None
    x1 = hi_x
    y1 = x1 / t_stanli
    exit_edge = "right"
    if y1 > hi_y:
        y1 = hi_y
        x1 = y1 * t_stanli
        exit_edge = "top"
    elif y1 < lo_y:
        return None
    if x1 <= x0 or not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
        return None
    return x0, y0, x1, y1, exit_edge


def _rects_overlap(a, b, pad_x=0.0, pad_y=0.0):
    return not (a[2] + pad_x <= b[0] or b[2] + pad_x <= a[0]
                or a[3] + pad_y <= b[1] or b[3] + pad_y <= a[1])


def _callout_rect(px, py, dx, dy, anchor, width, height=13.0):
    if anchor == "start":
        x0, x1 = px + dx, px + dx + width
    elif anchor == "end":
        x0, x1 = px + dx - width, px + dx
    else:
        x0, x1 = px + dx - width / 2, px + dx + width / 2
    y_base = py + dy
    return (x0, y_base - 10.0, x1, y_base + 3.0), y_base


def _segment_intersects_rect(p0, p1, rect, pad=2.0):
    x0, y0, x1, y1 = rect[0] - pad, rect[1] - pad, rect[2] + pad, rect[3] + pad
    ax, ay = p0
    bx, by = p1
    if max(ax, bx) < x0 or min(ax, bx) > x1 or max(ay, by) < y0 or min(ay, by) > y1:
        return False
    # Sample along segment for simple, robust axis-aligned box intersection.
    steps = max(4, int(math.hypot(bx - ax, by - ay) / 6.0))
    for i in range(steps + 1):
        t = i / steps
        px = ax + (bx - ax) * t
        py = ay + (by - ay) * t
        if x0 <= px <= x1 and y0 <= py <= y1:
            return True
    return False


def _place_callouts(candidates, plot_bounds, blocked_rects, dot_coords, curve_pts=()):
    """Greedy collision-free placement for scatter callout labels."""
    left, top, right, bottom = plot_bounds
    curve_segs = list(zip(curve_pts, curve_pts[1:])) if len(curve_pts) >= 2 else []
    placed = []
    placed_rects = []
    for px, py, text, prefer_left in candidates:
        tw = len(text) * 6.0 + 4.0
        if prefer_left:
            offsets = [
                (-8, 3, "end"), (-8, -7, "end"), (-8, 13, "end"),
                (-10, -18, "end"), (-10, 22, "end"), (-10, -29, "end"),
                (-10, 33, "end"), (0, -11, "end"), (0, 20, "end"),
                (8, 3, "start"), (8, -7, "start"), (8, 13, "start"),
            ]
        else:
            offsets = [
                (8, 3, "start"), (8, -7, "start"), (8, 13, "start"),
                (-8, 3, "end"), (-8, -7, "end"), (-8, 13, "end"),
                (0, -11, "middle"), (0, 21, "middle"),
                (-10, -18, "end"), (10, -18, "start"),
                (-10, 23, "end"), (10, 23, "start"),
                (-10, -30, "end"), (10, -30, "start"),
                (-10, 34, "end"), (10, 34, "start"),
                (-10, -42, "end"), (10, -42, "start"),
                (-10, 46, "end"), (10, 46, "start"),
            ]
        best = None
        for idx, (dx, dy, anchor) in enumerate(offsets):
            rect, y_base = _callout_rect(px, py, dx, dy, anchor, tw)
            if rect[0] < left + 3 or rect[2] > right - 3 or rect[1] < top + 3 or rect[3] > bottom - 3:
                continue
            if any(_rects_overlap(rect, br, 5.0, 4.0) for br in blocked_rects):
                continue
            if any(_rects_overlap(rect, pr, 4.0, 3.0) for pr in placed_rects):
                continue
            curve_hit = int(any(_segment_intersects_rect(a, b, rect, 3.5) for a, b in curve_segs)
                            or any(rect[0] - 5 <= cx <= rect[2] + 5 and rect[1] - 5 <= cy <= rect[3] + 5
                                   for cx, cy in curve_pts))
            # Avoid the binned median curve first, then minimize dot overlap and offset distance.
            hits = sum(1 for dx_pt, dy_pt in dot_coords
                       if rect[0] - 2 <= dx_pt <= rect[2] + 2 and rect[1] - 2 <= dy_pt <= rect[3] + 2)
            score = (curve_hit, hits, idx, math.hypot(dx, dy))
            if best is None or score < best[0]:
                best = (score, rect, px + dx, y_base, anchor)
        if best is None:
            continue
        _score, rect, tx, ty, anchor = best
        placed_rects.append(rect)
        placed.append((px, py, tx, ty, anchor, text, rect))
    return placed


def render_time_saved(rows):
    """Log-log scatter of total speedup vs CmdStan wall-clock time with binned median."""
    items = []
    has_setup = False
    for r in rows:
        if not (r.get("cmdstan_estimated_s") and r.get("stanli_estimated_s")):
            continue
        cs = float(r["cmdstan_estimated_s"])
        st = float(r["stanli_estimated_s"])
        if cs <= 0 or st <= 0 or not (math.isfinite(cs) and math.isfinite(st)):
            continue
        saved = cs - st
        if (r.get("cmdstan_stanc_s") and r.get("cmdstan_build_s")
                and r.get("stanli_compile_s") and r.get("stanli_prep_s")):
            cb = float(r["cmdstan_stanc_s"]) + float(r["cmdstan_build_s"])
            sb = float(r["stanli_compile_s"]) + float(r["stanli_prep_s"])
            if math.isfinite(cb) and math.isfinite(sb):
                has_setup = True
                comp_saved = cb - sb
                samp_saved = saved - comp_saved
            else:
                comp_saved = 0.0
                samp_saved = saved
        else:
            comp_saved = 0.0
            samp_saved = saved
        items.append((saved, comp_saved, samp_saved, cs, st, r["model"]))

    width, height = 880, 468
    left, right, top, bottom = 58, 52, 108, 52
    plot_r = width - right
    plot_b = height - bottom
    if not items:
        return _document(
            width, height, "Time saved per model, Stanli against CmdStan",
            "No total sampling estimates available.", [])

    cs_vals = [x[3] for x in items]
    sp_vals = [x[3] / x[4] for x in items]
    s_vals = [x[0] for x in items]

    lo_x = min(cs_vals) / 1.3
    hi_x = max(cs_vals) * 1.45
    if hi_x <= lo_x * 1.2:
        lo_x, hi_x = lo_x / 2.0, hi_x * 2.0
    lo_y = min(min(sp_vals) / 1.35, 0.72)
    hi_y = max(max(sp_vals) * 1.45, 2.0)

    log_lo_x, log_hi_x = math.log10(lo_x), math.log10(hi_x)
    log_lo_y, log_hi_y = math.log10(lo_y), math.log10(hi_y)
    span_x = log_hi_x - log_lo_x
    span_y = log_hi_y - log_lo_y

    def x_pos(val):
        return left + (math.log10(val) - log_lo_x) / span_x * (plot_r - left)

    def y_pos(val):
        return plot_b - (math.log10(val) - log_lo_y) / span_y * (plot_b - top)

    comp_items = []
    samp_items = []
    loss_items = []
    for item in items:
        saved, comp_saved, samp_saved = item[0], item[1], item[2]
        if saved < 0:
            loss_items.append(item)
        elif has_setup and comp_saved >= samp_saved:
            comp_items.append(item)
        else:
            samp_items.append(item)

    wins = sum(1 for v in s_vals if v > 0)
    losses = sum(1 for v in s_vals if v < 0)

    body = [
        '<defs><clipPath id="time-saved-plot">'
        f'<rect x="{left}" y="{top}" width="{plot_r - left}" height="{plot_b - top}"/>'
        '</clipPath></defs>'
    ]

    # Legend row cleanly above the plot area.
    ly = 69
    lx = 16
    if has_setup:
        body.append(f'<circle class="grad" cx="{lx + 4}" cy="{ly - 4}" r="4.2"/>')
        body.append(f'<text class="ink2" x="{lx + 13}" y="{ly}" font-size="11.5">'
                    f'Mostly compile time saved ({len(comp_items)})</text>')
        lx += 206
        body.append(f'<circle class="total" cx="{lx + 4}" cy="{ly - 4}" r="4.2"/>')
        body.append(f'<text class="ink2" x="{lx + 13}" y="{ly}" font-size="11.5">'
                    f'Mostly sampling time saved ({len(samp_items)})</text>')
        lx += 214
    else:
        body.append(f'<circle class="total" cx="{lx + 4}" cy="{ly - 4}" r="4.2"/>')
        body.append(f'<text class="ink2" x="{lx + 13}" y="{ly}" font-size="11.5">'
                    f'Faster ({wins})</text>')
        lx += 92
    if losses:
        body.append(f'<circle class="loss" cx="{lx + 4}" cy="{ly - 4}" r="4.2"/>')
        body.append(f'<text class="ink2" x="{lx + 13}" y="{ly}" font-size="11.5">'
                    f'Time lost ({losses})</text>')
        lx += 98
    body.append(f'<line class="medline" x1="{lx}" x2="{lx + 18}" y1="{ly - 4}" y2="{ly - 4}" '
                f'stroke-width="2" stroke-linecap="round"/>')
    body.append(f'<circle class="meddot" cx="{lx + 9}" cy="{ly - 4}" r="2.8" stroke-width="1.2"/>')
    body.append(f'<text class="ink2" x="{lx + 24}" y="{ly}" font-size="11.5">Binned median</text>')
    lx += 116
    body.append(f'<line class="iso" x1="{lx}" x2="{lx + 14}" y1="{ly}" y2="{ly - 8}" '
                f'stroke-width="1.1" stroke-dasharray="3 2.5"/>')
    body.append(f'<text class="ink2" x="{lx + 20}" y="{ly}" font-size="11.5">Constant Stanli time</text>')

    # Plot frame background/border and axis ticks.
    x_tick_cands = (0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1, 3, 10, 30, 120, 600, 3600, 18000, 36000, 180000, 360000)
    y_tick_cands = (0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 25, 100, 500, 1000, 5000, 10000)
    x_ticks = [t for t in x_tick_cands if lo_x <= t <= hi_x]
    if not x_ticks:
        x_ticks = [math.sqrt(lo_x * hi_x)]
    y_ticks = [t for t in y_tick_cands if lo_y <= t <= hi_y]
    if not y_ticks:
        y_ticks = [math.sqrt(lo_y * hi_y)]

    for tick in x_ticks:
        xx = x_pos(tick)
        body.append(f'<line class="grid" x1="{xx:.1f}" x2="{xx:.1f}" y1="{top}" y2="{plot_b}"/>')
        body.append(f'<text class="muted" x="{xx:.1f}" y="{plot_b + 17}" font-size="11" '
                    f'text-anchor="middle">{format_duration(tick, tick=True)}</text>')
    for tick in y_ticks:
        yy = y_pos(tick)
        cls = "ref" if tick == 1 else "grid"
        body.append(f'<line class="{cls}" x1="{left}" x2="{plot_r}" y1="{yy:.1f}" y2="{yy:.1f}"/>')
        body.append(f'<text class="muted" x="{left - 8}" y="{yy + 4:.1f}" font-size="11" '
                    f'text-anchor="end">{times(tick)}</text>')

    # Iso-Stanli-time diagonal reference lines clipped to the plot box.
    iso_cands = (0.1, 1, 10, 60, 600, 3600, 18000, 36000)
    # Prefer the clean standard ladder when data spans seconds to hours.
    if hi_x >= 300:
        iso_cands = (1, 10, 60, 600, 3600, 18000)
    iso_lines = []
    iso_top_labels = []
    iso_right_labels = []
    for t_st in iso_cands:
        seg = _iso_segment(t_st, lo_x, hi_x, lo_y, hi_y)
        if seg is None:
            continue
        x0, y0, x1, y1, exit_edge = seg
        px0, py0, px1, py1 = x_pos(x0), y_pos(y0), x_pos(x1), y_pos(y1)
        if math.hypot(px1 - px0, py1 - py0) < 28:
            continue
        iso_lines.append((px0, py0, px1, py1))
        lbl = f"Stanli {format_duration(t_st, tick=True)}"
        if exit_edge == "top":
            iso_top_labels.append((px1, lbl, t_st))
        else:
            iso_right_labels.append((py1, lbl, t_st))

    if iso_lines:
        body.append('<g clip-path="url(#time-saved-plot)">')
        for px0, py0, px1, py1 in iso_lines:
            body.append(f'<line class="iso" stroke-dasharray="3 3" stroke-opacity="0.7" '
                        f'stroke-width="1" x1="{px0:.1f}" y1="{py0:.1f}" x2="{px1:.1f}" y2="{py1:.1f}"/>')
        body.append('</g>')

    # Tidy iso-line labels along the top and right margins with collision filtering.
    last_top_r = -1e9
    for px1, lbl, t_st in sorted(iso_top_labels, key=lambda item: item[0]):
        short = format_duration(t_st, tick=True)
        text = lbl if (px1 - last_top_r > 72 and left + 30 < px1 < plot_r - 22) else short
        half = len(text) * 2.8
        cx_lbl = max(left + half, min(plot_r - half, px1))
        if cx_lbl - half < last_top_r + 8:
            continue
        body.append(f'<text class="muted" x="{cx_lbl:.1f}" y="{top - 6}" font-size="9.5" '
                    f'text-anchor="middle">{escape(text)}</text>')
        last_top_r = cx_lbl + half

    last_right_b = -1e9
    for py1, _lbl, t_st in sorted(iso_right_labels, key=lambda item: item[0]):
        short = format_duration(t_st, tick=True)
        ly_lbl = max(top + 8, min(plot_b - 2, py1 + 3))
        if ly_lbl - 9 < last_right_b + 3:
            continue
        body.append(f'<text class="muted" x="{plot_r + 6}" y="{ly_lbl:.1f}" font-size="9.5" '
                    f'text-anchor="start">{escape(short)}</text>')
        last_right_b = ly_lbl + 2

    # Crisp 1x reference line & subtle plot frame bottom/left axes.
    if lo_y <= 1 <= hi_y:
        y1ref = y_pos(1)
        body.append(f'<line class="ref" stroke-width="1.2" x1="{left}" x2="{plot_r}" '
                    f'y1="{y1ref:.1f}" y2="{y1ref:.1f}"/>')
    body.append(f'<line class="axis" x1="{left}" x2="{left}" y1="{top}" y2="{plot_b}"/>')
    body.append(f'<line class="axis" x1="{left}" x2="{plot_r}" y1="{plot_b}" y2="{plot_b}"/>')

    # Scatter dots (draw losses last so regressions remain visible).
    dot_coords = []
    for cls, group in (("grad", comp_items), ("total", samp_items), ("loss", loss_items)):
        for _saved, _comp, _samp, cs, st, _model in group:
            px, py = x_pos(cs), y_pos(cs / st)
            dot_coords.append((px, py))
            opacity = "0.85" if cls == "loss" else "0.62"
            body.append(f'<circle class="{cls}" fill-opacity="{opacity}" '
                        f'cx="{px:.1f}" cy="{py:.1f}" r="3.2"/>')

    # Binned median curve with crisp halo and markers.
    curve = _binned_median_curve(items)
    curve_pts = [(x_pos(gx), y_pos(my)) for gx, my, _n in curve]
    if len(curve_pts) >= 2:
        pts_str = " ".join(f"{cx_p:.1f},{cy_p:.1f}" for cx_p, cy_p in curve_pts)
        body.append(f'<polyline class="halo" fill="none" stroke-width="4.2" stroke-opacity="0.85" '
                    f'stroke-linejoin="round" stroke-linecap="round" points="{pts_str}"/>')
        body.append(f'<polyline class="medline" fill="none" stroke-width="2" '
                    f'stroke-linejoin="round" stroke-linecap="round" points="{pts_str}"/>')
    for cx_p, cy_p in curve_pts:
        body.append(f'<circle class="meddot" cx="{cx_p:.1f}" cy="{cy_p:.1f}" '
                    f'r="3.4" stroke-width="1.3"/>')

    # Summary card: prefer upper-right (empty quadrant on the corpus data),
    # falling back to the corner with fewest curve/dot overlaps on synthetic sets.
    tot_cs = sum(cs_vals)
    tot_st = sum(x[4] for x in items)
    tot_saved = sum(s_vals)
    tot_comp = sum(x[1] for x in items)
    tot_samp = sum(x[2] for x in items)
    med_sp = statistics.median(sp_vals)
    med_saved = statistics.median(s_vals)
    pct = (100 * tot_saved / tot_cs) if tot_cs > 0 else 0.0

    cw, ch = 368, 78
    corner_cands = [
        (plot_r - cw - 10, top + 10),
        (left + 10, top + 10),
        (left + 10, plot_b - ch - 10),
        (plot_r - cw - 10, plot_b - ch - 10),
    ]
    def _card_score(cand):
        x0, y0 = cand
        rect = (x0, y0, x0 + cw, y0 + ch)
        c_hits = sum(1 for px, py in curve_pts if x0 - 4 <= px <= x0 + cw + 4 and y0 - 4 <= py <= y0 + ch + 4)
        for i in range(len(curve_pts) - 1):
            if _segment_intersects_rect(curve_pts[i], curve_pts[i + 1], rect):
                c_hits += 3
        d_hits = sum(1 for px, py in dot_coords if x0 - 4 <= px <= x0 + cw + 4 and y0 - 4 <= py <= y0 + ch + 4)
        return (c_hits * 10 + d_hits, corner_cands.index(cand))
    cx, cy = min(corner_cands, key=_card_score)
    card_rect = (cx, cy, cx + cw, cy + ch)
    body.append(f'<rect class="card" fill-opacity="0.96" x="{cx}" y="{cy}" width="{cw}" height="{ch}" rx="6"/>')
    body.append(f'<text class="ink" x="{cx + 12}" y="{cy + 22}" font-size="12" font-weight="600">'
                f'All {len(items)} models: {format_duration(tot_cs)} → {format_duration(tot_st)}'
                f' ({format_duration(tot_saved)} saved, {pct:.0f}%)</text>')
    if has_setup:
        line2 = (f'Saved: {format_duration(tot_comp)} skipping compile'
                 f' + {format_duration(tot_samp)} faster sampling')
    else:
        line2 = f'CmdStan {format_duration(tot_cs)} → Stanli {format_duration(tot_st)}'
    body.append(f'<text class="ink2" x="{cx + 12}" y="{cy + 43}" font-size="11">'
                f'{escape(line2)}</text>')
    if losses:
        line3 = (f'{wins}/{len(items)} faster · {losses} slower'
                 f' · median {times(med_sp)} ({format_duration(med_saved, True)})')
    else:
        line3 = (f'{wins}/{len(items)} faster'
                 f' · median {times(med_sp)} ({format_duration(med_saved, True)} saved)')
    body.append(f'<text class="ink2" x="{cx + 12}" y="{cy + 63}" font-size="11">'
                f'{escape(line3)}</text>')

    # Notable model callout labels (extreme rightmost + fastest + slowest), collision-free.
    by_cs = sorted(items, key=lambda x: (-x[3], x[5]))
    by_sp_hi = sorted(items, key=lambda x: (-(x[3] / x[4]), x[5]))
    by_sp_lo = sorted(items, key=lambda x: (x[3] / x[4], x[5]))
    picked = []
    seen = set()
    for candidate_list, limit, force_left in (
        (by_cs, 4, False),
        (by_sp_hi, 1, True),
        (by_sp_lo, 1, False),
    ):
        count = 0
        for item in candidate_list:
            if count >= limit:
                break
            model = item[5]
            if model in seen:
                continue
            seen.add(model)
            count += 1
            cs, st = item[3], item[4]
            sp = cs / st
            px, py = x_pos(cs), y_pos(sp)
            picked.append((px, py, model, force_left or px > plot_r - 160))

    blocked = [card_rect]
    if lo_y <= 1 <= hi_y:
        y1ref = y_pos(1)
        blocked.append((left, y1ref - 1, plot_r, y1ref + 1))
    placed = _place_callouts(picked, (left, top, plot_r, plot_b), blocked, dot_coords, curve_pts)
    for px, py, tx, ty, anchor, text, rect in placed:
        cx_lbl = (rect[0] + rect[2]) / 2
        cy_lbl = (rect[1] + rect[3]) / 2
        if math.hypot(cx_lbl - px, cy_lbl - py) > 16 and (
                px < rect[0] - 8 or px > rect[2] + 8 or py < rect[1] - 6 or py > rect[3] + 6):
            lx_end = rect[0] - 2 if anchor == "start" else (rect[2] + 2 if anchor == "end" else cx_lbl)
            ly_end = cy_lbl
            body.append(f'<line class="axis" stroke-width="0.8" x1="{px:.1f}" y1="{py:.1f}" '
                        f'x2="{lx_end:.1f}" y2="{ly_end:.1f}"/>')
        body.append(f'<text class="ink2 halo" x="{tx:.1f}" y="{ty:.1f}" font-size="10" '
                    f'text-anchor="{anchor}" style="paint-order:stroke" '
                    f'stroke-width="2.5" stroke-linejoin="round">{escape(text)}</text>')

    mid_y = (top + plot_b) / 2
    body.append(f'<text class="muted" x="14" y="{mid_y:.0f}" font-size="11" text-anchor="middle" '
                f'transform="rotate(-90 14 {mid_y:.0f})">Total speedup vs CmdStan (log scale)</text>')
    body.append(f'<text class="muted" x="{(left + plot_r) / 2:.0f}" y="{height - 12}" '
                f'font-size="11" text-anchor="middle">'
                f'CmdStan total wall-clock time per fit (log scale)</text>')
    return _document(
        width, height, "Time saved per model, Stanli against CmdStan",
        f"Total speedup against CmdStan wall-clock time (setup + 1,000 warmup + 1,000 draws). "
        f"Faster on {wins} of {len(items)} models.", body, extra_style=TIME_SAVED_STYLE)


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
