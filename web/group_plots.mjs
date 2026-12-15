// The demo page's summary plot for a container: a caterpillar plot of a
// vector or array (one row per element, with its 50% and 90% intervals)
// and a heatmap of a matrix's posterior means. This module holds what can
// run without a browser: which plot a group gets, the layouts, the color
// scales, the hover text and the drawing itself, given a 2D context. The
// page in index.html sizes the canvas and handles the mouse.
//
// Statistics come in the shape that the page's colStats returns: mean,
// sd, q5, q25, q50, q75, q95, rhat, ess and constant. Lengths are in CSS
// pixels; the page scales the context for devicePixelRatio.

// The q-th quantile of sorted draws by the rule that the summary table
// uses: the draw at floor(q * n), with no interpolation. NaN when there
// are no draws.
export function quantile(sorted, q) {
  const n = sorted.length;
  return n ? sorted[Math.min(n - 1, Math.floor(q * n))] : NaN;
}

// The scalar elements below a group node of the page's tree, in the
// model's index order whatever order a sort has put the rows in. Each
// carries its indices relative to the node, or null when its path holds
// a tuple field or a column that sits beside its own elements.
export function groupEntries(node) {
  const out = [];
  const visit = (n, index) => {
    if (n.name != null) out.push({ name: n.name, label: n.label, index });
    const kids = [...n.list].sort((a, b) => (a.ord ?? a.idx) - (b.ord ?? b.idx));
    for (const k of kids)
      visit(k, index && Number.isFinite(k.key) ? [...index, k.key] : null);
  };
  visit(node, []);
  return out;
}

// The plot that a group gets. Two indices on every element, with at most
// `maxSide` distinct values of each, make a heatmap, a 1 × K or K × 1
// matrix included. Its rows and columns are the distinct
// index values, so a sparse matrix (x[1,1] beside x[900,900]) gets a
// small grid with empty cells rather than a huge one. cell[r * ncols + c]
// is the entry's position in `entries`, or -1 for an empty cell. Every
// other group, a wider matrix included, is a caterpillar plot of its
// elements in order, split into pages (see pageRange).
export function groupShape(entries, maxSide = 100) {
  if (!entries.length) return { kind: "empty" };
  if (entries.every((e) => e.index && e.index.length === 2)) {
    const uniq = (j) => [...new Set(entries.map((e) => e.index[j]))]
        .sort((a, b) => a - b);
    const rows = uniq(0), cols = uniq(1);
    if (rows.length <= maxSide && cols.length <= maxSide) {
      const ri = new Map(rows.map((v, i) => [v, i]));
      const ci = new Map(cols.map((v, i) => [v, i]));
      const cell = new Int32Array(rows.length * cols.length).fill(-1);
      entries.forEach((e, k) => {
        cell[ri.get(e.index[0]) * cols.length + ci.get(e.index[1])] = k;
      });
      return { kind: "heatmap", rows, cols, cell };
    }
  }
  return { kind: "caterpillar" };
}

// Where v sits between lo and hi, as a fraction. When the width of the
// range overflows, as -1e308 to 1e308 does, each value is halved first.
// Halving is exact except for subnormals, so the plain form comes first.
export function fraction(v, lo, hi) {
  const w = hi - lo;
  return Number.isFinite(w) ? (v - lo) / w
                            : (v / 2 - lo / 2) / (hi / 2 - lo / 2);
}

// Round tick values from lo to hi, about `n` of them and never more than
// 32: the step of 1, 2 or 5 times a power of ten that is nearest to
// (hi - lo) / n. None when the range is empty or not finite. A range
// narrower than the precision of its values, such as 1 to 1 + 2^-52,
// gets the ticks that are still distinct after rounding.
export function niceTicks(lo, hi, n = 5) {
  if (!Number.isFinite(lo) || !Number.isFinite(hi) || !(hi > lo)) return [];
  const raw = (hi / 2 - lo / 2) / Math.max(1, n) * 2;
  const p = 10 ** Math.floor(Math.log10(raw));
  if (!(p > 0) || !Number.isFinite(p)) return [];
  const near = (s) => Math.abs(Math.log(s / raw));
  const step = [1, 2, 5, 10].map((m) => m * p)
      .reduce((a, b) => (near(b) < near(a) ? b : a));
  const k0 = Math.ceil(lo / step);
  const count = Math.min(32, Math.floor(hi / step - k0 + 1e-9) + 1);
  if (!Number.isFinite(k0) || !(count > 0)) return [];
  const out = [];
  for (let i = 0; i < count; ++i) {
    const t = Number(((k0 + i) * step).toPrecision(12));
    if (t >= lo && t <= hi && !(t <= out[out.length - 1])) out.push(t);
  }
  return out;
}

// A short number for ticks and cells: three significant digits, or an
// exponent when that would be long.
export function fmtNum(v) {
  if (!Number.isFinite(v)) return v > 0 ? "∞" : v < 0 ? "−∞" : "—";
  if (v === 0) return "0";
  const a = Math.abs(v);
  return a >= 1e4 || a < 1e-3 ? v.toExponential(1)
                              : String(Number(v.toPrecision(3)));
}

// The range that a set of values spans, ignoring NaN and infinities,
// padded by `pad` of its width on each side. A single value gets a range
// around it; no values at all get [-1, 1].
export function paddedDomain(values, pad = 0.05) {
  let lo = Infinity, hi = -Infinity;
  for (const v of values)
    if (Number.isFinite(v)) { if (v < lo) lo = v; if (v > hi) hi = v; }
  if (lo > hi) return { lo: -1, hi: 1 };
  // The padding is taken from half the width, which cannot overflow,
  // and the ends stay finite.
  const d = lo === hi ? Math.abs(lo) * 0.1 || 1 : (hi / 2 - lo / 2) * (2 * pad);
  const M = Number.MAX_VALUE;
  return { lo: Math.max(-M, lo - d), hi: Math.min(M, hi + d) };
}

// Cut a label to `maxW` pixels, ending in an ellipsis when it is cut.
export function fitLabel(s, maxW, measure) {
  if (measure(s) <= maxW) return s;
  let k = s.length;
  while (k > 1 && measure(s.slice(0, k) + "…") > maxW) --k;
  return s.slice(0, k) + "…";
}

const roughWidth = (s) => s.length * 6.6;

// ---- caterpillar plot ------------------------------------------------------
// One row per element: a thin line over the 90% interval [q5, q95], a
// thick bar over the 50% interval [q25, q75] and a dot at the median.
// Rows are `rowH` high. A layout holds at most `maxRows` rows, because a
// canvas taller than a few thousand pixels fails in some browsers; the
// page shows a longer group a page at a time (see pageRange). `rows` is
// [{label, st}].
export function caterpillarLayout(rows, opts = {}) {
  const width = opts.width || 620, measure = opts.measure || roughWidth;
  const maxRows = opts.maxRows || CAT_PAGE;
  const shown = Math.min(rows.length, maxRows);
  const rowH = opts.rowH || (shown <= 12 ? 22 : 16);
  const used = rows.slice(0, shown);
  const labelW = Math.min(
      Math.max(48, ...used.map((r) => measure(r.label) + 14)),
      Math.round(width * 0.35));
  const x0 = labelW, x1 = width - 16, top = 40;
  const bottomAxis = shown > 15;
  const height = top + shown * rowH + (bottomAxis ? 26 : 10);
  const vals = [];
  for (const r of used)
    if (r.st) vals.push(r.st.q5, r.st.q95, r.st.q50, r.st.mean);
  const { lo, hi } = paddedDomain(vals);
  const X = (v) => (v === -Infinity ? x0 : v === Infinity ? x1
      : Math.min(x1, Math.max(x0, x0 + (x1 - x0) * fraction(v, lo, hi))));
  return {
    kind: "caterpillar", title: opts.title || "", width, height, x0, x1,
    top, rowH, lo, hi, X, bottomAxis, total: rows.length, shown,
    zero: lo < 0 && hi > 0,
    ticks: niceTicks(lo, hi, Math.max(2, Math.floor((x1 - x0) / 80))),
    rows: used.map((r) => ({ ...r,
                             text: fitLabel(r.label, labelW - 12, measure) })),
  };
}
// The elements from..to (to excluded) of page `p` of a caterpillar plot
// of n elements, and how many pages there are. A page out of range is
// clamped to the first or the last one.
export const CAT_PAGE = 60;
export function pageRange(n, p, size = CAT_PAGE) {
  const pages = Math.max(1, Math.ceil(n / size));
  const page = Math.min(pages - 1, Math.max(0, Math.floor(p) || 0));
  return { page, pages, from: page * size, to: Math.min(n, (page + 1) * size) };
}

// The scale from CSS pixels to the pixels behind a canvas w × h: the
// device pixel ratio, lowered when it would make the canvas wider or
// taller than 4096 pixels or larger than 16 million of them, the limits
// of iOS Safari. The bounds leave room for rounding to whole pixels.
export function backingScale(w, h, dpr = 1) {
  w = Math.max(1, w);
  h = Math.max(1, h);
  return Math.min(dpr > 0 ? dpr : 1, 4095 / w, 4095 / h,
                  Math.sqrt(15.99e6 / (w * h)));
}

// The row under the point (x, y), or -1.
export function caterpillarHit(L, x, y) {
  if (x < 0 || x > L.width) return -1;
  const i = Math.floor((y - L.top) / L.rowH);
  return y >= L.top && i < L.shown ? i : -1;
}

// ---- heatmap ---------------------------------------------------------------
// A cell per (row, column) of the grid that groupShape found, colored by
// its posterior mean, with the color scale on the right. Cells carry
// their values as text when the grid is at most 12 × 12 and they are
// wide enough to read it.
export function heatmapLayout(shape, opts = {}) {
  const width = opts.width || 620, measure = opts.measure || roughWidth;
  const maxGridH = opts.maxGridH || 480;
  const R = shape.rows.length, C = shape.cols.length;
  const rowLabelW = Math.max(...shape.rows.map((v) => measure(String(v))));
  const colLabelW = Math.max(...shape.cols.map((v) => measure(String(v))));
  const left = Math.ceil(rowLabelW) + 14, top = 42, right = 78, bottom = 12;
  const cell = Math.max(2, Math.min(48,
      Math.floor((width - left - right) / C), Math.floor(maxGridH / R)));
  const gridW = C * cell, gridH = R * cell;
  const legendH = Math.max(gridH, 120);
  return {
    kind: "heatmap", title: opts.title || "", shape, R, C, cell, left, top,
    gridW, gridH, width: Math.max(left + gridW + right, 320),
    height: top + legendH + bottom,
    legend: { x: left + gridW + 16, y: top, w: 12, h: legendH },
    rowStride: Math.max(1, Math.ceil(14 / cell)),
    colStride: Math.max(1, Math.ceil((colLabelW + 6) / cell)),
    annotate: R <= 12 && C <= 12 && cell >= 26,
  };
}
// The cell under the point (x, y): {r, c, k} with k the entry's position
// or -1 for an empty cell; null outside the grid.
export function heatmapHit(L, x, y) {
  const c = Math.floor((x - L.left) / L.cell);
  const r = Math.floor((y - L.top) / L.cell);
  if (x < L.left || y < L.top || r >= L.R || c >= L.C) return null;
  return { r, c, k: L.shape.cell[r * L.C + c] };
}

// ---- color scales ------------------------------------------------------------
// Values on both sides of zero get a diverging scale centered on zero,
// blue below and red above. Values all on one side get a sequential
// scale that darkens away from zero, so a non-positive matrix reads the
// same way as a non-negative one. NaN and infinities do not count toward
// the range, and draw as empty cells.
export function colorScale(values) {
  let lo = Infinity, hi = -Infinity;
  for (const v of values)
    if (Number.isFinite(v)) { if (v < lo) lo = v; if (v > hi) hi = v; }
  if (lo > hi) return { kind: "none", lo: NaN, hi: NaN, reversed: false };
  if (lo < 0 && hi > 0) {
    const m = Math.max(-lo, hi);
    return { kind: "diverging", lo: -m, hi: m, reversed: false };
  }
  return { kind: "sequential", lo, hi, reversed: hi <= 0 && lo < 0 };
}

const RAMPS = {
  diverging: {
    light: [[33, 102, 172], [103, 169, 207], [247, 247, 247],
            [239, 138, 98], [178, 24, 43]],
    dark: [[110, 170, 255], [52, 104, 160], [44, 44, 48],
           [170, 78, 62], [255, 118, 100]],
  },
  sequential: {
    light: [[239, 246, 252], [107, 174, 214], [8, 48, 107]],
    dark: [[36, 42, 52], [52, 116, 176], [176, 216, 250]],
  },
};
// Where v sits on the scale, from 0 to 1; NaN for a value it cannot show.
export function scalePosition(scale, v) {
  if (!Number.isFinite(v) || scale.kind === "none") return NaN;
  if (!(scale.hi > scale.lo)) return 0.5;
  const t = scale.reversed ? 1 - fraction(v, scale.lo, scale.hi)
                           : fraction(v, scale.lo, scale.hi);
  return Math.min(1, Math.max(0, t));
}
// The [r, g, b] color of v, or null when it has none.
export function colorAt(scale, v, dark) {
  const t = scalePosition(scale, v);
  if (Number.isNaN(t)) return null;
  const stops = RAMPS[scale.kind][dark ? "dark" : "light"];
  const s = t * (stops.length - 1), i = Math.min(stops.length - 2, Math.floor(s));
  const u = s - i, a = stops[i], b = stops[i + 1];
  return a.map((x, j) => Math.round(x + (b[j] - x) * u));
}
export const cssColor = (rgb) => `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
// Dark text on a light cell, light text on a dark one.
export function inkOn(rgb) {
  const lin = (c) => { c /= 255; return c <= 0.04045 ? c / 12.92
                                                     : ((c + 0.055) / 1.055) ** 2.4; };
  const y = 0.2126 * lin(rgb[0]) + 0.7152 * lin(rgb[1]) + 0.0722 * lin(rgb[2]);
  return y > 0.3 ? "#111" : "#fff";
}

// ---- hover text --------------------------------------------------------------
// The lines that the tooltip shows for one element.
export function entryLines(label, st) {
  if (!st) return [label, "statistics are still being computed"];
  if (st.constant) return [`${label} = ${st.q50} in every draw`];
  const f = fmtNum;
  return [
    label,
    `mean ${f(st.mean)}   sd ${f(st.sd)}   median ${f(st.q50)}`,
    `50% [${f(st.q25)}, ${f(st.q75)}]   90% [${f(st.q5)}, ${f(st.q95)}]`,
    `R̂ ${Number.isFinite(st.rhat) ? st.rhat.toFixed(3) : "—"}   ` +
    `ESS ${Number.isFinite(st.ess) ? st.ess.toFixed(0) : "—"}`,
  ];
}

// ---- drawing -------------------------------------------------------------------
// `theme` holds ink (text), grid (faint lines), band (every other row),
// accent (intervals), bad (a label whose R̂ is over 1.01) and dark.
function title(g, L, theme) {
  g.fillStyle = theme.ink;
  g.font = "12px system-ui";
  g.textAlign = "left";
  g.textBaseline = "alphabetic";
  g.fillText(L.title, 6, 14);
}

export function drawCaterpillar(g, L, theme, hover = -1) {
  g.clearRect(0, 0, L.width, L.height);
  title(g, L, theme);
  const y0 = L.top, y1 = L.top + L.shown * L.rowH;
  g.font = "10px system-ui";
  g.textAlign = "center";
  for (const t of L.ticks) {
    const x = Math.round(L.X(t)) + 0.5;
    g.strokeStyle = theme.grid;
    g.lineWidth = 1;
    g.beginPath(); g.moveTo(x, y0 - 4); g.lineTo(x, y1); g.stroke();
    g.fillStyle = theme.ink;
    g.fillText(fmtNum(t), x, y0 - 8);
    if (L.bottomAxis) g.fillText(fmtNum(t), x, y1 + 14);
  }
  L.rows.forEach((r, i) => {
    const top = y0 + i * L.rowH;
    if (i === hover || (L.shown > 8 && i % 2)) {
      g.fillStyle = i === hover ? theme.hover : theme.band;
      g.fillRect(0, top, L.width, L.rowH);
    }
  });
  if (L.zero) {
    const x = Math.round(L.X(0)) + 0.5;
    g.strokeStyle = theme.ink;
    g.globalAlpha = 0.55;
    g.setLineDash([4, 3]);
    g.beginPath(); g.moveTo(x, y0); g.lineTo(x, y1); g.stroke();
    g.setLineDash([]);
    g.globalAlpha = 1;
  }
  g.font = "11px ui-monospace, monospace";
  g.textBaseline = "middle";
  L.rows.forEach((r, i) => {
    const y = y0 + (i + 0.5) * L.rowH, st = r.st;
    g.textAlign = "right";
    g.fillStyle = st && st.rhat > 1.01 ? theme.bad : theme.ink;
    g.fillText(r.text, L.x0 - 10, y);
    if (!st) return;
    const ok = (a, b) => !Number.isNaN(a) && !Number.isNaN(b);
    g.strokeStyle = g.fillStyle = theme.accent;
    if (ok(st.q5, st.q95)) {
      g.lineWidth = 1.25;
      g.beginPath(); g.moveTo(L.X(st.q5), y); g.lineTo(L.X(st.q95), y);
      g.stroke();
    }
    if (ok(st.q25, st.q75)) {
      const h = Math.max(4, Math.round(L.rowH * 0.36));
      const a = L.X(st.q25), b = L.X(st.q75);
      g.fillRect(a, y - h / 2, Math.max(b - a, 1.5), h);
    }
    if (Number.isFinite(st.q50)) {
      g.beginPath();
      g.arc(L.X(st.q50), y, 3.2, 0, 2 * Math.PI);
      g.fillStyle = theme.dot;
      g.fill();
      g.lineWidth = 1.25;
      g.stroke();
    }
  });
  g.textBaseline = "alphabetic";
  g.textAlign = "left";
  g.lineWidth = 1;
}

export function drawHeatmap(g, L, scale, values, theme, hover = null) {
  g.clearRect(0, 0, L.width, L.height);
  title(g, L, theme);
  const { cell, left, top, R, C } = L, shape = L.shape;
  g.font = "10px system-ui";
  g.fillStyle = theme.ink;
  g.textAlign = "center";
  for (let c = 0; c < C; c += L.colStride)
    g.fillText(String(shape.cols[c]), left + (c + 0.5) * cell, top - 6);
  g.textAlign = "right";
  g.textBaseline = "middle";
  for (let r = 0; r < R; r += L.rowStride)
    g.fillText(String(shape.rows[r]), left - 6, top + (r + 0.5) * cell);
  const gap = cell >= 8 ? 1 : 0;
  g.textAlign = "center";
  g.font = `${Math.min(11, Math.max(8, Math.floor(cell / 3.2)))}px system-ui`;
  for (let r = 0; r < R; ++r)
    for (let c = 0; c < C; ++c) {
      const k = shape.cell[r * C + c], x = left + c * cell, y = top + r * cell;
      const rgb = k >= 0 ? colorAt(scale, values[k], theme.dark) : null;
      if (!rgb) {
        // An empty cell, or a mean that is NaN or infinite: hatched.
        g.fillStyle = theme.band;
        g.fillRect(x, y, cell - gap, cell - gap);
        if (k >= 0 && cell >= 6) {
          g.strokeStyle = theme.grid;
          g.beginPath(); g.moveTo(x, y + cell - gap); g.lineTo(x + cell - gap, y);
          g.stroke();
        }
        continue;
      }
      g.fillStyle = cssColor(rgb);
      g.fillRect(x, y, cell - gap, cell - gap);
      if (L.annotate) {
        g.fillStyle = inkOn(rgb);
        g.fillText(fmtNum(values[k]), x + (cell - gap) / 2, y + cell / 2);
      }
    }
  if (hover) {
    g.strokeStyle = theme.ink;
    g.lineWidth = 2;
    g.strokeRect(left + hover.c * cell + 1, top + hover.r * cell + 1,
                 cell - gap - 2, cell - gap - 2);
    g.lineWidth = 1;
  }
  // The legend: the scale from its top value down to its bottom one.
  // Each step mixes the two ends rather than adding a part of their
  // difference, which overflows for a range such as -1e308 to 1e308.
  const lg = L.legend, n = 64;
  if (scale.kind !== "none") {
    for (let i = 0; i < n; ++i) {
      const u = (i + 0.5) / n, v = scale.hi * (1 - u) + scale.lo * u;
      g.fillStyle = cssColor(colorAt(scale, v, theme.dark));
      g.fillRect(lg.x, lg.y + lg.h * i / n, lg.w, lg.h / n + 0.5);
    }
    g.strokeStyle = theme.grid;
    g.strokeRect(lg.x + 0.5, lg.y + 0.5, lg.w - 1, lg.h - 1);
    g.fillStyle = theme.ink;
    g.textAlign = "left";
    g.font = "10px system-ui";
    const marks = scale.kind === "diverging"
        ? [[scale.hi, 0], [0, 0.5], [scale.lo, 1]]
        : [[scale.hi, 0], [scale.lo, 1]];
    for (const [v, at] of marks)
      g.fillText(fmtNum(v), lg.x + lg.w + 5,
                 Math.min(lg.y + lg.h - 4, Math.max(lg.y + 4, lg.y + lg.h * at)));
  }
  g.textBaseline = "alphabetic";
  g.textAlign = "left";
}
