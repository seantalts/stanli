// The demo page's summary plot of a container (web/group_plots.mjs):
// which plot a group of the results tree gets, the quantiles, layouts,
// color scales and hover text, and that drawing runs on a stand-in 2D
// context. The tree comes from the page's own buildTree, and colStats
// from its own module script, so the module is checked against the code
// that ships. No browser and no wasm build.
//
//   node tests/test_web_group_plots.cjs [web/index.html] [web/group_plots.mjs]
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const { pathToFileURL } = require("node:url");

const pagePath = path.resolve(process.argv[2] ||
                              path.join(__dirname, "../web/index.html"));
const modPath = path.resolve(process.argv[3] ||
                             path.join(__dirname, "../web/group_plots.mjs"));
const script = /<script type="module">\n([\s\S]*?)\n<\/script>/
    .exec(fs.readFileSync(pagePath, "utf8"))[1];

// The same rule as tests/test_web_table.cjs: a top-level function runs to
// the first line that is a lone "}", a top-level const to its first line
// that ends in ";".
function extract(name) {
  const lines = script.split("\n");
  const fn = lines.findIndex((l) => l.startsWith(`function ${name}(`));
  const k = fn >= 0 ? fn
      : lines.findIndex((l) => l.startsWith(`const ${name} =`) ||
                               l.startsWith(`const ${name},`) ||
                               l.startsWith(`const ${name.split(",")[0]} =`));
  assert.ok(k >= 0, `web/index.html has no top-level ${name}`);
  const end = lines.findIndex((l, i) => i >= k &&
      (fn >= 0 ? l === "}" : l.endsWith(";")));
  return lines.slice(k, end + 1).join("\n");
}

// Arrays made in another context have their own prototype; copy them.
const plain = (x) => JSON.parse(JSON.stringify(x));

let completed = false;
process.on("beforeExit", () => {
  if (!completed) {
    console.error("test_web_group_plots: exited before the test finished");
    process.exit(1);
  }
});

(async () => {
  const GP = await import(pathToFileURL(modPath).href);
  const ctx = vm.createContext({ GP, rhatEss: () => ({ rhat: 1.002, ess: 321 }) });
  const names = ["parseName", "partialLabel", "buildTree", "sortCompare",
                 "sortTree", "allDraws", "meanOf", "varOf", "cachedStats",
                 "colStats"];
  vm.runInContext(extract("STATS") + "\n" + names.map(extract).join("\n") +
                  `\nthis.api = { ${names.join(", ")} };`, ctx);
  const { buildTree, sortTree, colStats } = ctx.api;
  const top = (T, label) => T.sec[0].list.find((n) => n.label === label);

  // ---- quantiles: the table's rule, shared ----------------------------------
  const sorted = Float64Array.from({ length: 20 }, (_, i) => i + 1);
  assert.equal(GP.quantile(sorted, 0.05), 2);   // floor(0.05 * 20) = 1
  assert.equal(GP.quantile(sorted, 0.25), 6);
  assert.equal(GP.quantile(sorted, 0.5), 11);
  assert.equal(GP.quantile(sorted, 0.75), 16);
  assert.equal(GP.quantile(sorted, 0.95), 20);
  assert.equal(GP.quantile(sorted, 1), 20);     // clamped to the last draw
  assert.ok(Number.isNaN(GP.quantile(new Float64Array(0), 0.5)));

  // colStats gives the 25% and 75% quantiles that the caterpillar plot
  // draws, by the same rule as the table's 5%, 50% and 95%.
  const fit = { samples: 10, chains: [
    { a: Float64Array.from([10, 9, 8, 7, 6, 5, 4, 3, 2, 1]) },
    { a: Float64Array.from([20, 19, 18, 17, 16, 15, 14, 13, 12, 11]) }] };
  const st = colStats(fit, "a");
  assert.deepEqual([st.q5, st.q25, st.q50, st.q75, st.q95],
                   [2, 6, 11, 16, 20]);
  assert.equal(st.mean, 10.5);
  assert.equal(st.rhat, 1.002);

  // ---- which plot a group gets ----------------------------------------------
  // A vector: one index per element, a caterpillar plot.
  const T1 = buildTree(["mu", "theta.1", "theta.2", "theta.3"], 4);
  const theta = top(T1, "theta");
  const te = GP.groupEntries(theta);
  assert.deepEqual(plain(te), [
    { name: "theta.1", label: "theta[1]", index: [1] },
    { name: "theta.2", label: "theta[2]", index: [2] },
    { name: "theta.3", label: "theta[3]", index: [3] }]);
  assert.equal(GP.groupShape(te).kind, "caterpillar");
  // A sort reorders the rows, not the plot: entries stay in index order.
  sortTree(T1, (n) => -n.ord, 1);
  assert.deepEqual(Array.from(theta.list, (k) => k.name),
                   ["theta.3", "theta.2", "theta.1"]);
  assert.deepEqual(GP.groupEntries(theta).map((e) => e.name),
                   ["theta.1", "theta.2", "theta.3"]);

  // A 3 x 2 matrix in CmdStan's column-major order: a heatmap with rows
  // 1..3 and columns 1..2, each cell holding its own element.
  const L = ["L.1.1", "L.2.1", "L.3.1", "L.1.2", "L.2.2", "L.3.2"];
  const T2 = buildTree(L, 6);
  const Lnode = top(T2, "L");
  const le = GP.groupEntries(Lnode);
  assert.deepEqual(le.map((e) => e.label),
                   ["L[1,1]", "L[1,2]", "L[2,1]", "L[2,2]", "L[3,1]", "L[3,2]"]);
  const ls = GP.groupShape(le);
  assert.equal(ls.kind, "heatmap");
  assert.deepEqual(plain(ls.rows), [1, 2, 3]);
  assert.deepEqual(plain(ls.cols), [1, 2]);
  ls.cell.forEach((k, i) => {
    const r = ls.rows[Math.floor(i / 2)], c = ls.cols[i % 2];
    assert.deepEqual(plain(le[k].index), [r, c]);
  });
  // One row of that matrix is a vector again: its indices count from the
  // node that was clicked.
  const row2 = Lnode.list.find((k) => k.key === 2);
  const r2 = GP.groupEntries(row2);
  assert.deepEqual(plain(r2.map((e) => e.index)), [[1], [2]]);
  assert.equal(GP.groupShape(r2).kind, "caterpillar");

  // A 2 x 3 x 4 array: flattened into a caterpillar plot of 24 rows; one
  // slice of it, a[1, ·, ·], is a 3 x 4 heatmap.
  const a3 = [];
  for (let k = 1; k <= 4; ++k)
    for (let j = 1; j <= 3; ++j)
      for (let i = 1; i <= 2; ++i) a3.push(`a.${i}.${j}.${k}`);
  const T3 = buildTree(a3, a3.length);
  const anode = top(T3, "a");
  const ae = GP.groupEntries(anode);
  assert.equal(ae.length, 24);
  assert.equal(ae[0].label, "a[1,1,1]");
  assert.equal(ae[1].label, "a[1,1,2]");
  assert.equal(GP.groupShape(ae).kind, "caterpillar");
  const slice = GP.groupShape(GP.groupEntries(anode.list[0]));
  assert.equal(slice.kind, "heatmap");
  assert.deepEqual([slice.rows.length, slice.cols.length], [3, 4]);
  assert.ok(slice.cell.every((k) => k >= 0));

  // A tuple's fields and a column beside its own elements have no index
  // path, so they get a caterpillar plot of every scalar below.
  const T4 = buildTree(["x", "x.1.1", "x.2.1", "x.1.2", "x.2.2",
                        "t:1", "t:2.1", "t:2.2"], 8);
  const xe = GP.groupEntries(top(T4, "x"));
  assert.equal(xe.length, 5);
  assert.equal(xe[0].index, null);
  assert.equal(GP.groupShape(xe).kind, "caterpillar");
  const tt = GP.groupEntries(top(T4, "t"));
  assert.deepEqual(tt.map((e) => e.index), [null, null, null]);
  assert.equal(GP.groupShape(tt).kind, "caterpillar");

  // A sparse matrix: its grid is the index values that occur, with empty
  // cells, not a 900 x 900 grid.
  const T5 = buildTree(["s[1,1]", "s[900,900]", "s[1,900]"], 3);
  const ss = GP.groupShape(GP.groupEntries(top(T5, "s")));
  assert.equal(ss.kind, "heatmap");
  assert.deepEqual(plain(ss.rows), [1, 900]);
  assert.deepEqual(plain(ss.cols), [1, 900]);
  assert.deepEqual(Array.from(ss.cell, (k) => k >= 0), [true, true, false, true]);

  // A 1 x K matrix reads better as intervals; so does a grid wider than
  // maxSide; an empty group has nothing to plot.
  const wide = (R, C) => {
    const out = [];
    for (let r = 1; r <= R; ++r)
      for (let c = 1; c <= C; ++c) out.push({ name: `m.${r}.${c}`, index: [r, c] });
    return out;
  };
  assert.equal(GP.groupShape(wide(1, 5)).kind, "caterpillar");
  assert.equal(GP.groupShape(wide(5, 1)).kind, "caterpillar");
  assert.equal(GP.groupShape(wide(3, 101)).kind, "caterpillar");
  assert.equal(GP.groupShape(wide(3, 100)).kind, "heatmap");
  assert.equal(GP.groupShape(wide(3, 4), 3).kind, "caterpillar");
  assert.equal(GP.groupShape([]).kind, "empty");

  // ---- ticks, numbers and ranges --------------------------------------------
  assert.deepEqual(GP.niceTicks(0, 1, 5), [0, 0.2, 0.4, 0.6, 0.8, 1]);
  assert.deepEqual(GP.niceTicks(-3.3, 7.1, 5), [-2, 0, 2, 4, 6]);
  assert.deepEqual(GP.niceTicks(0.1, 0.35, 5), [0.1, 0.15, 0.2, 0.25, 0.3, 0.35]);
  assert.deepEqual(GP.niceTicks(1, 1), []);
  assert.deepEqual(GP.niceTicks(NaN, 1), []);
  assert.deepEqual(GP.niceTicks(0, Infinity), []);
  assert.equal(GP.fmtNum(0), "0");
  assert.equal(GP.fmtNum(1.23456), "1.23");
  assert.equal(GP.fmtNum(0.30000000000000004), "0.3");
  assert.equal(GP.fmtNum(123456), "1.2e+5");
  assert.equal(GP.fmtNum(NaN), "—");
  assert.equal(GP.fmtNum(-Infinity), "−∞");
  assert.deepEqual(GP.paddedDomain([0, 10]), { lo: -0.5, hi: 10.5 });
  assert.deepEqual(GP.paddedDomain([NaN, Infinity, 2, 4, -Infinity], 0),
                   { lo: 2, hi: 4 });
  assert.deepEqual(GP.paddedDomain([5, 5]), { lo: 4.5, hi: 5.5 });
  assert.deepEqual(GP.paddedDomain([0]), { lo: -1, hi: 1 });
  assert.deepEqual(GP.paddedDomain([NaN]), { lo: -1, hi: 1 });
  assert.deepEqual(GP.paddedDomain([]), { lo: -1, hi: 1 });
  const w = (s) => s.length * 10;
  assert.equal(GP.fitLabel("theta[1]", 100, w), "theta[1]");
  assert.equal(GP.fitLabel("a_long_name[12]", 60, w), "a_lon…");

  // ---- caterpillar layout ---------------------------------------------------
  const stat = (m, s = 1) => ({ mean: m, sd: s, q5: m - 1.6 * s,
    q25: m - 0.7 * s, q50: m, q75: m + 0.7 * s, q95: m + 1.6 * s,
    rhat: 1, ess: 500, constant: false });
  const rows = [{ label: "theta[1]", st: stat(-2) },
                { label: "theta[2]", st: stat(3) },
                { label: "theta[3]", st: stat(0.5) }];
  const cl = GP.caterpillarLayout(rows, { width: 600, title: "theta" });
  assert.equal(cl.shown, 3);
  assert.equal(cl.rowH, 22);
  assert.ok(cl.zero, "the range crosses zero, so the zero line shows");
  assert.ok(cl.lo < -3.6 && cl.hi > 4.6);
  assert.equal(cl.height, cl.top + 3 * 22 + 10);
  assert.equal(cl.X(cl.lo), cl.x0);
  assert.equal(cl.X(cl.hi), cl.x1);
  assert.equal(cl.X(Infinity), cl.x1);
  assert.equal(cl.X(-Infinity), cl.x0);
  assert.equal(cl.X(1e9), cl.x1, "beyond the range clamps to its edge");
  assert.ok(cl.ticks.includes(0));
  assert.equal(GP.caterpillarHit(cl, 300, cl.top + 1), 0);
  assert.equal(GP.caterpillarHit(cl, 300, cl.top + 22 * 2.5), 2);
  assert.equal(GP.caterpillarHit(cl, 300, cl.top - 1), -1);
  assert.equal(GP.caterpillarHit(cl, 300, cl.top + 22 * 3), -1);
  assert.equal(GP.caterpillarHit(cl, -5, cl.top + 1), -1);
  // All positive: no zero line.
  assert.ok(!GP.caterpillarLayout([{ label: "s", st: stat(5) }]).zero);
  // Many rows: capped, smaller rows, an axis at the bottom too.
  const many = Array.from({ length: 1000 },
                          (_, i) => ({ label: `z[${i + 1}]`, st: stat(i) }));
  const ml = GP.caterpillarLayout(many, { maxRows: 250 });
  assert.equal(ml.shown, 250);
  assert.equal(ml.total, 1000);
  assert.equal(ml.rows.length, 250);
  assert.equal(ml.rowH, 16);
  assert.ok(ml.bottomAxis);
  assert.ok(ml.hi > 250.6 && ml.hi < 300, "the range covers the rows that show");
  // Constant, missing and non-finite rows do not break the range.
  const odd = GP.caterpillarLayout([
    { label: "c", st: { ...stat(2, 0), constant: true } },
    { label: "pending", st: null },
    { label: "nan", st: { ...stat(NaN), q95: NaN } },
    { label: "inf", st: { ...stat(1), q95: Infinity } }]);
  assert.ok(Number.isFinite(odd.lo) && Number.isFinite(odd.hi) && odd.hi > odd.lo);
  const empty = GP.caterpillarLayout([{ label: "e", st: null }]);
  assert.deepEqual([empty.lo, empty.hi], [-1, 1]);
  // A long label is cut to the label column.
  const longL = GP.caterpillarLayout([{ label: "x".repeat(200), st: stat(0) }],
                                     { width: 600 });
  assert.ok(longL.x0 <= 210);
  assert.ok(longL.rows[0].text.endsWith("…"));

  // ---- color scales ---------------------------------------------------------
  const div = GP.colorScale([-0.3, 0.9, NaN, Infinity, 1]);
  assert.deepEqual(div, { kind: "diverging", lo: -1, hi: 1, reversed: false });
  assert.equal(GP.scalePosition(div, 0), 0.5);
  assert.equal(GP.scalePosition(div, -1), 0);
  assert.equal(GP.scalePosition(div, 5), 1, "clamped");
  assert.deepEqual(GP.colorAt(div, 0, false), [247, 247, 247]);
  assert.deepEqual(GP.colorAt(div, -1, false), [33, 102, 172]);
  assert.deepEqual(GP.colorAt(div, 1, false), [178, 24, 43]);
  assert.deepEqual(GP.colorAt(div, 0, true), [44, 44, 48]);
  assert.equal(GP.colorAt(div, NaN, false), null);
  assert.equal(GP.colorAt(div, Infinity, false), null);
  const seq = GP.colorScale([0, 2, 4]);
  assert.deepEqual(seq, { kind: "sequential", lo: 0, hi: 4, reversed: false });
  assert.deepEqual(GP.colorAt(seq, 0, false), [239, 246, 252]);
  assert.deepEqual(GP.colorAt(seq, 4, false), [8, 48, 107]);
  // All non-positive: darker further below zero.
  const neg = GP.colorScale([-4, -1, 0]);
  assert.ok(neg.reversed);
  assert.equal(GP.scalePosition(neg, -4), 1);
  assert.equal(GP.scalePosition(neg, 0), 0);
  // One value everywhere (an identity matrix's diagonal): the middle color.
  const one = GP.colorScale([1, 1, 1]);
  assert.equal(one.kind, "sequential");
  assert.equal(GP.scalePosition(one, 1), 0.5);
  assert.deepEqual(GP.colorAt(one, 1, false), [107, 174, 214]);
  // Nothing finite: no scale at all.
  const none = GP.colorScale([NaN, -Infinity]);
  assert.equal(none.kind, "none");
  assert.equal(GP.colorAt(none, 1, false), null);
  assert.equal(GP.colorScale([]).kind, "none");
  assert.equal(GP.cssColor([1, 2, 3]), "rgb(1,2,3)");
  assert.equal(GP.inkOn([247, 247, 247]), "#111");
  assert.equal(GP.inkOn([8, 48, 107]), "#fff");
  assert.equal(GP.inkOn([44, 44, 48]), "#fff");

  // ---- heatmap layout -------------------------------------------------------
  const hl = GP.heatmapLayout(ls, { width: 620, title: "L" });
  assert.deepEqual([hl.R, hl.C], [3, 2]);
  assert.equal(hl.cell, 48, "a small grid gets its largest cells");
  assert.ok(hl.annotate);
  assert.equal(hl.gridW, 96);
  assert.ok(hl.width >= 320 && hl.width <= 620);
  assert.ok(hl.height >= hl.top + hl.gridH);
  assert.deepEqual(plain(GP.heatmapHit(hl, hl.left + 49, hl.top + 1)),
                   { r: 0, c: 1, k: ls.cell[1] });
  assert.equal(GP.heatmapHit(hl, hl.left - 1, hl.top + 1), null);
  assert.equal(GP.heatmapHit(hl, hl.left + 1, hl.top + 3 * 48), null);
  assert.equal(GP.heatmapHit(hl, hl.left + 2 * 48, hl.top + 1), null);
  const big = GP.groupShape(wide(80, 90));
  const bl = GP.heatmapLayout(big, { width: 620 });
  assert.ok(!bl.annotate);
  assert.ok(bl.cell >= 2 && bl.left + bl.gridW + 70 <= 620);
  assert.ok(bl.rowStride > 1 && bl.colStride > 1, "tick labels thin out");
  assert.ok(!GP.heatmapLayout(GP.groupShape(wide(13, 13))).annotate);
  assert.ok(GP.heatmapLayout(GP.groupShape(wide(12, 12))).annotate);

  // ---- hover text -----------------------------------------------------------
  assert.deepEqual(GP.entryLines("theta[1]", stat(1.5, 0.5)), [
    "theta[1]", "mean 1.5   sd 0.5   median 1.5",
    "50% [1.15, 1.85]   90% [0.7, 2.3]", "R̂ 1.000   ESS 500"]);
  assert.deepEqual(GP.entryLines("L[1,1]", { ...stat(1, 0), constant: true }),
                   ["L[1,1] = 1 in every draw"]);
  assert.equal(GP.entryLines("x", null).length, 2);
  assert.match(GP.entryLines("x", { ...stat(1), rhat: NaN, ess: NaN })[3],
               /R̂ —   ESS —/);

  // ---- drawing on a stand-in context ----------------------------------------
  const recorder = () => {
    const calls = [];
    const g = new Proxy({ calls }, {
      get(t, k) {
        if (k in t) return t[k];
        return (...args) => { calls.push([k, ...args]); };
      },
      set(t, k, v) { t[k] = v; return true; },
    });
    return g;
  };
  const theme = { dark: false, ink: "#000", grid: "#8886", band: "#0001",
                  hover: "#4a73", accent: "#2f6fb3", dot: "#fff", bad: "#c33" };
  const texts = (g) => g.calls.filter((c) => c[0] === "fillText").map((c) => c[1]);
  const g1 = recorder();
  GP.drawCaterpillar(g1, cl, theme, 1);
  assert.ok(texts(g1).includes("theta"));
  for (const r of rows) assert.ok(texts(g1).includes(r.label));
  assert.equal(g1.calls.filter((c) => c[0] === "arc").length, 3, "a median each");
  assert.ok(g1.calls.some((c) => c[0] === "setLineDash" && c[1].length),
            "the dashed zero line");
  const g2 = recorder();
  GP.drawCaterpillar(g2, odd, theme);
  // The constant row and the one with an infinite 95% get a median dot;
  // the NaN row and the one still waiting for its stats do not.
  assert.equal(g2.calls.filter((c) => c[0] === "arc").length, 2);
  const g3 = recorder();
  const vals = [-0.5, 0.2, NaN, 1, 0, -1];
  GP.drawHeatmap(g3, hl, GP.colorScale(vals), vals, theme, { r: 0, c: 0 });
  const t3 = texts(g3);
  assert.ok(t3.includes("L"));
  // Annotations for the five finite cells, none for the NaN one.
  for (const v of ["-0.5", "0.2", "1", "0", "-1"]) assert.ok(t3.includes(v), v);
  assert.equal(g3.calls.filter((c) => c[0] === "strokeRect").length, 2,
               "the hover outline and the legend frame");
  const g4 = recorder();
  const sparse = GP.heatmapLayout(ss);
  GP.drawHeatmap(g4, sparse, GP.colorScale([NaN, NaN, NaN]), [NaN, NaN, NaN],
                 { ...theme, dark: true });
  assert.ok(!texts(g4).some((t) => /\d\.\d/.test(t)), "no legend without a scale");

  completed = true;
  console.log("test_web_group_plots: ok");
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
