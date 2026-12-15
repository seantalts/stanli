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

// A small stand-in for the DOM: elements in a tree, with the selectors
// that the page's table code uses (a tag, classes, an id and one
// [data-x] or [data-x="v"]; comma for either).
class El {
  constructor(tag, props = {}) {
    this.tagName = tag.toUpperCase();
    this.children = [];
    this.parentNode = null;
    this.dataset = {};
    this.className = "";
    this.id = "";
    this.hidden = false;
    this.textContent = "";
    this.attrs = {};
    Object.assign(this, props);
  }
  get classList() {
    const names = () => this.className.split(/\s+/).filter(Boolean);
    return {
      contains: (c) => names().includes(c),
      add: (c) => { if (!names().includes(c)) this.className = [...names(), c].join(" "); },
      remove: (c) => { this.className = names().filter((n) => n !== c).join(" "); },
    };
  }
  get isConnected() {
    let n = this;
    while (n.parentNode) n = n.parentNode;
    return n.tagName === "BODY";
  }
  get cells() { return this.children.filter((c) => c.tagName === "TD"); }
  get nextElementSibling() {
    const p = this.parentNode;
    return p ? p.children[p.children.indexOf(this) + 1] || null : null;
  }
  get previousElementSibling() {
    const p = this.parentNode;
    return p ? p.children[p.children.indexOf(this) - 1] || null : null;
  }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  addEventListener(type, fn) { (this.listeners ||= {})[type] = fn; }
  click() { this.listeners.click(); }
  remove() {
    if (this.parentNode)
      this.parentNode.children.splice(this.parentNode.children.indexOf(this), 1);
    this.parentNode = null;
  }
  appendChild(c) { c.remove(); c.parentNode = this; this.children.push(c); return c; }
  insertBefore(c, ref) {
    c.remove();
    c.parentNode = this;
    const i = ref ? this.children.indexOf(ref) : -1;
    this.children.splice(i < 0 ? this.children.length : i, 0, c);
    return c;
  }
  after(c) {
    c.remove();
    const p = this.parentNode;
    c.parentNode = p;
    p.children.splice(p.children.indexOf(this) + 1, 0, c);
  }
  *walk() { for (const c of this.children) { yield c; yield* c.walk(); } }
  matches(sel) {
    return sel.split(",").some((one) => {
      const m = /^(\w+)?((?:[.#][\w-]+)*)(?:\[data-(\w+)(?:="([^"]*)")?\])?$/
          .exec(one.trim());
      if (!m) throw new Error(`stand-in DOM: no selector ${one}`);
      if (m[1] && m[1].toUpperCase() !== this.tagName) return false;
      for (const part of m[2].match(/[.#][\w-]+/g) || [])
        if (part[0] === "#" ? this.id !== part.slice(1)
                            : !this.classList.contains(part.slice(1))) return false;
      return !m[3] || (m[4] == null ? m[3] in this.dataset
                                    : this.dataset[m[3]] === m[4]);
    });
  }
  querySelectorAll(sel) { return [...this.walk()].filter((e) => e.matches(sel)); }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
  closest(sel) {
    for (let n = this; n; n = n.parentNode) if (n.matches(sel)) return n;
    return null;
  }
}

let completed = false;
process.on("beforeExit", () => {
  if (!completed) {
    console.error("test_web_group_plots: exited before the test finished");
    process.exit(1);
  }
});

// Collapsing the parent of a selected group, and Enter on a group row.
// The page's own setOpen, dropSubtree, parkPlots, restoreSelection,
// showGroupPlot, hideGroupPlot and onGroupKey run against the stand-in
// DOM; drawing and the stats queue are stubs.
function selectionTests() {
  const body = new El("body");
  const byId = {};
  const add = (parent, tag, props) => {
    const e = parent.appendChild(new El(tag, props));
    if (e.id) byId[e.id] = e;
    return e;
  };
  const home = add(body, "div", { id: "plotshome" });
  const plots = add(home, "div", { id: "plots", className: "plots" });
  for (const id of ["trace", "hist"]) add(plots, "canvas", { id });
  const gwrap = add(plots, "div", { id: "gwrap", hidden: true });
  add(gwrap, "div", { id: "gtip", hidden: true });
  const out = add(body, "div", { id: "out" });
  const tbody = add(add(out, "table"), "tbody");
  // M is a 2 x 2 matrix, open; its rows M[1] and M[2] are groups too,
  // and M[1] is open.
  const row = (data, kids = 2) => {
    const tr = add(tbody, "tr", { dataset: data, className: data.g ? "grp" : "" });
    const td = add(tr, "td");
    if (data.g) add(td, "span", { className: "tw" });
    for (let i = 1; i < kids; ++i) add(tr, "td");
    return tr;
  };
  const M = row({ g: "1", t: "0", d: "0" });
  const M1 = row({ g: "2", t: "0", d: "1" });
  row({ n: "M.1.1", t: "0", d: "2" });
  row({ n: "M.1.2", t: "0", d: "2" });
  const M2 = row({ g: "3", t: "0", d: "1" });
  const after = row({ n: "mu", t: "1", d: "0" });
  const node = (id, open) => ({ id, open, shown: 2, list: [{}, {}] });
  const TREE = { nodes: { 1: node(1, true), 2: node(2, true), 3: node(3, false) } };
  const fit = { tag: "fit" };
  const v = { root: out, fit, tree: TREE, fillGroup: null };
  const drawn = [];
  const sandbox = {
    $: (id) => byId[id] || null,
    document: { createElement: (tag) => new El(tag) },
    CSS: { escape: (s) => s },
    TREE, fit, views: [v], drawn,
  };
  const names = ["setOpen", "dropSubtree", "parkPlots", "restoreSelection",
                 "onTableClick", "onGroupKey", "groupRow", "leafRow",
                 "markRow", "plotRow", "showGroupPlot", "hideGroupPlot"];
  const ctx2 = vm.createContext(sandbox);
  vm.runInContext(`
let cmpMode = null, cmpSelName = null, singleMode = "nuts";
let singleSelName = null, singleSelGroup = null, groupView = null;
let groupSeq = 0;
function drawGroup(node) {
  drawn.push(node.id);
  groupView = { fit, tree: TREE };
  $("gwrap").hidden = false;
}
function setNote() {}
function pump() {}
function whenStats() {}
function refreshGroups() {}
function leavesOf() { return []; }
function insertRows() {}
function kidsHtml() { return []; }
function showPlots() { throw new Error("no leaf is selected here"); }
function sortBy() {}
` + names.map(extract).join("\n") + `
this.api = { ${names.join(", ")},
             state: () => ({ singleSelGroup, groupView }),
             setCmpMode: (m) => { cmpMode = m; } };`, ctx2);
  const P = ctx2.api;
  const key = (target, k) => {
    let prevented = false;
    P.onGroupKey(v, { key: k, target, preventDefault: () => { prevented = true; } });
    return prevented;
  };
  const plotRowUnder = (tr) => {
    const n = tr.nextElementSibling;
    return n && n.classList.contains("plotrow") && n.cells[0].children[0] === plots;
  };

  // Enter on M[1] selects it: its plot sits in a row right under it.
  assert.ok(key(M1, "Enter"));
  assert.equal(P.state().singleSelGroup, 2);
  assert.deepEqual(drawn, [2]);
  assert.ok(plotRowUnder(M1));
  assert.ok(M1.classList.contains("selected"));
  assert.equal(gwrap.hidden, false);
  assert.equal(TREE.nodes[2].open, true, "Enter does not toggle the group");

  // Closing M removes M[1]'s row. The plot goes back home, hidden, and
  // the selection is cleared rather than left showing above the table.
  assert.ok(key(M, "ArrowLeft"));
  assert.equal(TREE.nodes[1].open, false);
  assert.equal(plots.parentNode, home);
  assert.equal(gwrap.hidden, true, "no group plot shows above the table");
  assert.equal(P.state().singleSelGroup, null);
  assert.equal(P.state().groupView, null);
  assert.equal(out.querySelector("tr.plotrow"), null);
  assert.deepEqual(tbody.children, [M, after]);

  // Opening and closing the selected group itself keeps its plot under
  // its row: the plot row counts as one of its children, so it is parked
  // and put back.
  assert.ok(key(M, "Enter"));
  assert.ok(plotRowUnder(M));
  assert.equal(P.state().singleSelGroup, 1);
  assert.ok(key(M, "ArrowRight"));
  assert.equal(TREE.nodes[1].open, true);
  assert.ok(plotRowUnder(M));
  assert.ok(key(M, "ArrowLeft"));
  assert.equal(TREE.nodes[1].open, false);
  assert.ok(plotRowUnder(M));
  assert.equal(gwrap.hidden, false);
  assert.equal(P.state().singleSelGroup, 1);
  assert.deepEqual(drawn, [2, 1], "moved back, not drawn again");

  // Space opens and closes a group without touching the selection.
  assert.ok(key(M, " "));
  assert.equal(TREE.nodes[1].open, true);
  assert.ok(plotRowUnder(M));
  assert.ok(key(M, " "));
  assert.equal(TREE.nodes[1].open, false);
  assert.ok(plotRowUnder(M));
  assert.equal(P.state().singleSelGroup, 1);
  // A key that means nothing here is left alone.
  assert.ok(!key(M, "x"));

  // Enter again clears the selection and puts the plot back home.
  assert.ok(key(M, "Enter"));
  assert.equal(P.state().singleSelGroup, null);
  assert.equal(plots.parentNode, home);
  assert.equal(gwrap.hidden, true);
  assert.ok(!M.classList.contains("selected"));

  // With the mouse, the arrow opens and closes the group, and the rest of
  // its row selects it.
  const open0 = TREE.nodes[1].open;
  P.onTableClick(v, { target: M.querySelector(".tw") });
  assert.equal(TREE.nodes[1].open, !open0);
  assert.equal(P.state().singleSelGroup, null);
  P.onTableClick(v, { target: M.cells[0] });
  assert.equal(P.state().singleSelGroup, 1);
  assert.ok(plotRowUnder(M));
  assert.ok(key(M, "Enter"));
  assert.equal(P.state().singleSelGroup, null);

  // A comparison has no group plot: there Enter toggles the group.
  P.setCmpMode("both");
  const open1 = TREE.nodes[1].open;
  assert.ok(key(M, "Enter"));
  assert.equal(TREE.nodes[1].open, !open1);
  assert.equal(P.state().singleSelGroup, null);
  assert.deepEqual(drawn, [2, 1, 1]);
  void M2;
}

// The page's own drawGroup, showGroupPage and paintGroup, and its
// Previous and Next buttons, on a long vector and on a small matrix.
// Statistics come from a stub queue that runs each request on demand.
function pagingTests(GP) {
  const byId = {};
  for (const id of ["gwrap", "gtip", "gpager", "gpage", "gprev", "gnext",
                    "gplot", "gcap"])
    byId[id] = new El(id === "gplot" ? "canvas" : "div", { id, hidden: true });
  const fit = { tag: "fit" };
  const queued = [], painted = [];
  const stat = (m) => ({ mean: m, sd: 1, q5: m - 2, q25: m - 1, q50: m,
                         q75: m + 1, q95: m + 2, rhat: 1, ess: 400,
                         constant: false });
  const known = new Set();
  const sandbox = {
    $: (id) => byId[id], GP, fit, TREE: { tag: "tree" }, queued, painted,
    known, stat,
  };
  const names = ["drawGroup", "showGroupPage", "paintGroup"];
  const buttons = /\n(\$\("gprev"\)\.addEventListener[\s\S]*?\n\}\);\n\$\("gnext"\)[\s\S]*?\n\}\);)\n/
      .exec(script);
  assert.ok(buttons, "web/index.html has the Previous and Next handlers");
  const ctx3 = vm.createContext(sandbox);
  vm.runInContext(`
let groupSeq = 0, groupView = null;
function whenStats(f, names, done) { queued.push({ names, done }); }
function cachedStats(f, name) { return known.has(name) ? stat(1) : undefined; }
function colStats(f, name) { known.add(name); return stat(+name.split(".")[1] || 0); }
const measureIn = () => (s) => s.length * 6;
function repaintGroup() { painted.push(groupView.layout); }
` + names.map(extract).join("\n") + "\n" + buttons[1] + `
this.api = { ${names.join(", ")}, view: () => groupView };`, ctx3);
  const P = ctx3.api;
  const vec = (n) => ({
    label: "z", name: null, list: Array.from({ length: n }, (_, i) => (
        { name: `z.${i + 1}`, label: `z[${i + 1}]`, key: i + 1, idx: i, list: [] })) });
  const run = (k) => {
    const q = queued.splice(k, 1)[0];
    q.names.forEach((n) => known.add(n));
    q.done();
    return q.names;
  };

  // A vector of 303: the first page of 60, with only its stats asked for.
  P.drawGroup(vec(303));
  assert.equal(byId.gwrap.hidden, false);
  assert.equal(byId.gpager.hidden, false);
  assert.equal(byId.gpage.textContent, "Elements 1–60 of 303");
  assert.equal(byId.gprev.disabled, true);
  assert.equal(byId.gnext.disabled, false);
  assert.equal(byId.gplot.hidden, true, "hidden while the stats come in");
  assert.equal(queued.length, 1);
  assert.deepEqual(Array.from(queued[0].names),
                   Array.from({ length: 60 }, (_, i) => `z.${i + 1}`));
  // Next before page 1's stats are in: page 0's paint is now stale.
  byId.gnext.click();
  assert.equal(P.view().page, 1);
  assert.equal(byId.gpage.textContent, "Elements 61–120 of 303");
  assert.equal(byId.gprev.disabled, false);
  run(0);
  assert.equal(painted.length, 0, "a stale page does not paint");
  const p1 = run(0);
  assert.equal(p1[0], "z.61");
  assert.equal(p1.length, 60);
  assert.equal(painted.length, 1);
  const L1 = painted[0];
  assert.equal(L1.shown, 60);
  assert.equal(L1.rows[0].label, "z[61]");
  assert.equal(byId.gplot.hidden, false);
  assert.match(byId.gcap.textContent, /Each page has its own horizontal scale/);
  // Back to page 0: its stats are cached, so it paints at once.
  byId.gprev.click();
  assert.equal(queued.length, 0);
  assert.equal(painted.length, 2);
  assert.equal(painted[1].rows[0].label, "z[1]");
  // The last page holds the last 3, and Next stops there.
  for (let i = 0; i < 6; ++i) {
    byId.gnext.click();
    while (queued.length) run(0);
  }
  assert.equal(P.view().page, 5);
  assert.equal(byId.gpage.textContent, "Elements 301–303 of 303");
  assert.equal(byId.gnext.disabled, true);
  const last = painted[painted.length - 1];
  assert.deepEqual(last.rows.map((r) => r.label), ["z[301]", "z[302]", "z[303]"]);

  // A short vector has no pager.
  P.drawGroup(vec(5));
  while (queued.length) run(0);
  assert.equal(byId.gpager.hidden, true);
  assert.equal(painted[painted.length - 1].shown, 5);

  // A 1 x 3 matrix is a heatmap of all of its elements, with no pager.
  const m = { label: "m", name: null, list: [{ label: "m[1]", name: null,
    key: 1, idx: 0, list: [1, 2, 3].map((c) => (
        { name: `m.${c}`, label: `m[1,${c}]`, key: c, idx: c - 1, list: [] })) }] };
  P.drawGroup(m);
  while (queued.length) run(0);
  assert.equal(byId.gpager.hidden, true);
  const H = painted[painted.length - 1];
  assert.equal(H.kind, "heatmap");
  assert.deepEqual([H.R, H.C], [1, 3]);
  assert.deepEqual(Array.from(P.view().values), [1, 2, 3]);
}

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
  // Finite draws whose sum overflows still have a finite mean.
  const huge = colStats({ samples: 10, chains: [
    { h: new Float64Array(10).fill(1e308) },
    { h: new Float64Array(10).fill(1e308) }] }, "h");
  assert.ok(Math.abs(huge.mean - 1e308) <= 1e308 * 1e-14, String(huge.mean));
  assert.ok(huge.constant);
  const pm = colStats({ samples: 4, chains: [
    { h: Float64Array.from([1e308, 1e308, 1e308, 1e308]) },
    { h: Float64Array.from([-1e308, 1e308, -1e308, 1e308]) }] }, "h");
  assert.ok(Math.abs(pm.mean - 0.5e308) <= 1e308 * 1e-14, String(pm.mean));
  // Summing each draw divided by the count can itself round up to
  // Infinity; these are the cases that did so. The mean must be finite
  // and within the range of the draws.
  const M = Number.MAX_VALUE;
  assert.equal(ctx.api.meanOf(Float64Array.from([M, M, M])), M);
  const near = Float64Array.from({ length: 20 }, (_, i) => (
    i === 7 ? M - 2 ** 971 : M));
  const nm = ctx.api.meanOf(near);
  assert.ok(Number.isFinite(nm) && nm >= M - 2 ** 971 && nm <= M, String(nm));
  assert.equal(ctx.api.meanOf(Float64Array.from([-M, -M, -M])), -M);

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

  // A 1 x K or K x 1 matrix is still a matrix: a one-row or one-column
  // heatmap. So is a sparse subset with one row that occurs.
  const wide = (R, C) => {
    const out = [];
    for (let r = 1; r <= R; ++r)
      for (let c = 1; c <= C; ++c) out.push({ name: `m.${r}.${c}`, index: [r, c] });
    return out;
  };
  const one5 = GP.groupShape(wide(1, 5));
  assert.equal(one5.kind, "heatmap");
  assert.deepEqual([one5.rows.length, one5.cols.length], [1, 5]);
  assert.deepEqual(Array.from(one5.cell), [0, 1, 2, 3, 4]);
  const five1 = GP.groupShape(wide(5, 1));
  assert.equal(five1.kind, "heatmap");
  assert.deepEqual([five1.rows.length, five1.cols.length], [5, 1]);
  const T6 = buildTree(["r[2,3]", "r[2,700]", "r[2,9]"], 3);
  const r6 = GP.groupShape(GP.groupEntries(top(T6, "r")));
  assert.equal(r6.kind, "heatmap");
  assert.deepEqual(plain(r6.rows), [2]);
  assert.deepEqual(plain(r6.cols), [3, 9, 700]);
  assert.ok(Array.from(r6.cell).every((k) => k >= 0));
  // One that occurs in a single row and column is a 1 x 1 heatmap.
  assert.equal(GP.groupShape([{ name: "q", index: [4, 4] }]).kind, "heatmap");
  // A grid wider or taller than maxSide is a caterpillar plot in pages,
  // and its pages hold every element once; an empty group has nothing.
  assert.equal(GP.groupShape(wide(3, 100)).kind, "heatmap");
  assert.equal(GP.groupShape(wide(3, 4), 3).kind, "caterpillar");
  assert.equal(GP.groupShape([]).kind, "empty");
  const w3 = wide(3, 101);
  assert.equal(GP.groupShape(w3).kind, "caterpillar");
  const pages = GP.pageRange(w3.length, 0);
  assert.deepEqual([pages.pages, pages.from, pages.to], [6, 0, GP.CAT_PAGE]);
  const seen = [];
  for (let p = 0; p < pages.pages; ++p) {
    const r = GP.pageRange(w3.length, p);
    assert.equal(r.page, p);
    seen.push(...w3.slice(r.from, r.to).map((e) => e.name));
  }
  assert.deepEqual(seen, w3.map((e) => e.name), "every element on one page");
  assert.deepEqual(plain(GP.pageRange(w3.length, 99)),
                   { page: 5, pages: 6, from: 300, to: 303 }, "clamped");
  assert.deepEqual(plain(GP.pageRange(w3.length, -1)),
                   { page: 0, pages: 6, from: 0, to: 60 });
  assert.deepEqual(plain(GP.pageRange(0, 0)),
                   { page: 0, pages: 1, from: 0, to: 0 });

  // ---- ticks, numbers and ranges --------------------------------------------
  assert.deepEqual(GP.niceTicks(0, 1, 5), [0, 0.2, 0.4, 0.6, 0.8, 1]);
  assert.deepEqual(GP.niceTicks(-3.3, 7.1, 5), [-2, 0, 2, 4, 6]);
  assert.deepEqual(GP.niceTicks(0.1, 0.35, 5), [0.1, 0.15, 0.2, 0.25, 0.3, 0.35]);
  assert.deepEqual(GP.niceTicks(1, 1), []);
  assert.deepEqual(GP.niceTicks(NaN, 1), []);
  assert.deepEqual(GP.niceTicks(0, Infinity), []);
  // Adjacent doubles: the tick index is past 2^53, where adding one
  // leaves it unchanged. This used to loop forever.
  const tiny = (lo, hi) => {
    const t = GP.niceTicks(lo, hi, 5);
    assert.ok(t.length <= 32, `${lo}..${hi}: ${t.length} ticks`);
    for (let i = 0; i < t.length; ++i) {
      assert.ok(t[i] >= lo && t[i] <= hi, `${t[i]} in ${lo}..${hi}`);
      if (i) assert.ok(t[i] > t[i - 1], "strictly increasing");
    }
    return t;
  };
  assert.deepEqual(tiny(1, 1 + Number.EPSILON), [1]);
  tiny(1e15, 1e15 + 0.125);
  tiny(-5e-324, 5e-324);
  tiny(Number.MIN_VALUE, 2 * Number.MIN_VALUE);
  tiny(1e300, 1e300 * (1 + 4 * Number.EPSILON));
  // The widest finite range: its width overflows, its ticks do not.
  const all = tiny(-1e308, 1e308);
  assert.ok(all.length >= 3 && all.includes(0), String(all));
  assert.ok(tiny(0, 1e308).length >= 2);
  assert.ok(GP.niceTicks(0, 1, 1000).length <= 32);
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
  // Padding the widest finite values stays finite.
  const wd = GP.paddedDomain([-1e308, 1e308]);
  assert.deepEqual(wd, { lo: -1.1e308, hi: 1.1e308 });
  const md = GP.paddedDomain([-Number.MAX_VALUE, Number.MAX_VALUE]);
  assert.deepEqual(md, { lo: -Number.MAX_VALUE, hi: Number.MAX_VALUE });
  assert.equal(GP.paddedDomain([Number.MAX_VALUE]).hi, Number.MAX_VALUE);
  assert.equal(GP.fraction(0, -1e308, 1e308), 0.5);
  assert.equal(GP.fraction(1e308, -1e308, 1e308), 1);
  // Subnormal ranges: halving them would round to zero.
  assert.equal(GP.fraction(5e-324, 0, 5e-324), 1);
  assert.equal(GP.fraction(0, 0, 5e-324), 0);
  assert.equal(GP.scalePosition(GP.colorScale([0, 5e-324]), 5e-324), 1);
  assert.deepEqual(GP.colorAt(GP.colorScale([0, 5e-324]), 0, false),
                   [239, 246, 252]);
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
  // Many rows: one page at most, smaller rows, an axis at the bottom too.
  const many = Array.from({ length: 1000 },
                          (_, i) => ({ label: `z[${i + 1}]`, st: stat(i) }));
  const ml = GP.caterpillarLayout(many);
  assert.equal(ml.shown, GP.CAT_PAGE);
  assert.equal(ml.total, 1000);
  assert.equal(ml.rows.length, GP.CAT_PAGE);
  assert.equal(ml.rowH, 16);
  assert.ok(ml.bottomAxis);
  assert.ok(ml.hi > 60.6 && ml.hi < 70, "the range covers the rows that show");
  // The page's layout fits the canvas limits of iOS at every pixel
  // ratio: at most 4096 pixels a side and 16 million in all.
  const backing = (L, dpr) => {
    const s = GP.backingScale(L.width, L.height, dpr);
    return [Math.round(L.width * s), Math.round(L.height * s), s];
  };
  for (const dpr of [1, 2, 3]) {
    const [W, H, s] = backing(ml, dpr);
    assert.equal(s, dpr, "a page needs no smaller scale");
    assert.ok(W <= 4096 && H <= 4096 && W * H <= 16e6, `${W} x ${H} at ${dpr}`);
  }
  // A canvas that is too big for the screen's ratio gets a smaller one.
  for (const [w, h] of [[620, 4136], [620, 20000], [5000, 5000], [1, 1e6]]) {
    const s = GP.backingScale(w, h, 3);
    assert.ok(s > 0 && s <= 3);
    const W = Math.round(w * s), H = Math.round(h * s);
    assert.ok(W <= 4096 && H <= 4096 && W * H <= 16e6, `${w} x ${h}: ${W} x ${H}`);
  }
  assert.equal(GP.backingScale(620, 534, 2), 2);
  assert.equal(GP.backingScale(620, 534, 0), 1);
  // A large finite value sits inside a range around it, not on its edge.
  const big1 = GP.caterpillarLayout([{ label: "b", st: { ...stat(1e307, 0),
                                                         constant: true } }]);
  const mid = (big1.x0 + big1.x1) / 2;
  assert.ok(Math.abs(big1.X(1e307) - mid) < 1e-6, `${big1.X(1e307)} vs ${mid}`);
  assert.ok(big1.ticks.length > 0 && big1.ticks.every(Number.isFinite));
  // Values at both ends of the finite range: each lands at its own place.
  const ends = GP.caterpillarLayout([
    { label: "lo", st: { ...stat(-1e308, 0), constant: true } },
    { label: "hi", st: { ...stat(1e308, 0), constant: true } }]);
  assert.ok(Number.isFinite(ends.lo) && Number.isFinite(ends.hi));
  assert.ok(ends.X(-1e308) > ends.x0 && ends.X(-1e308) < mid);
  assert.ok(ends.X(1e308) < ends.x1 && ends.X(1e308) > mid);
  assert.ok(Math.abs(ends.X(0) - mid) < 1e-6);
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
  // The widest finite range: its ends and its middle keep their colors.
  const wide2 = GP.colorScale([-1e308, 1e308]);
  assert.deepEqual(wide2, { kind: "diverging", lo: -1e308, hi: 1e308,
                            reversed: false });
  assert.equal(GP.scalePosition(wide2, -1e308), 0);
  assert.equal(GP.scalePosition(wide2, 0), 0.5);
  assert.equal(GP.scalePosition(wide2, 1e308), 1);
  assert.deepEqual(GP.colorAt(wide2, -1e308, false), [33, 102, 172]);
  assert.deepEqual(GP.colorAt(wide2, 1e308, false), [178, 24, 43]);
  const one307 = GP.colorScale([1e307]);
  assert.equal(GP.scalePosition(one307, 1e307), 0.5);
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
  // A 1 x 2 heatmap of the widest finite means: every cell and every
  // step of the legend gets a color, with no NaN in between.
  const g5 = recorder();
  const s12 = GP.groupShape(wide(1, 2));
  GP.drawHeatmap(g5, GP.heatmapLayout(s12), wide2, [-1e308, 1e308], theme);
  const fills = g5.calls.filter((c) => c[0] === "fillRect").length;
  assert.equal(fills, 2 + 64, "two cells and 64 legend steps");
  assert.ok(texts(g5).includes("1.0e+308") && texts(g5).includes("-1.0e+308"));
  // The legend's colors run from red at the top to blue at the bottom.
  const legend = [];
  const g6 = new Proxy({}, {
    get: (t, k) => (k in t ? t[k] : () => {}),
    set: (t, k, v) => {
      if (k === "fillStyle" && /^rgb/.test(v)) legend.push(v);
      t[k] = v; return true;
    },
  });
  GP.drawHeatmap(g6, GP.heatmapLayout(s12), wide2, [NaN, NaN], theme);
  assert.equal(legend.length, 64);
  assert.ok(legend.every((c) => !/NaN/.test(c)), legend.join(" "));
  assert.notEqual(legend[0], legend[63]);

  // ---- selection and the keyboard, on a stand-in DOM ------------------------
  selectionTests();
  pagingTests(GP);

  completed = true;
  console.log("test_web_group_plots: ok");
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
