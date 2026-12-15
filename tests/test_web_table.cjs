// The demo page's results table: how sorting orders the parameter tree
// and how the filter matches and counts, and how a NUTS-and-Pathfinder
// run ends when one of its jobs fails. The functions come out of the
// page's own module script by name, so this checks the code that ships,
// with no browser and no wasm build.
//
//   node tests/test_web_table.cjs [web/index.html]
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const page = fs.readFileSync(
    path.resolve(process.argv[2] || path.join(__dirname, "../web/index.html")),
    "utf8");
const script = /<script type="module">\n([\s\S]*?)\n<\/script>/.exec(page)[1];

// A top-level function runs to the first line that is a lone "}"; a
// top-level const runs to its first line that ends in ";".
function extract(name) {
  const lines = script.split("\n");
  const fn = lines.findIndex((l) => l.startsWith(`function ${name}(`) ||
      l.startsWith(`async function ${name}(`));
  const k = fn >= 0 ? fn
      : lines.findIndex((l) => l.startsWith(`const ${name} =`));
  assert.ok(k >= 0, `web/index.html has no top-level ${name}`);
  const end = lines.findIndex((l, i) => i >= k &&
      (fn >= 0 ? l === "}" : l.endsWith(";")));
  return lines.slice(k, end + 1).join("\n");
}
const names = ["parseName", "partialLabel", "buildTree", "sortCompare",
               "sortTree", "groupWorst", "leavesOf", "statValue",
               "groupStats", "sortValue", "matchesFilter", "filterCount"];
// The fit is a plain map from column name to statistics here.
const ctx = vm.createContext({ colStats: (f, name) => f[name],
                               cachedStats: (f, name) => f[name] });
vm.runInContext(names.map(extract).join("\n") +
                `\nthis.api = { ${names.join(", ")} };`, ctx);
const { buildTree, sortCompare, sortTree, statValue, groupStats, sortValue,
        matchesFilter, filterCount } = ctx.api;

// NaN goes last in both directions.
const sorted = (xs, dir) => [...xs].sort((a, b) => sortCompare(a, b, dir));
assert.deepEqual(sorted([2, NaN, 1, 3], 1), [1, 2, 3, NaN]);
assert.deepEqual(sorted([2, NaN, 1, 3], -1), [3, 2, 1, NaN]);

const cols = ["mu", "tau", "theta.1", "theta.2", "theta.3", "sigma", "y_rep.1",
              "y_rep.2"];
const fit = {
  mu: { mean: 4.1, rhat: 1.000, ess: 900 },
  tau: { mean: 3.0, rhat: NaN, ess: NaN },  // a constant column
  "theta.1": { mean: 6.0, rhat: 1.002, ess: 400 },
  "theta.2": { mean: -1.0, rhat: 1.050, ess: 80 },
  "theta.3": { mean: 2.0, rhat: 1.010, ess: 250 },
  sigma: { mean: 1.0, rhat: 1.030, ess: Infinity },  // not finite: missing
  "y_rep.1": { mean: 0.5, rhat: 1.001, ess: 700 },
  "y_rep.2": { mean: 0.7, rhat: 1.200, ess: 50 },
};
const T = buildTree(cols, 6);
// Arrays made inside the context have its own Array prototype; copy them
// out so that deepEqual compares only their contents.
const tops = (s) => Array.from(T.sec[s].list, (n) => n.label);
const theta = T.sec[0].list.find((n) => n.label === "theta");
const kids = (n) => Array.from(n.list, (k) => k.name);
const by = (key) => sortValue(T, fit, key);
const declared = Array.from(T.order);
assert.deepEqual(declared, cols);

// R-hat from high to low: theta holds the worst R-hat, so it leads, and
// theta.2 heads its elements; the constant tau has none and goes last.
sortTree(T, by("rhat"), -1);
assert.deepEqual(tops(0), ["theta", "sigma", "mu", "tau"]);
assert.deepEqual(kids(theta), ["theta.2", "theta.3", "theta.1"]);
assert.deepEqual(Array.from(theta.list, (k) => k.idx), [0, 1, 2]);
assert.deepEqual(tops(1), ["y_rep"]);
assert.deepEqual(kids(T.sec[1].list[0]), ["y_rep.2", "y_rep.1"]);
// The arrow keys walk the new order.
assert.deepEqual(Array.from(T.order), ["theta.2", "theta.3", "theta.1", "sigma", "mu",
                           "tau", "y_rep.2", "y_rep.1"]);

// R-hat from low to high: a group row shows its worst R-hat (1.050 for
// theta), so it sorts by that in this direction too. Its best element
// (1.002) would put it above sigma (1.030), out of order with the value
// on its row.
sortTree(T, by("rhat"), 1);
assert.deepEqual(tops(0), ["mu", "sigma", "theta", "tau"]);
assert.deepEqual(kids(theta), ["theta.1", "theta.3", "theta.2"]);

// ESS from low to high: the infinite ESS of sigma counts as missing.
sortTree(T, by("ess"), 1);
assert.deepEqual(tops(0), ["theta", "mu", "tau", "sigma"]);
assert.deepEqual(kids(theta), ["theta.2", "theta.3", "theta.1"]);
// From high to low a group still sorts by its smallest ESS, as shown.
fit.mu.ess = 300;
sortTree(T, by("ess"), -1);
assert.deepEqual(tops(0), ["mu", "theta", "tau", "sigma"]);
fit.mu.ess = 900;

// Mean from low to high, with a group placed by its smallest element.
sortTree(T, by("mean"), 1);
assert.deepEqual(tops(0), ["theta", "sigma", "tau", "mu"]);
assert.deepEqual(kids(theta), ["theta.2", "theta.3", "theta.1"]);

// The parameter column sorts names alphabetically and indices by number,
// in either direction; no key puts back the order of the model.
sortTree(T, by("name"), 1);
assert.deepEqual(tops(0), ["mu", "sigma", "tau", "theta"]);
assert.deepEqual(kids(theta), ["theta.1", "theta.2", "theta.3"]);
sortTree(T, by("name"), -1);
assert.deepEqual(tops(0), ["theta", "tau", "sigma", "mu"]);
assert.deepEqual(kids(theta), ["theta.3", "theta.2", "theta.1"]);
sortTree(T, by(null), 1);
assert.deepEqual(Array.from(T.order), declared);
assert.ok(T.nodes.every((n) => !n.parent || n.idx === n.ord));

// A name that is both a column and the prefix of others keeps its own row
// first in the model's order, and sorts with its elements otherwise.
const U = buildTree(["x", "x.1", "x.2"], 3);
const ux = U.sec[0].list[0];
assert.deepEqual(kids(ux), ["x", "x.1", "x.2"]);
sortTree(U, sortValue(U, { x: { sd: 5 }, "x.1": { sd: 9 },
                          "x.2": { sd: 1 } }, "sd"), -1);
assert.deepEqual(kids(ux), ["x.1", "x", "x.2"]);
// Names compare with their numbers as numbers: x2 before x10.
const V = buildTree(["x10", "x2", "b"], 3);
sortTree(V, sortValue(V, {}, "name"), 1);
assert.deepEqual(Array.from(V.order), ["b", "x2", "x10"]);

// A group's row and its place in the order come from the same R-hat. One
// element with an infinite R-hat makes the group's R-hat infinite: the
// row shows a dash, and the group sorts as missing, not by the finite
// R-hat of its other element.
const W = buildTree(["a", "z.1", "z.2"], 3);
const wfit = { a: { rhat: 1.0, ess: 500 },
               "z.1": { rhat: Infinity, ess: 300 },
               "z.2": { rhat: 1.02, ess: 200 } };
const z = W.sec[0].list.find((n) => n.label === "z");
for (const dir of [1, -1]) {
  sortTree(W, sortValue(W, wfit, "rhat"), dir);
  assert.deepEqual(Array.from(W.sec[0].list, (n) => n.label), ["a", "z"]);
}
const gs = groupStats(wfit, z);
assert.equal(gs.rhat, Infinity);
assert.ok(!Number.isFinite(gs.rhat), "the row shows a dash");
assert.equal(gs.ess, 200);
assert.ok(Number.isNaN(statValue(wfit, z, "rhat")));
assert.equal(statValue(wfit, z, "ess"), 200);
// A constant element (NaN) does not count, and neither does a group made
// only of them.
const cfit = { a: { rhat: 1.0 }, "z.1": { rhat: NaN, constant: true },
               "z.2": { rhat: 1.02 } };
assert.equal(statValue(cfit, z, "rhat"), 1.02);
assert.equal(groupStats(cfit, z).rhat, 1.02);
cfit["z.2"] = { rhat: NaN, constant: true };
assert.ok(Number.isNaN(statValue(cfit, z, "rhat")));
assert.equal(groupStats(cfit, z).varying, 0);

// The filter ignores case, and the count reads naturally.
assert.ok(matchesFilter("theta", ""));
assert.ok(matchesFilter("Theta_raw", "ta_r"));
assert.ok(!matchesFilter("theta", "sig"));
assert.equal(filterCount(2, 5), "2 of 5 variables");
assert.equal(filterCount(1, 1), "1 of 1 variable");
assert.equal(filterCount(0, 5), "no variable matches");

// runNutsPathfinder: a NUTS chain that fails while Pathfinder still runs
// ends the run at once. The run's promise rejects, the elapsed-time clock
// stops, and the caller's abort reaches Pathfinder and the other chains.
// A Pathfinder result that arrives after that draws nothing.
function nutsPathfinderContext({ pathfinderIgnoresAbort = false } = {}) {
  const el = new Proxy({}, {
    get: (t, k) => (k in t ? t[k] : k === "querySelector" ? () => el
                    : typeof k === "string" ? () => {} : undefined),
    set: (t, k, x) => { t[k] = x; return true; },
  });
  const c = {
    timers: new Set(), nextTimer: 1, cleared: [], jobs: [], drawn: 0,
    document: { createElement: () => el }, $: () => el, performance: {
      now: () => 0 },
    setInterval() { const id = c.nextTimer++; c.timers.add(id); return id; },
    clearInterval(id) { c.cleared.push(id); c.timers.delete(id); },
    cmpCol: () => el, pfCol: () => el, throttled: (fn) => fn,
    newLive: () => ({ drawn: [], warm: [], path: [[]] }),
    liveHandler: () => () => {},
    // A job settles only when the test says so, or rejects when its
    // signal aborts, as a cancelled worker call does. With
    // pathfinderIgnoresAbort, Pathfinder's job ignores the abort.
    sample(o) {
      const job = { sampler: o.sampler, seed: o.seed, settled: false };
      job.promise = new Promise((resolve, reject) => {
        job.resolve = (r) => { job.settled = true; resolve(r); };
        job.reject = (e) => { job.settled = true; reject(e); };
        if (pathfinderIgnoresAbort && o.sampler === "pathfinder") return;
        o.signal.addEventListener("abort", () => job.reject(
            Object.assign(new Error("aborted"), { name: "AbortError" })));
      });
      c.jobs.push(job);
      return job.promise;
    },
    buildTree: () => ({ leaf: new Set(["x"]), order: ["x"] }),
    resultSectionStart: () => 1, filterBox: () => null,
    makeView: () => { ++c.drawn; }, revealName() {}, drawPath() {},
    pfPaint() {}, liveTrace() {}, showDiagnostics() {}, minEssLater() {},
    completedFit: async () => ({}),
    cmpMode: null, pfView: null, TREE: null, cmpSelName: null,
    cmpFits: null, SAMPLER_LABEL: { nuts: "NUTS" },
  };
  vm.createContext(c);
  vm.runInContext(["msText", "khatClass", "runNutsPathfinder"].map(extract)
                      .join("\n") + "\nthis.run = runNutsPathfinder;", c);
  return c;
}
// The way the page calls it: the caller aborts the run in its finally.
function startRun(c) {
  const ctl = new AbortController();
  const opts = { warmup: 10, samples: 10, signal: ctl.signal };
  const p = (async () => {
    try {
      await c.run(opts, 2, 1, { ms: { stanc: 0 } }, 0);
    } finally {
      ctl.abort();
    }
  })();
  return { ctl, p };
}
const pfResult = { names: ["x"], samples: 1,
                   generatedStart: 1, columns: {},
                   pathfinder: { elapsedMs: 5, khat: 0.2, selectedElbo: -1,
                                 selectedIter: 3 } };
const nutsResult = { ms: { lower: 1, sample: 2 } };
const tick = () => new Promise((r) => setTimeout(r, 0));
const state = (p) => Promise.race([
  p.then(() => "resolved", () => "rejected"),
  tick().then(() => "pending"),
]);

let completed = false;
process.on("beforeExit", () => {
  if (!completed) {
    console.error("test_web_table: exited before the test finished");
    process.exit(1);
  }
});
(async () => {
  {
    const c = nutsPathfinderContext();
    const { ctl, p } = startRun(c);
    p.catch(() => {});
    assert.deepEqual(c.jobs.map((j) => j.sampler),
                     ["pathfinder", "nuts", "nuts"]);
    assert.equal(c.timers.size, 1);
    const [clock] = c.timers;
    c.jobs[1].reject(new Error("chain 1 failed"));
    assert.equal(await state(p), "rejected");
    await assert.rejects(p, /chain 1 failed/);
    assert.ok(ctl.signal.aborted, "the caller aborts the other jobs");
    assert.ok(c.jobs.every((j) => j.settled),
              "Pathfinder and the other chain are cancelled");
    assert.ok(c.cleared.includes(clock), "the clock stops");
    assert.equal(c.timers.size, 0);
    assert.equal(c.drawn, 0, "Pathfinder drew nothing");
  }
  {
    // A Pathfinder reply that was already on its way when the run ended
    // still arrives, and draws nothing.
    const c = nutsPathfinderContext({ pathfinderIgnoresAbort: true });
    const { p } = startRun(c);
    p.catch(() => {});
    c.jobs[2].reject(new Error("chain 2 failed"));
    await assert.rejects(p, /chain 2 failed/);
    assert.ok(!c.jobs[0].settled);
    c.jobs[0].resolve(pfResult);
    await tick();
    assert.equal(c.drawn, 0);
    assert.equal(c.timers.size, 0);
  }
  {
    // A run that succeeds draws Pathfinder as soon as it lands, while the
    // chains still run, and then finishes with the chains.
    const c = nutsPathfinderContext();
    const { ctl, p } = startRun(c);
    c.jobs[0].resolve(pfResult);
    assert.equal(await state(p), "pending");
    assert.equal(c.drawn, 1);
    assert.equal(c.timers.size, 1, "the clock runs until NUTS is done");
    c.jobs[1].resolve(nutsResult);
    c.jobs[2].resolve(nutsResult);
    await p;
    assert.equal(c.drawn, 1);
    assert.equal(c.timers.size, 0);
    assert.ok(ctl.signal.aborted);
    assert.ok(c.cmpFits && c.cmpFits.pathfinder, "both fits are kept");
  }
  completed = true;
  console.log("test_web_table: ok");
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
