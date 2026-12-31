// Run the public JS API and actual worker against WASM, with a minimal Node
// Worker adapter. No sampler/diagnostic mocks: this checks transfers, packing,
// chain aggregation, parameter attribution, and unavailable-data handling,
// chain ids against the C API, and runs on a kept model against fresh ones.
// node tests/test_worker_diagnostics.cjs stanli.js stanli-compiler.js [index.mjs]
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const { fileURLToPath, pathToFileURL } = require("node:url");
const createStanli = require(path.resolve(process.argv[2]));
const compiler = require(path.resolve(process.argv[3]));

globalThis.Worker = class {
  constructor(url) {
    const context = vm.createContext({
      performance, onmessage: null,
      importScripts: (asset) => {
        if (asset === "stanli.js") context.createStanli = createStanli;
        else if (asset === "stanli-compiler.js") Object.assign(context, compiler);
        else throw new Error("Unexpected worker asset: " + asset);
      },
      postMessage: (message, transfer = []) => {
        const data = structuredClone(message, { transfer });
        queueMicrotask(() => this.onmessage?.({ data }));
      },
    });
    vm.runInContext(fs.readFileSync(fileURLToPath(url), "utf8"), context);
    this.context = context;
  }
  postMessage(message) {
    this.context.onmessage({ data: structuredClone(message) }).catch((error) => {
      this.onerror?.(error);
    });
  }
  terminate() {}
};

// Byte offsets of a C struct's fields, from the runtime's layout table.
function structLayout(M, type) {
  const entries = M._stanli_field_layouts();
  const fields = {};
  let size = 0;
  for (let i = 0; i < Number(M._stanli_n_field_layouts()); ++i) {
    const e = new Uint32Array(M.HEAPF64.buffer, entries + 20 * i, 5);
    if (M.UTF8ToString(e[0]) !== type) continue;
    fields[M.UTF8ToString(e[1])] = e[2];
    size = e[4];
  }
  return { fields, size };
}

// Draws from the C API called directly, without the worker: one chain with
// the given (seed, chainId), as output rows, draw-major.
function nativeDraws(M, mir, dataJson, sampler, seed, chainId, warmup,
                     samples) {
  // Every block is freed in the finally, whatever assertion fails first.
  const blocks = [];
  const malloc = (bytes) => {
    const p = M._malloc(bytes);
    blocks.push(p);
    return p;
  };
  const cstr = (s) => {
    const p = M.stringToNewUTF8(s);
    blocks.push(p);
    return p;
  };
  let model = 0;
  try {
    const err = malloc(4096);
    const mo = structLayout(M, "stanli_model_opts");
    const modelOpts = malloc(mo.size);
    M._stanli_model_opts_init(modelOpts);
    new Uint32Array(M.HEAPF64.buffer, modelOpts + mo.fields.seed, 1)[0] = seed;
    model = M._stanli_model_new_with_opts(cstr(mir), cstr(dataJson), modelOpts,
                                          err, 4096);
    assert(model, M.UTF8ToString(err));
    const n = Number(M._stanli_n_unconstrained(model));
    const width = Number(M._stanli_n_output_columns(model));
    const rows = malloc(8 * samples * width);
    if (sampler === "nuts") {
      const so = structLayout(M, "stanli_sample_opts");
      const sm = structLayout(M, "stanli_metric_opts");
      const opts = malloc(so.size);
      const metric = malloc(sm.size);
      M._stanli_sample_opts_init(opts);
      M._stanli_metric_opts_init(metric);
      const i32 = (f, v) => {
        new Int32Array(M.HEAPF64.buffer, opts + so.fields[f], 1)[0] = v;
      };
      i32("seed", seed);
      i32("chains", 1);
      i32("chain_id", chainId);
      i32("warmup", warmup);
      i32("samples", samples);
      assert.equal(M._stanli_sample(
          model, opts, metric, 0, 0, 0, rows, 0, 0, err, 4096), 0,
          M.UTF8ToString(err));
    } else {
      const wo = structLayout(M, "stanli_walnuts_opts");
      const wOpts = malloc(wo.size);
      M._stanli_walnuts_opts_init(wOpts);
      new Uint32Array(M.HEAPF64.buffer, wOpts + wo.fields.seed, 1)[0] = seed;
      new Int32Array(M.HEAPF64.buffer, wOpts + wo.fields.chain_id, 1)[0] = chainId;
      new Int32Array(M.HEAPF64.buffer, wOpts + wo.fields.warmup, 1)[0] = warmup;
      new Int32Array(M.HEAPF64.buffer, wOpts + wo.fields.samples, 1)[0] = samples;
      new Float64Array(M.HEAPF64.buffer, wOpts + wo.fields.max_error, 1)[0] = 0;
      new Float64Array(M.HEAPF64.buffer, wOpts + wo.fields.init_radius, 1)[0] = 2;
      const draws = malloc(8 * samples * n);
      assert.equal(M._stanli_sample_walnuts(
          model, wOpts, draws, 0, 0, 0, 0, err, 4096), 0, M.UTF8ToString(err));
      for (let s = 0; s < samples; ++s)
        assert.equal(M._stanli_constrain(model, draws + 8 * s * n,
                                         rows + 8 * s * width), 0);
    }
    const out = M.HEAPF64.slice(rows / 8, rows / 8 + samples * width);
    return { out, width };
  } finally {
    if (model) M._stanli_model_free(model);
    for (const p of blocks) M._free(p);
  }
}

// Chains of one run share a seed and differ by chain id, as in CmdStan,
// Python and R. Transformed data that draws from an RNG is drawn from the
// seed alone, so every chain of the run sees the same value. The chain id
// gives each chain its own sampler stream, and the worker's draws for a
// (seed, chain id) are the C API's own.
async function checkChainIds(compile, sample, regression, regressionData) {
  const td = (await compile({ code: `
    transformed data { real mu = normal_rng(0, 10); }
    parameters { real x; }
    model { x ~ normal(mu, 1); }
    generated quantities { real mu_out = mu; }` })).mir;
  const run = (opts) => sample({ mir: td, warmup: 100, samples: 50, ...opts });
  const [c1, c2, other] = await Promise.all([
    run({ seed: 11, chainId: 1 }), run({ seed: 11, chainId: 2 }),
    run({ seed: 12, chainId: 1 })]);
  assert.equal(c1.columns.mu_out[0], c2.columns.mu_out[0],
               "chains of one seed share transformed data");
  assert(c1.columns.mu_out.every((v) => v === c1.columns.mu_out[0]));
  assert.notEqual(c1.columns.mu_out[0], other.columns.mu_out[0],
                  "another seed draws other transformed data");
  assert.notDeepEqual(Array.from(c1.columns.x), Array.from(c2.columns.x),
                      "chain ids give each chain its own stream");
  // chainId 1 is the default.
  const omitted = await run({ seed: 11 });
  assert.deepEqual(Array.from(omitted.columns.x), Array.from(c1.columns.x));

  const { mir } = await compile({ code: regression });
  const dataJson = JSON.stringify(regressionData);
  const M = await createStanli();
  for (const sampler of ["nuts", "walnuts"])
    for (const chainId of [1, 2, 7]) {
      const fit = await sample({ mir, data: regressionData, seed: 5, chainId,
                                 sampler, warmup: 150, samples: 40 });
      const { out, width } = nativeDraws(M, mir, dataJson, sampler, 5,
                                         chainId, 150, 40);
      assert.equal(width, fit.names.length);
      fit.names.forEach((name, j) => {
        for (let s = 0; s < 40; ++s)
          assert(Object.is(fit.columns[name][s], out[s * width + j]),
                 `${sampler} chain ${chainId} ${name}[${s}] differs from ` +
                 "the C API");
      });
    }
  // Pathfinder takes the chain id too: another id is another path.
  const [p1, p2] = await Promise.all([1, 2].map((chainId) => sample({
    mir, data: regressionData, seed: 5, chainId, sampler: "pathfinder",
    samples: 20 })));
  assert.notDeepEqual(Array.from(p1.columns.a), Array.from(p2.columns.a));
}

// A worker keeps the model of its last run for the next run with the same
// MIR and data. A run on the kept model must give the same draws, bit for
// bit, as the same run on a fresh worker, whatever ran on the model
// before: every sampler, live or not, with generated quantities and with
// transformed data drawn from an RNG.
async function checkModelReuse(compile, sample, configure, dispose) {
  const code = {
    gq: `parameters { real x; real<lower=0> s; }
         model { x ~ normal(0, s); s ~ exponential(1); }
         generated quantities { real z = normal_rng(x, s); }`,
    td: `transformed data { real mu = normal_rng(0, 10); }
         parameters { real x; }
         model { x ~ normal(mu, 1); }
         generated quantities { real mu_out = mu; }`,
  };
  const mir = {};
  for (const k in code) mir[k] = (await compile({ code: code[k] })).mir;
  const runs = [
    ["gq", { sampler: "nuts", seed: 3 }],
    ["gq", { sampler: "walnuts", seed: 4, chainId: 2 }],
    ["gq", { sampler: "pathfinder", seed: 5, samples: 30 }],
    ["gq", { sampler: "nuts", seed: 3, chainId: 3, onLive: () => {} }],
    ["gq", { sampler: "nuts", seed: 6, pathfinderInit: {} }],
    ["gq", { sampler: "walnuts", seed: 4, chainId: 2, onLive: () => {} }],
    ["gq", { sampler: "nuts", seed: 3 }],
    ["td", { sampler: "nuts", seed: 11 }],
    ["td", { sampler: "nuts", seed: 11, chainId: 2 }],
    ["td", { sampler: "walnuts", seed: 12 }],
    ["td", { sampler: "nuts", seed: 11 }],
  ];
  const go = ([k, o]) => sample({ mir: mir[k], warmup: 100, samples: 40, ...o });
  const same = (a, b, what) => {
    assert.deepEqual(a.names, b.names, what);
    for (const name of a.names)
      assert(a.columns[name].every((v, i) => Object.is(v, b.columns[name][i])),
             what + ": " + name);
    assert.deepEqual(a.samplerStats, b.samplerStats, what);
  };
  // Each reference run gets a fresh worker.
  const fresh = [];
  for (const r of runs) {
    dispose();
    fresh.push(await go(r));
  }
  dispose();
  configure({ maxWorkers: 1 });
  const lowered = [];
  for (const [i, [k, o]] of runs.entries()) {
    const status = [];
    const fit = await go([k, { ...o, onProgress: (m) => status.push(m) }]);
    same(fit, fresh[i], "run " + i + " on one worker");
    const built = status.some((m) => /lowering/.test(m));
    lowered.push(built);
    if (!built) assert.equal(fit.ms.lower, 0, "run " + i);
  }
  // Only a new model is lowered: the first gq run, the first td run, and
  // the td run with another seed and the one after it.
  assert.deepEqual(lowered, [true, false, false, false, false, false, false,
                             true, false, true, true]);
  configure({ maxWorkers: null });
  dispose();
}

(async () => {
  const wrapper = path.resolve(process.argv[4] || "js/index.mjs");
  const { compile, sample, diagnose, diagnoseReport, configure, dispose } =
      await import(pathToFileURL(wrapper));
  const { mir } = await compile({ code: `
    parameters { real x; real y; }
    model { x ~ normal(0, 1); y ~ normal(10, 2); }` });
  const live = [];
  const fits = await Promise.all([1, 2, 3, 4].map((chainId) => sample({
    mir, seed: 1, chainId, warmup: 500, samples: 1000,
    onLive: chainId === 1 ? (message) => live.push(message) : undefined,
  })));
  for (const fit of fits) {
    assert.equal(fit.sampler, "nuts");
    assert.equal(fit.generatedStart, 2);
    assert.equal(fit.maxDepth, 10);
    assert.equal(fit.samplerStats.length, 7000);
    assert(fit.samplerStats.every(Number.isFinite));
  }
  assert(live.some((m) => m.liveMeta));
  assert(live.some((m) => m.live?.phase === "warmup"));
  const rows = live.filter((m) => m.live?.rows).flatMap((m) =>
    Array.from(new Float64Array(m.live.rows)));
  for (let s = 0; s < fits[0].samples; ++s)
    fits[0].names.forEach((name, j) =>
      assert.equal(rows[s * fits[0].names.length + j], fits[0].columns[name][s]));

  const saved = structuredClone(fits);
  const text = await diagnose(fits);
  assert.match(text, /No divergent transitions/);
  assert.match(text, /No transitions saturated the maximum treedepth of 10/);
  assert.match(text, /E-BFMI is above 0.3 in every chain/);
  assert.match(text, /R-hat is below 1.01/);
  assert.match(text, /Bulk ESS is at least 100 per chain/);
  assert.match(text, /Tail ESS is at least 100 per chain/);
  assert.match(text, /No problems detected/);
  assert.deepEqual(await diagnoseReport(fits), { text, failed: 0, unavailable: 0 });
  assert.deepEqual(fits, saved, "diagnosis must not detach or mutate fit data");

  // Failures in different chains/columns catch transpose errors and ensure
  // warnings count all chains, not just the first or last completed worker.
  const bad = structuredClone(fits);
  for (let c = 0; c < bad.length; ++c)
    for (let s = 0; s < bad[c].samples; ++s) {
      bad[c].columns.y[s] += c * 100;
      bad[c].samplerStats[s * 7 + 6] = s;
    }
  bad[0].samplerStats[5] = 1;
  bad[2].samplerStats[5] = 1;
  bad[3].samplerStats[12] = 1;
  bad[1].samplerStats[3] = 10;
  bad[3].samplerStats[10] = 11;
  const warning = await diagnose(bad);
  assert.match(warning, /3 of 4000 transitions .* diverged/);
  assert.match(warning, /2 of 4000 transitions saturated the maximum treedepth of 10/);
  assert.match(warning, /E-BFMI is below 0.3 in 4 of 4 chains/);
  assert.match(warning, /R-hat reaches .* \(y\)/);
  assert.match(warning, /Bulk ESS falls to .* \(y\)/);
  assert.match(warning, /Tail ESS falls to .* \(y\)/);
  assert.doesNotMatch(warning, /No problems detected/);
  assert.match(warning, /6 diagnostic checks failed/);
  assert.equal((await diagnoseReport(bad)).failed, 6);

  const short = { ...fits[0], samples: 1,
    columns: { x: Float64Array.of(1), y: Float64Array.of(2) },
    samplerStats: fits[0].samplerStats.slice(0, 7) };
  const incomplete = await diagnose(short);
  assert.match(incomplete, /E-BFMI is unavailable/);
  assert.match(incomplete, /R-hat is unavailable/);
  assert.doesNotMatch(incomplete, /No problems detected/);
  const shortReport = await diagnoseReport(short);
  assert.equal(shortReport.failed, 0);
  assert.ok(shortReport.unavailable > 0);

  for (const invalid of [[], [fits[0], short],
    [{ ...fits[0], samplerStats: null }],
    [{ ...fits[0], names: ["missing"] }],
    [{ ...fits[0], sampler: "walnuts" }],
    [{ ...fits[0], sampler: "pathfinder" }]])
    await assert.rejects(diagnose(invalid), /diagnose requires/);

  for (const sampler of ["walnuts", "pathfinder"]) {
    const fit = await sample({ mir, sampler, warmup: 100, samples: 100 });
    assert.equal(fit.sampler, sampler);
    assert.equal(fit.samplerStats, null);
    assert.equal(fit.maxDepth, null, sampler + " has no treedepth");
    await assert.rejects(diagnose(fit), /diagnose requires/);
  }
  const gq = await sample({ code: `
    parameters { real x; }
    model { x ~ normal(0, 1); }
    generated quantities { real doubled = 2 * x; }`,
    warmup: 100, samples: 100 });
  assert.equal(gq.generatedStart, 1);
  assert.equal(gq.names.length, 2);
  assert.deepEqual(gq.columns.doubled, gq.columns.x.map((x) => 2 * x));
  assert.match(await diagnose(gq), /treedepth of 10/);

  const regression = `
    data { int<lower=0> N; vector[N] x; vector[N] y; }
    parameters { real a; real b; real<lower=0> sigma; }
    model { y ~ normal(a + b * x, sigma); }`;
  const regressionData = { N: 4, x: [1, 2, 3, 4], y: [1.1, 1.9, 3.2, 3.9] };
  const base = { data: regressionData, warmup: 200, samples: 200, seed: 5 };
  const plain = await compile({ code: regression });
  const unset = await sample({ ...base, mir: plain.mir });
  assert(unset.samplerStats.every(Number.isFinite));
  for (const name of unset.names) assert(unset.columns[name].every(Number.isFinite));

  await checkChainIds(compile, sample, regression, regressionData);
  await checkModelReuse(compile, sample, configure, dispose);

  // Worker-side diagnose validation must reject malformed direct payloads
  // before writing into WASM memory.
  {
    const w = new Worker(pathToFileURL(path.resolve(path.dirname(wrapper), "worker.js")));
    const send = (msg) => new Promise((resolve) => {
      w.onmessage = ({ data }) => resolve(data);
      w.postMessage(msg);
    });
    const baseReq = {
      cmd: "diagnose",
      names: ["x"],
      samples: 2,
      chains: [{ x: new Float64Array([1, 2]) }],
      stats: [new Float64Array(14)],
      maxDepth: 10,
    };
    const over = await send({ ...baseReq, stats: [new Float64Array(30)] });
    assert.match(over.error || "", /diagnose: stats\[0\] must have length 14/);
    const under = await send({ ...baseReq, stats: [new Float64Array(13)] });
    assert.match(under.error || "", /diagnose: stats\[0\] must have length 14/);
    const badCol = await send({ ...baseReq, chains: [{ x: new Float64Array([1]) }] });
    assert.match(badCol.error || "", /diagnose: chains\[0\]\[x\] must have length 2/);
    w.terminate();
  }

  // Negative zero in JS data objects must survive serialization to Stan.
  {
    const nz = await sample({
      code: `data { real x; }
             generated quantities { real angle = atan2(x, -1.0); }`,
      data: { x: -0 },
      sampler: "nuts",
      warmup: 1,
      samples: 1,
      seed: 1,
    });
    assert(Math.abs(nz.columns.angle[0] + Math.PI) < 1e-12,
           `expected atan2(-0, -1) == -pi, got ${nz.columns.angle[0]}`);
  }

  console.log("test_worker_diagnostics OK: clean, failing, short, and " +
              "unsupported fits, chain ids");
})().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
