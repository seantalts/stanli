// Live progress from the sampling worker follows elapsed time, not a count
// of transitions. ldaK5 on the demo page runs about a thousand gradients of
// 2.5 ms per warmup transition, and a worker that reported every 25th
// transition left the page on "warmup 1/..." for a minute at a time, which
// read as a hang. This runs the real worker against WASM with a clock that
// the test controls, so it counts messages instead of timing anything:
//
//   slow clock: every transition is reported, during warmup and sampling;
//   10 ms clock: every tenth transition is reported, which pins the 100 ms
//     interval: 90 ms after a message is too soon, 100 ms is due;
//   frozen clock: only the first transition and the last of each phase are,
//     plus a chunk of draws whenever it reaches its size cap (20 rows, or
//     65536 numbers for a wide model).
//
// NUTS and WALNUTS both run, and so do runs with no warmup and no draws.
// Every chunk must hold exactly the draws since the previous chunk, and the
// streamed rows must equal the returned draws. The test fails if the worker
// never sends its final message.
//
//   node tests/test_worker_progress.cjs stanli.js stanli-compiler.js [index.mjs]
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const { fileURLToPath, pathToFileURL } = require("node:url");
const createStanli = require(path.resolve(process.argv[2]));
const compiler = require(path.resolve(process.argv[3]));

// What performance.now() returns inside the worker, and how far it moves
// on each call.
const clock = { t: 0, step: 0 };

// Set at the end of the test. Exiting without it means that a promise
// never settled, for example because the worker dropped its {done} message.
let completed = false;
process.on("beforeExit", () => {
  if (!completed) {
    console.error("test_worker_progress: exited before the test finished");
    process.exit(1);
  }
});
const watchdog = setTimeout(() => {
  console.error("test_worker_progress: timed out");
  process.exit(1);
}, 120000);


globalThis.Worker = class {
  constructor(url) {
    const context = vm.createContext({
      performance: { now: () => (clock.t += clock.step) },
      onmessage: null,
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
};

// posteriordb's ldaK5, the model that the page appeared to hang on, with a
// small made-up corpus so that the test takes about a second.
const LDA = `
data {
  int<lower=2> V;
  int<lower=1> M;
  int<lower=1> N;
  array[N] int<lower=1, upper=V> w;
  array[N] int<lower=1, upper=M> doc;
  vector<lower=0>[5] alpha;
  vector<lower=0>[V] beta;
}
parameters {
  array[M] simplex[5] theta;
  array[5] simplex[V] phi;
}
model {
  for (m in 1 : M) theta[m] ~ dirichlet(alpha);
  for (k in 1 : 5) phi[k] ~ dirichlet(beta);
  for (n in 1 : N) {
    array[5] real gamma;
    for (k in 1 : 5) gamma[k] = log(theta[doc[n], k]) + log(phi[k, w[n]]);
    target += log_sum_exp(gamma);
  }
}`;
const V = 8, M = 3, N = 40;
const data = {
  V, M, N,
  w: Array.from({ length: N }, (_, n) => 1 + ((n * 5) % V)),
  doc: Array.from({ length: N }, (_, n) => 1 + (n % M)),
  alpha: Array(5).fill(1),
  beta: Array(V).fill(0.5),
};

// A model with 4096 parameters: a chunk of 4096-wide rows reaches 65536
// numbers at 16 rows, before the 20-row cap.
const WIDE = `
parameters { vector[4096] x; }
model { x ~ std_normal(); }`;

(async () => {
  const wrapper = path.resolve(process.argv[4] || "js/index.mjs");
  const { compile, sample } = await import(pathToFileURL(wrapper));
  const lda = (await compile({ code: LDA })).mir;
  const wide = (await compile({ code: WIDE })).mir;
  const ldaWidth = 5 * M + 5 * V;

  // Runs the sampler with each transition advancing the worker's clock by
  // `step` ms. Returns the transitions after which warmup messages and
  // chunks of draws arrived.
  async function run({ step, mir = lda, width = ldaWidth, sampler = "nuts",
                       warmup = 40, samples = 30, seed = 3,
                       inputs = data }) {
    clock.step = step;
    const live = [];
    const fit = await sample({ mir, data: inputs, seed, warmup, samples,
                               sampler, onLive: (m) => live.push(m) });
    assert.equal(fit.sampler, sampler);
    if (sampler === "nuts") {
      assert.equal(fit.samplerStats.length, samples * 7);
      assert(fit.samplerStats.every(Number.isFinite));
    }
    const meta = live.filter((m) => m.liveMeta);
    assert.equal(meta.length, 1);
    assert.equal(meta[0].liveMeta.names.length, width);
    assert.equal(meta[0].liveMeta.warmup, warmup);
    assert.equal(meta[0].liveMeta.samples, samples);
    const warm = live.filter((m) => m.live?.phase === "warmup")
                     .map((m) => m.live.i);
    const chunks = live.filter((m) => m.live?.phase === "sampling");
    // Every chunk is `width` wide and holds exactly the draws since the
    // previous chunk; the chunks cover every draw once.
    let seen = 0;
    for (const { live: c } of chunks) {
      assert.equal(c.nCon, width);
      assert(c.i > seen && c.i <= samples, `chunk ends at draw ${c.i}`);
      assert.equal(c.rows.byteLength, 8 * width * (c.i - seen));
      seen = c.i;
    }
    assert.equal(seen, samples);
    // The streamed rows are the draws that sample() returns, in order.
    const names = fit.names.slice(0, width);
    const rows = chunks.flatMap((m) => Array.from(new Float64Array(m.live.rows)));
    assert.equal(rows.length, samples * width);
    for (let s = 0; s < samples; ++s)
      names.forEach((name, j) =>
        assert.equal(rows[s * width + j], fit.columns[name][s]));
    return { warm, drawn: chunks.map((m) => m.live.i) };
  }
  const all = (n) => Array.from({ length: n }, (_, i) => i + 1);

  for (const sampler of ["nuts", "walnuts"]) {
    // Each transition takes a second: report every one of them.
    const slow = await run({ step: 1000, sampler });
    assert.deepEqual(slow.warm, all(40), sampler);
    assert.deepEqual(slow.drawn, all(30), sampler);

    // Each transition takes 10 ms. Messages go out after transition 1, then
    // 100 ms later at 11, 21 and 31, and at 40, the last of warmup. The
    // first draws come 100 ms after that one, at 10, 20 and 30; draw 9, at
    // 90 ms, is too soon.
    const tick = await run({ step: 10, sampler });
    assert.deepEqual(tick.warm, [1, 11, 21, 31, 40], sampler);
    assert.deepEqual(tick.drawn, [10, 20, 30], sampler);

    // Transitions take no time at all: report the first transition and the
    // last of each phase, and send draws in chunks of at most 20 rows.
    const fast = await run({ step: 0, sampler, samples: 45 });
    assert.deepEqual(fast.warm, [1, 40], sampler);
    assert.deepEqual(fast.drawn, [20, 40, 45], sampler);

    // No warmup: no warmup messages, and the draws keep their own cadence.
    const cold = await run({ step: 10, sampler, warmup: 0 });
    assert.deepEqual(cold.warm, [], sampler);
    assert.deepEqual(cold.drawn, [1, 11, 21, 30], sampler);

    // No draws: warmup is still reported, and no chunk is sent.
    const none = await run({ step: 10, sampler, samples: 0 });
    assert.deepEqual(none.warm, [1, 11, 21, 31, 40], sampler);
    assert.deepEqual(none.drawn, [], sampler);
  }

  // A wide model fills a chunk at 65536 numbers: 16 rows of 4096.
  const wideRun = await run({ step: 0, mir: wide, width: 4096, inputs: {},
                              warmup: 5, samples: 40 });
  assert.deepEqual(wideRun.warm, [1, 5]);
  assert.deepEqual(wideRun.drawn, [16, 32, 40]);

  completed = true;
  clearTimeout(watchdog);
  console.log("test_worker_progress OK");
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
