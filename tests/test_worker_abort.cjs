// Cancelling a call through its AbortSignal: the promise rejects with the
// signal's reason, the worker that held the call is terminated and leaves
// the pool, and a later call gets a fresh worker. The workers here are
// stand-ins that never answer a run unless its seed is 99, so no wasm
// build is needed.
//
//   node tests/test_worker_abort.cjs [index.mjs]
"use strict";
const assert = require("node:assert/strict");
const path = require("node:path");
const { pathToFileURL } = require("node:url");

// Set at the end. Exiting without it means that a promise never settled,
// as a call that ignores its signal never does.
let completed = false;
process.on("beforeExit", () => {
  if (!completed) {
    console.error("test_worker_abort: exited before the test finished");
    process.exit(1);
  }
});

// Two workers at most, so the third concurrent call has to wait.
Object.defineProperty(globalThis, "navigator", {
  value: { hardwareConcurrency: 2 }, configurable: true,
});

const created = [];
globalThis.Worker = class {
  constructor() {
    this.terminated = false;
    this.onmessage = null;
    this.posted = [];
    created.push(this);
  }
  postMessage(msg) {
    assert.ok(!this.terminated, "message posted to a terminated worker");
    this.posted.push(msg);
    if (msg.seed !== 99) return;  // a run that never finishes
    const columns = new Float64Array([1.5]).buffer;
    setTimeout(() => this.onmessage && this.onmessage({ data: { done: {
      names: ["x"], samples: 1, generatedStart: 1, columns,
      ms: { stanc: 0, lower: 0, sample: 0, total: 0 }, exactLp: true,
      sampler: "nuts", maxDepth: 10, samplerStats: null,
    } } }), 0);
  }
  terminate() { this.terminated = true; }
};

const isAbort = (e) => e instanceof Error && e.name === "AbortError";
const live = () => created.filter((w) => !w.terminated);

(async () => {
  const wrapper = path.resolve(process.argv[2] || "js/index.mjs");
  const { sample, compile } = await import(pathToFileURL(wrapper));

  // An aborted signal rejects before any worker exists.
  const pre = new AbortController();
  pre.abort();
  await assert.rejects(sample({ mir: "m", seed: 1, signal: pre.signal }),
                       isAbort);
  assert.equal(created.length, 0);

  // Three calls on two workers: two run, one waits. One abort stops all
  // three, terminates both workers, and empties the queue.
  const stop = new AbortController();
  const calls = [1, 2, 3].map((seed) =>
      sample({ mir: "m", seed, signal: stop.signal }));
  for (const c of calls) c.catch(() => {});
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(created.length, 2);
  assert.equal(created.reduce((n, w) => n + w.posted.length, 0), 2);
  stop.abort();
  for (const c of calls) await assert.rejects(c, isAbort);
  assert.equal(live().length, 0, "every busy worker is terminated");

  // A custom reason comes back as the rejection.
  const why = new AbortController();
  const custom = sample({ mir: "m", seed: 4, signal: why.signal });
  await new Promise((r) => setTimeout(r, 0));
  const reason = new Error("user pressed Stop");
  why.abort(reason);
  await assert.rejects(custom, (e) => e === reason);

  // The pool recovers: a fresh worker runs the next call to the end.
  const before = created.length;
  const fit = await sample({ mir: "m", seed: 99 });
  assert.equal(created.length, before + 1);
  assert.deepEqual(Array.from(fit.columns.x), [1.5]);

  // Aborting one run leaves another run's call alone, including one
  // that waits for the worker the aborted call held.
  const a = new AbortController();
  const hung = sample({ mir: "m", seed: 5, signal: a.signal });
  hung.catch(() => {});
  const other = sample({ mir: "m", seed: 6 });  // holds the other worker
  other.catch(() => {});
  const queued = sample({ mir: "m", seed: 99 });
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(live().length, 2);
  a.abort();
  await assert.rejects(hung, isAbort);
  const done = await queued;
  assert.deepEqual(Array.from(done.columns.x), [1.5]);

  // A call that waits in the queue leaves it when aborted, and never runs.
  // Both workers are busy: one with `other`, one with seed 7.
  sample({ mir: "m", seed: 7 }).catch(() => {});
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(live().length, 2);
  const b = new AbortController();
  const waiting = compile({ code: "x", signal: b.signal });
  await new Promise((r) => setTimeout(r, 0));
  const postedBefore = created.reduce((n, w) => n + w.posted.length, 0);
  b.abort();
  await assert.rejects(waiting, isAbort);
  assert.equal(created.reduce((n, w) => n + w.posted.length, 0), postedBefore);
  assert.equal(live().length, 2, "a queued call terminates no worker");

  completed = true;
  console.log("test_worker_abort: ok");
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
