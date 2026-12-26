// Cancelling a call through its AbortSignal: the promise rejects with the
// signal's reason, the worker that held the call is terminated and leaves
// its role, and a later call gets a fresh worker. A worker that raises an
// error or a message error leaves cleanly the same way. Compilation runs on
// a dedicated lazy singleton compiler worker with deduplication and caching,
// outside the sampling pool, and sampling workers receive pure MIR only.
// The workers here are stand-ins that never answer a run unless its seed is
// 99, or 98 when the test calls reply(); they answer every preload and
// compile of "ok", "keep...", or "parameters ...". No wasm build is needed.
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
// Every message posted to any worker, in order: {worker, msg}.
const postLog = [];
// The next `failures` workers fail to start: their constructor throws.
let failures = 0;
// The next `stancFailures` requests that load the compiler fail to load it,
// and answer with an error.
let stancFailures = 0;
let terminations = 0;
const done = () => ({ done: {
  names: ["x"], samples: 1, generatedStart: 1,
  columns: new Float64Array([1.5]).buffer,
  ms: { stanc: 0, lower: 0, sample: 0, total: 0 },
  sampler: "nuts", maxDepth: 10, samplerStats: null,
} });
globalThis.Worker = class {
  constructor() {
    if (failures > 0) {
      --failures;
      throw new Error("worker failed to start");
    }
    this.terminated = false;
    this.broken = false;
    this.onmessage = null;
    this.posted = [];
    this.cachedModel = null;
    created.push(this);
  }
  postMessage(msg) {
    assert.ok(!this.terminated, "message posted to a terminated worker");
    this.posted.push(msg);
    postLog.push({ worker: this, msg });
    // A run that never finishes, and a broken worker never answers.
    if (this.broken) return;
    let reply = null;
    if (msg.stanc === true && stancFailures > 0) {
      --stancFailures;
      reply = { error: "NetworkError: stanli-compiler.js failed to load",
                stanc: false };
    } else if (msg.cmd === "preload") reply = { done: { warmed: true } };
    else if (msg.cmd === "compile" && msg.code === "bad")
      reply = { error: "Syntax error", stanc: true };
    else if (msg.cmd === "compile" && msg.code === "ok")
      reply = { done: { mir: "m", warnings: [], ms: { stanc: 12 } } };
    else if (msg.cmd === "compile" && /^keep/.test(msg.code || ""))
      reply = { done: { mir: msg.code, warnings: [], ms: { stanc: 12 } } };
    else if (msg.cmd === "compile" && /^parameters/.test(msg.code || ""))
      reply = { done: { mir: "m", warnings: [], ms: { stanc: 12 } } };
    else if (msg.cmd === "releaseModel") {
      if (this.cachedModel &&
          (msg.modelId == null || this.cachedModel.id === msg.modelId))
        this.cachedModel = null;
      return;
    } else if (msg.cmd === "diagnose") {
      reply = { done: { text: "ok", failed: 0, unavailable: 0 } };
    } else if (msg.seed === 99) {
      if (msg.modelId != null && (msg.mir != null || !this.cachedModel ||
                                  this.cachedModel.id !== msg.modelId)) {
        this.cachedModel = { id: msg.modelId, tdRng: msg.mir === "keep-td",
                             autoReply: /^keep/.test(msg.mir || "") };
      }
      reply = done();
    }
    // A run of MIR "keep..." answers too. "keep-td" stands for a model with
    // transformed data RNG, and "keep-fail" for a run that fails.
    else if (msg.cmd === "run" &&
             (msg.modelId != null && !msg.mir && this.cachedModel &&
              this.cachedModel.id === msg.modelId &&
              this.cachedModel.autoReply)) {
      reply = { done: { ...done().done, tdRng: this.cachedModel.tdRng,
                        ms: { stanc: 0, lower: 0, sample: 0, total: 0 } } };
    } else if (/^keep/.test(msg.mir || "")) {
      if (msg.mir === "keep-fail") {
        this.cachedModel = null;
        reply = { error: "run failed", stanc: false };
      } else {
        const tdRng = msg.mir === "keep-td";
        if (msg.modelId != null)
          this.cachedModel = { id: msg.modelId, tdRng, autoReply: true };
        reply = { done: { ...done().done, tdRng } };
      }
    }
    if (!reply) return;
    setTimeout(() => this.onmessage && this.onmessage({ data: reply }), 0);
  }
  // Answer a run at once, as a reply that is already in the queue would.
  reply() {
    if (this.onmessage) this.onmessage({ data: done() });
  }
  // The worker fails: it raises an error event, or a reply that cannot be
  // deserialized. Either way it answers nothing from then on.
  fail(kind) {
    this.broken = true;
    if (kind === "error") {
      if (this.onerror) this.onerror({ message: "importScripts failed" });
    } else if (this.onmessageerror) {
      this.onmessageerror({ data: null });
    }
  }
  terminate() {
    this.terminated = true;
    ++terminations;
  }
};

const isAbort = (e) => e instanceof Error && e.name === "AbortError";
const live = () => created.filter((w) => !w.terminated);
const posted = () => created.reduce((n, w) => n + w.posted.length, 0);
const tick = () => new Promise((r) => setTimeout(r, 0));
// The live worker whose latest message is the run with this seed.
const holder = (seed) => created.findLast((w) => !w.terminated &&
    w.posted.length && w.posted[w.posted.length - 1].seed === seed);
// How a call settles. A call that hangs reads as "pending" after a
// generous wait, so a slow machine does not fail the test.
const within = (p) => {
  let timer;
  return Promise.race([
    p.then(() => "resolved", () => "rejected"),
    new Promise((r) => { timer = setTimeout(() => r("pending"), 5000); }),
  ]).finally(() => clearTimeout(timer));
};
const workerFailure = (kind) => kind === "error"
    ? /stanli worker: importScripts failed/ : /could not be deserialized/;
const state = (p) => Promise.race([
  p.then(() => "resolved", () => "rejected"),
  tick().then(() => "pending"),
]);
// Counts, in `n`, the listeners that are added to and removed from a
// signal.
function counted(signal, n = { added: 0, removed: 0 }) {
  const add = signal.addEventListener, remove = signal.removeEventListener;
  signal.addEventListener = function (...a) {
    ++n.added;
    return add.apply(this, a);
  };
  signal.removeEventListener = function (...a) {
    ++n.removed;
    return remove.apply(this, a);
  };
  return n;
}

(async () => {
  const wrapper = path.resolve(process.argv[2] || "js/index.mjs");
  const { sample, compile, prepare, diagnoseReport, preload, clearModels,
          dispose, configure, createRuntime } =
      await import(pathToFileURL(wrapper));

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
  // `rest` frees the two workers that the calls below leave busy.
  const rest = new AbortController();
  const other = sample({ mir: "m", seed: 6, signal: rest.signal });
  other.catch(() => {});
  const queued = sample({ mir: "m", seed: 99 });
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(live().length, 2);
  a.abort();
  await assert.rejects(hung, isAbort);
  const done = await queued;
  assert.deepEqual(Array.from(done.columns.x), [1.5]);

  // A call that waits in the sampling queue leaves it when aborted, and
  // never runs. Both sampling workers are busy: one with `other`, one with
  // seed 7.
  sample({ mir: "m", seed: 7, signal: rest.signal }).catch(() => {});
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(live().length, 2);
  const b = new AbortController();
  const waiting = sample({ mir: "m", seed: 8, signal: b.signal });
  await new Promise((r) => setTimeout(r, 0));
  const postedBefore = created.reduce((n, w) => n + w.posted.length, 0);
  b.abort();
  await assert.rejects(waiting, isAbort);
  assert.equal(created.reduce((n, w) => n + w.posted.length, 0), postedBefore);
  assert.equal(live().length, 2, "a queued call terminates no worker");
  rest.abort();
  await tick();
  assert.equal(live().length, 0);

  // A worker that fails to start rejects the call that asked for it, and
  // leaves no place taken in the pool.
  failures = 1;
  await assert.rejects(sample({ mir: "m", seed: 99 }),
                       /worker failed to start/);
  // The replacement for an aborted worker fails to start: the aborted
  // call rejects with its own reason, the call in the queue with the
  // error, and the pool still has room for the next call.
  const c1 = new AbortController(), c2 = new AbortController();
  const h1 = sample({ mir: "m", seed: 10, signal: c1.signal });
  const h2 = sample({ mir: "m", seed: 11, signal: c2.signal });
  h1.catch(() => {});
  h2.catch(() => {});
  const q = sample({ mir: "m", seed: 99 });
  q.catch(() => {});
  await tick();
  assert.equal(live().length, 2);
  failures = 1;
  c1.abort();
  await assert.rejects(h1, isAbort);
  await assert.rejects(q, /worker failed to start/);
  assert.equal(failures, 0);
  assert.equal(live().length, 1);
  const after = await sample({ mir: "m", seed: 99 });
  assert.deepEqual(Array.from(after.columns.x), [1.5]);
  c2.abort();
  await assert.rejects(h2, isAbort);
  assert.equal(live().length, 1, "only the idle worker is left");

  // A reply that arrives before the abort wins: the call resolves and its
  // worker stays in the pool.
  const r1 = new AbortController();
  const first = sample({ mir: "m", seed: 98, signal: r1.signal });
  await tick();
  const w1 = holder(98);
  w1.reply();
  r1.abort();
  assert.deepEqual(Array.from((await first).columns.x), [1.5]);
  assert.ok(!w1.terminated, "a call that has its answer keeps its worker");
  // An abort that comes first wins, and the late reply is dropped.
  const r2 = new AbortController();
  const second = sample({ mir: "m", seed: 98, signal: r2.signal });
  await tick();
  const w2 = holder(98);
  r2.abort();
  w2.reply();
  await assert.rejects(second, isAbort);
  assert.ok(w2.terminated);

  // Only a real abort counts. A synthetic "abort" event neither stops a
  // running call nor takes a waiting one out of the queue, and a listener
  // that stops the real event from reaching others does not keep the call
  // alive. With AbortSignal.any missing, only the synthetic event is
  // ignored: nothing can see an event that a listener before it stopped.
  const anySignal = AbortSignal.any;
  for (const withAny of [true, false]) {
    AbortSignal.any = withAny ? anySignal : undefined;
    const fake = new AbortController(), slow = new AbortController();
    const running = sample({ mir: "m", seed: 12, signal: fake.signal });
    const busy = sample({ mir: "m", seed: 13, signal: slow.signal });
    busy.catch(() => {});
    await tick();
    const queuedFake = sample({ mir: "m", seed: 18, signal: fake.signal });
    await tick();
    assert.equal(live().length, 2);
    const sent = posted();
    fake.signal.dispatchEvent(new Event("abort"));
    assert.equal(await state(running), "pending");
    assert.equal(await state(queuedFake), "pending");
    assert.equal(live().length, 2);
    assert.equal(posted(), sent);
    fake.abort();
    await assert.rejects(running, isAbort);
    await assert.rejects(queuedFake, isAbort);
    assert.equal(posted(), sent, "an aborted queued call never starts");
    slow.abort();
    await assert.rejects(busy, isAbort);
    assert.equal(live().length, 0);

    if (withAny && anySignal) {
      const hidden = new AbortController();
      hidden.signal.addEventListener("abort",
                                     (e) => e.stopImmediatePropagation());
      const fill = new AbortController();
      const run = sample({ mir: "m", seed: 14, signal: hidden.signal });
      const other2 = sample({ mir: "m", seed: 15, signal: fill.signal });
      other2.catch(() => {});
      await tick();
      const wait = sample({ mir: "m", seed: 19, signal: hidden.signal });
      await tick();
      hidden.abort();
      await assert.rejects(run, isAbort);
      await assert.rejects(wait, isAbort);
      fill.abort();
      await assert.rejects(other2, isAbort);
      assert.equal(live().length, 0);
    }

    // Every listener that a call adds to the signal it listens on comes
    // off when the call ends: when it finishes, when a waiting call is
    // handed a worker, and when it is aborted. With AbortSignal.any, that
    // signal is the private one made from the caller's.
    const lc = new AbortController();
    const n = counted(lc.signal);
    if (withAny && anySignal)
      AbortSignal.any = (signals) => {
        const own = anySignal.call(AbortSignal, signals);
        counted(own, n);
        return own;
      };
    const hold = new AbortController();
    const blockA = sample({ mir: "m", seed: 16, signal: hold.signal });
    const blockB = sample({ mir: "m", seed: 98 });
    blockA.catch(() => {});
    await tick();
    const handed = sample({ mir: "m", seed: 99, signal: lc.signal });
    await tick();
    holder(98).reply();
    await blockB;
    assert.deepEqual(Array.from((await handed).columns.x), [1.5]);
    await sample({ mir: "m", seed: 99, signal: lc.signal });
    const cut = sample({ mir: "m", seed: 17, signal: lc.signal });
    await tick();
    lc.abort();
    await assert.rejects(cut, isAbort);
    hold.abort();
    await assert.rejects(blockA, isAbort);
    AbortSignal.any = withAny ? anySignal : undefined;
    assert.equal(n.added, n.removed, "a listener was left on the signal");
    assert.ok(n.added > 0);
  }
  AbortSignal.any = anySignal;

  for (const kind of ["error", "messageerror"]) {
    // A worker that fails with nobody waiting for one: its call rejects,
    // the worker is terminated and leaves the pool, and later calls run on
    // healthy workers instead of hanging on the broken one.
    const lone = sample({ mir: "m", seed: 20 });
    await tick();
    const bad = holder(20);
    bad.fail(kind);
    await assert.rejects(lone, workerFailure(kind));
    assert.ok(bad.terminated, "a failed worker is terminated");
    assert.ok(!live().includes(bad));
    const later = [sample({ mir: "m", seed: 99 }),
                   sample({ mir: "m", seed: 99 })];
    for (const p of later) assert.equal(await within(p), "resolved");

    // A worker that fails while a call waits in the queue: the waiting
    // call gets a fresh worker, not the broken one.
    const s1 = new AbortController(), s2 = new AbortController();
    const held1 = sample({ mir: "m", seed: 21, signal: s1.signal });
    const held2 = sample({ mir: "m", seed: 22, signal: s2.signal });
    held1.catch(() => {});
    held2.catch(() => {});
    await tick();
    const waiting = sample({ mir: "m", seed: 99 });
    await tick();
    assert.equal(live().length, 2);
    const made = created.length;
    const broken = holder(21);
    broken.fail(kind);
    await assert.rejects(held1, workerFailure(kind));
    assert.equal(await within(waiting), "resolved");
    assert.ok(broken.terminated);
    assert.equal(created.length, made + 1, "the queue gets a new worker");
    assert.ok(!created[made].broken && !created[made].terminated);

    // The replacement fails to start: the waiting call rejects with that
    // error rather than waiting, and the pool keeps room for the next.
    const held3 = sample({ mir: "m", seed: 23 });
    held3.catch(() => {});
    await tick();
    const queued = sample({ mir: "m", seed: 99 });
    queued.catch(() => {});
    await tick();
    assert.equal(live().length, 2);
    failures = 1;
    holder(22).fail(kind);
    await assert.rejects(held2, workerFailure(kind));
    await assert.rejects(queued, /worker failed to start/);
    assert.equal(failures, 0);
    assert.equal(live().length, 1);
    assert.equal(await within(sample({ mir: "m", seed: 99 })), "resolved");
    holder(23).fail(kind);
    await assert.rejects(held3, workerFailure(kind));

    // An abort and a failure that race settle the call once and terminate
    // the worker once, whichever comes first, and leave no listener on the
    // signal.
    for (const abortFirst of [true, false]) {
      const ac = new AbortController();
      const n = counted(ac.signal);
      if (anySignal)
        AbortSignal.any = (signals) => {
          const own = anySignal.call(AbortSignal, signals);
          counted(own, n);
          return own;
        };
      const before = terminations;
      const run = sample({ mir: "m", seed: 24, signal: ac.signal });
      await tick();
      const w = holder(24);
      if (abortFirst) {
        ac.abort();
        w.fail(kind);
        await assert.rejects(run, isAbort);
      } else {
        w.fail(kind);
        ac.abort();
        await assert.rejects(run, workerFailure(kind));
      }
      assert.ok(w.terminated);
      assert.equal(terminations, before + 1, "the worker is terminated once");
      AbortSignal.any = anySignal;
      assert.ok(n.added > 0);
      assert.equal(n.added, n.removed, "a listener was left on the signal");
      assert.equal(await within(sample({ mir: "m", seed: 99 })), "resolved");
    }
  }

  // dispose() terminates idle workers and leaves an empty pool.
  dispose();
  assert.equal(live().length, 0);
  const loadedStanc = (w) => w.posted.some((m) => m.stanc === true);
  // Requests, in every worker so far, that asked to load the compiler.
  const stancPosts = () => created.reduce(
      (n, w) => n + w.posted.filter((m) => m.stanc === true).length, 0);
  const sinceDispose = created.length;
  const fresh = () => created.slice(sinceDispose).filter((w) => !w.terminated);

  // Room for three workers, so that a chain has a worker of its own.
  assert.throws(() => configure({ maxWorkers: 0 }), RangeError);
  assert.throws(() => configure({ maxWorkers: 1.5 }), RangeError);
  assert.deepEqual(configure({ maxWorkers: 3 }), { maxWorkers: 3 });
  assert.deepEqual(configure(), { maxWorkers: 3 });

  // preload() warms one dedicated compiler worker (stanc: true, wasm: false)
  // plus `chains` sampling workers (stanc: false, wasm: true). Sampling
  // workers never receive compile requests or stanc: true, and the compiler
  // worker never receives run requests even when the sampling pool is full.
  await preload({ chains: 2 });
  assert.equal(fresh().length, 3);
  const [stancWorker, runtimeWorker1, runtimeWorker2] = fresh();
  assert.ok(loadedStanc(stancWorker));
  assert.equal(stancWorker.posted[0].wasm, false);
  assert.ok(!loadedStanc(runtimeWorker1));
  assert.equal(runtimeWorker1.posted[0].wasm, true);
  assert.ok(!loadedStanc(runtimeWorker2));
  assert.equal(runtimeWorker2.posted[0].wasm, true);
  const chains = await Promise.all([sample({ mir: "m", seed: 99 }),
                                    sample({ mir: "m", seed: 99 })]);
  assert.equal(chains.length, 2);
  assert.equal(fresh().length, 3, "both chains reuse warmed sampling workers");
  assert.ok(!stancWorker.posted.some((m) => m.cmd === "run"),
            "the compiler worker never runs sampling");
  const compiled = await compile({ code: "ok" });
  assert.equal(compiled.mir, "m");
  assert.equal(stancWorker.posted[stancWorker.posted.length - 1].cmd,
               "compile");
  // preload() again neither loads a second compiler nor starts extra workers.
  await preload({ chains: 2 });
  assert.equal(fresh().length, 3);
  assert.deepEqual(fresh().filter(loadedStanc), [stancWorker]);
  await preload({ chains: 3 });
  assert.equal(fresh().length, 4);
  assert.deepEqual(fresh().filter(loadedStanc), [stancWorker]);
  // sample() with code compiles on stancWorker (or hits cache) and dispatches
  // pure MIR to a sampling worker.
  const fromCode = await sample({ code: "parameters { real x; }", seed: 99 });
  assert.deepEqual(Array.from(fromCode.columns.x), [1.5]);
  assert.equal(fromCode.ms.stanc, 12);
  assert.equal(fromCode.ms.total, 12);
  assert.ok(!stancWorker.posted.some((m) => m.cmd === "run"));
  const lastRun = runtimeWorker1.posted.concat(runtimeWorker2.posted)
      .filter((m) => m.cmd === "run").pop();
  assert.equal(lastRun.cmd, "run");
  assert.equal(lastRun.mir, "m");
  assert.equal(lastRun.stanc, undefined);
  assert.equal(lastRun.code, undefined);

  // Even when every sampling worker is busy and the pool is full, a new
  // chain with MIR queues rather than taking the compiler worker.
  const s1 = new AbortController();
  const busy = [sample({ mir: "m", seed: 30, signal: s1.signal }),
                sample({ mir: "m", seed: 31, signal: s1.signal }),
                sample({ mir: "m", seed: 32, signal: s1.signal })];
  for (const p of busy) p.catch(() => {});
  await tick();
  assert.equal(holder(30) === stancWorker || holder(31) === stancWorker ||
               holder(32) === stancWorker, false);
  const queuedMir = sample({ mir: "m", seed: 33, signal: s1.signal });
  queuedMir.catch(() => {});
  await tick();
  assert.equal(holder(33), undefined, "queued chain waits for sampling pool");
  assert.ok(!stancWorker.posted.some((m) => m.cmd === "run"));
  s1.abort();
  for (const p of [...busy, queuedMir]) await assert.rejects(p, isAbort);
  assert.equal(fresh().length, 1, "only compiler worker survives pool abort");
  assert.equal(fresh()[0], stancWorker);
  dispose();

  // After the compiler's worker fails, a compile runs on a new compiler worker.
  await preload({ chains: 1 });
  const loader = fresh().find(loadedStanc);
  assert.ok(loader);
  const pending = compile({ code: "never" });
  await tick();
  loader.fail("error");
  await assert.rejects(pending, workerFailure("error"));
  assert.ok(loader.terminated);
  assert.equal((await compile({ code: "ok" })).mir, "m");
  const replacement = fresh().find(loadedStanc);
  assert.ok(replacement && replacement !== loader);
  await preload({ chains: 1 });
  assert.deepEqual(fresh().filter(loadedStanc), [replacement]);
  dispose();

  // dispose() rejects running and queued calls, terminates every worker
  // once, takes every listener off the signals, and the next call starts
  // a fresh worker.
  configure({ maxWorkers: 2 });
  assert.ok(fresh().length <= 2);
  const dc = new AbortController();
  const dn = counted(dc.signal);
  const anyAgain = AbortSignal.any;
  if (anyAgain)
    AbortSignal.any = (signals) => {
      const own = anyAgain.call(AbortSignal, signals);
      counted(own, dn);
      return own;
    };
  const running = [sample({ mir: "m", seed: 40, signal: dc.signal }),
                   sample({ mir: "m", seed: 41, signal: dc.signal })];
  const queuedRun = sample({ mir: "m", seed: 42, signal: dc.signal });
  for (const p of [...running, queuedRun]) p.catch(() => {});
  await tick();
  AbortSignal.any = anyAgain;
  assert.equal(fresh().length, 2);
  const beforeDispose = terminations;
  const doomed = fresh();
  const gone = new Error("page closed");
  dispose(gone);
  for (const p of [...running, queuedRun])
    await assert.rejects(p, (e) => e === gone);
  assert.ok(doomed.every((w) => w.terminated));
  assert.equal(terminations, beforeDispose + doomed.length);
  assert.equal(live().length, 0);
  assert.equal(dn.added, dn.removed, "dispose left a listener on a signal");
  dc.abort();  // too late to matter: nothing is terminated twice
  assert.equal(terminations, beforeDispose + doomed.length);
  // The default reason is an Error.
  const one = sample({ mir: "m", seed: 43 });
  await tick();
  dispose();
  await assert.rejects(one, /worker pool was disposed/);
  const reborn = created.length;
  assert.deepEqual(Array.from((await sample({ mir: "m", seed: 99 }))
                       .columns.x), [1.5]);
  assert.equal(created.length, reborn + 1);

  // dispose() in the same tick as a call, before the call reaches its
  // worker: the call rejects with the reason and posts nothing, whether it
  // started a new worker or took an idle one.
  dispose();
  for (const idleFirst of [false, true]) {
    if (idleFirst) await sample({ mir: "m", seed: 99 });
    assert.equal(live().length, idleFirst ? 1 : 0);
    const sentBefore = posted();
    const why = new Error("disposed at once");
    const early = sample({ mir: "m", seed: 60 });
    dispose(why);
    await assert.rejects(early, (e) => e === why);
    assert.equal(posted(), sentBefore);
    assert.equal(live().length, 0);
  }

  // Two preload() calls in one tick load the compiler once on the dedicated
  // compiler worker and warm `chains` sampling workers.
  const twice = created.length;
  await Promise.all([preload({ chains: 2 }), preload({ chains: 2 })]);
  const warmed = created.slice(twice).filter((w) => !w.terminated);
  assert.equal(warmed.length, 3);
  assert.equal(warmed.filter(loadedStanc).length, 1);
  assert.equal(stancPosts() - created.slice(0, twice).reduce(
      (n, w) => n + w.posted.filter((m) => m.stanc === true).length, 0), 1);
  dispose();

  // A compiler that fails to load is loaded again by the next preload().
  stancFailures = 1;
  const failedLoads = stancPosts();
  await assert.rejects(preload({ chains: 1 }), /failed to load/);
  assert.equal(stancPosts(), failedLoads + 1);
  await preload({ chains: 1 });
  assert.equal(stancPosts(), failedLoads + 2,
               "preload() did not try the compiler again after a failure");
  await preload({ chains: 1 });
  assert.equal(stancPosts(), failedLoads + 2, "the compiler loaded twice");
  dispose();

  // So is one whose preload() was cancelled before it reached the worker.
  const cancelledLoads = stancPosts();
  const early = new AbortController();
  const cancelled = preload({ chains: 1, signal: early.signal });
  early.abort();
  await assert.rejects(cancelled, isAbort);
  assert.equal(stancPosts(), cancelledLoads, "a cancelled call was posted");
  await preload({ chains: 1 });
  assert.equal(stancPosts(), cancelledLoads + 1,
               "preload() did not load the compiler after a cancellation");
  dispose();

  // A lower limit terminates idle workers above it at once, and busy ones
  // as they finish; null restores the default (two here).
  configure({ maxWorkers: 3 });
  await Promise.all([1, 2, 3].map(() => sample({ mir: "m", seed: 99 })));
  assert.equal(live().length, 3);
  assert.deepEqual(configure({ maxWorkers: 1 }), { maxWorkers: 1 });
  assert.equal(live().length, 1);
  assert.deepEqual(configure({ maxWorkers: null }), { maxWorkers: 2 });
  const lc2 = new AbortController();
  const pair = [sample({ mir: "m", seed: 50, signal: lc2.signal }),
                sample({ mir: "m", seed: 51, signal: lc2.signal })];
  for (const p of pair) p.catch(() => {});
  await tick();
  assert.equal(live().length, 2);
  configure({ maxWorkers: 1 });
  assert.equal(live().length, 2, "busy workers finish their calls");
  holder(51).reply();
  await pair[1];
  assert.equal(live().length, 1, "a finished worker above the limit leaves");
  lc2.abort();
  await assert.rejects(pair[0], isAbort);
  configure({ maxWorkers: null });
  dispose();

  // A run goes to the idle worker that keeps its model from an earlier run
  // with the same MIR and data, and with the same seed when the model
  // depends on it. Two runs at once put "keep-a" on the first worker and
  // "keep-b" on the second, so that the worker the pool would take without
  // the model is the first one.
  {
    // The workers that received the runs of `opts`, in order.
    const runOn = async (...opts) => {
      const before = postLog.length;
      await Promise.all(opts.map((o) => sample({ seed: 1, data: { N: 1 },
                                                 ...o })));
      return postLog.slice(before).filter((e) => e.msg.cmd === "run")
          .map((e) => e.worker);
    };
    const [wa, wb] = await runOn({ mir: "keep-a" }, { mir: "keep-b" });
    assert.ok(wa !== wb && live()[0] === wa && live().length === 2);
    assert.deepEqual(await runOn({ mir: "keep-b" }), [wb],
                     "a run goes to the worker that keeps its model");
    assert.deepEqual(await runOn({ mir: "keep-b", seed: 7, chainId: 2 }), [wb],
                     "another seed or chain id reuses a seed-free model");
    assert.deepEqual(await runOn({ mir: "keep-b", data: { N: 2 } }), [wa],
                     "other data has no worker of its own");
    assert.deepEqual(await runOn({ mir: "keep-b", data: "{\"N\":2}" }), [wa],
                     "data as JSON text names the same model");
    // A model with transformed data RNG is kept for its seed only.
    assert.deepEqual(await runOn({ mir: "keep-a" },
                                 { mir: "keep-td", seed: 3 }), [wa, wb]);
    assert.deepEqual(await runOn({ mir: "keep-td", seed: 3, chainId: 2 }),
                     [wb], "the same seed reuses the model");
    assert.deepEqual(await runOn({ mir: "keep-td", seed: 4 }), [wa],
                     "another seed needs another model");
    // A failed run leaves no model behind. A run that waits for reply()
    // holds the first worker, so keep-fail runs on keep-b's worker and
    // fails there; keep-b then has no worker of its own.
    assert.deepEqual(await runOn({ mir: "keep-a" }, { mir: "keep-b" }),
                     [wa, wb]);
    const held = sample({ mir: "m", seed: 98 });
    await tick();
    assert.equal(holder(98), wa);
    const before = postLog.length;
    await assert.rejects(sample({ mir: "keep-fail", seed: 1 }), /run failed/);
    assert.equal(postLog[before].worker, wb);
    wa.reply();
    await held;
    assert.deepEqual(await runOn({ mir: "keep-b" }), [wa],
                     "a failed run's worker keeps no model");
    dispose();

    // A syntax error in sample({ code: "bad" }) happens on the compiler
    // worker and preserves cached WASM models on sampling workers.
    {
      const [wc, wd] = await runOn({ code: "keep-a" }, { code: "keep-c" });
      assert.ok(wc !== wd && wd !== undefined);
      assert.deepEqual(await runOn({ code: "keep-c" }), [wd],
                       "a repeat run of code hits compile and model caches");
      const held2 = sample({ mir: "m", seed: 98 });
      await tick();
      assert.equal(holder(98), wc);
      const before2 = postLog.length;
      await assert.rejects(sample({ code: "bad", seed: 1 }), /Syntax error/);
      const duringBad = postLog.slice(before2);
      assert.ok(duringBad.every((e) => e.msg.cmd === "compile"),
                "syntax error must never dispatch to sampling workers");
      wc.reply();
      await held2;
      assert.deepEqual(await runOn({ code: "keep-c" }), [wd],
                       "a syntax error must preserve cached WASM model");
      // Cross-API reuse: sample({ mir }) hits the model cached by sample({ code }).
      assert.deepEqual(await runOn({ mir: "keep-c" }), [wd],
                       "sample({ mir }) reuses model built from sample({ code })");
      dispose();
    }

    // Sampling workers never receive stanc: true, and the compiler worker
    // never receives cmd: "run".
    await preload({ chains: 2 });
    const [compW, sampA, sampB] = live();
    assert.ok(loadedStanc(compW) && !loadedStanc(sampA) && !loadedStanc(sampB));
    await runOn({ mir: "keep-a" }, { mir: "keep-a" });
    assert.ok(!compW.posted.some((m) => m.cmd === "run"));
    assert.ok(!loadedStanc(sampA) && !loadedStanc(sampB));
    dispose();
  }

  // sample() sends chainId 1 when it is omitted and passes an explicit one
  // through. A chain id outside CmdStan's range, or not an integer, throws
  // before any worker gets the call.
  for (const [given, sent] of [[undefined, 1], [null, 1], [0, 0], [4, 4],
                               [2147483647, 2147483647]]) {
    await sample({ mir: "m", seed: 99, chainId: given });
    const last = created.filter((w) => w.posted.length)
        .map((w) => w.posted[w.posted.length - 1])
        .filter((m) => m.cmd === "run").pop();
    assert.equal(last.chainId, sent, "chainId " + given);
  }
  const postsBeforeBad = posted();
  for (const bad of [-1, 1.5, 2147483648, NaN, "2", Infinity])
    assert.throws(() => sample({ mir: "m", seed: 99, chainId: bad }),
                  RangeError, "chainId " + String(bad));
  assert.equal(posted(), postsBeforeBad, "an invalid chainId reached a worker");
  dispose();

  // Repeat runs hitting keepsModel omit mir and dataJson and send modelId.
  {
    const before = postLog.length;
    await sample({ mir: "keep-id", data: { N: 1 }, seed: 1 });
    const first = postLog.slice(before).find((e) => e.msg.cmd === "run");
    assert.equal(first.msg.mir, "keep-id");
    assert.equal(first.msg.dataJson, "{\"N\":1}");
    assert.ok(Number.isInteger(first.msg.modelId));
    const beforeHit = postLog.length;
    await sample({ mir: "keep-id", data: { N: 1 }, seed: 2, chainId: 2 });
    const hit = postLog.slice(beforeHit).find((e) => e.msg.cmd === "run");
    assert.equal(hit.worker, first.worker);
    assert.equal(hit.msg.modelId, first.msg.modelId);
    assert.equal(hit.msg.mir, undefined, "cache hit must omit mir");
    assert.equal(hit.msg.dataJson, undefined, "cache hit must omit dataJson");
    dispose();
  }

  // diagnoseReport() prefers an idle worker without a cached model.
  {
    const before = postLog.length;
    await Promise.all([sample({ mir: "keep-diag", seed: 1 }),
                       preload({ chains: 2 })]);
    const modelWorker = postLog.slice(before)
        .find((e) => e.msg.cmd === "run").worker;
    const bareWorker = live().find((w) => !loadedStanc(w) && w !== modelWorker);
    assert.ok(modelWorker && bareWorker);
    const fit = await sample({ mir: "keep-diag", seed: 1 });
    fit.samplerStats = new Float64Array(7);
    const beforeDiag = postLog.length;
    await diagnoseReport(fit);
    const diagCall = postLog.slice(beforeDiag)
        .find((e) => e.msg.cmd === "diagnose");
    assert.equal(diagCall.worker, bareWorker,
                 "diagnoseReport must prefer an idle worker without a model");
    dispose();
  }

  // Invalid samples / warmup throw RangeError synchronously before posting.
  {
    const postsBeforeBadCounts = posted();
    for (const bad of [-1, 1.5, NaN, "10", Infinity]) {
      assert.throws(() => sample({ mir: "m", seed: 99, samples: bad }),
                    RangeError);
      assert.throws(() => sample({ mir: "m", seed: 99, warmup: bad }),
                    RangeError);
    }
    assert.equal(posted(), postsBeforeBadCounts);
    dispose();
  }

  // Uniform abort via worker.terminate() across NUTS, WALNUTS, and Pathfinder,
  // with zero SharedArrayBuffer cancel buffer attached.
  for (const sampler of ["nuts", "walnuts", "pathfinder"]) {
    const beforeTerms = terminations;
    const ac = new AbortController();
    const n = counted(ac.signal);
    const p = sample({ mir: "m", sampler, seed: 40, signal: ac.signal });
    await tick();
    const w = holder(40);
    const runMsg = w.posted[w.posted.length - 1];
    assert.equal(runMsg.cancel, undefined,
                 sampler + " must not attach a cancel SharedArrayBuffer");
    ac.abort();
    await assert.rejects(p, isAbort);
    assert.equal(w.terminated, true, sampler + " abort must terminate worker");
    assert.equal(terminations, beforeTerms + 1);
    assert.equal(n.added, n.removed);
    dispose();
  }

  // Isolated createRuntime() instances do not interfere on configure/dispose.
  {
    const rtA = createRuntime({ maxWorkers: 1 });
    const rtB = createRuntime({ maxWorkers: 2 });
    const aRun = rtA.sample({ mir: "m", seed: 101 });
    const bRun = rtB.sample({ mir: "keep-b", seed: 1 });
    await tick();
    const aWorker = holder(101);
    assert.ok(aWorker);
    const err = new Error("rtA disposed");
    rtA.dispose(err);
    await assert.rejects(aRun, (e) => e === err);
    assert.equal(aWorker.terminated, true);
    const bFit = await bRun;
    assert.deepEqual(Array.from(bFit.columns.x), [1.5]);
    assert.deepEqual(rtB.configure({ maxWorkers: 3 }), { maxWorkers: 3 });
    rtB.dispose();
  }

  // prepare() serializes data once across multi-chain model.sample(), and
  // model.dispose() sends releaseModel without terminating workers or killing
  // the compiler worker.
  {
    let serializations = 0;
    const data = {
      toJSON() {
        ++serializations;
        return { N: 1 };
      },
    };
    await preload({ chains: 1 });
    const compWorker = live().find(loadedStanc);
    const model = await prepare({ code: "keep-prep", data, seed: 1 });
    assert.equal(serializations, 1, "prepare must serialize data once");
    assert.equal(model.disposed, false);
    const fits = await Promise.all([1, 2].map((chainId) =>
        model.sample({ chainId })));
    assert.equal(fits.length, 2);
    assert.equal(serializations, 1, "model.sample must not re-serialize data");
    const samplingLive = live().filter((w) => w !== compWorker);
    assert.ok(samplingLive.length >= 1);
    const beforeTerms = terminations;
    const beforeRelease = postLog.length;
    model.dispose();
    assert.equal(model.disposed, true);
    model.dispose();  // idempotent
    assert.equal(terminations, beforeTerms,
                 "model.dispose must not terminate workers");
    assert.equal(compWorker.terminated, false,
                 "model.dispose must keep compiler worker alive");
    const releases = postLog.slice(beforeRelease)
        .filter((e) => e.msg.cmd === "releaseModel");
    assert.ok(releases.length >= 1,
              "model.dispose must post releaseModel to holding workers");
    assert.throws(() => model.sample({ chainId: 1 }), /disposed/);
    // Unrelated model stays cached on its worker.
    await sample({ mir: "keep-other", data: { N: 2 }, seed: 1 });
    const beforeHit = postLog.length;
    await sample({ mir: "keep-other", data: { N: 2 }, seed: 1 });
    const hit = postLog.slice(beforeHit).find((e) => e.msg.cmd === "run");
    assert.equal(hit.msg.mir, undefined);
    dispose();
  }

  // model.dispose() while a matching run is busy defers releaseModel until
  // the run finishes and does not keep the model cached.
  {
    const model = await prepare({ mir: "keep-busy", data: { N: 1 }, seed: 1 });
    const p = model.sample({ seed: 98 });
    await tick();
    const w = holder(98);
    assert.ok(w);
    const beforeRelease = postLog.length;
    model.dispose();
    assert.equal(postLog.slice(beforeRelease)
        .filter((e) => e.msg.cmd === "releaseModel").length, 0,
        "busy worker must defer releaseModel");
    w.reply();
    await p;
    const afterRelease = postLog.slice(beforeRelease)
        .filter((e) => e.msg.cmd === "releaseModel");
    assert.equal(afterRelease.length, 1,
                 "busy worker must emit releaseModel on completion");
    assert.equal(w.terminated, false);
    dispose();
  }

  // model.dispose() called immediately after model.sample() (same tick, before
  // prepareMsg runs) or while queued behind another run still releases the
  // model on completion and prevents reuse.
  {
    const beforeLog = postLog.length;
    const model = await prepare({ mir: "keep-pending", data: { N: 1 },
                                  seed: 1 });
    const p = model.sample({ samples: 0 });
    model.dispose();
    await p;
    const msgs = postLog.slice(beforeLog);
    const run = msgs.find((e) => e.msg.cmd === "run");
    const rel = msgs.find((e) => e.msg.cmd === "releaseModel");
    assert.ok(run && rel, "pending disposed sample must emit releaseModel");
    assert.equal(rel.msg.modelId, run.msg.modelId);
    const beforeNext = postLog.length;
    await sample({ mir: "keep-pending", data: { N: 1 }, seed: 1 });
    const nextRun = postLog.slice(beforeNext).find((e) => e.msg.cmd === "run");
    assert.equal(nextRun.msg.mir, "keep-pending",
                 "subsequent request must not reuse disposed model");
    assert.notEqual(nextRun.msg.modelId, run.msg.modelId);
    dispose();
  }
  {
    configure({ maxWorkers: 1 });
    const blocker = sample({ mir: "m", seed: 98 });
    await tick();
    const w = holder(98);
    assert.ok(w);
    const model = await prepare({ mir: "keep-queued", data: { N: 1 },
                                  seed: 1 });
    const beforeLog = postLog.length;
    const queued = model.sample({ samples: 0 });
    model.dispose();
    w.reply();
    await blocker;
    await queued;
    const msgs = postLog.slice(beforeLog);
    const run = msgs.find((e) => e.msg.cmd === "run");
    const rel = msgs.find((e) => e.msg.cmd === "releaseModel");
    assert.ok(run && rel, "queued disposed sample must emit releaseModel");
    assert.equal(rel.msg.modelId, run.msg.modelId);
    const beforeNext = postLog.length;
    await sample({ mir: "keep-queued", data: { N: 1 }, seed: 1 });
    const nextRun = postLog.slice(beforeNext).find((e) => e.msg.cmd === "run");
    assert.equal(nextRun.msg.mir, "keep-queued",
                 "subsequent request must not reuse disposed queued model");
    assert.notEqual(nextRun.msg.modelId, run.msg.modelId);
    configure({ maxWorkers: null });
    dispose();
  }

  // modelOnly defaults to true and propagates explicit false on compile;
  // run messages carry pure MIR only.
  {
    await compile({ code: "ok" });
    let lastCompile = postLog.filter((e) => e.msg.cmd === "compile").pop().msg;
    assert.equal(lastCompile.modelOnly, true);
    await compile({ code: "ok", modelOnly: false });
    lastCompile = postLog.filter((e) => e.msg.cmd === "compile").pop().msg;
    assert.equal(lastCompile.modelOnly, false);
    await sample({ code: "keep-m", seed: 99 });
    lastCompile = postLog.filter((e) => e.msg.cmd === "compile").pop().msg;
    assert.equal(lastCompile.modelOnly, true);
    let lastRunMsg = postLog.filter((e) => e.msg.cmd === "run").pop().msg;
    assert.equal(lastRunMsg.mir, "keep-m");
    assert.equal(lastRunMsg.code, undefined);
    assert.equal(lastRunMsg.stanc, undefined);
    await sample({ code: "keep-m", modelOnly: false, seed: 99 });
    lastCompile = postLog.filter((e) => e.msg.cmd === "compile").pop().msg;
    assert.equal(lastCompile.modelOnly, false);
    dispose();
  }

  // Regression tests for decoupled compiler worker & compile cache:
  // (b) Concurrent sample({ code }) compiles once on the compiler worker and
  //     never loads stanc3 in sampling workers.
  // (c) Repeat sample({ code }) hits the compile cache (ms.stanc === 0).
  {
    configure({ maxWorkers: 4 });
    const startLog = postLog.length;
    const fits = await Promise.all([1, 2, 3, 4].map((chainId) =>
        sample({ code: "keep-dedup", data: { N: 1 }, seed: 99, chainId })));
    assert.equal(fits.length, 4);
    const during = postLog.slice(startLog);
    const compiles = during.filter((e) => e.msg.cmd === "compile");
    const runs = during.filter((e) => e.msg.cmd === "run");
    assert.equal(compiles.length, 1, "concurrent sample({code}) compiles once");
    assert.equal(runs.length, 4);
    for (const r of runs) {
      assert.equal(r.msg.mir, "keep-dedup");
      assert.equal(r.msg.stanc, undefined);
      assert.ok(r.worker !== compiles[0].worker);
    }
    const repeatLog = postLog.length;
    const repeat = await sample({ code: "keep-dedup", data: { N: 1 },
                                  seed: 99, chainId: 1 });
    assert.equal(repeat.ms.stanc, 0, "repeat sample hits compile cache");
    assert.equal(repeat.ms.lower, 0);
    assert.equal(postLog.slice(repeatLog)
                     .filter((e) => e.msg.cmd === "compile").length, 0);
    dispose();
    configure({ maxWorkers: null });
  }

  // Aborting one caller sharing an in-flight compile keeps it running for
  // the other caller.
  {
    const ac1 = new AbortController();
    const p1 = compile({ code: "keep-shared", signal: ac1.signal });
    const p2 = compile({ code: "keep-shared" });
    ac1.abort();
    await assert.rejects(p1, isAbort);
    assert.equal((await p2).mir, "keep-shared");
    dispose();
  }

  // Aborting a sampling chain terminates only the sampling worker and keeps
  // the compiler worker alive.
  {
    await preload({ chains: 1 });
    const compWorker = live().find(loadedStanc);
    assert.ok(compWorker);
    const ac = new AbortController();
    const p = sample({ mir: "m", seed: 77, signal: ac.signal });
    await tick();
    const sampWorker = holder(77);
    assert.ok(sampWorker && sampWorker !== compWorker);
    ac.abort();
    await assert.rejects(p, isAbort);
    assert.equal(sampWorker.terminated, true);
    assert.equal(compWorker.terminated, false,
                 "sampling abort must keep compiler worker alive");
    // Compiler worker still serves requests without respawning.
    assert.equal((await compile({ code: "ok" })).mir, "m");
    assert.equal(compWorker.terminated, false);
    dispose();
  }

  // Regression: with a warm compile cache, calling sample({ code }) followed
  // immediately by dispose(reason) must reject with that reason and must not
  // spawn a sampling worker after the cached compile resolves.
  {
    await compile({ code: "keep-warm-dispose" });
    const why = new Error("disposed during warm sample");
    const later = new Error("second dispose");
    const beforeTerms = live().length;
    const p = sample({ code: "keep-warm-dispose", seed: 99 });
    dispose(why);
    assert.equal(live().length, 0);
    dispose(later);
    await assert.rejects(p, (e) => e === why);
    assert.equal(live().length, 0,
                 "warm sample must not restart a sampling worker after dispose");
    assert.ok(beforeTerms >= 1);
  }

  // Explicit Model lifecycle: free(), [Symbol.dispose](), clearModels(),
  // and hashed cache keys (repeat hits omit mir/dataJson; different data
  // misses and rebuilds; clearModels frees cached models without terminating
  // warmed workers).
  {
    configure({ maxWorkers: 1 });
    const m = await prepare({ mir: "keep-hash", data: { N: 1 }, seed: 99 });
    const s0 = postLog.length;
    await m.sample({ chainId: 1 });
    const first = postLog.slice(s0).find((e) => e.msg.cmd === "run");
    assert.equal(first.msg.mir, "keep-hash");
    assert.equal(first.msg.dataJson, "{\"N\":1}");
    const s1 = postLog.length;
    await m.sample({ chainId: 2 });
    const hit = postLog.slice(s1).find((e) => e.msg.cmd === "run");
    assert.equal(hit.msg.mir, undefined, "hashed cache hit must omit mir");
    assert.equal(hit.msg.dataJson, undefined,
                 "hashed cache hit must omit dataJson");
    const s2 = postLog.length;
    await sample({ mir: "keep-hash", data: { N: 2 }, seed: 99 });
    const miss = postLog.slice(s2).find((e) => e.msg.cmd === "run");
    assert.equal(miss.msg.mir, "keep-hash");
    assert.equal(miss.msg.dataJson, "{\"N\":2}");
    const workersBefore = live();
    assert.equal(workersBefore.length, 1);
    const s3 = postLog.length;
    clearModels();
    const rel = postLog.slice(s3).find((e) => e.msg.cmd === "releaseModel");
    assert.ok(rel, "clearModels must release cached worker model");
    assert.equal(workersBefore[0].terminated, false,
                 "clearModels must keep warmed worker alive");
    const s4 = postLog.length;
    await m.sample({ chainId: 3 });
    const afterClear = postLog.slice(s4).find((e) => e.msg.cmd === "run");
    assert.equal(afterClear.msg.mir, "keep-hash",
                 "run after clearModels must rebuild model");
    assert.equal(afterClear.worker, workersBefore[0],
                 "run after clearModels must reuse warmed worker");
    const s5 = postLog.length;
    m.free();
    m.free();
    assert.equal(m.disposed, true);
    assert.throws(() => m.sample({ chainId: 4 }), /disposed/);
    assert.equal(postLog.slice(s5).filter((e) => e.msg.cmd === "releaseModel")
                     .length, 1, "free() must be idempotent");
    if (typeof Symbol.dispose === "symbol") {
      const m2 = await prepare({ mir: "keep-sym", data: { N: 1 }, seed: 99 });
      await m2.sample();
      const s6 = postLog.length;
      m2[Symbol.dispose]();
      assert.equal(m2.disposed, true);
      assert.equal(postLog.slice(s6).filter((e) => e.msg.cmd === "releaseModel")
                       .length, 1, "[Symbol.dispose]() must release model");
    }
    dispose();
    configure({ maxWorkers: null });
  }

  completed = true;
  console.log("test_worker_abort: ok");
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
