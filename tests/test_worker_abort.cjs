// Cancelling a call through its AbortSignal: the promise rejects with the
// signal's reason, the worker that held the call is terminated and leaves
// the pool, and a later call gets a fresh worker. A worker that raises an
// error or a message error leaves the pool the same way. The workers here
// are stand-ins that never answer a run unless its seed is 99, or 98 when
// the test calls reply(), so no wasm build is needed.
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
// The next `failures` workers fail to start: their constructor throws.
let failures = 0;
let terminations = 0;
const done = () => ({ done: {
  names: ["x"], samples: 1, generatedStart: 1,
  columns: new Float64Array([1.5]).buffer,
  ms: { stanc: 0, lower: 0, sample: 0, total: 0 }, exactLp: true,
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
    created.push(this);
  }
  postMessage(msg) {
    assert.ok(!this.terminated, "message posted to a terminated worker");
    this.posted.push(msg);
    // A run that never finishes, and a broken worker never answers.
    if (this.broken || msg.seed !== 99) return;
    setTimeout(() => this.onmessage && this.onmessage({ data: done() }), 0);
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

  // A call that waits in the queue leaves it when aborted, and never runs.
  // Both workers are busy: one with `other`, one with seed 7.
  sample({ mir: "m", seed: 7, signal: rest.signal }).catch(() => {});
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
    const queuedFake = compile({ code: "x", signal: fake.signal });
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
      const wait = compile({ code: "x", signal: hidden.signal });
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

  completed = true;
  console.log("test_worker_abort: ok");
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
