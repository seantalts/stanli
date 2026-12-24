// stanli: full Stan in the browser. The custom stanc3 build (compiled to JS)
// turns Stan source into portable MIR, and a WASM build of the stanli runtime
// lowers it to an op graph and runs NUTS. Everything happens client side, off
// the main thread, in workers this module owns.
//
//   import { compile, sample } from "@seantalts/stanli";
//   const { mir } = await compile({ code });
//   const fits = await Promise.all([1, 2, 3, 4].map((chainId) =>
//       sample({ mir, data, seed: 1, chainId })));
//
// Compilation and sampling use separate worker roles so neither pays for the
// other:
// - One lazy singleton compiler worker loads only `stanli-compiler.js` (0 bytes
//   of WASM). It handles compile() sequentially with in-flight deduplication
//   and a small bounded LRU cache keyed by (code, modelOnly).
// - A pool of up to `maxWorkers` sampling workers loads only `stanli.js` /
//   `stanli.wasm` (0 bytes of stanc3). Each worker keeps the lowered model of
//   its last run, so a later sample() with the same MIR, data (and seed when
//   transformed data uses an RNG) skips building and JIT-compiling it again.
//
// sample({ code }) compiles once on the compiler worker and then dispatches
// pure MIR to the sampling pool. configure() changes the sampling pool size
// and dispose() terminates every worker and clears the compile cache.

const pool = [];
const waiters = [];
const defaultMaxWorkers = () => Math.max(
    2, Math.min(8, ((typeof navigator !== "undefined" &&
                     navigator.hardwareConcurrency) || 4)));
let maxWorkers = null;  // set on first use, so a later navigator counts
const limit = () => maxWorkers == null ? defaultMaxWorkers() : maxWorkers;

const COMPILE_CACHE_MAX = 4;
let compilerSlot = null;
const compilerQueue = [];
const compileCache = new Map();
const compileInFlight = new Map();
let disposeToken = { disposed: false, reason: undefined };

function cacheGet(key) {
  if (!compileCache.has(key)) return undefined;
  const val = compileCache.get(key);
  compileCache.delete(key);
  compileCache.set(key, val);
  return val;
}

function cacheSet(key, val) {
  compileCache.delete(key);
  compileCache.set(key, val);
  if (compileCache.size > COMPILE_CACHE_MAX)
    compileCache.delete(compileCache.keys().next().value);
}

// `reason` is why dispose() terminated it. `model` is the key of the model
// that the sampling worker keeps from its last run, or null.
function spawn() {
  const slot = { worker: new Worker(new URL("./worker.js", import.meta.url)),
                 busy: true, dead: false, cancel: null,
                 reason: undefined, model: null };
  pool.push(slot);
  return slot;
}

function claim(slot) {
  slot.busy = true;
  return Promise.resolve(slot);
}

// A signal that only the real abort of `signal` aborts. Another listener
// on `signal` could stop the abort event from reaching ours, and anyone
// can dispatch a synthetic "abort" event on it; neither reaches the
// dependent signal. Where AbortSignal.any is missing, the listeners
// below check `aborted` before they act.
function privateSignal(signal) {
  if (!signal) return null;
  return typeof AbortSignal !== "undefined" &&
      typeof AbortSignal.any === "function"
      ? AbortSignal.any([signal]) : signal;
}

function detachWorker(slot) {
  slot.cancel = null;
  slot.worker.onmessage = null;
  slot.worker.onerror = null;
  slot.worker.onmessageerror = null;
}

// A request that is still waiting for a sampling worker leaves the queue as
// soon as its signal aborts, so a stopped run gives up its place in line.
// An idle worker that keeps the model for `key` is taken first, then any idle
// worker, then a new worker while below `limit()`.
function acquire(signal, key) {
  const idle = pool.filter((s) => !s.busy);
  const preferred = (key && idle.find((s) => keepsModel(s, key))) || idle[0];
  if (preferred) return claim(preferred);
  if (pool.length < limit()) {
    try {
      return Promise.resolve(spawn());
    } catch (e) {
      return Promise.reject(e);
    }
  }
  return new Promise((resolve, reject) => {
    const done = () => {
      if (signal) signal.removeEventListener("abort", onAbort);
    };
    const waiter = {
      signal,
      give: (s) => { done(); resolve(s); },
      fail: (e) => { done(); reject(e); },
    };
    const onAbort = () => {
      if (!signal.aborted) return;
      done();
      const k = waiters.indexOf(waiter);
      if (k >= 0) waiters.splice(k, 1);
      reject(signal.reason);
    };
    if (signal) signal.addEventListener("abort", onAbort);
    waiters.push(waiter);
  });
}

// The next request in the queue. Signals can abort in an order that puts
// the abort of one request in the middle of another's, so a request whose
// signal has aborted but whose listener has not run yet fails here.
function nextWaiter() {
  while (waiters.length) {
    const w = waiters.shift();
    if (!w.signal || !w.signal.aborted) return w;
    w.fail(w.signal.reason);
  }
  return null;
}

// Whether the sampling worker in `slot` keeps the model that a run with `key`
// needs. The kept seed is null when the model does not depend on it.
function keepsModel(slot, key) {
  const m = slot.model;
  return !!m && m.mir === key.mir && m.dataJson === key.dataJson &&
      (m.seed === null || m.seed === key.seed);
}

function release(slot) {
  // configure() lowered the limit: the pool shrinks as workers come back.
  if (pool.length > limit()) {
    discard(slot);
    return;
  }
  const next = nextWaiter();
  if (next) next.give(slot);  // handed over still busy
  else slot.busy = false;
}

// Nothing can interrupt a worker in the middle of a run without a shared
// cancel flag, so cancelling terminates it and frees its place in the pool.
// The handlers come off first, so a reply that the worker already queued is
// dropped.
function discard(slot) {
  slot.dead = true;
  detachWorker(slot);
  slot.worker.terminate();
  const k = pool.indexOf(slot);
  if (k >= 0) pool.splice(k, 1);
}

function discardCompiler(slot) {
  slot.dead = true;
  detachWorker(slot);
  slot.worker.terminate();
  if (compilerSlot === slot) compilerSlot = null;
}

function drainCompilerQueue() {
  if ((compilerSlot && compilerSlot.busy) || !compilerQueue.length) return;
  const job = compilerQueue.shift();
  if (job.cancelled) {
    drainCompilerQueue();
    return;
  }
  let slot = compilerSlot;
  if (!slot || slot.dead) {
    try {
      slot = { worker: new Worker(new URL("./worker.js", import.meta.url)),
               busy: false, dead: false, hasStanc: false, cancel: null,
               reason: undefined };
      compilerSlot = slot;
    } catch (e) {
      job.reject(e);
      drainCompilerQueue();
      return;
    }
  }
  slot.busy = true;
  const finish = () => {
    if (!slot.dead) {
      detachWorker(slot);
      slot.busy = false;
    }
    drainCompilerQueue();
  };
  let started = false;
  const fail = (err) => {
    if (job.cancelled) return;
    job.cancelled = true;
    discardCompiler(slot);
    job.reject(err);
    drainCompilerQueue();
  };
  const cancel = (err) => {
    if (job.cancelled) return;
    job.cancelled = true;
    if (started) discardCompiler(slot);
    else if (!slot.dead) {
      detachWorker(slot);
      slot.busy = false;
    }
    job.reject(err);
    drainCompilerQueue();
  };
  job.setCancel(cancel);
  slot.cancel = fail;
  Promise.resolve().then(() => {
    if (job.cancelled) return;
    if (slot.dead) {
      job.cancelled = true;
      job.reject(slot.reason === undefined
          ? new Error("stanli: the compiler worker was terminated")
          : slot.reason);
      drainCompilerQueue();
      return;
    }
    if (job.msg.cmd === "preload" && slot.hasStanc) {
      job.resolve({ warmed: true, stanc: true, ms: { preload: 0 } });
      finish();
      return;
    }
    started = true;
    const w = slot.worker;
    w.onmessage = (e) => {
      const m = e.data;
      if (m.status) {
        if (job.onProgress) job.onProgress(m.status);
        return;
      }
      if (m.error) {
        if (m.stanc === true) slot.hasStanc = true;
        job.reject(new Error(m.error));
      } else {
        if (job.msg.stanc === true || job.msg.cmd === "compile")
          slot.hasStanc = true;
        job.resolve(m.done);
      }
      finish();
    };
    w.onerror = (e) => {
      fail(new Error("stanli worker: " + (e && e.message ||
                                          "failed to load")));
    };
    w.onmessageerror = () => {
      fail(new Error("stanli worker: a reply could not be deserialized"));
    };
    w.postMessage(job.msg);
  });
}

function enqueueCompiler(msg, opts) {
  let cancelFn = null;
  const promise = new Promise((resolve, reject) => {
    const job = {
      msg,
      onProgress: opts && opts.onProgress,
      cancelled: false,
      resolve: (v) => { job.cancelled = true; resolve(v); },
      reject: (e) => { job.cancelled = true; reject(e); },
      setCancel: (fn) => { cancelFn = fn; },
    };
    cancelFn = (err) => {
      if (job.cancelled) return;
      job.cancelled = true;
      const k = compilerQueue.indexOf(job);
      if (k >= 0) compilerQueue.splice(k, 1);
      reject(err);
    };
    compilerQueue.push(job);
    drainCompilerQueue();
  });
  if (opts && opts.setCancel) opts.setCancel((err) => cancelFn(err));
  return promise;
}

function preloadCompiler(opts) {
  const signal = privateSignal(opts.signal);
  if (signal && signal.aborted) return Promise.reject(signal.reason);
  if (compilerSlot && !compilerSlot.dead && compilerSlot.hasStanc)
    return Promise.resolve({ warmed: true, stanc: true, ms: { preload: 0 } });
  let cancelJob = null;
  let onAbort = null;
  const detach = () => {
    if (onAbort) signal.removeEventListener("abort", onAbort);
    onAbort = null;
  };
  const jobPromise = enqueueCompiler(
      { cmd: "preload", stanc: true, wasm: false },
      { onProgress: opts.onProgress,
        setCancel: (fn) => { cancelJob = fn; } });
  if (!signal) return jobPromise;
  return new Promise((resolve, reject) => {
    onAbort = () => {
      if (!signal.aborted) return;
      detach();
      if (cancelJob) cancelJob(signal.reason);
      reject(signal.reason);
    };
    signal.addEventListener("abort", onAbort);
    jobPromise.then(resolve, reject).finally(detach);
  });
}

// Grace period for a cooperatively-cancelled worker to exit its C poll_cb
// before falling back to worker.terminate().
const CANCEL_FALLBACK_MS = 5000;

// Opportunistic 4-byte SharedArrayBuffer flag for cooperative abort via
// Atomics.store / Atomics.load inside stanli_sample_poll_cb. Returns null
// when SharedArrayBuffer is unavailable (e.g. non-isolated static hosts),
// in which case cancellation falls back to worker.terminate().
function createCancelBuffer() {
  if (typeof SharedArrayBuffer !== "function" ||
      typeof Atomics === "undefined" ||
      typeof Atomics.store !== "function" ||
      typeof Atomics.load !== "function")
    return null;
  try {
    const sab = new SharedArrayBuffer(4);
    Atomics.store(new Int32Array(sab), 0, 0);
    return sab;
  } catch {
    return null;
  }
}

// Fresh workers take the free places for the requests in the queue; each
// loads the runtime again on first use. A request whose worker cannot be
// created fails with that error instead of waiting for good.
function refill() {
  while (pool.length < limit()) {
    const next = nextWaiter();
    if (!next) return;
    let slot;
    try {
      slot = spawn();
    } catch (e) {
      next.fail(e);
      continue;
    }
    next.give(slot);
  }
}

// `opts.signal` is an optional AbortSignal. Aborting it rejects the
// request with the signal's reason (an AbortError unless the caller gave
// another) and terminates the worker if the request already holds one (unless
// cooperative SharedArrayBuffer cancel succeeds). Once the worker has
// answered, an abort changes nothing. A run passes the key of its model as
// `opts.modelKey`.
function request(msg, opts) {
  const signal = privateSignal(opts.signal);
  if (signal && signal.aborted) return Promise.reject(signal.reason);
  const key = opts.modelKey || null;
  return acquire(signal, key).then((slot) => {
    // dispose() can terminate the worker before this call reaches it.
    if (slot.dead) {
      throw slot.reason === undefined
          ? new Error("stanli: the worker was terminated") : slot.reason;
    }
    if (signal && signal.aborted) {
      release(slot);
      throw signal.reason;
    }
    const w = slot.worker;
    const cancelBuf = signal && msg.cmd === "run" ? createCancelBuffer() : null;
    const cancelView = cancelBuf ? new Int32Array(cancelBuf) : null;
    let cancelReady = false;
    let cancelSent = false;
    let cancelTimer = null;
    let onAbort = null;
    const detach = () => {
      if (cancelTimer !== null) {
        clearTimeout(cancelTimer);
        cancelTimer = null;
      }
      if (onAbort) signal.removeEventListener("abort", onAbort);
      onAbort = null;
      detachWorker(slot);
    };
    return new Promise((resolve, reject) => {
      const settle = (f, x) => {
        detach();
        f(x);
      };
      w.onmessage = (e) => {
        const m = e.data;
        if (typeof m.cancelReady === "boolean") {
          cancelReady = m.cancelReady;
          return;
        }
        if (m.status) {
          if (!cancelSent && opts.onProgress) opts.onProgress(m.status);
          return;
        }
        if (m.liveMeta || m.live) {
          if (!cancelSent && opts.onLive) opts.onLive(m);
          return;
        }
        if (m.cancelled) {
          if (key && typeof m.tdRng === "boolean")
            slot.model = { ...key, seed: m.tdRng ? key.seed : null };
          settle(reject, signal && signal.aborted
              ? signal.reason : new Error("stanli: the run was cancelled"));
          return;
        }
        // A run leaves its model in the worker when it succeeds, and none
        // when it fails.
        if (m.error) {
          if (key) slot.model = null;
          settle(reject, cancelSent && signal && signal.aborted
              ? signal.reason : new Error(m.error));
        } else {
          if (key)
            slot.model = { ...key, seed: m.done.tdRng ? key.seed : null };
          if (cancelSent && signal && signal.aborted)
            settle(reject, signal.reason);
          else
            settle(resolve, m.done);
        }
      };
      // A worker that fails, whether it never loaded or it cannot deliver
      // a reply, may never answer again. It leaves the pool like an aborted
      // one, and a fresh worker takes its place for the queue.
      const fail = (err) => {
        detach();
        discard(slot);
        reject(err);
        refill();
      };
      w.onerror = (e) => {
        fail(new Error("stanli worker: " + (e && e.message ||
                                            "failed to load")));
      };
      w.onmessageerror = () => {
        fail(new Error("stanli worker: a reply could not be deserialized"));
      };
      if (signal) {
        onAbort = () => {
          if (!signal.aborted) return;
          if (cancelView) Atomics.store(cancelView, 0, 1);
          if (cancelView && cancelReady) {
            if (cancelSent) return;
            cancelSent = true;
            cancelTimer = setTimeout(() => {
              cancelTimer = null;
              fail(signal.reason);
            }, CANCEL_FALLBACK_MS);
            return;
          }
          fail(signal.reason);
        };
        signal.addEventListener("abort", onAbort);
      }
      slot.cancel = fail;
      w.postMessage(cancelBuf ? { ...msg, cancel: cancelBuf } : msg);
    }).finally(() => {
      detach();
      if (!slot.dead) release(slot);
    });
  });
}

/** Load the heavy artifacts before they are needed. Resolves when the
 * dedicated compiler worker holds the parsed stanc3 compiler (without WASM)
 * and `chains` sampling workers hold the instantiated WASM runtime (without
 * stanc3), so a later compile() or sample() starts at full speed instead of
 * paying fetch+parse on the user's click. Safe to call more than once; warmed
 * workers are reused without reloading.
 * @param {object} [opts]
 * @param {number} [opts.chains=2] Sampling workers to warm.
 * @param {function} [opts.onProgress]
 * @param {AbortSignal} [opts.signal]
 */
export function preload(opts) {
  const o = opts || {};
  const n = Math.max(1, Math.min(limit(), o.chains || 2));
  const jobs = [preloadCompiler(o)];
  for (let k = 0; k < n; ++k)
    jobs.push(request({ cmd: "preload", stanc: false, wasm: true }, o));
  return Promise.all(jobs);
}

/** Set how many sampling workers the pool may hold. The default is the
 * hardware's concurrency, between 2 and 8. A lower limit takes effect as busy
 * workers finish; idle workers above it are terminated at once.
 * @param {object} opts
 * @param {number} [opts.maxWorkers]  A positive integer, or null for the
 *   default.
 * @returns {{maxWorkers: number}} The limit now in force. */
export function configure(opts) {
  const o = opts || {};
  if ("maxWorkers" in o) {
    const n = o.maxWorkers;
    if (n != null && (!Number.isInteger(n) || n < 1))
      throw new RangeError("maxWorkers must be a positive integer or null");
    maxWorkers = n == null ? null : n;
    for (const slot of pool.filter((s) => !s.busy)) {
      if (pool.length <= limit()) break;
      discard(slot);
    }
    refill();
  }
  return { maxWorkers: limit() };
}

/** Terminate the compiler worker and every sampling worker in the pool, and
 * clear the compile cache. Calls that are running or waiting reject with
 * `reason` (an Error by default). A later call starts fresh workers.
 * @param {*} [reason] */
export function dispose(reason) {
  const err = reason === undefined
      ? new Error("stanli: the worker pool was disposed") : reason;
  const oldToken = disposeToken;
  oldToken.disposed = true;
  oldToken.reason = err;
  disposeToken = { disposed: false, reason: undefined };
  compileCache.clear();
  compileInFlight.clear();
  for (const job of compilerQueue.splice(0)) job.reject(err);
  if (compilerSlot) {
    const slot = compilerSlot;
    slot.reason = err;
    if (slot.cancel) slot.cancel(err);
    else discardCompiler(slot);
  }
  for (const w of waiters.splice(0)) w.fail(err);
  for (const slot of pool.slice()) {
    slot.reason = err;
    if (slot.cancel) slot.cancel(err);
    else discard(slot);
  }
}

function startCompileJob(key, code, modelOnly) {
  let active = null;
  let lastStatus = null;
  let settled = false;
  const subscribers = new Set();
  const onProgress = (status) => {
    lastStatus = status;
    for (const sub of subscribers) {
      if (sub.onProgress) sub.onProgress(status);
    }
  };
  const promise = enqueueCompiler(
      { cmd: "compile", code, modelOnly, stanc: true },
      { onProgress,
        setCancel: (fn) => { active = fn; } })
      .then((done) => {
        settled = true;
        if (compileInFlight.get(key) === job) compileInFlight.delete(key);
        const entry = { mir: done.mir, warnings: done.warnings || [] };
        cacheSet(key, entry);
        return { mir: entry.mir, warnings: entry.warnings,
                 ms: done.ms || { stanc: 0 } };
      }, (err) => {
        settled = true;
        if (compileInFlight.get(key) === job) compileInFlight.delete(key);
        throw err;
      });
  // Individual callers may abort and detach while the shared job still settles.
  promise.catch(() => {});
  const job = {
    promise,
    subscribers,
    get lastStatus() { return lastStatus; },
    cancel(reason) {
      if (settled) return;
      settled = true;
      if (compileInFlight.get(key) === job) compileInFlight.delete(key);
      if (active) active(reason);
    },
  };
  compileInFlight.set(key, job);
  return job;
}

/** Compile Stan source to portable MIR on the dedicated compiler worker (which
 * loads only stanc3, not the WASM runtime). Concurrent identical calls share
 * one compile, and recent results are cached in memory until dispose().
 * @param {Object} opts
 * @param {string} opts.code
 * @param {boolean} [opts.modelOnly=true]  When true (default), allow the
 *   compiler to prune user-defined functions unreachable from the model.
 *   Pass false to keep standalone functions for export.
 * @param {function(string)} [opts.onProgress]  Stage announcements.
 * @param {AbortSignal} [opts.signal]  Aborting it stops waiting for the
 *   compile; the compiler worker is interrupted only when no other caller
 *   shares the same in-flight compile.
 * @returns {Promise<{mir: string, warnings: string[],
 *                    ms: {stanc: number}}>}
 *   `warnings` are the compiler's warnings. */
export function compile(opts) {
  const signal = privateSignal(opts.signal);
  if (signal && signal.aborted) return Promise.reject(signal.reason);
  const modelOnly = opts.modelOnly !== false;
  const key = (modelOnly ? "1:" : "0:") + opts.code;
  const cached = cacheGet(key);
  if (cached)
    return Promise.resolve({ mir: cached.mir, warnings: cached.warnings.slice(),
                             ms: { stanc: 0 } });
  const job = compileInFlight.get(key) ||
      startCompileJob(key, opts.code, modelOnly);
  const sub = { onProgress: opts.onProgress || null };
  job.subscribers.add(sub);
  if (job.lastStatus && sub.onProgress) sub.onProgress(job.lastStatus);
  return new Promise((resolve, reject) => {
    let onAbort = null;
    const detach = () => {
      job.subscribers.delete(sub);
      if (onAbort) signal.removeEventListener("abort", onAbort);
      onAbort = null;
    };
    if (signal) {
      onAbort = () => {
        if (!signal.aborted) return;
        detach();
        if (!job.subscribers.size) job.cancel(signal.reason);
        reject(signal.reason);
      };
      signal.addEventListener("abort", onAbort);
    }
    job.promise.then(
        (res) => {
          detach();
          if (signal && signal.aborted) reject(signal.reason);
          else resolve({ mir: res.mir, warnings: res.warnings.slice(),
                         ms: { ...res.ms } });
        },
        (err) => {
          detach();
          reject(err);
        });
  });
}

// A chain id as CmdStan takes it: an integer from 0 to 2^31 - 1.
function chainIdOption(value) {
  if (value == null) return 1;
  if (!Number.isInteger(value) || value < 0 || value > 2147483647)
    throw new RangeError("chainId must be an integer from 0 to 2147483647");
  return value;
}

function pathfinderInitOptions(value) {
  if (value == null) return null;
  if (typeof value !== "object" || Array.isArray(value))
    throw new TypeError("pathfinderInit must be an options object");
  const intKeys = ["numIterations", "numElboDraws", "historySize"];
  const known = new Set([...intKeys, "initRadius"]);
  const unknown = Object.keys(value).filter((key) => !known.has(key));
  if (unknown.length)
    throw new RangeError("unknown pathfinderInit option" +
                         (unknown.length > 1 ? "s" : "") + ": " +
                         unknown.join(", "));
  const out = {};
  for (const name of intKeys) {
    if (name in value) {
      if (!Number.isInteger(value[name]) ||
          value[name] < -2147483648 || value[name] > 2147483647)
        throw new RangeError(
            `pathfinderInit ${name} must be a positive integer`);
      out[name] = value[name];
    }
  }
  if ("initRadius" in value) {
    if (typeof value.initRadius !== "number")
      throw new RangeError(
          "pathfinderInit initRadius must be finite and nonnegative");
    out.initRadius = value.initRadius;
  }
  return out;
}

/** Compile (unless `mir` is given) and draw from the posterior.
 *
 * @param {Object} opts
 * @param {string} [opts.code]     Stan source (compiled in the worker by
 *   stanc3, which loads lazily on first use).
 * @param {boolean} [opts.modelOnly=true]  When compiling `opts.code`, allow
 *   stanc3 to prune unreachable user-defined functions (default true). Pass
 *   false to keep standalone functions.
 * @param {string} [opts.mir]      Precompiled MIR (from `compile()`, or
 *   from `stan_to_mir()` in the Python package). When given, the compiler
 *   does not load: the runtime alone is ~1.5 MB gzipped.
 * @param {Object|string} [opts.data]  Data as an object or JSON text.
 * @param {number} [opts.seed=1]       Run seed: transformed-data RNG at
 *   model construction (as CmdStan seeds it), then sampler and GQ RNG.
 * @param {number} [opts.chainId=1]    Which chain of the run this is, an
 *   integer from 0 to 2147483647. Chains of one run share `seed` and take
 *   chain ids 1, 2, ..., as in CmdStan, Python and R: each chain then
 *   gets its own sampler stream, and all chains see the same
 *   transformed data.
 * @param {number} [opts.warmup=1000]
 * @param {number} [opts.samples=1000]
 * @param {number} [opts.delta=0.8]    Adaptation target acceptance (NUTS).
 * @param {Object} [opts.pathfinderInit]  Generate the NUTS start with
 *   single-path Pathfinder. `{}` uses defaults; supported keys are
 *   `numIterations`, `numElboDraws`, `historySize`, and `initRadius`.
 *   The seed and chain id control both stages. NUTS only; no PSIS
 *   resampling.
 * @param {string} [opts.sampler="nuts"]  "nuts", "walnuts" (within-orbit
 *   adaptive step-length NUTS, arXiv:2506.18746), or "pathfinder"
 *   (a normal approximation fitted along an L-BFGS path). Pathfinder
 *   ignores warmup and delta, treats `samples` as its draw count, and
 *   returns an extra `pathfinder` block.
 * @param {number} [opts.maxError]     WALNUTS only: largest drift in the
 *   joint log density allowed across one macro step before the step is
 *   halved within the trajectory. Omit for the runtime default (0.5).
 * @param {function(string)} [opts.onProgress]  Stage announcements.
 * @param {function(Object)} [opts.onLive]  Streaming draws while NUTS
 *   runs: {liveMeta: {names, warmup, samples}} once per call, then
 *   {live: {phase: "warmup"|"sampling", i, nCon?, rows?}} where rows is
 *   a transferred ArrayBuffer of constrained draws, nCon wide. A message
 *   comes after the first transition and after the last transition of
 *   each phase. Between those, a message comes only when at least 100 ms
 *   have passed since the previous one, so the last warmup message
 *   starts the interval for the first draws. A chunk of draws also goes
 *   out early once it holds 20 rows or 65536 numbers, whichever is fewer
 *   rows (at least one row).
 *   Pathfinder streams {live: {phase: "path", iter, lp}} instead, one
 *   message per L-BFGS iterate.
 * @param {AbortSignal} [opts.signal]  Aborting it stops the run: the
 *   promise rejects with the signal's reason (an AbortError by default).
 *   When SharedArrayBuffer is available and the worker is inside a polling
 *   sampler loop (NUTS, WALNUTS, or Pathfinder), Stop cancels cooperatively
 *   via Atomics so
 *   the warmed worker stays alive and reusable; otherwise (or before polling
 *   begins / on timeout) the worker is terminated and replaced. A call still
 *   waiting for a worker never starts.
 * @returns {Promise<{names: string[], samples: number, generatedStart: number,
 *                    columns: Object<string, Float64Array>,
 *                    exactLp: boolean,
 *                    sampler: string, maxDepth: number|null,
 *                    samplerStats: Float64Array|null,
 *                    pathfinder?: {path: {iter, lp}[], khat: number,
 *                                  selectedIter: number,
 *                                  selectedElbo: number,
 *                                  elapsedMs: number},
 *                    ms: {stanc: number, lower: number, sample: number,
 *                         total: number}}>}
 *   One column per CSV column CmdStan would write: constrained
 *   parameters, transformed parameters, and generated quantities.
 *   NUTS also returns post-warmup samplerStats in draw-major order:
 *   lp__, accept_stat__, stepsize__, treedepth__, n_leapfrog__,
 *   divergent__, energy__, and `maxDepth`, the maximum treedepth the run
 *   used. Other methods return null for samplerStats and maxDepth.
 */
// JSON.stringify writes null for a non-finite number, which Stan's data
// reader rejects. It takes these quoted tokens.
function stanNumber(key, value) {
  if (typeof value !== "number" || Number.isFinite(value)) return value;
  if (Number.isNaN(value)) return "NaN";
  return value > 0 ? "Infinity" : "-Infinity";
}

export function sample(opts) {
  const sampler = opts.sampler === "walnuts" || opts.sampler === "pathfinder"
      ? opts.sampler : "nuts";
  const pathfinderInit = pathfinderInitOptions(opts.pathfinderInit);
  const chainId = chainIdOption(opts.chainId);
  if (pathfinderInit && sampler !== "nuts")
    throw new RangeError("pathfinderInit is available only with NUTS");
  const dataJson = typeof opts.data === "string"
      ? opts.data
      : JSON.stringify(opts.data || {}, stanNumber);
  const seed = opts.seed == null ? 1 : opts.seed;
  const signal = privateSignal(opts.signal);
  const runOnPool = (mir, stancMs) => {
    // The worker builds the model from the seed as an unsigned 32-bit integer.
    const modelKey = { mir, dataJson, seed: seed >>> 0 };
    return request({
      cmd: "run",
      mir,
      live: !!opts.onLive,
      dataJson,
      seed,
      chainId,
      warmup: opts.warmup == null ? 1000 : opts.warmup,
      samples: opts.samples == null ? 1000 : opts.samples,
      delta: opts.delta == null ? 0.8 : opts.delta,
      sampler,
      maxError: opts.maxError == null ? 0 : opts.maxError,
      pathfinderInit,
    }, { ...opts, signal, modelKey }).then((done) => {
      const { names, samples, generatedStart, exactLp, pathfinder,
              sampler, maxDepth } = done;
      const ms = stancMs > 0
          ? { ...done.ms, stanc: done.ms.stanc + stancMs,
              total: done.ms.total + stancMs }
          : done.ms;
      const flat = new Float64Array(done.columns);
      const columns = {};
      names.forEach((name, i) => {
        columns[name] = flat.subarray(i * samples, (i + 1) * samples);
      });
      const samplerStats = done.samplerStats
          ? new Float64Array(done.samplerStats) : null;
      return { names, samples, generatedStart, columns, ms, exactLp,
               pathfinder, sampler, maxDepth, samplerStats };
    });
  };
  if (opts.mir) return runOnPool(opts.mir, 0);
  const token = disposeToken;
  return compile({ code: opts.code, modelOnly: opts.modelOnly !== false,
                   signal, onProgress: opts.onProgress })
      .then((compiled) => {
        if (token.disposed) throw token.reason;
        if (signal && signal.aborted) throw signal.reason;
        return runOnPool(compiled.mir, compiled.ms && compiled.ms.stanc || 0);
      });
}

/** Diagnose one NUTS fit, or an array of chains from the same model and
 * configuration. Returns the native R/Python diagnostic report as text,
 * using only post-warmup draws. Inputs are copied, never transferred away.
 * WALNUTS and Pathfinder do not expose the required sampler statistics.
 * `opts.signal` cancels it, as in sample().
 * @returns {Promise<string>} */
export async function diagnose(fits, opts) {
  return (await diagnoseReport(fits, opts)).text;
}

/** diagnose(), with the report's verdict as numbers: `failed` checks and
 * `unavailable` ones, which could not be computed.
 * @returns {Promise<{text: string, failed: number, unavailable: number}>} */
export async function diagnoseReport(fits, opts) {
  const chains = Array.isArray(fits) ? fits : [fits];
  const first = chains[0];
  if (!first || !Number.isInteger(first.samples) || first.samples < 1 ||
      !Array.isArray(first.names) || !first.names.length)
    throw new Error("diagnose requires nonempty NUTS draws");
  for (const fit of chains) {
    if (!fit || fit.sampler !== "nuts" || fit.samples !== first.samples ||
        fit.maxDepth !== first.maxDepth || !Number.isInteger(fit.maxDepth) ||
        fit.maxDepth < 1 || !Array.isArray(fit.names) ||
        fit.names.length !== first.names.length ||
        fit.names.some((name, j) => name !== first.names[j]) ||
        !(fit.samplerStats instanceof Float64Array) ||
        fit.samplerStats.length !== first.samples * 7 ||
        !fit.columns || first.names.some((name) =>
          !(fit.columns[name] instanceof Float64Array) ||
          fit.columns[name].length !== first.samples))
      throw new Error("diagnose requires matching NUTS chains with sampler statistics");
  }
  return request({ cmd: "diagnose", names: first.names, samples: first.samples,
                   maxDepth: first.maxDepth,
                   chains: chains.map((fit) => fit.columns),
                   stats: chains.map((fit) => fit.samplerStats) },
                 { signal: opts && opts.signal });
}
