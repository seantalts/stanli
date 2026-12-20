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
// Workers pool up to the hardware's concurrency, so independent calls --
// one chain each -- run simultaneously. Compiling once and passing `mir`
// keeps the 3.0 MB compiler in a single worker (or out of the page entirely,
// if the model's MIR was saved from an earlier compile()). Calls that need
// the compiler go to a worker that already has it when one is idle, and
// calls that do not go to other workers first. configure() changes the pool size and dispose()
// terminates every worker, so that a page can free their memory.
//
// A worker keeps the model of its last run, so a later sample() with the
// same model and data skips building and compiling it again. Such a call
// goes to that worker when it is idle.

const pool = [];
const waiters = [];
const defaultMaxWorkers = () => Math.max(
    2, Math.min(8, ((typeof navigator !== "undefined" &&
                     navigator.hardwareConcurrency) || 4)));
let maxWorkers = null;  // set on first use, so a later navigator counts
const limit = () => maxWorkers == null ? defaultMaxWorkers() : maxWorkers;

// `hasStanc` is true once the worker has answered with stanc3 loaded.
// `stancPending` is true while it holds a request that loads stanc3; a
// failed or cancelled request clears it, so a later preload() tries again.
// `reason` is why dispose() terminated it. `model` is the key of the model
// that the worker keeps from its last run, or null.
function spawn(loadsStanc) {
  const slot = { worker: new Worker(new URL("./worker.js", import.meta.url)),
                 busy: true, dead: false, hasStanc: false,
                 stancPending: !!loadsStanc, cancel: null,
                 reason: undefined, model: null };
  pool.push(slot);
  return slot;
}

// The slot is marked at once, so that a call in the same tick (a second
// preload(), say) already sees which worker will have the compiler.
function claim(slot, loadsStanc) {
  slot.busy = true;
  if (loadsStanc) slot.stancPending = true;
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

// A request that is still waiting for a worker leaves the queue as soon
// as its signal aborts, so a stopped run gives up its place in line.
// A waiter is handed a slot, or the error that kept it from getting one.
// An idle worker that keeps the model for `key` is taken first, and among
// several, one that has the compiler exactly when `wantStanc` asks for it.
// Then, with `wantStanc`, an idle worker that has the compiler; without it,
// an idle worker without the compiler, then a new worker, and only then the
// compiler's worker. A waiter takes the first worker freed.
function acquire(signal, wantStanc, loadsStanc, key) {
  const idle = pool.filter((s) => !s.busy);
  const keepers = key ? idle.filter((s) => keepsModel(s, key)) : [];
  const preferred = keepers.find((s) => s.hasStanc === wantStanc) ||
      keepers[0] || idle.find((s) => s.hasStanc === wantStanc);
  if (preferred) return claim(preferred, loadsStanc);
  if (wantStanc && idle.length) return claim(idle[0], loadsStanc);
  if (pool.length < limit()) {
    try {
      return Promise.resolve(spawn(loadsStanc));
    } catch (e) {
      return Promise.reject(e);
    }
  }
  if (idle.length) return claim(idle[0], loadsStanc);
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

// Whether the worker in `slot` keeps the model that a run with `key` needs.
// The kept seed is null when the model does not depend on it.
function keepsModel(slot, key) {
  const m = slot.model;
  return !!m && m.mir === key.mir && m.code === key.code &&
      m.modelOnly === key.modelOnly &&
      m.dataJson === key.dataJson && (m.seed === null || m.seed === key.seed);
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
  slot.cancel = null;
  slot.worker.onmessage = null;
  slot.worker.onerror = null;
  slot.worker.onmessageerror = null;
  slot.worker.terminate();
  const k = pool.indexOf(slot);
  if (k >= 0) pool.splice(k, 1);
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
// another) and terminates the worker if the request already holds one.
// Once the worker has answered, an abort changes nothing. `msg.stanc`
// says whether the request loads stanc3 in its worker, and
// `opts.wantStanc` overrides which worker it would rather have. A run
// passes the key of its model as `opts.modelKey`.
function request(msg, opts) {
  const signal = privateSignal(opts.signal);
  if (signal && signal.aborted) return Promise.reject(signal.reason);
  const loadsStanc = msg.stanc === true;
  const wantStanc = opts.wantStanc == null ? loadsStanc : opts.wantStanc;
  const key = opts.modelKey || null;
  return acquire(signal, wantStanc, loadsStanc, key).then((slot) => {
    // A waiter is handed its slot unmarked.
    if (loadsStanc) slot.stancPending = true;
    const unmark = () => { if (loadsStanc) slot.stancPending = false; };
    // dispose() can terminate the worker before this call reaches it.
    if (slot.dead) {
      unmark();
      throw slot.reason === undefined
          ? new Error("stanli: the worker was terminated") : slot.reason;
    }
    if (signal && signal.aborted) {
      unmark();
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
      w.onmessage = null;
      w.onerror = null;
      w.onmessageerror = null;
      slot.cancel = null;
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
          if (m.stanc === true) slot.hasStanc = true;
          if (key && typeof m.tdRng === "boolean")
            slot.model = { ...key, seed: m.tdRng ? key.seed : null };
          settle(reject, signal && signal.aborted
              ? signal.reason : new Error("stanli: the run was cancelled"));
          return;
        }
        // An error reply says whether the worker has the compiler, since
        // the error may have come from loading it.
        // A run leaves its model in the worker when it succeeds, and none
        // when it fails.
        if (m.error) {
          if (m.stanc === true) slot.hasStanc = true;
          if (key) slot.model = null;
          settle(reject, cancelSent && signal && signal.aborted
              ? signal.reason : new Error(m.error));
        } else {
          if (loadsStanc) slot.hasStanc = true;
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
      unmark();
      if (!slot.dead) release(slot);
    });
  });
}

/** Load the heavy artifacts before they are needed. Resolves when one
 * worker holds the parsed stanc3 compiler and `chains - 1` more hold the
 * instantiated wasm runtime, so a later compile() or sample() starts at
 * full speed instead of paying the fetch+parse on the user's click.
 * Safe to call more than once; the pool reuses warmed workers, and once a
 * worker has the compiler no other worker loads it for preload().
 * @param {object} [opts]
 * @param {number} [opts.chains=2] Workers to warm (first gets stanc3).
 * @param {function} [opts.onProgress]
 * @param {AbortSignal} [opts.signal]
 */
export function preload(opts) {
  const o = opts || {};
  const n = Math.max(1, Math.min(limit(), o.chains || 2));
  // A worker that is still loading the compiler counts, so that two
  // preload() calls in one tick load it once.
  const loaded = pool.some((s) => !s.dead && (s.hasStanc || s.stancPending));
  const jobs = [request({ cmd: "preload", stanc: !loaded },
                        { ...o, wantStanc: true })];
  for (let k = 1; k < n; ++k)
    jobs.push(request({ cmd: "preload", stanc: false }, o));
  return Promise.all(jobs);
}

/** Set how many workers the pool may hold. The default is the hardware's
 * concurrency, between 2 and 8. A lower limit takes effect as busy workers
 * finish; idle workers above it are terminated at once.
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

/** Terminate every worker in the pool, which frees their WASM memory.
 * Calls that are running or waiting for a worker reject with `reason`
 * (an Error by default). A later call starts fresh workers.
 * @param {*} [reason] */
export function dispose(reason) {
  const err = reason === undefined
      ? new Error("stanli: the worker pool was disposed") : reason;
  for (const w of waiters.splice(0)) w.fail(err);
  for (const slot of pool.slice()) {
    slot.reason = err;
    if (slot.cancel) slot.cancel(err);
    else discard(slot);
  }
}

/** Compile Stan source to portable MIR (one worker loads stanc3).
 * @param {Object} opts
 * @param {string} opts.code
 * @param {boolean} [opts.modelOnly=true]  When true (default), allow the
 *   compiler to prune user-defined functions unreachable from the model.
 *   Pass false to keep standalone functions for export.
 * @param {AbortSignal} [opts.signal]  Aborting it stops the compile, as
 *   in sample().
 * @returns {Promise<{mir: string, warnings: string[],
 *                    ms: {stanc: number}}>}
 *   `warnings` are the compiler's warnings. */
export function compile(opts) {
  const modelOnly = opts.modelOnly !== false;
  return request({ cmd: "compile", code: opts.code, modelOnly, stanc: true },
                 opts);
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
  // The model a run needs. Stan source compiles to the same MIR every time,
  // so either one names it. The worker builds the model from the seed as
  // an unsigned 32-bit integer.
  const modelOnly = opts.mir ? null : opts.modelOnly !== false;
  const modelKey = { mir: opts.mir || null, code: opts.mir ? null : opts.code,
                     modelOnly, dataJson, seed: seed >>> 0 };
  return request({
    cmd: "run",
    code: opts.code,
    mir: opts.mir,
    modelOnly: modelOnly !== false,
    stanc: !opts.mir,  // without MIR, the worker compiles with stanc3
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
  }, { ...opts, modelKey }).then((done) => {
    const { names, samples, generatedStart, ms, exactLp, pathfinder,
            sampler, maxDepth } = done;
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
