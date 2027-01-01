// stanli: full Stan in the browser. The custom stanc3 build (compiled to JS)
// turns Stan source into portable MIR, and a WASM build of the stanli runtime
// lowers it to an op graph and runs NUTS. Everything happens client side, off
// the main thread, in workers this module owns.
//
//   import { compile, prepare, sample, createRuntime } from "@seantalts/stanli";
//   const model = await prepare({ code, data, seed: 1 });
//   const fits = await Promise.all([1, 2, 3, 4].map((chainId) =>
//       model.sample({ chainId })));
//   model.dispose();
//
// Compilation and sampling use separate worker pools over the same worker
// script so neither pays for the other:
// - A singleton compiler pool (limit 1) loads only `stanli-compiler.js` (0
//   bytes of WASM). It handles compile() sequentially with in-flight
//   deduplication and a small bounded LRU cache keyed by (code, modelOnly).
// - A sampling pool of up to `maxWorkers` workers loads only `stanli.js` /
//   `stanli.wasm` (0 bytes of stanc3). This module is authoritative for model
//   residency: each build miss receives a monotonic `modelId`, and repeat runs
//   hitting the cached model omit `mir` and `dataJson` from postMessage.
//
// Use createRuntime() for isolated instances, or call the top-level exports
// which delegate to a lazy default runtime.

const COMPILE_CACHE_MAX = 4;

// BEGIN GENERATED ABI META (tools/gen_python_abi.py)
const STANLI_N_SAMPLER_COLS = 7;
// END GENERATED ABI META
const defaultMaxWorkers = () => Math.max(
    2, Math.min(8, ((typeof navigator !== "undefined" &&
                     navigator.hardwareConcurrency) || 4)));

// A signal that only the real abort of `signal` aborts. Another listener
// on `signal` could stop the abort event from reaching ours, and anyone
// can dispatch a synthetic "abort" event on it; neither reaches the
// dependent signal. Where AbortSignal.any is missing, listenAbort() checks
// `aborted` before it acts.
function privateSignal(signal) {
  if (!signal) return null;
  return typeof AbortSignal !== "undefined" &&
      typeof AbortSignal.any === "function"
      ? AbortSignal.any([signal]) : signal;
}

// Attach an abort listener with synthetic-event guarding and return an
// idempotent detach function so add/remove counts stay balanced.
function listenAbort(signal, onAbort) {
  if (!signal) return () => {};
  let active = true;
  const handler = () => {
    if (!active || !signal.aborted) return;
    detach();
    onAbort();
  };
  const detach = () => {
    if (!active) return;
    active = false;
    signal.removeEventListener("abort", handler);
  };
  signal.addEventListener("abort", handler);
  return detach;
}

function detachWorker(slot) {
  slot.cancel = null;
  slot.worker.onmessage = null;
  slot.worker.onerror = null;
  slot.worker.onmessageerror = null;
}

// Unified worker pool shared by the singleton compiler worker (limit 1) and
// the sampling pool (limit maxWorkers).
function createWorkerPool({ limit, selectSlot, beforePost, prepareMsg,
                            onReply, onRelease }) {
  const slots = [];
  const waiters = [];

  function spawn() {
    const slot = {
      worker: new Worker(new URL("./worker.js", import.meta.url)),
      busy: true,
      dead: false,
      cancel: null,
      reason: undefined,
      hasStanc: false,
      model: null,
      inFlightModel: null,
      pendingReleaseId: null,
    };
    slots.push(slot);
    return slot;
  }

  function nextWaiter() {
    while (waiters.length) {
      const w = waiters.shift();
      if (!w.signal || !w.signal.aborted) return w;
      w.fail(w.signal.reason);
    }
    return null;
  }

  function discard(slot) {
    slot.dead = true;
    slot.pendingReleaseId = null;
    slot.inFlightModel = null;
    detachWorker(slot);
    slot.worker.terminate();
    const k = slots.indexOf(slot);
    if (k >= 0) slots.splice(k, 1);
  }

  function acquire(signal, key) {
    const idle = slots.filter((s) => !s.busy);
    const preferred = idle.length
        ? (selectSlot ? selectSlot(idle, key) : idle[0])
        : null;
    if (preferred) {
      preferred.busy = true;
      return Promise.resolve(preferred);
    }
    if (slots.length < limit()) {
      try {
        return Promise.resolve(spawn());
      } catch (e) {
        return Promise.reject(e);
      }
    }
    return new Promise((resolve, reject) => {
      let detach = () => {};
      const waiter = {
        signal,
        give: (s) => { detach(); resolve(s); },
        fail: (e) => { detach(); reject(e); },
      };
      detach = listenAbort(signal, () => {
        const k = waiters.indexOf(waiter);
        if (k >= 0) waiters.splice(k, 1);
        reject(signal.reason);
      });
      waiters.push(waiter);
    });
  }

  function release(slot) {
    if (onRelease) onRelease(slot);
    // configure() lowered the limit: the pool shrinks as workers come back.
    if (slots.length > limit()) {
      discard(slot);
      return;
    }
    const next = nextWaiter();
    if (next) next.give(slot);  // handed over still busy
    else slot.busy = false;
  }

  function refill() {
    while (slots.length < limit()) {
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

  function trimIdle() {
    for (const slot of slots.filter((s) => !s.busy)) {
      if (slots.length <= limit()) break;
      discard(slot);
    }
    refill();
  }

  function request(msg, opts) {
    const o = opts || {};
    const signal = privateSignal(o.signal);
    if (signal && signal.aborted) return Promise.reject(signal.reason);
    return acquire(signal, o.key || null).then((slot) => {
      // dispose() can terminate the worker before this call reaches it.
      if (slot.dead) {
        throw slot.reason === undefined
            ? new Error("stanli: the worker was terminated") : slot.reason;
      }
      if (signal && signal.aborted) {
        release(slot);
        throw signal.reason;
      }
      if (beforePost) {
        const shortcut = beforePost(slot, msg, o);
        if (shortcut) {
          release(slot);
          return shortcut.done;
        }
      }
      const w = slot.worker;
      let detachAbort = () => {};
      const detach = () => {
        detachAbort();
        detachAbort = () => {};
        detachWorker(slot);
      };
      return new Promise((resolve, reject) => {
        const settle = (f, x) => {
          detach();
          f(x);
        };
        const fail = (err) => {
          detach();
          discard(slot);
          reject(err);
          refill();
        };
        w.onmessage = (e) => {
          const m = e.data;
          if (m.status) {
            if (o.onProgress) o.onProgress(m.status);
            return;
          }
          if (m.liveMeta || m.live) {
            if (o.onLive) o.onLive(m);
            return;
          }
          if (onReply) onReply(slot, msg, m, o);
          if (m.error) settle(reject, new Error(m.error));
          else settle(resolve, m.done);
        };
        w.onerror = (e) => {
          fail(new Error("stanli worker: " + (e && e.message ||
                                              "failed to load")));
        };
        w.onmessageerror = () => {
          fail(new Error("stanli worker: a reply could not be deserialized"));
        };
        detachAbort = listenAbort(signal, () => fail(signal.reason));
        slot.cancel = fail;
        const payload = prepareMsg ? prepareMsg(slot, msg, o) : msg;
        w.postMessage(payload);
      }).finally(() => {
        detach();
        if (!slot.dead) release(slot);
      });
    });
  }

  function dispose(err) {
    for (const w of waiters.splice(0)) w.fail(err);
    for (const slot of slots.slice()) {
      slot.reason = err;
      if (slot.cancel) slot.cancel(err);
      else discard(slot);
    }
  }

  return { slots, request, refill, trimIdle, dispose };
}

// Synchronous 128-bit content digest (plus exact length) so main-thread
// worker slot caches can match compiled MIR and serialized data without
// retaining multi-MB raw strings after a request is posted.
function digestString(s) {
  const str = String(s);
  const len = str.length;
  let h0 = 0x811c9dc5 ^ len;
  let h1 = 0x9e3779b9 ^ len;
  let h2 = 0x85ebca6b ^ len;
  let h3 = 0xc2b2ae35 ^ len;
  for (let i = 0; i < len; ++i) {
    const c = str.charCodeAt(i);
    h0 = Math.imul(h0 ^ c, 0x01000193);
    h1 = Math.imul(h1 ^ (c + i), 0x85ebca6b);
    h2 = Math.imul(h2 ^ ((c << 7) | (c >>> 9)), 0xc2b2ae35);
    h3 = Math.imul(h3 ^ (c + 0x9e3779b9), 0x27d4eb2f);
    h1 = (h1 << 13) | (h1 >>> 19);
    h2 = (h2 << 15) | (h2 >>> 17);
  }
  h0 = Math.imul(h0 ^ (h0 >>> 16), 0x85ebca6b);
  h1 = Math.imul(h1 ^ (h1 >>> 13), 0xc2b2ae35);
  h2 = Math.imul(h2 ^ (h2 >>> 16), 0x27d4eb2f);
  h3 = Math.imul(h3 ^ (h3 >>> 15), 0x01000193);
  return len + ":" + (h0 >>> 0).toString(16) + ":" + (h1 >>> 0).toString(16) +
      ":" + (h2 >>> 0).toString(16) + ":" + (h3 >>> 0).toString(16);
}

// Whether the sampling worker in `slot` keeps the model that a run with `key`
// needs. The kept seed is null when the model does not depend on it.
function keepsModel(slot, key) {
  const m = slot.model;
  return !!m && m.mirHash === key.mirHash && m.dataHash === key.dataHash &&
      (m.seed === null || m.seed === key.seed);
}

// A chain id as CmdStan takes it: an integer from 0 to 2^31 - 1.
function chainIdOption(value) {
  if (value == null) return 1;
  if (!Number.isInteger(value) || value < 0 || value > 2147483647)
    throw new RangeError("chainId must be an integer from 0 to 2147483647");
  return value;
}

function nonNegIntOption(name, value, fallback) {
  if (value == null) return fallback;
  if (!Number.isInteger(value) || value < 0 || value > 2147483647)
    throw new RangeError(`${name} must be a non-negative integer`);
  return value;
}

function seedOption(value, fallback) {
  if (value == null) return fallback;
  if (!Number.isInteger(value) || value < 0 || value > 4294967295)
    throw new RangeError("seed must be an integer from 0 to 4294967295");
  return value;
}

function samplerOption(value) {
  if (value == null || value === "nuts") return "nuts";
  if (value === "walnuts" || value === "pathfinder") return value;
  throw new RangeError(`unknown sampler ${JSON.stringify(value)}`);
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

// JSON.stringify writes null for a non-finite number, which Stan's data
// reader rejects (it takes these quoted tokens), and drops the sign of -0.
function stanNumber(key, value) {
  if (typeof value !== "number" || Number.isFinite(value)) return value;
  if (Number.isNaN(value)) return "NaN";
  return value > 0 ? "Infinity" : "-Infinity";
}

function stringifyStanValue(value, seen, key) {
  if (value != null && typeof value.toJSON === "function")
    value = value.toJSON(key);
  value = stanNumber(key, value);
  if (value === null) return "null";
  const t = typeof value;
  if (t === "number")
    return Object.is(value, -0) ? "-0.0" : JSON.stringify(value);
  if (t === "string" || t === "boolean") return JSON.stringify(value);
  if (t !== "object") return undefined;
  if (value instanceof Number) {
    const n = stanNumber(key, value.valueOf());
    return typeof n === "number"
        ? (Object.is(n, -0) ? "-0.0" : JSON.stringify(n))
        : JSON.stringify(n);
  }
  if (value instanceof String) return JSON.stringify(value.valueOf());
  if (value instanceof Boolean) return JSON.stringify(value.valueOf());
  if (seen.has(value))
    throw new TypeError("Converting circular structure to JSON");
  seen.add(value);
  try {
    if (Array.isArray(value)) {
      const parts = new Array(value.length);
      for (let i = 0; i < value.length; ++i) {
        const item = stringifyStanValue(value[i], seen, String(i));
        parts[i] = item === undefined ? "null" : item;
      }
      return "[" + parts.join(",") + "]";
    }
    const parts = [];
    for (const k of Object.keys(value)) {
      const item = stringifyStanValue(value[k], seen, k);
      if (item !== undefined) parts.push(JSON.stringify(k) + ":" + item);
    }
    return "{" + parts.join(",") + "}";
  } finally {
    seen.delete(value);
  }
}

function serializeData(data) {
  if (typeof data === "string") return data;
  const out = stringifyStanValue(data || {}, new Set(), "");
  return out === undefined ? "{}" : out;
}

/** Create an isolated stanli runtime with its own compiler worker, sampling
 * worker pool, and compile cache. Disposing or configuring one runtime never
 * affects another.
 * @param {object} [opts]
 * @param {number|null} [opts.maxWorkers]  Sampling worker pool limit.
 */
export function createRuntime(opts) {
  let maxWorkers = null;  // set on first use, so a later navigator counts
  const limit = () => maxWorkers == null ? defaultMaxWorkers() : maxWorkers;
  let nextModelId = 1;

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

  const compilerPool = createWorkerPool({
    limit: () => 1,
    beforePost(slot, msg) {
      if (msg.cmd === "preload" && slot.hasStanc)
        return { done: { warmed: true, stanc: true, ms: { preload: 0 } } };
      return null;
    },
    onReply(slot, msg, m) {
      if (m.error) {
        if (m.stanc === true) slot.hasStanc = true;
      } else if (msg.stanc === true || msg.cmd === "compile") {
        slot.hasStanc = true;
      }
    },
  });

  const samplingPool = createWorkerPool({
    limit,
    selectSlot(idle, key) {
      if (key) return idle.find((s) => keepsModel(s, key)) || idle[0];
      // For model-less requests such as diagnoseReport(), prefer an idle worker
      // without a cached WASM model so aborting it does not discard a model.
      return idle.find((s) => !s.model) || idle[0];
    },
    prepareMsg(slot, msg, o) {
      const key = o.key;
      if (!key) return msg;
      if (keepsModel(slot, key)) {
        const modelId = slot.model.id;
        slot.inFlightModel = { id: modelId, mirHash: key.mirHash,
                               dataHash: key.dataHash, seed: key.seed };
        if (o.modelState && o.modelState.disposed)
          slot.pendingReleaseId = modelId;
        // Cache hit: omit mir and dataJson to avoid cross-thread cloning.
        return { ...msg, modelId };
      }
      const modelId = nextModelId++;
      slot.inFlightModel = { id: modelId, mirHash: key.mirHash,
                             dataHash: key.dataHash, seed: key.seed };
      if (o.modelState && o.modelState.disposed)
        slot.pendingReleaseId = modelId;
      return { ...msg, modelId, mir: key.mir, dataJson: key.dataJson };
    },
    onReply(slot, msg, m, o) {
      if (!o.key) return;
      const inflight = slot.inFlightModel;
      slot.inFlightModel = null;
      if (m.error) {
        slot.model = null;
        if (inflight && slot.pendingReleaseId === inflight.id)
          slot.pendingReleaseId = null;
      } else if (inflight) {
        if (slot.pendingReleaseId === inflight.id ||
            (o.modelState && o.modelState.disposed)) {
          slot.pendingReleaseId = inflight.id;
          slot.model = null;
        } else {
          slot.model = {
            id: inflight.id,
            mirHash: inflight.mirHash,
            dataHash: inflight.dataHash,
            seed: m.done.tdRng ? inflight.seed : null,
          };
        }
      }
    },
    onRelease(slot) {
      if (slot.pendingReleaseId != null) {
        const modelId = slot.pendingReleaseId;
        slot.pendingReleaseId = null;
        if (!slot.dead)
          slot.worker.postMessage({ cmd: "releaseModel", modelId });
      }
    },
  });

  function releaseMatchingModels(matches) {
    for (const slot of samplingPool.slots) {
      if (slot.dead) continue;
      if (slot.busy) {
        if (slot.inFlightModel && matches(slot.inFlightModel)) {
          slot.pendingReleaseId = slot.inFlightModel.id;
        } else if (slot.model && matches(slot.model)) {
          slot.pendingReleaseId = slot.model.id;
          slot.model = null;
        }
      } else if (slot.model && matches(slot.model)) {
        const modelId = slot.model.id;
        slot.model = null;
        slot.worker.postMessage({ cmd: "releaseModel", modelId });
      }
    }
  }

  function startCompileJob(key, code, modelOnly) {
    const ac = new AbortController();
    let lastStatus = null;
    let settled = false;
    const subscribers = new Set();
    const onProgress = (status) => {
      lastStatus = status;
      for (const sub of subscribers) {
        if (sub.onProgress) sub.onProgress(status);
      }
    };
    const promise = compilerPool.request(
        { cmd: "compile", code, modelOnly, stanc: true },
        { signal: ac.signal, onProgress })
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
    // Individual callers may abort and detach while the shared job settles.
    promise.catch(() => {});
    const job = {
      promise,
      subscribers,
      get lastStatus() { return lastStatus; },
      cancel(reason) {
        if (settled) return;
        settled = true;
        if (compileInFlight.get(key) === job) compileInFlight.delete(key);
        ac.abort(reason);
      },
    };
    compileInFlight.set(key, job);
    return job;
  }

  function compile(compileOpts) {
    const signal = privateSignal(compileOpts.signal);
    if (signal && signal.aborted) return Promise.reject(signal.reason);
    const modelOnly = compileOpts.modelOnly !== false;
    const key = (modelOnly ? "1:" : "0:") + compileOpts.code;
    const cached = cacheGet(key);
    if (cached)
      return Promise.resolve({ mir: cached.mir,
                               warnings: cached.warnings.slice(),
                               ms: { stanc: 0 } });
    const job = compileInFlight.get(key) ||
        startCompileJob(key, compileOpts.code, modelOnly);
    const sub = { onProgress: compileOpts.onProgress || null };
    job.subscribers.add(sub);
    if (job.lastStatus && sub.onProgress) sub.onProgress(job.lastStatus);
    return new Promise((resolve, reject) => {
      const detachAbort = listenAbort(signal, () => {
        job.subscribers.delete(sub);
        if (!job.subscribers.size) job.cancel(signal.reason);
        reject(signal.reason);
      });
      const detach = () => {
        job.subscribers.delete(sub);
        detachAbort();
      };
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

  function runOnPool(mir, dataJson, seed, runOpts, stancMs, hashes) {
    const sampler = runOpts.sampler === "walnuts" ||
        runOpts.sampler === "pathfinder" ? runOpts.sampler : "nuts";
    const pathfinderInit = pathfinderInitOptions(runOpts.pathfinderInit);
    const chainId = chainIdOption(runOpts.chainId);
    const warmup = nonNegIntOption("warmup", runOpts.warmup, 1000);
    const samples = nonNegIntOption("samples", runOpts.samples, 1000);
    if (pathfinderInit && sampler !== "nuts")
      throw new RangeError("pathfinderInit is available only with NUTS");
    const seedU32 = seed >>> 0;
    const mirHash = hashes ? hashes.mirHash : digestString(mir);
    const dataHash = hashes ? hashes.dataHash : digestString(dataJson);
    const modelKey = { mir, dataJson, mirHash, dataHash, seed: seedU32 };
    return samplingPool.request({
      cmd: "run",
      live: !!runOpts.onLive,
      seed,
      chainId,
      warmup,
      samples,
      delta: runOpts.delta == null ? 0.8 : runOpts.delta,
      sampler,
      maxError: runOpts.maxError == null ? 0 : runOpts.maxError,
      pathfinderInit,
    }, { ...runOpts, key: modelKey }).then((done) => {
      const { names, samples: nSamples, generatedStart, pathfinder,
              sampler: usedSampler, maxDepth } = done;
      const ms = stancMs > 0
          ? { ...done.ms, stanc: stancMs,
              total: done.ms.total + stancMs }
          : done.ms;
      const flat = new Float64Array(done.columns);
      const columns = {};
      names.forEach((name, i) => {
        columns[name] = flat.subarray(i * nSamples, (i + 1) * nSamples);
      });
      const samplerStats = done.samplerStats
          ? new Float64Array(done.samplerStats) : null;
      return { names, samples: nSamples, generatedStart, columns, ms,
               pathfinder, sampler: usedSampler, maxDepth, samplerStats };
    });
  }

  function makeModel(mir, dataJson, seed) {
    const modelState = { disposed: false };
    const defaultSeedU32 = seed >>> 0;
    const ownedSeeds = new Set([defaultSeedU32]);
    const hashes = { mirHash: digestString(mir),
                     dataHash: digestString(dataJson) };
    const release = () => {
      if (modelState.disposed) return;
      modelState.disposed = true;
      releaseMatchingModels((m) =>
        m.mirHash === hashes.mirHash && m.dataHash === hashes.dataHash &&
        (m.seed === null || ownedSeeds.has(m.seed)));
    };
    const handle = {
      get mir() { return mir; },
      get dataJson() { return dataJson; },
      get seed() { return seed; },
      get disposed() { return modelState.disposed; },
      sample(sampleOpts) {
        if (modelState.disposed)
          throw new Error("stanli: the model was disposed");
        const s = sampleOpts || {};
        const runSeed = seedOption(s.seed, seed);
        samplerOption(s.sampler);
        nonNegIntOption("warmup", s.warmup, 1000);
        nonNegIntOption("samples", s.samples, 1000);
        chainIdOption(s.chainId);
        ownedSeeds.add(runSeed);
        return runOnPool(mir, dataJson, runSeed, { ...s, modelState }, 0,
                         hashes);
      },
      free: release,
      dispose: release,
    };
    if (typeof Symbol !== "undefined" && typeof Symbol.dispose === "symbol")
      handle[Symbol.dispose] = release;
    return handle;
  }

  function prepare(prepOpts) {
    const o = prepOpts || {};
    const dataJson = serializeData(o.data);
    const seed = seedOption(o.seed, 1);
    const signal = privateSignal(o.signal);
    if (signal && signal.aborted) return Promise.reject(signal.reason);
    if (o.mir) return Promise.resolve(makeModel(o.mir, dataJson, seed));
    const token = disposeToken;
    return compile({ code: o.code, modelOnly: o.modelOnly !== false,
                     signal, onProgress: o.onProgress })
        .then((compiled) => {
          if (token.disposed) throw token.reason;
          if (signal && signal.aborted) throw signal.reason;
          return makeModel(compiled.mir, dataJson, seed);
        });
  }

  function sample(sampleOpts) {
    const sampler = samplerOption(sampleOpts.sampler);
    const pathfinderInit = pathfinderInitOptions(sampleOpts.pathfinderInit);
    chainIdOption(sampleOpts.chainId);
    nonNegIntOption("warmup", sampleOpts.warmup, 1000);
    nonNegIntOption("samples", sampleOpts.samples, 1000);
    if (pathfinderInit && sampler !== "nuts")
      throw new RangeError("pathfinderInit is available only with NUTS");
    const dataJson = serializeData(sampleOpts.data);
    const seed = seedOption(sampleOpts.seed, 1);
    if (sampleOpts.mir)
      return runOnPool(sampleOpts.mir, dataJson, seed, sampleOpts, 0);
    const signal = privateSignal(sampleOpts.signal);
    const token = disposeToken;
    return compile({ code: sampleOpts.code,
                     modelOnly: sampleOpts.modelOnly !== false,
                     signal, onProgress: sampleOpts.onProgress })
        .then((compiled) => {
          if (token.disposed) throw token.reason;
          if (signal && signal.aborted) throw signal.reason;
          return runOnPool(compiled.mir, dataJson, seed, sampleOpts,
                           compiled.ms && compiled.ms.stanc || 0);
        });
  }

  async function diagnoseReport(fits, diagOpts) {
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
          fit.samplerStats.length !== first.samples * STANLI_N_SAMPLER_COLS ||
          !fit.columns || first.names.some((name) =>
            !(fit.columns[name] instanceof Float64Array) ||
            fit.columns[name].length !== first.samples))
        throw new Error(
            "diagnose requires matching NUTS chains with sampler statistics");
    }
    return samplingPool.request(
        { cmd: "diagnose", names: first.names, samples: first.samples,
          maxDepth: first.maxDepth,
          chains: chains.map((fit) => fit.columns),
          stats: chains.map((fit) => fit.samplerStats) },
        { signal: diagOpts && diagOpts.signal });
  }

  async function diagnose(fits, diagOpts) {
    return (await diagnoseReport(fits, diagOpts)).text;
  }

  function preload(preloadOpts) {
    const o = preloadOpts || {};
    const signal = privateSignal(o.signal);
    if (signal && signal.aborted) return Promise.reject(signal.reason);
    const n = Math.max(1, Math.min(limit(), o.chains || 2));
    const jobs = [compilerPool.request(
        { cmd: "preload", stanc: true, wasm: false },
        { signal, onProgress: o.onProgress })];
    for (let k = 0; k < n; ++k)
      jobs.push(samplingPool.request(
          { cmd: "preload", stanc: false, wasm: true },
          { signal, onProgress: o.onProgress }));
    return Promise.all(jobs);
  }

  function configure(cfgOpts) {
    const o = cfgOpts || {};
    if ("maxWorkers" in o) {
      const n = o.maxWorkers;
      if (n != null && (!Number.isInteger(n) || n < 1))
        throw new RangeError("maxWorkers must be a positive integer or null");
      maxWorkers = n == null ? null : n;
      samplingPool.trimIdle();
    }
    return { maxWorkers: limit() };
  }

  function clearModels() {
    releaseMatchingModels(() => true);
  }

  function dispose(reason) {
    const err = reason === undefined
        ? new Error("stanli: the worker pool was disposed") : reason;
    const oldToken = disposeToken;
    oldToken.disposed = true;
    oldToken.reason = err;
    disposeToken = { disposed: false, reason: undefined };
    compileCache.clear();
    compileInFlight.clear();
    compilerPool.dispose(err);
    samplingPool.dispose(err);
  }

  if (opts && "maxWorkers" in opts) configure({ maxWorkers: opts.maxWorkers });

  return { compile, prepare, sample, diagnose, diagnoseReport, preload,
           configure, clearModels, dispose };
}

let defaultRuntime = null;
function runtime() {
  if (!defaultRuntime) defaultRuntime = createRuntime();
  return defaultRuntime;
}

/** Load the heavy artifacts before they are needed.
 * @param {object} [opts]
 * @param {number} [opts.chains=2] Sampling workers to warm.
 * @param {function} [opts.onProgress]
 * @param {AbortSignal} [opts.signal] */
export function preload(opts) {
  return runtime().preload(opts);
}

/** Set how many sampling workers the pool may hold.
 * @param {object} opts
 * @param {number|null} [opts.maxWorkers]
 * @returns {{maxWorkers: number}} */
export function configure(opts) {
  return runtime().configure(opts);
}

/** Free every cached model instance held by sampling workers without
 * terminating the warmed workers or clearing the compile cache. */
export function clearModels() {
  return runtime().clearModels();
}

/** Terminate the compiler worker and every sampling worker in the pool, and
 * clear the compile cache.
 * @param {*} [reason] */
export function dispose(reason) {
  return runtime().dispose(reason);
}

/** Compile Stan source to portable MIR on the dedicated compiler worker.
 * @param {Object} opts
 * @returns {Promise<{mir: string, warnings: string[], ms: {stanc: number}}>} */
export function compile(opts) {
  return runtime().compile(opts);
}

/** Compile (unless `mir` is given) and serialize `data` once, returning an
 * explicit Model handle with `sample(opts)` and `dispose()`.
 * @param {Object} opts
 * @returns {Promise<{mir: string, dataJson: string, seed: number,
 *                    disposed: boolean, sample: function, dispose: function}>} */
export function prepare(opts) {
  return runtime().prepare(opts);
}

/** Compile (unless `mir` is given) and draw from the posterior.
 * @param {Object} opts
 * @returns {Promise<Object>} */
export function sample(opts) {
  return runtime().sample(opts);
}

/** Diagnose one NUTS fit, or an array of chains from the same model.
 * @returns {Promise<string>} */
export function diagnose(fits, opts) {
  return runtime().diagnose(fits, opts);
}

/** diagnose(), with the report's verdict as numbers.
 * @returns {Promise<{text: string, failed: number, unavailable: number}>} */
export function diagnoseReport(fits, opts) {
  return runtime().diagnoseReport(fits, opts);
}
