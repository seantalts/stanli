// Verify js/worker.js frees all WASM heap buffers, model handles, and function
// table entries on both success and failure paths, uses structLayout for
// stanli_model_opts, rejects negative counts, and calls _stanli_constrain only
// once per draw in live WALNUTS when write_array is not used. Every WASM
// allocation is checked: a null malloc is out of memory and nothing is
// written at address 0, a size past 32 bits never reaches malloc, and a
// failed constrain call fails the run. A runtime that fails to load once is
// loaded again by the next request that needs it, and compile/preload with
// wasm: false never import stanli.js. The diagnostics text and counts come
// from one native call, NUTS passes no per-chain report buffer, and the chain
// id of a request reaches every sampler. A worker keeps the model of its last
// successful run for the next run that can use it, never holds two models at
// once, and keeps none after a failed run; run requests without MIR reject
// without evicting the kept model.
//
//   node tests/test_worker_leaks.cjs js/worker.js
"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const workerPath = path.resolve(process.argv[2] || "js/worker.js");

function makeMockWasm(overrides = {}) {
  const buf = new ArrayBuffer(1 << 20);
  const u8 = new Uint8Array(buf);
  const f64 = new Float64Array(buf);
  let nextPtr = 64;
  const liveAllocs = new Map();
  const liveModels = new Set();
  const liveFns = new Map();
  let nextModel = 100;
  let modelsBuilt = 0;
  // How many models a clean worker may still hold: the one it keeps for
  // the next run.
  let cachedModels = 0;
  let nextFn = 1;
  let constrainCalls = 0;
  let diagnoseCalls = 0;
  // The chain id each native entry point received, by entry point.
  const chainIds = {};
  const sawChain = (fn, id) => { (chainIds[fn] ||= []).push(id); };
  let lastModelOptsSeed = null;
  // Every size passed to malloc, and how many calls returned a block.
  const mallocSizes = [];
  let mallocs = 0;
  // Address 0 holds a sentinel: nothing may write there.
  const SENTINEL = 1234.5;
  f64[0] = SENTINEL;

  const alloc = (bytes) => {
    mallocSizes.push(bytes);
    // The k-th call (from 0) fails, as malloc does when WASM memory is
    // exhausted.
    if (mallocs++ === overrides.failMallocAt) return 0;
    if (Number(bytes) === 0 && overrides.zeroMallocNull) return 0;
    const n = Math.max(8, Number(bytes));
    assert(n > 0 && n < (1 << 18), "unexpected malloc size: " + bytes);
    const ptr = (nextPtr + 7) & ~7;
    nextPtr = ptr + ((n + 7) & ~7);
    liveAllocs.set(ptr, n);
    return ptr;
  };
  const writeCString = (ptr, s, maxLen) => {
    const enc = Buffer.from(s + "\0", "utf8");
    const n = Math.min(enc.length, maxLen);
    u8.set(enc.subarray(0, n), ptr);
    u8[ptr + n - 1] = 0;
  };
  const readCString = (ptr) => {
    let end = ptr;
    while (u8[end] !== 0) ++end;
    return Buffer.from(buf, ptr, end - ptr).toString("utf8");
  };

  const layouts = [
    ["stanli_model_opts", "struct_size", 0, 4, 24],
    ["stanli_model_opts", "seed", 4, 4, 24],
    ["stanli_model_opts", "threads_per_chain", 8, 4, 24],
    ["stanli_model_opts", "execution_report", 12, 4, 24],
    ["stanli_model_opts", "parallel_write_array", 16, 4, 24],
    ["stanli_model_opts", "parallel_blas", 20, 4, 24],
    ["stanli_sample_opts", "struct_size", 0, 4, 48],
    ["stanli_sample_opts", "seed", 4, 4, 48],
    ["stanli_sample_opts", "chains", 8, 4, 48],
    ["stanli_sample_opts", "chain_id", 12, 4, 48],
    ["stanli_sample_opts", "warmup", 16, 4, 48],
    ["stanli_sample_opts", "samples", 20, 4, 48],
    ["stanli_sample_opts", "inits", 24, 4, 48],
    ["stanli_sample_opts", "delta", 32, 8, 48],
    ["stanli_sample_opts", "max_depth", 40, 4, 48],
    ["stanli_sample_opts", "refresh", 44, 4, 48],
    ["stanli_metric_opts", "struct_size", 0, 4, 16],
    ["stanli_metric_opts", "adapt_engaged", 4, 4, 16],
    ["stanli_pathfinder_init_opts", "struct_size", 0, 4, 24],
    ["stanli_pathfinder_init_opts", "num_iterations", 4, 4, 24],
    ["stanli_pathfinder_init_opts", "num_elbo_draws", 8, 4, 24],
    ["stanli_pathfinder_init_opts", "history_size", 12, 4, 24],
    ["stanli_pathfinder_init_opts", "init_radius", 16, 8, 24],
    ["stanli_pathfinder_opts", "struct_size", 0, 4, 128],
    ["stanli_pathfinder_opts", "seed", 4, 4, 128],
    ["stanli_pathfinder_opts", "chain_id", 8, 4, 128],
    ["stanli_pathfinder_opts", "num_paths", 12, 4, 128],
    ["stanli_pathfinder_opts", "num_draws", 16, 4, 128],
    ["stanli_walnuts_opts", "struct_size", 0, 4, 56],
    ["stanli_walnuts_opts", "seed", 4, 4, 56],
    ["stanli_walnuts_opts", "chains", 8, 4, 56],
    ["stanli_walnuts_opts", "chain_id", 12, 4, 56],
    ["stanli_walnuts_opts", "warmup", 16, 4, 56],
    ["stanli_walnuts_opts", "samples", 20, 4, 56],
    ["stanli_walnuts_opts", "max_error", 24, 8, 56],
    ["stanli_walnuts_opts", "init_radius", 32, 8, 56],
    ["stanli_walnuts_opts", "init", 40, 4, 56],
    ["stanli_walnuts_opts", "num_threads", 44, 4, 56],
    ["stanli_walnuts_opts", "refresh", 48, 4, 56],
    ["stanli_run_callbacks", "struct_size", 0, 4, 32],
    ["stanli_run_callbacks", "poll", 4, 4, 32],
    ["stanli_run_callbacks", "progress", 8, 4, 32],
    ["stanli_run_callbacks", "log", 12, 4, 32],
    ["stanli_run_callbacks", "draw", 16, 4, 32],
    ["stanli_run_callbacks", "step", 20, 4, 32],
    ["stanli_run_callbacks", "path", 24, 4, 32],
    ["stanli_run_callbacks", "interrupted", 28, 4, 32],
  ];
  // Static layout table in low memory (not tracked in liveAllocs).
  const allocStatic = (bytes) => {
    const ptr = (nextPtr + 7) & ~7;
    nextPtr = ptr + ((bytes + 7) & ~7);
    return ptr;
  };
  const staticCString = (s) => {
    const enc = Buffer.from(s + "\0", "utf8");
    const ptr = allocStatic(enc.length);
    u8.set(enc, ptr);
    return ptr;
  };
  const layoutTablePtr = allocStatic(20 * layouts.length);
  for (let i = 0; i < layouts.length; ++i) {
    const [type, field, offset, fsize, tsize] = layouts[i];
    const row = new Uint32Array(buf, layoutTablePtr + 20 * i, 5);
    row[0] = staticCString(type);
    row[1] = staticCString(field);
    row[2] = offset;
    row[3] = fsize;
    row[4] = tsize;
  }

  const M = {
    HEAPF64: f64,
    _malloc: alloc,
    _free: (ptr) => {
      if (ptr === 0) return;  // free(NULL) does nothing
      assert(liveAllocs.has(ptr), "double/invalid free: " + ptr);
      liveAllocs.delete(ptr);
    },
    // As Emscripten's: a null malloc comes back as 0 and nothing is copied.
    stringToNewUTF8: (s) => {
      const enc = Buffer.from(s + "\0", "utf8");
      const ptr = alloc(enc.length);
      if (ptr) u8.set(enc, ptr);
      return ptr;
    },
    UTF8ToString: readCString,
    addFunction: (fn) => {
      const id = nextFn++;
      liveFns.set(id, fn);
      return id;
    },
    removeFunction: (id) => {
      assert(liveFns.has(id), "double/invalid removeFunction: " + id);
      liveFns.delete(id);
    },
    _stanli_field_layouts: () => layoutTablePtr,
    _stanli_n_field_layouts: () => BigInt(layouts.length),
    _stanli_model_opts_init: (ptr) => {
      new Uint32Array(buf, ptr, 6).fill(0);  // 24 bytes
      new Uint32Array(buf, ptr, 1)[0] = 24;
    },
    _stanli_model_new_with_opts: (_mir, _data, optsPtr, errPtr, errLen) => {
      lastModelOptsSeed = new Uint32Array(buf, optsPtr + 4, 1)[0];
      // The worker frees the model it keeps before it builds another.
      assert.equal(liveModels.size, 0, "a second model was built while " +
                   "another was alive");
      ++modelsBuilt;
      if (overrides.failModelNew) {
        writeCString(errPtr, "bad data json", errLen);
        return 0;
      }
      const id = nextModel++;
      liveModels.add(id);
      return id;
    },
    _stanli_model_free: (id) => {
      assert(liveModels.has(id), "double/invalid model_free: " + id);
      liveModels.delete(id);
    },
    _stanli_transformed_data_rng: () => overrides.tdRng ? 1 : 0,
    _stanli_n_unconstrained: () => 2n,
    _stanli_n_constrained: () => 2n,
    _stanli_wa_n_columns: () => overrides.useWa ? 2n : 0n,
    _stanli_n_output_columns: () => 2n,
    _stanli_wa_n_generated_start: () => 2n,
    _stanli_output_column_name: (_m, i) => {
      const ptr = 16 + Number(i) * 8;
      writeCString(ptr, i === 0n ? "x" : "y", 8);
      return ptr;
    },
    // As in capi.cpp: a null input or output fails with 1.
    _stanli_constrain: (_m, inPtr, outPtr) => {
      if (constrainCalls++ === overrides.failConstrainAt) return 1;
      if (!inPtr || !outPtr) return 1;
      f64[outPtr / 8] = f64[inPtr / 8] + 10;
      f64[outPtr / 8 + 1] = f64[inPtr / 8 + 1] + 20;
      return 0;
    },
    _stanli_run_callbacks_init: (ptr) => {
      new Uint8Array(buf, ptr, 32).fill(0);
      new Uint32Array(buf, ptr, 1)[0] = 32;
    },
    _stanli_walnuts_opts_init: (ptr) => {
      new Uint8Array(buf, ptr, 56).fill(0);
      new Uint32Array(buf, ptr, 1)[0] = 56;
      new Int32Array(buf, ptr + 8, 1)[0] = 1;
      new Int32Array(buf, ptr + 12, 1)[0] = 1;
      new Float64Array(buf, ptr + 32, 1)[0] = 2.0;
      new Int32Array(buf, ptr + 44, 1)[0] = 1;
    },
    // As in capi.cpp: the worker asks for no draws, no stats, and no init,
    // and writes output rows into valuesPtr BEFORE firing the step callback.
    _stanli_sample_walnuts: (_m, wOptsPtr, drawsPtr, statsPtr, valuesPtr,
                             _chainSecondsPtr, runCbPtr, errPtr, errLen) => {
      const chainId = new Int32Array(buf, wOptsPtr + 12, 1)[0];
      const warmup = new Int32Array(buf, wOptsPtr + 16, 1)[0];
      const samples = new Int32Array(buf, wOptsPtr + 20, 1)[0];
      const initRadius = new Float64Array(buf, wOptsPtr + 32, 1)[0];
      const cbPtr = runCbPtr ? new Uint32Array(buf, runCbPtr + 20, 1)[0] : 0;
      const pollPtr = runCbPtr ? new Uint32Array(buf, runCbPtr + 4, 1)[0] : 0;
      const interruptedPtr = runCbPtr ? new Uint32Array(buf, runCbPtr + 28, 1)[0] : 0;
      sawChain("walnuts", chainId);
      assert.equal(initRadius, 2);
      assert.equal(drawsPtr, 0);
      assert.equal(statsPtr, 0);
      if (overrides.failWalnuts) {
        writeCString(errPtr, "walnuts failed", errLen);
        return -1;
      }
      if (overrides.failWaRow) {
        writeCString(errPtr, "write_array failed on draw 0", errLen);
        return 1;
      }
      const cb = cbPtr ? liveFns.get(cbPtr) : null;
      const poll = pollPtr ? liveFns.get(pollPtr) : null;
      const checkPoll = () => {
        if (overrides.cancelAtPoll !== undefined &&
            overrides.cancelAtPoll === 0 && overrides.cancelView)
          Atomics.store(overrides.cancelView, 0, 1);
        if (poll && poll(0)) {
          if (interruptedPtr) new Int32Array(buf, interruptedPtr, 1)[0] = 1;
          return true;
        }
        return false;
      };
      if (checkPoll()) return 0;
      for (let i = 0; i < warmup; ++i) {
        if (overrides.cancelAtWarmup === i && overrides.cancelView)
          Atomics.store(overrides.cancelView, 0, 1);
        if (checkPoll()) return 0;
        if (cb) cb(i, 1);
      }
      for (let i = 0; i < samples; ++i) {
        if (checkPoll()) return 0;
        if (overrides.failWalnutsRowAt === i) {
          writeCString(errPtr, "constrain failed on draw " + i, errLen);
          return 1;
        }
        if (valuesPtr) {
          f64[valuesPtr / 8 + 2 * i] = i + (overrides.useWa ? 100 : 10);
          f64[valuesPtr / 8 + 2 * i + 1] = i * 2 + (overrides.useWa ? 200 : 20);
        }
        if (cb) cb(i, 0);
      }
      return 0;
    },
    _stanli_pathfinder_opts_init: (ptr) => {
      new Uint8Array(buf, ptr, 128).fill(0);
      new Uint32Array(buf, ptr, 1)[0] = 128;
      new Int32Array(buf, ptr + 12, 1)[0] = 1;
      new Int32Array(buf, ptr + 16, 1)[0] = 1000;
    },
    // As in capi.cpp: null values, lp, lp_approx, path, n_draws, summary are
    // optional, and C++ writes constrained/write_array rows with cooperative
    // polling.
    _stanli_pathfinder: (
        _m, optsPtr, valuesPtr, _lp, _lpa, _path, nDrawsPtr, sumPtr,
        runCbPtr, errPtr, errLen) => {
      const chainId = new Int32Array(buf, optsPtr + 8, 1)[0];
      const numDraws = new Int32Array(buf, optsPtr + 16, 1)[0];
      const cbPtr = runCbPtr ? new Uint32Array(buf, runCbPtr + 24, 1)[0] : 0;
      const pollPtr = runCbPtr ? new Uint32Array(buf, runCbPtr + 4, 1)[0] : 0;
      const interruptedPtr = runCbPtr ? new Uint32Array(buf, runCbPtr + 28, 1)[0] : 0;
      sawChain("pathfinder", chainId);
      if (overrides.failPathfinder) {
        writeCString(errPtr, "pathfinder failed", errLen);
        return -1;
      }
      if (overrides.failWaRow) {
        writeCString(errPtr, "write_array failed on draw 0", errLen);
        return 1;
      }
      if (overrides.failPathfinderRowAt !== undefined) {
        writeCString(errPtr,
                     "write_array failed on draw " +
                         overrides.failPathfinderRowAt,
                     errLen);
        return 1;
      }
      const cb = cbPtr ? liveFns.get(cbPtr) : null;
      const poll = pollPtr ? liveFns.get(pollPtr) : null;
      const checkPoll = () => {
        if (poll && poll(0)) {
          if (interruptedPtr) new Int32Array(buf, interruptedPtr, 1)[0] = 1;
          return true;
        }
        return false;
      };
      if (checkPoll()) {
        if (nDrawsPtr) new BigInt64Array(buf, nDrawsPtr, 1)[0] = 0n;
        return 0;
      }
      for (let i = 0; i < 2; ++i) {
        if (overrides.cancelAtWarmup === i && overrides.cancelView)
          Atomics.store(overrides.cancelView, 0, 1);
        if (checkPoll()) {
          if (nDrawsPtr) new BigInt64Array(buf, nDrawsPtr, 1)[0] = 0n;
          return 0;
        }
        if (cb) cb(i, -i);
      }
      for (let i = 0; valuesPtr && i < numDraws; ++i) {
        const offset = overrides.useWa ? 100 : 10;
        f64[valuesPtr / 8 + 2 * i] = i + offset;
        f64[valuesPtr / 8 + 2 * i + 1] = -i + (overrides.useWa ? 200 : 20);
      }
      if (nDrawsPtr) new BigInt64Array(buf, nDrawsPtr, 1)[0] = BigInt(numDraws);
      if (sumPtr) f64.set([0.5, 3, -1, 2], sumPtr / 8);
      return 0;
    },
    _stanli_pathfinder_init_opts_init: (ptr) => {
      new Uint8Array(buf, ptr, 24).fill(0);
      new Uint32Array(buf, ptr, 1)[0] = 24;
      new Int32Array(buf, ptr + 4, 3).set([1000, 25, 5]);
      new Float64Array(buf, ptr + 16, 1)[0] = 2.0;
    },
    _stanli_pathfinder_init_opts_check: (ptr, errPtr, errLen) => {
      const iv = new Int32Array(buf, ptr + 4, 3);
      const r = new Float64Array(buf, ptr + 16, 1)[0];
      if (iv[0] < 1 || iv[1] < 1 || iv[2] < 1) {
        writeCString(errPtr, "must be >= 1", errLen);
        return 1;
      }
      if (!Number.isFinite(r) || r < 0) {
        writeCString(errPtr, "init_radius must be a finite number >= 0",
                     errLen);
        return 1;
      }
      return 0;
    },
    _stanli_pathfinder_inits: (_m, _s, chainId, _chains, _optsPtr, initPtr,
                               runCbPtr, errPtr, errLen) => {
      const cbPtr = runCbPtr ? new Uint32Array(buf, runCbPtr + 24, 1)[0] : 0;
      const pollPtr = runCbPtr ? new Uint32Array(buf, runCbPtr + 4, 1)[0] : 0;
      const interruptedPtr = runCbPtr ? new Uint32Array(buf, runCbPtr + 28, 1)[0] : 0;
      sawChain("pathfinder_inits", chainId);
      if (!initPtr) {
        writeCString(errPtr, "null inits buffer", errLen);
        return 1;
      }
      if (overrides.assertCancelReady) overrides.assertCancelReady("inits");
      const poll = pollPtr ? liveFns.get(pollPtr) : null;
      if (poll && poll(0)) {
        if (interruptedPtr) new Int32Array(buf, interruptedPtr, 1)[0] = 1;
        return 0;
      }
      const cb = cbPtr ? liveFns.get(cbPtr) : null;
      if (cb) cb(0, -1);
      f64[initPtr / 8] = 0.25;
      f64[initPtr / 8 + 1] = -0.25;
      return 0;
    },
    _stanli_sample_opts_init: (ptr) => {
      new Uint8Array(buf, ptr, 48).fill(0);
      new Uint32Array(buf, ptr, 1)[0] = 48;
      new Int32Array(buf, ptr + 40, 1)[0] = overrides.maxDepth ?? 10;
    },
    _stanli_metric_opts_init: (ptr) => {
      new Uint8Array(buf, ptr, 16).fill(0);
      new Uint32Array(buf, ptr, 1)[0] = 16;
    },
    // As in capi.cpp: null stats and values are optional, so a null buffer
    // is skipped and the call still succeeds.
    _stanli_sample: (_m, optsPtr, _metric, _adapt, _draws, statsPtr,
                     valuesPtr, runCbPtr, reportsPtr, errPtr, errLen) => {
      // The worker reads no per-chain report, so it passes none rather
      // than a buffer whose size it would have to know.
      assert.equal(reportsPtr, 0, "stanli_sample_report buffer passed");
      if (!optsPtr) {
        writeCString(errPtr, "null options", errLen);
        return 1;
      }
      if (overrides.failNuts) {
        writeCString(errPtr, "nuts failed", errLen);
        return 1;
      }
      if (overrides.assertCancelReady) overrides.assertCancelReady("nuts");
      const o = new Int32Array(buf, optsPtr + 4, 5);
      const warmup = o[3], samples = o[4];
      sawChain("nuts", o[2]);
      const cbPtr = runCbPtr ? new Uint32Array(buf, runCbPtr + 8, 1)[0] : 0;
      const pollPtr = runCbPtr ? new Uint32Array(buf, runCbPtr + 4, 1)[0] : 0;
      const interruptedPtr = runCbPtr ? new Uint32Array(buf, runCbPtr + 28, 1)[0] : 0;
      const cb = cbPtr ? liveFns.get(cbPtr) : null;
      const poll = pollPtr ? liveFns.get(pollPtr) : null;
      const checkPoll = () => {
        if (poll && poll(0)) {
          if (interruptedPtr) new Int32Array(buf, interruptedPtr, 1)[0] = 1;
          return true;
        }
        return false;
      };
      const total = BigInt(warmup + samples);
      if (checkPoll()) return 0;
      for (let i = 0; i < warmup; ++i) {
        if (overrides.cancelAtWarmup === i && overrides.cancelView)
          Atomics.store(overrides.cancelView, 0, 1);
        if (checkPoll()) return 0;
        if (cb) cb(1n, BigInt(i + 1), total, 1);
      }
      for (let i = 0; i < samples; ++i) {
        if (checkPoll()) return 0;
        if (valuesPtr) {
          f64[valuesPtr / 8 + 2 * i] = i + 0.5;
          f64[valuesPtr / 8 + 2 * i + 1] = -i;
        }
        if (statsPtr)
          for (let k = 0; k < 7; ++k) f64[statsPtr / 8 + 7 * i + k] = k;
        if (cb) cb(1n, BigInt(warmup + i + 1), total, 0);
      }
      return 0;
    },
    // As in capi.cpp: null draws with a nonempty shape fail with 0 and
    // write nothing; null counts and null output are allowed.
    _stanli_diagnose_report: (drawsPtr, nChains, nDraws, nCols, _names,
                              _stats, _maxDepth, failedPtr, unavailPtr,
                              outPtr, outLen) => {
      ++diagnoseCalls;
      if (nChains > 0n && nDraws > 0n && nCols > 0n && !drawsPtr) return 0n;
      const text = "diagnostics ok" + ".".repeat(overrides.diagLength || 0);
      if (failedPtr) new Int32Array(buf, failedPtr, 1)[0] = 0;
      if (unavailPtr) new Int32Array(buf, unavailPtr, 1)[0] = 2;
      if (outPtr && outLen > 0) writeCString(outPtr, text, outLen);
      return BigInt(Buffer.byteLength(text) + 1);
    },
  };

  return {
    M,
    assertClean: (label, models = cachedModels) => {
      assert.equal(liveAllocs.size, 0, label + ": leaked mallocs: " + liveAllocs.size);
      assert.equal(liveModels.size, models, label + ": live models");
      assert.equal(liveFns.size, 0, label + ": leaked functions: " + liveFns.size);
    },
    stats: () => ({ constrainCalls, diagnoseCalls, chainIds, modelsBuilt,
                   lastModelOptsSeed, mallocSizes, mallocs }),
    expectCached: (n) => { cachedModels = n; },
    sentinelIntact: () => f64[0] === SENTINEL,
  };
}

async function runWorker(overrides, req) {
  const mock = makeMockWasm(overrides);
  const messages = [];
  const context = vm.createContext({
    performance,
    console,
    onmessage: null,
    importScripts: (asset) => {
      if (asset === "stanli.js") context.createStanli = () => Promise.resolve(mock.M);
      else throw new Error("unexpected asset: " + asset);
    },
    postMessage: (msg) => messages.push(msg),
  });
  vm.runInContext(fs.readFileSync(workerPath, "utf8"), context);
  await context.onmessage({ data: req });
  const finals = messages.filter((m) => m.done || m.error);
  assert.equal(finals.length, 1);
  // A run that succeeds keeps its model for the next run; a failed one, and
  // any other command, leaves none.
  const isRun = !["preload", "compile", "diagnose"].includes(req.cmd);
  mock.expectCached(isRun && finals[0].done ? 1 : 0);
  return { final: finals[0], messages, mock };
}

// A worker that takes several requests in turn. send(req) resolves with
// the request's final message and every message that it posted.
function openWorker(overrides) {
  const mock = makeMockWasm(overrides);
  const messages = [];
  const context = vm.createContext({
    performance, console, onmessage: null,
    importScripts: (asset) => {
      if (asset === "stanli.js") {
        context.createStanli = () => Promise.resolve(mock.M);
      } else if (asset === "stanli-compiler.js") {
        // The code "bad" does not compile; any other compiles to its MIR.
        const compileStub = (_name, code) => code === "bad"
            ? { errors: ["Syntax error"] }
            : { result: "STANLI6:" + code, warnings: [] };
        context.stanli_compile = compileStub;
        context.stanli_compile_model = compileStub;
      } else {
        throw new Error("unexpected asset: " + asset);
      }
    },
    postMessage: (msg) => messages.push(msg),
  });
  vm.runInContext(fs.readFileSync(workerPath, "utf8"), context);
  return {
    mock,
    context,
    async sendNoReply(req) {
      const before = messages.length;
      await context.onmessage({ data: req });
      return messages.slice(before);
    },
    async send(req) {
      const before = messages.length;
      await context.onmessage({ data: req });
      const mine = messages.slice(before);
      const finals = mine.filter((m) => m.done || m.error);
      assert.equal(finals.length, 1);
      return { final: finals[0], messages: mine };
    },
  };
}

(async () => {
  // 1. Model creation error must free errPtr/optsPtr/mirPtr/dataPtr.
  {
    const { final, mock } = await runWorker({ failModelNew: true }, {
      mir: "STANLI6:dummy", dataJson: "{}", seed: 42,
      warmup: 2, samples: 4, sampler: "walnuts",
    });
    assert.match(final.error, /bad data json/);
    assert.equal(mock.stats().lastModelOptsSeed, 42);
    mock.assertClean("failModelNew");
  }

  // 2. Negative samples / warmup rejected cleanly with zero leaks.
  {
    const { final, mock } = await runWorker({}, {
      mir: "STANLI6:dummy", dataJson: "{}", seed: 1,
      warmup: 2, samples: -3, sampler: "walnuts",
    });
    assert.match(final.error, /non-negative/);
    mock.assertClean("negativeSamples");
  }

  // 3. WALNUTS failure frees model, errPtr, drawsPtr, rowPtr, cbPtr.
  {
    const { final, mock } = await runWorker({ failWalnuts: true }, {
      mir: "STANLI6:dummy", dataJson: "{}", seed: 1,
      warmup: 2, samples: 5, sampler: "walnuts", live: true,
    });
    assert.match(final.error, /walnuts failed/);
    mock.assertClean("failWalnuts");
  }

  // 4. Pathfinder failure frees optsPtr, reportPtr, cbPtr, drawsPtr, model, errPtr.
  {
    const { final, mock } = await runWorker({ failPathfinder: true }, {
      mir: "STANLI6:dummy", dataJson: "{}", seed: 1,
      warmup: 0, samples: 5, sampler: "pathfinder",
    });
    assert.match(final.error, /pathfinder failed/);
    mock.assertClean("failPathfinder");
  }

  // 4b. A NUTS failure frees everything, live or not, with or without a
  // Pathfinder start.
  for (const live of [false, true])
    for (const pathfinderInit of [null, { numIterations: 10, numElboDraws: 5,
                                          historySize: 3, initRadius: 2 }]) {
      const label = "failNuts" + (live ? " live" : "") +
          (pathfinderInit ? " pathfinderInit" : "");
      const { final, mock } = await runWorker({ failNuts: true }, {
        mir: "STANLI6:dummy", dataJson: "{}", seed: 1, warmup: 2, samples: 3,
        sampler: "nuts", live, pathfinderInit,
      });
      assert.match(String(final.error), /nuts failed/, label);
      assert.ok(mock.sentinelIntact(), label);
      mock.assertClean(label);
    }

  // 5. write_array failure frees rowPtr, drawsPtr, model, errPtr.
  {
    const { final, mock } = await runWorker({ useWa: true, failWaRow: true }, {
      mir: "STANLI6:dummy", dataJson: "{}", seed: 1,
      warmup: 1, samples: 4, sampler: "walnuts", live: true,
    });
    assert.match(final.error, /write_array failed/);
    mock.assertClean("failWaRow");
  }

  // 6. Live WALNUTS without write_array reads pre-written values and never
  // calls _stanli_constrain (zero callback re-entrancy on the handle).
  {
    const { final, mock } = await runWorker({ useWa: false }, {
      mir: "STANLI6:dummy", dataJson: "{}", seed: 1,
      warmup: 3, samples: 5, sampler: "walnuts", live: true,
    });
    assert.ok(final.done, "expected done, got: " + JSON.stringify(final));
    assert.equal(mock.stats().constrainCalls, 0,
                 "live WALNUTS must not call _stanli_constrain");
    const cols = new Float64Array(final.done.columns);
    assert.deepEqual(Array.from(cols), [10, 11, 12, 13, 14, 20, 22, 24, 26, 28]);
    mock.assertClean("liveWalnutsNoConstrain");
  }

  // 7. A null malloc anywhere is out of memory: the run fails, nothing is
  // written at address 0, and every earlier allocation is freed. Each
  // request below fails its k-th malloc for every k it reaches.
  const run = { mir: "STANLI6:dummy", dataJson: "{}", seed: 1 };
  const pfInit = { numIterations: 10, numElboDraws: 5, historySize: 3,
                   initRadius: 2 };
  const diagReq = {
    cmd: "diagnose", names: ["x", "y"], samples: 3, maxDepth: 10,
    chains: [{ x: [1, 2, 3], y: [4, 5, 6] }, { x: [7, 8, 9], y: [1, 2, 3] }],
    stats: [new Float64Array(21), new Float64Array(21)],
  };
  const oomCases = [
    ["nuts", {}, { ...run, warmup: 2, samples: 3, sampler: "nuts" }],
    ["nuts live", {}, { ...run, warmup: 2, samples: 3, sampler: "nuts",
                        live: true }],
    ["nuts pathfinderInit", {}, { ...run, warmup: 2, samples: 3,
                                  sampler: "nuts", pathfinderInit: pfInit }],
    ["walnuts", {}, { ...run, warmup: 2, samples: 3, sampler: "walnuts" }],
    ["walnuts write_array", { useWa: true },
     { ...run, warmup: 2, samples: 3, sampler: "walnuts" }],
    ["walnuts live", {}, { ...run, warmup: 2, samples: 3, sampler: "walnuts",
                           live: true }],
    ["walnuts live write_array", { useWa: true },
     { ...run, warmup: 2, samples: 3, sampler: "walnuts", live: true }],
    ["pathfinder", {}, { ...run, warmup: 0, samples: 3,
                         sampler: "pathfinder" }],
    // A long report takes the second, larger output buffer.
    ["diagnose", { diagLength: 9000 }, diagReq],
  ];
  for (const [label, overrides, req] of oomCases) {
    const ok = await runWorker(overrides, req);
    assert.ok(ok.final.done, label + ": " + JSON.stringify(ok.final));
    assert.ok(ok.mock.sentinelIntact(), label);
    ok.mock.assertClean(label);
    const total = ok.mock.stats().mallocs;
    assert.ok(total > 0, label);
    for (let k = 0; k < total; ++k) {
      const at = label + ", malloc " + k;
      const { final, mock } = await runWorker(
          { ...overrides, failMallocAt: k }, req);
      assert.match(String(final.error), /out of memory/, at + ": " +
                   JSON.stringify(final));
      assert.ok(mock.sentinelIntact(), at + ": wrote at address 0");
      mock.assertClean(at);
    }
  }
  // The report and its counts come from one native call; only a report
  // longer than the first 8192-byte buffer needs a second one.
  for (const [diagLength, calls] of [[0, 1], [9000, 2]]) {
    const { final, mock } = await runWorker({ diagLength }, diagReq);
    assert.equal(final.done.failed, 0);
    assert.equal(final.done.unavailable, 2);
    assert.equal(final.done.text, "diagnostics ok" + ".".repeat(diagLength));
    assert.equal(mock.stats().diagnoseCalls, calls, "diagnose calls");
    mock.assertClean("diagnose " + diagLength);
  }

  // 8. A size past 32 bits throws before malloc is called, since wasm32
  // malloc would wrap it to a small block.
  const huge = 2147483647;
  const overflowCases = [
    ["nuts", { ...run, warmup: 0, samples: huge, sampler: "nuts" }],
    ["walnuts", { ...run, warmup: 0, samples: huge, sampler: "walnuts" }],
    ["pathfinder", { ...run, warmup: 0, samples: huge,
                     sampler: "pathfinder" }],
    ["diagnose", { ...diagReq, samples: 1 << 29 }],
  ];
  for (const [label, req] of overflowCases) {
    const { final, mock } = await runWorker({}, req);
    assert.match(String(final.error), /cannot allocate \d+ bytes in 32-bit/,
                 label + ": " + JSON.stringify(final));
    for (const bytes of mock.stats().mallocSizes)
      assert.ok(bytes <= 0xffffffff, label + ": malloc was called with " + bytes);
    assert.ok(mock.sentinelIntact(), label);
    mock.assertClean(label);
  }

  // 9. A zero-byte buffer is not out of memory, even where malloc(0) gives
  // back a null pointer: runs without draws still succeed.
  for (const zeroNull of [false, true]) {
    for (const [sampler, live] of [["nuts", false], ["nuts", true],
                                   ["walnuts", false], ["walnuts", true]]) {
      const label = sampler + (live ? " live" : "") + " samples 0" +
          (zeroNull ? ", malloc(0) null" : "");
      const { final, mock } = await runWorker({ zeroMallocNull: zeroNull }, {
        ...run, warmup: 2, samples: 0, sampler, live,
      });
      assert.ok(final.done, label + ": " + JSON.stringify(final));
      assert.equal(final.done.columns.byteLength, 0, label);
      assert.ok(mock.sentinelIntact(), label);
      mock.assertClean(label);
    }
  }

  // 10. A failed row write fails the run, live or not, and leaks nothing.
  // The live one stops streaming at the failed draw. Both WALNUTS and
  // Pathfinder now surface row failures from C++.
  const constrainCases = [
    ["walnuts live", { failWalnutsRowAt: 2 }, 2,
     { ...run, warmup: 2, samples: 5, sampler: "walnuts", live: true },
     /constrain failed on draw 2/],
    ["walnuts", { failWalnutsRowAt: 1 }, 1,
     { ...run, warmup: 2, samples: 5, sampler: "walnuts" },
     /constrain failed on draw 1/],
    ["pathfinder", { failPathfinderRowAt: 0 }, 0,
     { ...run, warmup: 0, samples: 5, sampler: "pathfinder" },
     /write_array failed on draw 0/],
  ];
  for (const [label, overrides, at, req, pattern] of constrainCases) {
    const { final, messages, mock } = await runWorker(overrides, req);
    assert.match(String(final.error), pattern, label + ": " +
                 JSON.stringify(final));
    const streamed = messages.filter((m) => m.live && m.live.phase ===
                                     "sampling");
    for (const m of streamed)
      assert.ok(m.live.i <= at, label + ": streamed a row after the failure");
    mock.assertClean(label);
  }

  // 11. A runtime that fails to load is loaded again by the next request
  // that needs it, and a failed load nobody waits for is not an unhandled
  // rejection.
  const unhandled = [];
  const onUnhandled = (reason) => unhandled.push(reason);
  process.on("unhandledRejection", onUnhandled);
  for (const inFlight of [false, true]) {
    const mock = makeMockWasm({});
    const messages = [];
    let loads = 0;
    let rejectFirst = null;
    const context = vm.createContext({
      performance, console, onmessage: null,
      importScripts: (asset) => {
        if (asset === "stanli.js") {
          context.createStanli = () => {
            if (++loads > 1) return Promise.resolve(mock.M);
            if (!inFlight) return Promise.reject(new Error("fetch failed"));
            return new Promise((_, reject) => { rejectFirst = reject; });
          };
        } else if (asset === "stanli-compiler.js") {
          const compileStub = () => ({ result: "STANLI6:dummy", warnings: [] });
          context.stanli_compile = compileStub;
          context.stanli_compile_model = compileStub;
        } else {
          throw new Error("unexpected asset: " + asset);
        }
      },
      postMessage: (msg) => messages.push(msg),
    });
    vm.runInContext(fs.readFileSync(workerPath, "utf8"), context);
    const send = async (req) => {
      const before = messages.length;
      const pending = context.onmessage({ data: req });
      if (rejectFirst) {
        rejectFirst(new Error("fetch failed"));
        rejectFirst = null;
      }
      await pending;
      const finals = messages.slice(before).filter((m) => m.done || m.error);
      assert.equal(finals.length, 1);
      return finals[0];
    };
    const label = inFlight ? "load fails while awaited" : "load fails immediate";
    if (inFlight) {
      const first = await send({ cmd: "preload", stanc: false, wasm: true });
      assert.match(String(first.error), /fetch failed/, label);
    } else {
      const compiled = await send({ cmd: "compile", code: "model {}" });
      assert.equal(compiled.done.mir, "STANLI6:dummy", label);
      assert.equal(loads, 0, "compile must not load stanli.js");
      const warmedCompiler = await send({ cmd: "preload", stanc: true,
                                          wasm: false });
      assert.ok(warmedCompiler.done && warmedCompiler.done.warmed);
      assert.equal(loads, 0, "compiler preload must not load stanli.js");
      const first = await send({ cmd: "preload", stanc: false, wasm: true });
      assert.match(String(first.error), /fetch failed/, label);
    }
    await new Promise((r) => setTimeout(r, 10));
    assert.deepEqual(unhandled, [], label + ": unhandled rejection");
    const warmed = await send({ cmd: "preload", stanc: false, wasm: true });
    assert.ok(warmed.done && warmed.done.warmed, label + ": " +
              JSON.stringify(warmed));
    const sampled = await send({ ...run, warmup: 1, samples: 2,
                                 sampler: "nuts" });
    assert.ok(sampled.done, label + ": " + JSON.stringify(sampled));
    assert.equal(loads, 2, label + ": loads");
    mock.assertClean(label, 1);  // the run's model stays for the next run
  }
  process.off("unhandledRejection", onUnhandled);

  // 12. The chain id reaches every native entry point that takes one, and
  // defaults to 1. maxDepth is the max_depth that NUTS ran with, read from
  // the runtime's options, and null for WALNUTS and Pathfinder.
  for (const chainId of [undefined, 0, 3, 2147483647]) {
    const want = chainId ?? 1;
    const at = (label) => label + ", chainId " + chainId;
    const runs = [
      ["nuts", {}, { sampler: "nuts", pathfinderInit: pfInit },
       ["pathfinder_inits", "nuts"]],
      ["walnuts", { useWa: true }, { sampler: "walnuts", live: true },
       ["walnuts"]],
      ["pathfinder", { useWa: true }, { sampler: "pathfinder" },
       ["pathfinder"]],
    ];
    for (const [label, overrides, req, fns] of runs) {
      const { final, mock } = await runWorker(overrides, {
        ...run, warmup: 2, samples: 3, chainId, ...req,
      });
      assert.ok(final.done, at(label) + ": " + JSON.stringify(final));
      const seen = mock.stats().chainIds;
      assert.deepEqual(Object.keys(seen).sort(), [...fns].sort(), at(label));
      for (const fn of fns) assert.deepEqual(seen[fn], [want], at(label + " " + fn));
      assert.equal(final.done.maxDepth, label === "nuts" ? 10 : null,
                   at(label));
      mock.assertClean(at(label));
    }
  }
  {
    const { final } = await runWorker({ maxDepth: 7 }, {
      ...run, warmup: 2, samples: 3, sampler: "nuts",
    });
    assert.equal(final.done.maxDepth, 7, "maxDepth comes from the options");
  }

  // 13. Authoritative modelId caching: the worker keeps only {id, tdRng,
  // model} (zero retained mir/dataJson strings), reuses solely on matching
  // modelId without requiring mir/dataJson, frees the old model before
  // building a new one, rejects invalid samples/warmup without evicting a
  // healthy cached model, and supports synchronous {cmd: "releaseModel"}.
  {
    const base = { mir: "STANLI6:dummy", dataJson: "{}", seed: 1, warmup: 2,
                   samples: 3 };
    // Every sampler reuses the model when modelId matches, even omitting mir
    // and dataJson.
    {
      const w = openWorker({ useWa: true });
      const reqs = [
        { ...base, modelId: 1, sampler: "nuts" },
        { modelId: 1, seed: 2, chainId: 3, warmup: 2, samples: 3,
          sampler: "walnuts" },
        { modelId: 1, seed: 3, warmup: 2, samples: 3, sampler: "pathfinder" },
        { modelId: 1, seed: 4, warmup: 2, samples: 3, sampler: "nuts",
          live: true },
      ];
      for (const [k, req] of reqs.entries()) {
        const { final, messages } = await w.send(req);
        assert.ok(final.done, "reuse " + k + ": " + JSON.stringify(final));
        const fresh = await runWorker({ useWa: true },
                                      { ...base, ...req, modelId: 99 });
        assert.deepEqual(new Float64Array(final.done.columns),
                         new Float64Array(fresh.final.done.columns),
                         "reuse " + k + " matches a fresh worker");
        const lowering = messages.some((m) => /lowering/.test(m.status));
        assert.equal(lowering, k === 0, "reuse " + k + " lowers");
        if (k > 0) assert.equal(final.done.ms.lower, 0, "reuse " + k);
        assert.equal(final.done.tdRng, false);
      }
      // Verify the worker retains no MIR or dataJson strings in `cached`.
      const keys = Array.from(
          vm.runInContext("Object.keys(cached).sort()", w.context));
      assert.deepEqual(keys, ["id", "model", "tdRng"]);
      assert.equal(w.mock.stats().modelsBuilt, 1);
      assert.equal(w.mock.stats().lastModelOptsSeed, 1);
      assert.deepEqual(w.mock.stats().chainIds.walnuts, [3]);
      assert.deepEqual(w.mock.stats().chainIds.pathfinder, [1]);
      assert.equal(w.mock.stats().constrainCalls, 0);
      w.mock.assertClean("reuse", 1);
      // Mismatched releaseModel is a no-op; matching releaseModel frees it
      // cleanly with zero reply messages.
      assert.deepEqual(
          await w.sendNoReply({ cmd: "releaseModel", modelId: 999 }), []);
      w.mock.assertClean("releaseModel mismatch keeps cached", 1);
      assert.deepEqual(
          await w.sendNoReply({ cmd: "releaseModel", modelId: 1 }), []);
      w.mock.assertClean("releaseModel match frees cached", 0);
    }
    // New modelId builds a new model after freeing the old one.
    {
      const w = openWorker({});
      await w.send({ ...base, modelId: 10, sampler: "nuts" });
      await w.send({ ...base, modelId: 11, sampler: "nuts",
                     dataJson: '{"N": 1}' });
      assert.equal(w.mock.stats().modelsBuilt, 2);
      await w.send({ ...base, modelId: 12, sampler: "nuts",
                     dataJson: '{"N": 1}', mir: "STANLI6:other" });
      assert.equal(w.mock.stats().modelsBuilt, 3);
      await w.send({ ...base, modelId: 13, sampler: "nuts",
                     dataJson: undefined, mir: "STANLI6:other" });
      assert.equal(w.mock.stats().modelsBuilt, 4);
      w.mock.assertClean("new modelId", 1);
    }
    // Invalid samples/warmup reject BEFORE modelFor() and preserve the cached
    // model; runtime/build failures still free the cached model.
    {
      const w = openWorker({});
      assert.ok((await w.send({ ...base, modelId: 20, sampler: "nuts" }))
                    .final.done);
      for (const bad of [{ samples: -1 }, { warmup: -1 }]) {
        const { final } = await w.send({ modelId: 20, seed: 1, warmup: 2,
                                         samples: 3, sampler: "nuts", ...bad });
        assert.match(String(final.error), /non-negative/);
        w.mock.assertClean("negative option preserves cached", 1);
      }
      assert.equal(w.mock.stats().modelsBuilt, 1);
    }
    for (const fail of ["failNuts", "failWalnuts", "failPathfinder",
                        "failWaRow", "failModelNew"]) {
      const overrides = { useWa: fail === "failWaRow" };
      const w = openWorker(overrides);
      assert.ok((await w.send({ ...base, modelId: 30, sampler: "nuts" }))
                    .final.done);
      assert.ok((await w.send(diagReq)).final.done);
      w.mock.assertClean(fail + ", kept", 1);
      overrides[fail] = true;
      const sampler = { failWalnuts: "walnuts", failPathfinder: "pathfinder",
                        failWaRow: "walnuts" }[fail] || "nuts";
      const req = { ...base, modelId: fail === "failModelNew" ? 31 : 30,
                    sampler,
                    dataJson: fail === "failModelNew" ? '{"N": 2}' : "{}" };
      const { final } = await w.send(req);
      assert.ok(final.error, fail + ": " + JSON.stringify(final));
      w.mock.assertClean(fail, 0);
      overrides[fail] = false;
      assert.ok((await w.send({ ...base, modelId: 32, sampler: "nuts" }))
                    .final.done);
      // The failed build counts as an attempt.
      assert.equal(w.mock.stats().modelsBuilt,
                   fail === "failModelNew" ? 3 : 2, fail);
      w.mock.assertClean(fail + ", rebuilt", 1);
    }
  }

  // 14. Pure-MIR run requests: missing MIR fails cleanly without evicting
  // the kept model, and compile errors do not touch cached WASM models.
  {
    const base = { dataJson: "{}", seed: 1, warmup: 2, samples: 3,
                   sampler: "nuts" };
    const w = openWorker({});
    assert.ok((await w.send({ ...base, modelId: 50,
                              mir: "STANLI6:model {}" })).final.done);
    w.mock.assertClean("missing mir, kept", 1);
    const { final: missingMir } = await w.send({ ...base, code: "model {}" });
    assert.match(String(missingMir.error), /requires compiled MIR/);
    w.mock.assertClean("missing mir leaves kept model", 1);
    const { final: badId } = await w.send({ ...base, modelId: 51 });
    assert.match(String(badId.error), /requires compiled MIR/);
    w.mock.assertClean("mismatched modelId without mir leaves kept model", 1);
    const { final: badCompile } = await w.send({ cmd: "compile", code: "bad" });
    assert.match(String(badCompile.error), /Syntax error/);
    w.mock.assertClean("compile error leaves kept model", 1);
    const { final: again, messages } = await w.send({
      ...base, modelId: 50,
    });
    assert.ok(again.done, JSON.stringify(again));
    assert.ok(!messages.some((m) => /lowering/.test(m.status)),
              "cached model should still be reused");
    assert.equal(w.mock.stats().modelsBuilt, 1);
    w.mock.assertClean("kept model reused", 1);
  }

  // 15. Cold runtime() load latency is NOT billed to ms.stanc: sampling
  // workers always report ms.stanc === 0, lower excludes runtime() load time,
  // and total still covers the full request.
  {
    let clock = 100;
    const mock = makeMockWasm({});
    const origNew = mock.M._stanli_model_new_with_opts;
    mock.M._stanli_model_new_with_opts = (...args) => {
      clock += 40;
      return origNew(...args);
    };
    const origSample = mock.M._stanli_sample;
    mock.M._stanli_sample = (...args) => {
      clock += 60;
      return origSample(...args);
    };
    const messages = [];
    const context = vm.createContext({
      performance: { now: () => clock },
      console,
      onmessage: null,
      importScripts: (asset) => {
        if (asset === "stanli.js") {
          context.createStanli = () => {
            clock += 250;
            return Promise.resolve(mock.M);
          };
        } else {
          throw new Error("unexpected asset: " + asset);
        }
      },
      postMessage: (msg) => {
        if (msg.done) clock += 5;
        messages.push(msg);
      },
    });
    vm.runInContext(fs.readFileSync(workerPath, "utf8"), context);
    const send = async (req) => {
      const before = messages.length;
      await context.onmessage({ data: req });
      const finals = messages.slice(before).filter((m) => m.done || m.error);
      assert.equal(finals.length, 1);
      return finals[0];
    };
    const cold = await send({
      modelId: 77, mir: "STANLI6:dummy", dataJson: "{}", seed: 1,
      warmup: 1, samples: 2, sampler: "nuts",
    });
    assert.ok(cold.done, JSON.stringify(cold));
    assert.deepEqual({ ...cold.done.ms }, {
      stanc: 0, lower: 40, sample: 60, total: 350,
    });
    const warmStart = clock;
    const warm = await send({
      modelId: 77, seed: 1, warmup: 1, samples: 2, sampler: "nuts",
    });
    assert.ok(warm.done, JSON.stringify(warm));
    assert.deepEqual({ ...warm.done.ms }, {
      stanc: 0, lower: 0, sample: 60, total: 60,
    });
    assert.equal(clock - warmStart, 65);
    mock.assertClean("cold/warm timing", 1);
  }

  console.log("test_worker_leaks OK");
})().catch((err) => {
  console.error("FAIL", err);
  process.exit(1);
});
