// Verify js/worker.js frees all WASM heap buffers, model handles, and function
// table entries on both success and failure paths, uses structLayout for
// stanli_model_opts, rejects negative counts, and calls _stanli_constrain only
// once per draw in live WALNUTS when write_array is not used. Every WASM
// allocation is checked: a null malloc is out of memory and nothing is
// written at address 0, a size past 32 bits never reaches malloc, and a
// failed constrain call fails the run. A runtime that fails to load once is
// loaded again by the next request that needs it. The diagnostics text and
// counts come from one native call, NUTS passes no per-chain report buffer,
// and the chain id of a request reaches every sampler.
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
    ["stanli_model_opts", "seed", 0, 4, 24],
    ["stanli_model_opts", "threads_per_chain", 4, 4, 24],
    ["stanli_model_opts", "allow_interpreter", 8, 4, 24],
    ["stanli_model_opts", "execution_report", 12, 4, 24],
    ["stanli_model_opts", "parallel_write_array", 16, 4, 24],
    ["stanli_model_opts", "parallel_blas", 20, 4, 24],
    ["stanli_sample_opts", "seed", 0, 4, 40],
    ["stanli_sample_opts", "chains", 4, 4, 40],
    ["stanli_sample_opts", "chain_id", 8, 4, 40],
    ["stanli_sample_opts", "warmup", 12, 4, 40],
    ["stanli_sample_opts", "samples", 16, 4, 40],
    ["stanli_sample_opts", "inits", 20, 4, 40],
    ["stanli_sample_opts", "delta", 24, 8, 40],
    ["stanli_sample_opts", "max_depth", 32, 4, 40],
    ["stanli_metric_opts", "adapt_engaged", 0, 4, 16],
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
    },
    _stanli_model_new_with_opts: (_mir, _data, optsPtr, errPtr, errLen) => {
      lastModelOptsSeed = new Uint32Array(buf, optsPtr, 1)[0];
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
    _stanli_warnings: () => {
      const ptr = 8;
      u8[ptr] = 0;
      return ptr;
    },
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
    _stanli_wa_seed_chain: (_m, _seed, chainId) => {
      sawChain("wa_seed_chain", chainId);
    },
    _stanli_wa_row: (_m, inPtr, outPtr) => {
      if (overrides.failWaRow) return -1;
      if (!inPtr || !outPtr) return 1;
      f64[outPtr / 8] = f64[inPtr / 8] + 100;
      f64[outPtr / 8 + 1] = f64[inPtr / 8 + 1] + 200;
      return 0;
    },
    // As in capi.cpp: the worker asks for no stats and no init, and the
    // start radius of NUTS.
    _stanli_sample_walnuts_stats_init: (_m, _seed, chainId, warmup, samples,
                                        _me, initRadius, initPtr, drawsPtr,
                                        statsPtr, cbPtr, _u, errPtr,
                                        errLen) => {
      sawChain("walnuts", chainId);
      assert.equal(initRadius, 2);
      assert.equal(initPtr, 0);
      assert.equal(statsPtr, 0);
      if (overrides.failWalnuts) {
        writeCString(errPtr, "walnuts failed", errLen);
        return -1;
      }
      const cb = cbPtr ? liveFns.get(cbPtr) : null;
      for (let i = 0; i < warmup; ++i) if (cb) cb(i, 1);
      for (let i = 0; i < samples; ++i) {
        if (drawsPtr) {
          f64[drawsPtr / 8 + 2 * i] = i;
          f64[drawsPtr / 8 + 2 * i + 1] = i * 2;
        }
        if (cb) cb(i, 0);
      }
      return 0;
    },
    // As in capi.cpp: null draws and summary are optional, so a null
    // buffer is skipped and the call still succeeds.
    _stanli_run_pathfinder: (_m, _s, chainId, numDraws, drawsPtr, _lp, _lpa,
                             sumPtr, _cb, _u, errPtr, errLen) => {
      sawChain("pathfinder", chainId);
      if (overrides.failPathfinder) {
        writeCString(errPtr, "pathfinder failed", errLen);
        return -1;
      }
      for (let i = 0; drawsPtr && i < numDraws; ++i) {
        f64[drawsPtr / 8 + 2 * i] = i;
        f64[drawsPtr / 8 + 2 * i + 1] = -i;
      }
      if (sumPtr) f64.set([0.5, 3, -1, 2], sumPtr / 8);
      return 0;
    },
    _stanli_pathfinder_inits: (_m, _s, chainId, _chains, _ni, _ne, _hs, _ir,
                               initPtr, _cb, _u, errPtr, errLen) => {
      sawChain("pathfinder_inits", chainId);
      if (!initPtr) {
        writeCString(errPtr, "null inits buffer", errLen);
        return 1;
      }
      f64[initPtr / 8] = 0.25;
      f64[initPtr / 8 + 1] = -0.25;
      return 0;
    },
    _stanli_sample_opts_init: (ptr) => {
      new Uint8Array(buf, ptr, 40).fill(0);
      new Int32Array(buf, ptr + 32, 1)[0] = overrides.maxDepth ?? 10;
    },
    _stanli_metric_opts_init: (ptr) => { new Uint8Array(buf, ptr, 16).fill(0); },
    // As in capi.cpp: null stats and values are optional, so a null buffer
    // is skipped and the call still succeeds.
    _stanli_sample_multi_metric: (_m, optsPtr, _metric, _refresh, _draws,
                                  statsPtr, valuesPtr, cbPtr, _u, _p, _pu,
                                  _i, reportsPtr, errPtr, errLen) => {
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
      const o = new Int32Array(buf, optsPtr, 5);
      const warmup = o[3], samples = o[4];
      sawChain("nuts", o[2]);
      const cb = cbPtr ? liveFns.get(cbPtr) : null;
      const total = BigInt(warmup + samples);
      for (let i = 0; i < warmup; ++i)
        if (cb) cb(1n, BigInt(i + 1), total, 1);
      for (let i = 0; i < samples; ++i) {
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
    _stanli_exact_lp: () => 1,
  };

  return {
    M,
    assertClean: (label) => {
      assert.equal(liveAllocs.size, 0, label + ": leaked mallocs: " + liveAllocs.size);
      assert.equal(liveModels.size, 0, label + ": leaked models: " + liveModels.size);
      assert.equal(liveFns.size, 0, label + ": leaked functions: " + liveFns.size);
    },
    stats: () => ({ constrainCalls, diagnoseCalls, chainIds,
                   lastModelOptsSeed, mallocSizes, mallocs }),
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
  return { final: finals[0], messages, mock };
}

(async () => {
  // 1. Model creation error must free errPtr/optsPtr/mirPtr/dataPtr.
  {
    const { final, mock } = await runWorker({ failModelNew: true }, {
      mir: "STANLI5:dummy", dataJson: "{}", seed: 42,
      warmup: 2, samples: 4, sampler: "walnuts",
    });
    assert.match(final.error, /bad data json/);
    assert.equal(mock.stats().lastModelOptsSeed, 42);
    mock.assertClean("failModelNew");
  }

  // 2. Negative samples / warmup rejected cleanly with zero leaks.
  {
    const { final, mock } = await runWorker({}, {
      mir: "STANLI5:dummy", dataJson: "{}", seed: 1,
      warmup: 2, samples: -3, sampler: "walnuts",
    });
    assert.match(final.error, /non-negative/);
    mock.assertClean("negativeSamples");
  }

  // 3. WALNUTS failure frees model, errPtr, drawsPtr, rowPtr, cbPtr.
  {
    const { final, mock } = await runWorker({ failWalnuts: true }, {
      mir: "STANLI5:dummy", dataJson: "{}", seed: 1,
      warmup: 2, samples: 5, sampler: "walnuts", live: true,
    });
    assert.match(final.error, /walnuts failed/);
    mock.assertClean("failWalnuts");
  }

  // 4. Pathfinder failure frees optsPtr, reportPtr, cbPtr, drawsPtr, model, errPtr.
  {
    const { final, mock } = await runWorker({ failPathfinder: true }, {
      mir: "STANLI5:dummy", dataJson: "{}", seed: 1,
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
        mir: "STANLI5:dummy", dataJson: "{}", seed: 1, warmup: 2, samples: 3,
        sampler: "nuts", live, pathfinderInit,
      });
      assert.match(String(final.error), /nuts failed/, label);
      assert.ok(mock.sentinelIntact(), label);
      mock.assertClean(label);
    }

  // 5. write_array failure frees rowPtr, drawsPtr, model, errPtr.
  {
    const { final, mock } = await runWorker({ useWa: true, failWaRow: true }, {
      mir: "STANLI5:dummy", dataJson: "{}", seed: 1,
      warmup: 1, samples: 4, sampler: "walnuts", live: true,
    });
    assert.match(final.error, /write_array failed/);
    mock.assertClean("failWaRow");
  }

  // 6. Live WALNUTS without write_array calls _stanli_constrain ONCE per draw.
  {
    const { final, mock } = await runWorker({ useWa: false }, {
      mir: "STANLI5:dummy", dataJson: "{}", seed: 1,
      warmup: 3, samples: 5, sampler: "walnuts", live: true,
    });
    assert.ok(final.done, "expected done, got: " + JSON.stringify(final));
    assert.equal(mock.stats().constrainCalls, 5,
                 "live WALNUTS should call _stanli_constrain once per draw");
    const cols = new Float64Array(final.done.columns);
    assert.deepEqual(Array.from(cols), [10, 11, 12, 13, 14, 20, 22, 24, 26, 28]);
    mock.assertClean("liveWalnutsSingleConstrain");
  }

  // 7. A null malloc anywhere is out of memory: the run fails, nothing is
  // written at address 0, and every earlier allocation is freed. Each
  // request below fails its k-th malloc for every k it reaches.
  const run = { mir: "STANLI5:dummy", dataJson: "{}", seed: 1 };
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

  // 10. A failed constrain call fails the run, live or not, and leaks
  // nothing. The live one stops streaming at the failed draw.
  const constrainCases = [
    ["walnuts live", 2, { ...run, warmup: 2, samples: 5, sampler: "walnuts",
                          live: true }],
    ["walnuts", 1, { ...run, warmup: 2, samples: 5, sampler: "walnuts" }],
    ["pathfinder", 0, { ...run, warmup: 0, samples: 5,
                        sampler: "pathfinder" }],
  ];
  for (const [label, at, req] of constrainCases) {
    const { final, messages, mock } = await runWorker(
        { failConstrainAt: at }, req);
    assert.match(String(final.error), new RegExp(
        "constrain failed on draw " + at), label + ": " +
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
          context.stanli_compile = () => ({ result: "STANLI5:dummy",
                                            warnings: [] });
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
    const label = inFlight ? "load fails while awaited" : "load fails idle";
    if (inFlight) {
      const first = await send({ cmd: "preload", stanc: false });
      assert.match(String(first.error), /fetch failed/, label);
    } else {
      const compiled = await send({ cmd: "compile", code: "model {}" });
      assert.equal(compiled.done.mir, "STANLI5:dummy", label);
    }
    await new Promise((r) => setTimeout(r, 10));
    assert.deepEqual(unhandled, [], label + ": unhandled rejection");
    const warmed = await send({ cmd: "preload", stanc: false });
    assert.ok(warmed.done && warmed.done.warmed, label + ": " +
              JSON.stringify(warmed));
    const sampled = await send({ ...run, warmup: 1, samples: 2,
                                 sampler: "nuts" });
    assert.ok(sampled.done, label + ": " + JSON.stringify(sampled));
    assert.equal(loads, 2, label + ": loads");
    mock.assertClean(label);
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
       ["walnuts", "wa_seed_chain"]],
      ["pathfinder", { useWa: true }, { sampler: "pathfinder" },
       ["pathfinder", "wa_seed_chain"]],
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

  console.log("test_worker_leaks OK");
})().catch((err) => {
  console.error("FAIL", err);
  process.exit(1);
});
