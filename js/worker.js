// The stanli worker serves two orthogonal roles:
// - Compiler worker: loads only stanli-compiler.js (stanc3 -> portable MIR)
//   and handles {cmd: "compile"} or {cmd: "preload", stanc: true, wasm: false}.
// - Sampling worker: loads only stanli.js / stanli.wasm and handles
//   {cmd: "run", ...}, {cmd: "releaseModel", modelId}, {cmd: "diagnose", ...},
//   or {cmd: "preload", stanc: false, wasm: true}.
// Each heavy artifact is loaded lazily on first use so neither role pays for
// the other.
"use strict";

// Load the WASM runtime lazily on the first command that needs it, so a
// compile-only worker never downloads or instantiates stanli.wasm. A failed
// load is forgotten once it has rejected, and the next request that needs the
// runtime tries again.
let ready = null;
let moduleInstance = null;
function runtime() {
  if (!ready) {
    if (typeof globalThis.createStanli !== "function")
      importScripts("stanli.js");
    const p = createStanli().then((M) => {
      moduleInstance = M;
      return M;
    });
    ready = p;
    p.catch(() => { if (ready === p) ready = null; });
  }
  return ready;
}

// The shortest interval between two ordinary live sampler messages. The
// first transition and the last transition of each phase are always
// reported; between them a message goes out only when LIVE_MS has passed
// since the previous one. The last warmup message therefore starts the
// interval for the first draws, unless LIVE_ROWS or LIVE_VALUES fills a
// chunk sooner. The page repaints at most every 60 ms, so a shorter interval
// would only add message traffic.
const LIVE_MS = 100;
// A chunk of streamed draws holds at most LIVE_ROWS rows and at most
// LIVE_VALUES numbers (512 KiB), whichever bound is lower, so that a fast
// model with thousands of parameters does not build megabytes of draws
// between two messages. A row wider than LIVE_VALUES goes out alone.
const LIVE_ROWS = 20;
const LIVE_VALUES = 65536;

// BEGIN GENERATED ABI META (tools/gen_python_abi.py)
const FIELD_LAYOUT_WORDS = 5;
const FIELD_LAYOUT_STRIDE = 20;
const N_SAMPLER_COLS = 7;
const N_PATHFINDER_SUMMARY = 4;
const PATHFINDER_SUMMARY = Object.freeze({
  khat: 0,
  selectedIter: 1,
  selectedElbo: 2,
  elapsedMs: 3,
});
const ABI_FIELD_TYPES = Object.freeze({
  stanli_model_opts: Object.freeze({
      "struct_size": "u32", "seed": "u32", "threads_per_chain": "i32",
      "execution_report": "i32", "parallel_write_array": "i32",
      "parallel_blas": "i32",
  }),
  stanli_run_callbacks: Object.freeze({
      "struct_size": "u32", "poll": "u32", "poll_user": "u32",
      "progress": "u32", "progress_user": "u32", "log": "u32",
      "log_user": "u32", "draw": "u32", "draw_user": "u32", "step": "u32",
      "step_user": "u32", "path": "u32", "path_user": "u32",
      "interrupted": "u32",
  }),
  stanli_sample_opts: Object.freeze({
      "struct_size": "u32", "seed": "u32", "chains": "i32", "chain_id": "i32",
      "warmup": "i32", "samples": "i32", "thin": "i32", "delta": "f64",
      "max_depth": "i32", "save_warmup": "i32", "init_radius": "f64",
      "inits": "u32", "num_threads": "i32", "resume_in": "u32",
      "resume_in_len": "u32", "resume_out": "u32", "refresh": "i32",
      "compute_values": "i32", "log_messages": "i32", "allow_relaxed": "i32",
  }),
  stanli_metric_opts: Object.freeze({
      "struct_size": "u32", "metric": "i32", "inv_metric": "u32",
      "step_size": "f64", "adapt_engaged": "i32", "adapt_metric": "i32",
      "adapted_step_size": "u32", "adapted_inv_metric": "u32",
  }),
  stanli_walnuts_opts: Object.freeze({
      "struct_size": "u32", "seed": "u32", "chains": "i32", "chain_id": "i32",
      "warmup": "i32", "samples": "i32", "max_error": "f64",
      "init_radius": "f64", "init": "u32", "num_threads": "i32",
      "refresh": "i32",
  }),
  stanli_pathfinder_init_opts: Object.freeze({
      "struct_size": "u32", "num_iterations": "i32", "num_elbo_draws": "i32",
      "history_size": "i32", "init_radius": "f64",
  }),
  stanli_pathfinder_opts: Object.freeze({
      "struct_size": "u32", "seed": "u32", "chain_id": "i32",
      "num_paths": "i32", "num_draws": "i32", "num_psis_draws": "i32",
      "num_elbo_draws": "i32", "max_lbfgs_iters": "i32", "history_size": "i32",
      "init_alpha": "f64", "tol_obj": "f64", "tol_rel_obj": "f64",
      "tol_grad": "f64", "tol_rel_grad": "f64", "tol_param": "f64",
      "init_radius": "f64", "inits": "u32", "psis_resample": "i32",
      "calculate_lp": "i32", "refresh": "i32",
  }),
});
// END GENERATED ABI META

// A WASM allocation of `bytes` bytes. wasm32 malloc takes a 32-bit size,
// so a larger request would wrap around to a small block; such a request
// throws before malloc is called. A null result for a nonzero size is out of
// memory.
function wasmAlloc(M, bytes) {
  if (!Number.isSafeInteger(bytes) || bytes < 0 || bytes > 0xffffffff)
    throw new RangeError("cannot allocate " + bytes +
                         " bytes in 32-bit WASM memory");
  const ptr = M._malloc(bytes);
  if (!ptr && bytes > 0)
    throw new Error("out of memory: could not allocate " + bytes +
                    " bytes of WASM memory");
  return ptr;
}

// A new NUL-terminated UTF-8 copy of `s` in WASM memory.
function wasmString(M, s) {
  const ptr = M.stringToNewUTF8(s);
  if (!ptr)
    throw new Error("out of memory: could not copy a string of " + s.length +
                    " characters into WASM memory");
  return ptr;
}

// Runs fn(scope) and then releases everything that the scope handed out,
// whether fn returns or throws: scope.alloc(bytes) and scope.cstr(s) give
// WASM blocks that are freed, and scope.addFn(fn, sig) gives function-table
// entries that are removed. The entries come off the table first, so no
// callback outlives the memory it writes to.
function withWasmScope(M, fn) {
  const ptrs = [];
  const fns = [];
  const scope = {
    alloc(bytes) {
      const ptr = wasmAlloc(M, bytes);
      if (ptr) ptrs.push(ptr);
      return ptr;
    },
    cstr(s) {
      const ptr = wasmString(M, s);
      ptrs.push(ptr);
      return ptr;
    },
    addFn(f, sig) {
      const ptr = M.addFunction(f, sig);
      fns.push(ptr);
      return ptr;
    },
  };
  try {
    return fn(scope);
  } finally {
    for (const ptr of fns) M.removeFunction(ptr);
    for (const ptr of ptrs) M._free(ptr);
  }
}

// The chain id of a run request; 1 when the request has none.
function chainIdOf(req) {
  return req.chainId ?? 1;
}

// The stanli compiler (stanc3 plus the portable-MIR encoder) loads only when
// a request arrives with Stan source. Apps that ship a fixed model compile it
// to MIR ahead of time and never pay for the compiler.
function hasStanc() {
  return typeof globalThis.stanli_compile === "function" &&
      typeof globalThis.stanli_compile_model === "function";
}

function ensureStanc() {
  if (!hasStanc()) importScripts("stanli-compiler.js");
}

// The MIR and the compiler's warnings. Defaults to stanli_compile_model
// (model_only: true), which lets stanc3 prune helper UDFs unreachable from
// the model; callers exporting standalone UDFs pass modelOnly: false.
// Throws on a compile error.
function compileMir(code, modelOnly = true) {
  ensureStanc();
  const fnName = modelOnly ? "stanli_compile_model" : "stanli_compile";
  const fn = globalThis[fnName];
  if (typeof fn !== "function")
    throw new Error("stanli-compiler.js has no " + fnName + "() export");
  const sc = fn("embedded_model", code);
  if (sc.errors) throw new Error(Array.from(sc.errors).join("\n"));
  const warnings = Array.from(sc.warnings || [], String);
  return { mir: String(sc.result), warnings };
}

// Transpose row-major `samples x width` doubles straight out of WASM memory
// into column-major JS storage, avoiding an extra draw-major copy.
function transposeCols(M, valuesPtr, samples, width) {
  const cols = new Float64Array(width * samples);
  const heap = M.HEAPF64;
  for (let s = 0, at = valuesPtr / 8; s < samples; ++s)
    for (let i = 0; i < width; ++i, ++at)
      cols[i * samples + s] = heap[at];
  return cols;
}

// Reuse the native report (including rank-normalized R-hat and bulk/tail
// ESS) across all chains. Pack the column-oriented JS draws into the C ABI's
// chain/draw/column order. Keep this work off the UI thread.
// Validate a worker `diagnose` payload before touching WASM memory.
const MAX_WASM_ALLOC_BYTES = 0x7fffffff;

function checkedBytes(label, ...factors) {
  let total = 1;
  let overflow = false;
  for (const f of factors) {
    if (!Number.isSafeInteger(f) || f < 0)
      throw new RangeError(`diagnose: invalid ${label}`);
    if (f === 0) return 0;
    if (overflow || total > Math.floor(MAX_WASM_ALLOC_BYTES / f))
      overflow = true;
    total *= f;
  }
  if (overflow) {
    const exact = factors.reduce((a, b) => a * BigInt(b), 1n);
    throw new RangeError(`cannot allocate ${exact} bytes in 32-bit`);
  }
  return total;
}

function isNumericSeries(v) {
  return Array.isArray(v) ||
         Object.prototype.toString.call(v) === "[object Float64Array]";
}

function diagnose(M, req) {
  if (!req || typeof req !== "object")
    throw new TypeError("diagnose: request must be an object");
  const { names, samples, chains, stats, maxDepth } = req;
  if (!Array.isArray(names) || names.length === 0 ||
      !names.every((n) => typeof n === "string"))
    throw new TypeError("diagnose: names must be a non-empty array of strings");
  if (!Number.isSafeInteger(samples) || samples < 1)
    throw new RangeError("diagnose: samples must be a positive integer");
  if (!Array.isArray(chains) || chains.length < 1)
    throw new TypeError("diagnose: chains must be a non-empty array");
  if (!Array.isArray(stats) || stats.length !== chains.length)
    throw new RangeError("diagnose: stats length must match chains length");
  if (!Number.isSafeInteger(maxDepth) || maxDepth < 0)
    throw new RangeError("diagnose: maxDepth must be a non-negative integer");
  const nCols = names.length;
  const nChains = chains.length;
  const statsPerChain = samples * N_SAMPLER_COLS;
  const drawsBytes = checkedBytes("draws", 8, nChains, samples, nCols);
  const statsBytes = checkedBytes("stats", 8, nChains, samples, N_SAMPLER_COLS);
  const namesBytes = checkedBytes("names", 4, nCols);
  for (let c = 0; c < nChains; ++c) {
    if (!isNumericSeries(stats[c]) || stats[c].length !== statsPerChain)
      throw new RangeError(
          `diagnose: stats[${c}] must have length ${statsPerChain}`);
    if (!chains[c] || typeof chains[c] !== "object")
      throw new TypeError(`diagnose: chains[${c}] must be an object`);
    for (let j = 0; j < nCols; ++j) {
      const col = chains[c][names[j]];
      if (!isNumericSeries(col) || col.length !== samples)
        throw new RangeError(
            `diagnose: chains[${c}][${names[j]}] must have length ${samples}`);
    }
  }
  return withWasmScope(M, ({ alloc, cstr }) => {
    const drawsPtr = alloc(drawsBytes);
    const statsPtr = alloc(statsBytes);
    const namesPtr = alloc(namesBytes);
    const namePtrs = names.map(cstr);
    // Allocations can grow WASM memory: acquire heap views only afterwards.
    new Uint32Array(M.HEAPF64.buffer, namesPtr, nCols).set(namePtrs);
    const drawsView = new Float64Array(
        M.HEAPF64.buffer, drawsPtr, nChains * samples * nCols);
    for (let c = 0; c < nChains; ++c) {
      const chainStats = new Float64Array(
          M.HEAPF64.buffer, statsPtr + c * statsPerChain * 8, statsPerChain);
      chainStats.set(stats[c]);
      for (let j = 0; j < nCols; ++j) {
        const col = chains[c][names[j]];
        for (let s = 0; s < samples; ++s)
          drawsView[(c * samples + s) * nCols + j] = col[s];
      }
    }
    // One call gives the text and its verdict; only a report longer than
    // the first buffer needs a second call.
    const countsPtr = alloc(8);
    let size = 8192;
    let outPtr = alloc(size);
    const report = () => Number(M._stanli_diagnose_report(
        drawsPtr, BigInt(nChains), BigInt(samples), BigInt(nCols),
        namesPtr, statsPtr, maxDepth, countsPtr, countsPtr + 4, outPtr, size));
    const needed = report();
    if (!needed) throw new Error("Could not compute sampling diagnostics");
    if (needed > size) {
      size = needed;
      outPtr = alloc(size);
      if (!report()) throw new Error("Could not compute sampling diagnostics");
    }
    const counts = new Int32Array(M.HEAPF64.buffer, countsPtr, 2);
    return { text: M.UTF8ToString(outPtr), failed: counts[0],
             unavailable: counts[1] };
  });
}

// Pathfinder: one L-BFGS climb, a normal approximation fitted along it,
// and draws from that approximation -- milliseconds, where a sampler
// takes seconds. C++ writes output rows (write_array when present,
// constrained parameters otherwise, filling rejected write_array rows with
// NaN) directly into `valuesPtr`, matching NUTS and WALNUTS. The climb itself
// streams out iterate by iterate so the page can animate it.
//
// The NUTS and WALNUTS chains take the same (seed, chain id), so Pathfinder
// and a chain given the same pair start from the exact same point.
function samplePathfinder(M, model, req, samples, width, errPtr, errLen) {
  return withWasmScope(M, (scope) => {
    const po = structLayout(M, "stanli_pathfinder_opts");
    const optsPtr = scope.alloc(po.size);
    M._stanli_pathfinder_opts_init(optsPtr);
    writeField(M, optsPtr, po, "seed", req.seed >>> 0);
    writeField(M, optsPtr, po, "chain_id", chainIdOf(req));
    writeField(M, optsPtr, po, "num_draws", samples);
    const valuesPtr = scope.alloc(8 * samples * width);
    const nDrawsPtr = scope.alloc(8);
    new BigInt64Array(M.HEAPF64.buffer, nDrawsPtr, 1)[0] = 0n;
    const sumPtr = scope.alloc(8 * N_PATHFINDER_SUMMARY);
    const path = [];
    const co = structLayout(M, "stanli_run_callbacks");
    const runCbPtr = scope.alloc(co.size);
    M._stanli_run_callbacks_init(runCbPtr);
    const cbPtr = scope.addFn((iter, lp) => {
      path.push({ iter, lp });
      if (req.live) postMessage({ live: { phase: "path", iter, lp } });
    }, "vidi");
    writeField(M, runCbPtr, co, "path", cbPtr);
    const rc = M._stanli_pathfinder(
        model, optsPtr, valuesPtr, 0, 0, 0, nDrawsPtr, sumPtr, runCbPtr, errPtr,
        errLen);
    if (rc !== 0) throw new Error(M.UTF8ToString(errPtr));
    const nDraws = Number(new BigInt64Array(M.HEAPF64.buffer, nDrawsPtr, 1)[0]);
    const sum = Array.from(
        M.HEAPF64.subarray(sumPtr / 8, sumPtr / 8 + N_PATHFINDER_SUMMARY));
    return {
      cols: transposeCols(M, valuesPtr, nDraws, width),
      pf: {
        path,
        khat: sum[PATHFINDER_SUMMARY.khat],
        selectedIter: sum[PATHFINDER_SUMMARY.selectedIter],
        selectedElbo: sum[PATHFINDER_SUMMARY.selectedElbo],
        elapsedMs: sum[PATHFINDER_SUMMARY.elapsedMs],
      },
    };
  });
}

// Fit a single Pathfinder approximation and draw one unconstrained start for
// this worker's NUTS chain. A page runs chains in separate workers, each
// with its own (seed, chain id), so the starts and subsequent chains
// reproduce together without sharing mutable WASM state.
function runPathfinderInit(M, model, req, initPtr, errPtr, errLen) {
  const opts = req.pathfinderInit;
  return withWasmScope(M, (scope) => {
    const po = structLayout(M, "stanli_pathfinder_init_opts");
    const optsPtr = scope.alloc(po.size);
    M._stanli_pathfinder_init_opts_init(optsPtr);
    if ("numIterations" in opts)
      writeField(M, optsPtr, po, "num_iterations", opts.numIterations);
    if ("numElboDraws" in opts)
      writeField(M, optsPtr, po, "num_elbo_draws", opts.numElboDraws);
    if ("historySize" in opts)
      writeField(M, optsPtr, po, "history_size", opts.historySize);
    if ("initRadius" in opts)
      writeField(M, optsPtr, po, "init_radius", opts.initRadius);
    if (M._stanli_pathfinder_init_opts_check(optsPtr, errPtr, errLen) !== 0)
      throw new RangeError("pathfinderInit: " + M.UTF8ToString(errPtr));
    const co = structLayout(M, "stanli_run_callbacks");
    const runCbPtr = scope.alloc(co.size);
    M._stanli_run_callbacks_init(runCbPtr);
    const cbPtr = scope.addFn((iter, lp) => {
      if (req.live)
        postMessage({ live: { phase: "pathfinder-init", iter, lp } });
    }, "vidi");
    writeField(M, runCbPtr, co, "path", cbPtr);
    const rc = M._stanli_pathfinder_inits(
        model, req.seed >>> 0, chainIdOf(req), 1, optsPtr, initPtr,
        runCbPtr, errPtr, errLen);
    if (rc !== 0)
      throw new Error("Pathfinder initialization failed: " +
                      M.UTF8ToString(errPtr));
  });
}

// Byte offsets of a C struct's fields, read from the runtime's own layout
// table so that the worker never hard-codes them. The table is scanned once
// per runtime instance and type.
const layoutCache = new WeakMap();
function structLayout(M, type) {
  let byType = layoutCache.get(M);
  if (!byType) layoutCache.set(M, byType = new Map());
  let layout = byType.get(type);
  if (!layout) byType.set(type, layout = readLayout(M, type));
  return layout;
}

function readLayout(M, type) {
  const entries = M._stanli_field_layouts();
  const count = Number(M._stanli_n_field_layouts());
  const fields = {};
  let size = 0;
  for (let i = 0; i < count; ++i) {
    const e = new Uint32Array(
        M.HEAPF64.buffer, entries + FIELD_LAYOUT_STRIDE * i, FIELD_LAYOUT_WORDS);
    if (M.UTF8ToString(e[0]) !== type) continue;
    fields[M.UTF8ToString(e[1])] = e[2];
    size = e[4];
  }
  if (!size) throw new Error("the runtime does not describe " + type);
  return { type, fields, size, types: ABI_FIELD_TYPES[type] || null };
}

function fieldView(M, ptr, layout, field) {
  const offset = layout.fields[field];
  const kind = layout.types && layout.types[field];
  if (offset === undefined || !kind)
    throw new Error(`unknown ABI field ${layout.type}.${field}`);
  const addr = ptr + offset;
  if (kind === "u32") return new Uint32Array(M.HEAPF64.buffer, addr, 1);
  if (kind === "i32") return new Int32Array(M.HEAPF64.buffer, addr, 1);
  if (kind === "f64") return new Float64Array(M.HEAPF64.buffer, addr, 1);
  if (kind === "i64") return new BigInt64Array(M.HEAPF64.buffer, addr, 1);
  throw new Error(`unsupported ABI field kind ${kind} for ${layout.type}.${field}`);
}

function writeField(M, ptr, layout, field, value) {
  fieldView(M, ptr, layout, field)[0] = value;
}

function readField(M, ptr, layout, field) {
  return fieldView(M, ptr, layout, field)[0];
}

// One NUTS chain through the multi-chain sampler, as Python and R run it:
// generated quantities draw from the chain's own stream between stored
// draws, and a rejected generated quantity leaves a row of NaN. When `live`
// is given, live.onRow(i, rowPtr) sees each stored output row as it is
// written and live.onWarmup(i) each warmup transition. Returns the output
// columns (column-major, one column of `samples` draws after another), the
// sampler columns (draw-major), and the run's maximum treedepth.
function sampleNuts(M, model, req, warmup, samples, initPtr, width, live,
                    errPtr, errLen) {
  return withWasmScope(M, (scope) => {
    const so = structLayout(M, "stanli_sample_opts");
    const mo = structLayout(M, "stanli_metric_opts");
    const co = structLayout(M, "stanli_run_callbacks");
    const optsPtr = scope.alloc(so.size);
    const metricPtr = scope.alloc(mo.size);
    const runCbPtr = scope.alloc(co.size);
    M._stanli_sample_opts_init(optsPtr);
    M._stanli_metric_opts_init(metricPtr);
    M._stanli_run_callbacks_init(runCbPtr);
    writeField(M, optsPtr, so, "seed", req.seed >>> 0);
    writeField(M, optsPtr, so, "chains", 1);
    writeField(M, optsPtr, so, "chain_id", chainIdOf(req));
    writeField(M, optsPtr, so, "warmup", warmup);
    writeField(M, optsPtr, so, "samples", samples);
    writeField(M, optsPtr, so, "refresh", live ? 1 : 0);
    writeField(M, optsPtr, so, "delta", +req.delta);
    if (initPtr) writeField(M, optsPtr, so, "inits", initPtr);
    if (warmup === 0)
      writeField(M, metricPtr, mo, "adapt_engaged", 0);

    const valuesPtr = scope.alloc(8 * samples * width);
    const statsPtr = scope.alloc(8 * samples * N_SAMPLER_COLS);
    // refresh 1 calls back after every transition; the row of a sampling
    // transition is already in `values` then.
    const cbPtr = !live ? 0 : scope.addFn((chain, iteration, total, isWarmup) => {
      const i = Number(iteration) - 1;
      if (isWarmup) live.onWarmup(i);
      else live.onRow(i - warmup, valuesPtr + 8 * (i - warmup) * width);
    }, "vijjijji");
    if (cbPtr)
      writeField(M, runCbPtr, co, "progress", cbPtr);
    const rc = M._stanli_sample(
        model, optsPtr, metricPtr, 0, 0, statsPtr, valuesPtr,
        runCbPtr, 0, errPtr, errLen);
    if (rc !== 0) throw new Error(M.UTF8ToString(errPtr));
    return {
      cols: transposeCols(M, valuesPtr, samples, width),
      stats: M.HEAPF64.slice(
          statsPtr / 8, statsPtr / 8 + samples * N_SAMPLER_COLS),
      maxDepth: readField(M, optsPtr, so, "max_depth"),
    };
  });
}

// The live stream of a sampler run. The page plots the chain as it grows
// from the constrained parameters, the first `nLive` columns of each row.
// Streaming is opt-in: without a live consumer the sampler runs the plain
// path and pays nothing for callbacks or message traffic.
//
// Post by elapsed time, not by transition count. One transition costs
// anywhere from microseconds to seconds (ldaK5 runs about a thousand
// gradients of 2.5 ms each per warmup transition), so any fixed count
// either floods the page or leaves it silent for minutes. A message goes
// out on the first transition, at most every LIVE_MS after that, and on the
// last transition of each phase. A chunk of draws also goes out as soon as
// it reaches rowCap rows.
function liveStream(M, names, nLive, warmup, samples) {
  postMessage({ liveMeta: { names: names.slice(0, nLive), warmup, samples } });
  const rowCap = Math.max(1, Math.min(LIVE_ROWS,
                                      Math.floor(LIVE_VALUES / nLive)));
  let pend = [];
  let lastPost = -Infinity;
  const due = (force) => {
    const now = performance.now();
    if (!force && now - lastPost < LIVE_MS) return false;
    lastPost = now;
    return true;
  };
  return {
    onWarmup(i) {
      if (due(i + 1 === warmup))
        postMessage({ live: { phase: "warmup", i: i + 1 } });
    },
    onRow(i, rowPtr) {
      pend.push(M.HEAPF64.slice(rowPtr / 8, rowPtr / 8 + nLive));
      if (due(i + 1 === samples || pend.length >= rowCap)) {
        const chunk = new Float64Array(pend.length * nLive);
        pend.forEach((r, k) => chunk.set(r, k * nLive));
        pend = [];
        postMessage({ live: { phase: "sampling", i: i + 1, nCon: nLive,
                              rows: chunk.buffer } }, [chunk.buffer]);
      }
    },
  };
}

// One WALNUTS chain. C++ writes output rows (write_array when present,
// constrained parameters otherwise) directly into `valuesPtr` BEFORE firing
// the draw callback, matching NUTS and avoiding callback re-entrancy on the
// model handle. WALNUTS's tunable is the max Hamiltonian error per macro step,
// and 0 asks the runtime for its default.
function sampleWalnuts(M, model, req, warmup, samples, width, live,
                       errPtr, errLen) {
  return withWasmScope(M, (scope) => {
    const wo = structLayout(M, "stanli_walnuts_opts");
    const co = structLayout(M, "stanli_run_callbacks");
    const wOptsPtr = scope.alloc(wo.size);
    const runCbPtr = scope.alloc(co.size);
    M._stanli_walnuts_opts_init(wOptsPtr);
    M._stanli_run_callbacks_init(runCbPtr);
    writeField(M, wOptsPtr, wo, "seed", req.seed >>> 0);
    writeField(M, wOptsPtr, wo, "chain_id", chainIdOf(req));
    writeField(M, wOptsPtr, wo, "warmup", warmup);
    writeField(M, wOptsPtr, wo, "samples", samples);
    writeField(M, wOptsPtr, wo, "max_error",
               req.maxError == null ? 0 : +req.maxError);
    const valuesPtr = scope.alloc(8 * samples * width);
    const cbPtr = !live ? 0 : scope.addFn((i, wu) => {
      if (wu) live.onWarmup(i);
      else live.onRow(i, valuesPtr + 8 * i * width);
    }, "viii");
    if (cbPtr)
      writeField(M, runCbPtr, co, "step", cbPtr);
    // The start is drawn in (-2, 2) as for NUTS. WALNUTS has no
    // counterpart for most NUTS sampler columns, so it returns no stats.
    const rc = M._stanli_sample_walnuts(
        model, wOptsPtr, 0, 0, valuesPtr, 0, runCbPtr, errPtr, errLen);
    if (rc !== 0) throw new Error(M.UTF8ToString(errPtr));
    return {
      cols: transposeCols(M, valuesPtr, samples, width),
    };
  });
}

// Authoritative cache residency lives on the main thread (js/index.mjs), which
// assigns a monotonic `modelId` on every build miss and omits `mir`/`dataJson`
// on cache hits. The worker keeps only `{id, tdRng, model}` — zero retained
// MIR or JSON strings in the worker JS heap. Only one model is kept, it is
// freed before another is built, and a failed build/run frees it.
let cached = null;  // {id, tdRng, model}

function releaseModel(M) {
  if (!cached) return;
  const { model } = cached;
  cached = null;
  M._stanli_model_free(model);
}

// Whether `req` matches the cached model handle by authoritative `modelId`.
function canReuseModel(req) {
  return req.modelId != null && cached && cached.id === req.modelId;
}

// The model for `req`: the cached one when its `modelId` matches, or a new
// one built from `req.mir` and `req.dataJson`, which then replaces the cache.
function modelFor(M, req, errPtr, errLen, say) {
  if (canReuseModel(req))
    return { model: cached.model, reused: true, tdRng: cached.tdRng };
  if (!req.mir)
    throw new Error("stanli worker: run request requires compiled MIR");
  releaseModel(M);
  say("lowering MIR -> op graph");
  const dataJson = req.dataJson || "{}";
  const seed = (req.seed ?? 1) >>> 0;
  // The MIR, the data and the options are freed as soon as the model is
  // built, before the draw buffers are allocated.
  const model = withWasmScope(M, ({ alloc, cstr }) => {
    const mo = structLayout(M, "stanli_model_opts");
    const mirPtr = cstr(req.mir);
    const dataPtr = cstr(dataJson);
    // The construction seed CmdStan would use: transformed data draws from
    // it once, at build time, so every chain of this run shares them.
    const optsPtr = alloc(mo.size);
    M._stanli_model_opts_init(optsPtr);
    writeField(M, optsPtr, mo, "seed", seed);
    return M._stanli_model_new_with_opts(mirPtr, dataPtr, optsPtr, errPtr,
                                         errLen);
  });
  if (!model) throw new Error(M.UTF8ToString(errPtr));
  const tdRng = M._stanli_transformed_data_rng(model) !== 0;
  cached = { id: req.modelId ?? null, tdRng, model };
  return { model, reused: false, tdRng };
}

// Runs the requested sampler on the model for `req`, then posts `{done}`.
function runModel(M, req, t0, say) {
  // Validate sampler options and MIR presence before touching the cached model
  // so malformed requests never evict a healthy compiled model.
  if (!Number.isInteger(req.samples) || req.samples < 0 ||
      !Number.isInteger(req.warmup) || req.warmup < 0)
    throw new RangeError("samples and warmup must be non-negative integers");
  const samples = req.samples;
  const warmup = req.warmup;
  if (!canReuseModel(req) && !req.mir)
    throw new Error("stanli worker: run request requires compiled MIR");

  const tReady = performance.now();
  const errLen = 8192;
  try {
    withWasmScope(M, ({ alloc }) => {
      const errPtr = alloc(errLen);
      const { model, reused, tdRng } = modelFor(M, req, errPtr, errLen, say);
      const tCompile = reused ? tReady : performance.now();

      const n = Number(M._stanli_n_unconstrained(model));
      if (req.sampler != null && req.sampler !== "nuts" &&
          req.sampler !== "pathfinder" && req.sampler !== "walnuts")
        throw new RangeError("unknown sampler " + JSON.stringify(req.sampler));
      const sampler = req.sampler == null ? "nuts" : req.sampler;
      const pathfinder = sampler === "pathfinder";
      say(pathfinder
          ? "Pathfinder: L-BFGS path + " + samples + " draws"
          : (sampler === "walnuts" ? "WALNUTS: " : "NUTS: ") + warmup +
            " warmup + " + samples + " draws");
      // Every CmdStan CSV column (constrained params, transformed
      // parameters, generated quantities). Models without a generated
      // quantities section have only the constrained view, which
      // stanli_constrain writes.
      const useWa = Number(M._stanli_wa_n_columns(model)) > 0;
      const nCon = Number(M._stanli_n_output_columns(model));
      const generatedStart = useWa
          ? Number(M._stanli_wa_n_generated_start(model)) : nCon;
      const names = [];
      for (let i = 0; i < nCon; ++i)
        names.push(M.UTF8ToString(
            M._stanli_output_column_name(model, BigInt(i))));
      const live = req.live && !pathfinder
          ? liveStream(M, names, Number(M._stanli_n_constrained(model)),
                       warmup, samples)
          : null;

      let pf = null;
      let samplerStats = null;
      let maxDepth = null;  // NUTS only
      let cols = null;  // output columns, column-major
      if (sampler === "pathfinder") {
        const run = samplePathfinder(M, model, req, samples, nCon, errPtr,
                                     errLen);
        cols = run.cols;
        pf = run.pf;
      } else if (sampler === "walnuts") {
        const run = sampleWalnuts(M, model, req, warmup, samples, nCon, live,
                                  errPtr, errLen);
        cols = run.cols;
      } else {
        const initPtr = req.pathfinderInit ? alloc(8 * n) : 0;
        if (req.pathfinderInit) {
          say("Pathfinder initialization: fitting approximation");
          runPathfinderInit(M, model, req, initPtr, errPtr, errLen);
          say("Pathfinder initialization complete; starting NUTS");
        }
        const run = sampleNuts(M, model, req, warmup, samples, initPtr, nCon,
                               live, errPtr, errLen);
        cols = run.cols;
        samplerStats = run.stats;
        maxDepth = run.maxDepth;
      }
      const tSample = performance.now();

      postMessage({
        done: {
          names, samples, generatedStart, pathfinder: pf, sampler,
          maxDepth,
          samplerStats: samplerStats ? samplerStats.buffer : null,
          columns: cols.buffer,
          // Tells the page whether this model depends on its build seed.
          tdRng,
          ms: {
            stanc: 0,
            lower: tCompile - tReady,
            sample: tSample - tCompile,
            total: performance.now() - t0,
          },
        },
      }, samplerStats ? [cols.buffer, samplerStats.buffer] : [cols.buffer]);
    });
  } catch (err) {
    releaseModel(M);
    throw err;
  }
}

onmessage = async (e) => {
  const req = e.data;
  const t0 = performance.now();
  const say = (status) => postMessage({ status });
  try {
    if (req.cmd === "releaseModel") {
      if (moduleInstance && cached &&
          (req.modelId == null || cached.id === req.modelId))
        releaseModel(moduleInstance);
      return;
    }
    if (req.cmd === "preload") {
      // Warm only the requested artifact: compiler workers pass
      // {stanc: true, wasm: false}; sampling workers pass
      // {stanc: false, wasm: true} (defaulting wasm to true for callers
      // that omit it).
      if (req.stanc) ensureStanc();
      if (req.wasm !== false) await runtime();
      postMessage({ done: { warmed: true,
                            stanc: hasStanc(),
                            ms: { preload: performance.now() - t0 } } });
      return;
    }
    if (req.cmd === "compile") {
      // Compile once in the dedicated compiler worker: sampling workers take
      // portable MIR and never load stanc3.
      say("compiling Stan -> MIR (stanc3)");
      const sc = compileMir(req.code, req.modelOnly !== false);
      postMessage({ done: { mir: sc.mir,
                            warnings: sc.warnings,
                            ms: { stanc: performance.now() - t0 } } });
      return;
    }
    const M = await runtime();
    if (req.cmd === "diagnose") {
      postMessage({ done: diagnose(M, req) });
      return;
    }
    runModel(M, req, t0, say);
  } catch (err) {
    // `stanc` tells the page whether this worker has the compiler, so a
    // compiler that failed to load is loaded again by the next request.
    postMessage({ error: String(err && err.message || err),
                  stanc: hasStanc() });
  }
};
