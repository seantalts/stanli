// The sampling worker: stanc3 (js_of_ocaml) compiles the model to MIR,
// stanli.wasm lowers it and runs NUTS or WALNUTS. Everything heavy lives
// here so the page never blocks. Protocol: {cmd: "run", code, dataJson,
// seed, chainId, warmup, samples, delta, sampler, maxError, pathfinderInit}
// in; {status} progress messages and one {done} or {error} out. `sampler` is "nuts",
// "walnuts" or "pathfinder".
"use strict";
importScripts("stanli.js");

// The runtime starts loading as soon as the worker does, so that it loads
// while the first request compiles. A failed load is forgotten once it has
// rejected, and the next request that needs the runtime tries again.
let ready = null;
function runtime() {
  if (!ready) {
    const p = createStanli();
    ready = p;
    p.catch(() => { if (ready === p) ready = null; });
  }
  return ready;
}
runtime();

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

// Cooperative abort flag backed by an optional 4-byte SharedArrayBuffer.
// Read via Atomics.load inside C poll callbacks and between phases so Stop
// leaves warmed workers, WASM memory, JIT code, and stanc3 intact.
function cancelProbe(req) {
  const view = req.cancel ? new Int32Array(req.cancel) : null;
  return {
    active: view !== null,
    isCancelled: () => view !== null && Atomics.load(view, 0) !== 0,
  };
}

function withCancelReady(cancel, fn) {
  if (!cancel.active) return fn();
  postMessage({ cancelReady: true });
  try {
    return fn();
  } finally {
    postMessage({ cancelReady: false });
  }
}

// Allocate cooperative-abort poll plumbing in `scope` when `cancel.active` is
// true, invoke `fn(pollPtr, interruptedPtr)`, and return `{ rc, interrupted }`.
function withPoll(M, scope, cancel, invoke) {
  const interruptedPtr = cancel.active ? scope.alloc(4) : 0;
  if (interruptedPtr)
    new Int32Array(M.HEAPF64.buffer, interruptedPtr, 1)[0] = 0;
  const pollPtr = cancel.active
      ? scope.addFn(() => cancel.isCancelled() ? 1 : 0, "ii") : 0;
  const rc = invoke(pollPtr, interruptedPtr);
  const interrupted = interruptedPtr !== 0 &&
      new Int32Array(M.HEAPF64.buffer, interruptedPtr, 1)[0] !== 0;
  return { rc, interrupted };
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
function diagnose(M, req) {
  return withWasmScope(M, ({ alloc, cstr }) => {
    const { names, samples, chains, stats, maxDepth } = req;
    const nCols = names.length;
    const drawsPtr = alloc(8 * chains.length * samples * nCols);
    const statsPtr = alloc(8 * chains.length * samples * 7);
    const namesPtr = alloc(4 * nCols);
    const namePtrs = names.map(cstr);
    // Allocations can grow WASM memory: acquire heap views only afterwards.
    new Uint32Array(M.HEAPF64.buffer, namesPtr, nCols).set(namePtrs);
    for (let c = 0; c < chains.length; ++c) {
      M.HEAPF64.set(stats[c], statsPtr / 8 + c * samples * 7);
      for (let j = 0; j < nCols; ++j)
        for (let s = 0; s < samples; ++s)
          M.HEAPF64[drawsPtr / 8 + (c * samples + s) * nCols + j] =
              chains[c][names[j]][s];
    }
    // One call gives the text and its verdict; only a report longer than
    // the first buffer needs a second call.
    const countsPtr = alloc(8);
    let size = 8192;
    let outPtr = alloc(size);
    const report = () => Number(M._stanli_diagnose_report(
        drawsPtr, BigInt(chains.length), BigInt(samples), BigInt(nCols),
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
function samplePathfinder(M, model, req, samples, width, cancel, errPtr,
                          errLen) {
  return withWasmScope(M, (scope) => {
    const valuesPtr = scope.alloc(8 * samples * width);
    const sumPtr = scope.alloc(8 * 4);
    const path = [];
    const cbPtr = scope.addFn((iter, lp) => {
      if (cancel.isCancelled()) return;
      path.push({ iter, lp });
      if (req.live) postMessage({ live: { phase: "path", iter, lp } });
    }, "vidi");
    const { rc, interrupted } = withPoll(
        M, scope, cancel, (pollPtr, interruptedPtr) =>
            M._stanli_run_pathfinder_values_with_poll(
                model, req.seed >>> 0, chainIdOf(req), samples, 0, 0, 0,
                valuesPtr, sumPtr, cbPtr, 0, pollPtr, 0, interruptedPtr,
                errPtr, errLen));
    if (rc !== 0) throw new Error(M.UTF8ToString(errPtr));
    if (interrupted) return { cancelled: true, cols: null, pf: null };
    const sum = Array.from(M.HEAPF64.subarray(sumPtr / 8, sumPtr / 8 + 4));
    return {
      cancelled: false,
      cols: transposeCols(M, valuesPtr, samples, width),
      pf: { path, khat: sum[0], selectedIter: sum[1], selectedElbo: sum[2],
            elapsedMs: sum[3] },
    };
  });
}

// Fit a single Pathfinder approximation and draw one unconstrained start for
// this worker's NUTS chain. A page runs chains in separate workers, each
// with its own (seed, chain id), so the starts and subsequent chains
// reproduce together without sharing mutable WASM state.
function runPathfinderInit(M, model, req, initPtr, cancel, errPtr, errLen) {
  const opts = req.pathfinderInit;
  return withWasmScope(M, (scope) => {
    const po = structLayout(M, "stanli_pathfinder_init_opts");
    const optsPtr = scope.alloc(po.size);
    M._stanli_pathfinder_init_opts_init(optsPtr);
    const i32 = (field, v) =>
      new Int32Array(M.HEAPF64.buffer, optsPtr + po.fields[field], 1)[0] = v;
    const getI32 = (field) =>
      new Int32Array(M.HEAPF64.buffer, optsPtr + po.fields[field], 1)[0];
    if ("numIterations" in opts) i32("num_iterations", opts.numIterations);
    if ("numElboDraws" in opts) i32("num_elbo_draws", opts.numElboDraws);
    if ("historySize" in opts) i32("history_size", opts.historySize);
    if ("initRadius" in opts)
      new Float64Array(M.HEAPF64.buffer,
                       optsPtr + po.fields.init_radius, 1)[0] = opts.initRadius;
    if (M._stanli_pathfinder_init_opts_check(optsPtr, errPtr, errLen) !== 0)
      throw new RangeError("pathfinderInit: " + M.UTF8ToString(errPtr));
    const numIterations = getI32("num_iterations");
    const numElboDraws = getI32("num_elbo_draws");
    const historySize = getI32("history_size");
    const initRadius = new Float64Array(
        M.HEAPF64.buffer, optsPtr + po.fields.init_radius, 1)[0];
    const cbPtr = scope.addFn((iter, lp) => {
      if (req.live && !cancel.isCancelled())
        postMessage({ live: { phase: "pathfinder-init", iter, lp } });
    }, "vidi");
    const { rc, interrupted } = withPoll(
        M, scope, cancel, (pollPtr, interruptedPtr) =>
            M._stanli_pathfinder_inits_with_poll(
                model, req.seed >>> 0, chainIdOf(req), 1, numIterations,
                numElboDraws, historySize, initRadius, initPtr,
                cbPtr, 0, pollPtr, 0, interruptedPtr, errPtr, errLen));
    if (rc !== 0)
      throw new Error("Pathfinder initialization failed: " +
                      M.UTF8ToString(errPtr));
    return interrupted;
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
    // {const char* type, const char* field, size_t offset, size, type_size}
    const e = new Uint32Array(M.HEAPF64.buffer, entries + 20 * i, 5);
    if (M.UTF8ToString(e[0]) !== type) continue;
    fields[M.UTF8ToString(e[1])] = e[2];
    size = e[4];
  }
  if (!size) throw new Error("the runtime does not describe " + type);
  return { fields, size };
}

// One NUTS chain through the multi-chain sampler, as Python and R run it:
// generated quantities draw from the chain's own stream between stored
// draws, and a rejected generated quantity leaves a row of NaN. When `live`
// is given, live.onRow(i, rowPtr) sees each stored output row as it is
// written and live.onWarmup(i) each warmup transition. Returns the output
// columns (column-major, one column of `samples` draws after another), the
// sampler columns (draw-major), and the run's maximum treedepth.
function sampleNuts(M, model, req, warmup, samples, initPtr, width, live,
                    cancel, errPtr, errLen) {
  return withWasmScope(M, (scope) => {
    const so = structLayout(M, "stanli_sample_opts");
    const mo = structLayout(M, "stanli_metric_opts");
    const optsPtr = scope.alloc(so.size);
    const metricPtr = scope.alloc(mo.size);
    M._stanli_sample_opts_init(optsPtr);
    M._stanli_metric_opts_init(metricPtr);
    const u32 = (field, v) =>
      new Uint32Array(M.HEAPF64.buffer, optsPtr + so.fields[field], 1)[0] = v;
    const i32 = (field, v) =>
      new Int32Array(M.HEAPF64.buffer, optsPtr + so.fields[field], 1)[0] = v;
    u32("seed", req.seed >>> 0);
    i32("chains", 1);
    i32("chain_id", chainIdOf(req));
    i32("warmup", warmup);
    i32("samples", samples);
    new Float64Array(M.HEAPF64.buffer, optsPtr + so.fields.delta, 1)[0] =
        +req.delta;
    if (initPtr) u32("inits", initPtr);
    if (warmup === 0)
      new Int32Array(M.HEAPF64.buffer,
                     metricPtr + mo.fields.adapt_engaged, 1)[0] = 0;

    const valuesPtr = scope.alloc(8 * samples * width);
    const statsPtr = scope.alloc(8 * samples * 7);
    // refresh 1 calls back after every transition; the row of a sampling
    // transition is already in `values` then.
    const cbPtr = !live ? 0 : scope.addFn((chain, iteration, total, isWarmup) => {
      if (cancel.isCancelled()) return;
      const i = Number(iteration) - 1;
      if (isWarmup) live.onWarmup(i);
      else live.onRow(i - warmup, valuesPtr + 8 * (i - warmup) * width);
    }, "vijjijji");
    const { rc, interrupted } = withPoll(
        M, scope, cancel, (pollPtr, interruptedPtr) =>
            M._stanli_sample_multi_metric(
                model, optsPtr, metricPtr, live ? 1 : 0, 0, statsPtr, valuesPtr,
                cbPtr, 0, pollPtr, 0, interruptedPtr, 0, errPtr, errLen));
    if (rc !== 0) throw new Error(M.UTF8ToString(errPtr));
    if (interrupted) return { cancelled: true };
    return {
      cancelled: false,
      cols: transposeCols(M, valuesPtr, samples, width),
      stats: M.HEAPF64.slice(statsPtr / 8, statsPtr / 8 + samples * 7),
      maxDepth: new Int32Array(M.HEAPF64.buffer,
                               optsPtr + so.fields.max_depth, 1)[0],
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
function sampleWalnuts(M, model, req, warmup, samples, width, live, cancel,
                       errPtr, errLen) {
  return withWasmScope(M, (scope) => {
    const valuesPtr = scope.alloc(8 * samples * width);
    const cbPtr = !live ? 0 : scope.addFn((i, wu) => {
      if (cancel.isCancelled()) return;
      if (wu) live.onWarmup(i);
      else live.onRow(i, valuesPtr + 8 * i * width);
    }, "viii");
    // The start is drawn in (-2, 2) as for NUTS. WALNUTS has no
    // counterpart for most NUTS sampler columns, so it returns no stats.
    const { rc, interrupted } = withPoll(
        M, scope, cancel, (pollPtr, interruptedPtr) =>
            M._stanli_sample_walnuts_values_with_poll(
                model, req.seed >>> 0, chainIdOf(req), warmup, samples,
                +req.maxError || 0, 2, 0, 0, 0, valuesPtr, cbPtr, 0, pollPtr,
                0, interruptedPtr, errPtr, errLen));
    if (rc !== 0) throw new Error(M.UTF8ToString(errPtr));
    if (interrupted) return { cancelled: true, cols: null };
    return {
      cancelled: false,
      cols: transposeCols(M, valuesPtr, samples, width),
    };
  });
}

// The model of the last run on this worker, kept for the next run with the
// same MIR and data. Building a model decodes the MIR, parses the data,
// runs transformed data, lowers and optimizes the program and, where the
// JIT is on, compiles it to WebAssembly, so a second chain or a second
// sampler on the same worker starts at once. A model whose transformed data draws from an RNG depends
// on the seed too (stanli_transformed_data_rng); any other model can run
// with any seed. Sampling leaves no state in the model that the next run
// would see: each run seeds its own streams. Only one model is kept, it is
// freed before another is built, and a failed run frees it, since the run
// may have stopped partway. Terminating the worker frees it with the rest
// of WASM memory.
let cached = null;  // {mir, dataJson, seed, tdRng, model}

function releaseModel(M) {
  if (!cached) return;
  const { model } = cached;
  cached = null;
  M._stanli_model_free(model);
}

// The model for (mir, dataJson, seed): the cached one when it fits, or a
// new one, which then takes its place in the cache.
function modelFor(M, mir, dataJson, seed, errPtr, errLen, say) {
  if (cached && cached.mir === mir && cached.dataJson === dataJson &&
      (!cached.tdRng || cached.seed === seed))
    return { model: cached.model, reused: true, tdRng: cached.tdRng };
  releaseModel(M);
  say("lowering MIR -> op graph");
  // The MIR, the data and the options are freed as soon as the model is
  // built, before the draw buffers are allocated.
  const model = withWasmScope(M, ({ alloc, cstr }) => {
    const mo = structLayout(M, "stanli_model_opts");
    const mirPtr = cstr(mir);
    const dataPtr = cstr(dataJson);
    // The construction seed CmdStan would use: transformed data draws from
    // it once, at build time, so every chain of this run shares them.
    const optsPtr = alloc(mo.size);
    M._stanli_model_opts_init(optsPtr);
    new Uint32Array(M.HEAPF64.buffer, optsPtr + mo.fields.seed, 1)[0] = seed;
    return M._stanli_model_new_with_opts(mirPtr, dataPtr, optsPtr, errPtr,
                                         errLen);
  });
  if (!model) throw new Error(M.UTF8ToString(errPtr));
  const tdRng = M._stanli_transformed_data_rng(model) !== 0;
  cached = { mir, dataJson, seed, tdRng, model };
  const note = M.UTF8ToString(M._stanli_warnings(model));
  if (note) console.warn(note);
  return { model, reused: false, tdRng };
}

// Runs the requested sampler on the model for `mir` and the request's data,
// then posts the {done} (or {cancelled}) message.
function runModel(M, req, mir, t0, tStanc, say, cancel) {
  const errLen = 8192;
  try {
    withWasmScope(M, ({ alloc }) => {
      const errPtr = alloc(errLen);
      const { model, reused, tdRng } = modelFor(
          M, mir, req.dataJson || "{}", (req.seed ?? 1) >>> 0, errPtr, errLen,
          say);
      const tCompile = reused ? tStanc : performance.now();
      const postCancelled = () => {
        postMessage({ cancelled: true, stanc: hasStanc(), tdRng });
      };
      if (cancel.isCancelled()) {
        postCancelled();
        return;
      }

      const n = Number(M._stanli_n_unconstrained(model));
      const samples = req.samples | 0;
      const warmup = req.warmup | 0;
      if (samples < 0 || warmup < 0)
        throw new Error("samples and warmup must be non-negative");
      const sampler = req.sampler === "pathfinder" || req.sampler === "walnuts"
          ? req.sampler : "nuts";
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
      const cancelled = withCancelReady(cancel, () => {
        if (sampler === "pathfinder") {
          const run = samplePathfinder(M, model, req, samples, nCon, cancel,
                                       errPtr, errLen);
          if (run.cancelled || cancel.isCancelled()) return true;
          cols = run.cols;
          pf = run.pf;
          return false;
        }
        if (sampler === "walnuts") {
          const run = sampleWalnuts(M, model, req, warmup, samples, nCon, live,
                                    cancel, errPtr, errLen);
          if (run.cancelled || cancel.isCancelled()) return true;
          cols = run.cols;
          return false;
        }
        const initPtr = req.pathfinderInit ? alloc(8 * n) : 0;
        if (req.pathfinderInit) {
          say("Pathfinder initialization: fitting approximation");
          if (runPathfinderInit(M, model, req, initPtr, cancel, errPtr,
                                errLen) || cancel.isCancelled())
            return true;
          say("Pathfinder initialization complete; starting NUTS");
        }
        const run = sampleNuts(M, model, req, warmup, samples, initPtr, nCon,
                               live, cancel, errPtr, errLen);
        if (run.cancelled || cancel.isCancelled()) return true;
        cols = run.cols;
        samplerStats = run.stats;
        maxDepth = run.maxDepth;
        return false;
      });
      if (cancelled) {
        postCancelled();
        return;
      }
      const tSample = performance.now();

      postMessage({
        done: {
          names, samples, generatedStart, pathfinder: pf, sampler,
          maxDepth,
          samplerStats: samplerStats ? samplerStats.buffer : null,
          exactLp: M._stanli_exact_lp() !== 0,
          columns: cols.buffer,
          // Tells the page which later runs can reuse this worker's model.
          tdRng,
          ms: {
            stanc: tStanc - t0,
            lower: tCompile - tStanc,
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
  const cancel = cancelProbe(req);
  try {
    if (cancel.isCancelled()) {
      postMessage({ cancelled: true, stanc: hasStanc() });
      return;
    }
    if (req.cmd === "preload") {
      // Warm the worker before anyone needs it: instantiate the wasm
      // runtime and, when asked, parse the 3.0 MB compiler. Sent by the
      // page at idle so the first Run pays neither load.
      if (req.stanc) ensureStanc();
      await runtime();
      postMessage({ done: { warmed: true,
                            stanc: hasStanc(),
                            ms: { preload: performance.now() - t0 } } });
      return;
    }
    if (req.cmd === "compile") {
      // Compile once here, sample everywhere: chain workers take the MIR
      // and never load the compiler.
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
    if (cancel.isCancelled()) {
      postMessage({ cancelled: true, stanc: hasStanc() });
      return;
    }
    let mir = req.mir;
    if (!mir) {
      say("compiling Stan -> MIR (stanc3)");
      try {
        ({ mir } = compileMir(req.code, req.modelOnly !== false));
      } catch (err) {
        // A failed run keeps no model, whatever the step that failed: the
        // page forgets this worker's model on any error reply.
        releaseModel(M);
        throw err;
      }
      if (cancel.isCancelled()) {
        postMessage({ cancelled: true, stanc: hasStanc() });
        return;
      }
    }
    runModel(M, req, mir, t0, performance.now(), say, cancel);
  } catch (err) {
    // `stanc` tells the page whether this worker has the compiler, so a
    // compiler that failed to load is loaded again by the next request.
    postMessage({ error: String(err && err.message || err),
                  stanc: hasStanc() });
  }
};
