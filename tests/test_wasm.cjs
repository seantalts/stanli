// The WASM build end to end under Node: load the module, compile eight
// schools from Stan source, evaluate a gradient, sample, and check the
// posterior mean of mu. Mirrors the wheel smoke test.
//
//   node tests/test_wasm.cjs [stanli.js] [stanli-compiler.js]
"use strict";
const fs = require("fs");
const path = require("path");

const modPath = path.resolve(
    process.argv[2] || path.join(__dirname, "..", "build-wasm", "stanli.js"));
const createStanli = require(modPath);
const compilerPath = process.argv[3] && path.resolve(process.argv[3]);

function fail(msg) {
  console.error("FAIL " + msg);
  process.exit(1);
}

// The build generates tests/fixtures/es.mir with stanli's own compiler.
function fixtureMir(fixtures) {
  const file = path.join(fixtures, "es.mir");
  if (!fs.existsSync(file))
    throw new Error("missing generated MIR " + file + "; build the native tree");
  return fs.readFileSync(file, "utf8");
}

// Strip JS (and, for HTML files, HTML) comments while preserving string and
// template literals so URLs like "https://..." are not truncated.
function stripComments(src, isHtml) {
  const s = isHtml ? src.replace(/<!--[\s\S]*?-->/g, " ") : src;
  return s.replace(
      new RegExp(
          '\\x22(?:\\\\.|[^\\x22\\\\\\r\\n])*\\x22' +
          '|\\x27(?:\\\\.|[^\\x27\\\\\\r\\n])*\\x27' +
          '|\\x60(?:\\\\.|[^\\x60\\\\])*\\x60' +
          '|//[^\\r\\n]*|/\\*[\\s\\S]*?\\*/',
          "g"),
      (tok) => (tok.startsWith("//") || tok.startsWith("/*") ? " " : tok));
}

// Verify that CMakeLists.txt's _stanli_wasm_exports matches every _stanli_* /
// _bs_* symbol referenced by js/, web/, and the WASM/worker test, check, and
// bench scripts, that each one is actually exported by M, and that dead
// runtime method cwrap is absent.
function checkWasmExports(M) {
  const repo = path.join(__dirname, "..");
  const cmakeText = fs.readFileSync(path.join(repo, "CMakeLists.txt"), "utf8");
  const block = cmakeText.match(
      /set\(_stanli_wasm_exports\s+([\s\S]*?)\)/);
  if (!block) fail("missing set(_stanli_wasm_exports ...) in CMakeLists.txt");
  const cmakeExports = block[1].split(/\s+/).filter(Boolean);
  const cmakeSet = new Set(cmakeExports);
  if (cmakeSet.size !== cmakeExports.length)
    fail("duplicate entries in _stanli_wasm_exports");

  const generated = new Set(["stanli.js", "stanli-compiler.js", "stanc.js"]);
  const listDir = (dir, pred) => {
    const full = path.join(repo, dir);
    if (!fs.existsSync(full)) return [];
    return fs.readdirSync(full)
        .filter((f) => !generated.has(f) && pred(f))
        .map((f) => path.join(dir, f))
        .sort();
  };
  const callerFiles = [
    ...listDir("js", (f) => /\.(?:c|m)?js$/.test(f)),
    ...listDir("web", (f) => /\.(?:c|m)?js$|\.html$/.test(f)),
    ...listDir("tests", (f) => /(?:wasm|worker).*\.cjs$/.test(f)),
    ...listDir("tools", (f) => /wasm.*\.cjs$/.test(f)),
  ];
  const symRe = new RegExp(
      "(?:\\.|[\\x22\\x27\\x60])(_(?:stanli|bs)_[a-zA-Z0-9_]+)\\b", "g");
  const usedSet = new Set();
  for (const rel of callerFiles) {
    const src = stripComments(
        fs.readFileSync(path.join(repo, rel), "utf8"), rel.endsWith(".html"));
    for (const m of src.matchAll(symRe)) usedSet.add(m[1]);
  }
  const missing = [...usedSet].filter((s) => !cmakeSet.has(s)).sort();
  const unused = [...cmakeSet].filter((s) => !usedSet.has(s)).sort();
  if (missing.length)
    fail("symbols used in JS/WASM callers but missing from " +
         "CMake _stanli_wasm_exports: " + missing.join(", "));
  if (unused.length)
    fail("symbols in CMake _stanli_wasm_exports with no JS/WASM callers: " +
         unused.join(", "));
  for (const s of cmakeExports) {
    if (typeof M[s] !== "function")
      fail("wasm module missing declared export " + s);
  }
  if (typeof M.cwrap !== "undefined")
    fail("unexpected dead runtime export M.cwrap");
}

createStanli().then((M) => {
  checkWasmExports(M);
  const fixtures = path.join(__dirname, "fixtures");
  let mir;
  let portableCompile = null;
  if (compilerPath) {
    const exported = require(compilerPath);
    const portable =
        (exported && exported.stanli_compile) || globalThis.stanli_compile;
    const code = fs.readFileSync(path.join(fixtures, "es.stan"), "utf8");
    let compiled;
    if (typeof portable === "function") {
      portableCompile = portable;
      compiled = portable("embedded_model", code);
      if (!compiled.errors &&
          !String(compiled.result).startsWith("STANLI6:"))
        fail("portable stancjs returned legacy or malformed MIR");
    } else {
      fail("browser compiler did not export stanli_compile()");
    }
    if (compiled.errors)
      fail("browser compiler: " + Array.from(compiled.errors).join("\n"));
    mir = String(compiled.result);
  } else {
    try {
      mir = fixtureMir(fixtures);
    } catch (error) {
      fail(String(error));
    }
  }
  const data = fs.readFileSync(
      path.join(fixtures, "eight_schools.json"), "utf8");

  const mirPtr = M.stringToNewUTF8(mir);
  const dataPtr = M.stringToNewUTF8(data);
  const errLen = 8192;
  const errPtr = M._malloc(errLen);
  const model = M._stanli_model_new_with_opts(mirPtr, dataPtr, 0, errPtr, errLen);
  if (!model) fail("model_new: " + M.UTF8ToString(errPtr));
  M._free(mirPtr);
  M._free(dataPtr);

  // int64 returns arrive as BigInt (WASM_BIGINT).
  const n = Number(M._stanli_n_unconstrained(model));
  if (n !== 10) fail("n_unconstrained " + n + ", want 10");

  // One gradient at zeros: finite lp, finite gradient.
  const qPtr = M._malloc(8 * n);
  const lpPtr = M._malloc(8);
  const gradPtr = M._malloc(8 * n);
  M.HEAPF64.fill(0, qPtr / 8, qPtr / 8 + n);
  if (M._stanli_grad(model, qPtr, 1, lpPtr, gradPtr, errPtr, errLen) !== 0)
    fail("grad rc: " + M.UTF8ToString(errPtr));
  const lp = M.HEAPF64[lpPtr / 8];
  if (!Number.isFinite(lp)) fail("nonfinite lp " + lp);
  for (let i = 0; i < n; ++i) {
    const g = M.HEAPF64[gradPtr / 8 + i];
    if (!Number.isFinite(g)) fail("nonfinite grad[" + i + "] " + g);
  }

  const initSampleOpts = (seed, chainId, wu, nSamp, delta, initsPtr) => {
    const p = M._malloc(256);
    M._stanli_sample_opts_init(p);
    // Use field layouts so test stays portable across wasm32/wasm64.
    const layout = (type) => {
      const entries = M._stanli_field_layouts();
      const count = Number(M._stanli_n_field_layouts());
      const fields = {};
      for (let i = 0; i < count; ++i) {
        const e = new Uint32Array(M.HEAPF64.buffer, entries + 20 * i, 5);
        if (M.UTF8ToString(e[0]) === type) fields[M.UTF8ToString(e[1])] = e[2];
      }
      return fields;
    };
    const so = layout("stanli_sample_opts");
    new Uint32Array(M.HEAPF64.buffer, p + so.seed, 1)[0] = seed;
    new Int32Array(M.HEAPF64.buffer, p + so.chains, 1)[0] = 1;
    new Int32Array(M.HEAPF64.buffer, p + so.chain_id, 1)[0] = chainId;
    new Int32Array(M.HEAPF64.buffer, p + so.warmup, 1)[0] = wu;
    new Int32Array(M.HEAPF64.buffer, p + so.samples, 1)[0] = nSamp;
    new Float64Array(M.HEAPF64.buffer, p + so.delta, 1)[0] = delta;
    new Uint32Array(M.HEAPF64.buffer, p + so.inits, 1)[0] = initsPtr;
    return p;
  };
  const layoutOf = (type) => {
    const entries = M._stanli_field_layouts();
    const count = Number(M._stanli_n_field_layouts());
    const fields = {};
    let size = 0;
    for (let i = 0; i < count; ++i) {
      const e = new Uint32Array(M.HEAPF64.buffer, entries + 20 * i, 5);
      if (M.UTF8ToString(e[0]) === type) {
        fields[M.UTF8ToString(e[1])] = e[2];
        size = e[4];
      }
    }
    return { fields, size };
  };

  // Sample and check the posterior mean of mu, like the wheel smoke test.
  const warmup = 1000, samples = 1000;
  const drawsPtr = M._malloc(8 * samples * n);
  const sOptsPtr = initSampleOpts(1, 1, warmup, samples, 0.8, 0);
  const rc = M._stanli_sample(
      model, sOptsPtr, 0, 0, drawsPtr, 0, 0, 0, 0, errPtr, errLen);
  M._free(sOptsPtr);
  if (rc !== 0) fail("sample: " + M.UTF8ToString(errPtr));

  const nCon = Number(M._stanli_n_constrained(model));
  let muIdx = -1;
  for (let i = 0; i < nCon; ++i) {
    const name = M.UTF8ToString(M._stanli_constrained_name(model, BigInt(i)));
    if (name === "mu") muIdx = i;
  }
  if (muIdx < 0) fail("no mu column");

  const rowPtr = M._malloc(8 * nCon);
  let muSum = 0;
  for (let s = 0; s < samples; ++s) {
    M._stanli_constrain(model, drawsPtr + 8 * s * n, rowPtr);
    muSum += M.HEAPF64[rowPtr / 8 + muIdx];
  }
  const mu = muSum / samples;
  if (!(mu > 3.0 && mu < 6.0)) fail("mu " + mu + " outside (3, 6)");

  // WALNUTS through the unified C entry the worker uses: same
  // posterior, so the same window on mean(mu).
  const woLayout = layoutOf("stanli_walnuts_opts");
  const coLayout = layoutOf("stanli_run_callbacks");
  const wOptsPtr = M._malloc(woLayout.size);
  M._stanli_walnuts_opts_init(wOptsPtr);
  new Uint32Array(M.HEAPF64.buffer, wOptsPtr + woLayout.fields.seed, 1)[0] = 1;
  new Int32Array(M.HEAPF64.buffer, wOptsPtr + woLayout.fields.chain_id, 1)[0] = 1;
  new Int32Array(M.HEAPF64.buffer, wOptsPtr + woLayout.fields.warmup, 1)[0] = warmup;
  new Int32Array(M.HEAPF64.buffer, wOptsPtr + woLayout.fields.samples, 1)[0] = samples;
  new Float64Array(M.HEAPF64.buffer, wOptsPtr + woLayout.fields.max_error, 1)[0] = 0;
  new Float64Array(M.HEAPF64.buffer, wOptsPtr + woLayout.fields.init_radius, 1)[0] = 2;
  const rcW = M._stanli_sample_walnuts(model, wOptsPtr, drawsPtr, 0, 0, 0, 0,
                                       errPtr, errLen);
  if (rcW !== 0) fail("walnuts: " + M.UTF8ToString(errPtr));
  let muSumW = 0;
  for (let s = 0; s < samples; ++s) {
    M._stanli_constrain(model, drawsPtr + 8 * s * n, rowPtr);
    muSumW += M.HEAPF64[rowPtr / 8 + muIdx];
  }
  const muW = muSumW / samples;
  if (!(muW > 3.0 && muW < 6.0)) fail("walnuts mu " + muW + " outside (3, 6)");

  // WALNUTS writes output rows before the step callback fires (no re-entrant
  // stanli_constrain) and supports cooperative poll.
  const nOut = Number(M._stanli_n_output_columns(model));
  const valuesPtr = M._malloc(8 * samples * nOut);
  const runCbPtr = M._malloc(coLayout.size);
  M._stanli_run_callbacks_init(runCbPtr);
  let seenCb = 0;
  let allWritten = true;
  const wCb = M.addFunction((i, wu) => {
    if (wu) return;
    ++seenCb;
    for (let j = 0; j < nOut; ++j)
      if (!Number.isFinite(M.HEAPF64[valuesPtr / 8 + i * nOut + j]))
        allWritten = false;
  }, "viii");
  const intrPtr = M._malloc(4);
  new Int32Array(M.HEAPF64.buffer, intrPtr, 1)[0] = -1;
  new Uint32Array(M.HEAPF64.buffer, runCbPtr + coLayout.fields.step, 1)[0] = wCb;
  new Uint32Array(M.HEAPF64.buffer, runCbPtr + coLayout.fields.interrupted, 1)[0] = intrPtr;
  const rcWV = M._stanli_sample_walnuts(
      model, wOptsPtr, 0, 0, valuesPtr, 0, runCbPtr, errPtr, errLen);
  M.removeFunction(wCb);
  if (rcWV !== 0) fail("sample_walnuts values: " + M.UTF8ToString(errPtr));
  if (new Int32Array(M.HEAPF64.buffer, intrPtr, 1)[0] !== 0)
    fail("sample_walnuts unexpectedly interrupted");
  if (seenCb !== samples || !allWritten)
    fail("sample_walnuts did not write rows before callback");
  let pollCalls = 0;
  const stopPoll = M.addFunction(() => { ++pollCalls; return 1; }, "ii");
  new Int32Array(M.HEAPF64.buffer, intrPtr, 1)[0] = 0;
  M._stanli_run_callbacks_init(runCbPtr);
  new Uint32Array(M.HEAPF64.buffer, runCbPtr + coLayout.fields.poll, 1)[0] = stopPoll;
  new Uint32Array(M.HEAPF64.buffer, runCbPtr + coLayout.fields.interrupted, 1)[0] = intrPtr;
  const rcWP = M._stanli_sample_walnuts(
      model, wOptsPtr, 0, 0, valuesPtr, 0, runCbPtr, errPtr, errLen);
  M.removeFunction(stopPoll);
  if (rcWP !== 0 || new Int32Array(M.HEAPF64.buffer, intrPtr, 1)[0] !== 1 ||
      pollCalls < 1)
    fail("sample_walnuts cooperative poll failed");
  M._free(runCbPtr);
  M._free(wOptsPtr);
  M._free(intrPtr);
  M._free(valuesPtr);

  // Pathfinder through the canonical entry the worker calls, including the
  // per-iterate callback, summary metadata, and cooperative poll interruption.
  const pfOptsLayout = layoutOf("stanli_pathfinder_opts");
  const pfOptsPtr = M._malloc(pfOptsLayout.size);
  M._stanli_pathfinder_opts_init(pfOptsPtr);
  new Uint32Array(M.HEAPF64.buffer, pfOptsPtr + pfOptsLayout.fields.seed, 1)[0] = 1;
  new Int32Array(M.HEAPF64.buffer, pfOptsPtr + pfOptsLayout.fields.chain_id, 1)[0] = 1;
  new Int32Array(M.HEAPF64.buffer, pfOptsPtr + pfOptsLayout.fields.num_draws, 1)[0] = samples;
  const sumPtr = M._malloc(8 * 4);
  const pfValsPtr = M._malloc(8 * samples * nOut);
  const pfNDrawsPtr = M._malloc(8);
  const pfIntrPtr = M._malloc(4);
  const pfRunCbPtr = M._malloc(coLayout.size);
  M._stanli_run_callbacks_init(pfRunCbPtr);
  const climb = [];
  const cbPtr = M.addFunction((iter, plp) => climb.push([iter, plp]), "vidi");
  new Uint32Array(M.HEAPF64.buffer, pfRunCbPtr + coLayout.fields.path, 1)[0] = cbPtr;
  const rcP = M._stanli_pathfinder(model, pfOptsPtr, pfValsPtr, 0, 0, 0,
                                   pfNDrawsPtr, sumPtr, pfRunCbPtr, errPtr,
                                   errLen);
  M.removeFunction(cbPtr);
  if (rcP !== 0) fail("pathfinder: " + M.UTF8ToString(errPtr));
  if (climb.length < 2) fail("pathfinder path has " + climb.length + " iterates");
  if (climb[0][0] !== 0) fail("pathfinder path starts at " + climb[0][0]);
  const khat = M.HEAPF64[sumPtr / 8];
  const selected = M.HEAPF64[sumPtr / 8 + 1];
  if (!Number.isFinite(khat)) fail("pathfinder khat " + khat);
  if (!(selected >= 0 && selected < climb.length))
    fail("pathfinder selected iterate " + selected);
  let muSumP = 0;
  for (let s = 0; s < samples; ++s) {
    const v = M.HEAPF64[pfValsPtr / 8 + s * nOut + muIdx];
    if (!Number.isFinite(v)) fail("pathfinder nonfinite draw " + s);
    muSumP += v;
  }
  const muP = muSumP / samples;
  const pfMs = M.HEAPF64[sumPtr / 8 + 3];

  // Repeat with cooperative poll interruption check.
  new Int32Array(M.HEAPF64.buffer, pfIntrPtr, 1)[0] = -1;
  const pfSum2Ptr = M._malloc(8 * 4);
  const climb2 = [];
  const cbPtr2 = M.addFunction((iter, plp) => climb2.push([iter, plp]), "vidi");
  M._stanli_run_callbacks_init(pfRunCbPtr);
  new Uint32Array(M.HEAPF64.buffer, pfRunCbPtr + coLayout.fields.path, 1)[0] = cbPtr2;
  new Uint32Array(M.HEAPF64.buffer, pfRunCbPtr + coLayout.fields.interrupted, 1)[0] = pfIntrPtr;
  const rcPV = M._stanli_pathfinder(
      model, pfOptsPtr, pfValsPtr, 0, 0, 0, pfNDrawsPtr, pfSum2Ptr, pfRunCbPtr,
      errPtr, errLen);
  M.removeFunction(cbPtr2);
  if (rcPV !== 0) fail("pathfinder repeat: " + M.UTF8ToString(errPtr));
  if (new Int32Array(M.HEAPF64.buffer, pfIntrPtr, 1)[0] !== 0)
    fail("pathfinder unexpectedly interrupted");
  if (climb2.length !== climb.length ||
      M.HEAPF64[pfSum2Ptr / 8] !== khat ||
      M.HEAPF64[pfSum2Ptr / 8 + 1] !== selected)
    fail("pathfinder summary/path mismatch");
  let pfPollCalls = 0;
  const pfStopPoll = M.addFunction(() => { ++pfPollCalls; return 1; }, "ii");
  new Int32Array(M.HEAPF64.buffer, pfIntrPtr, 1)[0] = 0;
  M._stanli_run_callbacks_init(pfRunCbPtr);
  new Uint32Array(M.HEAPF64.buffer, pfRunCbPtr + coLayout.fields.poll, 1)[0] = pfStopPoll;
  new Uint32Array(M.HEAPF64.buffer, pfRunCbPtr + coLayout.fields.interrupted, 1)[0] = pfIntrPtr;
  const rcPP = M._stanli_pathfinder(
      model, pfOptsPtr, pfValsPtr, 0, 0, 0, pfNDrawsPtr, pfSum2Ptr, pfRunCbPtr,
      errPtr, errLen);
  M.removeFunction(pfStopPoll);
  if (rcPP !== 0 || new Int32Array(M.HEAPF64.buffer, pfIntrPtr, 1)[0] !== 1 ||
      pfPollCalls < 1)
    fail("pathfinder cooperative poll failed");
  M._free(pfRunCbPtr);
  M._free(pfSum2Ptr);
  M._free(pfIntrPtr);
  M._free(pfNDrawsPtr);
  M._free(pfValsPtr);
  M._free(sumPtr);
  M._free(pfOptsPtr);

  // The web initialization handoff: Pathfinder writes one unconstrained
  // point, then stanli_sample starts NUTS from that buffer.
  const pfInitPtr = M._malloc(8 * n);
  const pfInitOptsLayout = layoutOf("stanli_pathfinder_init_opts");
  const pfInitOptsPtr = M._malloc(pfInitOptsLayout.size);
  M._stanli_pathfinder_init_opts_init(pfInitOptsPtr);
  new Int32Array(M.HEAPF64.buffer, pfInitOptsPtr + pfInitOptsLayout.fields.num_iterations, 1)[0] = 100;
  new Int32Array(M.HEAPF64.buffer, pfInitOptsPtr + pfInitOptsLayout.fields.num_elbo_draws, 1)[0] = 10;
  new Int32Array(M.HEAPF64.buffer, pfInitOptsPtr + pfInitOptsLayout.fields.history_size, 1)[0] = 5;
  new Float64Array(M.HEAPF64.buffer, pfInitOptsPtr + pfInitOptsLayout.fields.init_radius, 1)[0] = 2;
  const pfInitCbPtr = M._malloc(coLayout.size);
  M._stanli_run_callbacks_init(pfInitCbPtr);
  const pfInitPath = [];
  const pfInitCb = M.addFunction(
      (iter, plp) => pfInitPath.push([iter, plp]), "vidi");
  new Uint32Array(M.HEAPF64.buffer, pfInitCbPtr + coLayout.fields.path, 1)[0] = pfInitCb;
  const rcPI = M._stanli_pathfinder_inits(
      model, 303, 1, 1, pfInitOptsPtr, pfInitPtr, pfInitCbPtr, errPtr, errLen);
  M.removeFunction(pfInitCb);
  M._free(pfInitCbPtr);
  M._free(pfInitOptsPtr);
  if (rcPI !== 0)
    fail("pathfinder initialization: " + M.UTF8ToString(errPtr));
  if (!pfInitPath.length ||
      !M.HEAPF64.subarray(pfInitPtr / 8, pfInitPtr / 8 + n)
          .every(Number.isFinite))
    fail("pathfinder initialization produced no finite start");
  const initSamples = 20;
  const initStatsPtr = M._malloc(8 * initSamples * 7);
  const piSampleOptsPtr = initSampleOpts(303, 1, 30, initSamples, 0.8, pfInitPtr);
  const rcPISample = M._stanli_sample(
      model, piSampleOptsPtr, 0, 0, drawsPtr, initStatsPtr, 0, 0, 0, errPtr,
      errLen);
  M._free(piSampleOptsPtr);
  if (rcPISample !== 0)
    fail("sampling from Pathfinder initialization: " +
         M.UTF8ToString(errPtr));
  if (!M.HEAPF64.subarray(drawsPtr / 8, drawsPtr / 8 + initSamples * n)
          .every(Number.isFinite) ||
      !M.HEAPF64.subarray(initStatsPtr / 8, initStatsPtr / 8 + initSamples * 7)
          .every(Number.isFinite))
    fail("sampling from Pathfinder initialization produced nonfinite output");
  M._free(initStatsPtr);
  M._free(pfInitPtr);

  M._stanli_model_free(model);

  // A source-to-WASM generated-quantities smoke for the portable producer.
  // Eight schools exercises gradients and samplers but has no GQ block, so
  // compile the existing RNG fixture and run the write_array entry as well.
  if (portableCompile) {
    const gqCode = fs.readFileSync(path.join(fixtures, "gqrng.stan"), "utf8");
    const gqCompiled = portableCompile("gqrng", gqCode);
    if (gqCompiled.errors)
      fail("gqrng compiler: " + Array.from(gqCompiled.errors).join("\n"));
    const gqMirPtr = M.stringToNewUTF8(String(gqCompiled.result));
    const gqDataPtr = M.stringToNewUTF8(
        fs.readFileSync(path.join(fixtures, "gqrng.json"), "utf8"));
    const gqModel = M._stanli_model_new_with_opts(
        gqMirPtr, gqDataPtr, 0, errPtr, errLen);
    M._free(gqMirPtr);
    M._free(gqDataPtr);
    if (!gqModel) fail("gqrng model_new: " + M.UTF8ToString(errPtr));

    const gqN = Number(M._stanli_n_unconstrained(gqModel));
    const gqColumns = Number(M._stanli_wa_n_columns(gqModel));
    if (gqN !== 1 || gqColumns !== 5)
      fail("gqrng shape " + gqN + " parameters, " + gqColumns + " columns");
    const gqNames = [];
    for (let i = 0; i < gqColumns; ++i)
      gqNames.push(M.UTF8ToString(
          M._stanli_wa_column_name(gqModel, BigInt(i))));
    if (gqNames.join(",") !== "sigma,yrep,crep,branchy,p")
      fail("gqrng columns " + gqNames.join(","));

    const gqQPtr = M._malloc(8 * gqN);
    const gqRowPtr = M._malloc(8 * gqColumns);
    M.HEAPF64[gqQPtr / 8] = 0.53;
    M._stanli_wa_seed(gqModel, 11, 1);
    if (M._stanli_wa_row(gqModel, gqQPtr, gqRowPtr) !== 0)
      fail("gqrng write_array failed");
    const gqRow = Array.from(
        M.HEAPF64.subarray(gqRowPtr / 8, gqRowPtr / 8 + gqColumns));
    if (!gqRow.every(Number.isFinite) ||
        !Number.isInteger(gqRow[2]) || gqRow[2] < 0 || gqRow[2] > 3 ||
        gqRow[3] !== 1 || gqRow[4] !== 6)
      fail("gqrng invalid row " + JSON.stringify(gqRow));
    M._free(gqQPtr);
    M._free(gqRowPtr);
    M._stanli_model_free(gqModel);
  }

  if (portableCompile) {
    for (const name of ["_stanli_model_opts_init", "_stanli_model_new_with_opts"])
      if (typeof M[name] !== "function") fail("wasm does not export " + name);

    const code = [
      "data { int<lower=0> N; vector[N] x; vector[N] y; }",
      "parameters { real a; real b; real<lower=0> sigma; }",
      "model { y ~ normal(a + b * x, sigma); }"].join("\n");
    const regData = '{"N": 4, "x": [1, 2, 3, 4], "y": [1.1, 1.9, 3.2, 3.9]}';
    const plainMir = String(portableCompile("reg", code).result);

    const buildWithOpts = (mirText) => {
      const mirP = M.stringToNewUTF8(mirText);
      const dataP = M.stringToNewUTF8(regData);
      const mo = layoutOf("stanli_model_opts");
      const optsP = M._malloc(mo.size);
      M._stanli_model_opts_init(optsP);
      const fields = new Int32Array(M.HEAPF64.buffer, optsP, mo.size / 4);
      if (fields[0] !== mo.size || fields[1] !== 1 || fields[2] !== 0 ||
          fields[3] !== 0 || fields[4] !== 0 || fields[5] !== 0)
        fail("model_opts_init wrote " + Array.from(fields));
      const m = M._stanli_model_new_with_opts(mirP, dataP, optsP, errPtr,
                                              errLen);
      M._free(mirP);
      M._free(dataP);
      M._free(optsP);
      if (!m) fail("model_new_with_opts: " + M.UTF8ToString(errPtr));
      return m;
    };
    const evaluate = (m) => {
      const q = M._malloc(8 * 3);
      const l = M._malloc(8);
      const g = M._malloc(8 * 3);
      M.HEAPF64.set([0.3, 0.7, -0.2], q / 8);
      if (M._stanli_grad(m, q, 1, l, g, errPtr, errLen) !== 0)
        fail("regression grad rc: " + M.UTF8ToString(errPtr));
      const out = {lp: M.HEAPF64[l / 8],
                   grad: Array.from(M.HEAPF64.subarray(g / 8, g / 8 + 3))};
      M._free(q);
      M._free(l);
      M._free(g);
      return out;
    };
    const defaultModel = buildWithOpts(plainMir);
    const reference = evaluate(defaultModel);
    if (!Number.isFinite(reference.lp))
      fail("default lp " + reference.lp);
    M._stanli_model_free(defaultModel);
  }

  if (portableCompile) {
    const dynDir = path.join(fixtures, "dyn_e2e");
    for (const name of ["issue1010_nk3", "all_four_blocks_wa_rng"]) {
      const dCode = fs.readFileSync(path.join(dynDir, name + ".stan"), "utf8");
      const dData = fs.readFileSync(path.join(dynDir, name + ".json"), "utf8");
      const dComp = portableCompile(name, dCode);
      if (dComp.errors)
        fail("dyn wasm compile " + name + ": " + Array.from(dComp.errors).join("\n"));
      const dMir = String(dComp.result);
      const mp = M.stringToNewUTF8(dMir);
      const dp = M.stringToNewUTF8(dData);
      const dm = M._stanli_model_new_with_opts(mp, dp, 0, errPtr, errLen);
      M._free(mp);
      M._free(dp);
      if (!dm) fail("dyn wasm model_new " + name + ": " + M.UTF8ToString(errPtr));
      const dn = Number(M._stanli_n_unconstrained(dm));
      if (!(dn > 0)) fail("dyn wasm n_unconstrained " + name + ": " + dn);
      const dq = M._malloc(8 * dn);
      const dl = M._malloc(8);
      const dg = M._malloc(8 * dn);
      for (let k = 0; k < dn; k++) M.HEAPF64[dq / 8 + k] = 0.1;
      if (M._stanli_grad(dm, dq, 1, dl, dg, errPtr, errLen) !== 0)
        fail("dyn wasm grad " + name + ": " + M.UTF8ToString(errPtr));
      const dlp = M.HEAPF64[dl / 8];
      if (!Number.isFinite(dlp)) fail("dyn wasm non-finite lp " + name + ": " + dlp);
      for (let k = 0; k < dn; k++) {
        if (!Number.isFinite(M.HEAPF64[dg / 8 + k]))
          fail("dyn wasm non-finite grad[" + k + "] " + name);
      }
      M._free(dq);
      M._free(dl);
      M._free(dg);
      M._stanli_model_free(dm);
    }
  }

  console.log("test_wasm OK  lp(0) = " + lp.toFixed(6) + "  mean(mu) = " +
              mu.toFixed(3) + "  walnuts mean(mu) = " + muW.toFixed(3) +
              "  pathfinder mean(mu) = " + muP.toFixed(3) +
              " in " + pfMs.toFixed(0) + " ms" +
              " (khat " + khat.toFixed(2) + ", " + climb.length + " iterates)");
}).catch((e) => fail(String(e && e.stack || e)));
