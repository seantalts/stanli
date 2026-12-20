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
  if (M._stanli_grad(model, qPtr, lpPtr, gradPtr) !== 0) fail("grad rc");
  const lp = M.HEAPF64[lpPtr / 8];
  if (!Number.isFinite(lp)) fail("nonfinite lp " + lp);
  for (let i = 0; i < n; ++i) {
    const g = M.HEAPF64[gradPtr / 8 + i];
    if (!Number.isFinite(g)) fail("nonfinite grad[" + i + "] " + g);
  }

  // Sample and check the posterior mean of mu, like the wheel smoke test.
  const warmup = 1000, samples = 1000;
  const drawsPtr = M._malloc(8 * samples * n);
  const rc = M._stanli_sample_stream_stats_init(
      model, 1, warmup, samples, 0.8, 0, drawsPtr, 0, 0, 0, errPtr, errLen);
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

  // WALNUTS through the same streaming C entry the worker uses: same
  // posterior, so the same window on mean(mu).
  const rcW = M._stanli_sample_walnuts_stream(model, 1, warmup, samples, 0,
                                              drawsPtr, 0, 0, errPtr, errLen);
  if (rcW !== 0) fail("walnuts: " + M.UTF8ToString(errPtr));
  let muSumW = 0;
  for (let s = 0; s < samples; ++s) {
    M._stanli_constrain(model, drawsPtr + 8 * s * n, rowPtr);
    muSumW += M.HEAPF64[rowPtr / 8 + muIdx];
  }
  const muW = muSumW / samples;
  if (!(muW > 3.0 && muW < 6.0)) fail("walnuts mu " + muW + " outside (3, 6)");

  // WALNUTS values_with_poll: writes output rows before the draw callback
  // fires (no re-entrant stanli_constrain) and supports cooperative poll.
  const nOut = Number(M._stanli_n_output_columns(model));
  const valuesPtr = M._malloc(8 * samples * nOut);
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
  const rcWV = M._stanli_sample_walnuts_values_with_poll(
      model, 1, 1, warmup, samples, 0, 2, 0, 0, 0, valuesPtr, wCb, 0, 0, 0,
      intrPtr, errPtr, errLen);
  M.removeFunction(wCb);
  if (rcWV !== 0) fail("walnuts_values_with_poll: " + M.UTF8ToString(errPtr));
  if (new Int32Array(M.HEAPF64.buffer, intrPtr, 1)[0] !== 0)
    fail("walnuts_values_with_poll unexpectedly interrupted");
  if (seenCb !== samples || !allWritten)
    fail("walnuts_values_with_poll did not write rows before callback");
  let pollCalls = 0;
  const stopPoll = M.addFunction(() => { ++pollCalls; return 1; }, "ii");
  new Int32Array(M.HEAPF64.buffer, intrPtr, 1)[0] = 0;
  const rcWP = M._stanli_sample_walnuts_values_with_poll(
      model, 1, 1, warmup, samples, 0, 2, 0, 0, 0, valuesPtr, 0, 0, stopPoll,
      0, intrPtr, errPtr, errLen);
  M.removeFunction(stopPoll);
  if (rcWP !== 0 || new Int32Array(M.HEAPF64.buffer, intrPtr, 1)[0] !== 1 ||
      pollCalls < 1)
    fail("walnuts_values_with_poll cooperative poll failed");
  M._free(intrPtr);
  M._free(valuesPtr);

  // Pathfinder through the entry the worker calls, including the
  // per-iterate callback: the path is the only way that data leaves the
  // service, so a silent no-op callback would be an empty plot with no
  // other symptom.
  const sumPtr = M._malloc(8 * 4);
  const climb = [];
  const cbPtr = M.addFunction((iter, plp) => climb.push([iter, plp]), "vidi");
  const rcP = M._stanli_run_pathfinder(model, 1, 1, samples, drawsPtr, 0, 0,
                                       sumPtr, cbPtr, 0, errPtr, errLen);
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
    M._stanli_constrain(model, drawsPtr + 8 * s * n, rowPtr);
    const v = M.HEAPF64[rowPtr / 8 + muIdx];
    if (!Number.isFinite(v)) fail("pathfinder nonfinite draw " + s);
    muSumP += v;
  }
  const muP = muSumP / samples;
  const pfMs = M.HEAPF64[sumPtr / 8 + 3];

  // Pathfinder values_with_poll: writes output rows in C++ and supports
  // cooperative poll interruption.
  const pfValsPtr = M._malloc(8 * samples * nOut);
  const pfIntrPtr = M._malloc(4);
  new Int32Array(M.HEAPF64.buffer, pfIntrPtr, 1)[0] = -1;
  const pfSum2Ptr = M._malloc(8 * 4);
  const climb2 = [];
  const cbPtr2 = M.addFunction((iter, plp) => climb2.push([iter, plp]), "vidi");
  const rcPV = M._stanli_run_pathfinder_values_with_poll(
      model, 1, 1, samples, 0, 0, 0, pfValsPtr, pfSum2Ptr, cbPtr2, 0, 0, 0,
      pfIntrPtr, errPtr, errLen);
  M.removeFunction(cbPtr2);
  if (rcPV !== 0) fail("pathfinder_values_with_poll: " + M.UTF8ToString(errPtr));
  if (new Int32Array(M.HEAPF64.buffer, pfIntrPtr, 1)[0] !== 0)
    fail("pathfinder_values_with_poll unexpectedly interrupted");
  if (climb2.length !== climb.length ||
      M.HEAPF64[pfSum2Ptr / 8] !== khat ||
      M.HEAPF64[pfSum2Ptr / 8 + 1] !== selected)
    fail("pathfinder_values_with_poll summary/path mismatch");
  const useWaP = Number(M._stanli_wa_n_columns(model)) > 0;
  const waRowPtr = M._malloc(8 * nOut);
  if (useWaP) M._stanli_wa_seed_chain(model, 1, 1);
  for (let s = 0; s < samples; ++s) {
    const rcRow = useWaP
        ? M._stanli_wa_row(model, drawsPtr + 8 * s * n, waRowPtr)
        : M._stanli_constrain(model, drawsPtr + 8 * s * n, waRowPtr);
    if (rcRow !== 0) fail("pathfinder expected row " + s + " rc " + rcRow);
    for (let j = 0; j < nOut; ++j) {
      if (M.HEAPF64[pfValsPtr / 8 + s * nOut + j] !== M.HEAPF64[waRowPtr / 8 + j])
        fail("pathfinder_values_with_poll row " + s + " col " + j + " mismatch");
    }
  }
  M._free(waRowPtr);
  let pfPollCalls = 0;
  const pfStopPoll = M.addFunction(() => { ++pfPollCalls; return 1; }, "ii");
  new Int32Array(M.HEAPF64.buffer, pfIntrPtr, 1)[0] = 0;
  const rcPP = M._stanli_run_pathfinder_values_with_poll(
      model, 1, 1, samples, 0, 0, 0, pfValsPtr, pfSum2Ptr, 0, 0, pfStopPoll, 0,
      pfIntrPtr, errPtr, errLen);
  M.removeFunction(pfStopPoll);
  if (rcPP !== 0 || new Int32Array(M.HEAPF64.buffer, pfIntrPtr, 1)[0] !== 1 ||
      pfPollCalls < 1)
    fail("pathfinder_values_with_poll cooperative poll failed");
  M._free(pfSum2Ptr);
  M._free(pfIntrPtr);
  M._free(pfValsPtr);
  M._free(sumPtr);

  // The web initialization handoff: Pathfinder writes one unconstrained
  // point, then the additive stream entry starts NUTS from exactly that
  // buffer while retaining sampler statistics and live-draw compatibility.
  const pfInitPtr = M._malloc(8 * n);
  const pfInitPath = [];
  const pfInitCb = M.addFunction(
      (iter, plp) => pfInitPath.push([iter, plp]), "vidi");
  const rcPI = M._stanli_pathfinder_inits(
      model, 303, 1, 1, 100, 10, 5, 2, pfInitPtr, pfInitCb, 0, errPtr,
      errLen);
  M.removeFunction(pfInitCb);
  if (rcPI !== 0)
    fail("pathfinder initialization: " + M.UTF8ToString(errPtr));
  if (!pfInitPath.length ||
      !M.HEAPF64.subarray(pfInitPtr / 8, pfInitPtr / 8 + n)
          .every(Number.isFinite))
    fail("pathfinder initialization produced no finite start");
  const initSamples = 20;
  const initStatsPtr = M._malloc(8 * initSamples * 7);
  const rcPISample = M._stanli_sample_stream_stats_init(
      model, 303, 30, initSamples, 0.8, pfInitPtr, drawsPtr, initStatsPtr, 0,
      0, errPtr, errLen);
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
    M._stanli_wa_seed_chain(gqModel, 11, 1);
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
    for (const name of ["_stanli_model_opts_init", "_stanli_model_new_with_opts",
                        "_stanli_model_new_from_stan_with_opts",
                        "_stanli_stan_to_mir_with_opts"])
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
      const optsP = M._malloc(24);
      M._stanli_model_opts_init(optsP);
      const fields = new Int32Array(M.HEAPF64.buffer, optsP, 6);
      if (fields[0] !== 1 || fields[1] !== 0 || fields[2] !== 1 ||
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
      if (M._stanli_grad(m, q, l, g) !== 0) fail("regression grad rc");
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

  console.log("test_wasm OK  lp(0) = " + lp.toFixed(6) + "  mean(mu) = " +
              mu.toFixed(3) + "  walnuts mean(mu) = " + muW.toFixed(3) +
              "  pathfinder mean(mu) = " + muP.toFixed(3) +
              " in " + pfMs.toFixed(0) + " ms" +
              " (khat " + khat.toFixed(2) + ", " + climb.length + " iterates)");
}).catch((e) => fail(String(e && e.stack || e)));
