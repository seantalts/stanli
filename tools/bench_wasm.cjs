// Gradient throughput for the WASM build, under Node.
//
//   node tools/bench_wasm.cjs [--module build-wasm/stanli.js]
//                             [--iters N] [--target-ms N] [--filter SUBSTR]
//                             [--mir PATH --data PATH] [--json]
//
// The native benchmarks (tools/bench_grad.cpp, docs/benchmarks.md) say
// nothing about the browser build: it is a different compiler, a different
// libm, and no SIMD unless someone turned it on. Any claim about making
// the browser faster has to be measured here, on the models people
// actually run, or it is a guess about a machine we are not testing.
//
// Reports nanoseconds per gradient per model, and a geometric mean, so two
// builds can be diffed. The MIR is the fixtures that the native build
// generates; compilation is not timed.
"use strict";
const fs = require("fs");
const path = require("path");

const repo = path.resolve(__dirname, "..");
const args = process.argv.slice(2);
let modPath = path.join(repo, "build-wasm", "stanli.js");
let iters = 0;  // 0 = auto-calibrate (~1s legacy, or --target-ms when passed)
let targetMs = null;
let filter = "";
let jsonOut = false;
// --mir/--data time a model that is not a fixture, which is how a big
// vectorized shape (radon_pooled and friends) gets measured without
// making this tool depend on a posteriordb checkout.
let adhocMir = null, adhocData = null;
for (let i = 0; i < args.length; ++i) {
  if (args[i] === "--module") modPath = path.resolve(args[++i]);
  else if (args[i] === "--iters") iters = parseInt(args[++i], 10);
  else if (args[i] === "--target-ms") targetMs = parseFloat(args[++i]);
  else if (args[i] === "--filter") filter = args[++i];
  else if (args[i] === "--mir") adhocMir = path.resolve(args[++i]);
  else if (args[i] === "--data") adhocData = path.resolve(args[++i]);
  else if (args[i] === "--json") jsonOut = true;
}

// (fixture stem, data file or null). Chosen to span the shapes the
// browser sees: a vectorized density, a matrix product, a scalar
// recurrence, and a hierarchical model with transformed parameters.
const MODELS = [
  ["es", "eight_schools.json"],
  ["ar1", "ar1.json"],
  ["conj", "conj.json"],
];

const createStanli = require(modPath);

function loadAdhoc(M) {
  const mir = fs.readFileSync(adhocMir, "utf8");
  const data = adhocData ? fs.readFileSync(adhocData, "utf8") : "{}";
  const mirPtr = M.stringToNewUTF8(mir);
  const dataPtr = M.stringToNewUTF8(data);
  const errPtr = M._malloc(8192);
  const model = M._stanli_model_new_with_opts(mirPtr, dataPtr, 0, errPtr, 8192);
  M._free(mirPtr);
  M._free(dataPtr);
  if (!model) {
    const msg = M.UTF8ToString(errPtr);
    M._free(errPtr);
    throw new Error("adhoc: " + msg);
  }
  M._free(errPtr);
  return model;
}

function loadModel(M, stem, dataFile) {
  const fixtures = path.join(repo, "tests", "fixtures");
  const mirPath = path.join(fixtures, stem + ".mir");
  if (!fs.existsSync(mirPath))
    throw new Error("missing generated MIR " + mirPath +
                    "; build the native tree");
  const mir = fs.readFileSync(mirPath, "utf8");
  const data = dataFile
      ? fs.readFileSync(path.join(fixtures, dataFile), "utf8")
      : "{}";
  const mirPtr = M.stringToNewUTF8(mir);
  const dataPtr = M.stringToNewUTF8(data);
  const errPtr = M._malloc(8192);
  const model = M._stanli_model_new_with_opts(mirPtr, dataPtr, 0, errPtr, 8192);
  M._free(mirPtr);
  M._free(dataPtr);
  if (!model) {
    const msg = M.UTF8ToString(errPtr);
    M._free(errPtr);
    throw new Error(stem + ": " + msg);
  }
  M._free(errPtr);
  return model;
}

function checkFiniteGrad(M, n, lpPtr, gradPtr, stem) {
  const lp = M.HEAPF64[lpPtr / 8];
  if (!Number.isFinite(lp))
    throw new Error(stem + ": non-finite log density (" + lp + ")");
  const base = gradPtr / 8;
  for (let i = 0; i < n; ++i) {
    const g = M.HEAPF64[base + i];
    if (!Number.isFinite(g))
      throw new Error(stem + ": non-finite gradient at index " + i + " (" + g + ")");
  }
}

// The module reads its own environment, not Node's: pass the STANLI_*
// variables through (STANLI_JIT_FORCE=1 times the JIT from the first
// gradient on; STANLI_JIT_STATS=1 says which programs ran compiled).
const passEnv = (M) => {
  for (const [k, v] of Object.entries(process.env))
    if (k.startsWith("STANLI_")) M.ENV[k] = v;
};
createStanli({ preRun: [passEnv] }).then((M) => {
  const rows = [];
  const work = adhocMir
      ? [[jsonOut ? path.basename(adhocMir, path.extname(adhocMir))
                  : path.basename(adhocMir, ".sexp"), null]]
      : MODELS;
  for (const [stem, dataFile] of work) {
    if (filter && !stem.includes(filter)) continue;
    let model;
    const prepT0 = process.hrtime.bigint();
    try {
      model = adhocMir ? loadAdhoc(M) : loadModel(M, stem, dataFile);
    } catch (e) {
      if (jsonOut) throw e;
      console.log(stem.padEnd(14) + "SKIP " + e.message.slice(0, 60));
      continue;
    }
    const prepS = Number(process.hrtime.bigint() - prepT0) / 1e9;
    const n = Number(M._stanli_n_unconstrained(model));
    const qPtr = M._malloc(8 * n);
    const lpPtr = M._malloc(8);
    const gradPtr = M._malloc(8 * n);
    try {
      // A fixed, non-zero point: zeros can sit exactly on a branch boundary
      // and is not where a sampler spends its time.
      for (let i = 0; i < n; ++i)
        M.HEAPF64[qPtr / 8 + i] = 0.1 + 0.05 * (i % 7) - 0.15 * (i % 3);

      const run = (k) => {
        for (let j = 0; j < k; ++j) {
          const rc = M._stanli_grad(model, qPtr, lpPtr, gradPtr);
          if (rc !== 0)
            throw new Error(stem + ": _stanli_grad failed with status " + rc);
          checkFiniteGrad(M, n, lpPtr, gradPtr, stem);
        }
      };
      const fgT0 = process.hrtime.bigint();
      const rc0 = M._stanli_grad(model, qPtr, lpPtr, gradPtr);
      const firstGradNs = Number(process.hrtime.bigint() - fgT0);
      if (rc0 !== 0)
        throw new Error(stem + ": first _stanli_grad failed with status " + rc0);
      checkFiniteGrad(M, n, lpPtr, gradPtr, stem);
      const firstGradS = firstGradNs / 1e9;

      if (targetMs === null) {
        // Legacy warmup and ~1s auto-calibration behavior.
        run(199);
      } else {
        const warmCount = Math.max(5, Math.min(200, Math.round(100e6 / Math.max(firstGradNs, 1))));
        run(warmCount);
      }
      let k = iters;
      if (!k) {
        if (targetMs === null) {
          const t = process.hrtime.bigint();
          run(200);
          const per = Number(process.hrtime.bigint() - t) / 200;
          k = Math.max(200, Math.min(200000, Math.round(1e9 / Math.max(per, 1))));
        } else {
          const targetNs = Math.max(10, targetMs) * 1e6;
          const calCount = Math.max(3, Math.min(200, Math.round(50e6 / Math.max(firstGradNs, 1))));
          const t = process.hrtime.bigint();
          run(calCount);
          const per = Number(process.hrtime.bigint() - t) / calCount;
          k = Math.max(3, Math.min(200000, Math.round(targetNs / Math.max(per, 1))));
        }
      }
      const t0 = process.hrtime.bigint();
      run(k);
      const ns = Number(process.hrtime.bigint() - t0) / k;
      rows.push({ model: stem, params: n, ns_per_grad: ns, iters: k,
                  prep_s: prepS, first_grad_s: firstGradS });
    } finally {
      M._free(qPtr);
      M._free(lpPtr);
      M._free(gradPtr);
      M._stanli_model_free(model);
    }
  }

  let logsum = 0;
  for (const r of rows) logsum += Math.log(r.ns_per_grad);
  const geomean = rows.length ? Math.exp(logsum / rows.length) : null;

  if (jsonOut) {
    console.log(JSON.stringify({
      protocol: "stanli-wasm-bench-v1",
      rows,
      geomean_ns: geomean,
    }));
    return;
  }

  console.log("model".padEnd(14) + "params".padStart(8) +
              "ns/gradient".padStart(14));
  for (const r of rows) {
    console.log(r.model.padEnd(14) + String(r.params).padStart(8) +
                r.ns_per_grad.toFixed(0).padStart(14));
  }
  if (geomean !== null)
    console.log("geomean".padEnd(14) + "".padStart(8) +
                geomean.toFixed(0).padStart(14));
}).catch((err) => {
  console.error(err && err.message ? err.message : String(err));
  process.exit(1);
});
