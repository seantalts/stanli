// Comprehensive WASM smoke test under Node: loads stanli.js (+ stanli.wasm)
// and stanli-compiler.js, compiles a diverse set of checked-in and inline Stan
// models through the browser compiler, evaluates log_density + gradients,
// runs short NUTS and write_array/generated-quantities checks on key models,
// and verifies clean C++ exception handling (reject / data validation) without
// trapping in WebAssembly.
//
//   node tests/test_wasm_smoke.cjs [stanli.js] [stanli-compiler.js]
"use strict";
const fs = require("fs");
const path = require("path");

const repo = path.resolve(__dirname, "..");
const modPath = path.resolve(
    process.argv[2] || path.join(repo, "build-wasm", "stanli.js"));
const compilerPath = path.resolve(
    process.argv[3] || path.join(repo, "r", "inst", "js", "stanc.js"));

const createStanli = require(modPath);
const compilerExport = require(compilerPath);
const portableCompile =
    (compilerExport && compilerExport.stanli_compile) ||
    globalThis.stanli_compile;

function fail(msg) {
  console.error("FAIL " + msg);
  process.exit(1);
}

if (typeof portableCompile !== "function") {
  fail("browser compiler did not export stanli_compile(): " + compilerPath);
}

function readRepo(rel) {
  return fs.readFileSync(path.join(repo, rel), "utf8");
}

// Deterministic non-zero evaluation point: stanli_check's point 0.
const checkProtocol = require(path.join(repo, "tools", "check_protocol.cjs"));
function evalPoint(i) {
  return checkProtocol.evalPoint(i, 0);
}

// Diverse model suite covering StanLIR features without external downloads:
//  1. Refusal-unroll (LoopSnapshot), 2D matrix indexing, poisson_log + GQ RNG
//  2. Refusal-unroll (LoopSnapshot) with dynamic-size local vector[k[i]]
//  3. Hierarchical non-centered normal (Eight Schools)
//  4. Hierarchical centered/offset-multiplier normal (radon_group)
//  5. Capture-recapture nested loops + bernoulli (cjs_cov_raneff)
//  6. Hierarchical binomial + inv_logit + GQ (rethinking ch13_m13_4nc)
//  7. Vectorized GLM (poisson_log_glm: roaches_overdispersion)
//  8. Continuous & discrete stdlib densities + special fns (brms beta_binomial)
//  9. Multi-output GP + Cholesky + LKJ + GQ (gp_fit_multi_output)
// 10. Multivariate normal + quad_form_diag (rethinking ch14_m14_1)
// 11. ODE solver ode_rk45 + callback Jacobian (ode_retained_loop)
// 12. Mixture / log_sum_exp + if-else control flow (stanguide_changepoint)
// 13. While loop + dynamic sizing (while_counter_size)
// 14. Domain rejection (reject()) + data error exception handling
const CASES = [
  {
    name: "glmm1_loop_snapshot",
    code: [
      "data {",
      "  int<lower=0> nobs;",
      "  int<lower=0> nmis;",
      "  int<lower=0> nyear;",
      "  int<lower=0> nsite;",
      "  array[nobs] int<lower=0> obs;",
      "  array[nobs] int<lower=1> obsyear;",
      "  array[nobs] int<lower=1> obssite;",
      "  array[nmis] int<lower=1> misyear;",
      "  array[nmis] int<lower=1> missite;",
      "}",
      "parameters {",
      "  vector[nsite] alpha;",
      "  real mu_alpha;",
      "  real<lower=0, upper=5> sd_alpha;",
      "}",
      "transformed parameters {",
      "  matrix[nyear, nsite] log_lambda = rep_matrix(alpha', nyear);",
      "}",
      "model {",
      "  alpha ~ normal(mu_alpha, sd_alpha);",
      "  mu_alpha ~ normal(0, 10);",
      "  for (i in 1:nobs)",
      "    obs[i] ~ poisson_log(log_lambda[obsyear[i], obssite[i]]);",
      "}",
      "generated quantities {",
      "  array[nmis] int<lower=0> mis;",
      "  for (i in 1:nmis)",
      "    mis[i] = poisson_log_rng(log_lambda[misyear[i], missite[i]]);",
      "}",
    ].join("\n"),
    data: JSON.stringify({
      nobs: 4, nmis: 2, nyear: 2, nsite: 3,
      obs: [0, 11, 3, 7],
      obsyear: [1, 2, 1, 2],
      obssite: [1, 2, 3, 1],
      misyear: [1, 2],
      missite: [2, 3],
    }),
    sample: { warmup: 25, samples: 25 },
    checkWa: true,
  },
  {
    name: "dynamic_vec_loop_snapshot",
    code: [
      "data { int<lower=1> N; array[N] int<lower=1> k; }",
      "parameters { real x; }",
      "model {",
      "  x ~ std_normal();",
      "  for (i in 1:N) {",
      "    vector[k[i]] v = rep_vector(x, k[i]);",
      "    target += sum(v);",
      "  }",
      "}",
    ].join("\n"),
    data: JSON.stringify({ N: 3, k: [2, 3, 4] }),
    sample: { warmup: 25, samples: 25 },
    checkExact: (q, lp, grad) => {
      // sum(k) = 9, target = -0.5*x^2 + 9*x (up to const), d/dx = -x + 9
      const wantGrad = -q[0] + 9.0;
      if (Math.abs(grad[0] - wantGrad) > 1e-11) {
        fail("dynamic_vec_loop_snapshot grad " + grad[0] + " != " + wantGrad);
      }
      if (!Number.isFinite(lp)) fail("dynamic_vec_loop_snapshot nonfinite lp");
    },
  },
  {
    name: "eight_schools_noncentered",
    stanFile: "tests/fixtures/es.stan",
    dataFile: "tests/fixtures/eight_schools.json",
    sample: { warmup: 25, samples: 25 },
  },
  {
    name: "radon_group_hierarchical",
    stanFile: "tests/examplemodels/examplemodels_radon_group.stan",
    dataFile: "tests/examplemodels/examplemodels_radon_group.json",
    sample: { warmup: 15, samples: 15 },
  },
  {
    name: "cjs_capture_recapture",
    stanFile: "tests/examplemodels/examplemodels_cjs_cov_raneff.stan",
    dataFile: "tests/examplemodels/examplemodels_cjs_cov_raneff.json",
    checkWa: true,
  },
  {
    name: "rethinking_binomial_gq",
    stanFile: "tests/rethinking/ch13_m13_4nc.stan",
    dataFile: "tests/rethinking/ch13_m13_4nc.json",
    sample: { warmup: 15, samples: 15 },
    checkWa: true,
  },
  {
    name: "roaches_poisson_log_glm",
    stanFile: "tests/examplemodels/examplemodels_roaches_overdispersion.stan",
    dataFile: "tests/examplemodels/examplemodels_roaches_overdispersion.json",
    sample: { warmup: 15, samples: 15 },
  },
  {
    name: "brms_beta_binomial_stdlib",
    stanFile: "tests/brms/brms_beta_binomial.stan",
    dataFile: "tests/brms/brms_beta_binomial.json",
    sample: { warmup: 15, samples: 15 },
    checkWa: true,
  },
  {
    name: "gp_multi_output_cholesky",
    stanFile: "tests/examplemodels/examplemodels_gp_fit_multi_output.stan",
    dataFile: "tests/examplemodels/examplemodels_gp_fit_multi_output.json",
    checkWa: true,
  },
  {
    name: "rethinking_multi_normal",
    stanFile: "tests/rethinking/ch14_m14_1.stan",
    dataFile: "tests/rethinking/ch14_m14_1.json",
    sample: { warmup: 15, samples: 15 },
  },
  {
    name: "ode_rk45_retained_loop",
    stanFile: "tests/fixtures/ode_retained_loop.stan",
    dataFile: "tests/fixtures/ode_retained_loop.json",
    sample: { warmup: 15, samples: 15 },
  },
  {
    name: "stanguide_changepoint_lse",
    stanFile: "tests/stanguide/stanguide_changepoint.stan",
    dataFile: "tests/stanguide/stanguide_changepoint.json",
    sample: { warmup: 15, samples: 15 },
  },
  {
    name: "while_counter_size",
    stanFile: "tests/regressions/while_counter_size.stan",
    dataFile: "tests/regressions/while_counter_size.json",
  },
];

createStanli().then((M) => {
  const t0 = Date.now();
  const errLen = 8192;
  const errPtr = M._malloc(errLen);

  function compileToMir(name, code) {
    const compiled = portableCompile(name, code);
    if (compiled.errors) {
      fail(name + " compile: " + Array.from(compiled.errors).join("\n"));
    }
    const mir = String(compiled.result);
    if (!mir.startsWith("STANLI6:")) {
      fail(name + " compile returned malformed MIR");
    }
    return mir;
  }

  function newModel(name, mir, dataStr) {
    const mirPtr = M.stringToNewUTF8(mir);
    const dataPtr = M.stringToNewUTF8(dataStr);
    const model = M._stanli_model_new_with_opts(mirPtr, dataPtr, 0, errPtr,
                                                errLen);
    M._free(mirPtr);
    M._free(dataPtr);
    if (!model) fail(name + " model_new: " + M.UTF8ToString(errPtr));
    return model;
  }

  for (const c of CASES) {
    const startMs = Date.now();
    const code = c.code !== undefined ? c.code : readRepo(c.stanFile);
    const dataStr = c.data !== undefined ? c.data : readRepo(c.dataFile);
    const mir = compileToMir(c.name, code);
    const model = newModel(c.name, mir, dataStr);

    const n = Number(M._stanli_n_unconstrained(model));
    if (n <= 0) fail(c.name + " expected >0 unconstrained params, got " + n);

    const qPtr = M._malloc(8 * n);
    const lpPtr = M._malloc(8);
    const gradPtr = M._malloc(8 * n);
    const q = new Array(n);
    for (let i = 0; i < n; ++i) {
      q[i] = evalPoint(i);
      M.HEAPF64[qPtr / 8 + i] = q[i];
    }

    const grc = M._stanli_grad(model, qPtr, 1, lpPtr, gradPtr, errPtr, errLen);
    if (grc !== 0) fail(c.name + " _stanli_grad returned " + grc);
    const lp = M.HEAPF64[lpPtr / 8];
    const grad = Array.from(M.HEAPF64.subarray(gradPtr / 8, gradPtr / 8 + n));
    if (!Number.isFinite(lp)) fail(c.name + " nonfinite lp: " + lp);
    for (let i = 0; i < n; ++i) {
      if (!Number.isFinite(grad[i])) {
        fail(c.name + " nonfinite grad[" + i + "]: " + grad[i]);
      }
    }
    if (c.checkExact) c.checkExact(q, lp, grad);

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

    let sampledDraws = null;
    if (c.sample) {
      const { warmup, samples } = c.sample;
      const drawsPtr = M._malloc(8 * samples * n);
      const so = layoutOf("stanli_sample_opts");
      const optsPtr = M._malloc(so.size);
      M._stanli_sample_opts_init(optsPtr);
      new Uint32Array(M.HEAPF64.buffer, optsPtr + so.fields.seed, 1)[0] = 42;
      new Int32Array(M.HEAPF64.buffer, optsPtr + so.fields.chains, 1)[0] = 1;
      new Int32Array(M.HEAPF64.buffer, optsPtr + so.fields.chain_id, 1)[0] = 1;
      new Int32Array(M.HEAPF64.buffer, optsPtr + so.fields.warmup, 1)[0] = warmup;
      new Int32Array(M.HEAPF64.buffer, optsPtr + so.fields.samples, 1)[0] = samples;
      new Float64Array(M.HEAPF64.buffer, optsPtr + so.fields.delta, 1)[0] = 0.8;
      const rc = M._stanli_sample(
          model, optsPtr, 0, 0, drawsPtr, 0, 0, 0, 0, errPtr, errLen);
      M._free(optsPtr);
      if (rc !== 0) fail(c.name + " sample: " + M.UTF8ToString(errPtr));
      const draws = M.HEAPF64.subarray(drawsPtr / 8,
                                       drawsPtr / 8 + samples * n);
      for (let i = 0; i < draws.length; ++i) {
        if (!Number.isFinite(draws[i])) {
          fail(c.name + " nonfinite NUTS draw at index " + i);
        }
      }
      sampledDraws = Array.from(draws.subarray(0, n));
      M._free(drawsPtr);
    }

    if (c.checkWa) {
      const nWa = Number(M._stanli_wa_n_columns(model));
      if (nWa <= 0) fail(c.name + " expected >0 write_array columns");
      const waQPtr = M._malloc(8 * n);
      const waRowPtr = M._malloc(8 * nWa);
      const srcQ = sampledDraws || q;
      for (let i = 0; i < n; ++i) M.HEAPF64[waQPtr / 8 + i] = srcQ[i];
      M._stanli_wa_seed(model, 7, 1);
      const wrc = M._stanli_wa_row(model, waQPtr, waRowPtr);
      if (wrc !== 0) fail(c.name + " _stanli_wa_row returned " + wrc);
      const row = M.HEAPF64.subarray(waRowPtr / 8, waRowPtr / 8 + nWa);
      for (let i = 0; i < nWa; ++i) {
        if (!Number.isFinite(row[i])) {
          const col = M.UTF8ToString(
              M._stanli_wa_column_name(model, BigInt(i)));
          fail(c.name + " nonfinite write_array[" + col + "]: " + row[i]);
        }
      }
      M._free(waQPtr);
      M._free(waRowPtr);
    }

    M._free(qPtr);
    M._free(lpPtr);
    M._free(gradPtr);
    M._stanli_model_free(model);

    const ms = Date.now() - startMs;
    console.log("  ok  " + c.name.padEnd(28) + " n=" + String(n).padEnd(4) +
                " lp=" + lp.toFixed(3).padStart(10) +
                (c.sample ? " +nuts" : "") +
                (c.checkWa ? " +wa" : "") +
                "  (" + ms + " ms)");
  }

  // Domain rejection & C++ exception handling in WASM:
  // 1. reject() must cleanly fail _stanli_grad (non-zero rc, no WASM trap)
  //    and NUTS must recover from rejected proposals without crashing.
  {
    const startMs = Date.now();
    const rejCode = [
      "parameters { real x; }",
      "model {",
      "  if (x > 0.5) reject(\"x too large\");",
      "  x ~ std_normal();",
      "}",
    ].join("\n");
    const mir = compileToMir("reject_domain_error", rejCode);
    const model = newModel("reject_domain_error", mir, "{}");
    const qPtr = M._malloc(8);
    const lpPtr = M._malloc(8);
    const gradPtr = M._malloc(8);

    M.HEAPF64[qPtr / 8] = 0.0;
    if (M._stanli_grad(model, qPtr, 1, lpPtr, gradPtr, errPtr, errLen) !== 0) {
      fail("reject_domain_error: expected ok at x=0");
    }
    M.HEAPF64[qPtr / 8] = 1.0;
    if (M._stanli_grad(model, qPtr, 1, lpPtr, gradPtr, errPtr, errLen) === 0) {
      fail("reject_domain_error: expected non-zero rc on reject() at x=1");
    }
    const initPtr = M._malloc(8);
    M.HEAPF64[initPtr / 8] = -0.5;
    const drawsPtr = M._malloc(8 * 25);
    const entries = M._stanli_field_layouts();
    const count = Number(M._stanli_n_field_layouts());
    const soFields = {};
    let soSize = 0;
    for (let i = 0; i < count; ++i) {
      const e = new Uint32Array(M.HEAPF64.buffer, entries + 20 * i, 5);
      if (M.UTF8ToString(e[0]) === "stanli_sample_opts") {
        soFields[M.UTF8ToString(e[1])] = e[2];
        soSize = e[4];
      }
    }
    const optsPtr = M._malloc(soSize);
    M._stanli_sample_opts_init(optsPtr);
    new Uint32Array(M.HEAPF64.buffer, optsPtr + soFields.seed, 1)[0] = 17;
    new Int32Array(M.HEAPF64.buffer, optsPtr + soFields.chains, 1)[0] = 1;
    new Int32Array(M.HEAPF64.buffer, optsPtr + soFields.chain_id, 1)[0] = 1;
    new Int32Array(M.HEAPF64.buffer, optsPtr + soFields.warmup, 1)[0] = 25;
    new Int32Array(M.HEAPF64.buffer, optsPtr + soFields.samples, 1)[0] = 25;
    new Float64Array(M.HEAPF64.buffer, optsPtr + soFields.delta, 1)[0] = 0.8;
    new Uint32Array(M.HEAPF64.buffer, optsPtr + soFields.inits, 1)[0] = initPtr;
    const rc = M._stanli_sample(
        model, optsPtr, 0, 0, drawsPtr, 0, 0, 0, 0, errPtr, errLen);
    M._free(optsPtr);
    if (rc !== 0) {
      fail("reject_domain_error sample: " + M.UTF8ToString(errPtr));
    }
    for (let i = 0; i < 25; ++i) {
      const v = M.HEAPF64[drawsPtr / 8 + i];
      if (!Number.isFinite(v) || v > 0.5) {
        fail("reject_domain_error draw[" + i + "] = " + v);
      }
    }
    M._free(drawsPtr);
    M._free(initPtr);
    M._free(qPtr);
    M._free(lpPtr);
    M._free(gradPtr);
    M._stanli_model_free(model);

    // 2. Data validation error in _stanli_model_new_with_opts returns 0 with an
    //    error string rather than trapping.
    const badCode = "data { int<lower=1> N; } parameters { real x; } model { x ~ std_normal(); }";
    const badMir = compileToMir("data_error", badCode);
    const mirPtr = M.stringToNewUTF8(badMir);
    const dataPtr = M.stringToNewUTF8('{"N": 0}');
    new Uint8Array(M.HEAPF64.buffer)[errPtr] = 0;
    const badModel = M._stanli_model_new_with_opts(mirPtr, dataPtr, 0, errPtr,
                                                   errLen);
    M._free(mirPtr);
    M._free(dataPtr);
    if (badModel !== 0) {
      M._stanli_model_free(badModel);
      fail("data_error: expected model_new failure for N=0");
    }
    const errMsg = M.UTF8ToString(errPtr);
    if (!errMsg) fail("data_error: expected non-empty error string");

    console.log("  ok  " + "reject_and_data_error".padEnd(28) +
                " clean C++ exception handling (" + (Date.now() - startMs) +
                " ms)");
  }

  M._free(errPtr);
  const totalSec = ((Date.now() - t0) / 1000).toFixed(2);
  console.log("test_wasm_smoke OK (" + (CASES.length + 1) + " suites in " +
              totalSec + "s)");
}).catch((e) => fail(String(e && e.stack || e)));
