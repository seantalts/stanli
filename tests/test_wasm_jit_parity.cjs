// The browser build's StanLIR -> WebAssembly JIT under Node (V8): every
// model below runs in five fresh module instances and must give the same
// bits in each.
//
//   interp   STANLI_DISABLE_JIT=1: InterpRunner only, the reference.
//   simd128  STANLI_JIT_FORCE=1: every program compiles on its first run to
//            a child module with f64x2 SIMD128 code (emit_simd128 = true).
//   scalar   the same with SIMD128 reported missing (emit_simd128 = false).
//   csp      WebAssembly.Module, .compile and .instantiate throw, as under a
//            Content-Security-Policy without 'wasm-unsafe-eval': every
//            program must fall back to InterpRunner.
//   async    a browser main thread (window defined, no WorkerGlobalScope):
//            a module over 4 KB compiles with WebAssembly.compile, and the
//            runs before it resolves interpret.
//
// For each model and mode the test compares, at several points, the log
// density and the gradient bit for bit (NaN equals NaN), the status of
// stanli_grad_err and its message. In the JIT modes it also requires the
// JIT to have compiled each program and never to have trapped
// (STANLI_JIT_STATS lines), so a silent fallback cannot pass as parity.
//
//   node tests/test_wasm_jit_parity.cjs [stanli.js] [stanli-compiler.js]
//        [--pdb deps/posteriordb] [--filter SUBSTR] [--modes a,b,...]
//
// Without a posteriordb checkout the posteriordb models are reported as not
// run and the test fails, unless --no-pdb says that is intended.
"use strict";
const { execFileSync } = require("child_process");
const fs = require("fs");
const path = require("path");

const repo = path.resolve(__dirname, "..");
const positional = [];
let pdb = path.join(repo, "deps", "posteriordb");
let filter = "";
let noPdb = false;
let modes = ["interp", "simd128", "scalar", "csp", "async"];
const argv = process.argv.slice(2);
for (let i = 0; i < argv.length; ++i) {
  if (argv[i] === "--pdb") pdb = path.resolve(argv[++i]);
  else if (argv[i] === "--filter") filter = argv[++i];
  else if (argv[i] === "--no-pdb") noPdb = true;
  else if (argv[i] === "--modes") modes = argv[++i].split(",");
  else positional.push(argv[i]);
}
const modPath =
    path.resolve(positional[0] || path.join(repo, "build-wasm", "stanli.js"));
const compilerPath =
    path.resolve(positional[1] || path.join(repo, "r", "inst", "js", "stanc.js"));
if (modes[0] !== "interp") modes.unshift("interp");

const createStanli = require(modPath);
const compilerExport = require(compilerPath);
const portableCompile =
    (compilerExport && compilerExport.stanli_compile) ||
    globalThis.stanli_compile;

function fail(msg) {
  console.error("FAIL " + msg);
  process.exit(1);
}
if (typeof portableCompile !== "function")
  fail("browser compiler did not export stanli_compile(): " + compilerPath);

// ---- Models -------------------------------------------------------------

const INLINE = [
  {
    name: "scalar_math",
    code: `parameters { real a; real b; }
model {
  target += -0.5 * square(a) + log1p_exp(b) - exp(0.3 * a) * inv_logit(b);
  target += lgamma(2.5 + square(b)) - abs(a - b) + atan2(a, 1.5 + b * b);
  target += log_sum_exp(a, b) + fmax(a, b) * fmin(a, -b) + tanh(a) * expm1(b / 3);
}`,
    data: {},
  },
  {
    name: "for_loop_recurrence",
    code: `data { int N; vector[N] y; }
parameters { real<lower=-1, upper=1> phi; real mu; real<lower=0> sigma; }
model {
  real acc = 0;
  for (n in 2:N) {
    real m = mu + phi * (y[n - 1] - mu);
    acc += -0.5 * square((y[n] - m) / sigma) - log(sigma);
  }
  target += acc;
  mu ~ normal(0, 5);
  sigma ~ exponential(1);
}`,
    data: { N: 40, y: Array.from({ length: 40 }, (_, i) => Math.sin(0.7 * i) + 0.1 * i) },
  },
  {
    // stanc vectorizes this loop, so no build runs it as a block loop.
    name: "block_loop_plan",
    code: `data { int N; vector[N] x; vector[N] y; }
parameters { real alpha; real beta; real<lower=0> sigma; }
model {
  for (n in 1:N) target += -0.5 * square((y[n] - alpha - beta * x[n]) / sigma);
  target += -N * log(sigma);
  alpha ~ normal(0, 2);
  beta ~ normal(0, 2);
}`,
    data: {
      N: 257,
      x: Array.from({ length: 257 }, (_, i) => Math.cos(0.11 * i)),
      y: Array.from({ length: 257 }, (_, i) => 0.3 + 1.7 * Math.cos(0.11 * i) + 0.2 * Math.sin(1.3 * i)),
    },
  },
  {
    name: "normal_lpdf_vectorized",
    code: `data { int N; vector[N] y; }
parameters { real mu; real<lower=0> sigma; vector[3] z; }
model {
  y ~ normal(mu, sigma);
  target += normal_lpdf(z | mu, 1);
  target += normal_lupdf(y[1:5] | z[1], sigma);
}`,
    data: { N: 33, y: Array.from({ length: 33 }, (_, i) => 0.25 * i - 3) },
  },
  {
    name: "bernoulli_logit_lpmf",
    code: `data { int N; array[N] int<lower=0, upper=1> y; vector[N] x; }
parameters { real a; real b; }
model {
  y ~ bernoulli_logit(a + b * x);
  target += bernoulli_logit_lpmf(y[1] | a);
  a ~ std_normal();
  b ~ std_normal();
}`,
    data: {
      N: 60,
      y: Array.from({ length: 60 }, (_, i) => (i * 7) % 3 === 0 ? 1 : 0),
      x: Array.from({ length: 60 }, (_, i) => Math.sin(i)),
    },
  },
  {
    // An argument check that throws for some points: sigma is unconstrained.
    name: "throwing_domain_check",
    code: `data { int N; vector[N] y; }
parameters { real mu; real sigma; }
model {
  y ~ normal(mu, sigma);
  target += student_t_lpdf(mu | 3, 0, sigma);
}`,
    data: { N: 9, y: [0.1, -0.3, 0.7, 1.2, -1.1, 0.4, 0.0, 2.1, -0.6] },
    expectThrow: true,
  },
  {
    // An index check that throws only where a parameter picks the branch.
    name: "throwing_bounds_check",
    code: `data { int N; vector[N] v; int k; }
parameters { real t; }
model {
  t ~ normal(0, 1);
  if (t > 0.2) target += v[k];
  else target += v[1] * t;
}`,
    data: { N: 4, v: [1.0, 2.0, 3.0, 4.0], k: 7 },
    expectThrow: true,
  },
  {
    // Aliased v / v inside a fused 64-lane block loop (array[] real keeps
    // stanc from vectorizing the loop away so StanLIR emits real FOR_BLOCKs).
    name: "block_loop_aliased_div",
    minBlocks: 2,
    code: `data { int N; array[N] real x; }
parameters { real a; real<lower=0.1> b; }
model {
  a ~ normal(0, 1);
  b ~ exponential(1);
  real acc = 0;
  for (i in 1:N) {
    real v = (x[i] - a) / b;
    acc += -0.5 * (v / v + v * v) - log(b);
  }
  target += acc;
}`,
    data: {
      N: 130,
      x: Array.from({ length: 130 }, (_, i) => i * 0.1 + 0.5),
    },
  },
  {
    // Compensated dot_product regression loop: N=800 >= kFoldMinTerms(256)*K(3)
    // and array[] vector keeps dot_product inside the loop so ReverseAd marks
    // AdjMode::DotRule with kCompensated.
    name: "compensated_dot_product",
    minCompiled: 1,
    code: `data { int N; int K; array[N] vector[K] X; array[N] real y; }
parameters { vector[K] beta; real<lower=0> s; }
model {
  beta ~ normal(0, 1);
  s ~ exponential(1);
  for (i in 1:N)
    target += normal_lpdf(y[i] | dot_product(X[i], beta), s);
}`,
    data: {
      N: 800,
      K: 3,
      X: Array.from({ length: 800 }, (_, i) =>
        Array.from({ length: 3 }, (_, j) => Math.sin(0.3 * i + 0.7 * j))),
      y: Array.from({ length: 800 }, (_, i) => Math.cos(0.2 * i)),
    },
  },
  {
    // Nested integrate_1d callback executing compiled WASM inside an outer
    // compiled WASM model that also runs 64-lane block loops (tests depth-
    // indexed scratch stack across same-thread re-entry).
    name: "nested_integrate_1d_block_loop",
    minCompiled: 2,
    minBlocks: 2,
    code: `functions {
  real integrand(real u, real xc, array[] real theta, array[] real x_r,
                 array[] int x_i) {
    real a = theta[1];
    real b = theta[2];
    real acc = 0;
    for (i in 1:300) {
      real v = (x_r[i] - a - u) / b;
      acc += -0.5 * (v * v) - log(b);
    }
    return exp(0.001 * acc);
  }
}
data { int N; array[N] real x; }
parameters { real a; real<lower=0.1> b; }
model {
  a ~ normal(0, 1);
  b ~ exponential(1);
  array[2] real th = {a, b};
  array[0] int xi;
  real q = integrate_1d(integrand, 0.0, 1.0, th, x, xi, 1e-4);
  real outer_acc = 0;
  for (k in 1:N) {
    real v = (x[k] - a) / b;
    outer_acc += -0.5 * (v * v) - log(b);
  }
  target += outer_acc + log(q);
}`,
    data: {
      N: 300,
      x: Array.from({ length: 300 }, (_, i) => Math.sin(0.17 * i) * 0.5),
    },
  },
];

// posteriordb models, and the two rmsb fixtures that the repository keeps.
const PDB = [
  ["eight_schools-eight_schools_noncentered", "eight_schools_noncentered", "eight_schools"],
  ["eight_schools-eight_schools_centered", "eight_schools_centered", "eight_schools"],
  ["radon_all-radon_pooled", "radon_pooled", "radon_all"],
  ["kidiq-kidscore_momhs", "kidscore_momhs", "kidiq"],
  ["earnings-logearn_interaction", "logearn_interaction", "earnings"],
  ["nes1972-nes", "nes", "nes1972"],
  ["wells_data-wells_daae_c_model", "wells_daae_c_model", "wells_data"],
  ["butterfly-multi_occupancy", "multi_occupancy", "butterfly"],
  ["science_irt-grsm_latent_reg_irt", "grsm_latent_reg_irt", "science_irt"],
  ["ecdc0401-covid19imperial_v2", "covid19imperial_v2", "ecdc0401"],
  ["election88-election88_full", "election88_full", "election88"],
  // Reduction and map loops that the native builds run as block loops in
  // both sweeps (ReverseAd::plan_reduce_loops). The WASM build keeps their
  // vectorized densities as kernels (ModelPipeline::stdlib_inline), so here
  // they test scalar code.
  ["low_dim_gauss_mix-low_dim_gauss_mix", "low_dim_gauss_mix", "low_dim_gauss_mix"],
  ["Survey_data-Survey_model", "Survey_model", "Survey_data"],
  ["Mth_data-Mth_model", "Mth_model", "Mth_data"],
];
const LOCAL = [
  ["rmsb_ormcon_logistic", "tests/rmsb/rmsb_ormcon_logistic.stan", "tests/rmsb/rmsb_ormcon_logistic.json"],
  ["rmsb_ormcon_probit", "tests/rmsb/rmsb_ormcon_probit.stan", "tests/rmsb/rmsb_ormcon_probit.json"],
];

function loadModels() {
  const out = [];
  for (const c of INLINE)
    out.push({ name: c.name, code: c.code, data: JSON.stringify(c.data),
               expectThrow: !!c.expectThrow,
               minCompiled: c.minCompiled || 1,
               minBlocks: c.minBlocks || 0 });
  for (const [name, stan, data] of LOCAL)
    out.push({ name, code: fs.readFileSync(path.join(repo, stan), "utf8"),
               data: fs.readFileSync(path.join(repo, data), "utf8") });
  const db = path.join(pdb, "posterior_database");
  if (!fs.existsSync(db)) {
    if (!noPdb) fail("no posteriordb at " + pdb + " (pass --no-pdb to run without " +
                     PDB.length + " of its models)");
    console.log("NOT RUN: " + PDB.length + " posteriordb models (--no-pdb)");
    return out;
  }
  for (const [name, model, data] of PDB) {
    const code = fs.readFileSync(path.join(db, "models", "stan", model + ".stan"), "utf8");
    const json = execFileSync("unzip", ["-p", path.join(db, "data", "data", data + ".json.zip")],
                              { maxBuffer: 1 << 28 }).toString("utf8");
    out.push({ name, code, data: json });
  }
  return out;
}

// ---- Points -------------------------------------------------------------

function point(i, variant) {
  switch (variant) {
    case 0: return 0.1 + 0.05 * (i % 7) - 0.15 * (i % 3);
    case 1: return 0.02 * ((i % 5) - 2);
    case 2: {
      const M64 = (1n << 64n) - 1n;
      let z = (BigInt(i) + 0x9E3779B97F4A7C15n) & M64;
      z = ((z ^ (z >> 30n)) * 0xBF58476D1CE4E5B9n) & M64;
      z = ((z ^ (z >> 27n)) * 0x94D049BB133111EBn) & M64;
      z ^= z >> 31n;
      return -1.5 + 3.0 * (Number(z >> 11n) * 2 ** -53);
    }
    default: return -0.4 + 0.09 * ((i * 5) % 11);
  }
}
const N_POINTS = 4;
// Each point runs this many times: the first runs of a program compile it
// (and, in async mode, run before the compile resolves).
const REPEATS = 3;

// ---- One module per mode --------------------------------------------------

function realWasm() {
  return {
    Module: WebAssembly.Module,
    compile: WebAssembly.compile,
    instantiate: WebAssembly.instantiate,
  };
}
const REAL = realWasm();

function restoreWasm() {
  WebAssembly.Module = REAL.Module;
  WebAssembly.compile = REAL.compile;
  WebAssembly.instantiate = REAL.instantiate;
  delete globalThis.window;
}

async function newInstance(mode) {
  restoreWasm();
  const errLines = [];
  const arg = {
    print: () => {},
    printErr: (s) => errLines.push(String(s)),
    preRun: [(M) => {
      if (mode === "interp") M.ENV.STANLI_DISABLE_JIT = "1";
      else {
        M.ENV.STANLI_JIT_FORCE = "1";
        M.ENV.STANLI_JIT_SYNC = "1";
      }
      M.ENV.STANLI_JIT_STATS = "1";
    }],
  };
  if (mode === "scalar") {
    // The probe keeps its answer on Module: say WebAssembly works, without
    // SIMD128.
    arg._stanliWasmJitAvail = 1;
    arg._stanliWasmSimd128 = 0;
  }
  const M = await createStanli(arg);
  if (mode === "csp") {
    const blocked = () => {
      throw new WebAssembly.CompileError(
          "WebAssembly code generation disallowed by Content Security Policy");
    };
    WebAssembly.Module = function () { blocked(); };
    WebAssembly.compile = async () => blocked();
    WebAssembly.instantiate = async () => blocked();
  } else if (mode === "async") {
    globalThis.window = {};
  }
  if (mode === "simd128" && M._stanliWasmSimd128 === 0)
    fail("simd128 mode: this V8 does not validate SIMD128");
  return { M, errLines };
}

const tick = () => new Promise((r) => setTimeout(r, 0));

async function runModel(inst, mode, model, mir) {
  const { M, errLines } = inst;
  errLines.length = 0;
  const errLen = 4096;
  const errPtr = M._malloc(errLen);
  const mirPtr = M.stringToNewUTF8(mir);
  const dataPtr = M.stringToNewUTF8(model.data);
  const h = M._stanli_model_new_with_opts(mirPtr, dataPtr, 0, errPtr, errLen);
  M._free(mirPtr);
  M._free(dataPtr);
  if (!h) fail(model.name + " [" + mode + "] model_new: " + M.UTF8ToString(errPtr));
  const n = Number(M._stanli_n_unconstrained(h));
  const qPtr = M._malloc(8 * Math.max(n, 1));
  const lpPtr = M._malloc(8);
  const gPtr = M._malloc(8 * Math.max(n, 1));
  const results = [];
  for (let p = 0; p < N_POINTS; ++p) {
    for (let i = 0; i < n; ++i) M.HEAPF64[qPtr / 8 + i] = point(i, p);
    let last = null;
    for (let r = 0; r < REPEATS; ++r) {
      new Uint8Array(M.HEAPF64.buffer)[errPtr] = 0;
      const rc = M._stanli_grad_err(h, qPtr, lpPtr, gPtr, errPtr, errLen);
      const lp = M.HEAPF64[lpPtr / 8];
      const g = Float64Array.from(M.HEAPF64.subarray(gPtr / 8, gPtr / 8 + n));
      const msg = rc === 0 ? "" : M.UTF8ToString(errPtr);
      const cur = { rc, lp, g: rc === 0 ? g : new Float64Array(0), msg };
      if (last && !sameResult(last, cur))
        fail(model.name + " [" + mode + "] point " + p + " repeat " + r +
             " differs from the previous repeat: " + describe(last, cur));
      last = cur;
      if (mode === "async") await tick();
    }
    results.push(last);
  }
  M._free(qPtr);
  M._free(lpPtr);
  M._free(gPtr);
  M._free(errPtr);
  M._stanli_model_free(h);
  return { n, results, diag: errLines.slice() };
}

function bitsEqual(a, b) {
  if (Number.isNaN(a) && Number.isNaN(b)) return true;
  return Object.is(a, b);
}
function sameResult(a, b) {
  if (a.rc !== b.rc || a.msg !== b.msg || !bitsEqual(a.lp, b.lp)) return false;
  if (a.g.length !== b.g.length) return false;
  for (let i = 0; i < a.g.length; ++i) if (!bitsEqual(a.g[i], b.g[i])) return false;
  return true;
}
function describe(a, b) {
  if (a.rc !== b.rc) return "rc " + a.rc + " vs " + b.rc + " (" + a.msg + " | " + b.msg + ")";
  if (a.msg !== b.msg) return "message '" + a.msg + "' vs '" + b.msg + "'";
  if (!bitsEqual(a.lp, b.lp)) return "lp " + a.lp + " vs " + b.lp;
  for (let i = 0; i < a.g.length; ++i)
    if (!bitsEqual(a.g[i], b.g[i]))
      return "grad[" + i + "] " + a.g[i] + " vs " + b.g[i] + " (lp " + a.lp + ")";
  return "?";
}

// The STANLI_JIT_STATS lines of one model: what compiled, what fell back,
// and any trap.
function jitSummary(diag) {
  const s = { compiled: 0, ran: 0, simd: 0, scalar: 0, blocks: 0, fallback: [], trapped: [] };
  for (const line of diag) {
    if (!line.startsWith("stanli_jit:")) continue;
    const b = / block_loops=(\d+)/.exec(line);
    if (b) s.blocks += Number(b[1]);
    if (/ compiled ops=/.test(line)) s.compiled++;
    else if (/ ran wasm fn=/.test(line)) {
      s.ran++;
      if (/ simd128$/.test(line)) s.simd++;
      else s.scalar++;
    }
    else if (/ fallback=/.test(line)) s.fallback.push(line);
    if (/trap|wasm_broken|compile failed/.test(line)) s.trapped.push(line);
  }
  return s;
}

// ---- Main ---------------------------------------------------------------

(async () => {
  const t0 = Date.now();
  const models = loadModels().filter((m) => !filter || m.name.includes(filter));
  const mirs = models.map((m) => {
    const c = portableCompile("parity_" + m.name.replace(/[^A-Za-z0-9_]/g, "_"), m.code);
    if (c.errors) fail(m.name + " compile: " + Array.from(c.errors).join("\n"));
    return String(c.result);
  });
  const ref = new Map();
  const failures = [];
  for (const mode of modes) {
    const inst = await newInstance(mode);
    for (let k = 0; k < models.length; ++k) {
      const model = models[k];
      const t = Date.now();
      let got;
      try {
        got = await runModel(inst, mode, model, mirs[k]);
      } catch (e) {
        failures.push(model.name + " [" + mode + "] threw: " + (e && e.stack || e));
        continue;
      }
      const js = jitSummary(got.diag);
      let note = "";
      if (mode === "interp") {
        ref.set(model.name, got);
        const thrown = got.results.filter((r) => r.rc !== 0).length;
        if (model.expectThrow && thrown === 0)
          failures.push(model.name + ": no point threw, so its check is untested");
        note = thrown ? " (" + thrown + "/" + N_POINTS + " points throw)" : "";
      } else {
        const want = ref.get(model.name);
        for (let p = 0; p < N_POINTS; ++p)
          if (!sameResult(want.results[p], got.results[p]))
            failures.push(model.name + " [" + mode + "] point " + p + ": " +
                          describe(want.results[p], got.results[p]));
        if (js.trapped.length)
          failures.push(model.name + " [" + mode + "] trapped: " + js.trapped.join("; "));
        if (mode === "csp") {
          if (js.compiled !== 0 ||
              !js.fallback.some((l) => /wasm_compile_disabled/.test(l)))
            failures.push(model.name + " [csp] expected fallback=wasm_compile_disabled, got " +
                          js.compiled + " compiled; " + js.fallback.join("; "));
        } else {
          if (js.compiled < (model.minCompiled || 1))
            failures.push(model.name + " [" + mode + "] expected at least " +
                          (model.minCompiled || 1) + " compiled island(s), got " + js.compiled);
          if (model.minBlocks && js.blocks < model.minBlocks)
            failures.push(model.name + " [" + mode + "] expected at least " +
                          model.minBlocks + " block loop(s), got " + js.blocks);
          if (js.ran === 0)
            failures.push(model.name + " [" + mode + "] compiled code never ran");
          if (mode === "scalar" && js.simd !== 0)
            failures.push(model.name + " [scalar] ran SIMD128 code");
          if (mode === "simd128" && js.scalar !== 0)
            failures.push(model.name + " [simd128] ran scalar code");
          if (js.fallback.length)
            failures.push(model.name + " [" + mode + "] fell back: " + js.fallback.join("; "));
        }
        note = " compiled=" + js.compiled + " ran=" + js.ran + " blocks=" + js.blocks + (js.fallback.length ? " fallback=" + js.fallback.length : "");
      }
      console.log("  " + mode.padEnd(8) + model.name.padEnd(42) + " n=" +
                  String(got.n).padEnd(5) + note + "  (" + (Date.now() - t) + " ms)");
    }
  }
  restoreWasm();
  if (failures.length) {
    for (const f of failures) console.error("FAIL " + f);
    process.exit(1);
  }
  console.log("test_wasm_jit_parity OK (" + models.length + " models x " +
              modes.length + " modes in " + ((Date.now() - t0) / 1000).toFixed(1) + "s)");
})().catch((e) => fail(String(e && e.stack || e)));
