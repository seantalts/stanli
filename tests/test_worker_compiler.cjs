// Exercise the worker's compile command without loading the WASM runtime.
// importScripts is replaced with a loader for the actual generated compiler
// artifact; the compile command needs only the runtime's resolved promise.
//
//   node tests/test_worker_compiler.cjs worker.js stanli-compiler.js
"use strict";

const fs = require("fs");
const path = require("path");

const workerPath = path.resolve(process.argv[2]);
const compilerPath = path.resolve(process.argv[3]);

const imports = [];
const messages = [];
// The next import of the compiler fails, as a network error would.
let failCompiler = false;

globalThis.importScripts = (asset) => {
  imports.push(asset);
  if (asset === "stanli.js") {
    globalThis.createStanli = () => Promise.resolve({});
    return;
  }
  if (asset === "stanli-compiler.js") {
    if (failCompiler) {
      failCompiler = false;
      throw new Error("NetworkError: stanli-compiler.js failed to load");
    }
    Object.assign(globalThis, require(compilerPath));
    return;
  }
  throw new Error("unexpected importScripts asset: " + asset);
};
globalThis.postMessage = (message) => messages.push(message);
// DedicatedWorkerGlobalScope provides this binding before the worker script
// runs. Define the corresponding Node global for the harness.
globalThis.onmessage = null;

require(workerPath);

const code = fs.readFileSync(
    path.join(__dirname, "fixtures", "es.stan"), "utf8");

const fastCode = `
data { int<lower=0> N; vector[N] x; vector[N] y; }
parameters { real a; real b; real<lower=0> sigma; }
model { y ~ normal(a + b * x, sigma); }`;

const warningCode =
    "parameters { real x; } model { if (0 < x < 1) target += 0; }";

async function result(request) {
  const before = messages.length;
  await globalThis.onmessage({data: request});
  const results = messages.slice(before).filter((m) => m.done || m.error);
  if (results.length !== 1)
    throw new Error("expected one reply, got " + JSON.stringify(results));
  return results[0];
}

async function reply(request) {
  const r = await result(request);
  if (r.error) throw new Error(r.error);
  return r.done;
}

(async () => {
  // A compiler that failed to load says so in the error reply, and the
  // next request loads it again.
  failCompiler = true;
  const failed = await result({cmd: "preload", stanc: true});
  if (!failed.error || failed.stanc !== false)
    throw new Error("a failed compiler load replied " +
                    JSON.stringify(failed));
  const plain = await reply({cmd: "compile", code});
  if (typeof plain.mir !== "string" || !plain.mir.startsWith("STANLI6:"))
    throw new Error("worker did not return portable MIR");
  if (JSON.stringify(imports) !==
      JSON.stringify(["stanli.js", "stanli-compiler.js",
                      "stanli-compiler.js"]))
    throw new Error("unexpected import order: " + JSON.stringify(imports));
  // A compile error comes from a loaded compiler.
  const bad = await result({cmd: "compile", code: "model { x ~ ; }"});
  if (!bad.error || bad.stanc !== true)
    throw new Error("a compile error replied " + JSON.stringify(bad));
  if (!Array.isArray(plain.warnings) || plain.warnings.length !== 0)
    throw new Error("a small clean model reported compiler messages: " +
                    JSON.stringify(plain.warnings));

  const warned = await reply({cmd: "compile", code: warningCode});
  if (warned.warnings.length !== 1 ||
      !warned.warnings[0].includes("chained comparison"))
    throw new Error("unexpected warnings: " + JSON.stringify(warned.warnings));

  // Default compile uses stanli_compile_model (model_only: true), which
  // prunes helper UDFs unreachable from the model; modelOnly: false keeps
  // them via stanli_compile.
  const udfCode = `
functions {
  real unreachable_helper_udf(real x) { return x + 42.0; }
}
parameters { real mu; }
model { mu ~ normal(0, 1); }`;
  const pruned = await reply({cmd: "compile", code: udfCode});
  const kept = await reply({cmd: "compile", code: udfCode, modelOnly: false});
  const decodeMir = (mir) => Buffer.from(mir.slice("STANLI6:".length), "base64")
      .toString("latin1");
  if (decodeMir(pruned.mir).includes("unreachable_helper_udf"))
    throw new Error("default compile kept unreachable helper UDF");
  if (!decodeMir(kept.mir).includes("unreachable_helper_udf"))
    throw new Error("modelOnly: false dropped unreachable helper UDF");
  // Also verify exact parity with the underlying compiler exports.
  const directModel = globalThis.stanli_compile_model("embedded_model", udfCode);
  const directFull = globalThis.stanli_compile("embedded_model", udfCode);
  if (pruned.mir !== String(directModel.result))
    throw new Error("default compile did not match stanli_compile_model()");
  if (kept.mir !== String(directFull.result))
    throw new Error("modelOnly: false did not match stanli_compile()");

  console.log("test_worker_compiler OK");
})().catch((error) => {
  console.error("FAIL " + String(error && error.stack || error));
  process.exit(1);
});
