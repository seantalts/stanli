// Cross-toolchain contract for the stanli-owned compiler: native OCaml and
// js_of_ocaml must emit exactly the same canonical bytes.
//
//   node tests/test_portable_stancjs.cjs \
//     path/to/stanli-compiler.js path/to/stanli_compiler_cli.exe
"use strict";
const { execFileSync, spawnSync } = require("child_process");
const fs = require("fs");
const os = require("os");
const path = require("path");
const vm = require("vm");
const zlib = require("zlib");

const repo = path.resolve(__dirname, "..");
const compilerPath = path.resolve(process.argv[2]);
const nativePath = path.resolve(process.argv[3]);

function fail(message) {
  console.error("FAIL " + message);
  process.exit(1);
}

function portablePayload(encoded, name) {
  if (!encoded.startsWith("STANLI6:"))
    fail(name + ": missing compact portable-MIR envelope");
  const text = encoded.slice(8);
  const payload = Buffer.from(text, "base64");
  if (payload.toString("base64") !== text)
    fail(name + ": non-canonical base64 payload");
  return payload;
}

const exported = require(compilerPath);
const compile =
    (exported && exported.stanli_compile) || globalThis.stanli_compile;
const compileModel =
    (exported && exported.stanli_compile_model) || globalThis.stanli_compile_model;
if (typeof compile !== "function") fail("no stanli_compile() export");
if (typeof compileModel !== "function") fail("no stanli_compile_model() export");
if (/%%(?:NAME|VERSION)%%/.test(fs.readFileSync(compilerPath, "utf8")))
  fail("stanli compiler has unsubstituted version metadata");

// Reject post-ES2018 syntax (outside string literals/comments) and unguarded
// Object.hasOwn so older V8 runtimes execute the bundle without fallback.
{
  const src = fs.readFileSync(compilerPath, "utf8");
  let code = "";
  for (let i = 0; i < src.length; ) {
    const ch = src[i];
    const nxt = src[i + 1] || "";
    if (ch === "/" && nxt === "/") {
      i += 2;
      while (i < src.length && src[i] !== "\n") ++i;
      code += " ";
    } else if (ch === "/" && nxt === "*") {
      const end = src.indexOf("*/", i + 2);
      i = end === -1 ? src.length : end + 2;
      code += " ";
    } else if (ch === "'" || ch === '"' || ch === "`") {
      const q = ch;
      ++i;
      while (i < src.length) {
        if (src[i] === "\\") { i += 2; continue; }
        if (src[i] === q) { ++i; break; }
        ++i;
      }
      code += '""';
    } else {
      code += ch;
      ++i;
    }
  }
  const checks = [
    ["optional chaining (?.)", /\?\.(?!\d)/],
    ["logical OR assignment (||=)", /\|\|=/],
    ["logical AND assignment (&&=)", /&&=/],
    ["nullish assignment (??=)", /\?\?=/],
    ["nullish coalescing (??)", /\?\?/],
    ["optional catch binding (catch {})", /\bcatch\s*\{/],
    ["static class field (static x =)", /\bstatic\s+[A-Za-z_$][A-Za-z0-9_$]*\s*=/],
  ];
  for (const [label, re] of checks) {
    const m = re.exec(code);
    if (m) fail("ES2018 compat violation (" + label + ") at " + m.index);
  }
  const hasOwnGuard = "if(!Object.hasOwn)Object.hasOwn=";
  const guardPos = src.indexOf(hasOwnGuard);
  const firstUse = src.indexOf("Object.hasOwn");
  if (firstUse !== -1 && (guardPos === -1 || guardPos > firstUse))
    fail("unguarded Object.hasOwn in " + compilerPath);
}

// importScripts executes a classic script with no CommonJS module. Evaluate
// the generated artifact under those conditions as well as through require().
const classic = {console};
vm.createContext(classic);
vm.runInContext(fs.readFileSync(compilerPath, "utf8"), classic, {
  filename: compilerPath,
});
if (typeof classic.stanli_compile !== "function")
  fail("classic-script compiler did not export stanli_compile");
const classicResult = classic.stanli_compile(
    "embedded_model", "parameters { real x; } model { x ~ std_normal(); }");
if (classicResult.errors ||
    !String(classicResult.result).startsWith("STANLI6:"))
  fail("classic-script portable compilation failed");

const models = [
  ["ordinary", "tests/fixtures/es.stan"],
  ["stan240-functions", "tests/fixtures/stan240_functions.stan"],
  ["stan240-containers", "tests/fixtures/stan240_containers.stan"],
  ["stan240-glm", "tests/fixtures/stan240_glm.stan"],
  ["nested-udf", "tests/fixtures/view_udf_local_data_branch.stan"],
  ["repeated-scalar-argument", "tests/compiler/portable_repeated_scalar_argument.stan"],
  ["loop-control", "tests/fixtures/paramcond_break.stan"],
  ["vectorized-loop", "tests/compiler/portable_vectorize_loop.stan"],
  ["full-span-assignment",
    "tests/compiler/portable_full_span_assignment.stan"],
  ["same-lane-density-loop",
    "tests/compiler/portable_same_lane_density_loop.stan"],
  ["mother", "tests/stanc3_good/overrides/mother.stan"],
  ["tuples", "tests/regressions/tuple_coef_cont.stan"],
  ["tuple-decompositions", "tests/regressions/tuple_decompositions.stan"],
  ["folded-float", "tests/compiler/portable_folded_float.stan"],
  ["int32-overflow", "tests/compiler/portable_int32_overflow.stan"],
  ["unicode", "tests/compiler/portable_unicode.stan"],
  ["annotations", "tests/compiler/portable_annotations.stan"],
  ["include", "tests/compiler/portable_include.stan", {
    "portable_include_functions.stan": fs.readFileSync(
        path.join(repo, "tests/compiler/portable_include_functions.stan"),
        "utf8"),
  }],
];
const measurements = [];

for (const [name, relative, includes] of models) {
  const model = path.join(repo, relative);
  const code = fs.readFileSync(model, "utf8");
  const native = execFileSync(nativePath, [model], {
    maxBuffer: 1 << 28,
  });
  const js = compile("embedded_model", code, includes);
  const nativeModel = execFileSync(nativePath, ["--model-only", model], {
    maxBuffer: 1 << 28,
  });
  const jsModel = compileModel("embedded_model", code, includes);
  if (jsModel.errors || !Buffer.from(String(jsModel.result)).equals(nativeModel))
    fail(name + ": model-only native/JS bytes differ");
  if (js.errors) fail(name + ": " + Array.from(js.errors).join("\n"));
  const encoded = String(js.result);
  const payload = portablePayload(encoded, name);
  if (encoded.endsWith("\n") || encoded.endsWith("\r"))
    fail(name + ": trailing newline");
  if (name === "folded-float" &&
      (!payload.includes(Buffer.from("9a9999999999b93f", "hex")) ||
       !payload.includes(Buffer.from("9a9999999999c93f", "hex")) ||
       !payload.includes(Buffer.from("Plus__", "utf8"))))
    fail(name + ": source floating-point addition was not preserved");
  if (name === "annotations" &&
      !payload.includes(Buffer.from("06000000" + Buffer.from("latent").toString("hex"), "hex")))
    fail(name + ": the @latent annotation was not preserved");
  if (name === "int32-overflow" &&
      (!payload.includes(Buffer.from("Times__", "utf8")) ||
       !payload.includes(Buffer.from("IntDivide__", "utf8"))))
    fail(name + ": checked integer folding policy changed");
  const jsBytes = Buffer.from(encoded, "utf8");
  if (!jsBytes.equals(native)) {
    const length = Math.min(jsBytes.length, native.length);
    let at = 0;
    while (at < length && jsBytes[at] === native[at]) ++at;
    fail(name + ": native/JS bytes differ at byte " + at);
  }
  const repeated = compile("embedded_model", code, includes);
  if (repeated.errors || String(repeated.result) !== encoded)
    fail(name + ": repeated JS compilation changed bytes");
  if (typeof classic.btoa === "undefined") {
    const noBtoa = classic.stanli_compile("embedded_model", code, includes);
    if (noBtoa.errors || String(noBtoa.result) !== encoded)
      fail(name + ": no-btoa fallback bytes differ from native/btoa");
  }
  measurements.push({
    model: name,
    portable_bytes: Buffer.byteLength(encoded),
    portable_gzip_bytes: zlib.gzipSync(encoded).length,
  });
}

// The native CLI's --messages-json and the JavaScript result carry the same
// warnings.
function nativeMessages(code) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "stanli-messages-"));
  try {
    const source = path.join(root, "model.stan");
    const messages = path.join(root, "messages.json");
    fs.writeFileSync(source, code);
    const run = spawnSync(nativePath, ["--messages-json", messages, source],
                          {encoding: "utf8", maxBuffer: 1 << 28});
    // A Windows build writes stderr in text mode, with CRLF line ends.
    return {status: run.status, stderr: run.stderr.replace(/\r\n/g, "\n"),
            messages: JSON.parse(fs.readFileSync(messages, "utf8"))};
  } finally {
    fs.rmSync(root, {recursive: true, force: true});
  }
}

const trimmed = (list) => Array.from(list, (w) => String(w).trimEnd());

const warningCode =
    "parameters { real x; } model { if (0 < x < 1) target += 0; }";
const portableWarning = compile("embedded_model", warningCode);
const nativeWarning = nativeMessages(warningCode);
if (portableWarning.errors || nativeWarning.status !== 0 ||
    portableWarning.warnings.length !== 1 ||
    JSON.stringify(trimmed(portableWarning.warnings)) !==
        JSON.stringify(nativeWarning.messages.warnings))
  fail("JavaScript and native warnings differ: " +
       JSON.stringify([Array.from(portableWarning.warnings),
                       nativeWarning.messages]));

const latentCode = "parameters { @latent vector[3] a; real mu; }\n" +
    "model { a ~ normal(mu, 1); }\n";
const latent = compile("embedded_model", latentCode);
const nativeLatent = nativeMessages(latentCode);
if (latent.errors || latent.warnings.length !== 0 ||
    nativeLatent.status !== 0 || nativeLatent.messages.warnings.length !== 0)
  fail("@latent warns: " + JSON.stringify([Array.from(latent.warnings),
                                           nativeLatent.messages]));

const unknownCode = latentCode.replace("real mu;", "@foo real mu;");
const unknown = compile("embedded_model", unknownCode);
const nativeUnknown = nativeMessages(unknownCode);
if (unknown.errors || unknown.warnings.length !== 1 ||
    !String(unknown.warnings[0]).includes("Unknown annotation '@foo'") ||
    JSON.stringify(trimmed(unknown.warnings)) !==
        JSON.stringify(nativeUnknown.messages.warnings))
  fail("@foo warnings differ: " + JSON.stringify([Array.from(unknown.warnings),
                                                  nativeUnknown.messages]));

const badCode = "parameters { real x } model {} ";
const bad = compile("embedded_model", badCode);
if (!bad.errors || bad.result !== undefined)
  fail("malformed Stan did not return an error-only object");
const nativeBad = nativeMessages(badCode);
if (nativeBad.status === 0 ||
    String(bad.errors[1]).trimEnd() !== nativeBad.stderr.trimEnd() ||
    !String(bad.errors[1]).includes(badCode.trim()))
  fail("JavaScript and native frontend diagnostics differ");

// A filename that is not a string is converted with String(), as in stanc.js,
// and the error still starts with its heading. Undefined and null print no
// filename.
const named = compile("embedded_model", badCode, undefined, "model.stan");
if (!String(named.errors[1]).includes("model.stan:1:"))
  fail("string filename not printed: " + String(named.errors[1]));
const numbered = compile("embedded_model", badCode, undefined, 42);
if (!numbered.errors || numbered.result !== undefined ||
    String(numbered.errors[1]) !==
        String(named.errors[1]).replace("model.stan:1:", "42:1:"))
  fail("numeric filename was not printed as \"42\": " +
       String(numbered.errors && numbered.errors[1]));
for (const missing of [undefined, null]) {
  const unnamed = compile("embedded_model", badCode, undefined, missing);
  if (String(unnamed.errors[1]) !== String(bad.errors[1]))
    fail(String(missing) + " filename changed the error: " +
         String(unnamed.errors[1]));
}

// Callback resolver: transitive #includes are resolved lazily and memoized so
// each unique filename is fetched once per compile (including diagnostics).
{
  const files = {
    "a.stan": "#include b.stan\n",
    "b.stan": "functions { real add_one(real x) { return x + 1; } }\n",
  };
  const calls = [];
  const code = "#include a.stan\nparameters { real y; }\n" +
      "model { y ~ normal(add_one(0), 1); }\n";
  const resolved = compile("embedded_model", code, (name) => {
    calls.push(name);
    return Object.prototype.hasOwnProperty.call(files, name) ? files[name] : null;
  });
  const mapped = compile("embedded_model", code, files);
  if (resolved.errors || mapped.errors)
    fail("resolver transitive include compile failed: " +
         JSON.stringify([resolved.errors, mapped.errors]));
  if (String(resolved.result) !== String(mapped.result))
    fail("resolver and static-map include outputs differ");
  if (JSON.stringify(calls) !== JSON.stringify(["a.stan", "b.stan"]))
    fail("resolver calls mismatch: " + JSON.stringify(calls));

  // Duplicate .stanfunctions include: still fetched only once.
  const dupCalls = [];
  const dupFiles = {
    "helper.stanfunctions": "real helper_fn(real x) { return x; }\n",
  };
  const dupCode = "functions {\n#include helper.stanfunctions\n#include helper.stanfunctions\n}\n" +
      "parameters { real y; }\nmodel { y ~ normal(helper_fn(0), 1); }\n";
  const dupRes = compile("embedded_model", dupCode, (name) => {
    dupCalls.push(name);
    return dupFiles[name] || null;
  });
  if (dupRes.errors || JSON.stringify(dupCalls) !== JSON.stringify(["helper.stanfunctions"]))
    fail("resolver duplicate include failed or re-fetched: " +
         JSON.stringify([dupCalls, dupRes.errors]));

  // Error inside a resolved include: diagnostic prints context without
  // re-calling the resolver.
  const errCalls = [];
  const errCode = "#include bad_inc.stan\nparameters { real y; }\nmodel { y ~ std_normal(); }\n";
  const errRes = compile("embedded_model", errCode, (name) => {
    errCalls.push(name);
    return name === "bad_inc.stan" ? "functions { real f(real x) { return x } }\n" : null;
  });
  if (!errRes.errors || errRes.missingInclude !== undefined ||
      !String(errRes.errors[1]).includes("return x }") ||
      JSON.stringify(errCalls) !== JSON.stringify(["bad_inc.stan"]))
    fail("resolved include syntax error handling failed: " +
         JSON.stringify([errCalls, errRes.missingInclude, errRes.errors]));

  // Missing include sets structured missingInclude in both static and resolver modes.
  const missCode = "#include missing_file.stan\nparameters { real y; }\nmodel { y ~ std_normal(); }\n";
  const missStatic = compile("embedded_model", missCode, {});
  const missResolver = compile("embedded_model", missCode, () => null);
  if (!missStatic.errors || String(missStatic.missingInclude) !== "missing_file.stan")
    fail("static missing include missingInclude mismatch: " +
         JSON.stringify([missStatic.missingInclude, missStatic.errors]));
  if (!missResolver.errors || String(missResolver.missingInclude) !== "missing_file.stan")
    fail("resolver missing include missingInclude mismatch: " +
         JSON.stringify([missResolver.missingInclude, missResolver.errors]));

  // Syntax error before a later #include reports the syntax error without
  // resolving the later include.
  const earlyCalls = [];
  const earlyCode = "parameters { real y }\n#include never_used.stan\nmodel {}\n";
  const earlyRes = compile("embedded_model", earlyCode, (name) => {
    earlyCalls.push(name);
    return null;
  });
  if (!earlyRes.errors || earlyRes.missingInclude !== undefined || earlyCalls.length !== 0)
    fail("syntax error before #include mishandled: " +
         JSON.stringify([earlyCalls, earlyRes.missingInclude, earlyRes.errors]));
}

// Newly exposed RNG signatures compile identically on native and JS.
{
  const rngCode =
      "data { int<lower=1> N; int<lower=1> K; matrix[N, K] X; row_vector[K] xr; " +
      "real alpha; vector[K] beta; vector[K] mu; array[2] vector[K] mus; " +
      "row_vector[K] mur; array[2] row_vector[K] murs; matrix[K, K] Omega; " +
      "matrix[N, K] M; matrix[N, N] U; matrix[K, K] V; }\n" +
      "generated quantities {\n" +
      "  array[N] int y1 = bernoulli_logit_glm_rng(X, alpha, beta);\n" +
      "  array[1] int y2 = bernoulli_logit_glm_rng(xr, alpha, beta);\n" +
      "  vector[K] m1 = multi_normal_prec_rng(mu, Omega);\n" +
      "  vector[K] m2 = multi_normal_prec_rng(mur, Omega);\n" +
      "  array[2] vector[K] m3 = multi_normal_prec_rng(mus, Omega);\n" +
      "  array[2] vector[K] m4 = multi_normal_prec_rng(murs, Omega);\n" +
      "  matrix[N, K] mn = matrix_normal_prec_rng(M, U, V);\n" +
      "}\n";
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "stanli-rng-sig-"));
  try {
    const model = path.join(root, "rng_sigs.stan");
    fs.writeFileSync(model, rngCode);
    const native = execFileSync(nativePath, [model], {maxBuffer: 1 << 28});
    const js = compile("embedded_model", rngCode);
    if (js.errors)
      fail("newly exposed RNG signatures failed in JS: " +
           Array.from(js.errors).join("\n"));
    if (!Buffer.from(String(js.result), "utf8").equals(native))
      fail("newly exposed RNG signatures native/JS bytes differ");
  } finally {
    fs.rmSync(root, {recursive: true, force: true});
  }
}

// Edge-case IEEE-754 float literals (-0.0, subnormal, max finite, NaN, +/-Inf)
// must encode identically across native OCaml, btoa JS, and no-btoa JS.
{
  const edgeCode =
      "parameters { real x; }\n" +
      "transformed parameters {\n" +
      "  real z = -0.0;\n" +
      "  real sub = 5e-324;\n" +
      "  real big = 1.7976931348623157e+308;\n" +
      "  real nn = not_a_number();\n" +
      "  real pi = positive_infinity();\n" +
      "  real ni = negative_infinity();\n" +
      "}\n" +
      "model { x ~ normal(z + sub + big * 0.0, 1); }\n";
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "stanli-edge-flt-"));
  try {
    const model = path.join(root, "edge_floats.stan");
    fs.writeFileSync(model, edgeCode);
    const native = execFileSync(nativePath, [model], {maxBuffer: 1 << 28});
    const js = compile("embedded_model", edgeCode);
    const noBtoa = classic.stanli_compile("embedded_model", edgeCode);
    if (js.errors || noBtoa.errors)
      fail("edge-case floats failed in JS: " +
           JSON.stringify([js.errors, noBtoa.errors]));
    if (!Buffer.from(String(js.result), "utf8").equals(native))
      fail("edge-case floats native/JS bytes differ");
    if (String(noBtoa.result) !== String(js.result))
      fail("edge-case floats btoa/no-btoa bytes differ");
  } finally {
    fs.rmSync(root, {recursive: true, force: true});
  }
}

console.log(JSON.stringify({portable_mir_measurements: measurements}, null, 2));
console.log("test_portable_stancjs OK");
