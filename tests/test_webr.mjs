// The webR runtime artifact loads into webR and resolves the C API.
//
// This is the ABI question the emsdk pin exists to answer: a side module
// built against the wrong Emscripten fails right here, in dyn.load. The
// full R-package flow (r-universe bridge, log_prob_grad, sampling) was
// verified by hand against webR 0.6.0 when this landed; this test keeps
// the load-and-resolve half, which needs nothing beyond the npm webr
// package.
//
// When the bundled compiler is supplied, load that exact tracked artifact
// through webR's host-JavaScript bridge and exercise its portable result too.
// The same run checks the WebAssembly JIT inside webR: eight schools must
// compile to a module that shares webR's memory, run it, and give the
// interpreter's gradient bit for bit; with WebAssembly compilation blocked
// it must fall back to the interpreter and give the same bits.
//
// Usage: node tests/test_webr.mjs build-wasm-side/libstanli.so \
//          r/inst/js/stanc.js
// The compiler-only mode runs the same R helper checks on pull requests
// without building a side module:
//   node tests/test_webr.mjs --compiler-only r/inst/js/stanc.js
import { WebR } from 'webr';
import fs from 'node:fs';
import { createRequire } from 'node:module';

const soPath = process.argv[2];
const compilerPath = process.argv[3];
const compilerOnly = soPath === '--compiler-only';
if (!soPath || (compilerOnly && !compilerPath)) {
  console.error(
      'usage: node tests/test_webr.mjs <libstanli.so> [stanli-compiler.js]\n' +
      '   or: node tests/test_webr.mjs --compiler-only <stanli-compiler.js>');
  process.exit(2);
}

const webR = new WebR();
await webR.init();
const arch = (await (await webR.evalR('R.version$arch')).toJs()).values[0];
if (arch !== 'wasm32') {
  console.error(`FAIL unexpected webR arch ${arch}`);
  process.exit(1);
}

if (!compilerOnly) {
  await webR.FS.writeFile('/tmp/libstanli.so',
                          new Uint8Array(fs.readFileSync(soPath)));

  // The symbols the R bridge dlsyms, stanli_abi_version first: it is the
  // handshake, and the one a hand-kept export list forgot once already.
  const res = await webR.evalR(`
    dyn.load('/tmp/libstanli.so')
    syms <- c('stanli_abi_version', 'stanli_model_new_with_opts',
              'stanli_exact_lp', 'stanli_grad', 'stanli_hessian',
              'stanli_sample_multi_metric',
              'stanli_sample_opts_check', 'stanli_resume_size',
              'stanli_optimize', 'stanli_diagnose_text', 'stanli_wa_row',
              'stanli_model_whiten', 'stanli_model_whiten_lowrank',
              'stanli_laplace_whiten_opts_init', 'stanli_laplace_whiten',
              'stanli_whitening_get_report', 'stanli_whitening_get_spec',
              'stanli_whitening_get_theta', 'stanli_whitening_outer_message',
              'stanli_whitening_n_warnings', 'stanli_whitening_warning',
              'stanli_whitening_free',
              'stanli_variable_n_annotations', 'stanli_variable_annotation',
              'stanli_n_param_blocks', 'stanli_param_block_name',
              'stanli_param_block_size')
    syms[!vapply(syms, is.loaded, logical(1))]
  `);
  const missing = (await res.toJs()).values;
  if (missing.length > 0) {
    console.error('FAIL symbols missing from the side module:', missing.join(' '));
    process.exit(1);
  }
}

if (compilerPath) {
  await webR.FS.writeFile(
      '/tmp/stanli-compiler.js',
      new Uint8Array(fs.readFileSync(compilerPath)));
  await webR.FS.writeFile(
      '/tmp/stanli-stanc.R',
      new Uint8Array(fs.readFileSync('r/R/stanc.R')));
  await webR.FS.writeFile(
      '/tmp/stanli.R',
      new Uint8Array(fs.readFileSync('r/R/stanli.R')));
  await webR.FS.writeFile(
      '/tmp/portable-unicode.stan',
      new Uint8Array(fs.readFileSync('tests/compiler/portable_unicode.stan')));
  await webR.FS.writeFile(
      '/tmp/portable-bad.stan',
      new TextEncoder().encode('parameters { real x } model {}'));

  // Source the package's actual helper and point this webR session at the
  // bundled artifact. Source and MIR still cross through the shared
  // filesystem, avoiding evalR() marshalling for a multi-megabyte document.
  const bundled = await webR.evalR(String.raw`
    eval_js <- get0("eval_js", envir = asNamespace("webr"))
    if (!is.function(eval_js)) stop("webR has no eval_js host bridge")
    source("/tmp/stanli-stanc.R", local = .GlobalEnv)
    source("/tmp/stanli.R", local = .GlobalEnv)
    stanc_js_path <- function() "/tmp/stanli-compiler.js"

    # A browser worker has no Node process global. The npm webR harness runs
    # its worker under Node, where js_of_ocaml would otherwise select a
    # CommonJS filesystem and call an unavailable require(). Mask that test
    # runner detail while the helper evaluates the exact browser artifact.
    eval_js('globalThis.__stanli_test_process = {
      present: Object.prototype.hasOwnProperty.call(globalThis, "process"),
      value: globalThis.process
    }; globalThis.process = undefined; "ok"')
    restore_process <- function() eval_js(
      'if (globalThis.__stanli_test_process.present) {
         globalThis.process = globalThis.__stanli_test_process.value;
       } else {
         delete globalThis.process;
       }
       delete globalThis.__stanli_test_process;
       "ok"')

    statuses <- tryCatch({
      unicode_source <- read_compiler_output("/tmp/portable-unicode.stan")
      mir <- mir_from_webr(eval_js, unicode_source, "webr_bundled")
      write_utf8_file("/tmp/portable-bundled.mir", mir)
      unicode_ok <- eval_js('(() => {
        const mir = Module.FS.readFile("/tmp/portable-bundled.mir",
                                       {encoding: "utf8"});
        if (!mir.startsWith("STANLI6:"))
          return "FAIL missing portable envelope";
        const payload = Uint8Array.from(atob(mir.slice(8)),
                                        c => c.charCodeAt(0));
        const needle = new TextEncoder().encode("π ☃ é 👋");
        for (let i = 0; i + needle.length <= payload.length; ++i) {
          let equal = true;
          for (let j = 0; j < needle.length; ++j)
            equal = equal && payload[i + j] === needle[j];
          if (equal) return "ok";
        }
        return "FAIL UTF-8 changed";
      })()')
      good <- if (!startsWith(mir, "STANLI6:")) {
        "FAIL missing portable envelope"
      } else {
        unicode_ok
      }

      # Exercise the actual webR filesystem and eval_js bridge for nested
      # includes, including spaces and Unicode in directories and filenames.
      include_dir <- tempfile("stanli includes π ")
      dir.create(include_dir)
      dir.create(file.path(include_dir, "nested"))
      write_utf8_file(file.path(include_dir, "priors.stan"),
                      '#include "nested/prior π.stan"\n')
      write_utf8_file(file.path(include_dir, "nested", "prior π.stan"),
                      "x ~ normal(0, 1);\n")
      include_source <- paste0("parameters { real x; }\nmodel {\n",
                                "#include priors.stan\n}\n")
      check_includes <- function(prefix) {
        included_mir <- mir_from_webr(eval_js, include_source, "webr_includes",
                                      include_paths = include_dir)
        if (!startsWith(included_mir, prefix))
          return("FAIL nested includes produced no MIR")
        missing_message <- tryCatch({
          mir_from_webr(eval_js, "#include absent.stan\n", "webr_missing",
                         include_paths = include_dir)
          "FAIL missing include compiled"
        }, error = function(e) conditionMessage(e))
        if (!grepl("absent.stan", missing_message, fixed = TRUE))
          return("FAIL missing include lost its filename")
        "ok"
      }
      portable_includes <- check_includes("STANLI6:")

      instrumented <- eval_js('(() => {
        const portable = globalThis.stanli_compile;
        if (typeof portable !== "function")
          return "FAIL compiler export missing";
        globalThis.__stanli_helper_calls = {portable: 0, warnings: 0};
        globalThis.stanli_compile = function() {
          globalThis.__stanli_helper_calls.portable += 1;
          const r = portable.apply(this, arguments);
          globalThis.__stanli_helper_calls.warnings = r.warnings
            ? r.warnings.length : 0;
          return r;
        };
        return "ok";
      })()')

      warning_source <- paste(
        "parameters { real x; }",
        "model { if (0 < x < 1) target += 0; }")
      warning_mir <- mir_from_webr(eval_js, warning_source, "webr_warning")
      warning_calls <- eval_js(
        'JSON.stringify(globalThis.__stanli_helper_calls)')
      warning_ok <- if (!startsWith(warning_mir, "STANLI6:")) {
        "FAIL warning source produced no portable MIR"
      } else if (!grepl('"warnings":[1-9]', warning_calls)) {
        "FAIL portable warning was not observed"
      } else {
        "ok"
      }

      bad_source <- read_compiler_output("/tmp/portable-bad.stan")
      bad_message <- tryCatch({
        mir_from_webr(eval_js, bad_source, "webr_bad")
        "FAIL malformed source produced a document"
      }, error = function(e) conditionMessage(e))
      final_calls <- eval_js('JSON.stringify(globalThis.__stanli_helper_calls)')
      bad <- if (!grepl("stanli_compile", bad_message, fixed = TRUE)) {
        "FAIL portable error was not reported"
      } else if (!grepl('"portable":2', final_calls, fixed = TRUE)) {
        "FAIL portable error was retried"
      } else {
        "ok"
      }
      c(good, portable_includes, instrumented, warning_ok, bad)
    }, finally = restore_process())
    statuses
  `);
  const statuses = (await bundled.toJs()).values;
  const failure = statuses.find((status) => status !== 'ok');
  if (failure) {
    console.error(failure);
    process.exit(1);
  }
}

// The WebAssembly JIT inside webR. The C API is called from the worker's
// JavaScript: R gives each function's pointer, which is its index in the
// function table that webR shares with every side module.
if (!compilerOnly && compilerPath) {
  const compiler = createRequire(import.meta.url)(fs.realpathSync(compilerPath));
  const compile = (compiler && compiler.stanli_compile) || globalThis.stanli_compile;
  const compiled = compile('es', fs.readFileSync('tests/fixtures/es.stan', 'utf8'));
  if (compiled.errors) {
    console.error('FAIL compile es.stan:', Array.from(compiled.errors).join('\n'));
    process.exit(1);
  }
  await webR.FS.writeFile('/tmp/jit.mir',
                          new TextEncoder().encode(String(compiled.result)));
  await webR.FS.writeFile(
      '/tmp/jit.json',
      new Uint8Array(fs.readFileSync('tests/fixtures/eight_schools.json')));
  await webR.flush();
  const runs = await webR.evalR(String.raw`
    eval_js <- get0("eval_js", envir = asNamespace("webr"))
    fn_ptr <- function(name) {
      s <- capture.output(print(getNativeSymbolInfo(name)$address))[1]
      strtoi(sub("^<pointer: 0x([0-9a-fA-F]+)>$", "\\1", s), 16L)
    }
    eval_js(sprintf('globalThis.__stanli_fns = {
      model_new: %d, n: %d, grad: %d, free: %d}; "ok"',
      fn_ptr("stanli_model_new_with_opts"), fn_ptr("stanli_n_unconstrained"),
      fn_ptr("stanli_grad"), fn_ptr("stanli_model_free")))
    # Three gradients of eight schools at a fixed point. "blocked" makes
    # WebAssembly.Module throw, as a Content-Security-Policy would.
    eval_js('globalThis.__stanli_grad = (blocked) => {
      const f = globalThis.__stanli_fns, call = (p) => wasmTable.get(p);
      const cstr = (s) => {
        const b = new TextEncoder().encode(s), p = Module._malloc(b.length + 1);
        const h = new Uint8Array(wasmMemory.buffer);
        h.set(b, p);
        h[p + b.length] = 0;
        return p;
      };
      const RealModule = WebAssembly.Module;
      let modules = 0;
      Module.onStanliJitModule = () => { modules += 1; };
      if (blocked) WebAssembly.Module = function() { throw new Error("blocked"); };
      try {
        const mir = cstr(Module.FS.readFile("/tmp/jit.mir", {encoding: "utf8"}));
        const data = cstr(Module.FS.readFile("/tmp/jit.json", {encoding: "utf8"}));
        const err = Module._malloc(4096);
        const m = call(f.model_new)(mir, data, 0, err, 4096);
        if (!m) return JSON.stringify({error: "model_new: " + UTF8ToString(err)});
        const n = Number(call(f.n)(m));
        const q = Module._malloc(8 * n), lp = Module._malloc(8);
        const g = Module._malloc(8 * n);
        for (let i = 0; i < n; ++i)
          new Float64Array(wasmMemory.buffer)[q / 8 + i] = 0.1 * (i + 1);
        let rc = 0;
        for (let k = 0; k < 3; ++k) rc |= call(f.grad)(m, q, lp, g);
        const v = new Float64Array(wasmMemory.buffer);
        const out = {rc, modules, lp: v[lp / 8],
                     grad: Array.from(v.subarray(g / 8, g / 8 + n))};
        call(f.free)(m);
        for (const p of [mir, data, err, q, lp, g]) Module._free(p);
        return JSON.stringify(out);
      } finally {
        WebAssembly.Module = RealModule;
        delete Module.onStanliJitModule;
      }
    }; "ok"')
    Sys.setenv(STANLI_DISABLE_JIT = "1")
    interp <- eval_js("globalThis.__stanli_grad(false)")
    Sys.unsetenv("STANLI_DISABLE_JIT")
    Sys.setenv(STANLI_JIT_FORCE = "1", STANLI_JIT_SYNC = "1",
               STANLI_JIT_STATS = "1")
    jit <- eval_js("globalThis.__stanli_grad(false)")
    blocked <- eval_js("globalThis.__stanli_grad(true)")
    Sys.unsetenv(c("STANLI_JIT_FORCE", "STANLI_JIT_SYNC", "STANLI_JIT_STATS"))
    c(interp, jit, blocked)
  `);
  const [interp, jit, blocked] =
      (await runs.toJs()).values.map((v) => JSON.parse(v));
  const stats = (await webR.flush())
      .filter((m) => m.type === 'stderr' && m.data.startsWith('stanli_jit:'))
      .map((m) => m.data);
  const same = (a, b) => Object.is(a.lp, b.lp) && a.grad.length === b.grad.length &&
      a.grad.every((x, i) => Object.is(x, b.grad[i]));
  const fail = (why) => {
    console.error('FAIL webR JIT: ' + why);
    console.error(JSON.stringify({interp, jit, blocked, stats}, null, 1));
    process.exit(1);
  };
  for (const run of [interp, jit, blocked]) {
    if (run.error) fail(run.error);
    if (run.rc !== 0 || !Number.isFinite(run.lp)) fail('gradient failed');
  }
  if (interp.modules !== 0) fail('STANLI_DISABLE_JIT still emitted a module');
  if (jit.modules < 1) fail('no module was emitted');
  if (!stats.some((l) => / compiled ops=/.test(l))) fail('nothing compiled');
  if (!stats.some((l) => / ran wasm /.test(l))) fail('compiled code never ran');
  if (!stats.some((l) => / fallback=wasm_compile_disabled/.test(l)))
    fail('blocked WebAssembly did not fall back to the interpreter');
  if (!same(interp, jit)) fail('JIT gradient differs from the interpreter');
  if (!same(interp, blocked)) fail('fallback gradient differs');
  console.log('webr JIT OK: ' +
              stats.filter((l) => / ran wasm /.test(l)).join('; '));
}

console.log(compilerOnly
  ? 'webr compiler helper OK: includes, warnings and the O1 notice resolve'
  : compilerPath
  ? 'webr load OK: runtime symbols, R portable helper and WebAssembly JIT'
  : 'webr load OK: side module loads and the bridge symbols resolve');
process.exit(0);
