// stanli_check's contract, driven through the WASM build under Node:
//   OK <lp> <g0> <g1> ...   / COMPILE_FAIL ... / EVAL_FAIL ...
// EVAL_FAIL means evaluation threw; a nonfinite lp or gradient is a
// value and gets printed, exactly as stanli_check and ref_driver do.
// stanli's compiler runs natively (Node spawns a native stanli_check); the
// model compiles and evaluates inside stanli.wasm. This is what lets
// tools/verify_refs.py replay the corpus references against the browser
// build: tools/wasm_check.sh adapts the argv.
//
//   node tools/wasm_check.cjs model.stan data.json
//       [--point N | --points N,N,...] [--wa-values] [--columns]
//       [--mir PATH | --passes SPEC] [--status-json PATH]
//
// The flags mean what they mean to stanli_check (tools/stanli_check.cpp).
// --points compiles the model once and prints each point's lines after a
// `POINT k` line; every point starts from the same parameter vector and
// write_array RNG seed as a run of its own. --mir reads portable MIR from
// PATH instead of compiling model.stan; --passes goes to the native
// compiler. Any other flag is an error (exit 2), so that a caller never
// gets a default run in place of the one it asked for.
//
// --status-json writes the records tools/check_status.py describes, as far
// as the C ABI reaches: no has_propto (the C ABI does not say whether the
// MIR uses propto, so verify_refs.py does not try a constant lp offset on
// this driver), no write_array truncation reason, and every error kind is
// runtime_error.
"use strict";
const { execFileSync } = require("child_process");
const fs = require("fs");
const path = require("path");

// Same deterministic points as stanli_check.cpp / ref_driver.cpp.
const { evalPoint } = require("./check_protocol.cjs");

const repo = path.resolve(__dirname, "..");
const USAGE =
    "usage: wasm_check.cjs model.stan data.json " +
    "[--point N | --points N,N,...] [--wa-values] [--columns]\n" +
    "       [--mir PATH | --passes SPEC] [--status-json PATH]";

// A point index as stanli_check reads it: a nonnegative decimal integer
// that fits in a C++ int. Anything else is null, so that a huge index
// cannot round to a different point.
const INT_MAX = 2147483647;
function parseIndex(tok) {
  if (!/^[0-9]+$/.test(tok)) return null;
  const n = Number(tok);
  return Number.isSafeInteger(n) && n >= 0 && n <= INT_MAX ? n : null;
}

// parse_points in tools/check_protocol.hpp: comma-separated nonnegative
// integers, no empty entries.
function parsePoints(list) {
  const out = [];
  for (const tok of list.split(",")) {
    const n = parseIndex(tok);
    if (n === null) return null;
    out.push(n);
  }
  return out;
}

// The command line, or a string that says what is wrong with it.
function parseArgs(args) {
  const o = { point: 0, points: null, waValues: false, columns: false,
              statusPath: null, mir: null, passes: null };
  if (args.length < 2 || args[0].startsWith("--") || args[1].startsWith("--"))
    return "expected model.stan and data.json";
  o.model = args[0];
  o.dataFile = args[1];
  for (let i = 2; i < args.length; ++i) {
    const a = args[i];
    const value = () => (i + 1 < args.length ? args[++i] : null);
    if (a === "--wa-values") o.waValues = true;
    else if (a === "--columns") o.columns = true;
    else if (a === "--point") {
      const v = value();
      const n = v === null ? null : parseIndex(v);
      if (n === null) return "bad --point";
      o.point = n;
    } else if (a === "--points") {
      const v = value();
      o.points = v === null ? null : parsePoints(v);
      if (o.points === null) return "bad --points list";
    } else if (a === "--status-json" || a === "--mir" || a === "--passes") {
      const v = value();
      if (v === null) return a + " needs a value";
      if (a === "--status-json") o.statusPath = v;
      else if (a === "--mir") o.mir = v;
      else o.passes = v;
    } else {
      return "unknown argument " + a;
    }
  }
  if (o.mir !== null && o.passes !== null)
    return "--mir and --passes are mutually exclusive";
  return o;
}

// one_line in tools/check_protocol.hpp: trailing line breaks and spaces
// dropped, each inner line break replaced by " | ".
function oneLine(s) {
  return String(s).replace(/[\r\n ]+$/, "").replace(/\r\n|\n|\r/g, " | ");
}

// %.17g equivalent: shortest round-trip representation, which is what
// Number.prototype.toString gives for doubles. Match C++ lowercase nonfinite.
function fmt(x) {
  if (Number.isNaN(x)) return "nan";
  if (!Number.isFinite(x)) return x > 0 ? "inf" : "-inf";
  return String(x);
}

async function main(o) {
  if (o.statusPath) fs.writeFileSync(o.statusPath, "");
  const status = (record) => {
    if (o.statusPath)
      fs.appendFileSync(o.statusPath, JSON.stringify(record) + "\n");
  };
  // With --status-json, stdout is kept strictly for model print() output.
  // Without it, stanli_check prints a compile error's first line under
  // --point and the whole message on one line under --points.
  const compileFailed = (stage, message) => {
    status({ record: "compile", ok: false, stage, error: "runtime_error",
             message });
    if (o.statusPath) console.error(message);
    else console.log("COMPILE_FAIL " + (o.points
        ? oneLine(message) : String(message).split("\n")[0]));
    return 1;
  };

  // The MIR comes from --mir, or from stanli's compiler in a native build:
  // $STANLI_CHECK, or build/stanli_check.
  let mir;
  try {
    if (o.mir !== null) {
      try {
        mir = fs.readFileSync(o.mir, "utf8");
      } catch (e) {
        throw new Error("cannot read MIR file " + o.mir);
      }
      if (!mir) throw new Error("the MIR file is empty");
    } else {
      mir = execFileSync(
          process.env.STANLI_CHECK || path.join(repo, "build", "stanli_check"),
          ["--emit-mir", o.model,
           ...(o.passes !== null ? ["--passes", o.passes] : [])],
          { maxBuffer: 1 << 28, encoding: "utf8" });
      if (!mir) throw new Error("the Stan compiler exited without output");
    }
  } catch (e) {
    return compileFailed("stanc", String(e.message));
  }
  let data;
  try {
    data = fs.readFileSync(o.dataFile, "utf8");
  } catch (e) {
    return compileFailed("data", String(e.message));
  }

  // $STANLI_WASM_MODULE points the replay at another build tree, which is
  // how two wasm configurations get compared against the same references.
  const createStanli = require(process.env.STANLI_WASM_MODULE
      ? path.resolve(process.env.STANLI_WASM_MODULE)
      : path.join(repo, "build-wasm", "stanli.js"));
  // The module reads its own environment, not Node's: pass the STANLI_*
  // variables through, so that STANLI_JIT_FORCE=1 STANLI_JIT_SYNC=1 replays
  // the corpus on the WebAssembly JIT.
  const passEnv = (M) => {
    for (const [k, v] of Object.entries(process.env))
      if (k.startsWith("STANLI_") && k !== "STANLI_CHECK" &&
          k !== "STANLI_WASM_MODULE")
        M.ENV[k] = v;
  };
  const M = await createStanli({ preRun: [passEnv] });

  // Everything allocated below is released in the finally block.
  const owned = [];
  const alloc = (bytes) => {
    const p = M._malloc(Math.max(bytes, 8));
    owned.push(p);
    return p;
  };
  const errLen = 8192;
  let m = 0;
  try {
    const mirPtr = M.stringToNewUTF8(mir);
    owned.push(mirPtr);
    const dataPtr = M.stringToNewUTF8(data);
    owned.push(dataPtr);
    const errPtr = alloc(errLen);
    m = M._stanli_model_new_with_opts(mirPtr, dataPtr, 0, errPtr, errLen);
    if (!m) return compileFailed("model", M.UTF8ToString(errPtr));

    const note = M.UTF8ToString(M._stanli_warnings(m));
    if (note) console.error(note);
    const fallbacks = [];
    for (let i = 0; i < Number(M._stanli_n_interpreter_fallbacks(m)); ++i)
      fallbacks.push(
          M.UTF8ToString(M._stanli_interpreter_fallback(m, BigInt(i))));
    const nWa = Number(M._stanli_wa_n_columns(m));
    status({ record: "compile", ok: true, interpreter_fallbacks: fallbacks,
             write_array: nWa > 0
                 ? { section: "graph", columns: nWa, truncated: null }
                 : { section: "none" } });
    // Only --wa-values and --columns print the column names; a gradient-only
    // replay does not copy them.
    const names = [];
    if (o.waValues || o.columns)
      for (let i = 0; i < nWa; ++i)
        names.push(M.UTF8ToString(M._stanli_wa_column_name(m, BigInt(i))));

    // --columns: the CSV header the write_array graph would write.
    if (o.columns) {
      if (nWa <= 0) {
        console.log("NO_COLUMNS write_array has no columns");
        return 1;
      }
      console.log(names.join(","));
      return 0;
    }

    const n = Number(M._stanli_n_unconstrained(m));
    const qPtr = alloc(8 * n);
    const lpPtr = alloc(8);
    const gradPtr = alloc(8 * n);
    const evalErrPtr = alloc(errLen);
    const waPtr = nWa > 0 && o.waValues ? alloc(8 * nWa) : 0;

    // One point, recorded via the flushed JSONL status stream (and printed to
    // stdout only when --status-json is not given).
    const evalAt = (point) => {
      for (let i = 0; i < n; ++i) M.HEAPF64[qPtr / 8 + i] = evalPoint(i, point);
      if (M._stanli_grad_err(m, qPtr, lpPtr, gradPtr, evalErrPtr,
                             errLen) !== 0) {
        const message = M.UTF8ToString(evalErrPtr);
        if (!o.statusPath) console.log("EVAL_FAIL " + oneLine(message));
        status({ record: "point", point, ok: false, error: "runtime_error",
                 message });
        return 1;
      }
      // Nonfinite values are reported, not refused -- see the note in
      // tools/stanli_check.cpp. This driver has to keep the same contract
      // as that one or the WASM replay stops being the same oracle.
      const lp = M.HEAPF64[lpPtr / 8];
      let nBad = 0;
      const lpGrad = [fmt(lp)];
      for (let i = 0; i < n; ++i) {
        const g = M.HEAPF64[gradPtr / 8 + i];
        if (!Number.isFinite(g)) ++nBad;
        lpGrad.push(fmt(g));
      }
      if (!Number.isFinite(lp) || nBad > 0)
        console.error("wasm_check: nonfinite lp=" +
                      (Number.isFinite(lp) ? 0 : 1) + " gradients=" + nBad);
      const record = { record: "point", point, ok: true, lp_grad: lpGrad };
      // write_array runs only under --wa-values. stanli_check runs it at
      // every point for the status record, but in WASM that costs most of
      // a --no-wa corpus replay (264 s against 15 s), so the point records
      // of a run without --wa-values have no write_array entry.
      if (nWa > 0 && o.waValues) {
        // The same seed at every point, so a point of a --points run draws
        // what a --point run of its own draws.
        M._stanli_wa_seed(m, 1234);
        if (M._stanli_wa_row(m, qPtr, waPtr) !== 0) {
          record.write_array = { ok: false, error: "runtime_error",
                                 message: "wa_row failed" };
          if (!o.statusPath) console.log("WANAMES FAIL wa_row failed\nWAVALS FAIL");
        } else {
          const vals = [];
          let bad = 0;
          for (let i = 0; i < nWa; ++i) {
            const v = M.HEAPF64[waPtr / 8 + i];
            if (!Number.isFinite(v)) ++bad;
            vals.push(fmt(v));
          }
          record.wa = { names: names.slice(), values: vals };
          record.write_array = { ok: true, columns: nWa, values: nWa,
                                 nonfinite: bad };
          if (!o.statusPath) {
            console.log("WANAMES " + names.join(","));
            console.log("WAVALS " + vals.join(" "));
          }
        }
      } else if (o.waValues && !o.statusPath) {
        console.log("WANAMES FAIL no write_array\nWAVALS FAIL");
      }
      if (!o.statusPath) console.log("OK " + lpGrad.join(" "));
      status(record);
      return 0;
    };

    if (!o.points) return evalAt(o.point);
    // Once the model compiled the exit status is 0; read the per-point
    // results.
    for (const k of o.points) {
      if (!o.statusPath) console.log("POINT " + k);
      evalAt(k);
    }
    return 0;
  } finally {
    if (m) M._stanli_model_free(m);
    for (const p of owned) M._free(p);
  }
}

if (require.main === module) {
  const o = parseArgs(process.argv.slice(2));
  if (typeof o === "string") {
    console.error("wasm_check: " + o + "\n" + USAGE);
    process.exitCode = 2;
  } else {
    main(o).then((code) => { process.exitCode = code; }, (e) => {
      if (o.statusPath) console.error(String(e));
      else console.log("EVAL_FAIL " + oneLine(String(e)));
      process.exitCode = 1;
    });
  }
}

module.exports = { parseArgs, parseIndex, parsePoints, oneLine };
