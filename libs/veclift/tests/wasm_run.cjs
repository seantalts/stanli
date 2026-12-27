// Runs a batch of veclift WebAssembly modules (wasm_node.hpp writes it):
//   node wasm_run.cjs batch.bin results.bin
// Each case's input and output words go into a fresh linear memory, each
// variant's export "f" runs on (in, out, extra args..., frame), and the
// result and the output words go back. The helpers that programs call
// are JavaScript functions here, put in the function table through a shim
// module (a table holds only WebAssembly functions); they compute what
// their C versions in fuzz_gen.hpp compute.
"use strict";
const fs = require("fs");

const [batchPath, outPath] = process.argv.slice(2);
const buf = fs.readFileSync(batchPath);
const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
let p = 0;
const u8 = () => buf[p++];
const u32 = () => { const v = dv.getUint32(p, true); p += 4; return v; };
const u64 = () => { const v = dv.getBigUint64(p, true); p += 8; return v; };
// veclift::Type: Void, I32, I64, F64.
const VOID = 0, I32 = 1, I64 = 2, F64 = 3;
// A Sig: argument and result types, and which are pointers (i32 here).
const sig = () => {
  const n = u32();
  const args = [];
  for (let i = 0; i < n; ++i) args.push(u8());
  const ret = u8();
  const ptrArgs = u32();
  const ptrRet = u8() !== 0;
  const ptr = (i) => i < 32 && ((ptrArgs >>> i) & 1) === 1;
  return { args, ret, ptr, ptrRet };
};

const f64buf = new DataView(new ArrayBuffer(8));
const toF64 = (b) => { f64buf.setBigUint64(0, b, true); return f64buf.getFloat64(0, true); };
const bitsOf = (x) => { f64buf.setFloat64(0, x, true); return f64buf.getBigUint64(0, true); };

// --- exact fma --------------------------------------------------------------
// x as m * 2^e, m an integer (BigInt, signed).
function decompose(x) {
  const b = bitsOf(x);
  const neg = (b >> 63n) !== 0n;
  const ex = Number((b >> 52n) & 0x7FFn);
  let m = b & 0xFFFFFFFFFFFFFn;
  let e;
  if (ex === 0) e = -1074;
  else { m |= 1n << 52n; e = ex - 1075; }
  return { m: neg ? -m : m, e };
}
function bitlen(n) { return n === 0n ? 0 : n.toString(2).length; }
function fma(a, b, c) {
  if (!Number.isFinite(a) || !Number.isFinite(b)) return a * b + c;
  if (!Number.isFinite(c)) return c;  // a * b is finite: c decides
  if (a === 0 || b === 0) return a * b + c;  // the product is an exact zero
  if (c === 0) return a * b;  // a nonzero product rounded once, sign kept
  const A = decompose(a), B = decompose(b), C = decompose(c);
  const ep = A.e + B.e;
  const E = Math.min(ep, C.e);
  const S = A.m * B.m * (1n << BigInt(ep - E)) + C.m * (1n << BigInt(C.e - E));
  if (S === 0n) return 0;  // x + (-x) is +0 when rounding to nearest
  const neg = S < 0n;
  const mag = neg ? -S : S;
  const n = bitlen(mag);
  // Keep 53 bits, or fewer where the lowest kept bit would fall below
  // 2^-1074 (a subnormal result).
  const shift = Math.max(n - 53, -1074 - E);
  let q, k;
  if (shift <= 0) {
    q = mag;
    k = E;
  } else {
    const s = BigInt(shift);
    q = mag >> s;
    const r = mag - (q << s);
    const half = 1n << (s - 1n);
    if (r > half || (r === half && (q & 1n) === 1n)) q += 1n;
    k = E + shift;
  }
  // q * 2^k is exact or overflows (q has at most 53 bits).
  let x = Number(q);
  if (k > 1023) { x *= 2 ** 1023; k -= 1023; }
  x *= 2 ** k;
  return neg ? -x : x;
}

// --- helpers (fuzz_gen.hpp's VLT_HELPERS) -----------------------------------
let memory = null;
const M64 = (1n << 64n) - 1n;
const IMPL = {
  h_dd: (a, b) => a * 0.5 + b,
  h_ll: (a, b) => BigInt.asIntN(64, ((BigInt.asUintN(64, a) * 3n) & M64) ^ BigInt.asUintN(64, b)),
  h_idl: (a, d, c) => ((a >>> 0) ^ (d > 0.25 ? 1 : 0) ^ Number(BigInt.asUintN(32, c))) | 0,
  h_mix12: (a, b, c, d, e, f, g, h, i, j, k, l) => {
    const U = (x) => BigInt.asUintN(64, x);
    const s = U(U(a) + 3n * U(c) + 5n * U(d) + 7n * U(f) + 11n * U(g) +
                13n * U(h) + 17n * U(i) + 19n * U(k) +
                BigInt.asUintN(32, 23n * BigInt(l >>> 0)));  // 32-bit product
    return ((b - e) * j) + Number(s >> 12n);
  },
  h_d10: (a, b, c, d, e, f, g, h, i, j) =>
    ((((((((a - b) + c) - d) + e) - f) + g) - h) + i) * j,
  h_i10: (...x) => {
    let s = 0n;
    for (let k = 0; k < 10; ++k) s += BigInt(k + 1) * BigInt(x[k] >>> 0);
    return Number(BigInt.asIntN(32, s));
  },
  h_void: () => {},
  h_clobber: (x) => x * 0.5 + 1.0,
  h_bump: (pp, x) => {
    const v = new DataView(memory.buffer);
    const at = Number(BigInt.asUintN(32, pp));
    const w = v.getFloat64(at, true) * 0.5 + x;
    v.setFloat64(at, w, true);
    return w;
  },
  fma,
  // test_veclift.cpp: double* h_ptr_step(double* p, double x)
  h_ptr_step: (pp, x) => {
    const v = new DataView(memory.buffer);
    v.setFloat64(pp, v.getFloat64(pp, true) * 0.5 + x, true);
    return pp + 8;
  },
  test_pure_add1: (x) => x + 1.0,
  test_pure_mul2: (x) => x * 2.0,
};

// --- a module of wrappers around the JavaScript helpers ----------------------
function leb(n) {
  const o = [];
  do { let b = n & 0x7f; n >>>= 7; if (n) b |= 0x80; o.push(b); } while (n);
  return o;
}
const VT = { [I32]: 0x7f, [I64]: 0x7e, [F64]: 0x7c };
function shimBytes(hs) {
  const section = (id, body) => [id, ...leb(body.length), ...body];
  const name = (s) => [...leb(s.length), ...Buffer.from(s, "utf8")];
  const types = [...leb(hs.length)];
  for (const h of hs) {
    types.push(0x60, ...leb(h.sig.args.length),
               ...h.sig.args.map((t, i) => h.sig.ptr(i) ? VT[I32] : VT[t]));
    if (h.sig.ret === VOID) types.push(0);
    else types.push(1, h.sig.ptrRet ? VT[I32] : VT[h.sig.ret]);
  }
  const imports = [...leb(hs.length)];
  hs.forEach((h, k) => imports.push(...name("js"), ...name("h" + k), 0x00, ...leb(k)));
  const funcs = [...leb(hs.length)];
  hs.forEach((h, k) => funcs.push(...leb(k)));
  const exps = [...leb(hs.length)];
  hs.forEach((h, k) => exps.push(...name("e" + k), 0x00, ...leb(hs.length + k)));
  const code = [...leb(hs.length)];
  hs.forEach((h, k) => {
    const body = [0];
    for (let i = 0; i < h.sig.args.length; ++i) body.push(0x20, ...leb(i));
    body.push(0x10, ...leb(k), 0x0b);
    code.push(...leb(body.length), ...body);
  });
  return new Uint8Array([0x00, 0x61, 0x73, 0x6d, 1, 0, 0, 0,
                         ...section(1, types), ...section(2, imports),
                         ...section(3, funcs), ...section(7, exps),
                         ...section(10, code)]);
}

// --- the batch -----------------------------------------------------------------
if (u32() !== 0x4D4A5731) throw new Error("bad batch");
const nh = u32();
const hs = [];
for (let k = 0; k < nh; ++k) {
  const len = u32();
  const name = buf.toString("utf8", p, p + len);
  p += len;
  hs.push({ name, sig: sig() });
}
const js = {};
hs.forEach((h, k) => {
  const f = IMPL[h.name];
  if (!f) throw new Error("no JavaScript helper " + h.name);
  js["h" + k] = f;
});
const shim = new WebAssembly.Instance(new WebAssembly.Module(shimBytes(hs)), { js });
const table = new WebAssembly.Table({ element: "anyfunc", initial: nh });
hs.forEach((h, k) => table.set(k, shim.exports["e" + k]));

const out = [];
const w8 = (v) => out.push(v & 0xff);
const w32 = (v) => { for (let i = 0; i < 4; ++i) out.push((v >>> (8 * i)) & 0xff); };
const w64 = (v) => { v = BigInt.asUintN(64, v); for (let i = 0n; i < 8n; ++i) out.push(Number((v >> (8n * i)) & 0xffn)); };
const PAGE = 65536;
memory = new WebAssembly.Memory({ initial: 4 });

const ncases = u32();
for (let c = 0; c < ncases; ++c) {
  const s = sig();
  const ne = u32();
  const extra = [];
  for (let i = 0; i < ne; ++i) extra.push(u64());
  const nin = u32();
  const inw = [];
  for (let i = 0; i < nin; ++i) inw.push(u64());
  const nout = u32();
  const outw = [];
  for (let i = 0; i < nout; ++i) outw.push(u64());
  const nv = u32();
  w32(nv);
  for (let v = 0; v < nv; ++v) {
    const frame = u32();
    const len = u32();
    const bytes = buf.subarray(p, p + len);
    p += len;
    const IN = 4096, OUT = IN + 8 * nin, FRAME = (OUT + 8 * nout + 15) & ~15;
    const need = FRAME + frame + 16;
    const have = memory.buffer.byteLength;
    if (need > have) memory.grow(Math.ceil((need - have) / PAGE));
    const mv = new DataView(memory.buffer);
    new Uint8Array(memory.buffer).fill(0xCD, 0, FRAME + frame);
    inw.forEach((x, i) => mv.setBigUint64(IN + 8 * i, x, true));
    outw.forEach((x, i) => mv.setBigUint64(OUT + 8 * i, x, true));
    const args = [s.ptr(0) ? IN : BigInt(IN), s.ptr(1) ? OUT : BigInt(OUT)];
    for (let i = 2; i < s.args.length; ++i) {
      const x = extra[i - 2];
      if (s.ptr(i)) args.push(Number(BigInt.asUintN(32, x)));
      else if (s.args[i] === I32) args.push(Number(BigInt.asIntN(32, x)));
      else if (s.args[i] === I64) args.push(BigInt.asIntN(64, x));
      else args.push(toF64(x));
    }
    args.push(FRAME);
    let ret;
    try {
      const inst = new WebAssembly.Instance(new WebAssembly.Module(bytes),
                                            { env: { memory, table } });
      ret = inst.exports.f(...args);
    } catch (e) {
      const msg = Buffer.from(String(e && e.message || e), "utf8");
      w8(1);
      w32(msg.length);
      for (const b of msg) w8(b);
      continue;
    }
    w8(0);
    if (s.ret === I32) w64(BigInt(ret | 0));
    else if (s.ret === I64) w64(s.ptrRet ? BigInt(ret >>> 0) : ret);
    else if (s.ret === F64) w64(bitsOf(ret));
    else w64(0n);
    const after = new DataView(memory.buffer);
    w32(nout);
    for (let i = 0; i < nout; ++i) w64(after.getBigUint64(OUT + 8 * i, true));
  }
}
fs.writeFileSync(outPath, Buffer.from(out));
