// A dot product compiled at run time for the target's vector width W (2 on
// ARM64 NEON, x86-64 SSE and WebAssembly SIMD128, 4 on x86-64 AVX2): a
// vector loop of fused multiply-adds, a horizontal sum, then a scalar loop
// over the last n % W elements. The C++ reference below follows the same IR
// semantics, so the two results agree bit for bit.
//
// Natively, veclift emits machine code and installs it in executable
// memory. Built with Emscripten, it emits a WebAssembly module, which the
// JavaScript engine compiles and runs against this program's own memory.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "veclift/codegen.hpp"
#include "veclift/exec.hpp"
#include "veclift/wasm.hpp"

using namespace veclift;

// double dot(const double* x, const double* y, int64_t n)
static void build_dot(Function& fn, int W) {
  Builder b(fn, W, Sig{Type::F64, {Type::I64, Type::I64, Type::I64}});
  Value x = b.arg(0), y = b.arg(1), n = b.arg(2);
  Block vloop = b.block({Type::I64, Type::F64V}), vdone = b.block({Type::F64V});
  Block sloop = b.block({Type::I64, Type::F64}), out = b.block({Type::F64});
  Value nv = b.band(n, b.ci64(-W)), zero = b.splat(b.cf64(0.0));
  b.br_cond(b.cmp(Cond::Lt, b.ci64(0), nv), vloop, {b.ci64(0), zero}, vdone,
            {zero});
  b.set_block(vloop);  // acc += x[i..i+W) * y[i..i+W), fused per lane
  Value i = b.param(vloop, 0), acc = b.param(vloop, 1);
  acc = b.fma(b.load_idx(Type::F64V, x, i, 3), b.load_idx(Type::F64V, y, i, 3),
              acc);
  i = b.add(i, b.ci64(W));
  b.br_cond(b.cmp(Cond::Lt, i, nv), vloop, {i, acc}, vdone, {acc});
  b.set_block(vdone);
  Value s = b.hadd(b.param(vdone, 0));
  b.br_cond(b.cmp(Cond::Lt, nv, n), sloop, {nv, s}, out, {s});
  b.set_block(sloop);  // the scalar tail
  Value j = b.param(sloop, 0), sj = b.param(sloop, 1);
  sj =
      b.fma(b.load_idx(Type::F64, x, j, 3), b.load_idx(Type::F64, y, j, 3), sj);
  j = b.add(j, b.ci64(1));
  b.br_cond(b.cmp(Cond::Lt, j, n), sloop, {j, sj}, out, {sj});
  b.set_block(out);
  b.ret(b.param(out, 0));
}

#ifdef __EMSCRIPTEN__
#include <emscripten.h>
// Instantiates the module with this program's memory and function table
// (the FMA helper is called through the table) and calls its export. The
// last argument is the scratch area for allocas, which dot does not use.
EM_JS(double, run_wasm,
      (const uint8_t* bytes, int len, const double* x, const double* y, int n,
       void* scratch),
      {
        var mod = new WebAssembly.Module(HEAPU8.slice(bytes, bytes + len));
        var env = {memory : wasmMemory, table : wasmTable};
        var inst = new WebAssembly.Instance(mod, {env : env});
        return inst.exports.dot(BigInt(x), BigInt(y), BigInt(n), scratch);
      });

static bool compile_and_run(const double* x, const double* y, int64_t n, int* W,
                            double* r) {
  Function fn;
  *W = 2;
  build_dot(fn, *W);
  WasmModule m;
  std::string err;
  if (!compile_wasm({{&fn, "dot"}}, WasmOptions{}, m, &err)) {
    std::fprintf(stderr, "veclift: %s\n", err.c_str());
    return false;
  }
  std::vector<uint8_t> scratch(m.frame_bytes[0] + 16);  // 16-byte aligned:
  const uintptr_t at = ((uintptr_t)scratch.data() + 15) & ~(uintptr_t)15;
  *r = run_wasm(m.bytes.data(), (int)m.bytes.size(), x, y, (int)n, (void*)at);
  std::printf("WebAssembly module of %zu bytes\n", m.bytes.size());
  return true;
}
#else
static bool compile_and_run(const double* x, const double* y, int64_t n, int* W,
                            double* r) {
  const Target t = Target::host();
  Function fn;
  *W = t.lanes;
  build_dot(fn, *W);
  Code code;
  ExecMem mem;
  std::string err;
  if (!compile(fn, t, code, &err) || !install(code, mem, &err)) {
    std::fprintf(stderr, "veclift: %s\n", err.c_str());
    return false;
  }
  using Dot = double (*)(const double*, const double*, int64_t);
  *r = entry_as<Dot>(mem)(x, y, n);
  std::printf("%zu bytes of machine code\n", code.bytes.size());
  release(mem);
  return true;
}
#endif

int main() {
#ifndef __EMSCRIPTEN__
  // e.g. Windows on ARM64, where install() has no implementation
  if (!install_supported() || !host_can_run(Target::host())) {
    std::fprintf(stderr, "veclift cannot run native code on this host\n");
    return 1;
  }
#endif
  const int64_t len = 1003;
  std::vector<double> xs(len), ys(len);
  for (int64_t k = 0; k < len; ++k) xs[k] = 1.0 / (k + 1), ys[k] = k * 0.5;
  int W = 0;
  double got = 0;
  if (!compile_and_run(xs.data(), ys.data(), len, &W, &got)) return 1;

  std::vector<double> lane(W, 0.0);  // the reference, in the IR's order
  const int64_t nvec = len & -W;
  for (int64_t k = 0; k < nvec; ++k)
    lane[k % W] = std::fma(xs[k], ys[k], lane[k % W]);
  for (int h = W / 2; h >= 1; h /= 2)  // Vhadd: lo + hi until one lane
    for (int l = 0; l < h; ++l) lane[l] += lane[l + h];
  double want = lane[0];
  for (int64_t k = nvec; k < len; ++k) want = std::fma(xs[k], ys[k], want);

  std::printf("W=%d: dot = %.17g (reference %.17g)\n", W, got, want);
  return std::memcmp(&got, &want, sizeof got) == 0 ? 0 : 1;
}
