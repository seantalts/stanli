// Native unit tests and structural binary validator for the StanLIR-Core ->
// WebAssembly binary emitter (stanlir_wasm_emit.hpp / .cpp).
#include "expect.hpp"

#include <stanli/compile.hpp>
#include <stanli/data.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_core.hpp>
#include <stanli/stanlir_passes.hpp>
#include <stanli/stanlir_runner.hpp>
#include <stanli/stanlir_verify.hpp>
#include <stanli/stanlir_wasm_emit.hpp>
#ifdef STANLI_EMBED_STANC
#include <stanli/stanc_result.hpp>
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace stanli {
void ensure_kernels_registered();
}

using namespace stanli;
using namespace stanli::ir;

namespace {

void check(bool ok, const std::string& msg) { expect_true(msg, ok); }

// ---------------------------------------------------------------------------
// Strict WebAssembly binary structural decoder & validator

struct WasmValidation {
  bool ok = false;
  std::string error;
  uint32_t n_types = 0;
  uint32_t n_import_funcs = 0;
  uint32_t n_def_funcs = 0;
  uint32_t n_exports = 0;
  uint32_t simd_ops = 0;
  uint32_t total_ops = 0;
  uint32_t max_func_locals = 0;
  std::set<uint32_t> simd_subops;
  std::set<std::string> import_funcs;
  std::vector<std::string> exports;
};

struct Reader {
  const uint8_t* p = nullptr;
  size_t len = 0;
  size_t pos = 0;

  bool eof() const { return pos >= len; }
  bool read_u8(uint8_t* out) {
    if (pos >= len) return false;
    *out = p[pos++];
    return true;
  }
  bool skip(size_t n) {
    if (n > len - pos) return false;
    pos += n;
    return true;
  }
  bool read_u32(uint32_t* out) {
    uint32_t res = 0;
    uint32_t shift = 0;
    for (int i = 0; i < 5; ++i) {
      uint8_t b = 0;
      if (!read_u8(&b)) return false;
      res |= static_cast<uint32_t>(b & 0x7fu) << shift;
      if ((b & 0x80u) == 0) {
        *out = res;
        return true;
      }
      shift += 7;
    }
    return false;
  }
  bool read_i32(int32_t* out) {
    int64_t res = 0;
    uint32_t shift = 0;
    uint8_t b = 0;
    for (int i = 0; i < 5; ++i) {
      if (!read_u8(&b)) return false;
      res |= static_cast<int64_t>(b & 0x7f) << shift;
      shift += 7;
      if ((b & 0x80u) == 0) {
        if (shift < 32 && (b & 0x40)) res |= -(int64_t{1} << shift);
        *out = static_cast<int32_t>(res);
        return true;
      }
    }
    return false;
  }
  bool read_i64(int64_t* out) {
    uint64_t res = 0;
    uint32_t shift = 0;
    uint8_t b = 0;
    for (int i = 0; i < 10; ++i) {
      if (!read_u8(&b)) return false;
      res |= static_cast<uint64_t>(b & 0x7fu) << shift;
      shift += 7;
      if ((b & 0x80u) == 0) {
        if (shift < 64 && (b & 0x40)) res |= (~uint64_t{0}) << shift;
        *out = static_cast<int64_t>(res);
        return true;
      }
    }
    return false;
  }
  bool read_str(std::string* out) {
    uint32_t n = 0;
    if (!read_u32(&n) || n > len - pos) return false;
    out->assign(reinterpret_cast<const char*>(p + pos), n);
    pos += n;
    return true;
  }
};

bool valid_valtype(uint8_t t, bool allow_simd) {
  if (t == 0x7f || t == 0x7e || t == 0x7d || t == 0x7c) return true;
  if (t == 0x7b) return allow_simd;
  return false;
}

WasmValidation validate_wasm_binary(const std::vector<uint8_t>& bytes,
                                    bool allow_simd,
                                    bool require_mem_import = true) {
  WasmValidation v;
  auto fail = [&](std::string msg) {
    v.ok = false;
    v.error = std::move(msg);
    return v;
  };
  if (bytes.size() < 8) return fail("module shorter than 8-byte header");
  if (bytes[0] != 0x00 || bytes[1] != 0x61 || bytes[2] != 0x73 ||
      bytes[3] != 0x6d)
    return fail("bad WASM magic");
  if (bytes[4] != 0x01 || bytes[5] != 0x00 || bytes[6] != 0x00 ||
      bytes[7] != 0x00)
    return fail("bad WASM version");

  Reader r{bytes.data(), bytes.size(), 8};
  uint8_t last_sec = 0;
  std::vector<uint32_t> type_param_counts;
  std::vector<uint32_t> def_type_idx;
  bool has_mem_import = false;

  while (!r.eof()) {
    uint8_t sec_id = 0;
    uint32_t sec_len = 0;
    if (!r.read_u8(&sec_id) || !r.read_u32(&sec_len))
      return fail("truncated section header");
    if (sec_len > r.len - r.pos) return fail("section overruns module");
    if (sec_id != 0 && sec_id <= last_sec)
      return fail("sections out of spec order");
    if (sec_id != 0) last_sec = sec_id;

    Reader s{r.p + r.pos, sec_len, 0};
    r.pos += sec_len;

    if (sec_id == 1) {  // Type section
      uint32_t cnt = 0;
      if (!s.read_u32(&cnt)) return fail("bad type count");
      v.n_types = cnt;
      for (uint32_t i = 0; i < cnt; ++i) {
        uint8_t form = 0;
        if (!s.read_u8(&form) || form != 0x60) return fail("bad func type tag");
        uint32_t np = 0, nr = 0;
        if (!s.read_u32(&np)) return fail("bad param count");
        for (uint32_t k = 0; k < np; ++k) {
          uint8_t pt = 0;
          if (!s.read_u8(&pt) || !valid_valtype(pt, allow_simd))
            return fail("invalid param valtype");
        }
        if (!s.read_u32(&nr)) return fail("bad result count");
        for (uint32_t k = 0; k < nr; ++k) {
          uint8_t rt = 0;
          if (!s.read_u8(&rt) || !valid_valtype(rt, allow_simd))
            return fail("invalid result valtype");
        }
        type_param_counts.push_back(np);
      }
      if (!s.eof()) return fail("trailing bytes in Type section");
    } else if (sec_id == 2) {  // Import section
      uint32_t cnt = 0;
      if (!s.read_u32(&cnt)) return fail("bad import count");
      for (uint32_t i = 0; i < cnt; ++i) {
        std::string mod, field;
        uint8_t kind = 0;
        if (!s.read_str(&mod) || !s.read_str(&field) || !s.read_u8(&kind))
          return fail("truncated import entry");
        if (kind == 0x00) {
          uint32_t tidx = 0;
          if (!s.read_u32(&tidx) || tidx >= v.n_types)
            return fail("import func type_idx out of bounds");
          v.import_funcs.insert(field);
          ++v.n_import_funcs;
        } else if (kind == 0x02) {
          uint8_t flags = 0;
          uint32_t min_p = 0, max_p = 0;
          if (!s.read_u8(&flags) || !s.read_u32(&min_p))
            return fail("bad memory import limits");
          if ((flags & 1u) && !s.read_u32(&max_p))
            return fail("bad memory import max");
          if (mod == "env" && field == "memory") has_mem_import = true;
        } else {
          return fail("unexpected import kind");
        }
      }
      if (!s.eof()) return fail("trailing bytes in Import section");
    } else if (sec_id == 3) {  // Function section
      uint32_t cnt = 0;
      if (!s.read_u32(&cnt)) return fail("bad func count");
      v.n_def_funcs = cnt;
      for (uint32_t i = 0; i < cnt; ++i) {
        uint32_t tidx = 0;
        if (!s.read_u32(&tidx) || tidx >= v.n_types)
          return fail("def func type_idx out of bounds");
        def_type_idx.push_back(tidx);
      }
      if (!s.eof()) return fail("trailing bytes in Function section");
    } else if (sec_id == 7) {  // Export section
      uint32_t cnt = 0;
      if (!s.read_u32(&cnt)) return fail("bad export count");
      v.n_exports = cnt;
      const uint32_t total_funcs = v.n_import_funcs + v.n_def_funcs;
      for (uint32_t i = 0; i < cnt; ++i) {
        std::string name;
        uint8_t kind = 0;
        uint32_t idx = 0;
        if (!s.read_str(&name) || !s.read_u8(&kind) || !s.read_u32(&idx))
          return fail("truncated export");
        if (kind == 0x00 && idx >= total_funcs)
          return fail("export func index out of bounds");
        v.exports.push_back(name);
      }
      if (!s.eof()) return fail("trailing bytes in Export section");
    } else if (sec_id == 10) {  // Code section
      uint32_t cnt = 0;
      if (!s.read_u32(&cnt) || cnt != v.n_def_funcs)
        return fail("code count != function count");
      const uint32_t total_funcs = v.n_import_funcs + v.n_def_funcs;
      for (uint32_t fi = 0; fi < cnt; ++fi) {
        uint32_t body_len = 0;
        if (!s.read_u32(&body_len) || body_len > s.len - s.pos)
          return fail("truncated code body");
        Reader b{s.p + s.pos, body_len, 0};
        s.pos += body_len;

        uint32_t n_local_decls = 0;
        if (!b.read_u32(&n_local_decls)) return fail("bad local decl count");
        uint32_t total_locals = type_param_counts[def_type_idx[fi]];
        for (uint32_t ld = 0; ld < n_local_decls; ++ld) {
          uint32_t lc = 0;
          uint8_t lt = 0;
          if (!b.read_u32(&lc) || !b.read_u8(&lt) ||
              !valid_valtype(lt, allow_simd))
            return fail("invalid local type");
          total_locals += lc;
        }
        if (total_locals > v.max_func_locals) v.max_func_locals = total_locals;

        // Control frame stack: 'F' = func, 'B' = block, 'L' = loop, 'I' = if,
        // 'E' = else
        std::vector<char> ctrl = {'F'};
        while (!b.eof()) {
          uint8_t op = 0;
          if (!b.read_u8(&op)) return fail("unexpected EOF in code");
          ++v.total_ops;
          switch (op) {
            case 0x00:  // unreachable
            case 0x01:  // nop
            case 0x0f:  // return
            case 0x1a:  // drop
            case 0x1b:  // select
              break;
            case 0x02:  // block
            case 0x03:  // loop
            case 0x04:  // if
            {
              uint8_t bt = 0;
              if (!b.read_u8(&bt)) return fail("truncated blocktype");
              if (bt != 0x40 && !valid_valtype(bt, allow_simd))
                return fail("invalid blocktype");
              ctrl.push_back(op == 0x02 ? 'B' : (op == 0x03 ? 'L' : 'I'));
              break;
            }
            case 0x05:  // else
              if (ctrl.empty() || ctrl.back() != 'I')
                return fail("else without matching if");
              ctrl.back() = 'E';
              break;
            case 0x0b:  // end
              if (ctrl.empty()) return fail("unmatched end");
              ctrl.pop_back();
              break;
            case 0x0c:  // br
            case 0x0d:  // br_if
            {
              uint32_t depth = 0;
              if (!b.read_u32(&depth) || depth >= ctrl.size())
                return fail("branch depth out of range");
              break;
            }
            case 0x10:  // call
            {
              uint32_t fn_idx = 0;
              if (!b.read_u32(&fn_idx) || fn_idx >= total_funcs)
                return fail("call target out of range");
              break;
            }
            case 0x20:  // local.get
            case 0x21:  // local.set
            case 0x22:  // local.tee
            {
              uint32_t lidx = 0;
              if (!b.read_u32(&lidx) || lidx >= total_locals)
                return fail("local index out of range");
              break;
            }
            case 0x28:  // i32.load
            case 0x29:  // i64.load
            case 0x2b:  // f64.load
            case 0x36:  // i32.store
            case 0x37:  // i64.store
            case 0x39:  // f64.store
            {
              uint32_t align = 0, off = 0;
              if (!b.read_u32(&align) || !b.read_u32(&off))
                return fail("truncated memarg");
              break;
            }
            case 0x41: {
              int32_t imm = 0;
              if (!b.read_i32(&imm)) return fail("bad i32.const");
              break;
            }
            case 0x42: {
              int64_t imm = 0;
              if (!b.read_i64(&imm)) return fail("bad i64.const");
              break;
            }
            case 0x44:
              if (!b.skip(8)) return fail("truncated f64.const");
              break;
            case 0xfd: {  // SIMD128 prefix
              if (!allow_simd) return fail("unexpected SIMD128 opcode (0xfd)");
              uint32_t subop = 0;
              if (!b.read_u32(&subop)) return fail("truncated SIMD subop");
              ++v.simd_ops;
              v.simd_subops.insert(subop);
              if (subop == 0x1f || subop == 0x20 ||
                  (subop >= 0x41 && subop <= 0x46)) {
                return fail("unexpected f32x4 SIMD opcode: " +
                            std::to_string(subop));
              }
              if (subop == 0x00 || subop == 0x0b) {  // v128.load / v128.store
                uint32_t align = 0, off = 0;
                if (!b.read_u32(&align) || !b.read_u32(&off))
                  return fail("truncated SIMD memarg");
              } else if (subop == 0x0c) {  // v128.const
                if (!b.skip(16)) return fail("truncated v128.const");
              } else if (subop == 0x21 || subop == 0x22) {  // f64x2 lane ops
                uint8_t lane = 0;
                if (!b.read_u8(&lane) || lane >= 2)
                  return fail("invalid f64x2 lane index");
              }
              break;
            }
            default:
              // Single-byte numeric/comparison/conversion opcodes (0x45..0xc4)
              if (op < 0x45 || op > 0xc4)
                return fail("unknown opcode: " + std::to_string(op));
              break;
          }
        }
        if (!ctrl.empty()) return fail("unclosed control block at end of body");
      }
      if (!s.eof()) return fail("trailing bytes in Code section");
    }
  }

  if (require_mem_import && !has_mem_import)
    return fail("missing env.memory import");
  v.ok = true;
  return v;
}

std::string read_file_str(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs) throw std::runtime_error("cannot open " + path);
  std::ostringstream ss;
  ss << ifs.rdbuf();
  return ss.str();
}

// ---------------------------------------------------------------------------
// Test 1: Synthetic StanLIR-Core ops (scalar math, AD, tape, adj, kForBlock)

void test_synthetic_ops_and_block_simd() {
  Module m;
  Builder b(m);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  const ValueId theta = b.param(Type::vec(16), true, true);
  const ValueId c0 = b.constant(0.5);
  const ValueId lo = b.constant_i32(0);
  const ValueId hi = b.constant_i32(15);

  // Build a kForBlock loop computing target += -0.5 * square(theta[i]) +
  // log(fabs(theta[i]) + 1.0)
  b.for_loop(lo, hi, {}, [&](ValueId iv, const std::vector<ValueId>&) {
    const ValueId x = b.extract(theta, {iv});
    const ValueId sq = b.unary(UnaryOp::Square, x);
    const ValueId t1 = b.binary(BinaryOp::Mul, b.unary(UnaryOp::Neg, c0), sq);
    const ValueId ab = b.unary(UnaryOp::Fabs, x);
    const ValueId p1 = b.binary(BinaryOp::Add, ab, b.constant(1.0));
    const ValueId lg = b.unary(UnaryOp::Log, p1);
    const ValueId term = b.binary(BinaryOp::Add, t1, lg);
    b.target_add(term);
    return std::vector<ValueId>{};
  });
  // Mark the For loop with kForBlock so BlockLoopPlan triggers.
  for (OpId oi : m.region(m.functions[fn].body).ops) {
    if (m.op(oi).kind == OpKind::For) m.or_op_law(oi, kForBlock);
  }
  b.set_results({});

  compute_activity(m, fn);
  const AdResult ad = build_reverse_ad(m, fn);
  layout_values(m);

  // Emit with SIMD128 enabled.
  WasmEmitOptions simd_opt;
  simd_opt.emit_simd128 = true;
  simd_opt.fwd_fn = ad.fwd_fn;
  simd_opt.bwd_fn = ad.bwd_fn;
  simd_opt.plain_fn = fn;
  const WasmEmitResult r_simd = emit_stanlir_wasm(m, simd_opt);
  check(r_simd.ok, "synthetic SIMD emit failed: " + r_simd.reason);
  const WasmValidation v_simd = validate_wasm_binary(r_simd.wasm_bytes, true);
  check(v_simd.ok, "synthetic SIMD validation failed: " + v_simd.error);
  check(r_simd.stats.block_loops >= 1, "expected SIMD block loop");
  check(v_simd.simd_ops > 0, "expected non-zero 0xfd SIMD128 opcodes");
  check(v_simd.n_exports == 3,
        "expected run_forward + run_backward + run_plain exports");

  // Emit with SIMD128 disabled (pure scalar fallback).
  WasmEmitOptions scalar_opt = simd_opt;
  scalar_opt.emit_simd128 = false;
  const WasmEmitResult r_scalar = emit_stanlir_wasm(m, scalar_opt);
  check(r_scalar.ok, "synthetic scalar emit failed: " + r_scalar.reason);
  const WasmValidation v_scalar =
      validate_wasm_binary(r_scalar.wasm_bytes, false);
  check(v_scalar.ok, "synthetic scalar validation failed: " + v_scalar.error);
  check(v_scalar.simd_ops == 0, "scalar build must emit zero 0xfd opcodes");
  check(r_scalar.stats.block_loops >= 1, "expected scalar lanes for kForBlock");
}

// ---------------------------------------------------------------------------
// Test 2: Control flow (If/Select/While/Reject/FatalError/Print/CheckIndex/
// CallKernel) and graceful fallback on non-Core op

void test_control_flow_effects_and_fallback() {
  ensure_kernels_registered();
  Module m;
  Builder b(m);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  const ValueId x = b.param(Type::scalar(), true, true);
  const ValueId cond = b.cmp(CmpOp::Gt, x, b.constant(0.0));
  const ValueId sel = b.select(cond, x, b.unary(UnaryOp::Neg, x));
  const std::vector<ValueId> br = b.if_else(
      cond,
      [&]() {
        b.print("positive", {x});
        return std::vector<ValueId>{b.unary(UnaryOp::Exp, sel)};
      },
      [&]() {
        b.reject("non-positive", {x});
        return std::vector<ValueId>{b.constant(0.0)};
      });
  // While loop counting down from 3
  const std::vector<ValueId> wout = b.while_loop(
      {b.constant_i32(3), br[0]},
      [&](const std::vector<ValueId>& carried) {
        const ValueId keep = b.cmp(CmpOp::Gt, carried[0], b.constant_i32(0));
        return std::make_pair(keep, carried);
      },
      [&](const std::vector<ValueId>& fwd) {
        const ValueId next_i =
            b.binary(BinaryOp::ISub, fwd[0], b.constant_i32(1));
        const ValueId next_v = b.binary(BinaryOp::Add, fwd[1], b.constant(1.0));
        return std::vector<ValueId>{next_i, next_v};
      });
  // CheckIndex + CallKernel (OP_ADD)
  const ValueId idx = b.check_index(b.constant_i32(1), 4, "test_idx");
  (void)idx;
  KernelSite site;
  check(bind_kernel_site(OP_ADD, 0, {1, 1}, 1, {}, nullptr, &site),
        "bind OP_ADD kernel site");
  const uint32_t sid = b.add_site(std::move(site));
  const std::vector<ValueId> kout =
      b.call_kernel(sid, {wout[1], x}, {Type::scalar()});
  b.target_add(kout[0]);
  b.set_results({});

  compute_activity(m, fn);
  const AdResult ad = build_reverse_ad(m, fn);
  layout_values(m);

  WasmEmitOptions opt;
  opt.emit_simd128 = true;
  opt.fwd_fn = ad.fwd_fn;
  opt.bwd_fn = ad.bwd_fn;
  const WasmEmitResult r = emit_stanlir_wasm(m, opt);
  check(r.ok, "control flow + CallKernel emit failed: " + r.reason);
  const WasmValidation v = validate_wasm_binary(r.wasm_bytes, true);
  check(v.ok, "control flow + CallKernel validation failed: " + v.error);

  // Graceful fallback on non-Core op (Reduce).
  Module m2;
  Builder b2(m2);
  const uint32_t fn2 = b2.begin_function(FunctionRole::LogProb);
  const ValueId v2 = b2.param(Type::vec(4), true, true);
  const ValueId red = b2.reduce(ReduceOp::Sum, v2);
  b2.target_add(red);
  b2.set_results({});
  layout_values(m2);
  WasmEmitOptions opt2;
  opt2.fwd_fn = fn2;
  const WasmEmitResult r2 = emit_stanlir_wasm(m2, opt2);
  check(!r2.ok, "non-Core Reduce op must decline cleanly");
  check(!r2.reason.empty(), "declined emit must provide reason");
  check(r2.wasm_bytes.empty(), "declined emit must leave wasm_bytes empty");
}

#ifdef STANLI_EMBED_STANC
// Returns the program, for checks on its module.
std::shared_ptr<const StanLirProgram> check_compiled_stan_model(
    const std::string& label, const std::string& stan_code,
    const std::string& data_json, bool expect_simd_ops = false,
    WasmEmitStats* simd_stats = nullptr) {
  const StancResult sr = embedded_stanc_compile(
      stan_code.c_str(), (label + ".stan").c_str(), nullptr, 0, 0);
  check(sr.mir.has_value(), label + ": stanc failed: " + sr.error);
  const DataMap data = DataMap::from_json(data_json);
  const CompiledModel cm = compile_model(*sr.mir, data);
  check(cm.program.program != nullptr, label + ": null StanLirProgram");

  const WasmEmitResult r_simd = emit_stanlir_wasm(*cm.program.program, true);
  check(r_simd.ok, label + " SIMD emit failed: " + r_simd.reason);
  const WasmValidation v_simd = validate_wasm_binary(r_simd.wasm_bytes, true);
  check(v_simd.ok, label + " SIMD validation failed: " + v_simd.error);
  if (expect_simd_ops) {
    check(v_simd.simd_ops > 0, label + ": expected >0 SIMD128 ops");
  }

  const WasmEmitResult r_scalar = emit_stanlir_wasm(*cm.program.program, false);
  check(r_scalar.ok, label + " scalar emit failed: " + r_scalar.reason);
  const WasmValidation v_scalar =
      validate_wasm_binary(r_scalar.wasm_bytes, false);
  check(v_scalar.ok, label + " scalar validation failed: " + v_scalar.error);
  check(v_scalar.simd_ops == 0, label + ": scalar must have 0 SIMD128 ops");

  std::printf(
      "  [wasm-emit] %-22s simd=%6zu B (%4u simd_ops, %2u imports) "
      "scalar=%6zu B ops=%u\n",
      label.c_str(), r_simd.wasm_bytes.size(), v_simd.simd_ops,
      r_simd.stats.imports_used, r_scalar.wasm_bytes.size(),
      r_simd.stats.ops_emitted);
  if (simd_stats) *simd_stats = r_simd.stats;
  return cm.program.program;
}

void test_real_stan_models() {
  // 1. Scalar math + normal_lpdf
  check_compiled_stan_model("normal_lpdf_vec",
                            R"(
      data { int<lower=1> N; vector[N] y; }
      parameters { real mu; real<lower=0> sigma; }
      model {
        mu ~ normal(0, 5);
        sigma ~ cauchy(0, 2.5);
        y ~ normal(mu, sigma);
      }
      )",
                            R"({"N": 32, "y": [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,
                         0.9,1.0,1.1,1.2,1.3,1.4,1.5,1.6,
                         -0.1,-0.2,-0.3,-0.4,-0.5,-0.6,-0.7,-0.8,
                         -0.9,-1.0,-1.1,-1.2,-1.3,-1.4,-1.5,-1.6]})",
                            /*expect_simd_ops=*/true);

  // 2. bernoulli_logit_lpmf + For loop
  check_compiled_stan_model("bernoulli_logit_loop",
                            R"(
      data { int<lower=1> N; array[N] int<lower=0,upper=1> y; vector[N] x; }
      parameters { real alpha; real beta; }
      model {
        alpha ~ normal(0, 2);
        beta ~ normal(0, 2);
        for (n in 1:N) {
          y[n] ~ bernoulli_logit(alpha + beta * x[n]);
        }
      }
      )",
                            R"({"N": 16, "y": [0,1,0,1,1,0,1,0,0,1,1,1,0,0,1,0],
          "x": [-1.5,-1.3,-1.1,-0.9,-0.7,-0.5,-0.3,-0.1,
                0.1,0.3,0.5,0.7,0.9,1.1,1.3,1.5]})");

  // 3. Eight Schools
  check_compiled_stan_model("eight_schools",
                            R"(
      data {
        int<lower=0> J;
        array[J] real y;
        array[J] real<lower=0> sigma;
      }
      parameters {
        real mu;
        real<lower=0> tau;
        vector[J] theta_tilde;
      }
      transformed parameters {
        vector[J] theta = mu + tau * theta_tilde;
      }
      model {
        mu ~ normal(0, 5);
        tau ~ cauchy(0, 5);
        theta_tilde ~ std_normal();
        y ~ normal(theta, sigma);
      }
      )",
                            read_file_str("tests/fixtures/eight_schools.json"));

  // 4. rmsb_ormcon_probit & rmsb_ormcon_logistic
  check_compiled_stan_model(
      "rmsb_ormcon_probit", read_file_str("tests/rmsb/rmsb_ormcon_probit.stan"),
      read_file_str("tests/rmsb/rmsb_ormcon_probit.json"));
  check_compiled_stan_model(
      "rmsb_ormcon_logistic",
      read_file_str("tests/rmsb/rmsb_ormcon_logistic.stan"),
      read_file_str("tests/rmsb/rmsb_ormcon_logistic.json"));

  // 5. A one-hot design matrix: X * beta and X * B call their kernels with
  // a compressed X as the site's payload (pass_sparse_data_products).
  std::ostringstream data;
  data << "{\"N\": 240, \"K\": 12, \"X\": [";
  for (int r = 0; r < 240; ++r) {
    data << (r ? ",[" : "[");
    for (int j = 0; j < 12; ++j)
      data << (j ? "," : "") << (j == (r * 5) % 11 ? 1 : 0);
    data << "]";
  }
  data << "], \"y\": [";
  for (int r = 0; r < 240; ++r) data << (r ? "," : "") << std::sin(0.1 * r);
  data << "], \"Y\": [";
  for (int r = 0; r < 240; ++r) {
    data << (r ? ",[" : "[");
    for (int c = 0; c < 4; ++c) data << (c ? "," : "") << std::cos(0.3 * r + c);
    data << "]";
  }
  data << "]}";
  const auto sparse = check_compiled_stan_model("sparse_design_products",
                                                R"(
      data { int N; int K; matrix[N, K] X; vector[N] y; matrix[N, 4] Y; }
      parameters { vector[K] beta; matrix[K, 4] B; }
      model {
        target += -0.5 * dot_self(y - X * beta);
        target += -0.5 * sum(square(Y - X * B));
      }
      )",
                                                data.str());
  int payload_sites = 0;
  if (sparse)
    for (const KernelSite& site : sparse->module->sites)
      payload_sites += (site.opcode == OP_MATVEC || site.opcode == OP_GEMM) &&
                       site.udata != nullptr;
  check(payload_sites == 2,
        "sparse_design_products: both products carry a compressed X (" +
            std::to_string(payload_sites) + ")");
}
#endif

// ---------------------------------------------------------------------------
// Test 4: SIMD128 probe bytes & exact f64x2 opcode encodings

void test_simd_probe_and_opcodes() {
  // Exact bytes from stanli_wasm_jit_probe in stanlir_jit_runner.cpp:
  // () -> v128 { v128.const 0; end }
  const std::vector<uint8_t> simd_probe = {
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01,
      0x60, 0x00, 0x01, 0x7b, 0x03, 0x02, 0x01, 0x00, 0x0a, 0x16, 0x01,
      0x14, 0x00, 0xfd, 0x0c, 0,    0,    0,    0,    0,    0,    0,
      0,    0,    0,    0,    0,    0,    0,    0,    0,    0x0b};
  const WasmValidation pv =
      validate_wasm_binary(simd_probe, /*allow_simd=*/true,
                           /*require_mem_import=*/false);
  check(pv.ok, "simdProbe bytes valid: " + pv.error);
  check(pv.simd_subops.count(0x0c) == 1, "simdProbe emits v128.const (0x0c)");

  // kForBlock loop exercising all 6 f64x2 comparisons (0x47..0x4c),
  // and v128.bitselect (0x52), all without leaving f64x2 registers.
  Module m;
  Builder b(m);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  const ValueId xs = b.param(Type::vec(8), true, true);
  const ValueId ys = b.param(Type::vec(8), true, true);
  const ValueId lo = b.constant_i32(0);
  const ValueId hi = b.constant_i32(7);
  b.for_loop(lo, hi, {}, [&](ValueId iv, const std::vector<ValueId>&) {
    const ValueId a = b.extract(xs, {iv});
    const ValueId c = b.extract(ys, {iv});
    const ValueId c_eq = b.cmp(CmpOp::Eq, a, c);
    const ValueId c_ne = b.cmp(CmpOp::Ne, a, c);
    const ValueId c_lt = b.cmp(CmpOp::Lt, a, c);
    const ValueId c_gt = b.cmp(CmpOp::Gt, a, c);
    const ValueId c_le = b.cmp(CmpOp::Le, a, c);
    const ValueId c_ge = b.cmp(CmpOp::Ge, a, c);
    ValueId acc = b.binary(BinaryOp::Add, c_eq, c_ne);
    acc = b.binary(BinaryOp::Add, acc, c_lt);
    acc = b.binary(BinaryOp::Add, acc, c_gt);
    acc = b.binary(BinaryOp::Add, acc, c_le);
    acc = b.binary(BinaryOp::Add, acc, c_ge);
    const ValueId picked = b.select(c_lt, acc, a);
    b.target_add(picked);
    return std::vector<ValueId>{};
  });
  for (OpId oi : m.region(m.functions[fn].body).ops) {
    if (m.op(oi).kind == OpKind::For) m.or_op_law(oi, kForBlock);
  }
  b.set_results({});
  layout_values(m);

  WasmEmitOptions opt;
  opt.emit_simd128 = true;
  opt.fwd_fn = fn;
  const WasmEmitResult res = emit_stanlir_wasm(m, opt);
  check(res.ok, "simd cmp/select emit ok: " + res.reason);
  check(res.stats.block_loops == 1, "simd cmp/select lowered as SIMD");
  const WasmValidation v = validate_wasm_binary(res.wasm_bytes, true);
  check(v.ok, "simd cmp/select valid: " + v.error);
  check(v.simd_subops.count(0x21) == 0,
        "no lane goes through f64x2.extract_lane (0x21)");
  check(v.simd_subops.count(0x47) == 1, "emits f64x2.eq (0x47)");
  check(v.simd_subops.count(0x48) == 1, "emits f64x2.ne (0x48)");
  check(v.simd_subops.count(0x49) == 1, "emits f64x2.lt (0x49)");
  check(v.simd_subops.count(0x4a) == 1, "emits f64x2.gt (0x4a)");
  check(v.simd_subops.count(0x4b) == 1, "emits f64x2.le (0x4b)");
  check(v.simd_subops.count(0x4c) == 1, "emits f64x2.ge (0x4c)");
  check(v.simd_subops.count(0x52) == 1, "emits v128.bitselect (0x52)");
}

// ---------------------------------------------------------------------------
// Test 5: Loop-carried swap & compensated BinaryRule / TernaryRule

void test_loop_carried_swap_and_compensated_rules() {
  // For loop with simultaneous swap (a, b) = (b, a)
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId a0 = b.param(Type::vec(4), true, true);
    const ValueId b0 = b.param(Type::vec(4), true, true);
    const ValueId lo = b.constant_i32(0);
    const ValueId hi = b.constant_i32(3);
    auto out = b.for_loop(lo, hi, {a0, b0},
                          [&](ValueId, const std::vector<ValueId>& carried) {
                            return std::vector<ValueId>{carried[1], carried[0]};
                          });
    b.target_add(out[0]);
    b.set_results({});
    layout_values(m);

    WasmEmitOptions opt;
    opt.emit_simd128 = false;
    opt.fwd_fn = fn;
    const WasmEmitResult res = emit_stanlir_wasm(m, opt);
    check(res.ok, "loop-carried swap emit ok: " + res.reason);
    check(res.scratch_doubles >= 8, "loop-carried swap reserves scratch");
    const WasmValidation v = validate_wasm_binary(res.wasm_bytes, false);
    check(v.ok, "loop-carried swap valid: " + v.error);
  }

  // Compensated BinaryRule (Mul) and TernaryRule (Fma)
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(4), true, true);
    const ValueId y = b.param(Type::vec(4), true, true);
    const ValueId z = b.param(Type::vec(4), true, true);
    const ValueId prod = b.binary(BinaryOp::Mul, x, y);
    const ValueId fma =
        b.emit1(OpKind::Ternary, static_cast<uint16_t>(TernaryOp::Fma),
                {x, y, z}, Type::vec(4), kFmaContracted);
    const ValueId sum = b.binary(BinaryOp::Add, prod, fma);
    b.target_add(sum);
    b.set_results({});

    compute_activity(m, fn);
    const AdResult ad = build_reverse_ad(m, fn);
    // Mark all AdjAccum ops in backward as kCompensated to exercise TwoSum
    // alongside BinaryRule / TernaryRule seed preservation.
    for (OpId oi : m.region(m.functions[ad.bwd_fn].body).ops) {
      if (m.op(oi).kind == OpKind::AdjAccum) {
        m.or_op_flags(oi, kCompensated);
      }
    }
    layout_values(m);

    WasmEmitOptions opt;
    opt.emit_simd128 = false;
    opt.fwd_fn = ad.fwd_fn;
    opt.bwd_fn = ad.bwd_fn;
    const WasmEmitResult res = emit_stanlir_wasm(m, opt);
    check(res.ok, "compensated BinaryRule/TernaryRule emit ok: " + res.reason);
    const WasmValidation v = validate_wasm_binary(res.wasm_bytes, false);
    check(v.ok, "compensated BinaryRule/TernaryRule valid: " + v.error);
  }

  // Compensated DotRule inside a reverse loop (outer parameter accumulated
  // across loop trips via DotRun -> AD marks AdjMode::DotRule with
  // kCompensated).
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(4096), false, false);
    const ValueId beta = b.param(Type::vec(4), true, true);
    const ValueId lo = b.constant_i32(0);
    const ValueId hi = b.constant_i32(1023);
    const ValueId zero = b.constant_i32(0);
    const ValueId stride = b.constant_i32(4);
    b.for_loop(lo, hi, {}, [&](ValueId iv, const std::vector<ValueId>&) {
      const ValueId off = b.binary(BinaryOp::IMul, iv, stride);
      const ValueId d =
          b.emit1(OpKind::DotRun, 0, {x, off, beta, zero}, Type::scalar(), 4);
      b.target_add(d);
      return std::vector<ValueId>{};
    });
    b.set_results({});

    compute_activity(m, fn);
    const AdResult ad = build_reverse_ad(m, fn);
    bool saw_compensated_dot = false;
    std::function<void(RegionId)> scan = [&](RegionId r) {
      for (OpId oi : m.region(r).ops) {
        const ir::Op& o = m.op(oi);
        if (o.kind == OpKind::AdjAccum &&
            static_cast<AdjMode>(o.sub) == AdjMode::DotRule &&
            (o.flags & kCompensated) != 0) {
          saw_compensated_dot = true;
        }
        for (uint16_t k = 0; k < o.n_regions; ++k) scan(o.region_id(k));
      }
    };
    scan(m.functions[ad.bwd_fn].body);
    check(saw_compensated_dot,
          "reverse AD emits kCompensated DotRule for loop dot product");
    layout_values(m);

    WasmEmitOptions opt;
    opt.emit_simd128 = false;
    opt.fwd_fn = ad.fwd_fn;
    opt.bwd_fn = ad.bwd_fn;
    const WasmEmitResult res = emit_stanlir_wasm(m, opt);
    check(res.ok, "compensated DotRule emit ok: " + res.reason);
    check(res.scratch_doubles >= 4,
          "compensated DotRule reserves scratch >= dot length");
    const WasmValidation v = validate_wasm_binary(res.wasm_bytes, false);
    check(v.ok, "compensated DotRule valid: " + v.error);
  }
}

// ---------------------------------------------------------------------------
// Test 6: Run bounds checks (Insert/Scatter/DotRun) & sibling local reuse

void test_run_bounds_checks_and_local_reuse() {
  // Insert run + DotRun + Scatter/DotRule bounds checks
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(8), true, true);
    const ValueId sub = b.param(Type::vec(3), true, true);
    const ValueId start = b.constant_i32(2);
    const ValueId ins = b.emit1(OpKind::Insert, 0, {x, start, sub},
                                Type::vec(8), 0, kInsertRun);
    const ValueId dot =
        b.emit1(OpKind::DotRun, 0, {ins, start, x, start}, Type::scalar(), 3);
    b.target_add(dot);
    b.set_results({});

    compute_activity(m, fn);
    const AdResult ad = build_reverse_ad(m, fn);
    layout_values(m);

    WasmEmitOptions opt;
    opt.emit_simd128 = false;
    opt.fwd_fn = ad.fwd_fn;
    opt.bwd_fn = ad.bwd_fn;
    const WasmEmitResult res = emit_stanlir_wasm(m, opt);
    check(res.ok, "run bounds emit ok: " + res.reason);
    const WasmValidation v = validate_wasm_binary(res.wasm_bytes, false);
    check(v.ok, "run bounds valid: " + v.error);
    check(v.import_funcs.count("check_index") == 1,
          "run bounds imports check_index");
  }

  // Sibling loop local reuse: 20 sequential loops must stay far below V8's cap
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(4), true, true);
    const ValueId lo = b.constant_i32(0);
    const ValueId hi = b.constant_i32(3);
    for (int k = 0; k < 20; ++k) {
      b.for_loop(lo, hi, {}, [&](ValueId iv, const std::vector<ValueId>&) {
        const ValueId e = b.extract(x, {iv});
        b.target_add(e);
        return std::vector<ValueId>{};
      });
    }
    b.set_results({});
    layout_values(m);

    WasmEmitOptions opt;
    opt.emit_simd128 = false;
    opt.fwd_fn = fn;
    const WasmEmitResult res = emit_stanlir_wasm(m, opt);
    check(res.ok, "sibling loops emit ok: " + res.reason);
    const WasmValidation v = validate_wasm_binary(res.wasm_bytes, false);
    check(v.ok, "sibling loops valid: " + v.error);
    // Each promoted slot owns one local by design; the temporaries of the
    // 20 loops must share theirs.
    const uint32_t temps = v.max_func_locals - res.stats.slots_in_locals;
    check(temps < 40, "sibling loops reuse locals (temporaries=" +
                          std::to_string(temps) + ")");
  }
}

// ---------------------------------------------------------------------------
// The passes that the emitter keeps for a kForBlock loop with a constant
// trip count must cover every pass that the run time dispatch can take with
// the same B. A 32-trip loop whose bounds are defined inside a branch (for
// example bernoulli_logit_lpmf(head(y, 32) | ...) under `if (a > 0)`) runs
// with B = 64, so it takes no full block and needs the tail pass. When the
// emitter decided with B = 32 it dropped the tail and scalar passes, and the
// loop added nothing to the target.
void test_block_trip_plan_matches_dispatch() {
  for (int W : {1, 2}) {
    for (bool const_bounds : {false, true}) {
      for (int64_t lo : {int64_t{1}, int64_t{0}, int64_t{-5}}) {
        for (int64_t trip = 0; trip <= 300; ++trip) {
          const WasmBlockTripPlan p =
              wasm_block_trip_plan(true, lo, lo + trip - 1, const_bounds, W);
          const std::string tag =
              "W=" + std::to_string(W) +
              " const_bounds=" + std::to_string(const_bounds) +
              " lo=" + std::to_string(lo) + " trip=" + std::to_string(trip);
          check(p.trip == trip, "trip count: " + tag);
          const int64_t want_B = (const_bounds && trip < kBlockLanes)
                                     ? (trip & ~int64_t{3})
                                     : kBlockLanes;
          check(p.B == want_B, "B as vm_run_block_for: " + tag);
          // The run time dispatch in emit_block_for, with B = p.B.
          const bool ok = p.i32_ok && trip >= 9 && trip >= p.B;
          int64_t t = 0;
          bool full = false, tail = false, scalar = false;
          while (ok && p.B > 0 && t + p.B <= trip) {
            t += p.B;
            full = true;
          }
          // The unified 4-lane tail after full 64-lane blocks belongs to the
          // full pass and runs only when the full pass exists.
          if (full && p.B == kBlockLanes && ((trip - t) & ~int64_t{3}) >= 4)
            t += (trip - t) & ~int64_t{3};
          const int64_t nt = (trip - t) & -int64_t{W};
          if (p.i32_ok && nt > 0 && nt <= kBlockLanes) {
            t += nt;
            tail = true;
          }
          if (t < trip) scalar = true;
          check(!full || p.need_full, "full pass reachable: " + tag);
          check(!tail || p.need_tail, "tail pass reachable: " + tag);
          check(!scalar || p.need_scalar, "scalar pass reachable: " + tag);
        }
      }
    }
  }
  // The case from the review: a branch-local 32-trip loop.
  const WasmBlockTripPlan branch = wasm_block_trip_plan(true, 1, 32, false, 2);
  check(branch.B == kBlockLanes && !branch.need_full && branch.need_tail,
        "branch-local 32-trip loop: B = 64 and the tail pass is kept");
  const WasmBlockTripPlan top = wasm_block_trip_plan(true, 1, 32, true, 2);
  check(top.B == 32 && top.need_full && !top.need_tail && !top.need_scalar,
        "top-level 32-trip loop: one full block of 32 lanes");
  const WasmBlockTripPlan unknown = wasm_block_trip_plan(false, 0, 0, true, 2);
  check(unknown.need_full && unknown.need_tail && unknown.need_scalar,
        "unknown trip count keeps every pass");
}

#ifdef STANLI_EMBED_STANC
// A density loop over 32 constant trips inside a branch emits and validates
// with every pass that its run time dispatch reaches.
bool is_top_level_const(const Module& m, uint32_t fn, ValueId v) {
  for (OpId oi : m.region(m.functions[fn].body).ops) {
    const ir::Op op = m.op(oi);
    if (op.n_out == 1 && m.out(op, 0) == v) return op.kind == OpKind::Const;
  }
  return false;
}

// Whether a kForBlock For anywhere in function fn has a bound that is not
// a top-level Const (the case where the block width stays 64).
bool has_branch_local_block_loop(const Module& m, uint32_t fn, RegionId r) {
  for (OpId oi : m.region(r).ops) {
    const ir::Op op = m.op(oi);
    if (op.kind == OpKind::For && (op.law & kForBlock) != 0 &&
        (!is_top_level_const(m, fn, m.in(op, 0)) ||
         !is_top_level_const(m, fn, m.in(op, 1))))
      return true;
    for (int k = 0; k < op.n_regions; ++k)
      if (has_branch_local_block_loop(m, fn, op.region_id(k))) return true;
  }
  return false;
}

void test_branch_local_short_density_loop() {
  WasmEmitStats stats;
  const auto prog = check_compiled_stan_model(
      "branch_local_32_trip",
      R"(
      data { int<lower=1> N; array[N] int<lower=0,upper=1> y; vector[N] x; }
      parameters { real a; }
      model {
        a ~ normal(0, 1);
        if (a > 0)
          target += bernoulli_logit_lpmf(head(y, 32) | head(x, 32) + a);
      }
      )",
      R"({"N": 40, "y": [0,1,0,1,1,0,1,0,0,1,1,1,0,0,1,0,
          0,1,0,1,1,0,1,0,0,1,1,1,0,0,1,0,1,1,0,0,1,0,1,0],
          "x": [-1.5,-1.3,-1.1,-0.9,-0.7,-0.5,-0.3,-0.1,0.1,0.3,0.5,0.7,
                0.9,1.1,1.3,1.5,-1.5,-1.3,-1.1,-0.9,-0.7,-0.5,-0.3,-0.1,
                0.1,0.3,0.5,0.7,0.9,1.1,1.3,1.5,0.2,0.4,0.6,0.8,1.0,1.2,
                1.4,1.6]})",
      /*expect_simd_ops=*/false, &stats);
  // The model must reach the case: a block loop whose bounds the branch
  // defines, so that it runs with B = 64 and only the tail pass.
  check(stats.block_loops >= 1, "branch_local_32_trip: a block loop emitted");
  bool branch_local = false;
  if (prog && prog->module)
    for (uint32_t f : {prog->ad.fwd_fn, prog->plain_fn})
      if (f != kNone && has_branch_local_block_loop(
                            *prog->module, f, prog->module->functions[f].body))
        branch_local = true;
  check(branch_local,
        "branch_local_32_trip: the block loop's bounds are not top-level");
}
#endif

}  // namespace

int main() {
  test_block_trip_plan_matches_dispatch();
  test_synthetic_ops_and_block_simd();
  test_control_flow_effects_and_fallback();
  test_simd_probe_and_opcodes();
  test_loop_carried_swap_and_compensated_rules();
  test_run_bounds_checks_and_local_reuse();
#ifdef STANLI_EMBED_STANC
  test_real_stan_models();
  test_branch_local_short_density_loop();
#endif
  return finish("test_stanlir_wasm_emit");
}
