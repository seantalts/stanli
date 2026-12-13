// Zero-dependency C++ StanLIR-Core -> WebAssembly binary emitter.
// See stanlir_wasm_emit.hpp for the ABI and WasmExecCtx layout.
#include <stanli/stanlir_wasm_emit.hpp>

#include <stanli/stanli_jit.h>
#include <stanli/stanlir_block_plan.hpp>

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <functional>
#include <set>
#include <unordered_set>
#include <utility>
#include <vector>

namespace stanli {
namespace ir {

namespace {

// ---------------------------------------------------------------------------
// WebAssembly binary encoding constants (WASM 1.0 + SIMD128)

constexpr uint8_t kValI32 = 0x7f;
constexpr uint8_t kValI64 = 0x7e;
constexpr uint8_t kValF64 = 0x7c;
constexpr uint8_t kValV128 = 0x7b;
constexpr uint8_t kBlockVoid = 0x40;

constexpr uint8_t kSecType = 1;
constexpr uint8_t kSecImport = 2;
constexpr uint8_t kSecFunction = 3;
constexpr uint8_t kSecExport = 7;
constexpr uint8_t kSecCode = 10;

// Control flow
constexpr uint8_t kOpBlock = 0x02;
constexpr uint8_t kOpLoop = 0x03;
constexpr uint8_t kOpIf = 0x04;
constexpr uint8_t kOpElse = 0x05;
constexpr uint8_t kOpEnd = 0x0b;
constexpr uint8_t kOpBr = 0x0c;
constexpr uint8_t kOpBrIf = 0x0d;
constexpr uint8_t kOpReturn = 0x0f;
constexpr uint8_t kOpCall = 0x10;
constexpr uint8_t kOpDrop = 0x1a;
constexpr uint8_t kOpSelect = 0x1b;

// Locals
constexpr uint8_t kOpLocalGet = 0x20;
constexpr uint8_t kOpLocalSet = 0x21;
constexpr uint8_t kOpLocalTee = 0x22;

// Memory
constexpr uint8_t kOpI32Load = 0x28;
constexpr uint8_t kOpI64Load = 0x29;
constexpr uint8_t kOpF64Load = 0x2b;
constexpr uint8_t kOpI32Store = 0x36;
constexpr uint8_t kOpI64Store = 0x37;
constexpr uint8_t kOpF64Store = 0x39;

// Constants
constexpr uint8_t kOpI32Const = 0x41;
constexpr uint8_t kOpI64Const = 0x42;
constexpr uint8_t kOpF64Const = 0x44;

// i32 comparisons & arithmetic
constexpr uint8_t kOpI32Eqz = 0x45;
constexpr uint8_t kOpI32Ne = 0x47;
constexpr uint8_t kOpI32LtS = 0x48;
constexpr uint8_t kOpI32GtS = 0x4a;
constexpr uint8_t kOpI32GeS = 0x4e;
constexpr uint8_t kOpI32Add = 0x6a;
constexpr uint8_t kOpI32Sub = 0x6b;
constexpr uint8_t kOpI32Mul = 0x6c;
constexpr uint8_t kOpI32And = 0x71;
constexpr uint8_t kOpI32Or = 0x72;
constexpr uint8_t kOpI32Shl = 0x74;

// i64 comparisons & arithmetic
constexpr uint8_t kOpI64Eq = 0x51;
constexpr uint8_t kOpI64LtS = 0x53;
constexpr uint8_t kOpI64GtS = 0x55;
constexpr uint8_t kOpI64LeS = 0x57;
constexpr uint8_t kOpI64GeS = 0x59;
constexpr uint8_t kOpI64Add = 0x7c;
constexpr uint8_t kOpI64Sub = 0x7d;
constexpr uint8_t kOpI64And = 0x83;
constexpr uint8_t kOpI64Or = 0x84;
constexpr uint8_t kOpI64Xor = 0x85;
constexpr uint8_t kOpI64Shl = 0x86;
constexpr uint8_t kOpI64ShrS = 0x87;
constexpr uint8_t kOpI64ShrU = 0x88;

// f64 comparisons & arithmetic
constexpr uint8_t kOpF64Eq = 0x61;
constexpr uint8_t kOpF64Ne = 0x62;
constexpr uint8_t kOpF64Lt = 0x63;
constexpr uint8_t kOpF64Gt = 0x64;
constexpr uint8_t kOpF64Le = 0x65;
constexpr uint8_t kOpF64Ge = 0x66;
constexpr uint8_t kOpF64Abs = 0x99;
constexpr uint8_t kOpF64Neg = 0x9a;
constexpr uint8_t kOpF64Ceil = 0x9b;
constexpr uint8_t kOpF64Floor = 0x9c;
constexpr uint8_t kOpF64Trunc = 0x9d;
constexpr uint8_t kOpF64Sqrt = 0x9f;
constexpr uint8_t kOpF64Add = 0xa0;
constexpr uint8_t kOpF64Sub = 0xa1;
constexpr uint8_t kOpF64Mul = 0xa2;
constexpr uint8_t kOpF64Div = 0xa3;

// Conversions
constexpr uint8_t kOpI32WrapI64 = 0xa7;
constexpr uint8_t kOpI32TruncF64S = 0xaa;
constexpr uint8_t kOpI64TruncF64S = 0xb0;
constexpr uint8_t kOpI64ExtendI32S = 0xac;
constexpr uint8_t kOpF64ConvertI32S = 0xb7;
constexpr uint8_t kOpF64ConvertI32U = 0xb8;
constexpr uint8_t kOpF64ConvertI64S = 0xb9;

// SIMD128 prefix and sub-opcodes (LEB128-encoded after 0xfd)
constexpr uint8_t kOpSimdPrefix = 0xfd;
constexpr uint32_t kSimdV128Load = 0x00;
constexpr uint32_t kSimdV128Store = 0x0b;
constexpr uint32_t kSimdV128Const = 0x0c;
constexpr uint32_t kSimdF64x2Splat = 0x14;
constexpr uint32_t kSimdF64x2ExtractLane = 0x21;
constexpr uint32_t kSimdF64x2ReplaceLane = 0x22;
constexpr uint32_t kSimdF64x2Eq = 0x47;
constexpr uint32_t kSimdF64x2Ne = 0x48;
constexpr uint32_t kSimdF64x2Lt = 0x49;
constexpr uint32_t kSimdF64x2Gt = 0x4a;
constexpr uint32_t kSimdF64x2Le = 0x4b;
constexpr uint32_t kSimdF64x2Ge = 0x4c;
constexpr uint32_t kSimdV128Not = 0x4d;
constexpr uint32_t kSimdV128And = 0x4e;
constexpr uint32_t kSimdV128Or = 0x50;
constexpr uint32_t kSimdV128Bitselect = 0x52;
constexpr uint32_t kSimdV128AnyTrue = 0x53;
constexpr uint32_t kSimdF64x2Ceil = 0x74;
constexpr uint32_t kSimdF64x2Floor = 0x75;
constexpr uint32_t kSimdF64x2Trunc = 0x7a;
constexpr uint32_t kSimdF64x2Abs = 0xec;
constexpr uint32_t kSimdF64x2Neg = 0xed;
constexpr uint32_t kSimdF64x2Sqrt = 0xef;
constexpr uint32_t kSimdF64x2Add = 0xf0;
constexpr uint32_t kSimdF64x2Sub = 0xf1;
constexpr uint32_t kSimdF64x2Mul = 0xf2;
constexpr uint32_t kSimdF64x2Div = 0xf3;

// WasmExecCtx field byte offsets (verified by static_assert in header)
constexpr uint32_t kOffVals =
    static_cast<uint32_t>(offsetof(WasmExecCtx, vals));
constexpr uint32_t kOffAdj = static_cast<uint32_t>(offsetof(WasmExecCtx, adj));
constexpr uint32_t kOffData =
    static_cast<uint32_t>(offsetof(WasmExecCtx, data));
constexpr uint32_t kOffPool =
    static_cast<uint32_t>(offsetof(WasmExecCtx, pool));
constexpr uint32_t kOffScratch =
    static_cast<uint32_t>(offsetof(WasmExecCtx, scratch));
constexpr uint32_t kOffTapeF64 =
    static_cast<uint32_t>(offsetof(WasmExecCtx, tape_f64));
constexpr uint32_t kOffTapeBits =
    static_cast<uint32_t>(offsetof(WasmExecCtx, tape_bits));
constexpr uint32_t kOffTapeTrips =
    static_cast<uint32_t>(offsetof(WasmExecCtx, tape_trips));
constexpr uint32_t kOffStatus =
    static_cast<uint32_t>(offsetof(WasmExecCtx, status));
constexpr uint32_t kOffTapeF64Top =
    static_cast<uint32_t>(offsetof(WasmExecCtx, tape_f64_top));
constexpr uint32_t kOffTapeF64Cap =
    static_cast<uint32_t>(offsetof(WasmExecCtx, tape_f64_cap));
constexpr uint32_t kOffTapeF64Cur =
    static_cast<uint32_t>(offsetof(WasmExecCtx, tape_f64_cur));
constexpr uint32_t kOffTapeBitTop =
    static_cast<uint32_t>(offsetof(WasmExecCtx, tape_bit_top));
constexpr uint32_t kOffTapeBitCap =
    static_cast<uint32_t>(offsetof(WasmExecCtx, tape_bit_cap));
constexpr uint32_t kOffTapeBitCur =
    static_cast<uint32_t>(offsetof(WasmExecCtx, tape_bit_cur));
constexpr uint32_t kOffTapeTripTop =
    static_cast<uint32_t>(offsetof(WasmExecCtx, tape_trip_top));
constexpr uint32_t kOffTapeTripCap =
    static_cast<uint32_t>(offsetof(WasmExecCtx, tape_trip_cap));
constexpr uint32_t kOffTapeTripCur =
    static_cast<uint32_t>(offsetof(WasmExecCtx, tape_trip_cur));
constexpr uint32_t kOffLp = static_cast<uint32_t>(offsetof(WasmExecCtx, lp));
constexpr uint32_t kOffLpComp =
    static_cast<uint32_t>(offsetof(WasmExecCtx, lp_comp));
constexpr uint32_t kOffLpAdj =
    static_cast<uint32_t>(offsetof(WasmExecCtx, lp_adj));

// ---------------------------------------------------------------------------
// Byte buffer & LEB128 writer

struct WasmBuf {
  std::vector<uint8_t> bytes;

  void u8(uint8_t b) { bytes.push_back(b); }

  void u32(uint32_t v) {
    do {
      uint8_t b = static_cast<uint8_t>(v & 0x7fu);
      v >>= 7;
      if (v != 0) b |= 0x80u;
      bytes.push_back(b);
    } while (v != 0);
  }

  void i32(int32_t v) {
    bool more = true;
    while (more) {
      uint8_t b = static_cast<uint8_t>(v & 0x7f);
      v >>= 7;
      if ((v == 0 && (b & 0x40) == 0) || (v == -1 && (b & 0x40) != 0))
        more = false;
      else
        b |= 0x80u;
      bytes.push_back(b);
    }
  }

  void i64(int64_t v) {
    bool more = true;
    while (more) {
      uint8_t b = static_cast<uint8_t>(v & 0x7f);
      v >>= 7;
      if ((v == 0 && (b & 0x40) == 0) || (v == -1 && (b & 0x40) != 0))
        more = false;
      else
        b |= 0x80u;
      bytes.push_back(b);
    }
  }

  void f64(double d) {
    uint8_t raw[8];
    std::memcpy(raw, &d, 8);
    bytes.insert(bytes.end(), raw, raw + 8);
  }

  void str(std::string_view s) {
    u32(static_cast<uint32_t>(s.size()));
    bytes.insert(bytes.end(), s.begin(), s.end());
  }

  void raw(const std::vector<uint8_t>& other) {
    bytes.insert(bytes.end(), other.begin(), other.end());
  }

  void section(uint8_t id, const WasmBuf& payload) {
    if (payload.bytes.empty()) return;
    u8(id);
    u32(static_cast<uint32_t>(payload.bytes.size()));
    raw(payload.bytes);
  }

  // Instruction helpers
  void local_get(uint32_t idx) {
    u8(kOpLocalGet);
    u32(idx);
  }
  void local_set(uint32_t idx) {
    u8(kOpLocalSet);
    u32(idx);
  }
  void local_tee(uint32_t idx) {
    u8(kOpLocalTee);
    u32(idx);
  }
  void i32_const(int32_t v) {
    u8(kOpI32Const);
    i32(v);
  }
  void i64_const(int64_t v) {
    u8(kOpI64Const);
    i64(v);
  }
  void f64_const(double d) {
    u8(kOpF64Const);
    f64(d);
  }
  void i32_load(uint32_t offset = 0, uint32_t align = 2) {
    u8(kOpI32Load);
    u32(align);
    u32(offset);
  }
  void i32_store(uint32_t offset = 0, uint32_t align = 2) {
    u8(kOpI32Store);
    u32(align);
    u32(offset);
  }
  void i64_load(uint32_t offset = 0, uint32_t align = 3) {
    u8(kOpI64Load);
    u32(align);
    u32(offset);
  }
  void i64_store(uint32_t offset = 0, uint32_t align = 3) {
    u8(kOpI64Store);
    u32(align);
    u32(offset);
  }
  void f64_load(uint32_t offset = 0, uint32_t align = 3) {
    u8(kOpF64Load);
    u32(align);
    u32(offset);
  }
  void f64_store(uint32_t offset = 0, uint32_t align = 3) {
    u8(kOpF64Store);
    u32(align);
    u32(offset);
  }
  void simd(uint32_t subop) {
    u8(kOpSimdPrefix);
    u32(subop);
  }
  void v128_load(uint32_t offset = 0, uint32_t align = 3) {
    simd(kSimdV128Load);
    u32(align);
    u32(offset);
  }
  void v128_store(uint32_t offset = 0, uint32_t align = 3) {
    simd(kSimdV128Store);
    u32(align);
    u32(offset);
  }
  void v128_const_zero() {
    simd(kSimdV128Const);
    for (int i = 0; i < 16; ++i) u8(0);
  }
  void f64x2_const(double lo, double hi) {
    simd(kSimdV128Const);
    f64(lo);
    f64(hi);
  }
  void f64x2_extract(uint8_t lane) {
    simd(kSimdF64x2ExtractLane);
    u8(lane);
  }
  // Open structured blocks (block, loop, if), for branch depths.
  uint32_t depth = 0;
  void block(uint8_t bt = kBlockVoid) {
    u8(kOpBlock);
    u8(bt);
    ++depth;
  }
  void loop(uint8_t bt = kBlockVoid) {
    u8(kOpLoop);
    u8(bt);
    ++depth;
  }
  void if_(uint8_t bt = kBlockVoid) {
    u8(kOpIf);
    u8(bt);
    ++depth;
  }
  void else_() { u8(kOpElse); }
  void end() {
    u8(kOpEnd);
    --depth;
  }
  void br(uint32_t d) {
    u8(kOpBr);
    u32(d);
  }
  void br_if(uint32_t d) {
    u8(kOpBrIf);
    u32(d);
  }
};

// ---------------------------------------------------------------------------
// Imported C runtime helper catalog (only referenced imports are emitted)

enum class ImportId : uint8_t {
  MathUnary = 0,
  MathTernary,
  TableValue,
  TablePullback,
  BinaryValue,
  BinaryPullback,
  TernaryPullback,
  CallKernel,
  BlockUnary,
  BlockBinary,
  TapeGrow,
  Message,
  CheckIndex,
  DotValue,
  DotPullback,
  CastI32Fail,
  TapeUnderflow,
  Count_
};
constexpr size_t kImportCount = static_cast<size_t>(ImportId::Count_);
static_assert(kImportCount < 128, "ImportId must fit in 1-byte LEB128");

struct FuncSig {
  std::vector<uint8_t> params;
  std::vector<uint8_t> results;
  bool operator==(const FuncSig& o) const {
    return params == o.params && results == o.results;
  }
};

struct ImportSpec {
  const char* name;
  std::initializer_list<uint8_t> params;
  std::initializer_list<uint8_t> results;
};

const ImportSpec& import_spec(ImportId id) {
  static const ImportSpec kSpecs[kImportCount] = {
      {"math_unary", {kValI32, kValI32, kValF64}, {kValF64}},
      {"math_ternary",
       {kValI32, kValI32, kValF64, kValF64, kValF64},
       {kValF64}},
      {"table_value", {kValI32, kValI32, kValF64, kValI32}, {kValI32}},
      {"table_pullback",
       {kValI32, kValF64, kValF64, kValF64, kValF64},
       {kValF64}},
      {"binary_value",
       {kValI32, kValI32, kValF64, kValF64, kValI32},
       {kValI32}},
      {"binary_pullback",
       {kValI32, kValI32, kValF64, kValF64, kValF64, kValF64, kValI32},
       {}},
      {"ternary_pullback",
       {kValI32, kValF64, kValF64, kValF64, kValF64, kValF64, kValI32},
       {}},
      {"call_kernel", {kValI32, kValI32, kValI32}, {kValI32}},
      {"block_unary", {kValI32, kValI32, kValI32, kValI32}, {}},
      {"block_binary", {kValI32, kValI32, kValI32, kValI32, kValI32}, {}},
      {"tape_grow", {kValI32, kValI32, kValI64}, {kValI32}},
      {"message", {kValI32, kValI32, kValI32}, {kValI32}},
      {"check_index", {kValI32, kValF64, kValI64, kValI32}, {kValI32}},
      {"dot_value", {kValI32, kValI32, kValI64, kValI32}, {kValF64}},
      {"dot_pullback", {kValI32, kValI32, kValI64, kValF64}, {}},
      {"cast_i32_fail", {kValI32}, {kValI32}},
      {"tape_underflow", {kValI32, kValI32}, {kValI32}},
  };
  return kSpecs[static_cast<size_t>(id)];
}

enum class RetKind : uint8_t { F64Lp, Void, I32Status };

// The most locals that the WebAssembly JS API lets one function declare.
constexpr size_t kWasmMaxFunctionLocals = 50000;

struct EmittedFunc {
  std::string export_name;
  FuncSig sig;
  std::vector<uint8_t> local_types;  // excluding params
  WasmBuf code;
  std::vector<std::pair<size_t, ImportId>> call_fixups;
};

// ---------------------------------------------------------------------------
// Per-function StanLIR-Core -> WASM compiler

class FuncEmitter {
 public:
  FuncEmitter(const Module& m, uint32_t fn_idx, RetKind ret_kind,
              bool emit_simd128, std::array<bool, kImportCount>& used_imports,
              WasmEmitStats& stats, int64_t& scratch_doubles,
              const std::unordered_set<int64_t>* slot_candidates,
              std::unordered_set<int64_t>* slot_demoted)
      : m_(m),
        fn_idx_(fn_idx),
        fn_(m.functions[fn_idx]),
        ret_kind_(ret_kind),
        simd_(emit_simd128),
        used_imports_(used_imports),
        stats_(stats),
        scratch_doubles_(scratch_doubles),
        slot_candidates_(slot_candidates),
        slot_demoted_(slot_demoted) {}

  bool emit(EmittedFunc* out, std::string* err) {
    out_ = out;
    err_ = err;

    // Parameter indices
    l_ctx_ = 0;
    uint32_t next = 1;
    if (ret_kind_ == RetKind::Void) {
      l_seed_ = 1;
      next = 2;
    }
    param_count_ = next;

    // Fixed cached base pointer locals
    l_vals_ = alloc_local(kValI32);
    l_adj_ = alloc_local(kValI32);
    l_data_ = alloc_local(kValI32);
    l_pool_ = alloc_local(kValI32);
    l_scratch_ = alloc_local(kValI32);

    // Reusable temp locals
    l_i0_ = alloc_local(kValI32);
    l_i1_ = alloc_local(kValI32);
    l_i2_ = alloc_local(kValI32);
    l_i3_ = alloc_local(kValI32);
    l_k0_ = alloc_local(kValI64);
    l_k1_ = alloc_local(kValI64);
    l_f0_ = alloc_local(kValF64);
    l_f1_ = alloc_local(kValF64);
    l_f2_ = alloc_local(kValF64);
    l_f3_ = alloc_local(kValF64);
    l_f4_ = alloc_local(kValF64);
    l_f5_ = alloc_local(kValF64);
    if (simd_) {
      l_v0_ = alloc_local(kValV128);
      l_v1_ = alloc_local(kValV128);
    }

    // Prologue: load base pointers from WasmExecCtx
    WasmBuf& c = out_->code;
    c.local_get(l_ctx_);
    c.i32_load(kOffVals);
    c.local_set(l_vals_);
    c.local_get(l_ctx_);
    c.i32_load(kOffAdj);
    c.local_set(l_adj_);
    c.local_get(l_ctx_);
    c.i32_load(kOffData);
    c.local_set(l_data_);
    c.local_get(l_ctx_);
    c.i32_load(kOffPool);
    c.local_set(l_pool_);
    c.local_get(l_ctx_);
    c.i32_load(kOffScratch);
    c.local_set(l_scratch_);
    c.local_get(l_ctx_);
    c.i32_const(0);
    c.i32_store(kOffStatus);
    // The target and its compensation live in locals; spill_lp() writes
    // them back before a C helper that may read them and before a return.
    l_lp_ = alloc_local(kValF64);
    l_lpc_ = alloc_local(kValF64);
    reload_lp();
    index_defs(fn_.body);

    // For run_backward(ctx, seed), store seed into ctx->lp_adj.
    if (ret_kind_ == RetKind::Void) {
      c.local_get(l_ctx_);
      c.local_get(l_seed_);
      c.f64_store(kOffLpAdj);
    }

    // Emit function body region.
    if (!emit_region(fn_.body)) return false;

    // Epilogue: fold lp_comp into lp for forward functions and return result.
    spill_lp();
    if (ret_kind_ == RetKind::F64Lp) {
      c.local_get(l_ctx_);
      c.local_get(l_ctx_);
      c.f64_load(kOffLp);
      c.local_get(l_ctx_);
      c.f64_load(kOffLpComp);
      c.u8(kOpF64Add);
      c.local_tee(l_f0_);
      c.f64_store(kOffLp);
      c.local_get(l_ctx_);
      c.f64_const(0.0);
      c.f64_store(kOffLpComp);
      c.local_get(l_f0_);
    } else if (ret_kind_ == RetKind::I32Status) {
      c.i32_const(0);
    }
    c.end();
    return true;
  }

 private:
  uint32_t alloc_local(uint8_t type) {
    const uint32_t idx =
        param_count_ + static_cast<uint32_t>(out_->local_types.size());
    out_->local_types.push_back(type);
    return idx;
  }

  std::vector<uint32_t>& free_pool(uint8_t type) {
    if (type == kValI32) return free_i32_;
    if (type == kValI64) return free_i64_;
    if (type == kValF64) return free_f64_;
    return free_v128_;
  }

  uint32_t acquire_local(uint8_t type) {
    auto& pool = free_pool(type);
    if (!pool.empty()) {
      const uint32_t idx = pool.back();
      pool.pop_back();
      return idx;
    }
    return alloc_local(type);
  }

  void release_local(uint8_t type, uint32_t idx) {
    free_pool(type).push_back(idx);
  }

  struct LocalGuard {
    FuncEmitter* e;
    uint8_t type;
    uint32_t idx;
    LocalGuard(FuncEmitter* em, uint8_t t)
        : e(em), type(t), idx(em->acquire_local(t)) {}
    ~LocalGuard() { e->release_local(type, idx); }
    LocalGuard(const LocalGuard&) = delete;
    LocalGuard& operator=(const LocalGuard&) = delete;
    operator uint32_t() const { return idx; }
  };

  bool fail(const std::string& msg) {
    if (err_) *err_ = msg;
    return false;
  }

  // The helpers that compute a function of their arguments and never read
  // or write the target.
  static bool reads_no_target(ImportId id) {
    switch (id) {
      case ImportId::MathUnary:
      case ImportId::MathTernary:
      case ImportId::TableValue:
      case ImportId::TablePullback:
      case ImportId::BinaryValue:
      case ImportId::BinaryPullback:
      case ImportId::TernaryPullback:
      case ImportId::BlockUnary:
      case ImportId::BlockBinary:
      case ImportId::DotValue:
      case ImportId::DotPullback:
        return true;
      default:
        return false;
    }
  }

  void emit_call(ImportId id) {
    used_imports_[static_cast<size_t>(id)] = true;
    // The arguments are on the stack already, so the target goes through
    // the locals without touching it.
    const bool spill = !reads_no_target(id) && l_lp_ != 0;
    if (spill) spill_lp();
    out_->code.u8(kOpCall);
    out_->call_fixups.emplace_back(out_->code.bytes.size(), id);
    out_->code.u8(static_cast<uint8_t>(id));
    if (spill) reload_lp();
  }

  void spill_lp() {
    WasmBuf& c = out_->code;
    c.local_get(l_ctx_);
    c.local_get(l_lp_);
    c.f64_store(kOffLp);
    c.local_get(l_ctx_);
    c.local_get(l_lpc_);
    c.f64_store(kOffLpComp);
  }
  void reload_lp() {
    WasmBuf& c = out_->code;
    c.local_get(l_ctx_);
    c.f64_load(kOffLp);
    c.local_set(l_lp_);
    c.local_get(l_ctx_);
    c.f64_load(kOffLpComp);
    c.local_set(l_lpc_);
  }

  // The op that defines each value of the function, for int_range.
  void index_defs(RegionId r) {
    for (OpId oi : m_.region(r).ops) {
      const Op op = m_.op(oi);
      for (int k = 0; k < op.n_out; ++k) def_[m_.out(op, k).v] = oi;
      for (int k = 0; k < op.n_regions; ++k) index_defs(op.region_id(k));
    }
  }
  // Integer bounds [lo, hi] that v takes on every run: an integer
  // constant, the counter of a For over constant bounds, or one of those
  // plus or minus a constant.
  bool int_range(ValueId v, int64_t* lo, int64_t* hi, int depth = 0) const {
    if (depth > 4) return false;
    if (auto it = iv_range_.find(v.v); it != iv_range_.end()) {
      *lo = it->second.first;
      *hi = it->second.second;
      return true;
    }
    auto it = def_.find(v.v);
    if (it == def_.end()) return false;
    const Op d = m_.op(it->second);
    if (d.kind == OpKind::Const && val_len(v) == 1 && d.aux < m_.pool.size()) {
      const double x = m_.pool[d.aux];
      if (!(x == std::trunc(x)) || std::fabs(x) > 1e15) return false;
      *lo = *hi = static_cast<int64_t>(x);
      return true;
    }
    if (d.kind == OpKind::Binary &&
        (static_cast<BinaryOp>(d.sub) == BinaryOp::IAdd ||
         static_cast<BinaryOp>(d.sub) == BinaryOp::ISub)) {
      int64_t al, ah, bl, bh;
      if (!int_range(m_.in(d, 0), &al, &ah, depth + 1) ||
          !int_range(m_.in(d, 1), &bl, &bh, depth + 1))
        return false;
      if (static_cast<BinaryOp>(d.sub) == BinaryOp::IAdd) {
        *lo = al + bl;
        *hi = ah + bh;
      } else {
        *lo = al - bh;
        *hi = ah - bl;
      }
      return true;
    }
    return false;
  }

  void emit_error_return() {
    WasmBuf& c = out_->code;
    spill_lp();
    c.local_get(l_ctx_);
    c.i32_const(1);
    c.i32_store(kOffStatus);
    if (ret_kind_ == RetKind::F64Lp) {
      c.local_get(l_ctx_);
      c.f64_const(0.0);
      c.f64_store(kOffLpComp);
      c.f64_const(0.0);
    } else if (ret_kind_ == RetKind::I32Status) {
      c.i32_const(1);
    }
    c.u8(kOpReturn);
  }

  // A check failed: push the helper's arguments, call it (it records the
  // error) and return the error.
  void emit_check_failed(ImportId id, const std::function<void()>& push_args) {
    WasmBuf& c = out_->code;
    push_args();
    emit_call(id);
    c.u8(kOpDrop);
    emit_error_return();
  }

  // Check top-of-stack i32 status != 0 and return early on error.
  void emit_check_status() {
    WasmBuf& c = out_->code;
    c.if_();
    emit_error_return();
    c.end();
  }

  int64_t val_len(ValueId v) const { return m_.types[v.v].size(); }

  int64_t val_off(ValueId v) const { return m_.val_offset[v.v]; }

  int64_t adj_off(ValueId v) const {
    if (v.v >= fn_.val_to_adj_cell.size()) return -1;
    const uint32_t cell = fn_.val_to_adj_cell[v.v];
    if (cell == kNone || cell >= fn_.adj_cell_offset.size()) return -1;
    return fn_.adj_cell_offset[cell];
  }

  int64_t comp_off(ValueId v) const {
    if (v.v >= fn_.val_to_adj_cell.size() || fn_.comp_cell.empty()) return -1;
    const uint32_t cell = fn_.val_to_adj_cell[v.v];
    if (cell == kNone || cell >= fn_.comp_cell.size()) return -1;
    const uint32_t comp = fn_.comp_cell[cell];
    if (comp == kNone || comp >= fn_.adj_cell_offset.size()) return -1;
    return fn_.adj_cell_offset[comp];
  }

  // Whether the scalar slot vals[off] lives in a WebAssembly local in this
  // emission. A slot is a candidate (promotable_slots) until the emission
  // reaches it through memory; emit_stanlir_wasm then emits the function
  // again without it.
  bool promoted(int64_t off) const {
    return slot_candidates_ && slot_candidates_->count(off) &&
           !slot_demoted_->count(off);
  }
  void touch_memory(uint32_t base_local, int64_t off) {
    if (base_local == l_vals_ && promoted(off)) slot_demoted_->insert(off);
  }
  uint32_t slot_local(int64_t off) {
    auto it = slot_local_.find(off);
    if (it != slot_local_.end()) return it->second;
    const uint32_t loc = alloc_local(kValF64);
    slot_local_.emplace(off, loc);
    return loc;
  }
  // The operands and results of a C helper that reads or writes them in
  // IrFrame::vals stay there.
  void keep_in_memory(const Op& op) {
    for (int k = 0; k < op.n_in; ++k)
      touch_memory(l_vals_, val_off(m_.in(op, k)));
    for (int k = 0; k < op.n_out; ++k)
      touch_memory(l_vals_, val_off(m_.out(op, k)));
  }
  // A scalar result: store_begin(y), push the f64, store_end(y).
  void store_begin(ValueId y) {
    if (!promoted(val_off(y))) push_addr(l_vals_, val_off(y));
  }
  void store_end(ValueId y) {
    if (promoted(val_off(y)))
      out_->code.local_set(slot_local(val_off(y)));
    else
      out_->code.f64_store();
  }
  // dst = src, for values of the same length.
  void copy_val(ValueId dst, ValueId src) {
    if (val_off(dst) == val_off(src)) return;
    if (val_len(dst) == 1) {
      store_begin(dst);
      load_val_scalar(src);
      store_end(dst);
      return;
    }
    emit_memcpy_f64(l_vals_, val_off(dst), l_vals_, val_off(src), val_len(dst));
  }

  // Element idx of v, whose length is 1 (any idx reads the value) or at
  // least idx + 1.
  void load_elem(ValueId v, uint32_t idx_local) {
    if (val_len(v) == 1) {
      load_val_scalar(v);
      return;
    }
    push_addr_idx(l_vals_, val_off(v), idx_local);
    out_->code.f64_load();
  }
  // for (idx = 0; idx < n; ++idx) { ... }, straight-line for n == 1. The
  // body may not branch out of the loop.
  void loop_begin(uint32_t idx, int64_t n) {
    WasmBuf& c = out_->code;
    c.i32_const(0);
    c.local_set(idx);
    if (n == 1) return;
    c.block();
    c.loop();
    c.local_get(idx);
    c.i32_const(static_cast<int32_t>(n));
    c.u8(kOpI32GeS);
    c.br_if(1);
  }
  void loop_end(uint32_t idx, int64_t n) {
    if (n == 1) return;
    WasmBuf& c = out_->code;
    c.local_get(idx);
    c.i32_const(1);
    c.u8(kOpI32Add);
    c.local_set(idx);
    c.br(0);
    c.end();
    c.end();
  }

  // Push byte address of base_local + elem_offset * 8.
  void push_addr(uint32_t base_local, int64_t elem_offset) {
    touch_memory(base_local, elem_offset);
    WasmBuf& c = out_->code;
    c.local_get(base_local);
    if (elem_offset != 0) {
      c.i32_const(static_cast<int32_t>(elem_offset * 8));
      c.u8(kOpI32Add);
    }
  }

  // Push byte address of base_local + (elem_offset + idx_local) * 8.
  void push_addr_idx(uint32_t base_local, int64_t elem_offset,
                     uint32_t idx_local) {
    touch_memory(base_local, elem_offset);
    WasmBuf& c = out_->code;
    c.local_get(base_local);
    if (elem_offset != 0) {
      c.i32_const(static_cast<int32_t>(elem_offset * 8));
      c.u8(kOpI32Add);
    }
    c.local_get(idx_local);
    c.i32_const(3);
    c.u8(kOpI32Shl);
    c.u8(kOpI32Add);
  }

  void load_val_scalar(ValueId v) {
    if (promoted(val_off(v))) {
      out_->code.local_get(slot_local(val_off(v)));
      return;
    }
    push_addr(l_vals_, val_off(v));
    out_->code.f64_load();
  }

  // Emit dst_base[dst_off..dst_off+n) = src_base[src_off..src_off+n).
  void emit_memcpy_f64(uint32_t dst_base, int64_t dst_off, uint32_t src_base,
                       int64_t src_off, int64_t n) {
    if (n <= 0) return;
    if (dst_base == src_base && dst_off == src_off) return;
    WasmBuf& c = out_->code;
    if (n == 1) {
      push_addr(dst_base, dst_off);
      push_addr(src_base, src_off);
      c.f64_load();
      c.f64_store();
      return;
    }
    if (simd_ && n == 2) {
      push_addr(dst_base, dst_off);
      push_addr(src_base, src_off);
      c.v128_load();
      c.v128_store();
      return;
    }
    LocalGuard idx(this, kValI32);
    c.i32_const(0);
    c.local_set(idx);
    if (simd_ && n >= 2) {
      const int64_t vec_end = n & ~int64_t{1};
      c.block();
      c.loop();
      c.local_get(idx);
      c.i32_const(static_cast<int32_t>(vec_end));
      c.u8(kOpI32GeS);
      c.br_if(1);
      push_addr_idx(dst_base, dst_off, idx);
      push_addr_idx(src_base, src_off, idx);
      c.v128_load();
      c.v128_store();
      c.local_get(idx);
      c.i32_const(2);
      c.u8(kOpI32Add);
      c.local_set(idx);
      c.br(0);
      c.end();
      c.end();
      if (n & 1) {
        push_addr(dst_base, dst_off + vec_end);
        push_addr(src_base, src_off + vec_end);
        c.f64_load();
        c.f64_store();
      }
      return;
    }
    c.block();
    c.loop();
    c.local_get(idx);
    c.i32_const(static_cast<int32_t>(n));
    c.u8(kOpI32GeS);
    c.br_if(1);
    push_addr_idx(dst_base, dst_off, idx);
    push_addr_idx(src_base, src_off, idx);
    c.f64_load();
    c.f64_store();
    c.local_get(idx);
    c.i32_const(1);
    c.u8(kOpI32Add);
    c.local_set(idx);
    c.br(0);
    c.end();
    c.end();
  }

  // Emit dst_base[dst_off..dst_off+n) = val_f64_local (or 0.0 when is_zero).
  void emit_fill_f64(uint32_t dst_base, int64_t dst_off, int64_t n,
                     uint32_t val_f64_local, bool is_zero = false) {
    if (n <= 0) return;
    WasmBuf& c = out_->code;
    if (n == 1) {
      push_addr(dst_base, dst_off);
      if (is_zero)
        c.f64_const(0.0);
      else
        c.local_get(val_f64_local);
      c.f64_store();
      return;
    }
    LocalGuard idx(this, kValI32);
    c.i32_const(0);
    c.local_set(idx);
    if (simd_ && n >= 2) {
      if (is_zero) {
        c.v128_const_zero();
      } else {
        c.local_get(val_f64_local);
        c.simd(kSimdF64x2Splat);
      }
      c.local_set(l_v0_);
      const int64_t vec_end = n & ~int64_t{1};
      c.block();
      c.loop();
      c.local_get(idx);
      c.i32_const(static_cast<int32_t>(vec_end));
      c.u8(kOpI32GeS);
      c.br_if(1);
      push_addr_idx(dst_base, dst_off, idx);
      c.local_get(l_v0_);
      c.v128_store();
      c.local_get(idx);
      c.i32_const(2);
      c.u8(kOpI32Add);
      c.local_set(idx);
      c.br(0);
      c.end();
      c.end();
      if (n & 1) {
        push_addr(dst_base, dst_off + vec_end);
        if (is_zero)
          c.f64_const(0.0);
        else
          c.local_get(val_f64_local);
        c.f64_store();
      }
      return;
    }
    c.block();
    c.loop();
    c.local_get(idx);
    c.i32_const(static_cast<int32_t>(n));
    c.u8(kOpI32GeS);
    c.br_if(1);
    push_addr_idx(dst_base, dst_off, idx);
    if (is_zero)
      c.f64_const(0.0);
    else
      c.local_get(val_f64_local);
    c.f64_store();
    c.local_get(idx);
    c.i32_const(1);
    c.u8(kOpI32Add);
    c.local_set(idx);
    c.br(0);
    c.end();
    c.end();
  }

  // Emit Knuth TwoSum compensated addition matching fold_add in
  // stanlir_interp.cpp: sum_addr (f64*), comp_addr (f64*), addend in
  // val_f64_local. Clobbers l_f1_..l_f4_; preserves l_f0_ and l_f5_.
  void emit_two_sum_into(uint32_t sum_addr_local, uint32_t comp_addr_local,
                         uint32_t val_f64_local) {
    WasmBuf& c = out_->code;
    constexpr double kInf = std::numeric_limits<double>::infinity();
    c.local_get(sum_addr_local);
    c.f64_load();
    c.local_set(l_f1_);  // c
    c.local_get(l_f1_);
    c.local_get(val_f64_local);
    c.u8(kOpF64Add);
    c.local_set(l_f2_);  // s
    c.local_get(sum_addr_local);
    c.local_get(l_f2_);
    c.f64_store();
    // if (std::isfinite(s))
    c.local_get(l_f2_);
    c.u8(kOpF64Abs);
    c.f64_const(kInf);
    c.u8(kOpF64Lt);
    c.if_();
    c.local_get(l_f2_);
    c.local_get(l_f1_);
    c.u8(kOpF64Sub);
    c.local_set(l_f3_);  // z
    c.local_get(l_f1_);
    c.local_get(l_f2_);
    c.local_get(l_f3_);
    c.u8(kOpF64Sub);
    c.u8(kOpF64Sub);
    c.local_get(val_f64_local);
    c.local_get(l_f3_);
    c.u8(kOpF64Sub);
    c.u8(kOpF64Add);
    c.local_set(l_f4_);  // err
    // if (!std::isfinite(err)) rescale by 0.5 and multiply by 2.0
    c.local_get(l_f4_);
    c.u8(kOpF64Abs);
    c.f64_const(kInf);
    c.u8(kOpF64Lt);
    c.u8(kOpI32Eqz);
    c.if_();
    c.local_get(l_f1_);
    c.f64_const(0.5);
    c.u8(kOpF64Mul);
    c.local_set(l_f1_);  // 0.5 * c
    c.local_get(l_f2_);
    c.f64_const(0.5);
    c.u8(kOpF64Mul);
    c.local_set(l_f2_);  // 0.5 * s
    c.local_get(l_f2_);
    c.local_get(l_f1_);
    c.u8(kOpF64Sub);
    c.local_set(l_f3_);  // z_h
    c.f64_const(2.0);
    c.local_get(l_f1_);
    c.local_get(l_f2_);
    c.local_get(l_f3_);
    c.u8(kOpF64Sub);
    c.u8(kOpF64Sub);
    c.local_get(val_f64_local);
    c.f64_const(0.5);
    c.u8(kOpF64Mul);
    c.local_get(l_f3_);
    c.u8(kOpF64Sub);
    c.u8(kOpF64Add);
    c.u8(kOpF64Mul);
    c.local_set(l_f4_);
    c.end();
    c.local_get(comp_addr_local);
    c.local_get(comp_addr_local);
    c.f64_load();
    c.local_get(l_f4_);
    c.u8(kOpF64Add);
    c.f64_store();
    c.end();
  }

  // emit_two_sum_into on a sum and a compensation held in locals.
  void emit_two_sum_locals(uint32_t sum_local, uint32_t comp_local,
                           uint32_t val_f64_local) {
    WasmBuf& c = out_->code;
    constexpr double kInf = std::numeric_limits<double>::infinity();
    c.local_get(sum_local);
    c.local_set(l_f1_);  // c
    c.local_get(l_f1_);
    c.local_get(val_f64_local);
    c.u8(kOpF64Add);
    c.local_tee(l_f2_);  // s
    c.local_set(sum_local);
    c.local_get(l_f2_);
    c.u8(kOpF64Abs);
    c.f64_const(kInf);
    c.u8(kOpF64Lt);
    c.if_();
    c.local_get(l_f2_);
    c.local_get(l_f1_);
    c.u8(kOpF64Sub);
    c.local_set(l_f3_);  // z
    c.local_get(l_f1_);
    c.local_get(l_f2_);
    c.local_get(l_f3_);
    c.u8(kOpF64Sub);
    c.u8(kOpF64Sub);
    c.local_get(val_f64_local);
    c.local_get(l_f3_);
    c.u8(kOpF64Sub);
    c.u8(kOpF64Add);
    c.local_set(l_f4_);  // err
    c.local_get(l_f4_);
    c.u8(kOpF64Abs);
    c.f64_const(kInf);
    c.u8(kOpF64Lt);
    c.u8(kOpI32Eqz);
    c.if_();
    c.local_get(l_f1_);
    c.f64_const(0.5);
    c.u8(kOpF64Mul);
    c.local_set(l_f1_);
    c.local_get(l_f2_);
    c.f64_const(0.5);
    c.u8(kOpF64Mul);
    c.local_set(l_f2_);
    c.local_get(l_f2_);
    c.local_get(l_f1_);
    c.u8(kOpF64Sub);
    c.local_set(l_f3_);
    c.f64_const(2.0);
    c.local_get(l_f1_);
    c.local_get(l_f2_);
    c.local_get(l_f3_);
    c.u8(kOpF64Sub);
    c.u8(kOpF64Sub);
    c.local_get(val_f64_local);
    c.f64_const(0.5);
    c.u8(kOpF64Mul);
    c.local_get(l_f3_);
    c.u8(kOpF64Sub);
    c.u8(kOpF64Add);
    c.u8(kOpF64Mul);
    c.local_set(l_f4_);
    c.end();
    c.local_get(comp_local);
    c.local_get(l_f4_);
    c.u8(kOpF64Add);
    c.local_set(comp_local);
    c.end();
  }

  // Emit checked 0-based index from f64 on top of stack -> i32 on top of stack.
  void emit_checked_index_0based(int64_t size) {
    WasmBuf& c = out_->code;
    c.local_set(l_f0_);
    c.local_get(l_f0_);
    c.f64_const(0.0);
    c.u8(kOpF64Ge);
    c.local_get(l_f0_);
    c.f64_const(static_cast<double>(size));
    c.u8(kOpF64Lt);
    c.u8(kOpI32Mul);
    c.local_get(l_f0_);
    c.u8(kOpF64Trunc);
    c.local_get(l_f0_);
    c.u8(kOpF64Eq);
    c.u8(kOpI32Mul);
    c.u8(kOpI32Eqz);
    c.if_();
    // Pass raw 0-based index with sentinel sub=UINT32_MAX so
    // stanli_wasm_check_index throws std::domain_error for non-integer / NaN
    // indices and std::out_of_range for out-of-bounds integers (matching
    // checked_index in stanlir_interp.cpp).
    emit_check_failed(ImportId::CheckIndex, [&] {
      c.local_get(l_ctx_);
      c.local_get(l_f0_);
      c.i64_const(size);
      c.i32_const(static_cast<int32_t>(0xFFFFFFFFu));
    });
    c.end();
    c.local_get(l_f0_);
    c.u8(kOpI64TruncF64S);
    c.u8(kOpI32WrapI64);
  }

  // Emit checked 0-based run start from f64 on top of stack -> i32 on top of
  // stack. Matches run_start(raw, run_len, size) in stanlir_interp.cpp.
  void emit_checked_run_start(int64_t run_len, int64_t size) {
    WasmBuf& c = out_->code;
    emit_checked_index_0based(size);
    if (run_len <= 1) return;
    auto push_args = [&] {
      c.local_get(l_ctx_);
      c.f64_const(static_cast<double>(size + 1));
      c.i64_const(size);
      c.i32_const(0);
    };
    if (run_len > size) {
      c.u8(kOpDrop);
      emit_check_failed(ImportId::CheckIndex, push_args);
      c.i32_const(0);
      return;
    }
    c.local_tee(l_i0_);
    c.i32_const(static_cast<int32_t>(size - run_len));
    c.u8(kOpI32GtS);
    c.if_();
    emit_check_failed(ImportId::CheckIndex, push_args);
    c.end();
    c.local_get(l_i0_);
  }

  // Simultaneous copy of loop-carried values (handles swaps & rotations).
  void emit_parallel_copy(
      const std::vector<std::pair<ValueId, ValueId>>& copies) {
    std::vector<std::pair<ValueId, ValueId>> active;
    active.reserve(copies.size());
    for (const auto& [dst, src] : copies) {
      if (val_off(dst) != val_off(src)) active.emplace_back(dst, src);
    }
    if (active.empty()) return;
    if (active.size() == 1) {
      copy_val(active[0].first, active[0].second);
      return;
    }
    // Scalars go through f64 locals, containers through the scratch buffer:
    // every source is read before any destination is written.
    WasmBuf& c = out_->code;
    std::vector<std::pair<ValueId, uint32_t>> scalars;
    std::vector<std::pair<ValueId, ValueId>> wide;
    for (const auto& [dst, src] : active) {
      if (val_len(dst) != 1) {
        wide.emplace_back(dst, src);
        continue;
      }
      const uint32_t tmp = acquire_local(kValF64);
      load_val_scalar(src);
      c.local_set(tmp);
      scalars.emplace_back(dst, tmp);
    }
    active = std::move(wide);
    int64_t total = 0;
    for (const auto& [dst, src] : active) total += val_len(dst);
    if (scratch_doubles_ < total) scratch_doubles_ = total;
    int64_t off = 0;
    for (const auto& [dst, src] : active) {
      const int64_t len = val_len(dst);
      emit_memcpy_f64(l_scratch_, off, l_vals_, val_off(src), len);
      off += len;
    }
    off = 0;
    for (const auto& [dst, src] : active) {
      const int64_t len = val_len(dst);
      emit_memcpy_f64(l_vals_, val_off(dst), l_scratch_, off, len);
      off += len;
    }
    for (const auto& [dst, tmp] : scalars) {
      store_begin(dst);
      c.local_get(tmp);
      store_end(dst);
      release_local(kValF64, tmp);
    }
  }

  // Zero a single scalar adjoint cell (and its comp cell if active).
  void emit_adj_zero_scalar(ValueId dst, bool comp) {
    const int64_t aoff = adj_off(dst);
    if (aoff < 0) return;
    WasmBuf& c = out_->code;
    push_addr(l_adj_, aoff);
    c.f64_const(0.0);
    c.f64_store();
    if (comp) {
      const int64_t coff = comp_off(dst);
      if (coff >= 0) {
        push_addr(l_adj_, coff);
        c.f64_const(0.0);
        c.f64_store();
      }
    }
  }

  // Compute flat 0-based column-major index into container type t.
  void emit_flat_index(const Op& op, int first_idx, int n_idx, const Type& t) {
    WasmBuf& c = out_->code;
    // An index whose range is known to lie inside the container needs no
    // check (the interpreter's checks cannot fail there either).
    const auto index = [&](ValueId v, int64_t size) {
      int64_t lo, hi;
      load_val_scalar(v);
      if (int_range(v, &lo, &hi) && lo >= 0 && hi < size) {
        c.u8(kOpI32TruncF64S);
        return;
      }
      emit_checked_index_0based(size);
    };
    if (n_idx == 1) {
      index(m_.in(op, first_idx), t.size());
      return;
    }
    LocalGuard acc(this, kValI32);
    c.i32_const(0);
    c.local_set(acc);
    int64_t stride = 1;
    for (int j = 0; j < n_idx; ++j) {
      const int d = t.layout == 0 ? j : n_idx - 1 - j;
      const int64_t dim = d < t.rank ? t.dims[static_cast<size_t>(d)] : 1;
      index(m_.in(op, first_idx + d), dim);
      if (stride != 1) {
        c.i32_const(static_cast<int32_t>(stride));
        c.u8(kOpI32Mul);
      }
      c.local_get(acc);
      c.u8(kOpI32Add);
      c.local_set(acc);
      stride *= dim;
    }
    c.local_get(acc);
  }

  // Emit scalar UnaryOp on f64 on top of stack -> f64 on top of stack.
  bool emit_unary_scalar(UnaryOp uop, uint32_t aux) {
    WasmBuf& c = out_->code;
    if (uop == UnaryOp::Table ||
        (uop == UnaryOp::Log1p && (aux & kLog1pChecked))) {
      c.local_set(l_f0_);
      c.local_get(l_ctx_);
      c.i32_const(
          static_cast<int32_t>(static_cast<uint32_t>(uop) | (aux << 16)));
      c.local_get(l_f0_);
      c.local_get(l_scratch_);
      emit_call(ImportId::TableValue);
      emit_check_status();
      c.local_get(l_scratch_);
      c.f64_load();
      return true;
    }
    switch (uop) {
      case UnaryOp::Neg:
        c.u8(kOpF64Neg);
        return true;
      case UnaryOp::INeg:
        c.u8(kOpI64TruncF64S);
        c.u8(kOpI32WrapI64);
        c.local_set(l_i0_);
        c.i32_const(0);
        c.local_get(l_i0_);
        c.u8(kOpI32Sub);
        c.u8(kOpF64ConvertI32S);
        return true;
      case UnaryOp::Sqrt:
        c.u8(kOpF64Sqrt);
        return true;
      case UnaryOp::Square:
        c.local_tee(l_f0_);
        c.local_get(l_f0_);
        c.u8(kOpF64Mul);
        return true;
      case UnaryOp::Fabs:
        c.u8(kOpF64Abs);
        return true;
      case UnaryOp::IAbs:
        c.u8(kOpI64TruncF64S);
        c.u8(kOpI32WrapI64);
        c.local_tee(l_i0_);
        c.i32_const(0);
        c.local_get(l_i0_);
        c.u8(kOpI32Sub);
        c.local_get(l_i0_);
        c.i32_const(0);
        c.u8(kOpI32LtS);
        c.u8(kOpSelect);
        c.u8(kOpF64ConvertI32S);
        return true;
      case UnaryOp::Floor:
        c.u8(kOpF64Floor);
        return true;
      case UnaryOp::Ceil:
        c.u8(kOpF64Ceil);
        return true;
      case UnaryOp::Trunc:
        c.u8(kOpF64Trunc);
        return true;
      case UnaryOp::Inv:
        c.local_set(l_f0_);
        c.f64_const(1.0);
        c.local_get(l_f0_);
        c.u8(kOpF64Div);
        return true;
      case UnaryOp::Not:
        c.f64_const(0.0);
        c.u8(kOpF64Eq);
        c.u8(kOpF64ConvertI32U);
        return true;
      case UnaryOp::Exp:
      case UnaryOp::Log:
      case UnaryOp::Log1p:
      case UnaryOp::Expm1:
      case UnaryOp::Sin:
      case UnaryOp::Cos:
      case UnaryOp::Tan:
      case UnaryOp::Tanh:
      case UnaryOp::Sinh:
      case UnaryOp::Cosh:
      case UnaryOp::Atan:
      case UnaryOp::Asin:
      case UnaryOp::Acos:
      case UnaryOp::Lgamma:
      case UnaryOp::Erf:
      case UnaryOp::Erfc:
      case UnaryOp::Round:
        c.local_set(l_f0_);
        c.local_get(l_ctx_);
        c.i32_const(static_cast<int32_t>(uop));
        c.local_get(l_f0_);
        emit_call(ImportId::MathUnary);
        return true;
      case UnaryOp::InvLogit:
      case UnaryOp::Logit:
      case UnaryOp::Log1m:
      case UnaryOp::Digamma:
      case UnaryOp::Log1pExp:
        c.local_set(l_f0_);
        c.local_get(l_ctx_);
        c.i32_const(
            static_cast<int32_t>(static_cast<uint32_t>(uop) | (aux << 16)));
        c.local_get(l_f0_);
        c.local_get(l_scratch_);
        emit_call(ImportId::TableValue);
        emit_check_status();
        c.local_get(l_scratch_);
        c.f64_load();
        return true;
      case UnaryOp::Table:
      case UnaryOp::Count_:
        break;
    }
    return fail("unsupported UnaryOp");
  }

  // Emit scalar BinaryOp on (a, b) on top of stack -> f64 on top of stack.
  bool emit_binary_scalar(BinaryOp bop) {
    WasmBuf& c = out_->code;
    switch (bop) {
      case BinaryOp::Add:
        c.u8(kOpF64Add);
        return true;
      case BinaryOp::IAdd:
        c.u8(kOpI64TruncF64S);
        c.u8(kOpI32WrapI64);
        c.local_set(l_i1_);
        c.u8(kOpI64TruncF64S);
        c.u8(kOpI32WrapI64);
        c.local_get(l_i1_);
        c.u8(kOpI32Add);
        c.u8(kOpF64ConvertI32S);
        return true;
      case BinaryOp::Sub:
        c.u8(kOpF64Sub);
        return true;
      case BinaryOp::ISub:
        c.u8(kOpI64TruncF64S);
        c.u8(kOpI32WrapI64);
        c.local_set(l_i1_);
        c.u8(kOpI64TruncF64S);
        c.u8(kOpI32WrapI64);
        c.local_get(l_i1_);
        c.u8(kOpI32Sub);
        c.u8(kOpF64ConvertI32S);
        return true;
      case BinaryOp::Mul:
        c.u8(kOpF64Mul);
        return true;
      case BinaryOp::IMul:
        c.u8(kOpI64TruncF64S);
        c.u8(kOpI32WrapI64);
        c.local_set(l_i1_);
        c.u8(kOpI64TruncF64S);
        c.u8(kOpI32WrapI64);
        c.local_get(l_i1_);
        c.u8(kOpI32Mul);
        c.u8(kOpF64ConvertI32S);
        return true;
      case BinaryOp::Div:
        c.u8(kOpF64Div);
        return true;
      case BinaryOp::And:
        c.f64_const(0.0);
        c.u8(kOpF64Ne);
        c.local_set(l_i0_);
        c.f64_const(0.0);
        c.u8(kOpF64Ne);
        c.local_get(l_i0_);
        c.u8(kOpI32Mul);
        c.u8(kOpF64ConvertI32U);
        return true;
      case BinaryOp::Or:
        c.f64_const(0.0);
        c.u8(kOpF64Ne);
        c.local_set(l_i0_);
        c.f64_const(0.0);
        c.u8(kOpF64Ne);
        c.local_get(l_i0_);
        c.u8(kOpI32Add);
        c.i32_const(0);
        c.u8(kOpI32Ne);
        c.u8(kOpF64ConvertI32U);
        return true;
      case BinaryOp::TripCount:
        c.local_set(l_f1_);  // hi
        c.local_set(l_f0_);  // lo
        c.local_get(l_f1_);
        c.local_get(l_f0_);
        c.u8(kOpF64Sub);
        c.f64_const(1.0);
        c.u8(kOpF64Add);
        c.local_tee(l_f2_);
        c.f64_const(0.0);
        c.local_get(l_f2_);
        c.f64_const(0.0);
        c.u8(kOpF64Gt);
        c.u8(kOpSelect);
        return true;
      case BinaryOp::IDiv:
      case BinaryOp::IMod:
        c.local_set(l_f1_);
        c.local_set(l_f0_);
        c.local_get(l_ctx_);
        c.i32_const(static_cast<int32_t>(bop));
        c.local_get(l_f0_);
        c.local_get(l_f1_);
        c.local_get(l_scratch_);
        emit_call(ImportId::BinaryValue);
        emit_check_status();
        c.local_get(l_scratch_);
        c.f64_load();
        return true;
      case BinaryOp::Pow:
      case BinaryOp::Fmax:
      case BinaryOp::Fmin:
      case BinaryOp::Atan2:
      case BinaryOp::Hypot:
      case BinaryOp::LogSumExp:
      case BinaryOp::LogDiffExp:
      case BinaryOp::MultiplyLog:
      case BinaryOp::Lbeta:
        c.local_set(l_f1_);
        c.local_set(l_f0_);
        c.local_get(l_ctx_);
        c.i32_const(static_cast<int32_t>(bop));
        c.local_get(l_f0_);
        c.local_get(l_f1_);
        c.local_get(l_scratch_);
        emit_call(ImportId::BinaryValue);
        emit_check_status();
        c.local_get(l_scratch_);
        c.f64_load();
        return true;
      case BinaryOp::Count_:
        break;
    }
    return fail("unsupported BinaryOp");
  }

  static bool unary_is_simd_native(UnaryOp uop, uint32_t aux) {
    if (uop == UnaryOp::Log1p && (aux & kLog1pChecked)) return false;
    switch (uop) {
      case UnaryOp::Neg:
      case UnaryOp::Sqrt:
      case UnaryOp::Square:
      case UnaryOp::Fabs:
      case UnaryOp::Floor:
      case UnaryOp::Ceil:
      case UnaryOp::Trunc:
      case UnaryOp::Inv:
        return true;
      default:
        return false;
    }
  }

  void emit_unary_simd(UnaryOp uop) {
    WasmBuf& c = out_->code;
    switch (uop) {
      case UnaryOp::Neg:
        c.simd(kSimdF64x2Neg);
        break;
      case UnaryOp::Sqrt:
        c.simd(kSimdF64x2Sqrt);
        break;
      case UnaryOp::Square:
        c.local_tee(l_v0_);
        c.local_get(l_v0_);
        c.simd(kSimdF64x2Mul);
        break;
      case UnaryOp::Fabs:
        c.simd(kSimdF64x2Abs);
        break;
      case UnaryOp::Floor:
        c.simd(kSimdF64x2Floor);
        break;
      case UnaryOp::Ceil:
        c.simd(kSimdF64x2Ceil);
        break;
      case UnaryOp::Trunc:
        c.simd(kSimdF64x2Trunc);
        break;
      case UnaryOp::Inv:
        c.local_set(l_v0_);
        c.f64x2_const(1.0, 1.0);
        c.local_get(l_v0_);
        c.simd(kSimdF64x2Div);
        break;
      default:
        break;
    }
  }

  static bool binary_is_simd_native(BinaryOp bop) {
    switch (bop) {
      case BinaryOp::Add:
      case BinaryOp::Sub:
      case BinaryOp::Mul:
      case BinaryOp::Div:
        return true;
      default:
        return false;
    }
  }

  void emit_binary_simd(BinaryOp bop) {
    WasmBuf& c = out_->code;
    switch (bop) {
      case BinaryOp::Add:
        c.simd(kSimdF64x2Add);
        break;
      case BinaryOp::Sub:
        c.simd(kSimdF64x2Sub);
        break;
      case BinaryOp::Mul:
        c.simd(kSimdF64x2Mul);
        break;
      case BinaryOp::Div:
        c.simd(kSimdF64x2Div);
        break;
      default:
        break;
    }
  }

  static int32_t find_block_unary_fn(UnaryOp uop, uint32_t aux) {
    // Log1m throws std::domain_error on x > 1 in the interpreter; decline the
    // unchecked block callout so the loop falls back to checked scalar calls.
    if (uop == UnaryOp::Log1m) return -1;
    for (const auto& info : kBlockCallouts) {
      if (info.op_kind == OpKind::Unary &&
          info.sub == static_cast<uint16_t>(uop) &&
          (!info.for_block_req_aux0 || aux == 0))
        return info.jit_fn_id;
    }
    return -1;
  }

  static int32_t find_block_binary_fn(BinaryOp bop) {
    for (const auto& info : kBlockCallouts) {
      if (info.op_kind == OpKind::Binary &&
          info.sub == static_cast<uint16_t>(bop))
        return info.jit_fn_id;
    }
    return -1;
  }

  // Emit tape growth check for stack which (0=f64, 1=bits, 2=trips).
  void emit_tape_ensure(int32_t which, uint32_t need_i64_local) {
    WasmBuf& c = out_->code;
    const uint32_t cap_off = which == 0   ? kOffTapeF64Cap
                             : which == 1 ? kOffTapeBitCap
                                          : kOffTapeTripCap;
    c.local_get(need_i64_local);
    c.local_get(l_ctx_);
    c.i64_load(cap_off);
    c.u8(kOpI64GtS);
    c.if_();
    c.local_get(l_ctx_);
    c.i32_const(which);
    c.local_get(need_i64_local);
    emit_call(ImportId::TapeGrow);
    emit_check_status();
    c.end();
  }

  // Emit tape push of n f64 elements from vals[src_off .. src_off+n).
  void emit_tape_push_f64(int64_t src_off, int64_t n) {
    if (n <= 0) return;
    WasmBuf& c = out_->code;
    LocalGuard top(this, kValI64);
    c.local_get(l_ctx_);
    c.i64_load(kOffTapeF64Top);
    c.local_tee(top);
    c.i64_const(n);
    c.u8(kOpI64Add);
    c.local_set(l_k0_);
    emit_tape_ensure(0, l_k0_);
    c.local_get(l_ctx_);
    c.i32_load(kOffTapeF64);
    c.local_get(top);
    c.u8(kOpI32WrapI64);
    c.i32_const(3);
    c.u8(kOpI32Shl);
    c.u8(kOpI32Add);
    c.local_set(l_i1_);
    emit_memcpy_f64(l_i1_, 0, l_vals_, src_off, n);
    c.local_get(l_ctx_);
    c.local_get(l_k0_);
    c.i64_store(kOffTapeF64Top);
  }

  void emit_tape_push_f64_scalar(uint32_t val_f64_local) {
    WasmBuf& c = out_->code;
    LocalGuard top(this, kValI64);
    c.local_get(l_ctx_);
    c.i64_load(kOffTapeF64Top);
    c.local_tee(top);
    c.i64_const(1);
    c.u8(kOpI64Add);
    c.local_set(l_k0_);
    emit_tape_ensure(0, l_k0_);
    c.local_get(l_ctx_);
    c.i32_load(kOffTapeF64);
    c.local_get(top);
    c.u8(kOpI32WrapI64);
    c.i32_const(3);
    c.u8(kOpI32Shl);
    c.u8(kOpI32Add);
    c.local_get(val_f64_local);
    c.f64_store();
    c.local_get(l_ctx_);
    c.local_get(l_k0_);
    c.i64_store(kOffTapeF64Top);
  }

  void emit_tape_push_bit(uint32_t bit_i32_local) {
    WasmBuf& c = out_->code;
    LocalGuard top(this, kValI64);
    LocalGuard word_addr(this, kValI32);
    c.local_get(l_ctx_);
    c.i64_load(kOffTapeBitTop);
    c.local_tee(top);
    c.i64_const(1);
    c.u8(kOpI64Add);
    c.local_set(l_k0_);
    emit_tape_ensure(1, l_k0_);
    c.local_get(l_ctx_);
    c.i32_load(kOffTapeBits);
    c.local_get(top);
    c.i64_const(6);
    c.u8(kOpI64ShrS);
    c.u8(kOpI32WrapI64);
    c.i32_const(3);
    c.u8(kOpI32Shl);
    c.u8(kOpI32Add);
    c.local_set(word_addr);
    c.i64_const(1);
    c.local_get(top);
    c.i64_const(63);
    c.u8(kOpI64And);
    c.u8(kOpI64Shl);
    c.local_set(l_k1_);
    c.local_get(bit_i32_local);
    c.if_();
    c.local_get(word_addr);
    c.local_get(word_addr);
    c.i64_load();
    c.local_get(l_k1_);
    c.u8(kOpI64Or);
    c.i64_store();
    c.else_();
    c.local_get(word_addr);
    c.local_get(word_addr);
    c.i64_load();
    c.local_get(l_k1_);
    c.i64_const(-1);
    c.u8(kOpI64Xor);
    c.u8(kOpI64And);
    c.i64_store();
    c.end();
    c.local_get(l_ctx_);
    c.local_get(l_k0_);
    c.i64_store(kOffTapeBitTop);
  }

  void emit_tape_push_trip(uint32_t trip_i64_local) {
    WasmBuf& c = out_->code;
    LocalGuard top(this, kValI64);
    c.local_get(l_ctx_);
    c.i64_load(kOffTapeTripTop);
    c.local_tee(top);
    c.i64_const(1);
    c.u8(kOpI64Add);
    c.local_set(l_k0_);
    emit_tape_ensure(2, l_k0_);
    c.local_get(l_ctx_);
    c.i32_load(kOffTapeTrips);
    c.local_get(top);
    c.u8(kOpI32WrapI64);
    c.i32_const(3);
    c.u8(kOpI32Shl);
    c.u8(kOpI32Add);
    c.local_get(trip_i64_local);
    c.i64_store();
    c.local_get(l_ctx_);
    c.local_get(l_k0_);
    c.i64_store(kOffTapeTripTop);
  }

  // Emit a single adjoint cell accumulation (dst[idx] += term, or = term, or
  // TwoSum into comp cell).
  void emit_adj_update_elem(ValueId dst, uint32_t dst_idx_local,
                            uint32_t term_f64_local, bool overwrite,
                            bool compensated) {
    const int64_t aoff = adj_off(dst);
    if (aoff < 0) return;
    WasmBuf& c = out_->code;
    push_addr_idx(l_adj_, aoff, dst_idx_local);
    if (overwrite) {
      c.local_get(term_f64_local);
      c.f64_store();
      return;
    }
    const int64_t coff = compensated ? comp_off(dst) : -1;
    if (coff >= 0) {
      c.local_set(l_i2_);
      push_addr_idx(l_adj_, coff, dst_idx_local);
      c.local_set(l_i3_);
      emit_two_sum_into(l_i2_, l_i3_, term_f64_local);
      return;
    }
    c.local_tee(l_i2_);
    c.local_get(l_i2_);
    c.f64_load();
    c.local_get(term_f64_local);
    c.u8(kOpF64Add);
    c.f64_store();
  }

  // Emit ops of a region up to Yield (returns the Yield OpId if present).
  bool emit_region(RegionId rid, OpId* yield_out = nullptr) {
    if (yield_out) *yield_out = OpId{};
    const Region& r = m_.region(rid);
    for (OpId oi : r.ops) {
      const Op op = m_.op(oi);
      if (op.kind == OpKind::Yield) {
        if (yield_out) *yield_out = oi;
        return true;
      }
      if (!emit_op(oi, op)) return false;
    }
    return true;
  }

  // The tiles and locals of one block loop (try_emit_block_for): the
  // lanes of a block store their TargetAdd, shadow and indexed terms in
  // 64-lane tiles in scratch, folded after the block.
  struct BlockPass {
    std::unordered_map<uint32_t, uint32_t> target_tile;  // op -> tile
    std::vector<uint32_t> shadow_tiles;  // per plan.shadow_writes entry
    std::unordered_map<uint32_t, uint32_t> mask_tile;   // tile -> mask tile
    std::unordered_map<uint32_t, uint32_t> any_local;   // tile -> i32 local
    std::unordered_map<uint32_t, uint32_t> index_tile;  // op -> term tile
    uint32_t trip_addr = 0;  // i32: scratch + lane * 8
    uint32_t iv_i32 = 0;     // i32: lo + t + lane
    uint32_t iv = 0;         // the loop's IV value
  };

  // ---- Block lanes. One step of a block pass runs W consecutive lanes
  // (W = 2 with SIMD128, else 1) of the loop body, computing for each lane
  // what Exec::exec_block_plan_for computes. Every value of the body and
  // every cell of the body lives in a local (f64, or v128 holding lanes
  // e and e + 1); the values that the body reads from outside are loaded
  // into locals before the block. The planner (plan_block_loop) admits
  // only the ops handled here.
  struct Lanes {
    int W = 1;
    std::unordered_map<uint32_t, uint32_t> val;    // value -> local
    std::unordered_map<int64_t, uint32_t> cell;    // adj offset -> local
    std::unordered_set<uint32_t> plan_vals;        // plan.body_vals
    std::unordered_map<uint32_t, int32_t> affine;  // value -> iv offset
    // Unary and Binary ops that run as a block callout between segments,
    // and the slope (a lane local) of each UnaryRule whose slope comes
    // from a callout.
    std::unordered_set<uint32_t> callout_ops;
    std::unordered_map<uint32_t, uint32_t> slope;
    // Pure ops whose values nothing in the block reads (a Reject message
    // operand, an affine index): the lanes skip them.
    std::unordered_set<uint32_t> dead_ops;
  };

  uint8_t lane_type(const Lanes& L) const {
    return L.W == 2 ? kValV128 : kValF64;
  }
  void lane_splat(const Lanes& L) {
    if (L.W == 2) out_->code.simd(kSimdF64x2Splat);
  }
  void lane_const(const Lanes& L, double x) {
    if (L.W == 2)
      out_->code.f64x2_const(x, x);
    else
      out_->code.f64_const(x);
  }
  void lane_op(const Lanes& L, uint8_t f64_op, uint32_t simd_op) {
    if (L.W == 2)
      out_->code.simd(simd_op);
    else
      out_->code.u8(f64_op);
  }
  void lane_get(const Lanes& L, ValueId v) {
    out_->code.local_get(L.val.at(v.v));
  }
  // Store the lanes on the stack at trip_addr + off (trip_addr points at
  // lane e of a tile).
  void lane_store(const Lanes& L, uint32_t trip_addr_local, uint32_t off) {
    WasmBuf& c = out_->code;
    LocalGuard tmp(this, lane_type(L));
    c.local_set(tmp);
    c.local_get(trip_addr_local);
    c.local_get(tmp);
    if (L.W == 2)
      c.v128_store(off);
    else
      c.f64_store(off);
  }
  // Push lane k (0 or 1) of local `loc` as an f64.
  void lane_extract(const Lanes& L, uint32_t loc, uint8_t k) {
    out_->code.local_get(loc);
    if (L.W == 2) out_->code.f64x2_extract(k);
  }
  // Apply a scalar computation to each lane: `scalar(k)` pushes lane k's
  // result as an f64; the lanes are combined into one lane value.
  void per_lane(const Lanes& L, const std::function<bool(uint8_t)>& scalar,
                bool* ok) {
    WasmBuf& c = out_->code;
    if (L.W == 1) {
      *ok = *ok && scalar(0);
      return;
    }
    LocalGuard r0(this, kValF64);
    *ok = *ok && scalar(0);
    c.local_set(r0);
    LocalGuard r1(this, kValF64);
    *ok = *ok && scalar(1);
    c.local_set(r1);
    c.local_get(r0);
    c.simd(kSimdF64x2Splat);
    c.local_get(r1);
    c.simd(kSimdF64x2ReplaceLane);
    c.u8(1);
  }
  // Push an i32 that is nonzero when any lane of the i32 mask (W = 1) or
  // v128 mask (W = 2) on the stack is set.
  void lane_any(const Lanes& L) {
    if (L.W == 2) out_->code.simd(kSimdV128AnyTrue);
  }
  // f64 comparison of the two lane values on the stack: W = 1 leaves an
  // i32, W = 2 a v128 mask.
  void lane_cmp(const Lanes& L, CmpOp op) {
    static constexpr uint8_t f[] = {kOpF64Lt, kOpF64Le, kOpF64Gt,
                                    kOpF64Ge, kOpF64Eq, kOpF64Ne};
    static constexpr uint32_t v[] = {kSimdF64x2Lt, kSimdF64x2Le, kSimdF64x2Gt,
                                     kSimdF64x2Ge, kSimdF64x2Eq, kSimdF64x2Ne};
    const auto i = static_cast<size_t>(op);
    lane_op(L, f[i], v[i]);
  }
  // Mask on the stack (i32 or v128) -> 1.0 / 0.0 lanes.
  void lane_mask_to_f64(const Lanes& L) {
    WasmBuf& c = out_->code;
    if (L.W == 1) {
      c.u8(kOpF64ConvertI32U);
      return;
    }
    LocalGuard m(this, kValV128);
    c.local_set(m);
    c.f64x2_const(1.0, 1.0);
    c.v128_const_zero();
    c.local_get(m);
    c.simd(kSimdV128Bitselect);
  }
  // cond != 0 ? a : b for the three lane locals.
  void lane_select(const Lanes& L, uint32_t cond, uint32_t a, uint32_t b) {
    WasmBuf& c = out_->code;
    c.local_get(a);
    c.local_get(b);
    c.local_get(cond);
    lane_const(L, 0.0);
    lane_op(L, kOpF64Ne, kSimdF64x2Ne);
    if (L.W == 2)
      c.simd(kSimdV128Bitselect);
    else
      c.u8(kOpSelect);
  }
  // Branch to the block's failure exit when the mask on the stack is set
  // in any lane.
  void lane_fail_if(const Lanes& L, uint32_t fail_depth) {
    lane_any(L);
    out_->code.br_if(out_->code.depth - fail_depth);
  }
  // Fails the block unless iv + off lies in [0, size) for each of the W
  // lanes from bp.iv_i32: checks the first and last lane, and nothing when
  // the loop's constant bounds prove it for every trip.
  void lane_check_affine(const Lanes& L, const BlockPass& bp, int32_t off,
                         int64_t size, uint32_t fail_depth) {
    const auto it = iv_range_.find(bp.iv);
    if (it != iv_range_.end() && it->second.first + off >= 0 &&
        it->second.second + off < size)
      return;
    WasmBuf& c = out_->code;
    LocalGuard i0(this, kValI32);
    c.local_get(bp.iv_i32);
    if (off != 0) {
      c.i32_const(off);
      c.u8(kOpI32Add);
    }
    c.local_tee(i0);
    c.i32_const(0);
    c.u8(kOpI32LtS);
    c.local_get(i0);
    c.i32_const(static_cast<int32_t>(size - L.W));
    c.u8(kOpI32GtS);
    c.u8(kOpI32Or);
    c.br_if(c.depth - fail_depth);
  }
  // index_in_bounds(raw, size) for each lane of local `raw`; fails the block
  // otherwise. With 0 <= raw < size <= 2^31, raw is an integer exactly when
  // trunc(raw) == raw, and NaN fails every comparison.
  void lane_check_index0(const Lanes& L, uint32_t raw, int64_t size,
                         uint32_t fail_depth) {
    WasmBuf& c = out_->code;
    if (L.W == 2 && size <= std::numeric_limits<int32_t>::max()) {
      c.local_get(raw);
      lane_const(L, 0.0);
      c.simd(kSimdF64x2Ge);
      c.local_get(raw);
      lane_const(L, static_cast<double>(size));
      c.simd(kSimdF64x2Lt);
      c.simd(kSimdV128And);
      c.local_get(raw);
      c.simd(kSimdF64x2Trunc);
      c.local_get(raw);
      c.simd(kSimdF64x2Eq);
      c.simd(kSimdV128And);
      c.simd(kSimdV128Not);
      lane_fail_if(L, fail_depth);
      return;
    }
    for (uint8_t k = 0; k < L.W; ++k) {
      LocalGuard x(this, kValF64);
      lane_extract(L, raw, k);
      c.local_set(x);
      c.local_get(x);
      c.f64_const(-9.0e15);
      c.u8(kOpF64Ge);
      c.local_get(x);
      c.f64_const(9.0e15);
      c.u8(kOpF64Le);
      c.u8(kOpI32And);
      c.local_get(x);
      c.u8(kOpF64Trunc);
      c.local_get(x);
      c.u8(kOpF64Eq);
      c.u8(kOpI32And);
      c.local_get(x);
      c.f64_const(0.0);
      c.u8(kOpF64Ge);
      c.u8(kOpI32And);
      c.local_get(x);
      c.f64_const(static_cast<double>(size));
      c.u8(kOpF64Lt);
      c.u8(kOpI32And);
      c.u8(kOpI32Eqz);
      c.br_if(c.depth - fail_depth);
    }
  }

  // The lanes' value of a pure op (an op of a pure If region, which the
  // interpreter evaluates with unary_value and binary_value), or of a
  // top-level op without its block-only treatment.
  bool lane_pure_op(Lanes& L, const Op& x, uint32_t y) {
    WasmBuf& c = out_->code;
    bool ok = true;
    auto args = [&](int k) { return L.val.at(m_.in(x, k).v); };
    switch (x.kind) {
      case OpKind::Const:
        lane_const(L, m_.pool[x.aux]);
        break;
      case OpKind::Unary: {
        const auto u = static_cast<UnaryOp>(x.sub);
        if (L.W == 2 && unary_is_simd_native(u, x.aux)) {
          c.local_get(args(0));
          emit_unary_simd(u);
        } else if (L.W == 2 && u == UnaryOp::Not) {
          c.local_get(args(0));
          lane_const(L, 0.0);
          c.simd(kSimdF64x2Eq);
          lane_mask_to_f64(L);
        } else {
          per_lane(
              L,
              [&](uint8_t k) {
                lane_extract(L, args(0), k);
                return emit_unary_scalar(u, x.aux);
              },
              &ok);
        }
        break;
      }
      case OpKind::Binary: {
        const auto b = static_cast<BinaryOp>(x.sub);
        if (L.W == 2 && binary_is_simd_native(b)) {
          c.local_get(args(0));
          c.local_get(args(1));
          emit_binary_simd(b);
        } else if (L.W == 2 && (b == BinaryOp::And || b == BinaryOp::Or)) {
          // (a != 0) and/or (b != 0) as 1.0 / 0.0.
          c.local_get(args(0));
          lane_const(L, 0.0);
          c.simd(kSimdF64x2Ne);
          c.local_get(args(1));
          lane_const(L, 0.0);
          c.simd(kSimdF64x2Ne);
          c.simd(b == BinaryOp::And ? kSimdV128And : kSimdV128Or);
          lane_mask_to_f64(L);
        } else {
          per_lane(
              L,
              [&](uint8_t k) {
                lane_extract(L, args(0), k);
                lane_extract(L, args(1), k);
                return emit_binary_scalar(b);
              },
              &ok);
        }
        break;
      }
      case OpKind::Ternary:
        if (!(x.aux & kFmaContracted)) {
          // An explicit fma rounds once: the host's fma, lane by lane.
          per_lane(
              L,
              [&](uint8_t k) {
                c.local_get(l_ctx_);
                c.i32_const(static_cast<int32_t>(x.sub));
                lane_extract(L, args(0), k);
                lane_extract(L, args(1), k);
                lane_extract(L, args(2), k);
                emit_call(ImportId::MathTernary);
                return true;
              },
              &ok);
          break;
        }
        // contracted_fma(neg_p ? -a : a, b, neg_c ? -c : c), as a*b + c.
        c.local_get(args(0));
        if (x.aux & kFmaNegProduct) lane_op(L, kOpF64Neg, kSimdF64x2Neg);
        c.local_get(args(1));
        lane_op(L, kOpF64Mul, kSimdF64x2Mul);
        c.local_get(args(2));
        if (x.aux & kFmaNegAddend) lane_op(L, kOpF64Neg, kSimdF64x2Neg);
        lane_op(L, kOpF64Add, kSimdF64x2Add);
        break;
      case OpKind::Cmp:
        c.local_get(args(0));
        c.local_get(args(1));
        lane_cmp(L, static_cast<CmpOp>(x.sub));
        lane_mask_to_f64(L);
        break;
      case OpKind::Select:
        lane_select(L, args(0), args(1), args(2));
        break;
      case OpKind::Cast:
        c.local_get(args(0));
        if (static_cast<CastOp>(x.sub) != CastOp::ToF64) {
          lane_const(L, 0.0);
          lane_op(L, kOpF64Ne, kSimdF64x2Ne);
          lane_mask_to_f64(L);
        }
        break;
      default:
        return fail("block lanes: unexpected op in a pure region");
    }
    if (!ok) return false;
    c.local_set(y);
    return true;
  }

  // Bind a new lane local to each output of `x`.
  void lane_outs(Lanes& L, const Op& x) {
    for (int k = 0; k < x.n_out; ++k)
      L.val[m_.out(x, k).v] = acquire_local(lane_type(L));
  }

  // Emit body ops [begin, end) of a block pass for W lanes starting at lane
  // e. The trip_addr local points at lane e of the tiles. *shadow_next
  // walks plan.shadow_writes in op order, as the interpreter's sw_cur does.
  bool emit_lane_ops(Lanes& L, const Region& body, size_t begin, size_t end,
                     const BlockLoopPlan& plan, BlockPass& bp,
                     uint32_t fail_depth, size_t* shadow_next) {
    WasmBuf& c = out_->code;
    for (size_t i = begin; i < end; ++i) {
      const OpId oi = body.ops[i];
      const Op x = m_.op(oi);
      if (L.callout_ops.count(oi.v) || L.dead_ops.count(oi.v)) continue;
      auto arg = [&](int k) { return L.val.at(m_.in(x, k).v); };
      switch (x.kind) {
        case OpKind::Yield:
          break;
        case OpKind::Const:
        case OpKind::Ternary:
        case OpKind::Cmp:
        case OpKind::Select:
          if (!lane_pure_op(L, x, L.val.at(m_.out(x, 0).v))) return false;
          break;
        case OpKind::Unary: {
          const ValueId xv = m_.in(x, 0);
          const uint32_t y = L.val.at(m_.out(x, 0).v);
          if (!L.plan_vals.count(xv.v)) {
            // A loop-invariant operand: one scalar unary_value, splat.
            c.local_get(arg(0));
            if (L.W == 2) c.f64x2_extract(0);
            if (!emit_unary_scalar(static_cast<UnaryOp>(x.sub), x.aux))
              return false;
            lane_splat(L);
            c.local_set(y);
          } else if (!lane_pure_op(L, x, y)) {
            return false;
          }
          break;
        }
        case OpKind::Binary:
          if (!lane_pure_op(L, x, L.val.at(m_.out(x, 0).v))) return false;
          break;
        case OpKind::Cast: {
          const uint32_t y = L.val.at(m_.out(x, 0).v);
          if (static_cast<CastOp>(x.sub) == CastOp::ToI32) {
            // Fails unless INT_MIN <= v <= INT_MAX; the value is trunc(v).
            c.local_get(arg(0));
            lane_const(L, static_cast<double>(INT_MIN));
            lane_op(L, kOpF64Ge, kSimdF64x2Ge);
            c.local_get(arg(0));
            lane_const(L, static_cast<double>(INT_MAX));
            lane_op(L, kOpF64Le, kSimdF64x2Le);
            if (L.W == 2) {
              c.simd(kSimdV128And);
              c.simd(kSimdV128Not);
            } else {
              c.u8(kOpI32And);
              c.u8(kOpI32Eqz);
            }
            lane_fail_if(L, fail_depth);
            c.local_get(arg(0));
            lane_op(L, kOpF64Trunc, kSimdF64x2Trunc);
            c.local_set(y);
          } else if (!lane_pure_op(L, x, y)) {
            return false;
          }
          break;
        }
        case OpKind::Extract: {
          const ValueId base = m_.in(x, 0), idx = m_.in(x, 1);
          const int64_t blen = val_len(base);
          const uint32_t y = L.val.at(m_.out(x, 0).v);
          const auto aff = L.affine.find(idx.v);
          if (aff != L.affine.end()) {
            // idx = iv + off for every lane: check the lanes, then load W
            // consecutive elements.
            lane_check_affine(L, bp, aff->second, blen, fail_depth);
            LocalGuard i0(this, kValI32);
            c.local_get(bp.iv_i32);
            if (aff->second != 0) {
              c.i32_const(aff->second);
              c.u8(kOpI32Add);
            }
            c.local_set(i0);
            push_addr_idx(l_vals_, val_off(base), i0);
            if (L.W == 2)
              c.v128_load();
            else
              c.f64_load();
            c.local_set(y);
          } else {
            lane_check_index0(L, arg(1), blen, fail_depth);
            bool ok = true;
            per_lane(
                L,
                [&](uint8_t k) {
                  LocalGuard i(this, kValI32);
                  lane_extract(L, arg(1), k);
                  c.u8(kOpI32TruncF64S);
                  c.local_set(i);
                  push_addr_idx(l_vals_, val_off(base), i);
                  c.f64_load();
                  return true;
                },
                &ok);
            c.local_set(y);
          }
          break;
        }
        case OpKind::CheckIndex: {
          // Fails unless 1 <= v <= size and v is an integer.
          const double size = static_cast<double>(x.aux);
          c.local_get(arg(0));
          lane_const(L, 1.0);
          lane_op(L, kOpF64Ge, kSimdF64x2Ge);
          c.local_get(arg(0));
          lane_const(L, size);
          lane_op(L, kOpF64Le, kSimdF64x2Le);
          lane_op(L, kOpI32And, kSimdV128And);
          c.local_get(arg(0));
          lane_op(L, kOpF64Trunc, kSimdF64x2Trunc);
          c.local_get(arg(0));
          lane_op(L, kOpF64Eq, kSimdF64x2Eq);
          lane_op(L, kOpI32And, kSimdV128And);
          if (L.W == 2)
            c.simd(kSimdV128Not);
          else
            c.u8(kOpI32Eqz);
          lane_fail_if(L, fail_depth);
          if (x.n_out > 0) {
            c.local_get(arg(0));
            c.local_set(L.val.at(m_.out(x, 0).v));
          }
          break;
        }
        case OpKind::If: {
          const uint32_t cond = arg(0);
          if (x.n_out == 0) {
            bool reject_on_true = true;
            for (const auto& ri : plan.reject_ifs)
              if (ri.op_idx == oi.v) reject_on_true = ri.reject_on_true;
            c.local_get(cond);
            lane_const(L, 0.0);
            if (reject_on_true)
              lane_op(L, kOpF64Ne, kSimdF64x2Ne);
            else
              lane_op(L, kOpF64Eq, kSimdF64x2Eq);
            lane_fail_if(L, fail_depth);
            break;
          }
          uint32_t yields[2] = {0, 0};
          for (uint32_t r = 0; r < 2; ++r) {
            for (OpId ri : m_.regions[x.first_region + r].ops) {
              const Op rx = m_.op(ri);
              if (rx.kind == OpKind::Yield) {
                yields[r] = ri.v;
                break;
              }
              lane_outs(L, rx);
              if (!lane_pure_op(L, rx, L.val.at(m_.out(rx, 0).v))) return false;
            }
          }
          const Op yt = m_.op(OpId{yields[0]}), ye = m_.op(OpId{yields[1]});
          for (int k = 0; k < x.n_out; ++k) {
            lane_select(L, cond, L.val.at(m_.in(yt, k).v),
                        L.val.at(m_.in(ye, k).v));
            c.local_set(L.val.at(m_.out(x, k).v));
          }
          break;
        }
        case OpKind::TargetAdd:
          c.local_get(arg(0));
          lane_store(L, bp.trip_addr, block_tile_off(bp.target_tile.at(oi.v)));
          break;
        case OpKind::AdjZero:
          lane_const(L, 0.0);
          c.local_set(L.cell.at(adj_off(m_.in(x, 0))));
          break;
        case OpKind::AdjRead:
          c.local_get(L.cell.at(adj_off(m_.in(x, 0))));
          c.local_set(L.val.at(m_.out(x, 0).v));
          break;
        case OpKind::AdjAccum:
          if (!emit_lane_adj_accum(L, oi, x, plan, bp, shadow_next, fail_depth))
            return false;
          break;
        default:
          return fail("block lanes: op outside the block plan");
      }
    }
    return true;
  }

  // One AdjAccum of a block pass. Each destination is the body's cell
  // (a local, which adds without compensation) or the next shadow tile,
  // which holds the lane's term: the interpreter starts a shadow lane at
  // -0.0 and adds the term, and -0.0 + g is g.
  bool emit_lane_adj_accum(Lanes& L, OpId oi, const Op& x,
                           const BlockLoopPlan& plan, BlockPass& bp,
                           size_t* shadow_next, uint32_t fail_depth) {
    WasmBuf& c = out_->code;
    const auto mode = static_cast<AdjMode>(x.sub);
    auto arg = [&](int k) { return L.val.at(m_.in(x, k).v); };
    struct Dst {
      uint32_t cell = 0;  // local, when a cell of the body
      int32_t tile = -1;  // shadow tile otherwise
    };
    auto next_dst = [&](int operand) -> Dst {
      const int64_t off = adj_off(m_.in(x, operand));
      const auto it = L.cell.find(off);
      if (it != L.cell.end()) return {it->second, -1};
      const size_t k = (*shadow_next)++;
      if (k >= plan.shadow_writes.size() ||
          plan.shadow_writes[k].op_idx != oi.v ||
          plan.shadow_writes[k].occ != operand)
        return {0, -2};
      return {0, static_cast<int32_t>(bp.shadow_tiles[k])};
    };
    // dst += term (term = the lane value left on the stack by push_term).
    auto accumulate = [&](const Dst& d, const std::function<void()>& term) {
      if (d.tile >= 0) {
        term();
        lane_store(L, bp.trip_addr, block_tile_off(d.tile));
      } else {
        c.local_get(d.cell);
        term();
        lane_op(L, kOpF64Add, kSimdF64x2Add);
        c.local_set(d.cell);
      }
    };
    switch (mode) {
      case AdjMode::Whole:
      case AdjMode::Assign: {
        const Dst d = next_dst(0);
        if (d.tile == -2) break;
        if (mode == AdjMode::Assign) {
          // Only a cell of the body: the planner refuses a shadow Assign.
          c.local_get(arg(1));
          c.local_set(d.cell);
        } else {
          accumulate(d, [&] { c.local_get(arg(1)); });
        }
        return true;
      }
      case AdjMode::Lp: {
        const Dst d = next_dst(0);
        if (d.tile == -2) break;
        accumulate(d, [&] {
          c.local_get(l_ctx_);
          c.f64_load(kOffLpAdj);
          lane_splat(L);
        });
        return true;
      }
      case AdjMode::SelectRoute: {
        const Dst d = next_dst(0);
        if (d.tile == -2) break;
        const bool want = x.aux != 0;
        LocalGuard sel(this, lane_type(L));  // 1.0 / 0.0 per lane
        c.local_get(arg(1));
        lane_const(L, 0.0);
        if (want)
          lane_op(L, kOpF64Ne, kSimdF64x2Ne);
        else
          lane_op(L, kOpF64Eq, kSimdF64x2Eq);
        lane_mask_to_f64(L);
        c.local_set(sel);
        LocalGuard zero(this, lane_type(L));
        if (d.tile >= 0) {
          // The term, or -0.0 in a lane that is not routed, and the mask.
          lane_const(L, -0.0);
          c.local_set(zero);
          lane_select(L, sel, arg(2), zero);
          lane_store(L, bp.trip_addr, block_tile_off(d.tile));
          c.local_get(sel);
          lane_store(
              L, bp.trip_addr,
              block_tile_off(bp.mask_tile.at(static_cast<uint32_t>(d.tile))));
          c.local_get(bp.any_local.at(static_cast<uint32_t>(d.tile)));
          c.local_get(sel);
          lane_const(L, 0.0);
          lane_op(L, kOpF64Ne, kSimdF64x2Ne);
          lane_any(L);
          c.u8(kOpI32Or);
          c.local_set(bp.any_local.at(static_cast<uint32_t>(d.tile)));
        } else {
          // cell += term only in routed lanes.
          c.local_get(d.cell);
          c.local_get(arg(2));
          lane_op(L, kOpF64Add, kSimdF64x2Add);
          c.local_set(zero);
          lane_select(L, sel, zero, d.cell);
          c.local_set(d.cell);
        }
        return true;
      }
      case AdjMode::Index: {
        // The term goes to a tile, applied after the block; an index that
        // is iv + off is not stored, since the apply computes it.
        const uint32_t tile = bp.index_tile.at(oi.v);
        const int64_t size = val_len(m_.in(x, 0));
        const auto aff = L.affine.find(m_.in(x, 2).v);
        if (aff != L.affine.end()) {
          lane_check_affine(L, bp, aff->second, size, fail_depth);
        } else {
          lane_check_index0(L, arg(2), size, fail_depth);
          c.local_get(arg(2));
          lane_store(L, bp.trip_addr, block_tile_off(tile + 1));
        }
        c.local_get(arg(1));
        lane_store(L, bp.trip_addr, block_tile_off(tile));
        return true;
      }
      case AdjMode::UnaryRule: {
        const auto u = static_cast<UnaryOp>(x.aux & 0xFFFFu);
        const BlockCalloutInfo* info =
            find_block_callout_info(OpKind::Unary, static_cast<uint16_t>(u));
        const Dst d = next_dst(0);
        if (d.tile == -2) break;
        if (info && info->adj_slope_fn_id >= 0 && L.slope.count(oi.v)) {
          // dst += seed * slope(x), the slope from the callout before this
          // segment.
          accumulate(d, [&] {
            c.local_get(arg(3));
            c.local_get(L.slope.at(oi.v));
            lane_op(L, kOpF64Mul, kSimdF64x2Mul);
          });
          return true;
        }
        // unary_pullback(u, sub_aux, x, y, seed, dst) per lane, starting
        // from the cell or from -0.0.
        bool ok = true;
        LocalGuard acc(this, lane_type(L));
        if (d.tile >= 0)
          lane_const(L, -0.0);
        else
          c.local_get(d.cell);
        c.local_set(acc);
        per_lane(
            L,
            [&](uint8_t k) {
              c.i32_const(static_cast<int32_t>(x.aux));
              lane_extract(L, arg(1), k);
              lane_extract(L, arg(2), k);
              lane_extract(L, arg(3), k);
              lane_extract(L, acc, k);
              emit_call(ImportId::TablePullback);
              return true;
            },
            &ok);
        if (d.tile >= 0)
          lane_store(L, bp.trip_addr, block_tile_off(d.tile));
        else
          c.local_set(d.cell);
        return ok;
      }
      case AdjMode::BinaryRule: {
        const auto bop = static_cast<BinaryOp>(x.aux & 0xFFFFu);
        const bool act_a = ((x.aux >> 16) & 1u) != 0;
        const bool act_b = ((x.aux >> 17) & 1u) != 0;
        Dst da, db;
        if (act_a && (da = next_dst(0)).tile == -2) break;
        if (act_b && (db = next_dst(1)).tile == -2) break;
        const uint32_t a = arg(2), b = arg(3), y = arg(4), s = arg(5);
        if (bop == BinaryOp::Div || binary_lane_call_ok(bop)) {
          // binary_pullback per lane through the helper, starting from the
          // cells or from -0.0 (an inactive side goes to a sink).
          LocalGuard oa0(this, kValF64), oa1(this, kValF64), ob0(this, kValF64),
              ob1(this, kValF64);
          // Defensive guard: AD splits aliased in(0) == in(1) rules and
          // plan_block_loop refuses distinct values sharing a cell, so
          // aliased_cells is currently unreachable but preserves sequential
          // (cell + da) + db semantics if reached.
          const bool aliased_cells = act_a && act_b && da.tile < 0 &&
                                     db.tile < 0 && da.cell == db.cell;
          const uint32_t oa[2] = {oa0, oa1}, ob[2] = {ob0, ob1};
          for (uint8_t k = 0; k < L.W; ++k) {
            c.local_get(l_scratch_);
            if (act_a && da.tile < 0)
              lane_extract(L, da.cell, k);
            else
              c.f64_const(-0.0);
            c.f64_store(0);
            c.local_get(l_scratch_);
            if (act_b && db.tile < 0 && !aliased_cells)
              lane_extract(L, db.cell, k);
            else
              c.f64_const(-0.0);
            c.f64_store(8);
            c.i32_const(static_cast<int32_t>(bop));
            c.i32_const(static_cast<int32_t>(x.law));
            lane_extract(L, a, k);
            lane_extract(L, b, k);
            lane_extract(L, y, k);
            lane_extract(L, s, k);
            c.local_get(l_scratch_);
            emit_call(ImportId::BinaryPullback);
            c.local_get(l_scratch_);
            c.f64_load(0);
            if (aliased_cells) {
              c.local_get(l_scratch_);
              c.f64_load(8);
              c.u8(kOpF64Add);
            }
            c.local_set(oa[k]);
            if (!aliased_cells) {
              c.local_get(l_scratch_);
              c.f64_load(8);
              c.local_set(ob[k]);
            }
          }
          auto finish = [&](bool act, const Dst& d, const uint32_t* o) {
            if (!act) return;
            c.local_get(o[0]);
            if (L.W == 2) {
              c.simd(kSimdF64x2Splat);
              c.local_get(o[1]);
              c.simd(kSimdF64x2ReplaceLane);
              c.u8(1);
            }
            if (d.tile >= 0)
              lane_store(L, bp.trip_addr, block_tile_off(d.tile));
            else
              c.local_set(d.cell);
          };
          finish(act_a, da, oa);
          if (!aliased_cells) finish(act_b, db, ob);
          return true;
        }
        // Add: ca += t, cb += t. Sub: ca += t, cb -= t. Mul: ca += t * b,
        // cb += t * a.
        if (act_a)
          accumulate(da, [&] {
            c.local_get(s);
            if (bop == BinaryOp::Mul) {
              c.local_get(b);
              lane_op(L, kOpF64Mul, kSimdF64x2Mul);
            }
          });
        if (act_b) {
          if (bop == BinaryOp::Sub) {
            if (db.tile >= 0) {
              lane_const(L, -0.0);
              c.local_get(s);
              lane_op(L, kOpF64Sub, kSimdF64x2Sub);
              lane_store(L, bp.trip_addr, block_tile_off(db.tile));
            } else {
              c.local_get(db.cell);
              c.local_get(s);
              lane_op(L, kOpF64Sub, kSimdF64x2Sub);
              c.local_set(db.cell);
            }
          } else {
            accumulate(db, [&] {
              c.local_get(s);
              if (bop == BinaryOp::Mul) {
                c.local_get(a);
                lane_op(L, kOpF64Mul, kSimdF64x2Mul);
              }
            });
          }
        }
        return true;
      }
      case AdjMode::TernaryRule: {
        const bool act_a = ((x.aux >> 16) & 1u) != 0;
        const bool act_b = ((x.aux >> 17) & 1u) != 0;
        const bool act_c = ((x.aux >> 18) & 1u) != 0;
        Dst da, db, dc;
        if (act_a && (da = next_dst(0)).tile == -2) break;
        if (act_b && (db = next_dst(1)).tile == -2) break;
        if (act_c && (dc = next_dst(2)).tile == -2) break;
        const bool neg_p = (x.aux & kRuleNegProduct) != 0;
        const bool neg_c = (x.aux & kRuleNegAddend) != 0;
        const uint32_t a = arg(3), b = arg(4), s = arg(7);
        // da += neg_p ? -(t * b) : t * b; db likewise with a;
        // dc += neg_c ? -t : t.
        if (act_a)
          accumulate(da, [&] {
            c.local_get(s);
            c.local_get(b);
            lane_op(L, kOpF64Mul, kSimdF64x2Mul);
            if (neg_p) lane_op(L, kOpF64Neg, kSimdF64x2Neg);
          });
        if (act_b)
          accumulate(db, [&] {
            c.local_get(s);
            c.local_get(a);
            lane_op(L, kOpF64Mul, kSimdF64x2Mul);
            if (neg_p) lane_op(L, kOpF64Neg, kSimdF64x2Neg);
          });
        if (act_c)
          accumulate(dc, [&] {
            c.local_get(s);
            if (neg_c) lane_op(L, kOpF64Neg, kSimdF64x2Neg);
          });
        return true;
      }
      default:
        break;
    }
    return fail("block lanes: AdjAccum outside the block plan");
  }

  // ---- Block loops: the interpreter's schedule (Exec::exec_block_plan_for).
  // Scratch while a block runs: the first kBlockScratchBase doubles stay free
  // for the helpers that the body calls, then 64-lane tiles.
  static constexpr uint32_t kBlockScratchBase = 64;
  static constexpr int64_t kMinBlockTrips = 9;  // stanlir_interp.cpp
  static uint32_t block_tile_off(uint32_t tile) {
    return (kBlockScratchBase + tile * static_cast<uint32_t>(kBlockLanes)) * 8;
  }
  static const BlockCalloutInfo* find_block_callout_info(OpKind kind,
                                                         uint16_t sub) {
    for (const auto& info : kBlockCallouts)
      if (info.op_kind == kind && info.sub == sub) return &info;
    return nullptr;
  }
  // The callout that the interpreter's block lanes use for this op, or -1.
  static int32_t block_callout_fn(OpKind kind, uint16_t sub, uint32_t aux) {
    const BlockCalloutInfo* info = find_block_callout_info(kind, sub);
    if (!info || (info->for_block_req_aux0 && aux != 0)) return -1;
    return static_cast<int32_t>(info->jit_fn_id);
  }

  // Push isfinite(local) as an i32.
  void emit_isfinite(uint32_t f64_local) {
    WasmBuf& c = out_->code;
    c.local_get(f64_local);
    c.u8(kOpF64Abs);
    c.f64_const(std::numeric_limits<double>::infinity());
    c.u8(kOpF64Lt);
  }

  // dst = chunk_reduce_64_plain(tile): eight partial sums s[j] over lanes
  // j, j + 8, ..., then ((s0 + s2) + (s4 + s6)) + ((s1 + s3) + (s5 + s7)).
  void emit_chunk_tree(uint32_t tile, uint32_t dst_f64_local) {
    WasmBuf& c = out_->code;
    const uint32_t base = block_tile_off(tile);
    if (simd_) {
      LocalGuard s0(this, kValV128), s1(this, kValV128), s2(this, kValV128),
          s3(this, kValV128);
      const uint32_t s[4] = {s0, s1, s2, s3};
      for (uint32_t p = 0; p < 4; ++p) {
        c.f64_const(-0.0);
        c.simd(kSimdF64x2Splat);
        c.local_set(s[p]);
      }
      for (uint32_t k = 0; k < 8; ++k)
        for (uint32_t p = 0; p < 4; ++p) {
          c.local_get(s[p]);
          c.local_get(l_scratch_);
          c.v128_load(base + (k * 8 + p * 2) * 8);
          c.simd(kSimdF64x2Add);
          c.local_set(s[p]);
        }
      // (s0, s1) + (s2, s3) = (s02, s13); (s4, s5) + (s6, s7) = (s46, s57).
      c.local_get(s0);
      c.local_get(s1);
      c.simd(kSimdF64x2Add);
      c.local_get(s2);
      c.local_get(s3);
      c.simd(kSimdF64x2Add);
      c.simd(kSimdF64x2Add);
      c.local_tee(s0);
      c.f64x2_extract(0);
      c.local_get(s0);
      c.f64x2_extract(1);
      c.u8(kOpF64Add);
      c.local_set(dst_f64_local);
      return;
    }
    LocalGuard g0(this, kValF64), g1(this, kValF64), g2(this, kValF64),
        g3(this, kValF64), g4(this, kValF64), g5(this, kValF64),
        g6(this, kValF64), g7(this, kValF64);
    const uint32_t s[8] = {g0, g1, g2, g3, g4, g5, g6, g7};
    for (uint32_t j = 0; j < 8; ++j) {
      c.f64_const(-0.0);
      for (uint32_t k = 0; k < 8; ++k) {
        c.local_get(l_scratch_);
        c.f64_load(base + (k * 8 + j) * 8);
        c.u8(kOpF64Add);
      }
      c.local_set(s[j]);
    }
    auto add = [&](uint32_t x, uint32_t y) {
      c.local_get(x);
      c.local_get(y);
      c.u8(kOpF64Add);
    };
    add(s[0], s[2]);
    add(s[4], s[6]);
    c.u8(kOpF64Add);
    add(s[1], s[3]);
    add(s[5], s[7]);
    c.u8(kOpF64Add);
    c.u8(kOpF64Add);
    c.local_set(dst_f64_local);
  }

  // try_combine_chunk_comp / try_combine_chunk_plain on locals: on success
  // sum (and comp) take the new values; on failure branch to `fail_depth`
  // and leave them unchanged. Clobbers l_f1_..l_f3_.
  void emit_chunk_combine(uint32_t sum, uint32_t comp, bool compensated,
                          uint32_t cs, uint32_t fail_depth) {
    WasmBuf& c = out_->code;
    c.local_get(sum);
    c.local_get(cs);
    c.u8(kOpF64Add);
    c.local_set(l_f1_);  // ns
    emit_isfinite(l_f1_);
    c.u8(kOpI32Eqz);
    c.br_if(fail_depth);
    if (compensated) {
      // ne = comp + two_sum_error(sum, cs, ns)
      c.local_get(l_f1_);
      c.local_get(sum);
      c.u8(kOpF64Sub);
      c.local_set(l_f2_);  // b_part
      c.local_get(comp);
      c.local_get(sum);
      c.local_get(l_f1_);
      c.local_get(l_f2_);
      c.u8(kOpF64Sub);
      c.u8(kOpF64Sub);
      c.local_get(cs);
      c.local_get(l_f2_);
      c.u8(kOpF64Sub);
      c.u8(kOpF64Add);
      c.u8(kOpF64Add);
      c.local_set(l_f3_);  // ne
      emit_isfinite(l_f3_);
      c.u8(kOpI32Eqz);
      c.br_if(fail_depth);
      c.local_get(l_f3_);
      c.local_set(comp);
    }
    c.local_get(l_f1_);
    c.local_set(sum);
  }

  // A forward kForBlock loop that the interpreter runs in blocks
  // (Exec::exec_for, Exec::exec_block_plan_for), with the same schedule so
  // that both give the same bits. When the plan accepts the body, the trip
  // count is at least kMinBlockTrips and the indices fit in int32, the trips
  // run in blocks of B lanes, B = 64 unless both bounds are constants and
  // the trip count is below 64 (then B = trip & ~3); the trips past the last
  // full block run in SIMD pairs (with a final scalar lane if odd). Within a
  // block each lane computes what the interpreter's lane computes (see
  // BlockPass) and stores its target, shadow and indexed terms in tiles. After
  // the block, a kForChunkReduce loop with B = 64 folds each tile into the
  // target or its cell with chunk_reduce_64_plain and the tentative combine;
  // otherwise, or when a combine overflows, the lanes fold one at a time in
  // lane order. The indexed terms are added last, lane by lane. The interpreter
  // replays a block that fails a check trip by trip, which throws at the first
  // failing trip; the lanes here run in trip order and throw at the same trip.
  // Returns false only on an emission error; *emitted tells whether the
  // loop was emitted here.
  bool try_emit_block_for(const Op& op, uint32_t lo, uint32_t trip,
                          bool* emitted) {
    *emitted = false;
    if (!(op.law & kForBlock) || (op.law & (kForReverse | kLoopPushTrip)) ||
        op.n_out != 0 || op.n_regions != 1)
      return true;
    const Region& body = m_.region(op, 0);
    if (body.args.size() != 1) return true;
    BlockLoopPlan plan;
    if (!plan_block_loop(m_, fn_, op.region_id(0).v, &plan)) return true;
    *emitted = true;

    // find_or_plan_block_loop: both bounds are Const ops at the top of the
    // function's body.
    auto is_const_bound = [&](ValueId v) {
      for (OpId coi : m_.region(fn_.body).ops) {
        const Op def = m_.op(coi);
        if (def.n_out == 1 && m_.out(def, 0) == v)
          return def.kind == OpKind::Const;
      }
      return false;
    };
    const bool const_bounds =
        is_const_bound(m_.in(op, 0)) && is_const_bound(m_.in(op, 1));
    const bool chunk_law = (op.law & kForChunkReduce) != 0;

    BlockPass bp;
    uint32_t n_tiles = 0;
    std::vector<uint32_t> target_tiles;
    for (OpId oi : body.ops)
      if (m_.op(oi).kind == OpKind::TargetAdd) {
        bp.target_tile[oi.v] = n_tiles;
        target_tiles.push_back(n_tiles++);
      }
    if (target_tiles.size() != plan.target_adds.size())
      return fail("block loop: TargetAdd count differs from its plan");
    std::vector<uint32_t>& shadow_tiles = bp.shadow_tiles;
    for (size_t k = 0; k < plan.shadow_writes.size(); ++k)
      shadow_tiles.push_back(n_tiles++);
    std::vector<LocalGuard*> owned;
    struct Release {
      std::vector<LocalGuard*>& v;
      ~Release() {
        for (auto it = v.rbegin(); it != v.rend(); ++it) delete *it;
      }
    } release{owned};
    auto new_local = [&](uint8_t t) {
      owned.push_back(new LocalGuard(this, t));
      return static_cast<uint32_t>(*owned.back());
    };
    for (size_t k = 0; k < plan.shadow_writes.size(); ++k) {
      const Op x = m_.op(OpId{plan.shadow_writes[k].op_idx});
      if (static_cast<AdjMode>(x.sub) == AdjMode::SelectRoute) {
        bp.mask_tile[shadow_tiles[k]] = n_tiles++;
        bp.any_local[shadow_tiles[k]] = new_local(kValI32);
      }
    }
    std::vector<OpId> index_ops;
    for (OpId oi : body.ops) {
      const Op x = m_.op(oi);
      if (x.kind == OpKind::AdjAccum &&
          static_cast<AdjMode>(x.sub) == AdjMode::Index) {
        bp.index_tile[oi.v] = n_tiles;
        n_tiles += 2;
        index_ops.push_back(oi);
      }
    }
    const int64_t need = kBlockScratchBase + int64_t{n_tiles} * kBlockLanes;
    if (scratch_doubles_ < need) scratch_doubles_ = need;

    WasmBuf& c = out_->code;
    const ValueId iv = body.args[0];
    const uint32_t ok = new_local(kValI32);
    const uint32_t chunk = new_local(kValI32);
    const uint32_t B = new_local(kValI64);
    const uint32_t t = new_local(kValI64);
    const uint32_t e = new_local(kValI32);
    bp.trip_addr = new_local(kValI32);
    bp.iv_i32 = new_local(kValI32);
    bp.iv = iv.v;

    // Lane locals: the body's values (the IV, top-level outputs and the
    // outputs of pure If regions), its cells, and the values that it reads
    // from outside, loaded here once.
    Lanes L;
    L.W = simd_ ? 2 : 1;
    L.plan_vals.insert(plan.body_vals.begin(), plan.body_vals.end());
    for (const auto& a : plan.affine_iv)
      if (!a.wrapped) L.affine[a.val] = a.off;
    auto lane_local = [&] { return new_local(lane_type(L)); };
    L.val[iv.v] = lane_local();
    std::unordered_set<uint32_t> defined{iv.v};
    auto define = [&](const Op& x) {
      for (int k = 0; k < x.n_out; ++k) {
        const ValueId y = m_.out(x, k);
        defined.insert(y.v);
        L.val[y.v] = lane_local();
      }
    };
    for (OpId oi : body.ops) {
      const Op x = m_.op(oi);
      define(x);
      if (x.kind == OpKind::If && x.n_out > 0)
        for (uint32_t r = 0; r < 2; ++r)
          for (OpId ri : m_.regions[x.first_region + r].ops) define(m_.op(ri));
    }
    for (int64_t off : plan.cell_tiles) L.cell[off] = lane_local();
    // Operands that name an adjoint cell or a container rather than read a
    // value: Extract's base, AdjZero / AdjRead, an AdjAccum's destinations.
    auto value_operand = [&](const Op& x, int k) {
      if (x.kind == OpKind::Extract) return k == 1;
      if (x.kind == OpKind::AdjZero || x.kind == OpKind::AdjRead) return false;
      if (x.kind == OpKind::AdjAccum) {
        switch (static_cast<AdjMode>(x.sub)) {
          case AdjMode::BinaryRule:
            return k >= 2;
          case AdjMode::TernaryRule:
            return k >= 3;
          default:
            return k >= 1;
        }
      }
      return true;
    };
    auto load_outside = [&](const Op& x) {
      for (int k = 0; k < x.n_in; ++k) {
        const ValueId v = m_.in(x, k);
        if (!value_operand(x, k) || defined.count(v.v) || L.val.count(v.v))
          continue;
        const uint32_t loc = lane_local();
        L.val[v.v] = loc;
        load_val_scalar(v);
        lane_splat(L);
        c.local_set(loc);
      }
    };
    for (OpId oi : body.ops) {
      const Op x = m_.op(oi);
      load_outside(x);
      if (x.kind == OpKind::If && x.n_out > 0)
        for (uint32_t r = 0; r < 2; ++r)
          for (OpId ri : m_.regions[x.first_region + r].ops)
            load_outside(m_.op(ri));
    }

    // Liveness within the lanes, backwards over the body: an op runs when
    // it has an effect or a check (the interpreter's block fails on a
    // check), or when a live op reads its value.
    {
      std::unordered_set<uint32_t> live;
      auto mark_ins = [&](const Op& x) {
        for (int k = 0; k < x.n_in; ++k) {
          if (!value_operand(x, k)) continue;
          // An affine Extract index comes from the IV, not its lane value.
          if (x.kind == OpKind::Extract && L.affine.count(m_.in(x, k).v))
            continue;
          live.insert(m_.in(x, k).v);
        }
      };
      for (size_t i = body.ops.size(); i-- > 0;) {
        const OpId oi = body.ops[i];
        const Op x = m_.op(oi);
        bool needed = false;
        switch (x.kind) {
          case OpKind::TargetAdd:
          case OpKind::AdjZero:
          case OpKind::AdjAccum:
          case OpKind::CheckIndex:
          case OpKind::Extract:
            needed = true;
            break;
          case OpKind::Cast:
            needed = static_cast<CastOp>(x.sub) == CastOp::ToI32;
            break;
          case OpKind::If:
            needed = x.n_out == 0;
            break;
          case OpKind::Yield:
            continue;
          default:
            break;
        }
        for (int k = 0; k < x.n_out && !needed; ++k)
          needed = live.count(m_.out(x, k).v) != 0;
        if (!needed) {
          L.dead_ops.insert(oi.v);
          continue;
        }
        if (x.kind == OpKind::If && x.n_out > 0) {
          for (uint32_t r = 0; r < 2; ++r) {
            const auto& rops = m_.regions[x.first_region + r].ops;
            for (size_t j = rops.size(); j-- > 0;) {
              const Op rx = m_.op(rops[j]);
              if (rx.kind == OpKind::Yield) {
                for (int k = 0; k < rx.n_in; ++k)
                  if (live.count(m_.out(x, k).v)) live.insert(m_.in(rx, k).v);
                continue;
              }
              bool rneeded = false;
              for (int k = 0; k < rx.n_out; ++k)
                rneeded = rneeded || live.count(m_.out(rx, k).v) != 0;
              if (rneeded) mark_ins(rx);
            }
          }
        }
        mark_ins(x);
      }
    }

    // Segments: the block callouts run once per block over B lanes, as in
    // the interpreter, between fused lane loops over the other ops. A value
    // that one segment defines and a callout or another segment reads goes
    // through a tile, and so does a cell that several segments touch.
    struct Callout {
      size_t idx;  // body op index
      bool rule;   // a UnaryRule's slope, computed before the op
      int32_t fn;
      std::vector<ValueId> in;
      uint32_t out_tile = 0;
    };
    std::vector<Callout> callouts;
    for (size_t i = 0; i < body.ops.size(); ++i) {
      const OpId oi = body.ops[i];
      const Op x = m_.op(oi);
      if (L.dead_ops.count(oi.v)) continue;
      if (x.kind == OpKind::Unary && L.plan_vals.count(m_.in(x, 0).v)) {
        const int32_t fn = block_callout_fn(OpKind::Unary, x.sub, x.aux);
        if (fn >= 0) {
          callouts.push_back({i, false, fn, {m_.in(x, 0)}});
          L.callout_ops.insert(oi.v);
        }
      } else if (x.kind == OpKind::Binary) {
        const int32_t fn = block_callout_fn(OpKind::Binary, x.sub, 0);
        if (fn >= 0) {
          callouts.push_back({i, false, fn, {m_.in(x, 0), m_.in(x, 1)}});
          L.callout_ops.insert(oi.v);
        }
      } else if (x.kind == OpKind::AdjAccum &&
                 static_cast<AdjMode>(x.sub) == AdjMode::UnaryRule) {
        const BlockCalloutInfo* info = find_block_callout_info(
            OpKind::Unary, static_cast<uint16_t>(x.aux & 0xFFFFu));
        if (info && info->adj_slope_fn_id >= 0) {
          callouts.push_back({i, true, info->adj_slope_fn_id, {m_.in(x, 1)}});
          L.slope[oi.v] = lane_local();
        }
      }
    }
    const size_t n_seg = callouts.size() + 1;
    std::vector<size_t> seg_begin(n_seg, 0), seg_end(n_seg, body.ops.size());
    for (size_t k = 0; k < callouts.size(); ++k) {
      seg_end[k] = callouts[k].idx;
      seg_begin[k + 1] = callouts[k].idx + (callouts[k].rule ? 0 : 1);
    }
    // Locations: segment k is 2k, callout k is 2k + 1.
    std::unordered_map<uint32_t, int> def_loc;
    std::unordered_map<uint32_t, std::set<int>> use_loc;
    std::unordered_map<int64_t, std::set<int>> cell_loc;
    auto note_op = [&](const Op& x, int loc) {
      for (int k = 0; k < x.n_out; ++k) def_loc[m_.out(x, k).v] = loc;
      for (int k = 0; k < x.n_in; ++k)
        if (value_operand(x, k)) use_loc[m_.in(x, k).v].insert(loc);
    };
    for (size_t k = 0; k < n_seg; ++k)
      for (size_t i = seg_begin[k]; i < seg_end[k]; ++i) {
        const OpId oi = body.ops[i];
        if (L.callout_ops.count(oi.v) || L.dead_ops.count(oi.v)) continue;
        const Op x = m_.op(oi);
        const int loc = static_cast<int>(2 * k);
        note_op(x, loc);
        if (x.kind == OpKind::If && x.n_out > 0)
          for (uint32_t r = 0; r < 2; ++r)
            for (OpId ri : m_.regions[x.first_region + r].ops)
              note_op(m_.op(ri), loc);
        auto cell_use = [&](int operand) {
          const int64_t off = adj_off(m_.in(x, operand));
          if (L.cell.count(off)) cell_loc[off].insert(loc);
        };
        if (x.kind == OpKind::AdjZero || x.kind == OpKind::AdjRead) {
          cell_use(0);
        } else if (x.kind == OpKind::AdjAccum) {
          const auto mode = static_cast<AdjMode>(x.sub);
          const int n_dst = mode == AdjMode::BinaryRule    ? 2
                            : mode == AdjMode::TernaryRule ? 3
                                                           : 1;
          for (int d = 0; d < n_dst; ++d) cell_use(d);
        }
      }
    for (size_t k = 0; k < callouts.size(); ++k) {
      const int loc = static_cast<int>(2 * k + 1);
      for (ValueId v : callouts[k].in) use_loc[v.v].insert(loc);
      if (!callouts[k].rule)
        def_loc[m_.out(m_.op(body.ops[callouts[k].idx]), 0).v] = loc;
    }
    std::unordered_map<uint32_t, uint32_t> val_tile;
    for (Callout& co : callouts) {
      co.out_tile = n_tiles++;
      if (!co.rule)
        val_tile[m_.out(m_.op(body.ops[co.idx]), 0).v] = co.out_tile;
    }
    std::vector<std::vector<uint32_t>> seg_load(n_seg), seg_store(n_seg);
    std::vector<uint32_t> fill_tiles;  // outside values that a callout reads
    for (const auto& [v, locs] : use_loc) {
      const bool outside = !defined.count(v);
      const auto d = def_loc.find(v);
      const bool is_iv = v == iv.v;
      bool crosses = false;
      for (int loc : locs)
        if (outside ? (loc & 1) : is_iv ? (loc & 1) : loc != d->second)
          crosses = true;
      if (!crosses) continue;
      if (!val_tile.count(v)) val_tile[v] = n_tiles++;
      if (outside) {
        fill_tiles.push_back(v);
        continue;
      }
      if (is_iv) {
        seg_store[0].push_back(v);
        continue;
      }
      if (!(d->second & 1)) seg_store[d->second / 2].push_back(v);
      for (int loc : locs)
        if (!(loc & 1) && loc != d->second) seg_load[loc / 2].push_back(v);
    }
    std::unordered_map<int64_t, uint32_t> cell_tile;
    for (const auto& [off, locs] : cell_loc)
      if (locs.size() > 1) cell_tile[off] = n_tiles++;
    {
      const int64_t need2 = kBlockScratchBase + int64_t{n_tiles} * kBlockLanes;
      if (scratch_doubles_ < need2) scratch_doubles_ = need2;
    }
    // Outside values that a callout reads, in every lane of a tile.
    for (uint32_t v : fill_tiles) {
      load_val_scalar(ValueId{v});
      c.local_set(l_f0_);
      emit_fill_f64(l_scratch_,
                    kBlockScratchBase + val_tile.at(v) * kBlockLanes,
                    kBlockLanes, l_f0_);
    }

    // B and the conditions of Exec::exec_for.
    if (const_bounds) {
      c.local_get(trip);
      c.i64_const(~int64_t{3});
      c.u8(kOpI64And);
      c.i64_const(kBlockLanes);
      c.local_get(trip);
      c.i64_const(kBlockLanes);
      c.u8(kOpI64LtS);
      c.u8(kOpSelect);
    } else {
      c.i64_const(kBlockLanes);
    }
    c.local_set(B);
    c.local_get(trip);
    c.i64_const(kMinBlockTrips);
    c.u8(kOpI64GeS);
    c.local_get(trip);
    c.local_get(B);
    c.u8(kOpI64GeS);
    c.u8(kOpI32And);
    c.local_get(lo);
    c.i64_const(std::numeric_limits<int32_t>::min());
    c.u8(kOpI64GeS);
    c.u8(kOpI32And);
    c.local_get(lo);
    c.i64_const(std::numeric_limits<int32_t>::max());
    c.u8(kOpI64LeS);
    c.u8(kOpI32And);
    c.local_get(trip);
    c.i64_const(int64_t{std::numeric_limits<int32_t>::max()} + 1);
    c.local_get(lo);
    c.u8(kOpI64Sub);
    c.u8(kOpI64LeS);
    c.u8(kOpI32And);
    c.local_set(ok);
    if (chunk_law) {
      c.local_get(B);
      c.i64_const(kBlockLanes);
      c.u8(kOpI64Eq);
      c.local_set(chunk);
    }

    auto set_iv = [&] {
      store_begin(iv);
      c.local_get(lo);
      c.local_get(t);
      c.u8(kOpI64Add);
      c.u8(kOpF64ConvertI64S);
      store_end(iv);
    };
    // trip_addr = scratch + e * 8.
    auto set_trip_addr = [&]() {
      c.local_get(l_scratch_);
      c.local_get(e);
      c.i32_const(3);
      c.u8(kOpI32Shl);
      c.u8(kOpI32Add);
      c.local_set(bp.trip_addr);
    };
    // for (e = 0; e < nb; e += step) { body }, nb the pass's lane count.
    uint32_t nb = B;
    auto lanes = [&](int step, const std::function<bool()>& emit_lane) {
      c.i32_const(0);
      c.local_set(e);
      c.block();
      c.loop();
      c.local_get(e);
      c.u8(kOpI64ExtendI32S);
      c.local_get(nb);
      c.u8(kOpI64GeS);
      c.br_if(1);
      set_trip_addr();
      if (!emit_lane()) return false;
      c.local_get(e);
      c.i32_const(step);
      c.u8(kOpI32Add);
      c.local_set(e);
      c.br(0);
      c.end();
      c.end();
      return true;
    };

    // One block pass over nb lanes from trip t, then t += nb. A failed check
    // leaves the pass's block before any term is added, and the caller runs
    // those trips one at a time. A full pass (B lanes) runs the callouts once
    // over the block and may sum by chunks, as Exec::exec_block_plan_for
    // does. The tail pass covers the trips after the last full block, which
    // the interpreter runs one at a time: its lanes call the scalar functions
    // (unary_value, unary_pullback) in place of the callouts, and it adds
    // the terms lane by lane, so it gives the bits of those trips.
    const uint32_t end = new_local(kValI64);
    const uint32_t nt = new_local(kValI64);
    Lanes LT = L;
    LT.callout_ops.clear();
    LT.slope.clear();
    auto emit_pass = [&](bool tail) -> bool {
      Lanes& PL = tail ? LT : L;
      nb = tail ? nt : B;
      c.block();
      for (const auto& [tile, loc] : bp.any_local) {
        c.i32_const(0);
        c.local_set(loc);
      }
      // The segments, each W lanes at a time in trip order, and the
      // callouts between them.
      const uint32_t fail_depth = c.depth;
      size_t shadow_next = 0;
      auto tile_addr = [&](uint32_t tile) {
        c.local_get(l_scratch_);
        c.i32_const(static_cast<int32_t>(block_tile_off(tile)));
        c.u8(kOpI32Add);
      };
      for (size_t k = 0; k < (tail ? 1 : n_seg); ++k) {
        const size_t sb = tail ? 0 : seg_begin[k];
        const size_t se = tail ? body.ops.size() : seg_end[k];
        bool used = se > sb || (!tail && !seg_store[k].empty());
        if (used && !lanes(PL.W, [&] {
              // iv lanes: lo + t + e (+ 1).
              c.local_get(lo);
              c.local_get(t);
              c.u8(kOpI64Add);
              c.local_get(e);
              c.u8(kOpI64ExtendI32S);
              c.u8(kOpI64Add);
              c.local_tee(l_k0_);
              c.u8(kOpI32WrapI64);
              c.local_set(bp.iv_i32);
              c.local_get(l_k0_);
              c.u8(kOpF64ConvertI64S);
              if (PL.W == 2) {
                c.simd(kSimdF64x2Splat);
                c.f64x2_const(0.0, 1.0);
                c.simd(kSimdF64x2Add);
              }
              c.local_set(PL.val.at(iv.v));
              auto load_tile = [&](uint32_t tile, uint32_t loc) {
                c.local_get(bp.trip_addr);
                if (PL.W == 2)
                  c.v128_load(block_tile_off(tile));
                else
                  c.f64_load(block_tile_off(tile));
                c.local_set(loc);
              };
              if (!tail)
                for (uint32_t v : seg_load[k])
                  load_tile(val_tile.at(v), PL.val.at(v));
              for (const auto& [off, tile] : cell_tile)
                if (!tail && cell_loc.at(off).count(static_cast<int>(2 * k)))
                  load_tile(tile, PL.cell.at(off));
              for (size_t j = 0; j < callouts.size(); ++j)
                if (!tail && callouts[j].rule && j + 1 == k)
                  load_tile(callouts[j].out_tile,
                            PL.slope.at(body.ops[callouts[j].idx].v));
              if (!emit_lane_ops(PL, body, sb, se, plan, bp, fail_depth,
                                 &shadow_next))
                return false;
              if (!tail)
                for (uint32_t v : seg_store[k]) {
                  c.local_get(PL.val.at(v));
                  lane_store(PL, bp.trip_addr, block_tile_off(val_tile.at(v)));
                }
              for (const auto& [off, tile] : cell_tile)
                if (!tail && cell_loc.at(off).count(static_cast<int>(2 * k))) {
                  c.local_get(PL.cell.at(off));
                  lane_store(PL, bp.trip_addr, block_tile_off(tile));
                }
              return true;
            }))
          return false;
        if (tail || k == callouts.size()) break;
        const Callout& co = callouts[k];
        c.i32_const(co.fn);
        for (ValueId v : co.in) tile_addr(val_tile.at(v.v));
        tile_addr(co.out_tile);
        c.local_get(nb);
        c.u8(kOpI32WrapI64);
        emit_call(co.in.size() == 2 ? ImportId::BlockBinary
                                    : ImportId::BlockUnary);
      }
      if (shadow_next != plan.shadow_writes.size())
        return fail("block lanes: shadow writes differ from the plan");

      c.block();  // folded
      if (chunk_law && !tail) {
        // Chunk sums with tentative commit; depth 0 inside is the failure
        // exit, which falls through to the lane-by-lane fold.
        c.local_get(chunk);
        c.if_();
        c.block();
        const uint32_t tlp = new_local(kValF64), tlpc = new_local(kValF64);
        const uint32_t cs = new_local(kValF64);
        c.local_get(l_lp_);
        c.local_set(tlp);
        c.local_get(l_lpc_);
        c.local_set(tlpc);
        for (size_t k = 0; k < plan.target_adds.size(); ++k) {
          emit_chunk_tree(target_tiles[k], cs);
          emit_chunk_combine(tlp, tlpc, plan.target_adds[k].compensated, cs, 0);
        }
        struct Tent {
          int64_t aoff, coff;
          uint32_t s, e;
        };
        std::vector<Tent> tents;
        for (size_t k = 0; k < plan.shadow_writes.size(); ++k) {
          const BlockShadowWrite& sw = plan.shadow_writes[k];
          const int64_t aoff = adj_off(ValueId{sw.dst});
          if (aoff != sw.adj_off)
            return fail("block loop: shadow cell offset differs from its plan");
          const int64_t coff =
              sw.compensated ? comp_off(ValueId{sw.dst}) : int64_t{-1};
          size_t ti = 0;
          while (ti < tents.size() && tents[ti].aoff != aoff) ++ti;
          if (ti == tents.size()) {
            tents.push_back({aoff, -1, new_local(kValF64), new_local(kValF64)});
            push_addr(l_adj_, aoff);
            c.f64_load();
            c.local_set(tents[ti].s);
          }
          if (coff >= 0 && tents[ti].coff < 0) {
            tents[ti].coff = coff;
            push_addr(l_adj_, coff);
            c.f64_load();
            c.local_set(tents[ti].e);
          }
          const auto any = bp.any_local.find(shadow_tiles[k]);
          uint32_t depth = 0;
          if (any != bp.any_local.end()) {
            c.local_get(any->second);
            c.if_();
            depth = 1;
          }
          emit_chunk_tree(shadow_tiles[k], cs);
          emit_chunk_combine(tents[ti].s, tents[ti].e,
                             sw.compensated && tents[ti].coff >= 0, cs, depth);
          if (depth) c.end();
        }
        if (!plan.target_adds.empty()) {
          c.local_get(tlp);
          c.local_set(l_lp_);
          c.local_get(tlpc);
          c.local_set(l_lpc_);
        }
        for (const Tent& tc : tents) {
          push_addr(l_adj_, tc.aoff);
          c.local_get(tc.s);
          c.f64_store();
          if (tc.coff >= 0) {
            push_addr(l_adj_, tc.coff);
            c.local_get(tc.e);
            c.f64_store();
          }
        }
        c.br(2);  // block(0), if(1), folded(2)
        c.end();
        c.end();
      }
      // Lane by lane: the target terms, then the shadow terms.
      if (!lanes(1, [&]() {
            for (size_t k = 0; k < plan.target_adds.size(); ++k) {
              c.local_get(bp.trip_addr);
              c.f64_load(block_tile_off(target_tiles[k]));
              c.local_set(l_f0_);
              if (plan.target_adds[k].compensated) {
                emit_two_sum_locals(l_lp_, l_lpc_, l_f0_);
              } else {
                c.local_get(l_lp_);
                c.local_get(l_f0_);
                c.u8(kOpF64Add);
                c.local_set(l_lp_);
              }
            }
            for (size_t k = 0; k < plan.shadow_writes.size(); ++k) {
              const BlockShadowWrite& sw = plan.shadow_writes[k];
              const auto mask = bp.mask_tile.find(shadow_tiles[k]);
              if (mask != bp.mask_tile.end()) {
                c.local_get(bp.trip_addr);
                c.f64_load(block_tile_off(mask->second));
                c.f64_const(0.0);
                c.u8(kOpF64Ne);
                c.if_();
              }
              c.local_get(bp.trip_addr);
              c.f64_load(block_tile_off(shadow_tiles[k]));
              c.local_set(l_f0_);
              c.i32_const(0);
              c.local_set(l_i0_);
              emit_adj_update_elem(ValueId{sw.dst}, l_i0_, l_f0_, false,
                                   sw.compensated);
              if (mask != bp.mask_tile.end()) c.end();
            }
            return true;
          }))
        return false;
      c.end();  // folded
      // The indexed terms, lane by lane in body order. A term at iv + off
      // into a cell that no other indexed term of the loop writes goes W
      // lanes at a time: its lanes write distinct elements, so the order
      // does not matter. The trips of the tail pass add as Exec does for
      // one trip: compensated for a kCompensated op.
      std::vector<OpId> idx_scalar, idx_vec;
      for (OpId ioi : index_ops) {
        const Op io = m_.op(ioi);
        const bool comp = tail && (io.flags & kCompensated) != 0;
        bool alone = true;
        for (OpId other : index_ops)
          if (other != ioi &&
              adj_off(m_.in(m_.op(other), 0)) == adj_off(m_.in(io, 0)))
            alone = false;
        (PL.affine.count(m_.in(io, 2).v) && alone && !comp ? idx_vec
                                                           : idx_scalar)
            .push_back(ioi);
      }
      // i0 = lo + t + e + off, the element of lane e.
      auto affine_index = [&](const Op& io) {
        c.local_get(lo);
        c.local_get(t);
        c.u8(kOpI64Add);
        c.u8(kOpI32WrapI64);
        c.local_get(e);
        c.u8(kOpI32Add);
        const int32_t off = PL.affine.at(m_.in(io, 2).v);
        if (off != 0) {
          c.i32_const(off);
          c.u8(kOpI32Add);
        }
        c.local_set(l_i0_);
      };
      if (!idx_vec.empty() && !lanes(PL.W, [&]() {
            for (OpId ioi : idx_vec) {
              const Op io = m_.op(ioi);
              const int64_t aoff = adj_off(m_.in(io, 0));
              if (aoff < 0) continue;
              affine_index(io);
              push_addr_idx(l_adj_, aoff, l_i0_);
              c.local_tee(l_i2_);
              c.local_get(l_i2_);
              if (PL.W == 2)
                c.v128_load();
              else
                c.f64_load();
              c.local_get(bp.trip_addr);
              if (PL.W == 2) {
                c.v128_load(block_tile_off(bp.index_tile.at(ioi.v)));
                c.simd(kSimdF64x2Add);
                c.v128_store();
              } else {
                c.f64_load(block_tile_off(bp.index_tile.at(ioi.v)));
                c.u8(kOpF64Add);
                c.f64_store();
              }
            }
            return true;
          }))
        return false;
      if (!idx_scalar.empty() && !lanes(1, [&]() {
            for (OpId ioi : idx_scalar) {
              const Op io = m_.op(ioi);
              const uint32_t tile = bp.index_tile.at(ioi.v);
              if (PL.affine.count(m_.in(io, 2).v)) {
                affine_index(io);
              } else {
                c.local_get(bp.trip_addr);
                c.f64_load(block_tile_off(tile + 1));
                c.u8(kOpI32TruncF64S);
                c.local_set(l_i0_);
              }
              c.local_get(bp.trip_addr);
              c.f64_load(block_tile_off(tile));
              c.local_set(l_f0_);
              emit_adj_update_elem(m_.in(io, 0), l_i0_, l_f0_, false,
                                   tail && (io.flags & kCompensated) != 0);
            }
            return true;
          }))
        return false;
      c.local_get(t);
      c.local_get(nb);
      c.u8(kOpI64Add);
      c.local_set(t);
      return true;
    };

    c.i64_const(0);
    c.local_set(t);
    c.loop();  // blocks
    c.local_get(ok);
    c.local_get(t);
    c.local_get(B);
    c.u8(kOpI64Add);
    c.local_get(trip);
    c.u8(kOpI64LeS);
    c.u8(kOpI32And);
    c.if_();
    {
      c.local_get(t);
      c.local_get(B);
      c.u8(kOpI64Add);
      c.local_set(end);
      if (!emit_pass(false)) return false;
      c.br(2);  // fail block(0), if(1), blocks(2)
      c.end();
    }
    c.else_();
    c.local_get(trip);
    c.local_set(end);
    // The tail, in whole lane groups; an odd last trip runs alone.
    c.local_get(ok);
    c.if_();
    c.local_get(trip);
    c.local_get(t);
    c.u8(kOpI64Sub);
    c.i64_const(-static_cast<int64_t>(L.W));
    c.u8(kOpI64And);
    c.local_tee(nt);
    c.i64_const(0);
    c.u8(kOpI64GtS);
    c.if_();
    if (!emit_pass(true)) return false;
    c.end();  // fail block
    c.end();
    c.end();
    c.end();

    // Trips [t, end), one at a time.
    c.block();
    c.loop();
    c.local_get(t);
    c.local_get(end);
    c.u8(kOpI64GeS);
    c.br_if(1);
    set_iv();
    if (!emit_region(op.region_id(0))) return false;
    c.local_get(t);
    c.i64_const(1);
    c.u8(kOpI64Add);
    c.local_set(t);
    c.br(0);
    c.end();
    c.end();
    c.local_get(t);
    c.local_get(trip);
    c.u8(kOpI64LtS);
    c.br_if(0);  // blocks
    c.end();
    // The IV ends at its last trip, as after exec_block_plan_for.
    c.local_get(trip);
    c.i64_const(0);
    c.u8(kOpI64GtS);
    c.if_();
    c.local_get(trip);
    c.i64_const(1);
    c.u8(kOpI64Sub);
    c.local_set(t);
    set_iv();
    c.end();
    ++stats_.block_loops;
    if (chunk_law) ++stats_.chunk_loops;
    return true;
  }

  // Emit one StanLIR-Core op.
  bool emit_op(OpId oi, const Op& op) {
    ++stats_.ops_emitted;
    WasmBuf& c = out_->code;
    cur_op_ = oi.v;
    cur_shadow_ = 0;

    switch (op.kind) {
      case OpKind::Const: {
        const ValueId y = m_.out(op, 0);
        const int64_t n = val_len(y);
        if (n == 1 && op.aux < m_.pool.size()) {
          store_begin(y);
          c.f64_const(m_.pool[op.aux]);
          store_end(y);
        } else {
          emit_memcpy_f64(l_vals_, val_off(y), l_pool_, op.aux, n);
        }
        return true;
      }
      case OpKind::Arg: {
        const ValueId y = m_.out(op, 0);
        if (val_len(y) == 1) {
          store_begin(y);
          push_addr(l_data_, op.aux);
          c.f64_load();
          store_end(y);
          return true;
        }
        emit_memcpy_f64(l_vals_, val_off(y), l_data_, op.aux, val_len(y));
        return true;
      }
      case OpKind::Unary: {
        const ValueId x = m_.in(op, 0), y = m_.out(op, 0);
        const int64_t n = val_len(y);
        const auto uop = static_cast<UnaryOp>(op.sub);
        if (n == 1) {
          store_begin(y);
          load_val_scalar(x);
          if (!emit_unary_scalar(uop, op.aux)) return false;
          store_end(y);
          return true;
        }
        LocalGuard idx(this, kValI32);
        c.i32_const(0);
        c.local_set(idx);
        if (simd_ && unary_is_simd_native(uop, op.aux) && n >= 2) {
          const int64_t vec_end = n & ~int64_t{1};
          c.block();
          c.loop();
          c.local_get(idx);
          c.i32_const(static_cast<int32_t>(vec_end));
          c.u8(kOpI32GeS);
          c.br_if(1);
          push_addr_idx(l_vals_, val_off(y), idx);
          push_addr_idx(l_vals_, val_off(x), idx);
          c.v128_load();
          emit_unary_simd(uop);
          c.v128_store();
          c.local_get(idx);
          c.i32_const(2);
          c.u8(kOpI32Add);
          c.local_set(idx);
          c.br(0);
          c.end();
          c.end();
          if (n & 1) {
            push_addr(l_vals_, val_off(y) + vec_end);
            push_addr(l_vals_, val_off(x) + vec_end);
            c.f64_load();
            if (!emit_unary_scalar(uop, op.aux)) return false;
            c.f64_store();
          }
          return true;
        }
        c.block();
        c.loop();
        c.local_get(idx);
        c.i32_const(static_cast<int32_t>(n));
        c.u8(kOpI32GeS);
        c.br_if(1);
        push_addr_idx(l_vals_, val_off(y), idx);
        load_elem(x, idx);
        if (!emit_unary_scalar(uop, op.aux)) return false;
        c.f64_store();
        c.local_get(idx);
        c.i32_const(1);
        c.u8(kOpI32Add);
        c.local_set(idx);
        c.br(0);
        c.end();
        c.end();
        return true;
      }
      case OpKind::Binary: {
        const ValueId a = m_.in(op, 0), b = m_.in(op, 1), y = m_.out(op, 0);
        const int64_t n = val_len(y), la = val_len(a), lb = val_len(b);
        const auto bop = static_cast<BinaryOp>(op.sub);
        if (n == 1) {
          store_begin(y);
          load_val_scalar(a);
          load_val_scalar(b);
          if (!emit_binary_scalar(bop)) return false;
          store_end(y);
          return true;
        }
        LocalGuard idx(this, kValI32);
        c.i32_const(0);
        c.local_set(idx);
        if (simd_ && binary_is_simd_native(bop) && n >= 2) {
          const int64_t vec_end = n & ~int64_t{1};
          c.block();
          c.loop();
          c.local_get(idx);
          c.i32_const(static_cast<int32_t>(vec_end));
          c.u8(kOpI32GeS);
          c.br_if(1);
          push_addr_idx(l_vals_, val_off(y), idx);
          if (la == 1) {
            load_val_scalar(a);
            c.simd(kSimdF64x2Splat);
          } else {
            push_addr_idx(l_vals_, val_off(a), idx);
            c.v128_load();
          }
          if (lb == 1) {
            load_val_scalar(b);
            c.simd(kSimdF64x2Splat);
          } else {
            push_addr_idx(l_vals_, val_off(b), idx);
            c.v128_load();
          }
          emit_binary_simd(bop);
          c.v128_store();
          c.local_get(idx);
          c.i32_const(2);
          c.u8(kOpI32Add);
          c.local_set(idx);
          c.br(0);
          c.end();
          c.end();
          if (n & 1) {
            push_addr(l_vals_, val_off(y) + vec_end);
            push_addr(l_vals_, val_off(a) + (la == 1 ? 0 : vec_end));
            c.f64_load();
            push_addr(l_vals_, val_off(b) + (lb == 1 ? 0 : vec_end));
            c.f64_load();
            if (!emit_binary_scalar(bop)) return false;
            c.f64_store();
          }
          return true;
        }
        c.block();
        c.loop();
        c.local_get(idx);
        c.i32_const(static_cast<int32_t>(n));
        c.u8(kOpI32GeS);
        c.br_if(1);
        push_addr_idx(l_vals_, val_off(y), idx);
        if (la == 1)
          load_val_scalar(a);
        else {
          load_elem(a, idx);
        }
        if (lb == 1)
          load_val_scalar(b);
        else {
          load_elem(b, idx);
        }
        if (!emit_binary_scalar(bop)) return false;
        c.f64_store();
        c.local_get(idx);
        c.i32_const(1);
        c.u8(kOpI32Add);
        c.local_set(idx);
        c.br(0);
        c.end();
        c.end();
        return true;
      }
      case OpKind::Ternary: {
        const ValueId a = m_.in(op, 0), b = m_.in(op, 1), cv = m_.in(op, 2),
                      y = m_.out(op, 0);
        const int64_t n = val_len(y), la = val_len(a), lb = val_len(b),
                      lc = val_len(cv);
        const bool mix = static_cast<TernaryOp>(op.sub) == TernaryOp::LogMix;
        const bool contracted = !mix && (op.aux & kFmaContracted);
        auto emit_one = [&](uint32_t idx_local, bool scalar_only) {
          if (scalar_only) {
            store_begin(y);
          } else {
            push_addr_idx(l_vals_, val_off(y), idx_local);
          }
          auto load_arg = [&](ValueId v, int64_t lv) {
            if (scalar_only || lv == 1) {
              load_val_scalar(v);
            } else {
              load_elem(v, idx_local);
            }
          };
          if (contracted) {
            load_arg(a, la);
            if (op.aux & kFmaNegProduct) c.u8(kOpF64Neg);
            load_arg(b, lb);
            c.u8(kOpF64Mul);
            load_arg(cv, lc);
            if (op.aux & kFmaNegAddend) c.u8(kOpF64Neg);
            c.u8(kOpF64Add);
          } else {
            c.local_get(l_ctx_);
            c.i32_const(static_cast<int32_t>(op.sub));
            load_arg(a, la);
            load_arg(b, lb);
            load_arg(cv, lc);
            emit_call(ImportId::MathTernary);
            if (mix) {
              c.local_set(l_f0_);
              c.local_get(l_ctx_);
              c.i32_load(kOffStatus);
              emit_check_status();
              c.local_get(l_f0_);
            }
          }
          if (scalar_only)
            store_end(y);
          else
            c.f64_store();
        };
        if (n == 1) {
          emit_one(0, true);
          return true;
        }
        LocalGuard idx(this, kValI32);
        loop_begin(idx, n);
        emit_one(idx, false);
        loop_end(idx, n);
        return true;
      }
      case OpKind::Cmp: {
        const ValueId a = m_.in(op, 0), b = m_.in(op, 1), y = m_.out(op, 0);
        const int64_t n = val_len(y), la = val_len(a), lb = val_len(b);
        uint8_t cmp_op = kOpF64Eq;
        switch (static_cast<CmpOp>(op.sub)) {
          case CmpOp::Lt:
            cmp_op = kOpF64Lt;
            break;
          case CmpOp::Le:
            cmp_op = kOpF64Le;
            break;
          case CmpOp::Gt:
            cmp_op = kOpF64Gt;
            break;
          case CmpOp::Ge:
            cmp_op = kOpF64Ge;
            break;
          case CmpOp::Eq:
            cmp_op = kOpF64Eq;
            break;
          case CmpOp::Ne:
            cmp_op = kOpF64Ne;
            break;
          case CmpOp::Count_:
            return fail("bad CmpOp");
        }
        if (n == 1) {
          store_begin(y);
          load_val_scalar(a);
          load_val_scalar(b);
          c.u8(cmp_op);
          c.u8(kOpF64ConvertI32U);
          store_end(y);
          return true;
        }
        LocalGuard idx(this, kValI32);
        loop_begin(idx, n);
        push_addr_idx(l_vals_, val_off(y), idx);
        if (la == 1)
          load_val_scalar(a);
        else {
          load_elem(a, idx);
        }
        if (lb == 1)
          load_val_scalar(b);
        else {
          load_elem(b, idx);
        }
        c.u8(cmp_op);
        c.u8(kOpF64ConvertI32U);
        c.f64_store();
        loop_end(idx, n);
        return true;
      }
      case OpKind::Select: {
        const ValueId cv = m_.in(op, 0), a = m_.in(op, 1), b = m_.in(op, 2),
                      y = m_.out(op, 0);
        const int64_t n = val_len(y), lc = val_len(cv), la = val_len(a),
                      lb = val_len(b);
        auto emit_one = [&](uint32_t idx, bool scalar_only) {
          if (scalar_only)
            store_begin(y);
          else
            push_addr_idx(l_vals_, val_off(y), idx);
          auto load_arg = [&](ValueId v, int64_t lv) {
            if (scalar_only || lv == 1)
              load_val_scalar(v);
            else {
              load_elem(v, idx);
            }
          };
          load_arg(a, la);
          load_arg(b, lb);
          load_arg(cv, lc);
          c.f64_const(0.0);
          c.u8(kOpF64Ne);
          c.u8(kOpSelect);
          if (scalar_only)
            store_end(y);
          else
            c.f64_store();
        };
        if (n == 1) {
          emit_one(0, true);
          return true;
        }
        LocalGuard idx(this, kValI32);
        loop_begin(idx, n);
        emit_one(idx, false);
        loop_end(idx, n);
        return true;
      }
      case OpKind::Cast: {
        const ValueId x = m_.in(op, 0), y = m_.out(op, 0);
        const int64_t n = val_len(y);
        const auto cop = static_cast<CastOp>(op.sub);
        if (cop == CastOp::ToF64) {
          copy_val(y, x);
          return true;
        }
        auto emit_one = [&](uint32_t idx, bool scalar_only) {
          if (scalar_only)
            store_begin(y);
          else
            push_addr_idx(l_vals_, val_off(y), idx);
          if (scalar_only)
            load_val_scalar(x);
          else {
            load_elem(x, idx);
          }
          if (cop == CastOp::ToI1) {
            c.f64_const(0.0);
            c.u8(kOpF64Ne);
            c.u8(kOpF64ConvertI32U);
          } else {
            c.local_set(l_f0_);
            c.local_get(l_f0_);
            c.f64_const(static_cast<double>(INT_MIN));
            c.u8(kOpF64Ge);
            c.local_get(l_f0_);
            c.f64_const(static_cast<double>(INT_MAX));
            c.u8(kOpF64Le);
            c.u8(kOpI32Mul);
            c.u8(kOpI32Eqz);
            c.if_();
            emit_check_failed(ImportId::CastI32Fail,
                              [&] { c.local_get(l_ctx_); });
            c.end();
            c.local_get(l_f0_);
            c.u8(kOpF64Trunc);
          }
          if (scalar_only)
            store_end(y);
          else
            c.f64_store();
        };
        if (n == 1) {
          emit_one(0, true);
          return true;
        }
        LocalGuard idx(this, kValI32);
        loop_begin(idx, n);
        emit_one(idx, false);
        loop_end(idx, n);
        return true;
      }
      case OpKind::Extract: {
        const ValueId x = m_.in(op, 0), y = m_.out(op, 0);
        store_begin(y);
        emit_flat_index(op, 1, op.n_in - 1, m_.type(x));
        c.local_set(l_i0_);
        load_elem(x, l_i0_);
        store_end(y);
        return true;
      }
      case OpKind::Insert:
        return emit_insert(op);
      case OpKind::Gather: {
        const ValueId x = m_.in(op, 0), idx_v = m_.in(op, 1), y = m_.out(op, 0);
        const int64_t size = val_len(x), n = val_len(y);
        if (op.law & kGatherRun) {
          load_val_scalar(idx_v);
          emit_checked_run_start(n, size);
          c.local_set(l_i0_);
          push_addr_idx(l_vals_, val_off(x), l_i0_);
          c.local_set(l_i1_);
          emit_memcpy_f64(l_vals_, val_off(y), l_i1_, 0, n);
          return true;
        }
        LocalGuard k(this, kValI32);
        loop_begin(k, n);
        push_addr_idx(l_vals_, val_off(y), k);
        load_elem(idx_v, k);
        emit_checked_index_0based(size);
        c.local_set(l_i0_);
        load_elem(x, l_i0_);
        c.f64_store();
        loop_end(k, n);
        return true;
      }
      case OpKind::ScatterAdd: {
        const ValueId base = m_.in(op, 0), idx_v = m_.in(op, 1),
                      v = m_.in(op, 2), y = m_.out(op, 0);
        const int64_t size = val_len(y), n_idx = val_len(idx_v),
                      lv = val_len(v);
        emit_memcpy_f64(l_vals_, val_off(y), l_vals_, val_off(base), size);
        LocalGuard k(this, kValI32);
        LocalGuard n_loc(this, kValI32);
        loop_begin(k, n_idx);
        if (op.law & kDescending) {
          c.i32_const(static_cast<int32_t>(n_idx - 1));
          c.local_get(k);
          c.u8(kOpI32Sub);
          c.local_set(n_loc);
        } else {
          c.local_get(k);
          c.local_set(n_loc);
        }
        load_elem(idx_v, n_loc);
        emit_checked_index_0based(size);
        c.local_set(l_i0_);
        push_addr_idx(l_vals_, val_off(y), l_i0_);
        c.local_tee(l_i1_);
        c.local_get(l_i1_);
        c.f64_load();
        if (lv == 1)
          load_val_scalar(v);
        else {
          load_elem(v, n_loc);
        }
        c.u8(kOpF64Add);
        c.f64_store();
        loop_end(k, n_idx);
        return true;
      }
      case OpKind::Broadcast: {
        const ValueId x = m_.in(op, 0), y = m_.out(op, 0);
        load_val_scalar(x);
        c.local_set(l_f0_);
        emit_fill_f64(l_vals_, val_off(y), val_len(y), l_f0_);
        return true;
      }
      case OpKind::Reshape:
      case OpKind::Copy: {
        copy_val(m_.out(op, 0), m_.in(op, 0));
        return true;
      }
      case OpKind::Concat: {
        const ValueId y = m_.out(op, 0);
        int64_t off = val_off(y);
        for (int k = 0; k < op.n_in; ++k) {
          const ValueId x = m_.in(op, k);
          const int64_t lx = val_len(x);
          if (lx == 1) {
            push_addr(l_vals_, off);
            load_val_scalar(x);
            c.f64_store();
          } else {
            emit_memcpy_f64(l_vals_, off, l_vals_, val_off(x), lx);
          }
          off += lx;
        }
        return true;
      }
      case OpKind::CallKernel:
      case OpKind::Rng: {
        keep_in_memory(op);
        c.local_get(l_ctx_);
        c.i32_const(static_cast<int32_t>(fn_idx_));
        c.i32_const(static_cast<int32_t>(oi.v));
        emit_call(ImportId::CallKernel);
        emit_check_status();
        return true;
      }
      case OpKind::For:
        return emit_for(op);
      case OpKind::While:
        return emit_while(op);
      case OpKind::If:
        return emit_if(op);
      case OpKind::Yield:
        return true;
      case OpKind::TargetAdd: {
        const ValueId x = m_.in(op, 0);
        const int64_t n = val_len(x);
        const bool comp = (op.flags & kCompensated) != 0;
        auto emit_one = [&](uint32_t idx, bool scalar_only) {
          if (scalar_only)
            load_val_scalar(x);
          else {
            load_elem(x, idx);
          }
          c.local_set(l_f0_);
          if (comp) {
            emit_two_sum_locals(l_lp_, l_lpc_, l_f0_);
          } else {
            c.local_get(l_lp_);
            c.local_get(l_f0_);
            c.u8(kOpF64Add);
            c.local_set(l_lp_);
          }
        };
        if (n == 1) {
          emit_one(0, true);
          return true;
        }
        LocalGuard idx(this, kValI32);
        loop_begin(idx, n);
        emit_one(idx, false);
        loop_end(idx, n);
        return true;
      }
      case OpKind::Reject:
      case OpKind::FatalError: {
        keep_in_memory(op);
        emit_check_failed(ImportId::Message, [&] {
          c.local_get(l_ctx_);
          c.i32_const(static_cast<int32_t>(fn_idx_));
          c.i32_const(static_cast<int32_t>(oi.v));
        });
        return true;
      }
      case OpKind::Print: {
        keep_in_memory(op);
        c.local_get(l_ctx_);
        c.i32_const(static_cast<int32_t>(fn_idx_));
        c.i32_const(static_cast<int32_t>(oi.v));
        emit_call(ImportId::Message);
        emit_check_status();
        return true;
      }
      case OpKind::CheckIndex: {
        const ValueId x = m_.in(op, 0);
        const int64_t size = static_cast<int64_t>(op.aux);
        load_val_scalar(x);
        c.local_set(l_f0_);
        c.local_get(l_f0_);
        c.f64_const(1.0);
        c.u8(kOpF64Ge);
        c.local_get(l_f0_);
        c.f64_const(static_cast<double>(size));
        c.u8(kOpF64Le);
        c.u8(kOpI32Mul);
        c.u8(kOpI32Eqz);
        c.if_();
        emit_check_failed(ImportId::CheckIndex, [&] {
          c.local_get(l_ctx_);
          c.local_get(l_f0_);
          c.i64_const(size);
          c.i32_const(static_cast<int32_t>(op.sub));
        });
        c.end();
        if (op.n_out > 0) {
          const ValueId y = m_.out(op, 0);
          if (val_off(y) != val_off(x)) {
            store_begin(y);
            c.local_get(l_f0_);
            store_end(y);
          }
        }
        return true;
      }
      case OpKind::TapePushF64: {
        for (int k = 0; k < op.n_in; ++k) {
          const ValueId x = m_.in(op, k);
          if (val_len(x) == 1) {
            LocalGuard f(this, kValF64);
            load_val_scalar(x);
            c.local_set(f);
            emit_tape_push_f64_scalar(f);
          } else {
            emit_tape_push_f64(val_off(x), val_len(x));
          }
        }
        return true;
      }
      case OpKind::TapePushBit: {
        load_val_scalar(m_.in(op, 0));
        c.f64_const(0.0);
        c.u8(kOpF64Ne);
        c.local_set(l_i0_);
        emit_tape_push_bit(l_i0_);
        return true;
      }
      case OpKind::TapePushTrip: {
        load_val_scalar(m_.in(op, 0));
        c.u8(kOpI64TruncF64S);
        c.local_set(l_k1_);
        emit_tape_push_trip(l_k1_);
        return true;
      }
      case OpKind::TapePopF64:
      case OpKind::TapeReadF64: {
        const uint32_t pos_off =
            op.kind == OpKind::TapeReadF64 ? kOffTapeF64Cur : kOffTapeF64Top;
        int64_t total = 0;
        for (int k = 0; k < op.n_out; ++k) total += val_len(m_.out(op, k));
        c.local_get(l_ctx_);
        c.i64_load(pos_off);
        c.local_tee(l_k0_);
        c.i64_const(total);
        c.u8(kOpI64LtS);
        c.if_();
        c.local_get(l_ctx_);
        c.i32_const(0);
        emit_call(ImportId::TapeUnderflow);
        c.u8(kOpDrop);
        emit_error_return();
        c.end();
        c.local_get(l_k0_);
        c.i64_const(total);
        c.u8(kOpI64Sub);
        c.local_tee(l_k0_);
        c.local_set(l_k1_);
        c.local_get(l_ctx_);
        c.local_get(l_k0_);
        c.i64_store(pos_off);
        c.local_get(l_ctx_);
        c.i32_load(kOffTapeF64);
        c.local_get(l_k1_);
        c.u8(kOpI32WrapI64);
        c.i32_const(3);
        c.u8(kOpI32Shl);
        c.u8(kOpI32Add);
        c.local_set(l_i1_);
        int64_t off = 0;
        for (int k = 0; k < op.n_out; ++k) {
          const ValueId y = m_.out(op, k);
          const int64_t ly = val_len(y);
          if (ly == 1) {
            store_begin(y);
            push_addr(l_i1_, off);
            c.f64_load();
            store_end(y);
          } else {
            emit_memcpy_f64(l_vals_, val_off(y), l_i1_, off, ly);
          }
          off += ly;
        }
        return true;
      }
      case OpKind::TapePopBit:
      case OpKind::TapeReadBit: {
        const uint32_t pos_off =
            op.kind == OpKind::TapeReadBit ? kOffTapeBitCur : kOffTapeBitTop;
        c.local_get(l_ctx_);
        c.i64_load(pos_off);
        c.local_tee(l_k0_);
        c.i64_const(1);
        c.u8(kOpI64LtS);
        c.if_();
        c.local_get(l_ctx_);
        c.i32_const(1);
        emit_call(ImportId::TapeUnderflow);
        c.u8(kOpDrop);
        emit_error_return();
        c.end();
        c.local_get(l_k0_);
        c.i64_const(1);
        c.u8(kOpI64Sub);
        c.local_set(l_k0_);
        c.local_get(l_ctx_);
        c.local_get(l_k0_);
        c.i64_store(pos_off);
        store_begin(m_.out(op, 0));
        c.local_get(l_ctx_);
        c.i32_load(kOffTapeBits);
        c.local_get(l_k0_);
        c.i64_const(6);
        c.u8(kOpI64ShrS);
        c.u8(kOpI32WrapI64);
        c.i32_const(3);
        c.u8(kOpI32Shl);
        c.u8(kOpI32Add);
        c.i64_load();
        c.local_get(l_k0_);
        c.i64_const(63);
        c.u8(kOpI64And);
        c.u8(kOpI64ShrU);
        c.i64_const(1);
        c.u8(kOpI64And);
        c.u8(kOpI32WrapI64);
        c.u8(kOpF64ConvertI32U);
        store_end(m_.out(op, 0));
        return true;
      }
      case OpKind::TapePopTrip:
      case OpKind::TapeReadTrip: {
        const uint32_t pos_off =
            op.kind == OpKind::TapeReadTrip ? kOffTapeTripCur : kOffTapeTripTop;
        c.local_get(l_ctx_);
        c.i64_load(pos_off);
        c.local_tee(l_k0_);
        c.i64_const(1);
        c.u8(kOpI64LtS);
        c.if_();
        c.local_get(l_ctx_);
        c.i32_const(2);
        emit_call(ImportId::TapeUnderflow);
        c.u8(kOpDrop);
        emit_error_return();
        c.end();
        c.local_get(l_k0_);
        c.i64_const(1);
        c.u8(kOpI64Sub);
        c.local_set(l_k0_);
        c.local_get(l_ctx_);
        c.local_get(l_k0_);
        c.i64_store(pos_off);
        store_begin(m_.out(op, 0));
        c.local_get(l_ctx_);
        c.i32_load(kOffTapeTrips);
        c.local_get(l_k0_);
        c.u8(kOpI32WrapI64);
        c.i32_const(3);
        c.u8(kOpI32Shl);
        c.u8(kOpI32Add);
        c.i64_load();
        c.u8(kOpF64ConvertI64S);
        store_end(m_.out(op, 0));
        return true;
      }
      case OpKind::AdjZero:
        return emit_adj_zero(op);
      case OpKind::AdjRead: {
        const ValueId v = m_.in(op, 0), y = m_.out(op, 0);
        const int64_t aoff = adj_off(v);
        if (aoff < 0) return fail("AdjRead without adjoint cell");
        if (op.n_in == 1 && val_len(y) != 1) {
          emit_memcpy_f64(l_vals_, val_off(y), l_adj_, aoff, val_len(y));
        } else if (op.n_in == 1) {
          store_begin(y);
          push_addr(l_adj_, aoff);
          c.f64_load();
          store_end(y);
        } else {
          store_begin(y);
          emit_flat_index(op, 1, op.n_in - 1, m_.type(v));
          c.local_set(l_i0_);
          push_addr_idx(l_adj_, aoff, l_i0_);
          c.f64_load();
          store_end(y);
        }
        return true;
      }
      case OpKind::AdjAccum:
        return emit_adj_accum(op);
      case OpKind::DotRun: {
        const ValueId a = m_.in(op, 0), sa = m_.in(op, 1), b = m_.in(op, 2),
                      sb = m_.in(op, 3), y = m_.out(op, 0);
        const int64_t n = static_cast<int64_t>(op.aux);
        store_begin(y);
        load_val_scalar(sa);
        emit_checked_run_start(n, val_len(a));
        c.local_set(l_i0_);
        push_addr_idx(l_vals_, val_off(a), l_i0_);
        load_val_scalar(sb);
        emit_checked_run_start(n, val_len(b));
        c.local_set(l_i1_);
        push_addr_idx(l_vals_, val_off(b), l_i1_);
        c.i64_const(n);
        c.i32_const(static_cast<int32_t>(op.sub));
        emit_call(ImportId::DotValue);
        store_end(y);
        return true;
      }
      case OpKind::Reduce:
      case OpKind::CustomVjp:
        return fail(std::string("unsupported non-Core op: ") +
                    op_kind_name(op.kind));
      case OpKind::Count_:
        return fail("invalid OpKind");
    }
    return fail("unhandled OpKind");
  }

  bool emit_insert(const Op& op) {
    WasmBuf& c = out_->code;
    const ValueId x = m_.in(op, 0), v = m_.in(op, op.n_in - 1),
                  y = m_.out(op, 0);
    const int64_t size = val_len(x);
    const bool save_old = (op.law & kInsertSaveOld) != 0;
    emit_memcpy_f64(l_vals_, val_off(y), l_vals_, val_off(x), size);

    if (op.law & kInsertRun) {
      const int64_t lv = val_len(v);
      load_val_scalar(m_.in(op, 1));
      emit_checked_run_start(lv, size);
      c.local_set(l_i0_);
      if (save_old) {
        LocalGuard k(this, kValI32);
        loop_begin(k, lv);
        c.local_get(l_i0_);
        c.local_get(k);
        c.u8(kOpI32Add);
        c.local_set(l_i1_);
        load_elem(y, l_i1_);
        c.local_set(l_f0_);
        emit_tape_push_f64_scalar(l_f0_);
        loop_end(k, lv);
      }
      push_addr_idx(l_vals_, val_off(y), l_i0_);
      c.local_set(l_i1_);
      emit_memcpy_f64(l_i1_, 0, l_vals_, val_off(v), lv);
      return true;
    }

    if (op.n_in == 3 && m_.type(m_.in(op, 1)).rank >= 1) {
      const ValueId idx_v = m_.in(op, 1);
      const int64_t n_idx = val_len(idx_v), lv = val_len(v);
      LocalGuard k(this, kValI32);
      // Pass 1: validate all indices before any mutation or tape push.
      loop_begin(k, n_idx);
      load_elem(idx_v, k);
      emit_checked_index_0based(size);
      c.u8(kOpDrop);
      loop_end(k, n_idx);
      // Pass 2: save all old values from x before any write into y.
      if (save_old) {
        loop_begin(k, n_idx);
        load_elem(idx_v, k);
        c.u8(kOpI64TruncF64S);
        c.u8(kOpI32WrapI64);
        c.local_set(l_i0_);
        load_elem(x, l_i0_);
        c.local_set(l_f0_);
        emit_tape_push_f64_scalar(l_f0_);
        loop_end(k, n_idx);
      }
      // Pass 3: write all new values into y.
      loop_begin(k, n_idx);
      load_elem(idx_v, k);
      c.u8(kOpI64TruncF64S);
      c.u8(kOpI32WrapI64);
      c.local_set(l_i0_);
      push_addr_idx(l_vals_, val_off(y), l_i0_);
      if (lv == 1)
        load_val_scalar(v);
      else {
        load_elem(v, k);
      }
      c.f64_store();
      loop_end(k, n_idx);
      return true;
    }

    emit_flat_index(op, 1, op.n_in - 2, m_.type(x));
    c.local_set(l_i0_);
    if (save_old) {
      load_elem(y, l_i0_);
      c.local_set(l_f0_);
      emit_tape_push_f64_scalar(l_f0_);
    }
    push_addr_idx(l_vals_, val_off(y), l_i0_);
    load_val_scalar(v);
    c.f64_store();
    return true;
  }

  bool emit_for(const Op& op) {
    WasmBuf& c = out_->code;
    const Region& body = m_.region(op, 0);
    if (op.law & kForReverse) {
      LocalGuard t(this, kValI64);
      load_val_scalar(m_.in(op, 0));
      c.u8(kOpI64TruncF64S);
      c.local_set(t);
      c.block();
      c.loop();
      c.local_get(t);
      c.i64_const(0);
      c.u8(kOpI64LeS);
      c.br_if(1);
      if (!emit_region(op.region_id(0))) return false;
      c.local_get(t);
      c.i64_const(1);
      c.u8(kOpI64Sub);
      c.local_set(t);
      c.br(0);
      c.end();
      c.end();
      return true;
    }

    LocalGuard lo(this, kValI64);
    LocalGuard trip(this, kValI64);
    load_val_scalar(m_.in(op, 0));
    c.u8(kOpI64TruncF64S);
    c.local_set(lo);
    load_val_scalar(m_.in(op, 1));
    c.u8(kOpI64TruncF64S);
    c.local_get(lo);
    c.u8(kOpI64Sub);
    c.i64_const(1);
    c.u8(kOpI64Add);
    c.local_tee(trip);
    c.i64_const(0);
    c.u8(kOpI64LtS);
    c.if_();
    c.i64_const(0);
    c.local_set(trip);
    c.end();

    {
      int64_t a0, a1, b0, b1;
      if (int_range(m_.in(op, 0), &a0, &a1) && a0 == a1 &&
          int_range(m_.in(op, 1), &b0, &b1) && b0 == b1 && a0 <= b0)
        iv_range_[body.args[0].v] = {a0, b0};
    }
    {
      bool emitted = false;
      if (!try_emit_block_for(op, lo, trip, &emitted)) return false;
      if (emitted) return true;
    }

    const size_t n_carried = body.args.size() - 1;
    for (size_t k = 0; k < n_carried; ++k)
      copy_val(body.args[1 + k], m_.in(op, static_cast<int>(2 + k)));

    LocalGuard t(this, kValI64);
    c.i64_const(0);
    c.local_set(t);
    c.block();
    c.loop();
    c.local_get(t);
    c.local_get(trip);
    c.u8(kOpI64GeS);
    c.br_if(1);
    store_begin(body.args[0]);
    c.local_get(lo);
    c.local_get(t);
    c.u8(kOpI64Add);
    c.u8(kOpF64ConvertI64S);
    store_end(body.args[0]);
    OpId yield_id;
    if (!emit_region(op.region_id(0), &yield_id)) return false;
    if (yield_id.valid() && n_carried > 0) {
      const Op yop = m_.op(yield_id);
      std::vector<std::pair<ValueId, ValueId>> copies;
      copies.reserve(n_carried);
      for (size_t k = 0; k < n_carried; ++k) {
        copies.emplace_back(body.args[1 + k], m_.in(yop, static_cast<int>(k)));
      }
      emit_parallel_copy(copies);
    }
    c.local_get(t);
    c.i64_const(1);
    c.u8(kOpI64Add);
    c.local_set(t);
    c.br(0);
    c.end();
    c.end();

    for (size_t k = 0; k < n_carried; ++k)
      copy_val(m_.out(op, static_cast<int>(k)), body.args[1 + k]);
    if (op.law & kLoopPushTrip) emit_tape_push_trip(trip);
    return true;
  }

  bool emit_while(const Op& op) {
    WasmBuf& c = out_->code;
    const Region& before = m_.region(op, 0);
    const Region& after = m_.region(op, 1);
    const size_t n_carried = before.args.size();
    for (size_t k = 0; k < n_carried; ++k)
      copy_val(before.args[k], m_.in(op, static_cast<int>(k)));
    LocalGuard trips(this, kValI64);
    if (op.law & kLoopPushTrip) {
      c.i64_const(0);
      c.local_set(trips);
    }

    c.block();
    c.loop();
    OpId by;
    if (!emit_region(op.region_id(0), &by)) return false;
    if (!by.valid()) return fail("While before region missing Yield");
    const Op byop = m_.op(by);
    load_val_scalar(m_.in(byop, 0));
    c.f64_const(0.0);
    c.u8(kOpF64Eq);
    c.if_();
    for (int k = 1; k < byop.n_in; ++k)
      copy_val(m_.out(op, k - 1), m_.in(byop, k));
    c.br(2);
    c.end();

    for (size_t k = 0; k < after.args.size(); ++k)
      copy_val(after.args[k], m_.in(byop, static_cast<int>(1 + k)));
    OpId ay;
    if (!emit_region(op.region_id(1), &ay)) return false;
    if (ay.valid() && n_carried > 0) {
      const Op ayop = m_.op(ay);
      std::vector<std::pair<ValueId, ValueId>> copies;
      copies.reserve(n_carried);
      for (size_t k = 0; k < n_carried; ++k) {
        copies.emplace_back(before.args[k], m_.in(ayop, static_cast<int>(k)));
      }
      emit_parallel_copy(copies);
    }
    if (op.law & kLoopPushTrip) {
      c.local_get(trips);
      c.i64_const(1);
      c.u8(kOpI64Add);
      c.local_set(trips);
    }
    c.br(0);
    c.end();
    c.end();

    if (op.law & kLoopPushTrip) emit_tape_push_trip(trips);
    return true;
  }

  bool emit_if(const Op& op) {
    WasmBuf& c = out_->code;
    LocalGuard cond(this, kValI32);
    load_val_scalar(m_.in(op, 0));
    c.f64_const(0.0);
    c.u8(kOpF64Ne);
    c.local_tee(cond);
    c.if_();
    OpId ty;
    if (!emit_region(op.region_id(0), &ty)) return false;
    if (ty.valid() && op.n_out > 0) {
      const Op tyop = m_.op(ty);
      for (int k = 0; k < op.n_out; ++k)
        copy_val(m_.out(op, k), m_.in(tyop, k));
    }
    c.else_();
    OpId ey;
    if (!emit_region(op.region_id(1), &ey)) return false;
    if (ey.valid() && op.n_out > 0) {
      const Op eyop = m_.op(ey);
      for (int k = 0; k < op.n_out; ++k)
        copy_val(m_.out(op, k), m_.in(eyop, k));
    }
    c.end();
    if (op.law & kIfPushBit) emit_tape_push_bit(cond);
    return true;
  }

  bool emit_adj_zero(const Op& op) {
    WasmBuf& c = out_->code;
    if (op.law & kAdjZeroPrefix) {
      if (op.aux > 0) emit_fill_f64(l_adj_, 0, op.aux, 0, true);
      return true;
    }
    const ValueId v = m_.in(op, 0);
    const int64_t aoff = adj_off(v);
    if (aoff < 0) return true;
    const int64_t size = val_len(v);
    if (op.n_in == 1) {
      emit_fill_f64(l_adj_, aoff, size, 0, true);
      return true;
    }
    if (op.law & kInsertRun) {
      const int64_t n = static_cast<int64_t>(op.aux);
      load_val_scalar(m_.in(op, 1));
      emit_checked_run_start(n, size);
      c.local_set(l_i0_);
      push_addr_idx(l_adj_, aoff, l_i0_);
      c.local_set(l_i1_);
      emit_fill_f64(l_i1_, 0, n, 0, true);
      return true;
    }
    if (op.n_in == 2 && m_.type(m_.in(op, 1)).rank >= 1) {
      const ValueId idx_v = m_.in(op, 1);
      const int64_t n_idx = val_len(idx_v);
      LocalGuard k(this, kValI32);
      loop_begin(k, n_idx);
      load_elem(idx_v, k);
      emit_checked_index_0based(size);
      c.local_set(l_i0_);
      push_addr_idx(l_adj_, aoff, l_i0_);
      c.f64_const(0.0);
      c.f64_store();
      loop_end(k, n_idx);
      return true;
    }
    emit_flat_index(op, 1, op.n_in - 1, m_.type(v));
    c.local_set(l_i0_);
    push_addr_idx(l_adj_, aoff, l_i0_);
    c.f64_const(0.0);
    c.f64_store();
    return true;
  }

  bool emit_adj_accum(const Op& op) {
    WasmBuf& c = out_->code;
    const auto mode = static_cast<AdjMode>(op.sub);
    const bool overwrite = (op.flags & kAdjOverwrite) != 0;
    const bool comp = (op.flags & kCompensated) != 0;

    switch (mode) {
      case AdjMode::Whole:
      case AdjMode::Assign: {
        const ValueId dst = m_.in(op, 0), src = m_.in(op, 1);
        const int64_t aoff = adj_off(dst);
        if (aoff < 0) return true;
        const bool ov = overwrite || mode == AdjMode::Assign;
        const int64_t ld = val_len(dst), ls = val_len(src);
        if (ov && ld == ls && ld == 1) {
          push_addr(l_adj_, aoff);
          load_val_scalar(src);
          c.f64_store();
          return true;
        }
        if (ov && ld == ls) {
          emit_memcpy_f64(l_adj_, aoff, l_vals_, val_off(src), ld);
          return true;
        }
        if (ld == ls && simd_ && !comp && ld >= 2) {
          LocalGuard idx(this, kValI32);
          const int64_t vec_end = ld & ~int64_t{1};
          c.i32_const(0);
          c.local_set(idx);
          c.block();
          c.loop();
          c.local_get(idx);
          c.i32_const(static_cast<int32_t>(vec_end));
          c.u8(kOpI32GeS);
          c.br_if(1);
          push_addr_idx(l_adj_, aoff, idx);
          c.local_tee(l_i1_);
          c.local_get(l_i1_);
          c.v128_load();
          push_addr_idx(l_vals_, val_off(src), idx);
          c.v128_load();
          c.simd(kSimdF64x2Add);
          c.v128_store();
          c.local_get(idx);
          c.i32_const(2);
          c.u8(kOpI32Add);
          c.local_set(idx);
          c.br(0);
          c.end();
          c.end();
          if (ld & 1) {
            c.i32_const(static_cast<int32_t>(vec_end));
            c.local_set(l_i0_);
            push_addr(l_vals_, val_off(src) + vec_end);
            c.f64_load();
            c.local_set(l_f0_);
            emit_adj_update_elem(dst, l_i0_, l_f0_, false, false);
          }
          return true;
        }
        const int64_t n = std::max(ld, ls);
        if (ov && ld == 1 && ls > 1) emit_adj_zero_scalar(dst, comp);
        LocalGuard idx(this, kValI32);
        LocalGuard dst_idx(this, kValI32);
        loop_begin(idx, n);
        if (ls == 1)
          load_val_scalar(src);
        else {
          load_elem(src, idx);
        }
        c.local_set(l_f0_);
        if (ld == 1) {
          c.i32_const(0);
          c.local_set(dst_idx);
        } else {
          c.local_get(idx);
          c.local_set(dst_idx);
        }
        emit_adj_update_elem(dst, dst_idx, l_f0_, ov && ld >= ls, comp);
        loop_end(idx, n);
        return true;
      }
      case AdjMode::Index: {
        const ValueId dst = m_.in(op, 0), src = m_.in(op, 1);
        emit_flat_index(op, 2, op.n_in - 2, m_.type(dst));
        c.local_set(l_i0_);
        load_val_scalar(src);
        c.local_set(l_f0_);
        emit_adj_update_elem(dst, l_i0_, l_f0_, false, comp);
        return true;
      }
      case AdjMode::Slice: {
        const ValueId dst = m_.in(op, 0), src = m_.in(op, 1);
        const int64_t n = val_len(dst);
        LocalGuard idx(this, kValI32);
        loop_begin(idx, n);
        push_addr_idx(l_vals_, val_off(src) + op.aux, idx);
        c.f64_load();
        c.local_set(l_f0_);
        emit_adj_update_elem(dst, idx, l_f0_, overwrite, comp);
        loop_end(idx, n);
        return true;
      }
      case AdjMode::Scatter: {
        const ValueId dst = m_.in(op, 0), src = m_.in(op, 1),
                      idx_v = m_.in(op, 2);
        const int64_t ld = val_len(dst), ls = val_len(src);
        if (op.law & kGatherRun) {
          load_val_scalar(idx_v);
          emit_checked_run_start(ls, ld);
          LocalGuard start(this, kValI32);
          c.local_set(start);
          LocalGuard k(this, kValI32);
          loop_begin(k, ls);
          load_elem(src, k);
          c.local_set(l_f0_);
          c.local_get(start);
          c.local_get(k);
          c.u8(kOpI32Add);
          c.local_set(l_i0_);
          emit_adj_update_elem(dst, l_i0_, l_f0_, false, comp);
          loop_end(k, ls);
          return true;
        }
        const int64_t n_idx = val_len(idx_v);
        LocalGuard k(this, kValI32);
        LocalGuard n_loc(this, kValI32);
        loop_begin(k, n_idx);
        if (op.law & kDescending) {
          c.i32_const(static_cast<int32_t>(n_idx - 1));
          c.local_get(k);
          c.u8(kOpI32Sub);
          c.local_set(n_loc);
        } else {
          c.local_get(k);
          c.local_set(n_loc);
        }
        load_elem(idx_v, n_loc);
        emit_checked_index_0based(ld);
        c.local_set(l_i0_);
        if (ls == 1)
          load_val_scalar(src);
        else {
          load_elem(src, n_loc);
        }
        c.local_set(l_f0_);
        emit_adj_update_elem(dst, l_i0_, l_f0_, false, comp);
        loop_end(k, n_idx);
        return true;
      }
      case AdjMode::GatherFrom: {
        const ValueId dst = m_.in(op, 0), src = m_.in(op, 1),
                      idx_v = m_.in(op, 2);
        const int64_t size = val_len(src), ld = val_len(dst),
                      n_idx = val_len(idx_v);
        LocalGuard k(this, kValI32);
        LocalGuard dst_idx(this, kValI32);
        loop_begin(k, n_idx);
        load_elem(idx_v, k);
        emit_checked_index_0based(size);
        c.local_set(l_i0_);
        load_elem(src, l_i0_);
        c.local_set(l_f0_);
        if (ld == 1) {
          c.i32_const(0);
          c.local_set(dst_idx);
        } else {
          c.local_get(k);
          c.local_set(dst_idx);
        }
        emit_adj_update_elem(dst, dst_idx, l_f0_, false, comp);
        loop_end(k, n_idx);
        return true;
      }
      case AdjMode::InsertPull: {
        const ValueId dst = m_.in(op, 0), xp = m_.in(op, 1);
        const int64_t xp_aoff = adj_off(xp);
        if (xp_aoff < 0) return true;
        const int64_t lv = val_len(dst), size = val_len(xp);
        if (op.law & kInsertRun) {
          load_val_scalar(m_.in(op, 2));
          emit_checked_run_start(lv, size);
          LocalGuard start(this, kValI32);
          c.local_set(start);
          LocalGuard k(this, kValI32);
          loop_begin(k, lv);
          c.local_get(start);
          c.local_get(k);
          c.u8(kOpI32Add);
          c.local_set(l_i0_);
          push_addr_idx(l_adj_, xp_aoff, l_i0_);
          c.f64_load();
          c.local_set(l_f0_);
          emit_adj_update_elem(dst, k, l_f0_, false, comp);
          push_addr_idx(l_adj_, xp_aoff, l_i0_);
          c.f64_const(0.0);
          c.f64_store();
          loop_end(k, lv);
          return true;
        }
        if (op.n_in == 3 && m_.type(m_.in(op, 2)).rank >= 1) {
          const ValueId idx_v = m_.in(op, 2);
          const int64_t n_idx = val_len(idx_v);
          LocalGuard k(this, kValI32);
          LocalGuard dst_idx(this, kValI32);
          c.i32_const(static_cast<int32_t>(n_idx - 1));
          c.local_set(k);
          c.block();
          c.loop();
          c.local_get(k);
          c.i32_const(0);
          c.u8(kOpI32LtS);
          c.br_if(1);
          load_elem(idx_v, k);
          emit_checked_index_0based(size);
          c.local_set(l_i0_);
          push_addr_idx(l_adj_, xp_aoff, l_i0_);
          c.f64_load();
          c.local_set(l_f0_);
          if (lv == 1) {
            c.i32_const(0);
            c.local_set(dst_idx);
          } else {
            c.local_get(k);
            c.local_set(dst_idx);
          }
          emit_adj_update_elem(dst, dst_idx, l_f0_, false, comp);
          push_addr_idx(l_adj_, xp_aoff, l_i0_);
          c.f64_const(0.0);
          c.f64_store();
          c.local_get(k);
          c.i32_const(1);
          c.u8(kOpI32Sub);
          c.local_set(k);
          c.br(0);
          c.end();
          c.end();
          return true;
        }
        emit_flat_index(op, 2, op.n_in - 2, m_.type(xp));
        c.local_set(l_i0_);
        push_addr_idx(l_adj_, xp_aoff, l_i0_);
        c.f64_load();
        c.local_set(l_f0_);
        c.i32_const(0);
        c.local_set(l_i1_);
        emit_adj_update_elem(dst, l_i1_, l_f0_, false, comp);
        push_addr_idx(l_adj_, xp_aoff, l_i0_);
        c.f64_const(0.0);
        c.f64_store();
        return true;
      }
      case AdjMode::Lp: {
        const ValueId dst = m_.in(op, 0);
        const int64_t n = val_len(dst);
        c.local_get(l_ctx_);
        c.f64_load(kOffLpAdj);
        c.local_set(l_f0_);
        if (overwrite) {
          const int64_t aoff = adj_off(dst);
          if (aoff >= 0) emit_fill_f64(l_adj_, aoff, n, l_f0_);
          return true;
        }
        LocalGuard idx(this, kValI32);
        loop_begin(idx, n);
        emit_adj_update_elem(dst, idx, l_f0_, false, comp);
        loop_end(idx, n);
        return true;
      }
      case AdjMode::SelectRoute: {
        const ValueId dst = m_.in(op, 0), cv = m_.in(op, 1),
                      seed = m_.in(op, 2);
        const int64_t n = val_len(seed), lc = val_len(cv), ld = val_len(dst);
        LocalGuard idx(this, kValI32);
        LocalGuard dst_idx(this, kValI32);
        loop_begin(idx, n);
        if (lc == 1)
          load_val_scalar(cv);
        else {
          load_elem(cv, idx);
        }
        c.f64_const(0.0);
        c.u8(op.aux != 0 ? kOpF64Ne : kOpF64Eq);
        c.if_();
        load_elem(seed, idx);
        c.local_set(l_f0_);
        if (ld == 1) {
          c.i32_const(0);
          c.local_set(dst_idx);
        } else {
          c.local_get(idx);
          c.local_set(dst_idx);
        }
        emit_adj_update_elem(dst, dst_idx, l_f0_, false, comp);
        c.end();
        loop_end(idx, n);
        return true;
      }
      case AdjMode::UnaryRule: {
        const ValueId dst = m_.in(op, 0), x = m_.in(op, 1), y = m_.in(op, 2),
                      seed = m_.in(op, 3);
        const int64_t n = val_len(seed), ld = val_len(dst);
        if (overwrite && ld == 1 && n > 1) emit_adj_zero_scalar(dst, comp);
        LocalGuard idx(this, kValI32);
        LocalGuard dst_idx(this, kValI32);
        loop_begin(idx, n);
        c.i32_const(static_cast<int32_t>(op.aux));
        load_elem(x, idx);
        load_elem(y, idx);
        load_elem(seed, idx);
        c.f64_const(overwrite ? 0.0 : -0.0);
        emit_call(ImportId::TablePullback);
        c.local_set(l_f0_);
        if (ld == 1) {
          c.i32_const(0);
          c.local_set(dst_idx);
        } else {
          c.local_get(idx);
          c.local_set(dst_idx);
        }
        emit_adj_update_elem(dst, dst_idx, l_f0_, overwrite && ld == n, comp);
        loop_end(idx, n);
        return true;
      }
      case AdjMode::BinaryRule: {
        const bool act_a = ((op.aux >> 16) & 1u) != 0;
        const bool act_b = ((op.aux >> 17) & 1u) != 0;
        const ValueId dst_a = m_.in(op, 0), dst_b = m_.in(op, 1);
        const ValueId a = m_.in(op, 2), b = m_.in(op, 3), y = m_.in(op, 4),
                      seed = m_.in(op, 5);
        const int64_t n = val_len(seed), la = val_len(a), lb = val_len(b);
        const auto bop = static_cast<BinaryOp>(op.aux & 0xFFFFu);
        if (overwrite && act_a && la == 1 && n > 1)
          emit_adj_zero_scalar(dst_a, comp);
        if (overwrite && act_b && lb == 1 && n > 1)
          emit_adj_zero_scalar(dst_b, comp);
        LocalGuard idx(this, kValI32);
        LocalGuard ia(this, kValI32);
        LocalGuard ib(this, kValI32);
        loop_begin(idx, n);
        if (la == 1) {
          c.i32_const(0);
          c.local_set(ia);
        } else {
          c.local_get(idx);
          c.local_set(ia);
        }
        if (lb == 1) {
          c.i32_const(0);
          c.local_set(ib);
        } else {
          c.local_get(idx);
          c.local_set(ib);
        }
        if (bop == BinaryOp::Add || bop == BinaryOp::Sub ||
            bop == BinaryOp::Mul) {
          load_elem(seed, idx);
          c.local_set(l_f5_);
          if (act_a) {
            c.local_get(l_f5_);
            if (bop == BinaryOp::Mul) {
              load_elem(b, ib);
              c.u8(kOpF64Mul);
            }
            c.local_set(l_f0_);
            emit_adj_update_elem(dst_a, ia, l_f0_, overwrite && la == n, comp);
          }
          if (act_b) {
            c.local_get(l_f5_);
            if (bop == BinaryOp::Sub) {
              c.u8(kOpF64Neg);
            } else if (bop == BinaryOp::Mul) {
              load_elem(a, ia);
              c.u8(kOpF64Mul);
            }
            c.local_set(l_f0_);
            emit_adj_update_elem(dst_b, ib, l_f0_, overwrite && lb == n, comp);
          }
        } else {
          c.local_get(l_scratch_);
          c.f64_const(overwrite ? 0.0 : -0.0);
          c.f64_store(0);
          c.local_get(l_scratch_);
          c.f64_const(overwrite ? 0.0 : -0.0);
          c.f64_store(8);
          c.i32_const(static_cast<int32_t>(bop));
          c.i32_const(static_cast<int32_t>(op.law));
          load_elem(a, ia);
          load_elem(b, ib);
          load_elem(y, idx);
          load_elem(seed, idx);
          c.local_get(l_scratch_);
          emit_call(ImportId::BinaryPullback);
          if (act_a) {
            c.local_get(l_scratch_);
            c.f64_load(0);
            c.local_set(l_f0_);
            emit_adj_update_elem(dst_a, ia, l_f0_, overwrite && la == n, comp);
          }
          if (act_b) {
            c.local_get(l_scratch_);
            c.f64_load(8);
            c.local_set(l_f0_);
            emit_adj_update_elem(dst_b, ib, l_f0_, overwrite && lb == n, comp);
          }
        }
        loop_end(idx, n);
        return true;
      }
      case AdjMode::TernaryRule: {
        const bool act_a = ((op.aux >> 16) & 1u) != 0;
        const bool act_b = ((op.aux >> 17) & 1u) != 0;
        const bool act_c = ((op.aux >> 18) & 1u) != 0;
        const ValueId dst_a = m_.in(op, 0), dst_b = m_.in(op, 1),
                      dst_c = m_.in(op, 2);
        const ValueId a = m_.in(op, 3), b = m_.in(op, 4), cv = m_.in(op, 5),
                      y = m_.in(op, 6), seed = m_.in(op, 7);
        const int64_t n = val_len(seed), la = val_len(a), lb = val_len(b),
                      lc = val_len(cv);
        const auto top = static_cast<TernaryOp>(op.aux & 0xFFFFu);
        if (overwrite && act_a && la == 1 && n > 1)
          emit_adj_zero_scalar(dst_a, comp);
        if (overwrite && act_b && lb == 1 && n > 1)
          emit_adj_zero_scalar(dst_b, comp);
        if (overwrite && act_c && lc == 1 && n > 1)
          emit_adj_zero_scalar(dst_c, comp);
        LocalGuard idx(this, kValI32);
        LocalGuard ia(this, kValI32);
        LocalGuard ib(this, kValI32);
        LocalGuard ic(this, kValI32);
        loop_begin(idx, n);
        if (la == 1) {
          c.i32_const(0);
          c.local_set(ia);
        } else {
          c.local_get(idx);
          c.local_set(ia);
        }
        if (lb == 1) {
          c.i32_const(0);
          c.local_set(ib);
        } else {
          c.local_get(idx);
          c.local_set(ib);
        }
        if (lc == 1) {
          c.i32_const(0);
          c.local_set(ic);
        } else {
          c.local_get(idx);
          c.local_set(ic);
        }
        if (top == TernaryOp::Fma) {
          const bool neg_p = (op.aux & kRuleNegProduct) != 0;
          const bool neg_c = (op.aux & kRuleNegAddend) != 0;
          load_elem(seed, idx);
          c.local_set(l_f5_);
          if (act_a) {
            c.local_get(l_f5_);
            load_elem(b, ib);
            c.u8(kOpF64Mul);
            if (neg_p) c.u8(kOpF64Neg);
            c.local_set(l_f0_);
            emit_adj_update_elem(dst_a, ia, l_f0_, overwrite && la == n, comp);
          }
          if (act_b) {
            c.local_get(l_f5_);
            load_elem(a, ia);
            c.u8(kOpF64Mul);
            if (neg_p) c.u8(kOpF64Neg);
            c.local_set(l_f0_);
            emit_adj_update_elem(dst_b, ib, l_f0_, overwrite && lb == n, comp);
          }
          if (act_c) {
            c.local_get(l_f5_);
            if (neg_c) c.u8(kOpF64Neg);
            c.local_set(l_f0_);
            emit_adj_update_elem(dst_c, ic, l_f0_, overwrite && lc == n, comp);
          }
        } else {
          c.local_get(l_scratch_);
          c.f64_const(overwrite ? 0.0 : -0.0);
          c.f64_store(0);
          c.local_get(l_scratch_);
          c.f64_const(overwrite ? 0.0 : -0.0);
          c.f64_store(8);
          c.local_get(l_scratch_);
          c.f64_const(overwrite ? 0.0 : -0.0);
          c.f64_store(16);
          c.i32_const(STANLI_JIT_SPECIAL_LOG_MIX);
          load_elem(a, ia);
          load_elem(b, ib);
          load_elem(cv, ic);
          load_elem(y, idx);
          load_elem(seed, idx);
          c.local_get(l_scratch_);
          emit_call(ImportId::TernaryPullback);
          if (act_a) {
            c.local_get(l_scratch_);
            c.f64_load(0);
            c.local_set(l_f0_);
            emit_adj_update_elem(dst_a, ia, l_f0_, overwrite && la == n, comp);
          }
          if (act_b) {
            c.local_get(l_scratch_);
            c.f64_load(8);
            c.local_set(l_f0_);
            emit_adj_update_elem(dst_b, ib, l_f0_, overwrite && lb == n, comp);
          }
          if (act_c) {
            c.local_get(l_scratch_);
            c.f64_load(16);
            c.local_set(l_f0_);
            emit_adj_update_elem(dst_c, ic, l_f0_, overwrite && lc == n, comp);
          }
        }
        loop_end(idx, n);
        return true;
      }
      case AdjMode::DotRule: {
        const ValueId dst_a = m_.in(op, 0), dst_b = m_.in(op, 1);
        const ValueId a = m_.in(op, 2), sa = m_.in(op, 3);
        const ValueId b = m_.in(op, 4), sb = m_.in(op, 5);
        const ValueId seed = m_.in(op, 6);
        const int64_t n = static_cast<int64_t>(op.aux);
        load_val_scalar(sa);
        emit_checked_run_start(n, val_len(a));
        LocalGuard sa_i(this, kValI32);
        c.local_set(sa_i);
        load_val_scalar(sb);
        emit_checked_run_start(n, val_len(b));
        LocalGuard sb_i(this, kValI32);
        c.local_set(sb_i);
        LocalGuard seed_l(this, kValF64);
        load_val_scalar(seed);
        c.local_set(seed_l);
        auto emit_dot_side = [&](ValueId dst, uint32_t s_dst, ValueId other,
                                 uint32_t s_other) {
          if (adj_off(dst) < 0) return;
          if (comp && comp_off(dst) >= 0) {
            if (scratch_doubles_ < n) scratch_doubles_ = n;
            {
              LocalGuard k(this, kValI32);
              loop_begin(k, n);
              push_addr_idx(l_scratch_, 0, k);
              c.f64_const(-0.0);
              c.f64_store();
              loop_end(k, n);
            }
            c.local_get(l_scratch_);
            push_addr_idx(l_vals_, val_off(other), s_other);
            c.i64_const(n);
            c.local_get(seed_l);
            emit_call(ImportId::DotPullback);
            {
              LocalGuard k(this, kValI32), dst_idx(this, kValI32),
                  term_l(this, kValF64);
              loop_begin(k, n);
              push_addr_idx(l_scratch_, 0, k);
              c.f64_load();
              c.local_set(term_l);
              c.local_get(s_dst);
              c.local_get(k);
              c.u8(kOpI32Add);
              c.local_set(dst_idx);
              emit_adj_update_elem(dst, dst_idx, term_l, false, true);
              loop_end(k, n);
            }
          } else {
            push_addr_idx(l_adj_, adj_off(dst), s_dst);
            push_addr_idx(l_vals_, val_off(other), s_other);
            c.i64_const(n);
            c.local_get(seed_l);
            emit_call(ImportId::DotPullback);
          }
        };
        if (op.law & 1u) emit_dot_side(dst_a, sa_i, b, sb_i);
        if (op.law & 2u) emit_dot_side(dst_b, sb_i, a, sa_i);
        return true;
      }
      case AdjMode::ReduceRule:
      case AdjMode::Count_:
        return fail("unsupported AdjMode");
    }
    return fail("unhandled AdjMode");
  }

  const Module& m_;
  uint32_t fn_idx_;
  const Function& fn_;
  RetKind ret_kind_;
  bool simd_;
  std::array<bool, kImportCount>& used_imports_;
  WasmEmitStats& stats_;
  int64_t& scratch_doubles_;
  const std::unordered_set<int64_t>* slot_candidates_ = nullptr;
  std::unordered_set<int64_t>* slot_demoted_ = nullptr;
  std::unordered_map<int64_t, uint32_t> slot_local_;
  uint32_t l_lp_ = 0, l_lpc_ = 0;
  std::unordered_map<uint32_t, OpId> def_;
  std::unordered_map<uint32_t, std::pair<int64_t, int64_t>> iv_range_;
  EmittedFunc* out_ = nullptr;
  std::string* err_ = nullptr;

  uint32_t param_count_ = 0;
  uint32_t l_ctx_ = 0, l_seed_ = 0;
  uint32_t l_vals_ = 0, l_adj_ = 0, l_data_ = 0, l_pool_ = 0, l_scratch_ = 0;
  uint32_t l_i0_ = 0, l_i1_ = 0, l_i2_ = 0, l_i3_ = 0;
  uint32_t l_k0_ = 0, l_k1_ = 0;
  uint32_t l_f0_ = 0, l_f1_ = 0, l_f2_ = 0, l_f3_ = 0, l_f4_ = 0, l_f5_ = 0;
  uint32_t l_v0_ = 0, l_v1_ = 0;
  std::vector<uint32_t> free_i32_, free_i64_, free_f64_, free_v128_;

  uint32_t cur_op_ = 0;
  size_t cur_shadow_ = 0;
};

// The scalar slots of IrFrame::vals that function `fn` may keep in
// WebAssembly locals, which V8 keeps in registers. A value passes between
// functions through IrFrame::vals when a function reads it without defining
// it (a split backward reads the forward's values), when it is a parameter
// or a result, or when the C++ side reads it. AD clones of one function
// share value numbers and slots without passing values, since each defines
// what it reads. So a slot qualifies when every value laid out at it is one
// double that no function reads without defining, no value at it is a
// parameter or result, no container overlaps it, and `fn` defines a value at
// it. These are candidates only: FuncEmitter demotes a slot that it reaches
// through memory (a C helper, a copy of a range).
std::unordered_set<int64_t> promotable_slots(const Module& m, uint32_t fn) {
  const size_t nv = std::min(m.types.size(), m.val_offset.size());
  // Per value: defined by `fn`; read or named by some function that does
  // not define it.
  std::vector<uint8_t> def_fn(nv, 0), passed(nv, 0);
  std::vector<uint32_t> def_mark(nv, kNone);
  for (uint32_t f = 0; f < m.functions.size(); ++f) {
    const Function& F = m.functions[f];
    for (ValueId v : F.params)
      if (v.v < nv) passed[v.v] = 1;
    for (ValueId v : F.results)
      if (v.v < nv) passed[v.v] = 1;
    if (!F.body.valid()) continue;
    std::vector<ValueId> used;
    std::vector<RegionId> todo{F.body};
    while (!todo.empty()) {
      const RegionId r = todo.back();
      todo.pop_back();
      for (ValueId v : m.region(r).args)
        if (v.v < nv) def_mark[v.v] = f;
      for (OpId oi : m.region(r).ops) {
        const Op op = m.op(oi);
        for (int k = 0; k < op.n_in; ++k) used.push_back(m.in(op, k));
        for (int k = 0; k < op.n_out; ++k) {
          const ValueId v = m.out(op, k);
          if (v.v < nv) def_mark[v.v] = f;
        }
        for (int k = 0; k < op.n_regions; ++k) todo.push_back(op.region_id(k));
      }
    }
    for (ValueId v : used) {
      if (v.v < nv && def_mark[v.v] != f) passed[v.v] = 1;
    }
    if (f == fn)
      for (size_t v = 0; v < nv; ++v)
        if (def_mark[v] == f) def_fn[v] = 1;
  }
  int64_t end = 0;
  for (size_t v = 0; v < nv; ++v)
    if (m.val_offset[v] >= 0)
      end = std::max(end,
                     m.val_offset[v] + std::max<int64_t>(m.types[v].size(), 1));
  std::vector<uint8_t> bad((size_t)end, 0);
  for (size_t v = 0; v < nv; ++v) {
    const int64_t off = m.val_offset[v];
    if (off < 0) continue;
    const int64_t len = m.types[v].size();
    if (len != 1) {
      for (int64_t k = 0; k < len; ++k) bad[(size_t)(off + k)] = 1;
    } else if (passed[v]) {
      bad[(size_t)off] = 1;
    }
  }
  std::unordered_set<int64_t> out;
  for (size_t v = 0; v < nv; ++v) {
    const int64_t off = m.val_offset[v];
    if (off >= 0 && def_fn[v] && m.types[v].size() == 1 && !bad[(size_t)off])
      out.insert(off);
  }
  return out;
}

uint32_t intern_sig(std::vector<FuncSig>& sigs, const FuncSig& sig) {
  for (uint32_t i = 0; i < sigs.size(); ++i) {
    if (sigs[i] == sig) return i;
  }
  sigs.push_back(sig);
  return static_cast<uint32_t>(sigs.size() - 1);
}

}  // namespace

// ---------------------------------------------------------------------------
// Top-level emitter entry points

WasmEmitResult emit_stanlir_wasm(const Module& m, const WasmEmitOptions& opts) {
  WasmEmitResult res;
  if (m.val_offset.size() < m.types.size()) {
    res.reason = "module values have not been laid out (layout_values)";
    return res;
  }

  struct EntryReq {
    uint32_t fn_idx;
    const char* name;
    RetKind ret;
    FuncSig sig;
  };
  std::vector<EntryReq> reqs;
  auto add_req = [&](uint32_t idx, const char* name, RetKind ret,
                     std::initializer_list<uint8_t> params,
                     std::initializer_list<uint8_t> results) {
    if (idx == kNone) return;
    reqs.push_back({idx, name, ret, FuncSig{params, results}});
  };
  add_req(opts.fwd_fn, "run_forward", RetKind::F64Lp, {kValI32}, {kValF64});
  add_req(opts.bwd_fn, "run_backward", RetKind::Void, {kValI32, kValF64}, {});
  add_req(opts.fwdbwd_fn, "run_fwd_bwd", RetKind::F64Lp, {kValI32}, {kValF64});
  add_req(opts.wa_fn, "run_write_array", RetKind::I32Status, {kValI32},
          {kValI32});
  add_req(opts.plain_fn, "run_plain", RetKind::F64Lp, {kValI32}, {kValF64});

  if (reqs.empty()) {
    res.reason = "no functions requested for WASM emission";
    return res;
  }

  std::array<bool, kImportCount> used_imports{};
  std::vector<EmittedFunc> funcs;
  funcs.reserve(reqs.size());

  for (const auto& req : reqs) {
    if (req.fn_idx >= m.functions.size()) {
      res.reason = "function index out of range";
      return res;
    }
    // Emit until no slot is demoted: each pass emits with the candidates
    // that the earlier passes left, and a pass that reaches a candidate
    // through memory demotes it. Demotion only grows, so this ends.
    const std::unordered_set<int64_t> candidates =
        promotable_slots(m, req.fn_idx);
    std::unordered_set<int64_t> demoted;
    for (;;) {
      EmittedFunc ef;
      ef.export_name = req.name;
      ef.sig = req.sig;
      WasmEmitStats pass_stats = res.stats;
      std::array<bool, kImportCount> pass_imports = used_imports;
      int64_t pass_scratch = res.scratch_doubles;
      const size_t demoted_before = demoted.size();
      FuncEmitter emitter(m, req.fn_idx, req.ret, opts.emit_simd128,
                          pass_imports, pass_stats, pass_scratch, &candidates,
                          &demoted);
      std::string err;
      if (!emitter.emit(&ef, &err)) {
        res.reason = std::move(err);
        return res;
      }
      if (demoted.size() != demoted_before) continue;
      // Engines reject a function with more than 50000 locals (the limit
      // that the JS API spec sets for every engine). Promotion gives each
      // slot its own local, so a function over the limit keeps every slot
      // in memory instead.
      if (ef.local_types.size() > kWasmMaxFunctionLocals) {
        const size_t before = demoted.size();
        demoted.insert(candidates.begin(), candidates.end());
        if (demoted.size() != before) continue;
        res.reason = "function needs more than 50000 WebAssembly locals";
        return res;
      }
      res.stats = pass_stats;
      used_imports = pass_imports;
      res.scratch_doubles = pass_scratch;
      res.stats.slots_in_locals +=
          static_cast<uint32_t>(candidates.size() - demoted.size());
      funcs.push_back(std::move(ef));
      break;
    }
  }

  // Assign dense function indices to used imports, then patch call fixups.
  std::vector<FuncSig> sigs;
  std::array<uint32_t, kImportCount> import_fn_idx{};
  std::vector<std::pair<ImportId, uint32_t>> active_imports;
  uint32_t next_fn_idx = 0;
  for (size_t i = 0; i < kImportCount; ++i) {
    if (!used_imports[i]) continue;
    const auto id = static_cast<ImportId>(i);
    const ImportSpec& sp = import_spec(id);
    const uint32_t sig_idx = intern_sig(sigs, FuncSig{sp.params, sp.results});
    import_fn_idx[i] = next_fn_idx++;
    active_imports.emplace_back(id, sig_idx);
  }
  res.stats.imports_used = static_cast<uint32_t>(active_imports.size());
  res.stats.functions_emitted = static_cast<uint32_t>(funcs.size());

  for (auto& ef : funcs) {
    for (const auto& [off, id] : ef.call_fixups) {
      ef.code.bytes[off] =
          static_cast<uint8_t>(import_fn_idx[static_cast<size_t>(id)]);
    }
  }

  std::vector<uint32_t> def_sig_indices;
  def_sig_indices.reserve(funcs.size());
  for (const auto& ef : funcs) {
    def_sig_indices.push_back(intern_sig(sigs, ef.sig));
  }

  // Assemble WebAssembly binary sections in strict spec order.
  WasmBuf out;
  out.u8(0x00);
  out.u8(0x61);
  out.u8(0x73);
  out.u8(0x6d);
  out.u8(0x01);
  out.u8(0x00);
  out.u8(0x00);
  out.u8(0x00);

  // 1. Type Section
  {
    WasmBuf sec;
    sec.u32(static_cast<uint32_t>(sigs.size()));
    for (const auto& s : sigs) {
      sec.u8(0x60);
      sec.u32(static_cast<uint32_t>(s.params.size()));
      for (uint8_t p : s.params) sec.u8(p);
      sec.u32(static_cast<uint32_t>(s.results.size()));
      for (uint8_t r : s.results) sec.u8(r);
    }
    out.section(kSecType, sec);
  }

  // 2. Import Section (env.memory + active helper functions)
  {
    WasmBuf sec;
    sec.u32(static_cast<uint32_t>(1 + active_imports.size()));
    sec.str("env");
    sec.str("memory");
    sec.u8(0x02);
    sec.u8(0x00);
    sec.u32(1);
    for (const auto& [id, sig_idx] : active_imports) {
      sec.str("env");
      sec.str(import_spec(id).name);
      sec.u8(0x00);
      sec.u32(sig_idx);
    }
    out.section(kSecImport, sec);
  }

  // 3. Function Section
  {
    WasmBuf sec;
    sec.u32(static_cast<uint32_t>(def_sig_indices.size()));
    for (uint32_t sig_idx : def_sig_indices) sec.u32(sig_idx);
    out.section(kSecFunction, sec);
  }

  // 4. Export Section
  {
    WasmBuf sec;
    sec.u32(static_cast<uint32_t>(funcs.size()));
    for (size_t i = 0; i < funcs.size(); ++i) {
      sec.str(funcs[i].export_name);
      sec.u8(0x00);
      sec.u32(next_fn_idx + static_cast<uint32_t>(i));
    }
    out.section(kSecExport, sec);
  }

  // 5. Code Section
  {
    WasmBuf sec;
    sec.u32(static_cast<uint32_t>(funcs.size()));
    for (const auto& ef : funcs) {
      WasmBuf body;
      std::vector<std::pair<uint32_t, uint8_t>> runs;
      for (uint8_t lt : ef.local_types) {
        if (!runs.empty() && runs.back().second == lt)
          ++runs.back().first;
        else
          runs.emplace_back(1u, lt);
      }
      body.u32(static_cast<uint32_t>(runs.size()));
      for (const auto& [cnt, lt] : runs) {
        body.u32(cnt);
        body.u8(lt);
      }
      body.raw(ef.code.bytes);
      sec.u32(static_cast<uint32_t>(body.bytes.size()));
      sec.raw(body.bytes);
    }
    out.section(kSecCode, sec);
  }

  res.ok = true;
  res.wasm_bytes = std::move(out.bytes);
  return res;
}

WasmEmitResult emit_stanlir_wasm(const StanLirProgram& program,
                                 bool emit_simd128) {
  WasmEmitOptions opts;
  opts.emit_simd128 = emit_simd128;
  opts.fwd_fn = program.ad.fwd_fn;
  opts.bwd_fn = program.ad.bwd_fn;
  opts.fwdbwd_fn = program.ad.fwdbwd_fn;
  opts.wa_fn = program.wa_fn;
  opts.plain_fn = program.plain_fn;
  if (!program.module) {
    WasmEmitResult res;
    res.reason = "null StanLIR module";
    return res;
  }
  return emit_stanlir_wasm(*program.module, opts);
}

#if defined(__EMSCRIPTEN__)
void sync_frame_to_wasm_ctx(const IrFrame& frame, double* scratch,
                            WasmExecCtx* ctx) noexcept {
  ctx->frame = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&frame));
  ctx->vals = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(frame.vals));
  ctx->adj = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(frame.adj));
  ctx->data = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(frame.data));
  ctx->pool = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(frame.pool));
  ctx->scratch = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(scratch));
  ctx->tape_f64 =
      static_cast<uint32_t>(reinterpret_cast<uintptr_t>(frame.tape.f64));
  ctx->tape_bits =
      static_cast<uint32_t>(reinterpret_cast<uintptr_t>(frame.tape.bits));
  ctx->tape_trips =
      static_cast<uint32_t>(reinterpret_cast<uintptr_t>(frame.tape.trips));
  ctx->status = 0;
  ctx->tape_f64_top = frame.tape.f64_top;
  ctx->tape_f64_cap = frame.tape.f64_cap;
  ctx->tape_f64_cur = frame.tape.f64_cursor;
  ctx->tape_bit_top = frame.tape.bit_top;
  ctx->tape_bit_cap = frame.tape.bit_cap;
  ctx->tape_bit_cur = frame.tape.bit_cursor;
  ctx->tape_trip_top = frame.tape.trip_top;
  ctx->tape_trip_cap = frame.tape.trip_cap;
  ctx->tape_trip_cur = frame.tape.trip_cursor;
  ctx->lp = frame.lp;
  ctx->lp_comp = frame.lp_comp;
  ctx->lp_adj = frame.lp_adj;
}

void sync_wasm_ctx_to_frame(const WasmExecCtx& ctx, IrFrame* frame) noexcept {
  frame->tape.f64_top = ctx.tape_f64_top;
  frame->tape.f64_cursor = ctx.tape_f64_cur;
  frame->tape.bit_top = ctx.tape_bit_top;
  frame->tape.bit_cursor = ctx.tape_bit_cur;
  frame->tape.trip_top = ctx.tape_trip_top;
  frame->tape.trip_cursor = ctx.tape_trip_cur;
  frame->lp = ctx.lp;
  frame->lp_comp = ctx.lp_comp;
  frame->lp_adj = ctx.lp_adj;
}
#endif

}  // namespace ir
}  // namespace stanli

// ---------------------------------------------------------------------------
// C runtime helper trampolines bound as `env.*` imports

namespace {

stanli::ir::IrFrame* frame_of(stanli::ir::WasmExecCtx* ctx) noexcept {
#if defined(__EMSCRIPTEN__)
  return reinterpret_cast<stanli::ir::IrFrame*>(
      static_cast<uintptr_t>(ctx->frame));
#else
  (void)ctx;
  return nullptr;
#endif
}

}  // namespace

extern "C" {

double stanli_wasm_math_unary(stanli::ir::WasmExecCtx* ctx, int32_t op,
                              double x) noexcept {
  using stanli::ir::UnaryOp;
  const void* const* fns = stanli_jit_default_fns();
  auto fn = [&](int id) -> double {
    return reinterpret_cast<stanli_jit_unary_fn>(const_cast<void*>(fns[id]))(x);
  };
  switch (static_cast<UnaryOp>(op)) {
    case UnaryOp::Exp:
      return fn(STANLI_JIT_FN_EXP);
    case UnaryOp::Log:
      return fn(STANLI_JIT_FN_LOG);
    case UnaryOp::Log1p:
      return fn(STANLI_JIT_FN_LOG1P);
    case UnaryOp::Expm1:
      return fn(STANLI_JIT_FN_EXPM1);
    case UnaryOp::Sin:
      return fn(STANLI_JIT_FN_SIN);
    case UnaryOp::Cos:
      return fn(STANLI_JIT_FN_COS);
    case UnaryOp::Tan:
      return fn(STANLI_JIT_FN_TAN);
    case UnaryOp::Tanh:
      return fn(STANLI_JIT_FN_TANH);
    case UnaryOp::Sinh:
      return fn(STANLI_JIT_FN_SINH);
    case UnaryOp::Cosh:
      return fn(STANLI_JIT_FN_COSH);
    case UnaryOp::Atan:
      return fn(STANLI_JIT_FN_ATAN);
    case UnaryOp::Asin:
      return fn(STANLI_JIT_FN_ASIN);
    case UnaryOp::Acos:
      return fn(STANLI_JIT_FN_ACOS);
    case UnaryOp::Lgamma:
      return fn(STANLI_JIT_FN_LGAMMA);
    case UnaryOp::Erf:
      return fn(STANLI_JIT_FN_ERF);
    case UnaryOp::Erfc:
      return fn(STANLI_JIT_FN_ERFC);
    case UnaryOp::Round:
      return fn(STANLI_JIT_FN_ROUND);
    default: {
      double y = 0.0;
      stanli::ir::IrFrame* fr = frame_of(ctx);
      if (!fr) {
        if (ctx) ctx->status = 1;
        return 0.0;
      }
      auto uval = reinterpret_cast<stanli_jit_unary_value_fn>(
          const_cast<void*>(fns[STANLI_JIT_FN_UNARY_VALUE]));
      auto* f = reinterpret_cast<stanli_jit_frame*>(fr);
      if (uval(f, static_cast<uint32_t>(op), x, &y) != 0 && ctx) {
        ctx->status = 1;
      }
      return y;
    }
  }
}

double stanli_wasm_math_ternary(stanli::ir::WasmExecCtx* ctx, int32_t op,
                                double a, double b, double c) noexcept {
  using stanli::ir::TernaryOp;
  if (static_cast<TernaryOp>(op) == TernaryOp::LogMix) {
    const void* const* fns = stanli_jit_default_fns();
    stanli::ir::IrFrame* fr = frame_of(ctx);
    if (!fr) {
      if (ctx) ctx->status = 1;
      return 0.0;
    }
    auto sv = reinterpret_cast<stanli_jit_special_value_fn>(
        const_cast<void*>(fns[STANLI_JIT_FN_SPECIAL_VALUE]));
    auto* f = reinterpret_cast<stanli_jit_frame*>(fr);
    double y = 0.0;
    if (sv(f, STANLI_JIT_SPECIAL_LOG_MIX, a, b, c, &y) != 0 && ctx) {
      ctx->status = 1;
    }
    return y;
  }
  return std::fma(a, b, c);
}

int32_t stanli_wasm_table_value(stanli::ir::WasmExecCtx* ctx,
                                uint32_t op_and_table, double x,
                                double* out) noexcept {
  stanli::ir::IrFrame* fr = frame_of(ctx);
  if (!fr) {
    if (ctx) ctx->status = 1;
    return 1;
  }
  const void* const* fns = stanli_jit_default_fns();
  auto uval = reinterpret_cast<stanli_jit_unary_value_fn>(
      const_cast<void*>(fns[STANLI_JIT_FN_UNARY_VALUE]));
  auto* f = reinterpret_cast<stanli_jit_frame*>(fr);
  const int32_t rc = uval(f, op_and_table, x, out);
  if (rc != 0 && ctx) ctx->status = 1;
  return rc;
}

double stanli_wasm_table_pullback(uint32_t op_and_table, double x, double y,
                                  double seed, double acc) noexcept {
  const void* const* fns = stanli_jit_default_fns();
  auto upb = reinterpret_cast<stanli_jit_unary_pullback_fn>(
      const_cast<void*>(fns[STANLI_JIT_FN_UNARY_PULLBACK]));
  return upb(op_and_table, x, y, seed, acc);
}

int32_t stanli_wasm_binary_value(stanli::ir::WasmExecCtx* ctx, uint32_t op,
                                 double a, double b, double* out) noexcept {
  stanli::ir::IrFrame* fr = frame_of(ctx);
  if (!fr) {
    if (ctx) ctx->status = 1;
    return 1;
  }
  const void* const* fns = stanli_jit_default_fns();
  auto bval = reinterpret_cast<stanli_jit_binary_value_fn>(
      const_cast<void*>(fns[STANLI_JIT_FN_BINARY_VALUE]));
  auto* f = reinterpret_cast<stanli_jit_frame*>(fr);
  const int32_t rc = bval(f, op, a, b, out);
  if (rc != 0 && ctx) ctx->status = 1;
  return rc;
}

void stanli_wasm_binary_pullback(uint32_t op, uint32_t law, double a, double b,
                                 double y, double seed, double* adj) noexcept {
  const void* const* fns = stanli_jit_default_fns();
  auto bpb = reinterpret_cast<stanli_jit_binary_pullback_fn>(
      const_cast<void*>(fns[STANLI_JIT_FN_BINARY_PULLBACK]));
  bpb(op, law, a, b, y, seed, adj);
}

void stanli_wasm_ternary_pullback(uint32_t op, double a, double b, double c,
                                  double y, double seed, double* adj) noexcept {
  const void* const* fns = stanli_jit_default_fns();
  auto spb = reinterpret_cast<stanli_jit_special_pullback_fn>(
      const_cast<void*>(fns[STANLI_JIT_FN_SPECIAL_PULLBACK]));
  spb(op, a, b, c, y, seed, adj);
}

int32_t stanli_wasm_call_kernel(stanli::ir::WasmExecCtx* ctx, uint32_t fn_idx,
                                uint32_t op_idx) noexcept {
  stanli::ir::IrFrame* f = frame_of(ctx);
  if (!f || !f->module) {
    if (ctx) ctx->status = 1;
    return 1;
  }
#if defined(__EMSCRIPTEN__)
  stanli::ir::sync_wasm_ctx_to_frame(*ctx, f);
#endif
  const auto& m = *static_cast<const stanli::ir::Module*>(f->module);
  const int32_t rc =
      stanli::ir::interpret_op(m, fn_idx, *f, stanli::ir::OpId{op_idx});
#if defined(__EMSCRIPTEN__)
  stanli::ir::sync_frame_to_wasm_ctx(
      *f, reinterpret_cast<double*>(static_cast<uintptr_t>(ctx->scratch)), ctx);
#endif
  if (rc != 0) ctx->status = 1;
  return rc;
}

void stanli_wasm_block_unary(int32_t fn_id, const double* in, double* out,
                             int32_t nb) noexcept {
  if (fn_id < 0 || fn_id >= STANLI_JIT_FN_COUNT) return;
  const void* const* fns = stanli_jit_default_fns();
  auto bf = reinterpret_cast<stanli_jit_block_unary_fn>(
      const_cast<void*>(fns[fn_id]));
  bf(in, out, nb);
}

void stanli_wasm_block_binary(int32_t fn_id, const double* a, const double* b,
                              double* out, int32_t nb) noexcept {
  if (fn_id < 0 || fn_id >= STANLI_JIT_FN_COUNT) return;
  const void* const* fns = stanli_jit_default_fns();
  auto bf = reinterpret_cast<stanli_jit_block_binary_fn>(
      const_cast<void*>(fns[fn_id]));
  bf(a, b, out, nb);
}

int32_t stanli_wasm_tape_grow(stanli::ir::WasmExecCtx* ctx, int32_t which,
                              int64_t need) noexcept {
  stanli::ir::IrFrame* f = frame_of(ctx);
  if (!f) {
    if (ctx) ctx->status = 1;
    return 1;
  }
#if defined(__EMSCRIPTEN__)
  stanli::ir::sync_wasm_ctx_to_frame(*ctx, f);
#endif
  const int32_t rc = stanli_ir_grow(f, which, need);
#if defined(__EMSCRIPTEN__)
  if (rc == 0) {
    ctx->tape_f64 =
        static_cast<uint32_t>(reinterpret_cast<uintptr_t>(f->tape.f64));
    ctx->tape_f64_cap = f->tape.f64_cap;
    ctx->tape_bits =
        static_cast<uint32_t>(reinterpret_cast<uintptr_t>(f->tape.bits));
    ctx->tape_bit_cap = f->tape.bit_cap;
    ctx->tape_trips =
        static_cast<uint32_t>(reinterpret_cast<uintptr_t>(f->tape.trips));
    ctx->tape_trip_cap = f->tape.trip_cap;
  }
#endif
  if (rc != 0) ctx->status = 1;
  return rc;
}

int32_t stanli_wasm_message(stanli::ir::WasmExecCtx* ctx, uint32_t fn_idx,
                            uint32_t op_idx) noexcept {
  return stanli_wasm_call_kernel(ctx, fn_idx, op_idx);
}

int32_t stanli_wasm_check_index(stanli::ir::WasmExecCtx* ctx, double raw,
                                int64_t size, uint32_t sub) noexcept {
  stanli::ir::IrFrame* fr = frame_of(ctx);
  if (!fr) {
    if (ctx) ctx->status = 1;
    return 1;
  }
  if (sub == 0xFFFFFFFFu) {
    if (!(raw >= -9.0e15 && raw <= 9.0e15) || raw != std::trunc(raw)) {
      fr->exception = std::make_exception_ptr(
          std::domain_error("StanLIR: index is not an integer"));
      if (ctx) ctx->status = 1;
      return 1;
    }
    raw += 1.0;
    sub = 0;
  }
  const void* const* fns = stanli_jit_default_fns();
  auto ci = reinterpret_cast<stanli_jit_check_index_fn>(
      const_cast<void*>(fns[STANLI_JIT_FN_CHECK_INDEX]));
  auto* f = reinterpret_cast<stanli_jit_frame*>(fr);
  const int32_t rc = ci(f, raw, size, sub);
  if (ctx) ctx->status = 1;
  return rc;
}

double stanli_wasm_dot_value(const double* a, const double* b, int64_t n,
                             uint32_t variant) noexcept {
  return stanli::ir::dot_value(a, b, n, variant);
}

void stanli_wasm_dot_pullback(double* adj, const double* x, int64_t n,
                              double seed) noexcept {
  stanli::ir::dot_pullback(adj, x, n, seed);
}

int32_t stanli_wasm_cast_i32_fail(stanli::ir::WasmExecCtx* ctx) noexcept {
  stanli::ir::IrFrame* f = frame_of(ctx);
  if (f) {
    f->exception = std::make_exception_ptr(
        std::domain_error("StanLIR: real value out of the range of int"));
  }
  if (ctx) ctx->status = 1;
  return 1;
}

int32_t stanli_wasm_tape_underflow(stanli::ir::WasmExecCtx* ctx,
                                   int32_t which) noexcept {
  stanli::ir::IrFrame* f = frame_of(ctx);
  if (f) {
    const char* msg = which == 0   ? "StanLIR: f64 tape underflow"
                      : which == 1 ? "StanLIR: bit tape underflow"
                                   : "StanLIR: trip tape underflow";
    f->exception = std::make_exception_ptr(std::logic_error(msg));
  }
  if (ctx) ctx->status = 1;
  return 1;
}

}  // extern "C"
