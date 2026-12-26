// The shared code generator: legalization, the ABI, parallel moves, and
// the walk over blocks that drives an instruction set's Emitter.
#include <algorithm>
#include <chrono>
#include <initializer_list>
#include <cmath>

#include "backend.hpp"
#include "veclift/semantics.hpp"

namespace veclift {

// --- ABI
// ----------------------------------------------------------------------

int32_t abi_args(const RegInfo& ri, const std::vector<Type>& types,
                 std::vector<ArgLoc>& out) {
  out.assign(types.size(), ArgLoc());
  int used[2] = {0, 0};
  int32_t off = ri.shadow;
  for (size_t i = 0; i < types.size(); ++i) {
    const int cls = reg_class(types[i]);
    ArgLoc& a = out[i];
    const int slot = ri.positional ? (int)i : used[cls];
    if (slot < ri.nargs[cls]) {
      a.in_reg = true;
      a.reg = ri.args[cls][slot];
      ++used[cls];
      continue;
    }
    if (ri.positional) {
      a.off = 8 * (int32_t)i;  // Win64: slot i, after the 32-byte home space
      continue;
    }
    a.bytes = ri.apple_stack && types[i] == Type::I32 ? 4 : 8;
    off = (off + a.bytes - 1) / a.bytes * a.bytes;
    a.off = off;
    off += a.bytes;
  }
  if (ri.positional && types.size() > 4) off = 8 * (int32_t)types.size();
  return (off + 15) / 16 * 16;
}

// --- parallel moves
// -----------------------------------------------------------

namespace {

struct Mv {
  Loc d, s;
  int cls;
  int bytes;
};
bool same(const Loc& a, int ca, const Loc& b, int cb) {
  if (a.kind != b.kind) return false;
  if (a.kind == Loc::Reg) return a.reg == b.reg && ca == cb;
  return a.off == b.off;
}

// Performs the moves as if all sources were read first. at_call: the
// second scratch register may be an argument register, so memory to
// memory moves use the first (they all happen before any cycle is
// broken, because their destinations are never sources there). Returns
// the number of moves that it asks the emitter for.
int pmove(Emitter& em, std::vector<Mv> mv, bool at_call) {
  int n = 0;
  size_t w = 0;
  for (const Mv& m : mv)
    if (m.d.kind != Loc::None && !same(m.d, m.cls, m.s, m.cls)) mv[w++] = m;
  mv.resize(w);
  auto emit = [&](const Mv& m) {
    if (m.d.kind != Loc::Reg && m.s.kind != Loc::Reg) {
      const Loc t = Loc::r(em.scratch(m.cls, at_call ? 0 : 1));
      em.move(t, m.s, m.cls, m.bytes);
      em.move(m.d, t, m.cls, m.bytes);
      n += 2;
    } else {
      em.move(m.d, m.s, m.cls, m.bytes);
      ++n;
    }
  };
  while (!mv.empty()) {
    bool progress = false;
    for (size_t i = 0; i < mv.size();) {
      bool blocked = false;
      for (size_t j = 0; j < mv.size() && !blocked; ++j)
        blocked = j != i && same(mv[j].s, mv[j].cls, mv[i].d, mv[i].cls);
      if (blocked) {
        ++i;
        continue;
      }
      emit(mv[i]);
      mv.erase(mv.begin() + (long)i);
      progress = true;
    }
    if (progress) continue;
    // Every remaining move is on a cycle: save the first destination's
    // current value and read it from the scratch register instead.
    const Mv m = mv[0];
    int cls = m.cls, bytes = m.bytes;
    for (const Mv& o : mv)
      if (same(o.s, o.cls, m.d, m.cls)) {
        cls = o.cls;
        bytes = o.bytes;
      }
    const Loc t = Loc::r(em.scratch(cls, 0));
    em.move(t, m.d, cls, bytes);
    ++n;
    for (Mv& o : mv)
      if (same(o.s, o.cls, m.d, m.cls)) o.s = t;
  }
  return n;
}

// --- demand-driven x86-64 scratch masks
// ----------------------------------------------------------------------

// Appends any unmasked scratch registers of `ri_base` to `ri.order[cls]`.
// Bit k of `mask[cls]` keeps `ri_base.scratch[cls][k]` withheld.
RegInfo x64_reg_info_for_mask(const RegInfo& ri_base, const uint8_t mask[2]) {
  RegInfo ri = ri_base;
  for (int cls = 0; cls < 2; ++cls) {
    for (int k = 0; k < 3; ++k) {
      if ((mask[cls] >> k) & 1u) continue;
      const int8_t r = ri_base.scratch[cls][k];
      bool present = false;
      for (int i = 0; i < ri.norder[cls]; ++i)
        if (ri.order[cls][i] == r) present = true;
      if (!present && ri.norder[cls] < 32) ri.order[cls][ri.norder[cls]++] = r;
    }
  }
  return ri;
}

// Computes the 3-bit scratch masks required unconditionally by emit_x64.cpp
// instructions regardless of register allocation.
void x64_emit_scratch_mask(const Function& fn, const Target& t,
                           const RegInfo& ri_base, uint8_t mask[2]) {
  mask[0] = 0;
  mask[1] = 0;
  for (uint32_t b : rpo(fn)) {
    const auto& bi = fn.blocks[b].insts;
    for (size_t i = 0; i < bi.size(); ++i) {
      const uint32_t id = bi[i];
      const Inst& in = fn.insts[id];
      const Type ty = in.type;
      const bool is_int = ty == Type::I32 || ty == Type::I64;
      switch (in.op) {
        case Op::Div:
          if (is_int)
            mask[0] |= 0b111;
          else if (!t.vex)
            mask[1] |= 0b100;
          break;
        case Op::Shl:
        case Op::Lshr:
        case Op::Ashr:
          if (is_int && !imm_b(fn, in, ri_base)) mask[0] |= 0b010;
          break;
        case Op::Sub:
          if (is_int) {
            if (!imm_b(fn, in, ri_base)) mask[0] |= 0b001;
          } else if (!t.vex) {
            mask[1] |= 0b100;
          }
          break;
        case Op::Cmp: {
          const Type st = fn.insts[in.a].type;
          const Cond c = (Cond)in.aux;
          if (st == Type::F64) {
            if (c == Cond::Eq || c == Cond::Ne) {
              const bool fused =
                  i + 1 < bi.size() &&
                  can_fuse_cmp(fn, fn.insts[bi[i + 1]], id, ri_base);
              if (!fused) mask[0] |= 0b010;
            }
          } else if (is_vector(st) && !t.vex) {
            if (c == Cond::Lt || c == Cond::Le || c == Cond::Gt ||
                c == Cond::Ge)
              mask[1] |= 0b100;
          }
          break;
        }
        case Op::Round:
          mask[1] |= 0b110;
          break;
        case Op::Vextract:
          if (in.aux >= 2) mask[1] |= 0b010;
          if (ty != Type::F64) mask[1] |= 0b100;
          break;
        case Op::Vinsert:
          mask[1] |= 0b100;
          if (t.avx512) mask[0] |= 0b001;
          break;
        case Op::Vhadd:
          mask[1] |= 0b100;
          if (t.lanes >= 4 || t.avx512) mask[1] |= 0b010;
          break;
        case Op::Vselect:
          if (!t.vex) mask[1] |= 0b111;
          break;
        case Op::Vgather:
          if (t.avx512) {
            mask[0] |= 0b001;
            mask[1] |= 0b010;
          } else if (t.avx2) {
            mask[1] |= 0b110;
          } else {
            mask[0] |= 0b011;
            mask[1] |= 0b110;
          }
          break;
        default:
          break;
      }
    }
  }
}

// Dry-runs pmove() to record which scratch bits are needed for mem-to-mem
// copies and cycle breaking.
void pmove_scratch_mask(std::vector<Mv> mv, bool at_call, uint8_t mask[2]) {
  size_t w = 0;
  for (const Mv& m : mv)
    if (m.d.kind != Loc::None && !same(m.d, m.cls, m.s, m.cls)) mv[w++] = m;
  mv.resize(w);
  for (const Mv& m : mv) {
    if (m.d.kind != Loc::Reg && m.s.kind != Loc::Reg)
      mask[m.cls] |= at_call ? 0b001 : 0b010;
  }
  while (!mv.empty()) {
    bool progress = false;
    for (size_t i = 0; i < mv.size();) {
      bool blocked = false;
      for (size_t j = 0; j < mv.size() && !blocked; ++j)
        blocked = j != i && same(mv[j].s, mv[j].cls, mv[i].d, mv[i].cls);
      if (blocked) {
        ++i;
        continue;
      }
      mv.erase(mv.begin() + (long)i);
      progress = true;
    }
    if (progress) continue;
    const Mv m = mv[0];
    int cls = m.cls;
    for (const Mv& o : mv)
      if (same(o.s, o.cls, m.d, m.cls)) cls = o.cls;
    mask[cls] |= 0b001;
    const Loc t = Loc::r(100 + cls);
    for (Mv& o : mv)
      if (same(o.s, o.cls, m.d, m.cls)) o.s = t;
  }
}

// Computes exact scratch bits needed for an allocated function on x86-64
// (reloads, spilled destinations, folded addresses, and parallel moves).
void x64_post_alloc_scratch_mask(const Function& fn, const Target& t,
                                 const RegInfo& ri, const Allocation& al,
                                 uint8_t mask[2]) {
  mask[0] = 0;
  mask[1] = 0;
  auto need_op = [&](uint32_t u, int cls, int k) {
    if (u != kNone && al.loc[u].kind != Loc::Reg)
      mask[cls] |= (uint8_t)(1u << k);
  };
  auto need_dst = [&](uint32_t id, int cls) {
    if (al.loc[id].kind != Loc::Reg) mask[cls] |= 0b001;
  };
  auto fold_addr = [&](uint32_t v,
                       bool allow_sp) -> std::pair<uint32_t, int64_t> {
    int64_t disp = 0;
    for (int n = 0; n < 64 && al.loc[v].kind == Loc::Imm; ++n) {
      const Inst& in = fn.insts[v];
      const Remat r = remat_inst(fn, in, ri);
      if (r == Remat::Add && in.type == Type::I64) {
        int64_t k = 0;
        imm_b(fn, in, ri, &k);
        disp += k;
        v = in.a;
      } else if (r == Remat::Alloca && allow_sp) {
        return {kNone, disp + al.alloca_off[v]};
      } else {
        break;
      }
    }
    return {v, disp};
  };
  auto need_addr = [&](const Inst& in) {
    const bool idx = (in.aux2 & kMemIndexed) != 0;
    const auto b = fold_addr(in.a, true);
    const auto x =
        idx ? fold_addr(in.b, false) : std::pair<uint32_t, int64_t>{kNone, 0};
    const int64_t disp = (idx ? 0 : (int64_t)(int32_t)in.b) + b.second +
                         x.second * ((int64_t)1 << in.aux);
    if (disp >= INT32_MIN && disp <= INT32_MAX) {
      if (b.first != kNone) need_op(b.first, 0, 0);
      if (idx) need_op(x.first, 0, 1);
    } else {
      need_op(in.a, 0, 0);
      if (idx) need_op(in.b, 0, 1);
    }
  };
  auto need_cmp = [&](const Inst& ci) {
    if (fn.insts[ci.a].type == Type::F64) {
      need_op(ci.a, 1, 0);
      need_op(ci.b, 1, 1);
    } else {
      need_op(ci.a, 0, 0);
      if (!imm_b(fn, ci, ri)) need_op(ci.b, 0, 1);
    }
  };
  auto bytes_of = [&](uint32_t v) { return value_bytes(fn.insts[v].type, ri); };
  auto edge_moves = [&](const Function::Edge& e) {
    std::vector<Mv> mv;
    const BlockData& tb = fn.blocks[e.block];
    for (uint32_t i = 0; i < e.n; ++i) {
      const uint32_t p = tb.params[i];
      mv.push_back({al.loc[p], al.loc[e.args[i]], reg_class(fn.insts[p].type),
                    bytes_of(p)});
    }
    return mv;
  };

  // Entry argument parallel move.
  std::vector<ArgLoc> args;
  {
    abi_args(ri, fn.sig.args, args);
    std::vector<Mv> mv;
    const auto& ps = fn.blocks[0].params;
    for (size_t i = 0; i < ps.size(); ++i) {
      const int cls = reg_class(fn.sig.args[i]);
      const Loc src =
          args[i].in_reg ? Loc::r(args[i].reg) : Loc::fp(16 + args[i].off);
      const int bytes =
          args[i].in_reg ? 8 : (fn.sig.args[i] == Type::I32 ? 4 : 8);
      mv.push_back({al.loc[ps[i]], src, cls, bytes});
    }
    pmove_scratch_mask(mv, true, mask);
  }

  for (uint32_t b : al.order) {
    for (uint32_t id : fn.blocks[b].insts) {
      const Inst& in = fn.insts[id];
      const Type ty = in.type;
      if (al.fused[id]) continue;
      if (al.loc[id].kind == Loc::Imm ||
          (fn.is_const(id) && al.loc[id].kind == Loc::None))
        continue;
      if (ty != Type::Void && !is_terminator(in.op))
        need_dst(id, reg_class(ty));
      switch (in.op) {
        case Op::Call: {
          const Sig& sig = fn.sigs[in.c];
          abi_args(ri, sig.args, args);
          std::vector<Mv> mv;
          const uint32_t* ca = fn.call_args(in);
          for (uint32_t i = 0; i < in.b; ++i) {
            const int cls = reg_class(sig.args[i]);
            const Loc d =
                args[i].in_reg ? Loc::r(args[i].reg) : Loc::sp(args[i].off);
            mv.push_back(
                {d, al.loc[ca[i]], cls, args[i].in_reg ? 8 : args[i].bytes});
          }
          pmove_scratch_mask(mv, true, mask);
          break;
        }
        case Op::Br: {
          Function::Edge e[2];
          fn.succs(in, e);
          pmove_scratch_mask(edge_moves(e[0]), false, mask);
          break;
        }
        case Op::BrCond: {
          if (al.fused[in.a])
            need_cmp(fn.insts[in.a]);
          else
            need_op(in.a, 0, 0);
          Function::Edge e[2];
          fn.succs(in, e);
          pmove_scratch_mask(edge_moves(e[0]), false, mask);
          pmove_scratch_mask(edge_moves(e[1]), false, mask);
          break;
        }
        case Op::TrapIf:
          if (al.fused[in.a])
            need_cmp(fn.insts[in.a]);
          else
            need_op(in.a, 0, 0);
          break;
        case Op::Ret:
          break;
        case Op::Div:
          if (ty == Type::I32 || ty == Type::I64)
            mask[0] |= 0b111;
          else {
            need_op(in.a, 1, 0);
            need_op(in.b, 1, 1);
            if (!t.vex) mask[1] |= 0b100;
          }
          break;
        case Op::Shl:
        case Op::Lshr:
        case Op::Ashr:
          if (ty == Type::I32 || ty == Type::I64) {
            if (!imm_b(fn, in, ri)) mask[0] |= 0b010;
          } else {
            need_op(in.a, 1, 0);
          }
          break;
        case Op::Add:
        case Op::Sub:
        case Op::Mul:
        case Op::And:
        case Op::Or:
        case Op::Xor:
          if (ty == Type::I32 || ty == Type::I64) {
            if ((in.op == Op::Add || in.op == Op::Sub) && imm_b(fn, in, ri)) {
              // gload(d, in.a) covered by need_dst
            } else {
              need_op(in.b, 0, 1);
              if (in.op == Op::Sub)
                mask[0] |= 0b001;
              else if (al.loc[id].kind == Loc::Reg &&
                       al.loc[in.b].kind == Loc::Reg &&
                       al.loc[id].reg == al.loc[in.b].reg)
                need_op(in.a, 0, 0);
            }
          } else {
            need_op(in.a, 1, 0);
            need_op(in.b, 1, 1);
            if (in.op == Op::Sub && !t.vex) mask[1] |= 0b100;
          }
          break;
        case Op::Neg:
          if (ty != Type::I32 && ty != Type::I64) need_op(in.a, 1, 0);
          break;
        case Op::Abs:
        case Op::Sqrt:
        case Op::Floor:
        case Op::Ceil:
        case Op::Trunc:
        case Op::RoundEven:
        case Op::Round:
        case Op::F64ToI32:
        case Op::F64ToI64:
        case Op::Vmovemask:
        case Op::Vany:
        case Op::Vall:
          need_op(in.a, 1, 0);
          if (in.op == Op::Round) mask[1] |= 0b110;
          break;
        case Op::Fma:
          need_op(in.a, 1, 0);
          need_op(in.b, 1, 1);
          need_op(in.c, 1, 2);
          break;
        case Op::Cmp: {
          const Type st = fn.insts[in.a].type;
          const Cond c = (Cond)in.aux;
          if (st == Type::I32 || st == Type::I64) {
            need_cmp(in);
          } else if (st == Type::F64) {
            need_op(in.a, 1, 0);
            need_op(in.b, 1, 1);
            if (c == Cond::Eq || c == Cond::Ne) mask[0] |= 0b010;
          } else {
            need_op(in.a, 1, 0);
            need_op(in.b, 1, 1);
            if (!t.vex && (c == Cond::Lt || c == Cond::Le || c == Cond::Gt ||
                           c == Cond::Ge))
              mask[1] |= 0b100;
          }
          break;
        }
        case Op::Select: {
          if (al.fused[in.a])
            need_cmp(fn.insts[in.a]);
          else
            need_op(in.a, 0, 0);
          const int cls = (ty == Type::I32 || ty == Type::I64) ? 0 : 1;
          need_op(in.b, cls, 1);
          need_op(in.c, cls, 2);
          break;
        }
        case Op::Vselect:
          need_op(in.a, 1, 0);
          need_op(in.b, 1, 1);
          need_op(in.c, 1, 2);
          if (!t.vex) mask[1] |= 0b111;
          break;
        case Op::Vgather:
          need_op(in.a, 0, t.avx512 ? 1 : 0);
          need_op(in.b, 1, 1);
          if (t.avx512) {
            mask[0] |= 0b001;
            mask[1] |= 0b010;
          } else if (t.avx2) {
            mask[1] |= 0b110;
          } else {
            mask[0] |= 0b011;
            mask[1] |= 0b110;
          }
          break;
        case Op::Bitcast:
          need_op(in.a, reg_class(fn.insts[in.a].type), 0);
          break;
        case Op::Sext:
        case Op::Zext:
        case Op::Narrow:
        case Op::I32ToF64:
        case Op::I64ToF64:
          need_op(in.a, 0, 0);
          break;
        case Op::Load:
        case Op::Load8Z:
        case Op::Load16Z:
          need_addr(in);
          break;
        case Op::Store:
        case Op::Store8:
        case Op::Store16:
          need_addr(in);
          need_op(in.c, reg_class(ty), 2);
          break;
        case Op::Vsplat:
          need_op(in.a, ty == Type::F64V ? 1 : 0, 0);
          break;
        case Op::Vextract:
          need_op(in.a, 1, 0);
          if (in.aux >= 2) mask[1] |= 0b010;
          if (ty != Type::F64) mask[1] |= 0b100;
          break;
        case Op::Vinsert:
          need_op(in.a, 1, 0);
          if (ty == Type::F64V)
            need_op(in.b, 1, 1);
          else
            need_op(in.b, 0, 0);
          mask[1] |= 0b100;
          if (t.avx512) mask[0] |= 0b001;
          break;
        case Op::Vhadd:
          need_op(in.a, 1, 0);
          mask[1] |= 0b100;
          if (t.lanes >= 4 || t.avx512) mask[1] |= 0b010;
          break;
        default:
          break;
      }
    }
  }
}

// --- legalization
// -------------------------------------------------------------

// Exact helpers for ops the target lacks. When a test runs code for the
// other x86-64 calling convention (Win64 code on Linux through ms_abi),
// the helpers must follow that convention too.
#define VECLIFT_HELPERS(ATTR, SUF)                             \
  ATTR double h_fma##SUF(double a, double b, double c) {       \
    return std::fma(a, b, c);                                  \
  }                                                            \
  ATTR double h_floor##SUF(double a) { return std::floor(a); } \
  ATTR double h_ceil##SUF(double a) { return std::ceil(a); }   \
  ATTR double h_trunc##SUF(double a) { return std::trunc(a); } \
  ATTR double h_round##SUF(double a) { return std::round(a); } \
  ATTR double h_round_even##SUF(double a) { return sem::round_even(a); }
VECLIFT_HELPERS(, )
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define VECLIFT_ALT_ABI 1
#ifdef _WIN32
VECLIFT_HELPERS(__attribute__((sysv_abi)), _alt)
#else
VECLIFT_HELPERS(__attribute__((ms_abi)), _alt)
#endif
#endif

struct Helpers {
  const void *fma, *floor, *ceil, *trunc, *round, *round_even;
};
// The helpers for t's calling convention (null when unavailable).
bool helpers_for(const Target& t, Helpers* h) {
  // WebAssembly calls the helpers through its function table: when this
  // code runs as WebAssembly, their addresses are table indices (a host
  // that compiles for WebAssembly natively maps them, WasmOptions).
  if (t.abi == Target::host_abi() || t.isa == Isa::Wasm ||
      (t.isa == Isa::A64 && Target::host_abi() != Abi::Win64)) {
    *h = {(const void*)&h_fma,   (const void*)&h_floor,
          (const void*)&h_ceil,  (const void*)&h_trunc,
          (const void*)&h_round, (const void*)&h_round_even};
    return true;
  }
#ifdef VECLIFT_ALT_ABI
  *h = {(const void*)&h_fma_alt,   (const void*)&h_floor_alt,
        (const void*)&h_ceil_alt,  (const void*)&h_trunc_alt,
        (const void*)&h_round_alt, (const void*)&h_round_even_alt};
  return true;
#else
  return false;
#endif
}

}  // namespace

const void* legalize_helper(Op op, const Target& t) {
  Helpers h;
  if (!helpers_for(t, &h)) return nullptr;
  switch (op) {
    case Op::Fma:
      return h.fma;
    case Op::Floor:
      return h.floor;
    case Op::Ceil:
      return h.ceil;
    case Op::Trunc:
      return h.trunc;
    case Op::Round:
      return h.round;
    case Op::RoundEven:
      return h.round_even;
    default:
      return nullptr;
  }
}

bool legalize(Function& fn, const Target& t) {
  auto needs = [&](const Inst& in) {
    switch (in.op) {
      case Op::Fma:
        return !t.has_fma;
      case Op::Floor:
      case Op::Ceil:
      case Op::Trunc:
      case Op::Round:
      case Op::RoundEven:
        return !t.has_round;
      default:
        return false;
    }
  };
  // Only the blocks that a path reaches: the backends emit no others, so a
  // dead block's op needs no helper call (whose table or stack space would
  // then be set up for nothing).
  const std::vector<uint32_t> order = rpo(fn);
  bool any = false;
  for (uint32_t b : order)
    for (uint32_t id : fn.blocks[b].insts) any |= needs(fn.insts[id]);
  if (!any) return true;
  Helpers hp;
  if (!helpers_for(t, &hp)) return false;

  std::vector<uint32_t> repl(fn.insts.size(), kNone);
  auto R = [&](uint32_t v) {
    while (v < repl.size() && repl[v] != kNone) v = repl[v];
    return v;
  };
  Sig s1{Type::F64, {Type::F64}},
      s3{Type::F64, {Type::F64, Type::F64, Type::F64}};
  auto sig_index = [&](const Sig& s) {
    for (uint32_t i = 0; i < fn.sigs.size(); ++i)
      if (fn.sigs[i] == s) return i;
    fn.sigs.push_back(s);
    return (uint32_t)fn.sigs.size() - 1;
  };
  const uint32_t si1 = sig_index(s1), si3 = sig_index(s3);
  for (uint32_t blk : order) {
    BlockData& bd = fn.blocks[blk];
    std::vector<uint32_t> out;
    out.reserve(bd.insts.size());
    for (uint32_t id : bd.insts) {
      const Inst in0 = fn.insts[id];
      if (!needs(in0)) {
        out.push_back(id);
        continue;
      }
      auto add = [&](Inst in) {
        const uint32_t v = (uint32_t)fn.insts.size();
        fn.insts.push_back(in);
        out.push_back(v);
        return v;
      };
      auto mk = [&](Op op, Type ty, uint32_t a, uint32_t b = kNone,
                    uint8_t aux = 0) {
        Inst in;
        in.op = op;
        in.type = ty;
        in.a = a;
        in.b = b;
        in.aux = aux;
        return add(in);
      };
      auto call = [&](const void* f, uint32_t si,
                      std::initializer_list<uint32_t> args) {
        Inst in;
        in.op = Op::Call;
        in.type = Type::F64;
        in.a = (uint32_t)fn.extra.size();
        in.b = (uint32_t)args.size();
        in.c = si;
        const uint64_t p = (uint64_t)(uintptr_t)f;
        fn.extra.push_back((uint32_t)p);
        fn.extra.push_back((uint32_t)(p >> 32));
        for (uint32_t a : args) fn.extra.push_back(a);
        return add(in);
      };
      auto scalar = [&](uint32_t a, uint32_t b, uint32_t c) -> uint32_t {
        if (in0.op == Op::Fma) {
          const FmaKind k = (FmaKind)in0.aux;
          if (k == FmaKind::NegMulAdd || k == FmaKind::NegMulSub)
            a = mk(Op::Neg, Type::F64, a);
          if (k == FmaKind::MulSub || k == FmaKind::NegMulSub)
            c = mk(Op::Neg, Type::F64, c);
          return call(hp.fma, si3, {a, b, c});
        }
        const void* f = in0.op == Op::Floor   ? hp.floor
                        : in0.op == Op::Ceil  ? hp.ceil
                        : in0.op == Op::Trunc ? hp.trunc
                        : in0.op == Op::Round ? hp.round
                                              : hp.round_even;
        return call(f, si1, {a});
      };
      const uint32_t a = R(in0.a);
      const uint32_t b = in0.op == Op::Fma ? R(in0.b) : kNone;
      const uint32_t c = in0.op == Op::Fma ? R(in0.c) : kNone;
      uint32_t r;
      if (in0.type == Type::F64) {
        r = scalar(a, b, c);
      } else {
        r = a;
        for (int lane = 0; lane < fn.lanes; ++lane) {
          const uint32_t ea =
              mk(Op::Vextract, Type::F64, a, kNone, (uint8_t)lane);
          uint32_t eb = kNone, ec = kNone;
          if (in0.op == Op::Fma) {
            eb = mk(Op::Vextract, Type::F64, b, kNone, (uint8_t)lane);
            ec = mk(Op::Vextract, Type::F64, c, kNone, (uint8_t)lane);
          }
          const uint32_t e = scalar(ea, eb, ec);
          r = mk(Op::Vinsert, Type::F64V, r, e, (uint8_t)lane);
        }
      }
      repl.resize(fn.insts.size(), kNone);
      repl[id] = r;
    }
    bd.insts.swap(out);
  }
  repl.resize(fn.insts.size(), kNone);
  for (BlockData& bd : fn.blocks)
    for (uint32_t id : bd.insts)
      for_each_operand_mut(fn, fn.insts[id], [&](uint32_t& u) { u = R(u); });
  return true;
}

// --- moves
// ---------------------------------------------------------------------

void Emitter::move(Loc d, Loc s, int cls, int bytes) {
  if (s.kind == Loc::Imm) {  // regalloc: only into a register
    if (d.kind != Loc::Reg) return emit_fail("constant moved to memory");
    return emit_imm(d.reg, (uint32_t)s.off, cls);
  }
  if (d.kind == Loc::Reg && s.kind == Loc::Reg)
    return emit_reg_move(d.reg, s.reg, cls, 8);
  const bool load = d.kind == Loc::Reg;
  const int r = load ? d.reg : s.reg;
  const Loc& slot = load ? s : d;
  if (load && reuse_held(r, slot, cls, bytes)) return;
  const bool kept =
      load && held_live() && !(r == held_.reg && cls == held_.cls);
  emit_mem_move(load, r, slot, cls, bytes);
  if (!load)
    held_ = {r, cls, bytes, slot.kind, slot.off, code_pos()};
  else if (kept)
    held_.at = code_pos();
  else
    held_.reg = -1;
}

bool Emitter::reuse_held(int r, const Loc& slot, int cls, int bytes) {
  const Held& h = held_;
  if (!held_live() || h.cls != cls || h.bytes != bytes || h.kind != slot.kind ||
      h.off != slot.off)
    return false;
  if (r != h.reg) {
    emit_reg_move(r, h.reg, cls, bytes);  // as the load, zero-extends
    held_.at = code_pos();
  }
  return true;
}

// --- the driver
// ---------------------------------------------------------------

namespace {
double now_us() {
  return (double)std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
             .count() /
         1000.0;
}
}  // namespace

bool compile(const Function& fn_in, const Target& t, Code& out,
             std::string* err, const CompileOptions& opt, CompileTimes* times) {
  double t0 = times ? now_us() : 0;
  if (t.isa == Isa::Wasm) {
    if (err) *err = "WebAssembly targets compile through compile_wasm";
    return false;
  }
  if (fn_in.lanes != t.lanes) {
    if (err) *err = "function lanes do not match the target";
    return false;
  }
  if (!verify(fn_in, err)) return false;
  double t1 = times ? now_us() : 0;
  Function fn = fn_in;
  const RegInfo ri_base = reg_info(t);
  if (opt.optimize) {
    // Promoted words hold registers around their loops: half of each
    // class at most, so that the loop body keeps the other half.
    uint8_t promote_mask[2] = {0b111, 0b111};
    if (t.isa == Isa::X64) x64_emit_scratch_mask(fn, t, ri_base, promote_mask);
    const RegInfo ri_opt = t.isa == Isa::X64
                               ? x64_reg_info_for_mask(ri_base, promote_mask)
                               : ri_base;
    OptOptions passes = opt.passes;
    for (int cls = 0; cls < 2; ++cls)
      if (passes.promote_budget[cls] < 0)
        passes.promote_budget[cls] = ri_opt.norder[cls] / 2;
    optimize(fn, passes);
    if (opt.verify_each && !verify(fn, err)) {
      if (err) *err = "post-optimize: " + *err;
      return false;
    }
  }
  if (!legalize(fn, t)) {
    if (err) *err = "no helper functions for this calling convention";
    return false;
  }
  if (opt.verify_each && !verify(fn, err)) {
    if (err) *err = "post-legalize: " + *err;
    return false;
  }
  if (opt.passes.exits) {
    close_loops(fn);
    if (opt.verify_each && !verify(fn, err)) {
      if (err) *err = "post-close_loops: " + *err;
      return false;
    }
  }
  double t2 = times ? now_us() : 0;

  // Hot loop headers start at a multiple of loop_align bytes.
  int loop_align = opt.loop_align >= 0 ? opt.loop_align
                   : t.isa == Isa::X64 ? 32
                                       : 0;
  if (loop_align > 4096 || (loop_align & (loop_align - 1)) != 0) loop_align = 0;
  int32_t outgoing = 0;
  std::vector<ArgLoc> args;
  for (uint32_t b : rpo(fn))  // the calls that can run
    for (uint32_t id : fn.blocks[b].insts)
      if (fn.insts[id].op == Op::Call)
        outgoing = std::max(
            outgoing, abi_args(ri_base, fn.sigs[fn.insts[id].c].args, args));
  RegInfo ri = ri_base;
  Allocation al;
  if (t.isa == Isa::X64) {
    uint8_t mask[2] = {0, 0};
    x64_emit_scratch_mask(fn, t, ri_base, mask);
    for (;;) {
      ri = x64_reg_info_for_mask(ri_base, mask);
      if (!allocate(fn, ri, outgoing, al, err, opt.regalloc_stress))
        return false;
      uint8_t need[2] = {0, 0};
      x64_post_alloc_scratch_mask(fn, t, ri, al, need);
      if (((need[0] & ~mask[0]) == 0) && ((need[1] & ~mask[1]) == 0)) break;
      mask[0] |= need[0];
      mask[1] |= need[1];
    }
  } else {
    if (!allocate(fn, ri, outgoing, al, err, opt.regalloc_stress)) return false;
  }
  if (opt.verify_each && !verify_allocation(fn, ri, outgoing, al, err))
    return false;
  double t3 = times ? now_us() : 0;

  // Code that a conditional branch cannot span (over 1 MB on a64) is
  // emitted a second time with far branches.
  for (const bool far : {false, true}) {
    std::unique_ptr<Emitter> em =
        t.isa == Isa::A64 ? make_a64_emitter(t, ri) : make_x64_emitter(t, ri);
    if (!em) {
      if (err) *err = "no emitter for this target";
      return false;
    }
    em->attach(&fn, &al);
    if (far || opt.far_branches) em->set_far_branches();
    em->prologue(outgoing);

    auto bytes_of = [&](uint32_t v) {
      return value_bytes(fn.insts[v].type, ri);
    };
    // Incoming arguments to the entry block's parameters.
    {
      abi_args(ri, fn.sig.args, args);
      std::vector<Mv> mv;
      const std::vector<uint32_t>& ps = fn.blocks[0].params;
      for (size_t i = 0; i < ps.size(); ++i) {
        const int cls = reg_class(fn.sig.args[i]);
        const Loc src = args[i].in_reg
                            ? Loc::r(args[i].reg)
                            : Loc::fp(em->incoming_base() + args[i].off);
        const int bytes =
            args[i].in_reg ? 8 : (fn.sig.args[i] == Type::I32 ? 4 : 8);
        mv.push_back({al.loc[ps[i]], src, cls, bytes});
      }
      pmove(*em, mv, true);
    }

    std::vector<int> lab(fn.blocks.size(), -1);
    for (uint32_t b : al.order) lab[b] = em->label();
    auto edge_moves = [&](const Function::Edge& e) {
      std::vector<Mv> mv;
      const BlockData& tb = fn.blocks[e.block];
      for (uint32_t i = 0; i < e.n; ++i) {
        const uint32_t p = tb.params[i];
        mv.push_back({al.loc[p], al.loc[e.args[i]], reg_class(fn.insts[p].type),
                      bytes_of(p)});
      }
      size_t w = 0;
      for (const Mv& m : mv)
        if (m.d.kind != Loc::None && !same(m.d, m.cls, m.s, m.cls)) mv[w++] = m;
      mv.resize(w);
      return mv;
    };

    // A fused Cmp (Allocation::fused) is lowered by the instruction after
    // it, as a compare and a conditional branch or select.
    const std::vector<uint8_t>& fused = al.fused;
    // Branches to l when the i32 value v is nonzero (if_true) or zero.
    auto branch = [&](uint32_t v, bool t, int l) {
      if (fused[v])
        em->branch_cmp(v, t, l);
      else
        em->branch(v, t, l);
    };
    // The moves on control-flow edges (Code::edge_moves), each weighted
    // by how often its edge runs: no more often than either end.
    int n_edge = 0;
    double edge_cost = 0;
    auto edge_pmove = [&](uint32_t from, uint32_t to,
                          const std::vector<Mv>& mv) {
      const int n = pmove(*em, mv, false);
      n_edge += n;
      edge_cost += n * std::min(al.freq[from], al.freq[to]);
    };
    // TrapIf exits: one stub per exit code, after the last block.
    std::vector<std::pair<int32_t, int>> traps;
    // Writes v's save slot where v is defined (Allocation::save_at_def).
    auto save_def = [&](uint32_t v) {
      if (al.save_at_def[v])
        em->move(Loc::sp(al.save_slot[v]), al.loc[v],
                 reg_class(fn.insts[v].type), bytes_of(v));
    };
    // An operand that is built where it is used (Loc::Imm) from an Add
    // reads that Add's base, and so on down the chain.
    auto reads_value = [&](uint32_t u, uint32_t v) {
      while (u != v && al.loc[u].kind == Loc::Imm && fn.insts[u].op == Op::Add)
        u = fn.insts[u].a;
      return u == v;
    };
    // Whether value v, saved around the call at index i of block b, must
    // be reloaded after it. Not when its slot holds it for good
    // (save_at_def) and the next instruction of the block that reads v or
    // calls is a call: v's register is not read before then, and no other
    // value lives in it. That call reloads v when v's interval reaches it;
    // otherwise v is dead there (an interval covers the rest of the block
    // when v is live out of it).
    auto reload_after = [&](uint32_t b, size_t i, uint32_t v) {
      if (!al.save_at_def[v]) return true;
      const std::vector<uint32_t>& is = fn.blocks[b].insts;
      for (size_t j = i + 1; j < is.size(); ++j) {
        const Inst& n = fn.insts[is[j]];
        bool reads = false;
        for_each_operand(fn, n,
                         [&](uint32_t u) { reads |= reads_value(u, v); });
        if (reads) return true;
        if (n.op == Op::Call) return false;
      }
      return true;
    };

    for (size_t k = 0; k < al.order.size(); ++k) {
      const uint32_t b = al.order[k];
      const uint32_t next = k + 1 < al.order.size() ? al.order[k + 1] : kNone;
      if (al.loop_head[b] && loop_align > 1) em->align(loop_align);
      em->bind(lab[b]);
      for (uint32_t p : fn.blocks[b].params) save_def(p);
      const std::vector<uint32_t>& binsts = fn.blocks[b].insts;
      for (size_t ii = 0; ii < binsts.size(); ++ii) {
        const uint32_t id = binsts[ii];
        const Inst& in = fn.insts[id];
        if (fused[id]) continue;
        // Built at each use, or only ever an immediate operand.
        if (al.loc[id].kind == Loc::Imm ||
            (fn.is_const(id) && al.loc[id].kind == Loc::None))
          continue;
        switch (in.op) {
          case Op::Call: {
            const Sig& sig = fn.sigs[in.c];
            abi_args(ri, sig.args, args);
            for (uint32_t v : al.call_saves[id])
              if (!al.save_at_def[v])
                em->move(Loc::sp(al.save_slot[v]), al.loc[v],
                         reg_class(fn.insts[v].type), bytes_of(v));
            std::vector<Mv> mv;
            const uint32_t* ca = fn.call_args(in);
            for (uint32_t i = 0; i < in.b; ++i) {
              const int cls = reg_class(sig.args[i]);
              const Loc d =
                  args[i].in_reg ? Loc::r(args[i].reg) : Loc::sp(args[i].off);
              mv.push_back(
                  {d, al.loc[ca[i]], cls, args[i].in_reg ? 8 : args[i].bytes});
            }
            pmove(*em, mv, true);
            em->call(fn.call_target(in));
            if (in.type != Type::Void && al.loc[id].kind != Loc::None) {
              const int cls = reg_class(in.type);
              em->move(al.loc[id], Loc::r(ri.ret[cls]), cls, 8);
            }
            for (uint32_t v : al.call_saves[id])
              if (reload_after(b, ii, v))
                em->move(al.loc[v], Loc::sp(al.save_slot[v]),
                         reg_class(fn.insts[v].type), bytes_of(v));
            save_def(id);
            break;
          }
          case Op::Br: {
            Function::Edge e[2];
            fn.succs(in, e);
            edge_pmove(b, e[0].block, edge_moves(e[0]));
            if (e[0].block != next) em->jump(lab[e[0].block]);
            break;
          }
          case Op::BrCond: {
            Function::Edge e[2];
            fn.succs(in, e);
            const std::vector<Mv> m0 = edge_moves(e[0]), m1 = edge_moves(e[1]);
            if (m0.empty() && m1.empty()) {
              if (e[0].block == next) {
                branch(in.a, false, lab[e[1].block]);
              } else {
                branch(in.a, true, lab[e[0].block]);
                if (e[1].block != next) em->jump(lab[e[1].block]);
              }
            } else if (m0.empty()) {
              branch(in.a, true, lab[e[0].block]);
              edge_pmove(b, e[1].block, m1);
              if (e[1].block != next) em->jump(lab[e[1].block]);
            } else if (m1.empty()) {
              branch(in.a, false, lab[e[1].block]);
              edge_pmove(b, e[0].block, m0);
              if (e[0].block != next) em->jump(lab[e[0].block]);
            } else {
              const int lf = em->label();
              branch(in.a, false, lf);
              edge_pmove(b, e[0].block, m0);
              em->jump(lab[e[0].block]);
              em->bind(lf);
              edge_pmove(b, e[1].block, m1);
              if (e[1].block != next) em->jump(lab[e[1].block]);
            }
            break;
          }
          case Op::TrapIf: {
            const int32_t code = (int32_t)in.b;
            int l = -1;
            for (const auto& t : traps)
              if (t.first == code) l = t.second;
            if (l < 0) {
              l = em->label();
              traps.push_back({code, l});
            }
            branch(in.a, true, l);
            break;
          }
          case Op::Ret:
            if (in.a != kNone) {
              const int cls = reg_class(fn.insts[in.a].type);
              em->move(Loc::r(ri.ret[cls]), al.loc[in.a], cls, 8);
            }
            em->epilogue();
            break;
          default:
            em->inst(id);
            save_def(id);
            break;
        }
      }
    }
    for (const auto& tr : traps) {
      em->bind(tr.second);
      em->load_imm(ri.ret[0], fn.sig.ret == Type::I32
                                  ? (uint64_t)(uint32_t)tr.first
                                  : (uint64_t)(int64_t)tr.first);
      em->epilogue();
    }
    out = Code();
    out.target = t;
    out.entry_align = static_cast<uint16_t>(loop_align > 64 ? loop_align : 64);
    out.spills = al.nspilled;
    out.call_cost = al.call_cost;
    out.spill_cost = al.spill_cost;
    out.edge_moves = n_edge;
    out.edge_cost = edge_cost;
    if (em->finish(out, err)) break;
    if (far || !em->needs_far_branches()) return false;
    if (err) err->clear();
  }
  if (times) {
    const double t4 = now_us();
    times->verify += t1 - t0;
    times->opt += t2 - t1;
    times->regalloc += t3 - t2;
    times->emit += t4 - t3;
  }
  return true;
}

}  // namespace veclift
