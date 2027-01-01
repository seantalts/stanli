// MLIR-style inter-pass IR verifier for StanLIR modules.
#include <stanli/stanlir_verify.hpp>

#include <stanli/message_sink.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir_block_plan.hpp>
#include "stanlir_seq_lse_match.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace stanli {
namespace ir {

namespace {

struct IdSpan {
  int64_t lo;
  int64_t hi;
  uint32_t id;
  bool operator<(const IdSpan& o) const {
    return lo < o.lo || (lo == o.lo && hi < o.hi);
  }
};

void sort_id_spans(std::vector<IdSpan>& spans) {
  std::sort(spans.begin(), spans.end());
}

StageMask stage_mask_of(IrStage stage) {
  switch (stage) {
    case IrStage::High:
      return kStageHigh;
    case IrStage::PostAD:
      return kStagePostAD;
    case IrStage::Core:
      return kStageCore;
  }
  return kStageHigh;
}

bool eq_ci(const char* a, const char* b) {
  for (; *a && *b; ++a, ++b) {
    if (std::tolower(static_cast<unsigned char>(*a)) !=
        std::tolower(static_cast<unsigned char>(*b)))
      return false;
  }
  return *a == '\0' && *b == '\0';
}

bool env_match_any(const char* v, const char* a, const char* b, const char* c,
                   const char* d) {
  return v && *v &&
         (std::strcmp(v, a) == 0 || eq_ci(v, b) || eq_ci(v, c) || eq_ci(v, d));
}

bool env_truthy(const char* v) {
  return env_match_any(v, "1", "true", "yes", "on");
}

bool env_falsy(const char* v) {
  return env_match_any(v, "0", "false", "no", "off");
}

bool is_loop_op(OpKind k) { return k == OpKind::For || k == OpKind::While; }

const IdSpan* find_span_overlap(const std::vector<IdSpan>& spans) {
  for (size_t i = 1; i < spans.size(); ++i) {
    if (spans[i - 1].hi > spans[i].lo) return &spans[i - 1];
  }
  return nullptr;
}

bool types_compatible(const Type& a, const Type& b) {
  if (a.elem != b.elem) return false;
  if (a.is_dyn() || b.is_dyn())
    return a.is_dyn() == b.is_dyn() && a.rank == b.rank &&
           a.has(kMatrixLeaf) == b.has(kMatrixLeaf);
  return a.size() == b.size();
}

bool dyn_or_static_shape_compat(const Type& a, const Type& b) {
  if (a.elem != b.elem || a.is_dyn() != b.is_dyn() || a.rank != b.rank)
    return false;
  if (!a.is_dyn()) return a.size() == b.size();
  if (a.has(kMatrixLeaf) != b.has(kMatrixLeaf)) return false;
  for (uint32_t d = 0; d < a.rank && d < 4; ++d) {
    if (a.dims[d] != kDyn && b.dims[d] != kDyn && a.dims[d] != b.dims[d])
      return false;
  }
  return true;
}

bool op_allows_dyn_operand(const Op& op) noexcept {
  if (is_dyn_op(op.kind)) return true;
  const OpKind k = op.kind;
  return k == OpKind::CallKernel || k == OpKind::Copy || k == OpKind::If ||
         k == OpKind::For || k == OpKind::While || k == OpKind::Yield ||
         k == OpKind::Print || k == OpKind::Reject || k == OpKind::FatalError ||
         k == OpKind::CallUdf || k == OpKind::TapePushF64 ||
         k == OpKind::TapePopF64 || k == OpKind::TapeReadF64 ||
         k == OpKind::AdjAccum || k == OpKind::AdjZero || k == OpKind::AdjRead;
}

bool op_allows_compensated(OpKind kind) {
  return kind == OpKind::TargetAdd || kind == OpKind::AdjAccum ||
         kind == OpKind::CallKernel;
}

bool broadcast_len_ok(int64_t in_len, int64_t out_len) {
  if (in_len < 0 || out_len < 0) return false;
  if (out_len == 1) return in_len == 1;
  return in_len == out_len || in_len == 1;
}

template <typename T>
long long ll(T x) {
  return static_cast<long long>(x);
}
template <typename T>
unsigned u(T x) {
  return static_cast<unsigned>(x);
}
template <typename Trail, typename Arr>
void undo_trail(Trail& trail, Arr& arr, size_t mark) {
  while (trail.size() > mark) {
    const auto [idx, old_v] = trail.back();
    trail.pop_back();
    arr[idx] = old_v;
  }
}

bool adj_offsets_overlap(int64_t a0, int64_t alen, int64_t b0, int64_t blen) {
  return a0 < b0 + blen && b0 < a0 + alen;
}

struct Verifier {
  const Module& m;
  IrStage stage;
  VerifyError* err;
  const char* context;
  std::vector<uint8_t> non_bwd_defs;
  bool non_bwd_defs_built = false;
  std::vector<int64_t> cur_cell_len;
  std::optional<FnConsts> cur_fn_consts;

#if defined(__GNUC__) || defined(__clang__)
#define STANLI_V_COLD __attribute__((noinline, cold))
#else
#define STANLI_V_COLD
#endif

  STANLI_V_COLD bool fail(const char* msg, FuncId fn = {}, RegionId reg = {},
                          OpId op = {}) {
    if (err) {
      if (context && *context) {
        err->message = std::string(context) + ": " + msg;
      } else {
        err->message = msg;
      }
      err->func = fn;
      err->region = reg;
      err->op = op;
    }
    return false;
  }

  STANLI_V_COLD bool failf(FuncId fn, RegionId reg, OpId op, const char* fmt,
                           ...) {
    if (!err) return false;
    char buf[384];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    return fail(static_cast<const char*>(buf), fn, reg, op);
  }

  STANLI_V_COLD bool enter_region(FuncId fn_id, RegionId r,
                                  std::vector<uint8_t>& visited_reg) {
    if (!r.valid() || r.v >= m.regions.size())
      return failf(fn_id, r, {}, "RegionId %lld out of range", ll(r.v));
    if (visited_reg[r.v])
      return failf(fn_id, r, {},
                   "region %lld visited more than once in function", ll(r.v));
    visited_reg[r.v] = 1;
    return true;
  }

  STANLI_V_COLD bool check_type(ValueId v, FuncId fn, RegionId reg, OpId op) {
    if (!v.valid() || v.v >= m.types.size())
      return failf(fn, reg, op, "ValueId %lld out of range (types=%lld)",
                   ll(v.v), ll(m.types.size()));
    const Type& t = m.types[v.v];
    const bool is_dyn = t.is_dyn();
    if (t.rank > (is_dyn ? kMaxDynRank : 4u))
      return failf(fn, reg, op, "ValueId %lld has invalid rank %lld", ll(v.v),
                   ll(t.rank));
    if (t.has(kMatrixLeaf) && t.rank < 2)
      return failf(fn, reg, op,
                   "ValueId %lld has kMatrixLeaf with rank %lld < 2", ll(v.v),
                   ll(t.rank));
    const int n_dims = is_dyn ? std::min<int>(t.rank, 4) : (int)t.rank;
    for (int k = 0; k < n_dims; ++k) {
      if (t.dims[static_cast<size_t>(k)] < 0 &&
          t.dims[static_cast<size_t>(k)] != kDyn)
        return failf(fn, reg, op, "ValueId %lld has negative dim %lld", ll(v.v),
                     ll(t.dims[static_cast<size_t>(k)]));
    }
    return true;
  }

  template <typename RegFn, typename VisitFn>
  STANLI_V_COLD void walk_non_bwd_regions(RegFn&& reg_fn,
                                          VisitFn&& visit_fn) const {
    std::vector<uint8_t> seen_reg(m.regions.size(), 0);
    std::vector<RegionId> stack;
    for (const Function& f : m.functions) {
      if (f.role == FunctionRole::Bwd) continue;
      if (f.body.valid() && f.body.v < m.regions.size())
        stack.push_back(f.body);
      while (!stack.empty()) {
        const RegionId r = stack.back();
        stack.pop_back();
        if (!r.valid() || r.v >= m.regions.size() || seen_reg[r.v]) continue;
        seen_reg[r.v] = 1;
        const Region& reg = m.regions[r.v];
        reg_fn(reg);
        for (OpId oi : reg.ops) {
          if (!oi.valid() || oi.v >= m.num_ops()) continue;
          const Op op = m.op(oi);
          visit_fn(op);
          if (op.n_regions > 0 &&
              static_cast<size_t>(op.first_region) + op.n_regions <=
                  m.regions.size()) {
            for (int k = 0; k < op.n_regions; ++k)
              stack.push_back(op.region_id(k));
          }
        }
      }
    }
  }

  // Collects all ValueIds defined by non-Bwd functions in `m` so Bwd
  // verification can distinguish valid Fwd/plain primal references from
  // undefined ValueIds.
  STANLI_V_COLD void build_non_bwd_defs() {
    if (non_bwd_defs_built) return;
    non_bwd_defs_built = true;
    non_bwd_defs.assign(m.types.size(), 0);
    auto mark = [&](ValueId v) {
      if (v.valid() && v.v < non_bwd_defs.size()) non_bwd_defs[v.v] = 1;
    };
    for (const Function& f : m.functions) {
      if (f.role == FunctionRole::Bwd) continue;
      for (ValueId p : f.params) mark(p);
    }
    walk_non_bwd_regions(
        [&](const Region& reg) {
          for (ValueId a : reg.args) mark(a);
        },
        [&](const Op& op) {
          if (static_cast<size_t>(op.first_out) + op.n_out <=
              m.operands.size()) {
            for (int k = 0; k < op.n_out; ++k) mark(m.out(op, k));
          }
        });
  }

  bool has_adj_cell(const Function& f, ValueId v) const {
    return v.valid() && v.v < f.val_to_adj_cell.size() &&
           f.val_to_adj_cell[v.v] != kNone &&
           f.val_to_adj_cell[v.v] < f.n_adj_cells;
  }

  bool has_comp_cell(const Function& f, ValueId v) const {
    if (!has_adj_cell(f, v)) return false;
    const uint32_t cell = f.val_to_adj_cell[v.v];
    return cell < f.comp_cell.size() && f.comp_cell[cell] != kNone &&
           f.comp_cell[cell] < f.n_adj_cells;
  }

  bool ends_with_yield(const Region& reg) const {
    return !reg.ops.empty() && m.op(reg.ops.back()).kind == OpKind::Yield;
  }

  template <typename Fn>
  STANLI_V_COLD bool walk_subtree_ops(RegionId root, Fn&& fn) const {
    std::vector<RegionId> stack{root};
    while (!stack.empty()) {
      const RegionId cur = stack.back();
      stack.pop_back();
      for (OpId oi : m.regions[cur.v].ops) {
        const Op op = m.op(oi);
        if (!fn(cur, oi, op)) return false;
        for (int k = 0; k < op.n_regions; ++k) stack.push_back(op.region_id(k));
      }
    }
    return true;
  }

  STANLI_V_COLD bool check_op_id(FuncId fn_id, RegionId r, OpId oi) {
    return (oi.valid() && oi.v < m.num_ops()) ||
           failf(fn_id, r, oi, "OpId %lld out of range (ops=%lld)", ll(oi.v),
                 ll(m.num_ops()));
  }

  STANLI_V_COLD bool check_slice(FuncId fn_id, RegionId r, OpId oi,
                                 uint32_t first, uint32_t count, size_t limit,
                                 const char* msg) {
    return static_cast<size_t>(first) + count <= limit ||
           fail(msg, fn_id, r, oi);
  }

  STANLI_V_COLD bool check_sub_range(FuncId fn_id, RegionId r, OpId oi,
                                     uint32_t sub, uint32_t limit,
                                     const char* name) {
    return sub < limit ||
           failf(fn_id, r, oi, "invalid %s sub %lld", name, ll(sub));
  }

  STANLI_V_COLD bool check_site_and_sub(FuncId fn_id, RegionId r, OpId oi,
                                        const Op& op, const char* kind_name) {
    if (op.aux >= m.sites.size())
      return failf(fn_id, r, oi, "%s SiteId %lld out of bounds (sites=%lld)",
                   kind_name, ll(op.aux), ll(m.sites.size()));
    return op.sub < kKernelCallCount ||
           failf(fn_id, r, oi,
                 std::strcmp(kind_name, "Rng") == 0
                     ? "invalid Rng KernelCall sub %lld"
                     : "invalid KernelCall sub %lld",
                 ll(op.sub));
  }

  STANLI_V_COLD bool verify_adj_overwrite(FuncId fn_id, const Function& f,
                                          RegionId r, OpId oi, const Op& op,
                                          const char* what) {
    const AdjOpEffects eff = decode_adj_op_effects(m, f, cur_cell_len, op);
    if (eff.writes.empty())
      return failf(fn_id, r, oi, "kAdjOverwrite %s writes no adjoint cell",
                   what);
    if (!eff.can_overwrite)
      return failf(fn_id, r, oi,
                   "kAdjOverwrite %s lacks distinct full-cell write coverage",
                   what);
    return true;
  }

  STANLI_V_COLD bool check_scalar_from(FuncId fn_id, RegionId r, OpId oi,
                                       const Op& op, int start,
                                       const char* msg_fmt,
                                       bool include_index) {
    for (int k = start; k < op.n_in; ++k)
      if (m.types[m.in(op, k).v].size() != 1)
        return include_index ? failf(fn_id, r, oi, msg_fmt, ll(k))
                             : fail(msg_fmt, fn_id, r, oi);
    return true;
  }

  // Validates operand/result element types and lengths for each op kind (F01).
  STANLI_V_COLD bool verify_op_types(FuncId fn_id, RegionId r, OpId oi,
                                     const Op& op) {
    auto len_of = [&](ValueId v) -> int64_t { return m.types[v.v].size(); };
    if (op.kind == OpKind::Arg) {
      if (!m.data_pool.empty()) {
        const int64_t sz = len_of(m.out(op, 0));
        if (sz < 0 || static_cast<size_t>(op.aux) > m.data_pool.size() ||
            static_cast<size_t>(sz) > m.data_pool.size() - op.aux)
          return failf(fn_id, r, oi,
                       "Arg data_pool range [%lld, +%lld) out of bounds "
                       "(data_pool=%lld)",
                       ll(op.aux), ll(sz), ll(m.data_pool.size()));
      }
      return true;
    }
    if (op.kind == OpKind::Copy) {
      const Type& xt = m.types[m.in(op, 0).v];
      const Type& yt = m.types[m.out(op, 0).v];
      if (xt.is_dyn() || yt.is_dyn()) {
        if (!xt.is_dyn() || !yt.is_dyn())
          return fail("Copy cannot mix dynamic and static types", fn_id, r, oi);
        if (xt.elem != yt.elem || xt.rank != yt.rank)
          return fail("Copy dynamic operands must match elem and rank", fn_id,
                      r, oi);
        for (uint32_t d = 0; d < xt.rank && d < 4; ++d) {
          if (xt.dims[d] != kDyn && yt.dims[d] != kDyn &&
              xt.dims[d] != yt.dims[d])
            return fail("Copy dynamic fixed dimension mismatch", fn_id, r, oi);
        }
        return true;
      }
      const int64_t lx = xt.size(), ly = yt.size();
      if (lx != ly)
        return failf(fn_id, r, oi,
                     "Copy input length (%lld) != output length (%lld)", ll(lx),
                     ll(ly));
      return true;
    }
    if (op.kind == OpKind::Unary || op.kind == OpKind::Reshape) {
      const Type& xt = m.types[m.in(op, 0).v];
      const Type& yt = m.types[m.out(op, 0).v];
      const int64_t lx = xt.size(), ly = yt.size();
      if (lx != ly)
        return failf(fn_id, r, oi,
                     "%s input length (%lld) != output length (%lld)",
                     op_kind_name(op.kind), ll(lx), ll(ly));
      if (op.kind == OpKind::Unary) {
        const UnaryOp uop = static_cast<UnaryOp>(op.sub);
        if (uop < UnaryOp::Count_) {
          const Elem want = (uop == UnaryOp::INeg || uop == UnaryOp::IAbs)
                                ? Elem::I32
                            : (uop == UnaryOp::Not) ? Elem::I1
                                                    : Elem::F64;
          if (xt.elem != want || yt.elem != want)
            return failf(
                fn_id, r, oi, "Unary %s requires %s input and output",
                unary_op_name(uop),
                want == Elem::I32 ? "I32" : (want == Elem::I1 ? "I1" : "F64"));
        }
      }
      return true;
    }
    if (op.kind == OpKind::Binary || op.kind == OpKind::Cmp ||
        op.kind == OpKind::Ternary || op.kind == OpKind::Select) {
      const int n_chk =
          (op.kind == OpKind::Binary || op.kind == OpKind::Cmp) ? 2 : 3;
      const Type& yt = m.types[m.out(op, 0).v];
      const int64_t ly = yt.size();
      for (int k = 0; k < n_chk; ++k) {
        const int64_t lk = len_of(m.in(op, k));
        if (!broadcast_len_ok(lk, ly))
          return failf(fn_id, r, oi,
                       "%s operand %lld length (%lld) incompatible with "
                       "output length (%lld)",
                       op_kind_name(op.kind), ll(k), ll(lk), ll(ly));
      }
      if (op.kind == OpKind::Binary) {
        const BinaryOp bop = static_cast<BinaryOp>(op.sub);
        if (bop < BinaryOp::Count_) {
          const bool is_int = bop == BinaryOp::IAdd || bop == BinaryOp::ISub ||
                              bop == BinaryOp::IMul || bop == BinaryOp::IDiv ||
                              bop == BinaryOp::IMod ||
                              bop == BinaryOp::TripCount;
          const bool is_bool = bop == BinaryOp::And || bop == BinaryOp::Or;
          const Elem want =
              is_int ? Elem::I32 : (is_bool ? Elem::I1 : Elem::F64);
          if (m.types[m.in(op, 0).v].elem != want ||
              m.types[m.in(op, 1).v].elem != want || yt.elem != want) {
            auto ename = [](Elem e) -> const char* {
              return e == Elem::F64 ? "F64" : (e == Elem::I32 ? "I32" : "I1");
            };
            return failf(fn_id, r, oi,
                         "Binary %s requires %s operands and output "
                         "(got %s, %s -> %s)",
                         binary_op_name(bop), ename(want),
                         ename(m.types[m.in(op, 0).v].elem),
                         ename(m.types[m.in(op, 1).v].elem), ename(yt.elem));
          }
        }
      }
      return true;
    }
    if (op.kind == OpKind::Cast) {
      const Type& xt = m.types[m.in(op, 0).v];
      const Type& yt = m.types[m.out(op, 0).v];
      if (xt.size() != yt.size())
        return failf(fn_id, r, oi,
                     "Cast input length (%lld) != output length (%lld)",
                     ll(xt.size()), ll(yt.size()));
      const CastOp cop = static_cast<CastOp>(op.sub);
      if ((cop == CastOp::ToF64 && yt.elem != Elem::F64) ||
          (cop == CastOp::ToI32 && yt.elem != Elem::I32) ||
          (cop == CastOp::ToI1 && yt.elem != Elem::I1))
        return failf(fn_id, r, oi, "Cast output elem does not match %s",
                     cast_op_name(cop));
      return true;
    }
    if (op.kind == OpKind::Reduce) {
      const Type& xt = m.types[m.in(op, 0).v];
      const Type& yt = m.types[m.out(op, 0).v];
      if (yt.size() != 1)
        return fail("Reduce output must be scalar", fn_id, r, oi);
      const ReduceOp rop = static_cast<ReduceOp>(op.sub);
      if (rop == ReduceOp::LogSumExp) {
        if (xt.elem != Elem::F64 || yt.elem != Elem::F64)
          return fail("Reduce LogSumExp requires F64 input and output", fn_id,
                      r, oi);
      } else if (rop < ReduceOp::Count_) {
        if (xt.elem != yt.elem ||
            (xt.elem != Elem::F64 && xt.elem != Elem::I32))
          return failf(
              fn_id, r, oi,
              "Reduce %s requires matching F64 or I32 input and output",
              reduce_op_name(rop));
      }
      return true;
    }
    if (op.kind == OpKind::Extract) {
      const Type& xt = m.types[m.in(op, 0).v];
      if (len_of(m.out(op, 0)) != 1)
        return fail("Extract output must be scalar", fn_id, r, oi);
      if (!check_scalar_from(fn_id, r, oi, op, 1,
                             "Extract index operand %lld must be scalar", true))
        return false;
      const int n_idx = op.n_in - 1;
      return (n_idx == 1 || n_idx == xt.rank) ||
             failf(fn_id, r, oi,
                   "Extract index count (%lld) does not match rank (%lld)",
                   ll(n_idx), ll(xt.rank));
    }
    if (op.kind == OpKind::ScatterAdd) {
      const int64_t lb = len_of(m.in(op, 0)), lidx = len_of(m.in(op, 1)),
                    lv = len_of(m.in(op, 2)), ly = len_of(m.out(op, 0));
      if (lb != ly)
        return failf(fn_id, r, oi,
                     "ScatterAdd base length (%lld) != output length (%lld)",
                     ll(lb), ll(ly));
      return (lv == lidx || lv == 1) ||
             failf(fn_id, r, oi,
                   "ScatterAdd value length (%lld) incompatible with index "
                   "length (%lld)",
                   ll(lv), ll(lidx));
    }
    if (op.kind == OpKind::Broadcast)
      return len_of(m.in(op, 0)) == 1 ||
             fail("Broadcast input must be scalar", fn_id, r, oi);
    if (op.kind == OpKind::Concat) {
      const int64_t ly = len_of(m.out(op, 0));
      int64_t sum = 0;
      for (int k = 0; k < op.n_in; ++k) {
        const int64_t lk = len_of(m.in(op, k));
        if (lk < 0 || lk > std::numeric_limits<int64_t>::max() - sum)
          return fail("Concat input length overflow", fn_id, r, oi);
        sum += lk;
      }
      return sum == ly ||
             failf(fn_id, r, oi,
                   "Concat input length sum (%lld) != output length (%lld)",
                   ll(sum), ll(ly));
    }
    if (op.kind == OpKind::DotRun) {
      const int64_t la = len_of(m.in(op, 0)), lb = len_of(m.in(op, 2)),
                    n = static_cast<int64_t>(op.aux);
      if (len_of(m.in(op, 1)) != 1 || len_of(m.in(op, 3)) != 1 ||
          len_of(m.out(op, 0)) != 1)
        return fail("DotRun start indices and output must be scalar", fn_id, r,
                    oi);
      return (n >= 0 && n <= la && n <= lb) ||
             failf(fn_id, r, oi, "DotRun length (%lld) exceeds operand length",
                   ll(n));
    }
    return true;
  }

  // Validates CallKernel against its KernelSite and guards adjoint_mask shifts
  // against shift UB for input indices >= 8 (F14).
  STANLI_V_COLD bool verify_call_kernel_site(FuncId fn_id, const Function& f,
                                             RegionId r, OpId oi, const Op& op,
                                             bool compensated,
                                             bool adj_overwrite) {
    if (!check_site_and_sub(fn_id, r, oi, op, "CallKernel")) return false;
    const KernelSite& site = m.sites[op.aux];
    if (site.noexcept_call && !calls_directly(site))
      return failf(fn_id, r, oi,
                   "CallKernel site %u is noexcept_call but may throw or needs "
                   "a context field that a direct call leaves unset",
                   u(op.aux));
    const KernelCall call = static_cast<KernelCall>(op.sub);
    if (stage == IrStage::High && call != KernelCall::Forward)
      return fail("non-Forward CallKernel is illegal in stage High", fn_id, r,
                  oi);
    if (f.multi_sweep && (call == KernelCall::BackwardPop ||
                          call == KernelCall::DensityBackwardPop))
      return fail("multi_sweep function cannot use popping CallKernel", fn_id,
                  r, oi);
    auto check_stateful_lens = [&](int n_in_chk, int in_base, bool has_out,
                                   ValueId out_v, const char* in_label,
                                   const char* out_label) {
      if (site.make_state == nullptr) return true;
      for (int k = 0; k < n_in_chk && k < 6; ++k)
        if (site.in_len[static_cast<size_t>(k)] > 0 &&
            !m.types[m.in(op, in_base + k).v].is_dyn() &&
            m.types[m.in(op, in_base + k).v].size() !=
                site.in_len[static_cast<size_t>(k)])
          return failf(fn_id, r, oi, in_label, ll(k));
      return !has_out || site.out_len <= 0 || m.types[out_v.v].is_dyn() ||
             m.types[out_v.v].size() == site.out_len ||
             fail(out_label, fn_id, r, oi);
    };
    const bool is_bwd = is_backward_kernel_call(op.sub);
    bool any_dyn = false;
    for (int k = 0; k < op.n_in; ++k)
      if (m.types[m.in(op, k).v].is_dyn()) any_dyn = true;
    for (int k = 0; k < op.n_out; ++k)
      if (m.types[m.out(op, k).v].is_dyn()) any_dyn = true;
    if (any_dyn && is_dyn_solver_opcode(site.opcode)) {
      // Stateful solver kernels accept dynamic F64 rank-1 packed theta inputs
      // while keeping all outputs static.
      if (!is_bwd) {
        for (int k = 0; k < op.n_in; ++k) {
          const Type& it = m.types[m.in(op, k).v];
          if (it.is_dyn() && (it.elem != Elem::F64 || it.rank != 1))
            return fail("dynamic solver CallKernel input must be rank-1 F64",
                        fn_id, r, oi);
        }
        for (int k = 0; k < op.n_out; ++k) {
          if (m.types[m.out(op, k).v].is_dyn())
            return fail("dynamic solver CallKernel output must be static",
                        fn_id, r, oi);
        }
      } else {
        const int n_fwd_in = static_cast<int>(op.law);
        if (2 * n_fwd_in > static_cast<int>(op.n_in) ||
            (static_cast<int>(op.n_in) - 2 * n_fwd_in) % 2 != 0)
          return fail("dynamic solver backward CallKernel arity mismatch",
                      fn_id, r, oi);
        for (int k = 0; k < n_fwd_in; ++k) {
          const Type& orig_t = m.types[m.in(op, k).v];
          const Type& val_t = m.types[m.in(op, n_fwd_in + k).v];
          if (orig_t.is_dyn() != val_t.is_dyn() ||
              (orig_t.is_dyn() &&
               (orig_t.elem != Elem::F64 || orig_t.rank != 1 ||
                val_t.rank != 1 || val_t.elem != Elem::F64)))
            return fail(
                "dynamic solver backward CallKernel input pair mismatch", fn_id,
                r, oi);
        }
        const int k_out = (static_cast<int>(op.n_in) - 2 * n_fwd_in) / 2;
        for (int j = 0; j < k_out; ++j) {
          if (m.types[m.in(op, 2 * n_fwd_in + j).v].is_dyn() ||
              m.types[m.in(op, 2 * n_fwd_in + k_out + j).v].is_dyn())
            return fail(
                "dynamic solver backward CallKernel output must be static",
                fn_id, r, oi);
        }
      }
    } else if (any_dyn) {
      const DynKernelSpec* dspec = dyn_kernel_spec(site.opcode);
      if (dspec == nullptr)
        return failf(fn_id, r, oi,
                     "CallKernel opcode %s is not in dynamic whitelist",
                     opcode_name(site.opcode));
      if ((site.stateful || site.make_state != nullptr) &&
          !dspec->allow_stateful)
        return fail("stateful CallKernel is illegal with dynamic operands",
                    fn_id, r, oi);
      auto dyn_in_elem_ok = [&](int k, Elem e) -> bool {
        if (e == Elem::F64) return true;
        if (e == Elem::I32 && k >= 0 && k < 8)
          return ((dspec->allow_i32_in_mask >> k) & 1u) != 0 &&
                 ((site.adjoint_mask >> k) & 1u) == 0;
        return false;
      };
      auto dyn_out_elem_ok = [&](Elem e) -> bool {
        if (e == Elem::F64) return true;
        return e == Elem::I32 && dspec->allow_i32_out && site.adjoint_mask == 0;
      };
      auto dyn_in_layout_ok = [&](int k, const Type& t) -> bool {
        if (k >= 0 && k < 8 && ((dspec->req_matrix_leaf_mask >> k) & 1u) != 0 &&
            t.is_dyn() && t.rank >= 2 && !t.has(kMatrixLeaf))
          return false;
        return true;
      };
      auto dyn_out_layout_ok = [&](const Type& t) -> bool {
        if (dspec->out_matrix_leaf && t.is_dyn() && t.rank >= 2 &&
            !t.has(kMatrixLeaf))
          return false;
        return true;
      };
      if (!is_bwd) {
        if (op.n_out != 1)
          return fail("dynamic CallKernel requires exactly 1 output", fn_id, r,
                      oi);
        for (int k = 0; k < op.n_in; ++k) {
          const Type& it = m.types[m.in(op, k).v];
          if (!dyn_in_elem_ok(k, it.elem))
            return fail("dynamic CallKernel input element type disallowed",
                        fn_id, r, oi);
          if (!dyn_in_layout_ok(k, it))
            return fail("dynamic CallKernel matrix input requires kMatrixLeaf",
                        fn_id, r, oi);
        }
        const Type& ot = m.types[m.out(op, 0).v];
        if (!dyn_out_elem_ok(ot.elem))
          return fail("dynamic CallKernel output element type disallowed",
                      fn_id, r, oi);
        if (!dyn_out_layout_ok(ot))
          return fail("dynamic CallKernel matrix output requires kMatrixLeaf",
                      fn_id, r, oi);
      } else {
        const int n_fwd_in = static_cast<int>(op.law);
        if (2 * n_fwd_in > static_cast<int>(op.n_in) ||
            (static_cast<int>(op.n_in) - 2 * n_fwd_in) != 2)
          return fail(
              "dynamic backward CallKernel requires exactly 1 output pair",
              fn_id, r, oi);
        for (int k = 0; k < n_fwd_in; ++k) {
          const Type& orig_t = m.types[m.in(op, k).v];
          const Type& val_t = m.types[m.in(op, n_fwd_in + k).v];
          if (!dyn_in_elem_ok(k, orig_t.elem) ||
              !dyn_in_elem_ok(k, val_t.elem) || !dyn_in_layout_ok(k, orig_t) ||
              !dyn_in_layout_ok(k, val_t) ||
              !dyn_or_static_shape_compat(orig_t, val_t))
            return fail(
                "dynamic backward CallKernel input pair type/shape mismatch",
                fn_id, r, oi);
        }
        const Type& out_t = m.types[m.in(op, 2 * n_fwd_in).v];
        const Type& val_out_t = m.types[m.in(op, 2 * n_fwd_in + 1).v];
        if (!dyn_out_elem_ok(out_t.elem) || !dyn_out_elem_ok(val_out_t.elem) ||
            !dyn_out_layout_ok(out_t) || !dyn_out_layout_ok(val_out_t) ||
            !dyn_or_static_shape_compat(out_t, val_out_t))
          return fail(
              "dynamic backward CallKernel output pair type/shape mismatch",
              fn_id, r, oi);
      }
    }
    if (!is_bwd) {
      if (site.n_in != 0 && op.n_in != site.n_in)
        return failf(fn_id, r, oi, "CallKernel n_in (%lld) != site.n_in (%lld)",
                     ll(op.n_in), ll(site.n_in));
      if (!check_stateful_lens(
              op.n_in, 0, op.n_out >= 1,
              op.n_out >= 1 ? m.out(op, 0) : ValueId{},
              "CallKernel stateful input %lld length != site.in_len",
              "CallKernel stateful output 0 length != site.out_len"))
        return false;
    } else {
      const int n_fwd_in = static_cast<int>(op.law);
      if (n_fwd_in > 8)
        return failf(fn_id, r, oi,
                     "backward CallKernel forward input count (%lld) exceeds "
                     "adjoint_mask width (8)",
                     ll(n_fwd_in));
      if (2 * n_fwd_in > static_cast<int>(op.n_in) ||
          (static_cast<int>(op.n_in) - 2 * n_fwd_in) % 2 != 0)
        return fail("backward CallKernel operand count invalid", fn_id, r, oi);
      if (site.n_in != 0 && n_fwd_in != site.n_in)
        return failf(fn_id, r, oi,
                     "backward CallKernel n_fwd_in (%lld) != site.n_in (%lld)",
                     ll(n_fwd_in), ll(site.n_in));
      const int n_fwd_out = (static_cast<int>(op.n_in) - 2 * n_fwd_in) / 2;
      if (!check_stateful_lens(
              n_fwd_in, n_fwd_in, n_fwd_out >= 1,
              n_fwd_out >= 1 ? m.in(op, 2 * n_fwd_in + n_fwd_out) : ValueId{},
              "backward CallKernel stateful primal input %lld "
              "length != site.in_len",
              "backward CallKernel stateful output 0 != site.out_len"))
        return false;
      const uint8_t amask = site.adjoint_mask;
      for (int k = 0; k < n_fwd_in; ++k) {
        if (((amask >> k) & 1u) == 0) continue;
        const ValueId in_v = m.in(op, k);
        if (!has_adj_cell(f, in_v)) continue;
        const uint32_t in_c = f.val_to_adj_cell[in_v.v];
        for (int j = 0; j < n_fwd_out; ++j) {
          const ValueId out_v = m.in(op, 2 * n_fwd_in + j);
          if (has_adj_cell(f, out_v) && f.val_to_adj_cell[out_v.v] == in_c)
            return fail(
                "backward CallKernel writable input aliases output adjoint "
                "cell",
                fn_id, r, oi);
        }
      }
    }
    if (compensated) {
      if (!is_bwd)
        return fail("only backward CallKernel may carry kCompensated", fn_id, r,
                    oi);
      const int n_fwd_in = static_cast<int>(op.law);
      bool any_comp = false;
      for (int k = 0; k < n_fwd_in && k < 8; ++k)
        any_comp |= (((site.adjoint_mask >> k) & 1u) != 0 &&
                     has_comp_cell(f, m.in(op, k)));
      if (!any_comp)
        return fail(
            "kCompensated backward CallKernel has no target with valid "
            "comp_cell",
            fn_id, r, oi);
    }
    if (adj_overwrite) {
      const bool is_dens =
          op.sub == static_cast<uint16_t>(KernelCall::DensityBackwardPop) ||
          op.sub == static_cast<uint16_t>(KernelCall::DensityBackwardRead);
      if (!is_dens && site.adj_overwrite == nullptr)
        return fail("CallKernel opcode does not support kAdjOverwrite", fn_id,
                    r, oi);
      if (!verify_adj_overwrite(fn_id, f, r, oi, op, "CallKernel"))
        return false;
    }
    return true;
  }

  // Validates AdjAccum mode-specific operand counts and bounds (F15).
  STANLI_V_COLD bool verify_adj_mode(FuncId fn_id, const Function& f,
                                     RegionId r, OpId oi, const Op& op) {
    if (!check_sub_range(fn_id, r, oi, op.sub,
                         static_cast<uint32_t>(AdjMode::Count_), "AdjMode"))
      return false;
    const AdjMode mode = static_cast<AdjMode>(op.sub);
    if (stage == IrStage::Core && mode == AdjMode::ReduceRule)
      return fail("AdjMode::ReduceRule is illegal in stage Core", fn_id, r, oi);
    auto len_of = [&](int k) -> int64_t {
      return m.types[m.in(op, k).v].size();
    };
    auto bad_arity = [&](const char* expected) {
      return failf(fn_id, r, oi, "AdjAccum::%s n_in=%u, expected %s",
                   adj_mode_name(mode), u(op.n_in), expected);
    };
    switch (mode) {
      case AdjMode::Whole:
        if (op.n_in != 2) return bad_arity("2");
        if (!m.type(m.in(op, 0)).is_dyn() && !m.type(m.in(op, 1)).is_dyn() &&
            (len_of(0) < 0 || len_of(1) < 0 ||
             !(len_of(0) == len_of(1) || len_of(0) == 1 || len_of(1) == 1)))
          return fail("AdjAccum::Whole operand lengths incompatible", fn_id, r,
                      oi);
        break;
      case AdjMode::Assign:
        if (op.n_in != 2) return bad_arity("2");
        if (m.type(m.in(op, 0)).is_dyn() != m.type(m.in(op, 1)).is_dyn())
          return fail("AdjAccum::Assign cannot mix dynamic and static operands",
                      fn_id, r, oi);
        if (!m.type(m.in(op, 0)).is_dyn() &&
            (len_of(0) <= 0 || len_of(0) != len_of(1)))
          return fail("AdjAccum::Assign operand lengths mismatch", fn_id, r,
                      oi);
        break;
      case AdjMode::Index: {
        if (op.n_in < 3 || op.n_in > 6) return bad_arity("[3, 6]");
        if (len_of(1) != 1)
          return fail("AdjAccum::Index source must be scalar", fn_id, r, oi);
        if (!check_scalar_from(fn_id, r, oi, op, 2,
                               "AdjAccum::Index index operand must be scalar",
                               false))
          return false;
        const int n_idx = op.n_in - 2;
        if (n_idx != 1 && n_idx != m.types[m.in(op, 0).v].rank)
          return fail("AdjAccum::Index index count does not match dst rank",
                      fn_id, r, oi);
        break;
      }
      case AdjMode::Slice: {
        if (op.n_in != 2) return bad_arity("2");
        const int64_t ld = len_of(0), ls = len_of(1);
        if (ld < 0 || static_cast<int64_t>(op.aux) > ls ||
            ld > ls - static_cast<int64_t>(op.aux))
          return fail("AdjAccum::Slice range out of source bounds", fn_id, r,
                      oi);
        break;
      }
      case AdjMode::Scatter: {
        if (op.n_in != 3) return bad_arity("3");
        const int64_t ld = len_of(0), ls = len_of(1), lidx = len_of(2);
        if (op.law & kGatherRun) {
          if (lidx != 1 || ls > ld)
            return fail("AdjAccum::Scatter kGatherRun shape invalid", fn_id, r,
                        oi);
        } else if (ls != lidx && ls != 1) {
          return fail("AdjAccum::Scatter source length incompatible with index",
                      fn_id, r, oi);
        }
        break;
      }
      case AdjMode::GatherFrom: {
        if (op.n_in != 3) return bad_arity("3");
        const int64_t ld = len_of(0), lidx = len_of(2);
        if (ld != lidx && ld != 1)
          return fail("AdjAccum::GatherFrom dst length incompatible with index",
                      fn_id, r, oi);
        break;
      }
      case AdjMode::InsertPull: {
        if (op.n_in < 3 || op.n_in > 6) return bad_arity("[3, 6]");
        const int64_t lv = len_of(0), lxp = len_of(1);
        if (op.law & kInsertRun) {
          if (op.n_in != 3 || len_of(2) != 1 || lv < 1 || lv > lxp)
            return fail("AdjAccum::InsertPull kInsertRun shape invalid", fn_id,
                        r, oi);
        } else if (op.n_in == 3 && m.types[m.in(op, 2).v].rank >= 1) {
          const int64_t lidx = len_of(2);
          if (lv != lidx && lv != 1)
            return fail("AdjAccum::InsertPull multi-index shape invalid", fn_id,
                        r, oi);
        } else {
          if (lv != 1)
            return fail("AdjAccum::InsertPull scalar dst must have length 1",
                        fn_id, r, oi);
          if (!check_scalar_from(
                  fn_id, r, oi, op, 2,
                  "AdjAccum::InsertPull index operand must be scalar", false))
            return false;
        }
        break;
      }
      case AdjMode::Lp:
        if (op.n_in != 1) return bad_arity("1");
        if (len_of(0) <= 0)
          return fail("AdjAccum::Lp dst length must be positive", fn_id, r, oi);
        break;
      case AdjMode::SelectRoute: {
        if (op.n_in != 3) return bad_arity("3");
        const int64_t n = len_of(2);
        if (!broadcast_len_ok(len_of(1), n) || !broadcast_len_ok(len_of(0), n))
          return fail("AdjAccum::SelectRoute operand lengths incompatible",
                      fn_id, r, oi);
        break;
      }
      case AdjMode::UnaryRule: {
        if (op.n_in != 4) return bad_arity("4");
        if ((op.aux & 0xFFFFu) >= static_cast<uint32_t>(UnaryOp::Count_))
          return fail("AdjAccum::UnaryRule invalid UnaryOp", fn_id, r, oi);
        const int64_t n = len_of(3);
        if (len_of(0) < n || len_of(1) < n || len_of(2) < n)
          return fail("AdjAccum::UnaryRule operand lengths incompatible", fn_id,
                      r, oi);
        break;
      }
      case AdjMode::BinaryRule: {
        if (op.n_in != 6) return bad_arity("6");
        if ((op.aux & 0xFFFFu) >= static_cast<uint32_t>(BinaryOp::Count_))
          return fail("AdjAccum::BinaryRule invalid BinaryOp", fn_id, r, oi);
        const int64_t n = len_of(5);
        if (!broadcast_len_ok(len_of(2), n) ||
            !broadcast_len_ok(len_of(3), n) || len_of(4) != n)
          return fail("AdjAccum::BinaryRule primal lengths incompatible", fn_id,
                      r, oi);
        break;
      }
      case AdjMode::TernaryRule: {
        if (op.n_in != 8) return bad_arity("8");
        if ((op.aux & 0xFFFFu) >= static_cast<uint32_t>(TernaryOp::Count_))
          return fail("AdjAccum::TernaryRule invalid TernaryOp", fn_id, r, oi);
        const int64_t n = len_of(7);
        for (int k = 0; k < 3; ++k)
          if (!broadcast_len_ok(len_of(3 + k), n))
            return fail("AdjAccum::TernaryRule primal length incompatible",
                        fn_id, r, oi);
        break;
      }
      case AdjMode::ReduceRule:
        if (op.n_in != 4) return bad_arity("4");
        if (op.aux >= static_cast<uint32_t>(ReduceOp::Count_))
          return fail("AdjAccum::ReduceRule invalid ReduceOp", fn_id, r, oi);
        if (len_of(0) != len_of(1) || len_of(2) != 1 || len_of(3) != 1)
          return fail("AdjAccum::ReduceRule operand lengths incompatible",
                      fn_id, r, oi);
        break;
      case AdjMode::DynFillPull: {
        if (op.n_in != 2) return bad_arity("2");
        const Type& t0 = m.type(m.in(op, 0));
        const Type& t1 = m.type(m.in(op, 1));
        if (t0.rank != 0 || !t1.is_dyn() || t0.elem != t1.elem)
          return fail(
              "AdjAccum::DynFillPull requires (scalar, matching-elem dyn)",
              fn_id, r, oi);
        break;
      }
      case AdjMode::DynViewPull: {
        if (op.n_in != 4) return bad_arity("4");
        const Type& t0 = m.type(m.in(op, 0));
        const Type& t1 = m.type(m.in(op, 1));
        const Type& t2 = m.type(m.in(op, 2));
        const Type& t3 = m.type(m.in(op, 3));
        if (t0.rank < 1 || !dyn_or_static_shape_compat(t0, t1) ||
            !t2.is_dyn() || t2.rank < 1 || t2.rank > t0.rank ||
            t2.elem != t0.elem || t3.rank != 0 || t3.elem != Elem::I32)
          return fail("AdjAccum::DynViewPull operand type/rank/shape mismatch",
                      fn_id, r, oi);
        break;
      }
      case AdjMode::DynGatherPull: {
        if (op.n_in != 4) return bad_arity("4");
        const Type& t0 = m.type(m.in(op, 0));
        const Type& t1 = m.type(m.in(op, 1));
        const Type& t2 = m.type(m.in(op, 2));
        const Type& t3 = m.type(m.in(op, 3));
        if (t0.rank < 1 || !dyn_or_static_shape_compat(t0, t1) ||
            !t2.is_dyn() || t2.rank != 1 || t2.elem != t0.elem || t3.rank < 1 ||
            t3.elem != Elem::I32)
          return fail(
              "AdjAccum::DynGatherPull operand type/rank/shape mismatch", fn_id,
              r, oi);
        break;
      }
      case AdjMode::DynScatterAddPull: {
        if (op.n_in != 4) return bad_arity("4");
        const Type& t0 = m.type(m.in(op, 0));
        const Type& t1 = m.type(m.in(op, 1));
        const Type& t2 = m.type(m.in(op, 2));
        const Type& t3 = m.type(m.in(op, 3));
        if (t0.rank < 1 || !dyn_or_static_shape_compat(t0, t1) ||
            !t2.is_dyn() || t2.elem != t0.elem || t3.rank < 1 ||
            t3.elem != Elem::I32)
          return fail(
              "AdjAccum::DynScatterAddPull operand type/rank/shape mismatch",
              fn_id, r, oi);
        if (!t0.is_dyn() && !t3.is_dyn() && t0.size() != 1 &&
            t0.size() != t3.size())
          return fail(
              "AdjAccum::DynScatterAddPull static value/index length mismatch",
              fn_id, r, oi);
        break;
      }
      case AdjMode::DynScatterAssignPull: {
        if (op.n_in != 6) return bad_arity("6");
        if ((op.law & ~3u) != 0)
          return fail("AdjAccum::DynScatterAssignPull invalid law mask", fn_id,
                      r, oi);
        const Type& t0 = m.type(m.in(op, 0));
        const Type& t1 = m.type(m.in(op, 1));
        const Type& t2 = m.type(m.in(op, 2));
        const Type& t3 = m.type(m.in(op, 3));
        const Type& t4 = m.type(m.in(op, 4));
        const Type& t5 = m.type(m.in(op, 5));
        if (!t0.is_dyn() || t0.rank < 1 ||
            !dyn_or_static_shape_compat(t0, t2) ||
            !dyn_or_static_shape_compat(t0, t4) || t1.rank < 1 ||
            t1.elem != t0.elem || !dyn_or_static_shape_compat(t1, t3) ||
            t5.rank < 1 || t5.elem != Elem::I32)
          return fail(
              "AdjAccum::DynScatterAssignPull operand type/rank/shape mismatch",
              fn_id, r, oi);
        break;
      }
      case AdjMode::DynLoadPull: {
        if (op.n_in < 4 || op.n_in > static_cast<int>(3 + kMaxDynRank))
          return bad_arity("4..15");
        const Type& t0 = m.type(m.in(op, 0));
        const Type& t1 = m.type(m.in(op, 1));
        const Type& t2 = m.type(m.in(op, 2));
        if (!t0.is_dyn() || !dyn_or_static_shape_compat(t0, t1) ||
            t0.rank != op.n_in - 3 || t2.rank != 0 || t2.elem != t0.elem)
          return fail("AdjAccum::DynLoadPull base/seed type mismatch", fn_id, r,
                      oi);
        for (int k = 3; k < op.n_in; ++k)
          if (m.type(m.in(op, k)).rank != 0 ||
              m.type(m.in(op, k)).elem != Elem::I32)
            return fail("AdjAccum::DynLoadPull index must be I32 scalar", fn_id,
                        r, oi);
        break;
      }
      case AdjMode::DynStorePull: {
        if (op.n_in < 3 || op.n_in > static_cast<int>(2 + kMaxDynRank))
          return bad_arity("3..14");
        if ((op.law & ~kDynStorePullFromCell) != 0)
          return fail("AdjAccum::DynStorePull has invalid law flags", fn_id, r,
                      oi);
        const Type& t0 = m.type(m.in(op, 0));
        const Type& t1 = m.type(m.in(op, 1));
        if (t0.rank != 0 || !t1.is_dyn() || t0.elem != t1.elem ||
            t1.rank != op.n_in - 2)
          return fail("AdjAccum::DynStorePull operand type/rank mismatch",
                      fn_id, r, oi);
        if ((op.law & kDynStorePullFromCell) != 0 &&
            !has_adj_cell(f, m.in(op, 1)))
          return fail(
              "AdjAccum::DynStorePull(FromCell) requires valid operand-1 "
              "adjoint cell",
              fn_id, r, oi);
        for (int k = 2; k < op.n_in; ++k)
          if (m.type(m.in(op, k)).rank != 0 ||
              m.type(m.in(op, k)).elem != Elem::I32)
            return fail("AdjAccum::DynStorePull index must be I32 scalar",
                        fn_id, r, oi);
        break;
      }
      case AdjMode::DynSkipIdx: {
        if (op.n_in < 3 || op.n_in > static_cast<int>(2 + kMaxDynRank))
          return bad_arity("3..14");
        const Type& t0 = m.type(m.in(op, 0));
        const Type& t1 = m.type(m.in(op, 1));
        if (!t0.is_dyn() || !dyn_or_static_shape_compat(t0, t1) ||
            t0.rank != op.n_in - 2)
          return fail("AdjAccum::DynSkipIdx operand type/rank/shape mismatch",
                      fn_id, r, oi);
        for (int k = 2; k < op.n_in; ++k)
          if (m.type(m.in(op, k)).rank != 0 ||
              m.type(m.in(op, k)).elem != Elem::I32)
            return fail("AdjAccum::DynSkipIdx index must be I32 scalar", fn_id,
                        r, oi);
        break;
      }
      case AdjMode::DynZeroSlot:
        if (op.n_in < 2 || op.n_in > static_cast<int>(1 + kMaxDynRank))
          return bad_arity("2..13");
        if (!m.type(m.in(op, 0)).is_dyn() ||
            m.type(m.in(op, 0)).rank != op.n_in - 1)
          return fail("AdjAccum::DynZeroSlot base type/rank mismatch", fn_id, r,
                      oi);
        for (int k = 1; k < op.n_in; ++k)
          if (m.type(m.in(op, k)).rank != 0 ||
              m.type(m.in(op, k)).elem != Elem::I32)
            return fail("AdjAccum::DynZeroSlot index must be I32 scalar", fn_id,
                        r, oi);
        break;
      case AdjMode::DotRule: {
        if (op.n_in != 7) return bad_arity("7");
        const int64_t n = static_cast<int64_t>(op.aux);
        if (len_of(3) != 1 || len_of(5) != 1 || len_of(6) != 1)
          return fail("AdjAccum::DotRule start indices and seed must be scalar",
                      fn_id, r, oi);
        if (n < 0 || n > len_of(2) || n > len_of(4))
          return fail("AdjAccum::DotRule length exceeds operand length", fn_id,
                      r, oi);
        break;
      }
      case AdjMode::Count_:
        return fail("invalid AdjMode::Count_", fn_id, r, oi);
    }
    return true;
  }

  // First pass for a Bwd function: collect every ValueId defined inside Bwd
  // while checking region bounds and single-definition within Bwd.
  bool collect_bwd_defs(FuncId fn_id, RegionId r,
                        std::vector<uint8_t>& visited_reg,
                        std::vector<uint8_t>& bwd_defs) {
    if (!enter_region(fn_id, r, visited_reg)) return false;
    const Region& reg = m.regions[r.v];
    for (ValueId a : reg.args) {
      if (!check_type(a, fn_id, r, {})) return false;
      if (bwd_defs[a.v])
        return failf(fn_id, r, {},
                     "SSA violation: ValueId %lld defined more than once",
                     ll(a.v));
      bwd_defs[a.v] = 1;
    }
    for (OpId oi : reg.ops) {
      if (!check_op_id(fn_id, r, oi)) return false;
      const Op op = m.op(oi);
      if (!check_slice(fn_id, r, oi, op.first_out, op.n_out, m.operands.size(),
                       "op output slice out of operands bounds"))
        return false;
      for (int k = 0; k < op.n_out; ++k) {
        const ValueId y = m.out(op, k);
        if (!check_type(y, fn_id, r, oi)) return false;
        if (bwd_defs[y.v])
          return failf(fn_id, r, oi,
                       "SSA violation: ValueId %lld defined more than once",
                       ll(y.v));
        bwd_defs[y.v] = 1;
      }
      if (op.n_regions > 0) {
        if (!check_slice(fn_id, r, oi, op.first_region, op.n_regions,
                         m.regions.size(),
                         "op region slice out of regions bounds"))
          return false;
        for (int k = 0; k < op.n_regions; ++k)
          if (!collect_bwd_defs(fn_id, op.region_id(k), visited_reg, bwd_defs))
            return false;
      }
    }
    return true;
  }

  STANLI_V_COLD bool verify_yield_types(FuncId fn_id, RegionId reg, OpId op_id,
                                        const char* what, ValueId a,
                                        ValueId b) {
    if (!types_compatible(m.types[a.v], m.types[b.v])) {
      const Type& ta = m.types[a.v];
      const Type& tb = m.types[b.v];
      return failf(fn_id, reg, op_id,
                   "%s type mismatch (ValueId %u [e=%d r=%d f=0x%x dyn=%d] vs "
                   "%u [e=%d r=%d f=0x%x dyn=%d])",
                   what, u(a.v), (int)ta.elem, (int)ta.rank, (int)ta.flags,
                   (int)ta.is_dyn(), u(b.v), (int)tb.elem, (int)tb.rank,
                   (int)tb.flags, (int)tb.is_dyn());
    }
    return true;
  }

  STANLI_V_COLD bool verify_region(FuncId fn_id, const Function& f, RegionId r,
                                   bool is_body, int loop_depth,
                                   std::vector<uint8_t>& visited_reg,
                                   std::vector<uint8_t>& defined,
                                   std::vector<uint8_t>& in_scope,
                                   std::vector<uint8_t>& branch_in_scope,
                                   std::vector<ValueId>* commit_branch_defs,
                                   const std::vector<uint8_t>* bwd_defs) {
    if (!enter_region(fn_id, r, visited_reg)) return false;

    const bool is_bwd = (f.role == FunctionRole::Bwd);
    const bool is_fwdbwd = (f.role == FunctionRole::FwdBwd);
    const Region& reg = m.regions[r.v];
    struct ScopeGuard {
      std::vector<uint8_t>& in_scope;
      std::vector<uint8_t>& branch_in_scope;
      std::vector<ValueId> scope_vals;
      std::vector<ValueId> local_branch_vals;
      ~ScopeGuard() {
        for (ValueId v : scope_vals) in_scope[v.v] = 0;
        for (ValueId v : local_branch_vals) branch_in_scope[v.v] = 0;
      }
    } scope{in_scope, branch_in_scope, {}, {}};
    std::vector<ValueId>& scope_vals = scope.scope_vals;
    std::vector<ValueId>& local_branch_vals = scope.local_branch_vals;
    scope_vals.reserve(reg.args.size() + reg.ops.size());
    auto record_branch_def = [&](ValueId v) {
      if (commit_branch_defs) {
        commit_branch_defs->push_back(v);
      } else if (!branch_in_scope[v.v]) {
        branch_in_scope[v.v] = 1;
        local_branch_vals.push_back(v);
      }
    };

    for (ValueId a : reg.args) {
      if (!check_type(a, fn_id, r, {})) return false;
      if (!is_bwd && defined[a.v])
        return failf(
            fn_id, r, {},
            "SSA violation: region arg ValueId %lld defined more than once",
            ll(a.v));
      defined[a.v] = 1;
      in_scope[a.v] = 1;
      scope_vals.push_back(a);
    }

    const StageMask sm = stage_mask_of(stage);
    for (size_t pos = 0; pos < reg.ops.size(); ++pos) {
      const OpId oi = reg.ops[pos];
      if (!check_op_id(fn_id, r, oi)) return false;
      const Op op = m.op(oi);
      if (static_cast<size_t>(op.kind) >= kOpKindCount)
        return failf(fn_id, r, oi, "invalid OpKind %lld",
                     ll(static_cast<uint16_t>(op.kind)));
      if (!check_slice(fn_id, r, oi, op.first_in, op.n_in, m.operands.size(),
                       "op input slice out of operands bounds") ||
          !check_slice(fn_id, r, oi, op.first_out, op.n_out, m.operands.size(),
                       "op output slice out of operands bounds") ||
          (op.n_regions > 0 &&
           !check_slice(fn_id, r, oi, op.first_region, op.n_regions,
                        m.regions.size(),
                        "op region slice out of regions bounds")))
        return false;
      if (!op_allows_dyn_operand(op)) {
        for (int k = 0; k < op.n_in; ++k)
          if (m.operands[op.first_in + k].v < m.types.size() &&
              m.types[m.operands[op.first_in + k].v].is_dyn())
            return failf(fn_id, r, oi,
                         "non-dynamic op %s cannot consume kDyn ValueId %u",
                         op_kind_name(op.kind),
                         u(m.operands[op.first_in + k].v));
        for (int k = 0; k < op.n_out; ++k)
          if (m.operands[op.first_out + k].v < m.types.size() &&
              m.types[m.operands[op.first_out + k].v].is_dyn())
            return failf(fn_id, r, oi,
                         "non-dynamic op %s cannot produce kDyn ValueId %u",
                         op_kind_name(op.kind),
                         u(m.operands[op.first_out + k].v));
      }

      // Op table stage & arity conformance.
      const bool dyn_copy_in_core =
          stage == IrStage::Core && op.kind == OpKind::Copy && op.n_in == 1 &&
          op.n_out == 1 && m.in(op, 0).valid() &&
          m.in(op, 0).v < m.types.size() && m.out(op, 0).valid() &&
          m.out(op, 0).v < m.types.size() &&
          (m.types[m.in(op, 0).v].is_dyn() || m.types[m.out(op, 0).v].is_dyn());
      if (!op_legal_in(op.kind, sm) && !dyn_copy_in_core)
        return failf(fn_id, r, oi, "op %s is illegal in stage %s",
                     op_kind_name(op.kind), ir_stage_name(stage));
      const OpTraits& tr = op_traits(op.kind);
      auto check_arity = [&](const char* what, int n, int lo, int hi) {
        return (n >= lo && (hi < 0 || n <= hi)) ||
               failf(fn_id, r, oi, "op %s has %s=%lld outside [%lld, %lld]",
                     op_kind_name(op.kind), what, ll(n), ll(lo), ll(hi));
      };
      if (!check_arity("n_in", op.n_in, tr.min_in, tr.max_in) ||
          !check_arity("n_out", op.n_out, tr.min_out, tr.max_out))
        return false;
      if (static_cast<int>(op.n_regions) != tr.regions)
        return failf(fn_id, r, oi, "op %s has n_regions=%lld, expected %lld",
                     op_kind_name(op.kind), ll(op.n_regions), ll(tr.regions));

      // Check all input ValueIds and SSA lexical dominance.
      for (int k = 0; k < op.n_in; ++k) {
        const ValueId v = m.in(op, k);
        if (!check_type(v, fn_id, r, oi)) return false;
        if (is_bwd) {
          if ((*bwd_defs)[v.v]) {
            if (!in_scope[v.v])
              return failf(fn_id, r, oi,
                           "SSA dominance violation in Bwd: ValueId %lld used "
                           "out of scope",
                           ll(v.v));
          } else if (!non_bwd_defs[v.v] && !has_adj_cell(f, v)) {
            return failf(fn_id, r, oi,
                         "undefined ValueId %lld referenced in Bwd", ll(v.v));
          }
        } else if (is_fwdbwd && is_cell_operand(op, k)) {
          const bool needs_cell =
              op.kind == OpKind::AdjZero || op.kind == OpKind::AdjRead ||
              (op.kind == OpKind::AdjAccum &&
               (adj_writes(op, k) ||
                (static_cast<AdjMode>(op.sub) == AdjMode::InsertPull &&
                 k == 1) ||
                (static_cast<AdjMode>(op.sub) == AdjMode::DynStorePull &&
                 (op.law & kDynStorePullFromCell) != 0 && k == 1)));
          if (needs_cell) {
            if (!has_adj_cell(f, v))
              return failf(
                  fn_id, r, oi,
                  "FwdBwd cell operand ValueId %lld has no valid adjoint cell",
                  ll(v.v));
          } else if (!defined[v.v] && !has_adj_cell(f, v)) {
            return failf(fn_id, r, oi,
                         "FwdBwd cell placeholder ValueId %lld not defined",
                         ll(v.v));
          }
        } else if (is_fwdbwd && is_unused_primal_operand(m, op, k)) {
          if (!defined[v.v])
            return failf(
                fn_id, r, oi,
                "FwdBwd unread primal placeholder ValueId %lld not defined",
                ll(v.v));
        } else if (is_fwdbwd) {
          // Live value operands in FwdBwd must be lexically in scope, or
          // defined earlier in a sibling forward If branch within the same
          // enclosing scope (read by the matching reverse If branch).
          if (!in_scope[v.v] && !branch_in_scope[v.v])
            return failf(fn_id, r, oi,
                         "SSA dominance violation in FwdBwd: ValueId %lld used "
                         "before definition or out of scope",
                         ll(v.v));
        } else if (!in_scope[v.v]) {
          return failf(fn_id, r, oi,
                       "SSA dominance violation: ValueId %u used before "
                       "definition or out of lexical scope",
                       u(v.v));
        }
      }

      // Check all output ValueId bounds & types before op-specific rules.
      for (int k = 0; k < op.n_out; ++k)
        if (!check_type(m.out(op, k), fn_id, r, oi)) return false;

      // Op-specific invariants (exhaustive switch for -Werror=switch-enum).
      const bool compensated = (op.flags & kCompensated) != 0;
      const bool adj_overwrite = (op.flags & kAdjOverwrite) != 0;
      const bool keep_unread = (op.flags & kKeepUnread) != 0;
      if (compensated && !op_allows_compensated(op.kind))
        return failf(fn_id, r, oi, "%s cannot carry kCompensated",
                     op_kind_name(op.kind));
      if (adj_overwrite && compensated)
        return fail("op cannot carry both kAdjOverwrite and kCompensated",
                    fn_id, r, oi);
      if (adj_overwrite && op.kind != OpKind::AdjAccum &&
          !(op.kind == OpKind::CallKernel && is_backward_kernel_call(op.sub)))
        return failf(fn_id, r, oi, "%s cannot carry kAdjOverwrite",
                     op_kind_name(op.kind));
      if (keep_unread && (op.n_out == 0 || op.kind == OpKind::Yield ||
                          op.kind == OpKind::For || op.kind == OpKind::While ||
                          op.kind == OpKind::If || op.kind == OpKind::Const ||
                          op.kind == OpKind::Arg || op.kind == OpKind::Rng ||
                          op.kind == OpKind::AdjRead))
        return failf(fn_id, r, oi,
                     "%s cannot carry kKeepUnread (requires non-control "
                     "value-producing op)",
                     op_kind_name(op.kind));
      if (!verify_op_types(fn_id, r, oi, op)) return false;
      switch (op.kind) {
        case OpKind::Const: {
          const ValueId y = m.out(op, 0);
          const Type& t = m.types[y.v];
          const int64_t sz = t.size();
          if (sz < 0 || static_cast<size_t>(op.aux) + static_cast<size_t>(sz) >
                            m.pool.size())
            return failf(
                fn_id, r, oi,
                "Const pool range [%lld, %lld) out of pool bounds (%lld)",
                ll(op.aux), ll(static_cast<size_t>(op.aux) + size_t(sz)),
                ll(m.pool.size()));
          if (t.elem == Elem::I32) {
            for (int64_t k = 0; k < sz; ++k) {
              const double x = m.pool[op.aux + static_cast<size_t>(k)];
              if (!narrow<int32_t>(x).has_value())
                return failf(
                    fn_id, r, oi,
                    "I32 Const element %lld is not a finite int32 value (%g)",
                    ll(k), x);
            }
          } else if (t.elem == Elem::I1) {
            for (int64_t k = 0; k < sz; ++k) {
              const double x = m.pool[op.aux + static_cast<size_t>(k)];
              if (!(x == 0.0 || x == 1.0))
                return failf(fn_id, r, oi,
                             "I1 Const element %lld is not 0.0 or 1.0 (%g)",
                             ll(k), x);
            }
          }
          break;
        }
        case OpKind::Unary:
        case OpKind::Binary:
        case OpKind::Ternary:
        case OpKind::Cmp:
        case OpKind::Reduce:
        case OpKind::Cast: {
          static constexpr struct {
            OpKind kind;
            uint32_t limit;
            const char* name;
          } kSubs[] = {
              {OpKind::Unary, static_cast<uint32_t>(UnaryOp::Count_),
               "UnaryOp"},
              {OpKind::Binary, static_cast<uint32_t>(BinaryOp::Count_),
               "BinaryOp"},
              {OpKind::Ternary, static_cast<uint32_t>(TernaryOp::Count_),
               "TernaryOp"},
              {OpKind::Cmp, static_cast<uint32_t>(CmpOp::Count_), "CmpOp"},
              {OpKind::Reduce, static_cast<uint32_t>(ReduceOp::Count_),
               "ReduceOp"},
              {OpKind::Cast, static_cast<uint32_t>(CastOp::Count_), "CastOp"}};
          for (const auto& s : kSubs)
            if (op.kind == s.kind &&
                !check_sub_range(fn_id, r, oi, op.sub, s.limit, s.name))
              return false;
          break;
        }
        case OpKind::CallKernel:
          if (!verify_call_kernel_site(fn_id, f, r, oi, op, compensated,
                                       adj_overwrite))
            return false;
          break;
        case OpKind::Rng:
          if (!check_site_and_sub(fn_id, r, oi, op, "Rng")) return false;
          break;
        case OpKind::Reject:
        case OpKind::FatalError:
        case OpKind::Print:
          if (op.aux >= m.messages.size())
            return failf(fn_id, r, oi,
                         "%s message index %lld out of bounds (messages=%lld)",
                         op_kind_name(op.kind), ll(op.aux),
                         ll(m.messages.size()));
          break;
        case OpKind::CheckIndex: {
          if (op.sub != 0 &&
              static_cast<size_t>(op.sub - 1) >= m.messages.size())
            return failf(
                fn_id, r, oi,
                "CheckIndex message index %lld out of bounds (messages=%lld)",
                ll(op.sub - 1), ll(m.messages.size()));
          if (m.types[m.in(op, 0).v].size() != 1)
            return fail("CheckIndex input must be scalar", fn_id, r, oi);
          const Type& out_t = m.types[m.out(op, 0).v];
          if (out_t.size() != 1 || out_t.elem != Elem::I32)
            return fail("CheckIndex output must be scalar I32", fn_id, r, oi);
          break;
        }
        case OpKind::Yield:
          if (is_body)
            return fail("Yield is not allowed in function body region", fn_id,
                        r, oi);
          if (pos + 1 != reg.ops.size())
            return fail("Yield must be the last op in its region", fn_id, r,
                        oi);
          break;
        case OpKind::For: {
          const RegionId r0 = op.region_id(0);
          if (!verify_region(fn_id, f, r0, false, loop_depth + 1, visited_reg,
                             defined, in_scope, branch_in_scope, nullptr,
                             bwd_defs))
            return false;
          const Region& body = m.regions[r0.v];
          if (!ends_with_yield(body))
            return fail("For body region must end with Yield", fn_id, r0, oi);
          const Op y = m.op(body.ops.back());
          if ((op.law & kForChunkReduce) != 0) {
            if ((op.law & kForBlock) == 0 || (op.law & kForReverse) != 0 ||
                (op.law & kLoopPushTrip) != 0 || op.n_out != 0)
              return fail(
                  "kForChunkReduce requires forward kForBlock For without "
                  "kLoopPushTrip or carried outputs",
                  fn_id, r, oi);
            if (!cur_fn_consts) cur_fn_consts = collect_fn_consts(m, f);
            if (!plan_block_loop(m, f, r0.v, nullptr, &*cur_fn_consts))
              return fail(
                  "kForChunkReduce requires a block-planner-eligible For body",
                  fn_id, r, oi);
          }
          if ((op.law & kForRowPanel) != 0 &&
              ((op.law & (kForReverse | kLoopPushTrip | kForBlock |
                          kForChunkReduce)) != 0 ||
               op.n_out != 0 || op.n_regions != 1))
            return fail(
                "kForRowPanel requires forward For with n_out=0, n_regions=1, "
                "and no kForReverse/kLoopPushTrip/kForBlock/kForChunkReduce",
                fn_id, r, oi);
          if ((op.law & kForReverse) != 0) {
            if (stage == IrStage::High)
              return fail("kForReverse For is illegal in stage High", fn_id, r,
                          oi);
            if (op.n_in != 1 || op.n_out != 0)
              return fail("kForReverse For must have n_in=1, n_out=0", fn_id, r,
                          oi);
            if (!body.args.empty())
              return fail("kForReverse For body must have 0 args", fn_id, r0,
                          oi);
            if (y.n_in != 0)
              return fail("kForReverse For Yield must have 0 operands", fn_id,
                          r0, body.ops.back());
            if ((op.law & kForBlock) != 0 && op.aux != 0 &&
                op.aux - 1 >= m.regions.size())
              return fail(
                  "kForReverse kForBlock forward body RegionId out of range",
                  fn_id, r, oi);
          } else {
            if (op.n_in < 2)
              return fail("forward For must have n_in >= 2 (lo, hi)", fn_id, r,
                          oi);
            const int n_carry = static_cast<int>(op.n_in) - 2;
            if (static_cast<int>(op.n_out) != n_carry)
              return failf(fn_id, r, oi,
                           "For n_out (%lld) must equal n_in - 2 (%lld)",
                           ll(op.n_out), ll(n_carry));
            if (body.args.size() != static_cast<size_t>(1 + n_carry))
              return failf(
                  fn_id, r0, oi,
                  "For body arg count (%lld) must equal 1 + n_carry (%lld)",
                  ll(body.args.size()), ll(1 + n_carry));
            if (m.types[body.args[0].v].elem != Elem::I32 ||
                m.types[body.args[0].v].size() != 1)
              return fail("For induction variable must be scalar I32", fn_id,
                          r0, oi);
            if (static_cast<int>(y.n_in) != n_carry)
              return failf(fn_id, r0, body.ops.back(),
                           "For Yield arity (%lld) must equal n_carry (%lld)",
                           ll(y.n_in), ll(n_carry));
            for (int k = 0; k < n_carry; ++k) {
              const ValueId init_v = m.in(op, 2 + k);
              const ValueId arg_v = body.args[static_cast<size_t>(1 + k)];
              const ValueId yld_v = m.in(y, k);
              const ValueId out_v = m.out(op, k);
              if (!verify_yield_types(fn_id, r0, oi, "For init/arg", init_v,
                                      arg_v) ||
                  !verify_yield_types(fn_id, r0, body.ops.back(),
                                      "For yield/out", yld_v, out_v) ||
                  !verify_yield_types(fn_id, r, oi, "For init/out", init_v,
                                      out_v))
                return false;
            }
          }
          if ((op.law & kForBlock) != 0) {
            if ((op.law & kForReverse) == 0 &&
                (op.n_out != 0 || body.args.size() != 1))
              return fail(
                  "forward kForBlock For must have n_out=0 and a single iv "
                  "region arg",
                  fn_id, r, oi);
            if (!walk_subtree_ops(r0, [&](RegionId cur, OpId boi,
                                          const Op& bop) {
                  if (is_loop_op(bop.kind))
                    return fail("kForBlock For body cannot contain nested loop",
                                fn_id, cur, boi);
                  if (bop.kind == OpKind::Print || bop.kind == OpKind::Rng ||
                      bop.kind == OpKind::FatalError)
                    return fail(
                        "kForBlock For body cannot contain Print, Rng, or "
                        "FatalError",
                        fn_id, cur, boi);
                  if (bop.kind == OpKind::CallKernel &&
                      bop.aux < m.sites.size() &&
                      (m.sites[bop.aux].stateful ||
                       m.sites[bop.aux].make_state != nullptr))
                    return fail(
                        "kForBlock For body cannot contain stateful CallKernel",
                        fn_id, cur, boi);
                  if (bop.kind == OpKind::AdjZero &&
                      ((bop.law & kAdjZeroPrefix) != 0 ||
                       (bop.n_in >= 1 && m.types[m.in(bop, 0).v].size() != 1)))
                    return fail(
                        "kForBlock For body AdjZero must target scalar cell "
                        "only",
                        fn_id, cur, boi);
                  for (int k = 0; k < bop.n_out; ++k)
                    if (m.types[m.out(bop, k).v].size() != 1)
                      return fail(
                          "kForBlock For body ops must produce scalar outputs "
                          "only",
                          fn_id, cur, boi);
                  return true;
                }))
              return false;
          }
          break;
        }
        case OpKind::While: {
          const RegionId rb_id = op.region_id(0);
          const RegionId ra_id = op.region_id(1);
          if (!verify_region(fn_id, f, rb_id, false, loop_depth + 1,
                             visited_reg, defined, in_scope, branch_in_scope,
                             nullptr, bwd_defs) ||
              !verify_region(fn_id, f, ra_id, false, loop_depth + 1,
                             visited_reg, defined, in_scope, branch_in_scope,
                             nullptr, bwd_defs))
            return false;
          const Region& rb = m.regions[rb_id.v];
          const Region& ra = m.regions[ra_id.v];
          if (!ends_with_yield(rb))
            return fail("While before region must end with Yield", fn_id, rb_id,
                        oi);
          if (!ends_with_yield(ra))
            return fail("While after region must end with Yield", fn_id, ra_id,
                        oi);
          const Op yb = m.op(rb.ops.back());
          const Op ya = m.op(ra.ops.back());
          if (rb.args.size() != op.n_in)
            return fail("While before region arg count mismatch", fn_id, rb_id,
                        oi);
          if (yb.n_in != static_cast<uint16_t>(1 + op.n_out))
            return fail("While before Yield arity mismatch", fn_id, rb_id,
                        rb.ops.back());
          if (m.types[m.in(yb, 0).v].size() != 1)
            return fail("While condition must be scalar", fn_id, rb_id,
                        rb.ops.back());
          if (ra.args.size() != op.n_out)
            return fail("While after region arg count mismatch", fn_id, ra_id,
                        oi);
          if (ya.n_in != op.n_in)
            return fail("While after Yield arity mismatch", fn_id, ra_id,
                        ra.ops.back());
          for (int k = 0; k < op.n_in; ++k)
            if (!verify_yield_types(fn_id, rb_id, oi, "While init/before-arg",
                                    m.in(op, k),
                                    rb.args[static_cast<size_t>(k)]) ||
                !verify_yield_types(fn_id, ra_id, ra.ops.back(),
                                    "While after-yield/before-arg", m.in(ya, k),
                                    rb.args[static_cast<size_t>(k)]))
              return false;
          for (int j = 0; j < op.n_out; ++j)
            if (!verify_yield_types(fn_id, rb_id, rb.ops.back(),
                                    "While before-yield/out", m.in(yb, 1 + j),
                                    m.out(op, j)) ||
                !verify_yield_types(fn_id, ra_id, oi, "While after-arg/out",
                                    ra.args[static_cast<size_t>(j)],
                                    m.out(op, j)))
              return false;
          break;
        }
        case OpKind::If: {
          if (m.types[m.in(op, 0).v].size() != 1)
            return fail("If condition must be scalar", fn_id, r, oi);
          std::vector<ValueId> branch_defs;
          for (int br = 0; br < 2; ++br) {
            const RegionId br_id = op.region_id(br);
            if (!verify_region(fn_id, f, br_id, false, loop_depth, visited_reg,
                               defined, in_scope, branch_in_scope, &branch_defs,
                               bwd_defs))
              return false;
            const Region& br_reg = m.regions[br_id.v];
            if (!br_reg.args.empty())
              return fail("If branch region must have 0 args", fn_id, br_id,
                          oi);
            if (!ends_with_yield(br_reg))
              return fail("If branch region must end with Yield", fn_id, br_id,
                          oi);
            const Op y = m.op(br_reg.ops.back());
            if (y.n_in != op.n_out)
              return failf(
                  fn_id, br_id, br_reg.ops.back(),
                  "If branch Yield arity (%lld) must equal If n_out (%lld)",
                  ll(y.n_in), ll(op.n_out));
            for (int k = 0; k < op.n_out; ++k)
              if (!verify_yield_types(fn_id, br_id, br_reg.ops.back(),
                                      "If branch yield/out", m.in(y, k),
                                      m.out(op, k)))
                return false;
          }
          for (ValueId bv : branch_defs) record_branch_def(bv);
          break;
        }
        case OpKind::TapePopF64:
        case OpKind::TapePopBit:
        case OpKind::TapePopTrip:
          if (f.multi_sweep)
            return failf(fn_id, r, oi,
                         "multi_sweep function cannot use %s (must use "
                         "TapeRead*)",
                         op_kind_name(op.kind));
          break;
        case OpKind::AdjZero:
          if (op.law & kAdjZeroPrefix) {
            if (op.n_in != 0 || (op.law & kInsertRun) != 0 ||
                static_cast<int64_t>(op.aux) > f.n_adj)
              return fail("malformed kAdjZeroPrefix AdjZero", fn_id, r, oi);
            break;
          }
          if (op.n_in < 1 || !has_adj_cell(f, m.in(op, 0)))
            return fail("AdjZero operand 0 has no valid adjoint cell", fn_id, r,
                        oi);
          if (m.type(m.in(op, 0)).is_dyn() &&
              (op.n_in != 1 || (op.law & (kAdjZeroRange | kInsertRun)) != 0))
            return fail(
                "partial/indexed/range AdjZero is illegal on dynamic cell",
                fn_id, r, oi);
          if (op.law & kAdjZeroRange) {
            if (op.n_in != 3 || (op.law & kInsertRun) != 0 ||
                m.type(m.in(op, 1)).size() != 1 ||
                m.type(m.in(op, 2)).size() != 1)
              return fail("malformed kAdjZeroRange AdjZero", fn_id, r, oi);
            break;
          }
          if ((op.law & kInsertRun) &&
              (op.n_in != 2 || m.type(m.in(op, 1)).size() != 1 || op.aux == 0 ||
               (int64_t)op.aux > m.type(m.in(op, 0)).size()))
            return fail("malformed kInsertRun AdjZero", fn_id, r, oi);
          break;
        case OpKind::AdjRead:
          if (op.n_in < 1 || !has_adj_cell(f, m.in(op, 0)))
            return fail("AdjRead operand 0 has no valid adjoint cell", fn_id, r,
                        oi);
          if (m.type(m.in(op, 0)).is_dyn()) {
            const Type& at = m.type(m.in(op, 0));
            if (op.n_in != 1 || op.n_out != 1 ||
                !m.type(m.out(op, 0)).is_dyn() ||
                m.type(m.out(op, 0)).rank != at.rank ||
                m.type(m.out(op, 0)).elem != at.elem)
              return fail(
                  "dynamic AdjRead requires n_in=1 and matching dynamic output",
                  fn_id, r, oi);
          }
          break;
        case OpKind::AdjAccum: {
          if (!verify_adj_mode(fn_id, f, r, oi, op)) return false;
          bool any_comp = false;
          for (int k = 0; k < op.n_in; ++k) {
            if (!adj_writes(op, k)) continue;
            const ValueId target = m.in(op, k);
            if (!has_adj_cell(f, target))
              return failf(
                  fn_id, r, oi,
                  "AdjAccum written operand %lld has no valid adjoint cell",
                  ll(k));
            any_comp |= has_comp_cell(f, target);
          }
          if (compensated && !any_comp)
            return fail(
                "kCompensated AdjAccum has no target with valid comp_cell",
                fn_id, r, oi);
          if (adj_overwrite) {
            if (!adj_accum_supports_overwrite(op))
              return fail("AdjAccum mode does not support kAdjOverwrite", fn_id,
                          r, oi);
            if (!verify_adj_overwrite(fn_id, f, r, oi, op, "AdjAccum"))
              return false;
          }
          break;
        }
        case OpKind::TargetAdd:
          // kCompensated is legal on TargetAdd (uses IrFrame::lp_comp).
          break;
        case OpKind::Insert:
          if ((op.law & kInsertSkipBase) &&
              (op.n_in != 3 || (op.law & (kInsertRun | kInsertSaveOld)) != 0 ||
               m.type(m.in(op, 0)).size() < 1))
            return fail("malformed kInsertSkipBase Insert", fn_id, r, oi);
          if ((op.law & kInsertRun) &&
              (op.n_in != 3 || m.type(m.in(op, 1)).size() != 1 ||
               m.type(m.in(op, 2)).size() < 1 ||
               m.type(m.in(op, 2)).size() > m.type(m.in(op, 0)).size()))
            return fail("malformed kInsertRun Insert", fn_id, r, oi);
          break;
        case OpKind::Gather:
          if (!(op.law & kGatherRun) && op.n_in == 2 && op.n_out == 1 &&
              m.type(m.in(op, 1)).size() != m.type(m.out(op, 0)).size())
            return fail("Gather index length does not match output length",
                        fn_id, r, oi);
          break;
        case OpKind::Arg:
        case OpKind::Select:
        case OpKind::Extract:
        case OpKind::ScatterAdd:
        case OpKind::Broadcast:
        case OpKind::Reshape:
        case OpKind::Concat:
        case OpKind::Copy:
        case OpKind::DotRun:
        case OpKind::TapePushF64:
        case OpKind::TapePushBit:
        case OpKind::TapePushTrip:
        case OpKind::TapeReadF64:
        case OpKind::TapeReadBit:
        case OpKind::TapeReadTrip:
          break;
        case OpKind::DynAlloc: {
          if (op.law < 1 || op.law > kMaxDynRank)
            return fail("DynAlloc rank (law) must be in 1..12", fn_id, r, oi);
          if (op.aux > static_cast<uint32_t>(DynInitKind::ScalarFill))
            return fail("DynAlloc invalid DynInitKind (aux)", fn_id, r, oi);
          const auto init = static_cast<DynInitKind>(op.aux);
          const int want_in =
              op.law + (init == DynInitKind::ScalarFill ? 1 : 0);
          if (op.n_in != want_in || op.n_out != 1)
            return fail("DynAlloc operand count mismatch", fn_id, r, oi);
          for (int k = 0; k < static_cast<int>(op.law); ++k) {
            const Type& dt = m.type(m.in(op, k));
            if (dt.rank != 0 || dt.elem != Elem::I32)
              return fail("DynAlloc dim operand must be I32 scalar", fn_id, r,
                          oi);
          }
          const Type& ot = m.type(m.out(op, 0));
          if (!ot.is_dyn() || ot.rank != op.law)
            return fail("DynAlloc output must be dynamic with rank == law",
                        fn_id, r, oi);
          if (init == DynInitKind::SentinelNaN && ot.elem != Elem::F64)
            return fail("DynAlloc SentinelNaN requires F64 output", fn_id, r,
                        oi);
          if (init == DynInitKind::SentinelIntMin && ot.elem != Elem::I32)
            return fail("DynAlloc SentinelIntMin requires I32 output", fn_id, r,
                        oi);
          if (init == DynInitKind::ScalarFill &&
              m.type(m.in(op, op.law)).rank != 0)
            return fail("DynAlloc ScalarFill value must be scalar", fn_id, r,
                        oi);
          break;
        }
        case OpKind::DynView: {
          if ((op.n_in != 3 &&
               (op.n_in < 5 || op.n_in > static_cast<int>(3 + kMaxDynRank))) ||
              op.n_out != 1)
            return fail("DynView requires 3 or 5..15 inputs and 1 output",
                        fn_id, r, oi);
          if (m.type(m.in(op, 0)).rank < 1)
            return fail("DynView base must be a container (rank >= 1)", fn_id,
                        r, oi);
          for (int k = 1; k < op.n_in; ++k) {
            const Type& it = m.type(m.in(op, k));
            if (it.rank != 0 || it.elem != Elem::I32)
              return fail("DynView offset/extent must be I32 scalar", fn_id, r,
                          oi);
          }
          const Type& bt = m.type(m.in(op, 0));
          const Type& ot = m.type(m.out(op, 0));
          const uint8_t want_rank =
              op.n_in == 3 ? uint8_t{1} : static_cast<uint8_t>(op.n_in - 3);
          if (bt.rank < want_rank || !ot.is_dyn() || ot.rank != want_rank ||
              ot.elem != bt.elem)
            return fail(
                "DynView output must be dynamic with matching rank and elem",
                fn_id, r, oi);
          break;
        }
        case OpKind::DynDim: {
          if (op.n_in != 1 || op.n_out != 1)
            return fail("DynDim requires 1 input and 1 output", fn_id, r, oi);
          const Type& bt = m.type(m.in(op, 0));
          if (bt.rank < 1 || op.aux >= bt.rank)
            return fail("DynDim axis (aux) out of range", fn_id, r, oi);
          const Type& ot = m.type(m.out(op, 0));
          if (ot.rank != 0 || ot.elem != Elem::I32)
            return fail("DynDim output must be I32 scalar", fn_id, r, oi);
          break;
        }
        case OpKind::DynLoad: {
          if (op.n_in < 2 || op.n_in > static_cast<int>(1 + kMaxDynRank) ||
              op.n_out != 1)
            return fail("DynLoad operand count invalid", fn_id, r, oi);
          const Type& bt = m.type(m.in(op, 0));
          if (!bt.is_dyn() || bt.rank != op.n_in - 1)
            return fail("DynLoad requires dynamic base with rank == n_in - 1",
                        fn_id, r, oi);
          for (int k = 1; k < op.n_in; ++k) {
            const Type& it = m.type(m.in(op, k));
            if (it.rank != 0 || it.elem != Elem::I32)
              return fail("DynLoad index must be I32 scalar", fn_id, r, oi);
          }
          const Type& ot = m.type(m.out(op, 0));
          if (ot.rank != 0 || ot.elem != bt.elem)
            return fail("DynLoad output must be scalar matching base elem",
                        fn_id, r, oi);
          break;
        }
        case OpKind::DynStore: {
          if (op.n_in < 3 || op.n_in > static_cast<int>(2 + kMaxDynRank) ||
              op.n_out != 1)
            return fail("DynStore operand count invalid", fn_id, r, oi);
          const Type& bt = m.type(m.in(op, 0));
          if (!bt.is_dyn() || bt.rank != op.n_in - 2)
            return fail("DynStore requires dynamic base with rank == n_in - 2",
                        fn_id, r, oi);
          for (int k = 1; k + 1 < op.n_in; ++k) {
            const Type& it = m.type(m.in(op, k));
            if (it.rank != 0 || it.elem != Elem::I32)
              return fail("DynStore index must be I32 scalar", fn_id, r, oi);
          }
          if ((op.law & ~(kDynStoreInPlace | kDynStoreSaveOld)) != 0)
            return fail("DynStore has invalid law flags", fn_id, r, oi);
          if ((op.law & kDynStoreSaveOld) != 0 &&
              (stage == IrStage::High || f.multi_sweep))
            return fail("kDynStoreSaveOld is illegal in High or multi_sweep",
                        fn_id, r, oi);
          if ((op.law & kDynStoreInPlace) != 0 &&
              (stage == IrStage::High || f.multi_sweep))
            return fail("kDynStoreInPlace is illegal in High or multi_sweep",
                        fn_id, r, oi);
          if ((op.law & kDynStoreSaveOld) != 0 &&
              (op.law & kDynStoreInPlace) == 0)
            return fail("kDynStoreSaveOld requires kDynStoreInPlace", fn_id, r,
                        oi);
          if ((op.law & kDynStoreInPlace) != 0 &&
              (op.law & kDynStoreSaveOld) == 0 && f.role != FunctionRole::Bwd &&
              f.role != FunctionRole::FwdBwd)
            return fail(
                "forward kDynStoreInPlace without kDynStoreSaveOld is illegal",
                fn_id, r, oi);
          const Type& vt = m.type(m.in(op, op.n_in - 1));
          if (vt.rank != 0 || vt.elem != bt.elem)
            return fail("DynStore value must be scalar matching base elem",
                        fn_id, r, oi);
          const Type& ot = m.type(m.out(op, 0));
          if (!ot.is_dyn() || ot.rank != bt.rank || ot.elem != bt.elem ||
              ot.has(kMatrixLeaf) != bt.has(kMatrixLeaf))
            return fail(
                "DynStore output must match base dynamic rank, elem, and "
                "kMatrixLeaf",
                fn_id, r, oi);
          break;
        }
        case OpKind::DynGather: {
          if (op.n_in != 2 || op.n_out != 1)
            return fail("DynGather requires 2 inputs and 1 output", fn_id, r,
                        oi);
          const Type& bt = m.type(m.in(op, 0));
          const Type& it = m.type(m.in(op, 1));
          if (bt.rank < 1 || it.rank < 1 || it.elem != Elem::I32)
            return fail("DynGather needs container base and I32 vector indices",
                        fn_id, r, oi);
          const Type& ot = m.type(m.out(op, 0));
          if (!ot.is_dyn() || ot.rank != 1 || ot.elem != bt.elem)
            return fail(
                "DynGather output must be dynamic rank-1 matching base elem",
                fn_id, r, oi);
          break;
        }
        case OpKind::DynScatterAdd:
        case OpKind::DynScatterAssign: {
          if (op.n_in != 3 || op.n_out != 1)
            return fail("DynScatter needs 3 inputs and 1 output", fn_id, r, oi);
          const Type& bt = m.type(m.in(op, 0));
          const Type& ot = m.type(m.out(op, 0));
          const Type& it = m.type(m.in(op, 1));
          const Type& vt = m.type(m.in(op, 2));
          if (!bt.is_dyn() || !ot.is_dyn() || bt.rank != ot.rank ||
              bt.elem != ot.elem || bt.has(kMatrixLeaf) != ot.has(kMatrixLeaf))
            return fail("DynScatter base/out must be matching dynamic types",
                        fn_id, r, oi);
          if (it.rank < 1 || it.elem != Elem::I32)
            return fail("DynScatter index operand must be I32 vector", fn_id, r,
                        oi);
          if (vt.rank < 1 || vt.elem != bt.elem)
            return fail(
                "DynScatter values must be container matching base elem", fn_id,
                r, oi);
          break;
        }
        case OpKind::DynMaterialize: {
          if (op.n_in != 1 || op.n_out != 1)
            return fail("DynMaterialize requires 1 input and 1 output", fn_id,
                        r, oi);
          if ((op.law & ~kDynMaterializeBorrow) != 0)
            return fail("DynMaterialize has unknown law bits", fn_id, r, oi);
          const Type& st = m.type(m.in(op, 0));
          const Type& dt = m.type(m.out(op, 0));
          if (st.is_dyn() || st.rank < 1 || !dt.is_dyn() ||
              dt.rank != st.rank || dt.elem != st.elem)
            return fail(
                "DynMaterialize requires static->dynamic same rank and elem",
                fn_id, r, oi);
          break;
        }
        case OpKind::DynNarrowToStatic: {
          if (op.n_in != 1 || op.n_out != 1)
            return fail("DynNarrowToStatic requires 1 input and 1 output",
                        fn_id, r, oi);
          const Type& st = m.type(m.in(op, 0));
          const Type& dt = m.type(m.out(op, 0));
          if (!st.is_dyn() || dt.is_dyn() || dt.rank < 1 ||
              dt.rank != st.rank || dt.elem != st.elem)
            return fail(
                "DynNarrowToStatic requires dynamic->static same rank and elem",
                fn_id, r, oi);
          break;
        }
        case OpKind::CallUdf: {
          if (op.sub == static_cast<uint16_t>(CallUdfMode::ReadTarget)) {
            if (op.n_in != 0 || op.n_out != 1 || op.aux != 0 || op.law != 0)
              return fail(
                  "CallUdf ReadTarget requires 0 in, 1 out, aux=0, law=0",
                  fn_id, r, oi);
            const Type& ot = m.type(m.out(op, 0));
            if (ot.is_dyn() || ot.rank != 0 || ot.elem != Elem::F64)
              return fail("CallUdf ReadTarget output must be scalar F64", fn_id,
                          r, oi);
            break;
          }
          if (op.sub == static_cast<uint16_t>(CallUdfMode::AccumLpAdj)) {
            if (op.n_in != 1 || op.n_out != 0 || op.aux != 0 || op.law != 0)
              return fail(
                  "CallUdf AccumLpAdj requires 1 in, 0 out, aux=0, law=0",
                  fn_id, r, oi);
            if (f.role != FunctionRole::Bwd && f.role != FunctionRole::FwdBwd)
              return fail(
                  "CallUdf AccumLpAdj only valid in Bwd/FwdBwd function", fn_id,
                  r, oi);
            const Type& it = m.type(m.in(op, 0));
            if (it.is_dyn() || it.rank != 0 || it.elem != Elem::F64)
              return fail("CallUdf AccumLpAdj input must be scalar F64", fn_id,
                          r, oi);
            break;
          }
          constexpr uint8_t kValidLaw = kCallUdfLp | kCallUdfCompensated;
          if ((op.law & static_cast<uint8_t>(~kValidLaw)) != 0)
            return fail("CallUdf invalid law bits", fn_id, r, oi);
          if ((op.law & kCallUdfCompensated) != 0 && (op.law & kCallUdfLp) == 0)
            return fail("CallUdf kCallUdfCompensated requires kCallUdfLp",
                        fn_id, r, oi);
          if (op.aux >= m.functions.size())
            return fail("CallUdf callee FuncId out of range", fn_id, r, oi);
          const Function& callee = m.functions[op.aux];
          if (!callee.callable_udf)
            return fail("CallUdf target is not marked callable_udf", fn_id, r,
                        oi);
          if (op.sub == static_cast<uint16_t>(CallUdfMode::Forward)) {
            if (static_cast<size_t>(op.n_in) != callee.params.size() ||
                static_cast<size_t>(op.n_out) != callee.results.size())
              return fail("CallUdf forward arity mismatch with callee", fn_id,
                          r, oi);
            for (int k = 0; k < op.n_in; ++k)
              if (!types_compatible(m.type(m.in(op, k)),
                                    m.type(callee.params[(size_t)k])))
                return fail("CallUdf forward input type mismatch", fn_id, r,
                            oi);
            for (int k = 0; k < op.n_out; ++k)
              if (!types_compatible(m.type(m.out(op, k)),
                                    m.type(callee.results[(size_t)k])))
                return fail("CallUdf forward output type mismatch", fn_id, r,
                            oi);
          } else if (op.sub == static_cast<uint16_t>(CallUdfMode::Backward)) {
            if (f.role != FunctionRole::Bwd && f.role != FunctionRole::FwdBwd)
              return fail("CallUdf backward only valid in Bwd/FwdBwd function",
                          fn_id, r, oi);
            if (callee.udf_bwd_fn == kNone) {
              if (stage == IrStage::Core)
                return fail("CallUdf backward callee missing valid udf_bwd_fn",
                            fn_id, r, oi);
            } else {
              if (callee.udf_bwd_fn >= m.functions.size())
                return fail("CallUdf backward callee udf_bwd_fn out of range",
                            fn_id, r, oi);
              const Function& bfn = m.functions[callee.udf_bwd_fn];
              if (bfn.role != FunctionRole::Bwd)
                return fail("CallUdf callee udf_bwd_fn must have role Bwd",
                            fn_id, r, oi);
              if (bfn.n_adj < 0)
                return fail("CallUdf callee udf_bwd_fn has negative n_adj",
                            fn_id, r, oi);
              if (bfn.n_adj > 0) {
                for (ValueId rv : callee.results)
                  if (rv.v >= bfn.val_to_adj_cell.size())
                    return fail(
                        "CallUdf callee udf_bwd_fn missing result "
                        "val_to_adj_cell metadata",
                        fn_id, r, oi);
                for (ValueId pv : callee.params)
                  if (pv.v >= bfn.val_to_adj_cell.size())
                    return fail(
                        "CallUdf callee udf_bwd_fn missing param "
                        "val_to_adj_cell metadata",
                        fn_id, r, oi);
              }
            }
            if (op.n_out != 0 ||
                static_cast<size_t>(op.n_in) !=
                    callee.results.size() + callee.params.size())
              return fail("CallUdf backward arity mismatch with callee", fn_id,
                          r, oi);
            const size_t n_res = callee.results.size();
            for (size_t k = 0; k < n_res; ++k)
              if (!types_compatible(m.type(m.in(op, static_cast<int>(k))),
                                    m.type(callee.results[k])))
                return fail("CallUdf backward result type mismatch", fn_id, r,
                            oi);
            for (size_t k = 0; k < callee.params.size(); ++k)
              if (!types_compatible(
                      m.type(m.in(op, static_cast<int>(n_res + k))),
                      m.type(callee.params[k])))
                return fail("CallUdf backward param type mismatch", fn_id, r,
                            oi);
          } else {
            return fail("CallUdf invalid sub mode", fn_id, r, oi);
          }
          break;
        }
        case OpKind::CustomVjp: {
          // Inputs: aux differentiable arguments, then one primal result
          // per output. The pullback takes one adjoint per output and
          // yields one adjoint per differentiable argument.
          const int n_diff = static_cast<int>(op.aux);
          if (n_diff < 1 || n_diff + op.n_out != op.n_in)
            return fail(
                "CustomVjp needs aux >= 1 differentiable arguments "
                "and one primal result per output",
                fn_id, r, oi);
          for (int k = 0; k < op.n_out; ++k)
            if (!verify_yield_types(fn_id, r, oi, "CustomVjp primal/out",
                                    m.in(op, n_diff + k), m.out(op, k)))
              return false;
          const RegionId pb_id = op.region_id(0);
          std::vector<ValueId> branch_defs;
          if (!verify_region(fn_id, f, pb_id, false, loop_depth, visited_reg,
                             defined, in_scope, branch_in_scope, &branch_defs,
                             bwd_defs))
            return false;
          const Region& pb = m.regions[pb_id.v];
          if (pb.args.size() != static_cast<size_t>(op.n_out))
            return fail("CustomVjp pullback needs one argument per output",
                        fn_id, pb_id, oi);
          for (int k = 0; k < op.n_out; ++k)
            if (!verify_yield_types(fn_id, pb_id, oi, "CustomVjp out/adjoint",
                                    m.out(op, k),
                                    pb.args[static_cast<size_t>(k)]))
              return false;
          if (!ends_with_yield(pb) || m.op(pb.ops.back()).n_in != n_diff)
            return fail(
                "CustomVjp pullback must end with a Yield of one "
                "adjoint per differentiable argument",
                fn_id, pb_id, oi);
          const Op y = m.op(pb.ops.back());
          for (int k = 0; k < n_diff; ++k)
            if (!verify_yield_types(fn_id, pb_id, pb.ops.back(),
                                    "CustomVjp argument/adjoint", m.in(op, k),
                                    m.in(y, k)))
              return false;
          // A reverse sweep runs the pullback: it computes, and only that.
          if (!walk_subtree_ops(pb_id, [&](RegionId cur, OpId inner,
                                           const Op& x) {
                const uint16_t eff = op_effects(m, inner);
                return (eff & (kEffCustomVjp | kEffSideEffect | kEffWritesAdj |
                               kEffReadsTape | kEffNonDet)) == 0 ||
                       failf(fn_id, cur, inner,
                             "CustomVjp pullback cannot hold %s",
                             op_kind_name(x.kind));
              }))
            return false;
          for (ValueId bv : branch_defs) record_branch_def(bv);
          break;
        }
        case OpKind::Count_:
          return fail("invalid OpKind::Count_", fn_id, r, oi);
      }

      // Define op outputs into current lexical scope.
      for (int k = 0; k < op.n_out; ++k) {
        const ValueId y = m.out(op, k);
        if (!is_bwd && defined[y.v])
          return failf(fn_id, r, oi,
                       "SSA violation: ValueId %lld defined more than once",
                       ll(y.v));
        defined[y.v] = 1;
        in_scope[y.v] = 1;
        if (commit_branch_defs) record_branch_def(y);
        scope_vals.push_back(y);
      }
    }

    if (is_body) {
      for (ValueId res : f.results) {
        if (!check_type(res, fn_id, r, {})) return false;
        if (is_bwd) {
          if ((*bwd_defs)[res.v] && !in_scope[res.v])
            return failf(fn_id, r, {},
                         "function result ValueId %lld not in body scope",
                         ll(res.v));
        } else if (!in_scope[res.v]) {
          return failf(fn_id, r, {},
                       "function result ValueId %lld not defined in body scope",
                       ll(res.v));
        }
      }
    }

    return true;
  }

  STANLI_V_COLD bool verify_one_function(FuncId fn_id) {
    if (!fn_id.valid() || fn_id.v >= m.functions.size())
      return failf(fn_id, {}, {}, "FuncId %lld out of range", ll(fn_id.v));
    const Function& f = m.functions[fn_id.v];
    if (!f.body.valid() || f.body.v >= m.regions.size())
      return failf(fn_id, f.body, {},
                   "function body RegionId %lld out of range", ll(f.body.v));
    if (!f.param_active.empty() && f.param_active.size() != f.params.size())
      return fail("param_active size mismatch", fn_id, f.body);

    if (stage != IrStage::High) {
      auto check_cell_refs = [&](const std::vector<uint32_t>& cells,
                                 const char* name) {
        for (uint32_t c : cells)
          if (c != kNone && c >= f.n_adj_cells)
            return failf(fn_id, f.body, {},
                         "%s entry %lld >= n_adj_cells (%lld)", name, ll(c),
                         ll(f.n_adj_cells));
        return true;
      };
      if (!f.val_to_adj_cell.empty()) {
        if (f.adj_cell_offset.size() != f.n_adj_cells)
          return failf(fn_id, f.body, {},
                       "adj_cell_offset size (%lld) != n_adj_cells (%lld)",
                       ll(f.adj_cell_offset.size()), ll(f.n_adj_cells));
        if (f.n_adj < 0) return fail("negative n_adj", fn_id, f.body);
        if (!check_cell_refs(f.val_to_adj_cell, "val_to_adj_cell"))
          return false;
        for (uint32_t c = 0; c < f.n_adj_cells; ++c)
          if (f.adj_cell_offset[c] < 0 || f.adj_cell_offset[c] > f.n_adj)
            return failf(fn_id, f.body, {},
                         "adj_cell_offset[%lld] out of [0, n_adj]", ll(c));
      }
      if (!f.comp_cell.empty()) {
        if (f.comp_cell.size() > f.n_adj_cells)
          return failf(fn_id, f.body, {},
                       "comp_cell size (%lld) > n_adj_cells (%lld)",
                       ll(f.comp_cell.size()), ll(f.n_adj_cells));
        if (!check_cell_refs(f.comp_cell, "comp_cell")) return false;
      }
    }

    std::vector<uint8_t> defined(m.types.size(), 0);
    std::vector<uint8_t> in_scope(m.types.size(), 0);
    std::vector<uint8_t> branch_in_scope(m.types.size(), 0);
    for (ValueId p : f.params) {
      if (!check_type(p, fn_id, f.body, {})) return false;
      if (defined[p.v])
        return failf(fn_id, f.body, {},
                     "duplicate function parameter ValueId %lld", ll(p.v));
      defined[p.v] = 1;
      in_scope[p.v] = 1;
    }

    std::vector<uint8_t> bwd_defs;
    if (f.role == FunctionRole::Bwd) {
      build_non_bwd_defs();
      bwd_defs.assign(m.types.size(), 0);
      for (ValueId p : f.params) bwd_defs[p.v] = 1;
      std::vector<uint8_t> pre_visited(m.regions.size(), 0);
      if (!collect_bwd_defs(fn_id, f.body, pre_visited, bwd_defs)) return false;
    }

    cur_fn_consts.reset();
    cur_cell_len = (stage != IrStage::High && f.n_adj_cells > 0)
                       ? compute_adj_cell_lengths(m, f)
                       : std::vector<int64_t>{};

    if (stage != IrStage::High && !verify_adj_layout(fn_id, f)) return false;

    std::vector<uint8_t> visited_reg(m.regions.size(), 0);
    if (!verify_region(fn_id, f, f.body, true, 0, visited_reg, defined,
                       in_scope, branch_in_scope, nullptr,
                       f.role == FunctionRole::Bwd ? &bwd_defs : nullptr))
      return false;

    if (!verify_dyn_materialize_borrow(fn_id, f)) return false;

    if (stage != IrStage::High && !verify_dyn_store_inplace(fn_id, f))
      return false;

    if (stage != IrStage::High &&
        (f.role == FunctionRole::Bwd || f.role == FunctionRole::FwdBwd) &&
        f.n_adj_entry >= 0 && f.n_adj_cells > 0) {
      if (!verify_adj_definite_init(fn_id, f)) return false;
    }
    return true;
  }

  // Verify that every DynMaterialize carrying kDynMaterializeBorrow reads from
  // an immutable OpKind::Arg or OpKind::Const definition (never a mutable
  // temporary, Reshape, or loop-carried region argument).
  bool verify_dyn_materialize_borrow(FuncId fn_id, const Function& f) {
    std::vector<OpId> def_op(m.types.size(), OpId{});
    std::vector<std::pair<RegionId, OpId>> borrows;
    std::vector<RegionId> stack;
    if (f.body.valid() && f.body.v < m.regions.size()) stack.push_back(f.body);
    while (!stack.empty()) {
      const RegionId rid = stack.back();
      stack.pop_back();
      for (OpId oi : m.regions[rid.v].ops) {
        const Op op = m.op(oi);
        for (int k = 0; k < op.n_out; ++k) {
          const ValueId ov = m.out(op, k);
          if (ov.valid() && ov.v < def_op.size()) def_op[ov.v] = oi;
        }
        if (op.kind == OpKind::DynMaterialize &&
            (op.law & kDynMaterializeBorrow) != 0)
          borrows.push_back({rid, oi});
        for (int k = 0; k < op.n_regions; ++k) {
          const RegionId cr = op.region_id(k);
          if (cr.valid() && cr.v < m.regions.size()) stack.push_back(cr);
        }
      }
    }
    for (const auto& [rid, oi] : borrows) {
      const ValueId src = m.in(m.op(oi), 0);
      const bool is_entry_param =
          std::find(f.params.begin(), f.params.end(), src) != f.params.end();
      if (is_entry_param) continue;
      const OpId doi =
          src.valid() && src.v < def_op.size() ? def_op[src.v] : OpId{};
      if (!doi.valid())
        return fail(
            "DynMaterialize kDynMaterializeBorrow source must be Arg or Const",
            fn_id, rid, oi);
      const OpKind dk = m.op(doi).kind;
      if (dk != OpKind::Arg && dk != OpKind::Const)
        return fail(
            "DynMaterialize kDynMaterializeBorrow source must be Arg or Const",
            fn_id, rid, oi);
    }
    return true;
  }

  // Independently verifies ownership and liveness invariants for every post-AD
  // DynStore carrying kDynStoreInPlace (forward SaveOld|InPlace or reverse
  // restore InPlace).
  STANLI_V_COLD bool verify_dyn_store_inplace(FuncId fn_id, const Function& f) {
    bool any_inplace = false;
    std::vector<RegionId> stack;
    std::vector<uint8_t> vis_reg(m.regions.size(), 0);
    std::vector<OpId> fn_ops;
    std::vector<RegionId> op_reg(m.num_ops(), RegionId{});
    std::vector<uint32_t> op_pos(m.num_ops(), 0);
    std::vector<OpId> def_op(m.types.size(), OpId{});
    std::vector<RegionId> def_reg(m.types.size(), RegionId{});
    auto index_fn = [&](const Function& fx, bool record_ops) {
      std::vector<RegionId> st;
      if (fx.body.valid() && fx.body.v < m.regions.size())
        st.push_back(fx.body);
      while (!st.empty()) {
        const RegionId rid = st.back();
        st.pop_back();
        if (record_ops) {
          if (vis_reg[rid.v]) continue;
          vis_reg[rid.v] = 1;
        }
        const auto& ops = m.regions[rid.v].ops;
        for (uint32_t p = 0; p < ops.size(); ++p) {
          const OpId oi = ops[p];
          const Op op = m.op(oi);
          if (record_ops) {
            fn_ops.push_back(oi);
            op_reg[oi.v] = rid;
            op_pos[oi.v] = p;
            if (op.kind == OpKind::DynStore && (op.law & kDynStoreInPlace) != 0)
              any_inplace = true;
          }
          for (int k = 0; k < op.n_out; ++k) {
            const ValueId ov = m.out(op, k);
            if (ov.valid() && ov.v < def_op.size() &&
                (record_ops || !def_op[ov.v].valid())) {
              def_op[ov.v] = oi;
              def_reg[ov.v] = rid;
            }
          }
          for (int k = 0; k < op.n_regions; ++k) {
            const RegionId cr = op.region_id(k);
            if (cr.valid() && cr.v < m.regions.size()) st.push_back(cr);
          }
        }
      }
    };
    index_fn(f, true);
    if (!any_inplace) return true;
    // Also index non-self functions so Bwd restore DynStores can locate their
    // matching Fwd DynStore(SaveOld|InPlace) definition.
    for (uint32_t fi = 0; fi < static_cast<uint32_t>(m.functions.size()); ++fi)
      if (fi != fn_id.v && m.functions[fi].role == FunctionRole::Fwd)
        index_fn(m.functions[fi], false);

    // Transitive DynView borrow set across the module.
    std::vector<uint8_t> borrowed(m.types.size(), 0);
    std::vector<ValueId> work;
    for (const Region& reg : m.regions) {
      for (OpId oi : reg.ops) {
        const Op op = m.op(oi);
        if (op.kind == OpKind::DynView && op.n_in >= 1) {
          const ValueId base = m.in(op, 0);
          if (base.valid() && base.v < borrowed.size() && !borrowed[base.v]) {
            borrowed[base.v] = 1;
            work.push_back(base);
          }
        }
      }
    }
    while (!work.empty()) {
      const ValueId cur = work.back();
      work.pop_back();
      const OpId doi = def_op[cur.v];
      if (!doi.valid()) continue;
      const Op dop = m.op(doi);
      if ((dop.kind == OpKind::Copy || dop.kind == OpKind::Insert ||
           dop.kind == OpKind::DynStore || dop.kind == OpKind::DynView) &&
          dop.n_in >= 1) {
        const ValueId src = m.in(dop, 0);
        if (src.valid() && src.v < borrowed.size() && !borrowed[src.v]) {
          borrowed[src.v] = 1;
          work.push_back(src);
        }
      }
    }

    auto is_owning_dyn_def = [](OpKind k) {
      return k == OpKind::DynAlloc || k == OpKind::DynMaterialize ||
             k == OpKind::DynStore || k == OpKind::DynGather ||
             k == OpKind::DynScatterAdd || k == OpKind::DynScatterAssign;
    };

    for (OpId oi : fn_ops) {
      const Op op = m.op(oi);
      if (op.kind != OpKind::DynStore || (op.law & kDynStoreInPlace) == 0)
        continue;
      const RegionId r = op_reg[oi.v];
      const ValueId x = m.in(op, 0);
      if (borrowed[x.v])
        return fail(
            "kDynStoreInPlace mutates transitively borrowed DynView base",
            fn_id, r, oi);
      const OpId doi = def_op[x.v];
      if (!doi.valid())
        return fail("kDynStoreInPlace base has no owning defining op", fn_id, r,
                    oi);
      const Op dop = m.op(doi);
      if ((op.law & kDynStoreSaveOld) != 0) {
        if (!is_owning_dyn_def(dop.kind) || def_reg[x.v] != r)
          return fail(
              "kDynStoreInPlace|SaveOld base must be defined in same region by "
              "an owning dynamic op",
              fn_id, r, oi);
        for (OpId uoi : fn_ops) {
          if (uoi == oi) continue;
          const Op uop = m.op(uoi);
          for (int k = 0; k < uop.n_in; ++k) {
            if (m.in(uop, k) != x) continue;
            if (is_cell_operand(uop, k) || is_unused_primal_operand(m, uop, k))
              continue;
            if (op_reg[uoi.v] != r || op_pos[uoi.v] >= op_pos[oi.v])
              return fail(
                  "kDynStoreInPlace|SaveOld mutates base with later/external "
                  "primal use",
                  fn_id, r, oi);
          }
        }
      } else {
        if (dop.kind != OpKind::DynStore || (dop.law & kDynStoreInPlace) == 0)
          return fail(
              "restore kDynStoreInPlace base must come from a "
              "DynStore(InPlace)",
              fn_id, r, oi);
        for (OpId uoi : fn_ops) {
          if (uoi == oi || op_reg[uoi.v] != r || op_pos[uoi.v] <= op_pos[oi.v])
            continue;
          const Op uop = m.op(uoi);
          for (int k = 0; k < uop.n_in; ++k) {
            if (m.in(uop, k) != x) continue;
            if (is_cell_operand(uop, k) || is_unused_primal_operand(m, uop, k))
              continue;
            return fail(
                "restore kDynStoreInPlace mutates base with later primal use",
                fn_id, r, oi);
          }
        }
      }
    }
    return true;
  }

  // Validates adjoint cell end bounds, non-overlap, and comp_cell invariants
  // (F13).
  STANLI_V_COLD bool verify_adj_layout(FuncId fn_id, const Function& f) {
    if (f.n_adj_cells == 0 || f.val_to_adj_cell.empty()) return true;
    std::vector<IdSpan> spans;
    spans.reserve(f.n_adj_cells);
    for (uint32_t c = 0; c < f.n_adj_cells; ++c) {
      const int64_t len = cur_cell_len[c];
      const int64_t off = f.adj_cell_offset[c];
      if (len < 0 || off < 0 || len > f.n_adj - off)
        return failf(
            fn_id, f.body, {},
            "adjoint cell %lld range [%lld, +%lld) exceeds n_adj (%lld)", ll(c),
            ll(off), ll(len), ll(f.n_adj));
      if (len > 0) spans.push_back({off, off + len, c});
    }
    sort_id_spans(spans);
    if (const IdSpan* ov = find_span_overlap(spans))
      return failf(fn_id, f.body, {}, "adjoint cells %lld and %lld overlap",
                   ll(ov[0].id), ll(ov[1].id));
    for (uint32_t c = 0; c < f.comp_cell.size() && c < f.n_adj_cells; ++c) {
      const uint32_t cc = f.comp_cell[c];
      if (cc == kNone) continue;
      if (cc == c)
        return failf(fn_id, f.body, {},
                     "comp_cell[%lld] cannot reference itself", ll(c));
      if (cur_cell_len[cc] != cur_cell_len[c])
        return failf(fn_id, f.body, {},
                     "comp_cell[%lld] length (%lld) != partner length (%lld)",
                     ll(c), ll(cur_cell_len[cc]), ll(cur_cell_len[c]));
    }
    return true;
  }

  struct TapeEv {
    enum Kind : uint8_t {
      F64,
      DynVal,
      DynScratch,
      Bit,
      Trip,
      If,
      For,
      While
    } kind;
    int64_t f64_len = 0;
    bool has_flag = false;  // kIfPushBit on If; kLoopPushTrip on For/While.
    std::vector<TapeEv> a;
    std::vector<TapeEv> b;
    bool pre_rev = false;  // True for unpacked While reverse loop body.
    TapeEv(Kind k, int64_t len = 0, bool flag = false,
           std::vector<TapeEv> aa = {}, std::vector<TapeEv> bb = {},
           bool pr = false)
        : kind(k),
          f64_len(len),
          has_flag(flag),
          a(std::move(aa)),
          b(std::move(bb)),
          pre_rev(pr) {}
    STANLI_V_COLD ~TapeEv() noexcept {}
    STANLI_V_COLD TapeEv(const TapeEv&) = default;
    TapeEv(TapeEv&&) noexcept = default;
    STANLI_V_COLD TapeEv& operator=(const TapeEv&) = default;
    TapeEv& operator=(TapeEv&&) noexcept = default;
  };

  static void append_tape_ev(std::vector<TapeEv>& out, TapeEv ev) {
    if (ev.kind == TapeEv::F64) {
      if (ev.f64_len <= 0) return;
      if (!out.empty() && out.back().kind == TapeEv::F64) {
        out.back().f64_len += ev.f64_len;
        return;
      }
    }
    out.push_back(std::move(ev));
  }

  int64_t sum_tape_operands(const Op& op, bool is_out) const {
    int64_t total = 0;
    const int n = is_out ? op.n_out : op.n_in;
    for (int k = 0; k < n; ++k) {
      const ValueId v = is_out ? m.out(op, k) : m.in(op, k);
      if (v.valid() && v.v < m.types.size())
        total += m.types[v.v].storage_doubles();
    }
    return total;
  }

  int64_t insert_save_len(const Op& op) const {
    if (op.law & kInsertRun) return m.types[m.in(op, 2).v].size();
    if (op.n_in == 3 && m.types[m.in(op, 1).v].rank >= 1)
      return m.types[m.in(op, 1).v].size();
    return 1;
  }

  int64_t kernel_scratch_len(const Op& op) const {
    return op.aux < m.sites.size() ? m.sites[op.aux].scratch_len : 0;
  }

  static int tape_op_kind(OpKind k, bool is_push) {
    if (is_push)
      return k == OpKind::TapePushF64    ? TapeEv::F64
             : k == OpKind::TapePushBit  ? TapeEv::Bit
             : k == OpKind::TapePushTrip ? TapeEv::Trip
                                         : -1;
    return (k == OpKind::TapePopF64 || k == OpKind::TapeReadF64)   ? TapeEv::F64
           : (k == OpKind::TapePopBit || k == OpKind::TapeReadBit) ? TapeEv::Bit
           : (k == OpKind::TapePopTrip || k == OpKind::TapeReadTrip)
               ? TapeEv::Trip
               : -1;
  }

  STANLI_V_COLD void collect_tape_stream(RegionId r, bool is_push,
                                         std::vector<TapeEv>& out) const {
    for (OpId oi : m.regions[r.v].ops) {
      const Op op = m.op(oi);
      const OpKind k = op.kind;
      auto emit_f64_operands = [&](bool is_out, std::vector<TapeEv>& dst) {
        const int n = is_out ? op.n_out : op.n_in;
        for (int idx = 0; idx < n; ++idx) {
          // TapePopF64 / TapeReadF64 pop outputs in reverse (LIFO) order.
          const int j = is_out ? (n - 1 - idx) : idx;
          const ValueId v = is_out ? m.out(op, j) : m.in(op, j);
          if (!v.valid() || v.v >= m.types.size()) continue;
          const Type& t = m.types[v.v];
          if (t.is_dyn()) {
            const int64_t tag = (static_cast<int64_t>(t.rank) << 8) |
                                static_cast<int64_t>(t.elem);
            append_tape_ev(dst, {TapeEv::DynVal, tag});
          } else {
            append_tape_ev(dst, {TapeEv::F64, t.size()});
          }
        }
      };
      auto kernel_dyn_scratch_tag = [&](const Op& kop) -> int64_t {
        if (kop.aux >= m.sites.size()) return -1;
        bool has_dyn = false;
        for (int j = 0; j < kop.n_in; ++j)
          if (m.types[m.in(kop, j).v].is_dyn()) has_dyn = true;
        for (int j = 0; j < kop.n_out; ++j)
          if (m.types[m.out(kop, j).v].is_dyn()) has_dyn = true;
        if (!has_dyn) return -1;
        const DynKernelSpec* ds = dyn_kernel_spec(m.sites[kop.aux].opcode);
        return (ds && ds->may_use_scratch)
                   ? static_cast<int64_t>(m.sites[kop.aux].opcode)
                   : -1;
      };
      if (const int tk_i = tape_op_kind(k, is_push); tk_i >= 0) {
        const auto tk = static_cast<TapeEv::Kind>(tk_i);
        if (tk == TapeEv::F64)
          emit_f64_operands(!is_push, out);
        else
          append_tape_ev(out, {tk, 0});
      } else if (k == OpKind::Insert) {
        if (is_push && (op.law & kInsertSaveOld))
          append_tape_ev(out, {TapeEv::F64, insert_save_len(op)});
      } else if (k == OpKind::DynStore) {
        if (is_push && (op.law & kDynStoreSaveOld))
          append_tape_ev(out, {TapeEv::F64, 1});
      } else if (k == OpKind::CallKernel) {
        const bool match =
            is_push ? op.sub ==
                          static_cast<uint16_t>(KernelCall::ForwardSaveScratch)
                    : is_backward_kernel_call(op.sub);
        if (match) {
          const int64_t dtag = kernel_dyn_scratch_tag(op);
          if (dtag >= 0) {
            append_tape_ev(out, {TapeEv::DynScratch, dtag});
          } else {
            const int64_t sl = kernel_scratch_len(op);
            if (sl > 0) append_tape_ev(out, {TapeEv::F64, sl});
          }
        }
      } else if (k == OpKind::If || k == OpKind::For || k == OpKind::While) {
        const bool push_flag =
            is_push && ((k == OpKind::If ? op.law & kIfPushBit
                                         : op.law & kLoopPushTrip) != 0);
        std::vector<TapeEv> a, b;
        collect_tape_stream(op.region_id(0), is_push, a);
        if (k != OpKind::For) collect_tape_stream(op.region_id(1), is_push, b);
        if (push_flag || !a.empty() || !b.empty()) {
          const TapeEv::Kind tk =
              k == OpKind::If
                  ? TapeEv::If
                  : (k == OpKind::For ? TapeEv::For : TapeEv::While);
          append_tape_ev(out, {tk, 0, push_flag, std::move(a), std::move(b)});
        }
      }
    }
  }

  void collect_tape_pushes(RegionId r, std::vector<TapeEv>& out) const {
    collect_tape_stream(r, true, out);
  }

  void collect_tape_pops(RegionId r, std::vector<TapeEv>& out) const {
    collect_tape_stream(r, false, out);
  }

  STANLI_V_COLD static std::vector<TapeEv> reverse_tape_stream(
      const std::vector<TapeEv>& fwd) {
    std::vector<TapeEv> rev;
    for (auto it = fwd.rbegin(); it != fwd.rend(); ++it) {
      if (it->kind == TapeEv::If || it->kind == TapeEv::For ||
          it->kind == TapeEv::While) {
        if (it->has_flag)
          append_tape_ev(rev,
                         {it->kind == TapeEv::If ? TapeEv::Bit : TapeEv::Trip});
        std::vector<TapeEv> ra = reverse_tape_stream(it->a);
        if (it->kind == TapeEv::If) {
          std::vector<TapeEv> re = reverse_tape_stream(it->b);
          if (!ra.empty() || !re.empty())
            append_tape_ev(
                rev, {TapeEv::If, 0, false, std::move(ra), std::move(re)});
        } else if (it->kind == TapeEv::For) {
          if (!ra.empty())
            append_tape_ev(rev, {TapeEv::For, 0, false, std::move(ra)});
        } else {
          // gen_while pops kLoopPushTrip, then runs Bwd(before_n), then
          // For(n) { Bwd(after_i); Bwd(before_i); }.
          std::vector<TapeEv> rb = reverse_tape_stream(it->b);
          for (const auto& e : ra) append_tape_ev(rev, e);
          std::vector<TapeEv> loop_body;
          for (auto& e : rb) append_tape_ev(loop_body, std::move(e));
          for (auto& e : ra) append_tape_ev(loop_body, std::move(e));
          if (!loop_body.empty())
            append_tape_ev(rev, {TapeEv::For, 0, false, std::move(loop_body)});
        }
      } else {
        append_tape_ev(rev, *it);
      }
    }
    return rev;
  }

  STANLI_V_COLD static std::string describe_tape_stream(
      const std::vector<TapeEv>& s) {
    std::string out = "[";
    for (size_t i = 0; i < s.size(); ++i) {
      if (i) out += ", ";
      switch (s[i].kind) {
        case TapeEv::F64: {
          char buf[32];
          std::snprintf(buf, sizeof buf, "F64(%lld)", ll(s[i].f64_len));
          out += buf;
          break;
        }
        case TapeEv::Bit:
          out += "Bit";
          break;
        case TapeEv::DynVal: {
          char buf[40];
          std::snprintf(buf, sizeof buf, "DynVal(r=%lld,e=%lld)",
                        ll(s[i].f64_len >> 8), ll(s[i].f64_len & 0xFF));
          out += buf;
          break;
        }
        case TapeEv::DynScratch: {
          char buf[40];
          std::snprintf(buf, sizeof buf, "DynScratch(op=%lld)",
                        ll(s[i].f64_len));
          out += buf;
          break;
        }
        case TapeEv::Trip:
          out += "Trip";
          break;
        case TapeEv::If:
        case TapeEv::While:
          out += (s[i].kind == TapeEv::If) ? "If(" : "While(";
          out += describe_tape_stream(s[i].a);
          out += ", ";
          out += describe_tape_stream(s[i].b);
          out += ')';
          break;
        case TapeEv::For:
          out += "For(";
          out += describe_tape_stream(s[i].a);
          out += ')';
          break;
      }
    }
    out += ']';
    return out;
  }

  STANLI_V_COLD static bool set_whyf(std::string* why, const char* fmt, ...) {
    if (!why) return false;
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    *why = buf;
    return false;
  }

  STANLI_V_COLD static bool tape_streams_equal(const std::vector<TapeEv>& a,
                                               const std::vector<TapeEv>& b,
                                               std::string* why) {
    if (a.size() != b.size()) {
      set_whyf(why, "tape event count mismatch (expected %zu ", a.size());
      *why += describe_tape_stream(a);
      *why += ", got ";
      char nbuf[32];
      std::snprintf(nbuf, sizeof nbuf, "%zu ", b.size());
      *why += nbuf;
      *why += describe_tape_stream(b);
      *why += ')';
      return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
      if (a[i].kind != b[i].kind)
        return set_whyf(why, "tape event kind mismatch at position %zu", i);
      if (a[i].kind == TapeEv::F64 && a[i].f64_len != b[i].f64_len)
        return set_whyf(why,
                        "tape f64 length mismatch at position %zu (pushed "
                        "%lld, popped %lld)",
                        i, ll(a[i].f64_len), ll(b[i].f64_len));
      if (a[i].kind == TapeEv::DynVal && a[i].f64_len != b[i].f64_len)
        return set_whyf(why,
                        "tape DynVal type tag mismatch at position %zu "
                        "(pushed r=%lld e=%lld, popped r=%lld e=%lld)",
                        i, ll(a[i].f64_len >> 8), ll(a[i].f64_len & 0xFF),
                        ll(b[i].f64_len >> 8), ll(b[i].f64_len & 0xFF));
      if (a[i].kind == TapeEv::DynScratch && a[i].f64_len != b[i].f64_len)
        return set_whyf(why,
                        "tape DynScratch opcode mismatch at position %zu "
                        "(pushed %lld, popped %lld)",
                        i, ll(a[i].f64_len), ll(b[i].f64_len));
      if (!tape_streams_equal(a[i].a, b[i].a, why) ||
          !tape_streams_equal(a[i].b, b[i].b, why)) {
        return false;
      }
    }
    return true;
  }

  // Filter a tape event tree down to one independent tape stack (F64, Bit,
  // or Trip) while keeping control-flow structure intact.
  STANLI_V_COLD static std::vector<TapeEv> filter_tape_channel(
      const std::vector<TapeEv>& src, TapeEv::Kind chan) {
    std::vector<TapeEv> out;
    for (const TapeEv& ev : src) {
      const bool keep_ev =
          (ev.kind == chan) ||
          (chan == TapeEv::F64 &&
           (ev.kind == TapeEv::DynVal || ev.kind == TapeEv::DynScratch));
      if (keep_ev) {
        append_tape_ev(out, ev);
      } else if (ev.kind == TapeEv::If || ev.kind == TapeEv::For ||
                 ev.kind == TapeEv::While) {
        const bool keep_flag = (ev.kind == TapeEv::If ? chan == TapeEv::Bit
                                                      : chan == TapeEv::Trip) &&
                               ev.has_flag;
        std::vector<TapeEv> a = filter_tape_channel(ev.a, chan);
        std::vector<TapeEv> b = filter_tape_channel(ev.b, chan);
        if (keep_flag || !a.empty() || !b.empty())
          append_tape_ev(out, {ev.kind, 0, keep_flag, std::move(a),
                               std::move(b), ev.pre_rev});
      }
    }
    return out;
  }

  static const char* tape_channel_name(TapeEv::Kind c) {
    return c == TapeEv::F64 ? "f64" : (c == TapeEv::Bit ? "bit" : "trip");
  }

  STANLI_V_COLD static void unpack_while_top(std::vector<TapeEv>& stack) {
    // Mirror gen_while: Bwd(before_n) runs outside, then
    // For(n) { Bwd(after_i); Bwd(before_i); }.
    TapeEv top = std::move(stack.back());
    stack.pop_back();
    std::vector<TapeEv> rb = reverse_tape_stream(top.a);
    std::vector<TapeEv> ra = reverse_tape_stream(top.b);
    std::vector<TapeEv> loop_body;
    for (auto& e : ra) append_tape_ev(loop_body, std::move(e));
    for (const auto& e : rb) append_tape_ev(loop_body, e);
    if (!loop_body.empty())
      append_tape_ev(stack,
                     {TapeEv::For, 0, false, std::move(loop_body), {}, true});
    for (auto it = rb.rbegin(); it != rb.rend(); ++it)
      append_tape_ev(stack, std::move(*it));
  }

  STANLI_V_COLD static bool pop_tape_f64(std::vector<TapeEv>& stack, int64_t n,
                                         std::string* why) {
    while (n > 0) {
      if (!stack.empty() && stack.back().kind == TapeEv::While) {
        unpack_while_top(stack);
        continue;
      }
      if (stack.empty() || stack.back().kind != TapeEv::F64) {
        set_whyf(why, "tape f64 underflow/mismatch (need %lld, stack=", ll(n));
        *why += describe_tape_stream(stack);
        *why += ')';
        return false;
      }
      if (stack.back().f64_len > n) {
        stack.back().f64_len -= n;
        return true;
      }
      n -= stack.back().f64_len;
      stack.pop_back();
    }
    return true;
  }

  STANLI_V_COLD static bool pop_tape_kind(std::vector<TapeEv>& stack,
                                          TapeEv::Kind k, const char* name,
                                          std::string* why) {
    if (stack.empty())
      return set_whyf(why, "tape %s underflow (stack=[])", name);
    if (stack.back().kind == k) {
      stack.pop_back();
      return true;
    }
    // kIfPushBit lives on If; kLoopPushTrip lives on For/While.
    if (k == TapeEv::Bit && stack.back().kind == TapeEv::If &&
        stack.back().has_flag) {
      stack.back().has_flag = false;
      if (stack.back().a.empty() && stack.back().b.empty()) stack.pop_back();
      return true;
    }
    if (k == TapeEv::Trip &&
        (stack.back().kind == TapeEv::For ||
         stack.back().kind == TapeEv::While) &&
        stack.back().has_flag) {
      if (stack.back().kind == TapeEv::While) {
        unpack_while_top(stack);
      } else {
        TapeEv top = std::move(stack.back());
        stack.pop_back();
        top.has_flag = false;
        if (!top.a.empty()) append_tape_ev(stack, std::move(top));
      }
      return true;
    }
    set_whyf(why, "tape %s mismatch (stack=", name);
    *why += describe_tape_stream(stack);
    *why += ')';
    return false;
  }

  bool tape_region_net(RegionId sub_r, TapeEv::Kind chan,
                       std::vector<TapeEv>& pushes, std::vector<TapeEv>& pops,
                       std::string* why) const {
    std::vector<TapeEv> inner;
    if (simulate_fwdbwd_tape(sub_r, chan, inner, why) && inner.empty())
      return true;
    // Not self-balanced: fall back to push/pop streams for outer pairing.
    why->clear();
    std::vector<TapeEv> raw_p, raw_q;
    collect_tape_pushes(sub_r, raw_p);
    collect_tape_pops(sub_r, raw_q);
    pushes = filter_tape_channel(raw_p, chan);
    pops = filter_tape_channel(raw_q, chan);
    return false;
  }

  // Sequential symbolic-stack check for FwdBwd functions, run independently
  // per tape channel (F64, Bit, Trip): handles both forward-then-reverse
  // pairing and self-balanced loops/branches (e.g. reverse loops that push
  // and immediately pop their own kernel scratch).
  STANLI_V_COLD bool simulate_fwdbwd_tape(RegionId r, TapeEv::Kind chan,
                                          std::vector<TapeEv>& stack,
                                          std::string* why) const {
    for (OpId oi : m.regions[r.v].ops) {
      const Op op = m.op(oi);
      const OpKind k = op.kind;
      auto pop_exact = [&](TapeEv::Kind want, int64_t tag,
                           const char* label) -> bool {
        if (!stack.empty() && stack.back().kind == TapeEv::While)
          unpack_while_top(stack);
        if (stack.empty() || stack.back().kind != want ||
            stack.back().f64_len != tag) {
          set_whyf(why, "tape %s mismatch", label);
          return false;
        }
        stack.pop_back();
        return true;
      };
      auto kernel_dyn_scratch_tag = [&](const Op& kop) -> int64_t {
        if (kop.aux >= m.sites.size()) return -1;
        bool has_dyn = false;
        for (int j = 0; j < kop.n_in; ++j)
          if (m.types[m.in(kop, j).v].is_dyn()) has_dyn = true;
        for (int j = 0; j < kop.n_out; ++j)
          if (m.types[m.out(kop, j).v].is_dyn()) has_dyn = true;
        if (!has_dyn) return -1;
        const DynKernelSpec* ds = dyn_kernel_spec(m.sites[kop.aux].opcode);
        return (ds && ds->may_use_scratch)
                   ? static_cast<int64_t>(m.sites[kop.aux].opcode)
                   : -1;
      };
      if (k == OpKind::TapePushF64) {
        if (chan == TapeEv::F64) {
          for (int j = 0; j < op.n_in; ++j) {
            const ValueId v = m.in(op, j);
            if (!v.valid() || v.v >= m.types.size()) continue;
            const Type& t = m.types[v.v];
            if (t.is_dyn())
              append_tape_ev(
                  stack, {TapeEv::DynVal, (static_cast<int64_t>(t.rank) << 8) |
                                              static_cast<int64_t>(t.elem)});
            else
              append_tape_ev(stack, {TapeEv::F64, t.size()});
          }
        }
      } else if (k == OpKind::TapePushBit || k == OpKind::TapePushTrip) {
        const auto tk = static_cast<TapeEv::Kind>(tape_op_kind(k, true));
        if (chan == tk) append_tape_ev(stack, {tk});
      } else if (k == OpKind::Insert) {
        if (chan == TapeEv::F64 && (op.law & kInsertSaveOld))
          append_tape_ev(stack, {TapeEv::F64, insert_save_len(op)});
      } else if (k == OpKind::DynStore) {
        if (chan == TapeEv::F64 && (op.law & kDynStoreSaveOld))
          append_tape_ev(stack, {TapeEv::F64, 1});
      } else if (k == OpKind::TapePopF64 || k == OpKind::TapeReadF64) {
        if (chan == TapeEv::F64) {
          for (int j = op.n_out - 1; j >= 0; --j) {
            const ValueId v = m.out(op, j);
            if (!v.valid() || v.v >= m.types.size()) continue;
            const Type& t = m.types[v.v];
            if (t.is_dyn()) {
              if (!pop_exact(TapeEv::DynVal,
                             (static_cast<int64_t>(t.rank) << 8) |
                                 static_cast<int64_t>(t.elem),
                             "DynVal"))
                return false;
            } else if (t.size() > 0 && !pop_tape_f64(stack, t.size(), why)) {
              return false;
            }
          }
        }
      } else if (const int tk_i = tape_op_kind(k, false); tk_i >= 0) {
        const auto tk = static_cast<TapeEv::Kind>(tk_i);
        if (chan == tk && !pop_tape_kind(stack, tk, tape_channel_name(tk), why))
          return false;
      } else if (k == OpKind::CallKernel) {
        if (chan != TapeEv::F64) continue;
        const int64_t dtag = kernel_dyn_scratch_tag(op);
        if (dtag >= 0) {
          if (op.sub == static_cast<uint16_t>(KernelCall::ForwardSaveScratch))
            append_tape_ev(stack, {TapeEv::DynScratch, dtag});
          else if (is_backward_kernel_call(op.sub) &&
                   !pop_exact(TapeEv::DynScratch, dtag, "DynScratch"))
            return false;
        } else {
          const int64_t sl = kernel_scratch_len(op);
          if (sl <= 0) continue;
          if (op.sub == static_cast<uint16_t>(KernelCall::ForwardSaveScratch))
            append_tape_ev(stack, {TapeEv::F64, sl});
          else if (is_backward_kernel_call(op.sub) &&
                   !pop_tape_f64(stack, sl, why))
            return false;
        }
      } else if (k == OpKind::If) {
        const bool push_bit =
            (chan == TapeEv::Bit) && ((op.law & kIfPushBit) != 0);
        std::vector<TapeEv> tp, tq, ep, eq;
        const bool tb = tape_region_net(op.region_id(0), chan, tp, tq, why);
        const bool eb = tape_region_net(op.region_id(1), chan, ep, eq, why);
        if (!push_bit && tb && eb) continue;
        if (push_bit || !tp.empty() || !ep.empty())
          append_tape_ev(
              stack, {TapeEv::If, 0, push_bit, std::move(tp), std::move(ep)});
        if (!tq.empty() || !eq.empty()) {
          const std::vector<TapeEv> want{
              {TapeEv::If, 0, false, std::move(tq), std::move(eq)}};
          if (stack.empty() || stack.back().kind != TapeEv::If) {
            *why =
                "tape If mismatch (stack=" + describe_tape_stream(stack) + ")";
            return false;
          }
          const std::vector<TapeEv> exp =
              stack.back().pre_rev ? std::vector<TapeEv>{stack.back()}
                                   : reverse_tape_stream({stack.back()});
          stack.pop_back();
          if (!tape_streams_equal(exp, want, why)) return false;
        }
      } else if (k == OpKind::For) {
        const bool push_trip =
            (chan == TapeEv::Trip) && ((op.law & kLoopPushTrip) != 0);
        std::vector<TapeEv> bp, bq;
        const bool bal = tape_region_net(op.region_id(0), chan, bp, bq, why);
        if (!push_trip && bal) continue;
        if (push_trip || !bp.empty())
          append_tape_ev(stack, {TapeEv::For, 0, push_trip, std::move(bp)});
        if (!bq.empty()) {
          if (stack.empty() || (stack.back().kind != TapeEv::For &&
                                stack.back().kind != TapeEv::While)) {
            *why =
                "tape For mismatch (stack=" + describe_tape_stream(stack) + ")";
            return false;
          }
          const TapeEv top = std::move(stack.back());
          stack.pop_back();
          const std::vector<TapeEv> exp = top.pre_rev
                                              ? std::vector<TapeEv>{top}
                                              : reverse_tape_stream({top});
          // For a reversed While, Bwd(before_n) sits outside the For.
          const std::vector<TapeEv> want{
              {TapeEv::For, 0, false, std::move(bq)}};
          if (!tape_streams_equal(exp, want, why)) return false;
        }
      } else if (k == OpKind::While) {
        const bool push_trip =
            (chan == TapeEv::Trip) && ((op.law & kLoopPushTrip) != 0);
        std::vector<TapeEv> wbp, wbq, wap, waq;
        const bool bbal = tape_region_net(op.region_id(0), chan, wbp, wbq, why);
        const bool abal = tape_region_net(op.region_id(1), chan, wap, waq, why);
        if (!push_trip && bbal && abal) continue;
        if (push_trip || !wbp.empty() || !wap.empty())
          append_tape_ev(stack, {TapeEv::While, 0, push_trip, std::move(wbp),
                                 std::move(wap)});
        if (!wbq.empty() || !waq.empty()) {
          *why = "unexpected tape pops inside While";
          return false;
        }
      }
    }
    return true;
  }

  // Validates tape push/pop pairing across Fwd/Bwd pairs and within FwdBwd
  // functions (F05).
  STANLI_V_COLD bool verify_tape_pairing() {
    std::vector<uint32_t> fwds, bwds, fwdbwds;
    for (uint32_t fi = 0; fi < static_cast<uint32_t>(m.functions.size());
         ++fi) {
      const FunctionRole r = m.functions[fi].role;
      if (r == FunctionRole::Fwd)
        fwds.push_back(fi);
      else if (r == FunctionRole::Bwd)
        bwds.push_back(fi);
      else if (r == FunctionRole::FwdBwd)
        fwdbwds.push_back(fi);
    }

    const TapeEv::Kind kChannels[3] = {TapeEv::F64, TapeEv::Bit, TapeEv::Trip};
    if (fwds.size() == 1 && bwds.size() == 1) {
      const Function& fwd = m.functions[fwds[0]];
      const Function& bwd = m.functions[bwds[0]];
      std::vector<TapeEv> all_pushes, all_pops;
      collect_tape_pushes(fwd.body, all_pushes);
      collect_tape_pops(bwd.body, all_pops);
      for (TapeEv::Kind chan : kChannels) {
        const std::vector<TapeEv> pushes =
            filter_tape_channel(all_pushes, chan);
        const std::vector<TapeEv> pops = filter_tape_channel(all_pops, chan);
        const std::vector<TapeEv> expected = reverse_tape_stream(pushes);
        std::string why;
        if (!tape_streams_equal(expected, pops, &why)) {
          return failf(FuncId{bwds[0]}, bwd.body, {}, "Fwd/Bwd %s %s",
                       tape_channel_name(chan), why.c_str());
        }
      }
    }

    for (uint32_t fi : fwdbwds) {
      const Function& fb = m.functions[fi];
      for (TapeEv::Kind chan : kChannels) {
        std::vector<TapeEv> stack;
        std::string why;
        if (!simulate_fwdbwd_tape(fb.body, chan, stack, &why)) {
          return failf(FuncId{fi}, fb.body, {}, "FwdBwd %s %s",
                       tape_channel_name(chan), why.c_str());
        }
        if (!stack.empty()) {
          return failf(FuncId{fi}, fb.body, {},
                       "FwdBwd %s unpaired tape pushes remaining: %s",
                       tape_channel_name(chan),
                       describe_tape_stream(stack).c_str());
        }
      }
    }
    return true;
  }

  // Helper state for verify_storage_layout's backward liveness & aliasing pass.
  struct StorageLiveness {
    using Bits = std::vector<uint64_t>;
    struct WordSave {
      uint32_t w;
      uint64_t val;
    };
    Verifier& v;
    const Module& m;
    size_t nv = 0;
    size_t nw = 0;
    std::vector<uint32_t> root;
    bool all_root_spans_disjoint = true;
    std::vector<uint32_t> root_head;
    std::vector<uint32_t> root_members;
    Bits live;
    std::vector<WordSave> wtrail;
    std::vector<uint32_t> seen_wgen;
    std::vector<uint32_t> wpos;
    uint32_t cur_wgen = 0;

    StorageLiveness(Verifier& ver, size_t nvals)
        : v(ver),
          m(ver.m),
          nv(nvals),
          nw((nvals + 63) / 64),
          root(nvals),
          live(nw, 0),
          seen_wgen(nw, 0),
          wpos(nw, UINT32_MAX) {}

    STANLI_V_COLD bool build_roots_and_spans() {
      for (size_t id = 0; id < nv; ++id) {
        if (m.storage_of.empty()) {
          root[id] = static_cast<uint32_t>(id);
          continue;
        }
        uint32_t cur = static_cast<uint32_t>(id);
        size_t steps = 0;
        while (cur < nv && m.storage_of[cur] != cur) {
          if (++steps > nv)
            return v.failf({}, {}, {}, "storage_of cycle involving ValueId %zu",
                           id);
          cur = m.storage_of[cur];
        }
        if (cur >= nv)
          return v.failf({}, {}, {}, "storage_of[%zu] out of range", id);
        root[id] = cur;
      }

      std::vector<int64_t> root_hi(nv, 0);
      std::vector<IdSpan> roots;
      roots.reserve(nv);
      for (size_t id = 0; id < nv; ++id) {
        const int64_t off = m.val_offset[id];
        const int64_t sz = m.types[id].storage_doubles();
        if (off < 0 || sz < 0 || off > m.n_vals || sz > m.n_vals - off)
          return v.failf({}, {}, {},
                         "val_offset[%zu] range [%lld, +%lld) exceeds n_vals "
                         "(%lld)",
                         id, ll(off), ll(sz), ll(m.n_vals));
        if (m.val_offset[id] != m.val_offset[root[id]])
          return v.failf({}, {}, {},
                         "val_offset[%zu] != val_offset[storage_root=%u]", id,
                         u(root[id]));
        if (sz > 0) {
          const int64_t hi = off + sz;
          if (hi > root_hi[root[id]]) root_hi[root[id]] = hi;
          if (root[id] == id)
            roots.push_back({off, hi, static_cast<uint32_t>(id)});
        }
      }
      sort_id_spans(roots);
      if (const IdSpan* ov = find_span_overlap(roots))
        return v.failf({}, {}, {},
                       "distinct storage roots %u and %u have overlapping "
                       "slots",
                       u(ov[0].id), u(ov[1].id));
      std::vector<IdSpan> all_root_spans;
      all_root_spans.reserve(nv);
      for (size_t r = 0; r < nv; ++r) {
        if (root_hi[r] > m.val_offset[r])
          all_root_spans.push_back(
              {m.val_offset[r], root_hi[r], static_cast<uint32_t>(r)});
      }
      sort_id_spans(all_root_spans);
      all_root_spans_disjoint = find_span_overlap(all_root_spans) == nullptr;
      // CSR index of positive-size values sharing each storage root, sorted by
      // ValueId so conflict checks only inspect same-root candidates when all
      // root spans are disjoint (O(alias group size) instead of O(nv)).
      root_head.assign(nv + 1, 0);
      if (all_root_spans_disjoint) {
        for (size_t id = 0; id < nv; ++id) {
          if (m.types[id].storage_doubles() > 0) ++root_head[root[id] + 1];
        }
        for (size_t r = 0; r < nv; ++r) root_head[r + 1] += root_head[r];
        root_members.resize(root_head[nv]);
        std::vector<uint32_t> cur = root_head;
        for (size_t id = 0; id < nv; ++id) {
          if (m.types[id].storage_doubles() > 0)
            root_members[cur[root[id]]++] = static_cast<uint32_t>(id);
        }
      }
      return true;
    }

    bool overlaps(ValueId a, ValueId b) const {
      const int64_t la = m.types[a.v].storage_doubles();
      const int64_t lb = m.types[b.v].storage_doubles();
      if (la <= 0 || lb <= 0) return false;
      return adj_offsets_overlap(m.val_offset[a.v], la, m.val_offset[b.v], lb);
    }

    STANLI_V_COLD bool check_copy_group(FuncId fn_id, RegionId r, OpId oi,
                                        const char* label, const ValueId* src,
                                        const ValueId* dst, size_t n) {
      for (size_t j = 0; j < n; ++j) {
        if (m.val_offset[dst[j].v] == m.val_offset[src[j].v]) continue;
        for (size_t k = j + 1; k < n; ++k)
          if (overlaps(dst[j], src[k]))
            return v.failf(fn_id, r, oi,
                           "%s copy aliasing: dst[%zu] (ValueId %u) overlaps "
                           "later src[%zu] (ValueId %u)",
                           label, j, u(dst[j].v), k, u(src[k].v));
      }
      return true;
    }

    static bool bit_test(const Bits& b, uint32_t id) {
      return (b[id >> 6] & (uint64_t{1} << (id & 63))) != 0;
    }
    void set_bit(uint32_t id) {
      set_word(id >> 6, live[id >> 6] | (uint64_t{1} << (id & 63)));
    }
    void clr_bit(uint32_t id) {
      set_word(id >> 6, live[id >> 6] & ~(uint64_t{1} << (id & 63)));
    }
    void set_word(uint32_t w, uint64_t val) {
      if (live[w] != val) {
        wtrail.push_back({w, live[w]});
        live[w] = val;
      }
    }
    void rollback_w(size_t mark) { undo_trail(wtrail, live, mark); }
    std::vector<WordSave> snap_and_rollback_w(size_t mark) {
      std::vector<WordSave> out;
      if (wtrail.size() == mark) return out;
      if (++cur_wgen == 0) {
        std::fill(seen_wgen.begin(), seen_wgen.end(), 0);
        cur_wgen = 1;
      }
      out.reserve(wtrail.size() - mark);
      for (size_t i = mark; i < wtrail.size(); ++i) {
        const uint32_t w = wtrail[i].w;
        if (seen_wgen[w] != cur_wgen) {
          seen_wgen[w] = cur_wgen;
          out.push_back({w, live[w]});
        }
      }
      rollback_w(mark);
      return out;
    }
    bool apply_or_w(const std::vector<WordSave>& delta) {
      bool changed = false;
      for (const auto [w, val] : delta) {
        const uint64_t next = live[w] | val;
        if (next != live[w]) {
          wtrail.push_back({w, live[w]});
          live[w] = next;
          changed = true;
        }
      }
      return changed;
    }
    bool merge_or_delta(std::vector<WordSave>& dst,
                        const std::vector<WordSave>& src) {
      if (src.empty()) return false;
      for (uint32_t i = 0; i < static_cast<uint32_t>(dst.size()); ++i)
        wpos[dst[i].w] = i;
      bool changed = false;
      for (const auto [w, val] : src) {
        const uint32_t di = wpos[w];
        if (di != UINT32_MAX) {
          const uint64_t next = dst[di].val | val;
          if (next != dst[di].val) {
            dst[di].val = next;
            changed = true;
          }
        } else {
          const uint64_t next = live[w] | val;
          if (next != live[w]) {
            dst.push_back({w, next});
            changed = true;
          }
        }
      }
      for (const auto [w, val] : dst) wpos[w] = UINT32_MAX;
      return changed;
    }

    Bits collect_cross_fn_live() {
      // Values defined in non-Bwd functions and read at runtime by Bwd must
      // stay live across the whole defining function. Exclude values defined
      // inside Bwd itself so backward-local slots may be reused in forward
      // functions.
      v.build_non_bwd_defs();
      Bits out(nw, 0);
      for (const Function& f : m.functions) {
        if (f.role != FunctionRole::Bwd) continue;
        v.walk_subtree_ops(f.body, [&](RegionId, OpId, const Op& op) {
          for (int k = 0; k < op.n_in; ++k) {
            const ValueId id = m.in(op, k);
            if (!is_cell_operand(op, k) &&
                !is_unused_primal_operand(m, op, k) && id.valid() &&
                id.v < v.non_bwd_defs.size() && v.non_bwd_defs[id.v])
              out[id.v >> 6] |= (uint64_t{1} << (id.v & 63));
          }
          return true;
        });
      }
      return out;
    }

    STANLI_V_COLD bool check_def_vs_live(FuncId fn_id, RegionId r, OpId oi,
                                         const Op* op, ValueId def) {
      if (m.types[def.v].storage_doubles() <= 0) return true;
      const int64_t def_off = m.val_offset[def.v];
      const bool is_check_alias = op && op->kind == OpKind::CheckIndex &&
                                  op->n_in == 1 && op->n_out == 1 &&
                                  m.val_offset[m.in(*op, 0).v] == def_off &&
                                  m.types[m.in(*op, 0).v].storage_doubles() ==
                                      m.types[def.v].storage_doubles();
      auto check_candidate = [&](uint32_t lv) -> bool {
        if (lv == def.v) return true;
        if (is_check_alias && m.val_offset[lv] == def_off &&
            m.types[lv].storage_doubles() == m.types[def.v].storage_doubles()) {
          return true;
        }
        if (overlaps(def, ValueId{lv})) {
          return v.failf(fn_id, r, oi,
                         "storage liveness conflict: ValueId %u overlaps live "
                         "ValueId %u",
                         u(def.v), u(lv));
        }
        return true;
      };
      if (all_root_spans_disjoint) {
        const uint32_t rt = root[def.v];
        for (uint32_t idx = root_head[rt]; idx < root_head[rt + 1]; ++idx) {
          const uint32_t lv = root_members[idx];
          if (bit_test(live, lv) && !check_candidate(lv)) return false;
        }
        return true;
      }
      for (size_t w = 0; w < nw; ++w) {
        uint64_t x = live[w];
        while (x != 0) {
          const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(x));
          if (!check_candidate(static_cast<uint32_t>((w << 6) + bit)))
            return false;
          x &= x - 1;
        }
      }
      return true;
    }

    bool walk_if(FuncId fn_id, const Op& op, bool check) {
      for (int k = 0; k < op.n_out; ++k) clr_bit(m.out(op, k).v);
      const size_t mark = wtrail.size();
      std::vector<WordSave> br_delta[2];
      for (int br = 0; br < 2; ++br) {
        const RegionId br_id = op.region_id(br);
        const Region& br_reg = m.regions[br_id.v];
        if (check && op.n_out > 0 && !br_reg.ops.empty()) {
          const Op y = m.op(br_reg.ops.back());
          if (y.kind == OpKind::Yield && y.n_in == op.n_out) {
            if (!check_copy_group(fn_id, br_id, br_reg.ops.back(), "If",
                                  &m.operands[y.first_in],
                                  &m.operands[op.first_out],
                                  static_cast<size_t>(op.n_out)))
              return false;
          }
        }
        if (!walk_region(fn_id, br_id, check)) return false;
        br_delta[br] = snap_and_rollback_w(mark);
      }
      // Merge br_delta[0] | br_delta[1] against live (branch_out).
      for (uint32_t i = 0; i < static_cast<uint32_t>(br_delta[0].size()); ++i)
        wpos[br_delta[0][i].w] = i;
      for (const auto [w, e_val] : br_delta[1]) {
        const uint32_t ti = wpos[w];
        const uint64_t joined =
            (ti != UINT32_MAX ? br_delta[0][ti].val : live[w]) | e_val;
        if (ti != UINT32_MAX) wpos[w] = UINT32_MAX;
        set_word(w, joined);
      }
      for (const auto [w, t_val] : br_delta[0]) {
        if (wpos[w] != UINT32_MAX) {
          set_word(w, t_val | live[w]);
          wpos[w] = UINT32_MAX;
        }
      }
      set_bit(m.in(op, 0).v);
      return true;
    }

    bool walk_for(FuncId fn_id, RegionId r, OpId oi, const Op& op, bool check) {
      const RegionId body_id = op.region_id(0);
      const Region& body = m.regions[body_id.v];
      const bool is_rev = (op.law & kForReverse) != 0;
      if (!is_rev) {
        const size_t n_carry = static_cast<size_t>(op.n_out);
        if (check && n_carry > 0) {
          // For back-edge Yield runs as a parallel assignment in both the
          // interpreter and JIT, so only sequential init/exit copies are
          // checked for aliasing here.
          if (!check_copy_group(fn_id, r, oi, "For init",
                                &m.operands[op.first_in + 2],
                                body.args.data() + 1, n_carry) ||
              !check_copy_group(fn_id, r, oi, "For exit", body.args.data() + 1,
                                &m.operands[op.first_out], n_carry))
            return false;
        }
        for (int k = 0; k < op.n_out; ++k) clr_bit(m.out(op, k).v);
      }
      for (int iter = 0; iter < 8; ++iter) {
        const size_t mark = wtrail.size();
        if (!walk_region(fn_id, body_id, false)) return false;
        if (!is_rev)
          for (ValueId a : body.args) clr_bit(a.v);
        std::vector<WordSave> delta = snap_and_rollback_w(mark);
        if (!apply_or_w(delta)) break;
      }
      if (check) {
        const size_t mark = wtrail.size();
        if (!walk_region(fn_id, body_id, true)) return false;
        rollback_w(mark);
      }
      const int n_live = is_rev ? 1 : op.n_in;
      for (int k = 0; k < n_live; ++k) set_bit(m.in(op, k).v);
      return true;
    }

    bool walk_while(FuncId fn_id, RegionId r, OpId oi, const Op& op,
                    bool check) {
      const RegionId rb_id = op.region_id(0);
      const RegionId ra_id = op.region_id(1);
      const Region& rb = m.regions[rb_id.v];
      const Region& ra = m.regions[ra_id.v];
      if (check) {
        if (op.n_in > 0 &&
            !check_copy_group(fn_id, r, oi, "While init",
                              &m.operands[op.first_in], rb.args.data(),
                              static_cast<size_t>(op.n_in)))
          return false;
        if (!rb.ops.empty()) {
          const Op yb = m.op(rb.ops.back());
          if (yb.kind == OpKind::Yield && yb.n_in == 1 + op.n_out &&
              op.n_out > 0) {
            if (!check_copy_group(fn_id, rb_id, rb.ops.back(), "While exit",
                                  &m.operands[yb.first_in + 1],
                                  &m.operands[op.first_out],
                                  static_cast<size_t>(op.n_out)) ||
                !check_copy_group(fn_id, rb_id, rb.ops.back(),
                                  "While after-arg",
                                  &m.operands[yb.first_in + 1], ra.args.data(),
                                  static_cast<size_t>(op.n_out)))
              return false;
          }
        }
      }
      for (int k = 0; k < op.n_out; ++k) clr_bit(m.out(op, k).v);
      std::vector<WordSave> rb_delta, ra_delta;
      auto step_reg = [&](RegionId rid, const Region& rg,
                          const std::vector<WordSave>& delta, bool chk,
                          std::vector<WordSave>* out) {
        const size_t mark = wtrail.size();
        apply_or_w(delta);
        if (!walk_region(fn_id, rid, chk)) return false;
        if (out) {
          for (ValueId a : rg.args) clr_bit(a.v);
          *out = snap_and_rollback_w(mark);
        } else {
          rollback_w(mark);
        }
        return true;
      };
      for (int iter = 0; iter < 8; ++iter) {
        std::vector<WordSave> to_rb, to_ra;
        if (!step_reg(ra_id, ra, ra_delta, false, &to_rb) ||
            !step_reg(rb_id, rb, rb_delta, false, &to_ra))
          return false;
        const bool ch_rb = merge_or_delta(rb_delta, to_rb);
        const bool ch_ra = merge_or_delta(ra_delta, to_ra);
        if (!ch_rb && !ch_ra) break;
      }
      if (check && (!step_reg(ra_id, ra, ra_delta, true, nullptr) ||
                    !step_reg(rb_id, rb, rb_delta, true, nullptr)))
        return false;
      apply_or_w(rb_delta);
      for (int k = 0; k < op.n_in; ++k) set_bit(m.in(op, k).v);
      return true;
    }

    STANLI_V_COLD bool walk_region(FuncId fn_id, RegionId r, bool check) {
      const Region& reg = m.regions[r.v];
      for (size_t pos = reg.ops.size(); pos-- > 0;) {
        const OpId oi = reg.ops[pos];
        const Op op = m.op(oi);
        if (check) {
          for (int k = 0; k < op.n_out; ++k) {
            if (!check_def_vs_live(fn_id, r, oi, &op, m.out(op, k)))
              return false;
          }
        }
        if (op.kind == OpKind::If) {
          if (!walk_if(fn_id, op, check)) return false;
          continue;
        }
        if (op.kind == OpKind::For) {
          if (!walk_for(fn_id, r, oi, op, check)) return false;
          continue;
        }
        if (op.kind == OpKind::While) {
          if (!walk_while(fn_id, r, oi, op, check)) return false;
          continue;
        }
        for (int k = 0; k < op.n_out; ++k) clr_bit(m.out(op, k).v);
        for (int k = 0; k < op.n_in; ++k) {
          if (!is_cell_operand(op, k) && !is_unused_primal_operand(m, op, k))
            set_bit(m.in(op, k).v);
        }
      }
      if (check) {
        for (ValueId a : reg.args) {
          if (!check_def_vs_live(fn_id, r, {}, nullptr, a)) return false;
        }
      }
      for (ValueId a : reg.args) clr_bit(a.v);
      return true;
    }
  };

  // Independently checks Core-stage storage_of / val_offset bounds, disjoint
  // roots, backward liveness non-interference (F02), and sequential-vs-parallel
  // copy-group aliasing (F32).
  STANLI_V_COLD bool verify_storage_layout() {
    if (m.val_offset.empty() && m.storage_of.empty()) return true;
    const size_t nv = m.types.size();
    if (!m.storage_of.empty() && m.storage_of.size() != nv)
      return failf({}, {}, {}, "storage_of size (%lld) != types size (%lld)",
                   ll(m.storage_of.size()), ll(nv));
    if (m.val_offset.size() != nv)
      return failf({}, {}, {}, "val_offset size (%lld) != types size (%lld)",
                   ll(m.val_offset.size()), ll(nv));
    if (m.n_vals < 0) return fail("negative n_vals");

    StorageLiveness sl(*this, nv);
    if (!sl.build_roots_and_spans()) return false;
    const StorageLiveness::Bits cross_fn_live = sl.collect_cross_fn_live();
    for (uint32_t fi = 0; fi < static_cast<uint32_t>(m.functions.size());
         ++fi) {
      const Function& f = m.functions[fi];
      std::fill(sl.live.begin(), sl.live.end(), 0);
      sl.wtrail.clear();
      for (ValueId res : f.results) sl.set_bit(res.v);
      if (f.role != FunctionRole::Bwd) {
        for (size_t i = 0; i < sl.nw; ++i) sl.live[i] |= cross_fn_live[i];
      }
      if (!sl.walk_region(FuncId{fi}, f.body, true)) return false;
    }
    return true;
  }
  // (via whole-cell AdjZero, kAdjZeroPrefix, AdjAccum.Assign, or kAdjOverwrite)
  // on every control-flow path before any read (including implicit compensation
  // cell reads) or accumulating write, and that every parameter cell is
  // initialized before function exit.
  struct AdjDefInitCtx {
    struct RangeInit {
      ValueId lo{};
      ValueId hi{};
      ValueId lse_vec{};
      bool valid = false;
      bool lse_popped = false;
    };
    struct SavedCell {
      uint32_t c;
      uint8_t init;
      RangeInit range;
    };

    Verifier& v;
    FuncId fn_id;
    const Function& f;
    uint32_t nc;
    const std::vector<int64_t>& cell_len;
    std::vector<uint8_t> init;
    std::vector<RangeInit> rinit;
    std::vector<OpId> def_op;
    std::vector<IdSpan> cells_by_lo;
    std::vector<IdSpan> cells_by_hi;
    // Undo trails avoid O(nc) copies and merges on every If/For/While region.
    std::vector<std::pair<uint32_t, uint8_t>> init_trail;
    std::vector<std::pair<uint32_t, RangeInit>> range_trail;
    std::vector<uint32_t> seen_gen;
    std::vector<uint32_t> t_pos;
    uint32_t cur_gen = 0;

    AdjDefInitCtx(Verifier& ver, FuncId fid, const Function& fn)
        : v(ver),
          fn_id(fid),
          f(fn),
          nc(fn.n_adj_cells),
          cell_len(ver.cur_cell_len),
          init(nc, 0),
          rinit(nc),
          def_op(ver.m.types.size()),
          cells_by_lo(nc),
          cells_by_hi(nc),
          seen_gen(nc, 0),
          t_pos(nc, UINT32_MAX) {
      for (uint32_t c = 0; c < nc; ++c) {
        if (f.adj_cell_offset[c] + cell_len[c] <= f.n_adj_entry) init[c] = 1;
        cells_by_lo[c] = {f.adj_cell_offset[c], 0, c};
        cells_by_hi[c] = {f.adj_cell_offset[c] + cell_len[c], 0, c};
      }
      index_defs(f.body);
      // Sorted cell indices for O(log nc + |hits|) prefix and range AdjZero
      // updates instead of scanning all nc cells per op.
      sort_id_spans(cells_by_lo);
      sort_id_spans(cells_by_hi);
    }

    bool has_def(ValueId x) const {
      return x.valid() && x.v < def_op.size() && def_op[x.v].valid();
    }

    void index_defs(RegionId r) {
      v.walk_subtree_ops(r, [&](RegionId, OpId oi, const Op& op) {
        for (int k = 0; k < op.n_out; ++k) {
          const ValueId ov = v.m.out(op, k);
          if (ov.v < def_op.size()) def_op[ov.v] = oi;
        }
        return true;
      });
    }

    uint32_t cell_of(ValueId val) const {
      if (!v.has_adj_cell(f, val)) return kNone;
      return f.val_to_adj_cell[val.v];
    }

    static bool range_eq(const RangeInit& a, const RangeInit& b) {
      return a.valid == b.valid && a.lse_popped == b.lse_popped &&
             a.lo.v == b.lo.v && a.hi.v == b.hi.v && a.lse_vec.v == b.lse_vec.v;
    }

    bool is_matching_ranged_lse(const Op& op, uint32_t c,
                                const RangeInit& ri) const {
      if (!ri.valid || op.kind != OpKind::CallKernel ||
          (op.sub != static_cast<uint16_t>(KernelCall::BackwardPop) &&
           op.sub != static_cast<uint16_t>(KernelCall::BackwardRead)) ||
          (op.flags & kCompensated) != 0 || op.law != 3 || op.n_in < 6 ||
          !seq_lse::is_lse_site(v.m, op.aux)) {
        return false;
      }
      return cell_of(v.m.in(op, 0)) == c && cell_of(v.m.in(op, 1)) != c &&
             cell_of(v.m.in(op, 2)) != c && v.m.in(op, 4).v == ri.lo.v &&
             v.m.in(op, 5).v == ri.hi.v;
    }

    bool find_fwd_lse(RegionId cr, ValueId lse_vec, ValueId k_out) const {
      for (OpId oi : v.m.regions[cr.v].ops) {
        const Op q = v.m.op(oi);
        if (seq_lse::is_ranged_lse_call(v.m, def_op, q, lse_vec, k_out,
                                        /*allow_bwd=*/false)) {
          return true;
        }
        for (int k = 0; k < q.n_regions; ++k) {
          if (find_fwd_lse(q.region_id(k), lse_vec, k_out)) return true;
        }
      }
      return false;
    }

    // Dynamic InsertPull on a RangeInit cell is only allowed when it matches
    // the proven sequential-Insert + While -> OP_LOG_SUM_EXP(1, k_out) pattern:
    // - ri.lo and ri.hi are outputs of a TapePopF64/TapeReadF64 op (matching
    //   the BackwardPop(OP_LOG_SUM_EXP) on ri.lse_vec);
    // - ri.lse_vec is output 1 of a While starting at const K >= 2 (fed by
    //   chain[0..K-1] Inserts) with body step k_next = k + 1 and Insert at
    //   k_next - 1, feeding a Forward/ForwardSaveScratch OP_LOG_SUM_EXP(1,
    //   k_out);
    // - InsertPull reads src = one of those Inserts at its matching index.
    bool is_proven_dynamic_range_pull(const Op& op, uint32_t c,
                                      const RangeInit& ri) const {
      if (!ri.valid || !ri.lse_popped || !has_def(ri.lse_vec) ||
          !has_def(ri.lo) || !has_def(ri.hi))
        return false;
      const Op lo_op = v.m.op(def_op[ri.lo.v]);
      const Op hi_op = v.m.op(def_op[ri.hi.v]);
      if ((lo_op.kind != OpKind::TapePopF64 &&
           lo_op.kind != OpKind::TapeReadF64) ||
          (hi_op.kind != OpKind::TapePopF64 &&
           hi_op.kind != OpKind::TapeReadF64) ||
          def_op[ri.lo.v].v != def_op[ri.hi.v].v)
        return false;
      const Op wop = v.m.op(def_op[ri.lse_vec.v]);
      if (wop.kind != OpKind::While || wop.n_in != 3 || wop.n_out != 3 ||
          wop.n_regions != 2 || v.m.out(wop, 1).v != ri.lse_vec.v)
        return false;
      double k_init_v = 0.0;
      if (!seq_lse::const_exact(v.m, def_op, v.m.in(wop, 0), &k_init_v) ||
          k_init_v < 2.0 || k_init_v > 16.0 || k_init_v != std::floor(k_init_v))
        return false;
      const int64_t k_init = static_cast<int64_t>(k_init_v);
      const ValueId k_out = v.m.out(wop, 0);
      // Verify ri.lse_vec feeds a Forward/ForwardSaveScratch OP_LOG_SUM_EXP
      // with bounds (1.0, k_out).
      if (!find_fwd_lse(f.body, ri.lse_vec, k_out)) return false;
      // Walk the pre-loop Insert chain backwards from wop.in(1).
      const ValueId src = v.m.in(op, 1);
      const ValueId idx = v.m.in(op, 2);
      ValueId cur = v.m.in(wop, 1);
      for (int64_t t = k_init - 1; t >= 0; --t) {
        if (!has_def(cur)) return false;
        const Op ins = v.m.op(def_op[cur.v]);
        if (!seq_lse::is_plain_insert(ins) || ins.n_out != 1 ||
            cell_of(cur) != c)
          return false;
        double ins_idx = 0.0;
        if (!seq_lse::const_exact(v.m, def_op, v.m.in(ins, 1), &ins_idx) ||
            ins_idx != static_cast<double>(t))
          return false;
        if (cur.v == src.v) {
          return seq_lse::is_const_eq(v.m, def_op, idx, ins_idx);
        }
        cur = v.m.in(ins, 0);
      }
      // Otherwise src must be the While body's conditional Insert at k_next-1.
      ValueId ins_v{};
      RegionId then_r{};
      ValueId ins_idx_v{};
      if (!seq_lse::match_while_body_insert(v.m, def_op, wop.region_id(1),
                                            /*strict=*/false, &ins_v, &then_r,
                                            &ins_idx_v) ||
          src.v != ins_v.v)
        return false;
      // Match pull index: ISub(IAdd(k_prev, 1), 1) where k_prev is a While
      // backward-loop counter arg, or (when remat_tape is ablated) the exact
      // TapePopF64/TapeReadF64 output whose matching TapePushF64 in the
      // forward While body's then-branch pushed ins_idx_v at the same slot.
      const ValueId sidx = seq_lse::strip_check(v.m, def_op, idx);
      if (!has_def(sidx)) return false;
      const OpId sd_oi = def_op[sidx.v];
      const Op sd = v.m.op(sd_oi);
      if (sd.kind == OpKind::TapePopF64 || sd.kind == OpKind::TapeReadF64) {
        if (sd_oi.v == def_op[ri.lo.v].v) return false;
        int out_k = -1;
        for (int k = 0; k < sd.n_out; ++k) {
          if (v.m.out(sd, k).v == sidx.v) {
            out_k = k;
            break;
          }
        }
        if (out_k < 0) return false;
        // Find the region directly containing sd_oi and confirm exact LIFO
        // positional correspondence against the trailing F64 tape pushes of
        // then_r (with no nested control flow or intervening tape ops on
        // either side).
        RegionId pop_r{};
        bool in_fwd_while = false;
        v.walk_subtree_ops(f.body, [&](RegionId cr, OpId qoi, const Op&) {
          if (qoi.v == sd_oi.v) {
            pop_r = cr;
            return false;
          }
          return true;
        });
        for (int k = 0; k < wop.n_regions; ++k) {
          v.walk_subtree_ops(wop.region_id(k),
                             [&](RegionId, OpId qoi, const Op&) {
                               if (qoi.v == sd_oi.v) {
                                 in_fwd_while = true;
                                 return false;
                               }
                               return true;
                             });
        }
        if (!pop_r.valid() || in_fwd_while || !then_r.valid()) return false;
        struct TapeItem {
          OpId oi;
          int64_t words = 0;
          bool is_push_pop = false;
        };
        std::vector<TapeItem> fwd_items;
        for (OpId poi : v.m.regions[then_r.v].ops) {
          const Op pop = v.m.op(poi);
          if (pop.n_regions > 0) return false;
          if (pop.kind == OpKind::TapePopF64 ||
              pop.kind == OpKind::TapeReadF64 ||
              (pop.kind == OpKind::CallKernel &&
               is_backward_kernel_call(pop.sub) &&
               v.kernel_scratch_len(pop) > 0))
            return false;
          if (pop.kind == OpKind::TapePushF64) {
            int64_t w = 0;
            for (int k = 0; k < pop.n_in; ++k) {
              const ValueId pv = v.m.in(pop, k);
              if (pv.v >= v.m.types.size() || v.m.types[pv.v].size() < 1)
                return false;
              w += v.m.types[pv.v].size();
            }
            fwd_items.push_back({poi, w, true});
          } else if (pop.kind == OpKind::Insert && (pop.law & kInsertSaveOld)) {
            fwd_items.push_back({poi, v.insert_save_len(pop), false});
          } else if (pop.kind == OpKind::CallKernel &&
                     pop.sub == static_cast<uint16_t>(
                                    KernelCall::ForwardSaveScratch)) {
            const int64_t sl = v.kernel_scratch_len(pop);
            if (sl > 0) fwd_items.push_back({poi, sl, false});
          }
        }
        std::vector<TapeItem> bwd_items;
        bool reached_sd = false;
        for (OpId qoi : v.m.regions[pop_r.v].ops) {
          const Op qop = v.m.op(qoi);
          if (qop.n_regions > 0) return false;
          if (qop.kind == OpKind::TapePushF64 ||
              (qop.kind == OpKind::Insert && (qop.law & kInsertSaveOld)) ||
              (qop.kind == OpKind::CallKernel &&
               qop.sub ==
                   static_cast<uint16_t>(KernelCall::ForwardSaveScratch) &&
               v.kernel_scratch_len(qop) > 0))
            return false;
          if (qop.kind == OpKind::TapePopF64 ||
              qop.kind == OpKind::TapeReadF64) {
            // TapePopF64 and TapeReadF64 advance separate tape cursors.
            if (qop.kind != sd.kind) return false;
            int64_t w = 0;
            for (int k = 0; k < qop.n_out; ++k) {
              const ValueId qv = v.m.out(qop, k);
              if (qv.v >= v.m.types.size() || v.m.types[qv.v].size() < 1)
                return false;
              w += v.m.types[qv.v].size();
            }
            bwd_items.push_back({qoi, w, true});
          } else if (qop.kind == OpKind::CallKernel &&
                     is_backward_kernel_call(qop.sub)) {
            const int64_t sl = v.kernel_scratch_len(qop);
            if (sl > 0) {
              const bool q_read =
                  qop.sub == static_cast<uint16_t>(KernelCall::BackwardRead);
              if (q_read != (sd.kind == OpKind::TapeReadF64)) return false;
              bwd_items.push_back({qoi, sl, false});
            }
          }
          if (qoi.v == sd_oi.v) {
            reached_sd = true;
            break;
          }
        }
        if (!reached_sd || bwd_items.empty() ||
            bwd_items.size() > fwd_items.size())
          return false;
        for (size_t j = 0; j < bwd_items.size(); ++j) {
          if (fwd_items[fwd_items.size() - 1 - j].words != bwd_items[j].words)
            return false;
        }
        const TapeItem& matched =
            fwd_items[fwd_items.size() - bwd_items.size()];
        if (!matched.is_push_pop) return false;
        const Op push_op = v.m.op(matched.oi);
        if (push_op.kind != OpKind::TapePushF64 || push_op.n_in != sd.n_out)
          return false;
        for (int k = 0; k < push_op.n_in; ++k) {
          const ValueId pv = v.m.in(push_op, k);
          const ValueId qv = v.m.out(sd, k);
          if (pv.v >= v.m.types.size() || qv.v >= v.m.types.size() ||
              v.m.types[pv.v].size() != v.m.types[qv.v].size())
            return false;
        }
        const ValueId want_idx = seq_lse::strip_check(v.m, def_op, ins_idx_v);
        const ValueId pushed =
            seq_lse::strip_check(v.m, def_op, v.m.in(push_op, out_k));
        return pushed.v == want_idx.v;
      }
      if (sd.kind != OpKind::Binary ||
          static_cast<BinaryOp>(sd.sub) != BinaryOp::ISub || sd.n_in != 2 ||
          !seq_lse::is_const_eq(v.m, def_op, v.m.in(sd, 1), 1.0))
        return false;
      const ValueId inner = seq_lse::strip_check(v.m, def_op, v.m.in(sd, 0));
      if (!has_def(inner)) return false;
      const Op id_op = v.m.op(def_op[inner.v]);
      return id_op.kind == OpKind::Binary &&
             static_cast<BinaryOp>(id_op.sub) == BinaryOp::IAdd &&
             id_op.n_in == 2 &&
             seq_lse::is_const_eq(v.m, def_op, v.m.in(id_op, 1), 1.0);
    }

    void set_init(uint32_t c, uint8_t val) {
      if (init[c] != val) {
        init_trail.push_back({c, init[c]});
        init[c] = val;
      }
    }

    void set_range(uint32_t c, const RangeInit& val) {
      if (!range_eq(rinit[c], val)) {
        range_trail.push_back({c, rinit[c]});
        rinit[c] = val;
      }
    }

    void rollback(size_t im, size_t rm) {
      undo_trail(init_trail, init, im);
      undo_trail(range_trail, rinit, rm);
    }

    std::vector<SavedCell> snapshot_and_rollback(size_t im, size_t rm) {
      std::vector<SavedCell> saved;
      if (init_trail.size() == im && range_trail.size() == rm) return saved;
      if (++cur_gen == 0) {
        std::fill(seen_gen.begin(), seen_gen.end(), 0);
        cur_gen = 1;
      }
      saved.reserve((init_trail.size() - im) + (range_trail.size() - rm));
      auto collect_trail = [&](const auto& trail, size_t mark) {
        for (size_t i = mark; i < trail.size(); ++i) {
          const uint32_t c = trail[i].first;
          if (seen_gen[c] != cur_gen) {
            seen_gen[c] = cur_gen;
            saved.push_back({c, init[c], rinit[c]});
          }
        }
      };
      collect_trail(init_trail, im);
      collect_trail(range_trail, rm);
      rollback(im, rm);
      return saved;
    }

    void merge_cell(uint32_t c, uint8_t t_i, const RangeInit& t_r, uint8_t e_i,
                    const RangeInit& e_r) {
      const uint8_t joined = t_i & e_i;
      set_init(c, joined);
      if (joined) {
        set_range(c, {});
      } else if (t_r.valid && e_r.valid && t_r.lo.v == e_r.lo.v &&
                 t_r.hi.v == e_r.hi.v) {
        set_range(c,
                  {t_r.lo, t_r.hi,
                   (t_r.lse_vec.v == e_r.lse_vec.v) ? t_r.lse_vec : ValueId{},
                   true, t_r.lse_popped && e_r.lse_popped});
      } else if (t_i && e_r.valid) {
        set_range(c, e_r);
      } else if (e_i && t_r.valid) {
        set_range(c, t_r);
      } else {
        set_range(c, {});
      }
    }

    void mark_range_init(int64_t lo, int64_t hi) {
      auto it = std::lower_bound(
          cells_by_lo.begin(), cells_by_lo.end(), lo,
          [](const IdSpan& s, int64_t target) { return s.lo < target; });
      for (; it != cells_by_lo.end() && it->lo <= hi; ++it) {
        const uint32_t c = it->id;
        if (it->lo + cell_len[c] <= hi) {
          set_init(c, 1);
          set_range(c, {});
        }
      }
    }

    bool check_if_op(const Op& op, bool& reachable) {
      const size_t im = init_trail.size();
      const size_t rm = range_trail.size();
      bool t_reach = true, e_reach = true;
      if (!check_region(op.region_id(0), t_reach)) return false;
      std::vector<SavedCell> t_saved = snapshot_and_rollback(im, rm);
      if (!check_region(op.region_id(1), e_reach)) return false;
      std::vector<SavedCell> e_saved = snapshot_and_rollback(im, rm);
      if (t_reach && e_reach) {
        for (uint32_t i = 0; i < static_cast<uint32_t>(t_saved.size()); ++i)
          t_pos[t_saved[i].c] = i;
        for (const SavedCell& e : e_saved) {
          const uint32_t ti = t_pos[e.c];
          if (ti != UINT32_MAX) {
            merge_cell(e.c, t_saved[ti].init, t_saved[ti].range, e.init,
                       e.range);
            t_pos[e.c] = UINT32_MAX;
          } else {
            merge_cell(e.c, init[e.c], rinit[e.c], e.init, e.range);
          }
        }
        for (const SavedCell& t : t_saved) {
          if (t_pos[t.c] != UINT32_MAX) {
            merge_cell(t.c, t.init, t.range, init[t.c], rinit[t.c]);
            t_pos[t.c] = UINT32_MAX;
          }
        }
      } else if (t_reach || e_reach) {
        for (const SavedCell& s : (t_reach ? t_saved : e_saved)) {
          set_init(s.c, s.init);
          set_range(s.c, s.range);
        }
      } else {
        reachable = false;
      }
      return true;
    }

    bool check_reads(RegionId r, OpId oi, const Op& op,
                     const AdjOpEffects& eff) {
      // Check all adjoint reads first (including implicit compensation-cell
      // reads for kCompensated ops).
      for (uint32_t c : eff.reads) {
        if (init[c]) continue;
        bool allowed = false;
        if (op.kind == OpKind::AdjAccum &&
            static_cast<AdjMode>(op.sub) == AdjMode::InsertPull &&
            op.n_in == 3 && (op.flags & kCompensated) == 0 &&
            cell_of(v.m.in(op, 1)) == c && cell_of(v.m.in(op, 0)) != c &&
            rinit[c].valid && rinit[c].lse_popped) {
          const ValueId dst_v = v.m.in(op, 0);
          const ValueId idx_v_id = v.m.in(op, 2);
          const bool is_run = (op.law & kInsertRun) != 0;
          const int64_t len =
              (dst_v.v < v.m.types.size()) ? v.m.types[dst_v.v].size() : 0;
          if (idx_v_id.v < v.m.types.size() &&
              v.m.types[idx_v_id.v].size() == 1 && len >= 1 &&
              (is_run || len == 1)) {
            double lo_v = 0.0, hi_v = 0.0, idx_v = 0.0;
            if (seq_lse::const_exact(v.m, def_op, rinit[c].lo, &lo_v) &&
                seq_lse::const_exact(v.m, def_op, rinit[c].hi, &hi_v) &&
                seq_lse::const_exact(v.m, def_op, idx_v_id, &idx_v)) {
              allowed = std::isfinite(lo_v) && std::isfinite(hi_v) &&
                        std::isfinite(idx_v) && lo_v <= hi_v &&
                        idx_v >= lo_v - 1.0 &&
                        idx_v + static_cast<double>(len) <= hi_v;
            } else if (!is_run) {
              allowed = is_proven_dynamic_range_pull(op, c, rinit[c]);
            }
          }
        }
        if (allowed) continue;
        if ((op.flags & kCompensated) != 0) {
          for (const AdjOpEffects::Write& w : eff.writes) {
            if (w.cell < f.comp_cell.size() && f.comp_cell[w.cell] == c) {
              return v.failf(fn_id, r, oi,
                             "kCompensated op reads uninitialized compensation "
                             "cell %u",
                             u(c));
            }
          }
        }
        return v.failf(fn_id, r, oi, "op reads uninitialized adjoint cell %u",
                       u(c));
      }
      return true;
    }

    void mark_writes_init(const AdjOpEffects& eff) {
      for (const AdjOpEffects::Write& w : eff.writes) {
        const int64_t lo = f.adj_cell_offset[w.cell];
        mark_range_init(lo, lo + cell_len[w.cell]);
      }
    }

    void apply_adj_zero(const Op& op, const AdjOpEffects& eff) {
      if (eff.prefix_zero_len >= 0) {
        for (const IdSpan& s : cells_by_hi) {
          if (s.lo > eff.prefix_zero_len) break;
          set_init(s.id, 1);
          set_range(s.id, {});
        }
      } else if ((op.law & kAdjZeroRange) != 0) {
        // Partial range zero does not establish whole-cell initialization;
        // track the exact bound pair so only matching ranged LSE backward
        // pops (and subsequent InsertPull reads) may touch this cell.
        for (const AdjOpEffects::Write& w : eff.writes) {
          if (!init[w.cell])
            set_range(w.cell,
                      {v.m.in(op, 1), v.m.in(op, 2), ValueId{}, true, false});
        }
      } else if (eff.unconditional_overwrite && eff.can_overwrite) {
        mark_writes_init(eff);
      }
    }

    bool check_writes(RegionId r, OpId oi, const Op& op,
                      const AdjOpEffects& eff) {
      if (eff.writes.empty()) return true;
      const bool ow =
          eff.unconditional_overwrite || (op.flags & kAdjOverwrite) != 0;
      if (ow) {
        if (!eff.can_overwrite)
          return v.fail("kAdjOverwrite/Assign does not cover full adjoint cell",
                        fn_id, r, oi);
        mark_writes_init(eff);
        return true;
      }
      for (const AdjOpEffects::Write& w : eff.writes) {
        if (init[w.cell]) continue;
        if (is_matching_ranged_lse(op, w.cell, rinit[w.cell])) {
          RangeInit next = rinit[w.cell];
          next.lse_popped = true;
          next.lse_vec = v.m.in(op, 0);
          set_range(w.cell, next);
          continue;
        }
        return v.failf(fn_id, r, oi,
                       "op accumulates into uninitialized adjoint cell %u",
                       u(w.cell));
      }
      return true;
    }

    STANLI_V_COLD bool check_region(RegionId r, bool& reachable) {
      for (OpId oi : v.m.regions[r.v].ops) {
        if (!reachable) break;
        const Op op = v.m.op(oi);
        if (op.kind == OpKind::Reject || op.kind == OpKind::FatalError) {
          reachable = false;
          break;
        }
        if (op.kind == OpKind::If) {
          if (!check_if_op(op, reachable)) return false;
          continue;
        }
        if (op.kind == OpKind::For || op.kind == OpKind::While) {
          for (int k = 0; k < op.n_regions; ++k) {
            const size_t im = init_trail.size();
            const size_t rm = range_trail.size();
            bool loop_reach = true;
            if (!check_region(op.region_id(k), loop_reach)) return false;
            rollback(im, rm);
          }
          continue;
        }
        const AdjOpEffects eff = decode_adj_op_effects(v.m, f, cell_len, op);
        if (!check_reads(r, oi, op, eff)) return false;
        if (op.kind == OpKind::AdjZero) {
          apply_adj_zero(op, eff);
          continue;
        }
        if (!check_writes(r, oi, op, eff)) return false;
      }
      return true;
    }

    bool run() {
      bool reachable = true;
      if (!check_region(f.body, reachable)) return false;
      if (reachable)
        for (ValueId p : f.params) {
          const uint32_t c = cell_of(p);
          if (c != kNone && !init[c])
            return v.failf(fn_id, f.body, {},
                           "parameter adjoint cell %u may be uninitialized at "
                           "function exit",
                           u(c));
        }
      return true;
    }
  };

  STANLI_V_COLD bool verify_adj_definite_init(FuncId fn_id, const Function& f) {
    AdjDefInitCtx ctx(*this, fn_id, f);
    return ctx.run();
  }

  // Verifies Part 2C contract: any value defined by an op stamped with
  // OpFlags::kRequiresCompensatedAdjoint whose adjoint cell receives loop
  // updates in a Bwd function must receive compensated adjoint accumulation.
  STANLI_V_COLD bool verify_compensated_adjoint_contract() {
    std::vector<ValueId> required_vals;
    walk_non_bwd_regions([](const Region&) {},
                         [&](const Op& op) {
                           if ((op.flags & kRequiresCompensatedAdjoint) != 0) {
                             for (int k = 0; k < op.n_out; ++k)
                               required_vals.push_back(m.out(op, k));
                           }
                         });
    if (required_vals.empty()) return true;

    for (uint32_t fi = 0; fi < static_cast<uint32_t>(m.functions.size());
         ++fi) {
      const Function& bwd = m.functions[fi];
      if (bwd.role != FunctionRole::Bwd && bwd.role != FunctionRole::FwdBwd)
        continue;
      std::vector<uint8_t> req_cells(bwd.n_adj_cells, 0);
      size_t n_req = 0;
      for (ValueId v : required_vals) {
        if (has_adj_cell(bwd, v)) {
          const uint32_t c = bwd.val_to_adj_cell[v.v];
          if (c < bwd.n_adj_cells && !req_cells[c]) {
            req_cells[c] = 1;
            ++n_req;
          }
        }
      }
      if (n_req == 0) continue;

      struct CellUpdate {
        bool has_compensated = false;
        OpId uncomp_op;
        RegionId uncomp_reg;
      };
      std::vector<CellUpdate> updates(bwd.n_adj_cells);
      const std::vector<int64_t> bwd_cell_len =
          compute_adj_cell_lengths(m, bwd);

      std::vector<int> cell_zero_depth(bwd.n_adj_cells, 0);
      auto record_reset =
          [&](uint32_t c, int depth,
              std::vector<std::pair<uint32_t, int>>& saved_zero) {
            if (c >= bwd.n_adj_cells || !req_cells[c]) return;
            saved_zero.push_back({c, cell_zero_depth[c]});
            cell_zero_depth[c] = depth;
          };
      auto walk_bwd = [&](auto&& self, RegionId r, int loop_depth) -> void {
        std::vector<std::pair<uint32_t, int>> saved_zero;
        for (OpId oi : m.regions[r.v].ops) {
          const Op op = m.op(oi);
          if (op.kind == OpKind::AdjZero || op.kind == OpKind::AdjAccum ||
              (op.kind == OpKind::CallKernel &&
               is_backward_kernel_call(op.sub))) {
            const AdjOpEffects eff =
                decode_adj_op_effects(m, bwd, bwd_cell_len, op);
            if (op.kind == OpKind::AdjZero && eff.prefix_zero_len >= 0) {
              for (uint32_t c = 0; c < bwd.n_adj_cells; ++c)
                if (bwd.adj_cell_offset[c] + bwd_cell_len[c] <=
                    eff.prefix_zero_len)
                  record_reset(c, loop_depth, saved_zero);
            } else if (eff.can_overwrite &&
                       (eff.unconditional_overwrite ||
                        (op.kind != OpKind::AdjZero &&
                         (op.flags & kAdjOverwrite) != 0))) {
              for (const AdjOpEffects::Write& w : eff.writes)
                record_reset(w.cell, loop_depth, saved_zero);
            }
          }
          if (loop_depth > 0) {
            auto note = [&](ValueId target) {
              if (!has_adj_cell(bwd, target)) return;
              const uint32_t c = bwd.val_to_adj_cell[target.v];
              if (c >= bwd.n_adj_cells || !req_cells[c]) return;
              if (loop_depth <= cell_zero_depth[c]) return;
              CellUpdate& u = updates[c];
              if ((op.flags & kCompensated) != 0 &&
                  has_comp_cell(bwd, target)) {
                u.has_compensated = true;
              } else if (!u.uncomp_op.valid()) {
                u.uncomp_op = oi;
                u.uncomp_reg = r;
              }
            };
            if (op.kind == OpKind::AdjAccum &&
                static_cast<AdjMode>(op.sub) != AdjMode::Assign) {
              for (int k = 0; k < op.n_in; ++k) {
                if (adj_writes(op, k)) note(m.in(op, k));
              }
            } else if (op.kind == OpKind::CallKernel &&
                       is_backward_kernel_call(op.sub)) {
              const int n_fwd_in = static_cast<int>(op.law);
              const uint8_t amask = m.sites[op.aux].adjoint_mask;
              for (int k = 0; k < n_fwd_in && k < op.n_in && k < 8; ++k)
                if (((amask >> k) & 1u) != 0) note(m.in(op, k));
            }
          }
          const int next_depth =
              loop_depth +
              ((op.kind == OpKind::For || op.kind == OpKind::While) ? 1 : 0);
          for (int k = 0; k < op.n_regions; ++k)
            self(self, op.region_id(k), next_depth);
        }
        for (auto it = saved_zero.rbegin(); it != saved_zero.rend(); ++it)
          cell_zero_depth[it->first] = it->second;
      };
      walk_bwd(walk_bwd, bwd.body, 0);

      for (uint32_t cell = 0; cell < bwd.n_adj_cells; ++cell) {
        const CellUpdate& u = updates[cell];
        if (u.uncomp_op.valid())
          return failf(FuncId{fi}, u.uncomp_reg, u.uncomp_op,
                       "kRequiresCompensatedAdjoint violation: adjoint cell %u "
                       "receives loop updates without compensated accumulation",
                       cell);
      }
    }
    return true;
  }
};
#undef STANLI_V_COLD

[[noreturn]] void abort_verification(const Module& m, IrStage stage,
                                     const char* pass_name,
                                     const VerifyError& err) {
  std::string msg = "StanLIR IR verification failed";
  if (pass_name && *pass_name) {
    msg += " [";
    msg += pass_name;
    msg += "]";
  }
  msg += " (stage=";
  msg += ir_stage_name(stage);
  if (err.func.valid()) msg += ", fn=" + std::to_string(err.func.v);
  if (err.region.valid()) msg += ", region=" + std::to_string(err.region.v);
  if (err.op.valid()) {
    msg += ", op=" + std::to_string(err.op.v);
    if (err.op.v < m.num_ops()) {
      const Op op = m.op(err.op);
      if (static_cast<size_t>(op.kind) < kOpKindCount) {
        msg += " (";
        msg += op_kind_name(op.kind);
        msg += ")";
      }
    }
  }
  msg += "): ";
  msg += err.message;
  emit_diagnostic(msg);
#if defined(STANLI_NO_STDIO)
  // CRAN/R shared libraries forbid abort() (tools/check_no_stdio.sh).
  throw std::logic_error(msg);
#else
  std::abort();
#endif
}

thread_local bool g_verify_suppressed = false;

}  // namespace

ScopedVerifyIrSuppress::ScopedVerifyIrSuppress() : prev(g_verify_suppressed) {
  g_verify_suppressed = true;
}

ScopedVerifyIrSuppress::~ScopedVerifyIrSuppress() {
  g_verify_suppressed = prev;
}

bool verify_ir_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("STANLI_VERIFY_IR");
    if (env && *env) {
      if (env_falsy(env)) return false;
      if (env_truthy(env)) return true;
    }
#if !defined(NDEBUG)
    return true;
#else
    return false;
#endif
  }();
  return enabled;
}

bool verify_function(const Module& m, FuncId fn_id, IrStage stage,
                     VerifyError* err, const char* context) {
  Verifier v{m, stage, err, context, {}, false};
  return v.verify_one_function(fn_id);
}

bool verify_module(const Module& m, IrStage stage, VerifyError* err,
                   const char* context) {
  Verifier v{m, stage, err, context, {}, false};
  for (uint32_t fi = 0; fi < static_cast<uint32_t>(m.functions.size()); ++fi) {
    if (!v.verify_one_function(FuncId{fi})) return false;
  }
  if (stage != IrStage::High) {
    if (!v.verify_compensated_adjoint_contract()) return false;
    if (!v.verify_tape_pairing()) return false;
  }
  if (stage == IrStage::Core) {
    if (!v.verify_storage_layout()) return false;
  }
  return true;
}

void assert_module_valid(const Module& m, IrStage stage,
                         const char* pass_name) {
  if (!verify_ir_enabled() || g_verify_suppressed) return;
  VerifyError err;
  if (!verify_module(m, stage, &err, pass_name))
    abort_verification(m, stage, pass_name, err);
}

void assert_function_valid(const Module& m, FuncId fn_id, IrStage stage,
                           const char* pass_name) {
  if (!verify_ir_enabled() || g_verify_suppressed) return;
  VerifyError err;
  if (!verify_function(m, fn_id, stage, &err, pass_name))
    abort_verification(m, stage, pass_name, err);
}

}  // namespace ir
}  // namespace stanli
