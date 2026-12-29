// Shared veclift SSA IR building blocks for register-resident (n = 1..4) and
// stack-scratch (n = 5..16) small-matrix linear algebra kernels.
//
// Pure linear algebra helpers only; zero external dependencies beyond C++17
// stdlib and veclift headers.
#ifndef VECLIFT_SMALL_LINALG_IR_HPP
#define VECLIFT_SMALL_LINALG_IR_HPP

#include "veclift/cache.hpp"
#include "veclift/codegen.hpp"
#include "veclift/exec.hpp"
#include "veclift/ir.hpp"
#include "veclift/target.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace veclift {
namespace blas {
namespace small_ir {

inline constexpr double kScaleHi = 1e150;
inline constexpr double kScaleLo = 1e-150;

inline MemTag scratch_tag() {
  return MemTag{/*alias=*/15, /*readonly=*/false, /*movable=*/false};
}

inline Value ir_load_d(Builder& b, Value base, Value idx, MemTag tag = {}) {
  return b.load_idx(Type::F64, base, idx, 3, tag);
}

inline void ir_store_d(Builder& b, Value val, Value base, Value idx,
                       MemTag tag = {}) {
  b.store_idx(val, base, idx, 3, tag);
}

inline Value ir_idx2d(Builder& b, Value r, Value c, Value ld) {
  return b.add(r, b.mul(c, ld));
}

inline Value ir_is_not_finite(Builder& b, Value x) {
  return b.cmp(Cond::Ne, b.sub(x, x), b.cf64(0.0));
}

inline Value ir_is_not_pos_finite(Builder& b, Value x) {
  return b.bor(ir_is_not_finite(b, x), b.cmp(Cond::Le, x, b.cf64(0.0)));
}

inline Value ir_is_not_sym(Builder& b, Value a_ij, Value a_ji, Value sym_tol) {
  return b.bxor(b.cmp(Cond::Le, b.abs(b.sub(a_ij, a_ji)), sym_tol), b.ci32(1));
}

inline Value ir_is_bad_scale(Builder& b, Value max_abs) {
  const Value not_fin = ir_is_not_finite(b, max_abs);
  const Value too_hi = b.cmp(Cond::Gt, max_abs, b.cf64(kScaleHi));
  const Value nz = b.cmp(Cond::Gt, max_abs, b.cf64(0.0));
  const Value too_lo = b.band(nz, b.cmp(Cond::Lt, max_abs, b.cf64(kScaleLo)));
  return b.bor(not_fin, b.bor(too_hi, too_lo));
}

inline Value ir_max2(Builder& b, Value a, Value c) {
  return b.select(b.cmp(Cond::Ge, a, c), a, c);
}

inline Value ir_min2(Builder& b, Value a, Value c) {
  return b.select(b.cmp(Cond::Le, a, c), a, c);
}

inline void emit_diag_cond_trap(Builder& b, Value min_v, Value max_v,
                                double tol) {
  b.trap_if(b.cmp(Cond::Le, min_v, b.mul(b.cf64(tol), max_v)), 1);
}

#if defined(_MSC_VER)
#define VECLIFT_SMALL_IR_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define VECLIFT_SMALL_IR_NOINLINE __attribute__((noinline))
#else
#define VECLIFT_SMALL_IR_NOINLINE
#endif

VECLIFT_SMALL_IR_NOINLINE inline void ir_for_impl(Builder& b, Value start,
                                                  Value end,
                                                  void (*body)(void*, Value),
                                                  void* ctx) {
  const Block hdr = b.block({Type::I64});
  const Block lbody = b.block({});
  const Block after = b.block({});
  b.br(hdr, {start});
  b.set_block(hdr);
  const Value i = b.param(hdr, 0);
  b.br_cond(b.cmp(Cond::Lt, i, end), lbody, {}, after, {});
  b.set_block(lbody);
  body(ctx, i);
  b.br(hdr, {b.add(i, b.ci64(1))});
  b.set_block(after);
}

VECLIFT_SMALL_IR_NOINLINE inline void ir_for_rev_impl(
    Builder& b, Value start, Value end, void (*body)(void*, Value), void* ctx) {
  const Block hdr = b.block({Type::I64});
  const Block lbody = b.block({});
  const Block after = b.block({});
  b.br(hdr, {b.sub(end, b.ci64(1))});
  b.set_block(hdr);
  const Value i = b.param(hdr, 0);
  b.br_cond(b.cmp(Cond::Ge, i, start), lbody, {}, after, {});
  b.set_block(lbody);
  body(ctx, i);
  b.br(hdr, {b.sub(i, b.ci64(1))});
  b.set_block(after);
}

VECLIFT_SMALL_IR_NOINLINE inline Value ir_fold_impl(
    Builder& b, Value start, Value end, Value init,
    Value (*body)(void*, Value, Value), void* ctx) {
  const Block hdr = b.block({Type::I64, b.type(init)});
  const Block lbody = b.block({});
  const Block after = b.block({});
  b.br(hdr, {start, init});
  b.set_block(hdr);
  const Value i = b.param(hdr, 0);
  const Value acc = b.param(hdr, 1);
  b.br_cond(b.cmp(Cond::Lt, i, end), lbody, {}, after, {});
  b.set_block(lbody);
  const Value next_acc = body(ctx, i, acc);
  b.br(hdr, {b.add(i, b.ci64(1)), next_acc});
  b.set_block(after);
  return acc;
}

VECLIFT_SMALL_IR_NOINLINE inline void ir_if_impl(Builder& b, Value cond,
                                                 void (*then_fn)(void*),
                                                 void* then_ctx) {
  const Block t = b.block({});
  const Block m = b.block({});
  b.br_cond(cond, t, {}, m, {});
  b.set_block(t);
  then_fn(then_ctx);
  b.br(m, {});
  b.set_block(m);
}

VECLIFT_SMALL_IR_NOINLINE inline void ir_if_else_impl(Builder& b, Value cond,
                                                      void (*then_fn)(void*),
                                                      void* then_ctx,
                                                      void (*else_fn)(void*),
                                                      void* else_ctx) {
  const Block t = b.block({});
  const Block f = b.block({});
  const Block m = b.block({});
  b.br_cond(cond, t, {}, f, {});
  b.set_block(t);
  then_fn(then_ctx);
  b.br(m, {});
  b.set_block(f);
  else_fn(else_ctx);
  b.br(m, {});
  b.set_block(m);
}

VECLIFT_SMALL_IR_NOINLINE inline void emit_vec_and_tail_loop_impl(
    Builder& b, Value k, int lanes, void (*vec_fn)(void*, Value, Value),
    void* vec_ctx, void (*scalar_fn)(void*, Value), void* scalar_ctx) {
  const Value lanes_v = b.ci64(lanes);
  const Block vh = b.block({Type::I64});
  const Block vb = b.block({});
  const Block tp = b.block({Type::I64});
  const Block th = b.block({Type::I64});
  const Block tb = b.block({});
  const Block done = b.block({});
  b.br_cond(b.cmp(Cond::Ge, k, lanes_v), vh, {b.ci64(0)}, tp, {b.ci64(0)});
  b.set_block(vh);
  const Value rv = b.param(vh, 0);
  b.br_cond(b.cmp(Cond::Le, b.add(rv, lanes_v), k), vb, {}, tp, {rv});
  b.set_block(vb);
  vec_fn(vec_ctx, rv, lanes_v);
  b.br(vh, {b.add(rv, lanes_v)});
  b.set_block(tp);
  b.br(th, {b.param(tp, 0)});
  b.set_block(th);
  const Value rs = b.param(th, 0);
  b.br_cond(b.cmp(Cond::Lt, rs, k), tb, {}, done, {});
  b.set_block(tb);
  scalar_fn(scalar_ctx, rs);
  b.br(th, {b.add(rs, b.ci64(1))});
  b.set_block(done);
}

template <typename Body>
inline void ir_for(Builder& b, Value start, Value end, Body&& body) {
  using Fn = std::remove_reference_t<Body>;
  ir_for_impl(
      b, start, end, [](void* ctx, Value i) { (*static_cast<Fn*>(ctx))(i); },
      const_cast<void*>(static_cast<const void*>(&body)));
}

template <typename Body>
inline void ir_for_rev(Builder& b, Value start, Value end, Body&& body) {
  using Fn = std::remove_reference_t<Body>;
  ir_for_rev_impl(
      b, start, end, [](void* ctx, Value i) { (*static_cast<Fn*>(ctx))(i); },
      const_cast<void*>(static_cast<const void*>(&body)));
}

template <typename Body>
inline Value ir_fold(Builder& b, Value start, Value end, Value init,
                     Body&& body) {
  using Fn = std::remove_reference_t<Body>;
  return ir_fold_impl(
      b, start, end, init,
      [](void* ctx, Value i, Value acc) {
        return (*static_cast<Fn*>(ctx))(i, acc);
      },
      const_cast<void*>(static_cast<const void*>(&body)));
}

template <typename Then>
inline void ir_if(Builder& b, Value cond, Then&& then_body) {
  using Fn = std::remove_reference_t<Then>;
  ir_if_impl(
      b, cond, [](void* ctx) { (*static_cast<Fn*>(ctx))(); },
      const_cast<void*>(static_cast<const void*>(&then_body)));
}

template <typename Then, typename Else>
inline void ir_if_else(Builder& b, Value cond, Then&& then_body,
                       Else&& else_body) {
  using TFn = std::remove_reference_t<Then>;
  using EFn = std::remove_reference_t<Else>;
  ir_if_else_impl(
      b, cond, [](void* ctx) { (*static_cast<TFn*>(ctx))(); },
      const_cast<void*>(static_cast<const void*>(&then_body)),
      [](void* ctx) { (*static_cast<EFn*>(ctx))(); },
      const_cast<void*>(static_cast<const void*>(&else_body)));
}

// ---- Unified RegMat/StackMat + Static/Dyn loop policies -------------------

struct RegMat {
  Value v[4][4];
  Value load(Builder&, int r, int c) const { return v[r][c]; }
  void store(Builder&, int r, int c, Value val) { v[r][c] = val; }
};

struct RegVec {
  Value v[4];
  Value load(Builder&, int i) const { return v[i]; }
  void store(Builder&, int i, Value val) { v[i] = val; }
};

struct StackMat {
  Value ptr;
  Value ld;
  MemTag tag;
  Value load(Builder& b, Value r, Value c) const {
    return ir_load_d(b, ptr, ir_idx2d(b, r, c, ld), tag);
  }
  void store(Builder& b, Value r, Value c, Value val) const {
    ir_store_d(b, val, ptr, ir_idx2d(b, r, c, ld), tag);
  }
};

struct StackVec {
  Value ptr;
  MemTag tag;
  Value load(Builder& b, Value i) const { return ir_load_d(b, ptr, i, tag); }
  void store(Builder& b, Value i, Value val) const {
    ir_store_d(b, val, ptr, i, tag);
  }
};

struct StaticLoops {
  int n;
  int end() const { return n; }
  template <typename Body>
  static void for_each(Builder&, int s, int e, Body&& body) {
    for (int i = s; i < e; ++i) body(i);
  }
  template <typename Body>
  static void for_rev(Builder&, int s, int e, Body&& body) {
    for (int i = e - 1; i >= s; --i) body(i);
  }
  template <typename Body>
  static Value fold(Builder&, int s, int e, Value init, Body&& body) {
    Value acc = init;
    for (int i = s; i < e; ++i) acc = body(i, acc);
    return acc;
  }
};

struct DynLoops {
  Value n;
  Value end() const { return n; }
  template <typename Body>
  static void for_each(Builder& b, Value s, Value e, Body&& body) {
    ir_for(b, s, e, std::forward<Body>(body));
  }
  template <typename Body>
  static void for_rev(Builder& b, Value s, Value e, Body&& body) {
    ir_for_rev(b, s, e, std::forward<Body>(body));
  }
  template <typename Body>
  static Value fold(Builder& b, Value s, Value e, Value init, Body&& body) {
    return ir_fold(b, s, e, init, std::forward<Body>(body));
  }
};

inline int loop_zero(Builder&, const StaticLoops&) { return 0; }
inline Value loop_zero(Builder& b, const DynLoops&) { return b.ci64(0); }
inline int loop_next(Builder&, const StaticLoops&, int i) { return i + 1; }
inline Value loop_next(Builder& b, const DynLoops&, Value i) {
  return b.add(i, b.ci64(1));
}

// Unified lower-Cholesky factorization (register-resident n=1..4 or
// stack-scratch n=5..16). Traps with return code 1 on non-symmetric,
// non-finite, non-PD, or severely cancelled diagonal (s <= 1e-4 * A_jj).
template <typename Loops, typename MatA, typename MatL>
void emit_potrf(Builder& b, const Loops& loops, const MatA& A, MatL& L,
                bool check_sym, Value sym_tol) {
  const auto z = loop_zero(b, loops);
  if (check_sym) {
    loops.for_each(b, z, loops.end(), [&](auto c) {
      loops.for_each(b, loop_next(b, loops, c), loops.end(), [&](auto r) {
        b.trap_if(ir_is_not_sym(b, A.load(b, r, c), A.load(b, c, r), sym_tol),
                  1);
      });
    });
  }
  loops.for_each(b, z, loops.end(), [&](auto j) {
    const Value ajj = A.load(b, j, j);
    b.trap_if(ir_is_not_finite(b, ajj), 1);
    const Value s = loops.fold(b, z, j, ajj, [&](auto p, Value acc) {
      const Value ljp = L.load(b, j, p);
      return b.sub(acc, b.mul(ljp, ljp));
    });
    b.trap_if(ir_is_not_pos_finite(b, s), 1);
    b.trap_if(b.bxor(b.cmp(Cond::Gt, s, b.mul(b.cf64(1e-4), ajj)), b.ci32(1)),
              1);
    const Value ljj = b.sqrt(s);
    b.trap_if(ir_is_not_pos_finite(b, ljj), 1);
    L.store(b, j, j, ljj);
    loops.for_each(b, loop_next(b, loops, j), loops.end(), [&](auto i) {
      const Value aij = A.load(b, i, j);
      b.trap_if(ir_is_not_finite(b, aij), 1);
      const Value t = loops.fold(b, z, j, aij, [&](auto p, Value acc) {
        return b.sub(acc, b.mul(L.load(b, i, p), L.load(b, j, p)));
      });
      L.store(b, i, j, b.div(t, ljj));
    });
  });
}

// Unified triangular solve in place on vector `x`:
//   (lower=true,  trans=false): L   * x = rhs  (forward)
//   (lower=true,  trans=true ): L^T * x = rhs  (backward)
//   (lower=false, trans=true ): R^T * x = rhs  (forward)
//   (lower=false, trans=false): R   * x = rhs  (backward)
template <typename Loops, typename Mat, typename Vec>
void emit_tri_sub(Builder& b, const Loops& loops, const Mat& T, Vec& x,
                  bool lower, bool trans) {
  const auto z = loop_zero(b, loops);
  const bool forward = (lower != trans);
  auto step = [&](auto i) {
    const auto start = forward ? z : loop_next(b, loops, i);
    const auto end = forward ? i : loops.end();
    const Value s =
        loops.fold(b, start, end, x.load(b, i), [&](auto q, Value acc) {
          const Value t = trans ? T.load(b, q, i) : T.load(b, i, q);
          return b.sub(acc, b.mul(t, x.load(b, q)));
        });
    x.store(b, i, b.div(s, T.load(b, i, i)));
  };
  if (forward)
    loops.for_each(b, z, loops.end(), step);
  else
    loops.for_rev(b, z, loops.end(), step);
}

// Non-trapping lower-Cholesky factorization returning an i32 flag (1 on
// non-symmetric, non-finite, non-PD, or severely cancelled diagonal
// s <= 1e-4 * A_jj; 0 on success) so callers can branch once to a cold
// fallback.
inline Value emit_potrf_regs_checked(Builder& b, int n, const RegMat& A,
                                     bool check_sym, Value sym_tol, RegMat& L) {
  Value bad = b.ci32(0);
  if (check_sym) {
    for (int c = 0; c < n; ++c)
      for (int r = c + 1; r < n; ++r)
        bad = b.bor(bad, ir_is_not_sym(b, A.v[r][c], A.v[c][r], sym_tol));
  }
  for (int j = 0; j < n; ++j) {
    const Value ajj = A.v[j][j];
    bad = b.bor(bad, ir_is_not_finite(b, ajj));
    Value s = ajj;
    for (int p = 0; p < j; ++p) s = b.sub(s, b.mul(L.v[j][p], L.v[j][p]));
    bad = b.bor(bad, ir_is_not_pos_finite(b, s));
    bad = b.bor(
        bad, b.bxor(b.cmp(Cond::Gt, s, b.mul(b.cf64(1e-4), ajj)), b.ci32(1)));
    const Value ljj = b.sqrt(s);
    bad = b.bor(bad, ir_is_not_pos_finite(b, ljj));
    L.v[j][j] = ljj;
    for (int i = j + 1; i < n; ++i) {
      const Value aij = A.v[i][j];
      bad = b.bor(bad, ir_is_not_finite(b, aij));
      Value t = aij;
      for (int p = 0; p < j; ++p) t = b.sub(t, b.mul(L.v[i][p], L.v[j][p]));
      L.v[i][j] = b.div(t, ljj);
    }
  }
  return bad;
}

inline Value emit_potrf_dyn_checked(Builder& b, Value n, const StackMat& A,
                                    StackMat& L, bool check_sym,
                                    Value sym_tol) {
  const Value z = b.ci64(0);
  const Value bad_sym =
      check_sym
          ? ir_fold(b, z, n, b.ci32(0),
                    [&](Value c, Value acc_c) {
                      return ir_fold(
                          b, b.add(c, b.ci64(1)), n, acc_c,
                          [&](Value r, Value acc_r) {
                            return b.bor(
                                acc_r, ir_is_not_sym(b, A.load(b, r, c),
                                                     A.load(b, c, r), sym_tol));
                          });
                    })
          : b.ci32(0);
  return ir_fold(b, z, n, bad_sym, [&](Value j, Value bad_j) {
    const Value ajj = A.load(b, j, j);
    Value bj = b.bor(bad_j, ir_is_not_finite(b, ajj));
    const Value s = ir_fold(b, z, j, ajj, [&](Value p, Value acc) {
      const Value ljp = L.load(b, j, p);
      return b.sub(acc, b.mul(ljp, ljp));
    });
    bj = b.bor(bj, ir_is_not_pos_finite(b, s));
    bj = b.bor(bj,
               b.bxor(b.cmp(Cond::Gt, s, b.mul(b.cf64(1e-4), ajj)), b.ci32(1)));
    const Value ljj = b.sqrt(s);
    bj = b.bor(bj, ir_is_not_pos_finite(b, ljj));
    L.store(b, j, j, ljj);
    return ir_fold(b, b.add(j, b.ci64(1)), n, bj, [&](Value i, Value bad_i) {
      const Value aij = A.load(b, i, j);
      const Value bi = b.bor(bad_i, ir_is_not_finite(b, aij));
      const Value t = ir_fold(b, z, j, aij, [&](Value p, Value acc) {
        return b.sub(acc, b.mul(L.load(b, i, p), L.load(b, j, p)));
      });
      L.store(b, i, j, b.div(t, ljj));
      return bi;
    });
  });
}

inline void emit_potrf_regs(Builder& b, int n, Value a_ptr, bool check_sym,
                            Value sym_tol, RegMat& L) {
  // Alias 0 keeps a_ptr == l_ptr safe for in-place callers.
  const MemTag tag_a{/*alias=*/0, /*readonly=*/false, /*movable=*/false};
  RegMat A{};
  for (int c = 0; c < n; ++c)
    for (int r = 0; r < n; ++r)
      if (r >= c || check_sym)
        A.v[r][c] = b.load(Type::F64, a_ptr, (r + c * n) * 8, tag_a);
  emit_potrf(b, StaticLoops{n}, A, L, check_sym, sym_tol);
}

inline void emit_spd_right_vec_regs(Builder& b, int n, const RegMat& Lv,
                                    const RegVec& bv, RegVec& xv) {
  RegVec yv{};
  for (int i = 0; i < n; ++i) {
    Value s = bv.v[i];
    for (int k = 0; k < i; ++k) s = b.sub(s, b.mul(yv.v[k], Lv.v[i][k]));
    yv.v[i] = b.div(s, Lv.v[i][i]);
  }
  for (int i = n - 1; i >= 0; --i) {
    Value s = yv.v[i];
    for (int k = i + 1; k < n; ++k) s = b.sub(s, b.mul(xv.v[k], Lv.v[k][i]));
    xv.v[i] = b.div(s, Lv.v[i][i]);
  }
}

VECLIFT_SMALL_IR_NOINLINE inline void emit_spd_solve_vec_gen(
    Builder& b, Value n, Value l_buf, Value yv_buf, MemTag tag_s) {
  const Value lanes_v = b.ci64(b.lanes());
  ir_for(b, b.ci64(0), n, [&](Value i) {
    const Value i_off = b.mul(i, lanes_v);
    const Value init = b.load_idx(Type::F64V, yv_buf, i_off, 3, tag_s);
    const Value s = ir_fold(b, b.ci64(0), i, init, [&](Value q, Value acc) {
      const Value liq =
          b.splat(ir_load_d(b, l_buf, ir_idx2d(b, i, q, n), tag_s));
      const Value yq =
          b.load_idx(Type::F64V, yv_buf, b.mul(q, lanes_v), 3, tag_s);
      return b.sub(acc, b.mul(yq, liq));
    });
    const Value lii = b.splat(ir_load_d(b, l_buf, ir_idx2d(b, i, i, n), tag_s));
    b.store_idx(b.div(s, lii), yv_buf, i_off, 3, tag_s);
  });
  ir_for_rev(b, b.ci64(0), n, [&](Value i) {
    const Value i_off = b.mul(i, lanes_v);
    const Value init = b.load_idx(Type::F64V, yv_buf, i_off, 3, tag_s);
    const Value s =
        ir_fold(b, b.add(i, b.ci64(1)), n, init, [&](Value q, Value acc) {
          const Value lqi =
              b.splat(ir_load_d(b, l_buf, ir_idx2d(b, q, i, n), tag_s));
          const Value yq =
              b.load_idx(Type::F64V, yv_buf, b.mul(q, lanes_v), 3, tag_s);
          return b.sub(acc, b.mul(yq, lqi));
        });
    const Value lii = b.splat(ir_load_d(b, l_buf, ir_idx2d(b, i, i, n), tag_s));
    b.store_idx(b.div(s, lii), yv_buf, i_off, 3, tag_s);
  });
}

template <typename VecBody, typename ScalarBody>
inline void emit_vec_and_tail_loop(Builder& b, Value k, int lanes,
                                   VecBody&& vec_body,
                                   ScalarBody&& scalar_body) {
  using VFn = std::remove_reference_t<VecBody>;
  using SFn = std::remove_reference_t<ScalarBody>;
  emit_vec_and_tail_loop_impl(
      b, k, lanes,
      [](void* ctx, Value rv, Value lv) { (*static_cast<VFn*>(ctx))(rv, lv); },
      const_cast<void*>(static_cast<const void*>(&vec_body)),
      [](void* ctx, Value rs) { (*static_cast<SFn*>(ctx))(rs); },
      const_cast<void*>(static_cast<const void*>(&scalar_body)));
}

// ---- Householder QR helpers -----------------------------------------------

inline void emit_qr_regs(Builder& b, int n, RegMat& A, RegVec& tau) {
  for (int j = 0; j < n; ++j) {
    if (j == n - 1) {
      tau.v[j] = b.cf64(0.0);
      b.trap_if(ir_is_not_finite(b, A.v[j][j]), 1);
      b.trap_if(b.cmp(Cond::Eq, A.v[j][j], b.cf64(0.0)), 1);
      continue;
    }
    Value max_abs = b.abs(A.v[j][j]);
    for (int i = j + 1; i < n; ++i)
      max_abs = ir_max2(b, max_abs, b.abs(A.v[i][j]));
    b.trap_if(ir_is_bad_scale(b, max_abs), 1);

    Value tail_sq = b.cf64(0.0);
    for (int i = j + 1; i < n; ++i)
      tail_sq = b.add(tail_sq, b.mul(A.v[i][j], A.v[i][j]));
    const Value x0 = A.v[j][j];
    const Value tail_zero = b.cmp(Cond::Eq, tail_sq, b.cf64(0.0));
    const Value norm = b.sqrt(b.add(b.mul(x0, x0), tail_sq));
    const Value beta =
        b.select(b.cmp(Cond::Ge, x0, b.cf64(0.0)), b.neg(norm), norm);
    const Value v0 = b.sub(x0, beta);
    const Value tau_j =
        b.select(tail_zero, b.cf64(0.0), b.div(b.sub(beta, x0), beta));
    const Value rjj = b.select(tail_zero, x0, beta);
    b.trap_if(ir_is_not_finite(b, rjj), 1);
    b.trap_if(b.cmp(Cond::Eq, rjj, b.cf64(0.0)), 1);

    Value vtail[4];
    for (int i = j + 1; i < n; ++i) {
      vtail[i] = b.select(tail_zero, b.cf64(0.0), b.div(A.v[i][j], v0));
      A.v[i][j] = vtail[i];
    }
    A.v[j][j] = rjj;
    tau.v[j] = tau_j;

    for (int c = j + 1; c < n; ++c) {
      Value dot = A.v[j][c];
      for (int i = j + 1; i < n; ++i)
        dot = b.add(dot, b.mul(vtail[i], A.v[i][c]));
      const Value s = b.mul(tau_j, dot);
      A.v[j][c] = b.sub(A.v[j][c], s);
      for (int i = j + 1; i < n; ++i)
        A.v[i][c] = b.sub(A.v[i][c], b.mul(s, vtail[i]));
    }
  }
}

VECLIFT_SMALL_IR_NOINLINE inline void emit_geqrf_inplace(Builder& b, Value m,
                                                         Value n, Value a_ptr,
                                                         Value lda,
                                                         Value tau_ptr) {
  ir_for(b, b.ci64(0), n, [&](Value j) {
    const Value x0_idx = ir_idx2d(b, j, j, lda);
    const Value x0 = ir_load_d(b, a_ptr, x0_idx);
    b.trap_if(ir_is_not_finite(b, x0), 1);
    const Value j1 = b.add(j, b.ci64(1));
    const Value max_abs = ir_fold(b, j1, m, b.abs(x0), [&](Value i, Value acc) {
      return ir_max2(b, acc,
                     b.abs(ir_load_d(b, a_ptr, ir_idx2d(b, i, j, lda))));
    });
    b.trap_if(ir_is_bad_scale(b, max_abs), 1);
    const Value tail_sq =
        ir_fold(b, j1, m, b.cf64(0.0), [&](Value i, Value acc) {
          const Value xi = ir_load_d(b, a_ptr, ir_idx2d(b, i, j, lda));
          return b.add(acc, b.mul(xi, xi));
        });
    ir_if_else(
        b, b.cmp(Cond::Eq, tail_sq, b.cf64(0.0)),
        [&]() { ir_store_d(b, b.cf64(0.0), tau_ptr, j); },
        [&]() {
          const Value norm = b.sqrt(b.add(b.mul(x0, x0), tail_sq));
          const Value beta =
              b.select(b.cmp(Cond::Ge, x0, b.cf64(0.0)), b.neg(norm), norm);
          const Value v0 = b.sub(x0, beta);
          const Value tau_j = b.div(b.sub(beta, x0), beta);
          ir_store_d(b, tau_j, tau_ptr, j);
          ir_store_d(b, beta, a_ptr, x0_idx);
          ir_for(b, j1, m, [&](Value i) {
            const Value idx = ir_idx2d(b, i, j, lda);
            ir_store_d(b, b.div(ir_load_d(b, a_ptr, idx), v0), a_ptr, idx);
          });
          ir_for(b, j1, n, [&](Value c) {
            const Value top_idx = ir_idx2d(b, j, c, lda);
            const Value dot = ir_fold(
                b, j1, m, ir_load_d(b, a_ptr, top_idx),
                [&](Value i, Value acc) {
                  const Value vi = ir_load_d(b, a_ptr, ir_idx2d(b, i, j, lda));
                  const Value ai = ir_load_d(b, a_ptr, ir_idx2d(b, i, c, lda));
                  return b.add(acc, b.mul(vi, ai));
                });
            const Value s = b.mul(tau_j, dot);
            ir_store_d(b, b.sub(ir_load_d(b, a_ptr, top_idx), s), a_ptr,
                       top_idx);
            ir_for(b, j1, m, [&](Value i) {
              const Value vi = ir_load_d(b, a_ptr, ir_idx2d(b, i, j, lda));
              const Value idx = ir_idx2d(b, i, c, lda);
              ir_store_d(b, b.sub(ir_load_d(b, a_ptr, idx), b.mul(s, vi)),
                         a_ptr, idx);
            });
          });
        });
  });
}

inline void emit_apply_reflector_regs(Builder& b, int n, int j,
                                      const RegMat& qr, Value tau_j,
                                      RegVec& vec) {
  // Skipping tau_j == 0 prevents 0 * Inf from turning finite entries into NaN.
  const Value nz = b.cmp(Cond::Ne, tau_j, b.cf64(0.0));
  std::vector<Value> old_v, new_v;
  std::vector<Type> v_types;
  for (int i = j; i < n; ++i) {
    old_v.push_back(vec.v[i]);
    v_types.push_back(Type::F64);
  }
  const Block apply = b.block({});
  const Block merge = b.block(v_types);
  b.br_cond(nz, apply, {}, merge, old_v);
  b.set_block(apply);
  Value dot = vec.v[j];
  for (int i = j + 1; i < n; ++i) dot = b.add(dot, b.mul(qr.v[i][j], vec.v[i]));
  const Value s = b.mul(tau_j, dot);
  new_v.push_back(b.sub(vec.v[j], s));
  for (int i = j + 1; i < n; ++i)
    new_v.push_back(b.sub(vec.v[i], b.mul(s, qr.v[i][j])));
  b.br(merge, new_v);
  b.set_block(merge);
  for (int i = j; i < n; ++i)
    vec.v[i] = b.param(merge, static_cast<size_t>(i - j));
}

VECLIFT_SMALL_IR_NOINLINE inline void emit_apply_reflector_gen(
    Builder& b, Value n, Value j, Value qr_buf, Value tau_buf, Value vec_buf,
    MemTag tag_s) {
  const Value tau_j = ir_load_d(b, tau_buf, j, tag_s);
  ir_if(b, b.cmp(Cond::Ne, tau_j, b.cf64(0.0)), [&]() {
    const Value j1 = b.add(j, b.ci64(1));
    const Value dot = ir_fold(
        b, j1, n, ir_load_d(b, vec_buf, j, tag_s), [&](Value i, Value acc) {
          const Value vi = ir_load_d(b, qr_buf, ir_idx2d(b, i, j, n), tag_s);
          return b.add(acc, b.mul(vi, ir_load_d(b, vec_buf, i, tag_s)));
        });
    const Value s = b.mul(tau_j, dot);
    ir_store_d(b, b.sub(ir_load_d(b, vec_buf, j, tag_s), s), vec_buf, j, tag_s);
    ir_for(b, j1, n, [&](Value i) {
      const Value vi = ir_load_d(b, qr_buf, ir_idx2d(b, i, j, n), tag_s);
      ir_store_d(b, b.sub(ir_load_d(b, vec_buf, i, tag_s), b.mul(s, vi)),
                 vec_buf, i, tag_s);
    });
  });
}

VECLIFT_SMALL_IR_NOINLINE inline bool compile_fn(Function& fn,
                                                 const Target& target,
                                                 Code& code, std::string* err) {
  CompileOptions opt;
  opt.optimize = true;
  opt.passes.hoist = true;
  opt.passes.promote = true;
  opt.passes.exits = true;
  opt.loop_align = 32;
  return compile(fn, target, code, err, opt);
}

template <typename Kernels>
struct SmallKernelBatch {
  struct Binding {
    void* target;
    void (*assign)(void*, const OwnedExecSlab&, size_t);
  };
  std::vector<Code> codes;
  std::vector<Binding> bindings;

  template <typename FnPtr>
  bool add(Code&& code, Kernels* sk, FnPtr& dst) {
    sk->info.max_spills = std::max(sk->info.max_spills, code.spills);
    sk->info.total_code_bytes += code.bytes.size();
    sk->info.num_kernels += 1;
    codes.push_back(std::move(code));
    bindings.push_back({static_cast<void*>(&dst),
                        [](void* p, const OwnedExecSlab& slab, size_t i) {
                          *static_cast<FnPtr*>(p) = slab.entry_as<FnPtr>(i);
                        }});
    return true;
  }

  bool install(Kernels& sk, std::string* err) {
    if (!sk.slab.install(codes, err)) return false;
    for (size_t i = 0; i < bindings.size(); ++i)
      bindings[i].assign(bindings[i].target, sk.slab, i);
    return true;
  }
};

#undef VECLIFT_SMALL_IR_NOINLINE

}  // namespace small_ir
}  // namespace blas
}  // namespace veclift

#endif  // VECLIFT_SMALL_LINALG_IR_HPP
