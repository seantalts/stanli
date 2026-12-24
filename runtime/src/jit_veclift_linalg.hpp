// Matrix kernels that the C++ JIT emits inline in place of a kernel call
// (jit_veclift_ops.cpp, lower_kernel). The interpreter runs the kernel,
// and a runner switches between the two engines at a point that can depend
// on timing, so each emitted kernel must give the kernel's bits exactly
// (tools/check_jit_bits.py). Each one therefore repeats the arithmetic of
// the kernel as this build compiles it, operation for operation, and it
// takes only the shapes for which that arithmetic is written down here.
//
// OP_MATVEC (runtime/kernels/elementwise.cpp) computes out = X * x with
// Eigen's column-major gemv and the pullback adj += X' * dout with Eigen's
// row-major gemv (Eigen/src/Core/products/GeneralMatrixVector.h; Eigen
// 5.0.1). For a double product with fewer than 128 columns, those kernels
// compute:
//
//   column-major, out[i]: c = 0; c = madd(X[i, j], x[j], c) for j in
//     order; out[i] = madd(c, 1, 0). A row in a full packet (i below
//     P * floor(rows / P)) takes the packet madd; a row past it takes
//     c += X[i, j] * x[j] and out[i] = 0 + 1 * c, two roundings each.
//   row-major, cc[k]: P lane sums, lane l = madd chain over rows
//     j = l, l + P, ... below P * floor(rows / P); cc = the lanes' sum
//     (l0 + l1 for P = 2); then cc += X[j, k] * d[j] for each remaining
//     row. The product goes to a zeroed temporary (0 + 1 * cc), which
//     `adj +=` then adds: adj[k] = adj[k] + (0 + cc). The temporary turns
//     a -0 sum into +0.
//
// where P is Eigen's double packet size and a packet madd rounds once when
// Eigen uses FMA (EIGEN_VECTORIZE_FMA). Grouping rows into blocks of 8,
// 4, 2 or 1 packets changes nothing per element. Eigen takes a dot
// product instead when the result has one element (rows == 1 forward,
// cols == 1 backward), so those shapes are not taken. OP_GEMM with one
// column runs the same two products, and the pullback of its left operand
// is a product of depth 1 (see gemm_takes and Gemv::outer).
//
// The emitted code uses vectors of the target's width W along the
// independent direction (rows of out, or the P lanes of one column when
// W == P) and keeps every chain in Eigen's order. tools/check_jit_bits.py
// and test_cpp_jit_matvec compare it with the kernels bit for bit.
// Internal to the C++ JIT; included only by jit_veclift_ops.cpp.
#ifndef STANLI_JIT_VECLIFT_LINALG_HPP
#define STANLI_JIT_VECLIFT_LINALG_HPP

#include "jit_veclift.hpp"

#include <Eigen/Core>

#include <stanli/dense_blas.hpp>
#include <stanli/optable.hpp>

#include <veclift/ir.hpp>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace stanli {
namespace ir {
namespace cppjit {
namespace linalg {

namespace mj = ::veclift;

// Eigen's double packet in this build (the kernels and the JIT are
// compiled with the same flags): its lanes, and whether its multiply-add
// rounds once (EIGEN_VECTORIZE_FMA; without packets, the scalar
// numext::madd of EIGEN_SCALAR_MADD_USE_FMA). Only P = 1 and P = 2 with no
// smaller half packet are written down above; others (x86 with AVX, whose
// Packet4d gemv adds a half packet and reduces 4 lanes) get no inline
// kernels.
struct GemvArith {
  int packet = 0;  // 0: not written down, nothing is taken
  bool fused = false;
};
// Eigen 3.4 (used by RcppEigen on CRAN) does not define EIGEN_VECTORIZE_FMA
// on ARM, yet its NEON pmadd<Packet2d> emits vfmaq_f64 when __ARM_FEATURE_FMA
// is defined. Eigen 5.0+ gates pmadd<Packet2d> on EIGEN_VECTORIZE_FMA directly.
constexpr bool eigen_pmadd_fused(bool has_vec_fma, bool is_eigen_lt5,
                                 bool has_neon, bool is_arm64,
                                 bool has_arm_fma) {
  return has_vec_fma || (is_eigen_lt5 && has_neon && is_arm64 && has_arm_fma);
}
static_assert(eigen_pmadd_fused(true, false, false, false, false));
static_assert(eigen_pmadd_fused(false, true, true, true, true));
static_assert(!eigen_pmadd_fused(false, true, true, true, false));
static_assert(!eigen_pmadd_fused(false, false, true, true, true));
static_assert(!eigen_pmadd_fused(false, true, true, false, true));
constexpr GemvArith eigen_gemv_arith() {
  using Traits = Eigen::internal::packet_traits<double>;
  using Half = Eigen::internal::unpacket_traits<typename Traits::half>;
#ifdef EIGEN_SCALAR_MADD_USE_FMA
  if (!Traits::Vectorizable)
    return GemvArith{1, EIGEN_SCALAR_MADD_USE_FMA != 0};
#else
  if (!Traits::Vectorizable) return GemvArith{1, false};
#endif
#ifdef EIGEN_VECTORIZE_FMA
  constexpr bool has_vec_fma = true;
#else
  constexpr bool has_vec_fma = false;
#endif
#ifdef EIGEN_WORLD_VERSION
  constexpr bool is_eigen_lt5 = !EIGEN_VERSION_AT_LEAST(5, 0, 0);
#else
  constexpr bool is_eigen_lt5 = false;
#endif
#ifdef EIGEN_VECTORIZE_NEON
  constexpr bool has_neon = true;
#else
  constexpr bool has_neon = false;
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
  constexpr bool is_arm64 = true;
#else
  constexpr bool is_arm64 = false;
#endif
#ifdef __ARM_FEATURE_FMA
  constexpr bool has_arm_fma = true;
#else
  constexpr bool has_arm_fma = false;
#endif
  constexpr bool fused = eigen_pmadd_fused(has_vec_fma, is_eigen_lt5, has_neon,
                                           is_arm64, has_arm_fma);
  if (Traits::size == 2 && Half::size == 2) return GemvArith{2, fused};
  return GemvArith{};
}

// Whether the kernel call k at an OP_MATVEC site runs the Eigen products
// above, with their (rows, cols): no compressed data X, no run-time
// lengths, the operand lengths of idata, fewer than 128 columns (Eigen's
// column blocking), no dot-product shape, and no shape that any BLAS
// threshold reaches (elementwise.cpp sends some of those to BLAS). The
// output must not overlap an operand (the forward's out and inputs in
// vals; the pullback's two adjoint cells), as the kernel reads all of
// them before it writes.
inline bool matvec_takes(const KernelSite& site, const KernelSlot& k,
                         bool backward, int64_t* rows_out, int64_t* cols_out) {
  if (site.opcode != OP_MATVEC || site.udata || site.scratch_len != 0 ||
      site.idata.size() != 2 || k.n != 2)
    return false;
  const int64_t rows = site.idata[0], cols = site.idata[1];
  // Above 128 rows, Eigen's cache-blocked GEMV beats the unblocked inline loop
  // on x86-64 (especially without Accelerate).
  if (rows < 1 || rows > 128 || cols < 1 || cols >= 128 ||
      k.in_len[0] != rows * cols || k.in_len[1] != cols)
    return false;
#ifdef STANLI_ACCELERATE
  const blas::Thresholds& t = blas::thresholds();
  if (rows >= std::min(t.gemv_min_rows, t.gemv_tall_min_rows)) return false;
#endif
  if (dense_blas::use_gemv(rows, cols)) return false;
  const auto overlap = [](int64_t a, int64_t na, int64_t b, int64_t nb) {
    return a < b + nb && b < a + na;
  };
  if (!backward) {
    if (rows == 1 || k.out_len != rows) return false;
    for (int q = 0; q < 2; ++q)
      if (!k.in_src[q] && overlap(k.out_off, rows, k.in_off[q], k.in_len[q]))
        return false;
  } else {
    if (cols == 1 || k.out_adj < 0 || k.out_adj_len != rows) return false;
    if (k.in_adj[1] >= 0 && overlap(k.in_adj[1], cols, k.out_adj, rows))
      return false;
  }
  *rows_out = rows;
  *cols_out = cols;
  return true;
}

// Whether the kernel call k at an OP_GEMM site is a product with one
// column (idata {rows, cols, 1}) that gemm_fwd_dynamic and
// gemm_bwd_dynamic run through Eigen's general product as the gemv above:
// Eigen takes the coefficient-based product when rows + cols + 1 is below
// EIGEN_GEMM_TO_COEFFBASED_THRESHOLD, and otherwise, for a result with one
// column, the gemv (A * B and A' * dout). The pullback of A, dout * B', is
// then a product of depth 1 (Gemv::outer). The forward evaluates into a
// temporary that it copies, which adds nothing. No compressed data A, no
// run-time lengths, and no overlap of the output with an operand or of
// the pullback's three adjoint cells.
inline bool gemm_takes(const KernelSite& site, const KernelSlot& k,
                       bool backward, int64_t* rows_out, int64_t* cols_out) {
  if (site.opcode != OP_GEMM || site.variant != 0 || site.udata ||
      site.scratch_len != 0 || site.idata.size() != 3 || k.n != 2)
    return false;
  const int64_t rows = site.idata[0], cols = site.idata[1];
  if (site.idata[2] != 1 || rows < 2 || rows > 128 || cols < 2 || cols >= 128 ||
      rows + cols + 1 < EIGEN_GEMM_TO_COEFFBASED_THRESHOLD ||
      k.in_len[0] != rows * cols || k.in_len[1] != cols)
    return false;
  const auto overlap = [](int64_t a, int64_t na, int64_t b, int64_t nb) {
    return a < b + nb && b < a + na;
  };
  if (!backward) {
    if (k.out_len != rows) return false;
    for (int q = 0; q < 2; ++q)
      if (!k.in_src[q] && overlap(k.out_off, rows, k.in_off[q], k.in_len[q]))
        return false;
  } else {
    if (k.out_adj < 0 || k.out_adj_len != rows) return false;
    const int64_t a0 = k.in_adj[0], a1 = k.in_adj[1];
    if ((a0 >= 0 && overlap(a0, rows * cols, k.out_adj, rows)) ||
        (a1 >= 0 && overlap(a1, cols, k.out_adj, rows)) ||
        (a0 >= 0 && a1 >= 0 && overlap(a0, rows * cols, a1, cols)))
      return false;
  }
  *rows_out = rows;
  *cols_out = cols;
  return true;
}

// An f64 array at a byte address, and what the emitted code may assume
// about it.
struct Arr {
  mj::Value base;
  mj::MemTag tag;
};

class Gemv {
 public:
  Gemv(mj::Builder& b, GemvArith a) : b_(b), a_(a), w_(b.lanes()) {}

  // Whether the arithmetic above can be emitted at width W.
  bool ok() const { return a_.packet > 0 && (!a_.fused || w_ == a_.packet); }

  // out[i] = sum_j X[i + rows * j] * x[j] for i < rows.
  void forward(Arr X, Arr x, Arr out, int64_t rows, int64_t cols) {
    const int64_t nvec = rows / w_;
    // Blocks of kRowVecs vectors, then the vectors left, then the rows
    // that do not fill a vector. With fused packets W == P, so exactly
    // the rows past the last packet go through the scalar chain.
    const int64_t nblk = nvec / kRowVecs, step = kRowVecs * w_;
    if (nblk > 0) {
      const mj::Block head = b_.block({mj::Type::I64}), exit = b_.block();
      b_.br(head, {ci(0)});
      b_.set_block(head);
      const mj::Value i = b_.param(head, 0);
      fwd_rows(X, x, out, rows, cols, i, kRowVecs, 0);
      const mj::Value next = b_.add(i, ci(step));
      b_.br_cond(b_.cmp(mj::Cond::Ne, next, ci(nblk * step)), head, {next},
                 exit, {});
      b_.set_block(exit);
    }
    const int nv = (int)(nvec - nblk * kRowVecs);
    const int ns = (int)(rows - nvec * w_);
    if (nv + ns > 0) fwd_rows(X, x, out, rows, cols, ci(nblk * step), nv, ns);
  }

  // adj[k] += sum_j X[j + rows * k] * d[j] for k < cols.
  void backward(Arr X, Arr d, Arr adj, int64_t rows, int64_t cols) {
    const int64_t ngrp = cols / kCols;
    if (ngrp > 0) {
      const mj::Block head = b_.block({mj::Type::I64}), exit = b_.block();
      b_.br(head, {ci(0)});
      b_.set_block(head);
      const mj::Value k = b_.param(head, 0);
      bwd_cols(X, d, adj, rows, k, kCols);
      const mj::Value next = b_.add(k, ci(kCols));
      b_.br_cond(b_.cmp(mj::Cond::Ne, next, ci(ngrp * kCols)), head, {next},
                 exit, {});
      b_.set_block(exit);
    }
    const int left = (int)(cols - ngrp * kCols);
    if (left > 0) bwd_cols(X, d, adj, rows, ci(ngrp * kCols), left);
  }

  // adj[i + rows * j] += (u[i] * v[j] + 0) for i < rows, j < cols: Eigen's
  // general product of depth 1 into a zeroed temporary, whose accumulator
  // starts at zero, added by the compound assignment. Every element is its
  // own rounding, so any vector width gives the same bits.
  void outer(Arr u, Arr v, Arr adj, int64_t rows, int64_t cols) {
    const int64_t nvec = rows / w_;
    const mj::Value end = b_.add(v.base, ci(8 * cols));
    const mj::Block head = b_.block({mj::Type::I64, mj::Type::I64}),
                    exit = b_.block();
    b_.br(head, {adj.base, v.base});
    b_.set_block(head);
    const mj::Value p = b_.param(head, 0), vp = b_.param(head, 1);
    const mj::Value vj = b_.load(mj::Type::F64, vp, 0, v.tag);
    if (nvec > 0) {
      // One vector of rows per trip, at byte offset q into u and the column.
      const mj::Value vv = b_.splat(vj), zv = b_.splat(cf(0.0));
      const mj::Block row = b_.block({mj::Type::I64}), done = b_.block();
      b_.br(row, {ci(0)});
      b_.set_block(row);
      const mj::Value q = b_.param(row, 0);
      const mj::Value t = b_.add(
          b_.mul(b_.load(mj::Type::F64V, b_.add(u.base, q), 0, u.tag), vv), zv);
      const mj::Value a = b_.add(p, q);
      b_.store(b_.add(b_.load(mj::Type::F64V, a, 0, adj.tag), t), a, 0,
               adj.tag);
      const mj::Value qn = b_.add(q, ci(8 * w_));
      b_.br_cond(b_.cmp(mj::Cond::Ne, qn, ci(8 * w_ * nvec)), row, {qn}, done,
                 {});
      b_.set_block(done);
    }
    for (int64_t i = nvec * w_; i < rows; ++i) {
      const int32_t off = (int32_t)(8 * i);
      const mj::Value t = b_.add(
          b_.mul(b_.load(mj::Type::F64, u.base, off, u.tag), vj), cf(0.0));
      b_.store(b_.add(b_.load(mj::Type::F64, p, off, adj.tag), t), p, off,
               adj.tag);
    }
    const mj::Value vn = b_.add(vp, ci(8));
    b_.br_cond(b_.cmp(mj::Cond::Ne, vn, end), head,
               {b_.add(p, ci(8 * rows)), vn}, exit, {});
    b_.set_block(exit);
  }

 private:
  // Vectors of rows per pass of the forward, as Eigen's 8-packet block;
  // columns per pass of the pullback, each with its own chains.
  static constexpr int kRowVecs = 8;
  static constexpr int kCols = 4;
  mj::Builder& b_;
  GemvArith a_;
  int w_;

  mj::Value ci(int64_t v) { return b_.ci64(v); }
  mj::Value cf(double v) { return b_.cf64(v); }
  // Eigen's packet madd: one rounding when it fuses.
  mj::Value madd(mj::Value x, mj::Value y, mj::Value acc) {
    return a_.fused ? b_.fma(x, y, acc) : b_.add(b_.mul(x, y), acc);
  }
  // A scalar update cc += x * y: always two roundings.
  mj::Value add_prod(mj::Value acc, mj::Value x, mj::Value y) {
    return b_.add(acc, b_.mul(x, y));
  }
  // base + 8 * elems.
  mj::Value at(mj::Value base, mj::Value elems) {
    return b_.add(base, b_.shl(elems, ci(3)));
  }

  // nv vectors of rows from row i, then ns single rows: one pass over the
  // columns that carries every chain and the addresses of X[i, j] and
  // x[j], then the stores.
  void fwd_rows(Arr X, Arr x, Arr out, int64_t rows, int64_t cols, mj::Value i,
                int nv, int ns) {
    std::vector<mj::Type> types{mj::Type::I64, mj::Type::I64};
    std::vector<mj::Value> init{at(X.base, i), x.base};
    const mj::Value end = b_.add(x.base, ci(8 * cols));
    const mj::Value zv = nv > 0 ? b_.splat(cf(0.0)) : mj::Value{};
    for (int v = 0; v < nv; ++v) {
      types.push_back(mj::Type::F64V);
      init.push_back(zv);
    }
    for (int s = 0; s < ns; ++s) {
      types.push_back(mj::Type::F64);
      init.push_back(cf(0.0));
    }
    const mj::Block head = b_.block(types), exit = b_.block(types);
    b_.br(head, init);
    b_.set_block(head);
    const mj::Value p = b_.param(head, 0), xp = b_.param(head, 1);
    const mj::Value xj = b_.load(mj::Type::F64, xp, 0, x.tag);
    std::vector<mj::Value> next{b_.add(p, ci(8 * rows)), b_.add(xp, ci(8))};
    if (nv > 0) {
      const mj::Value xv = b_.splat(xj);
      for (int v = 0; v < nv; ++v)
        next.push_back(
            madd(b_.load(mj::Type::F64V, p, (int32_t)(8 * v * w_), X.tag), xv,
                 b_.param(head, 2 + v)));
    }
    for (int s = 0; s < ns; ++s)
      next.push_back(add_prod(
          b_.param(head, 2 + nv + s),
          b_.load(mj::Type::F64, p, (int32_t)(8 * (nv * w_ + s)), X.tag), xj));
    b_.br_cond(b_.cmp(mj::Cond::Ne, next[1], end), head, next, exit, next);
    b_.set_block(exit);
    const mj::Value o = at(out.base, i);
    for (int v = 0; v < nv; ++v)
      b_.store(b_.add(b_.param(exit, 2 + v), zv), o, (int32_t)(8 * v * w_),
               out.tag);
    for (int s = 0; s < ns; ++s)
      b_.store(b_.add(cf(0.0), b_.param(exit, 2 + nv + s)), o,
               (int32_t)(8 * (nv * w_ + s)), out.tag);
  }

  // Columns k .. k + nc - 1: their P lane chains in one pass over the
  // full packets, the lanes' sums, the remaining rows, then adj += cc.
  void bwd_cols(Arr X, Arr d, Arr adj, int64_t rows, mj::Value k, int nc) {
    const int P = a_.packet;
    const int64_t full = P * (rows / P);
    const bool vec = w_ == P;  // lane l of a vector is Eigen's lane l
    const int per = vec ? 1 : P;
    const mj::Value col0 = at(X.base, b_.mul(k, ci(rows)));
    std::vector<mj::Value> col(nc);
    for (int c = 0; c < nc; ++c) col[c] = b_.add(col0, ci(8 * rows * c));
    std::vector<mj::Value> cc(nc);
    if (full > 0) {
      // Lane l of column c reads X[j + l, c] and d[j + l] at index j.
      std::vector<mj::Value> xb(nc * per), db(per);
      for (int l = 0; l < per; ++l) {
        db[l] = l == 0 ? d.base : b_.add(d.base, ci(8 * l));
        for (int c = 0; c < nc; ++c)
          xb[c * per + l] = l == 0 ? col[c] : b_.add(col[c], ci(8 * l));
      }
      const mj::Type t = vec ? mj::Type::F64V : mj::Type::F64;
      std::vector<mj::Type> types{mj::Type::I64};
      std::vector<mj::Value> init{ci(0)};
      const mj::Value z = vec ? b_.splat(cf(0.0)) : cf(0.0);
      for (int c = 0; c < nc * per; ++c) {
        types.push_back(t);
        init.push_back(z);
      }
      const mj::Block head = b_.block(types), exit = b_.block(types);
      b_.br(head, init);
      b_.set_block(head);
      const mj::Value j = b_.param(head, 0);
      std::vector<mj::Value> next{b_.add(j, ci(P))};
      std::vector<mj::Value> dv(per);
      for (int l = 0; l < per; ++l) dv[l] = b_.load_idx(t, db[l], j, 3, d.tag);
      for (int c = 0; c < nc; ++c)
        for (int l = 0; l < per; ++l)
          next.push_back(madd(b_.load_idx(t, xb[c * per + l], j, 3, X.tag),
                              dv[l], b_.param(head, 1 + c * per + l)));
      b_.br_cond(b_.cmp(mj::Cond::Ne, next[0], ci(full)), head, next, exit,
                 next);
      b_.set_block(exit);
      for (int c = 0; c < nc; ++c) {
        if (vec) {
          cc[c] = P == 1 ? b_.extract(b_.param(exit, 1 + c), 0)
                         : b_.hadd(b_.param(exit, 1 + c));
        } else {
          cc[c] = b_.param(exit, 1 + c * per);
          for (int l = 1; l < per; ++l)  // predux of Packet2d: l0 + l1
            cc[c] = b_.add(cc[c], b_.param(exit, 1 + c * per + l));
        }
      }
    } else {
      // No full packet: predux of the zero packet.
      for (int c = 0; c < nc; ++c) cc[c] = cf(0.0);
    }
    for (int64_t j = full; j < rows; ++j) {
      const mj::Value dj =
          b_.load(mj::Type::F64, d.base, (int32_t)(8 * j), d.tag);
      for (int c = 0; c < nc; ++c)
        cc[c] = add_prod(
            cc[c], b_.load(mj::Type::F64, col[c], (int32_t)(8 * j), X.tag), dj);
    }
    // The product goes to a zeroed temporary (res += 1 * cc), which the
    // compound assignment then adds.
    const mj::Value a = at(adj.base, k);
    for (int c = 0; c < nc; ++c) {
      const mj::Value old = b_.load(mj::Type::F64, a, 8 * c, adj.tag);
      b_.store(b_.add(old, b_.add(cf(0.0), cc[c])), a, 8 * c, adj.tag);
    }
  }
};

}  // namespace linalg
}  // namespace cppjit
}  // namespace ir
}  // namespace stanli

#endif  // STANLI_JIT_VECLIFT_LINALG_HPP
