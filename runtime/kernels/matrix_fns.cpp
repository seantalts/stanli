// Structural matrix ops: diag_matrix, add_diag, diag_pre_multiply and
// diag_post_multiply, transpose and (log_)softmax.
// register_matrix_kernels() below registers these and calls the other
// pieces' registrations: the quadratic forms and products
// (matrix_product.cpp), the factorizations (matrix_factor.cpp), the
// eigendecomposition and matrix_exp (matrix_spectral.cpp), GP
// covariances (matrix_gp.cpp), the multivariate normal densities
// (matrix_mvn.cpp), the ordered densities and the categorical and ordered
// GLMs (matrix_ordered.cpp), wiener (matrix_wiener.cpp), the tail CDFs
// (matrix_tail_cdf.cpp) and the solves (matrix_solve.cpp). Shared helpers are
// in matrix_fns_impl.hpp.
//
// Matrices live in slots column-major, matching Eigen and the rest of the
// pipeline, so a flat slot maps straight onto Map<MatrixXd>. Most forwards
// run the prim (double) implementation and backwards replay the same call on
// a nested var tape, seeded with the dot trick.
#include "matrix_fns_impl.hpp"

#include <stanli/block_math.hpp>
#include <stan/math/prim/fun/log_softmax.hpp>
#include <stan/math/prim/fun/softmax.hpp>

namespace stanli {
namespace {

// ---- diag_matrix(v) -------------------------------------------------------
void diag_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.in[0].len;
  for (int64_t i = 0; i < n * n; ++i) ctx.out.data[i] = 0.0;
  for (int64_t i = 0; i < n; ++i) ctx.out.data[i * n + i] = ctx.in[0].data[i];
}
void diag_bwd(KernelCtx& ctx) {
  if (ctx.in_adj[0].data == nullptr) return;
  const int64_t n = ctx.in[0].len;
  for (int64_t i = 0; i < n; ++i)
    ctx.in_adj[0].data[i] += ctx.out_adj_vec.data[i * n + i];
}

// ---- add_diag(A, d) -------------------------------------------------------
// idata = {rows, cols}; variant 0 is a vector diagonal, 1 is a scalar.
// ---- diag_pre_multiply(v, M) and diag_post_multiply(M, v) ---------------
// Variant bit 0 clear: in = {v (rows), M}; set: in = {M, v (cols)}. Bit 1
// marks the pair that quad_form_diag lowers to, which the kernel runs the
// same way. idata = {rows, cols}. The adjoints follow Stan Math's reverse
// callbacks (rev/fun/diag_*_multiply.hpp). Their operands are var views,
// which Eigen cannot load as packets, so each row or column sum runs in
// coefficient order from the first coefficient; the loops below keep that
// order.
void diag_multiply_fwd(KernelCtx& ctx) {
  const int64_t rows = ctx.idata[0], cols = ctx.idata[1];
  const bool pre = (ctx.variant & 1u) == 0;
  const double* v = ctx.in[pre ? 0 : 1].data;
  const double* m = ctx.in[pre ? 1 : 0].data;
  for (int64_t j = 0; j < cols; ++j)
    for (int64_t i = 0; i < rows; ++i)
      ctx.out.data[j * rows + i] = (pre ? v[i] : v[j]) * m[j * rows + i];
}
void diag_multiply_bwd(KernelCtx& ctx) {
  const int64_t rows = ctx.idata[0], cols = ctx.idata[1];
  if (rows == 0 || cols == 0) return;
  const bool pre = (ctx.variant & 1u) == 0;
  const double* g = ctx.out_adj_vec.data;
  const double* v = ctx.in[pre ? 0 : 1].data;
  const double* m = ctx.in[pre ? 1 : 0].data;
  double* v_adj = ctx.in_adj[pre ? 0 : 1].data;
  double* m_adj = ctx.in_adj[pre ? 1 : 0].data;
  if (v_adj) {
    if (pre) {
      // m.cwiseProduct(ret.adj()).rowwise().sum()
      for (int64_t i = 0; i < rows; ++i) {
        double sum = m[i] * g[i];
        for (int64_t j = 1; j < cols; ++j)
          sum += m[j * rows + i] * g[j * rows + i];
        v_adj[i] += sum;
      }
    } else {
      // m.cwiseProduct(ret.adj()).colwise().sum()
      for (int64_t j = 0; j < cols; ++j) {
        double sum = m[j * rows] * g[j * rows];
        for (int64_t i = 1; i < rows; ++i)
          sum += m[j * rows + i] * g[j * rows + i];
        v_adj[j] += sum;
      }
    }
  }
  if (m_adj)
    for (int64_t j = 0; j < cols; ++j)
      for (int64_t i = 0; i < rows; ++i)
        m_adj[j * rows + i] += (pre ? v[i] : v[j]) * g[j * rows + i];
}

// ---- symmetrize_from_lower_tri(M) -----------------------------------------
// Copies the lower triangle of a square matrix onto its upper triangle;
// backward folds symmetric adjoints onto the lower triangle and diagonal.
void symmetrize_from_lower_tri_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  MapM out(ctx.out.data, n, n);
  CMapM m(ctx.in[0].data, n, n);
  for (int64_t j = 0; j < n; ++j) {
    out(j, j) = m(j, j);
    for (int64_t i = j + 1; i < n; ++i) {
      const double v = m(i, j);
      out(i, j) = v;
      out(j, i) = v;
    }
  }
}
void symmetrize_from_lower_tri_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t n = ctx.idata[0];
  const double* g = ctx.out_adj_vec.data;
  double* a = ctx.in_adj[0].data;
  for (int64_t j = 0; j < n; ++j) {
    a[j * n + j] += g[j * n + j];
    for (int64_t i = j + 1; i < n; ++i)
      a[j * n + i] += g[j * n + i] + g[i * n + j];
  }
}

void add_diag_fwd(KernelCtx& ctx) {
  const int64_t rows = ctx.idata[0], cols = ctx.idata[1];
  MapM out(ctx.out.data, rows, cols);
  out = CMapM(ctx.in[0].data, rows, cols);
  const int64_t n = std::min(rows, cols);
  for (int64_t i = 0; i < n; ++i)
    out(i, i) += ctx.in[1].data[ctx.variant == 1 ? 0 : i];
}
void add_diag_bwd(KernelCtx& ctx) {
  const int64_t rows = ctx.idata[0], cols = ctx.idata[1];
  if (ctx.in_adj[0].data) {
    double* dst = ctx.in_adj[0].data;
    const double* src = ctx.out_adj_vec.data;
    const int64_t total = rows * cols;
    int64_t i = 0;
    for (; i + 3 < total; i += 4) {
      const double s0 = src[i], s1 = src[i + 1], s2 = src[i + 2],
                   s3 = src[i + 3];
      dst[i] += s0;
      dst[i + 1] += s1;
      dst[i + 2] += s2;
      dst[i + 3] += s3;
    }
    for (; i < total; ++i) dst[i] += src[i];
  }
  if (!ctx.in_adj[1].data) return;
  const int64_t n = std::min(rows, cols);
  if (ctx.variant == 1) {
    // Eigen creates the diagonal scalar additions in increasing coefficient
    // order; Stan's tape replays them in reverse.
    for (int64_t i = n; i-- > 0;)
      ctx.in_adj[1].data[0] += ctx.out_adj_vec.data[i * rows + i];
  } else {
    for (int64_t i = 0; i < n; ++i)
      ctx.in_adj[1].data[i] += ctx.out_adj_vec.data[i * rows + i];
  }
}

// ---- transpose ------------------------------------------------------------
// idata = {rows, cols} of the input; output is cols x rows, col-major.
void transpose_fwd(KernelCtx& ctx) {
  const int64_t r = ctx.idata[0], c = ctx.idata[1];
  for (int64_t j = 0; j < c; ++j)
    for (int64_t i = 0; i < r; ++i)
      ctx.out.data[i * c + j] = ctx.in[0].data[j * r + i];
}
void transpose_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t r = ctx.idata[0], c = ctx.idata[1];
  for (int64_t j = 0; j < c; ++j)
    for (int64_t i = 0; i < r; ++i)
      ctx.in_adj[0].data[j * r + i] += ctx.out_adj_vec.data[i * c + j];
}

inline double sum_nonmax_exp_chunk(const double* e, int64_t off, int k,
                                   int64_t max_idx) {
  double csum = 0.0;
  for (int i = 0; i < k; ++i)
    if (off + i != max_idx) csum += e[i];
  return csum;
}

inline void softmax_contiguous(int64_t n, const double* x, double* out) {
  if (n == 0) return;
  double max_x = x[0];
  for (int64_t k = 1; k < n; ++k) {
    const double v = x[k];
    if (std::isnan(v)) {
      Eigen::Map<const Eigen::VectorXd> xm(x, n);
      Eigen::Map<Eigen::VectorXd> om(out, n);
      om = stan::math::softmax(xm);
      return;
    }
    if (v > max_x) max_x = v;
  }
  if (!std::isfinite(max_x)) {
    Eigen::Map<const Eigen::VectorXd> xm(x, n);
    Eigen::Map<Eigen::VectorXd> om(out, n);
    om = stan::math::softmax(xm);
    return;
  }
  const Eigen::Map<const Eigen::ArrayXd> xa(x, n);
  Eigen::Map<Eigen::ArrayXd> oa(out, n);
  oa = (xa - max_x).exp();
  const double sum = oa.sum();
  oa /= sum;
}

template <typename F>
void grouped_unary_fwd(KernelCtx& ctx, F&& f) {
  const int64_t groups = ctx.idata[0], width = ctx.idata[1];
  const bool interleaved = ctx.idata[2] != 0;
  const auto cell = [&](int64_t g, int64_t j) {
    return interleaved ? j * groups + g : g * width + j;
  };
  ScratchMark scratch(ctx_scratch(ctx));
  const size_t w = static_cast<size_t>(width);
  Eigen::Map<Eigen::VectorXd> input(scratch.arena()->alloc<double>(w), width);
  Eigen::Map<Eigen::VectorXd> output(scratch.arena()->alloc<double>(w), width);
  for (int64_t g = 0; g < groups; ++g) {
    for (int64_t j = 0; j < width; ++j) input[j] = ctx.in[0].data[cell(g, j)];
    f(input, output);
    for (int64_t j = 0; j < width; ++j) ctx.out.data[cell(g, j)] = output[j];
  }
}

void softmax_fwd(KernelCtx& ctx) {
  if (ctx.n_idata == 3) {
    const int64_t groups = ctx.idata[0], width = ctx.idata[1];
    const bool interleaved = ctx.idata[2] != 0;
    if (!interleaved) {
      for (int64_t g = 0; g < groups; ++g)
        softmax_contiguous(width, ctx.in[0].data + g * width,
                           ctx.out.data + g * width);
      return;
    }
    grouped_unary_fwd(ctx, [](const auto& x, auto& out) {
      softmax_contiguous(x.size(), x.data(), out.data());
    });
    return;
  }
  softmax_contiguous(ctx.in[0].len, ctx.in[0].data, ctx.out.data);
}
void softmax_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  if (ctx.n_idata != 3) {
    softmax_rule(ctx.in[0].len, ctx.out.data, ctx.out_adj_vec.data,
                 ctx.in_adj[0].data);
    return;
  }
  const int64_t groups = ctx.idata[0], width = ctx.idata[1];
  const bool interleaved = ctx.idata[2] != 0;
  const double* out_adj =
      ctx.out.len == 1 ? &ctx.out_adj : ctx.out_adj_vec.data;
  for (int64_t g = 0; g < groups; ++g) {
    const int64_t base = interleaved ? g : g * width;
    softmax_rule(width, ctx.out.data + base, out_adj + base,
                 ctx.in_adj[0].data + base, interleaved ? groups : 1);
  }
}
inline void log_softmax_contiguous(int64_t n, const double* x, double* out) {
  if (n == 0) return;
  double max_x = x[0];
  int64_t max_idx = 0;
  for (int64_t k = 1; k < n; ++k) {
    const double v = x[k];
    if (std::isnan(v)) {
      Eigen::Map<const Eigen::VectorXd> xm(x, n);
      Eigen::Map<Eigen::VectorXd> om(out, n);
      om = stan::math::log_softmax(xm);
      return;
    }
    if (v > max_x) {
      max_x = v;
      max_idx = k;
    }
  }
  if (!std::isfinite(max_x)) {
    Eigen::Map<const Eigen::VectorXd> xm(x, n);
    Eigen::Map<Eigen::VectorXd> om(out, n);
    om = stan::math::log_softmax(xm);
    return;
  }
  if (n >= 16) {
    alignas(64) double xbuf[64], ebuf[64];
    double sum_nonmax = 0.0;
    for (int64_t off = 0; off < n; off += 64) {
      const int k = static_cast<int>(std::min<int64_t>(64, n - off));
      for (int i = 0; i < k; ++i) {
        const double d = x[off + i] - max_x;
        xbuf[i] = d;
        out[off + i] = d;
      }
      block_math::block_exp(xbuf, ebuf, k);
      sum_nonmax += sum_nonmax_exp_chunk(ebuf, off, k, max_idx);
    }
    const double lse_shift = std::log1p(sum_nonmax);
    for (int64_t i = 0; i < n; ++i) out[i] -= lse_shift;
    return;
  }
  const Eigen::Map<const Eigen::ArrayXd> xa(x, n);
  Eigen::Map<Eigen::ArrayXd> oa(out, n);
  oa = xa - max_x;
  const double lse_shift = std::log(oa.exp().sum());
  oa -= lse_shift;
}
void log_softmax_fwd(KernelCtx& ctx) {
  if (ctx.n_idata == 3) {
    const int64_t groups = ctx.idata[0], width = ctx.idata[1];
    const bool interleaved = ctx.idata[2] != 0;
    if (!interleaved) {
      for (int64_t g = 0; g < groups; ++g)
        log_softmax_contiguous(width, ctx.in[0].data + g * width,
                               ctx.out.data + g * width);
      return;
    }
    grouped_unary_fwd(ctx, [](const auto& x, auto& out) {
      log_softmax_contiguous(x.size(), x.data(), out.data());
    });
    return;
  }
  log_softmax_contiguous(ctx.in[0].len, ctx.in[0].data, ctx.out.data);
}
void log_softmax_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const double* out_adj =
      ctx.out.len == 1 ? &ctx.out_adj : ctx.out_adj_vec.data;
  if (ctx.n_idata != 3) {
    log_softmax_rule(ctx.in[0].len, ctx.out.data, out_adj, ctx.in_adj[0].data);
    return;
  }
  const int64_t groups = ctx.idata[0], width = ctx.idata[1];
  const bool interleaved = ctx.idata[2] != 0;
  for (int64_t g = 0; g < groups; ++g) {
    const int64_t base = interleaved ? g : g * width;
    log_softmax_rule(width, ctx.out.data + base, out_adj + base,
                     ctx.in_adj[0].data + base, interleaved ? groups : 1);
  }
}

}  // namespace

void register_matrix_kernels() {
  Kernel log_softmax{log_softmax_fwd, log_softmax_bwd, nullptr};
  log_softmax.derivative_mechanism = "closed form";
  register_kernel(OP_LOG_SOFTMAX, log_softmax);
  Kernel softmax{softmax_fwd, softmax_bwd, nullptr};
  softmax.derivative_mechanism = "closed form";
  register_kernel(OP_SOFTMAX, softmax);
  // The wishart, inv_wishart, lkj_corr, multi_gp, multi_student_t and
  // multi_student_t_cholesky densities, lkj_cov, multi_normal_prec,
  // multinomial, multinomial_logit, dirichlet_multinomial and dirichlet have
  // no kernel:
  // the MIR lowering inlines them from runtime/stdlib (stdlib_mir.hpp) before
  // it would emit one, and so does the interpreter.

  register_kernel(OP_DIAG_MATRIX, Kernel{diag_fwd, diag_bwd, nullptr, nullptr,
                                         backward_reads_none});
  register_kernel(OP_ADD_DIAG, Kernel{add_diag_fwd, add_diag_bwd, nullptr,
                                      nullptr, backward_reads_none});
  register_kernel(OP_DIAG_MULTIPLY,
                  Kernel{diag_multiply_fwd, diag_multiply_bwd, nullptr, nullptr,
                         backward_reads_bilinear});
  register_kernel(OP_TRANSPOSE, Kernel{transpose_fwd, transpose_bwd, nullptr,
                                       nullptr, backward_reads_none});
  register_kernel(
      OP_SYMMETRIZE_FROM_LOWER_TRI,
      Kernel{symmetrize_from_lower_tri_fwd, symmetrize_from_lower_tri_bwd,
             nullptr, nullptr, backward_reads_none});
  register_solve_kernels();
  register_matrix_product_kernels();
  register_matrix_factor_kernels();
  register_matrix_spectral_kernels();
  register_matrix_lyapunov_kernels();
  register_complex_fft_solve_kernels();
  register_complex_decomp_kernels();
  register_matrix_gp_kernels();
  register_matrix_mvn_kernels();
  register_matrix_ordered_kernels();
  register_matrix_wiener_kernels();
  register_matrix_tail_cdf_kernels();
}

}  // namespace stanli
