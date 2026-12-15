// pass_sparse_data_products (stanlir_passes.hpp): a product X * beta
// (OP_MATVEC) or X * B (OP_GEMM) whose X is a data matrix with mostly zero
// entries carries X in compressed sparse column form as its site's udata.
// The kernels then skip the zeros (sparse_data_product.hpp). A 0/1 X, such
// as a dummy-coded or one-hot design matrix, keeps only the positions of its
// ones, and its products add without multiplying.
//
// X is read here, while the program is prepared, from the module's data
// (Module::data_pool) or constant pool that the product's first operand
// copies. The site keeps that operand, so the kernels can fall back to the
// dense product: they do so for a non-finite beta, B or output adjoint,
// where 0 * inf or 0 * NaN would make the dense result differ, for operands
// large enough that the two orders of adding could overflow differently,
// and for an X from the module's data while the runner has other data bound.
#include <stanli/debug_switch.hpp>
#include <stanli/message_sink.hpp>
#include <stanli/optable.hpp>
#include <stanli/sparse_data_product.hpp>
#include <stanli/stanlir_passes.hpp>
#include "stanlir_passes_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <memory>
#include <vector>

namespace stanli {

SparseProductLimits sparse_product_limits(int64_t rows, int64_t cols,
                                          int64_t cb) {
  SparseProductLimits limits;
  // The shapes at which the dense kernels call BLAS when it is present: keep
  // these in step with blas::thresholds() in dense_blas.cpp. Without BLAS
  // these limits are only more cautious than they need to be.
  if (cb <= 1 ? (rows >= 256 && cols >= 64) || (rows >= 10000 && cols >= 10)
              : std::min({rows, cols, cb}) >= 32) {
    limits.max_density = cb <= 1 ? 0.03 : 0.01;
    limits.max_indicator_density = cb <= 1 ? 0.05 : 0.01;
  } else if (cb >= 4) {
    limits.max_density = 0.25;
    limits.max_indicator_density = 0.3;
  }
  return limits;
}

std::shared_ptr<SparseDataMatrix> compress_sparse_data_matrix(
    const double* x, int64_t rows, int64_t cols,
    const SparseProductLimits& limits) {
  if (x == nullptr || rows <= 0 || cols <= 0) return nullptr;
  if (rows > std::numeric_limits<int32_t>::max() ||
      cols > std::numeric_limits<int32_t>::max() / rows)
    return nullptr;
  const int64_t n = rows * cols;
  if (n < limits.min_elems) return nullptr;
  int64_t nnz = 0;
  bool indicator = true;
  for (int64_t i = 0; i < n; ++i) {
    // False for a NaN and an infinity too.
    if (!(std::fabs(x[i]) <= kSparseMaxEntry)) return nullptr;
    if (x[i] != 0.0) {
      ++nnz;
      indicator = indicator && x[i] == 1.0;
    }
  }
  const double density = (double)nnz / (double)n;
  if (density > (indicator ? limits.max_indicator_density : limits.max_density))
    return nullptr;
  auto s = std::make_shared<SparseDataMatrix>();
  s->rows = rows;
  s->cols = cols;
  s->indicator = indicator;
  s->col_start.reserve((size_t)cols + 1);
  s->row.reserve((size_t)nnz);
  if (!indicator) s->value.reserve((size_t)nnz);
  s->col_start.push_back(0);
  for (int64_t j = 0; j < cols; ++j) {
    const double* col = x + j * rows;
    for (int64_t r = 0; r < rows; ++r) {
      if (col[r] == 0.0) continue;
      s->row.push_back((int32_t)r);
      if (!indicator) s->value.push_back(col[r]);
    }
    s->col_start.push_back((int32_t)s->row.size());
  }
  return s;
}

namespace ir {

namespace {

bool env_on(const char* v) { return v && v[0] != '\0' && v[0] != '0'; }

// The values of the module data or constant that `v` copies, or null. `v`
// must be the whole output of an Arg (data) or a Const (pool) op of `len`
// values. *from_data tells which. Only the module's own data counts: it is
// what the runner binds unless set_data binds other data, which the kernels
// see (EvalState::data_rebound).
const double* data_values(const Module& m, const pass_detail::FnInfo& info,
                          ValueId v, int64_t len, bool* from_data) {
  const OpId d = info.def(v);
  if (!d.valid()) return nullptr;
  const Op def = m.op(d);
  if (def.n_out != 1 || m.out(def, 0) != v) return nullptr;
  *from_data = def.kind == OpKind::Arg;
  if (def.kind == OpKind::Arg &&
      (int64_t)def.aux + len <= (int64_t)m.data_pool.size())
    return m.data_pool.data() + def.aux;
  if (def.kind == OpKind::Const &&
      (int64_t)def.aux + len <= (int64_t)m.pool.size())
    return m.pool.data() + def.aux;
  return nullptr;
}

}  // namespace

int pass_sparse_data_products(Module& m, uint32_t fn_idx) {
  if (env_on(debug_env("STANLI_DISABLE_SPARSE_PRODUCTS"))) return 0;
  const bool diag = env_on(debug_env("STANLI_SPARSE_PRODUCTS_DIAG"));
  const pass_detail::FnInfo info =
      pass_detail::analyze(m, fn_idx, /*activity=*/false);
  int changed = 0;
  for (OpId oi : info.ops) {
    const Op op = m.op(oi);
    if (op.kind != OpKind::CallKernel ||
        (KernelCall)op.sub != KernelCall::Forward || op.n_in != 2 ||
        op.aux >= m.sites.size())
      continue;
    const KernelSite& site = m.sites[op.aux];
    const bool matvec = site.opcode == OP_MATVEC;
    if ((!matvec && site.opcode != OP_GEMM) || site.udata != nullptr ||
        site.dyn_lengths != 0 || site.n_in != 2 ||
        site.idata.size() < (matvec ? 2u : 3u))
      continue;
    const int64_t rows = site.idata[0], cols = site.idata[1];
    if (rows <= 0 || cols <= 0 || site.in_len[0] != rows * cols) continue;
    bool from_data = false;
    const double* x =
        data_values(m, info, m.in(op, 0), rows * cols, &from_data);
    if (x == nullptr) continue;
    const int64_t cb = matvec ? 1 : site.idata[2];
    std::shared_ptr<SparseDataMatrix> s = compress_sparse_data_matrix(
        x, rows, cols, sparse_product_limits(rows, cols, cb));
    if (!s) continue;
    s->from_data = from_data;
    if (diag)
      emit_diagnosticf(
          "[sparse_product] %s rows=%lld cols=%lld nnz=%lld indicator=%d",
          matvec ? "matvec" : "gemm", (long long)rows, (long long)cols,
          (long long)s->nnz(), s->indicator ? 1 : 0);
    // Its own copy of the site: another call may share this one.
    KernelSite sparse = site;
    sparse.udata = std::move(s);
    m.sites.push_back(std::move(sparse));
    m.set_op_aux(oi, (uint32_t)(m.sites.size() - 1));
    ++changed;
  }
  return changed;
}

}  // namespace ir
}  // namespace stanli
