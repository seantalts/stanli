// pass_unique_rows (stanli/stanlir_unique_row.hpp).
#include <stanli/debug_switch.hpp>
#include <stanli/density_layout.hpp>
#include <stanli/message_sink.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir_unique_row.hpp>

#include "stanlir_passes_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace stanli {
namespace ir {

namespace {

uint64_t mix(uint64_t h) {
  h ^= h >> 30;
  h *= 0xbf58476d1ce4e5b9ULL;
  h ^= h >> 27;
  h *= 0x94d049bb133111ebULL;
  return h ^ (h >> 31);
}

}  // namespace

std::optional<RowGroups> group_rows(const std::vector<const double*>& cols,
                                    int64_t n_rows, int64_t max_groups) {
  RowGroups g;
  if (n_rows < 0 || max_groups < 0) return std::nullopt;
  g.group_of.resize((size_t)n_rows);
  // Open addressing at a load of at most one half. A hash only finds the
  // candidates; every match is checked value by value.
  size_t cap = 16;
  while (cap < 2 * (size_t)std::min(max_groups, n_rows) + 2) cap <<= 1;
  std::vector<int32_t> slot(cap, -1);
  for (int64_t n = 0; n < n_rows; ++n) {
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (const double* c : cols) h = mix(h ^ pass_detail::bits_of(c[n]));
    for (size_t at = h & (cap - 1);; at = (at + 1) & (cap - 1)) {
      const int32_t s = slot[at];
      if (s < 0) {
        if (g.count() >= max_groups) return std::nullopt;
        slot[at] = (int32_t)g.count();
        g.group_of[(size_t)n] = slot[at];
        g.first.push_back((int32_t)n);
        break;
      }
      const int64_t r = g.first[(size_t)s];
      bool same = true;
      for (size_t k = 0; same && k < cols.size(); ++k)
        same = pass_detail::bits_of(cols[k][n]) ==
               pass_detail::bits_of(cols[k][r]);
      if (same) {
        g.group_of[(size_t)n] = s;
        break;
      }
    }
  }
  return g;
}

namespace {

// Fewer rows than this are not worth an analysis.
constexpr int64_t kMinRows = 16;

// The fewest multiply-adds, (N - U) * P, that a deduplicated product must
// save. With fewer, its fixed costs outweigh the saving: products of 40 rows
// (brms_s_by: N = 40, P = 8, U = 9; brms_nonlinear and brms_nlf: N = 40, P = 1,
// U = 1) ran 13% to 52% slower on x86_64. Measured on an M-series Mac,
// products that save 400 to 2500 ran from 1% faster to 6% slower, and
// prophet (N = 1169, P = 25, U = 26) ran 17% faster.
constexpr int64_t kMinProductSaved = 2048;

// -log(2 pi) / 2, as normal_lpdf adds it.
constexpr double kNegLogSqrtTwoPi = -0.918938533204672741780329736405617639;

// Neumaier's compensated sum.
struct CompSum {
  double s = 0.0, c = 0.0;
  void add(double x) {
    const double t = s + x;
    c += std::fabs(s) >= std::fabs(x) ? (s - t) + x : (x - t) + s;
    s = t;
  }
  double value() const { return s + c; }
};

enum class Family { Normal, BernoulliLogit, BinomialLogit, PoissonLog };

// A likelihood term over a linear predictor of a data design.
struct Term {
  OpId op;  // the density or GLM call
  Family family = Family::Normal;
  bool glm = false;
  bool scalar_y = false;  // a GLM's outcome is one value shared by every row
  DensityMode mode;
  int64_t N = 0;
  ValueId sigma;  // normal: the scale
  bool sigma_active = false;
  // The predictor: X * beta (the MATVEC `product`, or the GLM's own
  // design) plus addends, the scalars and data vectors of `mu`'s chain of
  // Adds, or the GLM's intercept.
  ValueId mu, X, beta, alpha;
  OpId product;
  int64_t P = 0;
  std::vector<OpId> moved;  // the chain, in order: it moves to the fallback
  std::vector<const double*> key;  // X's columns, then the data addends
  std::vector<double> y, trials;
};

class UniqueRows {
 public:
  UniqueRows(Module& m, uint32_t fn) : m_(m), fn_(fn) {}

  int run(UniqueRowStats* stats) {
    int changed = 0;
    for (bool again = true; again;) {
      again = false;
      index();
      for (OpId oi : order_) {
        Term t;
        if (term(oi, &t) && collapse(t)) {
          ++stats->terms_collapsed;
          again = true;
          break;
        }
      }
      changed += again;
    }
    for (bool again = true; again;) {
      again = false;
      index();
      for (OpId oi : order_)
        if (dedupe(oi)) {
          ++stats->products_deduplicated;
          again = true;
          ++changed;
          break;
        }
    }
    return changed;
  }

 private:
  int64_t len(ValueId v) const { return m_.type(v).size(); }
  OpId def(ValueId v) const { return v.v < def_.size() ? def_[v.v] : OpId{}; }

  void index() {
    def_.assign(m_.types.size(), OpId{});
    uses_.assign(m_.types.size(), 0);
    region_of_.assign(m_.num_ops(), RegionId{});
    in_loop_.assign(m_.regions.size(), 0);
    order_.clear();
    reg_dyn_ = ir::compute_region_has_dyn(m_, m_.functions[fn_].body);
    walk(m_.functions[fn_].body, false);
    for (ValueId r : m_.functions[fn_].results) ++uses_[r.v];
  }
  void walk(RegionId r, bool in_loop) {
    in_loop_[r.v] = in_loop;
    for (OpId oi : m_.region(r).ops) {
      const Op op = m_.op(oi);
      order_.push_back(oi);
      region_of_[oi.v] = r;
      for (int k = 0; k < op.n_in; ++k) ++uses_[m_.in(op, k).v];
      for (int k = 0; k < op.n_out; ++k) def_[m_.out(op, k).v] = oi;
      const bool loop = op.kind == OpKind::For || op.kind == OpKind::While;
      for (int k = 0; k < op.n_regions; ++k)
        walk(op.region_id(k), in_loop || loop);
    }
  }

  // The values of v when an Arg (the bound data) or a Const defines it.
  const double* values(ValueId v) const {
    if (m_.type(v).is_dyn() || m_.type(v).elem != Elem::F64) return nullptr;
    return pass_detail::const_or_data_pool_ptr(m_, def(v), v);
  }
  const double* const_i32_values(ValueId v) const {
    if (m_.type(v).is_dyn() || m_.type(v).elem != Elem::I32) return nullptr;
    const OpId d = def(v);
    if (!d.valid() || m_.op(d).kind != OpKind::Const) return nullptr;
    return &m_.pool[m_.op(d).aux];
  }
  static bool all_finite(const double* p, int64_t n) {
    for (int64_t k = 0; k < n; ++k)
      if (!std::isfinite(p[k])) return false;
    return true;
  }
  bool movable(OpId d, const Term& t) const {
    return region_of_[d.v] == region_of_[t.op.v];
  }

  // A forward OP_MATVEC of a data matrix: its rows, columns and design.
  bool matvec(OpId d, int64_t* rows, int64_t* cols) const {
    const Op op = m_.op(d);
    if (!pass_detail::is_fwd_call(op, 2, 1, /*no_regions=*/true)) return false;
    const KernelSite& s = m_.site(op.site_id());
    if (s.opcode != OP_MATVEC || s.idata.size() != 2) return false;
    *rows = s.idata[0];
    *cols = s.idata[1];
    return *rows > 0 && *cols > 0 && len(m_.in(op, 0)) == *rows * *cols &&
           len(m_.in(op, 1)) == *cols && len(m_.out(op, 0)) == *rows &&
           values(m_.in(op, 0)) != nullptr;
  }

  // A canonical Binary Add.
  bool is_add(const Op& op) const {
    return op.n_in == 2 && op.n_out == 1 && op.kind == OpKind::Binary &&
           (BinaryOp)op.sub == BinaryOp::Add;
  }

  // Whether a, an operand of the location's chain, is a scalar, a finite
  // data vector of N elements (then a key column), or a single-use Gather of
  // a parameter/data vector by a constant in-range index vector (its index
  // vector becomes a key column).
  bool leaf(ValueId a, Term* t) const {
    if (len(a) == 1) return m_.type(a).elem == Elem::F64;
    if (len(a) != t->N) return false;
    if (const double* p = values(a)) {
      if (!all_finite(p, t->N)) return false;
      t->key.push_back(p);
      return true;
    }
    const OpId ad = def(a);
    if (!ad.valid() || !movable(ad, *t) || uses_[a.v] != 1) return false;
    const Op aop = m_.op(ad);
    if (aop.kind != OpKind::Gather || aop.law != 0 || aop.n_in != 2 ||
        aop.n_out != 1 || m_.type(a).elem != Elem::F64)
      return false;
    const ValueId r = m_.in(aop, 0), idx = m_.in(aop, 1);
    if (m_.type(r).rank != 1 || m_.type(r).elem != Elem::F64 || len(r) < 1 ||
        len(idx) != t->N)
      return false;
    const double* jp = const_i32_values(idx);
    if (!jp) return false;
    for (int64_t k = 0; k < t->N; ++k) {
      const double x = jp[k];
      if (!(x >= 0.0) || x >= (double)len(r) || x != std::trunc(x))
        return false;
    }
    t->key.push_back(jp);
    t->moved.push_back(ad);
    return true;
  }

  // Whether v, of N elements, is X * beta plus scalars and data vectors,
  // added by Adds that only the chain reads.
  bool location(ValueId v, Term* t) const {
    const OpId d = def(v);
    if (!d.valid() || !movable(d, *t) || uses_[v.v] != 1) return false;
    const Op op = m_.op(d);
    int64_t rows, cols;
    if (matvec(d, &rows, &cols)) {
      if (t->product.valid() || rows != t->N) return false;
      t->product = d;
      t->X = m_.in(op, 0);
      t->beta = m_.in(op, 1);
      t->P = cols;
      t->moved.push_back(d);
      return true;
    }
    if (!is_add(op) || len(v) != t->N) return false;
    int chain = -1;
    for (int k = 0; k < 2; ++k) {
      if (leaf(m_.in(op, k), t)) continue;
      if (chain >= 0) return false;
      chain = k;
    }
    if (chain < 0 || !location(m_.in(op, chain), t)) return false;
    t->moved.push_back(d);
    return true;
  }

  // Integer outcomes from a flat idata array of N values, or one shared.
  static bool flat_outcomes(const KernelSite& s, int64_t N,
                            std::vector<double>* y) {
    const int64_t n = (int64_t)s.idata.size();
    if (n != N && n != 1) return false;
    y->resize((size_t)N);
    for (int64_t k = 0; k < N; ++k) (*y)[(size_t)k] = s.idata[n == 1 ? 0 : k];
    return true;
  }

  // Whether op `oi` is a likelihood term that the rewrite takes.
  bool term(OpId oi, Term* t) const {
    const Op op = m_.op(oi);
    if (op.kind != OpKind::CallKernel ||
        (KernelCall)op.sub != KernelCall::Forward || op.n_out != 1 ||
        op.n_regions != 0 || (op.flags & kEffect) ||
        ir::op_tree_has_dyn(m_, op, reg_dyn_) || in_loop_[region_of_[oi.v].v] ||
        is_fallback(region_of_[oi.v].v) || len(m_.out(op, 0)) != 1)
      return false;
    const KernelSite& s = m_.site(op.site_id());
    if (s.stateful || s.make_state || s.udata) return false;
    t->op = oi;
    t->mode = DensityMode::of(s.variant);
    if (t->mode.elementwise || t->mode.active == 0) return false;
    switch (s.opcode) {
      case OP_NORMAL_LPDF:
        t->family = Family::Normal;
        break;
      case OP_BERNOULLI_LOGIT_LPMF:
      case OP_BERNOULLI_LOGIT_GLM_LPMF:
        t->family = Family::BernoulliLogit;
        break;
      case OP_BINOMIAL_LOGIT_LPMF:
        t->family = Family::BinomialLogit;
        break;
      case OP_POISSON_LOG_LPMF:
      case OP_POISSON_LOG_GLM_LPMF:
        t->family = Family::PoissonLog;
        break;
      case OP_NORMAL_ID_GLM_LPDF:
        t->family = Family::Normal;
        t->glm = true;
        break;
      default:
        return false;
    }
    t->glm = t->glm || s.opcode == OP_BERNOULLI_LOGIT_GLM_LPMF ||
             s.opcode == OP_POISSON_LOG_GLM_LPMF;
    const bool normal = t->family == Family::Normal;
    if (t->glm ? !glm_term(op, s, t) : !vector_term(op, s, t)) return false;
    if (t->N < kMinRows || (int64_t)t->y.size() != t->N) return false;
    // Outcomes in the family's support; otherwise the term rejects or is
    // -inf on every call, and it stays as it is.
    for (int64_t n = 0; n < t->N; ++n) {
      const double y = t->y[(size_t)n];
      switch (t->family) {
        case Family::Normal:
          if (!std::isfinite(y)) return false;
          break;
        case Family::BernoulliLogit:
          if (y != 0.0 && y != 1.0) return false;
          break;
        case Family::PoissonLog:
          if (y < 0.0) return false;
          break;
        case Family::BinomialLogit:
          if (y < 0.0 || t->trials[(size_t)n] < y) return false;
          break;
      }
    }
    return !normal || len(t->sigma) == 1;
  }

  bool prepend_design_cols(Term* t) const {
    const double* X = values(t->X);
    if (!X || !all_finite(X, t->N * t->P)) return false;
    std::vector<const double*> key;
    key.reserve((size_t)t->P + t->key.size());
    for (int64_t k = 0; k < t->P; ++k) key.push_back(X + k * t->N);
    key.insert(key.end(), t->key.begin(), t->key.end());
    t->key = std::move(key);
    return true;
  }

  bool load_y_vec(const Op& op, Term* t) const {
    const ValueId yv = m_.in(op, 0);
    const double* y = len(yv) == t->N ? values(yv) : nullptr;
    if (!y) return false;
    t->y.assign(y, y + t->N);
    return true;
  }

  bool vector_term(const Op& op, const KernelSite& s, Term* t) const {
    ValueId mu;
    if (t->family == Family::Normal) {
      if (op.n_in != 3) return false;
      mu = m_.in(op, 1);
      t->N = len(mu);
      if (!load_y_vec(op, t)) return false;
      t->sigma = m_.in(op, 2);
      t->sigma_active = t->mode.is_active(2);
    } else {
      if (op.n_in != 1) return false;
      mu = m_.in(op, 0);
      t->N = len(mu);
      if (t->family == Family::BinomialLogit) {
        IntGroups g;
        if (!try_int_groups(s.idata.data(), (int64_t)s.idata.size(), 2, &g))
          return false;
        for (int k = 0; k < 2; ++k)
          if (!g.group[k].scalar && g.group[k].count != t->N) return false;
        t->y.resize((size_t)t->N);
        t->trials.resize((size_t)t->N);
        for (int64_t n = 0; n < t->N; ++n) {
          t->y[(size_t)n] = g.group[0].at(n);
          t->trials[(size_t)n] = g.group[1].at(n);
        }
      } else if (!flat_outcomes(s, t->N, &t->y)) {
        return false;
      }
    }
    t->mu = mu;
    // The design's columns come first in the key.
    return t->N >= kMinRows && location(mu, t) && prepend_design_cols(t);
  }

  bool glm_term(const Op& op, const KernelSite& s, Term* t) const {
    const bool normal = t->family == Family::Normal;
    if (op.n_in != (normal ? 5 : 3)) return false;
    GlmLayout L;
    if (!try_glm_layout(s.idata.data(), (int64_t)s.idata.size(), &L) ||
        L.row_vector_design() || L.rows <= 0 || L.cols <= 0)
      return false;
    t->N = L.rows;
    t->P = L.cols;
    const int x = normal ? 1 : 0;
    t->X = m_.in(op, x);
    t->alpha = m_.in(op, x + 1);
    t->beta = m_.in(op, x + 2);
    if (len(t->X) != t->N * t->P || len(t->beta) != t->P ||
        !prepend_design_cols(t))
      return false;
    if (len(t->alpha) != 1) {
      const double* a = len(t->alpha) == t->N ? values(t->alpha) : nullptr;
      if (!a || !all_finite(a, t->N)) return false;
      t->key.push_back(a);
    }
    if (normal) {
      if (L.n_outcomes != 0 || !load_y_vec(op, t)) return false;
      t->sigma = m_.in(op, 4);
      t->sigma_active = t->mode.is_active(4);
      return true;
    }
    const int64_t groups = t->family == Family::BinomialLogit ? 2 : 1;
    if (L.n_outcomes != groups * t->N) return false;
    t->scalar_y = L.scalar_outcome(0);
    t->y.assign(L.outcomes, L.outcomes + t->N);
    if (groups == 2) t->trials.assign(L.outcomes + t->N, L.outcomes + 2 * t->N);
    return true;
  }

  // A data constant of n elements, typed as a vector even when n is 1.
  ValueId data_vec(Builder& b, const std::vector<double>& x) {
    const uint32_t at = (uint32_t)m_.pool.size();
    m_.pool.insert(m_.pool.end(), x.begin(), x.end());
    Type t = Type::vec((int32_t)x.size());
    t.flags = kData;
    return b.emit1(OpKind::Const, 0, {}, t, at);
  }

  // The values of p (N rows) at each group's first row.
  static std::vector<double> restrict(const double* p, const RowGroups& g) {
    std::vector<double> r;
    for (int32_t n : g.first) r.push_back(p[n]);
    return r;
  }

  // X_u * (beta * scale): the design's distinct rows (column-major) times
  // beta, which is first multiplied by the power of two `scale` unless that
  // is 1.
  ValueId product_u(Builder& b, ValueId X, ValueId beta, int64_t N, int64_t P,
                    const RowGroups& g, double scale) {
    const double* x = values(X);
    const int64_t U = g.count();
    std::vector<double> xu((size_t)(U * P));
    for (int64_t k = 0; k < P; ++k)
      for (int64_t u = 0; u < U; ++u)
        xu[(size_t)(k * U + u)] = x[k * N + g.first[(size_t)u]];
    if (scale != 1.0) beta = b.binary(BinaryOp::Mul, beta, b.constant(scale));
    const ValueId Xu = data_vec(b, xu);
    KernelSite site;
    if (!bind_kernel_site(OP_MATVEC, 0, {U * P, P}, U, {(int32_t)U, (int32_t)P},
                          nullptr, &site))
      throw std::logic_error("pass_unique_rows: no OP_MATVEC kernel");
    site.adjoint_mask = 0x2;
    const uint32_t s = b.add_site(std::move(site));
    return b.call_kernel(s, {Xu, beta}, {Type::vec((int32_t)U)})[0];
  }

  // The vector form's location rebuilt over the distinct rows: the same
  // Adds, in the same order, with each data vector restricted.
  ValueId rebuild(Builder& b, ValueId v, const Term& t, ValueId pu,
                  const RowGroups& g) {
    const OpId d = def(v);
    if (d == t.product) return pu;
    const Op op = m_.op(d);
    if (op.kind == OpKind::Gather) {
      const ValueId r = m_.in(op, 0);
      const double* jp = const_i32_values(m_.in(op, 1));
      std::vector<int32_t> ju;
      ju.reserve((size_t)g.count());
      for (int32_t n : g.first) ju.push_back((int32_t)jp[n]);
      Type gt = Type::vec((int32_t)g.count(), Elem::F64);
      gt.flags = m_.type(m_.out(op, 0)).flags;
      return b.emit1(OpKind::Gather, 0, {r, b.constant_ivec(ju)}, gt);
    }
    ValueId x[2];
    for (int k = 0; k < 2; ++k) {
      const ValueId a = m_.in(op, k);
      const OpId ad = def(a);
      if (ad.valid() &&
          std::find(t.moved.begin(), t.moved.end(), ad) != t.moved.end())
        x[k] = rebuild(b, a, t, pu, g);
      else if (len(a) == 1)
        x[k] = a;
      else
        x[k] = data_vec(b, restrict(values(a), g));
    }
    return b.binary(BinaryOp::Add, x[0], x[1]);
  }

  // Per group: the count and the sum of the outcomes.
  struct Sums {
    std::vector<double> cnt, sy;
  };
  Sums sums(const Term& t, const RowGroups& g) const {
    const int64_t U = g.count();
    Sums r{std::vector<double>((size_t)U, 0.0),
           std::vector<double>((size_t)U, 0.0)};
    std::vector<CompSum> sum((size_t)U);
    for (int64_t n = 0; n < t.N; ++n) {
      const size_t u = (size_t)g.group_of[(size_t)n];
      r.cnt[u] += 1.0;
      sum[u].add(t.y[(size_t)n]);
    }
    for (int64_t u = 0; u < U; ++u) r.sy[(size_t)u] = sum[(size_t)u].value();
    return r;
  }

  // A normal term's centred statistics per group, from double-double
  // sums: the count n, the mean ybar, twice the residual d = sum(y - ybar)
  // of its rounding, and the square root of S = sum((y - ybar)^2). Then
  // sum((y - eta)^2) = S + r (2 d + n r) with r = ybar - eta, which does
  // not cancel the way sum(y^2) - 2 eta sum(y) + n eta^2 does. The square
  // root is a scaled norm: each residual is divided by 2^k, the power of
  // two at the group's largest one, before it is squared, so that S may
  // overflow or underflow where its root does not (outcomes of +-1e155, or
  // of +-1e-200 under sigma = 1e-200). Nothing when a statistic is not
  // finite.
  struct NormalData {
    std::vector<double> n, ybar, twod, root_s;
  };
  std::optional<NormalData> normal_data(const Term& t,
                                        const RowGroups& g) const {
    const int64_t U = g.count();
    const Sums z = sums(t, g);
    NormalData r{z.cnt, std::vector<double>((size_t)U),
                 std::vector<double>((size_t)U),
                 std::vector<double>((size_t)U)};
    for (int64_t u = 0; u < U; ++u) {
      r.ybar[(size_t)u] = z.sy[(size_t)u] / z.cnt[(size_t)u];
      if (!std::isfinite(r.ybar[(size_t)u])) return std::nullopt;
    }
    // Row n's residual y - ybar as the sum e + err of two doubles.
    const auto resid = [&](int64_t n, double* e, double* err) {
      const double a = t.y[(size_t)n],
                   c = -r.ybar[(size_t)g.group_of[(size_t)n]];
      *e = a + c;
      const double bb = *e - a;
      *err = (a - (*e - bb)) + (c - bb);
    };
    std::vector<CompSum> ds((size_t)U), ss((size_t)U);
    std::vector<double> top((size_t)U, 0.0);
    for (int64_t n = 0; n < t.N; ++n) {
      const size_t u = (size_t)g.group_of[(size_t)n];
      double e, err;
      resid(n, &e, &err);
      ds[u].add(e);
      ds[u].add(err);
      // Written so that a NaN is kept.
      if (!(std::fabs(e) <= top[u])) top[u] = std::fabs(e);
    }
    for (int64_t u = 0; u < U; ++u)
      if (!std::isfinite(top[(size_t)u])) return std::nullopt;
    for (int64_t n = 0; n < t.N; ++n) {
      const size_t u = (size_t)g.group_of[(size_t)n];
      if (top[u] == 0.0) continue;
      double e, err;
      resid(n, &e, &err);
      // Exact, unless a residual far below the largest becomes subnormal.
      const int k = std::ilogb(top[u]);
      const double q = std::ldexp(e, -k), qe = std::ldexp(err, -k);
      const double p = q * q;
      ss[u].add(p);
      ss[u].add(std::fma(q, q, -p));
      ss[u].add(2.0 * q * qe);
      ss[u].add(qe * qe);
    }
    for (int64_t u = 0; u < U; ++u) {
      r.twod[(size_t)u] = 2.0 * ds[(size_t)u].value();
      double root = 0.0;
      if (top[(size_t)u] != 0.0) {
        const double s = ss[(size_t)u].value();
        if (!(s >= 0.0)) return std::nullopt;
        root = std::ldexp(std::sqrt(s), std::ilogb(top[(size_t)u]));
      }
      r.root_s[(size_t)u] = root;
      if (!std::isfinite(r.twod[(size_t)u]) || !std::isfinite(root))
        return std::nullopt;
    }
    return r;
  }
  struct NormalStats {
    ValueId n, ybar, twod, root_s;
  };
  NormalStats normal_stats(Builder& b, const NormalData& d) {
    return {data_vec(b, d.n), data_vec(b, d.ybar), data_vec(b, d.twod),
            data_vec(b, d.root_s)};
  }

  // sum(((y - eta) / sigma)^2) over the groups, from the residuals
  // r = ybar - eta: each statistic is scaled by 1 / sigma before it is
  // squared, as normal_id_glm scales its residuals, so neither sigma^2 nor
  // S needs to be finite on its own.
  ValueId normal_sum_sq(Builder& b, const NormalStats& ns, ValueId r,
                        ValueId sigma) {
    const ValueId inv =
        b.binary(BinaryOp::Div, b.constant(1.0), sigma, kDivSafeGrouping);
    const ValueId z = b.binary(BinaryOp::Mul, r, inv);
    const ValueId a = b.binary(BinaryOp::Mul, ns.root_s, inv);
    const ValueId w =
        b.binary(BinaryOp::Add, b.binary(BinaryOp::Mul, ns.twod, inv),
                 b.binary(BinaryOp::Mul, ns.n, z));
    const ValueId q = b.binary(BinaryOp::Add, b.unary(UnaryOp::Square, a),
                               b.binary(BinaryOp::Mul, z, w));
    return b.reduce(ReduceOp::Sum, q);
  }

  // The term's log density over the distinct predictors eta (for normal,
  // the residuals r = ybar - eta).
  ValueId collapsed(Builder& b, const Term& t, ValueId eta, const RowGroups& g,
                    const NormalStats& ns) {
    const int64_t U = g.count(), N = t.N;
    const bool propto = t.mode.propto;
    const Sums z = sums(t, g);
    const std::vector<double>& cnt = z.cnt;
    const std::vector<double>& sy = z.sy;
    switch (t.family) {
      case Family::Normal: {
        ValueId lp = b.binary(BinaryOp::Mul, normal_sum_sq(b, ns, eta, t.sigma),
                              b.constant(-0.5));
        if (!propto || t.sigma_active)
          lp = b.binary(BinaryOp::Add, lp,
                        b.binary(BinaryOp::Mul, b.constant(-(double)N),
                                 b.unary(UnaryOp::Log, t.sigma)));
        if (!propto)
          lp = b.binary(BinaryOp::Add, lp,
                        b.constant((double)N * kNegLogSqrtTwoPi));
        return lp;
      }
      case Family::BernoulliLogit:
      case Family::BinomialLogit: {
        // n log(inv_logit(eta)) + (m - n) log(1 - inv_logit(eta)) as
        // c eta - m log1p(exp(-|eta|)), with c the count of successes for a
        // negative eta and minus the count of failures otherwise: one exp
        // and one log1p per row, the branch at eta = 0 that the per-row
        // form takes.
        const bool bern = t.family == Family::BernoulliLogit;
        std::vector<double> m((size_t)U), neg((size_t)U, 0.0);
        CompSum lchoose;
        if (bern) {
          m = cnt;
        } else {
          std::vector<CompSum> st((size_t)U);
          for (int64_t n = 0; n < N; ++n) {
            st[(size_t)g.group_of[(size_t)n]].add(t.trials[(size_t)n]);
            if (!propto)
              lchoose.add(stanli::cold_binomial_coefficient_log(
                  (int)t.trials[(size_t)n], (int)t.y[(size_t)n]));
          }
          for (int64_t u = 0; u < U; ++u) m[(size_t)u] = st[(size_t)u].value();
        }
        for (int64_t u = 0; u < U; ++u)
          neg[(size_t)u] = sy[(size_t)u] - m[(size_t)u];
        const ValueId is_neg = b.cmp(CmpOp::Lt, eta, b.constant(0.0));
        const ValueId a = b.select(is_neg, eta, b.unary(UnaryOp::Neg, eta));
        const ValueId l = b.unary(UnaryOp::Log1p, b.unary(UnaryOp::Exp, a));
        const ValueId c = b.select(is_neg, data_vec(b, sy), data_vec(b, neg));
        const ValueId term =
            b.binary(BinaryOp::Sub, b.binary(BinaryOp::Mul, c, eta),
                     b.binary(BinaryOp::Mul, data_vec(b, m), l));
        ValueId lp = b.reduce(ReduceOp::Sum, term);
        if (!bern && !propto)
          lp = b.binary(BinaryOp::Add, lp, b.constant(lchoose.value()));
        return lp;
      }
      case Family::PoissonLog: {
        const ValueId term = b.binary(
            BinaryOp::Sub, b.binary(BinaryOp::Mul, data_vec(b, sy), eta),
            b.binary(BinaryOp::Mul, data_vec(b, cnt),
                     b.unary(UnaryOp::Exp, eta)));
        ValueId lp = b.reduce(ReduceOp::Sum, term);
        if (!propto) {
          // poisson_log_glm subtracts lgamma(y + 1) once for a scalar y;
          // poisson_log, and the GLM for a vector y, once per row.
          CompSum lg;
          if (t.glm && t.scalar_y)
            lg.add(std::lgamma(t.y[0] + 1.0));
          else
            for (double y : t.y) lg.add(std::lgamma(y + 1.0));
          lp = b.binary(BinaryOp::Add, lp, b.constant(-lg.value()));
        }
        return lp;
      }
    }
    throw std::logic_error("pass_unique_rows: unknown family");
  }

  // Whether the collapsed term may run. For a normal term, `eta` holds the
  // residuals ybar - eta: the scale must be positive and finite and
  // the sum of squared scaled residuals below 2^1023, checked before it is
  // halved. Near the overflow the per-row sum may round the other way, so
  // there the original decides: normal_id_glm rejects where its sum of
  // squares overflows, where normal_lpdf gives -inf. For the other
  // families every predictor must be finite. Otherwise the original runs,
  // so its errors and non-finite results stay the same. The guard's values
  // reach no target, so the reverse pass has no pullback for them; the
  // collapsed term's own ops stay inside the branch, so that their
  // pullbacks never run, with a zero adjoint, when the fallback is taken.
  ValueId guard(Builder& b, const Term& t, ValueId eta, const NormalStats& ns) {
    if (t.family == Family::Normal) {
      const ValueId inf = b.constant(std::numeric_limits<double>::infinity());
      const ValueId pos = b.cmp(CmpOp::Gt, t.sigma, b.constant(0.0));
      const ValueId bounded = b.cmp(CmpOp::Lt, t.sigma, inf);
      const ValueId sum_ok = b.cmp(
          CmpOp::Lt, normal_sum_sq(b, ns, eta, t.sigma), b.constant(0x1p1023));
      return b.binary(BinaryOp::And, sum_ok,
                      b.binary(BinaryOp::And, pos, bounded));
    }
    return all_finite_ir(b, eta);
  }

  // Whether every element of v is finite (false for a NaN).
  static ValueId all_finite_ir(Builder& b, ValueId v) {
    const ValueId inf = b.constant(std::numeric_limits<double>::infinity());
    const ValueId fin = b.cmp(CmpOp::Lt, b.unary(UnaryOp::Fabs, v), inf);
    return b.cmp(CmpOp::Eq, b.reduce(ReduceOp::Min, b.cast(CastOp::ToF64, fin)),
                 b.constant(1.0));
  }

  // Replaces the ops of region r: `drop` goes, and `at` becomes `with`.
  void splice(RegionId r, OpId at, const std::vector<OpId>& drop,
              const std::vector<OpId>& with) {
    std::vector<OpId> ops;
    for (OpId oi : m_.region(r).ops) {
      if (oi == at)
        ops.insert(ops.end(), with.begin(), with.end());
      else if (std::find(drop.begin(), drop.end(), oi) == drop.end())
        ops.push_back(oi);
    }
    m_.region(r).ops = std::move(ops);
  }

  RegionId new_region() {
    const RegionId r{(uint32_t)m_.regions.size()};
    m_.regions.emplace_back();
    return r;
  }

  template <typename EmitThen>
  void finish_fallback_if(Builder& b, RegionId tmp, OpId oi,
                          const std::vector<OpId>& moved, ValueId ok,
                          EmitThen&& emit_then) {
    const RegionId rt = new_region();
    const RegionId re = new_region();
    const Op op = m_.op(oi);
    const ValueId out = m_.out(op, 0);
    b.set_region(rt);
    b.emit(OpKind::Yield, 0, {emit_then(out)}, {});
    // The fallback: the original chain and op, on every row.
    const ValueId inner = b.new_value(m_.type(out));
    m_.operands[op.first_out] = inner;
    m_.region(re).ops = moved;
    m_.region(re).ops.push_back(oi);
    b.set_region(re);
    b.emit(OpKind::Yield, 0, {inner}, {});
    b.set_region(tmp);
    b.emit(OpKind::If, 0, {ok}, {out}, 0, 0, 0, 2, rt);
    std::vector<OpId> with = std::move(m_.region(tmp).ops);
    m_.region(tmp).ops.clear();
    splice(region_of_[oi.v], oi, moved, with);
    fallback_.push_back(re.v);
  }

  bool collapse(const Term& t) {
    // A group costs more than a row of the original, because the guard and
    // the collapsed term each pass over every group. A normal GLM with
    // U = N / 2 ran 11% slower; a poisson GLM with U = N / 4 ran faster.
    const std::optional<RowGroups> g = group_rows(t.key, t.N, t.N / 4);
    if (!g) return false;
    const bool normal = t.family == Family::Normal;
    std::optional<NormalData> nd;
    if (normal && !(nd = normal_data(t, *g))) return false;
    const RegionId tmp = new_region();
    Builder b(m_);
    b.set_region(tmp);
    const ValueId pu = product_u(b, t.X, t.beta, t.N, t.P, *g, 1.0);
    NormalStats ns;
    if (normal) ns = normal_stats(b, *nd);
    // The predictor, or for normal the residual. A GLM's residual keeps
    // normal_id_glm's order, (y - X * beta) - alpha, so that an intercept
    // small next to X * beta is not rounded away; the vector form's
    // residual is y - mu, as normal_lpdf forms it.
    ValueId eta;
    if (!t.glm) {
      eta = rebuild(b, t.mu, t, pu, *g);
      if (normal) eta = b.binary(BinaryOp::Sub, ns.ybar, eta);
    } else {
      const ValueId alpha = len(t.alpha) == 1
                                ? t.alpha
                                : data_vec(b, restrict(values(t.alpha), *g));
      eta = normal ? b.binary(BinaryOp::Sub,
                              b.binary(BinaryOp::Sub, ns.ybar, pu), alpha)
                   : b.binary(BinaryOp::Add, pu, alpha);
    }
    const ValueId ok = guard(b, t, eta, ns);
    finish_fallback_if(b, tmp, t.op, t.moved, ok,
                       [&](ValueId) { return collapsed(b, t, eta, *g, ns); });
    if (debug_env("STANLI_UNIQUE_ROW_DIAG"))
      emit_diagnosticf("[unique_rows] collapse %s%s N=%lld P=%lld U=%lld",
                       opcode_name(m_.site(m_.op(t.op).site_id()).opcode),
                       t.mode.propto ? " propto" : "", (long long)t.N,
                       (long long)t.P, (long long)g->count());
    return true;
  }

  // The second rewrite: a data matrix product with repeated rows that no
  // collapsed term took.
  bool dedupe(OpId oi) {
    if (ir::op_tree_has_dyn(m_, m_.op(oi), reg_dyn_)) return false;
    int64_t N, P;
    if (!matvec(oi, &N, &P) || N < kMinRows || in_loop_[region_of_[oi.v].v] ||
        is_fallback(region_of_[oi.v].v))
      return false;
    const Op op = m_.op(oi);
    const double* X = values(m_.in(op, 0));
    if (!all_finite(X, N * P)) return false;
    std::vector<const double*> key;
    for (int64_t k = 0; k < P; ++k) key.push_back(X + k * N);
    // A gather back to N rows, and its scaling below, costs about one
    // multiply-add per row: take the rewrite when it halves the work,
    // 2 * (U * P + N) <= N * P, or when one row is all there is. The If,
    // the finiteness check and the scaling also cost a fixed amount, so the
    // rewrite must save at least kMinProductSaved multiply-adds,
    // (N - U) * P >= kMinProductSaved, that is U <= N - kMinProductSaved / P
    // rounded up.
    const int64_t max_u = std::min(std::max<int64_t>(1, (N * P / 2 - N) / P),
                                   N - (kMinProductSaved + P - 1) / P);
    if (max_u < 1) return false;
    const std::optional<RowGroups> g = group_rows(key, N, max_u);
    if (!g) return false;
    const int64_t U = g->count();
    // The reverse pass of the gather adds a group's row adjoints before it
    // multiplies by X_u, and X_u^T times those sums adds U terms. Either sum
    // can overflow where every product of an entry and an adjoint that the
    // original adds is finite: entries of 1e-300 under row adjoints of
    // 1e308, or rows of +-1 under adjoints of 3 * 2^1022 that cancel in the
    // original's order but not in the vector lanes of the grouped sum. So
    // the product is formed from beta times s, a power of two of at least
    // 2 N max(1, max|x|), and the gathered product is multiplied by 1 / s.
    // The reverse pass divides each row adjoint by s before the sums, and
    // then every partial sum of either is at most
    // N max|x| max|adj| / s <= max|adj| / 2 in magnitude, plus rounding, so
    // it stays finite for any finite adjoints. Only then is the gradient
    // multiplied by s. Scaling beta and the forward values by a power of
    // two is exact, and where X_u * (s * beta) is not finite the original
    // product runs instead. Dividing an adjoint by s rounds it only when
    // the quotient is subnormal, by at most 2^-1075; each of the U products
    // in X_u^T times the sums rounds the same way, and the multiply by s
    // comes after both. So the gradient moves by at most
    // (N * max|x| + U) * s * 2^-1075. The rewrite needs s <= 2^52, and
    // N max|x| <= s / 2 and U <= s / 2, which keep that under 2^-971.
    double xmax = 0.0;
    for (int64_t k = 0; k < N * P; ++k) xmax = std::max(xmax, std::fabs(X[k]));
    const double need = 2.0 * (double)N * std::max(1.0, xmax);
    if (need > 0x1p52) return false;
    double scale = 2.0;
    while (scale < need) scale *= 2.0;
    const RegionId tmp = new_region();
    Builder b(m_);
    b.set_region(tmp);
    const ValueId pu =
        product_u(b, m_.in(op, 0), m_.in(op, 1), N, P, *g, scale);
    const ValueId ok = all_finite_ir(b, pu);
    finish_fallback_if(b, tmp, oi, {}, ok, [&](ValueId out) {
      const ValueId wide = b.new_value(m_.type(out));
      if (U == 1) {
        const ValueId e = b.extract(pu, {b.constant_i32(0)});
        b.emit(OpKind::Broadcast, 0, {e}, {wide});
      } else {
        const ValueId idx = b.constant_ivec(g->group_of);
        b.emit(OpKind::Gather, 0, {pu, idx}, {wide}, 0, 0, kMayThrow);
      }
      return b.binary(BinaryOp::Mul, wide, b.constant(1.0 / scale));
    });
    if (debug_env("STANLI_UNIQUE_ROW_DIAG"))
      emit_diagnosticf("[unique_rows] product N=%lld P=%lld U=%lld",
                       (long long)N, (long long)P, (long long)U);
    return true;
  }

  Module& m_;
  const uint32_t fn_;
  std::vector<OpId> def_;
  std::vector<uint32_t> uses_;
  std::vector<RegionId> region_of_;
  std::vector<uint8_t> in_loop_;
  std::vector<uint8_t> reg_dyn_;
  std::vector<OpId> order_;
  bool is_fallback(uint32_t r) const {
    return std::find(fallback_.begin(), fallback_.end(), r) != fallback_.end();
  }
  // The else regions of the rewritten terms: their original ops stay.
  std::vector<uint32_t> fallback_;
};

}  // namespace

int pass_unique_rows(Module& m, uint32_t fn_idx, UniqueRowStats* stats) {
  if (m.functions.at(fn_idx).role != FunctionRole::LogProb) return 0;
  UniqueRowStats local;
  return UniqueRows(m, fn_idx).run(stats ? stats : &local);
}

}  // namespace ir
}  // namespace stanli
