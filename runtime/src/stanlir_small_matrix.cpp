// Inlining of small fixed-size matrix kernels (stanlir_small_matrix.hpp).
//
// The pass walks the function's regions in order and rebuilds each region's
// op list, as pass_inline_stdlib_densities does. An eligible kernel call is
// replaced at its own position by the scalar ops that compute it and a
// Concat into the call's result value, so every reader keeps its operand.
// The pass remembers the scalars of each value that it assembled, and of
// each element that it read, for the rest of the region that defines them
// (and the regions nested in it): a later call reads those scalars instead
// of extracting them again, and an Extract of a constant element of an
// assembled value becomes that scalar.
//
// The reverse AD differentiates the scalar ops. For a product that is the
// kernel's pullback term for term. For the Cholesky factor and the
// triangular solve it is the derivative of the arithmetic that the forward
// pass ran, which agrees with Stan Math's closed forms wherever they are
// finite.
#include <stanli/stanlir_small_matrix.hpp>

#include <stanli/optable.hpp>
#include <stanli/stanlir_passes.hpp>
#include <stanli/stanlir_verify.hpp>
#include "stanlir_passes_internal.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace stanli {
namespace ir {

namespace {

using pass_detail::analyze;
using pass_detail::FnInfo;
using pass_detail::len;
using pass_detail::Remap;
using std::vector;

// Stan Math's CONSTRAINT_TOLERANCE: check_symmetric accepts |a - b| <= it.
constexpr double kSymmetryTolerance = 1e-8;

enum class Shape : uint8_t { Product, Cholesky, TriLow, QuadForm };

// One eligible call. Product: A is rows x inner, B inner x cols. Cholesky:
// A is rows x rows. TriLow: L is rows x rows, B rows x cols. QuadForm: A is
// rows x rows, B rows x cols (cols 1 for a vector).
struct Call {
  Shape shape = Shape::Product;
  int64_t rows = 0, inner = 0, cols = 0;
  bool vector = false;     // quad form of a vector
  bool var_assoc = false;  // the reverse-mode vector overload: (b' A) . b
  bool symmetric = false;  // quad_form_sym
  int64_t flops = 0;
};

bool static_f64(const Module& m, ValueId v) {
  const Type& t = m.type(v);
  return t.size_class == SizeClass::Static && t.elem == Elem::F64 &&
         t.rank <= 2 && (t.rank < 2 || t.layout == 0);
}

bool small(int64_t d) { return d >= 1 && d <= kSmallMatrixMaxDim; }

std::optional<Call> classify(const Module& m, const FnInfo& I, const Op& op) {
  if (op.kind != OpKind::CallKernel ||
      (KernelCall)op.sub != KernelCall::Forward || op.n_out != 1 ||
      op.n_regions != 0 || (op.flags & (kEffect | kKeepUnread | kCompensated)))
    return std::nullopt;
  const KernelSite& s = m.site(op.site_id());
  if (s.stateful || s.make_state != nullptr || s.dyn_lengths != 0 ||
      s.dyn_extent_in >= 0)
    return std::nullopt;
  const ValueId y = m.out(op, 0);
  if (!static_f64(m, y)) return std::nullopt;
  // Only parameter-dependent calls: a call on data runs at preparation.
  bool any_active = false;
  for (int k = 0; k < op.n_in; ++k) {
    const ValueId x = m.in(op, k);
    if (!static_f64(m, x)) return std::nullopt;
    if (!I.act(x)) continue;
    // The inlined ops would give an adjoint to an input that the kernel
    // does not differentiate; the lowering never makes such a call.
    if (((s.adjoint_mask >> k) & 1u) == 0) return std::nullopt;
    any_active = true;
  }
  if (!any_active) return std::nullopt;
  const vector<int32_t>& id = s.idata;
  const auto lens = [&](std::initializer_list<int64_t> want) {
    int k = 0;
    for (int64_t n : want) {
      const ValueId v = k < op.n_in ? m.in(op, k) : y;
      if (len(m, v) != n) return false;
      ++k;
    }
    return true;
  };
  Call c;
  switch (s.opcode) {
    case OP_GEMM:
    case OP_MATVEC: {
      const bool gemm = s.opcode == OP_GEMM;
      if (op.n_in != 2 || id.size() != (gemm ? 3u : 2u) || s.variant != 0)
        return std::nullopt;
      c.rows = id[0];
      c.inner = id[1];
      c.cols = gemm ? id[2] : 1;
      if (!small(c.rows) || !small(c.inner) || !small(c.cols) ||
          !lens({c.rows * c.inner, c.inner * c.cols, c.rows * c.cols}))
        return std::nullopt;
      c.flops = c.rows * c.inner * c.cols;
      return c;
    }
    case OP_CHOLESKY: {
      if (op.n_in != 1 || id.size() != 1) return std::nullopt;
      c.shape = Shape::Cholesky;
      c.rows = id[0];
      if (!small(c.rows) || !lens({c.rows * c.rows, c.rows * c.rows}))
        return std::nullopt;
      c.flops = c.rows * c.rows * (c.rows + 3) / 3;
      return c;
    }
    case OP_MDIVIDE_LEFT_TRI_LOW: {
      // Bit 0: a var result, which Stan Math's reverse-mode overload
      // solves as a dynamic matrix, so a vector takes the matrix kernel.
      if (op.n_in != 2 || id.size() != 2 || !(s.variant & 1u))
        return std::nullopt;
      c.shape = Shape::TriLow;
      c.rows = id[0];
      c.cols = id[1];
      if (!small(c.rows) || !small(c.cols) ||
          !lens({c.rows * c.rows, c.rows * c.cols, c.rows * c.cols}))
        return std::nullopt;
      c.flops = c.rows * (c.rows + 1) / 2 * c.cols + c.rows;
      return c;
    }
    case OP_QUAD_FORM:
    case OP_QUAD_FORM_SYM: {
      if (op.n_in != 2 || id.size() != 2) return std::nullopt;
      c.shape = Shape::QuadForm;
      c.symmetric = s.opcode == OP_QUAD_FORM_SYM;
      c.vector = (s.variant & 1u) != 0;
      c.var_assoc = (s.variant & 2u) != 0;
      c.rows = id[0];
      c.cols = id[1];
      if (!small(c.rows) || !small(c.cols) || (c.vector && c.cols != 1) ||
          !lens({c.rows * c.rows, c.rows * c.cols,
                 c.vector ? 1 : c.cols * c.cols}))
        return std::nullopt;
      c.flops = c.rows * c.rows * c.cols + c.rows * c.cols * c.cols;
      return c;
    }
    default:
      return std::nullopt;
  }
}

// The flat element that Extract `r` reads of its operand 0 at constant
// indices in range, or -1.
int64_t const_element(const Module& m, const FnInfo& I, const Op& r) {
  if (r.kind != OpKind::Extract || r.n_out != 1 || r.n_in < 2) return -1;
  const Type& t = m.type(m.in(r, 0));
  const int count = r.n_in - 1;
  vector<int64_t> at((size_t)count);
  for (int k = 0; k < count; ++k) {
    double x = 0;
    const ValueId i = m.in(r, k + 1);
    if (!pass_detail::const_scalar(m, I, i, &x)) return -1;
    const std::optional<int64_t> n = narrow<int64_t>(x);
    if (!n) return -1;
    at[(size_t)k] = *n;
  }
  if (count == 1 && t.rank != 1)
    return at[0] >= 0 && at[0] < t.size() ? at[0] : -1;
  if (count != t.rank || t.layout != 0) return -1;
  int64_t flat = 0, stride = 1;
  for (int d = 0; d < count; ++d) {
    if (at[(size_t)d] < 0 || at[(size_t)d] >= t.dims[(size_t)d]) return -1;
    flat += at[(size_t)d] * stride;
    stride *= t.dims[(size_t)d];
  }
  return flat;
}

// Whether every element of y is read: by a reader of the whole value, of an
// element chosen at run time, or by constant reads that cover them all. Of a
// result that the model reads in part, Stan Math still runs the pullback of
// each element, and an infinite partial times a zero adjoint is NaN; the
// inlined ops of an element that nothing reads would be removed instead.
bool reads_every_element(const Module& m, const FnInfo& I, ValueId y) {
  const int64_t n = len(m, y);
  if (n <= 1 || I.n_uses(y) != I.users[y.v].size()) return true;
  vector<uint8_t> seen((size_t)n, 0);
  for (const auto& u : I.users[y.v]) {
    const int64_t k = u.second == 0 ? const_element(m, I, m.op(u.first)) : -1;
    if (k < 0) return true;
    seen[(size_t)k] = 1;
  }
  for (uint8_t s : seen)
    if (!s) return false;
  return true;
}

class Inliner {
 public:
  Inliner(Module& m, const FnInfo& I) : m_(m), I_(I), b_(m) {}

  int run(RegionId body) {
    rewrite(body);
    return inlined_;
  }

  const Remap& remap() const { return remap_; }

 private:
  using Elems = vector<ValueId>;

  void rewrite(RegionId r) {
    const size_t mark = log_.size();
    const vector<OpId> ops = m_.region(r).ops;
    m_.region(r).ops.clear();
    for (const OpId oi : ops) {
      const Op op = m_.op(oi);
      if (op.n_regions > 0) {
        for (int k = 0; k < op.n_regions; ++k) rewrite(op.region_id(k));
        m_.region(r).ops.push_back(oi);
        continue;
      }
      if (op.kind == OpKind::Extract) forward_extract(op);
      const std::optional<Call> c = classify(m_, I_, op);
      if (!c || flops_ + c->flops > kSmallMatrixFlopBudget ||
          !reads_every_element(m_, I_, m_.out(op, 0))) {
        m_.region(r).ops.push_back(oi);
        continue;
      }
      b_.set_region(r);
      emit(*c, op);
      flops_ += c->flops;
      ++inlined_;
    }
    // The scalars of this region are not visible after it.
    while (log_.size() > mark) {
      const auto [v, k] = log_.back();
      log_.pop_back();
      if (k < 0) {
        known_.erase(v);
        assembled_.erase(v);
      } else
        known_[v][(size_t)k] = ValueId{};
    }
  }

  // An Extract of a constant element of a value that this pass assembled
  // reads the element's scalar.
  void forward_extract(const Op& op) {
    const ValueId x = m_.in(op, 0);
    if (!assembled_.count(x.v)) return;
    const auto it = known_.find(x.v);
    const int64_t k = const_element(m_, I_, op);
    if (it == known_.end() || k < 0 || !it->second[(size_t)k].valid()) return;
    remap_.set(m_.out(op, 0), it->second[(size_t)k]);
  }

  // Element k of x: its scalar when the pass knows it, else an Extract.
  ValueId at(ValueId x, int64_t k) {
    auto it = known_.find(x.v);
    if (it == known_.end()) {
      it = known_.emplace(x.v, Elems((size_t)len(m_, x))).first;
      log_.push_back({x.v, -1});
    }
    ValueId& e = it->second[(size_t)k];
    if (!e.valid()) {
      e = part_of(x, k);
      if (!e.valid()) {
        // A constant index in range: the Extract cannot throw.
        Type t = Type::scalar();
        t.flags = (uint8_t)(m_.type(x).flags & kStaticVar);
        e = b_.emit1(OpKind::Extract, 0, {x, b_.constant_i32((int32_t)k)}, t);
      }
      log_.push_back({x.v, k});
    }
    return e;
  }

  // Element k of a Concat of scalars is the scalar itself.
  ValueId part_of(ValueId x, int64_t k) const {
    const OpId d = I_.def(x);
    if (!d.valid()) return ValueId{};
    const Op op = m_.op(d);
    if (op.kind != OpKind::Concat) return ValueId{};
    int64_t off = 0;
    for (int p = 0; p < op.n_in; ++p) {
      const ValueId part = m_.in(op, p);
      const int64_t n = len(m_, part);
      if (k < off + n)
        return n == 1 && m_.type(part).elem == Elem::F64 ? part : ValueId{};
      off += n;
    }
    return ValueId{};
  }

  ValueId mul(ValueId a, ValueId b) { return b_.binary(BinaryOp::Mul, a, b); }
  ValueId sub(ValueId a, ValueId b) { return b_.binary(BinaryOp::Sub, a, b); }

  // sum_l a(l) * b(l), in l order.
  template <typename A, typename B>
  ValueId dot(int64_t n, A&& a, B&& b) {
    ValueId s = mul(a(0), b(0));
    for (int64_t l = 1; l < n; ++l) s = b_.fma(a(l), b(l), s);
    return s;
  }

  // The rows x cols product of A (rows x inner) and B (inner x cols), each
  // read through its accessor (i, j).
  template <typename A, typename B>
  Elems product(int64_t rows, int64_t inner, int64_t cols, A&& a, B&& b) {
    Elems out((size_t)(rows * cols));
    for (int64_t j = 0; j < cols; ++j)
      for (int64_t i = 0; i < rows; ++i)
        out[(size_t)(i + j * rows)] = dot(
            inner, [&](int64_t l) { return a(i, l); },
            [&](int64_t l) { return b(l, j); });
    return out;
  }

  // The test of check_symmetric: |a(i,j) - a(j,i)| <= tolerance for each
  // pair, or a NaN on the left of an I1 And chain. Returns the conjunction
  // (invalid for a 1 x 1 matrix).
  ValueId symmetric(ValueId a, int64_t n, ValueId ok) {
    for (int64_t i = 0; i < n; ++i)
      for (int64_t j = i + 1; j < n; ++j) {
        const ValueId d =
            b_.unary(UnaryOp::Fabs, sub(at(a, i + j * n), at(a, j + i * n)));
        ok = conj(ok, b_.cmp(CmpOp::Le, d, b_.constant(kSymmetryTolerance)));
      }
    return ok;
  }

  ValueId conj(ValueId a, ValueId b) {
    return a.valid() ? b_.binary(BinaryOp::And, a, b) : b;
  }

  // Unless `ok`, the original kernel runs on the original inputs and raises
  // Stan Math's error; the Reject after it holds for a kernel that does not
  // (a pivot that rounding puts on the other side of zero).
  void otherwise_kernel(ValueId ok, const Op& op, const std::string& message) {
    if (!ok.valid()) return;
    KernelSite site = m_.site(op.site_id());
    site.adjoint_mask = 0;
    const uint32_t at_site = b_.add_site(std::move(site));
    vector<ValueId> ins;
    for (int k = 0; k < op.n_in; ++k) ins.push_back(m_.in(op, k));
    const Type out = m_.type(m_.out(op, 0));
    b_.if_else(
        ok, [] { return vector<ValueId>{}; },
        [&] {
          b_.call_kernel(at_site, ins, {out});
          b_.reject(message);
          return vector<ValueId>{};
        });
  }

  void emit(const Call& c, const Op& op) {
    const ValueId y = m_.out(op, 0);
    const ValueId a = m_.in(op, 0);
    const ValueId bv = op.n_in > 1 ? m_.in(op, 1) : ValueId{};
    Elems out;
    switch (c.shape) {
      case Shape::Product:
        out = product(
            c.rows, c.inner, c.cols,
            [&](int64_t i, int64_t l) { return at(a, i + l * c.rows); },
            [&](int64_t l, int64_t j) { return at(bv, l + j * c.inner); });
        break;
      case Shape::Cholesky:
        out = cholesky(c.rows, a, op);
        break;
      case Shape::TriLow:
        out = tri_low(c.rows, c.cols, a, bv);
        break;
      case Shape::QuadForm:
        out = quad_form(c, a, bv, op);
        break;
    }
    if (out.size() == 1 && len(m_, y) == 1) {
      b_.emit(OpKind::Copy, 0, {out[0]}, {y});
    } else {
      b_.emit(OpKind::Concat, 0, out, {y});
    }
    known_[y.v] = out;
    assembled_.insert(y.v);
    log_.push_back({y.v, -1});
  }

  // Eigen's unblocked LLT, which Stan Math's cholesky_decompose runs: for
  // each column k, the pivot a(k,k) - |L(k,0:k)|^2, its square root, and
  // L(i,k) = (a(i,k) - L(i,0:k) . L(k,0:k)) / L(k,k) below it. The strict
  // upper triangle of the factor is zero.
  Elems cholesky(int64_t n, ValueId a, const Op& op) {
    Elems l((size_t)(n * n));
    const auto L = [&](int64_t i, int64_t j) -> ValueId& {
      return l[(size_t)(i + j * n)];
    };
    ValueId ok = symmetric(a, n, ValueId{});
    const ValueId zero = b_.constant(0.0);
    for (int64_t k = 0; k < n; ++k) {
      ValueId pivot = at(a, k + k * n);
      if (k > 0)
        pivot = sub(pivot, dot(
                               k, [&](int64_t j) { return L(k, j); },
                               [&](int64_t j) { return L(k, j); }));
      // Eigen stops at a pivot that is not positive, and Stan Math refuses
      // a diagonal that is not positive (a NaN pivot).
      ok = conj(ok, b_.cmp(CmpOp::Gt, pivot, zero));
      L(k, k) = b_.unary(UnaryOp::Sqrt, pivot);
      for (int64_t i = k + 1; i < n; ++i) {
        ValueId num = at(a, i + k * n);
        if (k > 0)
          num = sub(num, dot(
                             k, [&](int64_t j) { return L(i, j); },
                             [&](int64_t j) { return L(k, j); }));
        L(i, k) = b_.binary(BinaryOp::Div, num, L(k, k));
      }
      for (int64_t i = 0; i < k; ++i) L(i, k) = zero;
    }
    otherwise_kernel(ok, op,
                     "cholesky_decompose: Matrix m is not positive definite");
    return l;
  }

  // Eigen's triangular kernel for a lower L and a matrix right-hand side,
  // column by column: x(i) = r(i) * (1 / L(i,i)), then r(s) -= x(i) * L(s,i)
  // below it. It reads only the lower triangle of L.
  Elems tri_low(int64_t n, int64_t k, ValueId lv, ValueId bv) {
    Elems inv((size_t)n), out((size_t)(n * k));
    const ValueId one = b_.constant(1.0);
    for (int64_t i = 0; i < n; ++i)
      inv[(size_t)i] = b_.binary(BinaryOp::Div, one, at(lv, i + i * n));
    for (int64_t j = 0; j < k; ++j) {
      Elems r((size_t)n);
      for (int64_t i = 0; i < n; ++i) r[(size_t)i] = at(bv, i + j * n);
      for (int64_t i = 0; i < n; ++i) {
        const ValueId x = mul(r[(size_t)i], inv[(size_t)i]);
        out[(size_t)(i + j * n)] = x;
        if (i + 1 == n) continue;
        const ValueId nx = b_.unary(UnaryOp::Neg, x);
        for (int64_t s = i + 1; s < n; ++s)
          r[(size_t)s] = b_.fma(nx, at(lv, s + i * n), r[(size_t)s]);
      }
    }
    return out;
  }

  // B' A B, grouped (B' A) B as Eigen evaluates the expression; a vector's
  // b . (A b), or for the reverse-mode overload (b' A) . b. quad_form_sym
  // then returns 0.5 * (C + C'), except for the double vector overload.
  Elems quad_form(const Call& c, ValueId a, ValueId bv, const Op& op) {
    const int64_t n = c.rows, m = c.cols;
    const auto A = [&](int64_t i, int64_t j) { return at(a, i + j * n); };
    const auto B = [&](int64_t i, int64_t j) { return at(bv, i + j * n); };
    const ValueId ok = c.symmetric ? symmetric(a, n, ValueId{}) : ValueId{};
    Elems out;
    if (c.vector && !c.var_assoc) {
      const Elems ab = product(n, n, 1, A, B);
      out = {dot(
          n, [&](int64_t i) { return B(i, 0); },
          [&](int64_t i) { return ab[(size_t)i]; })};
    } else {
      // T = B' A (m x n), then C = T B (m x m).
      const Elems t =
          product(m, n, n, [&](int64_t i, int64_t l) { return B(l, i); }, A);
      out = product(
          m, n, m, [&](int64_t i, int64_t l) { return t[(size_t)(i + l * m)]; },
          B);
      if (c.symmetric) {
        const ValueId half = b_.constant(0.5);
        Elems sym(out.size());
        for (int64_t j = 0; j < m; ++j)
          for (int64_t i = 0; i < m; ++i)
            sym[(size_t)(i + j * m)] =
                mul(half, b_.binary(BinaryOp::Add, out[(size_t)(i + j * m)],
                                    out[(size_t)(j + i * m)]));
        out = std::move(sym);
      }
    }
    otherwise_kernel(ok, op, "quad_form_sym: A is not symmetric");
    return out;
  }

  Module& m_;
  const FnInfo& I_;
  Builder b_;
  // The scalars of values that this pass assembled or read, by value; an
  // invalid entry is an element not read yet. log_ records what to undo
  // when a region ends: (value, -1) for a whole entry, (value, k) for one
  // element.
  std::unordered_map<uint32_t, Elems> known_;
  std::unordered_set<uint32_t> assembled_;
  vector<std::pair<uint32_t, int64_t>> log_;
  Remap remap_;
  int64_t flops_ = 0;
  int inlined_ = 0;
};

}  // namespace

ValueId emit_quad_form_diag(Builder& b, ValueId mat, ValueId v, int64_t n) {
  Module& m = b.module();
  const auto at = [&](ValueId x, int64_t k) {
    Type t = Type::scalar();
    t.flags = (uint8_t)(m.type(x).flags & kStaticVar);
    return b.emit1(OpKind::Extract, 0, {x, b.constant_i32((int32_t)k)}, t);
  };
  vector<ValueId> d((size_t)n), out((size_t)(n * n));
  for (int64_t i = 0; i < n; ++i) d[(size_t)i] = at(v, i);
  for (int64_t j = 0; j < n; ++j)
    for (int64_t i = 0; i < n; ++i)
      out[(size_t)(i + j * n)] =
          b.binary(BinaryOp::Mul,
                   b.binary(BinaryOp::Mul, d[(size_t)i], at(mat, i + j * n)),
                   d[(size_t)j]);
  return b.concat(out);
}

int pass_inline_small_matrix(Module& m, uint32_t fn_idx,
                             const PassOptions& opt) {
  const FunctionRole role = m.functions.at(fn_idx).role;
  if (role == FunctionRole::Fwd || role == FunctionRole::Bwd ||
      role == FunctionRole::Jvp || role == FunctionRole::FwdBwd)
    return 0;
  bool any = false;
  pass_detail::walk_region(m, m.functions[fn_idx].body, [&](OpId oi, RegionId) {
    const Op op = m.op(oi);
    if (op.kind != OpKind::CallKernel) return;
    switch (m.site(op.site_id()).opcode) {
      case OP_GEMM:
      case OP_MATVEC:
      case OP_CHOLESKY:
      case OP_MDIVIDE_LEFT_TRI_LOW:
      case OP_QUAD_FORM:
      case OP_QUAD_FORM_SYM:
        any = true;
        break;
      default:
        break;
    }
  });
  if (!any) return 0;
  const FnInfo I = analyze(m, fn_idx);
  Inliner inliner(m, I);
  const int n = inliner.run(m.functions[fn_idx].body);
  if (n == 0) return 0;
  if (!inliner.remap().empty())
    pass_detail::apply_remap(m, fn_idx, inliner.remap());
  if (opt.const_fold || opt.licm) pass_const_fold_and_licm(m, fn_idx, opt);
  if (opt.cse) pass_cse(m, fn_idx, opt);
  if (opt.dce) pass_dce_and_cleanup(m, fn_idx);
  assert_function_valid(m, FuncId{fn_idx}, IrStage::High,
                        "inline_small_matrix");
  return n;
}

}  // namespace ir
}  // namespace stanli
