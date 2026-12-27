// fuse_glm_gather and the categorical GLM rows (stanli/stanlir_fuse_glm.hpp).
#include <stanli/block_math_prim.hpp>
#include <stanli/message_sink.hpp>
#include <stanli/debug_switch.hpp>
#include <stanli/dense_blas.hpp>
#include <stanli/density_registry.hpp>
#include <stanli/density_layout.hpp>
#include <stanli/optable.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/stanlir_fuse_glm.hpp>
#include <stanli/stanlir_passes.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace stanli {

void populate_fused_glm_decoded(FusedGlmOutcomeData& od, const int* idata,
                                int64_t n_idata) {
  const FusedGlmLayout L = fused_glm_layout(idata, n_idata);
  const GlmLayout glm = glm_layout(L.glm_idata, L.n_glm_idata);
  FusedGlmDecodedLayout d;
  d.family = L.family;
  d.n_gathers = L.n_gathers;
  d.flags = L.flags;
  d.glm_variant = L.glm_variant;
  d.valid = true;
  d.expected_n_idata = n_idata;
  d.rows = glm.rows;
  d.cols = glm.cols;
  d.outcomes_offset = glm.outcomes - idata;
  for (int r = 0; r < kFusedGlmRoles; ++r) d.role[r] = L.role[r];
  od.decoded = d;
}

FusedGlmOutcomeData fused_glm_outcome_data(GlmFamily f, const int* y,
                                           int64_t N) {
  FusedGlmOutcomeData out;
  // Match glm_kernels.cpp (block_math::lgamma_factorial), which sums
  // lgamma(y + 1) row by row using the integer factorial table /
  // lgamma_reentrant so fused and unfused paths agree bit-for-bit on MinGW
  // as well as POSIX.
  for (int64_t n = 0; n < N; ++n) {
    if (y[n] > out.max_y) out.max_y = y[n];
    const double v = block_math::lgamma_factorial(y[n]);
    out.lgamma_y_sum = n == 0 ? v : out.lgamma_y_sum + v;
  }
  if (f == GlmFamily::NegBinomial2Log && N > 0) {
    std::vector<int> d(y, y + N);
    std::sort(d.begin(), d.end());
    d.erase(std::unique(d.begin(), d.end()), d.end());
    if ((int64_t)d.size() < N) {
      out.rank.resize((size_t)N);
      for (int64_t n = 0; n < N; ++n)
        out.rank[(size_t)n] = static_cast<int32_t>(
            std::lower_bound(d.begin(), d.end(), y[n]) - d.begin());
      out.distinct = std::move(d);
    }
  }
  return out;
}

FusedGlmGroupIndex build_fused_glm_group_index(const int* J, int64_t N,
                                               int64_t G) {
  FusedGlmGroupIndex gi;
  if (J == nullptr || N <= 0 || G <= 0) return gi;
  gi.offsets.assign(static_cast<size_t>(G) + 1, 0);
  for (int64_t n = 0; n < N; ++n) {
    const int g = J[n];
    if (g < 0 || g >= G) return FusedGlmGroupIndex{};
    ++gi.offsets[static_cast<size_t>(g) + 1];
  }
  for (int64_t g = 0; g < G; ++g)
    gi.offsets[static_cast<size_t>(g) + 1] +=
        gi.offsets[static_cast<size_t>(g)];
  std::vector<int32_t> cursor = gi.offsets;
  gi.rows.resize(static_cast<size_t>(N));
  for (int64_t n = 0; n < N; ++n) {
    const size_t g = static_cast<size_t>(J[n]);
    gi.rows[static_cast<size_t>(cursor[g]++)] = static_cast<int32_t>(n);
  }
  return gi;
}

const char* glm_family_name(GlmFamily f) {
  switch (f) {
    case GlmFamily::BernoulliLogit:
      return "bernoulli_logit";
    case GlmFamily::NormalId:
      return "normal_id";
    case GlmFamily::PoissonLog:
      return "poisson_log";
    case GlmFamily::NegBinomial2Log:
      return "neg_binomial_2_log";
  }
  return "unknown";
}

const char* glm_function_name(GlmFamily f) {
  switch (f) {
    case GlmFamily::BernoulliLogit:
      return "bernoulli_logit_glm_lpmf";
    case GlmFamily::NormalId:
      return "normal_id_glm_lpdf";
    case GlmFamily::PoissonLog:
      return "poisson_log_glm_lpmf";
    case GlmFamily::NegBinomial2Log:
      return "neg_binomial_2_log_glm_lpmf";
  }
  return "unknown";
}

FusedGlmLayout fused_glm_layout(const int* idata, int64_t n_idata) {
  if (idata == nullptr || n_idata < kFusedGlmTrailer)
    throw std::logic_error("fused GLM op has no layout");
  const int* h = idata + n_idata - kFusedGlmTrailer;
  FusedGlmLayout L;
  if (h[0] < 0 || h[0] > 3 || h[1] < 0 || h[1] > 2 ||
      (h[2] & ~kFusedGlmFlagsAll) != 0 || h[3] < kGlmHeader || h[4] < 0 ||
      h[4] > 0xff)
    throw std::logic_error("malformed fused GLM layout");
  L.family = static_cast<GlmFamily>(h[0]);
  L.n_gathers = h[1];
  L.flags = h[2];
  L.n_glm_idata = h[3];
  L.glm_variant = static_cast<uint8_t>(h[4]);
  for (int r = 0; r < kFusedGlmRoles; ++r) {
    const int* e = h + kFusedGlmHeader + 3 * r;
    L.role[r].input = e[0];
    L.role[r].offset = e[1];
    L.role[r].len = e[2];
    if (e[0] < -1 || e[0] >= 6 || e[1] < 0 || e[2] < 0)
      throw std::logic_error("malformed fused GLM role");
  }
  const int64_t prefix = n_idata - kFusedGlmTrailer - L.n_glm_idata;
  if (prefix < 0) throw std::logic_error("malformed fused GLM layout");
  L.glm_idata = idata + prefix;
  const GlmLayout glm = glm_layout(L.glm_idata, L.n_glm_idata);
  if (prefix != glm.rows * L.n_gathers)
    throw std::logic_error("fused GLM gather length is not the row count");
  if (L.n_gathers >= 1) L.J1 = idata;
  if (L.n_gathers >= 2) L.J2 = idata + glm.rows;
  return L;
}

// ===========================================================================
// Shared helpers

namespace {

bool env_on(const char* v) { return v && v[0] != '\0' && v[0] != '0'; }

bool family_of(uint16_t opcode, GlmFamily* f) {
  switch (opcode) {
    case OP_BERNOULLI_LOGIT_GLM_LPMF:
      *f = GlmFamily::BernoulliLogit;
      return true;
    case OP_NORMAL_ID_GLM_LPDF:
      *f = GlmFamily::NormalId;
      return true;
    case OP_POISSON_LOG_GLM_LPMF:
      *f = GlmFamily::PoissonLog;
      return true;
    case OP_NEG_BINOMIAL_2_LOG_GLM_LPMF:
      *f = GlmFamily::NegBinomial2Log;
      return true;
    default:
      return false;
  }
}

// The GLM op's arguments by role.
struct GlmArgs {
  int x = -1, alpha = -1, beta = -1, aux = -1, y = -1;
  int n_in = 0;
};

GlmArgs glm_args(GlmFamily f) {
  switch (f) {
    case GlmFamily::NormalId:
      return {1, 2, 3, 4, 0, 5};
    case GlmFamily::NegBinomial2Log:
      return {0, 1, 2, 3, -1, 4};
    case GlmFamily::BernoulliLogit:
    case GlmFamily::PoissonLog:
      return {0, 1, 2, -1, -1, 3};
  }
  return {0, 1, 2, -1, -1, 3};
}

}  // namespace

FuseGlmOptions fuse_glm_options_from_env() {
  FuseGlmOptions o;
  if (env_on(debug_env("STANLI_DISABLE_FUSED_GLM"))) o.enabled = false;
  o.diagnostics = env_on(debug_env("STANLI_FUSED_GLM_DIAG"));
  return o;
}

// ===========================================================================
// The StanLIR pass

namespace {

using ir::BinaryOp;
using ir::Builder;
using ir::Elem;
using ir::Type;
using ir::UnaryOp;
using ir::ValueId;

using ir::KernelCall;
using ir::KernelSite;
using ir::OpId;
using ir::OpKind;
using ir::RegionId;

// The values a matched site reads, and how alpha adds its terms.
struct IrPeel {
  ValueId base;
  std::optional<double> base_const;  // scalar const broadcast to length N
  ValueId a;                         // a scalar added to the base first
  OpId base_op;                      // the Add that `a` was peeled from
  ValueId r[2], Z[2];
  std::vector<int> J[2];
  int n_gathers = 0;
  bool grouped = false;
  OpId loop;  // the For that builds alpha, removed
};

class IrGlmFuser {
 public:
  IrGlmFuser(ir::Module& m, uint32_t fn, const FuseGlmOptions& opt)
      : m_(m), fn_(fn), opt_(opt) {}

  // With `rows`, pass_fuse_categorical_glm's rewrite.
  int run(bool rows = false) {
    index();
    std::vector<OpId> sites;
    for (OpId oi : order_)
      if (m_.op(oi).kind == OpKind::CallKernel) sites.push_back(oi);
    int fused = 0;
    for (OpId oi : sites)
      if (rows ? fuse_rows(oi) : fuse_one(oi)) {
        ++fused;
        index();
      }
    if (!rows && lifted_ > 0) ir::pass_dce_and_cleanup(m_, fn_);
    return fused;
  }

 private:
  int64_t len(ValueId v) const { return m_.type(v).size(); }
  OpId def(ValueId v) const { return v.v < def_.size() ? def_[v.v] : OpId{}; }
  bool in_region(ValueId v, RegionId r) const {
    return def(v).valid() && op_region_[def(v).v] == r;
  }
  // Defined outside region r and its nested regions (or a parameter).
  bool outside(ValueId v, RegionId r) const {
    RegionId vr = v.v < val_region_.size() ? val_region_[v.v] : RegionId{};
    for (int guard = 0; vr.valid() && guard < 1 << 20; ++guard) {
      if (vr == r) return false;
      vr = region_parent_[vr.v];
    }
    return true;
  }

  void index() {
    const size_t nv = m_.types.size();
    def_.assign(nv, OpId{});
    val_region_.assign(nv, RegionId{});
    uses_.assign(nv, 0);
    op_region_.assign(m_.num_ops(), RegionId{});
    region_parent_.assign(m_.regions.size(), RegionId{});
    order_.clear();
    walk(m_.functions[fn_].body, RegionId{});
    for (ValueId r : m_.functions[fn_].results) ++uses_[r.v];
  }
  void walk(RegionId r, RegionId parent) {
    region_parent_[r.v] = parent;
    for (ValueId a : m_.region(r).args) val_region_[a.v] = r;
    for (OpId oi : m_.region(r).ops) {
      const ir::Op op = m_.op(oi);
      order_.push_back(oi);
      op_region_[oi.v] = r;
      for (int k = 0; k < op.n_in; ++k) ++uses_[m_.in(op, k).v];
      for (int k = 0; k < op.n_out; ++k) {
        def_[m_.out(op, k).v] = oi;
        val_region_[m_.out(op, k).v] = r;
      }
      for (int k = 0; k < op.n_regions; ++k) walk(op.region_id(k), r);
    }
  }

  bool const_scalar(ValueId v, double* x) const {
    const OpId d = def(v);
    if (!d.valid() || m_.op(d).kind != OpKind::Const || len(v) != 1)
      return false;
    *x = m_.pool[m_.op(d).aux];
    return true;
  }

  // An integer scalar of a loop body at trip `n` (iv the induction
  // variable): constants, the index, IAdd/ISub/IMul and reads of constant
  // vectors, as Stan's int arithmetic computes them. False for anything
  // else or a value outside int range.
  bool ival(ValueId v, ValueId iv, int64_t n, int64_t* out,
            int depth = 0) const {
    if (depth > 16 || len(v) != 1) return false;
    if (v == iv) {
      *out = n;
      return true;
    }
    const OpId d = def(v);
    if (!d.valid()) return false;
    const ir::Op op = m_.op(d);
    const auto fits = [](int64_t x) {
      return x >= std::numeric_limits<int32_t>::min() &&
             x <= std::numeric_limits<int32_t>::max();
    };
    switch (op.kind) {
      case OpKind::Const: {
        const double x = m_.pool[op.aux];
        if (x != std::trunc(x) || !fits((int64_t)x)) return false;
        *out = (int64_t)x;
        return true;
      }
      case OpKind::Cast: {
        if ((ir::CastOp)op.sub != ir::CastOp::ToI32) return false;
        return fval(m_.in(op, 0), iv, n, out, depth + 1);
      }
      case OpKind::Extract:
        if (m_.type(m_.in(op, 0)).elem != Elem::I32) return false;
        return fval(v, iv, n, out, depth);
      case OpKind::Binary: {
        const auto bop = (BinaryOp)op.sub;
        if (bop != BinaryOp::IAdd && bop != BinaryOp::ISub &&
            bop != BinaryOp::IMul)
          return false;
        int64_t a, b;
        if (!ival(m_.in(op, 0), iv, n, &a, depth + 1) ||
            !ival(m_.in(op, 1), iv, n, &b, depth + 1))
          return false;
        const int64_t r = bop == BinaryOp::IAdd   ? a + b
                          : bop == BinaryOp::ISub ? a - b
                                                  : a * b;
        if (!fits(r)) return false;
        *out = r;
        return true;
      }
      case OpKind::Arg:
      case OpKind::Unary:
      case OpKind::Ternary:
      case OpKind::Cmp:
      case OpKind::Select:
      case OpKind::Insert:
      case OpKind::Gather:
      case OpKind::ScatterAdd:
      case OpKind::Broadcast:
      case OpKind::Reshape:
      case OpKind::Concat:
      case OpKind::Reduce:
      case OpKind::CallKernel:
      case OpKind::For:
      case OpKind::While:
      case OpKind::If:
      case OpKind::Yield:
      case OpKind::TargetAdd:
      case OpKind::Reject:
      case OpKind::FatalError:
      case OpKind::Print:
      case OpKind::Rng:
      case OpKind::TapePushF64:
      case OpKind::TapePopF64:
      case OpKind::TapePushBit:
      case OpKind::TapePopBit:
      case OpKind::TapePushTrip:
      case OpKind::TapePopTrip:
      case OpKind::TapeReadF64:
      case OpKind::TapeReadBit:
      case OpKind::TapeReadTrip:
      case OpKind::AdjAccum:
      case OpKind::AdjZero:
      case OpKind::AdjRead:
      case OpKind::CheckIndex:
        return op.n_in == 1 && ival(m_.in(op, 0), iv, n, out, depth + 1);
      case OpKind::Copy:
      case OpKind::DotRun:
      case OpKind::CustomVjp:
      case OpKind::Count_:
        return false;
    }
    return false;
  }
  // A read of a constant vector at an integer index, as an integer.
  bool fval(ValueId v, ValueId iv, int64_t n, int64_t* out, int depth) const {
    const OpId d = def(v);
    if (!d.valid()) return false;
    const ir::Op op = m_.op(d);
    if (op.kind != OpKind::Extract || op.n_in != 2) return false;
    const ValueId c = m_.in(op, 0);
    const OpId cd = def(c);
    if (!cd.valid()) return false;
    const ir::Op cop = m_.op(cd);
    if (cop.kind != OpKind::Const || m_.type(c).rank != 1) return false;
    int64_t i;
    if (!ival(m_.in(op, 1), iv, n, &i, depth + 1) || i < 0 || i >= len(c))
      return false;
    const double x = m_.pool[cop.aux + (size_t)i];
    if (x != std::trunc(x) || std::fabs(x) > 2147483647.0) return false;
    *out = (int64_t)x;
    return true;
  }

  // Loop body facts while matching.
  struct Body {
    RegionId region;
    ValueId iv, mu;
    int64_t lo = 0, N = 0;
  };

  // An integer index whose value at every trip n is f(n); fills `at`.
  bool index_values(const Body& B, ValueId v, std::vector<int64_t>* at) const {
    at->resize((size_t)B.N);
    for (int64_t t = 0; t < B.N; ++t)
      if (!ival(v, B.iv, B.lo + t, &(*at)[(size_t)t])) return false;
    return true;
  }
  bool row_index(const Body& B, ValueId v) const {
    std::vector<int64_t> at;
    if (!index_values(B, v, &at)) return false;
    for (int64_t t = 0; t < B.N; ++t)
      if (at[(size_t)t] != t) return false;
    return true;
  }
  // x[row] for a vector x of length N defined outside the loop.
  bool row_read(const Body& B, ValueId v, ValueId* x) const {
    const OpId d = def(v);
    if (!d.valid() || op_region_[d.v] != B.region) return false;
    const ir::Op op = m_.op(d);
    if (op.kind != OpKind::Extract || op.n_in != 2) return false;
    const ValueId c = m_.in(op, 0);
    if (m_.type(c).rank != 1 || len(c) != B.N || !row_index(B, m_.in(op, 1)))
      return false;
    *x = c;
    return true;
  }
  // r[J[row]] (0-based groups in range), r defined outside the loop.
  bool gather_read(const Body& B, ValueId v, ValueId* r,
                   std::vector<int>* J) const {
    const OpId d = def(v);
    if (!d.valid() || op_region_[d.v] != B.region) return false;
    const ir::Op op = m_.op(d);
    if (op.kind != OpKind::Extract || op.n_in != 2) return false;
    const ValueId c = m_.in(op, 0);
    if (m_.type(c).rank != 1 || m_.type(c).elem != Elem::F64 ||
        !outside(c, B.region) || len(c) < 1)
      return false;
    std::vector<int64_t> at;
    if (!index_values(B, m_.in(op, 1), &at)) return false;
    J->resize((size_t)B.N);
    for (int64_t t = 0; t < B.N; ++t) {
      if (at[(size_t)t] < 0 || at[(size_t)t] >= len(c)) return false;
      (*J)[(size_t)t] = (int)at[(size_t)t];
    }
    *r = c;
    return true;
  }
  // A term r[J] (* Z), Z a scalar from outside the loop or Z[row].
  bool term(const Body& B, ValueId a, ValueId b, ValueId* r, ValueId* Z,
            std::vector<int>* J) const {
    for (int k = 0; k < 2; ++k) {
      const ValueId g = k ? b : a, z = k ? a : b;
      if (!gather_read(B, g, r, J)) continue;
      if (z.v == ir::kNone) {
        *Z = ValueId{};
        return true;
      }
      if (m_.type(z).elem != Elem::F64) continue;
      ValueId zv;
      if (row_read(B, z, &zv)) {
        *Z = zv;
        return true;
      }
      if (len(z) == 1 && outside(z, B.region)) {
        *Z = z;
        return true;
      }
    }
    return false;
  }

  // alpha's sum, read through Add and contracted Fma (a * b + c).
  struct Node {
    enum Kind { Leaf, Prod, Sum } kind = Leaf;
    ValueId v, a, b;  // Leaf: v; Prod: a * b
    int lhs = -1, rhs = -1;
  };
  int parse(const Body& B, ValueId v, std::vector<Node>* nodes,
            int depth = 0) const {
    Node nd;
    nd.v = v;
    const OpId d = def(v);
    const bool here =
        d.valid() && op_region_[d.v] == B.region && len(v) == 1 && depth < 4;
    if (here) {
      const ir::Op op = m_.op(d);
      if (op.kind == OpKind::Binary && (BinaryOp)op.sub == BinaryOp::Add) {
        nd.kind = Node::Sum;
        nd.lhs = parse(B, m_.in(op, 0), nodes, depth + 1);
        nd.rhs = parse(B, m_.in(op, 1), nodes, depth + 1);
      } else if (op.kind == OpKind::Ternary &&
                 (ir::TernaryOp)op.sub == ir::TernaryOp::Fma &&
                 op.aux == ir::kFmaContracted) {
        Node prod;
        prod.kind = Node::Prod;
        prod.v = v;
        prod.a = m_.in(op, 0);
        prod.b = m_.in(op, 1);
        nodes->push_back(prod);
        nd.kind = Node::Sum;
        nd.lhs = (int)nodes->size() - 1;
        nd.rhs = parse(B, m_.in(op, 2), nodes, depth + 1);
      } else if (op.kind == OpKind::Binary &&
                 (BinaryOp)op.sub == BinaryOp::Mul) {
        nd.kind = Node::Prod;
        nd.a = m_.in(op, 0);
        nd.b = m_.in(op, 1);
      }
    }
    nodes->push_back(nd);
    return (int)nodes->size() - 1;
  }
  bool is_mu(const Body& B, const Node& n) const {
    ValueId x;
    return n.kind == Node::Leaf && row_read_carried(B, n.v, &x);
  }
  bool row_read_carried(const Body& B, ValueId v, ValueId* x) const {
    const OpId d = def(v);
    if (!d.valid() || op_region_[d.v] != B.region) return false;
    const ir::Op op = m_.op(d);
    if (op.kind != OpKind::Extract || op.n_in != 2 || m_.in(op, 0) != B.mu ||
        !row_index(B, m_.in(op, 1)))
      return false;
    *x = B.mu;
    return true;
  }
  bool term_node(const Body& B, const Node& n, IrPeel* P, int k) const {
    if (n.kind == Node::Prod)
      return term(B, n.a, n.b, &P->r[k], &P->Z[k], &P->J[k]);
    if (n.kind == Node::Leaf)
      return term(B, n.v, ValueId{}, &P->r[k], &P->Z[k], &P->J[k]);
    return false;
  }

  // alpha built by
  //   for (n in lo:hi) mu[n - lo] = mu[n - lo] + <terms>;
  // from the base `init`, in one of the shapes B + T1, B + (T1 + T2) and
  // (B + T1) + T2.
  bool peel_loop(ValueId alpha, int64_t N, IrPeel* P) const {
    const OpId fo = def(alpha);
    if (!fo.valid()) return false;
    const ir::Op op = m_.op(fo);
    if (op.kind != OpKind::For || (op.law & ir::kForReverse) || op.n_in != 3 ||
        op.n_out != 1 || op.n_regions != 1 || uses_[alpha.v] != 1)
      return false;
    double lo, hi;
    if (!const_scalar(m_.in(op, 0), &lo) || !const_scalar(m_.in(op, 1), &hi) ||
        hi - lo + 1 != (double)N)
      return false;
    const ValueId init = m_.in(op, 2);
    if (len(init) != N || m_.type(init).rank != 1) return false;
    Body B;
    B.region = op.region_id(0);
    const ir::Region& R = m_.region(B.region);
    if (R.args.size() != 2 || R.ops.empty()) return false;
    B.iv = R.args[0];
    B.mu = R.args[1];
    B.lo = (int64_t)lo;
    B.N = N;
    const ir::Op y = m_.op(R.ops.back());
    if (y.kind != OpKind::Yield || y.n_in != 1) return false;
    const OpId ins = def(m_.in(y, 0));
    if (!ins.valid() || op_region_[ins.v] != B.region) return false;
    const ir::Op iop = m_.op(ins);
    if (iop.kind != OpKind::Insert || iop.n_in != 3 || m_.in(iop, 0) != B.mu ||
        !row_index(B, m_.in(iop, 1)) || uses_[B.mu.v] != 2)
      return false;
    std::vector<Node> nodes;
    const int root = parse(B, m_.in(iop, 2), &nodes);
    const Node& rt = nodes[(size_t)root];
    if (rt.kind != Node::Sum) return false;
    IrPeel Q;
    Q.base = init;
    Q.loop = fo;
    bool ok = false;
    for (int s = 0; s < 2 && !ok; ++s) {
      const Node& x = nodes[(size_t)(s ? rt.rhs : rt.lhs)];
      const Node& t = nodes[(size_t)(s ? rt.lhs : rt.rhs)];
      if (is_mu(B, x)) {
        // B + T1, or B + (T1 + T2).
        if (term_node(B, t, &Q, 0)) {
          Q.n_gathers = 1;
          ok = true;
        } else if (t.kind == Node::Sum &&
                   term_node(B, nodes[(size_t)t.lhs], &Q, 0) &&
                   term_node(B, nodes[(size_t)t.rhs], &Q, 1)) {
          Q.n_gathers = 2;
          Q.grouped = true;
          ok = true;
        }
      } else if (x.kind == Node::Sum && term_node(B, t, &Q, 1)) {
        // (B + T1) + T2.
        for (int u = 0; u < 2 && !ok; ++u) {
          const Node& xm = nodes[(size_t)(u ? x.rhs : x.lhs)];
          const Node& xt = nodes[(size_t)(u ? x.lhs : x.rhs)];
          if (is_mu(B, xm) && term_node(B, xt, &Q, 0)) {
            Q.n_gathers = 2;
            ok = true;
          }
        }
      }
    }
    if (!ok) return false;
    // Every op of the body feeds the Insert, or is an index check that
    // cannot fail; nothing else (no effect, no other result) may go.
    struct OpIdSet {
      enum : uint32_t { kEmpty = UINT32_MAX };
      std::vector<uint32_t> slots;
      size_t count = 0;

      explicit OpIdSet(size_t expected) {
        size_t cap = 16;
        while (cap < expected * 2) cap <<= 1;
        slots.assign(cap, kEmpty);
      }

      static size_t mix(uint32_t k) {
        k ^= k >> 16;
        k *= 0x7feb352du;
        k ^= k >> 15;
        k *= 0x846ca68bu;
        k ^= k >> 16;
        return k;
      }

      void rehash(size_t new_cap) {
        std::vector<uint32_t> next(new_cap, kEmpty);
        const size_t mask = new_cap - 1;
        for (uint32_t k : slots) {
          if (k == kEmpty) continue;
          size_t i = mix(k) & mask;
          while (next[i] != kEmpty) i = (i + 1) & mask;
          next[i] = k;
        }
        slots.swap(next);
      }

      bool insert(uint32_t k) {
        if ((count + 1) * 2 > slots.size()) rehash(slots.size() * 2);
        const size_t mask = slots.size() - 1;
        size_t i = mix(k) & mask;
        while (slots[i] != kEmpty) {
          if (slots[i] == k) return false;
          i = (i + 1) & mask;
        }
        slots[i] = k;
        ++count;
        return true;
      }

      bool contains(uint32_t k) const {
        const size_t mask = slots.size() - 1;
        size_t i = mix(k) & mask;
        while (slots[i] != kEmpty) {
          if (slots[i] == k) return true;
          i = (i + 1) & mask;
        }
        return false;
      }
    };
    OpIdSet cone(R.ops.size() + 8);
    std::vector<ValueId> stack{m_.in(y, 0)};
    while (!stack.empty()) {
      const ValueId v = stack.back();
      stack.pop_back();
      const OpId d = def(v);
      if (!d.valid() || op_region_[d.v] != B.region || !cone.insert(d.v))
        continue;
      const ir::Op o = m_.op(d);
      for (int k = 0; k < o.n_in; ++k) stack.push_back(m_.in(o, k));
    }
    for (OpId oi : R.ops) {
      const ir::Op o = m_.op(oi);
      if (oi == R.ops.back()) continue;
      if (o.kind == OpKind::CheckIndex) {
        if (o.n_in != 1) return false;
        std::vector<int64_t> at;
        if (!index_values(B, m_.in(o, 0), &at)) return false;
        for (int64_t i : at)
          if (i < 1 || i > (int64_t)o.aux) return false;
        continue;
      }
      if (!cone.contains(oi.v) || o.n_regions != 0) return false;
      switch (o.kind) {
        case OpKind::Const:
        case OpKind::Binary:
        case OpKind::Ternary:
        case OpKind::Cast:
        case OpKind::Extract:
        case OpKind::Insert:
          break;
        case OpKind::Arg:
        case OpKind::Unary:
        case OpKind::Cmp:
        case OpKind::Select:
        case OpKind::Gather:
        case OpKind::ScatterAdd:
        case OpKind::Broadcast:
        case OpKind::Reshape:
        case OpKind::Concat:
        case OpKind::Reduce:
        case OpKind::CallKernel:
        case OpKind::For:
        case OpKind::While:
        case OpKind::If:
        case OpKind::Yield:
        case OpKind::TargetAdd:
        case OpKind::Reject:
        case OpKind::FatalError:
        case OpKind::Print:
        case OpKind::Rng:
        case OpKind::TapePushF64:
        case OpKind::TapePopF64:
        case OpKind::TapePushBit:
        case OpKind::TapePopBit:
        case OpKind::TapePushTrip:
        case OpKind::TapePopTrip:
        case OpKind::TapeReadF64:
        case OpKind::TapeReadBit:
        case OpKind::TapeReadTrip:
        case OpKind::AdjAccum:
        case OpKind::AdjZero:
        case OpKind::AdjRead:
        case OpKind::Copy:
        case OpKind::CheckIndex:
        case OpKind::DotRun:
        case OpKind::CustomVjp:
        case OpKind::Count_:
          return false;
      }
    }
    *P = std::move(Q);
    return true;
  }

  // Add or Mul for a canonical Binary of two operands. Pow otherwise.
  BinaryOp binary_of(const ir::Op& op) const {
    if (op.n_in != 2 || op.n_out != 1 || op.n_regions != 0 ||
        op.kind != OpKind::Binary)
      return BinaryOp::Pow;
    return ((BinaryOp)op.sub == BinaryOp::Add ||
            (BinaryOp)op.sub == BinaryOp::Mul)
               ? (BinaryOp)op.sub
               : BinaryOp::Pow;
  }

  // The vector form of the same alpha, as lowering writes brms's loop when
  // it lifts it to whole vectors: Add (or Fma) of the base and terms
  // Gather(r, J) or Gather(r, J) * Z, where J is a constant index vector of
  // length N in range for r, and Z is a vector of length N or a scalar.
  // Fast mode's pass_fuse_fma may have turned a product and its sum into
  // one Fma. Every value between alpha and its leaves must have no other
  // reader, so that the fused site replaces all of them.
  int parse_vec(ValueId v, int64_t N, std::vector<Node>* nodes,
                int depth = 0) const {
    Node nd;
    nd.v = v;
    const OpId d = def(v);
    const bool here = d.valid() && len(v) == N && depth < 4 &&
                      m_.type(v).elem == Elem::F64 &&
                      (depth == 0 || uses_[v.v] == 1);
    if (here) {
      const ir::Op op = m_.op(d);
      const BinaryOp bop = binary_of(op);
      if (bop == BinaryOp::Add) {
        nd.kind = Node::Sum;
        nd.lhs = parse_vec(m_.in(op, 0), N, nodes, depth + 1);
        nd.rhs = parse_vec(m_.in(op, 1), N, nodes, depth + 1);
      } else if (op.kind == OpKind::Ternary &&
                 (ir::TernaryOp)op.sub == ir::TernaryOp::Fma &&
                 (op.aux & ~ir::kFmaContracted) == 0 &&
                 len(m_.in(op, 0)) == N && len(m_.in(op, 1)) <= N) {
        Node prod;
        prod.kind = Node::Prod;
        prod.v = v;
        prod.a = m_.in(op, 0);
        prod.b = m_.in(op, 1);
        nodes->push_back(prod);
        nd.kind = Node::Sum;
        nd.lhs = (int)nodes->size() - 1;
        nd.rhs = parse_vec(m_.in(op, 2), N, nodes, depth + 1);
      } else if (bop == BinaryOp::Mul) {
        nd.kind = Node::Prod;
        nd.a = m_.in(op, 0);
        nd.b = m_.in(op, 1);
      }
    }
    nodes->push_back(nd);
    return (int)nodes->size() - 1;
  }
  // Gather(r, J) of length N: r a real vector, J constant and in range.
  bool gather_vec(ValueId v, int64_t N, ValueId* r, std::vector<int>* J) const {
    const OpId d = def(v);
    if (!d.valid() || len(v) != N || uses_[v.v] != 1) return false;
    const ir::Op op = m_.op(d);
    if (op.kind != OpKind::Gather || op.law != 0 || op.n_in != 2) return false;
    const ValueId c = m_.in(op, 0), idx = m_.in(op, 1);
    if (m_.type(c).rank != 1 || m_.type(c).elem != Elem::F64 || len(c) < 1 ||
        m_.type(idx).elem != Elem::I32 || len(idx) != N)
      return false;
    const OpId id = def(idx);
    if (!id.valid() || m_.op(id).kind != OpKind::Const) return false;
    const double* at = m_.pool.data() + m_.op(id).aux;
    J->resize((size_t)N);
    for (int64_t t = 0; t < N; ++t) {
      const double x = at[t];
      if (!(x >= 0) || x >= (double)len(c) || x != std::trunc(x)) return false;
      (*J)[(size_t)t] = (int)x;
    }
    *r = c;
    return true;
  }
  // A term Gather(r, J) (* Z), Z real of length N or 1.
  bool vterm(const Node& n, int64_t N, IrPeel* P, int k) const {
    const ValueId a = n.kind == Node::Prod ? n.a : n.v;
    const ValueId b = n.kind == Node::Prod ? n.b : ValueId{};
    if (n.kind == Node::Sum) return false;
    for (int s = 0; s < 2; ++s) {
      const ValueId g = s ? b : a, z = s ? a : b;
      if (g.v == ir::kNone || !gather_vec(g, N, &P->r[k], &P->J[k])) continue;
      if (z.v == ir::kNone) {
        P->Z[k] = ValueId{};
        return true;
      }
      if (m_.type(z).elem == Elem::F64 && (len(z) == N || len(z) == 1)) {
        P->Z[k] = z;
        return true;
      }
    }
    return false;
  }
  // A base: a leaf, or the Add of two leaves that are not gathers (brms's
  // rep_vector(0, N) + Intercept when lowering writes it as a Binary Add).
  bool vbase(const std::vector<Node>& nodes, const Node& n, int64_t N) const {
    const auto leaf = [&](const Node& x) {
      return x.kind == Node::Leaf && m_.type(x.v).elem == Elem::F64 &&
             (len(x.v) == N || len(x.v) == 1);
    };
    if (leaf(n)) return true;
    if (n.kind != Node::Sum || len(n.v) != N) return false;
    for (int k : {n.lhs, n.rhs}) {
      const Node& x = nodes[(size_t)k];
      const OpId d = def(x.v);
      if (!leaf(x) || (d.valid() && m_.op(d).kind == OpKind::Gather))
        return false;
    }
    return true;
  }
  bool peel_vector(ValueId alpha, int64_t N, IrPeel* P) const {
    if (len(alpha) != N || uses_[alpha.v] != 1) return false;
    std::vector<Node> nodes;
    const int root = parse_vec(alpha, N, &nodes);
    const Node& rt = nodes[(size_t)root];
    IrPeel Q;
    if (rt.kind != Node::Sum) {
      // Bare Gather(r, J): fuse with a constant 0.0 scalar base while keeping
      // r (for example, mu + sigma * z) hoisted outside the fused kernel.
      if (vterm(rt, N, &Q, 0) && !Q.Z[0].valid()) {
        Q.base_const = 0.0;
        Q.n_gathers = 1;
        *P = std::move(Q);
        return true;
      }
      return false;
    }
    for (int s = 0; s < 2; ++s) {
      const Node& x = nodes[(size_t)(s ? rt.rhs : rt.lhs)];
      const Node& t = nodes[(size_t)(s ? rt.lhs : rt.rhs)];
      Q = IrPeel{};
      if (vbase(nodes, x, N)) {
        Q.base = x.v;
        // B + T1, or B + (T1 + T2).
        if (vterm(t, N, &Q, 0)) {
          Q.n_gathers = 1;
        } else if (t.kind == Node::Sum &&
                   vterm(nodes[(size_t)t.lhs], N, &Q, 0) &&
                   vterm(nodes[(size_t)t.rhs], N, &Q, 1)) {
          Q.n_gathers = 2;
          Q.grouped = true;
        }
      } else if (x.kind == Node::Sum && vterm(t, N, &Q, 1)) {
        // (B + T1) + T2.
        for (int u = 0; u < 2 && Q.n_gathers == 0; ++u) {
          const Node& xm = nodes[(size_t)(u ? x.rhs : x.lhs)];
          const Node& xt = nodes[(size_t)(u ? x.lhs : x.rhs)];
          if (vbase(nodes, xm, N) && vterm(xt, N, &Q, 0)) {
            Q.base = xm.v;
            Q.n_gathers = 2;
          }
        }
      }
      if (Q.n_gathers > 0) {
        *P = std::move(Q);
        return true;
      }
    }
    return false;
  }

  // A base of length N that is one Add of a vector and a scalar, read
  // nowhere else: the fused kernel adds the scalar as its `a` role,
  // (base[n] + a) + terms, the same additions as before. brms writes this
  // base as rep_vector(0.0, N) + Intercept.
  void peel_scalar_add(int64_t N, IrPeel* P) const {
    if (P->base.v == ir::kNone) return;
    const ValueId v = P->base;
    const OpId d = def(v);
    if (!d.valid() || len(v) != N || uses_[v.v] != 1) return;
    const ir::Op op = m_.op(d);
    if (op.n_in != 2 || op.n_out != 1 || op.n_regions != 0 ||
        op.kind != OpKind::Binary || (BinaryOp)op.sub != BinaryOp::Add ||
        op.law != 0)
      return;
    for (int k = 0; k < 2; ++k) {
      const ValueId x = m_.in(op, k), y = m_.in(op, 1 - k);
      if (len(x) == N && len(y) == 1 && m_.type(x).elem == Elem::F64 &&
          m_.type(y).elem == Elem::F64) {
        P->base = x;
        P->a = y;
        P->base_op = d;
        return;
      }
    }
    // Canonical High-IR may keep rep_vector(c, N) + a as a broadcast Add of two
    // scalars (len 1 + len 1 -> len N). When one operand is a constant scalar,
    // peel the other as `a` and materialize Const[N] as the fused kernel base.
    for (int pass = 0; pass < 2; ++pass) {
      for (int k = 0; k < 2; ++k) {
        const ValueId x = m_.in(op, k), y = m_.in(op, 1 - k);
        if (len(x) != 1 || len(y) != 1 || m_.type(x).elem != Elem::F64 ||
            m_.type(y).elem != Elem::F64)
          continue;
        const double* cx = const_values(x);
        if (!cx) continue;
        if (pass == 0 && const_values(y) != nullptr) continue;
        P->base_const = *cx;
        P->a = y;
        P->base_op = d;
        return;
      }
    }
  }

  // One row's share of the rows call: where its q and thresholds come from.
  struct Row {
    int64_t q = 0;
    std::vector<int64_t> t;
  };
  // A leaf value and element indices into it.
  struct Elems {
    ValueId v;
    std::vector<int64_t> at;
  };

  std::optional<ir::Op> op_of(ValueId v) const {
    const OpId d = def(v);
    if (!d.valid()) return std::nullopt;
    return m_.op(d);
  }
  const double* const_values(ValueId v) const {
    const std::optional<ir::Op> d = op_of(v);
    return d && d->kind == OpKind::Const ? &m_.pool[d->aux] : nullptr;
  }
  // Whether v holds finite values whenever it is data: a constant or the
  // module's data.
  bool finite_if_data(ValueId v) const {
    const std::optional<ir::Op> d = op_of(v);
    const double* p = nullptr;
    if (d && d->kind == OpKind::Const) p = &m_.pool[d->aux];
    if (d && d->kind == OpKind::Arg &&
        (int64_t)d->aux + len(v) <= (int64_t)m_.data_pool.size())
      p = m_.data_pool.data() + d->aux;
    for (int64_t k = 0; p && k < len(v); ++k)
      if (!std::isfinite(p[k])) return false;
    return true;
  }

  // Element e of v, followed through Gathers by constant indices, Reshapes
  // and, with `concats`, Concats, to the element of a value that no such op
  // defines.
  bool trace(ValueId v, int64_t e, ValueId* leaf, int64_t* at,
             bool concats = false) const {
    for (;;) {
      if (e < 0 || e >= len(v)) return false;
      const std::optional<ir::Op> d = op_of(v);
      if (d && d->kind == OpKind::Gather && d->n_in == 2) {
        const double* idx = const_values(m_.in(*d, 1));
        if (!idx) return false;
        e = (d->law & ir::kGatherRun) ? (int64_t)idx[0] + e : (int64_t)idx[e];
        v = m_.in(*d, 0);
      } else if (concats && d && d->kind == OpKind::Concat) {
        int k = 0;
        while (k < d->n_in && e >= len(m_.in(*d, k))) e -= len(m_.in(*d, k++));
        if (k == d->n_in) return false;
        v = m_.in(*d, k);
      } else if (d && d->kind == OpKind::Reshape && d->n_in == 1) {
        v = m_.in(*d, 0);
      } else {
        *leaf = v;
        *at = e;
        return true;
      }
    }
  }
  // The elements of op's operand k that rows `rs` read at q[r].
  bool trace_rows(ValueId v, const std::vector<Row>& rows,
                  const std::vector<int64_t>& rs, Elems* out) const {
    for (int64_t r : rs) {
      ValueId leaf;
      int64_t at;
      if (!trace(v, len(v) == 1 ? 0 : rows[(size_t)r].q, &leaf, &at) ||
          (out->v.valid() && leaf != out->v))
        return false;
      out->v = leaf;
      out->at.push_back(at);
    }
    return m_.type(out->v).elem == Elem::F64;
  }
  // The input of the grouped `opcode` call over n rows of w that defines v
  // and that only the next op reads.
  ValueId grouped_input(ValueId v, uint16_t opcode, int64_t n,
                        int64_t w) const {
    const std::optional<ir::Op> d = op_of(v);
    if (!d || d->kind != OpKind::CallKernel ||
        (KernelCall)d->sub != KernelCall::Forward || d->n_in != 1 ||
        uses_[v.v] != 1)
      return ValueId{};
    const KernelSite& s = m_.sites[d->aux];
    if (s.opcode != opcode ||
        s.idata != std::vector<int32_t>{(int32_t)n, (int32_t)w, 0})
      return ValueId{};
    return m_.in(*d, 0);
  }

  // v's elements `e.at`: v itself when they are all of it, a Gather of them
  // (of a run when they follow each other), or with `scalar` the one
  // element. They are in range: the rows call read them.
  ValueId gather(Builder& b, const Elems& e, bool scalar = false) {
    const Type& vt = m_.type(e.v);
    Type t = scalar ? Type::scalar(vt.elem)
                    : Type::vec((int32_t)e.at.size(), vt.elem);
    t.flags = (uint8_t)(vt.flags & ir::kStaticVar);
    bool run = true;
    for (size_t k = 0; run && k < e.at.size(); ++k)
      run = e.at[k] == e.at[0] + (int64_t)k;
    if ((scalar && len(e.v) == 1) ||
        (!scalar && run && e.at[0] == 0 && (int64_t)e.at.size() == len(e.v) &&
         vt.rank == 1))
      return e.v;
    const ValueId at0 = b.constant_i32((int32_t)e.at[0]);
    if (scalar) return b.emit1(OpKind::Extract, 0, {e.v, at0}, t);
    if (run)
      return b.emit1(OpKind::Gather, 0, {e.v, at0}, t, 0, ir::kGatherRun);
    std::vector<int32_t> idx(e.at.begin(), e.at.end());
    return b.emit1(OpKind::Gather, 0, {e.v, b.constant_ivec(idx)}, t);
  }

  bool is_plain_add(const ir::Op& op) const {
    return op.n_in == 2 && op.n_out == 1 && op.n_regions == 0 &&
           op.kind == OpKind::Binary && (BinaryOp)op.sub == BinaryOp::Add &&
           op.law == 0;
  }

  // Matches a single-use linear predictor `root` of length `N` whose exact
  // IEEE addition order is preserved by OP_FUSED_GLM_GATHER:
  //   - mv
  //   - mv + other  (or other + mv)
  //   - (mv + a) + base  (or commuted; a scalar, base vector or const scalar),
  //     setting *eta_a_first = true.
  // Reassociating (mv + a) + base into mv + (base + a) is never allowed.
  bool match_matvec_in_sum(RegionId site_region, ValueId root, int64_t N,
                           ValueId* X, ValueId* beta, int64_t* K,
                           ValueId* mv_out, OpId* mv_op, bool* mv_may_throw,
                           std::vector<ValueId>* rest, bool* eta_a_first,
                           std::vector<OpId>* dead_adds) const {
    *eta_a_first = false;
    rest->clear();
    if (len(root) != N || m_.type(root).elem != Elem::F64 || uses_[root.v] != 1)
      return false;
    const auto try_mv = [&](ValueId lv) {
      const OpId d = def(lv);
      if (!d.valid() || uses_[lv.v] != 1 || op_region_[d.v].v != site_region.v)
        return false;
      const ir::Op op = m_.op(d);
      if (op.kind != OpKind::CallKernel ||
          (KernelCall)op.sub != KernelCall::Forward || op.n_in != 2 ||
          op.n_out != 1 || op.n_regions != 0 || (op.flags & ir::kEffect) != 0)
        return false;
      const KernelSite& ms = m_.sites[op.aux];
      if (ms.opcode != OP_MATVEC || ms.stateful || ms.unit_seed ||
          ms.udata != nullptr || ms.idata.size() != 2)
        return false;
      const int64_t mr = ms.idata[0], mc = ms.idata[1];
      const ValueId mx = m_.in(op, 0), mb = m_.in(op, 1);
      if (mr != N || mc <= 0 || len(mx) != N * mc || len(mb) != mc ||
          m_.type(mx).elem != Elem::F64 || m_.type(mb).elem != Elem::F64)
        return false;
      *X = mx;
      *beta = mb;
      *K = mc;
      *mv_out = lv;
      *mv_op = d;
      *mv_may_throw = ms.may_throw;
      return true;
    };
    if (try_mv(root)) return true;
    const OpId rd = def(root);
    if (!rd.valid() || op_region_[rd.v].v != site_region.v ||
        !is_plain_add(m_.op(rd)))
      return false;
    const ir::Op rop = m_.op(rd);
    for (int s = 0; s < 2; ++s) {
      const ValueId a = m_.in(rop, s), b = m_.in(rop, 1 - s);
      if (try_mv(a)) {
        dead_adds->push_back(rd);
        rest->push_back(b);
        return true;
      }
    }
    for (int s = 0; s < 2; ++s) {
      const ValueId inner_v = m_.in(rop, s), outer = m_.in(rop, 1 - s);
      const OpId id = def(inner_v);
      if (!id.valid() || op_region_[id.v].v != site_region.v ||
          len(inner_v) != N || m_.type(inner_v).elem != Elem::F64 ||
          uses_[inner_v.v] != 1 || !is_plain_add(m_.op(id)))
        continue;
      const ir::Op iop = m_.op(id);
      for (int u = 0; u < 2; ++u) {
        const ValueId mv_cand = m_.in(iop, u), inner = m_.in(iop, 1 - u);
        if (!try_mv(mv_cand)) continue;
        if (m_.type(inner).elem != Elem::F64 || len(inner) != 1 ||
            m_.type(outer).elem != Elem::F64)
          return false;
        if (len(outer) != N &&
            !(len(outer) == 1 && const_values(outer) != nullptr))
          return false;
        dead_adds->push_back(rd);
        dead_adds->push_back(id);
        rest->push_back(outer);
        rest->push_back(inner);
        *eta_a_first = true;
        return true;
      }
    }
    return false;
  }

  bool fuse_rows(OpId oi);
  bool fuse_one(OpId oi);
  bool emit_fused(OpId oi, const KernelSite& site, GlmFamily family,
                  const GlmLayout& layout,
                  const std::vector<int32_t>& glm_idata, uint8_t glm_variant,
                  ValueId X, ValueId beta, ValueId y_val, ValueId aux_val,
                  const IrPeel& P, bool may_throw, int extra_flags,
                  const std::vector<OpId>& dead_ops);

  ir::Module& m_;
  const uint32_t fn_;
  const FuseGlmOptions& opt_;
  std::vector<OpId> def_;
  std::vector<RegionId> val_region_, op_region_, region_parent_;
  std::vector<uint32_t> uses_;
  std::vector<OpId> order_;
  int lifted_ = 0;
};

// Removes op `oi` from region `r`, or replaces it by `with`.
void splice(ir::Module& m, RegionId r, OpId oi, const std::vector<OpId>& with) {
  std::vector<OpId>& ops = m.region(r).ops;
  const auto it = std::find(ops.begin(), ops.end(), oi);
  if (it == ops.end()) throw std::logic_error("fused GLM: op not in region");
  const auto at = ops.erase(it);
  ops.insert(at, with.begin(), with.end());
}

bool IrGlmFuser::fuse_one(OpId oi) {
  const ir::Op glm = m_.op(oi);
  if (glm.kind != OpKind::CallKernel ||
      (KernelCall)glm.sub != KernelCall::Forward || glm.n_out != 1 ||
      glm.n_regions != 0)
    return false;
  const KernelSite& site = m_.sites[glm.aux];
  if (site.udata != nullptr || site.unit_seed || site.stateful ||
      len(m_.out(glm, 0)) != 1)
    return false;
  const DensityMode mode = DensityMode::of(site.variant);
  if (mode.elementwise) return false;

  GlmFamily family;
  if (!family_of(site.opcode, &family)) {
    // Lift vectorized bernoulli_logit_lpmf over an additive linear predictor
    // containing one OP_MATVEC(X, beta) into OP_FUSED_GLM_GATHER so offset and
    // unit-weight Bernoulli GLMs stay fused.
    //
    // Guard against replacing native inline block loops + small-GEMV where the
    // fused kernel call overhead loses: small Bernoulli models stay unfused,
    // and normal_lpdf is never lifted (its inline block loops beat the fused
    // kernel across small and medium shapes).
    constexpr int64_t kMinLiftBernoulliRows = 128;
    if (site.opcode != OP_BERNOULLI_LOGIT_LPMF || glm.n_in != 1 ||
        !mode.is_active(0))
      return false;
    family = GlmFamily::BernoulliLogit;
    const ValueId eta = m_.in(glm, 0);
    const ValueId y_val, aux_val;
    const int64_t N = len(eta);
    if (m_.type(eta).elem != Elem::F64 || N < kMinLiftBernoulliRows ||
        site.idata.size() != (size_t)N)
      return false;
    ValueId X, beta, mv_out;
    OpId mv_op;
    int64_t K = 0;
    bool mv_may_throw = false;
    bool eta_a_first = false;
    std::vector<ValueId> rest;
    std::vector<OpId> dead_ops;
    if (!match_matvec_in_sum(op_region_[oi.v], eta, N, &X, &beta, &K, &mv_out,
                             &mv_op, &mv_may_throw, &rest, &eta_a_first,
                             &dead_ops))
      return false;
    if (!finite_if_data(X) || !finite_if_data(beta)) return false;

    IrPeel P;
    bool alpha_var = false;
    if (rest.empty()) {
      P.base_const = 0.0;
    } else if (rest.size() == 1) {
      const ValueId t = rest[0];
      if (m_.type(t).elem != Elem::F64 || (len(t) != 1 && len(t) != N))
        return false;
      alpha_var = m_.type(t).has(ir::kStaticVar);
      if (!peel_loop(t, N, &P) && !peel_vector(t, N, &P)) {
        P = IrPeel{};
        P.base = t;
      }
      peel_scalar_add(N, &P);
      if ((P.base.v != ir::kNone && !finite_if_data(P.base)) ||
          (P.a.v != ir::kNone && !finite_if_data(P.a)))
        return false;
      for (int k = 0; k < P.n_gathers; ++k)
        if (!finite_if_data(P.r[k]) ||
            (P.Z[k].v != ir::kNone && !finite_if_data(P.Z[k])))
          return false;
    } else {
      const ValueId t0 = rest[0], t1 = rest[1];
      if (m_.type(t0).elem != Elem::F64 || m_.type(t1).elem != Elem::F64)
        return false;
      if (!finite_if_data(t0) || !finite_if_data(t1)) return false;
      const int64_t l0 = len(t0), l1 = len(t1);
      if (l0 == N && l1 == 1) {
        P.base = t0;
        P.a = t1;
      } else if (l1 == N && l0 == 1) {
        P.base = t1;
        P.a = t0;
      } else if (l0 == 1 && l1 == 1) {
        if (const double* c0 = const_values(t0)) {
          P.base_const = *c0;
          P.a = t1;
        } else if (const double* c1 = const_values(t1)) {
          P.base_const = *c1;
          P.a = t0;
        } else {
          return false;
        }
      } else {
        return false;
      }
      alpha_var =
          m_.type(t0).has(ir::kStaticVar) || m_.type(t1).has(ir::kStaticVar);
    }
    const bool x_var = m_.type(X).has(ir::kStaticVar);
    const bool b_var = m_.type(beta).has(ir::kStaticVar);
    if (!x_var && !alpha_var && !b_var) return false;
    const uint8_t mask = (uint8_t)((x_var ? 1u : 0u) | (alpha_var ? 2u : 0u) |
                                   (b_var ? 4u : 0u));
    std::vector<int32_t> glm_idata = site.idata;
    append_glm_layout(glm_idata, (int)N, (int)K, 0);
    GlmLayout layout;
    try {
      layout = glm_layout(glm_idata.data(), (int64_t)glm_idata.size());
    } catch (...) {
      return false;
    }
    dead_ops.push_back(mv_op);
    const uint8_t glm_variant = DensityMode{mask, false, mode.propto}.byte();
    const int extra_flags =
        kFusedGlmSourceSemantics | (eta_a_first ? kFusedGlmEtaPlusAFirst : 0);
    if (!emit_fused(oi, site, family, layout, glm_idata, glm_variant, X, beta,
                    y_val, aux_val, P, site.may_throw || mv_may_throw,
                    extra_flags, dead_ops))
      return false;
    ++lifted_;
    return true;
  }

  const GlmArgs A = glm_args(family);
  if (glm.n_in != A.n_in) return false;
  GlmLayout layout;
  try {
    layout = glm_layout(site.idata.data(), (int64_t)site.idata.size());
  } catch (...) {
    return false;
  }
  const int64_t N = layout.rows, K = layout.cols;
  const ValueId X = m_.in(glm, A.x), alpha = m_.in(glm, A.alpha),
                beta = m_.in(glm, A.beta);
  if (N <= 0 || K <= 0 || layout.row_vector_design() || len(X) != N * K ||
      len(beta) != K)
    return false;
  if (family == GlmFamily::NormalId) {
    if (layout.n_outcomes != 0 || len(m_.in(glm, A.y)) != N) return false;
  } else if (layout.scalar_outcome(0) || layout.n_outcomes != N) {
    return false;
  }
  if (len(alpha) != 1 && len(alpha) != N) return false;
  if (A.aux >= 0 && len(m_.in(glm, A.aux)) != 1 && len(m_.in(glm, A.aux)) != N)
    return false;
  for (int k = 0; k < glm.n_in; ++k)
    if (m_.type(m_.in(glm, k)).elem != Elem::F64) return false;
  // A large normal_id_glm dispatches to BLAS inside the direct kernel; keep it
  // there rather than fusing.
  if (family == GlmFamily::NormalId &&
      dense_blas::prefers_direct_normal_glm(
          N, K, mode.is_active(0), mode.is_active(1), mode.is_active(3)))
    return false;

  IrPeel P;
  if (!peel_loop(alpha, N, &P) && !peel_vector(alpha, N, &P)) {
    P = IrPeel{};
    P.base = alpha;
  }
  peel_scalar_add(N, &P);

  const ValueId y_val = A.y >= 0 ? m_.in(glm, A.y) : ValueId{};
  const ValueId aux_val = A.aux >= 0 ? m_.in(glm, A.aux) : ValueId{};
  return emit_fused(oi, site, family, layout, site.idata, site.variant, X, beta,
                    y_val, aux_val, P, site.may_throw, 0, {});
}

bool IrGlmFuser::emit_fused(OpId oi, const KernelSite& site, GlmFamily family,
                            const GlmLayout& layout,
                            const std::vector<int32_t>& glm_idata,
                            uint8_t glm_variant, ValueId X, ValueId beta,
                            ValueId y_val, ValueId aux_val, const IrPeel& P,
                            bool may_throw, int extra_flags,
                            const std::vector<OpId>& dead_ops) {
  (void)site;
  const ir::Op glm = m_.op(oi);
  const int64_t N = layout.rows, K = layout.cols;

  // The kernel form: OP_FUSED_GLM_GATHER with its idata layout.
  ValueId role[kFusedGlmRoles];
  if (y_val.v != ir::kNone) role[kRoleY] = y_val;
  if (aux_val.v != ir::kNone) role[kRoleAux] = aux_val;
  if (P.a.v != ir::kNone) role[kRoleA] = P.a;
  for (int k = 0; k < P.n_gathers; ++k) {
    role[k ? kRoleR2 : kRoleR1] = P.r[k];
    role[k ? kRoleZ2 : kRoleZ1] = P.Z[k];
  }
  std::vector<int> present;
  for (int r = 0; r < kFusedGlmRoles; ++r)
    if (role[r].v != ir::kNone) present.push_back(r);
  int role_input[kFusedGlmRoles];
  int64_t role_offset[kFusedGlmRoles] = {};
  std::fill(role_input, role_input + kFusedGlmRoles, -1);
  // A value that only data defines (an Arg or a Const) has no adjoint.
  const auto is_data_value = [&](ValueId v) {
    const OpId d = def(v);
    return d.valid() &&
           (m_.op(d).kind == OpKind::Arg || m_.op(d).kind == OpKind::Const);
  };
  const RegionId tmp{(uint32_t)m_.regions.size()};
  m_.regions.emplace_back();
  Builder b(m_);
  b.set_region(tmp);
  const ValueId base_val =
      P.base_const
          ? (P.base.v == ir::kNone ? b.constant(*P.base_const)
                                   : b.constant_vec(std::vector<double>(
                                         (size_t)N, *P.base_const)))
          : P.base;
  std::vector<ValueId> ins{X, beta, base_val};
  if (present.size() <= 3) {
    for (int r : present) {
      role_input[r] = (int)ins.size();
      ins.push_back(role[r]);
    }
  } else {
    // Three inputs for more roles: some share a packed input. A pack that
    // holds a parameter gets an adjoint as a whole, so the backward would
    // form the adjoint of every data role in it too (for a vector Z, a pass
    // over the rows). Data (an Arg or a Const) and other roles therefore go
    // into separate packs; within that, the longest roles stay direct.
    const auto is_data = [&](int r) { return is_data_value(role[r]); };
    std::vector<int> by_len = present;
    std::stable_sort(by_len.begin(), by_len.end(),
                     [&](int x, int y) { return len(role[x]) > len(role[y]); });
    // pack[r]: 0 direct, 1 the parameters' pack, 2 the data pack.
    std::vector<int> pack(kFusedGlmRoles, 0);
    int n_data = 0, n_other = 0;
    for (int r : present) (is_data(r) ? n_data : n_other)++;
    if (n_other >= 1 && n_data >= 1) {
      // One input for the other roles (direct when alone); the data roles
      // take the rest, the longest direct, the others packed.
      int direct_data = n_data <= 2 ? n_data : 1;
      for (int r : by_len) {
        if (!is_data(r)) {
          pack[(size_t)r] = n_other == 1 ? 0 : 1;
        } else if (direct_data > 0) {
          --direct_data;
        } else {
          pack[(size_t)r] = 2;
        }
      }
    } else {
      // All data or all parameters: the two longest direct, as before.
      for (size_t i = 2; i < by_len.size(); ++i) pack[(size_t)by_len[i]] = 1;
    }
    for (int r : present)
      if (pack[(size_t)r] == 0) {
        role_input[r] = (int)ins.size();
        ins.push_back(role[r]);
      }
    for (int which = 1; which <= 2; ++which) {
      std::vector<ValueId> parts;
      int64_t at = 0;
      for (int r : present) {
        if (pack[(size_t)r] != which) continue;
        role_offset[r] = at;
        role_input[r] = (int)ins.size();
        parts.push_back(role[r]);
        at += len(role[r]);
      }
      if (parts.size() == 1) {
        ins.push_back(parts[0]);
      } else if (!parts.empty()) {
        ins.push_back(b.concat(parts));
      }
    }
  }
  std::vector<int32_t> idata;
  for (int k = 0; k < P.n_gathers; ++k)
    idata.insert(idata.end(), P.J[k].begin(), P.J[k].end());
  idata.insert(idata.end(), glm_idata.begin(), glm_idata.end());
  idata.push_back(static_cast<int>(family));
  idata.push_back(P.n_gathers);
  int flags = extra_flags | (P.grouped ? kFusedGlmGroupedTerms : 0);
  for (int k = 0; k < P.n_gathers; ++k)
    flags |= fused_glm_sorted_flag(P.J[k].data(), (int64_t)P.J[k].size(),
                                   k ? kFusedGlmSortedJ2 : kFusedGlmSortedJ1);
  if (P.base_const || is_data_value(P.base)) flags |= kFusedGlmBaseData;
  flags |= fused_glm_outcome_flag(family, layout.outcomes, N);
  for (int k = 0; k < P.n_gathers; ++k)
    if (role[k ? kRoleZ2 : kRoleZ1].v != ir::kNone &&
        is_data_value(role[k ? kRoleZ2 : kRoleZ1]))
      flags |= k ? kFusedGlmZ2Data : kFusedGlmZ1Data;
  const size_t flags_at = idata.size();
  idata.push_back(flags);
  idata.push_back(static_cast<int>(glm_idata.size()));
  idata.push_back(glm_variant);
  for (int r = 0; r < kFusedGlmRoles; ++r) {
    idata.push_back(role_input[r]);
    idata.push_back(static_cast<int>(role_offset[r]));
    idata.push_back(role[r].v != ir::kNone ? static_cast<int>(len(role[r]))
                                           : 0);
  }
  // Whether the call is large enough to cut into row chunks is known now,
  // from its shapes, so a small call never plans per gradient.
  if (const Kernel* k = find_kernel(OP_FUSED_GLM_GATHER); k && k->row_cost) {
    const RowCost cost =
        k->row_cost(idata.data(), (int64_t)idata.size(), nullptr, 0);
    if (row_plan(cost).chunks > 1) {
      flags |= kFusedGlmRowPlan;
      idata[flags_at] = flags;
    }
  }
  std::shared_ptr<FusedGlmOutcomeData> outcome_data;
  if (family == GlmFamily::PoissonLog || family == GlmFamily::NegBinomial2Log)
    outcome_data = std::make_shared<FusedGlmOutcomeData>(
        fused_glm_outcome_data(family, layout.outcomes, N));
  else
    outcome_data = std::make_shared<FusedGlmOutcomeData>();
  for (int k = 0; k < P.n_gathers && k < 2; ++k) {
    const int sorted_bit = k ? kFusedGlmSortedJ2 : kFusedGlmSortedJ1;
    const int64_t G = len(P.r[k]);
    if ((flags & sorted_bit) != 0 || P.Z[k].v != ir::kNone ||
        N <= kPlainSumMax * G || G <= 0 || G > kScatterLaneSlotsMax)
      continue;
    FusedGlmGroupIndex gi = build_fused_glm_group_index(P.J[k].data(), N, G);
    if (!gi.offsets.empty()) outcome_data->groups[k] = std::move(gi);
  }
  populate_fused_glm_decoded(*outcome_data, idata.data(),
                             static_cast<int64_t>(idata.size()));
  std::shared_ptr<const void> udata = outcome_data;
  std::vector<int64_t> in_len;
  for (ValueId v : ins) in_len.push_back(len(v));
  KernelSite fused;
  if (!bind_kernel_site(OP_FUSED_GLM_GATHER, 0, in_len, 1, std::move(idata),
                        std::move(udata), &fused)) {
    m_.region(tmp).ops.clear();
    return false;
  }
  fused.may_throw = may_throw;
  const uint32_t s = b.add_site(std::move(fused));
  b.emit(OpKind::CallKernel, (uint16_t)KernelCall::Forward, ins,
         {m_.out(glm, 0)}, s, glm.law, glm.flags);
  // The scratch region stays, empty: regions made after it may follow.
  std::vector<OpId> with = std::move(m_.region(tmp).ops);
  m_.region(tmp).ops.clear();
  splice(m_, op_region_[oi.v], oi, with);
  if (P.loop.valid()) splice(m_, op_region_[P.loop.v], P.loop, {});
  // The add that `a` was peeled from has no reader left. Adding a scalar to
  // a vector of fixed length cannot throw, so dead code removal may drop
  // it, as it drops the rest of the old alpha.
  if (P.base_op.valid()) m_.clear_op_flags(P.base_op, ir::kMayThrow);
  for (OpId dop : dead_ops) m_.clear_op_flags(dop, ir::kMayThrow);
  if (opt_.diagnostics)
    ::stanli::emit_diagnosticf(
        "[fused_glm] stanlir kernel family=%s gathers=%d N=%lld "
        "K=%lld flags=%d inputs=%d",
        glm_family_name(family), P.n_gathers, static_cast<long long>(N),
        static_cast<long long>(K), flags, (int)ins.size());
  return true;
}

// pass_fuse_categorical_glm's rewrite of the rows call `oi`.
bool IrGlmFuser::fuse_rows(OpId oi) {
  const ir::Op cat = m_.op(oi);
  if (cat.kind != OpKind::CallKernel ||
      (KernelCall)cat.sub != KernelCall::Forward || cat.n_in != 2 ||
      cat.n_out != 1)
    return false;
  const KernelSite& site = m_.sites[cat.aux];
  // A copy: adding sites below may move m_.sites.
  const uint8_t variant = site.variant;
  constexpr uint8_t rows_form =
      kCategoricalScalarOutcome | kCategoricalRows | kCategoricalArgAutodiff;
  if ((variant & rows_form) != rows_form || site.udata || site.stateful)
    return false;
  // A rows call that returns each row's term (vectorize_loops') leaves the
  // TargetAdd to add the terms one at a time, as the loop did. Its GLMs then
  // return each row's term too (DensityMode::elementwise): one sum per group
  // would overflow where the loop does not, as 33 terms of -6e306 after a
  // target of 1.7e308 do. Each term is a log probability, at most 0, so the
  // groups' order of the rows cannot overflow where the loop's does not.
  const bool per_row = site.out_len != 1;
  // The rows call goes only to a TargetAdd, which the GLMs' TargetAdds
  // replace.
  const ValueId lp = m_.out(cat, 0);
  OpId ta;
  for (OpId r : m_.region(op_region_[oi.v]).ops) {
    const ir::Op ro = m_.op(r);
    if (ro.kind == OpKind::TargetAdd && m_.in(ro, 0) == lp) ta = r;
  }
  if (uses_[lp.v] != 1 || !ta.valid()) return false;
  const ValueId ys = m_.in(cat, 0);
  const int64_t n = len(ys), w = n ? len(m_.in(cat, 1)) / n : 0;
  const double* yp = const_values(ys);
  if (!yp || w < 2 || n * w != len(m_.in(cat, 1))) return false;
  // A copy: adding constants below may move m_.pool.
  const std::vector<double> y(yp, yp + n);
  for (double o : y)
    if (!(o >= 1 && o <= (double)w) || o != std::trunc(o)) return false;
  ValueId z = m_.in(cat, 1);
  if (!(variant & kCategoricalLogit)) z = grouped_input(z, OP_SOFTMAX, n, w);
  const ValueId c = z.valid() ? grouped_input(z, OP_CUMSUM, n, w) : z;
  if (!c.valid()) return false;
  // Row r of c: 0, then d[e] = Q[q(r)] - V[t(r, j)] for one Sub d.
  ValueId d, Q, V;
  std::vector<Row> rows((size_t)n);
  for (int64_t r = 0; r < n; ++r) {
    ValueId leaf;
    int64_t at;
    const double* zero = nullptr;
    if (!trace(c, r * w, &leaf, &at, true) || !(zero = const_values(leaf)) ||
        zero[at] != 0.0)
      return false;
    for (int64_t j = 1; j < w; ++j) {
      if (!trace(c, r * w + j, &leaf, &at, true)) return false;
      if (!d.valid()) {
        d = leaf;
        const std::optional<ir::Op> sub = op_of(d);
        if (!sub || sub->kind != OpKind::Binary ||
            (BinaryOp)sub->sub != BinaryOp::Sub || sub->n_in != 2)
          return false;
      }
      ValueId q, v;
      int64_t qa, va;
      const ir::Op sub = *op_of(d);
      // A scalar operand of the Sub broadcasts.
      const ValueId a = m_.in(sub, 0), s = m_.in(sub, 1);
      if (leaf != d || !trace(a, len(a) == 1 ? 0 : at, &q, &qa) ||
          !trace(s, len(s) == 1 ? 0 : at, &v, &va) || (Q.valid() && q != Q) ||
          (V.valid() && v != V) || (j > 1 && qa != rows[(size_t)r].q))
        return false;
      Q = q;
      V = v;
      rows[(size_t)r].q = qa;
      rows[(size_t)r].t.push_back(va);
    }
  }
  if (m_.type(Q).elem != Elem::F64 || m_.type(V).elem != Elem::F64 ||
      !finite_if_data(Q) || !finite_if_data(V))
    return false;
  // The rows that share their thresholds, in the order of their first row.
  std::map<std::vector<int64_t>, size_t> group_of;
  std::vector<std::vector<int64_t>> groups;
  for (int64_t r = 0; r < n; ++r) {
    const auto it = group_of.emplace(rows[(size_t)r].t, groups.size());
    if (it.second) groups.emplace_back();
    groups[it.first->second].push_back(r);
  }
  const RegionId at_cat{(uint32_t)m_.regions.size()};
  m_.regions.emplace_back();
  const RegionId at_ta{(uint32_t)m_.regions.size()};
  m_.regions.emplace_back();
  Builder b(m_);
  const auto give_up = [&] {
    m_.region(at_cat).ops.clear();
    m_.region(at_ta).ops.clear();
    return false;
  };
  const ir::Op q_def = op_of(Q).value_or(ir::Op{});
  const bool product = q_def.n_in == 2 && q_def.kind == OpKind::Binary &&
                       (BinaryOp)q_def.sub == BinaryOp::Mul;
  std::vector<double> steps((size_t)w);
  for (int64_t j = 0; j < w; ++j) steps[(size_t)j] = (double)j;
  b.set_region(at_cat);
  const ValueId zero = b.constant_vec({0.0}), step = b.constant_vec(steps);
  for (const std::vector<int64_t>& g : groups) {
    b.set_region(at_cat);
    // x and beta: q's rows and [0, 1, ..., m], or, when q is a product with
    // one factor equal in every row of the group, the other factor's rows
    // and that factor times [0, 1, ..., m].
    Elems x, slope;
    if (product) {
      Elems f[2];
      bool one[2], same[2];
      for (int k = 0; k < 2; ++k) {
        one[k] = trace_rows(m_.in(q_def, k), rows, g, &f[k]);
        same[k] = one[k];
        for (int64_t a : f[k].at) same[k] = same[k] && a == f[k].at[0];
        // Data that is not finite: the categorical call raises its error.
        if (one[k] && !finite_if_data(f[k].v)) return give_up();
      }
      for (int k = 0; k < 2; ++k)
        if (same[k] && one[1 - k] && !same[1 - k] &&
            m_.type(f[k].v).rank <= 1) {
          slope = f[k];
          x = f[1 - k];
        }
    }
    if (!x.v.valid()) {
      x = Elems{Q, {}};
      for (int64_t r : g) x.at.push_back(rows[(size_t)r].q);
    }
    const ValueId xs = gather(b, x);
    const ValueId thresholds = gather(b, Elems{V, rows[(size_t)g[0]].t});
    KernelSite cs;
    if (!bind_kernel_site(OP_CUMSUM, 0, {w}, w, {}, nullptr, &cs))
      return give_up();
    cs.adjoint_mask = m_.type(thresholds).has(ir::kStaticVar) ? 1 : 0;
    cs.may_throw = false;
    const ValueId sums =
        b.call_kernel(b.add_site(std::move(cs)), {b.concat({zero, thresholds})},
                      {Type::vec((int32_t)w)})[0];
    const ValueId alpha = b.unary(UnaryOp::Neg, sums);
    ValueId beta = step;
    if (slope.v.valid())
      beta = b.binary(BinaryOp::Mul, gather(b, slope, true), beta);
    const ValueId ins[3] = {xs, alpha, beta};
    uint8_t mask = 0;
    for (int k = 0; k < 3; ++k)
      if (m_.type(ins[k]).has(ir::kStaticVar)) mask |= (uint8_t)(1u << k);
    std::vector<int32_t> idata;
    for (int64_t r : g) idata.push_back((int32_t)y[(size_t)r]);
    idata.insert(idata.end(), {(int32_t)g.size(), 1, 0});
    KernelSite glm;
    if (!bind_kernel_site(
            OP_CATEGORICAL_LOGIT_GLM_LPMF,
            DensityMode{mask, per_row, (variant & kCategoricalPropto) != 0}
                .byte(),
            {(int64_t)g.size(), w, w}, per_row ? (int64_t)g.size() : 1,
            std::move(idata), nullptr, &glm))
      return give_up();
    glm.adjoint_mask = mask;
    const ValueId term = b.call_kernel(
        b.add_site(std::move(glm)), {xs, alpha, beta},
        {per_row ? Type::vec((int32_t)g.size()) : Type::scalar()})[0];
    b.set_region(at_ta);
    b.emit(OpKind::TargetAdd, 0, {term}, {}, 0, 0, m_.op(ta).flags);
  }
  // The scratch regions stay, empty: regions made after them may follow.
  std::vector<OpId> with_cat = std::move(m_.region(at_cat).ops),
                    with_ta = std::move(m_.region(at_ta).ops);
  m_.region(at_cat).ops.clear();
  m_.region(at_ta).ops.clear();
  splice(m_, op_region_[ta.v], ta, with_ta);
  splice(m_, op_region_[oi.v], oi, with_cat);
  return true;
}

}  // namespace

int pass_fuse_glm_gather(ir::Module& m, uint32_t fn_idx,
                         const FuseGlmOptions& options) {
  if (!options.enabled || fn_idx >= m.functions.size()) return 0;
  if (ir::is_post_ad_role(m.functions[fn_idx].role)) return 0;
  return IrGlmFuser(m, fn_idx, options).run();
}

int pass_fuse_categorical_glm(ir::Module& m, uint32_t fn_idx) {
  if (fn_idx >= m.functions.size()) return 0;
  const ir::FunctionRole role = m.functions[fn_idx].role;
  if (ir::is_post_ad_role(role) || role == ir::FunctionRole::Callback) return 0;
  // Only the batching passes make rows calls.
  if (std::none_of(m.sites.begin(), m.sites.end(), [](const ir::KernelSite& s) {
        return s.opcode == OP_CATEGORICAL && (s.variant & kCategoricalRows);
      }))
    return 0;
  static const FuseGlmOptions kRows;
  const int n = IrGlmFuser(m, fn_idx, kRows).run(true);
  if (!n) return 0;
  ir::pass_dce_and_cleanup(m, fn_idx);
  // The rows have no reader left, but every value keeps storage and every
  // constant keeps room in the pool (compact_pool's block for the constants
  // that no body reaches) whether read or not: a value that only unreached
  // ops define keeps one element.
  std::vector<uint8_t> reached(m.num_ops(), 0), live(m.types.size(), 0);
  std::function<void(RegionId)> mark = [&](RegionId r) {
    for (ir::ValueId a : m.region(r).args) live[a.v] = 1;
    for (OpId oi : m.region(r).ops) {
      const ir::Op op = m.op(oi);
      reached[oi.v] = 1;
      for (int k = 0; k < op.n_in; ++k) live[m.in(op, k).v] = 1;
      for (int k = 0; k < op.n_out; ++k) live[m.out(op, k).v] = 1;
      for (int k = 0; k < op.n_regions; ++k) mark(op.region_id(k));
    }
  };
  for (const ir::Function& f : m.functions) {
    if (f.body.valid()) mark(f.body);
    for (ir::ValueId v : f.params) live[v.v] = 1;
    for (ir::ValueId v : f.results) live[v.v] = 1;
  }
  for (uint32_t oi = 0; oi < (uint32_t)m.num_ops(); ++oi) {
    if (reached[oi]) continue;
    const ir::Op op = m.op(OpId{oi});
    for (int k = 0; k < op.n_out; ++k)
      if (!live[m.out(op, k).v]) {
        ir::Type& t = m.types[m.out(op, k).v];
        t = ir::Type::scalar(t.elem);
      }
  }
  return n;
}

}  // namespace stanli
