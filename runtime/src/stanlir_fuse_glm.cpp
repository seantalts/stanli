// fuse_glm_gather, the StanLIR form of a fused GLM site, and the StanLIR
// loop vectorizer (stanli/stanlir_fuse_glm.hpp).
#include <stanli/debug_switch.hpp>
#include <stanli/dense_blas.hpp>
#include <stanli/density_layout.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir_fuse_glm.hpp>

#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/lgamma.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace stanli {

FusedGlmOutcomeData fused_glm_outcome_data(GlmFamily f, const int* y,
                                           int64_t N) {
  FusedGlmOutcomeData out;
  // Stan Math's sum(lgamma(y + 1)): an expression without packet access,
  // which Eigen adds row by row.
  for (int64_t n = 0; n < N; ++n) {
    const double v = stan::math::lgamma(y[n] + 1.0);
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
      (h[2] & ~kFusedGlmGroupedTerms) != 0 || h[3] < kGlmHeader || h[4] < 0 ||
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
// The graph pass

namespace {

bool env_on(const char* v) { return v && v[0] != '\0' && v[0] != '0'; }

// A plain op of a chain: one output, no second output, no dynamic lengths,
// no CSE sharing.
bool plain(const Op& op) {
  return op.out >= 0 && op.out2 < 0 && op.dyn_lengths == 0 &&
         op.primal_source < 0;
}

struct Counts {
  std::vector<int> uses, writes, writer;
};

Counts count(const Graph& g, const std::vector<int>& roots) {
  Counts c;
  c.uses.assign(g.slots.size(), 0);
  c.writes.assign(g.slots.size(), 0);
  c.writer.assign(g.slots.size(), -1);
  for (size_t i = 0; i < g.ops.size(); ++i) {
    const Op& op = g.ops[i];
    for (int k = 0; k < op.n_in; ++k)
      if (op.in[k] >= 0) ++c.uses[(size_t)op.in[k]];
    // An op that shares another slot's primal reads it too.
    if (op.primal_source >= 0 && op.primal_source != op.out)
      ++c.uses[(size_t)op.primal_source];
    if (op.out >= 0) {
      ++c.writes[(size_t)op.out];
      c.writer[(size_t)op.out] = static_cast<int>(i);
    }
    if (op.out2 >= 0) {
      ++c.writes[(size_t)op.out2];
      c.writer[(size_t)op.out2] = -2;  // never a chain intermediate
    }
  }
  // Roots and the result are read from outside the ops.
  for (int r : roots)
    if (r >= 0) ++c.uses[(size_t)r];
  if (g.result_slot >= 0) ++c.uses[(size_t)g.result_slot];
  return c;
}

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

// One gather term r[J] (* Z) of alpha. An identity term is a vector of
// length N, or a vector of length N times Z, with J = 0, 1, ..., N - 1:
// what is left of r[J] (* Z) after earlier passes remove a gather whose
// index is 1:N (an observation-level effect).
struct Term {
  int r = -1;
  int Z = -1;  // -1: no MUL, scale 1
  const int* J = nullptr;
  bool identity = false;
  std::vector<size_t> ops;
};

// alpha split into base (+ a) and up to two terms, added in one of the
// orders the kernel reproduces:
//   B,  B + T1,  (B + T1) + T2,  B + (T1 + T2),
// with B = base or base + a. ops lists the ADD ops that the split removes;
// each term lists its own.
struct Peel {
  int base = -1, a = -1;
  Term t1, t2;
  int n_terms = 0;
  bool grouped = false;
  std::vector<size_t> ops;

  size_t removed() const { return ops.size() + t1.ops.size() + t2.ops.size(); }
  int identities() const {
    return (n_terms >= 1 && t1.identity) + (n_terms >= 2 && t2.identity);
  }
};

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
    default:
      return {0, 1, 2, -1, -1, 3};
  }
}

class Fuser {
 public:
  Fuser(Graph& g, const std::vector<int>& roots, const FuseGlmOptions& opt)
      : g_(g), opt_(opt), c_(count(g, roots)) {}

  int run();

 private:
  int64_t len(int s) const { return g_.slots[(size_t)s].len; }

  // A slot that only the chain reads: written once by a plain op that sits
  // before `before`, read once, not pinned, not a parameter.
  const Op* private_op(int slot, size_t before) const {
    if (slot < 0 || c_.writes[(size_t)slot] != 1 || c_.uses[(size_t)slot] != 1)
      return nullptr;
    const Slot& s = g_.slots[(size_t)slot];
    if (s.pinned || s.is_param) return nullptr;
    const int w = c_.writer[(size_t)slot];
    if (w < 0 || (size_t)w >= before) return nullptr;
    const Op& op = g_.ops[(size_t)w];
    return plain(op) ? &op : nullptr;
  }
  size_t writer(int slot) const { return (size_t)c_.writer[(size_t)slot]; }

  static bool is_add(const Op* op) {
    return op && op->opcode == OP_ADD && op->variant == 0 && op->n_in == 2 &&
           op->in[0] >= 0 && op->in[1] >= 0;
  }

  bool term_of(int slot, size_t before, int64_t N, Term* t) const;
  std::vector<Term> terms_of(int slot, size_t before, int64_t N) const;
  std::vector<Peel> bases_of(int slot, size_t before, int64_t N) const;
  bool valid(const Peel& p, int64_t N) const;
  Peel best_peel(int alpha, size_t glm_i, int64_t N);
  bool fuse_one(size_t i);

  Graph& g_;
  const FuseGlmOptions& opt_;
  const Counts c_;
  std::vector<char> remove_;
  // Ops to emit just before the fused op at each index.
  std::unordered_map<size_t, std::vector<Op>> pre_;
  // 0, 1, ..., N - 1: the index of identity terms.
  std::vector<int> iota_;
};

bool Fuser::term_of(int slot, size_t before, int64_t N, Term* t) const {
  const Op* op = private_op(slot, before);
  if (!op || len(slot) != N) return false;
  const size_t oi = writer(slot);
  int gathered = -1, z = -1;
  size_t mul_i = (size_t)-1;
  if (op->opcode == OP_GATHER) {
    gathered = slot;
  } else if (op->opcode == OP_MUL && op->variant == 0 && op->n_in == 2) {
    for (int ms = 0; ms < 2 && gathered < 0; ++ms) {
      const Op* gop = private_op(op->in[ms], oi);
      const int zs = op->in[1 - ms];
      if (gop && gop->opcode == OP_GATHER && zs >= 0 &&
          (len(zs) == 1 || len(zs) == N)) {
        gathered = op->in[ms];
        z = zs;
        mul_i = oi;
      }
    }
  }
  if (gathered < 0) return false;
  const size_t gather_i = writer(gathered);
  const Op& gop = g_.ops[gather_i];
  if (gop.variant != 0 || gop.n_in != 1 || gop.in[0] < 0 || gop.n_idata != N ||
      len(gathered) != N || gop.idata == nullptr)
    return false;
  const int64_t n_groups = len(gop.in[0]);
  if (n_groups <= 0) return false;
  for (int64_t n = 0; n < N; ++n)
    if (gop.idata[n] < 0 || gop.idata[n] >= n_groups) return false;
  t->r = gop.in[0];
  t->Z = z;
  t->J = gop.idata;
  t->ops = {gather_i};
  if (mul_i != (size_t)-1) t->ops.push_back(mul_i);
  return true;
}

// Every way to read slot as one term: a gather term, or an identity term
// (a vector of length N, as a whole or as the product that writes it).
std::vector<Term> Fuser::terms_of(int slot, size_t before, int64_t N) const {
  std::vector<Term> out;
  if (slot < 0 || len(slot) != N) return out;
  Term t;
  if (term_of(slot, before, N, &t)) {
    out.push_back(std::move(t));
    return out;
  }
  const auto identity = [&](int r, int Z, std::vector<size_t> ops) {
    Term u;
    u.r = r;
    u.Z = Z;
    u.J = iota_.data();
    u.identity = true;
    u.ops = std::move(ops);
    out.push_back(std::move(u));
  };
  const Op* op = private_op(slot, before);
  if (op && op->opcode == OP_MUL && op->variant == 0 && op->n_in == 2 &&
      op->in[0] >= 0 && op->in[1] >= 0) {
    for (int side = 0; side < 2; ++side) {
      const int r = op->in[side], z = op->in[1 - side];
      if (len(r) == N && (len(z) == 1 || len(z) == N)) {
        identity(r, z, {writer(slot)});
        break;
      }
    }
  }
  identity(slot, -1, {});
  return out;
}

// Every way to read slot as B: base alone, or base + a with base a vector
// and a a scalar.
std::vector<Peel> Fuser::bases_of(int slot, size_t before, int64_t N) const {
  std::vector<Peel> out;
  if (slot < 0) return out;
  const Op* op = private_op(slot, before);
  if (is_add(op) && len(slot) == N) {
    for (int side = 0; side < 2; ++side) {
      const int vec = op->in[side], sc = op->in[1 - side];
      if (len(vec) == N && len(sc) == 1) {
        Peel p;
        p.base = vec;
        p.a = sc;
        p.ops = {writer(slot)};
        out.push_back(std::move(p));
        break;
      }
    }
  }
  Peel p;
  p.base = slot;
  out.push_back(std::move(p));
  return out;
}

bool Fuser::valid(const Peel& p, int64_t N) const {
  if (len(p.base) != 1 && len(p.base) != N) return false;
  // The fused op reads base, a, r and Z where the GLM sits, later than the
  // ops it replaces did: none of them may be written twice.
  for (int s : {p.base, p.a, p.t1.r, p.t1.Z, p.t2.r, p.t2.Z})
    if (s >= 0 && c_.writes[(size_t)s] > 1) return false;
  return true;
}

// The split of alpha that removes the most ops, and among those the one
// with the fewest identity terms. The ADD ops form a tree; addition
// commutes exactly in floating point, so either operand of an ADD may take
// either role, but the grouping is kept, so the kernel adds alpha in the
// replaced ops' order.
Peel Fuser::best_peel(int alpha, size_t glm_i, int64_t N) {
  Peel best;
  best.base = alpha;
  const auto consider = [&](Peel p) {
    if (!valid(p, N)) return;
    if (p.removed() > best.removed() ||
        (p.removed() == best.removed() && p.identities() < best.identities()))
      best = std::move(p);
  };
  const Op* top = private_op(alpha, glm_i);
  if (!is_add(top) || len(alpha) != N) return best;
  if ((int64_t)iota_.size() != N) {
    iota_.resize((size_t)N);
    for (int64_t n = 0; n < N; ++n) iota_[(size_t)n] = static_cast<int>(n);
  }
  const size_t top_i = writer(alpha);
  for (int side = 0; side < 2; ++side) {
    const int p = top->in[side], q = top->in[1 - side];
    // B + T1.
    for (const Term& tq : terms_of(q, top_i, N))
      for (Peel B : bases_of(p, top_i, N)) {
        B.ops.insert(B.ops.begin(), top_i);
        B.t1 = tq;
        B.n_terms = 1;
        consider(std::move(B));
      }
    // B + (T1 + T2).
    const Op* pair = private_op(q, top_i);
    if (is_add(pair) && len(q) == N) {
      const size_t pair_i = writer(q);
      for (const Term& ta : terms_of(pair->in[0], pair_i, N))
        for (const Term& tb : terms_of(pair->in[1], pair_i, N))
          for (Peel B : bases_of(p, top_i, N)) {
            B.ops.insert(B.ops.begin(), {top_i, pair_i});
            B.t1 = ta;
            B.t2 = tb;
            B.n_terms = 2;
            B.grouped = true;
            consider(std::move(B));
          }
    }
    // (B + T1) + T2.
    const Op* inner = private_op(p, top_i);
    if (is_add(inner) && len(p) == N) {
      const size_t inner_i = writer(p);
      for (const Term& tq : terms_of(q, top_i, N))
        for (int s2 = 0; s2 < 2; ++s2)
          for (const Term& ti : terms_of(inner->in[1 - s2], inner_i, N))
            for (Peel B : bases_of(inner->in[s2], inner_i, N)) {
              B.ops.insert(B.ops.begin(), {top_i, inner_i});
              B.t1 = ti;
              B.t2 = tq;
              B.n_terms = 2;
              consider(std::move(B));
            }
    }
  }
  return best;
}

bool Fuser::fuse_one(size_t i) {
  const Op glm_op = g_.ops[i];
  GlmFamily family;
  if (!family_of(glm_op.opcode, &family)) return false;
  const GlmArgs A = glm_args(family);
  if (glm_op.n_in != A.n_in || !plain(glm_op) || glm_op.idata == nullptr ||
      glm_op.udata != nullptr || glm_op.unit_seed != 0)
    return false;
  for (int k = 0; k < A.n_in; ++k)
    if (glm_op.in[k] < 0) return false;
  const DensityMode mode = density_mode(glm_op);
  if (mode.elementwise || len(glm_op.out) != 1) return false;
  GlmLayout layout;
  try {
    layout = glm_layout(glm_op.idata, glm_op.n_idata);
  } catch (...) {
    return false;
  }
  const int64_t N = layout.rows, K = layout.cols;
  if (N <= 0 || K <= 0 || layout.row_vector_design() ||
      len(glm_op.in[A.x]) != N * K || len(glm_op.in[A.beta]) != K)
    return false;
  if (family == GlmFamily::NormalId) {
    if (layout.n_outcomes != 0 || len(glm_op.in[A.y]) != N) return false;
  } else if (layout.scalar_outcome(0) || layout.n_outcomes != N) {
    return false;
  }
  const int64_t alpha_len = len(glm_op.in[A.alpha]);
  if (alpha_len != 1 && alpha_len != N) return false;
  if (A.aux >= 0 && len(glm_op.in[A.aux]) != 1 && len(glm_op.in[A.aux]) != N)
    return false;
#ifdef STANLI_ACCELERATE
  // A large normal_id_glm goes to the BLAS kernel, which this would take
  // away from it.
  if (family == GlmFamily::NormalId && accelerated_kernels_active() &&
      blas::accelerated_opcode(glm_op, g_.slots.data()) != glm_op.opcode)
    return false;
#endif

  // Peel alpha into base (+ a) and up to two gather terms, in one of three
  // shapes:
  //   B + T1,  B + (T1 + T2),  (B + T1) + T2,
  // with B = base or base + a (base a vector, a a scalar).
  const Peel peel = best_peel(glm_op.in[A.alpha], i, N);
  const int base = peel.base, a = peel.a;
  const Term &t1 = peel.t1, &t2 = peel.t2;
  const int n_gathers = peel.n_terms;
  const bool grouped = peel.grouped;
  std::vector<size_t> chain = peel.ops;
  for (const Term* t : {&t1, &t2})
    chain.insert(chain.end(), t->ops.begin(), t->ops.end());

  // Roles, then direct inputs or a packed one.
  int role_slot[kFusedGlmRoles];
  std::fill(role_slot, role_slot + kFusedGlmRoles, -1);
  if (A.y >= 0) role_slot[kRoleY] = glm_op.in[A.y];
  if (A.aux >= 0) role_slot[kRoleAux] = glm_op.in[A.aux];
  role_slot[kRoleA] = a;
  if (n_gathers >= 1) {
    role_slot[kRoleR1] = t1.r;
    role_slot[kRoleZ1] = t1.Z;
  }
  if (n_gathers >= 2) {
    role_slot[kRoleR2] = t2.r;
    role_slot[kRoleZ2] = t2.Z;
  }
  std::vector<int> present;
  for (int r = 0; r < kFusedGlmRoles; ++r)
    if (role_slot[r] >= 0) present.push_back(r);
  int role_input[kFusedGlmRoles];
  int64_t role_offset[kFusedGlmRoles] = {};
  std::fill(role_input, role_input + kFusedGlmRoles, -1);
  Op fused = glm_op;
  fused.opcode = OP_FUSED_GLM_GATHER;
  fused.variant = 0;
  fused.in[0] = glm_op.in[A.x];
  fused.in[1] = glm_op.in[A.beta];
  fused.in[2] = base;
  fused.n_in = 3;
  for (int k = 3; k < 6; ++k) fused.in[k] = -1;
  std::vector<Op> pre;
  if (present.size() <= 3) {
    for (int r : present) {
      role_input[r] = fused.n_in;
      fused.in[fused.n_in++] = role_slot[r];
    }
  } else {
    // Keep the two longest roles direct and pack the rest, so that the
    // copy per evaluation stays small.
    std::vector<int> by_len = present;
    std::stable_sort(by_len.begin(), by_len.end(), [&](int x, int y) {
      return len(role_slot[x]) > len(role_slot[y]);
    });
    std::vector<char> direct(kFusedGlmRoles, 0);
    direct[(size_t)by_len[0]] = direct[(size_t)by_len[1]] = 1;
    for (int r : present)
      if (direct[(size_t)r]) {
        role_input[r] = fused.n_in;
        fused.in[fused.n_in++] = role_slot[r];
      }
    int packed = -1;
    int64_t at = 0;
    for (int r : present) {
      if (direct[(size_t)r]) continue;
      role_offset[r] = at;
      if (packed < 0) {
        packed = role_slot[r];
      } else {
        const int out = g_.add_slot(len(packed) + len(role_slot[r]), false);
        Op cat;
        cat.opcode = OP_CONCAT2;
        cat.out = out;
        cat.in[0] = packed;
        cat.in[1] = role_slot[r];
        cat.n_in = 2;
        pre.push_back(cat);
        packed = out;
      }
      at += len(role_slot[r]);
    }
    for (int r : present)
      if (!direct[(size_t)r]) role_input[r] = fused.n_in;
    fused.in[fused.n_in++] = packed;
  }

  std::vector<int> idata;
  if (n_gathers >= 1) idata.assign(t1.J, t1.J + N);
  if (n_gathers >= 2) idata.insert(idata.end(), t2.J, t2.J + N);
  idata.insert(idata.end(), glm_op.idata, glm_op.idata + glm_op.n_idata);
  idata.push_back(static_cast<int>(family));
  idata.push_back(n_gathers);
  idata.push_back(grouped ? kFusedGlmGroupedTerms : 0);
  idata.push_back(static_cast<int>(glm_op.n_idata));
  idata.push_back(glm_op.variant);
  for (int r = 0; r < kFusedGlmRoles; ++r) {
    idata.push_back(role_input[r]);
    idata.push_back(static_cast<int>(role_offset[r]));
    idata.push_back(role_slot[r] >= 0 ? static_cast<int>(len(role_slot[r]))
                                      : 0);
  }
  g_.idata_pool.push_back(std::move(idata));
  fused.idata = g_.idata_pool.back().data();
  fused.n_idata = static_cast<int64_t>(g_.idata_pool.back().size());
  // What depends only on the integer outcomes is constant: work it out
  // once here.
  fused.udata = nullptr;
  if (family == GlmFamily::PoissonLog || family == GlmFamily::NegBinomial2Log) {
    auto c = std::make_shared<FusedGlmOutcomeData>(
        fused_glm_outcome_data(family, layout.outcomes, N));
    fused.udata = c.get();
    g_.udata_pool.push_back(std::move(c));
  }
  g_.ops[i] = fused;
  if (!pre.empty()) pre_[i] = std::move(pre);
  for (size_t j : chain) {
    remove_[j] = 1;
    g_.slots[(size_t)g_.ops[j].out].len = 0;
  }
  if (opt_.diagnostics)
    std::fprintf(stderr,
                 "[fused_glm] family=%s gathers=%d N=%lld K=%lld identity=%d\n",
                 glm_family_name(family), n_gathers, static_cast<long long>(N),
                 static_cast<long long>(K), peel.identities());
  return true;
}

int Fuser::run() {
  remove_.assign(g_.ops.size(), 0);
  int fused = 0;
  for (size_t i = 0; i < g_.ops.size(); ++i)
    if (fuse_one(i)) ++fused;
  if (fused) {
    std::vector<Op> kept;
    kept.reserve(g_.ops.size());
    for (size_t i = 0; i < g_.ops.size(); ++i) {
      if (remove_[i]) continue;
      const auto it = pre_.find(i);
      if (it != pre_.end())
        kept.insert(kept.end(), it->second.begin(), it->second.end());
      kept.push_back(g_.ops[i]);
    }
    g_.ops = std::move(kept);
  }
  return fused;
}

}  // namespace

FuseGlmOptions fuse_glm_options_from_env() {
  FuseGlmOptions o;
  // STANLI_STRICT is a mode, not a developer switch: every build reads it.
  if (env_on(std::getenv("STANLI_STRICT"))) o.enabled = false;
  if (env_on(debug_env("STANLI_DISABLE_FUSED_GLM"))) o.enabled = false;
  o.diagnostics = env_on(debug_env("STANLI_FUSED_GLM_DIAG"));
  return o;
}

int fuse_glm_gather(Graph& g, const std::vector<int>& roots,
                    const FuseGlmOptions& options) {
  if (!options.enabled) return 0;
  bool any = false;
  GlmFamily f;
  for (const Op& op : g.ops) any |= family_of(op.opcode, &f);
  if (!any) return 0;
  return Fuser(g, roots, options).run();
}

int fuse_glm_gather(Graph& g, const std::vector<int>& roots) {
  return fuse_glm_gather(g, roots, fuse_glm_options_from_env());
}

// ===========================================================================
// The StanLIR form

namespace {

using ir::BinaryOp;
using ir::Builder;
using ir::CmpOp;
using ir::Elem;
using ir::Type;
using ir::UnaryOp;
using ir::ValueId;

bool has_aux(GlmFamily f) {
  return f == GlmFamily::NormalId || f == GlmFamily::NegBinomial2Log;
}

}  // namespace

FusedGlmModule build_fused_glm_module(const FusedGlmSpec& spec) {
  const int64_t N = spec.N, K = spec.K;
  if (N <= 0 || K <= 0 || spec.n_gathers < 0 || spec.n_gathers > 2)
    throw std::invalid_argument("fused GLM program: bad shape");
  const bool normal = spec.family == GlmFamily::NormalId;
  if (!normal && (int64_t)spec.y_int.size() != N)
    throw std::invalid_argument("fused GLM program: outcome count");
  if (spec.n_gathers >= 1 &&
      ((int64_t)spec.J1.size() != N || spec.n_groups1 <= 0))
    throw std::invalid_argument("fused GLM program: J1");
  if (spec.n_gathers >= 2 &&
      ((int64_t)spec.J2.size() != N || spec.n_groups2 <= 0))
    throw std::invalid_argument("fused GLM program: J2");
  const auto check_groups = [](const std::vector<int>& J, int64_t G) {
    for (int j : J)
      if (j < 0 || j >= G)
        throw std::invalid_argument("fused GLM program: group out of range");
  };
  if (spec.n_gathers >= 1) check_groups(spec.J1, spec.n_groups1);
  if (spec.n_gathers >= 2) check_groups(spec.J2, spec.n_groups2);
  // The outcome checks Stan Math makes before any arithmetic; the values
  // are baked into the program, so they are checked once, here.
  const char* fn = glm_function_name(spec.family);
  for (int y : spec.y_int) {
    if (spec.family == GlmFamily::BernoulliLogit && (y < 0 || y > 1))
      throw std::domain_error(
          std::string(fn) + ": Vector of dependent variables is " +
          std::to_string(y) + ", but must be in the interval [0, 1]");
    if (y < 0)
      throw std::domain_error(std::string(fn) +
                              ": Vector of dependent variables is " +
                              std::to_string(y) + ", but must be nonnegative!");
  }

  FusedGlmModule out;
  out.module = std::make_shared<ir::Module>();
  Builder b(*out.module);
  out.fn = b.begin_function(ir::FunctionRole::LogProb);
  const auto param = [&](const char* name, Type t, bool active) {
    out.ins.push_back({name, t.size(), active, active});
    return b.param(t, active, active);
  };
  const auto vec_or_scalar = [](bool scalar, int64_t n) {
    return scalar ? Type::scalar() : Type::vec((int32_t)n);
  };
  const ValueId X =
      param("X", Type::mat((int32_t)N, (int32_t)K), spec.x_active);
  const ValueId beta = param("beta", Type::vec((int32_t)K), spec.beta_active);
  const ValueId base =
      param("base", vec_or_scalar(spec.scalar_base, N), spec.base_active);
  ValueId a, r1, Z1, r2, Z2, aux, yr;
  if (spec.has_a) a = param("a", Type::scalar(), spec.a_active);
  if (spec.n_gathers >= 1) {
    r1 = param("r1", Type::vec((int32_t)spec.n_groups1), spec.r1_active);
    if (spec.has_Z1)
      Z1 = param("Z1", vec_or_scalar(spec.scalar_Z1, N), spec.Z1_active);
  }
  if (spec.n_gathers >= 2) {
    r2 = param("r2", Type::vec((int32_t)spec.n_groups2), spec.r2_active);
    if (spec.has_Z2)
      Z2 = param("Z2", vec_or_scalar(spec.scalar_Z2, N), spec.Z2_active);
  }
  if (has_aux(spec.family))
    aux = param(normal ? "sigma" : "phi", vec_or_scalar(spec.scalar_aux, N),
                spec.aux_active);
  if (normal) yr = param("y", Type::vec((int32_t)N), spec.y_active);

  const bool alpha_active =
      spec.base_active || (spec.has_a && spec.a_active) ||
      (spec.n_gathers >= 1 &&
       (spec.r1_active || (spec.has_Z1 && spec.Z1_active))) ||
      (spec.n_gathers >= 2 &&
       (spec.r2_active || (spec.has_Z2 && spec.Z2_active)));
  const bool xab = spec.x_active || alpha_active || spec.beta_active;
  const bool propto = spec.propto;
  const bool aux_active = has_aux(spec.family) && spec.aux_active;
  // Stan Math returns 0 when propto drops every term.
  const bool none = propto && !xab && !aux_active && !(normal && spec.y_active);
  if (none) return out;

  // Integer data, baked in.
  std::vector<int32_t> y32(spec.y_int.begin(), spec.y_int.end());
  std::vector<double> yd(spec.y_int.begin(), spec.y_int.end());
  ValueId yv, J1c, J2c;
  if (!normal) yv = b.constant_vec(yd);
  if (spec.n_gathers >= 1)
    J1c = b.constant_ivec(std::vector<int32_t>(spec.J1.begin(), spec.J1.end()));
  if (spec.n_gathers >= 2)
    J2c = b.constant_ivec(std::vector<int32_t>(spec.J2.begin(), spec.J2.end()));
  ValueId signs;
  if (spec.family == GlmFamily::BernoulliLogit) {
    std::vector<double> s(yd.size());
    for (size_t n = 0; n < s.size(); ++n) s[n] = 2.0 * yd[n] - 1.0;
    signs = b.constant_vec(s);
  }
  // Constants that Stan Math adds outside its sums.
  if ((spec.family == GlmFamily::PoissonLog ||
       spec.family == GlmFamily::NegBinomial2Log) &&
      !propto)
    b.target_add(
        b.constant(-fused_glm_outcome_data(spec.family, spec.y_int.data(), N)
                        .lgamma_y_sum));
  if (normal && !propto)
    b.target_add(b.constant(stan::math::NEG_LOG_SQRT_TWO_PI * (double)N));
  // The scale must be positive and finite.
  if (has_aux(spec.family)) {
    const std::string what = normal ? "Scale vector" : "Precision parameter";
    const auto check = [&](ValueId v) {
      const ValueId ok = b.cmp(
          CmpOp::Lt, v, b.constant(std::numeric_limits<double>::infinity()));
      const ValueId pos = b.cmp(CmpOp::Gt, v, b.constant(0.0));
      const ValueId bad =
          b.unary(UnaryOp::Not, b.binary(BinaryOp::And, ok, pos));
      b.if_else(
          bad,
          [&] {
            b.reject(std::string(fn) + ": " + what +
                         " must be positive finite, but is ",
                     {v});
            return std::vector<ValueId>{};
          },
          [&] { return std::vector<ValueId>{}; });
    };
    if (spec.scalar_aux) {
      check(aux);
    } else {
      b.for_loop(b.constant_i32(0), b.constant_i32((int32_t)N - 1), {},
                 [&](ValueId n, const std::vector<ValueId>&) {
                   check(b.extract(aux, {n}));
                   return std::vector<ValueId>{};
                 });
    }
  }

  const auto pick = [&](ValueId v, bool scalar, ValueId n) {
    return scalar ? v : b.extract(v, {n});
  };
  b.for_loop(
      b.constant_i32(0), b.constant_i32((int32_t)N - 1), {},
      [&](ValueId n, const std::vector<ValueId>&) {
        // eta = X[n] * beta, columns in order.
        ValueId eta;
        for (int64_t k = 0; k < K; ++k) {
          const ValueId ck = b.constant_i32((int32_t)k);
          const ValueId term =
              b.binary(BinaryOp::Mul, b.extract(X, {n, ck}),
                       b.extract(beta, {b.constant_i32((int32_t)k)}));
          eta = k == 0 ? term : b.binary(BinaryOp::Add, eta, term);
        }
        // alpha, in the order of the graph's ops.
        ValueId alpha = pick(base, spec.scalar_base, n);
        if (spec.has_a) alpha = b.binary(BinaryOp::Add, alpha, a);
        if (spec.n_gathers >= 1) {
          ValueId t1 = b.extract(r1, {b.extract(J1c, {n})});
          if (spec.has_Z1)
            t1 = b.binary(BinaryOp::Mul, t1, pick(Z1, spec.scalar_Z1, n));
          if (spec.n_gathers == 1) {
            alpha = b.binary(BinaryOp::Add, alpha, t1);
          } else {
            ValueId t2 = b.extract(r2, {b.extract(J2c, {n})});
            if (spec.has_Z2)
              t2 = b.binary(BinaryOp::Mul, t2, pick(Z2, spec.scalar_Z2, n));
            alpha = spec.grouped_terms
                        ? b.binary(BinaryOp::Add, alpha,
                                   b.binary(BinaryOp::Add, t1, t2))
                        : b.binary(BinaryOp::Add,
                                   b.binary(BinaryOp::Add, alpha, t1), t2);
          }
        }
        ValueId lp;
        switch (spec.family) {
          case GlmFamily::BernoulliLogit: {
            // Stan Math's cutoff at |ytheta| = 20. The exponent is clamped
            // below at -20 so that the branch not taken stays finite.
            const ValueId theta = b.binary(BinaryOp::Add, eta, alpha);
            const ValueId yt =
                b.binary(BinaryOp::Mul, b.extract(signs, {n}), theta);
            const ValueId lo = b.cmp(CmpOp::Lt, yt, b.constant(-20.0));
            const ValueId hi = b.cmp(CmpOp::Gt, yt, b.constant(20.0));
            const ValueId clamped = b.select(lo, b.constant(-20.0), yt);
            const ValueId em =
                b.unary(UnaryOp::Exp, b.unary(UnaryOp::Neg, clamped));
            const ValueId mid =
                b.unary(UnaryOp::Neg, b.unary(UnaryOp::Log1p, em));
            lp = b.select(hi, b.unary(UnaryOp::Neg, em), b.select(lo, yt, mid));
            break;
          }
          case GlmFamily::PoissonLog: {
            const ValueId theta = b.binary(BinaryOp::Add, eta, alpha);
            lp = b.binary(BinaryOp::Sub,
                          b.binary(BinaryOp::Mul, b.extract(yv, {n}), theta),
                          b.unary(UnaryOp::Exp, theta));
            break;
          }
          case GlmFamily::NormalId: {
            const ValueId sg = pick(aux, spec.scalar_aux, n);
            const ValueId inv = b.binary(BinaryOp::Div, b.constant(1.0), sg);
            const ValueId ys = b.binary(
                BinaryOp::Mul,
                b.binary(BinaryOp::Sub,
                         b.binary(BinaryOp::Sub, b.extract(yr, {n}), eta),
                         alpha),
                inv);
            lp = b.binary(BinaryOp::Mul, b.constant(-0.5),
                          b.binary(BinaryOp::Mul, ys, ys));
            if (!propto || spec.aux_active)
              lp = b.binary(BinaryOp::Sub, lp, b.unary(UnaryOp::Log, sg));
            break;
          }
          case GlmFamily::NegBinomial2Log: {
            const ValueId theta = b.binary(BinaryOp::Add, eta, alpha);
            const ValueId phi = pick(aux, spec.scalar_aux, n);
            const ValueId log_phi = b.unary(UnaryOp::Log, phi);
            const ValueId lse = b.binary(BinaryOp::LogSumExp, theta, log_phi);
            const ValueId y = b.extract(yv, {n});
            const ValueId yp = b.binary(BinaryOp::Add, y, phi);
            lp = b.unary(UnaryOp::Neg, b.binary(BinaryOp::Mul, yp, lse));
            if (!propto || xab)
              lp = b.binary(BinaryOp::Add, lp,
                            b.binary(BinaryOp::Mul, y, theta));
            if (!propto || spec.aux_active) {
              lp = b.binary(BinaryOp::Add, lp, b.unary(UnaryOp::Lgamma, yp));
              // multiply_log(phi, phi) is phi * log(phi) for phi > 0. Not
              // BinaryOp::MultiplyLog: with one value in both operands the
              // interpreter's pullback keeps only the second partial.
              lp = b.binary(
                  BinaryOp::Add, lp,
                  b.binary(BinaryOp::Sub, b.binary(BinaryOp::Mul, phi, log_phi),
                           b.unary(UnaryOp::Lgamma, phi)));
            }
            break;
          }
        }
        b.target_add(lp);
        return std::vector<ValueId>{};
      });
  return out;
}

std::shared_ptr<ir::StanLirProgram> build_fused_glm_stanlir_program(
    const FusedGlmSpec& spec) {
  FusedGlmModule fm = build_fused_glm_module(spec);
  auto p = std::make_shared<ir::StanLirProgram>();
  p->kind = ir::ProgramKind::Island;
  p->plain_fn = fm.fn;
  p->ad = ir::build_reverse_ad(*fm.module, fm.fn);
  p->ins = std::move(fm.ins);
  p->has_target = true;
  for (const ir::Op& op : fm.module->ops)
    if (op.kind == ir::OpKind::Reject && (op.flags & ir::kEffect))
      p->has_effect = true;
  p->module = std::move(fm.module);
  return p;
}

// ===========================================================================
// Loop vectorization

namespace {

using ir::Module;
using ir::OpKind;
using ir::Region;

class Vectorizer {
 public:
  Vectorizer(Module& m, uint32_t fn) : m_(m), fn_(fn) {}
  VectorizeStats run();

 private:
  struct Loop {
    uint32_t op = ir::kNone;
    int64_t N = 0;
  };
  void index();
  bool const_i32(ValueId v, int64_t* out) const;
  bool const_ivec(ValueId v, std::vector<int64_t>* out) const;
  bool loop_of(uint32_t oi, Loop* loop) const;
  bool eligible(const Loop& loop) const;
  void fuse_in(uint32_t region);
  bool vectorize(uint32_t region, size_t pos, const Loop& loop);
  void walk(uint32_t region);

  Module& m_;
  uint32_t fn_;
  std::vector<uint32_t> def_;  // value -> op index, or kNone
  VectorizeStats stats_;
};

void Vectorizer::index() {
  def_.assign(m_.types.size(), ir::kNone);
  for (uint32_t oi = 0; oi < m_.ops.size(); ++oi) {
    const ir::Op& op = m_.ops[oi];
    for (int k = 0; k < op.n_out; ++k) def_[m_.out(op, k).v] = oi;
  }
}

bool Vectorizer::const_i32(ValueId v, int64_t* out) const {
  if (v.v >= def_.size() || def_[v.v] == ir::kNone) return false;
  const ir::Op& op = m_.ops[def_[v.v]];
  const Type& t = m_.type(v);
  if (op.kind != OpKind::Const || t.elem != Elem::I32 || t.size() != 1)
    return false;
  *out = (int64_t)m_.pool[op.aux];
  return true;
}

bool Vectorizer::const_ivec(ValueId v, std::vector<int64_t>* out) const {
  if (v.v >= def_.size() || def_[v.v] == ir::kNone) return false;
  const ir::Op& op = m_.ops[def_[v.v]];
  const Type& t = m_.type(v);
  if (op.kind != OpKind::Const || t.elem != Elem::I32) return false;
  out->resize((size_t)t.size());
  for (int64_t k = 0; k < t.size(); ++k)
    (*out)[(size_t)k] = (int64_t)m_.pool[op.aux + (size_t)k];
  return true;
}

// A For over the constant range [0, N) that carries nothing.
bool Vectorizer::loop_of(uint32_t oi, Loop* loop) const {
  const ir::Op& op = m_.ops[oi];
  if (op.kind != OpKind::For || op.law != 0 || op.n_regions != 1 ||
      op.n_in != 2 || op.n_out != 0)
    return false;
  int64_t lo, hi;
  if (!const_i32(m_.in(op, 0), &lo) || !const_i32(m_.in(op, 1), &hi) ||
      lo != 0 || hi < 0 || hi >= (int64_t)INT32_MAX - 1)
    return false;
  loop->op = oi;
  loop->N = hi + 1;
  return true;
}

// Whether the body is elementwise in the sense of vectorize_stanlir_loops.
bool Vectorizer::eligible(const Loop& loop) const {
  const ir::Op& fop = m_.ops[loop.op];
  const Region& body = m_.region(fop, 0);
  if (body.args.size() != 1 || body.ops.empty()) return false;
  const ValueId iv = body.args[0];
  const int64_t N = loop.N;
  // 0 invariant, 1 the induction variable, 2 one value per row.
  std::unordered_map<uint32_t, int> kind;
  kind[iv.v] = 1;
  const auto kind_of = [&](ValueId v) {
    const auto it = kind.find(v.v);
    return it == kind.end() ? 0 : it->second;
  };
  for (size_t pos = 0; pos < body.ops.size(); ++pos) {
    const ir::Op& op = m_.ops[body.ops[pos]];
    if (op.kind == OpKind::Yield)
      return pos + 1 == body.ops.size() && op.n_in == 0;
    if (op.n_regions != 0) return false;
    // Every value read is a scalar (invariant or per row).
    for (int k = 0; k < op.n_in; ++k) {
      const ValueId v = m_.in(op, k);
      if (op.kind == OpKind::Extract && k == 0) continue;
      if (m_.type(v).size() != 1) return false;
    }
    int out_kind = 0;
    switch (op.kind) {
      case OpKind::Const:
        if (m_.type(m_.out(op)).size() != 1) return false;
        break;
      case OpKind::Extract: {
        const ValueId x = m_.in(op, 0);
        if (kind_of(x) != 0) return false;
        const Type& t = m_.type(x);
        int per_row = 0;
        for (int k = 1; k < op.n_in; ++k) per_row += kind_of(m_.in(op, k)) != 0;
        if (per_row == 0) break;
        if (op.n_in == 2) {
          const ValueId i0 = m_.in(op, 1);
          if (kind_of(i0) == 1) {
            if (t.rank != 1 || t.size() != N) return false;
          } else {
            // A gather: its index must be a constant vector in range.
            const ir::Op& d = m_.ops[def_[i0.v]];
            if (d.kind != OpKind::Extract || d.n_in != 2 ||
                kind_of(m_.in(d, 1)) != 1)
              return false;
            std::vector<int64_t> idx;
            if (!const_ivec(m_.in(d, 0), &idx)) return false;
            for (int64_t j : idx)
              if (j < 0 || j >= t.size()) return false;
          }
        } else if (op.n_in == 3 && t.rank == 2) {
          // X[n, c] or X[r, n] with a constant r or c.
          const ValueId i0 = m_.in(op, 1), i1 = m_.in(op, 2);
          int64_t c;
          if (kind_of(i0) == 1 && const_i32(i1, &c)) {
            if (t.dims[0] != N || c < 0 || c >= t.dims[1]) return false;
          } else if (kind_of(i1) == 1 && const_i32(i0, &c)) {
            if (t.dims[1] != N || c < 0 || c >= t.dims[0]) return false;
          } else {
            return false;
          }
        } else {
          return false;
        }
        out_kind = 2;
        break;
      }
      case OpKind::Unary:
      case OpKind::Binary:
      case OpKind::Ternary:
      case OpKind::Cmp:
      case OpKind::Select:
      case OpKind::Cast:
        if (op.flags & ir::kMayThrow) return false;
        if (op.kind == OpKind::Cast && (ir::CastOp)op.sub != ir::CastOp::ToF64)
          return false;
        for (int k = 0; k < op.n_in; ++k)
          if (kind_of(m_.in(op, k)) != 0) out_kind = 2;
        break;
      case OpKind::TargetAdd:
        break;
      default:
        return false;
    }
    for (int k = 0; k < op.n_out; ++k) kind[m_.out(op, k).v] = out_kind;
  }
  return false;
}

// Merge each eligible loop with the eligible loop that follows it over the
// same range, when only constants sit between them and the second body
// reads none of those constants.
void Vectorizer::fuse_in(uint32_t region) {
  for (size_t pos = 0; pos < m_.regions[region].ops.size(); ++pos) {
    Loop first;
    if (!loop_of(m_.regions[region].ops[pos], &first) || !eligible(first))
      continue;
    for (;;) {
      const std::vector<uint32_t>& ops = m_.regions[region].ops;
      size_t next = pos + 1;
      std::unordered_set<uint32_t> between;
      while (next < ops.size() && m_.ops[ops[next]].kind == OpKind::Const) {
        between.insert(m_.out(m_.ops[ops[next]]).v);
        ++next;
      }
      Loop second;
      if (next >= ops.size() || !loop_of(ops[next], &second) ||
          second.N != first.N || !eligible(second))
        break;
      Region& b2 = m_.regions[m_.ops[second.op].first_region];
      bool reads_between = false;
      for (uint32_t oi : b2.ops) {
        const ir::Op& op = m_.ops[oi];
        for (int k = 0; k < op.n_in; ++k)
          reads_between |= between.count(m_.in(op, k).v) != 0;
      }
      if (reads_between) break;
      Region& b1 = m_.regions[m_.ops[first.op].first_region];
      const ValueId iv1 = b1.args[0], iv2 = b2.args[0];
      std::vector<uint32_t> moved(b2.ops.begin(), b2.ops.end() - 1);
      for (uint32_t oi : moved) {
        const ir::Op& op = m_.ops[oi];
        for (int k = 0; k < op.n_in; ++k)
          if (m_.operands[op.first_in + (uint32_t)k] == iv2)
            m_.operands[op.first_in + (uint32_t)k] = iv1;
      }
      b1.ops.insert(b1.ops.end() - 1, moved.begin(), moved.end());
      b2.ops.clear();
      m_.regions[region].ops.erase(m_.regions[region].ops.begin() +
                                   (std::ptrdiff_t)next);
      ++stats_.loops_fused;
    }
  }
}

bool Vectorizer::vectorize(uint32_t region, size_t pos, const Loop& loop) {
  const ir::Op fop = m_.ops[loop.op];
  const Region body = m_.region(fop, 0);
  const ValueId iv = body.args[0];
  const int64_t N = loop.N;
  // Emit into a scratch region, then splice it in place of the loop.
  const uint32_t tmp = (uint32_t)m_.regions.size();
  m_.regions.emplace_back();
  Builder b(m_);
  b.set_region(tmp);
  std::unordered_map<uint32_t, ValueId> vec;  // body value -> new value
  std::unordered_map<uint32_t, bool> per_row;
  ValueId iota;
  const auto map_in = [&](ValueId v) {
    if (v == iv) {
      if (!iota.valid()) {
        std::vector<int32_t> r((size_t)N);
        for (int64_t k = 0; k < N; ++k) r[(size_t)k] = (int32_t)k;
        iota = b.constant_ivec(r);
      }
      return iota;
    }
    const auto it = vec.find(v.v);
    return it == vec.end() ? v : it->second;
  };
  const auto is_row = [&](ValueId v) {
    if (v == iv) return true;
    const auto it = per_row.find(v.v);
    return it != per_row.end() && it->second;
  };
  for (uint32_t oi : body.ops) {
    // A copy: the Builder appends to m_.ops and m_.types.
    const ir::Op op = m_.ops[oi];
    if (op.kind == OpKind::Yield) break;
    const ValueId y = op.n_out ? m_.out(op) : ValueId{};
    const Type ty = op.n_out ? m_.type(y) : Type{};
    switch (op.kind) {
      case OpKind::Const:
        vec[y.v] =
            b.emit1(OpKind::Const, op.sub, {}, ty, op.aux, op.law, op.flags);
        per_row[y.v] = false;
        break;
      case OpKind::Extract: {
        const ValueId x = m_.in(op, 0);
        bool row = false;
        for (int k = 1; k < op.n_in; ++k) row |= is_row(m_.in(op, k));
        if (!row) {
          std::vector<ValueId> ins;
          for (int k = 0; k < op.n_in; ++k) ins.push_back(map_in(m_.in(op, k)));
          vec[y.v] = b.emit1(OpKind::Extract, op.sub, ins, ty, op.aux, op.law,
                             op.flags);
          per_row[y.v] = false;
          break;
        }
        const Type t = m_.type(x);
        ValueId out;
        if (op.n_in == 2 && m_.in(op, 1) == iv) {
          out = x;  // x[n] for every n is x itself
        } else if (op.n_in == 2) {
          out = b.gather(x, map_in(m_.in(op, 1)));
        } else {
          const ValueId i0 = m_.in(op, 1), i1 = m_.in(op, 2);
          int64_t c = 0;
          std::vector<int32_t> idx((size_t)N);
          if (i0 == iv) {
            const_i32(i1, &c);
            for (int64_t n = 0; n < N; ++n)
              idx[(size_t)n] = (int32_t)(c * t.dims[0] + n);
          } else {
            const_i32(i0, &c);
            for (int64_t n = 0; n < N; ++n)
              idx[(size_t)n] = (int32_t)(c + n * t.dims[0]);
          }
          out = b.gather(x, b.constant_ivec(idx));
        }
        vec[y.v] = out;
        per_row[y.v] = true;
        break;
      }
      case OpKind::Unary:
      case OpKind::Binary:
      case OpKind::Ternary:
      case OpKind::Cmp:
      case OpKind::Select:
      case OpKind::Cast: {
        bool row = false;
        std::vector<ValueId> ins;
        for (int k = 0; k < op.n_in; ++k) {
          row |= is_row(m_.in(op, k));
          ins.push_back(map_in(m_.in(op, k)));
        }
        Type t = ty;
        if (row) {
          t.rank = 1;
          t.dims = {{(int32_t)N, 1, 1, 1}};
        }
        vec[y.v] = b.emit1(op.kind, op.sub, ins, t, op.aux, op.law, op.flags);
        per_row[y.v] = row;
        break;
      }
      case OpKind::TargetAdd: {
        const ValueId x = m_.in(op, 0);
        ValueId v = map_in(x);
        // The same scalar N times: one addition per element, as before.
        if (!is_row(x)) v = b.broadcast(v, Type::vec((int32_t)N));
        b.target_add(v);
        break;
      }
      default:
        throw std::logic_error("vectorize_stanlir_loops: ineligible op");
    }
  }
  std::vector<uint32_t>& ops = m_.regions[region].ops;
  std::vector<uint32_t> repl = m_.regions[tmp].ops;
  m_.regions[tmp].ops.clear();
  ops.erase(ops.begin() + (std::ptrdiff_t)pos);
  ops.insert(ops.begin() + (std::ptrdiff_t)pos, repl.begin(), repl.end());
  ++stats_.loops_vectorized;
  return true;
}

void Vectorizer::walk(uint32_t region) {
  fuse_in(region);
  index();
  for (size_t pos = 0; pos < m_.regions[region].ops.size(); ++pos) {
    const uint32_t oi = m_.regions[region].ops[pos];
    Loop loop;
    if (loop_of(oi, &loop) && eligible(loop)) {
      const size_t before = m_.regions[region].ops.size();
      vectorize(region, pos, loop);
      index();
      // Continue after the ops that replaced the loop.
      pos += m_.regions[region].ops.size() - before;
      continue;
    }
    const ir::Op op = m_.ops[oi];
    for (int k = 0; k < op.n_regions; ++k) walk(op.first_region + (uint32_t)k);
  }
}

VectorizeStats Vectorizer::run() {
  if (fn_ >= m_.functions.size())
    throw std::invalid_argument("vectorize_stanlir_loops: no such function");
  index();
  walk(m_.functions[fn_].body);
  return stats_;
}

}  // namespace

VectorizeStats vectorize_stanlir_loops(ir::Module& m, uint32_t fn) {
  return Vectorizer(m, fn).run();
}

VectorizeStats vectorize_stanlir_loops(ir::Module& m) {
  VectorizeStats total;
  for (uint32_t fn = 0; fn < m.functions.size(); ++fn) {
    const VectorizeStats st = vectorize_stanlir_loops(m, fn);
    total.loops_vectorized += st.loops_vectorized;
    total.loops_fused += st.loops_fused;
  }
  return total;
}

}  // namespace stanli
