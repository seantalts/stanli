#include <stanli/bernoulli_glm_fusion.hpp>
#include <stanli/density_layout.hpp>
#include <stanli/optable.hpp>

#include <cstdlib>
#include <vector>

namespace stanli {

namespace {

bool env_on(const char* name) {
  const char* v = std::getenv(name);
  return v && v[0] != '\0' && v[0] != '0';
}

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

}  // namespace

int fuse_bernoulli_glm(Graph& g, const std::vector<int>& roots) {
  if (env_on("STANLI_DISABLE_FUSED_BERN_GATHER")) return 0;
  const bool glm_only = env_on("STANLI_FUSED_BERN_NO_GATHER");
  bool any = false;
  for (const Op& op : g.ops) any |= op.opcode == OP_BERNOULLI_LOGIT_GLM_LPMF;
  if (!any) return 0;
  const Counts c = count(g, roots);
  const auto len = [&](int s) { return g.slots[(size_t)s].len; };
  // A slot that only the chain reads: written once by a plain op that sits
  // before `before`, read once, not pinned, not a parameter.
  const auto private_op = [&](int slot, size_t before) -> const Op* {
    if (slot < 0 || c.writes[(size_t)slot] != 1 || c.uses[(size_t)slot] != 1)
      return nullptr;
    const Slot& s = g.slots[(size_t)slot];
    if (s.pinned || s.is_param) return nullptr;
    const int w = c.writer[(size_t)slot];
    if (w < 0 || (size_t)w >= before) return nullptr;
    const Op& op = g.ops[(size_t)w];
    return plain(op) ? &op : nullptr;
  };

  std::vector<char> remove(g.ops.size(), 0);
  int fused = 0;
  for (size_t i = 0; i < g.ops.size(); ++i) {
    Op& glm_op = g.ops[i];
    if (glm_op.opcode != OP_BERNOULLI_LOGIT_GLM_LPMF || glm_op.n_in != 3 ||
        !plain(glm_op) || glm_op.idata == nullptr)
      continue;
    const DensityMode mode = density_mode(glm_op);
    if (mode.is_active(0) || mode.elementwise) continue;
    bool ok = true;
    for (int k = 0; k < 3; ++k) ok &= glm_op.in[k] >= 0;
    if (!ok || len(glm_op.out) != 1) continue;
    GlmLayout layout;
    try {
      layout = glm_layout(glm_op.idata, glm_op.n_idata);
    } catch (...) {
      continue;
    }
    const int64_t N = layout.rows, K = layout.cols;
    if (N <= 0 || K <= 0 || layout.row_vector_design() ||
        layout.scalar_outcome(0) || layout.n_outcomes != N ||
        len(glm_op.in[0]) != N * K || len(glm_op.in[2]) != K ||
        (len(glm_op.in[1]) != 1 && len(glm_op.in[1]) != N))
      continue;

    // Peel alpha = base + r[J] * Z (or + r[J]), and base = c + a.
    const int alpha = glm_op.in[1];
    int base = alpha, a = -1, r = -1, Z = -1;
    const int* group = nullptr;
    std::vector<size_t> chain;
    const Op* add = glm_only ? nullptr : private_op(alpha, i);
    if (add && add->opcode == OP_ADD && add->variant == 0 && add->n_in == 2 &&
        len(alpha) == N) {
      const size_t add_i = (size_t)c.writer[(size_t)alpha];
      for (int side = 0; side < 2 && r < 0; ++side) {
        const int term = add->in[side], other = add->in[1 - side];
        const Op* t = private_op(term, add_i);
        if (!t || len(term) != N || other < 0) continue;
        const size_t t_i = (size_t)c.writer[(size_t)term];
        int gathered = -1, z = -1;
        size_t mul_i = (size_t)-1;
        if (t->opcode == OP_GATHER) {
          gathered = term;
        } else if (t->opcode == OP_MUL && t->variant == 0 && t->n_in == 2) {
          for (int ms = 0; ms < 2 && gathered < 0; ++ms) {
            const Op* gop = private_op(t->in[ms], t_i);
            const int zs = t->in[1 - ms];
            if (gop && gop->opcode == OP_GATHER && zs >= 0 &&
                (len(zs) == 1 || len(zs) == N)) {
              gathered = t->in[ms];
              z = zs;
              mul_i = t_i;
            }
          }
        }
        if (gathered < 0) continue;
        const size_t gather_i = (size_t)c.writer[(size_t)gathered];
        const Op& gop = g.ops[gather_i];
        if (gop.variant != 0 || gop.n_in != 1 || gop.in[0] < 0 ||
            gop.n_idata != N || len(gathered) != N)
          continue;
        const int64_t n_groups = len(gop.in[0]);
        bool in_range = n_groups > 0;
        for (int64_t n = 0; in_range && n < N; ++n)
          in_range = gop.idata[n] >= 0 && gop.idata[n] < n_groups;
        if (!in_range) continue;
        // z < 0: the term is r[J] itself, scale 1.
        r = gop.in[0];
        Z = z;
        group = gop.idata;
        base = other;
        chain.push_back((size_t)c.writer[(size_t)alpha]);
        chain.push_back(gather_i);
        if (mul_i != (size_t)-1) chain.push_back(mul_i);
      }
      if (r >= 0) {
        // base = c + a, a scalar, c a vector: fold that ADD in too.
        const Op* badd = private_op(base, (size_t)c.writer[(size_t)alpha]);
        if (badd && badd->opcode == OP_ADD && badd->variant == 0 &&
            badd->n_in == 2 && len(base) == N) {
          for (int side = 0; side < 2; ++side) {
            const int vec = badd->in[side], sc = badd->in[1 - side];
            if (vec >= 0 && sc >= 0 && len(vec) == N && len(sc) == 1) {
              chain.push_back((size_t)c.writer[(size_t)base]);
              base = vec;
              a = sc;
              break;
            }
          }
        }
      }
    }
    if (len(base) != 1 && len(base) != N) continue;
    // The fused op reads base, a, r and Z where the GLM sits, later than
    // the ops it replaces did: none of them may be written again between.
    bool single = true;
    for (int s : {base, a, r, Z})
      if (s >= 0) single &= c.writes[(size_t)s] <= 1;
    if (!single) continue;

    std::vector<int> idata;
    if (r >= 0) idata.assign(group, group + N);
    idata.insert(idata.end(), glm_op.idata, glm_op.idata + glm_op.n_idata);
    idata.push_back(r >= 0 ? static_cast<int>(N) : 0);
    idata.push_back((a >= 0 ? kBernGlmHasIntercept : 0) |
                    (r >= 0 ? kBernGlmHasGather : 0) |
                    (r >= 0 && Z < 0 ? kBernGlmUnitScale : 0));
    Op fusedop = glm_op;
    fusedop.opcode = OP_BERNOULLI_LOGIT_GLM_FUSED;
    fusedop.in[1] = base;
    fusedop.n_in = 3;
    if (a >= 0) fusedop.in[fusedop.n_in++] = a;
    if (r >= 0) {
      fusedop.in[fusedop.n_in++] = r;
      if (Z >= 0) fusedop.in[fusedop.n_in++] = Z;
    }
    g.idata_pool.push_back(std::move(idata));
    fusedop.idata = g.idata_pool.back().data();
    fusedop.n_idata = static_cast<int64_t>(g.idata_pool.back().size());
    g.ops[i] = fusedop;
    for (size_t j : chain) {
      remove[j] = 1;
      g.slots[(size_t)g.ops[j].out].len = 0;
    }
    ++fused;
  }
  if (fused) {
    std::vector<Op> kept;
    kept.reserve(g.ops.size());
    for (size_t i = 0; i < g.ops.size(); ++i)
      if (!remove[i]) kept.push_back(g.ops[i]);
    g.ops = std::move(kept);
  }
  return fused;
}

}  // namespace stanli
