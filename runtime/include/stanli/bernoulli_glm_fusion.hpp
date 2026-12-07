#ifndef STANLI_BERNOULLI_GLM_FUSION_HPP
#define STANLI_BERNOULLI_GLM_FUSION_HPP

#include <stanli/graph.hpp>

#include <vector>

namespace stanli {

// Flags in the last idata entry of OP_BERNOULLI_LOGIT_GLM_FUSED
// (runtime/kernels/bernoulli_glm_fused.cpp).
inline constexpr int kBernGlmHasIntercept =
    1;                                       // in[3] is a scalar added to base
inline constexpr int kBernGlmHasGather = 2;  // r[J] * Z added to alpha
inline constexpr int kBernGlmUnitScale = 4;  // r[J] alone: no Z input

// Replace each bernoulli_logit_glm_lpmf with data X, a column-major design
// and one outcome per row by OP_BERNOULLI_LOGIT_GLM_FUSED. When its alpha
// is base + r[J] * Z, or base + r[J], built by ADD, MUL and GATHER ops whose
// outputs nothing else reads, the fused op takes over those ops too, and a
// base that is itself a vector plus a scalar. Refuses any op or chain it
// cannot prove; those keep the Stan Math kernel. Returns the number of GLM
// ops replaced. STANLI_DISABLE_FUSED_BERN_GATHER=1 turns the pass off;
// STANLI_FUSED_BERN_NO_GATHER=1 replaces the GLM alone and leaves the
// ops that build alpha in place.
int fuse_bernoulli_glm(Graph& g, const std::vector<int>& roots);

}  // namespace stanli
#endif
