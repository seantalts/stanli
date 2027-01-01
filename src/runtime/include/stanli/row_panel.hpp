// Runtime kernel descriptors and entry points for the row-panel tiling pass
// (stanlir_row_panel.cpp). Keeping the Eigen / Stan Math kernel definitions
// in runtime/kernels/row_panel.cpp leaves unity_stanlir_passes.cpp free of
// Eigen and Stan Math headers.
#ifndef STANLI_ROW_PANEL_HPP
#define STANLI_ROW_PANEL_HPP

#include <stanli/kernel_types.hpp>

#include <cstdint>

namespace stanli {
namespace ir {

// Shape metadata stored in KernelSite::udata for row-panel kernels.
struct RowPanelGemmDesc {
  int64_t N = 0;         // total rows of full X (leading dim of column-major X)
  int64_t ca = 0;        // cols of X / rows of B
  int64_t cb = 0;        // cols of B (1 for MATVEC)
  int64_t B_n = 0;       // panel row stride
  int64_t rows = 0;      // rows in this panel (B_n for loop, tail for tail)
  int64_t base_row = 0;  // 0 for full loop, n_full * B_n for tail
};

struct RowPanelSliceDesc {
  int64_t N = 0;
  int64_t cols = 0;
  int64_t B_n = 0;
  int64_t rows = 0;
  int64_t base_row = 0;
};

struct RowPanelCatLogitDesc {
  int64_t rows = 0;
  int64_t K = 0;  // number of categories (columns of column-major V)
};

void rp_gemm_fwd(KernelCtx& ctx);
void rp_gemm_bwd(KernelCtx& ctx);
void rp_matvec_fwd(KernelCtx& ctx);
void rp_matvec_bwd(KernelCtx& ctx);
void rp_slice_fwd(KernelCtx& ctx);
void rp_slice_bwd(KernelCtx& ctx);
void rp_cat_logit_fwd(KernelCtx& ctx);
void rp_cat_logit_bwd(KernelCtx& ctx);
BackwardPrimalReads rp_cat_logit_reads(uint8_t, uint8_t, int);

}  // namespace ir
}  // namespace stanli

#endif
