#ifndef STANLI_KERNELS_DLM_OBS_HPP
#define STANLI_KERNELS_DLM_OBS_HPP

#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>

#include <cstdint>

namespace stanli {

int64_t gaussian_dlm_obs_scratch_size(const Op& op, const Slot* slots);
void gaussian_dlm_obs_fwd(KernelCtx& ctx);
void gaussian_dlm_obs_bwd(KernelCtx& ctx);
Kernel make_gaussian_dlm_obs_kernel();

}  // namespace stanli

#endif
