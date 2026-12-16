// The namespace for the entry points that the pieces of one kernel family
// define in one file and call from another (matrix_fns_impl.hpp,
// matrix_solve_impl.hpp). CMakeLists.txt compiles those files twice when
// STANLI_AVX2_KERNELS is on, and sets STANLI_KERNEL_ISA to isa_avx2 for the
// AVX2 copies. A shared entry point outside this namespace would mangle the
// same in both copies, and the linker would keep only one of them.
#ifndef STANLI_KERNELS_KERNEL_ISA_HPP
#define STANLI_KERNELS_KERNEL_ISA_HPP

#ifndef STANLI_KERNEL_ISA
#define STANLI_KERNEL_ISA isa_base
#endif

#endif  // STANLI_KERNELS_KERNEL_ISA_HPP
