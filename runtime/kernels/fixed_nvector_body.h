/* SUNDIALS' serial N_Vector (nvector_serial.c) compiled again with the vector
 * length a compile-time constant, STANLI_FIXED_N, every function internal to
 * this translation unit, and one entry point, STANLI_FIXED_INSTALL(v), that
 * gives v these operations (fused and vector-array ones included).
 *
 * The code is SUNDIALS' own, compiled with SUNDIALS' flags (these files are
 * part of the sundials target): each operation keeps the serial vector's
 * cases and expressions, so the results are its bits. Only the loop bounds
 * become constants, which lets the compiler drop the loops' setup for a
 * vector of a few elements. Included by fixed_nvector_n<N>.c. */
#include <sundials/sundials_nvector.h>
#include <string.h>

#undef SUNDIALS_EXPORT
#define SUNDIALS_EXPORT static
#include <nvector/nvector_serial.h>
#undef NV_LENGTH_S
#define NV_LENGTH_S(v) ((sunindextype)STANLI_FIXED_N)

#include "nvector/serial/nvector_serial.c"

void STANLI_FIXED_INSTALL(N_Vector v) {
  N_Vector proto = N_VNewEmpty_Serial(STANLI_FIXED_N, v->sunctx);
  if (proto == NULL) return;
  memcpy(v->ops, proto->ops, sizeof(*v->ops));
  N_VEnableFusedOps_Serial(v, SUNTRUE);
  N_VDestroy(proto);
}
