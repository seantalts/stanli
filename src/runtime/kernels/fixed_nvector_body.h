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
#include <stan_sundials_printf_override.hpp>
#include <sundials/sundials_nvector.h>
#include <stdio.h>
#include <string.h>

/* The override above compiles SUNDIALS' printing out, but N_VPrint_Serial
 * still names stdout, and R's check of compiled code rejects that symbol.
 * Under STANLI_NO_STDIO it gets a null stream, which the no-op print never
 * reads. */
#ifdef STANLI_NO_STDIO
#undef stdout
#define stdout ((FILE*)0)
#endif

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
