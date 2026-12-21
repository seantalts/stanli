// N_Vector operations for a solver whose vectors share one length, known when
// the solver is created (stanli/fixed_nvector.hpp).
//
// CVODES calls an N_Vector operation about 100 times per step for a system of
// a few states with forward sensitivities, on vectors of 1 to 3 elements.
// Most of such a call is outside the arithmetic: with the serial vector's
// fused and vector-array operations off (its default), each vector array
// becomes a loop of generic calls, and each loop sets up for a length read
// from the vector. use_fixed_length_ops turns the fused and vector-array
// operations on, and for 1 to 4 elements installs the serial vector compiled
// with that length as a constant (fixed_nvector_body.h). Both keep the serial
// vector's arithmetic, so the solver's results keep their bits.
#include <stanli/fixed_nvector.hpp>

#include <nvector/nvector_serial.h>

extern "C" {
void stanli_fixed_nvector_install_1(N_Vector v);
void stanli_fixed_nvector_install_2(N_Vector v);
void stanli_fixed_nvector_install_3(N_Vector v);
void stanli_fixed_nvector_install_4(N_Vector v);
}

namespace stanli {

bool use_fixed_length_ops(N_Vector v) {
  if (v == nullptr || v->ops == nullptr ||
      N_VGetVectorID(v) != SUNDIALS_NVEC_SERIAL)
    return false;
  switch (NV_LENGTH_S(v)) {
    case 1:
      stanli_fixed_nvector_install_1(v);
      break;
    case 2:
      stanli_fixed_nvector_install_2(v);
      break;
    case 3:
      stanli_fixed_nvector_install_3(v);
      break;
    case 4:
      stanli_fixed_nvector_install_4(v);
      break;
    default:
      return N_VEnableFusedOps_Serial(v, SUNTRUE) == 0;
  }
  return v->ops->nvlinearsumvectorarray != nullptr;
}

}  // namespace stanli
