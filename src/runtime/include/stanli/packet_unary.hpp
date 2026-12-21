#pragma once
// Stan Math takes the log of a double container with Eigen's array functor
// (`v.array().log()`). Eigen vectorizes it, and its packet log rounds
// differently from libm on a share of the arguments; the scalar overload,
// and every var overload, call libm. packet_log() reproduces the container
// overload on one contiguous Eigen object, through an aligned temporary, as
// CmdStan computes it into a freshly allocated result.

#include <cstdint>

namespace stanli {

// The OP_LOGV variant that applies the container overload; idata[0], when
// present, is the length of one Eigen object (an array of vectors holds
// several), so each starts its own packet run.
inline constexpr uint8_t kPacketUnaryVariant = 1;

// The OP_DOT variant of a double dot product: Eigen's own dot(), as Stan
// Math's prim dot_product and row-vector-times-vector multiply call it.
// Eigen 5 folds it with four fused multiply-add packet accumulators.
inline constexpr uint8_t kDotEigen = 2;

}  // namespace stanli
