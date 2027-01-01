// One argument of a retained solver callback after its leading formals.
#ifndef STANLI_RHS_ARG_HPP
#define STANLI_RHS_ARG_HPP

#include <cmath>
#include <cstdint>
#include <vector>

namespace stanli {

// One argument of a right-hand side, after (t, y).
//
// The deprecated `integrate_ode_*` interface fixes exactly three of these
// -- theta, x_r, x_i -- and the modern `ode_*` interface takes any number
// of any type. Both reduce to this list, so there is one calling
// convention: real arguments are packed in order into the theta region
// when supplied at runtime and into the x_r region when preparation constants,
// independently of the kernel's scalar autodiff activity mask,
// and integer arguments bind as compile-time constants unless a value-only
// solve supplies runtime integer lanes in theta. The lowering
// packs the call site the same way, in the same order, which is what
// makes the two halves agree.
struct RhsArg {
  bool is_int = false;
  bool is_param = false;
  bool is_runtime_data =
      false;  // travels in theta buffer, never differentiated
  bool is_dyn = false;
  uint8_t rank = 0;
  bool matrix_leaf = false;  // runtime theta region, including value-only ints
  int len = 0;               // reals or runtime integers
  std::vector<int> ints;     // ints
  // Plain matrix geometry, captured before flattening. Negative means absent;
  // zero extents are valid. Scalar/vector/one-dimensional array bindings keep
  // their established length-only representation. No per-argument allocation.
  int64_t rows = -1, cols = -1;
  // Arrays retain all outer and leaf extents. Real buffers use graph order;
  // integer constants use Stan's serialized order. Empty means the legacy
  // one-dimensional scalar-array convention, inferred from the value count.
  std::vector<int64_t> dims;
  // The values of a real data argument (not is_param) in graph order, when
  // the call site knows them: the callback binds them as constants, and
  // they no longer travel in x_r.
  std::vector<double> reals;
};

// Whether the callback compiler binds a real data argument as constants.
// It does when the call site knows every value and each is finite; a
// non-finite datum keeps travelling in x_r, where the solver checks it as
// Stan Math does.
inline bool binds_as_constant(const RhsArg& a) {
  if (a.is_param || a.is_int || a.reals.empty()) return false;
  for (double x : a.reals)
    if (!std::isfinite(x)) return false;
  return true;
}

// Single authoritative classification of an RhsArg consumed by both callback
// packing and callback compilation.
enum class RhsArgKind : uint8_t {
  KnownInt,
  KnownFiniteReal,
  RuntimeParam,
  RuntimeData,
  Dynamic,
};

inline RhsArgKind classify_rhs_arg(const RhsArg& a) {
  if (a.is_dyn) return RhsArgKind::Dynamic;
  if (a.is_int && !a.is_param) return RhsArgKind::KnownInt;
  if (a.is_param) return RhsArgKind::RuntimeParam;
  if (binds_as_constant(a)) return RhsArgKind::KnownFiniteReal;
  return RhsArgKind::RuntimeData;
}

}  // namespace stanli

#endif
