// Optional Layer 2: strided column load/store helpers over veclift::Builder
// (W = 2/4/8 across NEON, SSE2, AVX2, AVX-512, and WebAssembly SIMD128).
#ifndef VECLIFT_LOOP_HPP
#define VECLIFT_LOOP_HPP

#include <cstdint>

#include "veclift/ir.hpp"

namespace veclift {
namespace loop {

// Loads a vector of element `col_idx` across `lanes` rows starting at `base`
// with byte row stride `rs_bytes`.
inline Value load_strided_col(Builder& b, int lanes, Value base, Value rs_bytes,
                              int col_idx, MemTag tag) {
  Value p = base;
  const int32_t disp = static_cast<int32_t>(col_idx * 8);
  Value v = b.splat(b.load(Type::F64, p, disp, tag));
  for (int l = 1; l < lanes; ++l) {
    p = b.add(p, rs_bytes);
    v = b.insert(v, b.load(Type::F64, p, disp, tag), l);
  }
  return v;
}

// Stores a vector of element `col_idx` across `lanes` rows starting at `base`
// with byte row stride `rs_bytes`.
inline void store_strided_col(Builder& b, int lanes, Value v, Value base,
                              Value rs_bytes, int col_idx, MemTag tag) {
  Value p = base;
  const int32_t disp = static_cast<int32_t>(col_idx * 8);
  for (int l = 0; l < lanes; ++l) {
    b.store(b.extract(v, l), p, disp, tag);
    if (l + 1 < lanes) p = b.add(p, rs_bytes);
  }
}

}  // namespace loop
}  // namespace veclift

#endif
