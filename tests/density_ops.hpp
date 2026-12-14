// Hand-built density ops for tests: the lowering writes every argument's
// activity explicitly, so a test op list has to as well.
#ifndef STANLI_TESTS_DENSITY_OPS_HPP
#define STANLI_TESTS_DENSITY_OPS_HPP

#include <stanli/density_layout.hpp>
#include "oplist.hpp"
#include <stanli/kernel_types.hpp>

#include <initializer_list>
#include <utility>
#include <vector>

namespace stanli {
namespace testutil {

// Whether slot s depends on a parameter: a parameter slot, or the output of
// an op with such an input.
inline bool slot_active(const OpList& g, int s) {
  if (g.slots[(size_t)s].is_param) return true;
  for (const OpListOp& op : g.ops)
    if (op.out == s || op.out2 == s)
      for (int j = 0; j < op.n_in; ++j)
        if (slot_active(g, op.in[j])) return true;
  return false;
}

// A density op whose activity bits mark the inputs that depend on a
// parameter, as the lowering writes them.
inline int add_density(OpList& g, uint16_t opcode,
                       std::initializer_list<int> ins, int out,
                       std::vector<int> idata = {}) {
  uint8_t active = 0;
  int k = 0;
  for (int s : ins) {
    if (slot_active(g, s)) active |= (uint8_t)(1u << k);
    ++k;
  }
  const int id = g.add_op(opcode, ins, out, std::move(idata));
  g.ops[(size_t)id].variant = DensityMode{active, false, false}.byte();
  return id;
}

// idata in the layouts of density_layout.hpp.
inline std::vector<int> glm_idata(std::vector<int> outcomes, int rows, int cols,
                                  int flags = 0) {
  append_glm_layout(outcomes, rows, cols, flags);
  return outcomes;
}

inline std::vector<int> vectorized_idata(std::vector<int> outcomes, int width,
                                         const std::vector<int>& counts,
                                         int array_mask) {
  append_vectorized_layout(outcomes, width, counts, array_mask);
  return outcomes;
}

// One integer argument: its values, and whether it is a language int.
struct IntArg {
  std::vector<int> values;
  bool scalar = false;
};

inline std::vector<int> int_groups_idata(const std::vector<IntArg>& args) {
  std::vector<int> idata;
  int scalar_mask = 0;
  for (size_t k = 0; k < args.size(); ++k) {
    append_int_group(idata, args[k].values.data(),
                     (int64_t)args[k].values.size());
    if (args[k].scalar) scalar_mask |= 1 << k;
  }
  idata.push_back(scalar_mask);
  return idata;
}

}  // namespace testutil
}  // namespace stanli

#endif
