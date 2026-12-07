// OP_REGION_MAP: a loop whose body runs as one StanLIR For
// (stanlir_lower_mir.hpp, lower_mir_region_map). Its payload is an
// SlrIsland, and it runs as an island does (kernels/island.cpp): the output
// is the sum of the loop's terms, as a target term or as the accumulator's
// final value. A separate opcode keeps the loop visible in graph dumps and
// in the execution report.
#include <stanli/graph.hpp>
#include <stanli/island.hpp>
#include <stanli/optable.hpp>

namespace stanli {

void register_region_map_kernel() {
  register_kernel(OP_REGION_MAP,
                  Kernel{island_kernel_forward, island_kernel_backward, nullptr,
                         island_kernel_state});
}

}  // namespace stanli
