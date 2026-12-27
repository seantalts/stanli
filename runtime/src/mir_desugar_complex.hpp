// Front-door desugaring of Stan `complex` types, variables, expressions,
// statements, user functions, and CmdStan I/O boundaries into pure real
// `(re, im)` pairs before StanLIR lowering, AD, optimization, or veclift JIT.
#ifndef STANLI_MIR_DESUGAR_COMPLEX_HPP
#define STANLI_MIR_DESUGAR_COMPLEX_HPP

#include <stanli/container_shape.hpp>
#include <stanli/data.hpp>
#include <stanli/mir.hpp>

#include <cstdint>
#include <vector>

namespace stanli {
namespace mir {
namespace detail {
struct TupleLeaf;
}

void desugar_complex(Program& program);

// Extract the `.real` or `.imag` half of a CmdStan JSON `[..., 2]` complex
// entry (reordering enclosing tuple arrays via `reader_order` when present).
DataMap::Entry split_complex_entry(const detail::TupleLeaf& leaf,
                                   const std::vector<int64_t>& dims,
                                   const DataMap::Entry& src, VarStage stage);

}  // namespace mir
}  // namespace stanli

#endif
