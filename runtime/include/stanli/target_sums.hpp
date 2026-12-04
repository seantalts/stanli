#ifndef STANLI_TARGET_SUMS_HPP
#define STANLI_TARGET_SUMS_HPP

#include <stanli/graph.hpp>

#include <utility>
#include <vector>

namespace stanli {

// Replaces a target term that is a chain of scalar additions, such as a
// local `lp += f(n)` returned from a reduce_sum partial sum, with the
// chain's operands as separate target terms. Re-roll and partition can
// then vectorize the per-element terms. Only additions whose results
// nothing else reads are removed, and a +0.0 constant operand is dropped.
// Returns the number of additions removed.
int split_target_sums(
    Graph& g, const std::vector<std::pair<int, std::vector<double>>>& fills,
    std::vector<int>& target_terms, const std::vector<int>& roots);

// Sets Op::unit_seed on each op whose scalar output reaches g.result_slot
// only through plain scalar additions (OP_ADD_N, or OP_ADD with variant 0),
// where every slot on the way has one writer and one reader and is neither a
// parameter nor a root. A reverse sweep seeded with 1 then gives that output
// an adjoint of exactly 1: each addition's backward is `in_adj += out_adj`
// on an adjoint that starts at zero. Run it after the target is reduced and
// after the last pass that rewrites ops. Returns the number of ops marked.
int mark_unit_seed_ops(Graph& g, const std::vector<int>& roots);

}  // namespace stanli
#endif
