// A tape island: one op standing in for a region of scalar code the graph
// is better off not holding as ops.
//
// Two things produce one. The carver (island.cpp) takes regions no pass
// could vectorize -- cross-lane recurrences: HMM forward algorithms,
// state-space updates -- and outlines them when that is measurably cheaper
// than the ops. Lowering produces the other kind: a region whose control
// flow depends on a parameter cannot become graph ops at all, so it is
// compiled out of MIR directly and the island is how it exists. A region
// map (OP_REGION_MAP) is a third: a whole loop whose body runs as one
// StanLIR For.
//
// All of them run a StanLIR program (stanlir_runner.hpp): forward on
// doubles with a tape, then one reverse sweep that continues each input's
// adjoint. A branch on a parameter differentiates the taken branch, which
// is exactly what the generated C++ does.
#ifndef STANLI_ISLAND_HPP
#define STANLI_ISLAND_HPP

#include <stanli/stanlir_runner.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace stanli {

struct KernelCtx;
struct KernelState;
struct Op;
struct Slot;

// The payload of OP_ISLAND and OP_REGION_MAP: a StanLIR program and how the
// op's input descriptors feed its parameters. The program's results are the
// op's output, followed by the region's target delta when target_out is
// set. Immutable once the op is emitted; each executor runs it on a runner
// of its own (kernels/island.cpp).
struct SlrIsland {
  // Parameter k of the program reads ins[k].len values of
  // ctx.in[ins[k].input], starting at ins[k].offset. Several parameters
  // may share one descriptor: past Op::in's six inputs, lowering packs a
  // leading group with OP_CONCAT2.
  struct Input {
    int input = 0;
    int64_t offset = 0;
    int64_t len = 0;
  };
  std::shared_ptr<const ir::StanLirProgram> program;
  std::vector<Input> ins;
  bool target_out = false;
  // OP_REGION_MAP: how many iterations the program's loop runs, for cost
  // estimates such as reduce_sum's.
  int64_t trips = 1;
  int64_t out_len() const {
    return program->n_outputs() + (target_out ? 1 : 0);
  }
};

// A print, reject or fatal_error in the region: an observable effect that a
// pass reasoning about purity has to keep, even when every input is data.
// Nothing depends on this for correctness -- an effect kernel refuses to run
// without the evaluation state a compile-time pass has no business owning,
// so folding one fails rather than erasing it -- but that refusal costs the
// whole constant sub-graph, and naming the effect costs only the region.
bool island_has_effect(const SlrIsland& island);

// A short description of the program for dump_islands and graph dumps.
std::string describe_island(const SlrIsland& island);

// The kernel functions of OP_ISLAND, which OP_REGION_MAP shares.
void island_kernel_forward(KernelCtx& ctx);
void island_kernel_backward(KernelCtx& ctx);
KernelState* island_kernel_state(const Op& op, const Slot* slots);

struct Graph;  // graph.hpp

// The carver: replace maximal outlinable runs of scalar residue with
// OP_ISLAND ops (payload in g.udata_pool) plus one INDEX/SLICE per
// live-out writing the original slot ids. Runs after every other pass.
// fills provides the constant pool; target_terms and extra_roots are the
// slots the pass must not absorb. Returns the number of islands carved.
// STANLI_NO_ISLAND=1 disables this pass only: the islands lowering emits
// for parameter-dependent control flow are not an optimization and are
// always on.
int carve_islands(Graph& g,
                  const std::vector<std::pair<int, std::vector<double>>>& fills,
                  const std::vector<int>& target_terms,
                  const std::vector<int>& extra_roots);

}  // namespace stanli

#endif
