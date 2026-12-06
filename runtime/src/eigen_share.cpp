// Sharing one symmetric eigendecomposition (stanli/eigen_share.hpp).
//
// Proof that a rewritten graph computes the same bytes. Outside values_only,
// eigvals_fwd and eigvecs_fwd run the same statements on a fresh copy of the
// same input: check_symmetric with the same names, then the full solver. So
// the owner's values and vectors are the bytes that the reader's own solve
// would produce, and the reader copies them into the output slot and scratch
// region that it writes today. Under values_only the reader ignores its
// extra inputs and runs today's code, and the owner writes no out2.
//
// The pairing needs three facts, all checked here:
//   - no op writes A between the owner and the reader: the key carries the
//     version of A, bumped by every write, as in cse();
//   - the owner's output still holds its value when the reader runs: the
//     owner is the only writer of that slot in the whole graph;
//   - the hidden out2 slot has one writer by construction.
// The pass reads only the top-level ops of the log-density graph, never the
// body of a loop, a reduce_sum or an island, and lowering calls it for that
// graph alone (PassPlan::eigen_share). Everything else is left alone, which
// is the fallback.
#include <stanli/eigen_share.hpp>

#include <stanli/debug_switch.hpp>
#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>

#include <cstdint>
#include <map>
#include <tuple>
#include <vector>

namespace stanli {

namespace {

bool eigen_opcode(uint16_t opcode) {
  return opcode == OP_EIGENVALUES_SYM || opcode == OP_EIGENVECTORS_SYM;
}

int64_t output_len(uint16_t opcode, int64_t n) {
  return opcode == OP_EIGENVALUES_SYM ? n : n * n;
}

// n = 1 is left alone: the solve is trivial, and a one-value output makes
// eigenvalues_sym a CALL candidate inside an island (island.cpp), where an
// op with out2 is refused.
bool eligible(const Graph& g, const Op& op) {
  if (!eigen_opcode(op.opcode) || op.n_in != 1 || op.n_idata != 1 ||
      op.idata == nullptr || op.variant != 0 || op.out2 >= 0 ||
      op.udata != nullptr || op.dyn_lengths != 0 || op.dyn_extent_in >= 0 ||
      op.primal_source >= 0 || op.in[0] < 0 || op.out < 0 || op.out == op.in[0])
    return false;
  const int64_t n = op.idata[0];
  if (n < 2) return false;
  return g.slots[(size_t)op.in[0]].len == n * n &&
         g.slots[(size_t)op.out].len == output_len(op.opcode, n);
}

}  // namespace

int share_symmetric_eigensolves(Graph& g) {
  if (debug_env("STANLI_NO_EIGEN_SHARE")) return 0;
  bool any = false;
  for (const Op& op : g.ops) any |= eigen_opcode(op.opcode);
  if (!any) return 0;

  const size_t n_slots = g.slots.size();
  std::vector<int> writes(n_slots, 0);
  for (const Op& op : g.ops) {
    if (op.out >= 0) ++writes[(size_t)op.out];
    if (op.out2 >= 0) ++writes[(size_t)op.out2];
  }
  std::vector<int64_t> version(n_slots, 0);
  // (input slot, its version, n) -> index of the owner candidate.
  std::map<std::tuple<int, int64_t, int64_t>, size_t> owners;
  int readers = 0;
  for (size_t i = 0; i < g.ops.size(); ++i) {
    if (eligible(g, g.ops[i])) {
      const Op& op = g.ops[i];
      const int64_t n = op.idata[0];
      const auto key = std::make_tuple(op.in[0], version[(size_t)op.in[0]], n);
      const auto found = owners.find(key);
      if (found == owners.end()) {
        if (writes[(size_t)op.out] == 1 && !g.slots[(size_t)op.out].is_param)
          owners.emplace(key, i);
      } else if (g.ops[found->second].opcode != op.opcode) {
        const size_t owner_index = found->second;
        if (g.ops[owner_index].out2 < 0) {
          // The half the owner keeps in scratch: values for an
          // eigenvectors_sym owner, vectors for an eigenvalues_sym owner.
          const uint16_t owner_opcode = g.ops[owner_index].opcode;
          const int64_t len = owner_opcode == OP_EIGENVECTORS_SYM ? n : n * n;
          const int hidden = g.add_slot(len, false);
          g.ops[owner_index].out2 = hidden;
          version.push_back(0);
          writes.push_back(1);
        }
        const Op& owner = g.ops[owner_index];
        Op& reader = g.ops[i];
        const bool owner_has_values = owner.opcode == OP_EIGENVALUES_SYM;
        reader.in[1] = owner_has_values ? owner.out2 : owner.out;  // vectors
        reader.in[2] = owner_has_values ? owner.out : owner.out2;  // values
        reader.n_in = 3;
        reader.variant = kEigFromPair;
        ++readers;
      }
    }
    const Op& op = g.ops[i];
    if (op.out >= 0) ++version[(size_t)op.out];
    if (op.out2 >= 0) ++version[(size_t)op.out2];
  }
  return readers;
}

}  // namespace stanli
