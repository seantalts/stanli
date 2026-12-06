// Sharing one symmetric eigendecomposition between eigenvalues_sym and
// eigenvectors_sym of the same matrix.
//
// Each kernel runs Eigen's full SelfAdjointEigenSolver and keeps the half
// that it does not return in scratch for its pullback. When a graph computes
// both functions of one matrix, the first op (the owner) also writes that
// half to a hidden second output, and the second op (the reader) copies the
// owner's two halves instead of solving again. Both ops keep their own
// backward and their place in the reverse sweep, so every adjoint is added in
// the same order as before. See runtime/src/OPTIMIZATIONS.md.
#ifndef STANLI_EIGEN_SHARE_HPP
#define STANLI_EIGEN_SHARE_HPP

#include <stanli/graph.hpp>

namespace stanli {

// In place, over the top-level ops of `g` only. Returns the number of readers
// that it rewrote. A reader gets in = {A, vectors, values}, n_in = 3 and
// variant kEigFromPair; its owner gets out2. Off under STANLI_NO_EIGEN_SHARE.
int share_symmetric_eigensolves(Graph& g);

}  // namespace stanli

#endif
