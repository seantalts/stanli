// Telling a rejected point from a bug.
#ifndef STANLI_REJECTION_HPP
#define STANLI_REJECTION_HPP

#include <stdexcept>

namespace stanli {

// Any std::logic_error other than Stan Math's argument/size exceptions is
// stanli's own invariant failing: a bug, which must be reported as an
// internal error rather than a model domain error.
inline bool is_internal_error(const std::exception& e) {
  return dynamic_cast<const std::logic_error*>(&e) != nullptr &&
         dynamic_cast<const std::domain_error*>(&e) == nullptr &&
         dynamic_cast<const std::invalid_argument*>(&e) == nullptr &&
         dynamic_cast<const std::out_of_range*>(&e) == nullptr &&
         dynamic_cast<const std::length_error*>(&e) == nullptr;
}

// What a model's fatal_error() throws, and what stanli throws for a
// construct that it cannot evaluate at run time. Stan's algorithms reject a
// point only on std::domain_error (matching base_hamiltonian.hpp and bfgs.hpp),
// so these end the run with their message instead of rejecting the point.
class FatalError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// Single policy for whether an algorithm may reject a proposed point on `e`.
// Only std::domain_error is a recoverable rejection; every other exception
// (FatalError, std::out_of_range, std::invalid_argument, std::length_error,
// std::bad_alloc, internal std::logic_error invariants, ...) ends the run.
inline bool rejects_point(const std::exception& e) {
  return dynamic_cast<const std::domain_error*>(&e) != nullptr;
}

// Whether an algorithm must pass `e` up rather than reject the point.
inline bool ends_run(const std::exception& e) { return !rejects_point(e); }

}  // namespace stanli

#endif
