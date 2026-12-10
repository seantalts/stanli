// The stage of each StanLIR value: when its inputs are first all known, and
// so how often an op that computes it needs to run (once per build, once
// per data set, once per gradient, or once per trip of a loop).
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include <stanli/stanlir.hpp>

namespace stanli {
namespace ir {

// Two independent facts about a value. `kind` is the latest input class it
// reads: constants only (Build), data too (Data, known at prep), or a
// parameter (Gradient). `loop` is the innermost For or While whose trips it
// varies with (its induction value, a carried value, or a value computed
// from them), and `depth` that loop's nesting depth (1 for an outermost
// loop); kNone and 0 when the value is the same on every trip of every
// enclosing loop. Loops nested deeper than LoopLevel::kCount share the
// deepest depth: a value that varies with one of them varies with all.
struct Stage {
  enum Kind : uint8_t { Build, Data, Gradient } kind = Build;
  uint32_t loop = kNone;
  uint16_t depth = 0;
};

// The rate at which the value changes, a total order: by depth, then kind.
// Build < Data < Gradient < (depth 1: Build < Data < Gradient) < depth 2 ...
bool operator<(Stage a, Stage b);

// A loop's row in StageMap's tables: its nesting depth (0 for an outermost
// loop), or the last row for a loop nested deeper than the tables.
class LoopLevel {
 public:
  static constexpr uint16_t kCount = 64;
  explicit LoopLevel(uint16_t depth)
      : at_(depth < kCount ? depth : kCount - 1) {}
  uint16_t index() const { return at_; }
  uint64_t bit() const { return uint64_t{1} << at_; }
  // The bits of this loop and of the loops around it.
  uint64_t through() const { return bit() | (bit() - 1); }

 private:
  uint16_t at_;
};

// The stages of one function's values, computed once.
class StageMap {
 public:
  StageMap(const Module& m, uint32_t fn_idx);
  Stage of(ValueId v) const;
  // Whether derivatives flow through v: it reads a parameter and is real.
  bool active(ValueId v) const;
  // Whether op `oi` must stay where it is: an effect (print, reject, fatal
  // error, RNG, target term) or an op that may throw.
  bool pinned(uint32_t oi) const;

 private:
  const Module& m_;
  std::vector<uint8_t> kind_;      // per value
  std::vector<uint64_t> loops_;    // per value: bit d-1 for each depth d
  std::vector<uint32_t> loop_at_;  // per value: the loop at its depth
  std::array<uint32_t, LoopLevel::kCount> owner_;  // loop ops, while walking
  void walk(uint32_t r, uint16_t depth);
  void op(uint32_t oi, uint16_t depth);
  void join(ValueId to, ValueId from, uint64_t drop);
  bool set(ValueId v, uint8_t kind, uint64_t loops);
  bool changed_ = false;
};

}  // namespace ir
}  // namespace stanli
