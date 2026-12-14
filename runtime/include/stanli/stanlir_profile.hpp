// The interpreter's op profiler: where a StanLIR program's evaluation time
// goes, op by op.
//
// When profiling is on (set_profiling, or the developer switch
// STANLI_PROFILE=1), every StanLirRunner built afterwards interprets (no
// JIT) and counts, for each op of its module, how often it ran, its time
// with and without the ops nested in it (for scalar-executed ops; block-loop
// body ops record lane counts while timing accrues to the enclosing For), and
// the tape elements it pushed and popped; for each loop, its trips. The
// bytecode VM emits profiling opcodes only when profiling is enabled, so
// unprofiled bytecode contains no profiling opcodes (runtime checks prof_
// at runner entry/exit, in planned block loops, and on the cold 64-bit
// fallback path).
//
// Counters live per runner (OpProfile) and are merged per program when a
// report is made, so chains and solver copies profile without locks. A
// report reads them while no runner of the program is evaluating.
// profile_text and profile_json aggregate by op kind, sub-op and kernel,
// by loop, and list the work that is not an op (the reverse sweep's
// adjoint array, compensation cells); docs/hacking.md describes the output.
#ifndef STANLI_STANLIR_PROFILE_HPP
#define STANLI_STANLIR_PROFILE_HPP

#include <stanli/stanlir.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#elif defined(__x86_64__)
#include <x86intrin.h>
#endif

namespace stanli {
namespace ir {

// A cheap monotonic tick: the virtual counter on arm64, the TSC on x86-64,
// steady_clock elsewhere. profile_tick_ns() converts.
inline uint64_t profile_ticks() noexcept {
#if defined(__aarch64__) && !defined(_MSC_VER)
  uint64_t v;
  asm volatile("mrs %0, cntvct_el0" : "=r"(v));
  return v;
#elif defined(__x86_64__) || defined(_M_X64)
  return __rdtsc();
#else
  return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
#endif
}
double profile_tick_ns();

// Per op of the module: executions (a block loop's op counts once per live
// lane), ticks with the nested ops (ticks) and without them (self), trips
// of a For or While, and the f64 and control (bit and trip) tape elements
// that the op itself pushed, and popped or read.
struct OpStat {
  uint64_t count = 0, ticks = 0, self = 0, trips = 0;
  int64_t push_f64 = 0, pop_f64 = 0, push_ctl = 0, pop_ctl = 0;
};

// Per function of the module: evaluations, their ticks, and the adjoint
// array elements zeroed before each reverse sweep (outside any op).
struct FnStat {
  uint64_t runs = 0, ticks = 0, zero_ticks = 0;
  int64_t zeroed = 0;
};

class ProfileScope;

// One runner's counters. Only the runner's thread writes them.
class OpProfile {
 public:
  OpProfile(size_t n_ops, size_t n_fns) : n_ops_(n_ops), op(n_fns), fn(n_fns) {}
  // Function fn's counters, per op of the module (two functions may run
  // the same ops: a forward is built around its plain function's).
  OpStat* ops_of(uint32_t f) {
    if (op[f].empty()) op[f].resize(n_ops_);
    return op[f].data();
  }

 private:
  size_t n_ops_;

 public:
  std::vector<std::vector<OpStat>> op;  // per function; empty until it runs
  std::vector<FnStat> fn;
  // While the interpreter runs: the function's counters, the op whose
  // nested ops are running, and the tick at which the last op ended.
  OpStat* cur = nullptr;
  ProfileScope* parent = nullptr;
  uint64_t last = 0;
};

// Times one op, from the end of the previous op (or the start of its
// region) to its own end, so one clock read per op. The op's own time and
// tape are what remains after the ops nested in it.
class ProfileScope {
 public:
  ProfileScope(OpProfile* p, uint32_t oi, const TapeArena& t, uint64_t weight)
      : p_(*p),
        s_(p->cur[oi]),
        up_(p->parent),
        t_(t),
        t0_(p->last),
        weight_(weight) {
    mark(at_);
    p->parent = this;
  }
  ~ProfileScope() {
    const uint64_t t1 = profile_ticks();
    p_.last = t1;
    p_.parent = up_;
    const uint64_t d = t1 - t0_;
    s_.count += weight_;
    s_.ticks += d;
    s_.self += d - std::min(d, kid_ticks_);
    int64_t now[4];
    mark(now);
    int64_t self[4];
    for (int k = 0; k < 4; ++k) {
      const int64_t incl = now[k] - at_[k];
      self[k] = incl - kid_[k];
      if (up_) up_->kid_[k] += incl;
    }
    if (up_) up_->kid_ticks_ += d;
    // A push raises the top, a pop lowers it, and a read lowers the cursor.
    if (self[0] > 0)
      s_.push_f64 += self[0];
    else
      s_.pop_f64 -= self[0];
    if (self[2] > 0)
      s_.push_ctl += self[2];
    else
      s_.pop_ctl -= self[2];
    s_.pop_f64 -= self[1];
    s_.pop_ctl -= self[3];
  }
  ProfileScope(const ProfileScope&) = delete;
  ProfileScope& operator=(const ProfileScope&) = delete;

 private:
  void mark(int64_t* m) const {
    m[0] = t_.f64_top;
    m[1] = t_.f64_cursor;
    m[2] = t_.bit_top + t_.trip_top;
    m[3] = t_.bit_cursor + t_.trip_cursor;
  }
  OpProfile& p_;
  OpStat& s_;
  ProfileScope* const up_;
  const TapeArena& t_;
  const uint64_t t0_, weight_;
  int64_t at_[4];
  uint64_t kid_ticks_ = 0;
  int64_t kid_[4] = {0, 0, 0, 0};
};

// Turns profiling on or off for runners built afterwards, in every build.
// Without a call, profiling() follows the developer switch STANLI_PROFILE.
void set_profiling(bool on);
bool profiling();

// The counters of a new runner of `module`, registered for reports.
// `program` names the program in them (island, callback, function, ...);
// the functions are named by their role in `ad`, `plain_fn` and `wa_fn`.
std::shared_ptr<OpProfile> profile_open(std::shared_ptr<const Module> module,
                                        const std::string& program,
                                        const AdResult& ad, uint32_t plain_fn,
                                        uint32_t wa_fn);

// One row of a report: an op, or the ops of one key (kind, sub-op or
// kernel) added together. Counts and times are totals over `runs`
// evaluations of the function.
struct ProfileRow {
  uint32_t op = kNone;    // the op (kNone for a key's row)
  std::string key;        // e.g. "Binary.Mul", "CallKernel normal_lpdf bwd"
  uint32_t loop = kNone;  // the innermost For or While around the op
  int depth = 0;          // loop nesting depth of the op
  uint64_t count = 0, trips = 0;
  double incl_ns = 0, self_ns = 0;
  int64_t elems = 0;  // elements (doubles) that the op writes or moves
  int64_t push_f64 = 0, pop_f64 = 0, push_ctl = 0, pop_ctl = 0;
  bool compensated = false;  // kCompensated
  bool comp_cell = false;    // zeroes, reads or adds to a compensation cell
  // The op's stage (stanlir_stage.hpp): -1 unknown, else 0 build, 1 data,
  // 2 gradient; stage_depth the loop depth of the stage.
  int stage = -1, stage_depth = -1;
};

struct ProfileLoop {
  uint32_t op = kNone;
  uint32_t parent = kNone;  // the enclosing loop
  int depth = 0;
  uint64_t runs = 0, trips = 0, ops = 0;  // ops: executed inside, nested too
  double incl_ns = 0;
  std::vector<ProfileRow> top;  // the keys inside it with the most self time
};

struct ProfileFunction {
  std::string program;  // "function", "callback", ...
  int program_id = 0;   // distinguishes programs of the same kind
  std::string role;     // "forward", "reverse", "values", "write_array"
  uint32_t fn = kNone;
  uint64_t runs = 0;
  double ns = 0;  // time in the function, all runs
  double zero_ns = 0;
  int64_t zeroed = 0;  // adjoint array elements zeroed before the sweeps
  bool has_stage = false;
  std::vector<ProfileRow> ops;     // every op that ran, by op index
  std::vector<ProfileRow> keys;    // per key, by self time
  std::vector<ProfileLoop> loops;  // by op index
};

// The counters of every program so far, merged per program.
std::vector<ProfileFunction> profile_snapshot();
// Zeroes every counter.
void profile_reset();
// A table per function: the top `top` keys, ops and loops by time, then the
// tape, the adjoint zeroing, the compensated work and, when stages are
// known, the ops that run more often than their stage.
std::string profile_text(const std::vector<ProfileFunction>& fns, int top = 12);
// One JSON object per line: a "function" line, then its "op" and "loop"
// lines (tools/profile_report.py reads them).
std::string profile_json(const std::vector<ProfileFunction>& fns);
// profile_text through the diagnostic sink, and profile_json to `json_path`
// (empty: the developer switch STANLI_PROFILE_OUT, if set). Called at exit
// as well when the switch turned profiling on, for runs since the last
// report.
void profile_report(const std::string& json_path = "");

}  // namespace ir
}  // namespace stanli

#endif
