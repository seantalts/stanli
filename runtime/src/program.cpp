// Compaction over a compiled register program (program.hpp).
//
// The MIR spells an initialized local as its language-level default fill
// followed by a copy of the initializer, and copies values again through
// return temporaries. Native C++ optimization removes that bookkeeping. A
// register program otherwise pays it on every call, and an island pays for it
// twice: once in the forward instruction stream, once in the register file the
// generated backward (adjoint.cpp) sizes and reads.
//
// A fill whose registers are all overwritten before the next read or
// control-flow edge goes away. A copy whose destination has no other writer
// and whose source is never written again goes away, and later reads of the
// destination are pointed at the source -- the same test gen_adjoint applies
// before letting the two registers share an adjoint cell. What that leaves
// unreferenced is renumbered out of the register file.
//
// Ranges are the constraint throughout: several opcodes read or write runs of
// consecutive registers, and every such run has to stay consecutive. So a copy
// is refused when its block starts or ends strictly inside a range, and the
// renumbering only drops registers nothing names.
#include <stanli/debug_switch.hpp>
#include <stanli/builtin_registry.hpp>
#include <stanli/island.hpp>
#include <stanli/program.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <vector>

namespace stanli {

void throw_dyn_index_error(uint8_t label, double raw, int32_t len) {
  const char* stan_label = label == kDynIndexVector  ? "vector[uni] indexing"
                           : label == kDynIndexArray ? "array[uni, ...] index"
                                                     : nullptr;
  if (stan_label && std::isfinite(raw) && std::trunc(raw) == raw &&
      std::fabs(raw) <= std::numeric_limits<int32_t>::max())
    throw ProgramIndexError(
        index_out_of_range_message(stan_label, len, static_cast<int64_t>(raw)));
  throw ProgramIndexError();
}

namespace {

struct Span {
  int reg;
  int len;
};

template <typename F>
void each_write(const Program& p, const Program::Instr& I, F fn) {
  if (I.code == Program::CALL) {
    const Program::Call& c = p.calls[(size_t)I.a];
    fn(Span{c.out, c.out_len});
    fn(Span{c.scratch, c.scratch_len});
    return;
  }
  if (I.code == Program::TRANSFORM) {
    const Program::Transform& tr = p.transforms[(size_t)I.a];
    fn(Span{tr.out, tr.out_len});
    fn(Span{tr.jac, 1});
    return;
  }
  const int len = program_output_len(I);
  if (len > 0) fn(Span{I.dst, len});
}

template <typename F>
void each_read(const Program& p, const Program::Instr& I, F fn) {
  if (I.code == Program::DYN_INDEX) {
    fn(Span{I.a + I.c, I.len});
    fn(Span{I.b, 1});
    return;
  }
  if (I.code == Program::CALL) {
    const Program::Call& c = p.calls[(size_t)I.a];
    for (int j = 0; j < c.n_in; ++j) fn(Span{c.in[j], c.in_len[j]});
    return;
  }
  if (I.code == Program::TRANSFORM) {
    const Program::Transform& tr = p.transforms[(size_t)I.a];
    for (int k = 0; k < tr.n_in; ++k) fn(Span{tr.in[k], tr.in_len[k]});
    return;
  }
  if (I.code == Program::DENSITY) {
    const int arity = program_density_arity(I.len);
    if (arity > 3) {
      fn(Span{I.a, arity});
      return;
    }
    fn(Span{I.a, 1});
    if (arity > 1) fn(Span{I.b, 1});
    if (arity > 2) fn(Span{I.c, 1});
    return;
  }
  if (I.code == Program::PRINT || I.code == Program::REJECT) {
    const Program::Message& message = p.messages[(size_t)I.a];
    for (size_t k = 0; k < message.value_reg.size(); ++k)
      fn(Span{message.value_reg[k], message.value_len[k]});
    return;
  }
  const ProgramOpSpec& spec = program_spec_of(I);
  if (spec.has(kProgramNoInputs)) return;
  fn(Span{I.a, program_input_len(I, 0)});
  if (spec.has(kProgramReadB)) fn(Span{I.b, program_input_len(I, 1)});
  if (spec.has(kProgramReadC)) fn(Span{I.c, program_input_len(I, 2)});
}

void remap(Program::Call& c, const std::vector<int>& m) {
  for (int j = 0; j < c.n_in; ++j)
    if (c.in_len[j] > 0) c.in[j] = m[(size_t)c.in[j]];
  if (c.out_len > 0) c.out = m[(size_t)c.out];
  if (c.scratch_len > 0) c.scratch = m[(size_t)c.scratch];
}

void remap(Program::Transform& tr, const std::vector<int>& m) {
  for (int k = 0; k < tr.n_in; ++k)
    if (tr.in_len[k] > 0) tr.in[k] = m[(size_t)tr.in[k]];
  if (tr.out_len > 0) tr.out = m[(size_t)tr.out];
  tr.jac = m[(size_t)tr.jac];
}

void remap(Program::Message& message, const std::vector<int>& m) {
  for (size_t k = 0; k < message.value_reg.size(); ++k)
    if (message.value_len[k] > 0)
      message.value_reg[k] = m[(size_t)message.value_reg[k]];
}

void remap(Program::Instr& I, const std::vector<int>& m) {
  if (I.code == Program::CALL || I.code == Program::TRANSFORM) return;
  const ProgramOpSpec& spec = program_spec_of(I);
  if (program_output_len(I) > 0) I.dst = m[(size_t)I.dst];
  if (spec.has(kProgramNoInputs)) return;
  I.a = m[(size_t)I.a];
  if (I.code == Program::DENSITY) {
    const int arity = program_density_arity(I.len);
    if (arity > 1) I.b = m[(size_t)I.b];
    if (arity > 2) I.c = m[(size_t)I.c];
    return;
  }
  if (spec.has(kProgramReadB)) I.b = m[(size_t)I.b];
  if (spec.has(kProgramReadC)) I.c = m[(size_t)I.c];
}

bool branches(Program::Code code) {
  return code == Program::JZ || code == Program::JMP;
}

bool overlaps(Span lhs, Span rhs) {
  return lhs.reg < rhs.reg + rhs.len && rhs.reg < lhs.reg + lhs.len;
}

bool forwardable_producer(const Program::Instr& I) {
  // Copies already have a dedicated aliasing pass below. CALL payloads carry
  // output and scratch ranges outside Instr. Instructions without a generated
  // adjoint are outside this experiment as well: the important saving is the
  // producer/copy pair in both the forward and generated reverse streams.
  const Program::Code code = I.code;
  if (code == Program::MOV || code == Program::MOVR || code == Program::CALL ||
      code == Program::TRANSFORM)
    return false;
  const ProgramOpSpec& spec = program_spec_of(I);
  return !spec.has(kProgramNoOutput) && !spec.has(kProgramNoAdjoint);
}

// Turn
//
//   producer temporary <- ...
//   MOV[/R] destination <- temporary
//
// into a producer that writes destination directly. This is ordinary,
// model-independent copy coalescing, but it complements the forward aliasing
// pass below: that pass must keep copies into the interior of a ranged value,
// while redirecting the producer preserves the range as a range.
//
// The producer and copy must be adjacent, the temporary must be private to
// the pair, and the destination must not overlap any producer input. The last
// condition keeps a previously out-of-place ranged operation out of place and
// avoids relying on opcode-specific in-place semantics. Branch-bearing
// programs retain the old path for now so erasing the copy cannot change a
// jump target.
bool forward_adjacent_copy_destinations(
    Program& p, const std::vector<std::pair<int, int>>& seeded, bool enabled) {
  if (!enabled || debug_env("STANLI_NO_PROGRAM_DEST_FORWARD") ||
      p.code.size() < 2)
    return false;
  for (const Program::Instr& I : p.code)
    if (branches(I.code)) return false;

  const size_t n_regs = static_cast<size_t>(p.n_regs);
  std::vector<int> reads(n_regs, 0), writes(n_regs, 0);
  std::vector<size_t> last_write(n_regs, p.code.size());
  for (size_t i = 0; i < p.code.size(); ++i) {
    const Program::Instr& I = p.code[i];
    each_read(p, I, [&](Span span) {
      for (int k = 0; k < span.len; ++k) ++reads[(size_t)(span.reg + k)];
    });
    each_write(p, I, [&](Span span) {
      for (int k = 0; k < span.len; ++k) {
        const size_t reg = (size_t)(span.reg + k);
        ++writes[reg];
        last_write[reg] = i;
      }
    });
  }

  std::vector<char> externally_named(n_regs, 0);
  for (const auto& seed : seeded)
    for (int k = 0; k < seed.second; ++k)
      externally_named[(size_t)(seed.first + k)] = 1;
  for (int reg : p.out_regs) externally_named[(size_t)reg] = 1;

  std::vector<char> remove(p.code.size(), 0);
  for (size_t i = 0; i + 1 < p.code.size(); ++i) {
    Program::Instr& producer = p.code[i];
    const Program::Instr& copy = p.code[i + 1];
    if (!forwardable_producer(producer) ||
        (copy.code != Program::MOV && copy.code != Program::MOVR))
      continue;

    const int output_len = program_output_len(producer);
    const int copy_len = copy.code == Program::MOV ? 1 : copy.len;
    if (output_len <= 0 || copy_len != output_len || copy.a != producer.dst)
      continue;
    const Span temporary{producer.dst, output_len};
    const Span destination{copy.dst, copy_len};
    if (overlaps(temporary, destination)) continue;

    bool safe = true;
    // When the reverse rule needs the producer's output value, it must survive
    // in the destination until reverse. Earlier writes do not matter (the
    // original copy overwrote them), but a later write would require a
    // checkpoint copy and give the instruction straight back. Rules without
    // SaveOut consume the destination adjoint directly and may forward into a
    // repeatedly written state cell.
    const bool saves_output = program_spec_of(producer).has(kProgramSaveOut);
    for (int k = 0; k < output_len && safe; ++k) {
      const size_t src = (size_t)(temporary.reg + k);
      const size_t dst = (size_t)(destination.reg + k);
      safe = reads[src] == 1 && writes[src] == 1 && !externally_named[src] &&
             (last_write[dst] == i + 1 || !saves_output);
    }
    each_read(p, producer, [&](Span input) {
      if (overlaps(destination, input)) safe = false;
    });
    if (!safe) continue;

    producer.dst = copy.dst;
    remove[i + 1] = 1;
    ++i;  // A copy cannot also begin another producer/copy pair.
  }

  size_t kept = 0;
  for (char drop : remove)
    if (!drop) ++kept;
  if (kept == p.code.size()) return false;
  std::vector<Program::Instr> code;
  code.reserve(kept);
  for (size_t i = 0; i < p.code.size(); ++i)
    if (!remove[i]) code.push_back(p.code[i]);
  p.code = std::move(code);
  p.fast.clear();  // built for the old code
  return true;
}

// inv_logit over a container, as the OP_INV_LOGIT kernel spells stan-math's
// Matrix<var> overload: no sign branch, an inf guard.
template <typename T>
T inv_logit_range(const T& x) {
  if constexpr (std::is_same_v<T, double>) {
    const double e = std::exp(x);
    return std::isinf(e) ? 1.0 : e / (1.0 + e);
  } else {
    const double u = stan::math::value_of(x);
    const double v = inv_logit_range(u);
    T arg = x;
    return stan::math::make_callback_var(v, [arg, u, v](auto&& vi) mutable {
      arg.adj() += vi.adj() * logistic_slope(u, v);
    });
  }
}

template <int32_t SA, int32_t SB, int32_t SC, typename T, typename Rule>
void strided(const Program::Instr& I, T* reg, Rule rule) {
  for (int32_t k = 0; k < I.len; ++k)
    rule(reg[(size_t)(I.dst + k)], reg[(size_t)(I.a + SA * k)],
         reg[(size_t)(I.b + SB * k)], reg[(size_t)(I.c + SC * k)]);
}

// The rule over the elements. Unit and zero strides are compile-time on the
// double path, so the loops vectorize. The var replay takes one loop,
// descending, so its tape unwinds a broadcast operand's adjoint ascending,
// the order the graph kernels and stan-math's container overloads
// accumulate in.
template <int Arity, typename T, typename Rule>
void each(const Program::Instr& I, T* reg, int32_t sa, int32_t sb, int32_t sc,
          Rule rule) {
  if constexpr (!std::is_same_v<T, double>) {
    for (int32_t k = I.len; k-- > 0;)
      rule(reg[(size_t)(I.dst + k)], reg[(size_t)(I.a + sa * k)],
           reg[(size_t)(I.b + sb * k)], reg[(size_t)(I.c + sc * k)]);
  } else if constexpr (Arity == 1) {
    if (sa)
      strided<1, 0, 0>(I, reg, rule);
    else
      strided<0, 0, 0>(I, reg, rule);
  } else if constexpr (Arity == 2) {
    switch (sa * 2 + sb) {
      case 0:
        return strided<0, 0, 0>(I, reg, rule);
      case 1:
        return strided<0, 1, 0>(I, reg, rule);
      case 2:
        return strided<1, 0, 0>(I, reg, rule);
      default:
        return strided<1, 1, 0>(I, reg, rule);
    }
  } else {
    switch (sa * 4 + sb * 2 + sc) {
      case 0:
        return strided<0, 0, 0>(I, reg, rule);
      case 1:
        return strided<0, 0, 1>(I, reg, rule);
      case 2:
        return strided<0, 1, 0>(I, reg, rule);
      case 3:
        return strided<0, 1, 1>(I, reg, rule);
      case 4:
        return strided<1, 0, 0>(I, reg, rule);
      case 5:
        return strided<1, 0, 1>(I, reg, rule);
      case 6:
        return strided<1, 1, 0>(I, reg, rule);
      default:
        return strided<1, 1, 1>(I, reg, rule);
    }
  }
}

template <typename T>
void run_range(const Program::Instr& I, T* reg) {
  const int32_t sa = program_input_len(I, 0) > 1 ? 1 : 0;
  const int32_t sb = program_reads(I, 1) && program_input_len(I, 1) > 1 ? 1 : 0;
  const int32_t sc = program_reads(I, 2) && program_input_len(I, 2) > 1 ? 1 : 0;
  const uint8_t law = I.law;
  auto unary = [&](auto rule) { each<1>(I, reg, sa, sb, sc, rule); };
  auto binary = [&](auto rule) { each<2>(I, reg, sa, sb, sc, rule); };
  auto ternary = [&](auto rule) { each<3>(I, reg, sa, sb, sc, rule); };
  switch (program_rule(I)) {
    case Program::ADD:
      binary([](T& o, const T& a, const T& b, const T&) { o = a + b; });
      break;
    case Program::SUB:
      binary([](T& o, const T& a, const T& b, const T&) { o = a - b; });
      break;
    case Program::MUL:
      binary([](T& o, const T& a, const T& b, const T&) { o = a * b; });
      break;
    case Program::DIV:
      binary([](T& o, const T& a, const T& b, const T&) { o = a / b; });
      break;
    case Program::POW:
      binary([law](T& o, const T& a, const T& b, const T&) {
        o = program_pow(law, a, b);
      });
      break;
    case Program::FMAX:
      binary([law](T& o, const T& a, const T& b, const T&) {
        o = program_extremum(true, law, a, b);
      });
      break;
    case Program::FMIN:
      binary([law](T& o, const T& a, const T& b, const T&) {
        o = program_extremum(false, law, a, b);
      });
      break;
    case Program::NEG:
      unary([](T& o, const T& a, const T&, const T&) { o = -a; });
      break;
#define STANLI_PROGRAM_UNARY_RANGED(code, fn, reads, pullback) \
  case Program::code:                                          \
    unary([](T& o, const T& a, const T&, const T&) {           \
      if constexpr (Program::code == Program::INV_LOGIT)       \
        o = inv_logit_range(a);                                \
      else                                                     \
        o = stan::math::fn(a);                                 \
    });                                                        \
    break;
      STANLI_PROGRAM_UNARY_LIST(STANLI_PROGRAM_UNARY_RANGED)
#undef STANLI_PROGRAM_UNARY_RANGED
    case Program::LSE2:
      binary([](T& o, const T& a, const T& b, const T&) {
        o = stan::math::log_sum_exp(a, b);
      });
      break;
    case Program::LOG_DIFF_EXP:
      binary([](T& o, const T& a, const T& b, const T&) {
        o = stan::math::log_diff_exp(a, b);
      });
      break;
    case Program::LMULTIPLY:
      binary([](T& o, const T& a, const T& b, const T&) {
        o = stan::math::multiply_log(a, b);
      });
      break;
    case Program::LOG_MIX:
      ternary([](T& o, const T& a, const T& b, const T& c) {
        o = stan::math::log_mix(a, b, c);
      });
      break;
    case Program::FMA:
      ternary([](T& o, const T& a, const T& b, const T& c) {
        o = stan::math::fma(a, b, c);
      });
      break;
    default:
      throw std::logic_error("run_range: unknown sub-opcode");
  }
}

}  // namespace

void run_elementwise_range(const Program::Instr& I, double* reg) {
  run_range(I, reg);
}

void run_elementwise_range(const Program::Instr& I, stan::math::var* reg) {
  run_range(I, reg);
}

namespace {

// Program::RUN: the opcodes whose scalar rule a run may repeat. None reads
// `c`, jumps, calls or reads a range.
bool run_lane_code(Program::Code code) {
  switch (code) {
    case Program::ADD:
    case Program::SUB:
    case Program::MUL:
    case Program::DIV:
    case Program::NEG:
#define STANLI_RUN_UNARY_CODE(code, fn, reads, pullback) case Program::code:
      STANLI_PROGRAM_UNARY_LIST(STANLI_RUN_UNARY_CODE)
#undef STANLI_RUN_UNARY_CODE
      return true;
    default:
      return false;
  }
}

bool run_binary_code(Program::Code code) {
  return code == Program::ADD || code == Program::SUB || code == Program::MUL ||
         code == Program::DIV;
}

// A header replaces at least this many dispatches. A run costs one call and
// a switch on its opcode and fields. With four lanes, that made
// stanguide_map_rect_logistic's gradient 1-1.5% slower on 2026-12-05
// (Apple M-series, STANLI_NO_PROGRAM_RUNS against the default); aalto_gpareto's
// runs of 10 and 12 lanes save about 16%.
constexpr int kMinProgramRun = 8;

// The lanes of a forward RUN header, ascending, each with the scalar rule
// over the register file. With Local, dst and a name one cell that no other
// field of the run touches (fuse_program_runs checks it), so it is held in
// a local and stored once; only rules that cannot throw get that form,
// so every earlier lane's write is in the file when a lane throws.
template <Program::Code C, bool Local>
void fwd_run_lanes(const Program::Instr& H, double* reg) {
  const int32_t n = H.c;
  const int32_t sd = (H.bcast & kRunStepDst) ? 1 : 0;
  const int32_t sa = (H.bcast & kRunStepA) ? 1 : 0;
  const int32_t sb = (H.bcast & kRunStepB) ? 1 : 0;
  int32_t d = H.dst, a = H.a, b = H.b;
  double acc = Local ? reg[H.dst] : 0.0;
  for (int32_t k = 0; k < n; ++k) {
    double& rd = Local ? acc : reg[d];
    const double& ra = Local ? acc : reg[a];
    if constexpr (C == Program::ADD || C == Program::SUB || C == Program::MUL ||
                  C == Program::DIV)
      program_binary_rule<C>(rd, ra, reg[b]);
    else
      program_unary_rule<C>(rd, ra);
    d += sd;
    a += sa;
    b += sb;
  }
  if constexpr (Local) reg[H.dst] = acc;
}

template <Program::Code C>
void fwd_run_dispatch(const Program::Instr& H, double* reg) {
  if (H.bcast & kRunLocalDstA)
    fwd_run_lanes<C, true>(H, reg);
  else
    fwd_run_lanes<C, false>(H, reg);
}

bool run_field_touches(int32_t base, int32_t step, int32_t n, int32_t cell) {
  const int64_t last = (int64_t)base + (int64_t)step * (n - 1);
  return cell >= std::min<int64_t>(base, last) &&
         cell <= std::max<int64_t>(base, last);
}

// Forward runs over the final code. No lane after the first may be a jump
// target, so a jump lands on a header or outside every run.
bool fuse_forward_runs(const Program& p, std::vector<Program::Instr>& fast) {
  const auto& code = p.code;
  const size_t n_code = code.size();
  std::vector<char> target(n_code + 1, 0);
  for (const auto& I : code)
    if ((I.code == Program::JZ || I.code == Program::JMP) && I.dst >= 0 &&
        (size_t)I.dst <= n_code)
      target[(size_t)I.dst] = 1;
  bool any = false;
  for (size_t i = 0; i + 1 < n_code;) {
    const Program::Instr& h = code[i];
    if (!run_lane_code(h.code)) {
      ++i;
      continue;
    }
    const auto same = [&](const Program::Instr& x) {
      return x.code == h.code && x.len == h.len && x.sub == h.sub &&
             x.bcast == h.bcast && x.law == h.law;
    };
    const Program::Instr& l1 = code[i + 1];
    const int64_t sd = (int64_t)l1.dst - h.dst;
    const int64_t sa = (int64_t)l1.a - h.a;
    const int64_t sb = (int64_t)l1.b - h.b;
    const auto step_ok = [](int64_t s) { return s == 0 || s == 1; };
    size_t j = i + 1;
    if (step_ok(sd) && step_ok(sa) && step_ok(sb))
      while (j < n_code && !target[j] && same(code[j]) &&
             (int64_t)code[j].dst - code[j - 1].dst == sd &&
             (int64_t)code[j].a - code[j - 1].a == sa &&
             (int64_t)code[j].b - code[j - 1].b == sb)
        ++j;
    const int32_t n = static_cast<int32_t>(j - i);
    if (n < kMinProgramRun) {
      ++i;
      continue;
    }
    Program::Instr H = h;
    H.code = Program::RUN;
    H.sub = static_cast<uint8_t>(h.code);
    H.bcast = static_cast<uint8_t>((sd ? kRunStepDst : 0) |
                                   (sa ? kRunStepA : 0) | (sb ? kRunStepB : 0));
    H.c = n;
    // An in-place chain `x = x op b[k]`: x may live in a local when b never
    // names it. Only for the IEEE rules, which cannot throw.
    const bool binary = run_binary_code(h.code);
    if ((binary || h.code == Program::NEG) && sd == 0 && sa == 0 &&
        h.dst == h.a &&
        !(binary && run_field_touches(h.b, (int32_t)sb, n, h.dst)))
      H.bcast |= kRunLocalDstA;
    fast[i] = H;
    any = true;
    i = j;
  }
  return any;
}

uint8_t run_step_bits(int64_t step) {
  return step == 1 ? kRunStepUp : step == -1 ? kRunStepDown : kRunStepZero;
}

// Adjoint runs over the stored (execution) order. A run never crosses the
// begin or end of a segment.
bool fuse_adjoint_runs(const AdjProgram& ap, std::vector<AdjInstr>& fast) {
  const auto& code = ap.code;
  const size_t n_code = code.size();
  std::vector<char> boundary(n_code + 1, 0);
  for (const auto& segment : ap.segments) {
    if (segment.begin >= 0 && (size_t)segment.begin <= n_code)
      boundary[(size_t)segment.begin] = 1;
    if (segment.end >= 0 && (size_t)segment.end <= n_code)
      boundary[(size_t)segment.end] = 1;
  }
  bool any = false;
  for (size_t i = 0; i + 1 < n_code;) {
    const AdjInstr& h = code[i];
    if (!run_lane_code(h.code) || boundary[i + 1]) {
      ++i;
      continue;
    }
    const auto same = [&](const AdjInstr& x) {
      return x.code == h.code && x.len == h.len && x.sub == h.sub &&
             x.bcast == h.bcast && x.mask == h.mask;
    };
    const AdjInstr& l1 = code[i + 1];
    const int64_t s[6] = {(int64_t)l1.dst - h.dst, (int64_t)l1.a - h.a,
                          (int64_t)l1.b - h.b,     (int64_t)l1.vd - h.vd,
                          (int64_t)l1.va - h.va,   (int64_t)l1.vb - h.vb};
    bool steps_ok = true;
    for (int64_t step : s) steps_ok &= step >= -1 && step <= 1;
    size_t j = i + 1;
    if (steps_ok)
      while (j < n_code && !boundary[j] && same(code[j]) &&
             (int64_t)code[j].dst - code[j - 1].dst == s[0] &&
             (int64_t)code[j].a - code[j - 1].a == s[1] &&
             (int64_t)code[j].b - code[j - 1].b == s[2] &&
             (int64_t)code[j].vd - code[j - 1].vd == s[3] &&
             (int64_t)code[j].va - code[j - 1].va == s[4] &&
             (int64_t)code[j].vb - code[j - 1].vb == s[5])
        ++j;
    const int32_t n = static_cast<int32_t>(j - i);
    if (n < kMinProgramRun) {
      ++i;
      continue;
    }
    AdjInstr H = h;
    H.code = Program::RUN;
    H.sub = static_cast<uint8_t>(h.code);
    H.mask = static_cast<uint8_t>(
        run_step_bits(s[0]) | (run_step_bits(s[1]) << 2) |
        (run_step_bits(s[2]) << 4) | (run_step_bits(s[3]) << 6));
    H.bcast =
        static_cast<uint8_t>(run_step_bits(s[4]) | (run_step_bits(s[5]) << 2));
    H.c = n;
    // One adjoint cell that only some fields name may live in a local. The
    // fields a rule touches are dst and a, and b for a binary rule.
    const bool binary = run_binary_code(h.code);
    const int32_t sd = (int32_t)s[0], sa = (int32_t)s[1], sb = (int32_t)s[2];
    if (sd == 0 && sa == 0 && h.dst == h.a &&
        !(binary && run_field_touches(h.b, sb, n, h.dst))) {
      H.bcast |= kRunLocalDst | kRunLocalA;
    } else if (binary && sb == 0 && !run_field_touches(h.dst, sd, n, h.b) &&
               !run_field_touches(h.a, sa, n, h.b)) {
      H.bcast |= kRunLocalB;
    } else if (sa == 0 && !run_field_touches(h.dst, sd, n, h.a) &&
               !(binary && run_field_touches(h.b, sb, n, h.a))) {
      H.bcast |= kRunLocalA;
    }
    fast[i] = H;
    any = true;
    i = j;
  }
  return any;
}

}  // namespace

__attribute__((noinline)) void run_program_run(const Program::Instr& H,
                                               double* reg) {
  switch (static_cast<Program::Code>(H.sub)) {
    case Program::ADD:
      return fwd_run_dispatch<Program::ADD>(H, reg);
    case Program::SUB:
      return fwd_run_dispatch<Program::SUB>(H, reg);
    case Program::MUL:
      return fwd_run_dispatch<Program::MUL>(H, reg);
    case Program::DIV:
      return fwd_run_dispatch<Program::DIV>(H, reg);
    case Program::NEG:
      return fwd_run_dispatch<Program::NEG>(H, reg);
#define STANLI_RUN_UNARY(code, fn, reads, pullback) \
  case Program::code:                               \
    return fwd_run_lanes<Program::code, false>(H, reg);
      STANLI_PROGRAM_UNARY_LIST(STANLI_RUN_UNARY)
#undef STANLI_RUN_UNARY
    default:
      throw std::logic_error("run_program_run: opcode outside the run list");
  }
}

void fuse_program_runs(IslandProg& p) {
  p.fast.clear();
  p.adj.fast.clear();
  if (debug_env("STANLI_NO_PROGRAM_RUNS") || debug_env("STANLI_NO_NATIVE_ADJ"))
    return;
  std::vector<Program::Instr> fast = p.code;
  if (fuse_forward_runs(p, fast)) p.fast = std::move(fast);
  std::vector<AdjInstr> adj_fast = p.adj.code;
  if (fuse_adjoint_runs(p.adj, adj_fast)) p.adj.fast = std::move(adj_fast);
}

std::vector<std::pair<int, int>> used_program_inputs(
    const Program& p, const std::vector<std::pair<int, int>>& inputs) {
  for (const auto& instr : p.code)
    if (program_spec_of(instr).has(kProgramNoAdjoint) &&
        instr.code != Program::JZ && instr.code != Program::JMP)
      return inputs;
  std::vector<char> read((size_t)p.n_regs, false);
  for (const auto& instr : p.code)
    each_read(p, instr, [&](Span span) {
      for (int i = 0; i < span.len; ++i) read[(size_t)(span.reg + i)] = true;
    });
  for (int reg : p.out_regs) read[(size_t)reg] = true;
  auto result = inputs;
  for (auto& input : result) {
    const int end = input.first + input.second;
    int first = input.first, last = end;
    while (first < last && !read[(size_t)first]) ++first;
    while (last > first && !read[(size_t)(last - 1)]) --last;
    // Keep entirely unread descriptors in this conservative optimization.
    if (first < last) input = {first, last - first};
  }
  return result;
}

// Delay a constant range initialization until a path actually touches it.
// Every read AND write constrains the destination: sinking across a partial
// write would erase that write. Both positions must be outside cycles, so the
// move cannot turn one initialization into one per iteration. No registers,
// arithmetic, checks or effects are removed; all instruction targets remap.
bool sink_program_fills(Program& p) {
  if (debug_env("STANLI_NO_FILL_SINK")) return false;
  const int n = static_cast<int>(p.code.size());
  if (n == 0 || n > 2048) return false;
  std::vector<std::vector<int>> pred((size_t)n + 1);
  std::vector<bool> cyclic((size_t)n + 1, false);
  bool has_fill = false;
  for (int pc = 0; pc < n; ++pc) {
    const auto& I = p.code[(size_t)pc];
    has_fill = has_fill || I.code == Program::FILL;
    if (program_code_spec(I.code).has(kProgramNoAdjoint) &&
        I.code != Program::JZ && I.code != Program::JMP &&
        I.code != Program::DYN_SET && I.code != Program::DYN_LSE_RANGE &&
        I.code != Program::PRINT && I.code != Program::REJECT)
      return false;
    if (branches(I.code)) {
      if (I.dst < 0 || I.dst > n) return false;
      pred[(size_t)I.dst].push_back(pc);
      // Any cycle through an instruction crosses its position in at least
      // one back edge. Marking the whole interval can only refuse extra moves.
      if (I.dst <= pc)
        std::fill(cyclic.begin() + I.dst, cyclic.begin() + pc + 1, true);
    }
    if (I.code != Program::JMP) pred[(size_t)pc + 1].push_back(pc);
  }
  if (!has_fill) return false;
  const size_t words = ((size_t)n + 64) / 64;
  using Bits = std::vector<uint64_t>;
  const auto contains = [](const Bits& bits, int i) {
    return (bits[(size_t)i / 64] & (uint64_t{1} << (i % 64))) != 0;
  };
  std::vector<Bits> dom((size_t)n + 1, Bits(words, ~uint64_t{0}));
  std::fill(dom[0].begin(), dom[0].end(), 0);
  dom[0][0] = 1;
  bool changed = true;
  while (changed) {
    changed = false;
    for (int pc = 1; pc <= n; ++pc) {
      Bits next(words, pred[(size_t)pc].empty() ? 0 : ~uint64_t{0});
      for (int before : pred[(size_t)pc])
        for (size_t w = 0; w < words; ++w) next[w] &= dom[(size_t)before][w];
      next[(size_t)pc / 64] |= uint64_t{1} << (pc % 64);
      if (next != dom[(size_t)pc]) {
        dom[(size_t)pc] = std::move(next);
        changed = true;
      }
    }
  }
  std::vector<int> destination((size_t)n, -1);
  for (int pc = 0; pc < n; ++pc) {
    const auto& I = p.code[(size_t)pc];
    if (I.code != Program::FILL || I.len <= 1 || cyclic[(size_t)pc]) continue;
    const Span range{I.dst, I.len};
    Bits common(words, ~uint64_t{0});
    bool touched = false, other_fill = false;
    for (int use = 0; use < n; ++use) {
      if (use == pc) continue;
      bool touches = false;
      const auto check = [&](Span s) {
        touches = touches || overlaps(range, s);
      };
      each_read(p, p.code[(size_t)use], check);
      each_write(p, p.code[(size_t)use], check);
      if (!touches) continue;
      other_fill = other_fill || p.code[(size_t)use].code == Program::FILL;
      touched = true;
      for (size_t w = 0; w < words; ++w) common[w] &= dom[(size_t)use][w];
    }
    for (int reg : p.out_regs) {
      if (!overlaps(range, Span{reg, 1})) continue;
      touched = true;
      for (size_t w = 0; w < words; ++w) common[w] &= dom[(size_t)n][w];
    }
    // Overlapping initializers could otherwise invalidate independent moves.
    // Unused initializations are left to a separate dead-store proof.
    if (!touched || other_fill) continue;
    for (int target = n; target > pc + 1; --target) {
      if (!cyclic[(size_t)target] && contains(common, target) &&
          contains(dom[(size_t)target], pc)) {
        destination[(size_t)pc] = target;
        break;
      }
    }
  }
  std::vector<std::vector<int>> before((size_t)n + 1);
  bool moved = false;
  for (int pc = 0; pc < n; ++pc)
    if (destination[(size_t)pc] >= 0) {
      before[(size_t)destination[(size_t)pc]].push_back(pc);
      moved = true;
    }
  if (!moved) return false;
  std::vector<int> new_pc((size_t)n + 1);
  int at = 0;
  for (int pc = 0; pc <= n; ++pc) {
    new_pc[(size_t)pc] = at;
    at += static_cast<int>(before[(size_t)pc].size());
    if (pc < n && destination[(size_t)pc] < 0) ++at;
  }
  std::vector<Program::Instr> code;
  code.reserve(p.code.size());
  for (int pc = 0; pc <= n; ++pc) {
    for (int init : before[(size_t)pc]) code.push_back(p.code[(size_t)init]);
    if (pc == n || destination[(size_t)pc] >= 0) continue;
    auto I = p.code[(size_t)pc];
    if (branches(I.code)) I.dst = new_pc[(size_t)I.dst];
    code.push_back(I);
  }
  p.code = std::move(code);
  p.fast.clear();  // built for the old code
  return true;
}

bool program_initializes_reads(const Program& p,
                               const std::vector<std::pair<int, int>>& seeded) {
  const size_t n = p.code.size();
  if (p.n_regs < 0 || n > 2048) return false;
  const size_t words = (static_cast<size_t>(p.n_regs) + 63) / 64;
  // Bound proof cost; a refusal keeps fresh, null-initialized handles.
  if (words > 1024 * 1024 / (n + 1)) return false;
  using Bits = std::vector<uint64_t>;
  const auto valid = [&](Span s) {
    return s.reg >= 0 && s.len >= 0 && s.reg <= p.n_regs &&
           s.len <= p.n_regs - s.reg;
  };
  const auto mark = [](Bits& bits, Span s) {
    for (int r = s.reg; r < s.reg + s.len; ++r)
      bits[(size_t)r / 64] |= uint64_t{1} << (r % 64);
  };
  Bits entry(words, 0);
  for (const auto& seed : seeded) {
    const Span s{seed.first, seed.second};
    if (!valid(s)) return false;
    mark(entry, s);
  }
  std::vector<std::vector<size_t>> pred(n + 1);
  std::vector<std::vector<Span>> reads(n + 1);
  std::vector<Bits> writes(n + 1, Bits(words, 0));
  for (size_t pc = 0; pc < n; ++pc) {
    const auto& I = p.code[pc];
    // The proof is only as strong as the interpreter spans above. Keep
    // unmodelled operations out; new opcodes need a span audit before reuse.
    if (program_spec_of(I).has(kProgramNoAdjoint) && I.code != Program::JZ &&
        I.code != Program::JMP && I.code != Program::DYN_SET &&
        I.code != Program::DYN_LSE_RANGE && I.code != Program::PRINT &&
        I.code != Program::REJECT)
      return false;
    if (I.code == Program::CALL && (I.a < 0 || (size_t)I.a >= p.calls.size()))
      return false;
    if ((I.code == Program::PRINT || I.code == Program::REJECT) &&
        (I.a < 0 || (size_t)I.a >= p.messages.size()))
      return false;
    if (branches(I.code)) {
      if (I.dst < 0 || (size_t)I.dst > n) return false;
      pred[(size_t)I.dst].push_back(pc);
    }
    if (I.code != Program::JMP) pred[pc + 1].push_back(pc);
    bool ok = true;
    each_read(p, I, [&](Span s) {
      ok = ok && valid(s);
      reads[pc].push_back(s);
    });
    const auto write = [&](Span s) {
      if (valid(s))
        mark(writes[pc], s);
      else
        ok = false;
    };
    if (I.code == Program::CALL) {
      const auto& call = p.calls[(size_t)I.a];
      write(Span{call.out, call.out_len});
    } else {
      each_write(p, I, write);
    }
    if (!ok) return false;
  }
  for (int reg : p.out_regs) {
    if (!valid(Span{reg, 1})) return false;
    reads[n].push_back(Span{reg, 1});
  }
  std::vector<Bits> out(n + 1, Bits(words, ~uint64_t{0}));
  const auto incoming = [&](size_t pc) {
    Bits bits = pc == 0 ? entry : Bits(words, ~uint64_t{0});
    if (pc != 0 && pred[pc].empty()) std::fill(bits.begin(), bits.end(), 0);
    for (size_t before : pred[pc])
      for (size_t w = 0; w < words; ++w) bits[w] &= out[before][w];
    return bits;
  };
  bool changed = true;
  while (changed) {
    changed = false;
    for (size_t pc = 0; pc <= n; ++pc) {
      Bits bits = incoming(pc);
      for (size_t w = 0; w < words; ++w) bits[w] |= writes[pc][w];
      if (bits != out[pc]) {
        out[pc] = std::move(bits);
        changed = true;
      }
    }
  }
  for (size_t pc = 0; pc <= n; ++pc) {
    const Bits bits = incoming(pc);
    for (Span s : reads[pc])
      for (int r = s.reg; r < s.reg + s.len; ++r)
        if (!(bits[(size_t)r / 64] & (uint64_t{1} << (r % 64)))) return false;
  }
  return true;
}

// Remove only unreachable instructions and constant stores whose value is
// overwritten on every path before any read. Arithmetic is never treated as
// dead: even a zero-seeded pullback can affect non-finite classifications.
bool elide_acyclic_program_constants(Program& p) {
  if (debug_env("STANLI_NO_CFG_DEAD_CONSTANTS")) return false;
  const size_t n = p.code.size();
  if (n == 0 || n > 2048) return false;
  bool control = false;
  size_t constants = 0;
  for (size_t pc = 0; pc < n; ++pc) {
    const auto& I = p.code[pc];
    if (branches(I.code)) {
      if (I.dst <= (int)pc || (size_t)I.dst > n) return false;
      control = true;
    } else if (program_spec_of(I).has(kProgramNoAdjoint)) {
      return false;
    }
    if (I.code == Program::CALL && (I.a < 0 || (size_t)I.a >= p.calls.size()))
      return false;
    constants += I.code == Program::CONST || I.code == Program::CONSTR ||
                 I.code == Program::FILL;
  }
  if (!control || constants * n > 1024 * 1024) return false;
  std::vector<char> reached(n + 1, false), remove(n, false), seen(n + 1);
  reached[0] = true;
  for (size_t pc = 0; pc < n; ++pc) {
    if (!reached[pc]) {
      remove[pc] = true;
      continue;
    }
    const auto& I = p.code[pc];
    if (branches(I.code)) reached[(size_t)I.dst] = true;
    if (I.code != Program::JMP) reached[pc + 1] = true;
  }
  std::vector<size_t> pending;
  for (size_t pc = 0; pc < n; ++pc) {
    const auto& initial = p.code[pc];
    if (remove[pc] ||
        (initial.code != Program::CONST && initial.code != Program::CONSTR &&
         initial.code != Program::FILL))
      continue;
    const Span cell{initial.dst, program_output_len(initial)};
    std::fill(seen.begin(), seen.end(), false);
    pending.assign(1, pc + 1);
    bool read = false;
    while (!pending.empty() && !read) {
      const size_t next = pending.back();
      pending.pop_back();
      if (seen[next]) continue;
      seen[next] = true;
      if (next == n) {
        for (int reg : p.out_regs) read |= overlaps(cell, Span{reg, 1});
        continue;
      }
      const auto& I = p.code[next];
      each_read(p, I, [&](Span s) { read |= overlaps(cell, s); });
      if (read) break;
      bool overwritten = false;
      const auto writes = [&](Span s) {
        overwritten |=
            s.reg <= cell.reg && s.reg + s.len >= cell.reg + cell.len;
      };
      if (I.code == Program::CALL) {
        const auto& call = p.calls[(size_t)I.a];
        writes(Span{call.out, call.out_len});
      } else {
        each_write(p, I, writes);
      }
      if (overwritten) continue;
      if (branches(I.code)) pending.push_back((size_t)I.dst);
      if (I.code != Program::JMP) pending.push_back(next + 1);
    }
    if (!read) remove[pc] = true;
  }
  if (std::none_of(remove.begin(), remove.end(), [](char b) { return b; }))
    return false;
  std::vector<int> new_pc(n + 1);
  std::vector<Program::Instr> code;
  code.reserve(n);
  for (size_t pc = 0; pc < n; ++pc) {
    new_pc[pc] = static_cast<int>(code.size());
    if (!remove[pc]) code.push_back(p.code[pc]);
  }
  new_pc[n] = static_cast<int>(code.size());
  for (auto& I : code)
    if (branches(I.code)) I.dst = new_pc[(size_t)I.dst];
  p.code = std::move(code);
  p.fast.clear();  // built for the old code
  return true;
}

bool elide_program_dead_constants(Program& p) {
  const size_t n = p.code.size();
  for (const auto& I : p.code)
    if (branches(I.code) && (I.dst < 0 || (size_t)I.dst > n)) return false;
  std::vector<bool> remove(n, false);
  bool changed = false;
  for (size_t pc = 0; pc < n; ++pc) {
    const auto& initial = p.code[pc];
    if (initial.code != Program::CONST) continue;
    const Span cell{initial.dst, 1};
    for (size_t next = pc + 1; next < n; ++next) {
      const auto& I = p.code[next];
      // Stop at control flow and instructions without fully modelled spans.
      // Refusing extra instructions is cheap; no cross-block liveness needed.
      if (program_spec_of(I).has(kProgramNoAdjoint)) break;
      bool read = false, written = false;
      each_read(p, I, [&](Span s) { read = read || overlaps(cell, s); });
      if (read) break;
      if (I.code == Program::CALL) {
        // Replay stores CALL scratch privately; only its output is written
        // into both the double and var register files.
        const auto& call = p.calls[(size_t)I.a];
        written = overlaps(cell, Span{call.out, call.out_len});
      } else {
        each_write(p, I,
                   [&](Span s) { written = written || overlaps(cell, s); });
      }
      if (written) {
        remove[pc] = changed = true;
        break;
      }
    }
  }
  if (!changed) return false;
  std::vector<int> new_pc(n + 1);
  std::vector<Program::Instr> code;
  code.reserve(n);
  for (size_t pc = 0; pc < n; ++pc) {
    new_pc[pc] = static_cast<int>(code.size());
    if (!remove[pc]) code.push_back(p.code[pc]);
  }
  new_pc[n] = static_cast<int>(code.size());
  for (auto& I : code)
    if (branches(I.code)) I.dst = new_pc[(size_t)I.dst];
  p.code = std::move(code);
  p.fast.clear();  // built for the old code
  return true;
}

namespace {

template <typename F>
void each_read_operand(Program& p, Program::Instr& I, F fn) {
  if (I.code == Program::DYN_INDEX) {
    fn(I.b, 1);
    return;
  }
  if (I.code == Program::PRINT || I.code == Program::REJECT) {
    Program::Message& message = p.messages[(size_t)I.a];
    for (size_t k = 0; k < message.value_reg.size(); ++k)
      fn(message.value_reg[k], message.value_len[k]);
    return;
  }
  if (I.code == Program::CALL) {
    Program::Call& c = p.calls[(size_t)I.a];
    for (int j = 0; j < c.n_in; ++j) fn(c.in[j], c.in_len[j]);
    return;
  }
  if (I.code == Program::DENSITY) {
    const int arity = program_density_arity(I.len);
    if (arity > 3) {
      fn(I.a, arity);
      return;
    }
    fn(I.a, 1);
    if (arity > 1) fn(I.b, 1);
    if (arity > 2) fn(I.c, 1);
    return;
  }
  const ProgramOpSpec& spec = program_spec_of(I);
  if (spec.has(kProgramNoInputs)) return;
  fn(I.a, program_input_len(I, 0));
  if (spec.has(kProgramReadB)) fn(I.b, program_input_len(I, 1));
  if (spec.has(kProgramReadC)) fn(I.c, program_input_len(I, 2));
}

bool copy_eligible_op(const Program& p, size_t pc) {
  const Program::Instr& I = p.code[pc];
  if (branches(I.code)) return true;
  if (!program_copy_modelled(I.code)) return false;
  // A PRINT or REJECT reads the registers that its message names and writes
  // none. A REJECT that throws ends the program; the analysis lets it fall
  // through instead, which can only keep more copies.
  if (I.code == Program::PRINT || I.code == Program::REJECT) {
    if (I.a < 0 || (size_t)I.a >= p.messages.size()) return false;
    const Program::Message& message = p.messages[(size_t)I.a];
    return message.value_reg.size() == message.value_len.size();
  }
  if (I.code == Program::CALL) return I.a >= 0 && (size_t)I.a < p.calls.size();
  return true;
}

}  // namespace

bool propagate_program_copies(Program& p,
                              const std::vector<std::pair<int, int>>& seeded) {
  if (debug_env("STANLI_NO_COPY_PROP")) return false;
  const size_t n = p.code.size();
  const int n_regs = p.n_regs;
  if (n == 0 || n_regs <= 0) return false;
  std::vector<char> is_target(n + 1, 0);
  size_t targets = 0;
  std::vector<int> call_uses(p.calls.size(), 0);
  std::vector<int> message_uses(p.messages.size(), 0);
  bool any_copy = false;
  for (size_t pc = 0; pc < n; ++pc) {
    const Program::Instr& I = p.code[pc];
    if (!copy_eligible_op(p, pc)) return false;
    if (branches(I.code)) {
      if (I.dst <= static_cast<int>(pc) || static_cast<size_t>(I.dst) > n)
        return false;
      if (!is_target[(size_t)I.dst]) ++targets;
      is_target[(size_t)I.dst] = 1;
    }
    if (I.code == Program::CALL) ++call_uses[(size_t)I.a];
    if (I.code == Program::PRINT || I.code == Program::REJECT)
      ++message_uses[(size_t)I.a];
    any_copy |= I.code == Program::MOV || I.code == Program::MOVR;
  }
  if (!any_copy) return false;
  if (static_cast<size_t>(n_regs) * (targets + 1) > (size_t{1} << 25))
    return false;
  const auto in_file = [&](int reg, int len) {
    return len >= 0 && reg >= 0 && reg + len <= n_regs;
  };
  for (const Program::Instr& I : p.code) {
    bool ok = true;
    each_write(p, I, [&](Span s) { ok = ok && in_file(s.reg, s.len); });
    each_read(p, I, [&](Span s) { ok = ok && in_file(s.reg, s.len); });
    if (!ok) return false;
  }
  for (int reg : p.out_regs)
    if (!in_file(reg, 1)) return false;
  std::vector<char> pinned((size_t)n_regs, 0);
  for (const auto& s : seeded) {
    if (s.second > 0 && !in_file(s.first, s.second)) return false;
    for (int k = 0; k < s.second; ++k) pinned[(size_t)(s.first + k)] = 1;
  }

  std::vector<int32_t> copy_of((size_t)n_regs, -1);
  std::vector<std::vector<int>> dependents((size_t)n_regs);
  std::vector<std::vector<int32_t>> arrived(n + 1);
  std::vector<char> no_op(n, 0);
  bool reachable = true;
  bool changed = false;

  const auto reload = [&](const std::vector<int32_t>& state) {
    for (auto& d : dependents) d.clear();
    copy_of = state;
    for (int reg = 0; reg < n_regs; ++reg)
      if (copy_of[(size_t)reg] >= 0)
        dependents[(size_t)copy_of[(size_t)reg]].push_back(reg);
  };
  const auto kill = [&](int reg) {
    for (int dep : dependents[(size_t)reg])
      if (copy_of[(size_t)dep] == reg) copy_of[(size_t)dep] = -1;
    dependents[(size_t)reg].clear();
    copy_of[(size_t)reg] = -1;
  };

  for (size_t pc = 0; pc < n; ++pc) {
    if (is_target[pc]) {
      auto& incoming = arrived[pc];
      if (!incoming.empty()) {
        if (reachable) {
          for (int reg = 0; reg < n_regs; ++reg)
            if (copy_of[(size_t)reg] != incoming[(size_t)reg])
              copy_of[(size_t)reg] = -1;
        } else {
          reload(incoming);
        }
        reachable = true;
      } else if (!reachable) {
        reload(std::vector<int32_t>((size_t)n_regs, -1));
        reachable = true;
      }
      std::vector<int32_t>().swap(incoming);
    } else if (!reachable) {
      reload(std::vector<int32_t>((size_t)n_regs, -1));
      reachable = true;
    }

    Program::Instr& I = p.code[pc];
    std::vector<Span> writes;
    each_write(p, I, [&](Span s) {
      if (s.len > 0) writes.push_back(s);
    });
    // A call or message that two instructions share keeps its registers.
    // EXTREMA_RANGE keeps its operand too: its result does not depend on the
    // register numbers, but no pass has moved one before.
    const bool keep_operands =
        (I.code == Program::CALL && call_uses[(size_t)I.a] != 1) ||
        ((I.code == Program::PRINT || I.code == Program::REJECT) &&
         message_uses[(size_t)I.a] != 1) ||
        I.code == Program::EXTREMA_RANGE;
    if (!keep_operands) {
      each_read_operand(p, I, [&](int32_t& reg, int len) {
        if (len <= 0) return;
        const int32_t base = copy_of[(size_t)reg];
        if (base < 0 || base == reg) return;
        for (int k = 1; k < len; ++k)
          if (copy_of[(size_t)(reg + k)] != base + k) return;
        for (const Span& w : writes) {
          const bool overlap = reg < w.reg + w.len && w.reg < reg + len;
          if (overlap && !(reg == w.reg && len == w.len)) return;
        }
        reg = base;
        changed = true;
      });
    }

    if (I.code == Program::MOV || I.code == Program::MOVR) {
      const int len = I.code == Program::MOV ? 1 : I.len;
      if (len > 0 && I.a == I.dst) {
        no_op[pc] = 1;
        changed = true;
        continue;
      }
      std::vector<int32_t> roots((size_t)std::max(len, 0), -1);
      const bool disjoint = I.a + len <= I.dst || I.dst + len <= I.a;
      for (int k = 0; k < len && disjoint; ++k) {
        const int32_t src = I.a + k;
        const int32_t root =
            copy_of[(size_t)src] >= 0 ? copy_of[(size_t)src] : src;
        if (root < I.dst || root >= I.dst + len) roots[(size_t)k] = root;
      }
      for (const Span& w : writes)
        for (int k = 0; k < w.len; ++k) kill(w.reg + k);
      for (int k = 0; k < len; ++k) {
        const int32_t root = roots[(size_t)k];
        if (root < 0) continue;
        copy_of[(size_t)(I.dst + k)] = root;
        dependents[(size_t)root].push_back(I.dst + k);
      }
    } else {
      for (const Span& w : writes)
        for (int k = 0; k < w.len; ++k) kill(w.reg + k);
    }

    if (branches(I.code)) {
      auto& slot = arrived[(size_t)I.dst];
      if (slot.empty()) {
        slot = copy_of;
      } else {
        for (int reg = 0; reg < n_regs; ++reg)
          if (slot[(size_t)reg] != copy_of[(size_t)reg]) slot[(size_t)reg] = -1;
      }
      if (I.code == Program::JMP) reachable = false;
    }
  }

  const size_t words = ((size_t)n_regs + 63) / 64;
  using Bits = std::vector<uint64_t>;
  const auto test = [](const Bits& b, int reg) {
    return (b[(size_t)reg >> 6] >> (reg & 63)) & 1u;
  };
  const auto set = [](Bits& b, int reg) {
    b[(size_t)reg >> 6] |= uint64_t{1} << (reg & 63);
  };
  const auto clear = [](Bits& b, int reg) {
    b[(size_t)reg >> 6] &= ~(uint64_t{1} << (reg & 63));
  };
  std::vector<Bits> snapshot(n + 1);
  Bits live(words, 0);
  for (int reg : p.out_regs) set(live, reg);
  if (is_target[n]) snapshot[n] = live;
  std::vector<char> remove(n, 0);
  for (size_t pc = n; pc-- > 0;) {
    Program::Instr& I = p.code[pc];
    if (I.code == Program::JMP) {
      live = snapshot[(size_t)I.dst];
    } else if (I.code == Program::JZ) {
      const Bits& target = snapshot[(size_t)I.dst];
      for (size_t w = 0; w < words; ++w) live[w] |= target[w];
    }
    bool removable = no_op[pc];
    const bool droppable = I.code == Program::MOV || I.code == Program::MOVR ||
                           I.code == Program::CONST ||
                           I.code == Program::CONSTR || I.code == Program::FILL;
    if (!removable && droppable) {
      removable = true;
      each_write(p, I, [&](Span s) {
        for (int k = 0; k < s.len; ++k)
          if (test(live, s.reg + k) || pinned[(size_t)(s.reg + k)])
            removable = false;
      });
    }
    if (removable) {
      remove[pc] = 1;
    } else {
      each_write(p, I, [&](Span s) {
        for (int k = 0; k < s.len; ++k) clear(live, s.reg + k);
      });
      each_read(p, I, [&](Span s) {
        for (int k = 0; k < s.len; ++k) set(live, s.reg + k);
      });
    }
    if (is_target[pc]) snapshot[pc] = live;
  }

  if (std::none_of(remove.begin(), remove.end(), [](char b) { return b; }))
    return changed;
  std::vector<int> new_pc(n + 1);
  std::vector<Program::Instr> code;
  code.reserve(n);
  for (size_t pc = 0; pc < n; ++pc) {
    new_pc[pc] = static_cast<int>(code.size());
    if (!remove[pc]) code.push_back(p.code[pc]);
  }
  new_pc[n] = static_cast<int>(code.size());
  for (auto& I : code)
    if (branches(I.code)) I.dst = new_pc[(size_t)I.dst];
  p.code = std::move(code);
  p.fast.clear();  // built for the old code
  return true;
}

void compact_program(Program& p, std::vector<std::pair<int, int>>& seeded) {
  (void)compact_program_gated(p, seeded, true);
}

bool compact_program_gated(Program& p, std::vector<std::pair<int, int>>& seeded,
                           bool enable_destination_forwarding) {
  const int n_regs = p.n_regs;
  if (n_regs <= 0) return false;
  // DYN_INDEX's `c` is an offset into a run rather than a register.
  for (const auto& I : p.code) {
    if (I.code == Program::DYN_INDEX || I.code == Program::DIAG_PRE_MULTIPLY ||
        I.code == Program::DIAG_POST_MULTIPLY)
      return false;
    if (I.code == Program::CALL && (I.a < 0 || (size_t)I.a >= p.calls.size()))
      return false;
    if (I.code == Program::TRANSFORM &&
        (I.a < 0 || (size_t)I.a >= p.transforms.size()))
      return false;
    if ((I.code == Program::PRINT || I.code == Program::REJECT) &&
        (I.a < 0 || (size_t)I.a >= p.messages.size()))
      return false;
  }

  auto in_file = [&](Span s) { return s.reg >= 0 && s.reg + s.len <= n_regs; };
  for (const auto& I : p.code) {
    bool ok = true;
    each_write(p, I, [&](Span s) { ok = ok && in_file(s); });
    each_read(p, I, [&](Span s) { ok = ok && in_file(s); });
    if (!ok) return false;
  }
  for (const auto& s : seeded)
    if (s.second > 0 && !in_file(Span{s.first, s.second})) return false;
  for (int reg : p.out_regs)
    if (reg < 0 || reg >= n_regs) return false;

  const bool destination_forwarded = forward_adjacent_copy_destinations(
      p, seeded, enable_destination_forwarding);
  const size_t n = p.code.size();

  std::vector<char> pinned((size_t)n_regs, 0);
  std::vector<char> interior((size_t)n_regs + 1, 0);
  auto mark_range = [&](Span s) {
    for (int k = 1; k < s.len; ++k) interior[(size_t)(s.reg + k)] = 1;
  };
  auto mark_pinned = [&](Span s) {
    for (int k = 0; k < s.len; ++k) pinned[(size_t)(s.reg + k)] = 1;
  };
  for (const auto& s : seeded) {
    mark_pinned(Span{s.first, s.second});
    mark_range(Span{s.first, s.second});
  }
  for (const auto& I : p.code) {
    each_write(p, I, mark_range);
    each_read(p, I, mark_range);
    // The adjoint rules that walk a run of adjoint cells need those cells to
    // stay where the run is.
    if (I.code == Program::CALL) {
      const Program::Call& c = p.calls[(size_t)I.a];
      for (int j = 0; j < c.n_in; ++j) mark_pinned(Span{c.in[j], c.in_len[j]});
      mark_pinned(Span{c.out, c.out_len});
    }
    if (I.code == Program::DENSITY && program_density_arity(I.len) > 3)
      mark_pinned(Span{I.a, program_density_arity(I.len)});
  }

  // Sweeping backwards keeps the "next event on this register" tables to two
  // arrays. A fill is dead when every register it writes is overwritten
  // before it is read and before the next branch.
  std::vector<char> dead_fill(n, 0);
  const int never = std::numeric_limits<int>::max();
  std::vector<int> next_read((size_t)n_regs, never),
      next_write((size_t)n_regs, never);
  int next_branch = never;
  for (size_t i = n; i-- > 0;) {
    const Program::Instr& I = p.code[i];
    if (I.code == Program::CONST || I.code == Program::CONSTR ||
        I.code == Program::FILL) {
      bool dead = true;
      each_write(p, I, [&](Span s) {
        for (int k = 0; k < s.len; ++k) {
          const size_t reg = (size_t)(s.reg + k);
          if (next_write[reg] >= next_read[reg] ||
              next_write[reg] >= next_branch)
            dead = false;
        }
      });
      if (dead) dead_fill[i] = 1;
    }
    each_write(p, I, [&](Span s) {
      for (int k = 0; k < s.len; ++k) next_write[(size_t)(s.reg + k)] = (int)i;
    });
    each_read(p, I, [&](Span s) {
      for (int k = 0; k < s.len; ++k) next_read[(size_t)(s.reg + k)] = (int)i;
    });
    if (branches(I.code)) next_branch = (int)i;
  }

  std::vector<int> declared((size_t)n_regs, -1);
  for (size_t i = 0; i < n; ++i)
    each_write(p, p.code[i], [&](Span s) {
      for (int k = 0; k < s.len; ++k)
        if (declared[(size_t)(s.reg + k)] < 0)
          declared[(size_t)(s.reg + k)] = (int)i;
    });

  // Dropping a fill makes the copy after it the destination's only writer,
  // which is the test gen_adjoint applies too -- so a copy this pass leaves
  // standing has to keep its fill, or the generated backward starts sharing
  // cells the uncompacted one kept apart. Settling the two together takes a
  // couple of rounds; the fill set only ever shrinks.
  std::vector<char> remove(n, 0);
  std::vector<int> alias((size_t)n_regs);
  std::vector<int> first_write((size_t)n_regs), last_write((size_t)n_regs);
  for (int round = 0;; ++round) {
    first_write.assign((size_t)n_regs, -1);
    last_write.assign((size_t)n_regs, -1);
    for (size_t i = 0; i < n; ++i) {
      if (dead_fill[i]) continue;
      each_write(p, p.code[i], [&](Span s) {
        for (int k = 0; k < s.len; ++k) {
          const size_t reg = (size_t)(s.reg + k);
          if (first_write[reg] < 0) first_write[reg] = (int)i;
          last_write[reg] = (int)i;
        }
      });
    }
    for (int reg = 0; reg < n_regs; ++reg) alias[(size_t)reg] = reg;
    remove = dead_fill;
    for (size_t i = 0; i < n; ++i) {
      const Program::Instr& I = p.code[i];
      if (I.code != Program::MOV && I.code != Program::MOVR) continue;
      const int len = I.code == Program::MOV ? 1 : I.len;
      if (len <= 0) continue;
      if (interior[(size_t)I.dst] || interior[(size_t)(I.dst + len)]) continue;
      bool ok = true;
      for (int k = 0; k < len && ok; ++k) {
        const size_t dst = (size_t)(I.dst + k), src = (size_t)(I.a + k);
        ok = first_write[dst] == (int)i && last_write[dst] == (int)i &&
             last_write[src] <= (int)i && !pinned[dst] &&
             alias[src] == alias[(size_t)I.a] + k;
      }
      if (!ok) continue;
      for (int k = 0; k < len; ++k)
        alias[(size_t)(I.dst + k)] = alias[(size_t)I.a] + k;
      remove[i] = 1;
    }
    bool settled = true;
    for (size_t i = 0; i < n; ++i) {
      const Program::Instr& I = p.code[i];
      if (remove[i] || (I.code != Program::MOV && I.code != Program::MOVR))
        continue;
      const int len = I.code == Program::MOV ? 1 : I.len;
      bool shares = len > 0;
      for (int k = 0; k < len && shares; ++k) {
        const size_t dst = (size_t)(I.dst + k), src = (size_t)(I.a + k);
        shares = first_write[dst] == (int)i && last_write[dst] == (int)i &&
                 last_write[src] <= (int)i && !pinned[dst];
      }
      for (int k = 0; k < len && shares; ++k) {
        const int fill = declared[(size_t)(I.dst + k)];
        if (fill < 0 || fill == (int)i || !dead_fill[(size_t)fill]) continue;
        dead_fill[(size_t)fill] = 0;
        settled = false;
      }
    }
    if (settled) break;
    if (round >= 2) dead_fill.assign(n, 0);
  }

  std::vector<char> used((size_t)n_regs, 0);
  auto use = [&](Span s) {
    for (int k = 0; k < s.len; ++k)
      used[(size_t)alias[(size_t)(s.reg + k)]] = 1;
  };
  bool contiguous = true;
  auto check = [&](Span s) {
    for (int k = 1; k < s.len; ++k)
      if (alias[(size_t)(s.reg + k)] != alias[(size_t)s.reg] + k)
        contiguous = false;
    use(s);
  };
  for (const auto& s : seeded) check(Span{s.first, s.second});
  for (size_t i = 0; i < n; ++i) {
    if (remove[i]) continue;
    each_write(p, p.code[i], check);
    each_read(p, p.code[i], check);
  }
  for (int reg : p.out_regs) used[(size_t)alias[(size_t)reg]] = 1;
  if (!contiguous) return destination_forwarded;

  std::vector<int> renumber((size_t)n_regs, -1);
  int at = 0;
  for (int reg = 0; reg < n_regs; ++reg)
    if (used[(size_t)reg]) renumber[(size_t)reg] = at++;
  std::vector<int> map((size_t)n_regs);
  for (int reg = 0; reg < n_regs; ++reg)
    map[(size_t)reg] = renumber[(size_t)alias[(size_t)reg]];

  std::vector<int> new_pc(n + 1, 0);
  int pc = 0;
  for (size_t i = 0; i < n; ++i) {
    new_pc[i] = pc;
    if (!remove[i]) ++pc;
  }
  new_pc[n] = pc;
  std::vector<Program::Instr> code;
  code.reserve((size_t)pc);
  for (size_t i = 0; i < n; ++i) {
    if (remove[i]) continue;
    Program::Instr I = p.code[i];
    if (I.code == Program::CALL) remap(p.calls[(size_t)I.a], map);
    if (I.code == Program::TRANSFORM) remap(p.transforms[(size_t)I.a], map);
    if (I.code == Program::PRINT || I.code == Program::REJECT)
      remap(p.messages[(size_t)I.a], map);
    remap(I, map);
    if (branches(I.code)) I.dst = new_pc[(size_t)I.dst];
    code.push_back(I);
  }
  p.code = std::move(code);
  p.fast.clear();  // built for the old code
  for (int& reg : p.out_regs) reg = map[(size_t)reg];
  for (auto& s : seeded)
    if (s.second > 0) s.first = map[(size_t)s.first];
  p.n_regs = at;
  return destination_forwarded;
}

}  // namespace stanli
