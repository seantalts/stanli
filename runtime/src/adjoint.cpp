// gen_adjoint: reverse-mode source transformation over Program (adjoint.hpp),
// and the interpreter that runs the result.
//
// Two things are worth knowing before editing either half.
//
// **The rules are stan-math's, transcribed.** Each case below is the
// expression from the corresponding stan/math/rev file, with the same
// grouping and the same operand order. `square` is `t * 2.0 * x`, left
// associated, because rev/fun/square.hpp writes it that way; `log1m` divides
// by `x - 1.0`, not by `-(1.0 - x)`; `tanh` recomputes cosh rather than using
// `1 - t^2`. These are not stylistic choices -- the pass is verified BITWISE
// against the var replay (tests/test_adjoint.cpp), and every one of them is a
// last-bit difference. If a rule ever needs changing, change it to match
// stan-math, and let the test say whether it did.
//
// **Densities keep the reuse.** A density's adjoint is one recorder call
// (rvar, recorder.hpp) plus a multiply-accumulate: stan-math computes the
// value and the partials in doubles with no tape, exactly as the scalar
// density ops already do. Nothing here differentiates a density by hand.
// recorder.hpp FIRST, before anything drags in stan-math proper: it is what
// registers rvar's traits and its value_of overloads, and stan-math's
// templates are only allowed to find them if they are declared by the time
// those templates are parsed. The density shards open with the same line for
// the same reason.
#include <stanli/debug_switch.hpp>
#include <stanli/recorder.hpp>

#include <stanli/adjoint.hpp>
#include <stanli/adjoint_rules.hpp>
#include <stanli/island.hpp>
#include <stanli/optable.hpp>
#include <stanli/program_density.hpp>

#include <stan/math.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace stanli {

bool gen_adjoint(IslandProg& p, bool keep_every_clear) {
  // A program can come back here after a pass rewrote its code. Runs from
  // the earlier call describe the old code, and a refusal below must not
  // leave them behind.
  p.fast.clear();
  p.adj.fast.clear();
  Program& fwd = p;
  const std::vector<Program::Instr> orig = fwd.code;
  const int n0 = fwd.n_regs;
  if (n0 < 0) return false;
  const auto in_range = [&](int r, int len) {
    return r >= 0 && len >= 0 && r <= n0 && len <= n0 - r;
  };
  bool control = false;
  bool has_back_edge = false;
  std::vector<int> leaders{0};
  for (size_t pc = 0; pc < orig.size(); ++pc) {
    const auto& I = orig[pc];
    const bool jump = I.code == Program::JZ || I.code == Program::JMP;
    if (jump) {
      if (I.dst < 0 || I.dst > static_cast<int>(orig.size())) return false;
      if (I.dst <= static_cast<int>(pc)) has_back_edge = true;
      control = true;
      leaders.push_back(I.dst);
      leaders.push_back(static_cast<int>(pc + 1));
    }
    if (I.code == Program::PRINT || I.code == Program::REJECT) {
      if (I.a < 0 || static_cast<size_t>(I.a) >= fwd.messages.size())
        return false;
      const auto& message = fwd.messages[I.a];
      if (message.value_reg.size() != message.value_len.size()) return false;
      for (size_t k = 0; k < message.value_reg.size(); ++k)
        if (!in_range(message.value_reg[k], message.value_len[k])) return false;
      if (I.code == Program::REJECT)
        leaders.push_back(static_cast<int>(pc + 1));
    }
    if (program_spec_of(I).has(kProgramNoAdjoint) && !jump &&
        I.code != Program::REJECT && I.code != Program::PRINT &&
        I.code != Program::EXTREMA_RANGE)
      return false;
    if (I.code == Program::EXTREMA_RANGE &&
        (I.len < 0 || !in_range(I.a, I.len)))
      return false;
    if (I.code == Program::DYN_INDEX &&
        !(I.len > 0 && I.a >= 0 && I.a <= n0 && I.c >= 0 && I.c <= n0 &&
          in_range(I.a + I.c, I.len) && in_range(I.b, 1)))
      return false;
    if (I.code != Program::CALL) continue;
    if (I.a < 0 || (size_t)I.a >= fwd.calls.size()) return false;
    const Program::Call& call = fwd.calls[(size_t)I.a];
    // A forward-only call (including a malformed manually built payload)
    // cannot acquire a generated derivative. Check before any checkpoint or
    // call metadata is written so refusal leaves the program untouched.
    if (call.n_in < 0 || call.n_in > 6 || call.forward == nullptr ||
        call.backward == nullptr)
      return false;
    if (!in_range(call.out, call.out_len) ||
        (call.scratch_len && !in_range(call.scratch, call.scratch_len)))
      return false;
    for (int k = 0; k < call.n_in; ++k)
      if (!in_range(call.in[k], call.in_len[k])) return false;
  }

  // Where each register was first and last written. A value the backward
  // needs survives in place exactly when no later instruction overwrites it;
  // a register written exactly once is what the copy aliasing below needs.
  std::vector<int> first_write((size_t)n0, -1), last_write((size_t)n0, -1);
  auto mark_write = [&](int i, int r) {
    if (r < 0 || r >= n0) return false;
    if (first_write[(size_t)r] < 0) first_write[(size_t)r] = i;
    last_write[(size_t)r] = i;
    return true;
  };
  for (int i = 0; i < (int)orig.size(); ++i) {
    if (orig[i].code == Program::CALL) {
      // A CALL's writes come from its payload: the output range and the
      // scratch its kernel stashes partials in.
      const Program::Call& call = fwd.calls[(size_t)orig[i].a];
      for (int k = 0; k < call.out_len; ++k)
        if (!mark_write(i, call.out + k)) return false;
      for (int k = 0; k < call.scratch_len; ++k)
        if (!mark_write(i, call.scratch + k)) return false;
      continue;
    }
    const int wl = program_output_len(orig[i]);
    for (int k = 0; k < wl; ++k)
      if (!mark_write(i, orig[i].dst + k)) return false;
  }

  // An input range may coincide with a range output (`x = exp(x)`), but a
  // partial overlap would read a cell the adjoint loop has already cleared.
  auto overlaps = [](int x, int nx, int y, int ny) {
    return nx > 0 && ny > 0 && x < y + ny && y < x + nx;
  };
  // Every register an adjoint rule will READ, checked once here rather than
  // trusted per rule. The write side is bounded by the loop above; nothing
  // bounded the operands, and they index the same vectors.
  for (const auto& I : orig) {
    const ProgramOpSpec& spec = program_spec_of(I);
    const int reads = spec.has(kProgramNoInputs) ? 0 : 3;
    if (I.code == Program::DYN_INDEX) continue;
    if (I.code == Program::EXTREMA_RANGE) {
      if (I.len > 1 && overlaps(I.dst, 1, I.a, I.len)) return false;
      continue;
    }
    if (I.code == Program::DENSITY && program_density_arity(I.len) > 3 &&
        !in_range(I.a, program_density_arity(I.len)))
      return false;
    if (I.code == Program::CALL) {
      const Program::Call& call = fwd.calls[(size_t)I.a];
      for (int j = 0; j < call.n_in; ++j)
        if (!in_range(call.in[j], call.in_len[j])) return false;
      if (!in_range(call.out, call.out_len)) return false;
      if (call.scratch_len && !in_range(call.scratch, call.scratch_len))
        return false;
      // CALL backward reads inputs/scratch while clearing output adjoints;
      // refuse overlapping output or scratch ranges.
      for (int j = 0; j < call.n_in; ++j) {
        if (overlaps(call.out, call.out_len, call.in[j], call.in_len[j]))
          return false;
        if (call.scratch_len && overlaps(call.scratch, call.scratch_len,
                                         call.in[j], call.in_len[j]))
          return false;
      }
      if (call.scratch_len &&
          overlaps(call.scratch, call.scratch_len, call.out, call.out_len))
        return false;
      continue;
    }
    const bool ranged_density =
        I.code == Program::DENSITY && program_density_arity(I.len) > 3;
    if (!ranged_density) {
      if (reads > 0 && !in_range(I.a, 1)) return false;
      if (reads > 1 && !in_range(I.b, 1)) return false;
      if (reads > 2 && !in_range(I.c, 1)) return false;
    }
    const int wl = program_output_len(I);
    const bool coincident_range =
        spec.has(kProgramRangeOutput) || I.code == Program::RANGE;
    const int32_t operand[3] = {I.a, I.b, I.c};
    for (int k = 0; k < 3 && !ranged_density; ++k) {
      if (!program_reads(I, k)) continue;
      const int len = program_input_len(I, k);
      if (!in_range(operand[k], len)) return false;
      // A broadcast operand must not overlap a wider output.
      if (len == 1 && wl > 1 && I.code == Program::RANGE &&
          overlaps(I.dst, wl, operand[k], 1))
        return false;
      if (len > 1 && overlaps(I.dst, wl, operand[k], len) &&
          !(coincident_range && I.dst == operand[k]))
        return false;
    }
  }

  for (const auto& li : p.ins)
    if (!in_range(li.reg, li.len)) return false;
  for (int r : p.out_regs)
    if (!in_range(r, 1)) return false;

  const auto comparison = [](Program::Code code) {
    return code == Program::GT || code == Program::GE || code == Program::LT ||
           code == Program::LE || code == Program::EQ || code == Program::NE ||
           (code >= Program::IMOD && code <= Program::IABS);
  };

  // Which registers carry a parameter: seeded from the live-ins the carver
  // marked active, grown forwards (to a fixed point when loops exist).
  // A density argument outside that set gets no partial (program_density.hpp)
  // -- its adjoint cell reaches nothing the executor reads. For acyclic
  // programs this is read in a single forward sweep so a register holding data
  // early and a parameter later stays narrow at the early density.
  std::vector<uint8_t> dmask(orig.size(), 0xf);
  std::vector<uint8_t> cmask(orig.size(), 0x3f);
  const auto narrows = [](uint16_t opcode) {
    return opcode == OP_INDEX_DYNAMIC || opcode == OP_SET_INDEX_DYNAMIC ||
           opcode == OP_DOT || opcode == OP_GROUP_DOT || opcode == OP_SUM_VEC;
  };
  const bool has_ins = !p.ins.empty();
  std::vector<char> active((size_t)n0, has_ins ? 0 : 1);
  if (has_ins) {
    for (const auto& li : p.ins)
      if (li.active)
        for (int k = 0; k < li.len; ++k) active[(size_t)(li.reg + k)] = 1;
    bool changed = true;
    while (changed) {
      changed = false;
      bool any = false;
      auto read = [&](int r, int len) {
        for (int k = 0; k < len && !any; ++k)
          if (active[(size_t)(r + k)]) any = true;
      };
      auto write = [&](int r, int len) {
        for (int k = 0; k < len; ++k)
          if (!active[(size_t)(r + k)]) {
            active[(size_t)(r + k)] = 1;
            changed = true;
          }
      };
      for (size_t i = 0; i < orig.size(); ++i) {
        const Program::Instr& I = orig[i];
        any = false;
        if (I.code == Program::CALL) {
          const Program::Call& call = fwd.calls[(size_t)I.a];
          uint8_t m = 0;
          for (int j = 0; j < call.n_in; ++j) {
            const bool before = any;
            any = false;
            read(call.in[j], call.in_len[j]);
            if (any) m |= (uint8_t)(1u << j);
            any = any || before;
          }
          if (narrows(call.opcode)) cmask[i] = m;
          if (!any) continue;
          write(call.out, call.out_len);
          write(call.scratch, call.scratch_len);
          continue;
        }
        const ProgramOpSpec& spec = program_spec_of(I);
        if (spec.has(kProgramNoInputs) || comparison(I.code)) continue;
        if (I.code == Program::EXTREMA_RANGE) {
          if (I.len > 0 && (I.c & kProgramExtremaScalar) != 0 &&
              (I.c & kProgramExtremaInteger) == 0) {
            read(I.a, I.len);
            if (any) write(I.dst, 1);
          }
          continue;
        }
        if (I.code == Program::DENSITY) {
          const int ar = program_density_arity(I.len);
          unsigned m = 0;
          for (int k = 0; k < ar; ++k) {
            const int r =
                ar > 3 ? I.a + k : (k == 0 ? I.a : (k == 1 ? I.b : I.c));
            if (active[(size_t)r]) m |= 1u << k;
          }
          dmask[i] = (uint8_t)m;
          any = m != 0;
        } else if (I.code == Program::DYN_INDEX) {
          read(I.a + I.c, I.len);
        } else {
          read(I.a, program_input_len(I, 0));
          if (spec.has(kProgramReadB)) read(I.b, program_input_len(I, 1));
          if (spec.has(kProgramReadC)) read(I.c, program_input_len(I, 2));
        }
        if (any) write(I.dst, program_output_len(I));
      }
      if (!has_back_edge) break;
    }
  }
  // STANLI_NO_DENSITY_MASK=1 binds every density argument as a recorder
  // scalar again, which is the comparison the masks have to survive.
  if (debug_env("STANLI_NO_DENSITY_MASK"))
    std::fill(dmask.begin(), dmask.end(), (uint8_t)0xf);

  // Reverse dependence is deliberately conservative across overwrites: never
  // killing a live register can only cause extra refusal. Scalar EXTREMA_RANGE
  // has an exact argmax/argmin reverse rule; non-scalar EXTREMA_RANGE over an
  // active source has no generated derivative and still refuses when needed.
  std::vector<unsigned char> needed(static_cast<size_t>(n0), 0);
  for (int r : p.out_regs) needed[r] = 1;
  {
    bool changed = true;
    while (changed) {
      changed = false;
      auto mark_need = [&](int r) {
        if (!needed[(size_t)r]) {
          needed[(size_t)r] = 1;
          changed = true;
        }
      };
      for (size_t pc = orig.size(); pc-- > 0;) {
        const auto& I = orig[pc];
        if (I.code == Program::CALL) {
          const auto& call = fwd.calls[static_cast<size_t>(I.a)];
          bool used = false;
          for (int k = 0; k < call.out_len; ++k) used |= needed[call.out + k];
          if (used)
            for (int j = 0; j < call.n_in; ++j)
              for (int k = 0; k < call.in_len[j]; ++k)
                mark_need(call.in[j] + k);
          continue;
        }
        bool used = false;
        for (int k = 0; k < program_output_len(I); ++k)
          used |= needed[I.dst + k];
        if (!used || comparison(I.code)) continue;
        if (I.code == Program::EXTREMA_RANGE) {
          if (I.len == 0 || (I.c & kProgramExtremaInteger) != 0) continue;
          if ((I.c & kProgramExtremaScalar) != 0) {
            for (int k = 0; k < I.len; ++k) mark_need(I.a + k);
            continue;
          }
          for (int k = 0; k < I.len; ++k)
            if (active[(size_t)(I.a + k)]) return false;
          continue;
        }
        if (I.code == Program::DENSITY && program_density_arity(I.len) > 3) {
          for (int k = 0; k < program_density_arity(I.len); ++k)
            mark_need(I.a + k);
          continue;
        }
        if (I.code == Program::DYN_INDEX) {
          for (int k = 0; k < I.len; ++k) mark_need(I.a + I.c + k);
          continue;
        }
        for (int k = 0; k < 3; ++k)
          if (program_reads(I, k)) {
            const int r = k == 0 ? I.a : (k == 1 ? I.b : I.c);
            for (int j = 0; j < program_input_len(I, k); ++j) mark_need(r + j);
          }
      }
      if (!has_back_edge) break;
    }
  }
  std::vector<unsigned char> active_extrema(orig.size(), 0);
  for (size_t i = 0; i < orig.size(); ++i) {
    const auto& I = orig[i];
    if (I.code != Program::EXTREMA_RANGE || I.len <= 0 || !needed[I.dst] ||
        (I.c & kProgramExtremaScalar) == 0 ||
        (I.c & kProgramExtremaInteger) != 0)
      continue;
    for (int k = 0; k < I.len; ++k)
      if (active[(size_t)(I.a + k)]) {
        active_extrema[i] = 1;
        break;
      }
  }

  // Registers whose adjoint cell has to stay their own. Two kinds:
  // live-ins, which are harvested by register id; and a density's,
  // DYN_INDEX's, active EXTREMA_RANGE's, or CALL's argument run, whose
  // adjoints the backward walks as a contiguous range.
  std::vector<char> no_alias((size_t)n0, 0);
  for (const auto& li : p.ins) {
    for (int k = 0; k < li.len; ++k) no_alias[(size_t)(li.reg + k)] = 1;
  }
  for (size_t i = 0; i < orig.size(); ++i) {
    const auto& I = orig[i];
    if (I.code == Program::DENSITY && program_density_arity(I.len) > 3)
      for (int k = 0; k < program_density_arity(I.len); ++k)
        if (I.a + k >= 0 && I.a + k < n0) no_alias[(size_t)(I.a + k)] = 1;
    if (I.code == Program::DYN_INDEX)
      for (int k = 0; k < I.len; ++k) no_alias[(size_t)(I.a + I.c + k)] = 1;
    if (active_extrema[i])
      for (int k = 0; k < I.len; ++k) no_alias[(size_t)(I.a + k)] = 1;
    if (I.code == Program::CALL) {
      // The kernel's backward accumulates adjoints over whole ranges, so
      // every CALL range keeps identity adjoint cells.
      const Program::Call& call = fwd.calls[(size_t)I.a];
      for (int j = 0; j < call.n_in; ++j)
        for (int k = 0; k < call.in_len[j]; ++k)
          no_alias[(size_t)(call.in[j] + k)] = 1;
      for (int k = 0; k < call.out_len; ++k)
        no_alias[(size_t)(call.out + k)] = 1;
    }
  }

  std::vector<int> block(orig.size(), 0);
  int nblocks = 0;
  std::vector<unsigned char> reachable;
  std::vector<unsigned char> in_cycle;
  std::vector<std::vector<uint64_t>> after_block_writes;
  if (control) {
    if (n0 <= 0) return false;
    leaders.push_back(static_cast<int>(orig.size()));
    std::sort(leaders.begin(), leaders.end());
    leaders.erase(std::unique(leaders.begin(), leaders.end()), leaders.end());
    nblocks = static_cast<int>(leaders.size()) - 1;
    for (int b = 0; b < nblocks; ++b)
      std::fill(block.begin() + leaders[b], block.begin() + leaders[b + 1], b);

    const auto leader_to_block = [&](int pc) -> int {
      if (pc == static_cast<int>(orig.size())) return nblocks;
      return block[(size_t)pc];
    };
    std::vector<std::vector<int>> succ((size_t)nblocks);
    std::vector<std::vector<int>> pred((size_t)(nblocks + 1));
    for (int b = 0; b < nblocks; ++b) {
      const auto& last = orig[(size_t)(leaders[b + 1] - 1)];
      if (last.code == Program::JMP) {
        const int to = leader_to_block(last.dst);
        succ[(size_t)b].push_back(to);
        pred[(size_t)to].push_back(b);
      } else if (last.code == Program::JZ) {
        const int to = leader_to_block(last.dst);
        const int fall = b + 1;
        succ[(size_t)b].push_back(to);
        pred[(size_t)to].push_back(b);
        if (fall != to) {
          succ[(size_t)b].push_back(fall);
          pred[(size_t)fall].push_back(b);
        }
      } else if (last.code != Program::REJECT) {
        const int fall = b + 1;
        succ[(size_t)b].push_back(fall);
        pred[(size_t)fall].push_back(b);
      }
    }
    reachable.assign((size_t)(nblocks + 1), 0);
    {
      std::vector<int> work{0};
      reachable[0] = 1;
      for (size_t q = 0; q < work.size(); ++q) {
        const int cur = work[q];
        if (cur == nblocks) continue;
        for (int next : succ[(size_t)cur])
          if (!reachable[(size_t)next]) {
            reachable[(size_t)next] = 1;
            work.push_back(next);
          }
      }
    }
    if (!reachable[(size_t)nblocks]) return false;

    std::vector<int> tracked((size_t)n0, 0);
    for (const auto& in : p.ins)
      std::fill_n(tracked.begin() + in.reg, in.len, -1);
    int m = 0;
    for (int& t : tracked) t = t < 0 ? -1 : m++;
    const size_t words = (static_cast<size_t>(m) + 63) / 64;
    using Bits = std::vector<uint64_t>;
    const auto instr_reads_ok = [&](const Program::Instr& I,
                                    const Bits& bits) -> bool {
      const auto available = [&](int r, int len) {
        if (!in_range(r, len)) return false;
        for (int k = 0; k < len; ++k) {
          const int t = tracked[(size_t)(r + k)];
          if (t >= 0 && !((bits[(size_t)t / 64] >> (t % 64)) & 1u))
            return false;
        }
        return true;
      };
      if (I.code == Program::CALL) {
        const auto& call = fwd.calls[static_cast<size_t>(I.a)];
        for (int k = 0; k < call.n_in; ++k)
          if (!available(call.in[k], call.in_len[k])) return false;
        return true;
      }
      if (I.code == Program::PRINT || I.code == Program::REJECT) {
        const auto& message = fwd.messages[I.a];
        for (size_t k = 0; k < message.value_reg.size(); ++k)
          if (!available(message.value_reg[k], message.value_len[k]))
            return false;
        return true;
      }
      if (I.code == Program::EXTREMA_RANGE) return available(I.a, I.len);
      if (I.code == Program::DENSITY && program_density_arity(I.len) > 3)
        return available(I.a, program_density_arity(I.len));
      if (I.code == Program::DYN_INDEX)
        return available(I.a + I.c, I.len) && available(I.b, 1);
      for (int k = 0; k < 3; ++k)
        if (program_reads(I, k) &&
            !available(k == 0 ? I.a : (k == 1 ? I.b : I.c),
                       program_input_len(I, k)))
          return false;
      return true;
    };
    const auto instr_define = [&](const Program::Instr& I, Bits& bits) {
      const auto define = [&](int r, int len) {
        for (int k = 0; k < len; ++k) {
          const int t = tracked[(size_t)(r + k)];
          if (t >= 0) bits[(size_t)t / 64] |= uint64_t{1} << (t % 64);
        }
      };
      if (I.code == Program::CALL) {
        const auto& call = fwd.calls[static_cast<size_t>(I.a)];
        if (call.out_len) define(call.out, call.out_len);
        if (call.scratch_len) define(call.scratch, call.scratch_len);
      } else {
        const int width = program_output_len(I);
        if (width) define(I.dst, width);
      }
    };

    if (!has_back_edge) {
      // Definite initialization over the forward DAG also proves that a
      // conditional single-writer copy dominates every use of its value. This
      // preserves the existing adjoint-cell sharing rule on untaken paths.
      Bits values(words, 0);
      bool live = true;
      std::unordered_map<size_t, Bits> pending;
      const auto propagate = [&](size_t target) {
        auto [it, fresh] = pending.try_emplace(target, values);
        if (fresh) return;
        for (size_t w = 0; w < words; ++w) it->second[w] &= values[w];
      };
      const auto arrive = [&](size_t pc) {
        auto it = pending.find(pc);
        if (it == pending.end()) return;
        if (live) {
          for (size_t w = 0; w < words; ++w) values[w] &= it->second[w];
        } else {
          values = std::move(it->second);
          live = true;
        }
        pending.erase(it);
      };
      for (size_t pc = 0; pc < orig.size(); ++pc) {
        arrive(pc);
        if (!live) continue;
        const auto& I = orig[pc];
        if (!instr_reads_ok(I, values)) return false;
        instr_define(I, values);
        if (I.code == Program::REJECT) {
          live = false;
          continue;
        }
        if (I.code == Program::JZ || I.code == Program::JMP)
          propagate(static_cast<size_t>(I.dst));
        if (I.code == Program::JMP) live = false;
      }
      arrive(orig.size());
      if (!live) return false;
      for (int r : p.out_regs) {
        const int t = tracked[(size_t)r];
        if (t >= 0 && !((values[(size_t)t / 64] >> (t % 64)) & 1u))
          return false;
      }
    } else {
      // Exact CFG must-definite-initialization across loops/back-edges.
      std::vector<Bits> block_def((size_t)nblocks, Bits(words, 0));
      for (int b = 0; b < nblocks; ++b)
        for (int pc = leaders[b]; pc < leaders[b + 1]; ++pc)
          instr_define(orig[(size_t)pc], block_def[(size_t)b]);
      std::vector<Bits> in_bits((size_t)(nblocks + 1), Bits(words, 0));
      std::vector<Bits> out_bits((size_t)nblocks, Bits(words, ~uint64_t{0}));
      out_bits[0] = block_def[0];
      bool changed = true;
      while (changed) {
        changed = false;
        for (int b = 1; b <= nblocks; ++b) {
          if (!reachable[(size_t)b]) continue;
          Bits incoming(words, ~uint64_t{0});
          bool any_pred = false;
          for (int p_blk : pred[(size_t)b]) {
            if (!reachable[(size_t)p_blk]) continue;
            any_pred = true;
            for (size_t w = 0; w < words; ++w)
              incoming[w] &= out_bits[(size_t)p_blk][w];
          }
          if (!any_pred) std::fill(incoming.begin(), incoming.end(), 0);
          if (incoming != in_bits[(size_t)b]) {
            in_bits[(size_t)b] = incoming;
            changed = true;
          }
          if (b < nblocks) {
            Bits next_out = incoming;
            for (size_t w = 0; w < words; ++w)
              next_out[w] |= block_def[(size_t)b][w];
            if (next_out != out_bits[(size_t)b]) {
              out_bits[(size_t)b] = std::move(next_out);
              changed = true;
            }
          }
        }
      }
      for (int b = 0; b < nblocks; ++b) {
        if (!reachable[(size_t)b]) continue;
        Bits cur = in_bits[(size_t)b];
        for (int pc = leaders[b]; pc < leaders[b + 1]; ++pc) {
          if (!instr_reads_ok(orig[(size_t)pc], cur)) return false;
          instr_define(orig[(size_t)pc], cur);
        }
      }
      for (int r : p.out_regs) {
        const int t = tracked[(size_t)r];
        if (t >= 0 &&
            !((in_bits[(size_t)nblocks][(size_t)t / 64] >> (t % 64)) & 1u))
          return false;
      }

      // Compute block reachability and cyclic blocks (blocks that can execute
      // more than once). A cyclic block is admitted iff it executes no CALL
      // and writes zero active registers anywhere in the cycle.
      in_cycle.assign((size_t)nblocks, 0);
      const size_t reg_words = (static_cast<size_t>(n0) + 63) / 64;
      std::vector<Bits> block_writes((size_t)nblocks, Bits(reg_words, 0));
      for (int b = 0; b < nblocks; ++b) {
        for (int pc = leaders[b]; pc < leaders[b + 1]; ++pc) {
          const auto& I = orig[(size_t)pc];
          if (I.code == Program::CALL) {
            const auto& call = fwd.calls[(size_t)I.a];
            for (int k = 0; k < call.out_len; ++k) {
              const int r = call.out + k;
              block_writes[(size_t)b][(size_t)r / 64] |= uint64_t{1}
                                                         << (r % 64);
            }
            for (int k = 0; k < call.scratch_len; ++k) {
              const int r = call.scratch + k;
              block_writes[(size_t)b][(size_t)r / 64] |= uint64_t{1}
                                                         << (r % 64);
            }
          } else {
            const int wl = program_output_len(I);
            for (int k = 0; k < wl; ++k) {
              const int r = I.dst + k;
              block_writes[(size_t)b][(size_t)r / 64] |= uint64_t{1}
                                                         << (r % 64);
            }
          }
        }
      }
      after_block_writes.assign((size_t)nblocks, Bits(reg_words, 0));
      for (int b = 0; b < nblocks; ++b) {
        if (!reachable[(size_t)b]) continue;
        std::vector<unsigned char> seen((size_t)nblocks, 0);
        std::vector<int> work;
        for (int next : succ[(size_t)b]) {
          if (next < nblocks && !seen[(size_t)next]) {
            seen[(size_t)next] = 1;
            work.push_back(next);
          }
        }
        for (size_t q = 0; q < work.size(); ++q) {
          const int cur = work[q];
          for (size_t w = 0; w < reg_words; ++w)
            after_block_writes[(size_t)b][w] |= block_writes[(size_t)cur][w];
          for (int next : succ[(size_t)cur]) {
            if (next < nblocks && !seen[(size_t)next]) {
              seen[(size_t)next] = 1;
              work.push_back(next);
            }
          }
        }
        if (seen[(size_t)b]) in_cycle[(size_t)b] = 1;
      }
      for (int b = 0; b < nblocks; ++b) {
        if (!in_cycle[(size_t)b]) continue;
        if (!has_ins) return false;
        for (int pc = leaders[b]; pc < leaders[b + 1]; ++pc) {
          const auto& I = orig[(size_t)pc];
          if (I.code == Program::CALL) return false;
          const int wl = program_output_len(I);
          for (int k = 0; k < wl; ++k)
            if (active[(size_t)(I.dst + k)]) return false;
        }
      }
    }
  }

  auto overwritten_after = [&](int i, int r) -> bool {
    if (!has_back_edge) return last_write[(size_t)r] > i;
    const int b = block[(size_t)i];
    if ((after_block_writes[(size_t)b][(size_t)r / 64] >> (r % 64)) & 1u)
      return true;
    for (int j = i + 1; j < leaders[b + 1]; ++j) {
      const auto& J = orig[(size_t)j];
      if (J.code == Program::CALL) {
        const auto& call = fwd.calls[(size_t)J.a];
        if ((r >= call.out && r < call.out + call.out_len) ||
            (r >= call.scratch && r < call.scratch + call.scratch_len))
          return true;
      } else {
        const int wl = program_output_len(J);
        if (wl > 0 && r >= J.dst && r < J.dst + wl) return true;
      }
    }
    return false;
  };

  std::vector<Program::Instr> ncode;
  ncode.reserve(orig.size());
  std::vector<Program::Call> bound_calls;
  bound_calls.reserve(fwd.calls.size());
  AdjProgram ap;
  ap.code.reserve(orig.size());
  ap.adj_reg.resize((size_t)n0);
  for (int r = 0; r < n0; ++r) ap.adj_reg[(size_t)r] = r;

  // A copy the forward never rewrites shares its source's adjoint cell.
  // This is the replay's vari sharing, written down: `reg[d] = reg[a]` on
  // vars copies a POINTER, so every later read of either register lands on
  // one adjoint in tape order. Giving the copy its own cell and adding the
  // total back at the copy would be the same derivative grouped
  // differently, which shows up as a last-bit disagreement in programs that
  // copy a long state vector on every step.
  auto aliasable = [&](const Program::Instr& I, int i) {
    if (has_back_edge && in_cycle[(size_t)block[(size_t)i]]) return false;
    if (I.code != Program::MOV && I.code != Program::MOVR) return false;
    const int len = I.code == Program::MOV ? 1 : I.len;
    if (len <= 0) return false;
    if (I.dst < 0 || I.dst + len > n0 || I.a < 0 || I.a + len > n0)
      return false;
    for (int k = 0; k < len; ++k) {
      // Written once, by this instruction: any other writer would clear a
      // cell that now belongs to the source as well.
      if (first_write[(size_t)(I.dst + k)] != i) return false;
      if (last_write[(size_t)(I.dst + k)] != i) return false;
      // The source must not be rewritten later, or the two registers stop
      // holding the same value while sharing one adjoint.
      if (overwritten_after(i, I.a + k)) return false;
      if (no_alias[(size_t)(I.dst + k)]) return false;
    }
    return true;
  };

  auto produces_adjoint = [&](const Program::Instr& I, int i) {
    if (control && !reachable[(size_t)block[(size_t)i]]) return false;
    if (has_back_edge && in_cycle[(size_t)block[(size_t)i]]) return false;
    if (I.code == Program::CALL) return true;
    if (aliasable(I, i)) return false;
    const int wl = program_output_len(I);
    if (wl == 0) return false;
    if (!keep_every_clear) {
      bool any_active_dst = false;
      for (int k = 0; k < wl; ++k)
        if (active[(size_t)(I.dst + k)]) {
          any_active_dst = true;
          break;
        }
      if (!any_active_dst) return false;
    }
    const ProgramOpSpec& spec = program_spec_of(I);
    const bool only_clear =
        spec.has(kProgramNoInputs) ||
        (I.code >= Program::GT && I.code <= Program::NE) ||
        (I.code >= Program::IMOD && I.code <= Program::IABS) ||
        (I.code == Program::EXTREMA_RANGE && !active_extrema[(size_t)i]);
    if (!keep_every_clear && only_clear) {
      bool private_first = true;
      for (int k = 0; k < wl; ++k)
        private_first &= first_write[I.dst + k] == i && !no_alias[I.dst + k];
      if (private_first) return false;
    }
    return true;
  };
  std::vector<int> segment_of((size_t)nblocks, -1);
  int nsegments = 0;
  if (control)
    for (int i = 0; i < (int)orig.size(); ++i)
      if (produces_adjoint(orig[(size_t)i], i) && segment_of[block[i]] < 0)
        segment_of[block[i]] = nsegments++;

  // Discover every shared cell before emitting the adjoint instructions.
  // Besides making their indices final for map1/mapn below, this lets the
  // file store one double per equivalence class rather than retaining holes
  // at the copied registers' original ids. Representatives are packed in
  // numeric order: if an old mapped range was base+k, every integer in that
  // interval is present, so rank compression preserves base'+k. That is the
  // contiguity contract the ranged rules and CALL backwards rely on.
  for (int i = 0; i < (int)orig.size(); ++i) {
    const Program::Instr& I = orig[(size_t)i];
    if (!aliasable(I, i)) continue;
    const int len = I.code == Program::MOV ? 1 : I.len;
    for (int k = 0; k < len; ++k)
      ap.adj_reg[(size_t)(I.dst + k)] = ap.adj_reg[(size_t)(I.a + k)];
  }
  std::vector<char> used_adj((size_t)n0, 0);
  for (int32_t r : ap.adj_reg) {
    if (r < 0 || r >= n0) return false;
    used_adj[(size_t)r] = 1;
  }
  std::vector<int32_t> compact_adj((size_t)n0, -1);
  for (int r = 0; r < n0; ++r)
    if (used_adj[(size_t)r]) compact_adj[(size_t)r] = ap.n_regs++;
  for (int32_t& r : ap.adj_reg) r = compact_adj[(size_t)r];

  bool mapped_ranges_ok = true;
  auto map1 = [&](int32_t r) { return ap.adj_reg[(size_t)r]; };
  auto mapn = [&](int32_t r, int len) {
    if (len == 0) return int32_t{0};
    const int32_t base = ap.adj_reg[(size_t)r];
    for (int k = 1; k < len; ++k)
      if (ap.adj_reg[(size_t)(r + k)] != base + k) mapped_ranges_ok = false;
    return base;
  };

  const bool trail = control && nsegments > 0;
  int n_regs = n0 + nsegments + trail;
  std::vector<double> pool;
  std::vector<int> pc_map(orig.size() + 1), adj_starts(nblocks + 1);
  if (control) {
    pool = fwd.pool;
    if (trail) {
      const int zero = static_cast<int>(pool.size());
      pool.push_back(0.0);
      Program::Instr clear;
      clear.code = Program::CONST;
      clear.dst = n0;
      clear.a = zero;
      ncode.push_back(clear);
    }
  }
  auto checkpoint = [&](int r, int len, bool needed) {
    if (!needed) return r;
    const int ck = n_regs;
    n_regs += len;
    Program::Instr save;
    save.code = len == 1 ? Program::MOV : Program::MOVR;
    save.dst = ck;
    save.a = r;
    save.len = len;
    ncode.push_back(save);
    return ck;
  };

  // A range needs a checkpoint when any element is overwritten strictly
  // after i; the copy is one MOVR and the backward reads it instead.
  auto save_range = [&](int r, int len, int i) {
    bool need = false;
    for (int k = 0; k < len && !need; ++k) need = overwritten_after(i, r + k);
    return checkpoint(r, len, need);
  };

  for (int i = 0; i < (int)orig.size(); ++i) {
    const Program::Instr& I = orig[i];
    pc_map[i] = static_cast<int>(ncode.size());
    if (control && leaders[block[i]] == i) {
      adj_starts[block[i]] = static_cast<int>(ap.code.size());
      if (segment_of[block[i]] >= 0) {
        Program::Instr path;
        path.code = Program::PATH;
        path.dst = n0;
        path.a = segment_of[block[i]];
        path.len = nsegments + 1;
        ncode.push_back(path);
      }
    }
    if (I.code == Program::CALL) {
      if (!produces_adjoint(I, i)) {
        Program::Instr F = I;
        F.a = static_cast<int32_t>(bound_calls.size());
        bound_calls.push_back(fwd.calls[(size_t)I.a]);
        ncode.push_back(F);
        continue;
      }
      Program::Call call = fwd.calls[(size_t)I.a];
      call.input_adjoint_mask &= cmask[(size_t)i];
      // Metadata describes the registered implementation, not an arbitrary
      // CALL payload.  A private/replaced function therefore keeps the old
      // save-everything behavior even when it borrows a known opcode.
      const Kernel* registered = find_kernel(call.opcode);
      const bool canonical = registered && registered->backward &&
                             call.backward == registered->backward &&
                             registered->primal_reads;
      const BackwardPrimalReads reads =
          canonical ? backward_primal_reads(registered, call.variant)
                    : BackwardPrimalReads{};
      for (int j = 0; j < call.n_in; ++j) {
        call.bwd_adj_in[j] = mapn(call.in[j], call.in_len[j]);
        call.bwd_value_in[j] = reads.input(j)
                                   ? save_range(call.in[j], call.in_len[j], i)
                                   : call.in[j];
      }
      call.bwd_adj_out = mapn(call.out, call.out_len);
      if (!mapped_ranges_ok) return false;
      Program::Instr F = I;
      F.a = static_cast<int32_t>(bound_calls.size());
      ncode.push_back(F);
      call.bwd_value_out =
          reads.output() ? save_range(call.out, call.out_len, i) : call.out;
      AdjInstr A;
      A.code = Program::CALL;
      A.a = static_cast<int32_t>(bound_calls.size());
      bound_calls.push_back(std::move(call));
      ap.code.push_back(A);
      continue;
    }
    if (!produces_adjoint(I, i)) {
      ncode.push_back(I);
      continue;
    }
    AdjInstr A;
    A.code = (I.code == Program::EXTREMA_RANGE && !active_extrema[(size_t)i])
                 ? Program::CONST
                 : I.code;
    A.mask = dmask[(size_t)i];
    A.dst = I.dst;
    A.a = I.a;
    A.b = I.b;
    A.c = I.c;
    A.len = I.len;
    A.va = I.a;
    A.vb = I.b;
    A.vc = I.c;
    A.vd = I.dst;
    A.sub = I.sub;
    A.bcast = I.bcast;
    if (I.code == Program::RANGE) A.mask = I.law;
    const int wl = program_output_len(I);

    // An operand value is needed as it stood on ENTRY to this instruction,
    // so it must be saved when this instruction overwrites it (`d = d * b`
    // destroys the very value its own derivative reads) or when any later
    // one does.
    auto save_before = [&](int r, int len) {
      bool need = r < I.dst + wl && I.dst < r + len;
      for (int k = 0; k < len && !need; ++k) need = overwritten_after(i, r + k);
      return checkpoint(r, len, need);
    };
    const ProgramOpSpec& spec = program_spec_of(I);
    if (I.code == Program::EXTREMA_RANGE) {
      if (active_extrema[(size_t)i]) A.va = save_before(I.a, I.len);
    } else if (I.code == Program::DENSITY) {
      const int ar = program_density_arity(I.len);
      if (ar > 3) {
        A.va = save_before(I.a, ar);
      } else {
        A.va = save_before(I.a, 1);
        if (ar > 1) A.vb = save_before(I.b, 1);
        if (ar > 2) A.vc = save_before(I.c, 1);
      }
    } else {
      if (spec.has(kProgramSaveA))
        A.va = save_before(I.a, program_input_len(I, 0));
      if (spec.has(kProgramSaveB))
        A.vb = save_before(I.b, program_input_len(I, 1));
      if (spec.has(kProgramSaveC))
        A.vc = save_before(I.c, program_input_len(I, 2));
    }

    ncode.push_back(I);

    // An output value is needed as this instruction LEFT it, so only a
    // later overwrite can lose it.
    if (spec.has(kProgramSaveOut)) A.vd = save_range(I.dst, wl, i);

    // Adjoint operands go through the sharing map; value operands do not.
    // A range has to map to a range: aliasing builds contiguous maps from
    // contiguous copies, so this holds, and refusing is cheaper than
    // scattering the interpreter's loops.
    A.dst = wl > 1 ? mapn(I.dst, wl) : map1(I.dst);
    if (I.code == Program::EXTREMA_RANGE) {
      if (active_extrema[(size_t)i]) A.a = mapn(I.a, I.len);
    } else if (I.code == Program::DENSITY) {
      const int ar = program_density_arity(I.len);
      if (ar > 3) {
        A.a = mapn(I.a, ar);
      } else {
        A.a = map1(I.a);
        A.b = map1(I.b);
        A.c = map1(I.c);
      }
    } else if (I.code == Program::DYN_INDEX) {
      A.a = mapn(I.a + I.c, I.len);
      A.b = 0;
      A.c = 0;
    } else if (!spec.has(kProgramNoInputs)) {
      A.a = mapn(I.a, program_input_len(I, 0));
      A.b = mapn(I.b, program_reads(I, 1) ? program_input_len(I, 1) : 1);
      A.c = mapn(I.c, program_reads(I, 2) ? program_input_len(I, 2) : 1);
    }
    if (!mapped_ranges_ok) return false;
    ap.code.push_back(A);
  }

  if (control) {
    pc_map.back() = static_cast<int>(ncode.size());
    for (auto& I : ncode)
      if (I.code == Program::JZ || I.code == Program::JMP)
        I.dst = pc_map[I.dst];
    const int total = static_cast<int>(ap.code.size());
    adj_starts.back() = total;
    if (trail) {
      ap.trail = n0;
      ap.segments.assign((size_t)nsegments, {0, 0});
    }
    for (int b = nblocks; b-- > 0;)
      if (adj_starts[b] != adj_starts[b + 1]) {
        if (segment_of[b] < 0) return false;
        ap.segments[(size_t)segment_of[b]] = {total - adj_starts[b + 1],
                                              total - adj_starts[b]};
      }
    fwd.pool = std::move(pool);
  }
  std::reverse(ap.code.begin(), ap.code.end());
  fwd.code = std::move(ncode);
  fwd.calls = std::move(bound_calls);
  fwd.n_regs = n_regs;
  p.adj = std::move(ap);
  for (auto& li : p.ins) {
    li.immutable = true;
    for (int k = 0; k < li.len; ++k)
      li.immutable &= first_write[(size_t)(li.reg + k)] < 0;
  }
  // The execution form runs after every analysis above, from the final code,
  // so the canonical arrays stay what var replay and the passes read.
  fuse_program_runs(p);
  return true;
}

// Ranged arms below map their operand and output ranges. The validator in
// gen_adjoint admits only disjoint ranges or exactly coincident ones, and the
// coincident case keeps the scalar loop: reading before clearing is what an
// in-place `x = exp(x)` needs.
using AdjA = Eigen::Map<Eigen::ArrayXd>;
using CAdjA = Eigen::Map<const Eigen::ArrayXd>;

template <int32_t SA, int32_t SB, int32_t SC, typename Body>
static void strided(int32_t n, Body body) {
  for (int32_t k = 0; k < n; ++k) body(k, SA * k, SB * k, SC * k);
}

// Unit and zero strides as compile-time constants, so the loops vectorize.
template <int Arity, typename Body>
static void each(int32_t n, int32_t sa, int32_t sb, int32_t sc, Body body) {
  if constexpr (Arity == 1) {
    if (sa)
      strided<1, 0, 0>(n, body);
    else
      strided<0, 0, 0>(n, body);
  } else if constexpr (Arity == 2) {
    switch (sa * 2 + sb) {
      case 0:
        return strided<0, 0, 0>(n, body);
      case 1:
        return strided<0, 1, 0>(n, body);
      case 2:
        return strided<1, 0, 0>(n, body);
      default:
        return strided<1, 1, 0>(n, body);
    }
  } else {
    switch (sa * 4 + sb * 2 + sc) {
      case 0:
        return strided<0, 0, 0>(n, body);
      case 1:
        return strided<0, 0, 1>(n, body);
      case 2:
        return strided<0, 1, 0>(n, body);
      case 3:
        return strided<0, 1, 1>(n, body);
      case 4:
        return strided<1, 0, 0>(n, body);
      case 5:
        return strided<1, 0, 1>(n, body);
      case 6:
        return strided<1, 1, 0>(n, body);
      default:
        return strided<1, 1, 1>(n, body);
    }
  }
}

// A RANGE instruction: the scalar rule over every element, ascending, the
// order the graph kernels accumulate a broadcast operand's adjoint in. Each
// element consumes its own output cell first, so an in-place range comes
// out as it does for a scalar. Out of line so the scalar sweep's loop stays
// as it was.
__attribute__((noinline)) static void ranged_step(const AdjInstr& I,
                                                  const double* val,
                                                  double* adj) {
  const auto rule = static_cast<Program::Code>(I.sub);
  const ProgramOpSpec& spec = program_code_spec(rule);
  const int32_t sa = (I.bcast & 1u) ? 0 : 1;
  const int32_t sb = spec.has(kProgramReadB) && !(I.bcast & 2u) ? 1 : 0;
  const int32_t sc = spec.has(kProgramReadC) && !(I.bcast & 4u) ? 1 : 0;
  const int32_t n = I.len;
  auto take = [&](int32_t k) {
    const double u = adj[I.dst + k];
    adj[I.dst + k] = 0.0;
    return u;
  };
  const uint8_t law = I.mask;
  auto unary = [&](auto body) { each<1>(n, sa, sb, sc, body); };
  auto binary = [&](auto body) { each<2>(n, sa, sb, sc, body); };
  auto ternary = [&](auto body) { each<3>(n, sa, sb, sc, body); };
  switch (rule) {
    case Program::ADD:
      binary([&](int32_t k, int32_t ka, int32_t kb, int32_t) {
        const double u = take(k);
        adj[I.a + ka] += u;
        adj[I.b + kb] += u;
      });
      break;
    case Program::SUB:
      binary([&](int32_t k, int32_t ka, int32_t kb, int32_t) {
        const double u = take(k);
        adj[I.a + ka] += u;
        adj[I.b + kb] -= u;
      });
      break;
    case Program::MUL:
      binary([&](int32_t k, int32_t ka, int32_t kb, int32_t) {
        const double u = take(k);
        adj[I.a + ka] += val[I.vb + kb] * u;
        adj[I.b + kb] += val[I.va + ka] * u;
      });
      break;
    case Program::DIV:
      binary([&](int32_t k, int32_t ka, int32_t kb, int32_t) {
        const double u = take(k);
        double da, db;
        if (law == kDivSafeGrouping)
          div_partials(u, val[I.vb + kb], val[I.vd + k], &da, &db);
        else
          div_partials_replay(u, val[I.va + ka], val[I.vb + kb], &da, &db);
        adj[I.a + ka] += da;
        adj[I.b + kb] += db;
      });
      break;
    case Program::FMA:
      ternary([&](int32_t k, int32_t ka, int32_t kb, int32_t kc) {
        const double u = take(k);
        adj[I.a + ka] += val[I.vb + kb] * u;
        adj[I.b + kb] += val[I.va + ka] * u;
        adj[I.c + kc] += u;
      });
      break;
    case Program::POW:
      binary([&](int32_t k, int32_t ka, int32_t kb, int32_t) {
        pow_rule(law, take(k), val[I.va + ka], val[I.vb + kb], val[I.vd + k],
                 adj[I.a + ka], adj[I.b + kb]);
      });
      break;
    case Program::FMAX:
    case Program::FMIN:
      binary([&](int32_t k, int32_t ka, int32_t kb, int32_t) {
        extremum_rule(rule == Program::FMAX, law, take(k), val[I.va + ka],
                      val[I.vb + kb], adj[I.a + ka], adj[I.b + kb]);
      });
      break;
    case Program::NEG:
      unary([&](int32_t k, int32_t ka, int32_t, int32_t) {
        adj[I.a + ka] -= take(k);
      });
      break;
#define STANLI_UNARY_RANGED(code, fn, reads, pullback)                \
  case Program::code:                                                 \
    unary([&](int32_t k, int32_t ka, int32_t, int32_t) {              \
      STANLI_UNARY_PULLBACK(reads, pullback, take(k), val[I.va + ka], \
                            val[I.vd + k], adj[I.a + ka])             \
    });                                                               \
    break;
      STANLI_PROGRAM_UNARY_LIST(STANLI_UNARY_RANGED)
#undef STANLI_UNARY_RANGED
    case Program::LSE2:
      binary([&](int32_t k, int32_t ka, int32_t kb, int32_t) {
        lse2_rule(take(k), val[I.va + ka], val[I.vb + kb], adj[I.a + ka],
                  adj[I.b + kb]);
      });
      break;
    case Program::LOG_DIFF_EXP:
      binary([&](int32_t k, int32_t ka, int32_t kb, int32_t) {
        log_diff_exp_rule(take(k), val[I.va + ka], val[I.vb + kb],
                          adj[I.a + ka], adj[I.b + kb]);
      });
      break;
    case Program::LMULTIPLY:
      binary([&](int32_t k, int32_t ka, int32_t kb, int32_t) {
        lmultiply_rule(take(k), val[I.va + ka], val[I.vb + kb], adj[I.a + ka],
                       adj[I.b + kb]);
      });
      break;
    case Program::LOG_MIX:
      ternary([&](int32_t k, int32_t ka, int32_t kb, int32_t kc) {
        log_mix_rule(take(k), val[I.va + ka], val[I.vb + kb], val[I.vc + kc],
                     adj[I.a + ka], adj[I.b + kb], adj[I.c + kc]);
      });
      break;
    default:
      throw std::logic_error("ranged_step: unknown sub-opcode");
  }
}

// The scalar adjoint rules that a RUN may repeat. run_segment's scalar cases
// and run_adjoint_run both call them, so each rule is written once. `d`, `a`
// and `b` are adjoint cells, and any two of them may be one cell; `vd`, `va`
// and `vb` are values. A rule consumes and clears its output adjoint before
// it accumulates, which is what an in-place `d = f(d, b)` needs.
template <Program::Code C>
static inline __attribute__((always_inline)) void adj_lane(
    double& d, double& a, double& b, const double& vd, const double& va,
    const double& vb, int32_t len) {
  const double t = d;
  d = 0.0;
  if constexpr (C == Program::ADD) {
    a += t;
    b += t;
  } else if constexpr (C == Program::SUB) {
    a += t;
    b -= t;
  } else if constexpr (C == Program::MUL) {
    a += vb * t;
    b += va * t;
  } else if constexpr (C == Program::DIV) {
    double da, db;
    if (static_cast<uint8_t>(len) == kDivSafeGrouping)
      div_partials(t, vb, vd, &da, &db);
    else
      div_partials_replay(t, va, vb, &da, &db);
    a += da;
    b += db;
  } else if constexpr (C == Program::NEG) {
    a -= t;
  }
#define STANLI_UNARY_LANE(code, fn, reads, pullback) \
  else if constexpr (C == Program::code){            \
      STANLI_UNARY_PULLBACK(reads, pullback, t, va, vd, a)}
  STANLI_PROGRAM_UNARY_LIST(STANLI_UNARY_LANE)
#undef STANLI_UNARY_LANE
  (void)b;
  (void)len;
}

// The lanes of an adjoint RUN header, in the order of the canonical code.
// Each lane binds its cells as the scalar instruction would, except that the
// fields named in Local share one cell that fuse_program_runs proved no other
// field of the run touches; that cell lives in `acc` and is stored once.
template <Program::Code C, uint8_t Local>
static void adj_run_lanes(const AdjInstr& H, const double* val, double* adj) {
  const int32_t n = H.c;
  const int32_t sd = run_step_value(H.mask & 3u);
  const int32_t sa = run_step_value((H.mask >> 2) & 3u);
  const int32_t sb = run_step_value((H.mask >> 4) & 3u);
  const int32_t svd = run_step_value((H.mask >> 6) & 3u);
  const int32_t sva = run_step_value(H.bcast & 3u);
  const int32_t svb = run_step_value((H.bcast >> 2) & 3u);
  int32_t d = H.dst, a = H.a, b = H.b, vd = H.vd, va = H.va, vb = H.vb;
  const int32_t home = (Local & kRunLocalDst) ? H.dst
                       : (Local & kRunLocalA) ? H.a
                                              : H.b;
  double acc = Local ? adj[home] : 0.0;
  for (int32_t k = 0; k < n; ++k) {
    double& rd = (Local & kRunLocalDst) ? acc : adj[d];
    double& ra = (Local & kRunLocalA) ? acc : adj[a];
    double& rb = (Local & kRunLocalB) ? acc : adj[b];
    adj_lane<C>(rd, ra, rb, val[vd], val[va], val[vb], H.len);
    d += sd;
    a += sa;
    b += sb;
    vd += svd;
    va += sva;
    vb += svb;
  }
  if constexpr (Local != 0) adj[home] = acc;
}

template <Program::Code C>
static void adj_run_dispatch(const AdjInstr& H, const double* val,
                             double* adj) {
  switch (H.bcast & (kRunLocalDst | kRunLocalA | kRunLocalB)) {
    case kRunLocalB:
      return adj_run_lanes<C, kRunLocalB>(H, val, adj);
    case kRunLocalA:
      return adj_run_lanes<C, kRunLocalA>(H, val, adj);
    case kRunLocalDst | kRunLocalA:
      return adj_run_lanes<C, kRunLocalDst | kRunLocalA>(H, val, adj);
    default:
      return adj_run_lanes<C, 0>(H, val, adj);
  }
}

// Out of line, so the scalar sweep's switch keeps its shape.
__attribute__((noinline)) static void run_adjoint_run(const AdjInstr& H,
                                                      const double* val,
                                                      double* adj) {
  switch (static_cast<Program::Code>(H.sub)) {
    case Program::ADD:
      return adj_run_dispatch<Program::ADD>(H, val, adj);
    case Program::SUB:
      return adj_run_dispatch<Program::SUB>(H, val, adj);
    case Program::MUL:
      return adj_run_dispatch<Program::MUL>(H, val, adj);
    case Program::DIV:
      return adj_run_dispatch<Program::DIV>(H, val, adj);
    case Program::NEG:
      return adj_run_dispatch<Program::NEG>(H, val, adj);
#define STANLI_UNARY_RUN(code, fn, reads, pullback) \
  case Program::code:                               \
    return adj_run_dispatch<Program::code>(H, val, adj);
      STANLI_PROGRAM_UNARY_LIST(STANLI_UNARY_RUN)
#undef STANLI_UNARY_RUN
    default:
      throw std::logic_error("run_adjoint_run: opcode outside the run list");
  }
}

__attribute__((aligned(64))) void run_adjoint(const Program& fwd,
                                              const AdjProgram& ap,
                                              const double* val, double* adj) {
  // A per-invocation local, not a shared static: island_bwd_native calls
  // back into run_adjoint for an island's own adjoint program, and that
  // program can itself contain a CALL. A static (or thread_local) ctx here
  // aliased the outer and inner frames, so the recursive call clobbered
  // in/in_adj/out fields the outer frame still needed after it returned.
  KernelCtx worker_call_ctx;
  KernelCtx* call_ctx = fwd.calls.empty() ? nullptr : &worker_call_ctx;
  const AdjInstr* code = ap.fast.empty() ? ap.code.data() : ap.fast.data();
  const auto run_segment = [&](int begin, int end) {
    for (int pc = begin; pc < end; ++pc) {
      const AdjInstr& I = code[pc];
      if (I.code == Program::CALL) {
        // The kernel's own backward is the rule: values from the (possibly
        // checkpointed) forward registers, partials from the scratch the
        // forward stashed inside the file, adjoints accumulated into the
        // compact ranges named by adj_reg -- every CALL range is excluded
        // from cell sharing, and numeric-order compaction preserves its
        // contiguity. Then the output's cells are cleared, the same
        // consume-and-clear every other rule performs.
        const Program::Call& call = fwd.calls[(size_t)I.a];
        KernelCtx& ctx = *call_ctx;
        ctx = KernelCtx{};
        ctx.n_in = call.n_in;
        for (int k = 0; k < call.n_in; ++k) {
          ctx.in[k] = Desc{const_cast<double*>(val) + call.bwd_value_in[k],
                           call.in_len[k]};
          ctx.in_adj[k] = (call.input_adjoint_mask & (uint8_t)(1u << k))
                              ? Desc{adj + call.bwd_adj_in[k], call.in_len[k]}
                              : Desc{nullptr, call.in_len[k]};
        }
        ctx.out =
            Desc{const_cast<double*>(val) + call.bwd_value_out, call.out_len};
        ctx.out_adj_vec = Desc{adj + call.bwd_adj_out, call.out_len};
        ctx.out_adj = call.out_len == 1 ? adj[call.bwd_adj_out] : 0.0;
        ctx.variant = call.variant;
        ctx.scratch = const_cast<double*>(val) + call.scratch;
        ctx.idata = call.idata.data();
        ctx.n_idata = (int64_t)call.idata.size();
        ctx.udata = call.udata_owner.get();
        call.backward(ctx);
        for (int j = 0; j < call.out_len; ++j) adj[call.bwd_adj_out + j] = 0.0;
        continue;
      }
      // Every instruction consumes its output's adjoint and clears it: the
      // register is a cell, and whatever it held before this instruction wrote
      // it is a different value with a different adjoint. Reading into `t`
      // before clearing is what makes an in-place `d = f(d, b)` come out right.
      // `dst` is always a register here -- the one opcode class where it is an
      // instruction index instead, the jumps, is what gen_adjoint refuses.
      const double t = adj[I.dst];
      switch (I.code) {
        case Program::CONST:
          adj[I.dst] = 0.0;
          break;
        case Program::FILL:
        case Program::CONSTR:
          AdjA(adj + I.dst, I.len).setZero();
          break;
        case Program::MOV:
          adj[I.dst] = 0.0;
          adj[I.a] += t;
          break;
        case Program::MOVR:
          if (I.a == I.dst) {
            for (int32_t k = 0; k < I.len; ++k) {
              const double u = adj[I.dst + k];
              adj[I.dst + k] = 0.0;
              adj[I.a + k] += u;
            }
            break;
          }
          AdjA(adj + I.a, I.len) += AdjA(adj + I.dst, I.len);
          AdjA(adj + I.dst, I.len).setZero();
          break;
        case Program::ADD:
          adj_lane<Program::ADD>(adj[I.dst], adj[I.a], adj[I.b], val[I.vd],
                                 val[I.va], val[I.vb], I.len);
          break;
        case Program::SUB:
          adj_lane<Program::SUB>(adj[I.dst], adj[I.a], adj[I.b], val[I.vd],
                                 val[I.va], val[I.vb], I.len);
          break;
        case Program::MUL:
          adj_lane<Program::MUL>(adj[I.dst], adj[I.a], adj[I.b], val[I.vd],
                                 val[I.va], val[I.vb], I.len);
          break;
        case Program::FMA:
          adj[I.dst] = 0.0;
          adj[I.a] += val[I.vb] * t;
          adj[I.b] += val[I.va] * t;
          adj[I.c] += t;
          break;
        case Program::DIV:
          adj_lane<Program::DIV>(adj[I.dst], adj[I.a], adj[I.b], val[I.vd],
                                 val[I.va], val[I.vb], I.len);
          break;
        case Program::POW:
          adj[I.dst] = 0.0;
          pow_rule(static_cast<uint8_t>(I.len), t, val[I.va], val[I.vb],
                   val[I.vd], adj[I.a], adj[I.b]);
          break;
        case Program::FMAX:
        case Program::FMIN:
          adj[I.dst] = 0.0;
          extremum_rule(I.code == Program::FMAX, static_cast<uint8_t>(I.len), t,
                        val[I.va], val[I.vb], adj[I.a], adj[I.b]);
          break;
        case Program::NEG:
          adj_lane<Program::NEG>(adj[I.dst], adj[I.a], adj[I.b], val[I.vd],
                                 val[I.va], val[I.vb], I.len);
          break;
#define STANLI_UNARY_SCALAR(code, fn, reads, pullback)                 \
  case Program::code:                                                  \
    adj_lane<Program::code>(adj[I.dst], adj[I.a], adj[I.b], val[I.vd], \
                            val[I.va], val[I.vb], I.len);              \
    break;
          STANLI_PROGRAM_UNARY_LIST(STANLI_UNARY_SCALAR)
#undef STANLI_UNARY_SCALAR
        // Comparisons produce a plain 0/1 the forward already computed; they
        // have no derivative, but they did write the register.
        case Program::GT:
        case Program::GE:
        case Program::LT:
        case Program::LE:
        case Program::EQ:
        case Program::NE:
        case Program::IMOD:
        case Program::IDIV:
        case Program::IADD:
        case Program::ISUB:
        case Program::IMUL:
        case Program::INEG:
        case Program::IABS:
          adj[I.dst] = 0.0;
          break;
        case Program::LOG_RANGE:
          if (I.a == I.dst) {
            for (int32_t k = 0; k < I.len; ++k) {
              const double u = adj[I.dst + k];
              adj[I.dst + k] = 0.0;
              adj[I.a + k] += u / val[I.va + k];
            }
            break;
          }
          AdjA(adj + I.a, I.len) +=
              AdjA(adj + I.dst, I.len) / CAdjA(val + I.va, I.len);
          AdjA(adj + I.dst, I.len).setZero();
          break;
        case Program::EXP_RANGE:
          if (I.a == I.dst) {
            for (int32_t k = 0; k < I.len; ++k) {
              const double u = adj[I.dst + k];
              adj[I.dst + k] = 0.0;
              adj[I.a + k] += u * val[I.vd + k];
            }
            break;
          }
          AdjA(adj + I.a, I.len) +=
              AdjA(adj + I.dst, I.len) * CAdjA(val + I.vd, I.len);
          AdjA(adj + I.dst, I.len).setZero();
          break;
        case Program::DOT:
          adj[I.dst] = 0.0;
          // Ascending, both operands inside one iteration: dot_product's own
          // loop, so a self-dot accumulates in the same order it does.
          for (int32_t k = 0; k < I.len; ++k) {
            adj[I.a + k] += t * val[I.vb + k];
            adj[I.b + k] += t * val[I.va + k];
          }
          break;
        case Program::LSE_RANGE:
          adj[I.dst] = 0.0;
          for (int32_t k = 0; k < I.len; ++k)
            adj[I.a + k] += t * std::exp(val[I.va + k] - val[I.vd]);
          break;
        case Program::SOFTMAX: {
          // adj_i += p_i * (out_adj_i - p . out_adj), the reduction taken once,
          // as rev/fun/softmax.hpp does. The fold is written out rather than
          // handed to Eigen on purpose: stan-math's `res.val().dot(res.adj())`
          // reduces two var EXPRESSIONS, which have no packet access, so Eigen
          // takes the plain ascending path. Mapping our contiguous doubles and
          // calling .dot() would vectorize it and land a few ulp away.
          const double* p = val + I.vd;
          const double* oa = adj + I.dst;
          double d = p[0] * oa[0];
          for (int32_t k = 1; k < I.len; ++k) d += p[k] * oa[k];
          // Clear each output adjoint as its contribution is consumed, not in
          // a second pass: an in-place `x = softmax(x)` has dst and a as the
          // same cells, and a trailing clear would erase what this loop just
          // accumulated. The two stores are disjoint when the ranges are, so
          // this is the same arithmetic in that case.
          for (int32_t k = 0; k < I.len; ++k) {
            const double o = oa[k];
            adj[I.dst + k] = 0.0;
            adj[I.a + k] += p[k] * (o - d);
          }
          break;
        }
        case Program::LSE2:
          adj[I.dst] = 0.0;
          lse2_rule(t, val[I.va], val[I.vb], adj[I.a], adj[I.b]);
          break;
        case Program::LOG_DIFF_EXP:
          adj[I.dst] = 0.0;
          log_diff_exp_rule(t, val[I.va], val[I.vb], adj[I.a], adj[I.b]);
          break;
        case Program::LMULTIPLY:
          adj[I.dst] = 0.0;
          lmultiply_rule(t, val[I.va], val[I.vb], adj[I.a], adj[I.b]);
          break;
        case Program::LOG_MIX:
          adj[I.dst] = 0.0;
          log_mix_rule(t, val[I.va], val[I.vb], val[I.vc], adj[I.a], adj[I.b],
                       adj[I.c]);
          break;
        case Program::DENSITY: {
          // stan-math computes the partials in doubles through the recorder
          // (program_density.cpp); this only scales and accumulates them.
          // Descending, because the propagator pushes one tape entry per
          // operand in argument order and the reverse sweep runs them
          // backwards -- which shows only when two arguments share a
          // register, and then it is the difference between matching the
          // replay and nearly matching it.
          adj[I.dst] = 0.0;
          if (I.mask == 0) break;
          const int ar = program_density_arity(I.len);
          double part[kMaxDensityArgs] = {0, 0, 0, 0};
          if (ar > 3) {
            if (program_density_partials(I.len, I.mask, val + I.va, part))
              for (int k = ar; k-- > 0;)
                if ((I.mask >> k) & 1u) adj[I.a + k] += t * part[k];
            break;
          }
          const double args[3] = {val[I.va], val[I.vb], val[I.vc]};
          if (!program_density_partials(I.len, I.mask, args, part)) break;
          if (ar > 2 && (I.mask & 4u)) adj[I.c] += t * part[2];
          if (ar > 1 && (I.mask & 2u)) adj[I.b] += t * part[1];
          if (I.mask & 1u) adj[I.a] += t * part[0];
          break;
        }
        case Program::RANGE:
          ranged_step(I, val, adj);
          break;
        case Program::DYN_INDEX:
          adj[I.dst] = 0.0;
          adj[I.a + static_cast<int32_t>(val[I.vb]) - 1] += t;
          break;
        case Program::EXTREMA_RANGE: {
          adj[I.dst] = 0.0;
          if (I.len <= 0) break;
          const bool maximum = I.b != 0;
          int32_t winner = 0;
          double best = val[I.va];
          for (int32_t k = 1; k < I.len; ++k) {
            const double cand = val[I.va + k];
            if (maximum ? best < cand : cand < best) {
              best = cand;
              winner = k;
            }
          }
          adj[I.a + winner] += t;
          break;
        }
        case Program::DYN_SET:
        case Program::DYN_LSE_RANGE:
        case Program::JZ:
        case Program::JMP:
        case Program::DIAG_PRE_MULTIPLY:
        case Program::DIAG_POST_MULTIPLY:
        case Program::MDIVIDE_LEFT:
        case Program::MDIVIDE_RIGHT_SPD:
        case Program::TRANSFORM:
        case Program::PRINT:
        case Program::REJECT:
        case Program::PATH:
          break;  // gen_adjoint refuses these; unreachable
        case Program::RUN:
          run_adjoint_run(I, val, adj);
          pc += I.c - 1;
          break;
        case Program::CALL:
          break;  // handled before this switch
      }
    }
  };
  if (ap.segments.empty()) {
    run_segment(0, static_cast<int>(ap.code.size()));
  } else {
    for (int k = static_cast<int>(val[ap.trail]); k-- > 0;) {
      const auto& segment =
          ap.segments[static_cast<size_t>(val[ap.trail + 1 + k])];
      run_segment(segment.begin, segment.end);
    }
  }
}

}  // namespace stanli
