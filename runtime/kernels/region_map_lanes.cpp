#include <stanli/debug_switch.hpp>
#include <stanli/rejection.hpp>
#include <stanli/adjoint.hpp>
#include <stanli/adjoint_rules.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/program_density.hpp>
#include <stanli/region_map.hpp>
#include <stanli/structured_loop.hpp>
#include <stanli/vmath.hpp>

#include <algorithm>
#include <limits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <optional>
#include <memory>
#include <stdexcept>
#include <set>
#include <type_traits>
#include <string>
#include <string_view>

namespace stanli {
namespace {

// One case label per unary in STANLI_PROGRAM_UNARY_LIST, so that every
// switch over the lane opcodes covers the same unaries as the kernels.
#define STANLI_LANE_UNARY_CASE(code, fn, reads, pullback) case Program::code:

bool lane_opcode(Program::Code c) {
  switch (c) {
    case Program::CONST:
    case Program::FILL:
    case Program::CONSTR:
    case Program::MOV:
    case Program::ADD:
    case Program::SUB:
    case Program::MUL:
    case Program::DIV:
    case Program::FMA:
    case Program::IADD:
    case Program::ISUB:
    case Program::IMOD:
    case Program::INEG:
    case Program::POW:
    case Program::FMAX:
    case Program::FMIN:
    case Program::NEG:
      STANLI_PROGRAM_UNARY_LIST(STANLI_LANE_UNARY_CASE)
    case Program::GT:
    case Program::GE:
    case Program::LT:
    case Program::LE:
    case Program::EQ:
    case Program::DYN_INDEX:
    case Program::JZ:
    case Program::JMP:
    case Program::LSE2:
    case Program::LSE_RANGE:
    case Program::LOG_DIFF_EXP:
    case Program::LMULTIPLY:
    case Program::LOG_MIX:
    case Program::CALL:
    case Program::PATH:
      return true;
    default:
      return false;
  }
}

struct Span {
  int base = 0, len = 0;
};

bool overlaps(const Span& a, const Span& b) {
  return a.len > 0 && b.len > 0 && a.base < b.base + b.len &&
         b.base < a.base + a.len;
}

struct Refusal {
  std::string why;
};

[[noreturn]] void refuse(const std::string& why) { throw Refusal{why}; }

struct Lifetimes {
  std::vector<int> first, last;
  std::vector<char> link, pinned;

  explicit Lifetimes(size_t n)
      : first(n, std::numeric_limits<int>::max()),
        last(n, -1),
        link(n, 0),
        pinned(n, 0) {}

  void join(int base, int len) {
    for (int k = 1; k < len; ++k)
      if (base + k >= 0 && (size_t)(base + k) < link.size())
        link[(size_t)(base + k)] = 1;
  }

  void touch(int base, int len, int step) {
    join(base, len);
    for (int k = 0; k < len; ++k) {
      if (base + k < 0 || (size_t)(base + k) >= link.size()) continue;
      const size_t id = (size_t)(base + k);
      first[id] = std::min(first[id], step);
      last[id] = std::max(last[id], step);
    }
  }

  void hold(int base, int len, int horizon) {
    join(base, len);
    for (int k = 0; k < len; ++k)
      if (base + k >= 0 && (size_t)(base + k) < link.size())
        last[(size_t)(base + k)] = horizon;
  }

  void pin(int id) {
    if (id >= 0 && (size_t)id < pinned.size()) pinned[(size_t)id] = 1;
  }
};

int pack_slots(const Lifetimes& life, const std::vector<char>& sink,
               int horizon, std::vector<int32_t>& slot) {
  struct Unit {
    int base, len, first, last, at;
    bool sink;
  };
  std::vector<Unit> units;
  int widest = 1;
  for (int id = 0; id < (int)slot.size(); ++id) {
    if (slot[(size_t)id] < 0) continue;
    const bool is_sink = !sink.empty() && sink[(size_t)id];
    int first = life.first[(size_t)id], last = life.last[(size_t)id];
    if (life.pinned[(size_t)id] || first > last) first = -1, last = horizon;
    last = std::max(last, 0);
    if (life.link[(size_t)id] && !units.empty() &&
        units.back().base + units.back().len == id) {
      Unit& u = units.back();
      ++u.len;
      u.first = std::min(u.first, first);
      u.last = std::max(u.last, last);
      if (u.sink != is_sink) u.sink = false, u.first = -1, u.last = horizon;
      widest = std::max(widest, u.len);
    } else {
      units.push_back({id, 1, first, last, 0, is_sink});
    }
  }
  const auto order_by = [&](auto key) {
    std::vector<int> start((size_t)horizon + 3, 0), order;
    for (const Unit& u : units)
      if (!u.sink) ++start[(size_t)key(u) + 1];
    for (size_t k = 1; k < start.size(); ++k) start[k] += start[k - 1];
    order.resize((size_t)start.back());
    for (size_t i = 0; i < units.size(); ++i)
      if (!units[i].sink)
        order[(size_t)start[(size_t)key(units[i])]++] = (int)i;
    return order;
  };
  const std::vector<int> by_first =
      order_by([](const Unit& u) { return u.first + 1; });
  const std::vector<int> by_last =
      order_by([](const Unit& u) { return u.last; });
  std::vector<std::vector<int>> free_at((size_t)widest + 1);
  int next = 0;
  size_t ended = 0;
  for (const int ui : by_first) {
    Unit& u = units[(size_t)ui];
    for (;
         ended < by_last.size() && units[(size_t)by_last[ended]].last < u.first;
         ++ended) {
      const Unit& done = units[(size_t)by_last[ended]];
      free_at[(size_t)done.len].push_back(done.at);
    }
    auto& pool = free_at[(size_t)u.len];
    if (pool.empty()) {
      u.at = next;
      next += u.len;
    } else {
      u.at = pool.back();
      pool.pop_back();
    }
  }
  std::vector<int> scratch_row((size_t)widest + 1, -1);
  for (Unit& u : units) {
    if (!u.sink) continue;
    int& row = scratch_row[(size_t)u.len];
    if (row < 0) row = next, next += u.len;
    u.at = row;
  }
  for (const Unit& u : units)
    for (int k = 0; k < u.len; ++k) slot[(size_t)(u.base + k)] = u.at + k;
  return next;
}

class Analysis {
 public:
  Analysis(RegionMapProg& p, int64_t storage_limit, int64_t recompute_cells,
           bool tile_calls)
      : p_(p),
        plan_(p.lanes),
        limit_(storage_limit),
        recompute_cells_(recompute_cells),
        tile_calls_(tile_calls) {}

  void run() {
    check_opcodes();
    build_blocks();
    find_path();
    find_undefined_reads();
    analyze_invariance();
    classify_registers();
    classify_cells();
    find_adjoint_sinks();
    check_ranges();
    find_direct_indexes();
    assign_register_slots();
    assign_cell_slots();
    decode_operands();
    find_affine_reads();
    collect_seeds();
    build_windows();
    find_proven_gathers();
    count_sites();
    size_tiles();
  }

 private:
  RegionMapProg& p_;
  RegionMapLanePlan& plan_;
  int64_t limit_;
  int64_t recompute_cells_;
  bool tile_calls_;
  int n_cells_ = 0;
  std::vector<int> writes_;
  std::vector<char> undefined_read_;
  std::vector<char> invariant_reg_;
  std::vector<int> block_of_;

  bool shared_reg(int r) const {
    return r >= 0 && r < (int)plan_.reg_slot.size() && plan_.reg_slot[r] < 0;
  }
  bool shared_cell(int c) const { return plan_.cell_slot[(size_t)c] < 0; }

  void check_opcodes() {
    std::set<std::string> unsupported;
    for (const auto& I : p_.code)
      if (!lane_opcode(I.code))
        unsupported.insert(program_code_spec(I.code).name);
    for (const auto& A : p_.adj.code)
      if (!lane_opcode(A.code) || A.code == Program::JZ ||
          A.code == Program::JMP)
        unsupported.insert(program_code_spec(A.code).name);
    if (unsupported.empty()) return;
    std::string why = "opcodes not lane-batched:";
    for (const auto& name : unsupported) why += " " + name;
    refuse(why);
  }

  template <typename F>
  void each_instr_write(const Program::Instr& I, F f) const {
    switch (I.code) {
      case Program::JZ:
      case Program::JMP:
        break;
      case Program::CALL: {
        const Program::Call& call = p_.calls[(size_t)I.a];
        f(call.out, call.out_len);
        f(call.scratch, call.scratch_len);
        break;
      }
      case Program::CONSTR:
      case Program::FILL:
        f(I.dst, I.len);
        break;
      default:
        f(I.dst, 1);
    }
  }

  template <typename F>
  void each_body_write(F f) const {
    for (const auto& I : p_.code) each_instr_write(I, f);
  }

  template <typename F>
  void each_adjoint_value_read(const AdjInstr& A, F f) const {
    switch (A.code) {
      case Program::CALL: {
        const Program::Call& call = p_.calls[(size_t)A.a];
        for (int k = 0; k < call.n_in; ++k)
          f(call.bwd_value_in[k], call.in_len[k]);
        f(call.bwd_value_out, call.out_len);
        f(call.scratch, call.scratch_len);
        return;
      }
      case Program::MUL:
      case Program::FMA:
      case Program::FMAX:
      case Program::FMIN:
      case Program::LSE2:
      case Program::LOG_DIFF_EXP:
      case Program::LMULTIPLY:
        f(A.va, 1);
        f(A.vb, 1);
        return;
      case Program::DIV:
      case Program::POW:
        f(A.va, 1);
        f(A.vb, 1);
        f(A.vd, 1);
        return;
      case Program::LOG_MIX:
        f(A.va, 1);
        f(A.vb, 1);
        f(A.vc, 1);
        return;
      case Program::LSE_RANGE:
        f(A.va, A.len);
        f(A.vd, 1);
        return;
#define STANLI_LANE_UNARY_VALUE_READ(code, fn, reads, pullback) \
  case Program::code:                                           \
    if ((reads) != kUnaryReadsY) f(A.va, 1);                    \
    if ((reads) != kUnaryReadsX) f(A.vd, 1);                    \
    return;
        STANLI_PROGRAM_UNARY_LIST(STANLI_LANE_UNARY_VALUE_READ)
#undef STANLI_LANE_UNARY_VALUE_READ
      case Program::DYN_INDEX:
        f(A.vb, 1);
        return;
      default:
        return;
    }
  }

  void find_path() {
    const int n = p_.n_regs;
    const int segments = (int)p_.adj.segments.size();
    plan_.trail_reg.assign((size_t)n, 0);
    plan_.skip.assign(p_.code.size(), 0);
    plan_.segment_count = segments;
    plan_.segment_block.assign((size_t)segments, -1);
    if (segments == 0) return;
    const int trail = p_.adj.trail;
    if (trail < 0 || trail + segments + 1 > n)
      refuse("path trail out of range");
    for (int k = 0; k <= segments; ++k)
      plan_.trail_reg[(size_t)(trail + k)] = 1;
    const auto guard = [&](int reg) {
      return reg >= 0 && reg < n && plan_.trail_reg[(size_t)reg] != 0;
    };
    const auto reads_guard = [&](int reg, int len) {
      for (int k = 0; k < len; ++k)
        if (guard(reg + k)) refuse("a trail register is read as a value");
    };
    int reset = -1;
    int first_path = std::numeric_limits<int>::max();
    for (size_t pc = 0; pc < p_.code.size(); ++pc) {
      const Program::Instr& I = p_.code[pc];
      if (I.code == Program::PATH) {
        if (I.dst != trail || I.a < 0 || I.a >= segments)
          refuse("a path record does not match the trail");
        if (plan_.segment_block[(size_t)I.a] >= 0)
          refuse("a segment is recorded in two places");
        plan_.segment_block[(size_t)I.a] = block_of_[pc];
        plan_.skip[pc] = 1;
        first_path = std::min(first_path, (int)pc);
        continue;
      }
      each_body_read(I, reads_guard);
      if (I.code == Program::CONST && I.dst == trail) {
        if (reset >= 0 || block_of_[pc] != 0 || p_.pool[(size_t)I.a] != 0.0)
          refuse("the trail is not reset once in the entry block");
        reset = (int)pc;
        plan_.skip[pc] = 1;
        continue;
      }
      each_instr_write(I, [&](int reg, int len) {
        for (int k = 0; k < len; ++k)
          if (guard(reg + k)) refuse("a trail register has another writer");
      });
    }
    if (reset < 0 || reset > first_path)
      refuse("the trail is not reset before it is written");
    for (const auto& A : p_.adj.code) each_adjoint_value_read(A, reads_guard);
    for (int block : plan_.segment_block)
      if (block < 0) refuse("a segment is never recorded");
  }

  void classify_registers() {
    const int n = p_.n_regs;
    std::vector<char> per_lane((size_t)n, 0);
    each_body_write([&](int reg, int len) {
      for (int k = 0; k < len; ++k) {
        if (reg + k < 0 || reg + k >= n) refuse("register out of range");
        if (!plan_.trail_reg[(size_t)(reg + k)])
          per_lane[(size_t)(reg + k)] = 1;
      }
    });
    per_lane[(size_t)p_.iter_reg] = 1;
    plan_.reg_slot.assign((size_t)n, -1);
    for (int r = 0; r < n; ++r)
      if (per_lane[(size_t)r]) plan_.reg_slot[(size_t)r] = 0;
  }

  static bool pure_clear(Program::Code c) {
    switch (c) {
      case Program::CONST:
      case Program::GT:
      case Program::GE:
      case Program::LT:
      case Program::LE:
      case Program::EQ:
      case Program::IADD:
      case Program::ISUB:
      case Program::IMOD:
      case Program::INEG:
      case Program::FILL:
      case Program::CONSTR:
        return true;
      default:
        return false;
    }
  }

  template <typename F>
  void each_adjoint_accumulation(const AdjInstr& A, F f) const {
    switch (A.code) {
      case Program::CALL: {
        const Program::Call& call = p_.calls[(size_t)A.a];
        for (int k = 0; k < call.n_in; ++k)
          if (call.input_adjoint_mask & (1u << k))
            f(call.bwd_adj_in[k], call.in_len[k]);
        return;
      }
      case Program::FMA:
      case Program::LOG_MIX:
        f(A.a, 1);
        f(A.b, 1);
        f(A.c, 1);
        return;
      case Program::ADD:
      case Program::SUB:
      case Program::MUL:
      case Program::DIV:
      case Program::POW:
      case Program::FMAX:
      case Program::FMIN:
      case Program::LSE2:
      case Program::LOG_DIFF_EXP:
      case Program::LMULTIPLY:
        f(A.a, 1);
        f(A.b, 1);
        return;
      case Program::LSE_RANGE:
        f(A.a, A.len);
        return;
      case Program::MOV:
      case Program::NEG:
        STANLI_PROGRAM_UNARY_LIST(STANLI_LANE_UNARY_CASE)
        f(A.a, 1);
        return;
      default:
        return;
    }
  }

  int32_t reg_offset(int r) const {
    if (r < 0 || r >= (int)plan_.reg_slot.size()) return -1;
    const int s = plan_.reg_slot[(size_t)r];
    return s >= 0 ? s * kRegionMapTile : -1;
  }

  int32_t cell_offset(int c) const {
    if (c < 0 || c >= (int)plan_.cell_slot.size()) return -1;
    const int s = plan_.cell_slot[(size_t)c];
    return s >= 0 ? s * kRegionMapTile : -1;
  }

  void decode_operands() {
    plan_.ops.assign(p_.code.size(), {});
    for (size_t pc = 0; pc < p_.code.size(); ++pc) {
      const Program::Instr& I = p_.code[pc];
      auto& o = plan_.ops[pc];
      switch (I.code) {
        case Program::MOV:
        case Program::NEG:
          STANLI_PROGRAM_UNARY_LIST(STANLI_LANE_UNARY_CASE)
        case Program::INEG:
          o.dst = reg_offset(I.dst);
          o.a = reg_offset(I.a);
          break;
        case Program::ADD:
        case Program::SUB:
        case Program::MUL:
        case Program::DIV:
        case Program::IADD:
        case Program::ISUB:
        case Program::IMOD:
        case Program::POW:
        case Program::FMAX:
        case Program::FMIN:
        case Program::GT:
        case Program::GE:
        case Program::LT:
        case Program::LE:
        case Program::EQ:
        case Program::LSE2:
        case Program::LOG_DIFF_EXP:
        case Program::LMULTIPLY:
          o.dst = reg_offset(I.dst);
          o.a = reg_offset(I.a);
          o.b = reg_offset(I.b);
          break;
        case Program::FMA:
        case Program::LOG_MIX:
          o.dst = reg_offset(I.dst);
          o.a = reg_offset(I.a);
          o.b = reg_offset(I.b);
          o.c = reg_offset(I.c);
          break;
        case Program::CONST:
        case Program::DYN_INDEX:
          o.dst = reg_offset(I.dst);
          if (I.code == Program::DYN_INDEX) {
            o.a = reg_offset(I.a + I.c);
            o.b = reg_offset(I.b);
          }
          break;
        case Program::JZ:
          o.a = reg_offset(I.a);
          break;
        default:
          break;
      }
    }
    plan_.adj_ops.assign(p_.adj.code.size(), {});
    for (size_t pc = 0; pc < p_.adj.code.size(); ++pc) {
      const AdjInstr& A = p_.adj.code[pc];
      auto& o = plan_.adj_ops[pc];
      if (A.code == Program::CALL) continue;
      o.dst = cell_offset(A.dst);
      o.a = cell_offset(A.a);
      o.b = cell_offset(A.b);
      o.c = cell_offset(A.c);
      o.va = reg_offset(A.va);
      o.vb = reg_offset(A.vb);
      o.vc = reg_offset(A.vc);
      o.vd = reg_offset(A.vd);
    }
  }

  Span adjoint_dst(const AdjInstr& A) const {
    switch (A.code) {
      case Program::CALL: {
        const Program::Call& call = p_.calls[(size_t)A.a];
        return {call.bwd_adj_out, call.out_len};
      }
      case Program::FILL:
      case Program::CONSTR:
        return {A.dst, A.len};
      default:
        return {A.dst, 1};
    }
  }

  void find_adjoint_sinks() {
    const size_t n = (size_t)n_cells_;
    plan_.adj_sink.assign(n, 0);
    for (size_t c = 0; c < n; ++c) plan_.adj_sink[c] = !shared_cell((int)c);
    for (const auto& A : p_.adj.code) {
      if (pure_clear(A.code)) continue;
      const Span d = adjoint_dst(A);
      for (int k = 0; k < d.len; ++k)
        if (d.base + k >= 0 && (size_t)(d.base + k) < n)
          plan_.adj_sink[(size_t)(d.base + k)] = 0;
    }
    plan_.adj_skip.assign(p_.adj.code.size(), 0);
    for (size_t pc = 0; pc < p_.adj.code.size(); ++pc) {
      const AdjInstr& A = p_.adj.code[pc];
      if (!pure_clear(A.code)) continue;
      const Span d = adjoint_dst(A);
      bool all = d.len > 0;
      for (int k = 0; k < d.len; ++k)
        all = all && d.base + k >= 0 && (size_t)(d.base + k) < n &&
              plan_.adj_sink[(size_t)(d.base + k)];
      plan_.adj_skip[pc] = all;
    }
  }

  void classify_cells() {
    n_cells_ = p_.adj.n_regs;
    const auto& map = p_.adj.adj_reg;
    std::vector<char> shared((size_t)n_cells_, 0);
    for (size_t k = 0; k + 1 < p_.ins.size(); ++k) {
      const auto& li = p_.ins[k];
      for (int i = 0; i < li.len; ++i) {
        const int32_t cell = map[(size_t)(li.reg + i)];
        if (cell < 0 || cell >= n_cells_) refuse("live-in cell out of range");
        shared[(size_t)cell] = 1;
      }
    }
    plan_.cell_slot.assign((size_t)n_cells_, -1);
    for (int c = 0; c < n_cells_; ++c)
      if (!shared[(size_t)c]) plan_.cell_slot[(size_t)c] = 0;
    plan_.live_in_cells.assign(p_.ins.size(), -1);
    for (size_t k = 0; k < p_.ins.size(); ++k) {
      const auto& li = p_.ins[k];
      if (li.len <= 0) continue;
      const int32_t first = map[(size_t)li.reg];
      bool run = first >= 0;
      for (int i = 1; i < li.len && run; ++i)
        run = map[(size_t)(li.reg + i)] == first + i;
      if (run) plan_.live_in_cells[k] = first;
    }
    const int32_t target = map[(size_t)p_.out_regs[0]];
    if (target < 0 || target >= n_cells_ || shared_cell(target))
      refuse("target cell is shared");
  }

  int place_in_blocks(const Lifetimes& life, std::vector<int32_t>& rest) {
    const int n = p_.n_regs;
    const int end = (int)p_.code.size();
    const int n_blocks = (int)plan_.blocks.size();
    constexpr int kUnwritten = -2;
    std::vector<int> home((size_t)n, kUnwritten);
    for (int pc = 0; pc < end; ++pc)
      each_instr_write(p_.code[(size_t)pc], [&](int base, int len) {
        for (int k = 0; k < len; ++k) {
          int& h = home[(size_t)(base + k)];
          const int b = block_of_[(size_t)pc];
          h = h == kUnwritten || h == b ? b : -1;
        }
      });
    for (int r = 0; r < n; ++r)
      if (rest[(size_t)r] < 0 || life.pinned[(size_t)r] ||
          life.last[(size_t)r] != end)
        home[(size_t)r] = -1;
    for (int r = 0; r < n;) {
      int e = r + 1;
      while (e < n && life.link[(size_t)e]) ++e;
      bool same = true;
      for (int k = r + 1; k < e; ++k)
        same = same && home[(size_t)k] == home[(size_t)r];
      if (!same) std::fill(home.begin() + r, home.begin() + e, -1);
      r = e;
    }
    std::vector<int> weight((size_t)n_blocks, 0), offset((size_t)n_blocks, 0);
    for (int r = 0; r < n; ++r)
      if (home[(size_t)r] >= 0) ++weight[(size_t)home[(size_t)r]];
    int height = 0;
    for (int b = 0; b < n_blocks; ++b) {
      const int top = offset[(size_t)b] + weight[(size_t)b];
      height = std::max(height, top);
      for (const int s :
           {plan_.blocks[(size_t)b].taken, plan_.blocks[(size_t)b].fall})
        if (s >= 0 && s < n_blocks)
          offset[(size_t)s] = std::max(offset[(size_t)s], top);
    }
    for (int r = 0; r < n; ++r) {
      if (home[(size_t)r] < 0) continue;
      plan_.reg_slot[(size_t)r] = offset[(size_t)home[(size_t)r]]++;
      rest[(size_t)r] = -1;
    }
    return height;
  }

  void assign_register_slots() {
    const int n = p_.n_regs;
    const int end = (int)p_.code.size();
    Lifetimes life((size_t)n);
    for (int pc = 0; pc < end; ++pc) {
      const Program::Instr& I = p_.code[(size_t)pc];
      each_instr_write(I, [&](int b, int l) { life.touch(b, l, pc); });
      each_body_read(I, [&](int b, int l) { life.touch(b, l, pc); });
    }
    for (const auto& A : p_.adj.code)
      each_adjoint_value_read(A, [&](int b, int l) { life.hold(b, l, end); });
    life.pin(p_.iter_reg);
    life.pin(p_.out_regs[0]);
    for (int r = 0; r < n; ++r)
      if (undefined_read_[(size_t)r]) life.pin(r);
    std::vector<int32_t> rest = plan_.reg_slot;
    const int height = place_in_blocks(life, rest);
    const int packed = pack_slots(life, {}, end, rest);
    for (int r = 0; r < n; ++r)
      if (rest[(size_t)r] >= 0)
        plan_.reg_slot[(size_t)r] = height + rest[(size_t)r];
    plan_.fwd_regs = height + packed;
  }

  void assign_cell_slots() {
    const int end = (int)p_.adj.code.size();
    Lifetimes life((size_t)n_cells_);
    for (int pc = 0; pc < end; ++pc) {
      if (plan_.adj_skip[(size_t)pc]) continue;
      const AdjInstr& A = p_.adj.code[(size_t)pc];
      const Span d = adjoint_dst(A);
      life.touch(d.base, d.len, pc);
      each_adjoint_accumulation(A, [&](int b, int l) { life.touch(b, l, pc); });
      if (A.code == Program::DYN_INDEX) life.touch(A.a, A.len, pc);
    }
    life.first[(size_t)p_.adj.adj_reg[(size_t)p_.out_regs[0]]] = -1;
    for (int r = 0; r < p_.n_regs; ++r)
      if (undefined_read_[(size_t)r] || r == p_.iter_reg)
        life.pin(p_.adj.adj_reg[(size_t)r]);
    plan_.adj_cells = pack_slots(life, plan_.adj_sink, end, plan_.cell_slot);
  }

  void same_class_regs(int base, int len, const char* what) const {
    if (len <= 0) return;
    if (base < 0 || base + len > p_.n_regs)
      refuse(std::string(what) + " range out of bounds");
    const bool s = shared_reg(base);
    for (int k = 1; k < len; ++k)
      if (shared_reg(base + k) != s)
        refuse(std::string(what) +
               " range mixes shared and per-lane registers");
  }

  void same_class_cells(int base, int len, const char* what) const {
    if (len <= 0) return;
    if (base < 0 || base + len > n_cells_)
      refuse(std::string(what) + " cell range out of bounds");
    const bool s = shared_cell(base);
    for (int k = 1; k < len; ++k)
      if (shared_cell(base + k) != s)
        refuse(std::string(what) +
               " cell range mixes shared and per-lane cells");
  }

  void per_lane_cells(int base, int len, const char* what) const {
    same_class_cells(base, len, what);
    if (len > 0 && shared_cell(base))
      refuse(std::string("adjoint consumes a shared cell (") + what + ")");
  }

  void check_ranges() {
    for (const auto& I : p_.code) {
      switch (I.code) {
        case Program::CONSTR:
        case Program::FILL:
          same_class_regs(I.dst, I.len, "constant fill");
          break;
        case Program::DYN_INDEX:
          same_class_regs(I.a + I.c, I.len, "indexed");
          break;
        case Program::CALL: {
          const Program::Call& call = p_.calls[(size_t)I.a];
          for (int k = 0; k < call.n_in; ++k)
            same_class_regs(call.in[k], call.in_len[k], "call input");
          same_class_regs(call.out, call.out_len, "call output");
          same_class_regs(call.scratch, call.scratch_len, "call scratch");
          break;
        }
        default:
          break;
      }
    }
    for (const auto& A : p_.adj.code) {
      switch (A.code) {
        case Program::CALL: {
          const Program::Call& call = p_.calls[(size_t)A.a];
          for (int k = 0; k < call.n_in; ++k)
            same_class_regs(call.bwd_value_in[k], call.in_len[k],
                            "call backward value");
          same_class_regs(call.bwd_value_out, call.out_len,
                          "call backward output");
          same_class_regs(call.scratch, call.scratch_len, "call scratch");
          for (int k = 0; k < call.n_in; ++k)
            if (call.input_adjoint_mask & (1u << k))
              same_class_cells(call.bwd_adj_in[k], call.in_len[k],
                               "call input adjoint");
          per_lane_cells(call.bwd_adj_out, call.out_len, "call output");
          break;
        }
        case Program::CONSTR:
        case Program::FILL:
          per_lane_cells(A.dst, A.len, "constant fill");
          break;
        case Program::DYN_INDEX:
          per_lane_cells(A.dst, 1, "indexed output");
          same_class_cells(A.a, A.len, "indexed");
          break;
        case Program::LSE_RANGE:
          per_lane_cells(A.dst, 1, "output");
          per_lane_cells(A.a, A.len, "log_sum_exp terms");
          break;
        default:
          per_lane_cells(A.dst, 1, "output");
          break;
      }
    }
  }

  template <typename F>
  void each_body_read(const Program::Instr& I, F f) const {
    switch (I.code) {
      case Program::JMP:
        return;
      case Program::JZ:
        f(I.a, 1);
        return;
      case Program::PATH:
        f(I.dst, 1);
        return;
      case Program::DYN_INDEX:
        f(I.a + I.c, I.len);
        f(I.b, 1);
        return;
      case Program::CALL: {
        const Program::Call& call = p_.calls[(size_t)I.a];
        for (int k = 0; k < call.n_in; ++k) f(call.in[k], call.in_len[k]);
        return;
      }
      default:
        break;
    }
    const int operand[3] = {I.a, I.b, I.c};
    for (int k = 0; k < 3; ++k)
      if (program_reads(I, k)) f(operand[k], program_input_len(I, k));
  }

  void find_undefined_reads() {
    const auto& blocks = plan_.blocks;
    const size_t n_blocks = blocks.size();
    const size_t n_regs = (size_t)p_.n_regs;
    std::vector<int> writes((size_t)p_.n_regs, 0);
    each_body_write([&](int reg, int len) {
      for (int k = 0; k < len; ++k) {
        if (reg + k < 0 || reg + k >= p_.n_regs)
          refuse("register out of range");
        ++writes[(size_t)(reg + k)];
      }
    });
    writes_ = writes;
    undefined_read_.assign(n_regs, 0);
    using Bits = std::vector<uint64_t>;
    const size_t words = (n_regs + 63) / 64;
    const auto test = [](const Bits& v, size_t r) {
      return (v[r >> 6] >> (r & 63)) & 1;
    };
    const auto set = [](Bits& v, size_t r) {
      v[r >> 6] |= uint64_t{1} << (r & 63);
    };
    std::vector<Bits> in(n_blocks);
    std::vector<char> reached(n_blocks, 0);
    reached[0] = 1;
    in[0].assign(words, 0);
    for (size_t r = 0; r < n_regs; ++r)
      if (writes[r] == 0) set(in[0], r);
    set(in[0], (size_t)p_.iter_reg);
    const auto meet = [&](size_t to, const Bits& from) {
      if (to >= n_blocks) return;
      if (!reached[to]) {
        reached[to] = 1;
        in[to] = from;
        return;
      }
      for (size_t k = 0; k < words; ++k) in[to][k] &= from[k];
    };
    for (size_t b = 0; b < n_blocks; ++b) {
      if (!reached[b]) continue;
      Bits defined = std::move(in[b]);
      for (int pc = blocks[b].begin; pc < blocks[b].end; ++pc) {
        const Program::Instr& I = p_.code[(size_t)pc];
        each_body_read(I, [&](int reg, int len) {
          for (int k = 0; k < len; ++k)
            if (!test(defined, (size_t)(reg + k)))
              undefined_read_[(size_t)(reg + k)] = 1;
        });
        switch (I.code) {
          case Program::JZ:
          case Program::JMP:
            break;
          case Program::CALL: {
            const Program::Call& call = p_.calls[(size_t)I.a];
            for (int k = 0; k < call.out_len; ++k)
              set(defined, (size_t)(call.out + k));
            for (int k = 0; k < call.scratch_len; ++k)
              set(defined, (size_t)(call.scratch + k));
            break;
          }
          case Program::CONSTR:
          case Program::FILL:
            for (int k = 0; k < I.len; ++k) set(defined, (size_t)(I.dst + k));
            break;
          default:
            set(defined, (size_t)I.dst);
        }
      }
      if (blocks[b].taken >= 0) meet((size_t)blocks[b].taken, defined);
      if (blocks[b].fall >= 0) meet((size_t)blocks[b].fall, defined);
    }
  }

  // A DYN_INDEX whose index is the loop variable, or the loop variable
  // plus or minus a shared register, steps by one from lane to lane.
  void find_affine_reads() {
    std::vector<int> writer((size_t)p_.n_regs, -1);
    for (size_t pc = 0; pc < p_.code.size(); ++pc)
      each_instr_write(p_.code[pc], [&](int reg, int len) {
        for (int k = 0; k < len; ++k) writer[(size_t)(reg + k)] = (int)pc;
      });
    const auto steps = [&](int r) {
      if (r == p_.iter_reg) return true;
      if (r < 0 || r >= p_.n_regs || writes_[(size_t)r] != 1 ||
          undefined_read_[(size_t)r] || writer[(size_t)r] < 0)
        return false;
      const Program::Instr& W = p_.code[(size_t)writer[(size_t)r]];
      if (W.code == Program::IADD)
        return (W.a == p_.iter_reg && shared_reg(W.b)) ||
               (W.b == p_.iter_reg && shared_reg(W.a));
      if (W.code == Program::ISUB) return W.a == p_.iter_reg && shared_reg(W.b);
      return false;
    };
    plan_.dyn_step.assign(p_.code.size(), 0);
    for (size_t pc = 0; pc < p_.code.size(); ++pc) {
      const Program::Instr& I = p_.code[pc];
      if (I.code != Program::DYN_INDEX || !steps(I.b) || shared_reg(I.b))
        continue;
      plan_.dyn_step[pc] = 1;
      ++plan_.affine_reads;
    }
  }

  void collect_seeds() {
    for (int r = 0; r < p_.n_regs; ++r) {
      const int s = plan_.reg_slot[(size_t)r];
      if (s >= 0 && undefined_read_[(size_t)r] && r != p_.iter_reg)
        plan_.seed_regs.push_back(r);
    }
  }

  bool shared_operand(int r) const {
    return r != p_.iter_reg &&
           (!writes_[(size_t)r] || invariant_reg_[(size_t)r]);
  }

  void analyze_invariance() {
    const int n = p_.n_regs;
    invariant_reg_.assign((size_t)n, 0);
    std::vector<char> excluded((size_t)n, 0);
    const auto exclude = [&](int base, int len) {
      if (len <= 1) return;
      for (int k = 0; k < len; ++k)
        if (base + k >= 0 && base + k < n) excluded[(size_t)(base + k)] = 1;
    };
    for (int r = 0; r < n; ++r)
      if (plan_.trail_reg[(size_t)r]) excluded[(size_t)r] = 1;
    for (const auto& I : p_.code) {
      switch (I.code) {
        case Program::CONSTR:
        case Program::FILL:
          exclude(I.dst, I.len);
          break;
        case Program::DYN_INDEX:
          exclude(I.a + I.c, I.len);
          break;
        case Program::CALL: {
          const Program::Call& call = p_.calls[(size_t)I.a];
          for (int k = 0; k < call.n_in; ++k)
            exclude(call.in[k], call.in_len[k]);
          exclude(call.out, call.out_len);
          exclude(call.scratch, call.scratch_len);
          break;
        }
        default:
          break;
      }
    }
    for (const auto& A : p_.adj.code) {
      if (A.code != Program::CALL) continue;
      const Program::Call& call = p_.calls[(size_t)A.a];
      for (int k = 0; k < call.n_in; ++k)
        exclude(call.bwd_value_in[k], call.in_len[k]);
      exclude(call.bwd_value_out, call.out_len);
    }
    plan_.invariant.assign(p_.code.size(), 0);
    for (size_t pc = 0; pc < p_.code.size(); ++pc) {
      const Program::Instr& I = p_.code[pc];
      if (I.code == Program::JMP) continue;
      bool reads = false, shared = true;
      each_body_read(I, [&](int reg, int len) {
        for (int k = 0; k < len; ++k) {
          reads = true;
          if (!shared_operand(reg + k)) shared = false;
        }
      });
      if (!reads || !shared) continue;
      plan_.invariant[pc] = 1;
      switch (I.code) {
        case Program::JZ:
        case Program::CALL:
        case Program::CONSTR:
        case Program::FILL:
        case Program::DYN_INDEX:
          continue;
        default:
          break;
      }
      const size_t d = (size_t)I.dst;
      if (writes_[d] != 1 || excluded[d] || undefined_read_[d]) continue;
      invariant_reg_[d] = 1;
    }
  }

  void build_blocks() {
    const int n = (int)p_.code.size();
    std::vector<char> leader((size_t)n + 1, 0);
    leader[0] = 1;
    for (int pc = 0; pc < n; ++pc) {
      const auto& I = p_.code[(size_t)pc];
      if (I.code != Program::JZ && I.code != Program::JMP) continue;
      if (I.dst <= pc || I.dst > n) refuse("jump is not forward");
      leader[(size_t)(pc + 1)] = 1;
      leader[(size_t)I.dst] = 1;
    }
    block_of_.assign((size_t)n + 1, 0);
    int blocks = 0;
    for (int pc = 0; pc < n; ++pc) {
      if (leader[(size_t)pc]) {
        ++blocks;
        plan_.blocks.emplace_back();
        plan_.blocks.back().begin = pc;
      }
      block_of_[(size_t)pc] = blocks - 1;
      plan_.blocks.back().end = pc + 1;
    }
    block_of_[(size_t)n] = blocks;
    for (auto& b : plan_.blocks) {
      const auto& last = p_.code[(size_t)(b.end - 1)];
      const bool jz = last.code == Program::JZ;
      const bool jmp = last.code == Program::JMP;
      if (jz || jmp) b.taken = block_of_[(size_t)last.dst];
      b.fall = jmp ? -1 : block_of_[(size_t)b.end];
    }
  }

  void build_windows() {
    plan_.calls.assign(p_.calls.size(), {});
    for (size_t i = 0; i < p_.calls.size(); ++i) {
      const Program::Call& call = p_.calls[i];
      auto& w = plan_.calls[i];
      for (int k = 0; k < call.n_in; ++k) {
        w.in_reg[k] = reg_offset(call.in[k]);
        w.val_in_reg[k] = reg_offset(call.bwd_value_in[k]);
        w.adj_in_cell[k] = cell_offset(call.bwd_adj_in[k]);
      }
      w.out_reg = reg_offset(call.out);
      w.scratch_reg = reg_offset(call.scratch);
      w.val_out_reg = reg_offset(call.bwd_value_out);
      w.adj_out_cell = cell_offset(call.bwd_adj_out);
      if (tile_calls_ && tile_callable(call, w)) {
        w.tile = tile_call_kind(call.opcode);
        ++plan_.tile_calls;
      }
      w.index_sites = index_sites_callable(call, w);
    }
    for (const auto& I : p_.code)
      if (I.code == Program::CALL) forward_window(I.a);
    for (const auto& A : p_.adj.code)
      if (A.code == Program::CALL) backward_window(A.a);
    for (const auto& w : plan_.calls)
      plan_.max_window = std::max({plan_.max_window, w.fwd_size, w.bwd_size});
  }

  // An index read from shared cells: its adjoint takes one dynamic site per
  // selected element instead of a row for every input cell, and its forward
  // reads the container in place. A data container takes no sites.
  bool index_sites_callable(const Program::Call& call,
                            const RegionMapLanePlan::CallWindow& w) const {
    if (call.opcode != OP_INDEX_DYNAMIC || !call.udata_owner ||
        call.forward == nullptr || call.backward == nullptr ||
        call.scratch_len != 0)
      return false;
    if (call.input_adjoint_mask & ((1u << call.n_in) - 1) & ~1u) return false;
    if (w.in_reg[0] >= 0 || w.val_in_reg[0] >= 0) return false;
    if (w.out_reg < 0 || w.adj_out_cell < 0) return false;
    return !(call.input_adjoint_mask & 1u) ||
           shared_adjoint_cell(call.bwd_adj_in[0]);
  }

  // Which gathers read selectors that take the same values in every
  // evaluation. A register varies when a parameter reaches it or when it is
  // written where a varying jump may skip. A jump varies when its condition
  // does or when a varying jump may skip it. The loop variable and the
  // live-ins that no parameter reaches do not vary.
  void find_proven_gathers() {
    const size_t n_code = p_.code.size();
    std::vector<char> varies((size_t)p_.n_regs, 0);
    for (const auto& li : p_.ins)
      if (li.active)
        for (int k = 0; k < li.len; ++k) varies[(size_t)(li.reg + k)] = 1;
    std::vector<char> skipped(n_code, 0), jump_varies(n_code, 0);
    for (bool changed = true; changed;) {
      changed = false;
      for (size_t pc = 0; pc < n_code; ++pc) {
        const Program::Instr& I = p_.code[pc];
        bool v = skipped[pc] != 0;
        each_body_read(I, [&](int reg, int len) {
          for (int k = 0; k < len; ++k) v = v || varies[(size_t)(reg + k)];
        });
        if (!v) continue;
        if (I.code == Program::JZ || I.code == Program::JMP) {
          if (jump_varies[pc]) continue;
          jump_varies[pc] = 1;
          for (size_t q = pc + 1; q < (size_t)I.dst && q < n_code; ++q)
            skipped[q] = 1;
          changed = true;
          continue;
        }
        each_instr_write(I, [&](int reg, int len) {
          for (int k = 0; k < len; ++k)
            if (!varies[(size_t)(reg + k)]) {
              varies[(size_t)(reg + k)] = 1;
              changed = true;
            }
        });
      }
    }
    std::vector<char> seen(p_.calls.size(), 0), proven_call(p_.calls.size(), 0);
    for (size_t pc = 0; pc < n_code; ++pc) {
      const Program::Instr& I = p_.code[pc];
      if (I.code != Program::CALL) continue;
      const auto& w = plan_.calls[(size_t)I.a];
      const Program::Call& call = p_.calls[(size_t)I.a];
      bool proven =
          w.index_sites && !skipped[pc] &&
          index_selection_static(
              *static_cast<const DynamicIndexSpec*>(call.udata_owner.get()));
      for (int k = 1; proven && k < call.n_in; ++k)
        for (int j = 0; proven && j < call.in_len[k]; ++j)
          proven = !varies[(size_t)(call.in[k] + j)];
      // A call that several instructions run is proven only if each is.
      proven_call[(size_t)I.a] =
          (seen[(size_t)I.a] ? proven_call[(size_t)I.a] : 1) && proven;
      seen[(size_t)I.a] = 1;
    }
    for (size_t i = 0; i < p_.calls.size(); ++i) {
      plan_.calls[i].proven = proven_call[i] != 0;
      plan_.proven_calls += proven_call[i] ? 1 : 0;
    }
  }

  bool tile_callable(const Program::Call& call,
                     const RegionMapLanePlan::CallWindow& w) const {
    const TileCallKind kind = tile_call_kind(call.opcode);
    if (kind == TileCallKind::None) return false;
    if (call.forward == nullptr || call.backward == nullptr) return false;
    if (call.n_in < 1 || call.n_in > 6 || call.out_len != 1) return false;
    const int scratch = kind == TileCallKind::Density ? call.n_in + 1 : 0;
    if (call.scratch_len != scratch) return false;
    if (kind == TileCallKind::Unary && call.n_in != 1) return false;
    if (!tile_call_accepts(kind, call.variant)) return false;
    if (!call.idata.empty() || call.udata_owner) return false;
    for (int k = 0; k < call.n_in; ++k)
      if (call.in_len[k] != 1) return false;
    if (w.out_reg < 0 || w.adj_out_cell < 0) return false;
    if (scratch && w.scratch_reg < 0) return false;
    for (int k = 0; k < call.n_in; ++k)
      if ((call.input_adjoint_mask & (1u << k)) && w.adj_in_cell[k] < 0 &&
          !shared_adjoint_cell(call.bwd_adj_in[k]))
        return false;
    return true;
  }

  bool shared_adjoint_cell(int c) const {
    return c >= 0 && (size_t)c < plan_.cell_slot.size() &&
           plan_.cell_slot[(size_t)c] < 0;
  }

  void forward_window(int index) {
    const Program::Call& call = p_.calls[(size_t)index];
    auto& w = plan_.calls[(size_t)index];
    w.fwd = call;
    std::vector<Span> written = {{call.out, call.out_len},
                                 {call.scratch, call.scratch_len}};
    std::vector<Span> read;
    for (int k = 0; k < call.n_in; ++k)
      read.push_back({call.in[k], call.in_len[k]});
    for (size_t i = 0; i < written.size(); ++i) {
      for (size_t j = i + 1; j < written.size(); ++j)
        if (overlaps(written[i], written[j]))
          refuse("call output ranges overlap");
      for (const auto& r : read)
        if (overlaps(written[i], r)) refuse("call reads what it writes");
    }
    int at = 0;
    for (int k = 0; k < call.n_in; ++k) {
      w.in_off[k] = at;
      w.fwd.in[k] = at;
      if (!(w.index_sites && k == 0)) at += call.in_len[k];
    }
    w.out_off = at;
    w.fwd.out = at;
    at += call.out_len;
    w.scratch_off = at;
    w.fwd.scratch = at;
    at += call.scratch_len;
    w.fwd_size = at;
  }

  void backward_window(int index) {
    const Program::Call& call = p_.calls[(size_t)index];
    auto& w = plan_.calls[(size_t)index];
    std::vector<Span> adj_spans;
    for (int k = 0; k < call.n_in; ++k)
      if (call.input_adjoint_mask & (1u << k))
        adj_spans.push_back({call.bwd_adj_in[k], call.in_len[k]});
    adj_spans.push_back({call.bwd_adj_out, call.out_len});
    for (size_t i = 0; i < adj_spans.size(); ++i)
      for (size_t j = i + 1; j < adj_spans.size(); ++j)
        if (overlaps(adj_spans[i], adj_spans[j]))
          refuse("call adjoint ranges overlap");
    const Span scratch{call.scratch, call.scratch_len};
    for (int k = 0; k < call.n_in; ++k)
      if (overlaps(scratch, {call.bwd_value_in[k], call.in_len[k]}))
        refuse("call scratch overlaps a value range");
    if (overlaps(scratch, {call.bwd_value_out, call.out_len}))
      refuse("call scratch overlaps a value range");
    int at = 0;
    if (w.index_sites) {
      // Only the selectors: the container stays where it lies.
      for (int k = 1; k < call.n_in; ++k) {
        w.val_in_off[k] = at;
        at += call.in_len[k];
      }
      w.bwd_size = at;
      return;
    }
    for (int k = 0; k < call.n_in; ++k) {
      w.val_in_off[k] = at;
      at += call.in_len[k];
    }
    w.val_out_off = at;
    at += call.out_len;
    w.bwd_scratch_off = at;
    at += call.scratch_len;
    for (int k = 0; k < call.n_in; ++k) {
      w.adj_in_off[k] = at;
      if (call.input_adjoint_mask & (1u << k)) at += call.in_len[k];
    }
    w.adj_out_off = at;
    at += call.out_len;
    w.bwd_size = at;
  }

  static std::vector<int> site_operands(const AdjInstr& A) {
    switch (A.code) {
      case Program::MOV:
      case Program::NEG:
        STANLI_PROGRAM_UNARY_LIST(STANLI_LANE_UNARY_CASE)
        return {A.a};
      case Program::ADD:
      case Program::SUB:
      case Program::MUL:
      case Program::DIV:
      case Program::POW:
      case Program::FMAX:
      case Program::FMIN:
      case Program::LSE2:
      case Program::LOG_DIFF_EXP:
      case Program::LMULTIPLY:
        return {A.a, A.b};
      case Program::FMA:
      case Program::LOG_MIX:
        return {A.a, A.b, A.c};
      default:
        return {};
    }
  }

  // The shared cells each adjoint instruction logs sites into, as spans.
  template <typename F>
  void each_site_span(size_t pc, F f) const {
    const AdjInstr& A = p_.adj.code[pc];
    if (A.code == Program::DYN_INDEX) {
      if (shared_cell(A.a)) f(A.a, A.len);
    } else if (A.code == Program::CALL) {
      const Program::Call& call = p_.calls[(size_t)A.a];
      for (int k = 0; k < call.n_in; ++k)
        if ((call.input_adjoint_mask & (1u << k)) &&
            shared_cell(call.bwd_adj_in[k]))
          f(call.bwd_adj_in[k], call.in_len[k]);
    } else {
      for (int c : site_operands(A))
        if (c >= 0 && c < n_cells_ && shared_cell(c)) f(c, 1);
    }
  }

  // The replay adds a tile's sites lane by lane, descending, and each
  // lane's sites in the order they were logged. For cells that only one
  // instruction logs into, that is the order in which the instruction's own
  // loop over the lanes visits them, so it can add there directly, with the
  // same result bit for bit. A container that no parameter reaches needs no
  // adjoint at all: its cells are not upstream of any parameter.
  void find_direct_indexes() {
    const size_t n_adj = p_.adj.code.size();
    plan_.adj_drop.assign(n_adj, 0);
    plan_.adj_direct.assign(n_adj, 0);
    const auto& map = p_.adj.adj_reg;
    std::vector<char> active_cell((size_t)n_cells_, 0);
    for (size_t k = 0; k + 1 < p_.ins.size(); ++k) {
      const auto& li = p_.ins[k];
      if (!li.active) continue;
      for (int i = 0; i < li.len; ++i)
        active_cell[(size_t)map[(size_t)(li.reg + i)]] = 1;
    }
    for (size_t pc = 0; pc < n_adj; ++pc) {
      const AdjInstr& A = p_.adj.code[pc];
      if (A.code != Program::DYN_INDEX || plan_.adj_skip[pc] ||
          !shared_cell(A.a))
        continue;
      bool active = false;
      for (int k = 0; k < A.len; ++k)
        active = active || active_cell[(size_t)(A.a + k)];
      plan_.adj_drop[pc] = !active;
    }
    std::vector<int> loggers((size_t)n_cells_, 0);
    for (size_t pc = 0; pc < n_adj; ++pc) {
      if (plan_.adj_skip[pc] || plan_.adj_drop[pc]) continue;
      each_site_span(pc, [&](int base, int len) {
        for (int k = 0; k < len; ++k) ++loggers[(size_t)(base + k)];
      });
    }
    for (size_t pc = 0; pc < n_adj; ++pc) {
      const AdjInstr& A = p_.adj.code[pc];
      if (A.code != Program::DYN_INDEX || plan_.adj_skip[pc] ||
          plan_.adj_drop[pc] || !shared_cell(A.a))
        continue;
      bool alone = true;
      for (int k = 0; k < A.len; ++k)
        alone = alone && loggers[(size_t)(A.a + k)] == 1;
      plan_.adj_direct[pc] = alone;
    }
  }

  void count_sites() {
    for (size_t pc = 0; pc < p_.adj.code.size(); ++pc) {
      const AdjInstr& A = p_.adj.code[pc];
      if (A.code == Program::DYN_INDEX) {
        if (shared_cell(A.a) && !plan_.adj_drop[pc] && !plan_.adj_direct[pc]) {
          ++plan_.max_sites;
          ++plan_.max_dynamic;
        }
      } else if (A.code == Program::CALL) {
        const Program::Call& call = p_.calls[(size_t)A.a];
        if (plan_.calls[(size_t)A.a].index_sites) {
          if (call.input_adjoint_mask & 1u) {
            plan_.max_sites += call.out_len;
            plan_.max_dynamic += call.out_len;
          }
          continue;
        }
        for (int k = 0; k < call.n_in; ++k)
          if ((call.input_adjoint_mask & (1u << k)) &&
              shared_cell(call.bwd_adj_in[k]))
            plan_.max_sites += call.in_len[k];
      } else {
        for (int c : site_operands(A))
          if (shared_cell(c)) ++plan_.max_sites;
      }
    }
  }

  void size_tiles() {
    plan_.tiles = (int)((p_.count + kRegionMapTile - 1) / kRegionMapTile);
    const int64_t adjoint = (int64_t)kRegionMapTile * plan_.adj_cells;
    const int64_t one_tile = (int64_t)kRegionMapTile * plan_.fwd_regs + adjoint;
    const int64_t all_tiles =
        (int64_t)plan_.tiles * kRegionMapTile * plan_.fwd_regs + adjoint;
    plan_.tile_recompute =
        plan_.fwd_regs > recompute_cells_ || all_tiles > limit_;
    plan_.storage = plan_.tile_recompute ? one_tile : all_tiles;
    if (plan_.storage > limit_) refuse("tile storage exceeds the save limit");
    plan_.mask_cells =
        (int64_t)plan_.segment_count * (plan_.tile_recompute ? 1 : plan_.tiles);
  }
};

using Mask = uint64_t;
constexpr int kTile = kRegionMapTile;

// A buffer of n values on the stack, or on the heap when n is large, so that
// an evaluation of an ordinary body allocates nothing.
template <typename T, size_t kStack = 256>
class SmallBuffer {
 public:
  explicit SmallBuffer(size_t n) {
    if (n > kStack) heap_.resize(n);
  }
  T* data() { return heap_.empty() ? local_ : heap_.data(); }

 private:
  T local_[kStack];
  std::vector<T> heap_;
};

class TileState {
 public:
  TileState(const RegionMapProg& p, double* reg, double* fwd, int lanes)
      : plan_(p.lanes),
        reg_(reg),
        fwd_(fwd),
        n_(lanes),
        full_(lanes == kTile ? ~Mask{0} : (Mask{1} << lanes) - 1) {}

  Mask full() const { return full_; }
  const double* base() const { return fwd_; }
  double* mutable_base() const { return fwd_; }
  const double* shared_regs() const { return reg_; }

  double* slot(int r) const {
    return fwd_ + (size_t)plan_.reg_slot[(size_t)r] * kTile;
  }
  bool per_lane(int r) const { return plan_.reg_slot[(size_t)r] >= 0; }

  double value(int r, int l) const {
    return per_lane(r) ? slot(r)[l] : reg_[r];
  }

  struct Lane {
    const double* p;
    double operator[](int l) const { return p[l]; }
  };
  struct Shared {
    double v;
    double operator[](int) const { return v; }
  };

  template <typename F>
  void with(int32_t off, int r, F&& f) const {
    if (off >= 0)
      f(Lane{fwd_ + off});
    else
      f(Shared{reg_[r]});
  }

  template <typename F>
  void with(int32_t off_a, int a, int32_t off_b, int b, F&& f) const {
    with(off_a, a, [&](auto A) { with(off_b, b, [&](auto B) { f(A, B); }); });
  }

  template <typename F>
  void with(int32_t off_a, int a, int32_t off_b, int b, int32_t off_c, int c,
            F&& f) const {
    with(off_a, a, off_b, b,
         [&](auto A, auto B) { with(off_c, c, [&](auto C) { f(A, B, C); }); });
  }

  int lanes() const { return n_; }

  // Whether an earlier evaluation of this executor has checked the
  // selectors of every proven gather.
  bool proven() const { return proven_; }
  void set_proven(bool proven) { proven_ = proven; }

  template <typename F>
  void each(Mask m, F&& f) const {
    if (m == full_) {
      for (int l = 0; l < n_; ++l) f(l);
    } else {
      for (; m; m &= m - 1) f(__builtin_ctzll(m));
    }
  }

  template <typename F>
  void binary(const RegionMapLanePlan::Operands& o, const Program::Instr& I,
              Mask m, F f) const {
    double* d = fwd_ + o.dst;
    with(o.a, I.a, o.b, I.b, [&](auto A, auto B) {
      if constexpr (std::is_same_v<decltype(A), Shared> &&
                    std::is_same_v<decltype(B), Shared>) {
        const double v = f(A.v, B.v);
        each(m, [&](int l) { d[l] = v; });
      } else {
        each(m, [&](int l) { d[l] = f(A[l], B[l]); });
      }
    });
  }

  template <typename F>
  void unary(const RegionMapLanePlan::Operands& o, const Program::Instr& I,
             Mask m, F f) const {
    double* d = fwd_ + o.dst;
    with(o.a, I.a, [&](auto A) {
      if constexpr (std::is_same_v<decltype(A), Shared>) {
        const double v = f(A.v);
        each(m, [&](int l) { d[l] = v; });
      } else {
        each(m, [&](int l) { d[l] = f(A[l]); });
      }
    });
  }

  // A unary through a span function of vmath.hpp, on the lanes in m only.
  // The other lanes hold arguments from the other side of a branch, such as
  // negative numbers for a log, which would send whole packets to vmath's
  // slow paths. A value's result does not depend on its position in a span,
  // so gathering the live lanes keeps every bit.
  template <typename Span, typename One>
  void unary_span(const RegionMapLanePlan::Operands& o, const Program::Instr& I,
                  Mask m, Span span, One one) const {
    double* d = fwd_ + o.dst;
    with(o.a, I.a, [&](auto A) {
      if constexpr (std::is_same_v<decltype(A), Shared>) {
        const double v = one(A.v);
        each(m, [&](int l) { d[l] = v; });
      } else if (m == full_) {
        span(A.p, d, static_cast<size_t>(n_));
      } else {
        double live[kTile];
        size_t k = 0;
        for (Mask r = m; r; r &= r - 1) live[k++] = A.p[__builtin_ctzll(r)];
        span(live, live, k);
        k = 0;
        for (Mask r = m; r; r &= r - 1) d[__builtin_ctzll(r)] = live[k++];
      }
    });
  }

  template <typename F>
  void ternary(const RegionMapLanePlan::Operands& o, const Program::Instr& I,
               Mask m, F f) const {
    double* d = fwd_ + o.dst;
    with(o.a, I.a, o.b, I.b, o.c, I.c, [&](auto A, auto B, auto C) {
      each(m, [&](int l) { d[l] = f(A[l], B[l], C[l]); });
    });
  }

 private:
  const RegionMapLanePlan& plan_;
  double* reg_;
  double* fwd_;
  int n_;
  Mask full_;
  bool proven_ = false;
};

// Per thread, so that chains running at once share no counter.
thread_local uint64_t tile_call_runs = 0;

constexpr int kTileCallColumns = 20;

struct TileLanes {
  int idx[kTile];
  int n = 0;
  bool direct = false;
  TileLanes(const TileState& t, Mask m) {
    direct = t.lanes() == kTile && m == t.full();
    if (direct) {
      for (int l = 0; l < kTile; ++l) idx[l] = l;
      n = kTile;
    } else {
      for (; m; m &= m - 1) idx[n++] = __builtin_ctzll(m);
    }
  }
};

Desc tile_operand(const TileLanes& lanes, int32_t off, const double* shared,
                  bool broadcast, const double* rows, double*& at) {
  if (off >= 0) {
    if (lanes.direct) return Desc{const_cast<double*>(rows + off), kTile};
    const double* src = rows + off;
    for (int i = 0; i < lanes.n; ++i) at[i] = src[lanes.idx[i]];
    const Desc d{at, (int64_t)lanes.n};
    at += lanes.n;
    return d;
  }
  if (!broadcast) return Desc{const_cast<double*>(shared), 1};
  std::fill_n(at, lanes.n, *shared);
  const Desc d{at, (int64_t)lanes.n};
  at += lanes.n;
  return d;
}

bool tile_call_forward(const RegionMapLanePlan::CallWindow& w,
                       const Program::Call& call, const TileState& t, Mask m,
                       KernelCtx& ctx) {
  const int n_in = call.n_in;
  const int n_scratch = call.scratch_len;
  const bool broadcast = w.tile == TileCallKind::Unary;
  const double* const base = t.base();
  double* const rows = t.mutable_base();
  const TileLanes lanes(t, m);
  const int n = lanes.n;
  ctx.variant = tile_call_variant(w.tile, call.variant);
  ctx.n_in = n_in;
  double buf[kTileCallColumns * kTile];
  double* at = buf;
  for (int k = 0; k < n_in; ++k)
    ctx.in[k] = tile_operand(lanes, w.in_reg[k], t.shared_regs() + call.in[k],
                             broadcast, base, at);
  double* out = rows + w.out_reg;
  double* scratch = n_scratch ? rows + w.scratch_reg : nullptr;
  if (!lanes.direct) {
    out = at;
    at += n;
    if (n_scratch) {
      scratch = at;
      for (int c = 0; c < n_scratch; ++c) {
        const double* src = base + w.scratch_reg + (size_t)c * kTile;
        for (int i = 0; i < n; ++i)
          scratch[(size_t)c * n + i] = src[lanes.idx[i]];
      }
    }
  }
  ctx.out = Desc{out, (int64_t)n};
  ctx.scratch = scratch;
  try {
    call.forward(ctx);
  } catch (const std::exception& e) {
    if (is_internal_error(e)) throw;
    return false;
  }
  if (!lanes.direct) {
    double* const out_row = rows + w.out_reg;
    for (int i = 0; i < n; ++i) out_row[lanes.idx[i]] = out[i];
    for (int c = 0; c < n_scratch; ++c) {
      double* dst = rows + w.scratch_reg + (size_t)c * kTile;
      for (int i = 0; i < n; ++i)
        dst[lanes.idx[i]] = scratch[(size_t)c * n + i];
    }
  }
  ++tile_call_runs;
  return true;
}

void exp_span(const double* x, double* y, size_t n) { vmath::exp(x, y, n); }
void log_span(const double* x, double* y, size_t n) { vmath::log(x, y, n); }
double exp_one(double x) { return vmath::exp(x); }
double log_one(double x) { return vmath::log(x); }

void lane_instruction(const RegionMapProg& p, const TileState& t, int pc,
                      Mask m, double* window, KernelCtx& call_ctx,
                      EvalState* state) {
  const Program::Instr& I = p.code[(size_t)pc];
  const auto& o = p.lanes.ops[(size_t)pc];
  switch (I.code) {
    case Program::CONST: {
      const double v = p.pool[(size_t)I.a];
      double* d = t.slot(I.dst);
      t.each(m, [&](int l) { d[l] = v; });
      break;
    }
    case Program::FILL: {
      const double v = p.pool[(size_t)I.a];
      for (int32_t i = 0; i < I.len; ++i) {
        double* d = t.slot(I.dst + i);
        t.each(m, [&](int l) { d[l] = v; });
      }
      break;
    }
    case Program::CONSTR:
      for (int32_t i = 0; i < I.len; ++i) {
        const double v = p.pool[(size_t)(I.a + i)];
        double* d = t.slot(I.dst + i);
        t.each(m, [&](int l) { d[l] = v; });
      }
      break;
    case Program::MOV:
      t.unary(o, I, m, [](double a) { return a; });
      break;
    case Program::ADD:
      t.binary(o, I, m, [](double a, double b) { return a + b; });
      break;
    case Program::SUB:
      t.binary(o, I, m, [](double a, double b) { return a - b; });
      break;
    case Program::MUL:
      t.binary(o, I, m, [](double a, double b) { return a * b; });
      break;
    case Program::DIV:
      t.binary(o, I, m, [](double a, double b) { return a / b; });
      break;
    case Program::IADD:
      t.binary(o, I, m, [](double a, double b) {
        return static_cast<double>(static_cast<int>(a) + static_cast<int>(b));
      });
      break;
    case Program::ISUB:
      t.binary(o, I, m, [](double a, double b) {
        return static_cast<double>(static_cast<int>(a) - static_cast<int>(b));
      });
      break;
    case Program::INEG:
      t.unary(o, I, m, [](double a) {
        return static_cast<double>(-static_cast<int>(a));
      });
      break;
    case Program::IMOD:
      t.binary(o, I, m, [](double a, double b) {
        return static_cast<double>(
            stan::math::modulus(static_cast<int>(a), static_cast<int>(b)));
      });
      break;
    case Program::POW: {
      const uint8_t law = static_cast<uint8_t>(I.len);
      t.binary(o, I, m, [law](double a, double b) {
        return program_pow<double>(law, a, b);
      });
      break;
    }
    case Program::FMAX:
    case Program::FMIN: {
      const uint8_t law = static_cast<uint8_t>(I.len);
      const bool maximum = I.code == Program::FMAX;
      t.binary(o, I, m, [law, maximum](double a, double b) {
        return program_extremum<double>(maximum, law, a, b);
      });
      break;
    }
    case Program::NEG:
      t.unary(o, I, m, [](double a) { return -a; });
      break;
#define STANLI_LANE_UNARY_FORWARD(code, fn, reads, pullback)        \
  case Program::code:                                               \
    if constexpr (Program::code == Program::EXP)                    \
      t.unary_span(o, I, m, exp_span, exp_one);                     \
    else if constexpr (Program::code == Program::LOG)               \
      t.unary_span(o, I, m, log_span, log_one);                     \
    else                                                            \
      t.unary(o, I, m, [](double a) { return stan::math::fn(a); }); \
    break;
      STANLI_PROGRAM_UNARY_LIST(STANLI_LANE_UNARY_FORWARD)
#undef STANLI_LANE_UNARY_FORWARD
    case Program::GT:
      t.binary(o, I, m, [](double a, double b) { return double(a > b); });
      break;
    case Program::GE:
      t.binary(o, I, m, [](double a, double b) { return double(a >= b); });
      break;
    case Program::LT:
      t.binary(o, I, m, [](double a, double b) { return double(a < b); });
      break;
    case Program::LE:
      t.binary(o, I, m, [](double a, double b) { return double(a <= b); });
      break;
    case Program::EQ:
      t.binary(o, I, m, [](double a, double b) { return double(a == b); });
      break;
    case Program::LSE2:
      t.binary(o, I, m, [](double a, double b) {
        return stan::math::log_sum_exp(a, b);
      });
      break;
    case Program::LSE_RANGE: {
      double* const d = t.slot(I.dst);
      SmallBuffer<double> buffer((size_t)I.len);
      double* const terms = buffer.data();
      t.each(m, [&](int l) {
        for (int32_t k = 0; k < I.len; ++k) terms[k] = t.value(I.a + k, l);
        d[l] = stan::math::log_sum_exp(
            Eigen::Map<const Eigen::VectorXd>(terms, I.len));
      });
      break;
    }
    case Program::LOG_DIFF_EXP:
      t.binary(o, I, m, [](double a, double b) {
        return stan::math::log_diff_exp(a, b);
      });
      break;
    case Program::LMULTIPLY:
      t.binary(o, I, m, [](double a, double b) {
        return stan::math::multiply_log(a, b);
      });
      break;
    case Program::FMA:
      t.ternary(o, I, m, [](double a, double b, double c) {
        return stan::math::fma(a, b, c);
      });
      break;
    case Program::LOG_MIX:
      t.ternary(o, I, m, [](double a, double b, double c) {
        return stan::math::log_mix(a, b, c);
      });
      break;
    case Program::DYN_INDEX: {
      double* d = t.slot(I.dst);
      const int first = I.a + I.c;
      const double len = static_cast<double>(I.len);
      if (p.lanes.dyn_step[(size_t)pc] && m) {
        // The index steps by one per lane, so the lanes in the mask read
        // inside the container when the lowest and the highest do.
        const double* const idx = t.base() + o.b;
        const int low = __builtin_ctzll(m), high = 63 - __builtin_clzll(m);
        const double lo = idx[low], hi = idx[high];
        if (std::isfinite(lo) && std::trunc(lo) == lo && lo >= 1.0 &&
            std::isfinite(hi) && std::trunc(hi) == hi && hi <= len &&
            hi - lo == high - low) {
          const int32_t at = static_cast<int32_t>(lo) - 1 - low;
          if (o.a >= 0) {
            const double* base = t.base() + o.a;
            t.each(m,
                   [&](int l) { d[l] = base[(size_t)(at + l) * kTile + l]; });
          } else {
            const double* base = t.shared_regs() + first + at;
            t.each(m, [&](int l) { d[l] = base[l]; });
          }
          break;
        }
      }
      t.with(o.b, I.b, [&](auto idx) {
        const auto pick = [&](auto read) {
          t.each(m, [&](int l) {
            const double raw = idx[l];
            if (!std::isfinite(raw) || std::trunc(raw) != raw || raw < 1.0 ||
                raw > len)
              throw_dyn_index_error(I.sub, raw, I.len);
            d[l] = read(static_cast<int32_t>(raw) - 1, l);
          });
        };
        if (o.a >= 0) {
          const double* base = t.base() + o.a;
          pick([&](int32_t k, int l) { return base[(size_t)k * kTile + l]; });
        } else {
          const double* base = t.shared_regs() + first;
          pick([&](int32_t k, int) { return base[k]; });
        }
      });
      break;
    }
    case Program::CALL: {
      const auto& w = p.lanes.calls[(size_t)I.a];
      const Program::Call& call = p.calls[(size_t)I.a];
      if (call.forward == nullptr)
        throw std::logic_error("unbound Program::CALL forward");
      bind_call_fwd_ctx(w.fwd, window, call_ctx, state);
      if (w.tile != TileCallKind::None) {
        if (tile_call_forward(w, call, t, m, call_ctx)) break;
        bind_call_fwd_ctx(w.fwd, window, call_ctx, state);
      }
      const double* const base = t.base();
      // An index read takes its container where it lies. The work per lane
      // grows with the number of selected elements, whatever the container's
      // size.
      if (w.index_sites)
        call_ctx.in[0] = Desc{const_cast<double*>(t.shared_regs()) + call.in[0],
                              call.in_len[0]};
      for (int k = w.index_sites ? 1 : 0; k < call.n_in; ++k)
        if (w.in_reg[k] < 0)
          std::copy_n(t.shared_regs() + call.in[k], call.in_len[k],
                      window + w.in_off[k]);
      const auto in_regs = [&](int l) {
        for (int k = 0; k < call.n_in; ++k)
          if (w.in_reg[k] >= 0)
            for (int j = 0; j < call.in_len[k]; ++j)
              window[w.in_off[k] + j] = base[w.in_reg[k] + j * kTile + l];
      };
      const KernelFn forward =
          w.proven && t.proven() ? index_trusted_read : call.forward;
      t.each(m, [&](int l) {
        in_regs(l);
        for (int j = 0; j < call.out_len; ++j)
          window[w.out_off + j] = base[w.out_reg + j * kTile + l];
        for (int j = 0; j < call.scratch_len; ++j)
          window[w.scratch_off + j] = base[w.scratch_reg + j * kTile + l];
        forward(call_ctx);
        double* const out = t.mutable_base();
        for (int j = 0; j < call.out_len; ++j)
          out[w.out_reg + j * kTile + l] = window[w.out_off + j];
        for (int j = 0; j < call.scratch_len; ++j)
          out[w.scratch_reg + j * kTile + l] = window[w.scratch_off + j];
      });
      break;
    }
    default:
      throw std::logic_error("opcode outside the lane whitelist");
  }
}

int popcount(Mask m) { return __builtin_popcountll(m); }

void tally_mask(Mask m, Mask full, uint64_t& n_full, uint64_t& n_partial,
                uint64_t& n_empty) {
  if (!m)
    ++n_empty;
  else if (m == full)
    ++n_full;
  else
    ++n_partial;
}

void tally_block(const RegionMapProg& p, const RegionMapLanePlan::Block& block,
                 Mask m, RegionMapTally& tally) {
  const int lanes = popcount(m);
  for (int pc = block.begin; pc < block.end; ++pc) {
    const auto& I = p.code[(size_t)pc];
    if (I.code == Program::JMP || p.lanes.skip[(size_t)pc]) continue;
    const size_t op = (size_t)I.code;
    ++tally.fwd_exec;
    tally.fwd_lanes += (uint64_t)lanes;
    ++tally.fwd_op[op];
    tally.fwd_op_lanes[op] += (uint64_t)lanes;
    if (p.lanes.invariant[(size_t)pc]) {
      ++tally.fwd_invariant;
      ++tally.fwd_op_invariant[op];
    }
  }
}

void lane_tile_forward(const RegionMapProg& p, const TileState& t,
                       double* window, KernelCtx& call_ctx, EvalState* state,
                       Mask* entry, double* seg_masks, RegionMapTally* tally) {
  const auto& blocks = p.lanes.blocks;
  std::fill_n(entry, blocks.size() + 1, Mask{0});
  entry[0] = t.full();
  for (size_t b = 0; b < blocks.size(); ++b) {
    const Mask m = entry[b];
    if (tally) {
      tally_mask(m, t.full(), tally->block_full, tally->block_partial,
                 tally->block_empty);
      if (m) tally_block(p, blocks[b], m, *tally);
    }
    if (!m) continue;
    const auto& block = blocks[b];
    const int last = block.end - 1;
    const auto& tail = p.code[(size_t)last];
    const bool jump = tail.code == Program::JZ || tail.code == Program::JMP;
    for (int pc = block.begin; pc < (jump ? last : block.end); ++pc)
      if (!p.lanes.skip[(size_t)pc])
        lane_instruction(p, t, pc, m, window, call_ctx, state);
    if (tail.code == Program::JMP) {
      entry[(size_t)block.taken] |= m;
    } else if (tail.code == Program::JZ) {
      Mask taken = 0;
      t.with(p.lanes.ops[(size_t)last].a, tail.a, [&](auto flag) {
        if constexpr (std::is_same_v<decltype(flag), TileState::Shared>) {
          taken = flag.v == 0.0 ? m : 0;
        } else {
          // Every lane of the tile, then the mask: a flag row has a cell
          // for each lane, and the inactive ones are discarded.
          for (int l = 0; l < t.lanes(); ++l)
            taken |= Mask{flag[l] == 0.0} << l;
          taken &= m;
        }
      });
      entry[(size_t)block.taken] |= taken;
      entry[(size_t)block.fall] |= m & ~taken;
    } else {
      entry[(size_t)block.fall] |= m;
    }
  }
  const auto& segment_block = p.lanes.segment_block;
  for (size_t s = 0; s < segment_block.size(); ++s) {
    const Mask m = entry[(size_t)segment_block[s]];
    std::memcpy(seg_masks + s, &m, sizeof m);
  }
}

class AdjointTile {
 public:
  AdjointTile(const RegionMapProg& p, const TileState& fwd, double* cells,
              double* shared, double* log)
      : plan_(p.lanes),
        fwd_(fwd),
        cells_(cells),
        shared_(shared),
        meta_(log),
        rows_(log + (size_t)2 * p.lanes.max_sites),
        idx_rows_(rows_ + (size_t)p.lanes.max_sites * kTile) {}

  bool shared_cell(int c) const { return plan_.cell_slot[(size_t)c] < 0; }

  double* cells() const { return cells_; }
  double* shared() const { return shared_; }

  double* cell(int c) const {
    return cells_ + (size_t)plan_.cell_slot[(size_t)c] * kTile;
  }

  double* acc(int c, int32_t off) {
    if (off >= 0) return cells_ + off;
    return open_row(c);
  }

  double* acc_rows(int base, int len) {
    double* first = nullptr;
    for (int j = 0; j < len; ++j) {
      double* row = open_row(base + j);
      if (!first) first = row;
    }
    return first;
  }

  struct Dynamic {
    double* value;
    double* index;
  };

  // `count` sites in consecutive rows: site i's values start at
  // value + i * kTile and its cell indices at index + i * kTile.
  Dynamic acc_dynamic(int count = 1) {
    if (n_sites_ + count > plan_.max_sites ||
        n_dynamic_ + count > plan_.max_dynamic)
      throw std::logic_error("lane adjoint site capacity exceeded");
    Dynamic d{rows_ + (size_t)n_sites_ * kTile,
              idx_rows_ + (size_t)n_dynamic_ * kTile};
    for (int i = 0; i < count; ++i) {
      std::fill_n(d.value + (size_t)i * kTile, fwd_.lanes(), 0.0);
      std::fill_n(d.index + (size_t)i * kTile, fwd_.lanes(), -1.0);
      meta_[2 * n_sites_] = -1.0;
      meta_[2 * n_sites_ + 1] = n_dynamic_;
      ++n_sites_;
      ++n_dynamic_;
    }
    return d;
  }

  // Adds every site into its shared cell: lanes descending, each lane's
  // sites in the order they were logged, which is the scalar map's order.
  // Sites with a fixed cell only interleave with the other sites of that
  // cell, so each cell takes its own sequence of additions, in a register.
  void replay() {
    constexpr int kGrouped = 64;
    bool fixed = n_sites_ <= kGrouped;
    for (int s = 0; s < n_sites_ && fixed; ++s) fixed = meta_[2 * s] >= 0.0;
    if (fixed) {
      int order[kGrouped];
      for (int s = 0; s < n_sites_; ++s) {
        int at = s;
        while (at > 0 && meta_[2 * order[at - 1]] > meta_[2 * s]) {
          order[at] = order[at - 1];
          --at;
        }
        order[at] = s;
      }
      const int lanes = fwd_.lanes();
      for (int g = 0; g < n_sites_;) {
        const double cell = meta_[2 * order[g]];
        int e = g + 1;
        while (e < n_sites_ && meta_[2 * order[e]] == cell) ++e;
        double acc = shared_[(size_t)cell];
        if (e == g + 1) {
          const double* row = rows_ + (size_t)order[g] * kTile;
          for (int l = lanes; l-- > 0;) acc += row[l];
        } else {
          for (int l = lanes; l-- > 0;)
            for (int k = g; k < e; ++k)
              acc += rows_[(size_t)order[k] * kTile + l];
        }
        shared_[(size_t)cell] = acc;
        g = e;
      }
      return;
    }
    for (int l = fwd_.lanes(); l-- > 0;) {
      for (int s = 0; s < n_sites_; ++s) {
        const double* row = rows_ + (size_t)s * kTile;
        if (meta_[2 * s] >= 0.0) {
          shared_[(size_t)meta_[2 * s]] += row[l];
        } else {
          const double idx = idx_rows_[(size_t)meta_[2 * s + 1] * kTile + l];
          if (idx >= 0.0) shared_[(size_t)idx] += row[l];
        }
      }
    }
  }

  const TileState& forward() const { return fwd_; }

  template <typename F>
  void with(int32_t off, int r, F&& f) const {
    fwd_.with(off, r, f);
  }
  template <typename F>
  void with(int32_t oa, int a, int32_t ob, int b, F&& f) const {
    fwd_.with(oa, a, ob, b, f);
  }
  template <typename F>
  void with(int32_t oa, int a, int32_t ob, int b, int32_t oc, int c,
            F&& f) const {
    fwd_.with(oa, a, ob, b, oc, c, f);
  }

  template <typename F>
  void each(Mask m, F&& f) const {
    if (m == fwd_.full()) {
      for (int l = fwd_.lanes(); l-- > 0;) f(l);
    } else {
      while (m) {
        const int l = 63 - __builtin_clzll(m);
        f(l);
        m &= ~(Mask{1} << l);
      }
    }
  }

 private:
  double* open_row(int c) {
    if (n_sites_ >= plan_.max_sites)
      throw std::logic_error("lane adjoint site capacity exceeded");
    double* row = rows_ + (size_t)n_sites_ * kTile;
    std::fill_n(row, fwd_.lanes(), 0.0);
    meta_[2 * n_sites_] = c;
    meta_[2 * n_sites_ + 1] = -1.0;
    ++n_sites_;
    return row;
  }

  const RegionMapLanePlan& plan_;
  const TileState& fwd_;
  double* cells_;
  double* shared_;
  double* meta_;
  double* rows_;
  double* idx_rows_;
  int n_sites_ = 0;
  int n_dynamic_ = 0;
};

void tile_call_backward(const RegionMapLanePlan::CallWindow& w,
                        const Program::Call& call, const AdjointTile& t, Mask m,
                        double* const rows[6], KernelCtx& ctx) {
  const TileState& f = t.forward();
  const int n_in = call.n_in;
  const int n_scratch = call.scratch_len;
  const bool unary = w.tile == TileCallKind::Unary;
  const double* const fbase = f.base();
  double* const cbase = t.cells();
  const TileLanes lanes(f, m);
  const int n = lanes.n;
  ctx.n_in = n_in;
  ctx.variant = tile_call_variant(w.tile, call.variant);
  ctx.idata = call.idata.data();
  ctx.n_idata = (int64_t)call.idata.size();
  ctx.udata = call.udata_owner.get();
  double buf[kTileCallColumns * kTile];
  double* at = buf;
  for (int k = 0; k < n_in; ++k)
    ctx.in[k] =
        tile_operand(lanes, w.val_in_reg[k],
                     f.shared_regs() + call.bwd_value_in[k], unary, fbase, at);
  double* adj[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
  for (int k = 0; k < n_in; ++k) {
    if (!(call.input_adjoint_mask & (1u << k))) {
      ctx.in_adj[k] = Desc{nullptr, (int64_t)n};
      continue;
    }
    if (lanes.direct) {
      adj[k] = rows[k] ? rows[k] : cbase + w.adj_in_cell[k];
    } else {
      adj[k] = at;
      at += n;
      if (rows[k]) {
        std::fill_n(adj[k], n, 0.0);
      } else {
        const double* src = cbase + w.adj_in_cell[k];
        for (int i = 0; i < n; ++i) adj[k][i] = src[lanes.idx[i]];
      }
    }
    ctx.in_adj[k] = Desc{adj[k], (int64_t)n};
  }
  double* const out_adj_cell = cbase + w.adj_out_cell;
  double* out_adj = out_adj_cell;
  if (!lanes.direct) {
    out_adj = at;
    at += n;
    for (int i = 0; i < n; ++i) out_adj[i] = out_adj_cell[lanes.idx[i]];
  }
  ctx.out_adj = out_adj[0];
  ctx.out_adj_vec = Desc{out_adj, (int64_t)n};
  if (unary) {
    ctx.out =
        tile_operand(lanes, w.val_out_reg, f.shared_regs() + call.bwd_value_out,
                     true, fbase, at);
  } else {
    ctx.out = Desc{out_adj, (int64_t)n};
  }
  double* scratch = n_scratch ? f.mutable_base() + w.scratch_reg : nullptr;
  if (n_scratch && !lanes.direct) {
    scratch = at;
    for (int c = 0; c < n_scratch; ++c) {
      const double* src = fbase + w.scratch_reg + (size_t)c * kTile;
      for (int i = 0; i < n; ++i)
        scratch[(size_t)c * n + i] = src[lanes.idx[i]];
    }
  }
  ctx.scratch = scratch;
  call.backward(ctx);
  if (lanes.direct) {
    std::fill_n(out_adj_cell, kTile, 0.0);
    return;
  }
  for (int k = 0; k < n_in; ++k) {
    if (!adj[k]) continue;
    double* const dst = rows[k] ? rows[k] : cbase + w.adj_in_cell[k];
    for (int i = 0; i < n; ++i) dst[lanes.idx[i]] = adj[k][i];
  }
  for (int i = 0; i < n; ++i) out_adj_cell[lanes.idx[i]] = 0.0;
}

// The adjoint of an index read from shared cells, without running its
// kernel: each lane's selected positions go into the index rows of one
// dynamic site per output element, and its output adjoint into the values.
// Replay then adds them as the kernel's backward would have.
void index_read_backward(const RegionMapLanePlan::CallWindow& w,
                         const Program::Call& call, AdjointTile& t, Mask m,
                         double* window, KernelCtx& ctx) {
  double* const cbase = t.cells();
  if (!(call.input_adjoint_mask & 1u)) {
    // A data container takes no adjoint, so the read only clears its own.
    for (int j = 0; j < call.out_len; ++j) {
      double* const d = cbase + w.adj_out_cell + j * kTile;
      t.each(m, [&](int l) { d[l] = 0.0; });
    }
    return;
  }
  const TileState& f = t.forward();
  const double* const fbase = f.base();
  const auto site = t.acc_dynamic(call.out_len);
  ctx.n_in = call.n_in;
  ctx.in[0] = Desc{nullptr, call.in_len[0]};
  for (int k = 1; k < call.n_in; ++k) {
    if (w.val_in_reg[k] < 0)
      std::copy_n(f.shared_regs() + call.bwd_value_in[k], call.in_len[k],
                  window + w.val_in_off[k]);
    ctx.in[k] = Desc{window + w.val_in_off[k], call.in_len[k]};
  }
  ctx.out = Desc{nullptr, call.out_len};
  const auto& spec =
      *static_cast<const DynamicIndexSpec*>(call.udata_owner.get());
  // This evaluation's forward checked these selectors.
  const bool trusted = index_selection_static(spec);
  t.each(m, [&](int l) {
    for (int k = 1; k < call.n_in; ++k)
      if (w.val_in_reg[k] >= 0)
        for (int j = 0; j < call.in_len[k]; ++j)
          window[w.val_in_off[k] + j] = fbase[w.val_in_reg[k] + j * kTile + l];
    const int64_t n =
        trusted ? index_trusted_positions(spec, ctx, site.index + l, kTile)
                : index_read_positions(spec, ctx, site.index + l, kTile);
    for (int64_t j = 0; j < n; ++j)
      site.index[j * kTile + l] += call.bwd_adj_in[0];
    for (int j = 0; j < call.out_len; ++j) {
      double& u = cbase[w.adj_out_cell + j * kTile + l];
      if (j < n) site.value[j * kTile + l] = u;
      u = 0.0;
    }
  });
}

void lane_adjoint_instruction(const RegionMapProg& p, AdjointTile& t, int pc,
                              Mask m, double* window, KernelCtx& ctx) {
  const AdjInstr& I = p.adj.code[(size_t)pc];
  const auto& o = p.lanes.adj_ops[(size_t)pc];
  const auto cells = [&](int32_t off) { return t.cells() + off; };
  switch (I.code) {
    case Program::CONST:
    case Program::GT:
    case Program::GE:
    case Program::LT:
    case Program::LE:
    case Program::EQ:
    case Program::IADD:
    case Program::ISUB:
    case Program::IMOD:
    case Program::INEG: {
      double* const d = cells(o.dst);
      t.each(m, [&](int l) { d[l] = 0.0; });
      return;
    }
    case Program::FILL:
    case Program::CONSTR:
      for (int32_t k = 0; k < I.len; ++k) {
        double* const d = t.cell(I.dst + k);
        t.each(m, [&](int l) { d[l] = 0.0; });
      }
      return;
    case Program::MOV: {
      double* const d = cells(o.dst);
      double* const a = t.acc(I.a, o.a);
      t.each(m, [&](int l) {
        const double u = d[l];
        d[l] = 0.0;
        a[l] += u;
      });
      return;
    }
    case Program::ADD: {
      double* const d = cells(o.dst);
      double* const a = t.acc(I.a, o.a);
      double* const b = t.acc(I.b, o.b);
      t.each(m, [&](int l) {
        const double u = d[l];
        d[l] = 0.0;
        a[l] += u;
        b[l] += u;
      });
      return;
    }
    case Program::SUB: {
      double* const d = cells(o.dst);
      double* const a = t.acc(I.a, o.a);
      double* const b = t.acc(I.b, o.b);
      t.each(m, [&](int l) {
        const double u = d[l];
        d[l] = 0.0;
        a[l] += u;
        b[l] -= u;
      });
      return;
    }
    case Program::MUL: {
      double* const d = cells(o.dst);
      double* const a = t.acc(I.a, o.a);
      double* const b = t.acc(I.b, o.b);
      t.with(o.va, I.va, o.vb, I.vb, [&](auto va, auto vb) {
        t.each(m, [&](int l) {
          const double u = d[l];
          d[l] = 0.0;
          a[l] += vb[l] * u;
          b[l] += va[l] * u;
        });
      });
      return;
    }
    case Program::FMA: {
      double* const d = cells(o.dst);
      double* const a = t.acc(I.a, o.a);
      double* const b = t.acc(I.b, o.b);
      double* const c = t.acc(I.c, o.c);
      t.with(o.va, I.va, o.vb, I.vb, [&](auto va, auto vb) {
        t.each(m, [&](int l) {
          const double u = d[l];
          d[l] = 0.0;
          a[l] += vb[l] * u;
          b[l] += va[l] * u;
          c[l] += u;
        });
      });
      return;
    }
    case Program::DIV: {
      double* const d = cells(o.dst);
      double* const a = t.acc(I.a, o.a);
      double* const b = t.acc(I.b, o.b);
      const bool safe = static_cast<uint8_t>(I.len) == kDivSafeGrouping;
      t.with(o.va, I.va, o.vb, I.vb, o.vd, I.vd,
             [&](auto va, auto vb, auto vd) {
               t.each(m, [&](int l) {
                 const double u = d[l];
                 d[l] = 0.0;
                 double da, db;
                 if (safe)
                   div_partials(u, vb[l], vd[l], &da, &db);
                 else
                   div_partials_replay(u, va[l], vb[l], &da, &db);
                 a[l] += da;
                 b[l] += db;
               });
             });
      return;
    }
    case Program::POW: {
      double* const d = cells(o.dst);
      double* const a = t.acc(I.a, o.a);
      double* const b = t.acc(I.b, o.b);
      const uint8_t law = static_cast<uint8_t>(I.len);
      t.with(o.va, I.va, o.vb, I.vb, o.vd, I.vd,
             [&](auto va, auto vb, auto vd) {
               t.each(m, [&](int l) {
                 const double u = d[l];
                 d[l] = 0.0;
                 pow_rule(law, u, va[l], vb[l], vd[l], a[l], b[l]);
               });
             });
      return;
    }
    case Program::FMAX:
    case Program::FMIN: {
      double* const d = cells(o.dst);
      double* const a = t.acc(I.a, o.a);
      double* const b = t.acc(I.b, o.b);
      const uint8_t law = static_cast<uint8_t>(I.len);
      const bool maximum = I.code == Program::FMAX;
      t.with(o.va, I.va, o.vb, I.vb, [&](auto va, auto vb) {
        t.each(m, [&](int l) {
          const double u = d[l];
          d[l] = 0.0;
          extremum_rule(maximum, law, u, va[l], vb[l], a[l], b[l]);
        });
      });
      return;
    }
    case Program::NEG: {
      double* const d = cells(o.dst);
      double* const a = t.acc(I.a, o.a);
      t.each(m, [&](int l) {
        const double u = d[l];
        d[l] = 0.0;
        a[l] -= u;
      });
      return;
    }
#define STANLI_LANE_UNARY_ADJOINT(code, fn, reads, pullback)               \
  case Program::code: {                                                    \
    double* const d = cells(o.dst);                                        \
    double* const a = t.acc(I.a, o.a);                                     \
    if constexpr ((reads) == kUnaryReadsXY) {                              \
      t.with(o.va, I.va, o.vd, I.vd, [&](auto xs, auto ys) {               \
        t.each(m, [&](int l) {                                             \
          const double u = d[l];                                           \
          d[l] = 0.0;                                                      \
          STANLI_UNARY_PULLBACK(reads, pullback, u, xs[l], ys[l], a[l])    \
        });                                                                \
      });                                                                  \
    } else {                                                               \
      const bool from_out = (reads) == kUnaryReadsY;                       \
      t.with(from_out ? o.vd : o.va, from_out ? I.vd : I.va, [&](auto v) { \
        t.each(m, [&](int l) {                                             \
          const double u = d[l];                                           \
          d[l] = 0.0;                                                      \
          STANLI_UNARY_PULLBACK(reads, pullback, u, v[l], v[l], a[l])      \
        });                                                                \
      });                                                                  \
    }                                                                      \
    return;                                                                \
  }
      STANLI_PROGRAM_UNARY_LIST(STANLI_LANE_UNARY_ADJOINT)
#undef STANLI_LANE_UNARY_ADJOINT
    case Program::LSE2:
    case Program::LOG_DIFF_EXP: {
      double* const d = cells(o.dst);
      double* const a = t.acc(I.a, o.a);
      double* const b = t.acc(I.b, o.b);
      const bool lse = I.code == Program::LSE2;
      t.with(o.va, I.va, o.vb, I.vb, [&](auto va, auto vb) {
        t.each(m, [&](int l) {
          const double u = d[l];
          d[l] = 0.0;
          if (lse)
            lse2_rule(u, va[l], vb[l], a[l], b[l]);
          else
            log_diff_exp_rule(u, va[l], vb[l], a[l], b[l]);
        });
      });
      return;
    }
    case Program::LSE_RANGE: {
      double* const d = cells(o.dst);
      double* const terms = cells(o.a);
      const TileState& f = t.forward();
      t.each(m, [&](int l) {
        const double u = d[l];
        d[l] = 0.0;
        const double out = f.value(I.vd, l);
        for (int32_t k = 0; k < I.len; ++k)
          terms[(size_t)k * kTile + l] +=
              u * vmath::exp(f.value(I.va + k, l) - out);
      });
      return;
    }
    case Program::LMULTIPLY: {
      double* const d = cells(o.dst);
      double* const a = t.acc(I.a, o.a);
      double* const b = t.acc(I.b, o.b);
      t.with(o.va, I.va, o.vb, I.vb, [&](auto va, auto vb) {
        t.each(m, [&](int l) {
          const double u = d[l];
          d[l] = 0.0;
          lmultiply_rule(u, va[l], vb[l], a[l], b[l]);
        });
      });
      return;
    }
    case Program::LOG_MIX: {
      double* const d = cells(o.dst);
      double* const c = t.acc(I.c, o.c);
      double* const b = t.acc(I.b, o.b);
      double* const a = t.acc(I.a, o.a);
      t.with(o.va, I.va, o.vb, I.vb, o.vc, I.vc,
             [&](auto va, auto vb, auto vc) {
               t.each(m, [&](int l) {
                 const double u = d[l];
                 d[l] = 0.0;
                 log_mix_rule(u, va[l], vb[l], vc[l], a[l], b[l], c[l]);
               });
             });
      return;
    }
    case Program::DYN_INDEX: {
      double* const d = cells(o.dst);
      if (p.lanes.adj_drop[(size_t)pc]) {
        t.each(m, [&](int l) { d[l] = 0.0; });
        return;
      }
      t.with(o.vb, I.vb, [&](auto vb) {
        if (o.a < 0 && p.lanes.adj_direct[(size_t)pc]) {
          double* const base = t.shared() + I.a - 1;
          t.each(m, [&](int l) {
            const double u = d[l];
            d[l] = 0.0;
            base[static_cast<int32_t>(vb[l])] += u;
          });
          return;
        }
        if (o.a < 0) {
          const auto site = t.acc_dynamic();
          t.each(m, [&](int l) {
            const double u = d[l];
            d[l] = 0.0;
            site.value[l] = u;
            site.index[l] =
                static_cast<double>(I.a + static_cast<int32_t>(vb[l]) - 1);
          });
          return;
        }
        double* const base = t.cells() + o.a;
        t.each(m, [&](int l) {
          const double u = d[l];
          d[l] = 0.0;
          base[(size_t)(static_cast<int32_t>(vb[l]) - 1) * kTile + l] += u;
        });
      });
      return;
    }
    case Program::CALL: {
      const Program::Call& call = p.calls[(size_t)I.a];
      const auto& w = p.lanes.calls[(size_t)I.a];
      if (w.index_sites) {
        index_read_backward(w, call, t, m, window, ctx);
        return;
      }
      const TileState& f = t.forward();
      double* rows[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
      for (int k = 0; k < call.n_in; ++k)
        if ((call.input_adjoint_mask & (1u << k)) &&
            t.shared_cell(call.bwd_adj_in[k]))
          rows[k] = t.acc_rows(call.bwd_adj_in[k], call.in_len[k]);
      if (w.tile != TileCallKind::None) {
        tile_call_backward(w, call, t, m, rows, ctx);
        return;
      }
      const double* const fbase = f.base();
      double* const cbase = t.cells();
      for (int k = 0; k < call.n_in; ++k) {
        if (w.val_in_reg[k] < 0)
          std::copy_n(f.shared_regs() + call.bwd_value_in[k], call.in_len[k],
                      window + w.val_in_off[k]);
      }
      if (w.val_out_reg < 0)
        std::copy_n(f.shared_regs() + call.bwd_value_out, call.out_len,
                    window + w.val_out_off);
      ctx.n_in = call.n_in;
      for (int k = 0; k < call.n_in; ++k) {
        ctx.in[k] = Desc{window + w.val_in_off[k], call.in_len[k]};
        ctx.in_adj[k] = (call.input_adjoint_mask & (uint8_t)(1u << k))
                            ? Desc{window + w.adj_in_off[k], call.in_len[k]}
                            : Desc{nullptr, call.in_len[k]};
      }
      ctx.out = Desc{window + w.val_out_off, call.out_len};
      ctx.out_adj_vec = Desc{window + w.adj_out_off, call.out_len};
      ctx.variant = call.variant;
      ctx.scratch = window + w.bwd_scratch_off;
      ctx.idata = call.idata.data();
      ctx.n_idata = (int64_t)call.idata.size();
      ctx.udata = call.udata_owner.get();
      t.each(m, [&](int l) {
        for (int k = 0; k < call.n_in; ++k) {
          if (w.val_in_reg[k] >= 0)
            for (int j = 0; j < call.in_len[k]; ++j)
              window[w.val_in_off[k] + j] =
                  fbase[w.val_in_reg[k] + j * kTile + l];
          if (call.input_adjoint_mask & (1u << k)) {
            if (rows[k])
              std::fill_n(window + w.adj_in_off[k], call.in_len[k], 0.0);
            else
              for (int j = 0; j < call.in_len[k]; ++j)
                window[w.adj_in_off[k] + j] =
                    cbase[w.adj_in_cell[k] + j * kTile + l];
          }
        }
        if (w.val_out_reg >= 0)
          for (int j = 0; j < call.out_len; ++j)
            window[w.val_out_off + j] = fbase[w.val_out_reg + j * kTile + l];
        for (int j = 0; j < call.scratch_len; ++j)
          window[w.bwd_scratch_off + j] = fbase[w.scratch_reg + j * kTile + l];
        for (int j = 0; j < call.out_len; ++j)
          window[w.adj_out_off + j] = cbase[w.adj_out_cell + j * kTile + l];
        ctx.out_adj = call.out_len == 1 ? window[w.adj_out_off] : 0.0;
        call.backward(ctx);
        for (int k = 0; k < call.n_in; ++k)
          if (call.input_adjoint_mask & (1u << k)) {
            if (rows[k])
              for (int j = 0; j < call.in_len[k]; ++j)
                rows[k][(size_t)j * kTile + l] = window[w.adj_in_off[k] + j];
            else
              for (int j = 0; j < call.in_len[k]; ++j)
                cbase[w.adj_in_cell[k] + j * kTile + l] =
                    window[w.adj_in_off[k] + j];
          }
        double* const fout = f.mutable_base();
        for (int j = 0; j < call.scratch_len; ++j)
          fout[w.scratch_reg + j * kTile + l] = window[w.bwd_scratch_off + j];
        for (int j = 0; j < call.out_len; ++j)
          cbase[w.adj_out_cell + j * kTile + l] = 0.0;
      });
      return;
    }
    default:
      throw std::logic_error("adjoint opcode outside the lane whitelist");
  }
}

thread_local uint64_t lane_runs = 0;

void merge_tally(RegionMapProfile& profile, const RegionMapTally& tally) {
  std::lock_guard<std::mutex> lock(profile.mu);
  profile.total.add(tally);
}

#ifndef STANLI_NO_STDIO
std::string percent(uint64_t part, uint64_t whole) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.1f%%",
                whole ? 100.0 * (double)part / (double)whole : 0.0);
  return buf;
}

std::string occupancy(uint64_t lanes, uint64_t exec) {
  return percent(lanes, exec * (uint64_t)kTile);
}

void print_profile(const RegionMapProfile& pr) {
  const RegionMapTally& t = pr.total;
  std::fprintf(stderr,
               "region_map_profile %s: iterations=%lld body=%d form=%s "
               "hoisted=%d evaluations=%llu tiles=%llu\n",
               pr.label.c_str(), (long long)pr.iterations, pr.body,
               pr.form.c_str(), pr.hoisted, (unsigned long long)t.evaluations,
               (unsigned long long)t.tiles);
  std::fprintf(stderr,
               "  forward: instrs=%llu lanes=%llu occupancy=%s "
               "shared-operand-only=%llu (%s)\n",
               (unsigned long long)t.fwd_exec, (unsigned long long)t.fwd_lanes,
               occupancy(t.fwd_lanes, t.fwd_exec).c_str(),
               (unsigned long long)t.fwd_invariant,
               percent(t.fwd_invariant, t.fwd_exec).c_str());
  std::fprintf(stderr,
               "  adjoint: instrs=%llu lanes=%llu occupancy=%s cleared=%llu\n",
               (unsigned long long)t.adj_exec, (unsigned long long)t.adj_lanes,
               occupancy(t.adj_lanes, t.adj_exec).c_str(),
               (unsigned long long)t.adj_cleared);
  std::fprintf(
      stderr,
      "  block entries: full=%llu partial=%llu empty=%llu | "
      "segment entries: full=%llu partial=%llu empty=%llu\n",
      (unsigned long long)t.block_full, (unsigned long long)t.block_partial,
      (unsigned long long)t.block_empty, (unsigned long long)t.seg_full,
      (unsigned long long)t.seg_partial, (unsigned long long)t.seg_empty);
  std::vector<int> codes;
  for (int c = 0; c < kRegionMapProfileCodes; ++c)
    if (t.fwd_op[c] || t.adj_op[c]) codes.push_back(c);
  std::sort(codes.begin(), codes.end(), [&](int a, int b) {
    return t.fwd_op[a] + t.adj_op[a] > t.fwd_op[b] + t.adj_op[b];
  });
  std::fprintf(stderr, "  %-14s %12s %7s %12s | %12s %7s\n", "opcode", "fwd",
               "occ", "shared-only", "adj", "occ");
  for (int c : codes)
    std::fprintf(stderr, "  %-14s %12llu %7s %12llu | %12llu %7s\n",
                 (size_t)c < program_code_count() ? kProgramOpSpecs[c].name
                                                  : std::to_string(c).c_str(),
                 (unsigned long long)t.fwd_op[c],
                 occupancy(t.fwd_op_lanes[c], t.fwd_op[c]).c_str(),
                 (unsigned long long)t.fwd_op_invariant[c],
                 (unsigned long long)t.adj_op[c],
                 occupancy(t.adj_op_lanes[c], t.adj_op[c]).c_str());
}
#endif

struct ProfileRegistry {
  std::mutex mu;
  std::vector<std::shared_ptr<RegionMapProfile>> all;
  ~ProfileRegistry() {
    // Exit-time summaries cannot use a host callback whose lifetime may
    // already have ended. Omit their stderr output in no-stdio builds.
#ifndef STANLI_NO_STDIO
    for (const auto& p : all) print_profile(*p);
#endif
  }
};

ProfileRegistry& profile_registry() {
  static ProfileRegistry registry;
  return registry;
}

std::shared_ptr<RegionMapProfile> make_profile(const RegionMapProg& p) {
  auto profile = std::make_shared<RegionMapProfile>();
  ProfileRegistry& registry = profile_registry();
  std::lock_guard<std::mutex> lock(registry.mu);
  profile->label = "map#" + std::to_string(registry.all.size()) +
                   (p.label.empty() ? "" : " (" + p.label + ")");
  profile->form =
      p.lanes.tile_recompute ? "lanes-tile-recompute" : "lanes-save";
  profile->body = (int)p.code.size();
  profile->iterations = p.count;
  registry.all.push_back(profile);
  return profile;
}

}  // namespace

void RegionMapTally::add(const RegionMapTally& o) {
  evaluations += o.evaluations;
  tiles += o.tiles;
  fwd_exec += o.fwd_exec;
  fwd_lanes += o.fwd_lanes;
  fwd_invariant += o.fwd_invariant;
  adj_exec += o.adj_exec;
  adj_lanes += o.adj_lanes;
  adj_cleared += o.adj_cleared;
  block_full += o.block_full;
  block_partial += o.block_partial;
  block_empty += o.block_empty;
  seg_full += o.seg_full;
  seg_partial += o.seg_partial;
  seg_empty += o.seg_empty;
  for (int c = 0; c < kRegionMapProfileCodes; ++c) {
    fwd_op[c] += o.fwd_op[c];
    fwd_op_lanes[c] += o.fwd_op_lanes[c];
    fwd_op_invariant[c] += o.fwd_op_invariant[c];
    adj_op[c] += o.adj_op[c];
    adj_op_lanes[c] += o.adj_op_lanes[c];
  }
}

std::string region_map_call_summary(const RegionMapProg& p) {
  std::map<std::string, int> counts;
  for (const auto& call : p.calls) ++counts[stanli::opcode_name(call.opcode)];
  std::string out = " calls=";
  for (const auto& [name, n] : counts)
    out += name + ":" + std::to_string(n) + ",";
  return out;
}

uint64_t region_map_tile_call_runs() { return tile_call_runs; }

thread_local uint64_t proven_runs = 0;

uint64_t region_map_proven_runs() { return proven_runs; }

uint64_t region_map_lane_runs() { return lane_runs; }

// Doubles per 64 bytes. The lane region starts on that boundary, so that
// its rows load the same way whatever the register count before it.
constexpr int64_t kLaneRegionAlignment = 8;

int64_t region_map_lane_cells(const RegionMapProg& p) {
  if (!p.lanes.active) return 0;
  const auto& l = p.lanes;
  return l.storage + l.max_window +
         (int64_t)l.max_sites * (2 + kRegionMapTile) +
         (int64_t)l.max_dynamic * kRegionMapTile + l.mask_cells +
         (kLaneRegionAlignment - 1);
}

double* region_map_lane_region(const RegionMapProg& p, double* scratch) {
  constexpr uintptr_t bytes = kLaneRegionAlignment * sizeof(double);
  const auto at =
      reinterpret_cast<uintptr_t>(scratch + p.n_regs + p.adj.n_regs);
  return reinterpret_cast<double*>((at + bytes - 1) & ~(bytes - 1));
}

static double* segment_masks(const RegionMapLanePlan& plan, double* region,
                             int tile) {
  double* base = region + plan.storage + plan.max_window +
                 (int64_t)plan.max_sites * (2 + kRegionMapTile) +
                 (int64_t)plan.max_dynamic * kRegionMapTile;
  return plan.tile_recompute ? base : base + (size_t)tile * plan.segment_count;
}

static double* tile_base(const RegionMapLanePlan& plan, double* tiles,
                         int tile) {
  return plan.tile_recompute ? tiles
                             : tiles + (size_t)tile * kTile * plan.fwd_regs;
}

static TileState seeded_tile(const RegionMapProg& p, double* reg, double* base,
                             int64_t first, int lanes) {
  const auto& plan = p.lanes;
  for (const int32_t r : plan.seed_regs)
    std::fill_n(base + (size_t)plan.reg_slot[(size_t)r] * kTile, kTile, reg[r]);
  double* iter = base + (size_t)plan.reg_slot[(size_t)p.iter_reg] * kTile;
  for (int l = 0; l < lanes; ++l)
    iter[l] = static_cast<double>(p.lo + first + l);
  return TileState(p, reg, base, lanes);
}

void region_map_lanes_forward(const RegionMapProg& p, KernelCtx& ctx,
                              double* region, bool proven) {
  ++lane_runs;
  if (proven) ++proven_runs;
  const auto& plan = p.lanes;
  double* tiles = region;
  double* window = region + plan.storage;
  double* reg = ctx.scratch;
  KernelCtx call_ctx;
  SmallBuffer<Mask> entry(plan.blocks.size() + 1);
  double total = 0.0;
  CompensatedSum compensated;
  const int target = p.out_regs[0];
  std::optional<RegionMapTally> tally;
  if (plan.profile) tally.emplace();
  RegionMapTally* counting = tally ? &*tally : nullptr;
  for (int tile = 0; tile < plan.tiles; ++tile) {
    const int64_t first = (int64_t)tile * kTile;
    const int lanes = (int)std::min<int64_t>(kTile, p.count - first);
    double* base = tile_base(plan, tiles, tile);
    TileState t = seeded_tile(p, reg, base, first, lanes);
    t.set_proven(proven);
    lane_tile_forward(p, t, window, call_ctx, ctx.eval_state, entry.data(),
                      segment_masks(plan, region, tile), counting);
    const double* out = t.slot(target);
    for (int l = 0; l < lanes; ++l) total += out[l];
    if (p.compensated)
      for (int l = 0; l < lanes; ++l) compensated.add(out[l]);
  }
  if (counting) {
    counting->evaluations = 1;
    counting->tiles = (uint64_t)plan.tiles;
    merge_tally(*plan.profile, *counting);
  }
  ctx.out.data[0] =
      p.compensated && p.count > kPlainSumMax ? compensated.result() : total;
}

void region_map_lanes_backward(const RegionMapProg& p, KernelCtx& ctx,
                               double* region, double* adj) {
  const auto& plan = p.lanes;
  const auto& map = p.adj.adj_reg;
  const double seed = ctx.out_adj_vec.data[0];
  const int target = map[(size_t)p.out_regs[0]];
  double* fwd_tiles = region;
  double* adj_tile = region + (size_t)(plan.tile_recompute ? 1 : plan.tiles) *
                                  kTile * plan.fwd_regs;
  double* window = region + plan.storage;
  double* log = window + plan.max_window;
  KernelCtx call_ctx;
  SmallBuffer<Mask> entry(plan.blocks.size() + 1);
  const bool verify = p.check_clean;
  std::optional<RegionMapTally> tally;
  if (plan.profile) tally.emplace();
  RegionMapTally* counting = tally ? &*tally : nullptr;
  struct DirtyOnThrow {
    double* tile;
    int cells;
    RegionMapProfile* profile;
    bool swept = false;
    ~DirtyOnThrow() {
      if (swept) return;
      std::fill_n(tile, (size_t)cells * kTile, 0.0);
      if (!profile) return;
      RegionMapTally cleared;
      cleared.adj_cleared = (uint64_t)cells;
      merge_tally(*profile, cleared);
    }
  } dirty{adj_tile, plan.adj_cells, plan.profile.get()};
  for (int tile = plan.tiles; tile-- > 0;) {
    const int64_t first = (int64_t)tile * kTile;
    const int lanes = (int)std::min<int64_t>(kTile, p.count - first);
    double* base = tile_base(plan, fwd_tiles, tile);
    TileState fwd = plan.tile_recompute
                        ? seeded_tile(p, ctx.scratch, base, first, lanes)
                        : TileState(p, ctx.scratch, base, lanes);
    // The forward of this evaluation checked every selector.
    fwd.set_proven(true);
    if (plan.tile_recompute)
      lane_tile_forward(p, fwd, window, call_ctx, ctx.eval_state, entry.data(),
                        segment_masks(plan, region, tile), counting);
    AdjointTile t(p, fwd, adj_tile, adj, log);
    const auto seed_cell = t.cell(target);
    for (int l = 0; l < lanes; ++l) seed_cell[l] += seed;
    const auto run = [&](int begin, int end, Mask m) {
      if (counting) {
        const int n = popcount(m);
        for (int pc = begin; pc < end; ++pc) {
          if (plan.adj_skip[(size_t)pc]) continue;
          const size_t op = (size_t)p.adj.code[(size_t)pc].code;
          ++counting->adj_exec;
          counting->adj_lanes += (uint64_t)n;
          ++counting->adj_op[op];
          counting->adj_op_lanes[op] += (uint64_t)n;
        }
      }
      for (int pc = begin; pc < end; ++pc)
        if (!plan.adj_skip[(size_t)pc])
          lane_adjoint_instruction(p, t, pc, m, window, call_ctx);
    };
    if (p.adj.segments.empty()) {
      run(0, (int)p.adj.code.size(), fwd.full());
    } else {
      const double* masks = segment_masks(plan, region, tile);
      for (size_t s = p.adj.segments.size(); s-- > 0;) {
        const auto& seg = p.adj.segments[s];
        Mask m;
        std::memcpy(&m, masks + s, sizeof m);
        if (counting)
          tally_mask(m, fwd.full(), counting->seg_full, counting->seg_partial,
                     counting->seg_empty);
        if (m) run(seg.begin, seg.end, m);
      }
    }
    t.replay();
    if (verify) {
      const auto& cell_slot = plan.cell_slot;
      for (size_t cell = 0; cell < cell_slot.size(); ++cell) {
        if (cell_slot[cell] < 0 || plan.adj_sink[cell]) continue;
        const double* row = adj_tile + (size_t)cell_slot[cell] * kTile;
        for (int l = 0; l < kTile; ++l)
          if (row[l] != 0.0)
            throw RegionMapUncleanSweep(
                "region_map_check_clean: adjoint cell " + std::to_string(cell) +
                " holds " + std::to_string(row[l]) +
                " after the sweep of iteration " +
                std::to_string(p.lo + first + l));
      }
    }
  }
  dirty.swept = true;
  if (counting) merge_tally(*plan.profile, *counting);
}

void plan_region_map_lanes(RegionMapProg& p, bool enabled,
                           int64_t storage_limit) {
  p.lanes = RegionMapLanePlan{};
  if (!enabled) {
    p.lanes.refusal = "off";
    return;
  }
  if (p.recompute) {
    p.lanes.refusal = "recompute";
    return;
  }
  try {
    int64_t recompute_cells = std::numeric_limits<int64_t>::max();
    if (const char* v = debug_env("STANLI_REGION_MAP_TILE_CELLS"))
      recompute_cells = std::strtoll(v, nullptr, 10);
    const char* tile_env = debug_env("STANLI_REGION_MAP_TILE_CALLS");
    const bool tile_calls = !(tile_env && std::string_view(tile_env) == "0");
    Analysis(p, storage_limit, recompute_cells, tile_calls).run();
    p.lanes.active = true;
    if (debug_env("STANLI_REGION_MAP_PROFILE"))
      p.lanes.profile = make_profile(p);
  } catch (const Refusal& r) {
    p.lanes = RegionMapLanePlan{};
    p.lanes.refusal = r.why;
  }
}

}  // namespace stanli
