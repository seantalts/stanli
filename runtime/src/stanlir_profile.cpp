// The interpreter's op profiler (stanlir_profile.hpp): the switch, the
// registry of runners' counters, and the reports.
#include <stanli/stanlir_profile.hpp>

#include <stanli/debug_switch.hpp>
#include <stanli/message_sink.hpp>
#include <stanli/optable.hpp>

// The stage query lands with the recorder (perf/761-recorder). A build
// does not depend on a header that is missing, so after it arrives this
// file needs a rebuild of its own (or a clean build) to show stages; once
// it is on every branch, include it unconditionally.
#if __has_include(<stanli/stanlir_stage.hpp>)
#include <stanli/stanlir_stage.hpp>
#define STANLI_PROFILE_STAGES 1
#endif

#include <algorithm>
#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <set>
#include <thread>

namespace stanli {
namespace ir {

namespace {

// -1: follow STANLI_PROFILE; 0 or 1: set_profiling's choice.
std::atomic<int> g_profiling{-1};

bool switch_on() {
  static const bool on = [] {
    const char* v = debug_env("STANLI_PROFILE");
    return v && v[0] && v[0] != '0';
  }();
  return on;
}

struct Entry {
  std::shared_ptr<const Module> module;
  std::string program;
  AdResult ad;
  uint32_t plain_fn = kNone, wa_fn = kNone;
  std::shared_ptr<OpProfile> acc;
};

// Never destroyed: the report at exit reads it.
std::mutex& registry_mutex() {
  static std::mutex* m = new std::mutex();
  return *m;
}
std::vector<Entry>& registry() {
  static std::vector<Entry>* r = new std::vector<Entry>();
  return *r;
}
// The function runs that the last report covered.
uint64_t g_reported_runs = 0;

uint64_t total_runs() {
  uint64_t n = 0;
  for (const Entry& e : registry())
    for (const FnStat& f : e.acc->fn) n += f.runs;
  return n;
}

void report_at_exit() {
  bool more;
  {
    std::lock_guard<std::mutex> lock(registry_mutex());
    more = total_runs() > g_reported_runs;
  }
  if (more) profile_report();
}

// The cost of one ProfileScope, which each op's time includes.
double scope_overhead_ns() {
  static const double ns = [] {
    OpProfile p(1, 1);
    p.cur = p.ops_of(0);
    TapeArena t;
    constexpr int kN = 200000;
    const auto t0 = std::chrono::steady_clock::now();
    for (int k = 0; k < kN; ++k) ProfileScope s(&p, 0, t, 1);
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::nano>(t1 - t0).count() / kN;
  }();
  return ns;
}

constexpr const char* kKindNames[] = {
    "Const",        "Arg",         "Unary",       "Binary",      "Ternary",
    "Cmp",          "Select",      "Cast",        "Extract",     "Insert",
    "Gather",       "ScatterAdd",  "Broadcast",   "Reshape",     "Concat",
    "Reduce",       "CallKernel",  "For",         "While",       "If",
    "Yield",        "TargetAdd",   "Reject",      "FatalError",  "Print",
    "Rng",          "TapePushF64", "TapePopF64",  "TapePushBit", "TapePopBit",
    "TapePushTrip", "TapePopTrip", "TapeReadF64", "TapeReadBit", "TapeReadTrip",
    "AdjAccum",     "AdjZero",     "AdjRead",     "Copy",        "CheckIndex",
    "DotRun"};
static_assert(std::size(kKindNames) == (size_t)OpKind::Count_);
constexpr const char* kUnaryNames[] = {
    "Neg",  "Exp",      "Log",   "Log1p", "Expm1", "Sin",   "Cos",   "Tan",
    "Sqrt", "Square",   "Fabs",  "Tanh",  "Sinh",  "Cosh",  "Atan",  "Asin",
    "Acos", "Lgamma",   "Erf",   "Erfc",  "Floor", "Ceil",  "Trunc", "Round",
    "Inv",  "InvLogit", "Logit", "INeg",  "Not",   "Log1m", "IAbs",  "Table"};
static_assert(std::size(kUnaryNames) == (size_t)UnaryOp::Count_);
constexpr const char* kBinaryNames[] = {
    "Add",  "Sub",       "Mul",       "Div",        "Pow",
    "Fmax", "Fmin",      "Atan2",     "Hypot",      "IAdd",
    "ISub", "IMul",      "IDiv",      "IMod",       "And",
    "Or",   "TripCount", "LogSumExp", "LogDiffExp", "MultiplyLog"};
static_assert(std::size(kBinaryNames) == (size_t)BinaryOp::Count_);
constexpr const char* kTernaryNames[] = {"Fma", "LogMix"};
static_assert(std::size(kTernaryNames) == (size_t)TernaryOp::Count_);
constexpr const char* kCmpNames[] = {"Lt", "Le", "Gt", "Ge", "Eq", "Ne"};
static_assert(std::size(kCmpNames) == (size_t)CmpOp::Count_);
constexpr const char* kReduceNames[] = {"Sum", "Max", "Min", "LogSumExp"};
static_assert(std::size(kReduceNames) == (size_t)ReduceOp::Count_);
constexpr const char* kCastNames[] = {"ToF64", "ToI32", "ToI1"};
static_assert(std::size(kCastNames) == (size_t)CastOp::Count_);
constexpr const char* kAdjNames[] = {
    "Whole",      "Assign",      "Index",      "Slice",       "Scatter",
    "GatherFrom", "InsertPull",  "Lp",         "SelectRoute", "UnaryRule",
    "BinaryRule", "TernaryRule", "ReduceRule", "DotRule"};
static_assert(std::size(kAdjNames) == (size_t)AdjMode::Count_);
constexpr const char* kCallNames[] = {"fwd",      "fwd_save", "bwd",
                                      "bwd_read", "dens_bwd", "dens_bwd_read"};

template <size_t N>
const char* name_of(const char* const (&names)[N], uint32_t k) {
  return k < N ? names[k] : "?";
}

// A UnaryOp's name; a Table row's is its graph opcode's (in aux).
const char* unary_name(uint32_t sub, uint32_t aux) {
  if ((UnaryOp)sub == UnaryOp::Table) return opcode_name((uint16_t)aux);
  return name_of(kUnaryNames, sub);
}

// What an op's report row is called: its kind, then its sub-op, kernel or
// adjoint mode, with " comp" for an op on a compensation cell and
// " folded" for a kCompensated op.
std::string op_key(const Module& m, const Op& op, bool comp_cell) {
  std::string k = kKindNames[(size_t)op.kind];
  switch (op.kind) {
    case OpKind::Unary:
      k += std::string(".") + unary_name(op.sub, op.aux);
      break;
    case OpKind::Binary:
      k += std::string(".") + name_of(kBinaryNames, op.sub);
      break;
    case OpKind::Ternary:
      k += std::string(".") + name_of(kTernaryNames, op.sub);
      break;
    case OpKind::Cmp:
      k += std::string(".") + name_of(kCmpNames, op.sub);
      break;
    case OpKind::Reduce:
      k += std::string(".") + name_of(kReduceNames, op.sub);
      break;
    case OpKind::Cast:
      k += std::string(".") + name_of(kCastNames, op.sub);
      break;
    case OpKind::AdjAccum: {
      const AdjMode mode = (AdjMode)op.sub;
      k += std::string(".") + name_of(kAdjNames, op.sub);
      if (mode == AdjMode::UnaryRule)
        k += std::string(".") + unary_name(op.aux & 0xFFFFu, op.aux >> 16);
      else if (mode == AdjMode::BinaryRule)
        k += std::string(".") + name_of(kBinaryNames, op.aux & 0xFFFFu);
      break;
    }
    case OpKind::AdjZero:
    case OpKind::AdjRead:
      if (op.n_in > 1) k += ".index";
      break;
    case OpKind::CallKernel:
    case OpKind::Rng:
      if (op.aux < m.sites.size())
        k += std::string(" ") + opcode_name(m.sites[op.aux].opcode);
      if (op.kind == OpKind::CallKernel)
        k += std::string(" ") + name_of(kCallNames, op.sub);
      break;
    default:
      break;
  }
  if (comp_cell) k += " comp";
  if (op.flags & kCompensated) k += " folded";
  return k;
}

// The elements (doubles) that one execution of op writes or moves, from
// the types alone.
int64_t op_elems(const Module& m, const Op& op) {
  const auto size = [&](ValueId v) { return m.types[v.v].size(); };
  const auto ins = [&] {
    int64_t n = 0;
    for (int k = 0; k < op.n_in; ++k) n += size(m.in(op, k));
    return n;
  };
  const auto outs = [&] {
    int64_t n = 0;
    for (int k = 0; k < op.n_out; ++k) n += size(m.out(op, k));
    return n;
  };
  switch (op.kind) {
    case OpKind::For:
    case OpKind::While:
    case OpKind::If:
    case OpKind::Yield:
    case OpKind::Reject:
    case OpKind::FatalError:
    case OpKind::Print:
      return 0;
    case OpKind::Extract:
    case OpKind::CheckIndex:
    case OpKind::TapePushBit:
    case OpKind::TapePopBit:
    case OpKind::TapeReadBit:
    case OpKind::TapePushTrip:
    case OpKind::TapePopTrip:
    case OpKind::TapeReadTrip:
      return 1;
    case OpKind::Insert:
      return size(m.in(op, op.n_in - 1));
    case OpKind::ScatterAdd:
      return size(m.in(op, 1));
    case OpKind::Reduce:
    case OpKind::TargetAdd:
      return size(m.in(op, 0));
    case OpKind::DotRun:
      return 2 * (int64_t)op.aux;
    case OpKind::TapePushF64:
      return ins();
    case OpKind::TapePopF64:
    case OpKind::TapeReadF64:
      return outs();
    case OpKind::CallKernel:
    case OpKind::Rng:
      return ins() + outs();
    case OpKind::AdjZero:
      if (op.n_in == 1) return size(m.in(op, 0));
      return op.n_in == 2 && m.type(m.in(op, 1)).rank >= 1 ? size(m.in(op, 1))
                                                           : 1;
    case OpKind::AdjRead:
      return op.n_in == 1 ? outs() : 1;
    case OpKind::AdjAccum:
      // The elements added: the seed's, or the indices'.
      switch ((AdjMode)op.sub) {
        case AdjMode::Whole:
        case AdjMode::Assign:
          return std::max(size(m.in(op, 0)), size(m.in(op, 1)));
        case AdjMode::Index:
          return 1;
        case AdjMode::Slice:
        case AdjMode::Lp:
        case AdjMode::ReduceRule:
          return size(m.in(op, 0));
        case AdjMode::Scatter:
          return size(m.in(op, 1));
        case AdjMode::GatherFrom:
          return size(m.in(op, 2));
        case AdjMode::InsertPull:
          return op.n_in == 3 && m.type(m.in(op, 2)).rank >= 1
                     ? size(m.in(op, 2))
                     : 1;
        case AdjMode::DotRule:
          return (int64_t)op.aux;
        default:  // a rule: its seed, the last operand
          return size(m.in(op, op.n_in - 1));
      }
    default:
      return outs();
  }
}

const char* role_of(const Entry& e, uint32_t fn) {
  if (fn == e.ad.fwd_fn) return "forward";
  if (fn == e.ad.bwd_fn) return "reverse";
  if (fn == e.plain_fn) return "values";
  if (fn == e.wa_fn) return "write_array";
  return "other";
}

struct Walk {
  const Module& m;
  std::vector<uint32_t> order, loop;  // ops in program order; innermost loop
  std::vector<int> depth;
  explicit Walk(const Module& mod, uint32_t body)
      : m(mod), loop(mod.ops.size(), kNone), depth(mod.ops.size(), 0) {
    region(body, kNone, 0);
  }
  void region(uint32_t r, uint32_t in_loop, int d) {
    for (uint32_t oi : m.regions[r].ops) {
      const Op& op = m.ops[oi];
      order.push_back(oi);
      loop[oi] = in_loop;
      depth[oi] = d;
      const bool is_loop = op.kind == OpKind::For || op.kind == OpKind::While;
      for (int k = 0; k < op.n_regions; ++k)
        region(op.first_region + (uint32_t)k, is_loop ? oi : in_loop,
               is_loop ? d + 1 : d);
    }
  }
};

#ifdef STANLI_PROFILE_STAGES
// The stage of an op of a forward function (StageMap): of its outputs, or
// of its inputs when it has none; an If by its condition.
void fill_stages(const Module& m, uint32_t fn, std::vector<ProfileRow>& rows) {
  const StageMap sm(m, fn);
  for (ProfileRow& r : rows) {
    const Op& op = m.ops[r.op];
    if (op.kind == OpKind::For || op.kind == OpKind::While) continue;
    Stage s;
    const auto join = [&](ValueId v) {
      const Stage t = sm.of(v);
      s.kind = std::max(s.kind, t.kind);
      s.depth = std::max(s.depth, t.depth);
    };
    if (op.kind == OpKind::If)
      join(m.in(op, 0));
    else if (op.n_out > 0)
      for (int k = 0; k < op.n_out; ++k) join(m.out(op, k));
    else
      for (int k = 0; k < op.n_in; ++k) join(m.in(op, k));
    r.stage = (int)s.kind;
    r.stage_depth = (int)s.depth;
  }
}
#endif

ProfileFunction function_profile(const std::vector<const Entry*>& group,
                                 int program_id, uint32_t fn) {
  const Entry& e = *group.front();
  const Module& m = *e.module;
  const double tick = profile_tick_ns();
  ProfileFunction pf;
  pf.program = e.program;
  pf.program_id = program_id;
  pf.role = role_of(e, fn);
  pf.fn = fn;
  std::vector<OpStat> sum(m.ops.size());
  uint64_t ticks = 0, zero_ticks = 0;
  for (const Entry* g : group) {
    const FnStat& f = g->acc->fn[fn];
    pf.runs += f.runs;
    ticks += f.ticks;
    zero_ticks += f.zero_ticks;
    pf.zeroed += f.zeroed;
    const std::vector<OpStat>& ops = g->acc->op[fn];
    for (size_t k = 0; k < ops.size(); ++k) {
      const OpStat& o = ops[k];
      OpStat& s = sum[k];
      s.count += o.count;
      s.ticks += o.ticks;
      s.self += o.self;
      s.trips += o.trips;
      s.push_f64 += o.push_f64;
      s.pop_f64 += o.pop_f64;
      s.push_ctl += o.push_ctl;
      s.pop_ctl += o.pop_ctl;
    }
  }
  pf.ns = (double)ticks * tick;
  pf.zero_ns = (double)zero_ticks * tick;
  const Function& f = m.functions[fn];
  std::set<uint32_t> comp_cells;
  for (uint32_t c : f.comp_cell)
    if (c != kNone) comp_cells.insert(c);
  const auto on_comp_cell = [&](const Op& op) {
    if (comp_cells.empty() || op.n_in < 1 ||
        (op.kind != OpKind::AdjZero && op.kind != OpKind::AdjRead &&
         op.kind != OpKind::AdjAccum))
      return false;
    const ValueId v = m.in(op, 0);
    return v.v < f.val_to_adj_cell.size() &&
           comp_cells.count(f.val_to_adj_cell[v.v]) > 0;
  };
  const Walk w(m, f.body);
  std::vector<int32_t> row_of(m.ops.size(), -1);
  for (uint32_t oi : w.order) {
    const OpStat& s = sum[oi];
    if (s.count == 0) continue;
    const Op& op = m.ops[oi];
    ProfileRow r;
    r.op = oi;
    r.comp_cell = on_comp_cell(op);
    r.compensated = (op.flags & kCompensated) != 0;
    r.key = op_key(m, op, r.comp_cell);
    r.loop = w.loop[oi];
    r.depth = w.depth[oi];
    r.count = s.count;
    r.trips = s.trips;
    r.incl_ns = (double)s.ticks * tick;
    r.self_ns = (double)s.self * tick;
    r.elems = (int64_t)s.count * op_elems(m, op);
    r.push_f64 = s.push_f64;
    r.pop_f64 = s.pop_f64;
    r.push_ctl = s.push_ctl;
    r.pop_ctl = s.pop_ctl;
    row_of[oi] = (int32_t)pf.ops.size();
    pf.ops.push_back(std::move(r));
  }
#ifdef STANLI_PROFILE_STAGES
  if (f.role != FunctionRole::Bwd) {
    fill_stages(m, fn, pf.ops);
    pf.has_stage = true;
  }
#endif
  const auto add = [](ProfileRow& to, const ProfileRow& r) {
    to.count += r.count;
    to.trips += r.trips;
    to.incl_ns += r.incl_ns;
    to.self_ns += r.self_ns;
    to.elems += r.elems;
    to.push_f64 += r.push_f64;
    to.pop_f64 += r.pop_f64;
    to.push_ctl += r.push_ctl;
    to.pop_ctl += r.pop_ctl;
  };
  const auto by_key = [&](const std::vector<const ProfileRow*>& rows) {
    std::map<std::string, ProfileRow> keyed;
    for (const ProfileRow* r : rows) {
      ProfileRow& k = keyed[r->key];
      k.key = r->key;
      k.compensated = r->compensated;
      k.comp_cell = r->comp_cell;
      add(k, *r);
    }
    std::vector<ProfileRow> out;
    for (auto& kv : keyed) out.push_back(std::move(kv.second));
    std::stable_sort(out.begin(), out.end(),
                     [](const ProfileRow& a, const ProfileRow& b) {
                       return a.self_ns > b.self_ns;
                     });
    return out;
  };
  std::vector<const ProfileRow*> all;
  for (const ProfileRow& r : pf.ops) all.push_back(&r);
  pf.keys = by_key(all);
  // Loops, each with the ops nested in it at any depth.
  for (const ProfileRow& r : pf.ops) {
    const Op& op = m.ops[r.op];
    if (op.kind != OpKind::For && op.kind != OpKind::While) continue;
    ProfileLoop l;
    l.op = r.op;
    l.parent = r.loop;
    l.depth = r.depth + 1;
    l.runs = r.count;
    l.trips = r.trips;
    l.incl_ns = r.incl_ns;
    std::vector<const ProfileRow*> inside;
    for (const ProfileRow& q : pf.ops) {
      for (uint32_t up = q.loop; up != kNone; up = w.loop[up])
        if (up == r.op) {
          inside.push_back(&q);
          l.ops += q.count;
          break;
        }
    }
    l.top = by_key(inside);
    pf.loops.push_back(std::move(l));
  }
  return pf;
}

#if defined(__MINGW32__) && !defined(__clang__)
__attribute__((format(gnu_printf, 1, 2)))
#elif defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 1, 2)))
#endif
std::string fmt(const char* f, ...);
std::string fmt(const char* f, ...) {
  char buf[512];
  va_list ap;
  va_start(ap, f);
  std::vsnprintf(buf, sizeof buf, f, ap);
  va_end(ap);
  return buf;
}

std::string loop_name(uint32_t op) {
  return op == kNone ? std::string("-") : "L" + std::to_string(op);
}

std::string json_string(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\';
    o += c;
  }
  return o + "\"";
}

}  // namespace

double profile_tick_ns() {
  static const double ns = [] {
#if defined(__aarch64__) && !defined(_MSC_VER)
    uint64_t f;
    asm volatile("mrs %0, cntfrq_el0" : "=r"(f));
    return f ? 1e9 / (double)f : 1.0;
#elif defined(__x86_64__) || defined(_M_X64)
    const auto c0 = std::chrono::steady_clock::now();
    const uint64_t t0 = profile_ticks();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    const uint64_t t1 = profile_ticks();
    const auto c1 = std::chrono::steady_clock::now();
    const double elapsed =
        std::chrono::duration<double, std::nano>(c1 - c0).count();
    return t1 > t0 ? elapsed / (double)(t1 - t0) : 1.0;
#else
    return 1.0;
#endif
  }();
  return ns;
}

void set_profiling(bool on) { g_profiling.store(on ? 1 : 0); }

bool profiling() {
  const int v = g_profiling.load(std::memory_order_relaxed);
  return v >= 0 ? v != 0 : switch_on();
}

std::shared_ptr<OpProfile> profile_open(std::shared_ptr<const Module> module,
                                        const std::string& program,
                                        const AdResult& ad, uint32_t plain_fn,
                                        uint32_t wa_fn) {
  auto acc =
      std::make_shared<OpProfile>(module->ops.size(), module->functions.size());
  (void)profile_tick_ns();
  static std::once_flag once;
  std::call_once(once, [] { std::atexit(report_at_exit); });
  std::lock_guard<std::mutex> lock(registry_mutex());
  registry().push_back(
      Entry{std::move(module), program, ad, plain_fn, wa_fn, acc});
  return acc;
}

std::vector<ProfileFunction> profile_snapshot() {
  std::lock_guard<std::mutex> lock(registry_mutex());
  // Runners of one program share its module.
  std::vector<std::vector<const Entry*>> groups;
  std::map<const Module*, size_t> group_of;
  for (const Entry& e : registry()) {
    auto it = group_of.find(e.module.get());
    if (it == group_of.end()) {
      it = group_of.emplace(e.module.get(), groups.size()).first;
      groups.emplace_back();
    }
    groups[it->second].push_back(&e);
  }
  std::vector<ProfileFunction> out;
  for (size_t g = 0; g < groups.size(); ++g) {
    const Entry& e = *groups[g].front();
    for (uint32_t fn = 0; fn < e.module->functions.size(); ++fn) {
      uint64_t runs = 0;
      for (const Entry* x : groups[g]) runs += x->acc->fn[fn].runs;
      if (runs > 0) out.push_back(function_profile(groups[g], (int)g, fn));
    }
  }
  return out;
}

void profile_reset() {
  std::lock_guard<std::mutex> lock(registry_mutex());
  for (Entry& e : registry()) {
    for (std::vector<OpStat>& ops : e.acc->op)
      std::fill(ops.begin(), ops.end(), OpStat{});
    std::fill(e.acc->fn.begin(), e.acc->fn.end(), FnStat{});
  }
  g_reported_runs = 0;
}

std::string profile_text(const std::vector<ProfileFunction>& fns, int top) {
  std::string o;
  const double overhead = scope_overhead_ns();
  for (const ProfileFunction& f : fns) {
    const double runs = (double)std::max<uint64_t>(f.runs, 1);
    const double total = std::max(f.ns, 1e-9);
    uint64_t ops = 0;
    for (const ProfileRow& r : f.ops) ops += r.count;
    o +=
        fmt("stanli profile: %s p%d %s (fn %u): %llu runs, %.3f us/run, %.1f "
            "ops/run (each op's time includes about %.1f ns of profiling)\n",
            f.program.c_str(), f.program_id, f.role.c_str(), f.fn,
            (unsigned long long)f.runs, f.ns / runs / 1e3, (double)ops / runs,
            overhead);
    const auto row = [&](const ProfileRow& r, const std::string& head) {
      return fmt("%s %11.1f %11.3f %6.1f%% %11.3f %12.0f %9.1f %9.1f\n",
                 head.c_str(), (double)r.count / runs, r.self_ns / runs / 1e3,
                 100.0 * r.self_ns / total, r.incl_ns / runs / 1e3,
                 (double)r.elems / runs, (double)r.push_f64 / runs,
                 (double)r.pop_f64 / runs);
    };
    const char* cols =
        "  count/run self us/run  share incl us/run    elems/run  f64 push   "
        "f64 pop\n";
    o += fmt("  %-36s%s", "by key", cols);
    for (int k = 0; k < top && k < (int)f.keys.size(); ++k)
      o += row(f.keys[(size_t)k],
               fmt("  %-36.36s", f.keys[(size_t)k].key.c_str()));
    std::vector<const ProfileRow*> by_self;
    for (const ProfileRow& r : f.ops) by_self.push_back(&r);
    std::stable_sort(by_self.begin(), by_self.end(),
                     [](const ProfileRow* a, const ProfileRow* b) {
                       return a->self_ns > b->self_ns;
                     });
    // An op: its key, index, innermost loop and depth, and its stage
    // (build, data or grad, at a loop depth) when stages are known.
    const auto op_head = [&](const ProfileRow& r) {
      static const char* const kStage[] = {"build", "data", "grad"};
      std::string h =
          fmt("  %-26.26s %6u %10s", r.key.c_str(), r.op,
              (loop_name(r.loop) + "@" + std::to_string(r.depth)).c_str());
      if (f.has_stage)
        h += r.stage < 0 ? fmt(" %-8s", "-")
                         : fmt(" %-8s", (std::string(kStage[r.stage]) + "@" +
                                         std::to_string(r.stage_depth))
                                            .c_str());
      return h;
    };
    o += fmt("  %-26s %6s %10s%s%s", "top ops", "op", "loop",
             f.has_stage ? " stage   " : "", cols);
    for (int k = 0; k < top && k < (int)by_self.size(); ++k)
      o += row(*by_self[(size_t)k], op_head(*by_self[(size_t)k]));
    if (!f.loops.empty()) {
      o += "  loops         depth  parent    runs/run   trips/run     ops/run "
           "incl us/run  share  top keys inside (self us/run)\n";
      std::vector<const ProfileLoop*> loops;
      for (const ProfileLoop& l : f.loops) loops.push_back(&l);
      std::stable_sort(loops.begin(), loops.end(),
                       [](const ProfileLoop* a, const ProfileLoop* b) {
                         return a->incl_ns > b->incl_ns;
                       });
      for (int k = 0; k < top && k < (int)loops.size(); ++k) {
        const ProfileLoop& l = *loops[(size_t)k];
        std::string inside;
        for (size_t j = 0; j < 3 && j < l.top.size(); ++j)
          inside += fmt("%s%s %.3f", j ? ", " : "", l.top[j].key.c_str(),
                        l.top[j].self_ns / runs / 1e3);
        o += fmt("  %-12s %6d  %-8s %10.1f %11.1f %11.1f %11.3f %5.1f%%  %s\n",
                 loop_name(l.op).c_str(), l.depth, loop_name(l.parent).c_str(),
                 (double)l.runs / runs, (double)l.trips / runs,
                 (double)l.ops / runs, l.incl_ns / runs / 1e3,
                 100.0 * l.incl_ns / total, inside.c_str());
      }
    }
    // The tape by key.
    std::string pushes, pops;
    double ctl_push = 0, ctl_pop = 0;
    for (const ProfileRow& r : f.keys) {
      if (r.push_f64 > 0)
        pushes += fmt(", %s %.1f", r.key.c_str(), (double)r.push_f64 / runs);
      if (r.pop_f64 > 0)
        pops += fmt(", %s %.1f", r.key.c_str(), (double)r.pop_f64 / runs);
      ctl_push += (double)r.push_ctl;
      ctl_pop += (double)r.pop_ctl;
    }
    if (!pushes.empty())
      o += "  tape f64 pushed/run: " + pushes.substr(2) + "\n";
    if (!pops.empty())
      o += "  tape f64 popped or read/run: " + pops.substr(2) + "\n";
    if (ctl_push > 0 || ctl_pop > 0)
      o += fmt("  tape bits and trips/run: %.1f pushed, %.1f popped or read\n",
               ctl_push / runs, ctl_pop / runs);
    // Adjoint zeroing and the compensated folds.
    double zero_ops = 0, zero_elems = 0, zero_ns = 0;
    double fold_ops = 0, fold_ns = 0, comp_ops = 0, comp_elems = 0, comp_ns = 0;
    for (const ProfileRow& r : f.ops) {
      if (r.key.rfind("AdjZero", 0) == 0) {
        zero_ops += (double)r.count;
        zero_elems += (double)r.elems;
        zero_ns += r.self_ns;
      }
      if (r.compensated) {
        fold_ops += (double)r.count;
        fold_ns += r.self_ns;
      }
      if (r.comp_cell) {
        comp_ops += (double)r.count;
        comp_elems += (double)r.elems;
        comp_ns += r.self_ns;
      }
    }
    if (f.zeroed > 0 || zero_ops > 0)
      o += fmt(
          "  adjoint zeroing/run: array %.0f elems before the sweep (%.3f us), "
          "AdjZero %.1f ops %.0f elems (%.3f us)\n",
          (double)f.zeroed / runs, f.zero_ns / runs / 1e3, zero_ops / runs,
          zero_elems / runs, zero_ns / runs / 1e3);
    if (fold_ops > 0 || comp_ops > 0)
      o +=
          fmt("  compensated folds/run: %.1f folded ops (%.3f us); %.1f ops on "
              "compensation cells, %.0f elems (%.3f us)\n",
              fold_ops / runs, fold_ns / runs / 1e3, comp_ops / runs,
              comp_elems / runs, comp_ns / runs / 1e3);
    if (f.has_stage) {
      std::vector<const ProfileRow*> data, above;
      for (const ProfileRow* r : by_self) {
        if (r->stage < 0) continue;
        if (r->stage <= 1) data.push_back(r);
        if (r->depth > r->stage_depth) above.push_back(r);
      }
      const auto list = [&](const char* what,
                            const std::vector<const ProfileRow*>& rows) {
        double n = 0, ns = 0;
        for (const ProfileRow* r : rows) {
          n += (double)r->count;
          ns += r->self_ns;
        }
        o += fmt("  %s: %.1f ops/run, %.3f us/run (%.1f%%)\n", what, n / runs,
                 ns / runs / 1e3, 100.0 * ns / total);
        for (int k = 0; k < top && k < (int)rows.size(); ++k)
          o += row(*rows[(size_t)k], op_head(*rows[(size_t)k]));
      };
      list("data-stage ops (build or data) at gradient rate", data);
      list("ops in a loop deeper than their stage's", above);
    }
  }
  return o;
}

std::string profile_json(const std::vector<ProfileFunction>& fns) {
  std::string o;
  const double overhead = scope_overhead_ns();
  for (const ProfileFunction& f : fns) {
    const std::string id =
        fmt("\"program\":%s,\"program_id\":%d,\"role\":%s,\"fn\":%u",
            json_string(f.program).c_str(), f.program_id,
            json_string(f.role).c_str(), f.fn);
    o += fmt(
        "{\"type\":\"function\",%s,\"runs\":%llu,\"ns\":%.1f,\"zero_ns\":%.1f,"
        "\"zeroed\":%lld,\"has_stage\":%s,\"tick_ns\":%.4f,"
        "\"overhead_ns\":%.2f}\n",
        id.c_str(), (unsigned long long)f.runs, f.ns, f.zero_ns,
        (long long)f.zeroed, f.has_stage ? "true" : "false", profile_tick_ns(),
        overhead);
    for (const ProfileRow& r : f.ops)
      o += fmt(
          "{\"type\":\"op\",%s,\"op\":%u,\"key\":%s,\"loop\":%lld,"
          "\"depth\":%d,\"count\":%llu,\"trips\":%llu,\"incl_ns\":%.1f,"
          "\"self_ns\":%.1f,\"elems\":%lld,\"push_f64\":%lld,\"pop_f64\":%lld,"
          "\"push_ctl\":%lld,\"pop_ctl\":%lld,\"compensated\":%s,"
          "\"comp_cell\":%s,\"stage\":%d,\"stage_depth\":%d}\n",
          id.c_str(), r.op, json_string(r.key).c_str(),
          r.loop == kNone ? -1LL : (long long)r.loop, r.depth,
          (unsigned long long)r.count, (unsigned long long)r.trips, r.incl_ns,
          r.self_ns, (long long)r.elems, (long long)r.push_f64,
          (long long)r.pop_f64, (long long)r.push_ctl, (long long)r.pop_ctl,
          r.compensated ? "true" : "false", r.comp_cell ? "true" : "false",
          r.stage, r.stage_depth);
    for (const ProfileLoop& l : f.loops)
      o +=
          fmt("{\"type\":\"loop\",%s,\"op\":%u,\"parent\":%lld,\"depth\":%d,"
              "\"runs\":%llu,\"trips\":%llu,\"ops\":%llu,\"incl_ns\":%.1f}\n",
              id.c_str(), l.op, l.parent == kNone ? -1LL : (long long)l.parent,
              l.depth, (unsigned long long)l.runs, (unsigned long long)l.trips,
              (unsigned long long)l.ops, l.incl_ns);
  }
  return o;
}

void profile_report(const std::string& json_path) {
  const std::vector<ProfileFunction> fns = profile_snapshot();
  {
    std::lock_guard<std::mutex> lock(registry_mutex());
    g_reported_runs = total_runs();
  }
  const std::string text = profile_text(fns);
  size_t at = 0;
  while (at < text.size()) {
    const size_t end = text.find('\n', at);
    emit_diagnostic(text.substr(at, end - at));
    at = end == std::string::npos ? text.size() : end + 1;
  }
  std::string path = json_path;
  if (path.empty())
    if (const char* p = debug_env("STANLI_PROFILE_OUT")) path = p;
  if (path.empty()) return;
#ifndef STANLI_NO_STDIO
  const std::string json = profile_json(fns);
  if (std::FILE* out = std::fopen(path.c_str(), "w")) {
    std::fwrite(json.data(), 1, json.size(), out);
    std::fclose(out);
  } else {
    emit_diagnostic("stanli profile: cannot write " + path);
  }
#endif
}

}  // namespace ir
}  // namespace stanli
