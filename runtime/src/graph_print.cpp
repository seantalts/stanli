#include <stanli/graph_print.hpp>

#include <stanli/island.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir.hpp>

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <string>
#include <vector>

namespace stanli {
namespace {

void appendf(std::string& out, const char* fmt, ...) {
  char buf[512];
  va_list ap;
  va_start(ap, fmt);
  const int n = std::vsnprintf(buf, sizeof(buf), fmt, ap);
  va_end(ap);
  if (n < 0) return;
  if ((size_t)n < sizeof(buf)) {
    out.append(buf, (size_t)n);
    return;
  }
  std::vector<char> big((size_t)n + 1);
  va_start(ap, fmt);
  std::vsnprintf(big.data(), big.size(), fmt, ap);
  va_end(ap);
  out.append(big.data(), (size_t)n);
}

const char* shortname(uint16_t oc) {
  const char* n = opcode_name(oc);
  return n[0] == 'O' && n[1] == 'P' && n[2] == '_' ? n + 3 : n;
}

void append_slot_ref(std::string& out, const Graph& g, int slot) {
  if (slot < 0 || (size_t)slot >= g.slots.size()) {
    appendf(out, "s%d[?]", slot);
    return;
  }
  const Slot& s = g.slots[(size_t)slot];
  appendf(out, "s%d[%lld%s]", slot, (long long)s.len, s.is_param ? ",P" : "");
}

void append_slot_list(std::string& out, const char* label,
                      const std::vector<int>& slots) {
  if (slots.empty()) return;
  appendf(out, "%s:", label);
  for (size_t i = 0; i < slots.size(); ++i) {
    if (i && i % 16 == 0) appendf(out, "\n %s:", label);
    appendf(out, " s%d", slots[i]);
  }
  out += '\n';
}

const char* op_kind_name(ir::OpKind kind) {
  static const char* const names[] = {
      "const",         "arg",           "unary",          "binary",
      "ternary",       "cmp",           "select",         "cast",
      "extract",       "insert",        "gather",         "scatter_add",
      "broadcast",     "reshape",       "concat",         "reduce",
      "call_kernel",   "for",           "while",          "if",
      "yield",         "target_add",    "reject",         "fatal_error",
      "print",         "rng",           "tape_push_f64",  "tape_pop_f64",
      "tape_push_bit", "tape_pop_bit",  "tape_push_trip", "tape_pop_trip",
      "tape_read_f64", "tape_read_bit", "tape_read_trip", "adj_accum",
      "adj_zero",      "adj_read",      "copy",           "check_index"};
  static_assert(sizeof(names) / sizeof(names[0]) ==
                    static_cast<size_t>(ir::OpKind::Count_),
                "op_kind_name covers every OpKind");
  const auto k = static_cast<size_t>(kind);
  return k < sizeof(names) / sizeof(names[0]) ? names[k] : "?";
}

void print_region(std::string& out, const ir::Module& m, uint32_t region,
                  int depth) {
  const ir::Region& r = m.regions[region];
  for (uint32_t oi : r.ops) {
    const ir::Op& op = m.ops[oi];
    appendf(out, "  %*s%-13s", 2 * depth, "", op_kind_name(op.kind));
    for (int k = 0; k < op.n_out; ++k)
      appendf(out, "%sv%u", k ? "," : " ", m.out(op, k).v);
    if (op.n_out) appendf(out, " <-");
    for (int k = 0; k < op.n_in; ++k) appendf(out, " v%u", m.in(op, k).v);
    if (op.sub) appendf(out, " sub=%u", (unsigned)op.sub);
    if (op.law) appendf(out, " law=%u", (unsigned)op.law);
    if (op.kind == ir::OpKind::CallKernel && op.aux < m.sites.size())
      appendf(out, " %s", opcode_name(m.sites[op.aux].opcode));
    else if (op.aux)
      appendf(out, " aux=%u", op.aux);
    out += '\n';
    for (int k = 0; k < op.n_regions; ++k)
      print_region(out, m, op.first_region + (uint32_t)k, depth + 1);
  }
}

void print_island_body(std::string& out, const Graph& g, size_t u, int n) {
  const Op& op = g.ops[u];
  const auto& island = *static_cast<const SlrIsland*>(op.udata);
  const ir::StanLirProgram& p = *island.program;
  appendf(out, "\n== %s %d (graph op %zu): ",
          op.opcode == OP_REGION_MAP ? "region map" : "island", n, u);
  out += describe_island(island);
  const ir::Module& m = *p.module;
  const uint32_t fn = p.plain_fn != ir::kNone ? p.plain_fn : p.wa_fn;
  if (fn == ir::kNone || fn >= m.functions.size()) return;
  appendf(out, "  BODY (%zu ops, %zu kernel sites):\n", m.ops.size(),
          m.sites.size());
  print_region(out, m, m.functions[fn].body, 0);
}

}  // namespace

void print_graph(std::string& out, const Graph& g, const GraphPrintInfo& info) {
  appendf(out, "ops=%zu slots=%zu result=s%d%s\n", g.ops.size(), g.slots.size(),
          g.result_slot, g.parallel_blas ? " parallel_blas" : "");
  append_slot_list(out, "roots", info.roots);
  append_slot_list(out, "target_terms", info.target_terms);
  append_slot_list(out, "jac_slots", info.jac_slots);
  if (!info.views.empty()) {
    std::vector<std::pair<std::string, int>> views = info.views;
    std::sort(views.begin(), views.end());
    appendf(out, "views:");
    for (size_t i = 0; i < views.size(); ++i) {
      if (i && i % 8 == 0) appendf(out, "\nviews:");
      appendf(out, " %s=s%d", views[i].first.c_str(), views[i].second);
    }
    out += '\n';
  }
  if (info.fills && !info.fills->empty()) {
    appendf(out, "fills:");
    for (size_t i = 0; i < info.fills->size(); ++i) {
      if (i && i % 8 == 0) appendf(out, "\nfills:");
      const auto& f = (*info.fills)[i];
      appendf(out, " s%d[%zu]=", f.first, f.second.size());
      for (size_t k = 0; k < f.second.size() && k < 4; ++k)
        appendf(out, "%s%.17g", k ? "," : "", f.second[k]);
      if (f.second.size() > 4) appendf(out, ",...");
    }
    out += '\n';
  }

  int island = 0;
  for (size_t u = 0; u < g.ops.size(); ++u) {
    const Op& op = g.ops[u];
    append_slot_ref(out, g, op.out);
    appendf(out, " = %s", shortname(op.opcode));
    if (op.variant) appendf(out, ".v=0x%02x", op.variant);
    for (int k = 0; k < op.n_in; ++k) {
      out += ' ';
      append_slot_ref(out, g, op.in[k]);
    }
    if (op.out2 != -1) appendf(out, " out2=s%d", op.out2);
    if (op.primal_source >= 0) appendf(out, " primal=s%d", op.primal_source);
    if (op.n_idata) {
      appendf(out, " idata=[");
      for (int64_t k = 0; k < op.n_idata && k < 8; ++k)
        appendf(out, "%s%d", k ? "," : "", op.idata[k]);
      if (op.n_idata > 8) appendf(out, ",...x%lld", (long long)op.n_idata);
      appendf(out, "]");
    }
    out += '\n';
    if (info.print_islands && op.opcode == OP_ISLAND)
      print_island_body(out, g, u, island++);
  }
}

void print_islands(std::string& out, const Graph& g) {
  appendf(out, "graph: %zu ops, %zu slots\n", g.ops.size(), g.slots.size());
  int n = 0;
  for (size_t u = 0; u < g.ops.size(); ++u) {
    if (g.ops[u].opcode != OP_ISLAND && g.ops[u].opcode != OP_REGION_MAP)
      continue;
    print_island_body(out, g, u, n++);
  }
}

}  // namespace stanli
