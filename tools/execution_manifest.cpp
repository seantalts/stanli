// Print a model's execution manifest (execution_report.hpp) as JSON: which
// engine runs each part of log_prob and write_array, and which parts ran in
// the MIR interpreter while the model compiled.
//
//   execution_manifest model.mir data.json [--forbid-mir] [--execution-report]
//   execution_manifest model.mir data.json --program [--messages]
//                      [--adj-cells]
//
// --forbid-mir refuses to construct the MIR interpreter at all;
// --execution-report also emits the compiler's own manifest, from a scope
// nested inside this one. --program prints the prepared log_prob and
// write_array programs as text instead: every op of every function with its
// operands and value types, every kernel site with its immediates, and the
// constants. Two builds that prepare the same programs print the same text,
// which is what tools/bench_select.py compares.
#include <stanli/compile.hpp>
#include <stanli/execution_report.hpp>
#include <stanli/optable.hpp>
#include <stanli/parfor_loop.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/stanlir_runner.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>

static std::string slurp(const char* p) {
  std::ifstream f(p);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

namespace {

std::string bits(double v) {
  uint64_t b;
  std::memcpy(&b, &v, sizeof b);
  char buf[24];
  std::snprintf(buf, sizeof buf, "%016llx", (unsigned long long)b);
  return buf;
}

std::string type_text(const stanli::ir::Type& t) {
  std::ostringstream o;
  o << "e" << (int)t.elem << "r" << (int)t.rank << "l" << (int)t.layout << "f"
    << (int)t.flags << "s" << (int)t.size_class;
  for (int k = 0; k < t.rank; ++k) o << (k ? "x" : "[") << t.dims[(size_t)k];
  if (t.rank) o << "]";
  return o.str();
}

void print_region(std::ostringstream& o, const stanli::ir::Module& m,
                  stanli::ir::RegionId region, int depth) {
  using namespace stanli::ir;
  const std::string pad((size_t)depth * 2, ' ');
  const Region& r = m.region(region);
  o << pad << "region " << region.v << " args";
  for (ValueId a : r.args) o << " %" << a.v << ":" << type_text(m.type(a));
  o << "\n";
  for (OpId oi : r.ops) {
    const Op op = m.op(oi);
    o << pad << " ";
    for (uint16_t k = 0; k < op.n_out; ++k) {
      const ValueId v = m.out(op, k);
      o << " %" << v.v << ":" << type_text(m.type(v));
    }
    o << " = " << stanli::ir::op_kind_name(op.kind) << "." << op.sub
      << " law=" << (int)op.law << " flags=" << (int)op.flags
      << " aux=" << op.aux;
    if (op.kind == OpKind::CallKernel || op.kind == OpKind::Rng)
      o << " (" << stanli::opcode_name(m.sites[op.aux].opcode) << ")";
    for (uint16_t k = 0; k < op.n_in; ++k) o << " %" << m.in(op, k).v;
    o << "\n";
    for (uint16_t k = 0; k < op.n_regions; ++k)
      print_region(o, m, op.region_id(k), depth + 2);
  }
}

// With --messages, each message of the log density program as a line:
// "message K error=E integer=0,1,... chunks=<JSON strings>" for a template,
// "message K text=<JSON string>" for plain text.
bool g_messages = false;
bool g_adj_cells = false;

std::string json_string(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\')
      o += '\\', o += c;
    else if (c == '\n')
      o += "\\n";
    else
      o += c;
  }
  return o + "\"";
}

void program_body(std::ostringstream& o, const stanli::ir::StanLirProgram& p) {
  using namespace stanli::ir;
  const Module& m = *p.module;
  o << "kind=" << (int)p.kind << " plain=" << p.plain_fn << " wa=" << p.wa_fn
    << " fwd=" << p.ad.fwd_fn << " bwd=" << p.ad.bwd_fn
    << " fwdbwd=" << p.ad.fwdbwd_fn << " target=" << p.has_target
    << " effect=" << p.has_effect << "\n";
  for (const LiveIn& in : p.ins)
    o << "in " << in.name << " " << in.len << " " << in.active << " "
      << in.static_var << "\n";
  for (const LiveOut& out : p.outs)
    o << "out " << out.name << " " << out.len << " " << out.is_int << "\n";
  for (size_t f = 0; f < m.functions.size(); ++f) {
    const Function& fn = m.functions[f];
    o << "function " << f << " role=" << (int)fn.role << " params";
    for (ValueId v : fn.params) o << " %" << v.v;
    o << " results";
    for (ValueId v : fn.results) o << " %" << v.v;
    o << "\n";
    if (g_adj_cells && fn.n_adj_cells > 0) {
      o << "adj_cells n=" << fn.n_adj_cells;
      for (size_t v = 0; v < fn.val_to_adj_cell.size(); ++v)
        if (fn.val_to_adj_cell[v] != kNone)
          o << " " << v << ":" << fn.val_to_adj_cell[v];
      o << "\n";
      if (!fn.comp_cell.empty()) {
        o << "comp_cells";
        for (size_t c = 0; c < fn.comp_cell.size(); ++c)
          if (fn.comp_cell[c] != kNone) o << " " << c << ":" << fn.comp_cell[c];
        o << "\n";
      }
    }
    if (fn.body.valid()) print_region(o, m, fn.body, 1);
  }
  for (size_t k = 0; k < m.sites.size(); ++k) {
    const KernelSite& site = m.sites[k];
    o << "site " << k << " " << stanli::opcode_name(site.opcode)
      << " variant=" << (int)site.variant << " mask=" << (int)site.adjoint_mask
      << " unit=" << site.unit_seed << " udata=" << (site.udata != nullptr)
      << " in";
    for (int j = 0; j < site.n_in; ++j) o << " " << site.in_len[(size_t)j];
    o << " out " << site.out_len << " idata";
    for (int32_t v : site.idata) o << " " << v;
    o << "\n";
    // An outlined loop's child program is part of what was prepared.
    if (site.opcode == stanli::OP_PAR_FOR && site.udata != nullptr) {
      const auto& spec =
          *static_cast<const stanli::ParForSpec*>(site.udata.get());
      o << "parfor " << k << " lo=" << spec.lo << " hi=" << spec.hi
        << " chunks=" << spec.chunks;
      for (const auto& b : spec.bindings)
        o << " bind(" << b.input << "," << b.offset << "," << b.len << ","
          << b.at << "," << b.active << "," << b.rows << "," << b.span << ")";
      o << "\n";
      if (spec.program && spec.program->module) program_body(o, *spec.program);
      o << "end parfor " << k << "\n";
    }
  }
  o << "pool";
  for (double v : m.pool) o << " " << bits(v);
  o << "\nidata";
  for (int32_t v : m.idata) o << " " << v;
  // The data pool holds the model's data; its size and a hash are enough to
  // show a change.
  uint64_t h = 1469598103934665603ull;
  for (double v : m.data_pool) {
    uint64_t b;
    std::memcpy(&b, &v, sizeof b);
    for (int k = 0; k < 8; ++k) {
      h ^= (b >> (8 * k)) & 0xffu;
      h *= 1099511628211ull;
    }
  }
  o << "\ndata_pool " << m.data_pool.size() << " " << std::hex << h << std::dec
    << "\n";
  for (size_t k = 0; g_messages && k < m.messages.size(); ++k) {
    o << "message " << k;
    if (k < m.message_specs.size() && !m.message_specs[k].chunks.empty()) {
      const stanli::MessageSpec& spec = m.message_specs[k];
      o << " error=" << (int)spec.error << " integer=";
      for (size_t j = 0; j < spec.shapes.size(); ++j) {
        const stanli::MessageShape& sh = spec.shapes[j];
        if (!sh.dims.empty() || !spec.items.empty())
          throw std::runtime_error("--messages: only scalar operands");
        o << (j ? "," : "") << (int)sh.integer;
      }
      o << " fixed6=";
      for (size_t j = 0; j < spec.shapes.size(); ++j)
        o << (j ? "," : "") << (int)spec.shapes[j].fixed6;
      o << " chunks=[";
      for (size_t j = 0; j < spec.chunks.size(); ++j)
        o << (j ? "," : "") << json_string(spec.chunks[j]);
      o << "]\n";
    } else {
      o << " text=" << json_string(m.messages[k]) << "\n";
    }
  }
}

std::string program_text(const char* name, const stanli::ModelProgram& mp) {
  std::ostringstream o;
  o << "program " << name << " forward_only=" << mp.forward_only
    << " parallel_blas=" << mp.parallel_blas << " slots";
  for (int64_t n : mp.slot_lens) o << " " << n;
  o << "\n";
  if (!mp.program || !mp.program->module) return o.str() + "none\n";
  program_body(o, *mp.program);
  return o.str();
}

int print_programs(const char* mir, const stanli::DataMap& data,
                   const stanli::CompileOptions& options) {
  try {
    const auto cm = stanli::compile_model(mir, data, 1, options);
    std::string text = program_text("log_prob", cm.program);
    if (cm.write_array && cm.write_array->truncated)
      text +=
          "program write_array refused: " + *cm.write_array->truncated + "\n";
    else if (cm.write_array)
      text += program_text("write_array", cm.write_array->program);
    else
      text += "program write_array none\n";
    std::fputs(text.c_str(), stdout);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr,
                 "usage: execution_manifest model.mir data.json "
                 "[--forbid-mir] [--execution-report] | --program "
                 "[--messages] [--adj-cells]\n");
    return 2;
  }
  stanli::DataMap data = stanli::DataMap::from_json(slurp(argv[2]));
  if (argc >= 4 && std::string(argv[3]) == "--program") {
    stanli::CompileOptions options;
    for (int i = 4; i < argc; ++i) {
      const std::string flag = argv[i];
      if (flag == "--messages") {
        g_messages = true;
      } else if (flag == "--adj-cells") {
        g_adj_cells = true;
      } else {
        std::fprintf(stderr,
                     "execution_manifest --program accepts only --messages "
                     "and --adj-cells\n");
        return 2;
      }
    }
    return print_programs(slurp(argv[1]).c_str(), data, options);
  }
  stanli::ExecutionTrace trace;
  stanli::CompileOptions options;
  for (int i = 3; i < argc; ++i) {
    const std::string flag = argv[i];
    if (flag == "--forbid-mir") {
      trace.forbid_mir = true;
    } else if (flag == "--execution-report") {
      options.execution_report = true;
    } else {
      std::fprintf(stderr,
                   "execution_manifest accepts only --forbid-mir and "
                   "--execution-report, or --program alone\n");
      return 2;
    }
  }
  stanli::ExecutionTraceScope scope(trace);
  try {
    const auto cm = stanli::compile_model(slurp(argv[1]), data, 1, options);
    trace.check();
    std::puts(stanli::execution_report(cm, &trace).c_str());
    return 0;
  } catch (const std::exception& e) {
    std::puts(stanli::execution_trace_report(trace).c_str());
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
