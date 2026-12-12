// A deterministic text account of everything compile_model produces, for
// comparing two constructions of one model: the log_prob program, the
// write_array program, columns and names, the interpreter fallback notes and
// the warning built from them, and the values both programs give at a fixed
// point. Programs are hashed field by field (not through pointers), so two
// runs that lowered the same program agree and any difference in ops,
// constants, sites or immediates shows in the hash.
#ifndef STANLI_TESTS_LOWERING_DIGEST_HPP
#define STANLI_TESTS_LOWERING_DIGEST_HPP

#include <stanli/compile.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/stanlir_runner.hpp>
#include <stanli/rng_draw.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <sstream>
#include <string>
#include <typeinfo>
#include <vector>

namespace stanli {
namespace lowering_digest {

struct Fnv {
  uint64_t h = 1469598103934665603ull;
  void bytes(const void* p, size_t n) {
    const unsigned char* c = static_cast<const unsigned char*>(p);
    for (size_t i = 0; i < n; ++i) {
      h ^= c[i];
      h *= 1099511628211ull;
    }
  }
  template <typename T>
  void pod(const T& v) {
    bytes(&v, sizeof v);
  }
  void str(const std::string& s) {
    pod(s.size());
    bytes(s.data(), s.size());
  }
};

inline std::string hex(uint64_t v) {
  char buf[24];
  std::snprintf(buf, sizeof buf, "%016llx", static_cast<unsigned long long>(v));
  return buf;
}

// The program's module, field by field: values, ops and their operands,
// constants, kernel sites and their immediates, plus the buffer lengths.
inline uint64_t program_hash(const ModelProgram& mp) {
  Fnv f;
  f.pod(mp.slot_lens.size());
  for (int64_t n : mp.slot_lens) f.pod(n);
  if (!mp.program || !mp.program->module) return f.h;
  const ir::Module& m = *mp.program->module;
  f.pod(m.types.size());
  for (const ir::Type& t : m.types) {
    f.pod(t.elem);
    f.pod(t.rank);
    f.pod(t.layout);
    f.pod(t.flags);
    f.pod(t.size_class);
    f.pod(t.dims);
  }
  f.pod(m.num_ops());
  for (uint32_t oi = 0; oi < m.num_ops(); ++oi) {
    const ir::Op op = m.op(ir::OpId{oi});
    f.pod(op.kind);
    f.pod(op.sub);
    f.pod(op.aux);
    f.pod(op.law);
    f.pod(op.flags);
    f.pod(op.n_in);
    f.pod(op.n_out);
    f.pod(op.n_regions);
  }
  f.pod(m.operands.size());
  for (ir::ValueId v : m.operands) f.pod(v.v);
  f.pod(m.pool.size());
  for (double v : m.pool) f.pod(v);
  f.pod(m.data_pool.size());
  for (double v : m.data_pool) f.pod(v);
  f.pod(m.idata.size());
  for (int32_t v : m.idata) f.pod(v);
  f.pod(m.sites.size());
  for (const ir::KernelSite& site : m.sites) {
    f.pod(site.opcode);
    f.pod(site.variant);
    f.pod(site.adjoint_mask);
    f.pod(site.idata.size());
    for (int32_t v : site.idata) f.pod(v);
    f.pod(site.udata != nullptr);
  }
  return f.h;
}

inline size_t program_ops(const ModelProgram& mp) {
  return mp.program && mp.program->module ? mp.program->module->num_ops() : 0;
}

inline void put_views(std::ostringstream& o, const char* tag,
                      const std::vector<CompiledModel::ParamView>& views) {
  for (const auto& v : views) {
    o << tag << " " << v.name << " slot=" << v.slot << " len=" << v.len
      << " naming=" << static_cast<int>(v.naming) << " rows=" << v.rows
      << " matrix_storage=" << v.matrix_storage << " dims=";
    for (int64_t d : v.dims) o << d << ",";
    o << " order=";
    for (int64_t d : v.storage_order) o << d << ",";
    o << "\n";
  }
}

inline std::string describe(const CompiledModel& cm) {
  std::ostringstream o;
  o << "n_unconstrained " << cm.n_unconstrained << "\n";
  for (const auto& p : cm.param_names) o << "param " << p << "\n";
  for (const auto& u : cm.unc_params) {
    o << "unc " << u.name << " len=" << u.len
      << " transform=" << static_cast<int>(u.transform) << " dims=";
    for (int64_t d : u.dims) o << d << ",";
    o << "\n";
  }
  put_views(o, "view", cm.views);
  o << "log_prob program " << program_hash(cm.program)
    << " ops=" << program_ops(cm.program)
    << " slots=" << cm.program.slot_lens.size() << "\n";
  o << "fallbacks";
  for (const auto& n : cm.interpreter_fallbacks) o << " [" << n << "]";
  o << "\nreduce_sum_fallbacks";
  for (const auto& n : cm.reduce_sum_fallbacks) o << " [" << n << "]";
  o << "\nreduce_sum_notice [" << cm.reduce_sum_notice << "]\n";
  o << "transformed_data_draws " << cm.transformed_data_draws << "\n";
  o << "warning [" << interpreter_warning(cm) << "]\n";
  if (cm.transform_inits)
    o << "transform_inits interp=" << (cm.transform_inits->interp != nullptr)
      << " truncated=[" << cm.transform_inits->truncated.value_or("") << "]\n";
  else
    o << "transform_inits none\n";
  if (!cm.write_array) {
    o << "write_array none\n";
    return o.str();
  }
  const auto& w = *cm.write_array;
  o << "write_array program " << program_hash(w.program)
    << " ops=" << program_ops(w.program)
    << " slots=" << w.program.slot_lens.size() << "\n";
  o << "wa n_unconstrained " << w.n_unconstrained << " n_tp_start "
    << w.n_tp_start << " n_gq_start " << w.n_gq_start << " truncated ["
    << w.truncated.value_or("") << "]\n";
  put_views(o, "col", w.columns);
  o << "csv";
  for (const auto& n : CompiledModel::csv_names(w.columns)) o << " " << n;
  o << "\n";
  return o.str();
}

inline double point(int64_t i, int variant = 0) {
  switch (variant) {
    case 1:
      return 0.02 * static_cast<double>((i % 5) - 2);
    case 2:
      return 0.0;
    default:
      return 0.1 + 0.05 * static_cast<double>(i % 7) -
             0.15 * static_cast<double>(i % 3);
  }
}

inline void put_bits(std::ostringstream& o, double v) {
  // IEEE-754 quiet NaN sign/payload bits are unspecified between the
  // interpreter and Cranelift JIT (e.g. aarch64 Linux background JIT).
  if (std::isnan(v)) v = std::numeric_limits<double>::quiet_NaN();
  uint64_t bits;
  std::memcpy(&bits, &v, sizeof bits);
  o << " " << hex(bits);
}

inline std::string describe_values_at(const CompiledModel& cm, int variant) {
  std::ostringstream o;
  o << "point " << variant << "\n";
  try {
    Executor ex(cm.program);
    const int64_t n = ex.n_params();
    for (int64_t i = 0; i < n; ++i) ex.params_data()[i] = point(i, variant);
    std::vector<double> grad(static_cast<size_t>(n), 0.0);
    const double lp = ex.gradient(grad.data());
    o << "lp";
    put_bits(o, lp);
    o << "\ngrad";
    for (double g : grad) put_bits(o, g);
    o << "\n";
    if (cm.write_array && !cm.write_array->columns.empty()) {
      Executor wex(cm.write_array->program);
      for (int64_t i = 0; i < wex.n_params(); ++i)
        wex.params_data()[i] = point(i, variant);
      WaRng rng(1234);
      wex.run_forward_only(EvalState{&rng});
      o << "wa_program";
      for (const auto& c : cm.write_array->columns) {
        const double* p = wex.value_ptr(c.slot);
        for (int64_t i = 0; i < c.len; ++i) put_bits(o, p[i]);
      }
      o << "\n";
    }
  } catch (const std::exception& e) {
    o << "eval_throws " << typeid(e).name() << ": " << e.what() << "\n";
  }
  return o.str();
}

// Evaluation at three fixed points. A program that throws is
// part of the account, not a reason to stop: both runs must throw the same
// thing.
inline std::string describe_values(const CompiledModel& cm) {
  return describe_values_at(cm, 0) + describe_values_at(cm, 1) +
         describe_values_at(cm, 2);
}

inline std::string describe_exception(const std::exception& e) {
  return std::string("THROWS ") + typeid(e).name() + ": " + e.what() + "\n";
}

}  // namespace lowering_digest
}  // namespace stanli

#endif
