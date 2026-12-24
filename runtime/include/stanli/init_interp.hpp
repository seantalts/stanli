#ifndef STANLI_INIT_INTERP_HPP
#define STANLI_INIT_INTERP_HPP

#include <stanli/data.hpp>
#include <stanli/mir.hpp>

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

// Starting values on the CONSTRAINED scale, turned into the free vector the
// sampler reads.
//
// This lazily lowers stanc3's `transform_inits` section to a forward-only
// StanLIR program (cached by omitted-parameter set) and runs it on a
// stack-local VM-only StanLirRunner, so model preparation pays zero cost when
// named inits are unused and concurrent chains share the cached program safely.
//
// Inside the section, `FnReadData` names a PARAMETER read from the caller's
// init context, while data a bound refers to is an ordinary variable resolved
// from the model environment -- so the two sources never overlap.
namespace stanli {

namespace ir {
struct StanLirProgram;
}  // namespace ir

// One declared parameter, as the section will ask for it.
struct InitParam {
  // The variable the section reads, and the key its starting value is
  // given under: CmdStan's JSON key, `p.2` for a tuple leaf.
  std::string name;
  std::string key;
  // Constrained dimensions in declaration order, empty for a scalar.
  std::vector<int64_t> dims;
  // Constrained value count, and the free count it unconstrains to.
  int64_t constrained_len = 1;
  int64_t free_len = 0;
  // How many trailing dims the transform's leaf occupies: 2 for a matrix
  // transform, 1 for a vector one, 0 when the transform is elementwise.
  int leaf_rank = 0;
};

class InitInterp {
 public:
  InitInterp(
      std::shared_ptr<const mir::Program> prog,
      std::shared_ptr<const std::map<std::string, DataMap::Entry>> base_env,
      std::vector<InitParam> params);

  // The parameters this model expects on the constrained scale, in
  // declaration order.
  const std::vector<InitParam>& params() const { return params_; }

  // Constrained starting values by name in; the free vector out, in the
  // layout the sampler reads. Throws CompileError naming the parameter for a
  // missing, unknown, wrong-length, or out-of-support value.
  std::vector<double> eval(
      const std::map<std::string, DataMap::Entry>& inits) const;

  // Partial variant of eval(): any parameter (or tuple leaf key, e.g. `t.2`)
  // omitted from `inits` copies its unconstrained coordinates directly from
  // `fallback_q[0..fallback_len)` and constrains that parameter lazily on
  // first read (compiler-hoisted prelude expressions for tuple-returning
  // bounds run in declaration order). Never runs transformed parameters or
  // generated quantities.
  std::vector<double> eval_partial(
      const std::map<std::string, DataMap::Entry>& inits,
      const double* fallback_q, size_t fallback_len) const;

 private:
  struct CacheKey {
    bool partial = false;
    std::set<std::string> omitted;
    bool operator<(const CacheKey& o) const {
      if (partial != o.partial) return partial < o.partial;
      return omitted < o.omitted;
    }
  };
  struct CachedPlan {
    std::shared_ptr<const ir::StanLirProgram> program;
    std::vector<size_t> supplied_indices;
    int64_t total_supplied = 0;
    int64_t total_free = 0;
  };
  std::shared_ptr<const CachedPlan> plan_for(
      bool partial, const std::set<std::string>& omitted,
      int64_t total_free) const;
  std::vector<double> eval_impl(
      const std::map<std::string, DataMap::Entry>& inits,
      const double* fallback_q, size_t fallback_len, bool partial) const;
  std::shared_ptr<const mir::Program> prog_;
  std::map<std::string, const mir::FunDef*> funs_;
  std::shared_ptr<const std::map<std::string, DataMap::Entry>> base_env_;
  std::vector<InitParam> params_;
  mutable std::mutex cache_mu_;
  mutable std::map<CacheKey, std::shared_ptr<const CachedPlan>> cache_;
};

}  // namespace stanli

#endif
