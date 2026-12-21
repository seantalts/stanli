#ifndef STANLI_EXECUTION_REPORT_HPP
#define STANLI_EXECUTION_REPORT_HPP

#include <stanli/parallel_chunk.hpp>

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace stanli {
struct CompiledModel;
namespace ir {
struct KernelSite;
struct StanLirProgram;
}  // namespace ir

// Opt-in, thread-local observation of coarse interpreter boundaries. Counts
// describe constructions/probes, never instruction counts or exclusive time.
// A scope must outlive all operations it observes; worker threads need their
// own scopes. This is deliberately independent of STANLI_NO_INTERPRETER.
struct ExecutionTrace {
  std::map<std::pair<std::string, std::string>, uint64_t> events;
  bool forbid_mir = false;
  bool violation = false;
  void check() const;
};

class ExecutionTraceScope {
 public:
  explicit ExecutionTraceScope(ExecutionTrace& trace);
  ~ExecutionTraceScope();
  ExecutionTraceScope(const ExecutionTraceScope&) = delete;
  ExecutionTraceScope& operator=(const ExecutionTraceScope&) = delete;

 private:
  friend void record_interpreter_event(const std::string&, const char*);
  ExecutionTraceScope* previous_;
  ExecutionTrace& trace_;
};

void record_interpreter_event(const std::string& phase, const char* event);
// True while a scope is open on the calling thread.
bool execution_trace_active();
bool execution_reporting_enabled();
void report_execution_function(const std::string& name, bool compiled,
                               const std::string& refusal, int64_t values);

// Inspect only the final selected model, before its graphs are moved into
// Executors. This does not execute/probe the model, predict dynamic paths, or
// infer a tape-free kernel from its opcode. Hosts report their later selection
// separately. JSON schema is versioned independently of the runtime C ABI.
std::string execution_report(const CompiledModel& model,
                             const ExecutionTrace* trace = nullptr);
std::string execution_trace_report(const ExecutionTrace& trace);
// Shared recursion limit for traversing child programs carried by KernelSite
// payloads (outlined loops, reduce_sum partial sums, solver callbacks).
inline constexpr int kMaxSiteChildDepth = 64;

// The density kernel opcode wrapped inside an OP_RUNTIME_INT_DENSITY site,
// or 0 for other sites or an uninitialized payload.
uint16_t wrapped_density_opcode(const ir::KernelSite& site);

// Read-only view of the child programs and metadata carried by a KernelSite's
// payload. Pointer fields refer to storage owned by `site.udata`.
struct SitePayload {
  enum class Kind : uint8_t {
    None,
    DepthLimit,
    ParFor,
    ReduceSum,
    RuntimeIntDensity,
    SolverCallback,
  };
  struct Child {
    const ir::StanLirProgram* program = nullptr;
    const std::vector<ChildWindow>* windows = nullptr;
  };
  struct IntDensityArg {
    bool integer = false;
    bool scalar = false;
    bool data_only = false;
    int64_t offset = 0;
    int64_t len = 0;
  };
  struct DirectPath {
    bool present = false;
    bool enabled = false;
    const std::string* why = nullptr;
  };

  Kind kind = Kind::None;

  // ParFor / ReduceSum
  int64_t lo = 0;
  int64_t hi = 0;
  int64_t chunks = 1;
  std::vector<Child> children;

  // RuntimeIntDensity
  uint16_t inner_opcode = 0;
  const std::string* density_name = nullptr;
  bool propto = false;
  std::vector<IntDensityArg> density_args;
  bool planned = false;
  uint8_t variant = 0;
  const std::vector<int>* idata = nullptr;
  const std::vector<std::pair<int32_t, int32_t>>* slots = nullptr;

  // SolverCallback
  const std::string* callback_name = nullptr;
  const ir::StanLirProgram* callback_program = nullptr;
  const std::string* callback_refusal = nullptr;
  std::optional<DirectPath> direct_rk;
  std::optional<DirectPath> direct_adj;
};

// Inspect a KernelSite's payload once, guarding nested-program recursion at
// kMaxSiteChildDepth. Returns Kind::None when `site.udata` is null or has no
// recognized child payload.
SitePayload inspect_site_payload(const ir::KernelSite& site, int depth);

// Optional host-selection event through the existing diagnostic sink. No
// environment lookup is added to evaluation/gradient loops.
void report_execution_host(const char* host, const CompiledModel& cm,
                           bool compiled, const char* neither);
}  // namespace stanli
#endif
