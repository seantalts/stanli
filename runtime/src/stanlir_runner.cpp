// StanLirRunner and the interpreter backend (stanlir_runner.hpp).
#include <stanli/stanlir_runner.hpp>

#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_profile.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

#ifdef __linux__
#include <sched.h>
#endif

#if defined(STANLI_HAS_JIT) && defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
// ntdll: true once the process has begun to exit, when Windows has already
// ended every thread but the one that runs the exit handlers.
extern "C" __declspec(dllimport) BOOLEAN NTAPI RtlDllShutdownInProgress(void);
#elif defined(STANLI_HAS_JIT) && !defined(__EMSCRIPTEN__)
#include <pthread.h>
#include <signal.h>
#endif

namespace stanli {
namespace ir {

int64_t StanLirProgram::n_inputs() const {
  int64_t n = 0;
  for (const LiveIn& in : ins) n += in.len;
  return n;
}

int64_t StanLirProgram::n_outputs() const {
  int64_t n = 0;
  for (const LiveOut& out : outs) n += out.len;
  return n;
}

namespace {

std::atomic<NativeBackendFactory> g_native_factory{nullptr};

// The run of a program at which StanLirRunner compiles it under
// JitMode::Auto (every program compiles on its first run under
// JitMode::Force). The count comes from the program's static work
// (estimate_work, jit_compile_after): a program with a While, a loop of
// unknown length or at least kJitEagerWork ops per run compiles on its
// first run, and a smaller one at policy.min_runs, so that a block that
// runs once (transformed data, a one-off log density) never pays for a
// compile. A solver calls its callback hundreds of times in the first
// gradient, so a callback compiles on its first run, and a region map,
// which runs a whole loop per call, waits at most 4 runs. The count never
// depends on timing or data. When the compiled code arrives does (the
// worker below), and both paths give the same bits.
uint32_t compile_after_runs(const StanLirProgram& p, const JitPolicy& policy) {
  if (policy.mode != JitMode::Auto) return 1;
  // The reverse sweep mirrors the forward's loops (its trip counts come off
  // the tape), so the forward functions measure the work.
  const uint32_t fns[] = {
      p.ad.fwdbwd_fn != kNone ? p.ad.fwdbwd_fn : p.ad.fwd_fn, p.wa_fn,
      p.plain_fn};
  const uint32_t after =
      jit_compile_after(estimate_work(*p.module, fns, 3), policy);
  switch (p.kind) {
    case ProgramKind::Callback:
      return 1;
    case ProgramKind::RegionMap:
      return std::min<uint32_t>(after, 4);
    case ProgramKind::Island:
    case ProgramKind::Function:
      break;
  }
  return after;
}

const char* kind_name(ProgramKind kind) {
  switch (kind) {
    case ProgramKind::Island:
      return "island";
    case ProgramKind::Callback:
      return "callback";
    case ProgramKind::RegionMap:
      return "region_map";
    case ProgramKind::Function:
      break;
  }
  return "function";
}

// Whether forward_values runs a function of its own (the plain function
// before AD) beside a gradient, which neither the gradient, a forward nor
// write_array runs. A solver calls a callback's values and its Jacobian
// alike, hundreds of times per solve, so a callback keeps one group.
bool separate_values(const StanLirProgram& p) {
  const uint32_t f = p.plain_fn;
  const uint32_t grad_fn =
      p.ad.fwdbwd_fn != kNone ? p.ad.fwdbwd_fn : p.ad.fwd_fn;
  return f != kNone && grad_fn != kNone && f != grad_fn && f != p.ad.bwd_fn &&
         f != p.wa_fn && p.kind != ProgramKind::Callback;
}

// The functions that a program compiles together. A gradient, a forward, a
// callback Jacobian and write_array run the main group; forward_values
// runs the values group when the program has a separate plain function,
// and the main group otherwise. The main group compiles at the
// compile_after_runs()-th run of the program; the values group at the
// JitPolicy::min_runs-th at the earliest, so that sampler chains, which
// each run log_prob<double> once while they initialize, never compile it.
enum JitGroup { kMainGroup = 0, kValuesGroup = 1 };

// A group's compiled code, made once when the group reaches its
// compile_after_runs()-th run and shared by every runner of the program
// (chains, solver copies, reduce_sum workers), possibly on other threads.
// It lives in StanLirProgram::native_code.
//
// Only atomics guard it, no lock: the child of a fork must be able to take
// over a compile that the parent's worker held, and a lock held by a
// thread that the child does not have would stay locked there.
struct JitResult {
  std::shared_ptr<const JitRunner> jit;  // null: interpret
};

struct JitPart {
  std::atomic<int64_t> runs{0};
  // The jit_process_token() of the process whose thread compiles the
  // group, 0 before. Another value than this process's means the compile
  // started before a fork and will never finish here.
  std::atomic<uint64_t> owner{0};
  std::atomic<const JitResult*> result{nullptr};  // set once
  ~JitPart() { delete result.load(); }
};

struct JitSlot;
// Queues group g of `slot` on this process's worker thread; false when the
// caller must compile it (no worker in this build or this process).
bool queue_compile(std::shared_ptr<JitSlot> slot, JitGroup g);

struct JitSlot : std::enable_shared_from_this<JitSlot> {
  JitPolicy policy;
  // What a compile reads, owned here so that a queued compile outlives
  // the program.
  std::shared_ptr<const Module> module;
  JitEntries entries[2];
  std::string label[2];
  uint32_t after[2] = {1, 1};
  bool background = false;
  // Runners of the program that have not attached all of its code yet.
  std::atomic<int> runners{0};
  JitPart part[2];

  void publish(JitGroup g, std::shared_ptr<const JitRunner> code) {
    auto* r = new JitResult{std::move(code)};
    const JitResult* none = nullptr;
    if (!part[g].result.compare_exchange_strong(none, r,
                                                std::memory_order_acq_rel))
      delete r;
  }

  void compile(JitGroup g) {
    std::shared_ptr<const JitRunner> code;
    try {
      code = JitRunner::compile(*module, entries[g], policy, label[g]);
    } catch (...) {
      code = nullptr;  // out of memory: keep interpreting
    }
    if (code && !code->compiled()) code = nullptr;
    publish(g, std::move(code));
  }

  // Counts a run of group g. Returns the group's result once there is one;
  // null while the runner should interpret. At the threshold one thread
  // claims the compile and queues it, or runs it before its own run.
  const JitResult* on_run(JitGroup g) {
    JitPart& q = part[g];
    if (const JitResult* r = q.result.load(std::memory_order_acquire)) return r;
    const int64_t n = q.runs.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n < (int64_t)after[g]) return nullptr;
    const uint64_t me = jit_process_token();
    uint64_t owner = q.owner.load(std::memory_order_acquire);
    if (owner == me || !q.owner.compare_exchange_strong(owner, me))
      return nullptr;  // another thread of this process compiles it
    // owner != 0: the compile began before a fork, so compile it here.
    // The worker needs a core that no runner of the program keeps busy:
    // when the runners fill the cores (sampler chains on every core), the
    // worker would slow them all while each interprets, so this runner
    // compiles inline and the others keep interpreting.
    if (owner == 0 && background &&
        runners.load(std::memory_order_relaxed) < jit_cores_available() &&
        queue_compile(shared_from_this(), g))
      return nullptr;
    compile(g);
    return q.result.load(std::memory_order_acquire);
  }
};

// The program's slot, made with the policy of the environment when its
// first runner is built; null when the JIT is off.
std::shared_ptr<JitSlot> jit_slot(const StanLirProgram& program) {
  static std::mutex mu;
  std::lock_guard<std::mutex> lock(mu);
  if (!program.native_code) {
    auto slot = std::make_shared<JitSlot>();
    slot->policy.compile = jit_compile_default();
    slot->policy.apply_env();
    slot->module = program.module;
    if (slot->policy.mode == JitMode::Off || !jit_compiled_in()) {
      // Remember the decision: an empty slot that never compiles.
      for (JitGroup g : {kMainGroup, kValuesGroup}) slot->publish(g, nullptr);
      if (slot->policy.mode == JitMode::Off && slot->policy.stats)
        (void)JitRunner::compile(
            *program.module, JitEntries{}, slot->policy,
            std::string("stanlir ") + kind_name(program.kind));
    }
    // Every module compiles whatever its size: the run count decides.
    slot->policy.min_ops = 1;
    slot->policy.loop_min_ops = 1;
    slot->after[kMainGroup] = compile_after_runs(program, slot->policy);
    slot->after[kValuesGroup] =
        slot->policy.mode == JitMode::Auto
            ? std::max(slot->after[kMainGroup], slot->policy.min_runs)
            : slot->after[kMainGroup];
    // A solver runs its callback hundreds of times in the gradient that
    // reaches the count, and the callback's small compile would wait behind
    // the main program's on the shared worker.
    slot->background = slot->policy.mode == JitMode::Auto &&
                       slot->policy.compile == JitCompile::Background &&
                       program.kind != ProgramKind::Callback;
    const std::string label = std::string("stanlir ") + kind_name(program.kind);
    JitEntries& e = slot->entries[kMainGroup];
    if (program.ad.fwdbwd_fn != kNone) {
      e.fwd = program.ad.fwdbwd_fn;
      e.bwd = kNone;
    } else {
      e.fwd = program.ad.fwd_fn;
      e.bwd = program.ad.bwd_fn;
    }
    e.write_array = program.wa_fn;
    // The crate ignores a function's role, so the plain function takes the
    // remaining slot when no other group runs it.
    if (!separate_values(program)) e.jvp = program.plain_fn;
    // A solver takes a callback's Jacobian through one entry.
    e.jacobian = program.kind == ProgramKind::Callback && program.multi_sweep &&
                 program.ad.fwd_fn != kNone && program.ad.bwd_fn != kNone;
    slot->entries[kValuesGroup].fwd = program.plain_fn;
    slot->label[kMainGroup] = label;
    slot->label[kValuesGroup] = label + " values";
    program.native_code = std::static_pointer_cast<const void>(slot);
  }
  return std::const_pointer_cast<JitSlot>(
      std::static_pointer_cast<const JitSlot>(program.native_code));
}

#if defined(STANLI_HAS_JIT) && !defined(__EMSCRIPTEN__)
#define STANLI_BACKGROUND_JIT 1

// One worker thread per process compiles queued groups in order. One rather
// than one per program: a sampler's chains already keep the cores busy, and
// there is one thread to join at exit or unload and one owner to check
// after a fork. The thread exists in the process that started it (`token`);
// in a forked child that has the parent's worker, every compile runs inline
// and the worker's lock and thread are never touched.
//
// On Windows the thread cannot be joined when the library unloads:
// FreeLibrary runs the exit handlers under the loader lock, and a thread
// needs that lock to end. So the Windows thread holds a reference to the
// module that contains this code, which keeps a FreeLibrary from unloading
// it, and ends when the queue is empty by giving the reference back
// (FreeLibraryAndExitThread). The next compile starts a new thread. An
// unload therefore never finds a thread: either none runs, or the unload
// waits for the thread's own FreeLibraryAndExitThread and happens on it.
struct JitWorker {
  explicit JitWorker(uint64_t t) : token(t) {}
  const uint64_t token;
  std::mutex mu;
  std::condition_variable wake, idle;
  std::deque<std::pair<std::shared_ptr<JitSlot>, JitGroup>> jobs;
  bool started = false, stop = false, busy = false, held = false;
#ifndef _WIN32
  pthread_t thread{};
#endif

  void loop() {
    std::unique_lock<std::mutex> lock(mu);
    for (;;) {
#ifdef _WIN32
      // The thread waits only while a test holds the queue. Otherwise an
      // empty queue ends it, so that it does not keep the library loaded.
      // `started` goes false under the lock: from here on this thread
      // touches nothing of the worker, and queue_compile starts another
      // thread for the next job.
      wake.wait(lock, [&] { return stop || !held; });
      if (stop || jobs.empty()) {
        started = false;
        idle.notify_all();
        return;
      }
#else
      wake.wait(lock, [&] { return stop || (!held && !jobs.empty()); });
      if (stop) return;
#endif
      auto job = std::move(jobs.front());
      jobs.pop_front();
      busy = true;
      lock.unlock();
      // A program that only the queue holds is gone: nobody needs its code.
      if (job.first.use_count() > 1) job.first->compile(job.second);
      job.first.reset();
      lock.lock();
      busy = false;
      idle.notify_all();
    }
  }
};

// Never deleted: a forked child may still point at its parent's.
std::atomic<JitWorker*> g_worker{nullptr};

// This process's worker, or null in a forked child of a process that had
// one. With `make`, the first call makes it.
JitWorker* this_worker(bool make) {
  const uint64_t me = jit_process_token();
  JitWorker* w = g_worker.load(std::memory_order_acquire);
  if (w || !make) return w && w->token == me ? w : nullptr;
  auto* fresh = new JitWorker(me);
  if (g_worker.compare_exchange_strong(w, fresh, std::memory_order_acq_rel))
    return fresh;
  delete fresh;
  return w->token == me ? w : nullptr;
}

// At exit, or when the library that holds this code unloads (atexit
// handlers of a shared library run at dlclose): drop the queue and join the
// compile in flight, so no thread runs this code after it is gone. A
// compile reads only what its slot owns, so the join takes at most one
// compile.
#ifdef _WIN32
// The same handler, in the three situations in which Windows runs it:
// - The process exits. Windows has ended the worker thread, perhaps while
//   it held the worker's lock, so the handler must not take that lock, and
//   there is nothing left to stop.
// - The library unloads (FreeLibrary). No thread runs then (see JitWorker),
//   so `started` is false and the handler only drops the queue.
// - The runtime is part of the program and the program calls exit. The
//   thread is alive and no loader lock is held: stop it and wait until it
//   has let go of the worker, but not for long. The C runtime holds its
//   exit lock while it runs this handler, and a compile that constructs a
//   static object with a destructor for the first time needs that lock to
//   register the destructor. Such a thread never finishes, and it cannot
//   do harm either, because it stays blocked until the process ends. The
//   limit is far above a compile's usual time, so a thread that is still
//   running after it is almost always one of those.
void stop_worker() {
  if (RtlDllShutdownInProgress()) return;
  JitWorker* w = this_worker(false);
  if (!w) return;
  std::deque<std::pair<std::shared_ptr<JitSlot>, JitGroup>> dropped;
  {
    std::unique_lock<std::mutex> lock(w->mu);
    if (w->stop) return;
    w->stop = true;
    dropped.swap(w->jobs);
    w->wake.notify_all();
    w->idle.notify_all();
    w->idle.wait_for(lock, std::chrono::seconds(1),
                     [&] { return !w->started; });
  }
}

struct WorkerStart {
  JitWorker* worker;
  HMODULE self;
};

DWORD WINAPI worker_main(LPVOID arg) {
  const WorkerStart start = *static_cast<WorkerStart*>(arg);
  delete static_cast<WorkerStart*>(arg);
  start.worker->loop();
  // Nothing of this function's frame needs a destructor: the call below
  // does not return, and the library may be gone when it ends the thread.
  FreeLibraryAndExitThread(start.self, 0);
  return 0;
}

bool start_thread(JitWorker& w) {
  // The module that contains this function: the runtime library, or the
  // program when the runtime is linked into it. The reference belongs to
  // the thread.
  HMODULE self = nullptr;
  if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
                          reinterpret_cast<LPCWSTR>(&worker_main), &self))
    return false;
  auto* start = new WorkerStart{&w, self};
  // Compiles run on callers' main-thread stacks otherwise; reserve as much
  // as the POSIX worker has. Windows commits the pages as they are used.
  const HANDLE thread =
      CreateThread(nullptr, size_t(8) << 20, worker_main, start,
                   STACK_SIZE_PARAM_IS_A_RESERVATION, nullptr);
  if (!thread) {
    delete start;
    FreeLibrary(self);
    return false;
  }
  CloseHandle(thread);
  return true;
}
#else
void stop_worker() {
  JitWorker* w = this_worker(false);
  if (!w) return;
  std::deque<std::pair<std::shared_ptr<JitSlot>, JitGroup>> dropped;
  bool join = false;
  {
    std::lock_guard<std::mutex> lock(w->mu);
    if (w->stop) return;
    w->stop = true;
    dropped.swap(w->jobs);
    join = w->started;
  }
  w->wake.notify_all();
  w->idle.notify_all();
  if (join) pthread_join(w->thread, nullptr);
}

void* worker_main(void* w) {
  static_cast<JitWorker*>(w)->loop();
  return nullptr;
}

bool start_thread(JitWorker& w) {
  pthread_attr_t attr;
  if (pthread_attr_init(&attr) != 0) return false;
  // Compiles run on callers' 8 MB main-thread stacks today; macOS gives a
  // new thread 512 KB.
  pthread_attr_setstacksize(&attr, size_t(8) << 20);
  // Signals go to the host's threads (R and Python handle SIGINT there).
  sigset_t all, old;
  sigfillset(&all);
  pthread_sigmask(SIG_SETMASK, &all, &old);
  const int rc = pthread_create(&w.thread, &attr, worker_main, &w);
  pthread_sigmask(SIG_SETMASK, &old, nullptr);
  pthread_attr_destroy(&attr);
  return rc == 0;
}
#endif

bool queue_compile(std::shared_ptr<JitSlot> slot, JitGroup g) {
  if (!jit_available()) return false;
  // The exit handlers run in reverse order of registration: register the
  // stats summary first, so that it prints after the join.
  if (slot->policy.stats) jit_register_stats_summary();
  static std::atomic<bool> at_exit{false};
  if (!at_exit.exchange(true)) std::atexit(stop_worker);
  JitWorker* w = this_worker(true);
  if (!w) return false;
  std::lock_guard<std::mutex> lock(w->mu);
  if (w->stop) return false;
  // The job is queued before the thread starts: a Windows thread that
  // found an empty queue would end at once.
  w->jobs.emplace_back(std::move(slot), g);
  if (!w->started) {
    if (!start_thread(*w)) {
      w->jobs.pop_back();
      return false;
    }
    w->started = true;
  }
  w->wake.notify_one();
  return true;
}

#else

bool queue_compile(std::shared_ptr<JitSlot>, JitGroup) { return false; }

#endif

class InterpBackend final : public RunnerBackend {
 public:
  InterpBackend(std::shared_ptr<const StanLirProgram> program, bool jit)
      : program_(std::move(program)),
        interp_(*program_->module, program_->ad, program_->plain_fn,
                program_->wa_fn),
        slot_(jit ? jit_slot(*program_) : nullptr),
        values_group_(separate_values(*program_) ? kValuesGroup : kMainGroup) {
    // Without a separate values group, the main group's code serves both.
    attached_[kValuesGroup] = values_group_ == kMainGroup;
    if (slot_) slot_->runners.fetch_add(1, std::memory_order_relaxed);
    if (profiling())
      interp_.set_profile(profile_open(program_->module,
                                       kind_name(program_->kind), program_->ad,
                                       program_->plain_fn, program_->wa_fn));
  }
  ~InterpBackend() override { release_slot(); }

  Engine engine() const override {
    return interp_.jit() ? Engine::Native : Engine::Interp;
  }

  double forward(const double* in, double* out) override {
    if (program_->ad.fwdbwd_fn != kNone) {
      on_run(values_group_);
      const double lp = interp_.forward(in);
      if (out)
        interp_.read_results(program_->plain_fn != kNone
                                 ? program_->plain_fn
                                 : program_->ad.fwdbwd_fn,
                             out);
      return lp;
    }
    if (program_->ad.fwd_fn == kNone)
      throw std::logic_error("StanLIR: the program has no gradient function");
    on_run();
    const double lp = interp_.forward(in);
    if (out) interp_.read_results(program_->ad.fwd_fn, out);
    return lp;
  }

  void reverse(const double* out_adj, double lp_adj, double* in_adj) override {
    if (program_->ad.fwdbwd_fn != kNone) {
      on_run();
      interp_.reverse(out_adj, lp_adj, in_adj);
      return;
    }
    if (program_->ad.bwd_fn == kNone)
      throw std::logic_error("StanLIR: the program has no reverse function");
    interp_.reverse(out_adj, lp_adj, in_adj);
  }

  double gradient(ReduceExecutionContext* context, const double* in,
                  double* out, double* grad) override {
    if (program_->ad.fwdbwd_fn != kNone) {
      interp_.set_reduce_context(context);
      if (slot_) on_run();
      const double lp = interp_.gradient(in, 1.0, grad);
      if (out) interp_.read_results(program_->ad.fwdbwd_fn, out);
      return lp;
    }
    if (program_->ad.fwd_fn == kNone)
      throw std::logic_error("StanLIR: the program has no gradient function");
    if (program_->ad.bwd_fn == kNone)
      throw std::logic_error("StanLIR: the program has no reverse function");
    interp_.set_reduce_context(context);
    if (slot_) on_run();
    const double lp = interp_.forward(in);
    if (out) interp_.read_results(program_->ad.fwd_fn, out);
    interp_.reverse(nullptr, 1.0, grad);
    return lp;
  }

  void reverse_continue(const double* out_adj, double lp_adj,
                        double* in_adj) override {
    if (program_->ad.bwd_fn == kNone)
      throw std::logic_error("StanLIR: the program has no reverse function");
    interp_.reverse_continue(out_adj, lp_adj, in_adj);
  }

  int64_t n_inputs() const override { return program_->n_inputs(); }

  double forward_values(const double* in, double* out) override {
    const uint32_t fn = program_->plain_fn != kNone ? program_->plain_fn
                        : program_->ad.fwdbwd_fn != kNone
                            ? program_->ad.fwdbwd_fn
                            : program_->ad.fwd_fn;
    if (fn == kNone)
      throw std::logic_error("StanLIR: the program has no value function");
    on_run(values_group_);
    const double lp = interp_.forward_double(in);
    if (out) interp_.read_results(fn, out);
    return lp;
  }

  void write_array(const double* in, double* out, WaRng* rng) override {
    on_run();
    interp_.write_array(in, out, rng);
  }

  void set_print_sink(std::string* sink) override {
    interp_.set_print_sink(sink);
  }

  void read_outputs(double* out) const override {
    interp_.read_results(program_->ad.fwdbwd_fn != kNone
                             ? program_->ad.fwdbwd_fn
                             : program_->ad.fwd_fn,
                         out);
  }

  void set_reduce_context(ReduceExecutionContext* context) override {
    interp_.set_reduce_context(context);
  }

  bool jacobian(const JacobianIo& io) override {
    if (program_->ad.fwd_fn == kNone || program_->ad.bwd_fn == kNone)
      throw std::logic_error("StanLIR: the program has no gradient function");
    on_run();
    interp_.callback_jacobian(io);
    return true;
  }

 private:
  // Counts a run of group g, and attaches the group's compiled code once
  // there is some. Reverse sweeps follow a forward, so only forwards count.
  // Only the start of an evaluation calls it, so a runner never switches
  // within one, and a reverse sweep reads the tape of its own forward.
  void on_run(JitGroup g = kMainGroup) {
    if (!slot_ || attached_[g]) return;
    const JitResult* r = slot_->on_run(g);
    if (!r) return;
    if (r->jit) {
      if (g == kMainGroup)
        interp_.set_jit(r->jit);
      else
        interp_.set_values_jit(r->jit);
    }
    attached_[g] = true;
    if (attached_[kMainGroup] && attached_[kValuesGroup]) release_slot();
  }

  void release_slot() {
    if (!slot_) return;
    slot_->runners.fetch_sub(1, std::memory_order_relaxed);
    slot_.reset();
  }

  std::shared_ptr<const StanLirProgram> program_;
  InterpRunner interp_;
  std::shared_ptr<JitSlot> slot_;
  JitGroup values_group_;
  bool attached_[2] = {false, false};
};

}  // namespace

int jit_cores_available() noexcept {
#if defined(__linux__) && !defined(__EMSCRIPTEN__)
  cpu_set_t set;
  if (sched_getaffinity(0, sizeof set, &set) == 0) return CPU_COUNT(&set);
#endif
  const unsigned n = std::thread::hardware_concurrency();
  return n > 0 ? (int)n : 1;
}

bool background_jit_supported() noexcept {
#ifdef STANLI_BACKGROUND_JIT
  return jit_available();
#else
  return false;
#endif
}

void wait_for_background_jit() {
#ifdef STANLI_BACKGROUND_JIT
  JitWorker* w = this_worker(false);
  if (!w) return;
  std::unique_lock<std::mutex> lock(w->mu);
  w->idle.wait(lock, [&] {
    return w->stop || (!w->busy && (w->held || w->jobs.empty()));
  });
#endif
}

void hold_background_jit(bool hold) {
#ifdef STANLI_BACKGROUND_JIT
  JitWorker* w = this_worker(true);
  if (!w) return;
  {
    std::lock_guard<std::mutex> lock(w->mu);
    w->held = hold;
  }
  w->wake.notify_all();
  w->idle.notify_all();
#else
  (void)hold;
#endif
}

void set_native_backend_factory(NativeBackendFactory factory) {
  g_native_factory.store(factory);
}

NativeBackendFactory native_backend_factory() {
  return g_native_factory.load();
}

std::unique_ptr<RunnerBackend> make_interp_backend(
    std::shared_ptr<const StanLirProgram> program) {
  return std::make_unique<InterpBackend>(std::move(program), false);
}

StanLirRunner::StanLirRunner(std::shared_ptr<const StanLirProgram> program,
                             bool allow_native)
    : program_(std::move(program)) {
  if (!program_ || !program_->module)
    throw std::logic_error("StanLIR: a runner needs a program");
  // The profiler counts the interpreter's ops, so it keeps native code out.
  if (profiling()) allow_native = false;
  if (allow_native)
    if (const NativeBackendFactory factory = native_backend_factory())
      backend_ = factory(program_);
  // The default: the interpreter, which runs the program's Cranelift code
  // once the program has compiled (JitRunner).
  if (!backend_)
    backend_ = std::make_unique<InterpBackend>(program_, allow_native);
}

void StanLirRunner::jacobian_by_sweeps(const JacobianIo& io) {
  const int64_t n_in = program_->n_inputs();
  const int64_t n_out = program_->n_outputs();
  std::vector<double> in, out((size_t)n_out), seed((size_t)n_out, 0.0),
      grad((size_t)n_in);
  for (size_t p = 0; p < program_->ins.size(); ++p)
    in.insert(in.end(), io.inputs[p], io.inputs[p] + program_->ins[p].len);
  callback_forward(in.data(), out.data());
  if (io.results) std::copy(out.begin(), out.end(), io.results);
  for (int64_t r = 0; r < n_out; ++r) {
    seed[(size_t)r] = 1.0;
    callback_backward(seed.data(), grad.data());
    seed[(size_t)r] = 0.0;
    const double* g = grad.data();
    for (size_t p = 0; p < program_->ins.size(); ++p) {
      const int64_t len = program_->ins[p].len;
      if (double* dst = io.cols[p])
        std::copy(g, g + len, dst + r * io.row_stride[p]);
      g += len;
    }
  }
}

}  // namespace ir
}  // namespace stanli
