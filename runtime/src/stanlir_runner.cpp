// StanLirRunner implementation (stanlir_runner.hpp).
#include <stanli/stanlir_runner.hpp>

#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/threading.hpp>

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
#elif defined(STANLI_HAS_JIT) && !defined(__EMSCRIPTEN__)
#include <pthread.h>
#include <signal.h>
#include <unistd.h>
#endif

namespace stanli {
namespace ir {

template <typename Range>
static int64_t sum_lens(const Range& r) {
  int64_t n = 0;
  for (const auto& item : r) n += item.len;
  return n;
}
int64_t StanLirProgram::n_inputs() const { return sum_lens(ins); }
int64_t StanLirProgram::n_outputs() const { return sum_lens(outs); }

namespace {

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
    case ProgramKind::Model:
    case ProgramKind::Function:
#if defined(__EMSCRIPTEN__)
      // Emscripten compiles synchronously (no background compiler thread), so
      // wait until the second run under JitMode::Auto so one-off evaluations
      // pay zero JIT compile latency.
      return std::max<uint32_t>(after, 2);
#endif
      break;
  }
  return after;
}

const char* kind_name(ProgramKind kind) {
  switch (kind) {
    case ProgramKind::Model:
      return "model";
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

// Queues group g of `slot` on this process's worker thread; false when the
// caller must compile it (no worker in this build or this process).
bool queue_compile(std::shared_ptr<JitSlot> slot, JitGroup g);

}  // namespace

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
    // Under CRAN's _R_CHECK_LIMIT_CORES_ budget (2 cores max), compile inline
    // so we never add a background JIT thread on top of parallel chains.
    if (owner == 0 && background && !stanli::cran_limit_cores() &&
        runners.load(std::memory_order_relaxed) < jit_cores_available() &&
        queue_compile(shared_from_this(), g))
      return nullptr;
    compile(g);
    return q.result.load(std::memory_order_acquire);
  }
};

namespace {

// The program's slot, made with the policy of the environment when its
// first runner is built; null when the JIT is off.
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
// Serialize JitSlot publication against fork() so a child cannot observe a
// half-constructed program.native_code shared_ptr.
pthread_mutex_t g_slot_mu = PTHREAD_MUTEX_INITIALIZER;
std::once_flag g_slot_atfork_once;
void slot_atfork_prepare() { pthread_mutex_lock(&g_slot_mu); }
void slot_atfork_release() { pthread_mutex_unlock(&g_slot_mu); }
struct SlotLock {
  SlotLock() noexcept {
    std::call_once(g_slot_atfork_once, [] {
      pthread_atfork(slot_atfork_prepare, slot_atfork_release,
                     slot_atfork_release);
    });
    pthread_mutex_lock(&g_slot_mu);
  }
  ~SlotLock() noexcept { pthread_mutex_unlock(&g_slot_mu); }
};
#else
struct SlotLock {
  static std::mutex& mu() {
    static auto* m = new std::mutex();
    return *m;
  }
  SlotLock() noexcept { mu().lock(); }
  ~SlotLock() noexcept { mu().unlock(); }
};
#endif

std::shared_ptr<JitSlot> jit_slot(const StanLirProgram& program) {
  SlotLock lock;
  if (!program.native_code) {
    auto slot = std::make_shared<JitSlot>();
    slot->policy.compile = jit_compile_default();
    slot->policy.apply_env();
    slot->module = program.module;
    const std::string label = std::string("stanlir ") + kind_name(program.kind);
    if (slot->policy.mode == JitMode::Off || !jit_compiled_in()) {
      // Remember the decision: an empty slot that never compiles.
      for (JitGroup g : {kMainGroup, kValuesGroup}) slot->publish(g, nullptr);
      if (slot->policy.mode == JitMode::Off && slot->policy.stats)
        (void)JitRunner::compile(*program.module, JitEntries{}, slot->policy,
                                 label);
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
    JitEntries& e = slot->entries[kMainGroup];
    if (program.ad.fwdbwd_fn != kNone) {
      e.fwd = program.ad.fwdbwd_fn;
      e.bwd = kNone;
    } else {
      e.fwd = program.ad.fwd_fn;
      e.bwd = program.ad.bwd_fn;
    }
    e.write_array = program.wa_fn;
    // The JIT ignores a function's role, so the plain function takes the
    // remaining slot when no other group runs it.
    if (!separate_values(program)) e.plain = program.plain_fn;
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
// ntdll's RtlDllShutdownInProgress: true once the process has begun to
// exit, when Windows has already ended every thread but the one that runs
// the exit handlers. Looked up rather than imported, so that no link needs
// ntdll's import library. ntdll is in every process.
bool process_shutting_down() {
  using Fn = BOOLEAN(NTAPI*)(void);
  const HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
  const Fn fn = ntdll ? reinterpret_cast<Fn>(reinterpret_cast<void*>(
                            GetProcAddress(ntdll, "RtlDllShutdownInProgress")))
                      : nullptr;
  return fn && fn() != 0;
}

void stop_worker() {
  if (process_shutting_down()) return;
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

}  // namespace

int jit_cores_available() noexcept {
  int cores = 1;
#if defined(__linux__) && !defined(__EMSCRIPTEN__)
  cpu_set_t set;
  if (sched_getaffinity(0, sizeof set, &set) == 0) {
    cores = CPU_COUNT(&set);
  } else
#endif
  {
    const unsigned n = std::thread::hardware_concurrency();
    cores = n > 0 ? (int)n : 1;
  }
  if (stanli::cran_limit_cores()) cores = std::min(cores, 2);
  return cores;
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

namespace {
std::shared_ptr<const StanLirProgram> require_program(
    std::shared_ptr<const StanLirProgram> p) {
  if (!p || !p->module)
    throw std::logic_error("StanLIR: a runner needs a program");
  return p;
}
}  // namespace

StanLirRunner::StanLirRunner(std::shared_ptr<const StanLirProgram> program,
                             bool allow_native)
    : program_(require_program(std::move(program))),
      interp_(*program_->module, program_->ad, program_->plain_fn,
              program_->wa_fn),
      slot_(allow_native ? jit_slot(*program_) : nullptr),
      values_group_(separate_values(*program_) ? kValuesGroup : kMainGroup) {
  // Without a separate values group, the main group's code serves both.
  attached_[kValuesGroup] = values_group_ == kMainGroup;
  if (slot_) slot_->runners.fetch_add(1, std::memory_order_relaxed);
}

StanLirRunner::~StanLirRunner() { release_slot(); }

// Counts a run of group g, and attaches the group's compiled code once there
// is some. Reverse sweeps follow a forward, so only forwards count. Only the
// start of an evaluation calls it, so a runner never switches within one, and
// a reverse sweep reads the tape of its own forward. A runner that never runs
// the values group keeps its slot, so every evaluation passes here: the test
// stays inline and attach does the rest.
void StanLirRunner::attach(uint8_t g) {
  const JitResult* r = slot_->on_run(static_cast<JitGroup>(g));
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

void StanLirRunner::release_slot() noexcept {
  if (!slot_) return;
  slot_->runners.fetch_sub(1, std::memory_order_relaxed);
  slot_.reset();
}

Engine StanLirRunner::engine() const {
  return interp_.jit() ? Engine::Native : Engine::Interp;
}

Engine StanLirRunner::gradient_engine() const {
  // gradient() runs fwdbwd_fn alone, or fwd_fn and then bwd_fn.
  const AdResult& ad = program_->ad;
  const JitRunner* code = interp_.gradient_jit();
  const bool native =
      code != nullptr &&
      (ad.fwdbwd_fn != kNone
           ? code->runs_native(ad.fwdbwd_fn)
           : code->runs_native(ad.fwd_fn) && code->runs_native(ad.bwd_fn));
  return native ? Engine::Native : Engine::Interp;
}

const StanLirProgram& StanLirRunner::program() const { return *program_; }

void StanLirRunner::set_print_sink(std::string* sink) {
  interp_.set_print_sink(sink);
}

void StanLirRunner::set_reduce_context(ReduceExecutionContext* context) {
  interp_.set_reduce_context(context);
}

double StanLirRunner::forward(const double* in, double* out) {
  const StanLirProgram& p = *program_;
  if (p.ad.fwdbwd_fn != kNone) {
    on_run(values_group_);
    const double lp = interp_.forward(in);
    if (out)
      interp_.read_results(p.plain_fn != kNone ? p.plain_fn : p.ad.fwdbwd_fn,
                           out);
    return lp;
  }
  if (p.ad.fwd_fn == kNone)
    throw std::logic_error("StanLIR: the program has no gradient function");
  on_run();
  const double lp = interp_.forward(in);
  if (out) interp_.read_results(p.ad.fwd_fn, out);
  return lp;
}

void StanLirRunner::reverse(const double* out_adj, double lp_adj,
                            double* in_adj) {
  const StanLirProgram& p = *program_;
  if (p.ad.fwdbwd_fn != kNone) {
    on_run();
    interp_.reverse(out_adj, lp_adj, in_adj);
    return;
  }
  if (p.ad.bwd_fn == kNone)
    throw std::logic_error("StanLIR: the program has no reverse function");
  interp_.reverse(out_adj, lp_adj, in_adj);
}

double StanLirRunner::gradient(ReduceExecutionContext* context,
                               const double* in, double* out, double* grad) {
  const StanLirProgram& p = *program_;
  if (p.ad.fwdbwd_fn != kNone) {
    interp_.set_reduce_context(context);
    on_run();
    const double lp = interp_.gradient(in, 1.0, grad);
    if (out) interp_.read_results(p.ad.fwdbwd_fn, out);
    return lp;
  }
  if (p.ad.fwd_fn == kNone)
    throw std::logic_error("StanLIR: the program has no gradient function");
  if (p.ad.bwd_fn == kNone)
    throw std::logic_error("StanLIR: the program has no reverse function");
  interp_.set_reduce_context(context);
  on_run();
  const double lp = interp_.forward(in);
  if (out) interp_.read_results(p.ad.fwd_fn, out);
  interp_.reverse(nullptr, 1.0, grad);
  return lp;
}

bool StanLirRunner::gradient_chunk_add(ReduceExecutionContext* context,
                                       const double* in, bool reload_all,
                                       bool skip_prefix,
                                       double* const* dst_ptrs, size_t n_dsts,
                                       double* lp_out, bool* prefix_clean_out) {
  interp_.set_reduce_context(context);
  on_run();
  return interp_.gradient_chunk_add(in, reload_all, skip_prefix, dst_ptrs,
                                    n_dsts, lp_out, prefix_clean_out);
}

std::vector<int64_t> StanLirRunner::param_lengths() const {
  return interp_.param_lengths();
}

FastGradFn StanLirRunner::fast_grad() const noexcept {
  if (slot_ && !attached_[kMainGroup]) return FastGradFn{};
  return interp_.fast_grad();
}

FastCallbackFn StanLirRunner::fast_callback() {
  on_run();
  return interp_.fast_callback();
}

void StanLirRunner::rethrow_failure() { interp_.rethrow_failure(); }

void StanLirRunner::reverse_continue(const double* out_adj, double lp_adj,
                                     double* in_adj) {
  if (program_->ad.bwd_fn == kNone)
    throw std::logic_error("StanLIR: the program has no reverse function");
  interp_.reverse_continue(out_adj, lp_adj, in_adj);
}

double StanLirRunner::forward_values(const double* in, double* out,
                                     WaRng* rng) {
  const StanLirProgram& p = *program_;
  const uint32_t fn = p.plain_fn != kNone       ? p.plain_fn
                      : p.ad.fwdbwd_fn != kNone ? p.ad.fwdbwd_fn
                                                : p.ad.fwd_fn;
  if (fn == kNone)
    throw std::logic_error("StanLIR: the program has no value function");
  on_run(values_group_);
  const double lp = interp_.forward_double(in, rng);
  if (out) interp_.read_results(fn, out);
  return lp;
}

void StanLirRunner::write_array(const double* in, double* out, WaRng* rng) {
  on_run();
  interp_.write_array(in, out, rng);
}

void StanLirRunner::read_outputs(double* out) const {
  const StanLirProgram& p = *program_;
  interp_.read_results(p.ad.fwdbwd_fn != kNone ? p.ad.fwdbwd_fn : p.ad.fwd_fn,
                       out);
}

void StanLirRunner::callback_jacobian(const JacobianIo& io) {
  const StanLirProgram& p = *program_;
  if (p.ad.fwd_fn == kNone || p.ad.bwd_fn == kNone)
    throw std::logic_error("StanLIR: the program has no gradient function");
  on_run();
  interp_.callback_jacobian(io);
}

}  // namespace ir
}  // namespace stanli
