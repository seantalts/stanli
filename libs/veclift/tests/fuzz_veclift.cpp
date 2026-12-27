// Differential fuzzer: random SSA programs (fuzz_gen.hpp) run in the
// reference interpreter and natively on every target this machine can
// execute, with the optimizer off and on; results must match bit for bit
// (NaN payloads aside). Also checks that optimizing never changes the
// interpreter's result, for W = 2, 4 and 8 on every machine. Programs with
// W = 2 also run as WebAssembly under Node when it is found (wasm_node.hpp).
//
//   fuzz_veclift [--count N] [--seed S] [--lanes W]
#include <cstdlib>
#include <map>

#include "wasm_node.hpp"

using namespace vlt;

int main(int argc, char** argv) {
  int count = 5000;
  uint64_t seed0 = 1;
  int only_lanes = 0;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string a = argv[i];
    if (a == "--count")
      count = std::atoi(argv[i + 1]);
    else if (a == "--seed")
      seed0 = std::strtoull(argv[i + 1], nullptr, 0);
    else if (a == "--lanes")
      only_lanes = std::atoi(argv[i + 1]);
  }
  wasm_enable("fuzz");
  InterpOptions io = helper_thunks();
  io.check_mem_tags = true;
  int fails = 0, runs = 0;
  std::map<int, int> programs;
  std::vector<std::string> names;
  ExecBatch batch;
  std::set<uint64_t> immediate_fails;
  for (int i = 0; i < count; ++i) {
    const uint64_t seed = seed0 + (uint64_t)i;
    Rng r(seed * 0x2545F4914F6CDD1Dull);
    // Every program at W = 2; W = 4 where AVX2 runs it; W = 8 (and 4
    // elsewhere) checked through the interpreter and optimizer only.
    int lanes = 2;
    const uint32_t k = r.below(10);
    if (k >= 6) lanes = 4;
    if (k == 9) lanes = 8;
    if (only_lanes) lanes = only_lanes;
    static const Type rts[] = {Type::Void, Type::I32, Type::I64, Type::F64};
    const Type rt = rts[r.below(4)];
    const Buffers buf = fuzz_buffers(r);
    // One program in four takes 16 more arguments, many on the stack.
    const bool wide = r.coin(25);
    Sig sig{rt, {Type::I64, Type::I64}};
    std::vector<uint64_t> extra;
    if (wide) {
      sig.args = wide_sig();
      extra = wide_args(r);
    }
    const std::string what =
        "seed " + std::to_string(seed) + " W=" + std::to_string(lanes);
    const int bad = differential(
        [seed](Builder& b, bool ms) {
          FuzzGen g(seed, b, ms);
          g.program();
        },
        sig, lanes, buf, io, what, &runs, &names, extra, {0, 1, 2, 3}, &batch,
        seed);
    ++programs[lanes];
    if (bad) immediate_fails.insert(seed);
    size_t distinct_fails = immediate_fails.size();
    for (uint64_t g : batch.failed_groups)
      if (!immediate_fails.count(g)) ++distinct_fails;
    if (distinct_fails >= 10) break;
  }
  batch.flush();
  std::set<uint64_t> all_fails = immediate_fails;
  all_fails.insert(batch.failed_groups.begin(), batch.failed_groups.end());
  fails = (int)all_fails.size();
  // W = 2 programs run natively on every native host and as WebAssembly
  // (W = 4 needs AVX2, and W = 8 runs when the host supports AVX-512).
  const bool w2 = programs.count(2) != 0;
  fails += wasm_report("veclift fuzz", w2);
  fails += native_report("veclift fuzz", runs, w2);
  std::printf("veclift fuzz: %d programs (", count);
  for (const auto& p : programs) std::printf(" W=%d:%d", p.first, p.second);
  std::printf(" ), %d native runs on", runs);
  for (const std::string& n : names) std::printf(" %s", n.c_str());
  std::printf("; %d failing programs\n", fails);
  return fails ? 1 : 0;
}
