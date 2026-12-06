// The generated adjoint program against the var replay it replaces.
//
// The replay is the oracle: it is the same var arithmetic CmdStan's
// generated code runs, so the bar is BITWISE, not close. Every case here
// builds a small register program, differentiates it both ways at the same
// point with the same seed adjoints, and requires the live-ins' adjoints to
// agree to the last bit.
//
// One exception, and it is a documented property rather than slack: the
// fuzzer allows two ulp, because a copied register whose destination is
// later written again groups the same sum differently under the two. The
// long comment on `check` says why, and why closing it would cost the
// contiguous register ranges the reductions depend on.
#include <stanli/adjoint.hpp>
#include <stanli/graph.hpp>
#include <stanli/program_density.hpp>
#include <stanli/recorder.hpp>
#include <stanli/island.hpp>
#include <stanli/optable.hpp>
#include <stanli/program.hpp>

#include <stan/math.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <typeinfo>
#include <limits>
#include <cstdio>
#include <string>
#include <vector>

using namespace stanli;

static int failures = 0;

// A private CALL target proves execution uses the payload's resolved
// functions rather than consulting the graph opcode table. Its additive
// immediates make context reuse observable without affecting the derivative.
static void test_call_forward(KernelCtx& ctx) {
  ctx.out.data[0] = ctx.in[0].data[0] * ctx.in[1].data[0] + ctx.variant +
                    (ctx.n_idata ? ctx.idata[0] : 0);
}

static void test_call_backward(KernelCtx& ctx) {
  ctx.in_adj[0].data[0] += ctx.out_adj * ctx.in[1].data[0];
  ctx.in_adj[1].data[0] += ctx.out_adj * ctx.in[0].data[0];
}

static void expect(const char* what, bool ok) {
  if (!ok) {
    ++failures;
    std::printf("FAIL %s\n", what);
  }
}

// A program under test: instructions over a register file, some registers
// designated live-ins (seeded from `in`) and some live-outs (read back).
struct Case {
  IslandProg p;
  std::vector<double> in;    // one value per live-in register, packed
  std::vector<double> seed;  // one adjoint per out_reg
};

// The oracle: run_island<var> under nested autodiff, exactly as
// island_bwd does today.
static std::vector<double> replay_adjoints(const IslandProg& p,
                                           const std::vector<double>& in,
                                           const std::vector<double>& seed,
                                           std::vector<double>* out_vals) {
  stan::math::nested_rev_autodiff nested;
  using stan::math::var;
  std::vector<var> reg((size_t)p.n_regs);
  std::vector<var> vin(in.size());
  int64_t off = 0;
  for (const auto& li : p.ins)
    for (int i = 0; i < li.len; ++i) {
      vin[(size_t)off] = in[(size_t)off];
      reg[(size_t)(li.reg + i)] = vin[(size_t)off];
      ++off;
    }
  run_program(p, reg);
  var j = 0.0;
  for (size_t m = 0; m < p.out_regs.size(); ++m) {
    out_vals->push_back(reg[(size_t)p.out_regs[m]].val());
    j += reg[(size_t)p.out_regs[m]] * seed[m];
  }
  stan::math::grad(j.vi_);
  std::vector<double> adj(in.size());
  for (size_t k = 0; k < in.size(); ++k) adj[k] = vin[k].adj();
  return adj;
}

// The subject: forward on doubles, then the generated adjoint program.
static std::vector<double> native_adjoints(const IslandProg& p,
                                           const std::vector<double>& in,
                                           const std::vector<double>& seed,
                                           std::vector<double>* out_vals) {
  std::vector<double> val((size_t)p.n_regs, 0.0);
  int64_t off = 0;
  for (const auto& li : p.ins)
    for (int i = 0; i < li.len; ++i)
      val[(size_t)(li.reg + i)] = in[(size_t)off++];
  run_program(static_cast<const Program&>(p), val.data());
  for (size_t m = 0; m < p.out_regs.size(); ++m)
    out_vals->push_back(val[(size_t)p.out_regs[m]]);

  std::vector<double> adj((size_t)p.adj.n_regs, 0.0);
  const auto& map = p.adj.adj_reg;
  for (size_t m = p.out_regs.size(); m-- > 0;)
    adj[(size_t)map[(size_t)p.out_regs[m]]] += seed[m];
  run_adjoint(p, p.adj, val.data(), adj.data());

  std::vector<double> got(in.size());
  off = 0;
  for (const auto& li : p.ins)
    for (int i = 0; i < li.len; ++i)
      got[(size_t)off++] = adj[(size_t)map[(size_t)(li.reg + i)]];
  return got;
}

// The program, for when a fuzz case fails: a random program is only useful
// if you can read it back.
static void dump(const IslandProg& p) {
  std::printf("  n_regs=%d ins:", p.n_regs);
  for (const auto& li : p.ins) std::printf(" r%d(len%d)", li.reg, li.len);
  std::printf(" outs:");
  for (int r : p.out_regs) std::printf(" r%d", r);
  std::printf("\n");
  for (size_t i = 0; i < p.code.size(); ++i) {
    const auto& I = p.code[i];
    std::printf("  %3zu %-7s r%d <- r%d, r%d (len %d)\n", i,
                program_code_spec(I.code).name, I.dst, I.a, I.b, I.len);
  }
}

// How many representable doubles apart two results are. Two NaNs agree:
// stan-math poisons an adjoint with NaN deliberately (fabs, fmax) and `==`
// would call that a disagreement forever.
static int64_t ulps(double a, double b) {
  if (a == b || (std::isnan(a) && std::isnan(b))) return 0;
  int64_t ia, ib;
  std::memcpy(&ia, &a, sizeof ia);
  std::memcpy(&ib, &b, sizeof ib);
  if ((ia < 0) != (ib < 0)) return INT64_MAX;
  const int64_t d = ia - ib;
  return d < 0 ? -d : d;
}

static void test_inactive_call_replay() {
  Program::Call call;
  call.n_in = 2;
  call.in[0] = 0;
  call.in[1] = 1;
  call.in_len[0] = call.in_len[1] = call.out_len = 1;
  call.out = 0;  // overwrite an input only after reading all input values
  call.input_adjoint_mask = 0;
  call.variant = 2;
  call.idata = {3};
  call.forward = test_call_forward;
  call.backward = [](KernelCtx&) {
    throw std::logic_error("unexpected reverse");
  };
  stan::math::nested_rev_autodiff nested;
  stan::math::var a = 2., b = 4.;
  std::vector<stan::math::var> reg{a, b};
  run_call_var(call, reg.data());
  expect("inactive CALL forward alias/context", reg[0].val() == 13.);
  reg[0].grad();
  expect("inactive CALL has no derivative", a.adj() == 0. && b.adj() == 0.);
  call.forward = [](KernelCtx&) {
    throw std::domain_error("forward validation");
  };
  bool threw = false;
  try {
    run_call_var(call, reg.data());
  } catch (const std::domain_error&) {
    threw = true;
  }
  expect("inactive CALL preserves validation", threw);
}

static void test_call_binding_refusal() {
  Program::Call registered;
  registered.opcode = OP_POW;
  expect("CALL registered bind", bind_call(registered));
  const Kernel* pow = find_kernel(OP_POW);
  expect("CALL caches registered forward",
         pow && registered.forward == pow->forward);
  expect("CALL caches registered backward",
         pow && registered.backward == pow->backward);

  Program::Call unknown;
  unknown.opcode = OP_COUNT_;
  expect("CALL unknown bind refuses", !bind_call(unknown));
  expect("CALL unknown bind stays empty",
         unknown.forward == nullptr && unknown.backward == nullptr);

  Program::Call forward_only;
  forward_only.opcode = OP_RNG;
  expect("CALL forward-only bind", bind_call(forward_only));
  expect("CALL forward-only has no reverse",
         forward_only.forward != nullptr && forward_only.backward == nullptr);
  IslandProg no_reverse;
  no_reverse.n_regs = 1;
  no_reverse.out_regs = {0};
  no_reverse.calls.push_back(forward_only);
  no_reverse.code.push_back(Program::Instr{Program::CALL, 0, 0, 0, 0, 0});
  expect("CALL missing backward adjoint refuses", !gen_adjoint(no_reverse));
  expect("CALL missing backward refusal is transactional",
         no_reverse.n_regs == 1 && no_reverse.code.size() == 1 &&
             no_reverse.adj.empty());

  IslandProg p;
  p.n_regs = 3;
  p.ins = {IslandProg::LiveIn{0, 1}, IslandProg::LiveIn{1, 1}};
  p.out_regs = {2};
  p.calls.push_back(unknown);
  p.code.push_back(Program::Instr{Program::CALL, 0, 0, 0, 0, 0});
  const IslandProg before = p;
  expect("CALL unbound adjoint refuses", !gen_adjoint(p));
  expect("CALL refusal keeps register count", p.n_regs == before.n_regs);
  expect("CALL refusal keeps code",
         p.code.size() == before.code.size() &&
             std::memcmp(p.code.data(), before.code.data(),
                         p.code.size() * sizeof(Program::Instr)) == 0);
  expect("CALL refusal keeps payload",
         p.calls.size() == 1 && p.calls[0].opcode == before.calls[0].opcode &&
             p.calls[0].forward == nullptr && p.calls[0].backward == nullptr);
  expect("CALL refusal keeps adjoint empty", p.adj.empty());

  std::vector<double> reg(3, 0.0);
  bool threw = false;
  try {
    run_program(p, reg.data());
  } catch (const std::logic_error&) {
    threw = true;
  }
  expect("CALL unbound forward throws", threw);
}

static void test_call_cached_forward_reverse_aliasing() {
  // Reuse one payload twice around overwrites of both its input and output.
  // A payload-level reverse cache would make both adjoint instructions read
  // the second site's checkpoints; gen_adjoint therefore normalizes it to
  // one bound Program::Call per instruction.
  IslandProg p;
  p.n_regs = 5;
  p.ins = {IslandProg::LiveIn{0, 1}, IslandProg::LiveIn{1, 1},
           IslandProg::LiveIn{4, 1}};
  p.out_regs = {3, 2};
  Program::Call call;
  call.opcode = OP_COUNT_;  // deliberately absent from the graph table
  call.variant = 3;
  call.n_in = 2;
  call.forward = test_call_forward;
  call.backward = test_call_backward;
  call.in[0] = 0;
  call.in[1] = 1;
  call.in_len[0] = 1;
  call.in_len[1] = 1;
  call.out = 2;
  call.out_len = 1;
  call.idata = {5};
  p.calls.push_back(call);
  p.code.push_back(Program::Instr{Program::CALL, 0, 0, 0, 0, 0});
  p.code.push_back(Program::Instr{Program::MOV, 3, 2, 0, 0, 0});
  p.code.push_back(Program::Instr{Program::MOV, 0, 4, 0, 0, 0});
  p.code.push_back(Program::Instr{Program::CALL, 0, 0, 0, 0, 0});

  expect("CALL shared payload adjoint generated", gen_adjoint(p));
  expect("CALL reverse payload per instruction", p.calls.size() == 2);
  if (p.calls.size() == 2) {
    expect("CALL input checkpoints stay per instruction",
           p.calls[0].bwd_value_in[0] != p.calls[1].bwd_value_in[0]);
    expect("CALL output checkpoints stay per instruction",
           p.calls[0].bwd_value_out != p.calls[1].bwd_value_out);
    expect("CALL reverse dispatch pre-resolved",
           p.calls[0].backward == test_call_backward &&
               p.calls[1].backward == test_call_backward);
  }

  double a = 1.125, b = 1.75, c = 0.625;
  std::vector<double> val((size_t)p.n_regs, 0.0);
  val[0] = a;
  val[1] = b;
  val[4] = c;
  run_program(p, val.data());
  const double first = a * b + 8.0;
  const double second = c * b + 8.0;
  expect("CALL cached first forward bitwise", ulps(val[3], first) == 0);
  expect("CALL cached second forward bitwise", ulps(val[2], second) == 0);

  std::vector<double> adj((size_t)p.adj.n_regs, 0.0);
  const double first_seed = 0.7, second_seed = -1.1;
  adj[(size_t)p.adj.adj_reg[3]] = first_seed;
  adj[(size_t)p.adj.adj_reg[2]] = second_seed;
  run_adjoint(p, p.adj, val.data(), adj.data());

  double want_a = 0.0, want_b = 0.0, want_c = 0.0;
  KernelCtx direct;
  direct.n_in = 2;
  direct.out = Desc{nullptr, 1};
  direct.in_adj[0] = Desc{&want_c, 1};
  direct.in_adj[1] = Desc{&want_b, 1};
  direct.in[0] = Desc{&c, 1};
  direct.in[1] = Desc{&b, 1};
  direct.out_adj = second_seed;
  test_call_backward(direct);
  direct.in_adj[0] = Desc{&want_a, 1};
  direct.in[0] = Desc{&a, 1};
  direct.out_adj = first_seed;
  test_call_backward(direct);

  expect("CALL cached reverse a bitwise",
         ulps(adj[(size_t)p.adj.adj_reg[0]], want_a) == 0);
  expect("CALL cached reverse b bitwise",
         ulps(adj[(size_t)p.adj.adj_reg[1]], want_b) == 0);
  expect("CALL cached reverse replacement bitwise",
         ulps(adj[(size_t)p.adj.adj_reg[4]], want_c) == 0);
}

static void test_call_primal_read_contract() {
  const BackwardPrimalReads add_reads =
      backward_primal_reads(find_kernel(OP_ADD), 0);
  expect("ADD backward reads no primals",
         !add_reads.input(0) && !add_reads.input(1) && !add_reads.output());
  const BackwardPrimalReads unknown = backward_primal_reads(nullptr, 255);
  expect("unknown backward retains every primal",
         unknown.input(0) && unknown.input(5) && unknown.output(0) &&
             unknown.output(1));

  // Both an input and the output are overwritten after the call.  ADD's
  // registered backward only routes adjoints, so gen_adjoint need not insert
  // value checkpoints for either range.
  IslandProg p;
  p.n_regs = 5;
  p.ins = {IslandProg::LiveIn{0, 1}, IslandProg::LiveIn{1, 1},
           IslandProg::LiveIn{4, 1}};
  p.out_regs = {3};
  Program::Call add;
  add.opcode = OP_ADD;
  add.n_in = 2;
  add.in[0] = 0;
  add.in[1] = 1;
  add.in_len[0] = add.in_len[1] = 1;
  add.out = 2;
  add.out_len = 1;
  expect("value-free CALL binds", bind_call(add));
  p.calls.push_back(add);
  p.code = {{Program::CALL, 0, 0},
            {Program::MOV, 3, 2},
            {Program::MOV, 0, 4},
            {Program::MOV, 2, 4}};
  expect("value-free CALL adjoint generated", gen_adjoint(p));
  if (!p.calls.empty()) {
    expect("value-free CALL keeps original input binding",
           p.calls[0].bwd_value_in[0] == 0);
    expect("value-free CALL keeps original output binding",
           p.calls[0].bwd_value_out == 2);
  }

  // A private backward carrying the same opcode is not covered by the
  // registered kernel's metadata and must retain the conservative saves.
  IslandProg private_call;
  private_call.n_regs = 5;
  private_call.ins = p.ins;
  private_call.out_regs = {3};
  add.backward = test_call_backward;
  private_call.calls.push_back(add);
  private_call.code = {{Program::CALL, 0, 0},
                       {Program::MOV, 3, 2},
                       {Program::MOV, 0, 4},
                       {Program::MOV, 2, 4}};
  expect("private CALL adjoint generated", gen_adjoint(private_call));
  if (!private_call.calls.empty()) {
    expect("private CALL checkpoints overwritten input",
           private_call.calls[0].bwd_value_in[0] != 0);
    expect("private CALL checkpoints overwritten output",
           private_call.calls[0].bwd_value_out != 2);
  }

  // Registry identity alone is insufficient: a replacement implementation
  // has no contract unless it explicitly registers one alongside itself.
  const Kernel saved_add = *find_kernel(OP_ADD);
  kernel(OP_ADD) = Kernel{saved_add.forward, test_call_backward, nullptr};
  IslandProg replaced;
  replaced.n_regs = 5;
  replaced.ins = p.ins;
  replaced.out_regs = {3};
  Program::Call rebound = add;
  expect("replacement CALL binds", bind_call(rebound));
  replaced.calls.push_back(rebound);
  replaced.code = {{Program::CALL, 0, 0},
                   {Program::MOV, 3, 2},
                   {Program::MOV, 0, 4},
                   {Program::MOV, 2, 4}};
  expect("replacement CALL adjoint generated", gen_adjoint(replaced));
  if (!replaced.calls.empty()) {
    expect("replacement CALL defaults to input checkpoint",
           replaced.calls[0].bwd_value_in[0] != 0);
    expect("replacement CALL defaults to output checkpoint",
           replaced.calls[0].bwd_value_out != 2);
  }
  kernel(OP_ADD) = saved_add;
}

// One case, both ways. `tol` is how many ulp of disagreement the case
// tolerates, and is 0 -- bitwise -- everywhere except the fuzzer.
//
// Why the fuzzer is not bitwise: a var copy shares a vari, so from the copy
// onward BOTH registers accumulate into one adjoint. gen_adjoint reproduces
// that by sharing an adjoint cell, but a cell is shared for the whole
// program while a vari is shared only from the copy until the destination
// is next written. When a register is written, read, and only then copied
// over, the two group the same sum differently and the results land an ulp
// or two apart. Expressing the narrower sharing would mean one adjoint cell
// per VALUE rather than per register, which is what makes a range of
// registers stop being a contiguous range of cells -- and contiguous ranges
// are what let one instruction reduce a whole state vector. The residue is
// a reassociation and not an error: measured against the op graph these
// islands replace, the generated adjoint is CLOSER than the replay is
// (docs/benchmarks.md carries the numbers).
static bool check(const std::string& name, Case c, int64_t tol = 0) {
  const IslandProg orig = c.p;  // before checkpoints are inserted
  const bool ok = gen_adjoint(c.p);
  if (!ok) {
    ++failures;
    std::printf("FAIL %s: gen_adjoint refused the program\n", name.c_str());
    return false;
  }
  bool passed = true;
  std::vector<double> want_v, got_v;
  const std::vector<double> want = replay_adjoints(orig, c.in, c.seed, &want_v);
  const std::vector<double> got = native_adjoints(c.p, c.in, c.seed, &got_v);
  // Values, to the same tolerance as the adjoints. They are normally
  // identical, but DOT is deliberately not the same reduction on the two
  // scalars -- program.hpp runs an Eigen array product for double to match
  // OP_DOT's kernel and stan-math's dot_product for var -- so the oracle's
  // own forward can sit an ulp from the one the island actually ran. That
  // is a property of the replay, not of the generated adjoint: in the
  // executor the island's output always comes from the double pass.
  for (size_t m = 0; m < want_v.size(); ++m)
    if (ulps(want_v[m], got_v[m]) > tol) {
      ++failures;
      passed = false;
      std::printf("FAIL %s: value %zu replay %.17g native %.17g\n",
                  name.c_str(), m, want_v[m], got_v[m]);
    }
  for (size_t k = 0; k < want.size(); ++k) {
    // Bitwise by default: an adjoint that merely rounds to the same place is
    // a regression waiting to happen, and the replay is reachable at any
    // time through STANLI_NO_NATIVE_ADJ to prove it.
    if (ulps(want[k], got[k]) > tol) {
      ++failures;
      passed = false;
      std::printf(
          "FAIL %s: adj[%zu] replay %.17g native %.17g (rel %.2e)\n",
          name.c_str(), k, want[k], got[k],
          std::abs(got[k] - want[k]) / std::max(std::abs(want[k]), 1e-300));
      std::printf("     (%lld ulp, tolerance %lld)\n",
                  (long long)ulps(want[k], got[k]), (long long)tol);
    }
  }
  return passed;
}

// ---- program builders -------------------------------------------------

// n scalar live-ins in registers 0..n-1; the builder appends instructions
// and names the out registers.
struct Build {
  IslandProg p;
  std::vector<double> in;
  std::vector<double> seed;

  explicit Build(std::vector<double> ins) : in(std::move(ins)) {
    for (size_t k = 0; k < in.size(); ++k) {
      p.ins.push_back(IslandProg::LiveIn{(int)k, 1});
      ++p.n_regs;
    }
  }
  // A live-in that is a whole range (a vector argument).
  Build(std::vector<double> ins, int width) : in(std::move(ins)) {
    p.ins.push_back(IslandProg::LiveIn{0, width});
    p.n_regs = width;
  }
  int alloc(int len = 1) {
    const int r = p.n_regs;
    p.n_regs += len;
    return r;
  }
  int konst(double v) {
    const int r = alloc();
    p.code.push_back(
        Program::Instr{Program::CONST, r, (int)p.pool.size(), 0, 0, 1});
    p.pool.push_back(v);
    return r;
  }
  int emit(Program::Code c, int a, int b = 0, int cc = 0, int len = 0,
           int outlen = 1) {
    const int d = alloc(outlen);
    p.code.push_back(Program::Instr{c, d, a, b, cc, len});
    return d;
  }
  // Write into an existing register (aliasing, in-place update).
  void emit_to(Program::Code c, int d, int a, int b = 0, int cc = 0,
               int len = 0) {
    p.code.push_back(Program::Instr{c, d, a, b, cc, len});
  }
  int emit_wide(Program::Code c, int a, int b, int cc, int law, int width,
                uint8_t bcast) {
    const int d = alloc(width);
    emit_wide_to(c, d, a, b, cc, law, width, bcast);
    return d;
  }
  void emit_wide_to(Program::Code c, int d, int a, int b, int cc, int law,
                    int width, uint8_t bcast) {
    Program::Instr I(Program::RANGE, d, a, b, cc, width);
    I.sub = static_cast<uint8_t>(c);
    I.bcast = bcast;
    I.law = static_cast<uint8_t>(law);
    p.code.push_back(I);
  }
  // A DENSITY laid out the way island.cpp and mir_prog.hpp lay one out:
  // three arguments or fewer ride in the instruction, a fourth goes in a
  // contiguous block.
  int emit_density(int id, std::vector<int> argv) {
    const int n = (int)argv.size();
    int a0 = argv[0], a1 = n > 1 ? argv[1] : 0, a2 = n > 2 ? argv[2] : 0;
    if (n > 3) {
      a0 = alloc(n);
      for (int k = 0; k < n; ++k)
        emit_to(Program::MOV, a0 + k, argv[(size_t)k]);
      a1 = 0;
      a2 = 0;
    }
    const int d = alloc();
    p.code.push_back(Program::Instr{Program::DENSITY, d, a0, a1, a2, id});
    return d;
  }
  Case done(std::vector<int> outs, std::vector<double> seeds) {
    p.out_regs = std::move(outs);
    seed = std::move(seeds);
    return Case{p, in, seed};
  }
};

// A private constant's last reverse clear is dead, but overwriting a value
// that already depends on an input must still stop its gradient there.
static void test_private_adjoint_clears() {
  for (bool comparison : {false, true}) {
    Build b({1.3});
    const int two = b.konst(2.0);
    const int scratch = b.emit(Program::MUL, 0, 0);
    const int saved = b.emit(Program::EXP, scratch);
    if (comparison)
      b.emit_to(Program::LT, scratch, 0, two);
    else
      b.emit_to(Program::CONST, scratch, 0);
    const int result = b.emit(Program::ADD, saved, scratch);
    check(comparison ? "comparison overwrites active temporary"
                     : "constant overwrites active temporary",
          b.done({result}, {-1.7}));
  }
  Build b({1.3});
  const int two = b.konst(2.0);
  const int comparison = b.emit(Program::LT, 0, two);
  const int product = b.emit(Program::MUL, 0, two);
  const int result = b.emit(Program::ADD, product, comparison);
  auto c = b.done({result}, {1.7});
  check("private constants and comparisons", c);
  expect("private clear generation", gen_adjoint(c.p));
  expect("private terminal clears omitted",
         std::none_of(
             c.p.adj.code.begin(), c.p.adj.code.end(), [](const AdjInstr& i) {
               return i.code == Program::CONST || i.code == Program::LT;
             }));
  auto kept = b.done({result}, {1.7});
  expect("kept clear generation", gen_adjoint(kept.p, true));
  const auto count_clears = [](const IslandProg& p) {
    return std::count_if(
        p.adj.code.begin(), p.adj.code.end(), [](const AdjInstr& i) {
          return i.code == Program::CONST || i.code == Program::LT;
        });
  };
  expect("every constant and comparison keeps its clear",
         count_clears(kept.p) == 2 && count_clears(c.p) == 0);
}

// Forward-only branches must preserve executed paths, overwritten values,
// conditional copies and joins. Reuse the register file while toggling paths
// so stale trail entries/checkpoints cannot pass by starting from zero every
// time.
static void check_reused_branches(Case c) {
  const auto orig = c.p;
  expect("branch generation", gen_adjoint(c.p));
  if (c.p.adj.empty()) return;
  expect("branch segments recorded", !c.p.adj.segments.empty());
  expect("taken blocks are recorded in a trail", c.p.adj.trail >= 0);
  std::vector<double> val(c.p.n_regs, 0.0), adj(c.p.adj.n_regs);
  for (double condition : {1.0, 0.0, 1.0, 0.0}) {
    c.in[0] = condition;
    std::vector<double> want_v;
    const auto want = replay_adjoints(orig, c.in, c.seed, &want_v);
    size_t offset = 0;
    for (const auto& in : c.p.ins)
      for (int k = 0; k < in.len; ++k) val[in.reg + k] = c.in[offset++];
    run_program(c.p, val.data());
    std::fill(adj.begin(), adj.end(), 0.0);
    for (size_t k = c.p.out_regs.size(); k-- > 0;) {
      expect("branch forward exact",
             ulps(val[c.p.out_regs[k]], want_v[k]) == 0);
      adj[c.p.adj.adj_reg[c.p.out_regs[k]]] += c.seed[k];
    }
    run_adjoint(c.p, c.p.adj, val.data(), adj.data());
    offset = 0;
    for (const auto& in : c.p.ins)
      for (int k = 0; k < in.len; ++k)
        expect("reused branch gradient exact",
               ulps(adj[c.p.adj.adj_reg[in.reg + k]], want[offset++]) == 0);
  }
}

static void test_acyclic_branches() {
  {
    Build b({1.0, 0.7, 1.3});
    const int result = b.alloc();
    b.emit_to(Program::JZ, 4, 0);
    const int copied = b.emit(Program::MOV, 1);
    b.emit_to(Program::MUL, result, copied, 2);
    b.emit_to(Program::JMP, 5, 0);
    b.emit_to(Program::SQUARE, result, 2);
    b.emit_to(Program::MUL, 1, 1, 2);  // checkpoint taken arm's original x
    b.emit_to(Program::SUB, 0, 0, 0);  // destroy original branch condition
    const int out = b.emit(Program::ADD, result, 1);
    check_reused_branches(b.done({out, result}, {0.75, 1.25}));
  }
  {
    Build b({1.0, 0.7, 1.3});
    const int result = b.alloc();
    b.emit_to(Program::JZ, 7, 0);
    b.emit_to(Program::JZ, 4, 1);
    b.emit_to(Program::EXP, result, 2);
    b.emit_to(Program::JMP, 5, 0);
    b.emit_to(Program::SQUARE, result, 2);
    b.emit_to(Program::TANH, result, result);
    b.emit_to(Program::JMP, 8, 0);
    b.emit_to(Program::MOV, result, 2);
    auto c = b.done({result}, {1.0});
    check_reused_branches(c);
    c.in[1] = 0.0;
    check_reused_branches(c);
  }
  {
    Build b({1.0, 0.7, 1.3});
    const int result = b.alloc();
    b.emit_to(Program::JZ, 3, 0);
    b.emit_to(Program::LOG, result, 1);
    b.emit_to(Program::JMP, 4, 0);
    b.emit_to(Program::SQUARE, result, 2);
    auto c = b.done({result}, {1.0});
    c.in[0] = 0;
    c.in[1] = -1;  // dead invalid derivative must never run
    check("dead log branch", c);
  }
  {
    Build b({1.0, 0.7, 1.3});
    const int result = b.alloc();
    Program::Call call;
    call.opcode = OP_POW;
    call.n_in = 2;
    call.in[0] = 1;
    call.in[1] = 2;
    call.in_len[0] = call.in_len[1] = 1;
    call.out = result;
    call.out_len = 1;
    expect("branch CALL bind", bind_call(call));
    b.p.calls.push_back(call);
    b.emit_to(Program::JZ, 3, 0);
    b.emit_to(Program::CALL, 0, 0);
    b.emit_to(Program::JMP, 4, 0);
    b.emit_to(Program::SQUARE, result, 2);
    check_reused_branches(b.done({result}, {1.0}));
  }
  {
    Build b({0.7, 1.3});
    const int m =
        b.emit(Program::EXTREMA_RANGE, 0, 1, kProgramExtremaScalar, 2);
    const int condition = b.emit(Program::GT, m, 0);
    const int result = b.alloc();
    b.emit_to(Program::JZ, 5, condition);
    b.emit_to(Program::SQUARE, result, 0);
    b.emit_to(Program::JMP, 6, 0);
    b.emit_to(Program::EXP, result, 1);
    auto c = b.done({result}, {1.0});
    check("passive extrema guard", c);
    c.in = {1.3, 0.7};
    check("passive extrema other path", c);

    // Active scalar EXTREMA_RANGE routes the adjoint to the winning element
    // with the exact same strict-< tie-breaking as run_program<var>.
    for (int is_max : {0, 1}) {
      for (const std::vector<double>& vals : std::vector<std::vector<double>>{
               {0.7, 1.3, -0.2}, {1.5, 1.5, 0.3}, {-0.4, -0.4, -0.4}}) {
        Build eb(vals);
        const int em = eb.emit(Program::EXTREMA_RANGE, 0, is_max,
                               kProgramExtremaScalar, 3);
        const int scaled = eb.emit(Program::SQUARE, em);
        check(is_max ? "active scalar max" : "active scalar min",
              eb.done({scaled}, {1.25}));
      }
      // Overwritten source after EXTREMA_RANGE requires checkpointing.
      Build ov({0.25, 0.9});
      const int em =
          ov.emit(Program::EXTREMA_RANGE, 0, is_max, kProgramExtremaScalar, 2);
      ov.emit_to(Program::MUL, 0, 0, 1);
      const int out = ov.emit(Program::ADD, em, 0);
      check("active scalar extrema checkpointed", ov.done({out}, {0.75}));
    }

    // Non-scalar EXTREMA_RANGE over an active input still refuses when needed.
    Build nonscalar({0.7, 1.3});
    const int nm = nonscalar.emit(Program::EXTREMA_RANGE, 0, 1, 0, 2);
    auto nc = nonscalar.done({nm}, {1.0});
    expect("active non-scalar extrema refuses", !gen_adjoint(nc.p));
  }
  {
    Build b({1.0, 0.7});
    b.emit_to(Program::JZ, 2, 0);
    b.p.messages.emplace_back();
    b.p.messages.back().spec.chunks = {"branch rejected"};
    b.emit_to(Program::REJECT, 0, 0);
    int out = b.emit(Program::SQUARE, 1);
    auto c = b.done({out}, {1.0});
    c.in[0] = 0;
    check("dead reject", c);
    expect("reject path generation", gen_adjoint(c.p));
    std::vector<double> val(c.p.n_regs, 1.0);
    bool rejected = false;
    try {
      run_program(c.p, val.data());
    } catch (const std::domain_error&) {
      rejected = true;
    }
    expect("taken reject preserved", rejected);
  }
  {
    Build b({1.0, 0.63, 4.0, 0.4, 1.7});
    const int out = b.alloc();
    b.emit_to(Program::JZ, 0, 0);
    const int id = program_density_id_by_name("student_t_lpdf");
    expect("branch four-argument density", id >= 0);
    const int density = b.emit_density(id, {1, 2, 3, 4});
    b.emit_to(Program::MOV, out, density);
    const int jump = static_cast<int>(b.p.code.size());
    b.emit_to(Program::JMP, 0, 0);
    b.p.code[0].dst = static_cast<int>(b.p.code.size());
    b.emit_to(Program::SQUARE, out, 1);
    b.p.code[jump].dst = static_cast<int>(b.p.code.size());
    check_reused_branches(b.done({out}, {1.0}));
    // An unsupported derivative in the fourth argument must not be missed
    // by analyses of the instruction's three inline operand fields.
    Build active({0.63, 4.0, 0.4, 1.7});
    const int m = active.emit(Program::EXTREMA_RANGE, 3, 1, 0, 1);
    const int d = active.emit_density(id, {0, 1, 2, m});
    active.p.out_regs = {d};
    expect("active fourth density argument refuses", !gen_adjoint(active.p));
  }
  // Deterministic branch combinations with exact dyadic arithmetic. This
  // exercises conditional overwrites and copy aliases without introducing
  // the existing mutable-copy fuzzer's permitted reassociation tolerance.
  for (int trial = 0; trial < 256; ++trial) {
    Build b({1.0, 0.125 * (1 + trial % 7), 0.5});
    int value = b.emit(Program::MOV, 1);
    for (int depth = 0; depth < 4; ++depth) {
      int condition = b.konst((trial >> depth) & 1);
      const int branch = static_cast<int>(b.p.code.size());
      b.emit_to(Program::JZ, branch + 3, condition);
      b.emit_to(Program::MUL, value, value, 2);
      b.emit_to(Program::JMP, branch + 4, 0);
      b.emit_to(Program::ADD, value, value, 2);
      value = b.emit(Program::MOV, value);
    }
    check("acyclic dyadic paths", b.done({value}, {0.75}));
  }
  const auto refuses = [](IslandProg p) {
    const auto before = p;
    expect("branch near miss refuses", !gen_adjoint(p));
    expect("branch refusal transactional",
           p.n_regs == before.n_regs && p.pool == before.pool &&
               p.adj.empty() && p.code.size() == before.code.size() &&
               std::memcmp(p.code.data(), before.code.data(),
                           p.code.size() * sizeof(Program::Instr)) == 0);
  };
  {
    Build b({1.0});
    const int out = b.alloc();
    b.emit_to(Program::JZ, 2, 0);
    b.emit_to(Program::SQUARE, out, 0);
    refuses(b.done({out}, {1.0}).p);  // uninitialized join
    b.p.code[0].dst = 1000;
    refuses(b.p);  // invalid target
  }
  {
    // Back-edge writing an active register must refuse transactionally.
    Build b({0.7, 2.0});
    const int acc = b.emit(Program::MOV, 0);
    const int loop_pc = static_cast<int>(b.p.code.size());
    const int cond = b.emit(Program::GT, 1, 0);
    b.emit_to(Program::JZ, loop_pc + 4, cond);
    b.emit_to(Program::ADD, acc, acc, 0);
    b.emit_to(Program::JMP, loop_pc, 0);
    refuses(b.done({acc}, {1.0}).p);
  }
  {
    // Data-only loop (writes only inactive registers) followed by active work
    // is admitted and matches var replay bitwise across varying trip counts.
    for (double target_t : {0.2, 1.5, 2.8}) {
      Build b({target_t, 0.5, 1.5, 2.5, 10.0, 20.0, 30.0, 0.8, 1.3});
      // ins: 0=t (data), 1..3=grid (data), 4..6=vals (data), 7..8=active params
      const int idx = b.konst(1.0);
      const int one = b.konst(1.0);
      const int three = b.konst(3.0);
      const int loop_pc = static_cast<int>(b.p.code.size());
      const int in_bounds = b.emit(Program::LT, idx, three);
      const int jz_bounds = static_cast<int>(b.p.code.size());
      b.emit_to(Program::JZ, 0, in_bounds);
      const int cur = b.emit(Program::DYN_INDEX, 1, idx, 0, 3);
      const int keep = b.emit(Program::GE, 0, cur);
      const int jz_keep = static_cast<int>(b.p.code.size());
      b.emit_to(Program::JZ, 0, keep);
      b.emit_to(Program::IADD, idx, idx, one);
      b.emit_to(Program::JMP, loop_pc, 0);
      const int after_loop = static_cast<int>(b.p.code.size());
      b.p.code[(size_t)jz_bounds].dst = after_loop;
      b.p.code[(size_t)jz_keep].dst = after_loop;
      const int coeff = b.emit(Program::DYN_INDEX, 4, idx, 0, 3);
      const int diff = b.emit(Program::SUB, coeff, 7);
      const int out = b.emit(Program::MUL, diff, 8);
      auto c = b.done({out}, {1.25});
      for (int k = 0; k < 7; ++k) c.p.ins[(size_t)k].active = false;
      expect("data-only loop admitted", gen_adjoint(c.p));
      // Verify active live-in adjoints (indices 7 and 8) bitwise against var.
      std::vector<double> val((size_t)c.p.n_regs, 0.0);
      for (size_t k = 0; k < c.in.size(); ++k) val[k] = c.in[k];
      run_program(static_cast<const Program&>(c.p), val.data());
      std::vector<double> adj((size_t)c.p.adj.n_regs, 0.0);
      adj[(size_t)c.p.adj.adj_reg[(size_t)out]] = 1.25;
      run_adjoint(c.p, c.p.adj, val.data(), adj.data());

      stan::math::nested_rev_autodiff nested;
      std::vector<stan::math::var> vreg((size_t)c.p.n_regs);
      for (size_t k = 0; k < c.in.size(); ++k)
        vreg[k] = stan::math::var(c.in[k]);
      run_program(static_cast<const Program&>(c.p), vreg.data());
      vreg[(size_t)out].adj() = 1.25;
      stan::math::grad();
      expect("data-only loop value exact",
             val[(size_t)out] == vreg[(size_t)out].val());
      for (int k : {7, 8})
        expect(
            "data-only loop active adjoint exact",
            adj[(size_t)c.p.adj.adj_reg[(size_t)k]] == vreg[(size_t)k].adj());
    }
  }
}

// ---- the unary and binary arithmetic ----------------------------------

static void test_binary_ops() {
  for (Program::Code c :
       {Program::ADD, Program::SUB, Program::MUL, Program::DIV}) {
    Build b({1.7, 0.6});
    const int d = b.emit(c, 0, 1);
    check("binary", b.done({d}, {2.5}));
  }
}

static void test_integer_ops() {
  // Integer results feed a real expression, but carry no derivative back to
  // their operands. Reusing the destination must clear its old adjoint too.
  for (Program::Code code :
       {Program::IADD, Program::ISUB, Program::IMUL, Program::IMOD,
        Program::IDIV, Program::INEG, Program::IABS}) {
    Build b({-7, 3, 0.4});
    b.emit_to(code, 0, 0, 1);
    const int result = b.emit(Program::MUL, 0, 2);
    check("integer result in real expression", b.done({result}, {1.5}));
  }
}

static void test_integer_mod_div() {
  for (Program::Code code : {Program::IMOD, Program::IDIV}) {
    Build b({-7.9, 3.2, 0.4});
    const int square = b.emit(Program::MUL, 0, 0);
    const int whole = b.emit(code, square, 1);
    const int scaled = b.emit(Program::MUL, whole, 2);
    const int result = b.emit(Program::ADD, scaled, square);
    check("integer mod/div of active operands", b.done({result}, {1.5}));
  }
  for (Program::Code code : {Program::IMOD, Program::IDIV}) {
    Build b({-7.9, 3.2, 0.4});
    const int square = b.emit(Program::MUL, 0, 0);
    const int guard = b.emit(Program::GT, square, 1);
    const int result = b.alloc();
    const int jz = (int)b.p.code.size();
    b.emit_to(Program::JZ, 0, guard);
    const int whole = b.emit(code, square, 1);
    b.emit_to(Program::MUL, result, whole, 2);
    const int jmp = (int)b.p.code.size();
    b.emit_to(Program::JMP, 0, 0);
    b.p.code[(size_t)jz].dst = (int)b.p.code.size();
    b.emit_to(Program::EXP, result, 1);
    b.p.code[(size_t)jmp].dst = (int)b.p.code.size();
    auto c = b.done({result}, {1.5});
    check("integer mod/div on the taken path", c);
    c.in = {0.3, 3.2, 0.4};
    check("integer mod/div on the skipped path", c);
  }
}

static void test_fma() {
  {
    Build b({1.7, 0.6, -0.9});
    const int d = b.emit(Program::FMA, 0, 1, 2);
    check("fma", b.done({d}, {2.5}));
  }
  {
    // In place over its own addend: dst == c needs the checkpointed a, b.
    Build b({1.7, 0.6, -0.9});
    b.emit_to(Program::FMA, 2, 0, 1, 2);
    check("fma in place", b.done({2}, {2.5}));
  }
  {
    // Repeated accumulation, the recurrence shape arK's lanes carve.
    Build b({0.4, 0.3, 0.2});
    const int d1 = b.emit(Program::FMA, 0, 1, 2);
    const int d2 = b.emit(Program::FMA, 0, d1, 2);
    check("fma chain", b.done({d2}, {1.5}));
  }
}

static void test_unary_ops() {
  const Program::Code codes[] = {
      Program::NEG,    Program::EXP,       Program::LOG,      Program::SQRT,
      Program::SQUARE, Program::INV_LOGIT, Program::LOG1M,    Program::TANH,
      Program::INV,    Program::FABS,      Program::LOG1P_EXP};
  const char* names[] = {"neg",    "exp",       "log",      "sqrt",
                         "square", "inv_logit", "log1m",    "tanh",
                         "inv",    "fabs",      "log1p_exp"};
  for (size_t k = 0; k < sizeof(codes) / sizeof(codes[0]); ++k) {
    Build b({0.37});
    const int d = b.emit(codes[k], 0);
    check(std::string("unary ") + names[k], b.done({d}, {1.3}));
  }
  // fabs on the negative side takes the other branch.
  {
    Build b({-0.37});
    const int d = b.emit(Program::FABS, 0);
    check("fabs negative", b.done({d}, {1.3}));
  }
}

// A chain long enough that a register is read after being overwritten:
// the checkpoint analysis has to notice.
static void test_overwrite_needs_checkpoint() {
  Build b({1.3, 0.8});
  const int t = b.emit(Program::MUL, 0, 1);  // t = a*b
  b.emit_to(Program::MUL, 1, t, 0);          // b = t*a  (overwrites b!)
  const int u = b.emit(Program::MUL, t, 1);  // u = t*b'
  check("overwrite checkpoint", b.done({u}, {0.9}));
}

// dst aliases an operand: the value the adjoint needs is destroyed by the
// very instruction that needs it.
static void test_self_write() {
  Build b({1.3, 0.8});
  b.emit_to(Program::MUL, 0, 0, 1);  // a = a*b, needs the OLD a
  const int u = b.emit(Program::EXP, 0);
  check("self write", b.done({u}, {0.7}));
}

// A live copy: registers c[] hold a copy of v[], and BOTH are read
// afterwards, interleaved. Under the replay a copy shares varis, so a read
// of c accumulates straight into v's adjoint in tape order. The generated
// adjoint has no aliasing to share -- it accumulates into c's own cells and
// moves the total to v when it reaches the copy -- which regroups the sum
// and lands a few ulp away. gen_adjoint aliases the adjoint cells instead
// whenever the copy is dead-ended, which is what keeps this bitwise.
static void test_live_copy_both_read() {
  Build b({0.37, 0.83, 1.21, 0.43}, 4);
  const int c = b.emit(Program::MOVR, 0, 0, 0, 4, 4);
  // Three different functions, so the three contributions to the original's
  // adjoint are three different numbers and the grouping is observable. Two
  // equal contributions would make both orders agree by accident.
  const int r1 = b.emit(Program::EXP, 0);   // reads the original
  const int r2 = b.emit(Program::SQRT, c);  // reads the copy
  const int r3 = b.emit(Program::TANH, 0);  // reads the original again
  const int s1 = b.emit(Program::ADD, r1, r2);
  const int s2 = b.emit(Program::ADD, s1, r3);
  check("live copy both read", b.done({s2}, {1.0}));
}

// The carver's own emission for an unrolled state-space update: a whole
// state vector copied, one element overwritten, the result reduced, and the
// next step reading the result. `iohmm_reg` is this shape at width 1,500,
// and it is the region islands exist for.
static void test_constant_fill_adjoint() {
  for (bool overwrite : {false, true}) {
    Build b({0.31, 0.72, -0.45}, 3);
    const int fill = overwrite ? 0 : b.alloc(3);
    const int pool = (int)b.p.pool.size();
    b.p.pool.push_back(0.4);
    b.emit_to(Program::FILL, fill, pool, 0, 0, 3);
    const int product = b.emit(Program::MUL, fill, overwrite ? fill + 1 : 1);
    b.emit_to(Program::MOV, fill + 2, product);
    const int result = b.emit(Program::LSE_RANGE, fill, 0, 0, 3);
    check("constant fill and partial overwrite", b.done({result}, {0.7}));
  }
}

static void test_copy_then_modify_chain() {
  Build b({0.31, 0.72, -0.45});  // three parameters feeding the updates
  const int W = 4;
  const int z = b.alloc(W);
  const std::vector<double> zeros((size_t)W, 0.0);
  b.p.code.push_back(
      Program::Instr{Program::CONSTR, z, (int)b.p.pool.size(), 0, 0, W});
  for (int k = 0; k < W; ++k) b.p.pool.push_back(0.1 * k);
  int st = z;
  int acc = -1;
  for (int t = 0; t < 5; ++t) {
    const int d = b.alloc(W);
    b.emit_to(Program::MOVR, d, st, 0, 0, W);  // copy the state
    const int m = b.emit(Program::MUL, st + (t % W), t % 3);
    const int u = b.emit(Program::TANH, m);
    b.emit_to(Program::MOV, d + (t % W), u);  // overwrite one cell
    const int lse = b.emit(Program::LSE_RANGE, d, 0, 0, W);
    acc = acc < 0 ? lse : b.emit(Program::ADD, acc, lse);
    st = d;
  }
  check("copy then modify chain", b.done({acc}, {1.0}));
}

// Copy sharing is storage sharing, not only an arithmetic shortcut. The
// value file keeps its original register ids, while adjoint equivalence
// classes are packed densely. Removing the copied range's old ids must also
// preserve the contiguity the following ranged EXP rule requires.
static void test_compact_adjoint_ranges() {
  Build b({0.31, 0.72, -0.45, 1.1}, 4);
  const int copy = b.alloc(4);
  b.emit_to(Program::MOVR, copy, 0, 0, 0, 4);
  const int out = b.emit(Program::EXP_RANGE, copy, 0, 0, 4, 4);
  Case c = b.done({out, out + 1, out + 2, out + 3}, {0.2, 0.4, 0.6, 0.8});
  Case parity = c;
  expect("compact ranges generated", gen_adjoint(c.p));
  expect("compact ranges forward ids", c.p.adj.adj_reg.size() == 12);
  expect("compact ranges cells", c.p.adj.n_regs == 8);
  const std::vector<int32_t> want_map{0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7};
  expect("compact ranges map", c.p.adj.adj_reg == want_map);
  expect("compact ranges instruction count", c.p.adj.code.size() == 1);
  if (c.p.adj.code.size() == 1) {
    const AdjInstr& A = c.p.adj.code[0];
    expect("compact ranges opcode", A.code == Program::EXP_RANGE);
    expect("compact ranges contiguous output", A.dst == 4);
    expect("compact ranges contiguous input", A.a == 0);
  }
  check("compact ranges parity", std::move(parity));
}

// The HMM shape writes one state cell repeatedly: a producer writes a private
// temporary and MOV installs it into the state. Destination forwarding removes
// both MOVs before adjoint generation; the direct ADD rules must still consume
// and clear the state adjoint at each write in exactly the replay's order.
static void test_forwarded_repeated_destination() {
  Build b({0.31, 0.72, -0.45, 1.1});
  const int state = b.alloc();
  const int first_tmp = b.emit(Program::ADD, 0, 1);
  b.emit_to(Program::MOV, state, first_tmp);
  const int first_use = b.emit(Program::MUL, state, 2);
  const int second_tmp = b.emit(Program::ADD, 2, 3);
  b.emit_to(Program::MOV, state, second_tmp);
  const int second_use = b.emit(Program::MUL, state, 0);
  const int out = b.emit(Program::ADD, first_use, second_use);
  Case c = b.done({out}, {0.83});
  compact_island(c.p);
  int moves = 0;
  for (const Program::Instr& I : c.p.code)
    if (I.code == Program::MOV || I.code == Program::MOVR) ++moves;
  expect("forwarded repeated destination removes copies", moves == 0);
  check("forwarded repeated destination", std::move(c));
}

static void test_forwarded_saveout_last_write() {
  Build b({0.31, 0.72});
  const int state = b.alloc();
  b.emit_to(Program::MOV, state, 1);  // an earlier, overwritten initializer
  const int temporary = b.emit(Program::EXP, 0);
  b.emit_to(Program::MOV, state, temporary);
  const int out = b.emit(Program::MUL, state, 1);
  Case c = b.done({out}, {0.83});
  compact_island(c.p);
  bool exp_then_copy = false;
  for (size_t i = 0; i + 1 < c.p.code.size(); ++i)
    if (c.p.code[i].code == Program::EXP &&
        (c.p.code[i + 1].code == Program::MOV ||
         c.p.code[i + 1].code == Program::MOVR))
      exp_then_copy = true;
  expect("SaveOut final write forwards", !exp_then_copy);
  check("forwarded SaveOut final write", std::move(c));
}

static void test_saveout_later_write_refuses_forwarding() {
  Build b({0.31, 0.72});
  const int state = b.alloc();
  b.emit_to(Program::MOV, state, 1);
  const int temporary = b.emit(Program::EXP, 0);
  b.emit_to(Program::MOV, state, temporary);
  const int first_use = b.emit(Program::MUL, state, 1);
  b.emit_to(Program::MOV, state, 0);  // would overwrite EXP's saved output
  const int out = b.emit(Program::ADD, first_use, state);
  Case c = b.done({out}, {0.83});
  compact_island(c.p);
  bool exp_then_copy = false;
  for (size_t i = 0; i + 1 < c.p.code.size(); ++i)
    if (c.p.code[i].code == Program::EXP &&
        (c.p.code[i + 1].code == Program::MOV ||
         c.p.code[i + 1].code == Program::MOVR))
      exp_then_copy = true;
  expect("SaveOut later write keeps copy", exp_then_copy);
  check("SaveOut later write", std::move(c));
}

static void test_forwarded_ranged_producers() {
  for (Program::Code code : {Program::LOG_RANGE, Program::EXP_RANGE}) {
    Build b({0.31, 0.72, 1.45}, 3);
    const int left = b.alloc();
    const int destination = b.alloc(3);
    const int right = b.alloc();
    const int temporary = b.emit(code, 0, 0, 0, 3, 3);
    b.emit_to(Program::MOVR, destination, temporary, 0, 0, 3);
    // Make the copy boundaries interior to a later ranged read. The ordinary
    // source-alias pass must keep that MOVR, so its disappearance specifically
    // exercises producer destination forwarding.
    b.p.pool = {-0.45, 1.1};
    b.emit_to(Program::CONST, left, 0);
    b.emit_to(Program::CONST, right, 1);
    const int out = b.emit(Program::LSE_RANGE, left, 0, 0, 5);
    Case c = b.done({out}, {0.83});
    compact_island(c.p);
    bool producer_then_copy = false;
    for (size_t i = 0; i + 1 < c.p.code.size(); ++i)
      if (c.p.code[i].code == code && c.p.code[i + 1].code == Program::MOVR)
        producer_then_copy = true;
    expect(code == Program::LOG_RANGE ? "LOG_RANGE destination forwards"
                                      : "EXP_RANGE destination forwards",
           !producer_then_copy);
    check(code == Program::LOG_RANGE ? "forwarded LOG_RANGE"
                                     : "forwarded EXP_RANGE",
          std::move(c));
  }
}

static void test_ranged_saveout_partial_later_write_refuses() {
  Build b({0.31, 0.72, 1.45, -0.45}, 4);
  const int state = b.alloc(3);
  const int temporary = b.emit(Program::EXP_RANGE, 0, 0, 0, 3, 3);
  b.emit_to(Program::MOVR, state, temporary, 0, 0, 3);
  const int before = b.emit(Program::LSE_RANGE, state, 0, 0, 3);
  b.emit_to(Program::MOV, state + 1, 3);
  const int after = b.emit(Program::LSE_RANGE, state, 0, 0, 3);
  const int out = b.emit(Program::ADD, before, after);
  Case c = b.done({out}, {0.83});
  compact_island(c.p);
  bool exp_then_copy = false;
  for (size_t i = 0; i + 1 < c.p.code.size(); ++i)
    if (c.p.code[i].code == Program::EXP_RANGE &&
        c.p.code[i + 1].code == Program::MOVR)
      exp_then_copy = true;
  expect("ranged SaveOut one-lane later write keeps copy", exp_then_copy);
  check("ranged SaveOut one-lane later write", std::move(c));
}

static void test_accumulate_into_one_register() {
  // OP_ADD_N lowers to a chain of ADD d,d,x -- pure routing, but the
  // adjoint has to keep the running register's adjoint alive across it.
  Build b({0.4, 0.9, 1.1, 0.25});
  const int d = b.emit(Program::ADD, 0, 1);
  b.emit_to(Program::ADD, d, d, 2);
  b.emit_to(Program::ADD, d, d, 3);
  check("add_n chain", b.done({d}, {1.5}));
}

// ---- ranges and reductions --------------------------------------------

static void test_ranged() {
  {
    Build b({0.3, 0.7, 1.4, 0.2}, 4);
    const int d = b.emit(Program::EXP_RANGE, 0, 0, 0, 4, 4);
    check("exp_range", b.done({d, d + 1, d + 2, d + 3}, {1.1, 0.4, 2.0, 0.7}));
  }
  {
    Build b({0.3, 0.7, 1.4, 0.2}, 4);
    const int d = b.emit(Program::LOG_RANGE, 0, 0, 0, 4, 4);
    check("log_range", b.done({d, d + 1, d + 2, d + 3}, {1.1, 0.4, 2.0, 0.7}));
  }
  {
    Build b({0.3, 0.7, 1.4, 0.2}, 4);
    const int d = b.emit(Program::MOVR, 0, 0, 0, 4, 4);
    check("movr", b.done({d, d + 1, d + 2, d + 3}, {1.1, 0.4, 2.0, 0.7}));
  }
}

// Ranged elementwise instructions: every code, every broadcast pattern, in
// place, and with the operands and the output overwritten afterwards.
static void test_elementwise_width() {
  struct Spec {
    Program::Code code;
    int n_in;
  };
  const Spec specs[] = {{Program::ADD, 2},          {Program::SUB, 2},
                        {Program::MUL, 2},          {Program::DIV, 2},
                        {Program::POW, 2},          {Program::FMAX, 2},
                        {Program::FMIN, 2},         {Program::LSE2, 2},
                        {Program::LOG_DIFF_EXP, 2}, {Program::LMULTIPLY, 2},
                        {Program::FMA, 3},          {Program::LOG_MIX, 3},
                        {Program::NEG, 1},          {Program::EXP, 1},
                        {Program::LOG, 1},          {Program::SQRT, 1},
                        {Program::SQUARE, 1},       {Program::INV, 1},
                        {Program::FABS, 1},         {Program::INV_LOGIT, 1},
                        {Program::LOG1M, 1},        {Program::LOG1P_EXP, 1},
                        {Program::TANH, 1}};
  // Three length-4 operand ranges at 0, 4 and 8. Every a exceeds every b,
  // so log_diff_exp stays finite whichever operand broadcasts.
  const std::vector<double> in = {0.72, 0.85, 0.9, 0.93, 0.31, 0.4,
                                  0.55, 0.65, 0.6, 0.35, 0.8,  0.45};
  const std::vector<double> seed = {1.1, 0.4, 2.0, 0.7};
  for (const Spec& s : specs) {
    const std::string name = program_code_spec(s.code).name;
    for (int bcast = 0; bcast < (1 << s.n_in); ++bcast) {
      Build b(in, 12);
      const int d = b.emit_wide(s.code, 0, 4, 8, 0, 4, (uint8_t)bcast);
      check(name + " width bcast=" + std::to_string(bcast),
            b.done({d, d + 1, d + 2, d + 3}, seed));
    }
    {
      Build b(in, 12);
      b.emit_wide_to(s.code, 0, 0, 4, 8, 0, 4, 0);
      check(name + " width in place", b.done({0, 1, 2, 3}, seed));
    }
    if (s.n_in >= 2) {
      Build b(in, 12);
      b.emit_wide_to(s.code, 4, 0, 4, 8, 0, 4, 0);
      check(name + " width in place b", b.done({4, 5, 6, 7}, seed));
    }
    if (s.n_in >= 3) {
      Build b(in, 12);
      b.emit_wide_to(s.code, 8, 0, 4, 8, 0, 4, 0);
      check(name + " width in place c", b.done({8, 9, 10, 11}, seed));
    }
    for (int bcast = 0; bcast < (1 << s.n_in); ++bcast) {
      Build b(in, 12);
      const int d = b.emit_wide(s.code, 0, 4, 8, 0, 4, (uint8_t)bcast);
      const int copy = b.emit(Program::MOVR, d, 0, 0, 4, 4);
      b.emit_to(Program::MOVR, 0, 8, 0, 0, 4);
      b.emit_to(Program::MOVR, 4, 8, 0, 0, 4);
      b.emit_to(Program::MOVR, d, 8, 0, 0, 4);
      check(name + " width overwritten bcast=" + std::to_string(bcast),
            b.done({copy, copy + 1, copy + 2, copy + 3}, seed));
    }
  }
}

// compact_program renumbers `dst` only when the instruction writes something,
// so a zero-length range copy keeps a destination from the old numbering.
static void test_zero_length_output() {
  IslandProg p;
  p.n_regs = 3;
  p.ins = {IslandProg::LiveIn{0, 1}, IslandProg::LiveIn{1, 1}};
  p.out_regs = {2};
  p.code.push_back(Program::Instr{Program::MOVR, 5000, 0, 0, 0, 0});
  p.code.push_back(Program::Instr{Program::MUL, 2, 0, 1, 0, 0});

  expect("zero-length output adjoint generated", gen_adjoint(p));
  bool in_range = true;
  for (const AdjInstr& A : p.adj.code)
    if (A.dst < 0 || A.dst >= p.adj.n_regs) in_range = false;
  expect("zero-length output keeps adjoint registers in range", in_range);

  std::vector<double> out_vals;
  const std::vector<double> got =
      native_adjoints(p, {1.25, 3.5}, {1.0}, &out_vals);
  expect("zero-length output gradient",
         got.size() == 2 && got[0] == 3.5 && got[1] == 1.25);
}

static void test_reductions() {
  {
    Build b({0.3, 0.7, 1.4}, 3);
    const int d = b.emit(Program::SOFTMAX, 0, 0, 0, 3, 3);
    check("softmax3", b.done({d, d + 1, d + 2}, {1.1, -0.4, 2.0}));
  }
  {
    Build b({0.3, 0.7, 1.4, 0.2}, 4);
    const int d = b.emit(Program::LSE_RANGE, 0, 0, 0, 4);
    check("lse_range", b.done({d}, {1.7}));
  }
  {
    Build b({0.3, 0.7, 1.4, 0.2}, 4);
    const int d = b.emit(Program::SOFTMAX, 0, 0, 0, 4, 4);
    check("softmax", b.done({d, d + 1, d + 2, d + 3}, {1.1, -0.4, 2.0, 0.7}));
  }
  {
    // DOT over two halves of one live-in range.
    Build b({0.3, 0.7, 1.4, 0.2}, 4);
    const int d = b.emit(Program::DOT, 0, 2, 0, 2);
    check("dot", b.done({d}, {0.85}));
  }
  {
    Build b({0.3, 1.1});
    const int d = b.emit(Program::LSE2, 0, 1);
    check("lse2", b.done({d}, {1.9}));
  }
  {
    Build b({1.1, 0.3});
    const int d = b.emit(Program::LOG_DIFF_EXP, 0, 1);
    check("log_diff_exp", b.done({d}, {1.9}));
  }
  {
    Build b({1.3, 0.4});
    const int d = b.emit(Program::LMULTIPLY, 0, 1);
    check("lmultiply", b.done({d}, {1.9}));
  }
  // Long enough that Eigen vectorizes the reductions. A short vector hides
  // any disagreement between the double pass's redux over the register file
  // and whatever the var pass reduces.
  {
    std::vector<double> v;
    for (int k = 0; k < 17; ++k) v.push_back(0.21 * k - 1.3 + 0.03 * (k % 5));
    {
      Build b(v, 17);
      const int d = b.emit(Program::LSE_RANGE, 0, 0, 0, 17);
      check("lse_range long", b.done({d}, {1.7}));
    }
    {
      Build b(v, 17);
      const int d = b.emit(Program::SOFTMAX, 0, 0, 0, 17, 17);
      std::vector<int> outs;
      std::vector<double> seeds;
      for (int k = 0; k < 17; ++k) {
        outs.push_back(d + k);
        seeds.push_back(0.7 - 0.11 * k);
      }
      check("softmax long", b.done(outs, seeds));
    }
    {
      std::vector<double> v16(v.begin(), v.begin() + 16);
      Build b(v16, 16);
      const int d = b.emit(Program::DOT, 0, 8, 0, 8);
      check("dot long", b.done({d}, {0.85}));
    }
  }
  {
    Build b({0.4, 0.3, 1.1});
    const int d = b.emit(Program::LOG_MIX, 0, 1, 2);
    check("log_mix", b.done({d}, {1.9}));
  }
  {
    // log_mix takes the other branch when lambda1 < lambda2.
    Build b({0.4, 1.1, 0.3});
    const int d = b.emit(Program::LOG_MIX, 0, 1, 2);
    check("log_mix swapped", b.done({d}, {1.9}));
  }
}

// An instruction whose output range IS its input range. gen_adjoint admits
// this deliberately -- `x = exp(x)` is ordinary and the elementwise rules
// read, clear and accumulate one cell at a time, which is safe when the
// ranges coincide. The reductions have to hold to that too: softmax reads
// every output adjoint to form its contraction, so clearing them in a
// second pass would wipe what the first pass just accumulated.
static void test_in_place_ranges() {
  {
    Build b({0.3, 0.7, 1.4}, 3);
    b.emit_to(Program::SOFTMAX, 0, 0, 0, 0, 3);
    check("in-place softmax3", b.done({0, 1, 2}, {1.1, -0.4, 2.0}));
  }
  const std::vector<double> v{0.3, 0.7, 1.4, 0.2};
  const Program::Code codes[] = {Program::SOFTMAX, Program::EXP_RANGE,
                                 Program::LOG_RANGE, Program::MOVR};
  const char* names[] = {"softmax", "exp_range", "log_range", "movr"};
  for (size_t k = 0; k < 4; ++k) {
    Build b(v, 4);
    b.emit_to(codes[k], 0, 0, 0, 0, 4);  // dst == a: in place
    check(std::string("in-place ") + names[k],
          b.done({0, 1, 2, 3}, {1.1, -0.4, 2.0, 0.7}));
  }
}

// stan-math's fmax/fmin return one of their operands rather than building a
// node, and both go to NaN's own branch: `a > b` is false for any NaN, so
// fmax(x, NaN) returns x and its derivative belongs to x. A local declared
// and not assigned is NaN (mir_prog.hpp), so this is reachable.
static void test_nan_operands() {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  {
    Build b({0.7, nan});
    const int d = b.emit(Program::FMAX, 0, 1);
    check("fmax nan second", b.done({d}, {2.5}));
  }
  {
    Build b({0.7, nan});
    const int d = b.emit(Program::FMIN, 0, 1);
    check("fmin nan second", b.done({d}, {2.5}));
  }
  {
    Build b({nan, 0.7});
    const int d = b.emit(Program::FMAX, 0, 1);
    check("fmax nan first", b.done({d}, {2.5}));
  }
  // fabs poisons its operand's adjoint at NaN rather than leaving it alone,
  // which is what makes a sampler reject the draw instead of accepting a
  // finite gradient computed from nothing.
  {
    Build b({nan});
    const int d = b.emit(Program::FABS, 0);
    check("fabs nan", b.done({d}, {1.3}));
  }
}

// ---- fmax/fmin instantiations ------------------------------------------
// stan-math's three overloads disagree at ties and around NaN: fmax(var,
// var) hands a tie to b, fmax(var, double) hands it to the var, and
// fmax(double, var) hands it to b -- and when the constant side of a mixed
// call wins, the result is a fresh constant and no adjoint flows at all.
// The instruction's len byte carries operand activity (bit 0: a, bit 1: b;
// 0 is the legacy all-var form), set at lowering from the arguments'
// data-only classification, so the forward, the var replay, and the
// generated backward all run the instantiation CmdStan's generated code
// selects. The single-active signature gate found the old unconditional
// ties-to-b rule as a halved fmax(vector, vector) gradient.
static void check_extremum(const std::string& tag, Program::Code code, int law,
                           double x, double y, double want_da, double want_db) {
  const double s = 2.0;
  {
    Build b({x, y});
    const int d = b.emit(code, 0, 1, 0, law);
    if (!check(tag, b.done({d}, {s}))) return;
  }
  Build b({x, y});
  const int d = b.emit(code, 0, 1, 0, law);
  Case c = b.done({d}, {s});
  if (!gen_adjoint(c.p)) {
    ++failures;
    std::printf("FAIL %s: gen_adjoint refused the program\n", tag.c_str());
    return;
  }
  std::vector<double> values;
  const std::vector<double> got = native_adjoints(c.p, c.in, c.seed, &values);
  const double want[2] = {want_da, want_db};
  for (int k = 0; k < 2; ++k) {
    const bool same = got[(size_t)k] == want[k] ||
                      (std::isnan(got[(size_t)k]) && std::isnan(want[k]));
    if (!same) {
      ++failures;
      std::printf("FAIL %s: adj[%d] got %.17g want %.17g\n", tag.c_str(), k,
                  got[(size_t)k], want[k]);
    }
  }
}

static void test_extremum_instantiations() {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double s = 2.0;
  // Ties: b unless only a is active.
  check_extremum("fmax tie var,var", Program::FMAX, 0x3, 0.95, 0.95, 0, s);
  check_extremum("fmax tie legacy", Program::FMAX, 0, 0.95, 0.95, 0, s);
  check_extremum("fmax tie var,data", Program::FMAX, 0x1, 0.95, 0.95, s, 0);
  check_extremum("fmax tie data,var", Program::FMAX, 0x2, 0.95, 0.95, 0, s);
  check_extremum("fmin tie var,var", Program::FMIN, 0x3, 0.95, 0.95, 0, s);
  check_extremum("fmin tie var,data", Program::FMIN, 0x1, 0.95, 0.95, s, 0);
  check_extremum("fmin tie data,var", Program::FMIN, 0x2, 0.95, 0.95, 0, s);
  // A winning constant side carries no adjoint in the mixed overloads.
  check_extremum("fmax const a wins", Program::FMAX, 0x2, 1.0, 0.5, 0, 0);
  check_extremum("fmax const b wins", Program::FMAX, 0x1, 0.5, 1.0, 0, 0);
  check_extremum("fmin const b wins", Program::FMIN, 0x1, 1.0, 0.5, 0, 0);
  check_extremum("fmin const a wins", Program::FMIN, 0x2, 0.5, 1.0, 0, 0);
  check_extremum("fmax var a wins", Program::FMAX, 0x1, 1.0, 0.5, s, 0);
  check_extremum("fmin var b wins", Program::FMIN, 0x2, 1.0, 0.5, 0, s);
  // NaN: only active operands are poisoned, and a NaN data side returns
  // the var while a NaN var side returns a fresh constant.
  check_extremum("fmax nan both var,var", Program::FMAX, 0x3, nan, nan, nan,
                 nan);
  check_extremum("fmax nan both var,data", Program::FMAX, 0x1, nan, nan, nan,
                 0);
  check_extremum("fmax nan both data,var", Program::FMAX, 0x2, nan, nan, 0,
                 nan);
  check_extremum("fmax nan a var,data", Program::FMAX, 0x1, nan, 0.5, 0, 0);
  check_extremum("fmax nan a data,var", Program::FMAX, 0x2, nan, 0.5, 0, s);
  check_extremum("fmax nan b var,data", Program::FMAX, 0x1, 0.5, nan, s, 0);
  check_extremum("fmax nan b data,var", Program::FMAX, 0x2, 0.5, nan, 0, 0);
  check_extremum("fmin nan a var,data", Program::FMIN, 0x1, nan, 0.5, 0, 0);
  check_extremum("fmin nan b data,var", Program::FMIN, 0x2, 0.5, nan, 0, 0);
}

// ---- scalar probability functions -------------------------------------

static void test_density_opcode_lookup() {
  std::vector<int> expected(65536, -1);
#define STANLI_EXPECT_DENSITY_OPCODE(opc, fn, ...) \
  expected[opc] = program_density_id_by_name(#fn);
  STANLI_SCALAR_DENSITY_LIST(STANLI_EXPECT_DENSITY_OPCODE)
  STANLI_SCALAR_CDF_LIST(STANLI_EXPECT_DENSITY_OPCODE)
#undef STANLI_EXPECT_DENSITY_OPCODE
  for (size_t op = 0; op < expected.size(); ++op) {
    if (program_density_id_by_opcode(static_cast<uint16_t>(op)) !=
        expected[op]) {
      ++failures;
      std::printf("FAIL density opcode/name lookup disagreement: %zu\n", op);
    }
  }
}

static void test_densities() {
  // EVERY scalar density/CDF the register machine speaks, discovered from
  // the shared table rather than listed here, so one added to the runtime is
  // covered the day it arrives instead of the day someone remembers this
  // file.
  //
  // Each has its own support, so rather than curate a point per function the
  // loop tries a few tuples and keeps the first one it accepts (a finite
  // value). A function that accepts none of them is a failure,
  // not a skip -- silently testing nothing is the thing to avoid.
  static const double kPoints[][kMaxDensityArgs] = {
      {0.63, 0.4, 1.7, 0.5}, {0.63, 1.4, 2.2, 0.25}, {2.5, 3.0, 1.0, 0.75},
      {0.35, 2.0, 0.8, 0.5}, {1.25, 0.7, 1.3, 0.9},  {0.5, 4.0, 0.25, 0.5},
      {0.63, 1.4, 2.2, 1.1}, {2.5, 3.0, 1.0, 2.0},
  };
  const int n_points = (int)(sizeof(kPoints) / sizeof(kPoints[0]));
  for (int id = 0; id < program_density_count(); ++id) {
    const int arity = program_density_arity(id);
    const std::string name = program_density_name(id);
    bool tested = false;
    for (int pt = 0; pt < n_points && !tested; ++pt) {
      std::vector<double> args(kPoints[pt], kPoints[pt] + arity);
      // stan-math signals an argument outside a density's domain by
      // throwing, not by returning a nonfinite value, so both count as
      // "try the next point".
      bool usable = true;
      try {
        double probe[kMaxDensityArgs] = {0, 0, 0, 0};
        const double v = program_density<double>(id, args.data());
        program_density_partials(id, 0xf, args.data(), probe);
        usable = std::isfinite(v);
        for (int k = 0; k < arity; ++k)
          if (!std::isfinite(probe[k])) usable = false;
      } catch (const std::exception&) {
        usable = false;
      }
      if (!usable) continue;
      Build b(args);
      std::vector<int> argv;
      for (int k = 0; k < arity; ++k) argv.push_back(k);
      const int d = b.emit_density(id, argv);
      check("density " + name, b.done({d}, {1.25}));
      tested = true;
    }
    if (!tested) {
      ++failures;
      std::printf("FAIL density %s: no probe point inside its support\n",
                  name.c_str());
    }
  }
}

// Dropping a data argument's partial must not move the partials that are
// kept. Bitwise, every density, every mask: an argument bound as a double
// takes a different stan-math instantiation, and a reassociated intermediate
// there would show up as a last-bit gradient difference in a model nobody
// would think to attribute to activity.
static void test_density_masked_partials() {
  static const double kPoints[][kMaxDensityArgs] = {
      {0.63, 0.4, 1.7, 0.5}, {0.63, 1.4, 2.2, 0.25}, {2.5, 3.0, 1.0, 0.75},
      {0.35, 2.0, 0.8, 0.5}, {1.25, 0.7, 1.3, 0.9},  {0.5, 4.0, 0.25, 0.5},
  };
  const int n_points = (int)(sizeof(kPoints) / sizeof(kPoints[0]));
  for (int id = 0; id < program_density_count(); ++id) {
    const int arity = program_density_arity(id);
    const std::string name = program_density_name(id);
    const unsigned all = (1u << arity) - 1u;
    bool tested = false;
    for (int pt = 0; pt < n_points && !tested; ++pt) {
      const double* args = kPoints[pt];
      double full[kMaxDensityArgs] = {0, 0, 0, 0};
      try {
        if (!std::isfinite(program_density<double>(id, args))) continue;
        if (!program_density_partials(id, all, args, full)) continue;
      } catch (const std::exception&) {
        continue;
      }
      bool finite = true;
      for (int k = 0; k < arity; ++k)
        if (!std::isfinite(full[k])) finite = false;
      if (!finite) continue;
      tested = true;
      for (unsigned mask = 1; mask <= all; ++mask) {
        double part[kMaxDensityArgs] = {-1, -1, -1, -1};
        const bool built = program_density_partials(id, mask, args, part);
        expect((name + " mask connected").c_str(), built);
        for (int k = 0; k < arity; ++k) {
          const bool want = (mask >> k) & 1u;
          const std::string what = name + " mask " + std::to_string(mask) +
                                   " arg " + std::to_string(k);
          if (want && part[k] != full[k]) {
            ++failures;
            std::printf("FAIL %s: got %.17g want %.17g\n", what.c_str(),
                        part[k], full[k]);
          }
          if (!want && part[k] != -1.0) {
            ++failures;
            std::printf("FAIL %s: masked-off partial written\n", what.c_str());
          }
        }
      }
    }
    if (!tested) {
      ++failures;
      std::printf("FAIL density %s: no masked probe point\n", name.c_str());
    }
  }
}

// Stan Math can return a constant support value before constructing its
// partials propagator. The register-program API promises to fill every
// partial, so it must write zeros rather than leave the caller's old values.
static void test_density_early_return_partials() {
  const int id = program_density_id_by_name("inv_gamma_lpdf");
  expect("inv_gamma density id", id >= 0);
  const double args[3] = {-1.0, 2.0, 3.0};
  expect("inv_gamma early value", program_density<double>(id, args) ==
                                      -std::numeric_limits<double>::infinity());
  double partials[3] = {4.0, 5.0, 6.0};
  expect("inv_gamma early disconnected",
         !program_density_partials(id, 0xf, args, partials));
  for (double partial : partials)
    expect("inv_gamma early partial", partial == 0.0);

  // The var replay has no edge from an early-return literal to its inputs.
  // An infinite upstream adjoint must therefore be skipped, not multiplied
  // by a stored zero partial.
  Build b({-1.0, 2.0, 3.0});
  const int density = b.emit_density(id, {0, 1, 2});
  const int squared = b.emit(Program::SQUARE, density);
  check("inv_gamma disconnected", b.done({squared}, {1.0}));

  // A built zero partial stays connected. Native reverse must retain the
  // same indeterminate inf * 0 adjoint as the var replay.
  Build connected({1.0, 2.0, 3.0});
  const int connected_density = connected.emit_density(id, {0, 1, 2});
  const int infinity = connected.konst(std::numeric_limits<double>::infinity());
  const int scaled = connected.emit(Program::MUL, connected_density, infinity);
  check("inv_gamma connected zero partial", connected.done({scaled}, {1.0}));

  // Restoring the thread-local sink on exceptions is part of making the
  // shared recorder compositional: one rejected evaluation must not leave a
  // dangling pointer for the next density call.
  const double bad_domain[3] = {1.0, -2.0, 3.0};
  bool threw = false;
  try {
    program_density_partials(id, 0xf, bad_domain, partials);
  } catch (const std::domain_error&) {
    threw = true;
  }
  expect("inv_gamma invalid alpha throws", threw);
  expect("density exception restores sink", active_sink() == nullptr);
}

// ---- a composite region ------------------------------------------------

// The shape the carver actually sees: an unrolled recurrence, each step
// reading the previous state, adding a density term, and writing the state
// back in place.
static void test_recurrence() {
  const int kNormal = program_density_id_by_name("normal_lpdf");
  Build b({0.35, -0.2, 0.9});  // state, mu, sigma
  int st = 0;
  for (int t = 0; t < 6; ++t) {
    const int y = b.konst(0.3 * t - 0.5);
    const int e = b.emit_density(kNormal, {y, 1, 2});
    const int s = b.emit(Program::ADD, st, e);
    const int u = b.emit(Program::TANH, s);
    b.emit_to(Program::MOV, 0, u);  // state overwritten in place
    st = 0;
  }
  check("recurrence", b.done({st}, {1.0}));
}

// Two gradients at the same point must agree: the island work hit exactly
// this failure (live-in and live-out registers double-counting, off by
// exactly 1.0), and it only shows up on the second call.
static void test_two_gradients() {
  Build bb({0.35, -0.2, 0.9});
  const int m = bb.emit(Program::MUL, 0, 1);
  const int e = bb.emit(Program::EXP, m);
  bb.emit_to(Program::ADD, 0, e, 2);
  Case c = bb.done({0}, {1.0});
  expect("two-grad gen", gen_adjoint(c.p));
  std::vector<double> v1, v2;
  const std::vector<double> a1 = native_adjoints(c.p, c.in, c.seed, &v1);
  const std::vector<double> a2 = native_adjoints(c.p, c.in, c.seed, &v2);
  for (size_t k = 0; k < a1.size(); ++k)
    expect("two gradients agree", a1[k] == a2[k]);
}

static std::vector<double> native_gradient(Case c, bool* generated) {
  *generated = gen_adjoint(c.p);
  if (!*generated) return {};
  std::vector<double> values;
  return native_adjoints(c.p, c.in, c.seed, &values);
}

static bool throws_out_of_range(const Program& p, std::vector<double> reg,
                                std::string* what) {
  try {
    run_program(p, reg.data());
  } catch (const std::out_of_range& e) {
    *what = e.what();
    return true;
  }
  return false;
}

static void test_dyn_index() {
  const int kNormal = program_density_id_by_name("normal_lpdf");
  const std::vector<double> theta{0.35, -0.2, 0.9, 1.4, 0.6};
  for (int idx = 1; idx <= 4; ++idx) {
    const std::string tag = " idx " + std::to_string(idx);
    Build b(theta, 5);
    const int i = b.konst(idx);
    const int d = b.emit(Program::DYN_INDEX, 0, i, 0, 4);
    const int sq = b.emit(Program::SQUARE, d);
    Case c = b.done({sq}, {1.3});
    check("dyn index" + tag, c);
    bool generated = false;
    const std::vector<double> got = native_gradient(c, &generated);
    expect(("dyn index generated" + tag).c_str(), generated);
    if (got.size() != theta.size()) continue;
    stan::math::nested_rev_autodiff nested;
    std::vector<stan::math::var> x(theta.begin(), theta.end());
    stan::math::var lp = stan::math::square(x[(size_t)idx - 1]) * 1.3;
    lp.grad();
    for (size_t k = 0; k < theta.size(); ++k)
      expect(("dyn index matches autodiff" + tag).c_str(),
             ulps(got[k], x[k].adj()) <= 2);
  }

  for (int idx = 1; idx <= 3; ++idx) {
    Build b({0.2, 0.7, -0.4, 1.1, 0.5, 0.9, -0.3}, 7);
    const int i = b.konst(idx);
    const int d = b.emit(Program::DYN_INDEX, 0, i, 2, 3);
    const int e = b.emit(Program::MUL, d, d);
    const int f = b.emit(Program::DYN_INDEX, 0, i, 2, 3);
    const int r = b.emit(Program::ADD, e, f);
    check("dyn index offset run idx " + std::to_string(idx),
          b.done({r}, {0.8}));
  }

  {
    Build b({0.35, -0.2, 0.9, 1.4, 0.6}, 5);
    const int y = b.konst(0.25);
    const int i = b.konst(3);
    const int d = b.emit(Program::DYN_INDEX, 0, i, 0, 4);
    const int lp = b.emit_density(kNormal, {y, d, 4});
    check("dyn index feeds density", b.done({lp}, {1.0}));
  }

  {
    Build b({0.35, -0.2, 0.9, 1.4}, 4);
    const int i = b.konst(2);
    b.emit_to(Program::DYN_INDEX, 1, 0, i, 0, 4);
    const int r = b.emit(Program::MUL, 1, 3);
    check("dyn index destination inside run", b.done({r, 1}, {0.6, -0.9}));
  }

  {
    Build b({0.35, -0.2, 0.9, 1.4}, 4);
    const int i = b.konst(2);
    const int first = b.emit(Program::DYN_INDEX, 0, i, 0, 4);
    b.p.code.push_back(
        Program::Instr{Program::CONST, i, (int)b.p.pool.size(), 0, 0, 1});
    b.p.pool.push_back(4.0);
    const int second = b.emit(Program::DYN_INDEX, 0, i, 0, 4);
    const int r = b.emit(Program::MUL, first, second);
    check("dyn index overwritten index register", b.done({r}, {1.0}));
  }

  for (double gate : {1.0, 0.0}) {
    Build b({gate, 0.35, -0.2, 0.9}, 4);
    const int one = b.konst(1.0);
    const int pick = b.alloc();
    b.emit_to(Program::JZ, 4, 0);
    b.p.code.push_back(
        Program::Instr{Program::CONST, pick, (int)b.p.pool.size(), 0, 0, 1});
    b.p.pool.push_back(2.0);
    b.emit_to(Program::JMP, 5, 0);
    b.emit_to(Program::MOV, pick, one);
    const int d = b.emit(Program::DYN_INDEX, 1, pick, 0, 3);
    const int r = b.emit(Program::SQUARE, d);
    check("dyn index runtime selected gate " + std::to_string(gate),
          b.done({r}, {1.0}));
  }

  {
    Program p;
    p.n_regs = 6;
    p.pool = {0.0};
    p.code = {{Program::DYN_INDEX, 5, 0, 4, 0, 4}};
    p.out_regs = {5};
    std::string what;
    for (double bad :
         {0.0, 5.0, -1.0, 1.5, std::numeric_limits<double>::quiet_NaN(),
          std::numeric_limits<double>::infinity()}) {
      expect("dyn index out of range throws",
             throws_out_of_range(p, {1, 2, 3, 4, bad, 0}, &what));
      expect("dyn index out of range message",
             what == "register-program index out of range");
    }
    std::vector<double> ok{1, 2, 3, 4, 4, 0};
    run_program(p, ok.data());
    expect("dyn index last element", ok[5] == 4.0);
  }

  {
    IslandProg p;
    p.n_regs = 4;
    p.ins = {IslandProg::LiveIn{0, 3}};
    p.pool = {0.0};
    p.code = {{Program::CONST, 3, 0},
              {Program::DYN_INDEX, 3, 0, 3, 0, 3},
              {Program::JMP, 1, 0}};
    p.out_regs = {3};
    expect("dyn index in a loop keeps the replay", !gen_adjoint(p));
  }
}

// ---- fuzz ---------------------------------------------------------------

// Random programs over the opcodes the carver emits most, checked against
// the replay. The hand-written cases above each isolate one rule; this is
// what covers their INTERACTIONS -- a register written twice, then read as
// part of a range, then aliased onto by a copy. `Mb_model` disagreed at
// 1e-14 on nothing more exotic than CONST/MOV/MOVR/ADD/MUL, which is a
// combination no single-opcode case was ever going to produce.
struct Rng {
  uint64_t s;
  uint64_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
  }
  int pick(int n) { return (int)(next() % (uint64_t)n); }
  double real() { return 0.25 + (double)(next() % 1000) / 400.0; }
};

static void test_fuzz() {
  for (int trial = 0; trial < 400; ++trial) {
    Rng rng{(uint64_t)(trial * 2654435761u + 12345)};
    const int n_in = 1 + rng.pick(3);
    std::vector<double> ins;
    for (int k = 0; k < n_in; ++k) ins.push_back(rng.real());
    Build b(ins);
    // Registers known to hold a value: reading anything else would be
    // reading an uninitialized register, which no front end emits.
    std::vector<int> live;
    for (int k = 0; k < n_in; ++k) live.push_back(k);
    const int n_instr = 4 + rng.pick(20);
    for (int t = 0; t < n_instr; ++t) {
      const int form = rng.pick(6);
      const int a = live[(size_t)rng.pick((int)live.size())];
      const int c = live[(size_t)rng.pick((int)live.size())];
      // Half the writes go to a fresh register, half overwrite a live one,
      // which is what exercises the checkpoints and the copy aliasing.
      const bool fresh = rng.pick(2) == 0;
      int d;
      if (fresh) {
        d = b.alloc();
      } else {
        d = live[(size_t)rng.pick((int)live.size())];
      }
      switch (form) {
        case 0: {
          const double v = rng.real();
          b.p.code.push_back(
              Program::Instr{Program::CONST, d, (int)b.p.pool.size(), 0, 0, 1});
          b.p.pool.push_back(v);
          break;
        }
        case 1:
          b.emit_to(Program::MOV, d, a);
          break;
        case 2:
          b.emit_to(Program::ADD, d, a, c);
          break;
        case 3:
          b.emit_to(Program::SUB, d, a, c);
          break;
        case 4:
          b.emit_to(Program::MUL, d, a, c);
          break;
        default:
          b.emit_to(Program::TANH, d, a);
          break;
      }
      if (std::find(live.begin(), live.end(), d) == live.end())
        live.push_back(d);
    }
    const int n_out = 1 + rng.pick(3);
    std::vector<int> outs;
    std::vector<double> seeds;
    for (int k = 0; k < n_out; ++k) {
      outs.push_back(live[(size_t)rng.pick((int)live.size())]);
      seeds.push_back(0.3 + 0.4 * k);
    }
    Case c = b.done(outs, seeds);
    const IslandProg before = c.p;
    // Two ulp: enough for the copy-sharing reassociation above, far too
    // little to hide a wrong rule (those miss by a factor, not a bit).
    if (!check("fuzz " + std::to_string(trial), std::move(c), 2)) dump(before);
  }
}

// The same idea over RANGES, which is where the bugs actually were: an
// in-place softmax cleared the adjoints it had just accumulated, and no
// scalar program can express that. Ranges, reductions, in-place writes and
// single-element pokes into a live range, against the replay.
static void test_fuzz_ranges() {
  for (int trial = 0; trial < 300; ++trial) {
    Rng rng{(uint64_t)(trial * 40503u + 7919)};
    const int W = 2 + rng.pick(4);
    std::vector<double> ins;
    for (int k = 0; k < W; ++k) ins.push_back(rng.real());
    Build b(ins, W);
    std::vector<int> ranges{0};  // starts of W-wide live ranges
    std::vector<int> scalars;    // registers holding one value
    const int n_instr = 3 + rng.pick(8);
    for (int t = 0; t < n_instr; ++t) {
      const int src = ranges[(size_t)rng.pick((int)ranges.size())];
      // Half the range writes go somewhere fresh, half in place.
      const bool fresh = rng.pick(2) == 0;
      const int dst = fresh ? b.alloc(W) : src;
      switch (rng.pick(6)) {
        case 0:
          b.emit_to(Program::MOVR, dst, src, 0, 0, W);
          break;
        case 1:
          b.emit_to(Program::EXP_RANGE, dst, src, 0, 0, W);
          break;
        case 2:
          b.emit_to(Program::SOFTMAX, dst, src, 0, 0, W);
          break;
        case 3: {
          // A reduction: its output is a scalar, not a range.
          const int r = b.alloc();
          b.emit_to(rng.pick(2) ? Program::LSE_RANGE : Program::DOT, r, src,
                    ranges[(size_t)rng.pick((int)ranges.size())], 0, W);
          scalars.push_back(r);
          continue;
        }
        case 4: {
          // Poke one element of a live range, the SET_INDEX shape.
          if (scalars.empty()) continue;
          const int e = scalars[(size_t)rng.pick((int)scalars.size())];
          b.emit_to(Program::MOV, src + rng.pick(W), e);
          continue;
        }
        default: {
          // Read one element out and transform it.
          const int r = b.alloc();
          b.emit_to(Program::TANH, r, src + rng.pick(W));
          scalars.push_back(r);
          continue;
        }
      }
      if (std::find(ranges.begin(), ranges.end(), dst) == ranges.end())
        ranges.push_back(dst);
    }
    std::vector<int> outs;
    std::vector<double> seeds;
    const int base = ranges[(size_t)rng.pick((int)ranges.size())];
    for (int k = 0; k < W; ++k) {
      outs.push_back(base + k);
      seeds.push_back(0.9 - 0.23 * k);
    }
    for (int r : scalars)
      if (rng.pick(3) == 0) {
        outs.push_back(r);
        seeds.push_back(0.31);
      }
    Case c = b.done(outs, seeds);
    const IslandProg before = c.p;
    if (!check("fuzz range " + std::to_string(trial), std::move(c), 16))
      dump(before);
  }
}

struct NativeMath {
  Program::Code code;
  uint16_t opcode;
  const char* name;
};

static const NativeMath kNativeMath[] = {
    {Program::ERFC, OP_ERFC, "erfc"},
    {Program::LOG1P, OP_LOG1P, "log1p"},
    {Program::LOG1M_EXP, OP_LOG1M_EXP, "log1m_exp"},
    {Program::INV_SQUARE, OP_INV_SQUARE, "inv_square"},
};

static bool same_bits(double a, double b) {
  if (std::isnan(a) && std::isnan(b)) return true;
  return std::memcmp(&a, &b, sizeof a) == 0;
}

static std::vector<double> native_math_grid() {
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double denorm = std::numeric_limits<double>::denorm_min();
  const double tiny = std::numeric_limits<double>::min();
  return {0.0,
          -0.0,
          denorm,
          -denorm,
          tiny,
          -tiny,
          1e-10,
          -1e-10,
          1e-300,
          0.37,
          -0.37,
          1.0,
          -1.0,
          std::nextafter(-1.0, 0.0),
          std::nextafter(-1.0, -2.0),
          -1.5,
          2.0,
          -2.0,
          10.0,
          -10.0,
          26.5,
          -26.5,
          38.0,
          -38.0,
          700.0,
          -700.0,
          1e5,
          -1e5,
          1e154,
          1e300,
          -1e300,
          nan,
          inf,
          -inf};
}

static Case native_math_case(const NativeMath& m, double x, double seed) {
  Build b({x});
  const int d = b.emit(m.code, 0);
  return b.done({d}, {seed});
}

static Case call_math_case(const NativeMath& m, double x, double seed) {
  Case c;
  c.p.n_regs = 2;
  c.p.ins = {IslandProg::LiveIn{0, 1}};
  c.p.out_regs = {1};
  Program::Call call;
  call.opcode = m.opcode;
  call.n_in = 1;
  call.in[0] = 0;
  call.in_len[0] = 1;
  call.out = 1;
  call.out_len = 1;
  expect("native math CALL binds", bind_call(call));
  c.p.calls.push_back(call);
  c.p.code = {Program::Instr{Program::CALL, 0, 0, 0, 0, 0}};
  c.in = {x};
  c.seed = {seed};
  return c;
}

static std::string forward_error(const Case& c) {
  std::vector<double> val((size_t)c.p.n_regs, 0.0);
  val[0] = c.in[0];
  try {
    run_program(static_cast<const Program&>(c.p), val.data());
  } catch (const std::exception& e) {
    return std::string(typeid(e).name()) + ": " + e.what();
  }
  return "";
}

static void test_native_math_matches_call() {
  const double seeds[] = {1.3, 0.0, -0.7,
                          std::numeric_limits<double>::infinity()};
  for (const NativeMath& m : kNativeMath) {
    for (const double x : native_math_grid()) {
      for (const double seed : seeds) {
        Case want = call_math_case(m, x, seed);
        Case got = native_math_case(m, x, seed);
        const std::string label = std::string(m.name) +
                                  " x=" + std::to_string(x) +
                                  " seed=" + std::to_string(seed);
        const std::string want_error = forward_error(want);
        const std::string got_error = forward_error(got);
        if (want_error != got_error) {
          ++failures;
          std::printf("FAIL native %s: forward error CALL '%s' native '%s'\n",
                      label.c_str(), want_error.c_str(), got_error.c_str());
          continue;
        }
        if (!want_error.empty()) continue;
        if (!gen_adjoint(want.p) || !gen_adjoint(got.p)) {
          ++failures;
          std::printf("FAIL native %s: gen_adjoint refused\n", label.c_str());
          continue;
        }
        std::vector<double> want_v, got_v;
        const auto want_adj =
            native_adjoints(want.p, want.in, want.seed, &want_v);
        const auto got_adj = native_adjoints(got.p, got.in, got.seed, &got_v);
        if (!same_bits(want_v[0], got_v[0])) {
          ++failures;
          std::printf("FAIL native %s: value CALL %.17g native %.17g\n",
                      label.c_str(), want_v[0], got_v[0]);
        }
        if (!same_bits(want_adj[0], got_adj[0])) {
          ++failures;
          std::printf("FAIL native %s: adjoint CALL %.17g native %.17g\n",
                      label.c_str(), want_adj[0], got_adj[0]);
        }
        stan::math::var vx = x;
        std::vector<stan::math::var> reg((size_t)got.p.n_regs);
        reg[0] = vx;
        try {
          run_program(static_cast<const Program&>(got.p), reg);
          if (!same_bits(reg[1].val(), want_v[0])) {
            ++failures;
            std::printf("FAIL native %s: var value %.17g CALL %.17g\n",
                        label.c_str(), reg[1].val(), want_v[0]);
          }
        } catch (const std::exception& e) {
          ++failures;
          std::printf("FAIL native %s: var forward threw %s\n", label.c_str(),
                      e.what());
        }
      }
    }
  }
}

static void test_native_math_replay() {
  const double points[] = {0.37, 1.9, 0.02};
  for (const NativeMath& m : kNativeMath)
    for (const double x : points) {
      Build b({x});
      const int d = b.emit(m.code, 0);
      check(std::string("native ") + m.name, b.done({d}, {1.3}), 2);
    }
}

static void test_call_overlap_refusal() {
  {
    IslandProg p;
    p.n_regs = 4;
    p.ins = {IslandProg::LiveIn{0, 2}};
    p.out_regs = {0, 1};
    Program::Call c;
    c.opcode = OP_EXPV;
    c.n_in = 1;
    c.in[0] = 0;
    c.in_len[0] = 2;
    c.out = 0;
    c.out_len = 2;
    p.calls.push_back(c);
    p.code.push_back(Program::Instr{Program::CALL, 0, 0, 0, 0, 0});
    expect("CALL out overlapping in is refused by gen_adjoint",
           !gen_adjoint(p));
  }
  {
    IslandProg p;
    p.n_regs = 6;
    p.ins = {IslandProg::LiveIn{0, 2}};
    p.out_regs = {2, 3};
    Program::Call c;
    c.opcode = OP_EXPV;
    c.n_in = 1;
    c.in[0] = 0;
    c.in_len[0] = 2;
    c.out = 2;
    c.out_len = 2;
    c.scratch = 1;
    c.scratch_len = 2;
    p.calls.push_back(c);
    p.code.push_back(Program::Instr{Program::CALL, 0, 0, 0, 0, 0});
    expect("CALL scratch overlapping in is refused by gen_adjoint",
           !gen_adjoint(p));
  }
}

// COR-01 regression: a >64-reg branching island where Arm A defines a shared
// register with CONST (whose first-write adjoint clear is elided by
// gen_adjoint) and Arm B defines it with an active op must zero the adjoint
// register file on every invocation rather than leaking Arm A's adjoint into
// Arm B on the next evaluation.
static void test_large_branching_island_repeated_eval() {
  using namespace stanli;
  auto prog = std::make_shared<IslandProg>();
  // Registers: 0 = cond, 1 = x, 2..69 = padding temporaries (>64 adj regs),
  // 70 = merged register (CONST in Arm A, MUL in Arm B), 71 = out.
  prog->n_regs = 72;
  prog->pool = {1.0, 2.0};
  prog->ins = {IslandProg::LiveIn{0, 1, 0, 0, true},
               IslandProg::LiveIn{1, 1, 1, 0, true}};
  prog->out_regs = {71};
  // Pad >64 active registers so p.adj.n_regs > 64.
  for (int r = 2; r < 70; ++r)
    prog->code.push_back(
        Program::Instr{Program::ADD, r, r == 2 ? 1 : r - 1, 1});
  const int jz_pc = (int)prog->code.size();
  prog->code.push_back(Program::Instr{Program::JZ, 0, 0, 0});  // patched below
  // Arm A (cond != 0): r70 = CONST(1.0) -- first syntactic write to r70.
  prog->code.push_back(Program::Instr{Program::CONST, 70, 0, 0});
  const int jmp_pc = (int)prog->code.size();
  prog->code.push_back(Program::Instr{Program::JMP, 0, 0, 0});  // patched below
  // Arm B (cond == 0): r70 = x * x
  const int arm_b = (int)prog->code.size();
  prog->code.push_back(Program::Instr{Program::MUL, 70, 1, 1});
  const int merge = (int)prog->code.size();
  // out = r70 + r69 (depends on both r70 and the padded chain)
  prog->code.push_back(Program::Instr{Program::ADD, 71, 70, 69});
  prog->code[(size_t)jz_pc].dst = arm_b;
  prog->code[(size_t)jmp_pc].dst = merge;

  expect("large branching island gen_adjoint succeeds", gen_adjoint(*prog));
  prog->native_adj = true;
  expect("large branching island has >64 adj regs", prog->adj.n_regs > 64);

  Graph g;
  const int s_cond = g.add_slot(1, true);
  const int s_x = g.add_slot(1, true);
  const int s_out = g.add_slot(1, false);
  Op op;
  op.opcode = OP_ISLAND;
  op.n_in = 2;
  op.in[0] = s_cond;
  op.in[1] = s_x;
  op.out = s_out;
  op.udata = prog.get();
  g.ops.push_back(op);
  g.result_slot = s_out;

  Executor ex(g);
  const double x = 1.75;
  double grad[2];
  // Call 1: Arm A (cond = 1) -> out = 1.0 + 69*x, d/dx = 69.0
  ex.params_data()[0] = 1.0;
  ex.params_data()[1] = x;
  double v1 = ex.gradient(grad);
  expect("large branching island call 1 value",
         std::abs(v1 - (1.0 + 69.0 * x)) < 1e-12);
  expect("large branching island call 1 grad",
         std::abs(grad[1] - 69.0) < 1e-12);
  // Call 2: Arm B (cond = 0) -> out = x*x + 69*x, d/dx = 2*x + 69.0
  // Stale adj[70] = 1.0 from Call 1 would corrupt d/dx to 4*x + 69.0.
  ex.params_data()[0] = 0.0;
  ex.params_data()[1] = x;
  double v2 = ex.gradient(grad);
  expect("large branching island call 2 value",
         std::abs(v2 - (x * x + 69.0 * x)) < 1e-12);
  expect("large branching island call 2 grad (no stale adj)",
         std::abs(grad[1] - (2.0 * x + 69.0)) < 1e-12);
  // Call 3: Arm A again, Call 4: Arm B again
  ex.params_data()[0] = 1.0;
  ex.params_data()[1] = x;
  (void)ex.gradient(grad);
  ex.params_data()[0] = 0.0;
  ex.params_data()[1] = x;
  (void)ex.gradient(grad);
  expect("large branching island call 4 grad (no stale adj)",
         std::abs(grad[1] - (2.0 * x + 69.0)) < 1e-12);
}

static void test_empty_live_ins_standalone_program() {
  // Standalone IslandProg without p.ins must treat all registers conservatively
  // active (preserving adjoints for straight-line programs and refusing loops).
  {
    IslandProg p;
    p.n_regs = 3;
    p.code.push_back(Program::Instr{Program::MUL, 2, 0, 1, 0, 0});
    p.out_regs = {2};
    expect("empty live-ins straight-line gen_adjoint", gen_adjoint(p));
    std::vector<double> val = {2.5, -3.25, 0.0};
    run_program(p, val.data());
    std::vector<double> adj((size_t)p.adj.n_regs, 0.0);
    adj[(size_t)p.adj.adj_reg[2]] = 1.0;
    run_adjoint(p, p.adj, val.data(), adj.data());
    expect("empty live-ins da exact",
           ulps(adj[(size_t)p.adj.adj_reg[0]], -3.25) == 0);
    expect("empty live-ins db exact",
           ulps(adj[(size_t)p.adj.adj_reg[1]], 2.5) == 0);
  }
  {
    IslandProg p;
    p.n_regs = 3;
    p.pool = {1.0, 3.0};
    p.code.push_back(Program::Instr{Program::CONST, 0, 0, 0, 0, 0});
    p.code.push_back(Program::Instr{Program::CONST, 1, 1, 0, 0, 0});
    p.code.push_back(Program::Instr{Program::LT, 2, 0, 1, 0, 0});
    p.code.push_back(Program::Instr{Program::JZ, 6, 2, 0, 0, 0});
    p.code.push_back(Program::Instr{Program::IADD, 0, 0, 0, 0, 0});
    p.code.push_back(Program::Instr{Program::JMP, 2, 0, 0, 0, 0});
    p.out_regs = {0};
    expect("empty live-ins loop refused", !gen_adjoint(p));
  }
}

// ---- Program::RUN (fuse_program_runs) ---------------------------------
//
// A run is an execution form of the canonical code, so the bar is the same
// bits as the program without it: every value register, every adjoint cell
// and every live-in gradient, signed zeros and NaN payloads included. The
// canonical code still matches the replay through `check`.

struct NativeFiles {
  std::vector<double> val, adj;
  std::string error;
  bool threw = false;
};

// The forward and adjoint files as island_bwd_native leaves them. The value
// file starts at a sentinel, so a lane that did not run shows.
static NativeFiles native_files(const IslandProg& p,
                                const std::vector<double>& in,
                                const std::vector<double>& seed) {
  NativeFiles f;
  f.val.assign((size_t)p.n_regs, 42.0);
  size_t off = 0;
  for (const auto& li : p.ins)
    for (int i = 0; i < li.len; ++i) f.val[(size_t)(li.reg + i)] = in[off++];
  try {
    run_program(static_cast<const Program&>(p), f.val.data());
  } catch (const std::exception& e) {
    f.threw = true;
    f.error = std::string(typeid(e).name()) + ": " + e.what();
    return f;
  }
  f.adj.assign((size_t)p.adj.n_regs, 0.0);
  const auto& map = p.adj.adj_reg;
  for (size_t m = p.out_regs.size(); m-- > 0;)
    f.adj[(size_t)map[(size_t)p.out_regs[m]]] += seed[m];
  run_adjoint(p, p.adj, f.val.data(), f.adj.data());
  return f;
}

static IslandProg without_runs(IslandProg p) {
  p.fast.clear();
  p.adj.fast.clear();
  return p;
}

static bool same_files(const std::vector<double>& a,
                       const std::vector<double>& b) {
  return a.size() == b.size() &&
         (a.empty() ||
          std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}

// The shortest run that fuse_program_runs forms (kMinProgramRun in
// program.cpp).
constexpr int kRunMin = 8;
struct RunCounts {
  int fwd = 0, adj = 0, fwd_lanes = 0, adj_lanes = 0;
  int fwd_local = 0, adj_local = 0;
};

// Count the headers, and check the structural promises: a header names a
// listed opcode and the lanes behind it are that opcode, no forward lane
// after the first is a jump target, and no adjoint run crosses a segment.
static RunCounts count_runs(const std::string& name, const IslandProg& p) {
  RunCounts r;
  std::vector<char> target(p.code.size() + 1, 0);
  for (const auto& I : p.code) {
    expect("canonical code has no RUN", I.code != Program::RUN);
    if (I.code == Program::JZ || I.code == Program::JMP)
      target[(size_t)I.dst] = 1;
  }
  expect("fast is empty or as long as code",
         p.fast.empty() || p.fast.size() == p.code.size());
  for (size_t h = 0; h < p.fast.size(); ++h) {
    if (p.fast[h].code != Program::RUN) continue;
    const auto& H = p.fast[h];
    ++r.fwd;
    r.fwd_lanes += H.c;
    if (H.bcast & kRunLocalDstA) ++r.fwd_local;
    bool ok = H.c >= kRunMin && h + (size_t)H.c <= p.code.size();
    for (int k = 0; ok && k < H.c; ++k) {
      ok = p.code[h + k].code == static_cast<Program::Code>(H.sub);
      if (k > 0) ok = ok && !target[h + k];
    }
    if (!ok) {
      ++failures;
      std::printf("FAIL %s: forward run at %zu is malformed\n", name.c_str(),
                  h);
    }
  }
  expect("adjoint fast is empty or as long as its code",
         p.adj.fast.empty() || p.adj.fast.size() == p.adj.code.size());
  for (size_t h = 0; h < p.adj.fast.size(); ++h) {
    if (p.adj.fast[h].code != Program::RUN) continue;
    const auto& H = p.adj.fast[h];
    ++r.adj;
    r.adj_lanes += H.c;
    if (H.bcast & (kRunLocalDst | kRunLocalA | kRunLocalB)) ++r.adj_local;
    bool ok = H.c >= kRunMin && h + (size_t)H.c <= p.adj.code.size();
    for (int k = 0; ok && k < H.c; ++k)
      ok = p.adj.code[h + k].code == static_cast<Program::Code>(H.sub);
    for (const auto& seg : p.adj.segments)
      if ((int)h < seg.begin && seg.begin < (int)h + H.c) ok = false;
    for (const auto& seg : p.adj.segments)
      if ((int)h < seg.end && seg.end < (int)h + H.c) ok = false;
    if (!ok) {
      ++failures;
      std::printf("FAIL %s: adjoint run at %zu is malformed\n", name.c_str(),
                  h);
    }
  }
  return r;
}

// The generated program with its runs against itself without them, bitwise,
// and the canonical program against the replay through `check`.
static RunCounts check_runs(const std::string& name, const Case& c,
                            int64_t replay_tol = 0) {
  check(name, c, replay_tol);
  Case g = c;
  if (!gen_adjoint(g.p)) {
    ++failures;
    std::printf("FAIL %s: gen_adjoint refused\n", name.c_str());
    return {};
  }
  const RunCounts r = count_runs(name, g.p);
  const NativeFiles with = native_files(g.p, g.in, g.seed);
  const NativeFiles plain = native_files(without_runs(g.p), g.in, g.seed);
  if (with.threw != plain.threw || with.error != plain.error ||
      !same_files(with.val, plain.val) || !same_files(with.adj, plain.adj)) {
    ++failures;
    std::printf("FAIL %s: runs change the files (threw %d/%d)\n", name.c_str(),
                (int)with.threw, (int)plain.threw);
  }
  return r;
}

static const Program::Code kRunBinary[] = {Program::ADD, Program::SUB,
                                           Program::MUL, Program::DIV};
static const Program::Code kRunUnary[] = {
    Program::NEG,
#define STANLI_TEST_RUN_UNARY(code, fn, reads, pullback) Program::code,
    STANLI_PROGRAM_UNARY_LIST(STANLI_TEST_RUN_UNARY)
#undef STANLI_TEST_RUN_UNARY
};

// An argument inside every listed unary's domain.
static double run_arg(Program::Code code, int k, int n) {
  const double x = 0.1 + 0.8 * (double)k / (double)n;
  return code == Program::LOG1M_EXP ? -x : x;
}

// Every listed opcode, with each operand advancing or held at one register,
// at widths on both sides of the four-lane minimum.
static void test_runs_elementwise() {
  for (int n : {kRunMin - 1, kRunMin, kRunMin + 1, 12, 33}) {
    const bool want = n >= kRunMin;
    for (Program::Code code : kRunBinary)
      for (int shape = 0; shape < 3; ++shape) {
        // x in [0, n), y in [n, 2n), s at 2n.
        std::vector<double> ins;
        for (int k = 0; k < n; ++k) ins.push_back(run_arg(code, k, n));
        for (int k = 0; k < n; ++k) ins.push_back(1.1 + 0.7 * k / n);
        ins.push_back(0.7);
        Build b(ins);
        const int s = 2 * n;
        const int d = b.alloc(n);
        std::vector<int> outs;
        std::vector<double> seeds;
        for (int k = 0; k < n; ++k) {
          const int a = shape == 2 ? s : k;
          const int bb = shape == 1 ? s : n + k;
          b.emit_to(code, d + k, a, bb);
          outs.push_back(d + k);
          seeds.push_back(0.5 + 0.25 * k);
        }
        const std::string name =
            std::string("runs ") + program_code_spec(code).name + " shape " +
            std::to_string(shape) + " n " + std::to_string(n);
        const RunCounts r = check_runs(name, b.done(outs, seeds));
        expect((name + ": forward run formed iff n >= kRunMin").c_str(),
               r.fwd == (want ? 1 : 0) && r.fwd_lanes == (want ? n : 0));
        expect((name + ": adjoint run formed iff n >= kRunMin").c_str(),
               r.adj == (want ? 1 : 0) && r.adj_lanes == (want ? n : 0));
        // A broadcast operand that no lane writes lives in a local.
        if (want && shape != 0)
          expect((name + ": broadcast adjoint is local").c_str(),
                 r.adj_local == 1);
      }
    for (Program::Code code : kRunUnary)
      for (int shape = 0; shape < 2; ++shape) {
        std::vector<double> ins;
        for (int k = 0; k < n; ++k) ins.push_back(run_arg(code, k, n));
        Build b(ins);
        const int d = b.alloc(n);
        std::vector<int> outs;
        std::vector<double> seeds;
        for (int k = 0; k < n; ++k) {
          b.emit_to(code, d + k, shape == 1 ? 0 : k);
          outs.push_back(d + k);
          seeds.push_back(-0.5 + 0.25 * k);
        }
        const std::string name =
            std::string("runs ") + program_code_spec(code).name + " shape " +
            std::to_string(shape) + " n " + std::to_string(n);
        const RunCounts r = check_runs(name, b.done(outs, seeds));
        expect((name + ": forward run formed iff n >= kRunMin").c_str(),
               r.fwd == (want ? 1 : 0));
        expect((name + ": adjoint run formed iff n >= kRunMin").c_str(),
               r.adj == (want ? 1 : 0));
      }
  }
}

// The `sum` shape: a copy, then an in-place chain. Its adjoint clears and
// re-adds the accumulator in every lane (`0.0 + t`), and the local form has
// to keep that step for a seed of -0.0.
static void test_runs_inplace_chain() {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (Program::Code code : {Program::ADD, Program::MUL, Program::SUB})
    for (double seed : {1.5, -0.0, 0.0, nan, -2.0}) {
      std::vector<double> ins;
      for (int k = 0; k < 12; ++k) ins.push_back(0.4 + 0.1 * k);
      ins[3] = -0.0;
      Build b(ins);
      const int acc = b.emit(Program::MOV, 0);
      for (int k = 1; k < 12; ++k) b.emit_to(code, acc, acc, k);
      char tag[64];
      std::snprintf(tag, sizeof tag, "runs chain %s seed %g",
                    program_code_spec(code).name, seed);
      const RunCounts r = check_runs(tag, b.done({acc}, {seed}));
      // MUL keeps its operands for the adjoint, so gen_adjoint saves the
      // accumulator before every overwrite, and those saves end the run.
      if (code != Program::MUL)
        expect((std::string(tag) + ": forward chain is one local run").c_str(),
               r.fwd == 1 && r.fwd_lanes == 11 && r.fwd_local == 1);
      expect((std::string(tag) + ": adjoint chain is one run").c_str(),
             r.adj == 1 && r.adj_lanes == 11);
      if (code == Program::ADD)
        expect((std::string(tag) + ": in-place ADD adjoint is local").c_str(),
               r.adj_local == 1);
    }
}

// Operands that share cells: the local forms must refuse them.
static void test_runs_shared_operand() {
  const int n = 8;
  std::vector<double> ins;
  for (int k = 0; k < n; ++k) ins.push_back(0.3 + 0.1 * k);
  ins.push_back(0.9);  // s
  {
    // x[i] * x[i]: both operands are one cell per lane.
    Build b(ins);
    const int d = b.alloc(n);
    std::vector<int> outs;
    for (int k = 0; k < n; ++k) {
      b.emit_to(Program::MUL, d + k, k, k);
      outs.push_back(d + k);
    }
    const RunCounts r =
        check_runs("runs x*x", b.done(outs, std::vector<double>(n, 1.25)));
    expect("runs x*x formed", r.fwd == 1 && r.adj == 1);
    expect("runs x*x has no local", r.adj_local == 0);
  }
  {
    // x[i] * x[5]: the broadcast operand is also a lane of the other one.
    Build b(ins);
    const int d = b.alloc(n);
    std::vector<int> outs;
    for (int k = 0; k < n; ++k) {
      b.emit_to(Program::MUL, d + k, k, 5);
      outs.push_back(d + k);
    }
    const RunCounts r =
        check_runs("runs x*x5", b.done(outs, std::vector<double>(n, 0.75)));
    expect("runs x*x5 formed", r.fwd == 1 && r.adj == 1);
    expect("runs x*x5 takes the reference loop", r.adj_local == 0);
  }
  {
    // x[i] * s, s active and read by every lane.
    Build b(ins);
    const int d = b.alloc(n);
    std::vector<int> outs;
    for (int k = 0; k < n; ++k) {
      b.emit_to(Program::MUL, d + k, k, n);
      outs.push_back(d + k);
    }
    const RunCounts r =
        check_runs("runs x*s", b.done(outs, std::vector<double>(n, 0.75)));
    expect("runs x*s local", r.adj == 1 && r.adj_local == 1);
  }
  {
    // Overlapping source and destination: x[k+1] = x[k] * s, ascending,
    // so every lane reads the previous lane's result.
    Build b(ins);
    for (int k = 0; k + 1 < n; ++k) b.emit_to(Program::MUL, k + 1, k, n);
    check_runs("runs overlapping", b.done({n - 1, 3}, {1.0, 0.5}));
  }
  {
    // A scalar written by a lane and read as the broadcast operand of a
    // later lane: d[k] = d[k] + x[k] would not show it, so use dst = s.
    Build b(ins);
    for (int k = 0; k < n; ++k) b.emit_to(Program::ADD, n, k, n);
    const RunCounts r =
        check_runs("runs dst is the broadcast operand", b.done({n}, {1.0}));
    expect("runs dst==b is not dst==a", r.fwd_local == 0);
  }
}

// Runs inside both arms of an `if`, and a jump into the middle of what would
// be one run.
static void test_runs_branches() {
  const int n = kRunMin + 2;
  std::vector<double> ins{1.0};
  for (int k = 0; k < n; ++k) ins.push_back(0.3 + 0.1 * k);
  ins.push_back(0.8);
  const int s = n + 1;
  for (double cond : {1.0, 0.0}) {
    Build b(ins);
    const int d = b.alloc(n);
    // 0: JZ -> else; then: n MUL; JMP end; else: n ADD; end.
    b.emit_to(Program::JZ, 2 + n, 0);
    for (int k = 0; k < n; ++k) b.emit_to(Program::MUL, d + k, 1 + k, s);
    b.emit_to(Program::JMP, 2 + 2 * n, 0);
    for (int k = 0; k < n; ++k) b.emit_to(Program::ADD, d + k, 1 + k, s);
    std::vector<int> outs;
    for (int k = 0; k < n; ++k) outs.push_back(d + k);
    Case c = b.done(outs, std::vector<double>(n, 0.5));
    c.in[0] = cond;
    const RunCounts r = check_runs("runs in both arms", c);
    expect("runs in both arms: forward", r.fwd == 2);
    expect("runs in both arms: adjoint", r.adj == 2);
  }
  for (double cond : {1.0, 0.0}) {
    // JZ lands on lane 2 of 10: lanes 0-1 cannot join lanes 2-9.
    const int m = kRunMin + 2;
    std::vector<double> in2{1.0};
    for (int k = 0; k < m; ++k) in2.push_back(0.3 + 0.1 * k);
    in2.push_back(0.8);
    Build b(in2);
    const int d = b.alloc(m);
    b.emit_to(Program::JZ, 3, 0);
    for (int k = 0; k < m; ++k) b.emit_to(Program::SUB, d + k, 1 + k, m + 1);
    std::vector<int> outs;
    for (int k = 2; k < m; ++k) outs.push_back(d + k);
    Case c = b.done(outs, std::vector<double>(m - 2, 1.5));
    c.in[0] = cond;
    const RunCounts r = check_runs("runs split by a jump target", c);
    expect("runs split by a jump target: one forward run of m - 2",
           r.fwd == 1 && r.fwd_lanes == m - 2);
  }
}

// Lanes whose operands differ in activity. gen_adjoint drops the adjoint
// code of a register that no active live-in reaches, so the backward of an
// elementwise stretch can skip some lanes or keep only one operand's update
// in them. Runs must still give the files that the instructions give one at
// a time, and the active inputs' adjoints must match the var replay.
static void test_runs_lane_activity() {
  const int n = 12;
  // 0: every odd lane's a is data. 1: the upper half's a is data.
  // 2: every b is data. 3: a and b alternate between data and parameter.
  // 4: both operands of every third lane are data, so that lane has no
  // adjoint code at all.
  for (int pattern = 0; pattern < 5; ++pattern) {
    for (Program::Code code : kRunBinary) {
      const std::string name = "runs lane activity " +
                               std::string(program_code_spec(code).name) +
                               " pattern " + std::to_string(pattern);
      std::vector<double> ins;
      for (int k = 0; k < 2 * n; ++k) ins.push_back(0.4 + 0.05 * k);
      Build b(ins);
      const int d = b.alloc(n);
      for (int k = 0; k < n; ++k) b.emit_to(code, d + k, k, n + k);
      std::vector<int> outs;
      for (int k = 0; k < n; ++k) outs.push_back(d + k);
      Case c = b.done(outs, std::vector<double>(n, 0.75));
      std::vector<char> active(2 * n, 1);
      for (int k = 0; k < n; ++k) {
        if ((pattern == 0 && k % 2) || (pattern == 1 && k >= n / 2) ||
            (pattern == 3 && k % 2 == 0))
          active[(size_t)k] = 0;
        if (pattern == 2 || (pattern == 3 && k % 2))
          active[(size_t)(n + k)] = 0;
        if (pattern == 4 && k % 3 == 0)
          active[(size_t)k] = active[(size_t)(n + k)] = 0;
      }
      for (size_t k = 0; k < active.size(); ++k)
        c.p.ins[k].active = active[k] != 0;
      const IslandProg orig = c.p;
      if (!gen_adjoint(c.p)) {
        ++failures;
        std::printf("FAIL %s: gen_adjoint refused\n", name.c_str());
        continue;
      }
      const RunCounts r = count_runs(name, c.p);
      // Activity does not change the forward. The backward forms one run
      // over every lane when each lane keeps an active operand, and none
      // when every third lane drops out.
      expect((name + ": one forward run").c_str(),
             r.fwd == 1 && r.fwd_lanes == n);
      expect((name + ": adjoint runs").c_str(),
             pattern == 4 ? r.adj == 0 : r.adj == 1 && r.adj_lanes == n);
      const NativeFiles with = native_files(c.p, c.in, c.seed);
      const NativeFiles plain = native_files(without_runs(c.p), c.in, c.seed);
      expect((name + ": runs keep the files").c_str(),
             !with.threw && !plain.threw && same_files(with.val, plain.val) &&
                 same_files(with.adj, plain.adj));
      std::vector<double> want_v, got_v;
      const std::vector<double> want =
          replay_adjoints(orig, c.in, c.seed, &want_v);
      const std::vector<double> got =
          native_adjoints(c.p, c.in, c.seed, &got_v);
      bool same = want_v.size() == got_v.size() && same_files(want_v, got_v);
      for (size_t k = 0; k < active.size(); ++k)
        if (active[k]) same &= ulps(want[k], got[k]) == 0;
      expect((name + ": active adjoints match the replay").c_str(), same);
    }
  }
}

// A lane that throws: the same exception, and every earlier lane's write.
static void test_runs_reject_lane() {
  const int n = 12;
  std::vector<double> ins;
  for (int k = 0; k < n; ++k) ins.push_back(0.1 * (k + 1));
  ins[7] = -1.5;
  ins[9] = -2.0;
  Build b(ins);
  const int d = b.alloc(n);
  std::vector<int> outs;
  for (int k = 0; k < n; ++k) {
    b.emit_to(Program::LOG1P, d + k, k);
    outs.push_back(d + k);
  }
  Case c = b.done(outs, std::vector<double>(n, 1.0));
  expect("reject lane: generated", gen_adjoint(c.p));
  const RunCounts r = count_runs("reject lane", c.p);
  expect("reject lane: a run formed", r.fwd == 1 && r.fwd_lanes == n);
  const NativeFiles with = native_files(c.p, c.in, c.seed);
  const NativeFiles plain = native_files(without_runs(c.p), c.in, c.seed);
  expect("reject lane: both throw", with.threw && plain.threw);
  expect("reject lane: same exception", with.error == plain.error);
  expect("reject lane: same registers", same_files(with.val, plain.val));
  for (int k = 0; k < 7; ++k)
    expect("reject lane: earlier lanes written",
           with.val[(size_t)(d + k)] == std::log1p(c.in[(size_t)k]));
  for (int k = 7; k < n; ++k)
    expect("reject lane: later lanes untouched",
           with.val[(size_t)(d + k)] == 42.0);
}

// Operands overwritten later, so the adjoint reads checkpoint registers.
static void test_runs_checkpoints() {
  const int n = 8;
  std::vector<double> ins;
  for (int k = 0; k < n; ++k) ins.push_back(0.3 + 0.1 * k);
  ins.push_back(0.7);
  Build b(ins);
  const int d = b.alloc(n);
  for (int k = 0; k < n; ++k) b.emit_to(Program::MUL, d + k, k, n);
  for (int k = 0; k < n; ++k) b.emit_to(Program::TANH, k, d + k);
  for (int k = 0; k < n; ++k) b.emit_to(Program::MUL, k, k, d + k);
  std::vector<int> outs;
  for (int k = 0; k < n; ++k) outs.push_back(k);
  Case c = b.done(outs, std::vector<double>(n, 0.5));
  const RunCounts r = check_runs("runs over checkpoints", c);
  // The checkpoint saves that gen_adjoint puts before each overwrite end
  // the later forward runs; the first MUL run and the adjoint runs remain.
  expect("runs over checkpoints: forward run", r.fwd >= 1);
  expect("runs over checkpoints: adjoint runs", r.adj >= 1);
  Case g = c;
  gen_adjoint(g.p);
  bool checkpointed = false;
  for (const auto& A : g.p.adj.code)
    if (A.code == Program::MUL && A.va != A.a) checkpointed = true;
  expect("runs over checkpoints: an adjoint reads a checkpoint", checkpointed);
}

// Random programs made of lane-structured blocks: contiguous ranges and
// scalars, fresh destinations and in-place updates.
static void test_fuzz_runs() {
  const Program::Code ops[] = {
      Program::ADD,  Program::SUB,       Program::MUL,  Program::NEG,
      Program::TANH, Program::INV_LOGIT, Program::ERFC, Program::SQUARE};
  int formed = 0;
  for (int trial = 0; trial < 300; ++trial) {
    Rng rng{(uint64_t)(trial * 7919u + 104729)};
    const int W = 3 + rng.pick(7);
    std::vector<double> ins;
    for (int k = 0; k < W + 2; ++k) ins.push_back(rng.real() - 1.0);
    Build b(ins);
    // Live ranges of width W, and live scalars.
    std::vector<int> ranges{0};
    std::vector<int> scalars{W, W + 1};
    const int blocks = 2 + rng.pick(5);
    for (int t = 0; t < blocks; ++t) {
      const Program::Code code = ops[rng.pick(8)];
      const bool binary =
          code == Program::ADD || code == Program::SUB || code == Program::MUL;
      const int ra = ranges[(size_t)rng.pick((int)ranges.size())];
      const int rb = ranges[(size_t)rng.pick((int)ranges.size())];
      const int sa = scalars[(size_t)rng.pick((int)scalars.size())];
      const int sb = scalars[(size_t)rng.pick((int)scalars.size())];
      const int form = rng.pick(4);
      if (form == 3 && binary) {
        // An in-place chain into a scalar.
        const int acc = sa;
        for (int k = 0; k < W; ++k) b.emit_to(code, acc, acc, rb + k);
        continue;
      }
      const bool fresh = rng.pick(2) == 0;
      const int d = fresh ? b.alloc(W) : ra;
      for (int k = 0; k < W; ++k) {
        const int a = form == 1 ? sa : ra + k;
        const int bb = form == 2 ? sb : rb + k;
        b.emit_to(code, d + k, a, binary ? bb : 0);
      }
      if (fresh) ranges.push_back(d);
    }
    std::vector<int> outs;
    std::vector<double> seeds;
    const int r = ranges.back();
    for (int k = 0; k < W; ++k) {
      outs.push_back(r + k);
      seeds.push_back(0.3 + 0.1 * k);
    }
    outs.push_back(scalars[0]);
    seeds.push_back(-0.0);
    const RunCounts rc = check_runs("fuzz runs " + std::to_string(trial),
                                    b.done(outs, seeds), 2);
    formed += rc.fwd + rc.adj;
  }
  expect("fuzz runs formed some runs", formed > 100);
}

int main() {
  test_empty_live_ins_standalone_program();
  test_large_branching_island_repeated_eval();
  test_native_math_matches_call();
  test_call_overlap_refusal();
  test_native_math_replay();
  test_inactive_call_replay();
  test_private_adjoint_clears();
  test_acyclic_branches();
  test_call_binding_refusal();
  test_call_cached_forward_reverse_aliasing();
  test_call_primal_read_contract();
  test_binary_ops();
  test_integer_ops();
  test_integer_mod_div();
  test_fma();
  test_unary_ops();
  test_overwrite_needs_checkpoint();
  test_self_write();
  test_live_copy_both_read();
  test_constant_fill_adjoint();
  test_copy_then_modify_chain();
  test_compact_adjoint_ranges();
  test_forwarded_repeated_destination();
  test_forwarded_saveout_last_write();
  test_saveout_later_write_refuses_forwarding();
  test_forwarded_ranged_producers();
  test_ranged_saveout_partial_later_write_refuses();
  test_accumulate_into_one_register();
  test_ranged();
  test_elementwise_width();
  test_zero_length_output();
  test_in_place_ranges();
  test_nan_operands();
  test_extremum_instantiations();
  test_reductions();
  test_density_opcode_lookup();
  test_densities();
  test_density_masked_partials();
  test_density_early_return_partials();
  test_recurrence();
  test_two_gradients();
  test_dyn_index();
  test_fuzz();
  test_fuzz_ranges();
  test_runs_elementwise();
  test_runs_inplace_chain();
  test_runs_shared_operand();
  test_runs_branches();
  test_runs_reject_lane();
  test_runs_lane_activity();
  test_runs_checkpoints();
  test_fuzz_runs();
  if (failures) {
    std::printf("%d failures\n", failures);
    return 1;
  }
  std::printf("test_adjoint: all passed\n");
  return 0;
}
