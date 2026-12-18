// Compile-time microbenchmark: Stan-like log-density functions of about
// 100, 500 and 2000 instructions, and a chain of 5000 guards sharing one
// failure block (5000 predecessors), timed per phase (IR build, verify,
// optimize, register allocation, emission) for every target. Encoding
// needs no particular host, so every target is measured everywhere.
//
//   bench_veclift [--quick]   (--quick: a few repetitions, for ctest)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "veclift/codegen.hpp"
#include "veclift/ir.hpp"

using namespace veclift;

namespace {

double now_us() {
  return (double)std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
             .count() /
         1000.0;
}

double log_helper(double x) { return std::log(x); }
double exp_helper(double x) { return std::exp(x); }

// lp(theta, data, n, grad): parameter transforms through helper calls,
// a vector loop over the data with fma accumulators, a scalar tail.
// `size` scales the loop body and the parameter count.
void stanlike(Function& fn, int lanes, int size) {
  const Sig sig{Type::F64, {Type::I64, Type::I64, Type::I64, Type::I64}};
  Builder b(fn, lanes, sig);
  const Sig s1{Type::F64, {Type::F64}};
  Value theta = b.arg(0), data = b.arg(1), n = b.arg(2), grad = b.arg(3);
  const int np = 2 + size / 12;
  std::vector<Value> p, sp;
  Value lp = b.cf64(0.0);
  for (int i = 0; i < np; ++i) {
    Value u = b.load(Type::F64, theta, 8 * i);
    Value x = i % 3 == 0 ? b.call((const void*)&exp_helper, s1, {u})
                         : u;           // lower bound 0
    if (i % 3 == 0) lp = b.add(lp, u);  // log Jacobian
    p.push_back(x);
    sp.push_back(b.splat(x));
  }
  Block loop = b.block({Type::I64, Type::F64V, Type::F64V}),
        done = b.block({Type::F64V, Type::F64V});
  Value z = b.splat(b.cf64(0.0));
  b.br(loop, {b.ci64(0), z, z});
  b.set_block(loop);
  Value i = b.param(loop, 0), acc = b.param(loop, 1), acc2 = b.param(loop, 2);
  Value y = b.load_idx(Type::F64V, data, i, 3);
  Value mu = sp[0];
  const int body = std::max(2, size / 3);
  for (int k = 0; k < body; ++k) {
    Value xk = b.load_idx(Type::F64V,
                          b.add(data, b.ci64(8 * (k % 7 + 1) * 1024)), i, 3);
    switch (k % 4) {
      case 0:
        mu = b.fma(xk, sp[(size_t)(k % np)], mu);
        break;
      case 1:
        mu = b.add(mu, b.mul(xk, sp[(size_t)((k + 1) % np)]));
        break;
      case 2:
        mu = b.sub(mu, b.mul(b.abs(xk), sp[(size_t)((k + 2) % np)]));
        break;
      default:
        mu = b.vselect(b.cmp(Cond::Lt, xk, mu),
                       b.fma(xk, mu, sp[(size_t)(k % np)]), mu);
        break;
    }
  }
  Value r = b.sub(y, mu);
  Value acc_n = b.fma(r, r, acc);  // squared residuals
  Value acc2_n = b.add(acc2, b.mul(r, sp[(size_t)(np - 1)]));
  Value i2 = b.add(i, b.ci64(lanes));
  b.br_cond(b.cmp(Cond::Lt, i2, n), loop, {i2, acc_n, acc2_n}, done,
            {acc_n, acc2_n});
  b.set_block(done);
  Value ss = b.hadd(b.param(done, 0)), g = b.hadd(b.param(done, 1));
  Value sigma = p[(size_t)(np - 1)];
  lp = b.sub(lp, b.div(ss, b.mul(b.cf64(2.0), b.mul(sigma, sigma))));
  lp = b.sub(lp, b.mul(b.i64_to_f64(n),
                       b.call((const void*)&log_helper, s1, {sigma})));
  for (int k = 0; k < np; ++k) {
    Value gk = b.mul(g, p[(size_t)k]);
    if (k % 2) gk = b.select(b.cmp(Cond::Gt, gk, b.cf64(0.0)), gk, b.neg(gk));
    b.store(gk, grad, 8 * k);
  }
  b.ret(lp);
}

// lp(theta, data, n, grad): `size` guarded accumulation steps; every guard
// branches to one shared failure block, as a log density's reject path.
void guards(Function& fn, int lanes, int size) {
  const Sig sig{Type::F64, {Type::I64, Type::I64, Type::I64, Type::I64}};
  Builder b(fn, lanes, sig);
  Value theta = b.arg(0);
  Block fail = b.block({Type::F64, Type::I64});
  b.set_cold(fail);
  Value lp = b.cf64(0.0);
  for (int i = 0; i < size; ++i) {
    Value x = b.load(Type::F64, theta, 8 * (i % 32));
    lp = b.fma(x, x, lp);
    Block next = b.block();
    b.br_cond(b.cmp(Cond::Ord, lp, lp), next, {}, fail, {lp, b.ci64(i)});
    b.set_block(next);
  }
  b.ret(lp);
  b.set_block(fail);
  b.ret(b.add(b.param(fail, 0), b.i64_to_f64(b.param(fail, 1))));
}

size_t count_insts(const Function& fn) {
  size_t c = 0;
  for (const BlockData& bd : fn.blocks) c += bd.insts.size() + bd.params.size();
  return c;
}

}  // namespace

int main(int argc, char** argv) {
  const bool quick = argc > 1 && std::strcmp(argv[1], "--quick") == 0;
  struct Size {
    const char* name;
    int size;
    void (*gen)(Function&, int, int);
  };
  const Size sizes[] = {{"~100", 60, stanlike},
                        {"~500", 330, stanlike},
                        {"~2000", 1350, stanlike},
                        {"5000 guards", 5000, guards}};
  // Tiers without FMA or rounding instructions call host C helpers for
  // those ops, so they compile only for the host's own instruction set and
  // calling convention (the other convention's helpers exist only in GCC
  // and Clang builds).
  std::vector<Target> targets = {Target::a64_neon(Abi::AAPCS64),
                                 Target::x64_avx2(Abi::SysV)};
  if (Target::host().isa == Isa::X64) {
    targets.push_back(Target::x64_sse2(Target::host().abi));
    targets.push_back(Target::x64_sse41(Target::host().abi));
  }
  std::printf("%-16s %6s %8s %8s %8s %8s %8s %8s %8s %7s\n", "target", "insts",
              "build", "verify", "opt", "regalloc", "emit", "total", "us/inst",
              "bytes");
  int bad = 0;
  for (const Target& t : targets)
    for (const Size& s : sizes) {
      const int reps = quick           ? 3
                       : s.size > 2000 ? 20
                       : s.size > 1000 ? 60
                       : s.size > 300  ? 200
                                       : 1000;
      std::vector<double> build, ver, opt, ra, emit;
      size_t insts = 0, bytes = 0;
      for (int r = 0; r < reps; ++r) {
        const double t0 = now_us();
        Function fn;
        s.gen(fn, t.lanes, s.size);
        const double t1 = now_us();
        insts = count_insts(fn);
        Code code;
        std::string err;
        CompileTimes ct;
        if (!compile(fn, t, code, &err, CompileOptions(), &ct)) {
          std::printf("%s: compile failed: %s\n", t.name(), err.c_str());
          ++bad;
          break;
        }
        bytes = code.bytes.size();
        build.push_back(t1 - t0);
        ver.push_back(ct.verify);
        opt.push_back(ct.opt);
        ra.push_back(ct.regalloc);
        emit.push_back(ct.emit);
      }
      if (build.empty()) continue;
      auto med = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
      };
      const double mb = med(build), mv = med(ver), mo = med(opt), mr = med(ra),
                   me = med(emit);
      const double tot = mb + mv + mo + mr + me;
      std::printf("%-16s %6zu %8.1f %8.1f %8.1f %8.1f %8.1f %8.1f %8.3f %7zu\n",
                  t.name(), insts, mb, mv, mo, mr, me, tot, tot / (double)insts,
                  bytes);
    }
  std::printf("(median microseconds per phase%s)\n",
              quick ? "; --quick: 3 repetitions" : "");
  return bad ? 1 : 0;
}
