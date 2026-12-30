// Feature-quota randomized dynamic-IR fuzzer (Phase 1).
// Checks four oracles on every generated program:
//   1. Central finite differences at step h and h/2
//   2. Single-sweep (joint=true) vs multi-sweep (2 sweeps, distinct seeds)
//   3. Unoptimized vs optimized (run_passes + post-pass verify_module)
//   4. Scratch poisoning compatibility (STANLI_POISON_SCRATCH=1)
#include "dyn_test_support.hpp"
#include <stanli/stanlir_jit_runner.hpp>
#include <cstring>

#include <stanli/poison_scratch.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace stanli::ir;
using stanli_dyn_test::EvidenceReporter;

struct Quotas {
  int dyn_alloc = 0;
  int dyn_view = 0;
  int dyn_load = 0;
  int dyn_store = 0;
  int dyn_gather = 0;
  int dyn_scatter_add = 0;
  int dyn_scatter_assign = 0;
  int if_ops = 0;
  int for_ops = 0;
  int kernels = 0;
};

struct BuiltProgram {
  Module m;
  uint32_t fn = 0;
  std::vector<double> x;
  bool uses_kernel = false;
  bool uses_if = false;
  bool uses_for = false;
};

BuiltProgram build_random_program(std::mt19937_64& rng, Quotas& q, int idx) {
  BuiltProgram bp;
  Builder b(bp.m);
  bp.fn = b.begin_function(FunctionRole::LogProb);

  const int n_params = 4 + static_cast<int>(rng() % 3);  // 4..6 scalar params
  std::vector<ValueId> p;
  for (int i = 0; i < n_params; ++i) p.push_back(b.param(Type::scalar()));
  std::uniform_real_distribution<double> udist(-1.2, 1.2);
  for (int i = 0; i < n_params; ++i) bp.x.push_back(udist(rng));

  const int base_n = 3 + static_cast<int>(rng() % 4);  // 3..6
  ValueId cur;
  const int init_choice = static_cast<int>(rng() % 3);
  if (init_choice == 0) {
    cur = b.dyn_alloc({b.constant_i32(base_n)}, Elem::F64, DynInitKind::Zero);
    ++q.dyn_alloc;
  } else {
    cur = b.dyn_alloc({b.constant_i32(base_n)}, Elem::F64,
                      DynInitKind::ScalarFill, p[0]);
    ++q.dyn_alloc;
  }

  // Seed a few distinct slots from parameters.
  for (int k = 0; k < std::min(base_n, n_params); ++k) {
    cur = b.dyn_store(cur, {b.constant_i32(k)}, p[static_cast<size_t>(k)]);
    ++q.dyn_store;
  }

  const int steps = 3 + static_cast<int>(rng() % 4);
  for (int s = 0; s < steps; ++s) {
    const int op = static_cast<int>(rng() % 7);
    const ValueId pa = p[static_cast<size_t>(rng() % p.size())];
    const ValueId pb = p[static_cast<size_t>(rng() % p.size())];
    if (op == 0) {
      const int pos = static_cast<int>(rng() % base_n);
      const ValueId oldv = b.dyn_load(cur, {b.constant_i32(pos)});
      const ValueId nv =
          b.binary(BinaryOp::Add, b.binary(BinaryOp::Mul, oldv, pa), pb);
      cur = b.dyn_store(cur, {b.constant_i32(pos)}, nv);
      ++q.dyn_load;
      ++q.dyn_store;
    } else if (op == 1) {
      // Conservative view + load + add back to cur (exercises borrow check).
      const int len = 1 + static_cast<int>(rng() % base_n);
      const int off = static_cast<int>(rng() % (base_n - len + 1));
      const ValueId vw =
          b.dyn_view(cur, b.constant_i32(off), b.constant_i32(len));
      const ValueId lv = b.dyn_load(vw, {b.constant_i32(0)});
      cur = b.dyn_store(cur, {b.constant_i32(off)},
                        b.binary(BinaryOp::Add, lv, pa));
      ++q.dyn_view;
      ++q.dyn_load;
      ++q.dyn_store;
    } else if (op == 2) {
      // Gather with possible duplicates (0-based).
      std::vector<int32_t> idxs;
      const int k = 1 + static_cast<int>(rng() % 4);
      for (int j = 0; j < k; ++j)
        idxs.push_back(static_cast<int32_t>(rng() % base_n));
      const ValueId g = b.dyn_gather(cur, b.constant_ivec(idxs));
      const ValueId gv = b.dyn_load(g, {b.constant_i32(0)});
      cur = b.dyn_store(cur, {b.constant_i32(idxs[0])},
                        b.binary(BinaryOp::Add, gv, pb));
      ++q.dyn_gather;
      ++q.dyn_load;
      ++q.dyn_store;
    } else if (op == 3) {
      // ScatterAdd with duplicate indices.
      const int k = 2 + static_cast<int>(rng() % 3);
      std::vector<int32_t> idxs;
      for (int j = 0; j < k; ++j)
        idxs.push_back(static_cast<int32_t>(rng() % base_n));
      const ValueId vals = b.dyn_alloc({b.constant_i32(k)}, Elem::F64,
                                       DynInitKind::ScalarFill, pa);
      cur = b.dyn_scatter_add(cur, b.constant_ivec(idxs), vals);
      ++q.dyn_alloc;
      ++q.dyn_scatter_add;
    } else if (op == 4) {
      // ScatterAssign (LWW) with duplicate indices.
      const int k = 2 + static_cast<int>(rng() % 3);
      std::vector<int32_t> idxs;
      for (int j = 0; j < k; ++j)
        idxs.push_back(static_cast<int32_t>(rng() % base_n));
      ValueId vals = b.dyn_alloc({b.constant_i32(k)}, Elem::F64,
                                 DynInitKind::ScalarFill, pb);
      vals = b.dyn_store(vals, {b.constant_i32(k - 1)}, pa);
      cur = b.dyn_scatter_assign(cur, b.constant_ivec(idxs), vals);
      ++q.dyn_alloc;
      ++q.dyn_store;
      ++q.dyn_scatter_assign;
    } else if (op == 5) {
      // Conditional branch updating a dynamic container.
      const bool take_then = (idx % 2) == 0;
      const ValueId cond =
          b.cmp(CmpOp::Gt, take_then ? b.constant(1.0) : b.constant(-1.0),
                b.constant(0.0));
      const std::vector<ValueId> res = b.if_else(
          cond,
          [&]() {
            const ValueId v = b.dyn_load(cur, {b.constant_i32(0)});
            return std::vector<ValueId>{b.dyn_store(
                cur, {b.constant_i32(0)}, b.binary(BinaryOp::Add, v, pa))};
          },
          [&]() {
            const ValueId v = b.dyn_load(cur, {b.constant_i32(1)});
            return std::vector<ValueId>{b.dyn_store(
                cur, {b.constant_i32(1)}, b.binary(BinaryOp::Sub, v, pb))};
          });
      cur = res[0];
      ++q.if_ops;
      ++q.dyn_load;
      ++q.dyn_store;
      bp.uses_if = true;
    } else {
      // Short For loop carrying dynamic container.
      const int trips = 2 + static_cast<int>(rng() % 3);
      const std::vector<ValueId> res =
          b.for_loop(b.constant_i32(0), b.constant_i32(trips - 1), {cur},
                     [&](ValueId i, const std::vector<ValueId>& c) {
                       const ValueId j =
                           b.binary(BinaryOp::IMod, i, b.constant_i32(base_n));
                       const ValueId v = b.dyn_load(c[0], {j});
                       return std::vector<ValueId>{b.dyn_store(
                           c[0], {j}, b.binary(BinaryOp::Add, v, pa))};
                     });
      cur = res[0];
      ++q.for_ops;
      ++q.dyn_load;
      ++q.dyn_store;
      bp.uses_for = true;
    }
  }

  // Always exercise at least one dynamic kernel on even/mod-3 programs.
  ValueId out_lp = b.constant(0.0);
  if (idx % 3 == 0) {
    KernelSite sum_site;
    if (bind_kernel_site(stanli::OP_SUM_VEC, 0, {base_n}, 1, {}, nullptr,
                         &sum_site)) {
      const uint32_t sid = b.add_site(sum_site);
      out_lp = b.call_kernel(sid, {cur}, {Type::scalar()})[0];
      ++q.kernels;
      bp.uses_kernel = true;
    }
  } else if (idx % 3 == 1) {
    KernelSite lse_site;
    if (bind_kernel_site(stanli::OP_LOG_SUM_EXP, 0, {base_n}, 1, {}, nullptr,
                         &lse_site)) {
      const uint32_t sid = b.add_site(lse_site);
      out_lp = b.call_kernel(sid, {cur}, {Type::scalar()})[0];
      ++q.kernels;
      bp.uses_kernel = true;
    }
  } else {
    KernelSite dot_site;
    if (bind_kernel_site(stanli::OP_DOT, 0, {base_n, base_n}, 1, {}, nullptr,
                         &dot_site)) {
      const uint32_t sid = b.add_site(dot_site);
      out_lp = b.call_kernel(sid, {cur, cur}, {Type::scalar()})[0];
      ++q.kernels;
      bp.uses_kernel = true;
    }
  }
  // Combine with weighted loads to break symmetry across indices.
  for (int k = 0; k < base_n; ++k) {
    const double w = 0.25 * static_cast<double>(k + 1);
    out_lp =
        b.binary(BinaryOp::Add, out_lp,
                 b.binary(BinaryOp::Mul, b.dyn_load(cur, {b.constant_i32(k)}),
                          b.constant(w)));
  }
  b.target_add(out_lp);
  return bp;
}

}  // namespace

int main() {
  EvidenceReporter rep;
  rep.begin_case("p1.fuzzer.randomized_4oracle", "interp-fuzz");

  std::mt19937_64 rng(0x5EEDBEEF12345678ULL);
  Quotas q;
  constexpr int kPrograms = 60;
  for (int i = 0; i < kPrograms; ++i) {
    const std::string tag = "fuzz#" + std::to_string(i);
    BuiltProgram bp_unopt = build_random_program(rng, q, i);
    BuiltProgram bp_opt = bp_unopt;  // clean value copy before AD/passes
    BuiltProgram bp_ms = bp_unopt;

    // Oracle 3: unoptimized vs optimized (with post-pass verify_module).
    const AdResult ad_u =
        stanli_dyn_test::prepare_ad(rep, bp_unopt.m, bp_unopt.fn, {}, false);
    const AdResult ad_o =
        stanli_dyn_test::prepare_ad(rep, bp_opt.m, bp_opt.fn, {}, true);
    AdOptions ms_opt;
    ms_opt.joint = false;
    ms_opt.multi_sweep = true;
    const AdResult ad_ms =
        stanli_dyn_test::prepare_ad(rep, bp_ms.m, bp_ms.fn, ms_opt, false);

    InterpRunner r_u(bp_unopt.m, ad_u, bp_unopt.fn);
    InterpRunner r_o(bp_opt.m, ad_o, bp_opt.fn);
    InterpRunner r_ms(bp_ms.m, ad_ms, bp_ms.fn);

    std::vector<double> g_u(bp_unopt.x.size(), 0.0);
    std::vector<double> g_o(bp_opt.x.size(), 0.0);
    const double lp_u = r_u.gradient(bp_unopt.x.data(), 1.0, g_u.data());
    const double lp_o = r_o.gradient(bp_opt.x.data(), 1.0, g_o.data());
    rep.check_near(lp_o, lp_u, 1e-11, tag + " opt vs unopt lp");
    for (size_t k = 0; k < g_u.size(); ++k)
      rep.check_near(g_o[k], g_u[k], 1e-10,
                     tag + " opt vs unopt g[" + std::to_string(k) + "]");

    // Oracle 2: single-sweep vs multi-sweep replay with two distinct seeds.
    const double lp_ms = r_ms.forward(bp_ms.x.data());
    rep.check_near(lp_ms, lp_u, 1e-11, tag + " ms lp");
    std::vector<double> g_ms1(bp_ms.x.size(), 0.0), g_ms2(bp_ms.x.size(), 0.0);
    const double s2 = -2.5;
    r_ms.reverse(nullptr, 1.0, g_ms1.data());
    r_ms.reverse(nullptr, s2, g_ms2.data());
    for (size_t k = 0; k < g_u.size(); ++k) {
      rep.check_near(g_ms1[k], g_u[k], 1e-10,
                     tag + " ms1 g[" + std::to_string(k) + "]");
      rep.check_near(g_ms2[k], s2 * g_u[k], 1e-10,
                     tag + " ms2 g[" + std::to_string(k) + "]");
    }

    // Oracle 1: dual-step central finite differences (h and h/2).
    stanli_dyn_test::check_fd_dual_step(rep, r_u, bp_unopt.x, tag, 1e-5, 1e-4);

    // Phase 2 Oracle: bit-exact JIT == Interp parity (fallback == 0).
    if (jit_available()) {
      JitEntries je;
      if (ad_u.fwdbwd_fn != kNone) {
        je.fwd = ad_u.fwdbwd_fn;
      } else {
        je.fwd = ad_u.fwd_fn;
        je.bwd = ad_u.bwd_fn;
      }
      JitPolicy jp;
      jp.mode = JitMode::Force;
      auto jit = JitRunner::compile(bp_unopt.m, je, jp, tag);
      const bool jok = jit && jit->compiled() && jit->fallback().empty();
      rep.record_check(jok, tag + " jit compiled (fallback==0)",
                       jit ? jit->fallback() : "null");
      if (jok) {
        InterpRunner r_j(bp_unopt.m, ad_u, bp_unopt.fn);
        r_j.set_jit(jit);
        std::vector<double> g_j(bp_unopt.x.size(), 0.0);
        const double lp_j = r_j.gradient(bp_unopt.x.data(), 1.0, g_j.data());
        auto same_bits = [](double a, double b) {
          uint64_t ua = 0, ub = 0;
          std::memcpy(&ua, &a, sizeof(ua));
          std::memcpy(&ub, &b, sizeof(ub));
          return ua == ub;
        };
        rep.record_check(same_bits(lp_j, lp_u), tag + " jit==interp lp bits");
        for (size_t k = 0; k < g_u.size(); ++k)
          rep.record_check(
              same_bits(g_j[k], g_u[k]),
              tag + " jit==interp g[" + std::to_string(k) + "] bits");
      }
    }
  }

  // Feature-quota assertions so no feature silently drops out of fuzzing.
  rep.record_check(q.dyn_alloc >= 20, "quota dyn_alloc");
  rep.record_check(q.dyn_view >= 10, "quota dyn_view");
  rep.record_check(q.dyn_load >= 40, "quota dyn_load");
  rep.record_check(q.dyn_store >= 40, "quota dyn_store");
  rep.record_check(q.dyn_gather >= 10, "quota dyn_gather");
  rep.record_check(q.dyn_scatter_add >= 10, "quota dyn_scatter_add");
  rep.record_check(q.dyn_scatter_assign >= 10, "quota dyn_scatter_assign");
  rep.record_check(q.if_ops >= 10, "quota if_ops");
  rep.record_check(q.for_ops >= 10, "quota for_ops");
  rep.record_check(q.kernels >= kPrograms, "quota kernels");
  rep.end_case();

  // Phase 2+ runtime-size fuzzing: dynamic container size and indices derived
  // from runtime inputs; evaluate grow -> grow -> shrink -> zero -> grow on
  // the SAME runner (pool reuse + bit-exact JIT==Interp + fallback==0).
  rep.begin_case("p2.fuzzer.runtime_size_varying_evals", "interp-jit-fuzz");
  constexpr int kRtPrograms = 16;
  const std::array<int, 5> kSizes = {3, 9, 2, 0, 7};
  for (int i = 0; i < kRtPrograms; ++i) {
    const std::string tag = "rtfuzz#" + std::to_string(i);
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId n_d = b.param(Type::scalar());
    const ValueId a = b.param(Type::scalar());
    const ValueId c = b.param(Type::scalar());
    const ValueId n_i = b.cast(CastOp::ToI32, n_d);
    ValueId v = b.dyn_alloc({n_i}, Elem::F64, DynInitKind::ScalarFill, a);
    const ValueId has_elem = b.cmp(CmpOp::Gt, n_i, b.constant_i32(0));
    const ValueId nm1 = b.binary(BinaryOp::ISub, n_i, b.constant_i32(1));
    v = b.if_else(
        has_elem,
        [&]() {
          ValueId cur = v;
          if (i % 2 == 0) {
            cur = b.for_loop(
                b.constant_i32(0), nm1, {cur},
                [&](ValueId j, const std::vector<ValueId>& st) {
                  const ValueId oldv = b.dyn_load(st[0], {j});
                  const ValueId nv = b.binary(
                      BinaryOp::Add, b.binary(BinaryOp::Mul, oldv, c), a);
                  return std::vector<ValueId>{b.dyn_store(st[0], {j}, nv)};
                })[0];
          } else {
            const ValueId last = b.dyn_load(cur, {nm1});
            cur = b.dyn_store(cur, {b.constant_i32(0)},
                              b.binary(BinaryOp::Add, last, c));
            const ValueId vw = b.dyn_view(cur, b.constant_i32(0), n_i);
            const ValueId v0 = b.dyn_load(vw, {b.constant_i32(0)});
            cur = b.dyn_store(cur, {nm1}, b.binary(BinaryOp::Mul, v0, a));
          }
          return std::vector<ValueId>{cur};
        },
        [&]() { return std::vector<ValueId>{v}; })[0];
    KernelSite sum_site;
    ValueId lp_out = b.constant(0.0);
    if (i % 2 == 0) {
      if (bind_kernel_site(stanli::OP_SUM_VEC, 0, {1}, 1, {}, nullptr,
                           &sum_site)) {
        const uint32_t sid = b.add_site(sum_site);
        lp_out = b.call_kernel(sid, {v}, {Type::scalar()})[0];
      }
    } else {
      KernelSite dot_site;
      if (bind_kernel_site(stanli::OP_DOT, 0, {1, 1}, 1, {}, nullptr,
                           &dot_site)) {
        const uint32_t sid = b.add_site(dot_site);
        lp_out = b.call_kernel(sid, {v, v}, {Type::scalar()})[0];
      }
    }
    b.target_add(lp_out);

    const AdResult ad = stanli_dyn_test::prepare_ad(rep, m, fn, {}, true);
    InterpRunner r_i(m, ad, fn);
    std::shared_ptr<const JitRunner> jit;
    std::unique_ptr<InterpRunner> r_j;
    if (jit_available()) {
      JitEntries je;
      if (ad.fwdbwd_fn != kNone) {
        je.fwd = ad.fwdbwd_fn;
      } else {
        je.fwd = ad.fwd_fn;
        je.bwd = ad.bwd_fn;
      }
      JitPolicy jp;
      jp.mode = JitMode::Force;
      jit = JitRunner::compile(m, je, jp, tag);
      const bool jok = jit && jit->compiled() && jit->fallback().empty();
      rep.record_check(jok, tag + " jit compiled (fallback==0)",
                       jit ? jit->fallback() : "null");
      if (jok) {
        r_j = std::make_unique<InterpRunner>(m, ad, fn);
        r_j->set_jit(jit);
      }
    }
    auto same_bits = [](double x, double y) {
      uint64_t ux = 0, uy = 0;
      std::memcpy(&ux, &x, sizeof(ux));
      std::memcpy(&uy, &y, sizeof(uy));
      return ux == uy;
    };
    size_t peak_bytes = 0, peak_slots = 0;
    for (size_t si = 0; si < kSizes.size(); ++si) {
      const int sz = kSizes[si];
      const double a_val = 0.25 + 0.1 * ((i + si) % 5);
      const double c_val = -0.3 + 0.2 * ((i + si) % 4);
      const std::vector<double> x = {static_cast<double>(sz), a_val, c_val};
      std::vector<double> gi(3, 0.0);
      const double lpi = r_i.gradient(x.data(), 1.0, gi.data());
      rep.record_check(
          std::isfinite(lpi) && std::isfinite(gi[1]) && std::isfinite(gi[2]),
          tag + " n=" + std::to_string(sz) + " finite");
      if (sz == 9) {
        peak_bytes = r_i.dyn_pool_bytes();
        peak_slots = r_i.dyn_pool_slots();
      } else if (si > 1) {
        rep.record_check(r_i.dyn_pool_bytes() == peak_bytes &&
                             r_i.dyn_pool_slots() == peak_slots,
                         tag + " n=" + std::to_string(sz) + " reuses n=9 pool");
      }
      if (r_j) {
        std::vector<double> gj(3, 0.0);
        const double lpj = r_j->gradient(x.data(), 1.0, gj.data());
        rep.record_check(same_bits(lpj, lpi), tag + " n=" + std::to_string(sz) +
                                                  " jit==interp lp bits");
        for (size_t k = 0; k < 3; ++k) {
          rep.record_check(same_bits(gj[k], gi[k]),
                           tag + " n=" + std::to_string(sz) +
                               " jit==interp g[" + std::to_string(k) +
                               "] bits");
        }
      }
    }
  }
  rep.end_case();

  const bool io_ok = rep.write_jsonl_if_requested();
  if (rep.total_failures() == 0 && io_ok) {
    std::printf(
        "test_stanlir_dyn_fuzzer: ALL PASSED (%d programs, alloc=%d view=%d "
        "gather=%d sadd=%d sassign=%d if=%d for=%d kern=%d)\n",
        kPrograms, q.dyn_alloc, q.dyn_view, q.dyn_gather, q.dyn_scatter_add,
        q.dyn_scatter_assign, q.if_ops, q.for_ops, q.kernels);
    return 0;
  }
  std::fprintf(stderr, "test_stanlir_dyn_fuzzer: %d FAILED\n",
               rep.total_failures());
  return 1;
}
