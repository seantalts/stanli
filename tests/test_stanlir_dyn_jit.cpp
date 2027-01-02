// Phase 2 JIT parity, ABI spill, raw-bit descriptor transport, and
// reject/OOB recovery tests for first-class dynamic containers in StanLIR.
// Supports optional `--suite parity|abi_spills|bits|reject_oob` filtering.
// Emits JSONL execution evidence when STANLI_DYN_EVIDENCE is set.
#include "dyn_test_support.hpp"

#include <stanli/optable.hpp>
#include <stanli/stanlir_block_plan.hpp>
#include "../runtime/src/stanlir_passes_internal.hpp"
#include <stanli/stanlir_jit_runner.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace stanli::ir;
using stanli_dyn_test::EvidenceReporter;
using stanli_dyn_test::expect_valid;
using stanli_dyn_test::prepare_ad;

bool bits_eq(double a, double b) {
  uint64_t ua = 0, ub = 0;
  std::memcpy(&ua, &a, sizeof(ua));
  std::memcpy(&ub, &b, sizeof(ub));
  return ua == ub;
}

double from_bits(uint64_t u) {
  double d = 0.0;
  std::memcpy(&d, &u, sizeof(d));
  return d;
}

void check_bits(EvidenceReporter& rep, double got, double want,
                const std::string& label) {
  uint64_t ug = 0, uw = 0;
  std::memcpy(&ug, &got, sizeof(ug));
  std::memcpy(&uw, &want, sizeof(uw));
  if (ug != uw) {
    char buf[160];
    std::snprintf(buf, sizeof(buf),
                  "got=0x%016llx (%.12g) want=0x%016llx (%.12g)",
                  (unsigned long long)ug, got, (unsigned long long)uw, want);
    rep.record_check(false, label, buf);
  } else {
    rep.record_check(true);
  }
}

std::shared_ptr<const JitRunner> compile_dyn_jit(
    EvidenceReporter& rep, const Module& m, const AdResult& ad, uint32_t fn,
    const std::string& label, bool need_grad = true) {
  JitEntries e;
  if (need_grad) {
    if (ad.fwdbwd_fn != kNone) {
      e.fwd = ad.fwdbwd_fn;
    } else {
      e.fwd = ad.fwd_fn;
      e.bwd = ad.bwd_fn;
    }
  } else {
    e.write_array = fn;
  }
  JitPolicy pol;
  pol.mode = JitMode::Force;
  auto jit = JitRunner::compile(m, e, pol, label);
  const bool ok = jit && jit->compiled() && jit->fallback().empty();
  rep.record_check(ok, label + " jit compiled (fallback==0)",
                   jit ? ("fallback=" + jit->fallback()) : "null");
  if (ok) {
    if (need_grad && ad.fwdbwd_fn != kNone)
      rep.record_check(jit->runs_native(ad.fwdbwd_fn),
                       label + " fwdbwd runs native");
    if (need_grad && ad.fwd_fn != kNone)
      rep.record_check(jit->runs_native(ad.fwd_fn), label + " fwd runs native");
    if (need_grad && ad.bwd_fn != kNone)
      rep.record_check(jit->runs_native(ad.bwd_fn), label + " bwd runs native");
    if (!need_grad && fn != kNone)
      rep.record_check(jit->runs_native(fn), label + " plain runs native");
  }
  return jit;
}

void check_grad_exact(EvidenceReporter& rep, const Module& m,
                      const AdResult& ad, uint32_t fn,
                      const std::vector<std::vector<double>>& inputs,
                      const std::string& label, bool multi_sweep = false) {
  auto jit = compile_dyn_jit(rep, m, ad, fn, label, true);
  InterpRunner r_i(m, ad, fn);
  InterpRunner r_j(m, ad, fn);
  r_j.set_jit(jit);
  const int64_t np = r_i.n_params();
  std::vector<double> gi(np, 0.0), gj(np, 0.0);
  for (size_t ti = 0; ti < inputs.size(); ++ti) {
    const auto& x = inputs[ti];
    const std::string tag = label + "[" + std::to_string(ti) + "]";
    if (multi_sweep) {
      const double lpi = r_i.forward(x.data());
      const double lpj = r_j.forward(x.data());
      check_bits(rep, lpj, lpi, tag + " ms lp");
      for (double seed : {1.0, -2.75}) {
        r_i.reverse(nullptr, seed, gi.data());
        r_j.reverse(nullptr, seed, gj.data());
        for (int64_t k = 0; k < np; ++k)
          check_bits(rep, gj[k], gi[k],
                     tag + " ms g[" + std::to_string(k) + "]");
      }
    } else {
      const double lpi = r_i.gradient(x.data(), 1.0, gi.data());
      const double lpj = r_j.gradient(x.data(), 1.0, gj.data());
      check_bits(rep, lpj, lpi, tag + " lp");
      for (int64_t k = 0; k < np; ++k)
        check_bits(rep, gj[k], gi[k], tag + " g[" + std::to_string(k) + "]");
    }
  }
}

void check_wa_exact(EvidenceReporter& rep, const Module& m, const AdResult& ad,
                    uint32_t fn, const std::vector<double>& x, size_t n_out,
                    const std::string& label) {
  auto jit = compile_dyn_jit(rep, m, ad, fn, label, false);
  InterpRunner r_i(m, ad, kNone, fn);
  InterpRunner r_j(m, ad, kNone, fn);
  r_j.set_values_jit(jit);
  std::vector<double> oi(n_out, 0.0), oj(n_out, 0.0);
  r_i.write_array(x.data(), oi.data());
  r_j.write_array(x.data(), oj.data());
  for (size_t k = 0; k < n_out; ++k)
    check_bits(rep, oj[k], oi[k], label + " out[" + std::to_string(k) + "]");
}

// ---------------------------------------------------------------------------
// Suite 1: parity (all 10 Dyn* ops, Copy, 9 AdjMode::Dyn*, 12 CallKernels,
// ranks 1..4, empty [0,3]/[3,0], If/For/While carried & swap, multi_sweep)
// ---------------------------------------------------------------------------
void suite_parity(EvidenceReporter& rep) {
  rep.begin_case("p2.jit.parity_ops_ad_kernels", "jit");

  // 1. All Dyn* ops + Copy + DynView borrow + Gather + ScatterAdd +
  //    ScatterAssign LWW + Materialize + NarrowToStatic + If/For/While.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId n_d = b.param(Type::scalar());
    const ValueId s = b.param(Type::scalar());
    const ValueId sv = b.param(Type::vec(3));
    const ValueId n = b.cast(CastOp::ToI32, n_d);
    const ValueId base0 =
        b.dyn_alloc({n}, Elem::F64, DynInitKind::ScalarFill, s);
    const ValueId mat0 = b.dyn_materialize(sv);
    const ValueId cp = b.emit1(OpKind::Copy, 0, {mat0}, Type::dyn_vec());
    const ValueId vw = b.dyn_view(cp, b.constant_i32(0), b.constant_i32(2));
    const ValueId idx = b.constant_ivec({0, 1, 0});
    const ValueId g = b.dyn_gather(mat0, idx);
    const ValueId sa = b.dyn_scatter_add(mat0, idx, g);
    const ValueId ss = b.dyn_scatter_assign(
        sa, b.constant_ivec({1, 1}),
        b.dyn_view(base0, b.constant_i32(0), b.constant_i32(2)));
    const ValueId nar = b.dyn_narrow_to_static(ss, Type::vec(3));
    const ValueId acc = b.for_loop(
        b.constant_i32(0), b.binary(BinaryOp::ISub, n, b.constant_i32(1)),
        {b.constant(0.0), base0},
        [&](ValueId i, const std::vector<ValueId>& c) {
          const ValueId cur = b.dyn_load(c[1], {i});
          const ValueId d1 =
              b.dyn_store(c[1], {i}, b.binary(BinaryOp::Mul, cur, s));
          return std::vector<ValueId>{
              b.binary(BinaryOp::Add, c[0], b.dyn_load(d1, {i})), d1};
        })[0];
    const ValueId vsum =
        b.binary(BinaryOp::Add, b.dyn_load(vw, {b.constant_i32(0)}),
                 b.dyn_load(vw, {b.constant_i32(1)}));
    const ValueId nsum =
        b.emit1(OpKind::Extract, 0, {nar, b.constant_i32(1)}, Type::scalar());
    // While loop with dynamic carry & conditional update.
    const ValueId wacc = b.while_loop(
        {b.constant_i32(0), base0},
        [&](const std::vector<ValueId>& c) {
          const ValueId cond = b.cmp(CmpOp::Lt, c[0], b.constant_i32(2));
          return std::make_pair(cond, c);
        },
        [&](const std::vector<ValueId>& c) {
          const ValueId nv = b.dyn_store(
              c[1], {b.constant_i32(0)},
              b.binary(BinaryOp::Add, s, b.cast(CastOp::ToF64, c[0])));
          return std::vector<ValueId>{
              b.binary(BinaryOp::IAdd, c[0], b.constant_i32(1)), nv};
        })[1];
    b.target_add(b.binary(
        BinaryOp::Add, b.binary(BinaryOp::Add, acc, vsum),
        b.binary(BinaryOp::Add, nsum, b.dyn_load(wacc, {b.constant_i32(0)}))));
    // Alternating dynamic lengths: 2 -> 7 -> 3
    const std::vector<std::vector<double>> xs = {
        {2.0, 1.5, 0.5, -1.0, 2.0},
        {7.0, -0.75, 1.2, 2.3, -0.4},
        {3.0, 2.25, -1.5, 0.25, 3.0},
    };
    const AdResult ad = prepare_ad(rep, m, fn);
    check_grad_exact(rep, m, ad, fn, xs, "ops_all_single");
    Module m_ms;
    {
      Builder b2(m_ms);
      const uint32_t fn2 = b2.begin_function(FunctionRole::LogProb);
      const ValueId nd = b2.param(Type::scalar());
      const ValueId sd = b2.param(Type::scalar());
      const ValueId n2 = b2.cast(CastOp::ToI32, nd);
      const ValueId buf =
          b2.dyn_alloc({n2}, Elem::F64, DynInitKind::ScalarFill, sd);
      const ValueId ac2 = b2.for_loop(
          b2.constant_i32(0), b2.binary(BinaryOp::ISub, n2, b2.constant_i32(1)),
          {b2.constant(0.0), buf},
          [&](ValueId i, const std::vector<ValueId>& c) {
            const ValueId d1 = b2.dyn_store(
                c[1], {i},
                b2.binary(BinaryOp::Mul, b2.dyn_load(c[1], {i}), sd));
            return std::vector<ValueId>{
                b2.binary(BinaryOp::Add, c[0], b2.dyn_load(d1, {i})), d1};
          })[0];
      b2.target_add(ac2);
      AdOptions ms_opt;
      ms_opt.joint = false;
      ms_opt.multi_sweep = true;
      const AdResult ad_ms = prepare_ad(rep, m_ms, fn2, ms_opt);
      check_grad_exact(rep, m_ms, ad_ms, fn2,
                       {{2.0, 1.5}, {7.0, -0.5}, {0.0, 2.0}, {3.0, 1.25}},
                       "ops_multi_sweep", true);
    }
  }

  // 2. Empty [0,3] and [3,0] shapes through If/For, Copy, and TapePush/Pop.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::WriteArray);
    const ValueId cond =
        b.cmp(CmpOp::Gt, b.param(Type::scalar()), b.constant(0.0));
    const ValueId m03 =
        b.dyn_alloc({b.constant_i32(0), b.constant_i32(3)}, Elem::F64,
                    DynInitKind::Zero, ValueId{}, true);
    const ValueId m30 =
        b.dyn_alloc({b.constant_i32(3), b.constant_i32(0)}, Elem::F64,
                    DynInitKind::Zero, ValueId{}, true);
    const auto ci = b.if_else(
        cond, [&]() { return std::vector<ValueId>{m03, m30}; },
        [&]() { return std::vector<ValueId>{m03, m30}; });
    const auto cf = b.for_loop(b.constant_i32(0), b.constant_i32(2), ci,
                               [&](ValueId, const std::vector<ValueId>& c) {
                                 return std::vector<ValueId>{c[1], c[0]};
                               });
    const ValueId cp0 = b.emit1(OpKind::Copy, 0, {cf[0]}, Type::dyn_mat());
    b.emit(OpKind::TapePushF64, 0, {cp0, cf[1]}, {}, 0, 0, kEffect);
    const ValueId p0 = b.new_value(Type::dyn_mat());
    const ValueId p1 = b.new_value(Type::dyn_mat());
    b.emit(OpKind::TapePopF64, 0, {}, {p0, p1}, 0, 0, kEffect);
    b.set_results({b.cast(CastOp::ToF64, b.dyn_dim(p0, 0)),
                   b.cast(CastOp::ToF64, b.dyn_dim(p0, 1)),
                   b.cast(CastOp::ToF64, b.dyn_dim(p1, 0)),
                   b.cast(CastOp::ToF64, b.dyn_dim(p1, 1))});
    lower_to_core(m);
    layout_values(m);
    AdResult ad;
    check_wa_exact(rep, m, ad, fn, {1.0}, 4, "empty_03_30_swap_copy_tape");
  }

  // 3. Ranks 1..4 DynAlloc/DynStore/DynLoad/DynDim + all 4 DynInitKinds.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::WriteArray);
    const ValueId x = b.param(Type::scalar());
    const ValueId r4 = b.dyn_alloc({b.constant_i32(2), b.constant_i32(2),
                                    b.constant_i32(2), b.constant_i32(3)},
                                   Elem::F64, DynInitKind::ScalarFill, x);
    const ValueId r4b =
        b.dyn_store(r4,
                    {b.constant_i32(1), b.constant_i32(0), b.constant_i32(1),
                     b.constant_i32(2)},
                    b.binary(BinaryOp::Add, x, b.constant(42.0)));
    const ValueId rz =
        b.dyn_alloc({b.constant_i32(3)}, Elem::F64, DynInitKind::Zero);
    const ValueId rn =
        b.dyn_alloc({b.constant_i32(2)}, Elem::F64, DynInitKind::SentinelNaN);
    const ValueId ri = b.dyn_alloc({b.constant_i32(2)}, Elem::I32,
                                   DynInitKind::SentinelIntMin);
    b.set_results({b.dyn_load(r4b, {b.constant_i32(1), b.constant_i32(0),
                                    b.constant_i32(1), b.constant_i32(2)}),
                   b.dyn_load(rz, {b.constant_i32(1)}),
                   b.dyn_load(rn, {b.constant_i32(0)}),
                   b.dyn_load(ri, {b.constant_i32(1)}),
                   b.cast(CastOp::ToF64, b.dyn_dim(r4b, 3))});
    const AdResult ad = prepare_ad(rep, m, fn);
    check_wa_exact(rep, m, ad, fn, {3.5}, 5, "ranks_1_4_init_kinds");
  }

  // 3b. P3-A: kMatrixLeaf vs row-major array offset parity (interp == JIT)
  //     across ranks 2, 3, 4 (distinct non-symmetric indices).
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::WriteArray);
    const ValueId x = b.param(Type::scalar());
    const ValueId v1 = b.binary(BinaryOp::Add, x, b.constant(11.0));
    const ValueId v2 = b.binary(BinaryOp::Add, x, b.constant(22.0));
    const ValueId v3 = b.binary(BinaryOp::Add, x, b.constant(33.0));
    ValueId m2 = b.dyn_alloc({b.constant_i32(2), b.constant_i32(3)}, Elem::F64,
                             DynInitKind::Zero, ValueId{}, true);
    m2 = b.dyn_store(m2, {b.constant_i32(0), b.constant_i32(1)}, v1);
    m2 = b.dyn_store(m2, {b.constant_i32(1), b.constant_i32(0)}, v2);
    ValueId a2 = b.dyn_alloc({b.constant_i32(2), b.constant_i32(3)}, Elem::F64,
                             DynInitKind::Zero, ValueId{}, false);
    a2 = b.dyn_store(a2, {b.constant_i32(0), b.constant_i32(1)}, v1);
    a2 = b.dyn_store(a2, {b.constant_i32(1), b.constant_i32(0)}, v3);
    ValueId m3 =
        b.dyn_alloc({b.constant_i32(2), b.constant_i32(3), b.constant_i32(4)},
                    Elem::F64, DynInitKind::Zero, ValueId{}, true);
    m3 = b.dyn_store(
        m3, {b.constant_i32(1), b.constant_i32(1), b.constant_i32(2)}, v2);
    ValueId a3 =
        b.dyn_alloc({b.constant_i32(2), b.constant_i32(3), b.constant_i32(4)},
                    Elem::F64, DynInitKind::Zero, ValueId{}, false);
    a3 = b.dyn_store(
        a3, {b.constant_i32(1), b.constant_i32(1), b.constant_i32(2)}, v3);
    ValueId m4 = b.dyn_alloc({b.constant_i32(2), b.constant_i32(3),
                              b.constant_i32(2), b.constant_i32(4)},
                             Elem::F64, DynInitKind::Zero, ValueId{}, true);
    m4 = b.dyn_store(m4,
                     {b.constant_i32(1), b.constant_i32(2), b.constant_i32(0),
                      b.constant_i32(3)},
                     v1);
    ValueId a4 = b.dyn_alloc({b.constant_i32(2), b.constant_i32(3),
                              b.constant_i32(2), b.constant_i32(4)},
                             Elem::F64, DynInitKind::Zero, ValueId{}, false);
    a4 = b.dyn_store(a4,
                     {b.constant_i32(1), b.constant_i32(2), b.constant_i32(0),
                      b.constant_i32(3)},
                     v2);
    b.set_results({
        b.dyn_load(m2, {b.constant_i32(0), b.constant_i32(1)}),
        b.dyn_load(m2, {b.constant_i32(1), b.constant_i32(0)}),
        b.dyn_load(a2, {b.constant_i32(0), b.constant_i32(1)}),
        b.dyn_load(a2, {b.constant_i32(1), b.constant_i32(0)}),
        b.dyn_load(m3,
                   {b.constant_i32(1), b.constant_i32(1), b.constant_i32(2)}),
        b.dyn_load(a3,
                   {b.constant_i32(1), b.constant_i32(1), b.constant_i32(2)}),
        b.dyn_load(m4, {b.constant_i32(1), b.constant_i32(2), b.constant_i32(0),
                        b.constant_i32(3)}),
        b.dyn_load(a4, {b.constant_i32(1), b.constant_i32(2), b.constant_i32(0),
                        b.constant_i32(3)}),
    });
    const AdResult ad = prepare_ad(rep, m, fn);
    check_wa_exact(rep, m, ad, fn, {1.25}, 8, "matrix_leaf_vs_array_rank2_4");
  }

  // 3c. Rank 5 & 6 dynamic arrays: DynAlloc, DynStore, DynLoad, DynDim (axes
  //     4..5), empty inner dim, TapePush/Pop, kMatrixLeaf vs row-major, and
  //     reverse-AD parity (interp == JIT exact bits).
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar());
    const ValueId d5 =
        b.dyn_alloc({b.constant_i32(2), b.constant_i32(2), b.constant_i32(2),
                     b.constant_i32(2), b.constant_i32(3)},
                    Elem::F64, DynInitKind::ScalarFill, x);
    const ValueId d5b =
        b.dyn_store(d5,
                    {b.constant_i32(1), b.constant_i32(0), b.constant_i32(1),
                     b.constant_i32(0), b.constant_i32(2)},
                    b.binary(BinaryOp::Mul, x, b.constant(3.0)));
    const ValueId d6 =
        b.dyn_alloc({b.constant_i32(2), b.constant_i32(1), b.constant_i32(2),
                     b.constant_i32(2), b.constant_i32(2), b.constant_i32(3)},
                    Elem::F64, DynInitKind::ScalarFill, x, true);
    const ValueId d6b =
        b.dyn_store(d6,
                    {b.constant_i32(1), b.constant_i32(0), b.constant_i32(0),
                     b.constant_i32(1), b.constant_i32(1), b.constant_i32(2)},
                    b.binary(BinaryOp::Mul, x, x));
    const ValueId dim_sum =
        b.cast(CastOp::ToF64,
               b.binary(BinaryOp::IAdd, b.dyn_dim(d5b, 4), b.dyn_dim(d6b, 5)));
    const ValueId v5 = b.dyn_load(
        d5b, {b.constant_i32(1), b.constant_i32(0), b.constant_i32(1),
              b.constant_i32(0), b.constant_i32(2)});
    const ValueId v6 = b.dyn_load(
        d6b, {b.constant_i32(1), b.constant_i32(0), b.constant_i32(0),
              b.constant_i32(1), b.constant_i32(1), b.constant_i32(2)});
    const ValueId v6_other = b.dyn_load(
        d6b, {b.constant_i32(0), b.constant_i32(0), b.constant_i32(0),
              b.constant_i32(0), b.constant_i32(0), b.constant_i32(0)});
    b.target_add(b.binary(BinaryOp::Add, b.binary(BinaryOp::Add, v5, v6),
                          b.binary(BinaryOp::Add, v6_other, dim_sum)));
    const AdResult ad = prepare_ad(rep, m, fn);
    check_grad_exact(rep, m, ad, fn, {{1.5}, {-2.25}, {4.0}},
                     "ranks_5_6_ad_parity");
  }
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::WriteArray);
    const ValueId e6 =
        b.dyn_alloc({b.constant_i32(2), b.constant_i32(3), b.constant_i32(0),
                     b.constant_i32(2), b.constant_i32(4), b.constant_i32(5)},
                    Elem::F64, DynInitKind::Zero);
    b.emit(OpKind::TapePushF64, 0, {e6}, {}, 0, 0, kEffect);
    const ValueId p6 = b.new_value(Type::dyn(6));
    b.emit(OpKind::TapePopF64, 0, {}, {p6}, 0, 0, kEffect);
    b.set_results({b.cast(CastOp::ToF64, b.dyn_dim(p6, 0)),
                   b.cast(CastOp::ToF64, b.dyn_dim(p6, 2)),
                   b.cast(CastOp::ToF64, b.dyn_dim(p6, 4)),
                   b.cast(CastOp::ToF64, b.dyn_dim(p6, 5))});
    lower_to_core(m);
    layout_values(m);
    AdResult ad;
    check_wa_exact(rep, m, ad, fn, {}, 4, "rank_6_empty_inner_tape");
  }

  // 4. All 12 whitelisted dynamic CallKernels with alternating shapes.
  {
    const uint16_t kRedOps[] = {stanli::OP_DOT,      stanli::OP_SUM_VEC,
                                stanli::OP_PROD_VEC, stanli::OP_LOG_SUM_EXP,
                                stanli::OP_MEAN,     stanli::OP_SD,
                                stanli::OP_VARIANCE};
    for (uint16_t opc : kRedOps) {
      Module m;
      Builder b(m);
      const uint32_t fn = b.begin_function(FunctionRole::LogProb);
      const ValueId nd = b.param(Type::scalar());
      const ValueId s = b.param(Type::scalar());
      const ValueId n = b.cast(CastOp::ToI32, nd);
      const ValueId v1 =
          b.dyn_alloc({n}, Elem::F64, DynInitKind::ScalarFill, s);
      const ValueId v2 = b.if_else(
          b.cmp(CmpOp::Gt, n, b.constant_i32(0)),
          [&]() {
            return std::vector<ValueId>{
                b.dyn_store(v1, {b.constant_i32(0)},
                            b.binary(BinaryOp::Add, s, b.constant(1.5)))};
          },
          [&]() { return std::vector<ValueId>{v1}; })[0];
      KernelSite ks;
      const std::vector<int64_t> ilens = opc == stanli::OP_DOT
                                             ? std::vector<int64_t>{2, 2}
                                             : std::vector<int64_t>{2};
      const bool bound_red =
          bind_kernel_site(opc, 0, ilens, 1, {}, nullptr, &ks);
      rep.record_check(bound_red, std::string("bind_kernel_site ") +
                                      stanli::opcode_name(opc));
      if (!bound_red) continue;
      const uint32_t sid = b.add_site(ks);
      const ValueId out =
          opc == stanli::OP_DOT
              ? b.call_kernel(sid, {v1, v2}, {Type::scalar()})[0]
              : b.call_kernel(sid, {v2}, {Type::scalar()})[0];
      b.target_add(out);
      const AdResult ad = prepare_ad(rep, m, fn);
      std::vector<std::vector<double>> xs = {
          {2.0, 1.25}, {7.0, -0.5}, {3.0, 2.0}};
      if (opc == stanli::OP_DOT || opc == stanli::OP_SUM_VEC ||
          opc == stanli::OP_PROD_VEC)
        xs.push_back({0.0, 1.0});
      check_grad_exact(rep, m, ad, fn, xs,
                       std::string("kern_") + stanli::opcode_name(opc));
    }

    // Matrix kernels: CHOLESKY, MULTI_NORMAL_CHOL_LPDF, MDIVIDE_LEFT_TRI_LOW,
    // QUAD_FORM, QUAD_FORM_SYM.
    {
      Module m;
      Builder b(m);
      const uint32_t fn = b.begin_function(FunctionRole::LogProb);
      const ValueId a = b.param(Type::scalar());
      const ValueId bb = b.param(Type::scalar());
      const ValueId c = b.param(Type::scalar());
      const ValueId d2 = b.constant_i32(2);
      ValueId M =
          b.dyn_alloc({d2, d2}, Elem::F64, DynInitKind::Zero, ValueId{}, true);
      M = b.dyn_store(M, {b.constant_i32(0), b.constant_i32(0)}, a);
      M = b.dyn_store(M, {b.constant_i32(1), b.constant_i32(0)}, bb);
      M = b.dyn_store(M, {b.constant_i32(0), b.constant_i32(1)}, bb);
      M = b.dyn_store(M, {b.constant_i32(1), b.constant_i32(1)}, c);
      ValueId y = b.dyn_alloc({d2}, Elem::F64, DynInitKind::ScalarFill, bb);
      ValueId mu = b.dyn_alloc({d2}, Elem::F64, DynInitKind::ScalarFill,
                               b.constant(0.25));
      KernelSite sc, sm, st, sq, sqs;
      const bool bound_mat =
          bind_kernel_site(stanli::OP_CHOLESKY, 0, {4}, 4, {2}, nullptr, &sc) &&
          bind_kernel_site(stanli::OP_MULTI_NORMAL_CHOL_LPDF,
                           stanli::DensityMode::all_active(3).byte(), {2, 2, 4},
                           1, {2, 1, 1, 0}, nullptr, &sm) &&
          bind_kernel_site(stanli::OP_MDIVIDE_LEFT_TRI_LOW, 0, {4, 2}, 2,
                           {2, 1}, nullptr, &st) &&
          bind_kernel_site(stanli::OP_QUAD_FORM, 1, {4, 2}, 1, {2, 1}, nullptr,
                           &sq) &&
          bind_kernel_site(stanli::OP_QUAD_FORM_SYM, 1, {4, 2}, 1, {2, 1},
                           nullptr, &sqs);
      rep.record_check(bound_mat, "bind_kernel_site matrix_5");
      if (bound_mat) {
        const ValueId L =
            b.call_kernel(b.add_site(sc), {M}, {Type::dyn_mat()})[0];
        const ValueId lp_m =
            b.call_kernel(b.add_site(sm), {y, mu, L}, {Type::scalar()})[0];
        const ValueId sol =
            b.call_kernel(b.add_site(st), {L, y}, {Type::dyn_vec()})[0];
        const ValueId qf =
            b.call_kernel(b.add_site(sq), {M, sol}, {Type::scalar()})[0];
        const ValueId qfs =
            b.call_kernel(b.add_site(sqs), {M, sol}, {Type::scalar()})[0];
        b.target_add(
            b.binary(BinaryOp::Add, lp_m, b.binary(BinaryOp::Add, qf, qfs)));
        const AdResult ad = prepare_ad(rep, m, fn);
        check_grad_exact(rep, m, ad, fn, {{4.0, 0.5, 3.0}, {5.0, -1.0, 2.5}},
                         "kern_matrix_5");
      }
    }
  }

  // 5. P1 regression: stale tape_credit_ across saving DynStore -> static
  //    scalar push -> 56-elem dynamic TapePushF64 -> static scalar push
  //    (exact top==64==cap boundary from empty tape).
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::WriteArray);
    const ValueId s = b.param(Type::scalar());
    const ValueId d56 = b.dyn_alloc({b.constant_i32(56)}, Elem::F64,
                                    DynInitKind::ScalarFill, s);
    // Saving DynStore pushes 1 double (old value) via h_dyn_op.
    const ValueId d56_b = b.dyn_store(
        d56, {b.constant_i32(0)}, b.binary(BinaryOp::Add, s, b.constant(7.0)));
    m.or_op_law(m.regions[m.functions[fn].body.v].ops.back(),
                kDynStoreInPlace | kDynStoreSaveOld);
    const ValueId a1 = b.binary(BinaryOp::Add, s, b.constant(1.0));
    b.emit(OpKind::TapePushF64, 0, {a1}, {}, 0, 0, kEffect);
    // Dynamic push of 56 elems + 6 metadata words = 62 words (top = 1+1+62 =
    // 64).
    b.emit(OpKind::TapePushF64, 0, {d56_b}, {}, 0, 0, kEffect);
    // Final static scalar push lands right at top == 64 == initial cap.
    const ValueId a2 = b.binary(BinaryOp::Add, s, b.constant(2.0));
    b.emit(OpKind::TapePushF64, 0, {a2}, {}, 0, 0, kEffect);
    const ValueId p_a2 = b.new_value(Type::scalar());
    b.emit(OpKind::TapePopF64, 0, {}, {p_a2}, 0, 0, kEffect);
    const ValueId p_d56 = b.new_value(Type::dyn_vec());
    b.emit(OpKind::TapePopF64, 0, {}, {p_d56}, 0, 0, kEffect);
    const ValueId p_a1 = b.new_value(Type::scalar());
    b.emit(OpKind::TapePopF64, 0, {}, {p_a1}, 0, 0, kEffect);
    const ValueId p_old = b.new_value(Type::scalar());
    b.emit(OpKind::TapePopF64, 0, {}, {p_old}, 0, 0, kEffect);
    b.set_results({p_a2, b.dyn_load(p_d56, {b.constant_i32(0)}),
                   b.dyn_load(p_d56, {b.constant_i32(55)}), p_a1, p_old});
    lower_to_core(m);
    layout_values(m);
    AdResult ad;
    check_wa_exact(rep, m, ad, fn, {3.5}, 5, "tape_credit_dyn_boundary_64");
  }
  // Deterministic non-ASan check: execute push-only sequence directly from an
  // empty TapeArena and assert tape.f64_top == 65 && tape.f64_cap >= 65 so an
  // OOB write at slot 64 is caught even without ASan.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::WriteArray);
    const ValueId s = b.param(Type::scalar());
    const ValueId d56 = b.dyn_alloc({b.constant_i32(56)}, Elem::F64,
                                    DynInitKind::ScalarFill, s);
    const ValueId d56_b = b.dyn_store(
        d56, {b.constant_i32(0)}, b.binary(BinaryOp::Add, s, b.constant(7.0)));
    m.or_op_law(m.regions[m.functions[fn].body.v].ops.back(),
                kDynStoreInPlace | kDynStoreSaveOld);
    const ValueId a1 = b.binary(BinaryOp::Add, s, b.constant(1.0));
    b.emit(OpKind::TapePushF64, 0, {a1}, {}, 0, 0, kEffect);
    b.emit(OpKind::TapePushF64, 0, {d56_b}, {}, 0, 0, kEffect);
    const ValueId a2 = b.binary(BinaryOp::Add, s, b.constant(2.0));
    b.emit(OpKind::TapePushF64, 0, {a2}, {}, 0, 0, kEffect);
    b.set_results({});
    lower_to_core(m);
    layout_values(m);
    AdResult ad;
    auto jit = compile_dyn_jit(rep, m, ad, fn, "tape_credit_cap_65", false);
    std::vector<double> vals(static_cast<size_t>(m.n_vals), 0.0);
    for (OpId oi : m.regions[m.functions[fn].body.v].ops) {
      const Op op = m.op(oi);
      if (op.kind != OpKind::Const || op.n_out != 1) continue;
      const ValueId y = m.out(op, 0);
      if (!m.type(y).is_dyn())
        std::memcpy(vals.data() + m.val_offset[y.v], m.pool.data() + op.aux,
                    static_cast<size_t>(m.type(y).size()) * sizeof(double));
    }
    vals[static_cast<size_t>(m.val_offset[s.v])] = 3.5;
    stanli::DynStoragePool pool;
    IrFrame frame{};
    frame.vals = vals.data();
    frame.n_vals = m.n_vals;
    frame.pool = m.pool.empty() ? nullptr : m.pool.data();
    frame.dyn_pool = &pool;
    frame.module = &m;
    const int32_t rc = jit ? jit->run(m, fn, frame) : 1;
    rep.record_check(rc == 0, "tape_credit_cap_65 run rc==0");
    rep.record_check(frame.tape.f64_top == 65, "tape_credit_cap_65 top==65",
                     "got=" + std::to_string(frame.tape.f64_top));
    rep.record_check(frame.tape.f64_cap >= 65, "tape_credit_cap_65 cap>=65",
                     "got=" + std::to_string(frame.tape.f64_cap));
    if (frame.tape.f64 && frame.tape.f64_cap >= 65 &&
        frame.tape.f64_top >= 65) {
      check_bits(rep, frame.tape.f64[0], 3.5, "tape_credit_cap_65 slot 0");
      check_bits(rep, frame.tape.f64[1], 4.5, "tape_credit_cap_65 slot 1");
      check_bits(rep, frame.tape.f64[64], 5.5, "tape_credit_cap_65 slot 64");
    }
  }

  // 6. P1 regression: h_dyn_op writing a static output that aliases a clean
  //    cached env_ entry (DynNarrowToStatic and mixed TapePopF64).
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::WriteArray);
    const ValueId x = b.param(Type::scalar());
    const ValueId old_v =
        b.emit1(OpKind::Broadcast, 0,
                {b.binary(BinaryOp::Add, x, b.constant(1.0))}, Type::vec(2));
    // Warm clean cache for element 0 of old_v.
    const ValueId pre0 =
        b.emit1(OpKind::Extract, 0, {old_v, b.constant_i32(0)}, Type::scalar());
    const ValueId dyn_new =
        b.dyn_alloc({b.constant_i32(2)}, Elem::F64, DynInitKind::ScalarFill,
                    b.binary(BinaryOp::Add, x, b.constant(99.0)));
    const ValueId nar = b.dyn_narrow_to_static(dyn_new, Type::vec(2));
    const ValueId post0 =
        b.emit1(OpKind::Extract, 0, {nar, b.constant_i32(0)}, Type::scalar());
    b.set_results({pre0, post0});
    lower_to_core(m);
    layout_values(m);
    // Alias dead-after-use old_v and nar via layout_values (and verify legal
    // storage root if reused) so forget_range evicts clean cached entries.
    if (m.val_offset[nar.v] != m.val_offset[old_v.v]) {
      m.storage_of[nar.v] = m.storage_of[old_v.v];
      m.val_offset[nar.v] = m.val_offset[old_v.v];
    }
    expect_valid(rep, m, IrStage::Core, "dyn_narrow alias Core valid");
    AdResult ad;
    check_wa_exact(rep, m, ad, fn, {2.0}, 2, "env_invalidate_dyn_narrow_alias");
  }
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::WriteArray);
    const ValueId x = b.param(Type::scalar());
    const ValueId old_v =
        b.emit1(OpKind::Broadcast, 0,
                {b.binary(BinaryOp::Add, x, b.constant(1.0))}, Type::vec(2));
    const ValueId pre0 =
        b.emit1(OpKind::Extract, 0, {old_v, b.constant_i32(0)}, Type::scalar());
    const ValueId src_s =
        b.emit1(OpKind::Broadcast, 0,
                {b.binary(BinaryOp::Add, x, b.constant(50.0))}, Type::vec(2));
    const ValueId src_d =
        b.dyn_alloc({b.constant_i32(2)}, Elem::F64, DynInitKind::ScalarFill,
                    b.binary(BinaryOp::Add, x, b.constant(70.0)));
    b.emit(OpKind::TapePushF64, 0, {src_s, src_d}, {}, 0, 0, kEffect);
    const ValueId pop_s = b.new_value(Type::vec(2));
    const ValueId pop_d = b.new_value(Type::dyn_vec());
    b.emit(OpKind::TapePopF64, 0, {}, {pop_s, pop_d}, 0, 0, kEffect);
    const ValueId post0 =
        b.emit1(OpKind::Extract, 0, {pop_s, b.constant_i32(0)}, Type::scalar());
    const ValueId post_d0 = b.dyn_load(pop_d, {b.constant_i32(0)});
    b.set_results({pre0, post0, post_d0});
    lower_to_core(m);
    layout_values(m);
    if (m.val_offset[pop_s.v] != m.val_offset[old_v.v]) {
      m.storage_of[pop_s.v] = m.storage_of[old_v.v];
      m.val_offset[pop_s.v] = m.val_offset[old_v.v];
    }
    expect_valid(rep, m, IrStage::Core, "mixed tape pop alias Core valid");
    AdResult ad;
    check_wa_exact(rep, m, ad, fn, {2.0}, 3, "env_invalidate_mixed_tape_pop");
  }

  rep.end_case();
}

// ---------------------------------------------------------------------------
// Suite 2: abi_spills (>16 live scalars across dyn callouts + mixed static
// block loop + DynView MemTag aliasing)
// ---------------------------------------------------------------------------
void suite_abi_spills(EvidenceReporter& rep) {
  rep.begin_case("p2.jit.abi_spills_and_mixed", "jit");
  Module m;
  Builder b(m);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  std::vector<ValueId> ps, live_ssa;
  for (int k = 0; k < 20; ++k) ps.push_back(b.param(Type::scalar()));
  // Compute 20 distinct SSA values BEFORE the dynamic callouts so they must
  // stay live across the callout boundary (forcing callee-saved/stack spills).
  for (int k = 0; k < 20; ++k) {
    live_ssa.push_back(
        b.binary(BinaryOp::Add,
                 b.binary(BinaryOp::Mul, ps[k], b.constant(1.25 + 0.07 * k)),
                 b.unary(UnaryOp::Square, ps[(k + 1) % 20])));
  }
  const ValueId d0 = b.dyn_alloc({b.constant_i32(4)}, Elem::F64,
                                 DynInitKind::ScalarFill, live_ssa[0]);
  ValueId cur = d0;
  for (int k = 0; k < 4; ++k)
    cur = b.dyn_store(cur, {b.constant_i32(k)}, live_ssa[k]);
  KernelSite ks;
  const bool bound_lse =
      bind_kernel_site(stanli::OP_LOG_SUM_EXP, 0, {4}, 1, {}, nullptr, &ks);
  rep.record_check(bound_lse, "bind_kernel_site abi_spills LSE");
  if (bound_lse) {
    const ValueId lse =
        b.call_kernel(b.add_site(ks), {cur}, {Type::scalar()})[0];
    const ValueId vw = b.dyn_view(cur, b.constant_i32(1), b.constant_i32(2));
    // Static loop alongside dynamic ops and DynView borrow.
    const ValueId sl = b.for_loop(
        b.constant_i32(0), b.constant_i32(7), {b.constant(0.0)},
        [&](ValueId i, const std::vector<ValueId>& c) {
          const ValueId fi = b.cast(CastOp::ToF64, i);
          return std::vector<ValueId>{b.binary(
              BinaryOp::Add, c[0], b.binary(BinaryOp::Mul, fi, live_ssa[19]))};
        })[0];
    ValueId live_sum = b.binary(BinaryOp::Add, lse, sl);
    live_sum =
        b.binary(BinaryOp::Add, live_sum, b.dyn_load(vw, {b.constant_i32(0)}));
    // Consume all 20 pre-computed SSA values AFTER the dynamic callouts.
    for (int k = 0; k < 20; ++k) {
      live_sum = b.binary(
          BinaryOp::Add, live_sum,
          b.binary(BinaryOp::Mul, live_ssa[k], b.constant(1.0 + 0.1 * k)));
    }
    b.target_add(live_sum);
    const AdResult ad = prepare_ad(rep, m, fn);
    std::vector<double> x(20);
    for (int k = 0; k < 20; ++k) x[k] = 0.25 * (k + 1) - 1.5;
    check_grad_exact(rep, m, ad, fn, {x}, "abi_20_spills_mixed");
  }
  rep.end_case();
}

// ---------------------------------------------------------------------------
// Suite 3: bits (raw qNaN/sNaN payload preservation through DynBuf slots,
// Copy, spills, phi/loop carried transfers, callouts, and TapePush/Pop)
// ---------------------------------------------------------------------------
void suite_bits(EvidenceReporter& rep) {
  rep.begin_case("p2.jit.raw_bits_nan_payloads", "jit");
  const uint64_t kPatterns[6] = {
      0x7ff0000000000001ULL,  // sNaN payload 1
      0x7ff80000deadbeefULL,  // qNaN custom payload
      0xfff0000000000042ULL,  // negative sNaN payload
      0x7ff0000000000000ULL,  // +inf
      0xfff0000000000000ULL,  // -inf
      0x8000000000000000ULL,  // -0.0
  };
  Module m;
  Builder b(m);
  const uint32_t fn = b.begin_function(FunctionRole::WriteArray);
  const ValueId in_vec = b.param(Type::vec(6));
  const ValueId cond = b.cmp(CmpOp::Gt, b.constant(1.0), b.constant(0.0));
  const ValueId d0 = b.dyn_materialize(in_vec);
  const ValueId d_cp = b.emit1(OpKind::Copy, 0, {d0}, Type::dyn_vec());
  const ValueId d_if = b.if_else(
      cond, [&]() { return std::vector<ValueId>{d_cp}; },
      [&]() { return std::vector<ValueId>{d0}; })[0];
  const ValueId d_for =
      b.for_loop(b.constant_i32(0), b.constant_i32(2), {d_if},
                 [&](ValueId, const std::vector<ValueId>& c) { return c; })[0];
  b.emit(OpKind::TapePushF64, 0, {d_for}, {}, 0, 0, kEffect);
  const ValueId d_pop = b.new_value(Type::dyn_vec());
  b.emit(OpKind::TapePopF64, 0, {}, {d_pop}, 0, 0, kEffect);
  std::vector<ValueId> outs;
  for (int k = 0; k < 6; ++k)
    outs.push_back(b.dyn_load(d_pop, {b.constant_i32(k)}));
  b.set_results(outs);
  lower_to_core(m);
  layout_values(m);
  AdResult ad;
  std::vector<double> x(6);
  for (int k = 0; k < 6; ++k) x[k] = from_bits(kPatterns[k]);
  check_wa_exact(rep, m, ad, fn, x, 6, "bits_nan_payloads");
  // Also confirm every output bit pattern matches the original raw word!
  auto jit = compile_dyn_jit(rep, m, ad, fn, "bits_raw_verify", false);
  InterpRunner r_j(m, ad, kNone, fn);
  r_j.set_values_jit(jit);
  std::vector<double> oj(6, 0.0);
  r_j.write_array(x.data(), oj.data());
  for (int k = 0; k < 6; ++k)
    check_bits(rep, oj[k], x[k],
               "bits_preserved_raw[" + std::to_string(k) + "]");
  rep.end_case();
}

// ---------------------------------------------------------------------------
// Suite 4: reject_oob (valid A -> failing B -> valid C -> failing D -> valid A)
// ---------------------------------------------------------------------------
void suite_reject_oob(EvidenceReporter& rep) {
  rep.begin_case("p2.jit.reject_oob_recovery", "jit");
  Module m;
  Builder b(m);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  const ValueId n_d = b.param(Type::scalar());
  const ValueId s = b.param(Type::scalar());
  const ValueId idx_d = b.param(Type::scalar());
  const ValueId n = b.cast(CastOp::ToI32, n_d);
  const ValueId idx = b.cast(CastOp::ToI32, idx_d);
  b.if_else(
      b.cmp(CmpOp::Lt, s, b.constant(0.0)),
      [&]() -> std::vector<ValueId> {
        b.reject("negative s rejected");
        return {};
      },
      [&]() -> std::vector<ValueId> { return {}; });
  const ValueId buf = b.dyn_alloc({n}, Elem::F64, DynInitKind::ScalarFill, s);
  b.target_add(b.binary(BinaryOp::Mul, b.dyn_load(buf, {idx}), s));
  const AdResult ad = prepare_ad(rep, m, fn);
  auto jit = compile_dyn_jit(rep, m, ad, fn, "reject_oob", true);
  InterpRunner r_i(m, ad, fn);
  InterpRunner r_j(m, ad, fn);
  r_j.set_jit(jit);

  auto check_ok = [&](double n_v, double s_v, double i_v,
                      const std::string& tag) {
    const double x[3] = {n_v, s_v, i_v};
    double gi[3] = {}, gj[3] = {};
    const double lpi = r_i.gradient(x, 1.0, gi);
    const double lpj = r_j.gradient(x, 1.0, gj);
    check_bits(rep, lpj, lpi, tag + " lp");
    for (int k = 0; k < 3; ++k)
      check_bits(rep, gj[k], gi[k], tag + " g[" + std::to_string(k) + "]");
  };
  auto check_fail = [&](double n_v, double s_v, double i_v,
                        const std::string& tag) {
    const double x[3] = {n_v, s_v, i_v};
    double g[3] = {};
    bool threw_i = false, threw_j = false;
    try {
      (void)r_i.gradient(x, 1.0, g);
    } catch (const std::exception&) {
      threw_i = true;
    }
    try {
      (void)r_j.gradient(x, 1.0, g);
    } catch (const std::exception&) {
      threw_j = true;
    }
    rep.record_check(threw_i && threw_j, tag + " both threw");
  };

  check_ok(4.0, 2.0, 1.0, "valid_A1");
  check_fail(4.0, -1.0, 1.0, "fail_B_reject");
  check_ok(6.0, 3.0, 5.0, "valid_C");
  check_fail(6.0, 3.0, 9.0, "fail_D_oob");
  check_fail(0.0, 3.0, 0.0, "fail_E_empty_oob");
  check_ok(4.0, 2.0, 1.0, "valid_A2");
  rep.end_case();
}

// ---------------------------------------------------------------------------
// Suite 5: block_dyn (1D kDyn DynLoad + DynLoadPull in kForBlock SIMD)
// ---------------------------------------------------------------------------
void suite_block_dyn(EvidenceReporter& rep) {
  rep.begin_case("p2.jit.block_dyn_1d_load_and_pull", "jit");

  auto check_block_planned = [&](const Module& m, const std::string& label) {
    const auto entries = plan_module_block_loops(m);
    rep.record_check(!entries.empty(), label + " plan_module_block_loops > 0",
                     "count=" + std::to_string(entries.size()));
    return !entries.empty();
  };

  // 1. Dynamic 1D vector read inside a kForBlock loop (affine index i),
  //    sweeping lengths across SIMD tile boundaries including 0 and 130.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId n_d = b.param(Type::scalar());
    const ValueId a = b.param(Type::scalar());
    const ValueId c = b.param(Type::scalar());
    const ValueId n = b.cast(CastOp::ToI32, n_d);
    const ValueId v = b.dyn_alloc({n}, Elem::F64, DynInitKind::ScalarFill, a);
    const ValueId hi = b.binary(BinaryOp::ISub, n, b.constant_i32(1));
    b.for_loop(
        b.constant_i32(0), hi, {}, [&](ValueId i, const std::vector<ValueId>&) {
          const ValueId xi = b.dyn_load(v, {i});
          const ValueId t =
              b.binary(BinaryOp::Add, b.binary(BinaryOp::Mul, xi, xi),
                       b.binary(BinaryOp::Mul, c, b.unary(UnaryOp::Exp, xi)));
          b.target_add(t);
          return std::vector<ValueId>{};
        });
    const int marked = pass_detail_mark_block_loops(m, fn);
    rep.record_check(marked >= 1, "dyn_1d_affine mark_block_loops >= 1",
                     "marked=" + std::to_string(marked));
    AdOptions opt;
    opt.joint = true;
    const AdResult ad = prepare_ad(rep, m, fn, opt);
    check_block_planned(m, "dyn_1d_affine");
    const std::vector<std::vector<double>> xs = {
        {130.0, 0.25, -0.5}, {3.0, -0.75, 1.25}, {0.0, 0.5, 2.0},
        {65.0, 0.125, 0.75}, {7.0, 0.4, -1.1},   {17.0, -0.2, 0.9},
        {1.0, 1.1, -0.3},    {64.0, -0.35, 0.6}, {4.0, 0.8, 0.2},
        {8.0, -0.6, -0.8},   {9.0, 0.3, 1.5},    {5.0, -0.1, 0.4},
    };
    check_grad_exact(rep, m, ad, fn, xs, "dyn_1d_affine");
  }
  // 1b. Same 1D dynamic kForBlock loop with non-joint multi_sweep reverse.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId n_d = b.param(Type::scalar());
    const ValueId a = b.param(Type::scalar());
    const ValueId c = b.param(Type::scalar());
    const ValueId n = b.cast(CastOp::ToI32, n_d);
    const ValueId v = b.dyn_alloc({n}, Elem::F64, DynInitKind::ScalarFill, a);
    const ValueId hi = b.binary(BinaryOp::ISub, n, b.constant_i32(1));
    b.for_loop(
        b.constant_i32(0), hi, {}, [&](ValueId i, const std::vector<ValueId>&) {
          const ValueId xi = b.dyn_load(v, {i});
          const ValueId t =
              b.binary(BinaryOp::Add, b.binary(BinaryOp::Mul, xi, xi),
                       b.binary(BinaryOp::Mul, c, b.unary(UnaryOp::Exp, xi)));
          b.target_add(t);
          return std::vector<ValueId>{};
        });
    rep.record_check(pass_detail_mark_block_loops(m, fn) >= 1,
                     "dyn_1d_affine_ms mark_block_loops >= 1");
    AdOptions opt;
    opt.joint = false;
    opt.multi_sweep = true;
    const AdResult ad = prepare_ad(rep, m, fn, opt);
    check_grad_exact(rep, m, ad, fn,
                     {{65.0, 0.2, -0.7}, {0.0, 0.5, 1.0}, {130.0, -0.15, 0.8}},
                     "dyn_1d_affine_ms", /*multi_sweep=*/true);
  }

  // 2. Two overlapping DynViews read & pulled back inside the same kForBlock
  //    loop (both affine index i and colliding non-affine select index).
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId n_d = b.param(Type::scalar());
    const ValueId a = b.param(Type::scalar());
    const ValueId d = b.param(Type::scalar());
    const ValueId n = b.cast(CastOp::ToI32, n_d);
    const ValueId base =
        b.dyn_alloc({n}, Elem::F64, DynInitKind::ScalarFill, a);
    const ValueId mlen = b.binary(BinaryOp::ISub, n, b.constant_i32(1));
    const ValueId v1 = b.dyn_view(base, b.constant_i32(0), mlen);
    const ValueId v2 = b.dyn_view(base, b.constant_i32(1), mlen);
    const ValueId hi = b.binary(BinaryOp::ISub, mlen, b.constant_i32(1));
    const ValueId half = b.select(
        b.cmp(CmpOp::Gt, mlen, b.constant_i32(1)),
        b.binary(BinaryOp::ISub, mlen, b.constant_i32(2)), b.constant_i32(0));
    b.for_loop(
        b.constant_i32(0), hi, {}, [&](ValueId i, const std::vector<ValueId>&) {
          const ValueId x1 = b.dyn_load(v1, {i});
          const ValueId x2 = b.dyn_load(v2, {i});
          // Colliding non-affine index into v1 (forces I.flag == 0).
          const ValueId j = b.select(b.cmp(CmpOp::Lt, i, half), i, half);
          const ValueId x1j = b.dyn_load(v1, {j});
          const ValueId s1 =
              b.binary(BinaryOp::Mul, x1, b.unary(UnaryOp::Sin, x2));
          const ValueId s2 =
              b.binary(BinaryOp::Add, s1, b.binary(BinaryOp::Mul, d, x1j));
          b.target_add(s2);
          return std::vector<ValueId>{};
        });
    const int marked = pass_detail_mark_block_loops(m, fn);
    rep.record_check(marked >= 1, "dyn_views_overlap mark_block_loops >= 1",
                     "marked=" + std::to_string(marked));
    AdOptions opt;
    opt.joint = true;
    const AdResult ad = prepare_ad(rep, m, fn, opt);
    check_block_planned(m, "dyn_views_overlap");
    const std::vector<std::vector<double>> xs = {
        {130.0, 0.3, -0.4}, {2.0, 0.7, 1.1},  {1.0, -0.5, 0.2},
        {65.0, 0.15, 0.9},  {7.0, -0.8, 0.5}, {17.0, 0.4, -1.2},
        {64.0, -0.2, 0.6},  {4.0, 0.9, -0.3}, {8.0, -0.1, 0.8},
        {9.0, 0.25, -0.6},  {5.0, -0.7, 1.4}, {3.0, 0.6, 0.3},
    };
    check_grad_exact(rep, m, ad, fn, xs, "dyn_views_overlap");
  }

  // 3. Affine offset / short-DynView OOB rejection parity (interp == JIT).
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId n_d = b.param(Type::scalar());
    const ValueId trip_d = b.param(Type::scalar());
    const ValueId a = b.param(Type::scalar());
    const ValueId n = b.cast(CastOp::ToI32, n_d);
    const ValueId trips = b.cast(CastOp::ToI32, trip_d);
    const ValueId base =
        b.dyn_alloc({n}, Elem::F64, DynInitKind::ScalarFill, a);
    const ValueId hi = b.binary(BinaryOp::ISub, trips, b.constant_i32(1));
    b.for_loop(b.constant_i32(0), hi, {},
               [&](ValueId i, const std::vector<ValueId>&) {
                 const ValueId xi = b.dyn_load(
                     base, {b.binary(BinaryOp::IAdd, i, b.constant_i32(1))});
                 b.target_add(b.binary(BinaryOp::Mul, xi, a));
                 return std::vector<ValueId>{};
               });
    const int marked = pass_detail_mark_block_loops(m, fn);
    rep.record_check(marked >= 1, "dyn_block_oob mark_block_loops >= 1",
                     "marked=" + std::to_string(marked));
    AdOptions opt;
    opt.joint = true;
    const AdResult ad = prepare_ad(rep, m, fn, opt);
    check_block_planned(m, "dyn_block_oob");
    auto jit = compile_dyn_jit(rep, m, ad, fn, "dyn_block_oob", true);
    InterpRunner r_i(m, ad, fn);
    InterpRunner r_j(m, ad, fn);
    r_j.set_jit(jit);
    const int64_t np = r_i.n_params();
    std::vector<double> gi(np, 0.0), gj(np, 0.0);

    auto check_ok = [&](double nv, double tv, double av,
                        const std::string& tag) {
      const double x[3] = {nv, tv, av};
      const double lpi = r_i.gradient(x, 1.0, gi.data());
      const double lpj = r_j.gradient(x, 1.0, gj.data());
      check_bits(rep, lpj, lpi, tag + " lp");
      for (int64_t k = 0; k < np; ++k)
        check_bits(rep, gj[k], gi[k], tag + " g[" + std::to_string(k) + "]");
    };
    auto check_fail = [&](double nv, double tv, double av,
                          const std::string& tag) {
      const double x[3] = {nv, tv, av};
      bool threw_i = false, threw_j = false;
      try {
        (void)r_i.gradient(x, 1.0, gi.data());
      } catch (const std::exception&) {
        threw_i = true;
      }
      try {
        (void)r_j.gradient(x, 1.0, gj.data());
      } catch (const std::exception&) {
        threw_j = true;
      }
      rep.record_check(threw_i && threw_j, tag + " both threw");
    };
    check_ok(66.0, 65.0, 1.25, "oob_ok_65");
    check_fail(65.0, 65.0, 1.25, "oob_fail_short_by_1");
    check_fail(0.0, 1.0, 1.25, "oob_fail_empty");
    check_ok(0.0, 0.0, 1.25, "oob_ok_zero_trips");
    check_ok(131.0, 130.0, -0.5, "oob_ok_130");
  }

  // 4. Negative checks: DynStore and rank-2 DynLoad loops must stay unmarked.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId n = b.cast(CastOp::ToI32, b.param(Type::scalar()));
    const ValueId s = b.param(Type::scalar());
    const ValueId v2 =
        b.dyn_alloc({n, n}, Elem::F64, DynInitKind::ScalarFill, s);
    b.for_loop(b.constant_i32(0),
               b.binary(BinaryOp::ISub, n, b.constant_i32(1)), {},
               [&](ValueId i, const std::vector<ValueId>&) {
                 b.target_add(b.dyn_load(v2, {i, i}));
                 return std::vector<ValueId>{};
               });
    rep.record_check(pass_detail_mark_block_loops(m, fn) == 0,
                     "rank2_dyn_load not marked kForBlock");
  }
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId n = b.cast(CastOp::ToI32, b.param(Type::scalar()));
    const ValueId s = b.param(Type::scalar());
    const ValueId v = b.dyn_alloc({n}, Elem::F64, DynInitKind::ScalarFill, s);
    b.for_loop(b.constant_i32(0),
               b.binary(BinaryOp::ISub, n, b.constant_i32(1)), {},
               [&](ValueId i, const std::vector<ValueId>&) {
                 b.dyn_store(v, {i}, s);
                 return std::vector<ValueId>{};
               });
    rep.record_check(pass_detail_mark_block_loops(m, fn) == 0,
                     "dyn_store not marked kForBlock");
  }
  rep.end_case();

  // Constant-bound kForChunkReduce over a 1D kDyn buffer: JIT must keep
  // 64-lane chunk reduction (not drop to B=0 scalar) so non-exact sums stay
  // bit-identical with the interpreter.
  {
    rep.begin_case("dyn_const_trip_chunk_reduce");
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId n = b.cast(CastOp::ToI32, b.param(Type::scalar()));
    const ValueId a = b.param(Type::scalar());
    const ValueId c = b.param(Type::scalar());
    const ValueId buf0 = b.dyn_alloc({n}, Elem::F64, DynInitKind::Zero);
    const ValueId buf = b.for_loop(
        b.constant_i32(0), b.binary(BinaryOp::ISub, n, b.constant_i32(1)),
        {buf0}, [&](ValueId i, const std::vector<ValueId>& acc) {
          const ValueId fi = b.cast(CastOp::ToF64, i);
          const ValueId v = b.unary(
              UnaryOp::Sin,
              b.binary(BinaryOp::Add, b.binary(BinaryOp::Mul, a, fi), c));
          return std::vector<ValueId>{b.dyn_store(acc[0], {i}, v)};
        })[0];
    b.for_loop(b.constant_i32(0), b.constant_i32(129), {},
               [&](ValueId i, const std::vector<ValueId>&) {
                 const ValueId x = b.dyn_load(buf, {i});
                 const ValueId term = b.binary(
                     BinaryOp::Div,
                     b.unary(UnaryOp::Exp, b.binary(BinaryOp::Mul, x, a)),
                     b.binary(BinaryOp::Add, b.constant(1.3),
                              b.unary(UnaryOp::Square, x)));
                 b.target_add(term);
                 return std::vector<ValueId>{};
               });
    const int marked = pass_detail_mark_block_loops(m, fn);
    rep.record_check(marked >= 1,
                     "dyn_const_trip_chunk_reduce marked kForBlock");
    for (OpId oi : m.region(m.functions[fn].body).ops) {
      if (m.op(oi).kind == OpKind::For && (m.op(oi).law & kForBlock) != 0)
        m.or_op_law(oi, kForChunkReduce);
    }
    AdOptions jopt;
    jopt.joint = true;
    const AdResult ad = prepare_ad(rep, m, fn, jopt);
    check_grad_exact(rep, m, ad, fn,
                     {{130.0, 0.37, 0.19}, {150.0, -0.23, 0.71}},
                     "dyn_const_trip_chunk_reduce");
    rep.end_case();
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string filter;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--suite" && i + 1 < argc) {
      filter = argv[++i];
    } else {
      std::fprintf(stderr, "unknown argument: %s\n", argv[i]);
      return 2;
    }
  }
  if (!jit_available()) {
    std::printf("test_stanlir_dyn_jit: SKIP (JIT unavailable)\n");
    return 0;
  }
  EvidenceReporter rep;
  auto want = [&](const char* name) {
    return filter.empty() || filter == name;
  };
  bool ran = false;
  if (want("parity")) {
    suite_parity(rep);
    ran = true;
  }
  if (want("abi_spills")) {
    suite_abi_spills(rep);
    ran = true;
  }
  if (want("bits")) {
    suite_bits(rep);
    ran = true;
  }
  if (want("reject_oob")) {
    suite_reject_oob(rep);
    ran = true;
  }
  if (want("block_dyn")) {
    suite_block_dyn(rep);
    ran = true;
  }
  if (!ran) {
    std::fprintf(stderr, "unknown --suite: %s\n", filter.c_str());
    return 2;
  }
  const bool io_ok = rep.write_jsonl_if_requested();
  if (rep.total_failures() == 0 && io_ok) {
    std::printf("test_stanlir_dyn_jit: ALL PASSED (%zu cases)\n",
                rep.records().size());
    return 0;
  }
  std::fprintf(stderr, "test_stanlir_dyn_jit: %d FAILED\n",
               rep.total_failures());
  return 1;
}
