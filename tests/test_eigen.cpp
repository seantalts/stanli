// Symmetric eigendecomposition kernels retain the decomposition that their
// pullbacks need.  Pin the forward values and native pullbacks against the
// exact stan-math calls, including reuse of one Executor: stale eigenvectors
// or eigenvalues in scratch produce a plausible but wrong second gradient.
// Also checks the pair that pass_eigen_share forms: an owner that writes
// both halves of the decomposition and a reader (kEigFromPair) that copies
// them must give the bytes of two separate solves.
#include "env_helpers.hpp"
#include "test_helpers.hpp"
#include "expect.hpp"

#include <stanli/avx2_dispatch.hpp>
#include <stanli/compile.hpp>
#include <stanli/data.hpp>
#include "oplist.hpp"
#include "stanlir_census.hpp"
#include <stanli/stanlir_matprop.hpp>
#include <stanli/stanlir_passes.hpp>
#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>

#include <stan/math.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

using MatD = Eigen::MatrixXd;
using VecD = Eigen::VectorXd;
using VarM = Eigen::Matrix<stan::math::var, -1, -1>;

void check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}

MatD first_matrix() {
  MatD a(3, 3);
  a << 4.0, 0.7, -0.2, 0.7, 2.5, 0.4, -0.2, 0.4, 1.2;
  return a;
}

MatD second_matrix() {
  MatD a(3, 3);
  a << 1.8, -0.3, 0.6, -0.3, 3.7, -0.5, 0.6, -0.5, 2.4;
  return a;
}

std::vector<double> weights(int n) {
  std::vector<double> w((size_t)n);
  for (int i = 0; i < n; ++i) w[(size_t)i] = 0.17 * (i + 1) - 0.23 * (i % 3);
  return w;
}

struct Result {
  std::vector<double> value;
  std::vector<double> grad;
};

stanli::OpList one_eigen_graph(uint16_t opcode, int n) {
  using namespace stanli;
  const int out_len = opcode == OP_EIGENVALUES_SYM ? n : n * n;
  OpList g;
  const int a = g.add_slot(n * n, true);
  const int w = g.add_slot(out_len, false);
  const int out = g.add_slot(out_len, false);
  const int lp = g.add_slot(1, false);
  g.add_op(opcode, {a}, out, {n});
  g.add_op(OP_DOT, {out, w}, lp);
  g.result_slot = lp;
  return g;
}

// The slot numbering in one_eigen_graph is deliberate and fixed here: input,
// weights, eigendecomposition output, scalar result.
class Runner {
 public:
  Runner(uint16_t opcode, int n)
      : opcode_(opcode), n_(n), ex_(one_eigen_graph(opcode, n)) {}

  Result run(const MatD& a, const std::vector<double>& w) {
    fill(a, w);
    Result r;
    r.grad.resize((size_t)n_ * n_);
    (void)ex_.gradient(r.grad.data());
    read_value(r);
    return r;
  }

  Result run_value_only(const MatD& a, const std::vector<double>& w) {
    fill(a, w);
    Result r;
    (void)ex_.forward_value_only();
    read_value(r);
    return r;
  }

 private:
  void fill(const MatD& a, const std::vector<double>& w) {
    for (int i = 0; i < n_ * n_; ++i) ex_.params_data()[i] = a.data()[i];
    for (size_t i = 0; i < w.size(); ++i) ex_.value_ptr(1)[i] = w[i];
  }

  void read_value(Result& r) {
    const int out_len = opcode_ == stanli::OP_EIGENVALUES_SYM ? n_ : n_ * n_;
    r.value.assign(ex_.value_ptr(2), ex_.value_ptr(2) + out_len);
  }

  uint16_t opcode_;
  int n_;
  stanli::OpListRunner ex_;
};

std::vector<double> reference_grad(uint16_t opcode, const MatD& a,
                                   const std::vector<double>& w) {
  stan::math::nested_rev_autodiff nested;
  const int n = (int)a.rows();
  VarM av(n, n);
  for (int i = 0; i < n * n; ++i) av.data()[i] = a.data()[i];
  auto pullback = [&](const auto& out) {
    MatD seed(out.rows(), out.cols());
    for (int i = 0; i < seed.size(); ++i) seed.data()[i] = w[(size_t)i];
    stan::math::var lp = stan::math::sum(stan::math::elt_multiply(out, seed));
    stan::math::grad(lp.vi_);
    std::vector<double> grad((size_t)n * n);
    for (int i = 0; i < n * n; ++i) grad[(size_t)i] = av.data()[i].adj();
    return grad;
  };
  if (opcode == stanli::OP_EIGENVALUES_SYM)
    return pullback(stan::math::eigenvalues_sym(av));
  return pullback(stan::math::eigenvectors_sym(av));
}

std::vector<double> reference_value(uint16_t opcode, const MatD& a) {
  if (opcode == stanli::OP_EIGENVALUES_SYM) {
    VecD out = stan::math::eigenvalues_sym(a);
    return std::vector<double>(out.data(), out.data() + out.size());
  }
  MatD out = stan::math::eigenvectors_sym(a);
  return std::vector<double>(out.data(), out.data() + out.size());
}

void compare(uint16_t opcode, const std::string& name, Runner& runner,
             const MatD& a) {
  const int out_len =
      opcode == stanli::OP_EIGENVALUES_SYM ? (int)a.rows() : (int)a.size();
  const std::vector<double> w = weights(out_len);
  const Result got = runner.run(a, w);
  const std::vector<double> want_value = reference_value(opcode, a);
  const std::vector<double> want_grad = reference_grad(opcode, a, w);
  for (size_t i = 0; i < got.value.size(); ++i)
    expect_eq(name + " value[" + std::to_string(i) + "]", got.value[i],
              want_value[i]);
  const bool exact_bwd = !(a.rows() >= 16 && stanli::avx2::available());
  for (size_t i = 0; i < got.grad.size(); ++i) {
    if (exact_bwd) {
      expect_eq(name + " grad[" + std::to_string(i) + "]", got.grad[i],
                want_grad[i]);
    } else {
      const double g = got.grad[i], w = want_grad[i];
      const std::string what = name + " grad[" + std::to_string(i) + "]";
      if (std::isnan(g) || std::isnan(w)) {
        report_mismatch(what, g, w, "NaN");
      } else if (g == 0.0 && w == 0.0) {
        if (std::signbit(g) != std::signbit(w))
          report_mismatch(what, g, w, "signed zero differs");
      } else if (g == w) {
        // Exact match (including matching-sign infinities).
      } else if (!(std::isfinite(g) && std::isfinite(w) &&
                   std::abs(g - w) <= 1e-13 * (1.0 + std::abs(w)))) {
        report_mismatch(what, g, w, "over avx2 summation tolerance");
      }
    }
  }
}

void compare_value_only(uint16_t opcode, const std::string& name,
                        Runner& runner, const MatD& a) {
  const int out_len =
      opcode == stanli::OP_EIGENVALUES_SYM ? (int)a.rows() : (int)a.size();
  const Result got = runner.run_value_only(a, weights(out_len));
  const std::vector<double> want = reference_value(opcode, a);
  for (size_t i = 0; i < got.value.size(); ++i)
    expect_eq(name + " value-only[" + std::to_string(i) + "]", got.value[i],
              want[i]);
}

void check_full_solver_value_parity(const MatD& a, const std::string& name) {
  Eigen::SelfAdjointEigenSolver<MatD> solver(a);
  const VecD values_only = stan::math::eigenvalues_sym(a);
  const MatD vectors_prim = stan::math::eigenvectors_sym(a);
  for (int i = 0; i < a.rows(); ++i)
    expect_eq(name + " full/value-only eigenvalue " + std::to_string(i),
              solver.eigenvalues()(i), values_only(i));
  for (int i = 0; i < a.size(); ++i)
    expect_eq(name + " full/prim eigenvector " + std::to_string(i),
              solver.eigenvectors().data()[i], vectors_prim.data()[i]);
}

void check_scratch_sizes() {
  using namespace stanli;
  int n_data[] = {3};
  KernelShape vals;
  vals.opcode = OP_EIGENVALUES_SYM;
  vals.n_in = 1;
  vals.in_len[0] = 9;
  vals.out_len = 3;
  vals.idata = n_data;
  vals.n_idata = 1;
  KernelShape vecs = vals;
  vecs.opcode = OP_EIGENVECTORS_SYM;
  vecs.out_len = 9;
  const Kernel* kv = find_kernel(OP_EIGENVALUES_SYM);
  const Kernel* kV = find_kernel(OP_EIGENVECTORS_SYM);
  check(kv && kv->scratch_size, "eigenvalues scratch callback");
  check(kV && kV->scratch_size, "eigenvectors scratch callback");
  if (kv && kv->scratch_size)
    check(kv->scratch_size(vals) == 9, "eigenvalues retain n*n eigenvectors");
  if (kV && kV->scratch_size)
    check(kV->scratch_size(vecs) == 3, "eigenvectors retain n eigenvalues");
  n_data[0] = 0;
  if (kv && kv->scratch_size)
    check(kv->scratch_size(vals) == 0, "zero eigenvalues scratch");
  if (kV && kV->scratch_size)
    check(kV->scratch_size(vecs) == 0, "zero eigenvectors scratch");
}

// ---- one decomposition shared by a pair (pass_eigen_share) ---------------

// Slots: A (parameter), the weights of the values and of the vectors, the two
// outputs, two dot products and their sum. With `shared`, the list has the
// form that pass_eigen_share gives the pair: the first op also writes the
// other half of the decomposition to slot 8, and the second op reads
// {A, vectors, values} with variant kEigFromPair instead of solving again,
// and takes an adjoint for A only.
stanli::OpList pair_graph(int n, bool values_first, bool shared = false) {
  using namespace stanli;
  OpList g;
  const int a = g.add_slot(n * n, true);
  const int w_values = g.add_slot(n, false);
  const int w_vectors = g.add_slot(n * n, false);
  const int values = g.add_slot(n, false);
  const int vectors = g.add_slot(n * n, false);
  const int d1 = g.add_slot(1, false), d2 = g.add_slot(1, false);
  const int lp = g.add_slot(1, false);
  if (!shared) {
    if (values_first) {
      g.add_op(OP_EIGENVALUES_SYM, {a}, values, {n});
      g.add_op(OP_EIGENVECTORS_SYM, {a}, vectors, {n});
    } else {
      g.add_op(OP_EIGENVECTORS_SYM, {a}, vectors, {n});
      g.add_op(OP_EIGENVALUES_SYM, {a}, values, {n});
    }
  } else {
    const int hidden = g.add_slot(values_first ? n * n : n, false);
    if (values_first) {
      const int owner = g.add_op(OP_EIGENVALUES_SYM, {a}, values, {n});
      g.ops[(size_t)owner].out2 = hidden;
      const int reader =
          g.add_op(OP_EIGENVECTORS_SYM, {a, hidden, values}, vectors, {n});
      g.ops[(size_t)reader].variant = kEigFromPair;
      g.adjoint_masks[reader] = 1;
    } else {
      const int owner = g.add_op(OP_EIGENVECTORS_SYM, {a}, vectors, {n});
      g.ops[(size_t)owner].out2 = hidden;
      const int reader =
          g.add_op(OP_EIGENVALUES_SYM, {a, vectors, hidden}, values, {n});
      g.ops[(size_t)reader].variant = kEigFromPair;
      g.adjoint_masks[reader] = 1;
    }
  }
  g.add_op(OP_DOT, {values, w_values}, d1);
  g.add_op(OP_DOT, {vectors, w_vectors}, d2);
  g.add_op(OP_ADD, {d1, d2}, lp);
  g.result_slot = lp;
  return g;
}

struct PairRun {
  std::vector<double> gradient;    // lp, then dlp/dA
  std::vector<double> outputs;     // values, then vectors, after the gradient
  std::vector<double> value_only;  // lp, values, vectors of a values_only pass
  std::string error;
};

PairRun run_pair(stanli::OpListRunner& ex, const MatD& a) {
  const int n = (int)a.rows();
  const std::vector<double> wv = weights(n), wV = weights(n * n);
  for (int i = 0; i < n * n; ++i) ex.params_data()[i] = a.data()[i];
  std::copy(wv.begin(), wv.end(), ex.value_ptr(1));
  std::copy(wV.begin(), wV.end(), ex.value_ptr(2));
  const auto outputs = [&](std::vector<double>& out) {
    out.insert(out.end(), ex.value_ptr(3), ex.value_ptr(3) + n);
    out.insert(out.end(), ex.value_ptr(4), ex.value_ptr(4) + n * n);
  };
  PairRun r;
  try {
    std::vector<double> grad((size_t)n * n);
    r.gradient.push_back(ex.gradient(grad.data()));
    r.gradient.insert(r.gradient.end(), grad.begin(), grad.end());
    outputs(r.outputs);
    r.value_only.push_back(ex.forward_value_only());
    outputs(r.value_only);
  } catch (const std::exception& e) {
    r.error = e.what();
  }
  return r;
}

bool same_bytes(const std::vector<double>& a, const std::vector<double>& b) {
  return a.size() == b.size() &&
         (a.empty() ||
          std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}

void expect_same_run(const std::string& name, const PairRun& got,
                     const PairRun& want) {
  check(same_bytes(got.gradient, want.gradient),
        name + ": lp and gradient bytes");
  check(same_bytes(got.outputs, want.outputs), name + ": output bytes");
  check(same_bytes(got.value_only, want.value_only),
        name + ": values_only bytes");
  check(got.error == want.error,
        name + ": error '" + got.error + "' against '" + want.error + "'");
}

// One StanLIR function with two symmetric eigensolves of size n: `first`,
// then the other function of the matrix (the same function again with
// `same_opcode`), both on one parameter matrix or, with `two_matrices`, on
// two. Runs pass_eigen_share on it and returns the number of pairs that the
// pass formed; `*readers` counts the kernel calls that read the shared
// decomposition (kEigFromPair).
int eigen_share_pairs(int n, uint16_t first, bool two_matrices, int* readers,
                      bool same_opcode = false) {
  using namespace stanli;
  ensure_kernels_registered();
  const uint16_t second = same_opcode                   ? first
                          : first == OP_EIGENVALUES_SYM ? OP_EIGENVECTORS_SYM
                                                        : OP_EIGENVALUES_SYM;
  ir::Module m;
  ir::Builder b(m);
  const uint32_t fn = b.begin_function(ir::FunctionRole::LogProb);
  const auto type_of = [](int64_t len) {
    return len == 1 ? ir::Type::scalar() : ir::Type::vec((int32_t)len);
  };
  const ir::ValueId x = b.param(type_of((int64_t)n * n), true, true);
  const ir::ValueId y =
      two_matrices ? b.param(type_of((int64_t)n * n), true, true) : x;
  std::vector<ir::ValueId> results;
  for (int k = 0; k < 2; ++k) {
    const uint16_t opcode = k == 0 ? first : second;
    const int64_t out_len = opcode == OP_EIGENVALUES_SYM ? n : n * n;
    ir::KernelSite site;
    if (!ir::bind_kernel_site(opcode, 0, {(int64_t)n * n}, out_len, {n},
                              nullptr, &site)) {
      check(false, std::string("bind ") + opcode_name(opcode));
      return -1;
    }
    site.adjoint_mask = 1;
    const ir::ValueId in = k == 0 ? x : y;
    results.push_back(b.call_kernel(b.add_site(std::move(site)), {in},
                                    {type_of(out_len)})[0]);
  }
  b.set_results(results);
  ir::PassStats stats;
  ir::pass_eigen_share(m, fn, &stats);
  *readers = 0;
  for (uint32_t oi = 0; oi < m.num_ops(); ++oi) {
    const ir::Op op = m.op(ir::OpId{oi});
    if (op.kind == ir::OpKind::CallKernel &&
        (m.sites[op.aux].opcode == OP_EIGENVALUES_SYM ||
         m.sites[op.aux].opcode == OP_EIGENVECTORS_SYM) &&
        (m.sites[op.aux].variant & kEigFromPair) != 0 && op.n_in == 3)
      ++*readers;
  }
  return stats.eigen_shared;
}

void check_shared_pair() {
  using namespace stanli;
  MatD r(30, 30);
  for (int j = 0; j < r.cols(); ++j)
    for (int i = 0; i < r.rows(); ++i)
      r(i, j) = std::sin(0.13 * (i + 1) * (j + 2)) + 0.01 * (i - j);
  MatD big = r * r.transpose();
  big.diagonal().array() += 0.5;
  MatD asymmetric = first_matrix();
  asymmetric(0, 2) += 0.25;
  for (const bool values_first : {true, false}) {
    const std::string order = values_first ? "values first" : "vectors first";
    for (const int n : {3, 30}) {
      int readers = 0;
      check(eigen_share_pairs(
                n, values_first ? OP_EIGENVALUES_SYM : OP_EIGENVECTORS_SYM,
                false, &readers) == 1 &&
                readers == 1,
            order + " n=" + std::to_string(n) + ": the pass forms one pair");
      OpListRunner with(pair_graph(n, values_first, true));
      OpListRunner without(pair_graph(n, values_first));
      const std::string name = order + " n=" + std::to_string(n);
      if (n == 3) {
        // a, b, a on the same executors: the reader must not keep a copy of
        // an earlier evaluation.
        expect_same_run(name + " a", run_pair(with, first_matrix()),
                        run_pair(without, first_matrix()));
        expect_same_run(name + " b", run_pair(with, second_matrix()),
                        run_pair(without, second_matrix()));
        expect_same_run(name + " a again", run_pair(with, first_matrix()),
                        run_pair(without, first_matrix()));
        // Repeated eigenvalues: non-finite gradients from the same bytes.
        const PairRun repeated = run_pair(with, MatD::Identity(3, 3));
        expect_same_run(name + " identity", repeated,
                        run_pair(without, MatD::Identity(3, 3)));
        bool nonfinite = false;
        for (double v : repeated.gradient) nonfinite |= !std::isfinite(v);
        check(nonfinite, name + " identity has a non-finite gradient");
        const PairRun bad = run_pair(with, asymmetric);
        expect_same_run(name + " asymmetric", bad,
                        run_pair(without, asymmetric));
        check(bad.error.find("symmetric") != std::string::npos,
              name + " asymmetric input is rejected: " + bad.error);
        expect_same_run(name + " after a rejection",
                        run_pair(with, second_matrix()),
                        run_pair(without, second_matrix()));
      } else {
        expect_same_run(name, run_pair(with, big), run_pair(without, big));
      }
    }
  }

  // What the pass refuses.
  const auto refuses = [](const std::string& what, int n, uint16_t first,
                          bool two_matrices, bool same_opcode = false) {
    int readers = -1;
    check(
        eigen_share_pairs(n, first, two_matrices, &readers, same_opcode) == 0 &&
            readers == 0,
        "refuses " + what);
  };
  for (const int n : {0, 1})
    refuses("n = " + std::to_string(n), n, OP_EIGENVALUES_SYM, false);
  refuses("two different matrices", 3, OP_EIGENVALUES_SYM, true);
  refuses("two ops with the same opcode", 3, OP_EIGENVALUES_SYM, false, true);
}

// ---- the same, through lowering of a Stan model ---------------------------

using stanli_test::slurp;

// The calls that read a shared decomposition in a compiled model's log
// density program, before autodiff.
int fixture_readers(const std::string& stem) {
  using namespace stanli;
  const CompiledModel cm = compile_model(
      slurp("tests/fixtures/" + stem + ".mir"),
      DataMap::from_json(slurp("tests/fixtures/" + stem + ".json")));
  int count = 0;
  for (const ir::KernelSite* site : testutil::direct_sites(cm.program))
    count += (site->opcode == OP_EIGENVALUES_SYM ||
              site->opcode == OP_EIGENVECTORS_SYM) &&
             (site->variant & kEigFromPair) != 0;
  return count;
}

void check_fixture(const std::string& stem, int want_readers) {
  const int readers = fixture_readers(stem);
  check(readers == want_readers, stem + ": " + std::to_string(readers) +
                                     " readers, want " +
                                     std::to_string(want_readers));
}

}  // namespace

void check_matprop_lattice() {
  using namespace stanli;
  using namespace stanli::ir;

  const auto make_site = [](uint16_t opcode, uint8_t variant,
                            std::vector<int32_t> idata,
                            std::vector<int64_t> in_len) {
    KernelSite s;
    s.opcode = opcode;
    s.variant = variant;
    s.n_in = static_cast<int>(in_len.size());
    for (size_t i = 0; i < in_len.size(); ++i) s.in_len[i] = in_len[i];
    s.idata = std::move(idata);
    return s;
  };
  const auto emit_k = [&](Module& m, Builder& b, KernelSite s,
                          std::initializer_list<ValueId> ins, Type out_t) {
    const uint32_t si = static_cast<uint32_t>(m.sites.size());
    m.sites.push_back(std::move(s));
    return b.emit1(OpKind::CallKernel,
                   static_cast<uint16_t>(KernelCall::Forward), ins, out_t, si);
  };
  const auto find_variant = [&](const Module& m, uint32_t fn_idx,
                                uint16_t opcode, int nth = 0) -> int {
    int seen = 0;
    for (OpId oi : m.region(m.functions[fn_idx].body).ops) {
      const Op op = m.op(oi);
      if (op.kind == OpKind::CallKernel && op.aux < m.sites.size() &&
          m.sites[op.aux].opcode == opcode) {
        if (seen++ == nth) return m.sites[op.aux].variant;
      }
    }
    return -1;
  };
  const auto emit_const = [&](Module& m, Builder& b, Type t,
                              const std::vector<double>& vals) {
    const uint32_t at = static_cast<uint32_t>(m.pool.size());
    m.pool.insert(m.pool.end(), vals.begin(), vals.end());
    t.flags = kData;
    return b.emit1(OpKind::Const, 0, {}, t, at);
  };

  const int32_t n = 32;
  const Type mat_t = Type::mat(n, n);
  const Type vec_t = Type::vec(n);
  const Type sc_t = Type::scalar();

  // 1) cholesky_factor_corr -> OP_GEMM(L, B) gets kGemmLeftLowerTri (no full
  //    adj flag because cholesky_corr_bwd ignores strict upper).
  //    sigma * L -> OP_GEMM(sigma * L, B) gets kGemmLeftLowerTri |
  //    kGemmCheckLeftFinite | kGemmFullTriAdj.
  //    transpose(L) -> OP_GEMM(B, L') gets kGemmRightUpperTri.
  //    32x1 OP_GEMM(L, z) stays variant 0 (preserves jit_veclift_linalg
  //    inline micro-kernels).
  {
    Module m;
    Builder b(m);
    const uint32_t fi = b.begin_function(FunctionRole::LogProb);
    const int32_t raw_len = n * (n - 1) / 2;
    const ValueId raw = emit_const(m, b, Type::vec(raw_len),
                                   std::vector<double>((size_t)raw_len, 0.1));
    const ValueId B =
        emit_const(m, b, mat_t, std::vector<double>((size_t)(n * n), 1.0));
    const ValueId B1 =
        emit_const(m, b, Type::mat(n, 1), std::vector<double>((size_t)n, 1.0));
    const ValueId sigma_c = emit_const(m, b, sc_t, {2.0});
    const ValueId sigma_p = b.param(sc_t);
    const ValueId L = emit_k(
        m, b, make_site(OP_CONSTRAIN_CHOL_CORR, 0, {1, raw_len, n}, {raw_len}),
        {raw}, mat_t);
    const ValueId P0 = emit_k(
        m, b, make_site(OP_GEMM, 0, {n, n, n}, {n * n, n * n}), {L, B}, mat_t);
    const ValueId sL_c =
        b.emit1(OpKind::Binary, (uint16_t)BinaryOp::Mul, {sigma_c, L}, mat_t);
    const ValueId P1 =
        emit_k(m, b, make_site(OP_GEMM, 0, {n, n, n}, {n * n, n * n}),
               {sL_c, B}, mat_t);
    const ValueId sL_p =
        b.emit1(OpKind::Binary, (uint16_t)BinaryOp::Mul, {sigma_p, L}, mat_t);
    const ValueId P2 =
        emit_k(m, b, make_site(OP_GEMM, 0, {n, n, n}, {n * n, n * n}),
               {sL_p, B}, mat_t);
    const ValueId Lt =
        emit_k(m, b, make_site(OP_TRANSPOSE, 0, {n, n}, {n * n}), {L}, mat_t);
    const ValueId P3 = emit_k(
        m, b, make_site(OP_GEMM, 0, {n, n, n}, {n * n, n * n}), {B, Lt}, mat_t);
    const ValueId P4 =
        emit_k(m, b, make_site(OP_GEMM, 0, {n, n, 1}, {n * n, n}), {L, B1},
               Type::mat(n, 1));
    b.set_results({P0, P1, P2, P3, P4});
    PassOptions opt;
    opt.dce = false;
    opt.cse = false;
    opt.const_fold = false;
    opt.licm = false;
    opt.store_forward = false;
    opt.unswitch = false;
    opt.vectorize_for_interp = false;
    opt.eigen_share = false;
    opt.target_sums = false;
    opt.gp_cov_fusion = false;
    run_stanlir_passes(m, fi, opt);
    check(find_variant(m, fi, OP_GEMM, 0) == kGemmLeftLowerTri,
          "MatProp chol_corr -> kGemmLeftLowerTri");
    check(find_variant(m, fi, OP_GEMM, 1) ==
              (kGemmLeftLowerTri | kGemmFullTriAdj),
          "MatProp const sigma * L -> kGemmLeftLowerTri | kGemmFullTriAdj");
    check(find_variant(m, fi, OP_GEMM, 2) ==
              (kGemmLeftLowerTri | kGemmCheckLeftFinite | kGemmFullTriAdj),
          "MatProp param sigma * L -> kGemmLeftLowerTri | kGemmCheckLeftFinite "
          "| kGemmFullTriAdj");
    check(find_variant(m, fi, OP_GEMM, 3) == kGemmRightUpperTri,
          "MatProp transpose(L) -> kGemmRightUpperTri");
    check(find_variant(m, fi, OP_GEMM, 4) == 0,
          "MatProp 32x1 L*z stays variant 0 for veclift");
  }

  // 2) Const exact-symmetric matrix -> OP_CHOLESKY gets kCholKnownSymmetric
  //    and OP_QUAD_FORM_SYM gets kQfsExactSym.
  //    diag_matrix -> kMatExactSym & kMatLowerTri & kMatUpperTri.
  {
    Module m;
    Builder b(m);
    const uint32_t fi = b.begin_function(FunctionRole::LogProb);
    std::vector<double> sym((size_t)(n * n), 0.25);
    for (int i = 0; i < n; ++i) sym[(size_t)(i + i * n)] = 2.0;
    const ValueId S = emit_const(m, b, mat_t, sym);
    const ValueId B =
        emit_const(m, b, mat_t, std::vector<double>((size_t)(n * n), 1.0));
    const ValueId d =
        emit_const(m, b, vec_t, std::vector<double>((size_t)n, 1.0));
    const ValueId D =
        emit_k(m, b, make_site(OP_DIAG_MATRIX, 0, {n}, {n}), {d}, mat_t);
    const ValueId C0 =
        emit_k(m, b, make_site(OP_CHOLESKY, 0, {n}, {n * n}), {S}, mat_t);
    const ValueId Q0 =
        emit_k(m, b, make_site(OP_QUAD_FORM_SYM, 0, {n, n}, {n * n, n * n}),
               {S, B}, mat_t);
    const ValueId C1 =
        emit_k(m, b, make_site(OP_CHOLESKY, 0, {n}, {n * n}), {Q0}, mat_t);
    const ValueId P = emit_k(
        m, b, make_site(OP_GEMM, 0, {n, n, n}, {n * n, n * n}), {D, B}, mat_t);
    b.set_results({C0, C1, P});
    PassOptions opt;
    opt.dce = false;
    opt.cse = false;
    opt.const_fold = false;
    opt.licm = false;
    opt.store_forward = false;
    opt.unswitch = false;
    opt.vectorize_for_interp = false;
    opt.eigen_share = false;
    opt.target_sums = false;
    opt.gp_cov_fusion = false;
    run_stanlir_passes(m, fi, opt);
    check(find_variant(m, fi, OP_CHOLESKY, 0) == kCholKnownSymmetric,
          "MatProp const sym -> kCholKnownSymmetric");
    check(find_variant(m, fi, OP_QUAD_FORM_SYM, 0) == kQfsExactSym,
          "MatProp const sym -> kQfsExactSym");
    check(find_variant(m, fi, OP_CHOLESKY, 1) == kCholKnownSymmetric,
          "MatProp quad_form_sym -> kCholKnownSymmetric");
    check(find_variant(m, fi, OP_GEMM, 0) == kGemmLeftLowerTri,
          "MatProp diag_matrix -> kGemmLeftLowerTri");
  }

  // 3) Flat rank-1 Type::vec(n * n) IR (matching stanlir_lower_mir output):
  //    OP_GP_COV -> OP_CHOLESKY -> OP_GEMM(L, B) and OP_DIAG_MATRIX ->
  //    OP_QUAD_FORM_SYM must propagate MatProp identically.
  {
    Module m;
    Builder b(m);
    const uint32_t fi = b.begin_function(FunctionRole::LogProb);
    const Type flat_mat = Type::vec(n * n);
    const ValueId x =
        emit_const(m, b, vec_t, std::vector<double>((size_t)n, 0.5));
    const ValueId s = emit_const(m, b, sc_t, {1.0});
    const ValueId B =
        emit_const(m, b, flat_mat, std::vector<double>((size_t)(n * n), 1.0));
    const ValueId K = emit_k(m, b, make_site(OP_GP_COV, 0, {n, 1}, {n, 1, 1}),
                             {x, s, s}, flat_mat);
    const ValueId L =
        emit_k(m, b, make_site(OP_CHOLESKY, 0, {n}, {n * n}), {K}, flat_mat);
    const ValueId P =
        emit_k(m, b, make_site(OP_GEMM, 0, {n, n, n}, {n * n, n * n}), {L, B},
               flat_mat);
    const ValueId Q =
        emit_k(m, b, make_site(OP_QUAD_FORM_SYM, 0, {n, n}, {n * n, n * n}),
               {K, B}, flat_mat);
    b.set_results({P, Q});
    PassOptions opt;
    opt.dce = false;
    opt.cse = false;
    opt.const_fold = false;
    opt.licm = false;
    opt.store_forward = false;
    opt.unswitch = false;
    opt.vectorize_for_interp = false;
    opt.eigen_share = false;
    opt.target_sums = false;
    opt.gp_cov_fusion = false;
    run_stanlir_passes(m, fi, opt);
    check(find_variant(m, fi, OP_CHOLESKY, 0) == kCholKnownSymmetric,
          "MatProp rank-1 GP_COV -> kCholKnownSymmetric");
    check(find_variant(m, fi, OP_GEMM, 0) == kGemmLeftLowerTri,
          "MatProp rank-1 CHOLESKY -> kGemmLeftLowerTri");
    check(find_variant(m, fi, OP_QUAD_FORM_SYM, 0) == kQfsExactSym,
          "MatProp rank-1 GP_COV -> kQfsExactSym");
  }

  // 4) Non-Const Sin/InvLogit scale (value_never_inf == true, but may be NaN!)
  //    must retain kGemmCheckLeftFinite on diag_pre_multiply(v, L) -> GEMM.
  {
    Module m;
    Builder b(m);
    const uint32_t fi = b.begin_function(FunctionRole::LogProb);
    const Type flat_mat = Type::vec(n * n);
    const ValueId p = b.param(vec_t);
    const ValueId v = b.unary(UnaryOp::InvLogit, p);
    const int32_t raw_len = n * (n - 1) / 2;
    const ValueId raw = emit_const(m, b, Type::vec(raw_len),
                                   std::vector<double>((size_t)raw_len, 0.1));
    const ValueId B =
        emit_const(m, b, flat_mat, std::vector<double>((size_t)(n * n), 1.0));
    const ValueId L = emit_k(
        m, b, make_site(OP_CONSTRAIN_CHOL_CORR, 0, {1, raw_len, n}, {raw_len}),
        {raw}, flat_mat);
    const ValueId DL =
        emit_k(m, b, make_site(OP_DIAG_MULTIPLY, 0, {n, n}, {n, n * n}), {v, L},
               flat_mat);
    const ValueId P =
        emit_k(m, b, make_site(OP_GEMM, 0, {n, n, n}, {n * n, n * n}), {DL, B},
               flat_mat);
    b.set_results({P});
    PassOptions opt;
    opt.dce = false;
    opt.cse = false;
    opt.const_fold = false;
    opt.licm = false;
    opt.store_forward = false;
    opt.unswitch = false;
    opt.vectorize_for_interp = false;
    opt.eigen_share = false;
    opt.target_sums = false;
    opt.gp_cov_fusion = false;
    run_stanlir_passes(m, fi, opt);
    check(find_variant(m, fi, OP_GEMM, 0) ==
              (kGemmLeftLowerTri | kGemmCheckLeftFinite | kGemmFullTriAdj),
          "MatProp InvLogit(param) diag_pre_multiply retains "
          "kGemmCheckLeftFinite");
  }
}

int main() {
  using namespace stanli;
  const MatD a = first_matrix();
  const MatD b = second_matrix();

  // Eigen's full and EigenvaluesOnly paths must agree bitwise before the
  // eigenvalues kernel may retain vectors from the full decomposition.
  check_full_solver_value_parity(a, "3x3 a");
  check_full_solver_value_parity(b, "3x3 b");
  MatD r(30, 30);
  for (int j = 0; j < r.cols(); ++j)
    for (int i = 0; i < r.rows(); ++i)
      r(i, j) = std::sin(0.13 * (i + 1) * (j + 2)) + 0.01 * (i - j);
  MatD big = r * r.transpose();
  big.diagonal().array() += 0.5;
  check_full_solver_value_parity(big, "30x30");

  Runner vals(OP_EIGENVALUES_SYM, 3);
  Runner vecs(OP_EIGENVECTORS_SYM, 3);
  compare_value_only(OP_EIGENVALUES_SYM, "eigenvalues", vals, a);
  compare_value_only(OP_EIGENVECTORS_SYM, "eigenvectors", vecs, a);
  compare(OP_EIGENVALUES_SYM, "eigenvalues first", vals, a);
  compare(OP_EIGENVECTORS_SYM, "eigenvectors first", vecs, a);
  // Reuse the same Executors in both directions.  This catches scratch that
  // is only initialized once as well as a partial overwrite on a later run.
  compare(OP_EIGENVALUES_SYM, "eigenvalues second", vals, b);
  compare(OP_EIGENVECTORS_SYM, "eigenvectors second", vecs, b);
  compare(OP_EIGENVALUES_SYM, "eigenvalues repeat", vals, a);
  compare(OP_EIGENVECTORS_SYM, "eigenvectors repeat", vecs, a);

  MatD scalar(1, 1);
  scalar(0, 0) = 2.75;
  Runner scalar_vals(OP_EIGENVALUES_SYM, 1);
  Runner scalar_vecs(OP_EIGENVECTORS_SYM, 1);
  compare(OP_EIGENVALUES_SYM, "eigenvalues 1x1", scalar_vals, scalar);
  compare(OP_EIGENVECTORS_SYM, "eigenvectors 1x1", scalar_vecs, scalar);

  // Real kronecker_gp shape: this exercises Eigen's blocked products over
  // CMap operands in both native pullbacks, not just scalar-size kernels.
  Runner big_vals(OP_EIGENVALUES_SYM, 30);
  Runner big_vecs(OP_EIGENVECTORS_SYM, 30);
  compare(OP_EIGENVALUES_SYM, "eigenvalues 30x30", big_vals, big);
  compare(OP_EIGENVECTORS_SYM, "eigenvectors 30x30", big_vecs, big);
  check_scratch_sizes();

  // Repeated eigenvalues are non-differentiable and must propagate non-finite
  // gradients matching Stan Math (kronecker_gp point 2).
  {
    MatD rep = MatD::Identity(4, 4);
    Runner rep_vecs(OP_EIGENVECTORS_SYM, 4);
    const std::vector<double> w = weights(16);
    const Result got = rep_vecs.run(rep, w);
    const std::vector<double> want =
        reference_grad(OP_EIGENVECTORS_SYM, rep, w);
    bool saw_nonfinite = false;
    for (size_t i = 0; i < got.grad.size(); ++i) {
      if (!std::isfinite(got.grad[i])) saw_nonfinite = true;
      check(std::isfinite(got.grad[i]) == std::isfinite(want[i]),
            "eigenvectors repeated eigenvalue finiteness[" + std::to_string(i) +
                "]");
    }
    check(saw_nonfinite,
          "eigenvectors repeated eigenvalue produced non-finite");
  }

  check_shared_pair();
  check_fixture("eigen_pair", 1);
  check_fixture("eigen_pair_store", 0);
  check_fixture("eigen_pair_loop", 0);
  check_matprop_lattice();

  return finish("test_eigen");
}
