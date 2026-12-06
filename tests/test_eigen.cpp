// Symmetric eigendecomposition kernels retain the decomposition their
// pullbacks need.  Pin the forward values and native pullbacks against the
// exact stan-math calls, including reuse of one Executor: stale eigenvectors
// or eigenvalues in scratch produce a plausible but wrong second gradient.
#include "env_helpers.hpp"
#include "expect.hpp"

#include <stanli/compile.hpp>
#include <stanli/data.hpp>
#include <stanli/eigen_share.hpp>
#include <stanli/graph.hpp>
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

stanli::Graph one_eigen_graph(uint16_t opcode, int n) {
  using namespace stanli;
  const int out_len = opcode == OP_EIGENVALUES_SYM ? n : n * n;
  Graph g;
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
  stanli::Executor ex_;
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
  for (size_t i = 0; i < got.grad.size(); ++i)
    expect_eq(name + " grad[" + std::to_string(i) + "]", got.grad[i],
              want_grad[i]);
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
  Slot slots[] = {{0, 9, true}, {0, 3, false}, {0, 9, false}};
  Op vals;
  vals.opcode = OP_EIGENVALUES_SYM;
  vals.in[0] = 0;
  vals.n_in = 1;
  vals.out = 1;
  vals.idata = n_data;
  vals.n_idata = 1;
  Op vecs = vals;
  vecs.opcode = OP_EIGENVECTORS_SYM;
  vecs.out = 2;
  const Kernel* kv = find_kernel(OP_EIGENVALUES_SYM);
  const Kernel* kV = find_kernel(OP_EIGENVECTORS_SYM);
  check(kv && kv->scratch_size, "eigenvalues scratch callback");
  check(kV && kV->scratch_size, "eigenvectors scratch callback");
  if (kv && kv->scratch_size)
    check(kv->scratch_size(vals, slots) == 9,
          "eigenvalues retain n*n eigenvectors");
  if (kV && kV->scratch_size)
    check(kV->scratch_size(vecs, slots) == 3,
          "eigenvectors retain n eigenvalues");
  n_data[0] = 0;
  if (kv && kv->scratch_size)
    check(kv->scratch_size(vals, slots) == 0, "zero eigenvalues scratch");
  if (kV && kV->scratch_size)
    check(kV->scratch_size(vecs, slots) == 0, "zero eigenvectors scratch");
}

// ---- one decomposition shared by a pair (eigen_share.cpp) -----------------

// Slots: A (parameter), the weights of the values and of the vectors, the two
// outputs, two dot products and their sum.
stanli::Graph pair_graph(int n, bool values_first) {
  using namespace stanli;
  Graph g;
  const int a = g.add_slot(n * n, true);
  const int w_values = g.add_slot(n, false);
  const int w_vectors = g.add_slot(n * n, false);
  const int values = g.add_slot(n, false);
  const int vectors = g.add_slot(n * n, false);
  const int d1 = g.add_slot(1, false), d2 = g.add_slot(1, false);
  const int lp = g.add_slot(1, false);
  if (values_first) {
    g.add_op(OP_EIGENVALUES_SYM, {a}, values, {n});
    g.add_op(OP_EIGENVECTORS_SYM, {a}, vectors, {n});
  } else {
    g.add_op(OP_EIGENVECTORS_SYM, {a}, vectors, {n});
    g.add_op(OP_EIGENVALUES_SYM, {a}, values, {n});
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

PairRun run_pair(stanli::Executor& ex, const MatD& a) {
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

int readers(const stanli::Graph& g) {
  int count = 0;
  for (const auto& op : g.ops)
    count += (op.opcode == stanli::OP_EIGENVALUES_SYM ||
              op.opcode == stanli::OP_EIGENVECTORS_SYM) &&
             (op.variant & stanli::kEigFromPair) != 0;
  return count;
}

// The fields that the pass may change, plus the slot count.
std::vector<int64_t> signature(const stanli::Graph& g) {
  std::vector<int64_t> sig{(int64_t)g.slots.size()};
  for (const auto& op : g.ops) {
    sig.insert(sig.end(), {op.opcode, op.variant, op.out, op.out2, op.n_in});
    sig.insert(sig.end(), op.in, op.in + 6);
  }
  return sig;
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
      Graph shared = pair_graph(n, values_first);
      check(share_symmetric_eigensolves(shared) == 1,
            order + " n=" + std::to_string(n) + ": one reader");
      const Op& owner = shared.ops[0];
      const Op& reader = shared.ops[1];
      check(owner.out2 >= 0 && reader.n_in == 3 &&
                reader.variant == kEigFromPair && reader.in[0] == owner.in[0],
            order + ": owner has out2, reader reads it");
      check(shared.slots[(size_t)owner.out2].len ==
                (values_first ? (int64_t)n * n : (int64_t)n),
            order + ": out2 holds the half the owner keeps in scratch");
      Executor with(std::move(shared));
      Executor without(pair_graph(n, values_first));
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

  // What the pass refuses: each graph must come back unchanged.
  const auto refuses = [](const std::string& what, Graph g) {
    const std::vector<int64_t> before = signature(g);
    check(share_symmetric_eigensolves(g) == 0 && signature(g) == before,
          "refuses " + what);
  };
  for (const int n : {0, 1}) {
    Graph g;
    const int a = g.add_slot(n * n, true);
    const int v = g.add_slot(n, false), V = g.add_slot(n * n, false);
    g.add_op(OP_EIGENVALUES_SYM, {a}, v, {n});
    g.add_op(OP_EIGENVECTORS_SYM, {a}, V, {n});
    g.result_slot = v;
    refuses("n = " + std::to_string(n), g);
  }
  {
    // A store to A between the two: A has two writers.
    Graph g;
    const int p = g.add_slot(9, true), a = g.add_slot(9, false);
    const int v = g.add_slot(3, false), V = g.add_slot(9, false);
    g.add_op(OP_EXPV, {p}, a);
    g.add_op(OP_EIGENVALUES_SYM, {a}, v, {3});
    g.add_op(OP_EXPV, {p}, a);
    g.add_op(OP_EIGENVECTORS_SYM, {a}, V, {3});
    g.result_slot = v;
    refuses("a write to A between the two", g);
  }
  {
    Graph g;
    const int a = g.add_slot(9, true), b = g.add_slot(9, true);
    const int v = g.add_slot(3, false), V = g.add_slot(9, false);
    g.add_op(OP_EIGENVALUES_SYM, {a}, v, {3});
    g.add_op(OP_EIGENVECTORS_SYM, {b}, V, {3});
    g.result_slot = v;
    refuses("two different matrices", g);
  }
  {
    // The first op's output has a second writer, so it cannot be an owner.
    Graph g = pair_graph(3, true);
    g.add_op(OP_EXPV, {1}, g.ops[0].out);
    refuses("an owner whose output has two writers", g);
  }
  {
    Graph g = pair_graph(3, true);
    g.ops[1].primal_source = g.ops[1].out;
    refuses("an op whose primal CSE shares", g);
  }
  {
    Graph g = pair_graph(3, true);
    g.ops[1].opcode = OP_EIGENVALUES_SYM;
    g.slots[(size_t)g.ops[1].out].len = 3;
    refuses("two ops with the same opcode", g);
  }
}

// ---- the same, through lowering of a Stan model ---------------------------

std::string slurp(const std::string& path) {
  std::ifstream in(path);
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

struct FixtureRun {
  std::vector<double> bytes;  // lp and gradient at each point, value_only lp
  int readers = 0;
  int wa_readers = 0;
  int loops = 0;
};

FixtureRun run_fixture(const std::string& stem, bool share,
                       const char* structured) {
  using namespace stanli;
  if (!share) test_setenv("STANLI_NO_EIGEN_SHARE", "1", 1);
  if (structured) test_setenv("STANLI_STRUCTURED_LOOPS", structured, 1);
  CompiledModel cm;
  try {
    cm = compile_model(
        slurp("tests/fixtures/" + stem + ".mir"),
        DataMap::from_json(slurp("tests/fixtures/" + stem + ".json")));
  } catch (...) {
    test_unsetenv("STANLI_NO_EIGEN_SHARE");
    test_unsetenv("STANLI_STRUCTURED_LOOPS");
    throw;
  }
  test_unsetenv("STANLI_NO_EIGEN_SHARE");
  test_unsetenv("STANLI_STRUCTURED_LOOPS");
  FixtureRun out;
  out.readers = readers(cm.graph);
  if (cm.write_array) out.wa_readers = readers(cm.write_array->graph);
  for (const auto& op : cm.graph.ops) out.loops += op.opcode == OP_LOOP;
  Executor ex(std::move(cm.graph));
  cm.bind(ex);
  const int64_t n = ex.n_params();
  std::vector<double> grad((size_t)n);
  for (const double scale : {0.1, -0.35}) {
    for (int64_t k = 0; k < n; ++k)
      ex.params_data()[k] = scale * std::sin(0.7 * (double)(k + 1));
    out.bytes.push_back(ex.gradient(grad.data()));
    out.bytes.insert(out.bytes.end(), grad.begin(), grad.end());
    out.bytes.push_back(ex.forward_value_only());
  }
  return out;
}

void check_fixture(const std::string& stem, int want_readers,
                   const char* structured = nullptr) {
  // STANLI_STRUCTURED_LOOPS is a developer switch: a build without the
  // switches ignores it, so the forced-loop case has nothing to check there.
  if (structured && !debug_switches_available()) return;
  const std::string name =
      stem + (structured ? std::string(" structured=") + structured : "");
  const FixtureRun on = run_fixture(stem, true, structured);
  check(on.readers == want_readers, name + ": " + std::to_string(on.readers) +
                                        " readers, want " +
                                        std::to_string(want_readers));
  check(on.wa_readers == 0, name + ": the write_array graph is unchanged");
  if (structured) check(on.loops > 0, name + ": the loop stays one op");
  if (!debug_switches_available()) return;
  const FixtureRun off = run_fixture(stem, false, structured);
  check(off.readers == 0, name + ": STANLI_NO_EIGEN_SHARE turns it off");
  check(same_bytes(on.bytes, off.bytes),
        name + ": lp and gradient bytes with the pass on and off");
}

}  // namespace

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

  check_shared_pair();
  check_fixture("eigen_pair", 1);
  check_fixture("eigen_pair_store", 0);
  check_fixture("eigen_pair_loop", 0);
  check_fixture("eigen_pair_loop", 0, "force");

  return finish("test_eigen");
}
