// Unit and real-coordinate finite-difference AD tests for P1-B complex
// linear algebra kernels:
//   OP_COMPLEX_FFT, OP_COMPLEX_MDIVIDE_RIGHT, OP_SOLVE_SYLVESTER,
//   OP_COMPLEX_SCHUR, OP_COMPLEX_EIGEN, OP_COMPLEX_EIGEN_SYM, OP_COMPLEX_SVD.
#include "../runtime/kernels/complex_linalg_common.hpp"

#include <stanli/kernel_call.hpp>
#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>

#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <Eigen/SVD>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace stanli;
using namespace stanli::cx_linalg;

namespace {

int g_failures = 0;

void expect(const std::string& name, bool ok, const std::string& detail = "") {
  if (!ok) {
    ++g_failures;
    std::printf("FAIL %s%s%s\n", name.c_str(), detail.empty() ? "" : ": ",
                detail.c_str());
  }
}

void expect_near(const std::string& name, double got, double want, double tol) {
  const double err = std::abs(got - want);
  if (!(err <= tol) || !std::isfinite(got)) {
    ++g_failures;
    std::printf("FAIL %s: got %.12g want %.12g (err=%.3e tol=%.3e)\n",
                name.c_str(), got, want, err, tol);
  }
}

template <typename Fn>
void expect_throws(const std::string& name, Fn&& fn) {
  bool threw = false;
  try {
    fn();
  } catch (const std::exception&) {
    threw = true;
  }
  expect(name, threw, "expected exception");
}

struct BufPair {
  std::vector<double> re;
  std::vector<double> im;
  void resize(size_t n, double v = 0.0) {
    re.assign(n, v);
    im.assign(n, v);
  }
  MatXcd to_mat(int64_t r, int64_t c) const {
    return unpack_mat(re.data(), im.data(), r, c);
  }
  static BufPair from_mat(const MatXcd& m) {
    BufPair bp;
    bp.resize(static_cast<size_t>(m.size()));
    pack_mat(m, bp.re.data(), bp.im.data());
    return bp;
  }
};

// Runs a registered kernel forward + backward with explicit buffers.
void run_kernel(uint16_t op, uint8_t variant, const std::vector<int>& idata,
                const std::vector<Desc>& ins, std::vector<double>& out,
                std::vector<double>& scratch,
                const std::vector<Desc>* in_adjs = nullptr,
                const std::vector<double>* out_adj = nullptr,
                bool run_bwd = false) {
  const Kernel* kern = find_kernel(op);
  if (kern == nullptr)
    throw std::runtime_error(std::string("missing kernel ") + opcode_name(op));

  KernelShape shape;
  shape.opcode = op;
  shape.variant = variant;
  shape.n_in = static_cast<int>(ins.size());
  for (int i = 0; i < shape.n_in; ++i) shape.in_len[i] = ins[i].len;
  shape.out_len = static_cast<int64_t>(out.size());
  shape.idata = idata.data();
  shape.n_idata = static_cast<int64_t>(idata.size());

  const int64_t need = kern->scratch_size ? kern->scratch_size(shape) : 0;
  scratch.assign(static_cast<size_t>(std::max<int64_t>(0, need)), 0.0);

  EvalState es;
  es.values_only = false;
  ScratchArena arena;
  es.work = &arena;

  KernelCtx ctx;
  ctx.n_in = shape.n_in;
  for (int i = 0; i < shape.n_in; ++i) ctx.in[i] = ins[i];
  ctx.out = {out.empty() ? nullptr : out.data(),
             static_cast<int64_t>(out.size())};
  ctx.variant = variant;
  ctx.scratch = scratch.empty() ? nullptr : scratch.data();
  ctx.idata = idata.data();
  ctx.n_idata = static_cast<int64_t>(idata.size());
  ctx.eval_state = &es;

  kern->forward(ctx);

  if (run_bwd) {
    if (in_adjs != nullptr) {
      for (size_t i = 0; i < in_adjs->size(); ++i)
        ctx.in_adj[i] = (*in_adjs)[i];
    }
    if (out_adj != nullptr) {
      ctx.out_adj_vec = {const_cast<double*>(out_adj->data()),
                         static_cast<int64_t>(out_adj->size())};
    }
    kern->backward(ctx);
  }
}

// Checks analytic gradient vector against central finite differences.
void check_fd(
    const std::string& label,
    const std::function<double(const std::vector<double>&)>& eval_loss,
    const std::vector<double>& x0, const std::vector<double>& analytic,
    double eps = 1e-6, double tol = 1e-5) {
  for (size_t i = 0; i < x0.size(); ++i) {
    auto xp = x0;
    auto xm = x0;
    xp[i] += eps;
    xm[i] -= eps;
    const double fd = (eval_loss(xp) - eval_loss(xm)) / (2.0 * eps);
    expect_near(label + "[" + std::to_string(i) + "]", analytic[i], fd, tol);
  }
}

// ---- Family 1: OP_COMPLEX_FFT --------------------------------------------
void test_fft() {
  // 1D explicit DFT + roundtrip + FD with non-real complex seed.
  {
    const int n = 5;
    std::vector<double> xr = {1.2, -0.7, 0.4, 2.1, -1.5};
    std::vector<double> xi = {0.3, 1.1, -0.9, 0.2, 0.6};
    std::vector<int> idata = {n, 1};
    std::vector<double> y(2 * n), xrec(2 * n), scratch;
    run_kernel(OP_COMPLEX_FFT, kFft1D, idata, {{xr.data(), n}, {xi.data(), n}},
               y, scratch);
    run_kernel(OP_COMPLEX_FFT, kInvFft1D, idata,
               {{y.data(), n}, {y.data() + n, n}}, xrec, scratch);

    const double pi2 = 2.0 * std::acos(-1.0);
    for (int k = 0; k < n; ++k) {
      Cplx ref(0.0, 0.0);
      for (int j = 0; j < n; ++j) {
        const double ang = -pi2 * k * j / n;
        ref += Cplx(xr[j], xi[j]) * Cplx(std::cos(ang), std::sin(ang));
      }
      expect_near("fft1d re", y[k], ref.real(), 1e-12);
      expect_near("fft1d im", y[n + k], ref.imag(), 1e-12);
      expect_near("ifft1d roundtrip re", xrec[k], xr[k], 1e-12);
      expect_near("ifft1d roundtrip im", xrec[n + k], xi[k], 1e-12);
    }

    // FD check for fft1d and inv_fft1d with non-real complex seed.
    std::vector<double> g = {0.7,  -1.2, 0.5, 0.3,  -0.8,
                             -0.4, 0.9,  1.1, -0.6, 0.2};
    for (uint8_t mode : {kFft1D, kInvFft1D}) {
      std::vector<double> x0(xr.begin(), xr.end());
      x0.insert(x0.end(), xi.begin(), xi.end());
      std::vector<double> adj_r(n, 0.0), adj_i(n, 0.0), out(2 * n);
      std::vector<Desc> inadjs = {{adj_r.data(), n}, {adj_i.data(), n}};
      run_kernel(OP_COMPLEX_FFT, mode, idata,
                 {{x0.data(), n}, {x0.data() + n, n}}, out, scratch, &inadjs,
                 &g, true);
      std::vector<double> anal = adj_r;
      anal.insert(anal.end(), adj_i.begin(), adj_i.end());
      check_fd(
          mode == kFft1D ? "fft1d_fd" : "inv_fft1d_fd",
          [&](const std::vector<double>& x) {
            std::vector<double> o(2 * n), sc;
            run_kernel(OP_COMPLEX_FFT, mode, idata,
                       {{const_cast<double*>(x.data()), n},
                        {const_cast<double*>(x.data()) + n, n}},
                       o, sc);
            double s = 0.0;
            for (int i = 0; i < 2 * n; ++i) s += g[i] * o[i];
            return s;
          },
          x0, anal, 1e-6, 1e-7);
    }
  }

  // 2D roundtrip + FD with non-real complex seed.
  {
    const int r = 3, c = 4, len = r * c;
    std::vector<double> x0(2 * len);
    for (int i = 0; i < 2 * len; ++i)
      x0[i] = std::sin(0.7 * i + 0.3) + 0.2 * std::cos(1.3 * i);
    std::vector<int> idata = {r, c};
    std::vector<double> y(2 * len), xrec(2 * len), scratch;
    run_kernel(OP_COMPLEX_FFT, kFft2D, idata,
               {{x0.data(), len}, {x0.data() + len, len}}, y, scratch);
    run_kernel(OP_COMPLEX_FFT, kInvFft2D, idata,
               {{y.data(), len}, {y.data() + len, len}}, xrec, scratch);
    for (int i = 0; i < 2 * len; ++i)
      expect_near("fft2d roundtrip", xrec[i], x0[i], 1e-12);

    std::vector<double> g(2 * len);
    for (int i = 0; i < 2 * len; ++i) g[i] = std::cos(0.9 * i - 0.4);
    for (uint8_t mode : {kFft2D, kInvFft2D}) {
      std::vector<double> adj_r(len, 0.0), adj_i(len, 0.0), out(2 * len);
      std::vector<Desc> inadjs = {{adj_r.data(), len}, {adj_i.data(), len}};
      run_kernel(OP_COMPLEX_FFT, mode, idata,
                 {{x0.data(), len}, {x0.data() + len, len}}, out, scratch,
                 &inadjs, &g, true);
      std::vector<double> anal = adj_r;
      anal.insert(anal.end(), adj_i.begin(), adj_i.end());
      check_fd(
          mode == kFft2D ? "fft2d_fd" : "inv_fft2d_fd",
          [&](const std::vector<double>& x) {
            std::vector<double> o(2 * len), sc;
            run_kernel(OP_COMPLEX_FFT, mode, idata,
                       {{const_cast<double*>(x.data()), len},
                        {const_cast<double*>(x.data()) + len, len}},
                       o, sc);
            double s = 0.0;
            for (int i = 0; i < 2 * len; ++i) s += g[i] * o[i];
            return s;
          },
          x0, anal, 1e-6, 1e-6);
    }
  }

  // Empty & size-1 safety.
  for (uint8_t mode : {kFft1D, kInvFft1D, kFft2D, kInvFft2D}) {
    std::vector<double> out, sc;
    run_kernel(OP_COMPLEX_FFT, mode, {0, 0}, {{nullptr, 0}, {nullptr, 0}}, out,
               sc);
    run_kernel(OP_COMPLEX_FFT, mode, {0, 3}, {{nullptr, 0}, {nullptr, 0}}, out,
               sc);
    double r1 = 2.5, i1 = -1.25, ar = 0.0, ai = 0.0;
    out.assign(2, 0.0);
    std::vector<double> g = {0.3, -0.7};
    std::vector<Desc> inadjs = {{&ar, 1}, {&ai, 1}};
    run_kernel(OP_COMPLEX_FFT, mode, {1, 1}, {{&r1, 1}, {&i1, 1}}, out, sc,
               &inadjs, &g, true);
    expect_near("fft size-1 fwd re", out[0], r1, 1e-15);
    expect_near("fft size-1 fwd im", out[1], i1, 1e-15);
    expect_near("fft size-1 bwd re", ar, 0.3, 1e-15);
    expect_near("fft size-1 bwd im", ai, -0.7, 1e-15);
  }
}

// ---- Family 7: OP_COMPLEX_MDIVIDE_RIGHT ----------------------------------
void test_mdivide_right() {
  const int m = 2, n = 3;
  MatXcd B(m, n), A(n, n);
  B << Cplx(1.0, 0.4), Cplx(-0.5, 1.2), Cplx(0.8, -0.3), Cplx(0.2, -0.9),
      Cplx(1.5, 0.1), Cplx(-1.1, 0.7);
  A << Cplx(2.5, 0.3), Cplx(0.4, -0.8), Cplx(-0.3, 0.2), Cplx(0.1, 0.6),
      Cplx(1.9, -0.5), Cplx(0.7, 0.4), Cplx(-0.6, 0.1), Cplx(0.2, 0.9),
      Cplx(2.2, 0.2);

  BufPair bpB = BufPair::from_mat(B), bpA = BufPair::from_mat(A);
  std::vector<int> idata = {m, n, n, n};
  std::vector<double> out(2 * m * n), sc;
  const uint8_t var = kMdivideBComplex | kMdivideAComplex;
  run_kernel(OP_COMPLEX_MDIVIDE_RIGHT, var, idata,
             {{bpB.re.data(), m * n},
              {bpB.im.data(), m * n},
              {bpA.re.data(), n * n},
              {bpA.im.data(), n * n}},
             out, sc);
  MatXcd X = unpack_mat(out.data(), out.data() + m * n, m, n);
  MatXcd X_ref = Eigen::PartialPivLU<MatXcd>(A.transpose())
                     .solve(B.transpose())
                     .transpose();
  expect("mdivide_right matches Eigen LU(A^T)", (X - X_ref).norm() < 1e-12);
  expect("mdivide_right X*A == B", (X * A - B).norm() < 1e-12);

  // FD check on complex B and complex A (non-real seed G).
  std::vector<double> g(2 * m * n);
  for (int i = 0; i < 2 * m * n; ++i) g[i] = std::sin(1.1 * i + 0.2);
  BufPair adjB, adjA;
  adjB.resize(m * n);
  adjA.resize(n * n);
  std::vector<Desc> inadjs = {{adjB.re.data(), m * n},
                              {adjB.im.data(), m * n},
                              {adjA.re.data(), n * n},
                              {adjA.im.data(), n * n}};
  run_kernel(OP_COMPLEX_MDIVIDE_RIGHT, var, idata,
             {{bpB.re.data(), m * n},
              {bpB.im.data(), m * n},
              {bpA.re.data(), n * n},
              {bpA.im.data(), n * n}},
             out, sc, &inadjs, &g, true);
  std::vector<double> x0;
  x0.insert(x0.end(), bpB.re.begin(), bpB.re.end());
  x0.insert(x0.end(), bpB.im.begin(), bpB.im.end());
  x0.insert(x0.end(), bpA.re.begin(), bpA.re.end());
  x0.insert(x0.end(), bpA.im.begin(), bpA.im.end());
  std::vector<double> anal;
  anal.insert(anal.end(), adjB.re.begin(), adjB.re.end());
  anal.insert(anal.end(), adjB.im.begin(), adjB.im.end());
  anal.insert(anal.end(), adjA.re.begin(), adjA.re.end());
  anal.insert(anal.end(), adjA.im.begin(), adjA.im.end());
  check_fd(
      "mdivide_right_fd",
      [&](const std::vector<double>& x) {
        std::vector<double> o(2 * m * n), s;
        const double* p = x.data();
        run_kernel(OP_COMPLEX_MDIVIDE_RIGHT, var, idata,
                   {{const_cast<double*>(p), m * n},
                    {const_cast<double*>(p) + m * n, m * n},
                    {const_cast<double*>(p) + 2 * m * n, n * n},
                    {const_cast<double*>(p) + 2 * m * n + n * n, n * n}},
                   o, s);
        double sum = 0.0;
        for (int i = 0; i < 2 * m * n; ++i) sum += g[i] * o[i];
        return sum;
      },
      x0, anal, 1e-6, 1e-6);

  // Mixed real/complex check + error checks.
  std::vector<double> out_mix(2 * m * n);
  run_kernel(OP_COMPLEX_MDIVIDE_RIGHT, kMdivideAComplex, idata,
             {{bpB.re.data(), m * n},
              {nullptr, 0},
              {bpA.re.data(), n * n},
              {bpA.im.data(), n * n}},
             out_mix, sc);
  MatXcd X_mix = unpack_mat(out_mix.data(), out_mix.data() + m * n, m, n);
  expect("mdivide_right real B * complex A",
         (X_mix * A - B.real().cast<Cplx>()).norm() < 1e-12);
  expect_throws("mdivide_right non-square A", [&]() {
    std::vector<double> o, s;
    run_kernel(OP_COMPLEX_MDIVIDE_RIGHT, var, {2, 2, 2, 3},
               {{nullptr, 0}, {nullptr, 0}, {nullptr, 0}, {nullptr, 0}}, o, s);
  });
  expect_throws("mdivide_right dim mismatch", [&]() {
    std::vector<double> o, s;
    run_kernel(OP_COMPLEX_MDIVIDE_RIGHT, var, {2, 3, 2, 2},
               {{nullptr, 0}, {nullptr, 0}, {nullptr, 0}, {nullptr, 0}}, o, s);
  });
  // Empty.
  {
    std::vector<double> o, s;
    run_kernel(OP_COMPLEX_MDIVIDE_RIGHT, var, {2, 0, 0, 0},
               {{nullptr, 0}, {nullptr, 0}, {nullptr, 0}, {nullptr, 0}}, o, s);
  }
}

// ---- Family 6: OP_SOLVE_SYLVESTER ----------------------------------------
void test_sylvester() {
  const int m = 3, n = 2;
  MatXcd A(m, m), B(n, n), C(m, n);
  A << Cplx(2.1, 0.4), Cplx(-0.5, 0.2), Cplx(0.3, -0.7), Cplx(0.2, -0.3),
      Cplx(1.7, 0.9), Cplx(0.6, 0.1), Cplx(-0.4, 0.5), Cplx(0.1, -0.2),
      Cplx(3.0, -0.3);
  B << Cplx(1.5, -0.2), Cplx(0.4, 0.6), Cplx(-0.3, 0.1), Cplx(2.4, 0.5);
  C << Cplx(0.8, -0.5), Cplx(1.2, 0.3), Cplx(-0.6, 0.9), Cplx(0.4, -0.2),
      Cplx(1.1, 0.7), Cplx(-0.9, 0.4);

  BufPair bpA = BufPair::from_mat(A), bpB = BufPair::from_mat(B),
          bpC = BufPair::from_mat(C);
  std::vector<int> idata = {m, m, n, n, m, n};
  std::vector<double> out(2 * m * n), sc;
  run_kernel(OP_SOLVE_SYLVESTER, 0, idata,
             {{bpA.re.data(), m * m},
              {bpA.im.data(), m * m},
              {bpB.re.data(), n * n},
              {bpB.im.data(), n * n},
              {bpC.re.data(), m * n},
              {bpC.im.data(), m * n}},
             out, sc);
  MatXcd X = unpack_mat(out.data(), out.data() + m * n, m, n);
  expect("sylvester A*X + X*B == C", (A * X + X * B - C).norm() < 1e-12);

  // FD check on all 3 complex arguments.
  std::vector<double> g(2 * m * n);
  for (int i = 0; i < 2 * m * n; ++i) g[i] = std::cos(0.8 * i + 0.5);
  BufPair adjA, adjB, adjC;
  adjA.resize(m * m);
  adjB.resize(n * n);
  adjC.resize(m * n);
  std::vector<Desc> inadjs = {{adjA.re.data(), m * m}, {adjA.im.data(), m * m},
                              {adjB.re.data(), n * n}, {adjB.im.data(), n * n},
                              {adjC.re.data(), m * n}, {adjC.im.data(), m * n}};
  run_kernel(OP_SOLVE_SYLVESTER, 0, idata,
             {{bpA.re.data(), m * m},
              {bpA.im.data(), m * m},
              {bpB.re.data(), n * n},
              {bpB.im.data(), n * n},
              {bpC.re.data(), m * n},
              {bpC.im.data(), m * n}},
             out, sc, &inadjs, &g, true);
  std::vector<double> x0, anal;
  auto push_bp = [](std::vector<double>& v, const BufPair& b) {
    v.insert(v.end(), b.re.begin(), b.re.end());
    v.insert(v.end(), b.im.begin(), b.im.end());
  };
  push_bp(x0, bpA);
  push_bp(x0, bpB);
  push_bp(x0, bpC);
  push_bp(anal, adjA);
  push_bp(anal, adjB);
  push_bp(anal, adjC);
  check_fd(
      "sylvester_fd",
      [&](const std::vector<double>& x) {
        std::vector<double> o(2 * m * n), s;
        const double* p = x.data();
        const int mm = m * m, nn = n * n, mn = m * n;
        run_kernel(OP_SOLVE_SYLVESTER, 0, idata,
                   {{const_cast<double*>(p), mm},
                    {const_cast<double*>(p) + mm, mm},
                    {const_cast<double*>(p) + 2 * mm, nn},
                    {const_cast<double*>(p) + 2 * mm + nn, nn},
                    {const_cast<double*>(p) + 2 * mm + 2 * nn, mn},
                    {const_cast<double*>(p) + 2 * mm + 2 * nn + mn, mn}},
                   o, s);
        double sum = 0.0;
        for (int i = 0; i < 2 * mn; ++i) sum += g[i] * o[i];
        return sum;
      },
      x0, anal, 1e-6, 1e-6);

  // Real-only A,B,C combo + error checks + singular check.
  {
    std::vector<double> o(2 * m * n), s;
    run_kernel(OP_SOLVE_SYLVESTER, 0, idata,
               {{bpA.re.data(), m * m},
                {nullptr, 0},
                {bpB.re.data(), n * n},
                {nullptr, 0},
                {bpC.re.data(), m * n},
                {nullptr, 0}},
               o, s);
    MatXcd Xr = unpack_mat(o.data(), o.data() + m * n, m, n);
    expect("sylvester real combo",
           (A.real().cast<Cplx>() * Xr + Xr * B.real().cast<Cplx>() -
            C.real().cast<Cplx>())
                   .norm() < 1e-12);
  }
  expect_throws("sylvester singular", [&]() {
    MatXcd As = MatXcd::Identity(2, 2);
    MatXcd Bs = -MatXcd::Identity(2, 2);
    MatXcd Cs = MatXcd::Ones(2, 2);
    auto a = BufPair::from_mat(As), b = BufPair::from_mat(Bs),
         c = BufPair::from_mat(Cs);
    std::vector<double> o(8), s;
    run_kernel(OP_SOLVE_SYLVESTER, 0, {2, 2, 2, 2, 2, 2},
               {{a.re.data(), 4},
                {a.im.data(), 4},
                {b.re.data(), 4},
                {b.im.data(), 4},
                {c.re.data(), 4},
                {c.im.data(), 4}},
               o, s);
  });
  expect_throws("sylvester non-square A", [&]() {
    std::vector<double> o, s;
    run_kernel(OP_SOLVE_SYLVESTER, 0, {2, 3, 2, 2, 2, 2}, {}, o, s);
  });
  expect_throws("sylvester C mismatch", [&]() {
    std::vector<double> o, s;
    run_kernel(OP_SOLVE_SYLVESTER, 0, {2, 2, 2, 2, 3, 2}, {}, o, s);
  });
  // Empty.
  {
    std::vector<double> o, s;
    run_kernel(OP_SOLVE_SYLVESTER, 0, {0, 0, 2, 2, 0, 2}, {}, o, s);
  }
}

// ---- Family 2: OP_COMPLEX_SCHUR ------------------------------------------
void test_schur() {
  const int n = 3, nn = n * n;
  MatXcd A(n, n);
  A << Cplx(1.0, 0.3), Cplx(0.8, -0.4), Cplx(-0.5, 0.2), Cplx(-0.3, 0.6),
      Cplx(2.7, -0.2), Cplx(0.9, 0.5), Cplx(0.4, -0.1), Cplx(-0.2, 0.7),
      Cplx(4.3, 0.8);
  // Hermitian gauge-invariant probe matrices for U.
  MatXcd B0 = MatXcd::Zero(n, n), B1 = MatXcd::Zero(n, n),
         B2 = MatXcd::Zero(n, n);
  B0 << Cplx(1.0, 0.0), Cplx(0.3, 0.4), Cplx(-0.2, 0.1), Cplx(0.3, -0.4),
      Cplx(2.0, 0.0), Cplx(0.5, -0.3), Cplx(-0.2, -0.1), Cplx(0.5, 0.3),
      Cplx(-1.0, 0.0);
  B1 << Cplx(-0.5, 0.0), Cplx(0.2, -0.6), Cplx(0.4, 0.3), Cplx(0.2, 0.6),
      Cplx(1.5, 0.0), Cplx(-0.1, 0.2), Cplx(0.4, -0.3), Cplx(-0.1, -0.2),
      Cplx(0.8, 0.0);
  B2 << Cplx(0.7, 0.0), Cplx(-0.4, 0.1), Cplx(0.1, 0.5), Cplx(-0.4, -0.1),
      Cplx(-1.2, 0.0), Cplx(0.3, 0.4), Cplx(0.1, -0.5), Cplx(0.3, -0.4),
      Cplx(2.2, 0.0);
  const MatXcd Bs[3] = {B0, B1, B2};
  const Cplx wt[3] = {Cplx(1.1, -0.3), Cplx(-0.6, 0.8), Cplx(0.4, 0.5)};

  auto loss_and_seed = [&](const MatXcd& U, const MatXcd& T, MatXcd& G_U,
                           MatXcd& G_T) -> double {
    double L = 0.0;
    G_U.setZero(n, n);
    G_T.setZero(n, n);
    for (int j = 0; j < n; ++j) {
      L += (wt[j] * T(j, j)).real();
      G_T(j, j) = std::conj(wt[j]);
      VecXcd uj = U.col(j);
      L += (uj.adjoint() * Bs[j] * uj)(0, 0).real();
      G_U.col(j) = 2.0 * Bs[j] * uj;
    }
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < j; ++i) {
        L += std::norm(T(i, j));
        G_T(i, j) += 2.0 * T(i, j);
      }
    }
    return L;
  };

  BufPair bpA = BufPair::from_mat(A);
  std::vector<double> out(4 * nn), sc;
  run_kernel(OP_COMPLEX_SCHUR, kDecompFull, {n, n},
             {{bpA.re.data(), nn}, {bpA.im.data(), nn}}, out, sc);
  MatXcd U = unpack_mat(out.data(), out.data() + nn, n, n);
  MatXcd T = unpack_mat(out.data() + 2 * nn, out.data() + 3 * nn, n, n);
  expect("schur A == U*T*U^H", (A - U * T * U.adjoint()).norm() < 1e-12);
  expect("schur U unitary",
         (U.adjoint() * U - MatXcd::Identity(n, n)).norm() < 1e-12);
  expect("schur T upper tri",
         MatXcd(T.triangularView<Eigen::StrictlyLower>()).norm() < 1e-12);

  // FD check on complex full mode (directly tests Astra's G_U sign fix!).
  MatXcd G_U, G_T;
  (void)loss_and_seed(U, T, G_U, G_T);
  std::vector<double> g(4 * nn);
  pack_mat(G_U, g.data(), g.data() + nn);
  pack_mat(G_T, g.data() + 2 * nn, g.data() + 3 * nn);
  BufPair adjA;
  adjA.resize(nn);
  std::vector<Desc> inadjs = {{adjA.re.data(), nn}, {adjA.im.data(), nn}};
  run_kernel(OP_COMPLEX_SCHUR, kDecompFull, {n, n},
             {{bpA.re.data(), nn}, {bpA.im.data(), nn}}, out, sc, &inadjs, &g,
             true);
  std::vector<double> x0 = bpA.re;
  x0.insert(x0.end(), bpA.im.begin(), bpA.im.end());
  std::vector<double> anal = adjA.re;
  anal.insert(anal.end(), adjA.im.begin(), adjA.im.end());
  check_fd(
      "schur_full_fd",
      [&](const std::vector<double>& x) {
        std::vector<double> o(4 * nn), s;
        run_kernel(OP_COMPLEX_SCHUR, kDecompFull, {n, n},
                   {{const_cast<double*>(x.data()), nn},
                    {const_cast<double*>(x.data()) + nn, nn}},
                   o, s);
        MatXcd U2 = unpack_mat(o.data(), o.data() + nn, n, n);
        MatXcd T2 = unpack_mat(o.data() + 2 * nn, o.data() + 3 * nn, n, n);
        MatXcd du, dt;
        return loss_and_seed(U2, T2, du, dt);
      },
      x0, anal, 1e-6, 1e-5);

  // Real input check (ComplexSchur<MatrixXd>).
  {
    MatXd Ar = A.real();
    std::vector<double> ar(Ar.data(), Ar.data() + nn), o(4 * nn), s;
    std::vector<double> adj_r(nn, 0.0);
    run_kernel(OP_COMPLEX_SCHUR, kDecompFull | kDecompInputReal, {n, n},
               {{ar.data(), nn}, {nullptr, 0}}, o, s);
    MatXcd Ur = unpack_mat(o.data(), o.data() + nn, n, n);
    MatXcd Tr = unpack_mat(o.data() + 2 * nn, o.data() + 3 * nn, n, n);
    expect("schur real A == U*T*U^H",
           (Ar.cast<Cplx>() - Ur * Tr * Ur.adjoint()).norm() < 1e-12);
    MatXcd gu, gt;
    (void)loss_and_seed(Ur, Tr, gu, gt);
    std::vector<double> gr(4 * nn);
    pack_mat(gu, gr.data(), gr.data() + nn);
    pack_mat(gt, gr.data() + 2 * nn, gr.data() + 3 * nn);
    std::vector<Desc> ir = {{adj_r.data(), nn}, {nullptr, 0}};
    run_kernel(OP_COMPLEX_SCHUR, kDecompFull | kDecompInputReal, {n, n},
               {{ar.data(), nn}, {nullptr, 0}}, o, s, &ir, &gr, true);
    check_fd(
        "schur_real_fd",
        [&](const std::vector<double>& x) {
          std::vector<double> oo(4 * nn), ss;
          run_kernel(OP_COMPLEX_SCHUR, kDecompFull | kDecompInputReal, {n, n},
                     {{const_cast<double*>(x.data()), nn}, {nullptr, 0}}, oo,
                     ss);
          MatXcd u2 = unpack_mat(oo.data(), oo.data() + nn, n, n);
          MatXcd t2 = unpack_mat(oo.data() + 2 * nn, oo.data() + 3 * nn, n, n);
          MatXcd du, dt;
          return loss_and_seed(u2, t2, du, dt);
        },
        ar, adj_r, 1e-6, 1e-5);
  }

  // Empty shapes preserved before check_square; non-empty non-square throws.
  {
    std::vector<double> o, s;
    run_kernel(OP_COMPLEX_SCHUR, kDecompFull, {0, 3}, {}, o, s);
    run_kernel(OP_COMPLEX_SCHUR, kDecompFull, {3, 0}, {}, o, s);
    run_kernel(OP_COMPLEX_SCHUR, kDecompFull, {0, 0}, {}, o, s);
  }
  expect_throws("schur non-square", [&]() {
    std::vector<double> o, s;
    run_kernel(OP_COMPLEX_SCHUR, kDecompFull, {2, 3}, {}, o, s);
  });
}

// ---- Family 3: OP_COMPLEX_EIGEN ------------------------------------------
void test_eigen() {
  const int n = 3, nn = n * n;
  MatXcd A(n, n);
  A << Cplx(1.0, 0.2), Cplx(0.7, -0.3), Cplx(-0.4, 0.1), Cplx(0.2, 0.5),
      Cplx(2.8, -0.4), Cplx(0.6, 0.2), Cplx(-0.3, -0.2), Cplx(0.1, 0.8),
      Cplx(4.5, 0.6);
  MatXcd B0(n, n), B1(n, n), B2(n, n);
  B0 << Cplx(1.2, 0.0), Cplx(0.2, 0.3), Cplx(-0.1, 0.2), Cplx(0.2, -0.3),
      Cplx(0.8, 0.0), Cplx(0.4, -0.1), Cplx(-0.1, -0.2), Cplx(0.4, 0.1),
      Cplx(-0.6, 0.0);
  B1 << Cplx(-0.4, 0.0), Cplx(0.3, -0.5), Cplx(0.2, 0.1), Cplx(0.3, 0.5),
      Cplx(1.3, 0.0), Cplx(-0.2, 0.3), Cplx(0.2, -0.1), Cplx(-0.2, -0.3),
      Cplx(0.5, 0.0);
  B2 << Cplx(0.9, 0.0), Cplx(-0.2, 0.2), Cplx(0.3, -0.4), Cplx(-0.2, -0.2),
      Cplx(-0.7, 0.0), Cplx(0.1, 0.5), Cplx(0.3, 0.4), Cplx(0.1, -0.5),
      Cplx(1.6, 0.0);
  const MatXcd Bs[3] = {B0, B1, B2};
  const Cplx wd[3] = {Cplx(0.9, -0.4), Cplx(-0.5, 0.7), Cplx(0.3, 0.6)};

  auto loss_and_seed = [&](const MatXcd& V, const VecXcd& D, MatXcd& G_V,
                           VecXcd& G_D) -> double {
    double L = 0.0;
    G_V.setZero(n, n);
    G_D.setZero(n);
    for (int j = 0; j < n; ++j) {
      L += (wd[j] * D(j)).real();
      G_D(j) = std::conj(wd[j]);
      VecXcd vj = V.col(j);
      L += (vj.adjoint() * Bs[j] * vj)(0, 0).real();
      G_V.col(j) = 2.0 * Bs[j] * vj;
    }
    return L;
  };

  BufPair bpA = BufPair::from_mat(A);
  std::vector<double> out(2 * nn + 2 * n), sc;
  run_kernel(OP_COMPLEX_EIGEN, kDecompFull, {n, n},
             {{bpA.re.data(), nn}, {bpA.im.data(), nn}}, out, sc);
  MatXcd V = unpack_mat(out.data(), out.data() + nn, n, n);
  VecXcd D = unpack_vec(out.data() + 2 * nn, out.data() + 2 * nn + n, n);
  expect("eigen A*V == V*diag(D)", (A * V - V * D.asDiagonal()).norm() < 1e-12);

  MatXcd G_V;
  VecXcd G_D;
  (void)loss_and_seed(V, D, G_V, G_D);
  std::vector<double> g(2 * nn + 2 * n);
  pack_mat(G_V, g.data(), g.data() + nn);
  pack_vec(G_D, g.data() + 2 * nn, g.data() + 2 * nn + n);
  BufPair adjA;
  adjA.resize(nn);
  std::vector<Desc> inadjs = {{adjA.re.data(), nn}, {adjA.im.data(), nn}};
  run_kernel(OP_COMPLEX_EIGEN, kDecompFull, {n, n},
             {{bpA.re.data(), nn}, {bpA.im.data(), nn}}, out, sc, &inadjs, &g,
             true);
  std::vector<double> x0 = bpA.re;
  x0.insert(x0.end(), bpA.im.begin(), bpA.im.end());
  std::vector<double> anal = adjA.re;
  anal.insert(anal.end(), adjA.im.begin(), adjA.im.end());
  check_fd(
      "eigen_full_fd",
      [&](const std::vector<double>& x) {
        std::vector<double> o(2 * nn + 2 * n), s;
        run_kernel(OP_COMPLEX_EIGEN, kDecompFull, {n, n},
                   {{const_cast<double*>(x.data()), nn},
                    {const_cast<double*>(x.data()) + nn, nn}},
                   o, s);
        MatXcd v2 = unpack_mat(o.data(), o.data() + nn, n, n);
        VecXcd d2 = unpack_vec(o.data() + 2 * nn, o.data() + 2 * nn + n, n);
        MatXcd dv;
        VecXcd dd;
        return loss_and_seed(v2, d2, dv, dd);
      },
      x0, anal, 1e-6, 1e-5);

  // Real dispatch matches EigenSolver<MatrixXd> exactly.
  {
    MatXd Ar(2, 2);
    Ar << 0.0, -1.0, 2.0, 0.5;
    Eigen::EigenSolver<MatXd> ref(Ar, true);
    std::vector<double> ar(Ar.data(), Ar.data() + 4), o(12), s;
    run_kernel(OP_COMPLEX_EIGEN, kDecompFull | kDecompInputReal, {2, 2},
               {{ar.data(), 4}, {nullptr, 0}}, o, s);
    VecXcd d = unpack_vec(o.data() + 8, o.data() + 10, 2);
    expect("eigen real matches EigenSolver",
           (d - ref.eigenvalues()).norm() < 1e-12);
  }
  expect_throws("eigen non-square", [&]() {
    std::vector<double> o, s;
    run_kernel(OP_COMPLEX_EIGEN, kDecompFull, {2, 3}, {}, o, s);
  });
}

// ---- Family 4: OP_COMPLEX_EIGEN_SYM --------------------------------------
void test_eigen_sym() {
  const int n = 3, nn = n * n;
  // Complex-symmetric input (passes check_symmetric, NOT Hermitian!).
  MatXcd A(n, n);
  A << Cplx(1.0, 0.0), Cplx(0.6, 0.4), Cplx(-0.3, 0.2), Cplx(0.6, 0.4),
      Cplx(3.2, 0.0), Cplx(0.5, -0.3), Cplx(-0.3, 0.2), Cplx(0.5, -0.3),
      Cplx(5.4, 0.0);
  // Note: SelfAdjointEigenSolver reads only lower triangle + real diagonal,
  // so check A_herm * V == V * diag(D).
  MatXcd A_herm = A.selfadjointView<Eigen::Lower>();
  MatXcd B0(n, n), B1(n, n), B2(n, n);
  B0 << Cplx(1.0, 0.0), Cplx(0.2, 0.5), Cplx(-0.3, 0.1), Cplx(0.2, -0.5),
      Cplx(-0.4, 0.0), Cplx(0.1, -0.2), Cplx(-0.3, -0.1), Cplx(0.1, 0.2),
      Cplx(0.7, 0.0);
  B1 << Cplx(-0.5, 0.0), Cplx(0.4, -0.2), Cplx(0.2, 0.3), Cplx(0.4, 0.2),
      Cplx(1.2, 0.0), Cplx(-0.1, 0.4), Cplx(0.2, -0.3), Cplx(-0.1, -0.4),
      Cplx(0.3, 0.0);
  B2 << Cplx(0.6, 0.0), Cplx(-0.1, 0.3), Cplx(0.4, -0.2), Cplx(-0.1, -0.3),
      Cplx(0.9, 0.0), Cplx(0.2, 0.1), Cplx(0.4, 0.2), Cplx(0.2, -0.1),
      Cplx(-1.1, 0.0);
  const MatXcd Bs[3] = {B0, B1, B2};
  const double wd[3] = {0.8, -0.5, 1.3};

  auto loss_and_seed = [&](const MatXcd& V, const VecXcd& D, MatXcd& G_V,
                           VecXcd& G_D) -> double {
    double L = 0.0;
    G_V.setZero(n, n);
    G_D.setZero(n);
    for (int j = 0; j < n; ++j) {
      L += wd[j] * D(j).real();
      G_D(j) = Cplx(wd[j], 0.0);
      VecXcd vj = V.col(j);
      L += (vj.adjoint() * Bs[j] * vj)(0, 0).real();
      G_V.col(j) = 2.0 * Bs[j] * vj;
    }
    return L;
  };

  BufPair bpA = BufPair::from_mat(A);
  std::vector<double> out(2 * nn + 2 * n), sc;
  run_kernel(OP_COMPLEX_EIGEN_SYM, kDecompFull, {n, n},
             {{bpA.re.data(), nn}, {bpA.im.data(), nn}}, out, sc);
  MatXcd V = unpack_mat(out.data(), out.data() + nn, n, n);
  VecXcd D = unpack_vec(out.data() + 2 * nn, out.data() + 2 * nn + n, n);
  expect("eigen_sym A_herm*V == V*diag(D)",
         (A_herm * V - V * D.asDiagonal()).norm() < 1e-12);
  expect("eigen_sym imag(D) == 0", D.imag().norm() == 0.0);
  expect("eigen_sym ascending",
         D(0).real() <= D(1).real() && D(1).real() <= D(2).real());

  // FD check on symmetric perturbations of lower triangle + real diagonal.
  MatXcd G_V;
  VecXcd G_D;
  (void)loss_and_seed(V, D, G_V, G_D);
  std::vector<double> g(2 * nn + 2 * n);
  pack_mat(G_V, g.data(), g.data() + nn);
  pack_vec(G_D, g.data() + 2 * nn, g.data() + 2 * nn + n);
  BufPair adjA;
  adjA.resize(nn);
  std::vector<Desc> inadjs = {{adjA.re.data(), nn}, {adjA.im.data(), nn}};
  run_kernel(OP_COMPLEX_EIGEN_SYM, kDecompFull, {n, n},
             {{bpA.re.data(), nn}, {bpA.im.data(), nn}}, out, sc, &inadjs, &g,
             true);
  // Check lower-triangle (re_diag, re_strict_lower, im_strict_lower).
  std::vector<double> x_sym, anal_sym;
  std::vector<std::tuple<int, int, bool>> coords;
  for (int j = 0; j < n; ++j) {
    coords.emplace_back(j, j, false);
    x_sym.push_back(A(j, j).real());
    anal_sym.push_back(adjA.re[j * n + j]);
    for (int i = j + 1; i < n; ++i) {
      coords.emplace_back(i, j, false);
      x_sym.push_back(A(i, j).real());
      anal_sym.push_back(adjA.re[j * n + i]);
      coords.emplace_back(i, j, true);
      x_sym.push_back(A(i, j).imag());
      anal_sym.push_back(adjA.im[j * n + i]);
    }
  }
  check_fd(
      "eigen_sym_fd",
      [&](const std::vector<double>& x) {
        MatXcd At = A;
        for (size_t idx = 0; idx < coords.size(); ++idx) {
          auto [i, j, is_im] = coords[idx];
          if (is_im) {
            At(i, j) = Cplx(At(i, j).real(), x[idx]);
            At(j, i) = At(i, j);  // keep complex-symmetric
          } else {
            At(i, j) = Cplx(x[idx], At(i, j).imag());
            if (i != j) At(j, i) = At(i, j);
          }
        }
        BufPair bp = BufPair::from_mat(At);
        std::vector<double> o(2 * nn + 2 * n), s;
        run_kernel(OP_COMPLEX_EIGEN_SYM, kDecompFull, {n, n},
                   {{bp.re.data(), nn}, {bp.im.data(), nn}}, o, s);
        MatXcd v2 = unpack_mat(o.data(), o.data() + nn, n, n);
        VecXcd d2 = unpack_vec(o.data() + 2 * nn, o.data() + 2 * nn + n, n);
        MatXcd dv;
        VecXcd dd;
        return loss_and_seed(v2, d2, dv, dd);
      },
      x_sym, anal_sym, 1e-6, 1e-5);

  // Hermitian-but-not-symmetric MUST fail check_symmetric.
  expect_throws("eigen_sym rejects non-symmetric Hermitian", [&]() {
    MatXcd H(2, 2);
    H << Cplx(1.0, 0.0), Cplx(0.0, 1.0), Cplx(0.0, -1.0), Cplx(2.0, 0.0);
    auto bp = BufPair::from_mat(H);
    std::vector<double> o(12), s;
    run_kernel(OP_COMPLEX_EIGEN_SYM, kDecompFull, {2, 2},
               {{bp.re.data(), 4}, {bp.im.data(), 4}}, o, s);
  });
}

// ---- Family 5: OP_COMPLEX_SVD --------------------------------------------
void test_svd_case(const std::string& tag, const MatXcd& A) {
  const int m = static_cast<int>(A.rows());
  const int n = static_cast<int>(A.cols());
  const int k = std::min(m, n);
  const int mk = m * k, nk = n * k, mn = m * n;
  const int out_len = 2 * mk + k + 2 * nk;

  BufPair bpA = BufPair::from_mat(A);
  std::vector<double> out(out_len), sc;
  run_kernel(OP_COMPLEX_SVD, kSvdModeFull, {m, n},
             {{bpA.re.data(), mn}, {bpA.im.data(), mn}}, out, sc);
  MatXcd U = unpack_mat(out.data(), out.data() + mk, m, k);
  VecXd d = Eigen::Map<const VecXd>(out.data() + 2 * mk, k);
  MatXcd V =
      unpack_mat(out.data() + 2 * mk + k, out.data() + 2 * mk + k + nk, n, k);

  Eigen::JacobiSVD<MatXcd> ref(A, Eigen::ComputeThinU | Eigen::ComputeThinV);
  expect(tag + " matches JacobiSVD d",
         (d - ref.singularValues()).norm() < 1e-12);
  expect(tag + " A == U*diag(d)*V^H",
         (A - U * d.cast<Cplx>().asDiagonal() * V.adjoint()).norm() < 1e-12);
  expect(tag + " U^H*U == I",
         (U.adjoint() * U - MatXcd::Identity(k, k)).norm() < 1e-12);
  expect(tag + " V^H*V == I",
         (V.adjoint() * V - MatXcd::Identity(k, k)).norm() < 1e-12);

  // Simultaneous-phase-invariant loss WITH nonzero Im((J_U - J_V)_{ii}):
  //   L = sum_i w_i d_i + sum_i Re((u_i^H a) * (b^H v_i))
  // Under (u_i, v_i) -> (e^{i theta_i} u_i, e^{i theta_i} v_i), u_i^H a gets
  // e^{-i theta_i} and b^H v_i gets e^{+i theta_i}, cancelling exactly!
  VecXcd a(m), b(n);
  for (int i = 0; i < m; ++i) a(i) = Cplx(std::sin(i + 0.4), std::cos(i + 0.9));
  for (int j = 0; j < n; ++j)
    b(j) = Cplx(std::cos(j + 0.2), -std::sin(j + 0.7));
  auto loss_and_seed = [&](const MatXcd& U2, const VecXd& d2, const MatXcd& V2,
                           MatXcd& G_U, VecXd& g_d, MatXcd& G_V) -> double {
    double L = 0.0;
    G_U.setZero(m, k);
    g_d.setZero(k);
    G_V.setZero(n, k);
    for (int i = 0; i < k; ++i) {
      const double w = 0.5 + 0.3 * i;
      L += w * d2(i);
      g_d(i) = w;
      const Cplx p = U2.col(i).dot(a);  // u_i^H * a
      const Cplx q = b.dot(V2.col(i));  // b^H * v_i
      L += (p * q).real();
      // d Re(u_i^H a * q) = Re(du_i^H * (a * q)) -> G_U = a * q^*
      // Wait: Re(p*q) = Re(conj(q^* * a^H) du)? Check:
      //   d(u^H a * q) = (du^H a) q = du^H (a q) -> G_U = a * q
      //   d(p * b^H v) = p (b^H dv) = dv^H (conj(p) * b) -> G_V = conj(p) * b
      G_U.col(i) = a * q;
      G_V.col(i) = std::conj(p) * b;
    }
    return L;
  };

  MatXcd G_U, G_V;
  VecXd g_d;
  (void)loss_and_seed(U, d, V, G_U, g_d, G_V);
  std::vector<double> g(out_len);
  pack_mat(G_U, g.data(), g.data() + mk);
  std::copy_n(g_d.data(), k, g.data() + 2 * mk);
  pack_mat(G_V, g.data() + 2 * mk + k, g.data() + 2 * mk + k + nk);
  BufPair adjA;
  adjA.resize(mn);
  std::vector<Desc> inadjs = {{adjA.re.data(), mn}, {adjA.im.data(), mn}};
  run_kernel(OP_COMPLEX_SVD, kSvdModeFull, {m, n},
             {{bpA.re.data(), mn}, {bpA.im.data(), mn}}, out, sc, &inadjs, &g,
             true);
  std::vector<double> x0 = bpA.re;
  x0.insert(x0.end(), bpA.im.begin(), bpA.im.end());
  std::vector<double> anal = adjA.re;
  anal.insert(anal.end(), adjA.im.begin(), adjA.im.end());
  check_fd(
      tag + "_fd",
      [&](const std::vector<double>& x) {
        std::vector<double> o(out_len), s;
        run_kernel(OP_COMPLEX_SVD, kSvdModeFull, {m, n},
                   {{const_cast<double*>(x.data()), mn},
                    {const_cast<double*>(x.data()) + mn, mn}},
                   o, s);
        MatXcd u2 = unpack_mat(o.data(), o.data() + mk, m, k);
        VecXd d2 = Eigen::Map<const VecXd>(o.data() + 2 * mk, k);
        MatXcd v2 =
            unpack_mat(o.data() + 2 * mk + k, o.data() + 2 * mk + k + nk, n, k);
        MatXcd du, dv;
        VecXd dd;
        return loss_and_seed(u2, d2, v2, du, dd, dv);
      },
      x0, anal, 1e-6, 1e-5);
}

void test_svd() {
  MatXcd A33(3, 3);
  A33 << Cplx(1.5, 0.3), Cplx(-0.7, 0.8), Cplx(0.4, -0.5), Cplx(0.2, -0.9),
      Cplx(2.4, 0.1), Cplx(-0.6, 0.7), Cplx(-0.8, 0.2), Cplx(0.5, 0.6),
      Cplx(1.9, -0.4);
  test_svd_case("svd_3x3", A33);

  MatXcd A42(4, 2);
  A42 << Cplx(1.2, -0.3), Cplx(0.5, 0.7), Cplx(-0.4, 0.9), Cplx(1.8, -0.2),
      Cplx(0.7, 0.2), Cplx(-0.9, 0.4), Cplx(-0.6, -0.5), Cplx(0.3, 0.8);
  test_svd_case("svd_4x2", A42);

  MatXcd A24 = A42.adjoint();
  test_svd_case("svd_2x4", A24);

  // singular_values mode with repeated singular values stays finite!
  {
    MatXcd Id = MatXcd::Identity(2, 2);
    auto bp = BufPair::from_mat(Id);
    std::vector<double> o(2), s, g = {1.0, 2.0};
    BufPair adj;
    adj.resize(4);
    std::vector<Desc> inadjs = {{adj.re.data(), 4}, {adj.im.data(), 4}};
    run_kernel(OP_COMPLEX_SVD, kSvdModeValues, {2, 2},
               {{bp.re.data(), 4}, {bp.im.data(), 4}}, o, s, &inadjs, &g, true);
    expect("svd_values repeated finite",
           std::isfinite(adj.re[0]) && std::isfinite(adj.re[3]));
  }
  // Empty.
  {
    std::vector<double> o, s;
    run_kernel(OP_COMPLEX_SVD, kSvdModeFull, {0, 3}, {}, o, s);
    run_kernel(OP_COMPLEX_SVD, kSvdModeFull, {3, 0}, {}, o, s);
    run_kernel(OP_COMPLEX_SVD, kSvdModeFull, {0, 0}, {}, o, s);
  }
}

}  // namespace

int main() {
  test_fft();
  test_mdivide_right();
  test_sylvester();
  test_schur();
  test_eigen();
  test_eigen_sym();
  test_svd();
  // Smoke-check single-output modes for schur, eigen, eigen_sym, and svd.
  {
    const int n = 3, nn = n * n;
    MatXcd A(n, n);
    A << Cplx(1.0, 0.0), Cplx(0.4, 0.2), Cplx(-0.2, 0.1), Cplx(0.4, 0.2),
        Cplx(2.6, 0.0), Cplx(0.5, -0.3), Cplx(-0.2, 0.1), Cplx(0.5, -0.3),
        Cplx(4.1, 0.0);
    BufPair bp = BufPair::from_mat(A);
    // schur T-only & U-only
    for (uint8_t mode : {kDecompFirstOnly, kDecompSecondOnly}) {
      std::vector<double> o(2 * nn), sc, g(2 * nn, 0.1);
      BufPair adj;
      adj.resize(nn);
      std::vector<Desc> inadjs = {{adj.re.data(), nn}, {adj.im.data(), nn}};
      run_kernel(OP_COMPLEX_SCHUR, mode, {n, n},
                 {{bp.re.data(), nn}, {bp.im.data(), nn}}, o, sc, &inadjs, &g,
                 true);
      expect("schur single mode finite",
             std::isfinite(adj.re[0]) && std::isfinite(adj.im[0]));
    }
    // eigen values-only & vectors-only
    for (uint8_t mode : {kDecompFirstOnly, kDecompSecondOnly}) {
      const size_t olen = mode == kDecompFirstOnly ? 2 * n : 2 * nn;
      std::vector<double> o(olen), sc, g(olen, 0.1);
      BufPair adj;
      adj.resize(nn);
      std::vector<Desc> inadjs = {{adj.re.data(), nn}, {adj.im.data(), nn}};
      run_kernel(OP_COMPLEX_EIGEN, mode, {n, n},
                 {{bp.re.data(), nn}, {bp.im.data(), nn}}, o, sc, &inadjs, &g,
                 true);
      expect("eigen single mode finite",
             std::isfinite(adj.re[0]) && std::isfinite(adj.im[0]));
    }
    // eigen_sym values-only & vectors-only
    for (uint8_t mode : {kDecompFirstOnly, kDecompSecondOnly}) {
      const size_t olen = mode == kDecompFirstOnly ? 2 * n : 2 * nn;
      std::vector<double> o(olen), sc, g(olen, 0.1);
      BufPair adj;
      adj.resize(nn);
      std::vector<Desc> inadjs = {{adj.re.data(), nn}, {adj.im.data(), nn}};
      run_kernel(OP_COMPLEX_EIGEN_SYM, mode, {n, n},
                 {{bp.re.data(), nn}, {bp.im.data(), nn}}, o, sc, &inadjs, &g,
                 true);
      expect("eigen_sym single mode finite",
             std::isfinite(adj.re[0]) && std::isfinite(adj.im[0]));
    }
    // svd U-only & V-only
    for (uint8_t mode : {kSvdModeU, kSvdModeV}) {
      std::vector<double> o(2 * nn), sc, g(2 * nn, 0.1);
      BufPair adj;
      adj.resize(nn);
      std::vector<Desc> inadjs = {{adj.re.data(), nn}, {adj.im.data(), nn}};
      run_kernel(OP_COMPLEX_SVD, mode, {n, n},
                 {{bp.re.data(), nn}, {bp.im.data(), nn}}, o, sc, &inadjs, &g,
                 true);
      expect("svd single mode finite",
             std::isfinite(adj.re[0]) && std::isfinite(adj.im[0]));
    }
  }

  // Regression: OP_COMPLEX_EIGEN_SYM kDecompFirstOnly with values_only=true
  // must not call eigenvectors() after EigenvaluesOnly solve.
  {
    const int64_t n = 2;
    const int64_t nn = n * n;
    MatXcd A(n, n);
    A << Cplx(2.0, 0.0), Cplx(0.3, 0.4), Cplx(0.3, 0.4), Cplx(-1.0, 0.0);
    BufPair bp;
    bp.resize(nn);
    for (int64_t j = 0; j < n; ++j)
      for (int64_t i = 0; i < n; ++i) {
        bp.re[static_cast<size_t>(j * n + i)] = A(i, j).real();
        bp.im[static_cast<size_t>(j * n + i)] = A(i, j).imag();
      }
    const Kernel* kern = find_kernel(OP_COMPLEX_EIGEN_SYM);
    expect("eigen_sym kernel found", kern != nullptr);
    if (kern != nullptr) {
      std::vector<int32_t> idata = {static_cast<int32_t>(n),
                                    static_cast<int32_t>(n)};
      std::vector<double> out(2 * n, 0.0);
      EvalState es;
      es.values_only = true;
      ScratchArena arena;
      es.work = &arena;
      KernelCtx ctx;
      ctx.n_in = 2;
      ctx.in[0] = {bp.re.data(), nn};
      ctx.in[1] = {bp.im.data(), nn};
      ctx.out = {out.data(), static_cast<int64_t>(out.size())};
      ctx.variant = kDecompFirstOnly;
      ctx.idata = idata.data();
      ctx.n_idata = 2;
      ctx.eval_state = &es;
      kern->forward(ctx);
      expect("eigen_sym values_only finite",
             std::isfinite(out[0]) && std::isfinite(out[1]));
    }
  }
  // Regression: check_complex_symmetric uses complex magnitude |a - b| <= 1e-8.
  {
    MatXcd bad(2, 2);
    bad << Cplx(1.0, 0.0), Cplx(8e-9, 8e-9), Cplx(0.0, 0.0), Cplx(2.0, 0.0);
    bool threw = false;
    try {
      check_complex_symmetric("eigendecompose_sym", "m", bad);
    } catch (const std::domain_error&) {
      threw = true;
    }
    expect("check_complex_symmetric rejects |8e-9+8e-9i| > 1e-8", threw);

    MatXcd ok(2, 2);
    ok << Cplx(1.0, 0.0), Cplx(6e-9, 6e-9), Cplx(0.0, 0.0), Cplx(2.0, 0.0);
    bool ok_threw = false;
    try {
      check_complex_symmetric("eigendecompose_sym", "m", ok);
    } catch (...) {
      ok_threw = true;
    }
    expect("check_complex_symmetric accepts |6e-9+6e-9i| <= 1e-8", !ok_threw);
  }
  // Regression: solve_sylvester spectral_tol has no unit floor (tiny A, C).
  {
    const Kernel* kern = find_kernel(OP_SOLVE_SYLVESTER);
    expect("solve_sylvester kernel found", kern != nullptr);
    if (kern != nullptr) {
      double a_re = 1e-16, a_im = 0.0, b_re = 0.0, b_im = 0.0;
      double c_re = 2e-16, c_im = 0.0;
      double out[2] = {0.0, 0.0}, scratch[16] = {};
      int32_t idata[6] = {1, 1, 1, 1, 1, 1};
      EvalState es;
      es.values_only = true;
      KernelCtx ctx;
      ctx.n_in = 6;
      ctx.in[0] = {&a_re, 1};
      ctx.in[1] = {&a_im, 1};
      ctx.in[2] = {&b_re, 1};
      ctx.in[3] = {&b_im, 1};
      ctx.in[4] = {&c_re, 1};
      ctx.in[5] = {&c_im, 1};
      ctx.out = {out, 2};
      ctx.scratch = scratch;
      ctx.idata = idata;
      ctx.n_idata = 6;
      ctx.eval_state = &es;
      kern->forward(ctx);
      expect("solve_sylvester tiny scale X == 2",
             std::isfinite(out[0]) && std::fabs(out[0] - 2.0) < 1e-12 &&
                 std::fabs(out[1]) < 1e-12);
    }
  }
  // Regression: complex_svd_bwd on I_2 with zero G_U, G_V avoids 0/0 NaN.
  {
    const Kernel* kern = find_kernel(OP_COMPLEX_SVD);
    expect("complex_svd kernel found", kern != nullptr);
    if (kern != nullptr) {
      double a_re[4] = {1.0, 0.0, 0.0, 1.0};
      double a_im[4] = {0.0, 0.0, 0.0, 0.0};
      double out[18] = {};
      double scratch[18] = {};
      int32_t idata[2] = {2, 2};
      EvalState es;
      es.values_only = false;
      KernelCtx ctx;
      ctx.n_in = 2;
      ctx.in[0] = {a_re, 4};
      ctx.in[1] = {a_im, 4};
      ctx.out = {out, 18};
      ctx.scratch = scratch;
      ctx.variant = kSvdModeFull;
      ctx.idata = idata;
      ctx.n_idata = 2;
      ctx.eval_state = &es;
      kern->forward(ctx);

      double g_out[18] = {};
      g_out[8] = 1.0;
      g_out[9] = 2.0;
      double a_re_adj[4] = {};
      double a_im_adj[4] = {};
      ctx.out_adj_vec = {g_out, 18};
      ctx.in_adj[0] = {a_re_adj, 4};
      ctx.in_adj[1] = {a_im_adj, 4};
      kern->backward(ctx);
      expect("complex_svd_bwd I_2 G_U=G_V=0 finite diag(1,2)",
             std::isfinite(a_re_adj[0]) && std::isfinite(a_re_adj[3]) &&
                 std::fabs((a_re_adj[0] + a_re_adj[3]) - 3.0) < 1e-12 &&
                 std::fabs(a_re_adj[1]) < 1e-12 &&
                 std::fabs(a_re_adj[2]) < 1e-12 &&
                 std::fabs(a_im_adj[0]) < 1e-12 &&
                 std::fabs(a_im_adj[3]) < 1e-12);
    }
  }

  if (g_failures > 0) {
    std::printf("%d failures\n", g_failures);
    return 1;
  }
  std::printf("OK\n");
  return 0;
}
