// Constraint transform ops: constrained value, log-jacobian, and gradient
// (through both the constrained value and the jacobian) vs stan-math's
// *_constrain var path.
#include "expect.hpp"

#include "oplist.hpp"
#include <stanli/optable.hpp>
#include <stanli/kernel_call.hpp>
#include <stanli/pairwise_sum.hpp>

#include <stan/math.hpp>
#include <cfloat>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

// The lower-upper bound transform no longer takes Stan Math's arithmetic
// (see constrain.cpp), so its cases with finite bounds are checked against
// their true lp and gradient, computed with mpmath at 80 digits
// (lp = sum(constrained) [+ jac] [+ the shared bound], gradient over x and
// then each bound's entries). The terms of lp and of each gradient entry
// cancel, so lp is measured in ULP of the sum of its terms' magnitudes and
// a gradient entry in ULP of the largest entry, as the corpus replay
// measures gradients. The cases whose elements all have an infinite bound
// keep Stan Math's arithmetic and its bitwise check. Each bound is the
// largest distance that CI measured over macOS, Linux and Windows on x86-64
// and arm64.
struct LuCaseTruth {
  const char* tag;
  double lp, lp_scale;
  double grad[12];
};
const LuCaseTruth kLuCaseTruth[] = {
    {"lu vec",
     -0.03315014582316112880276964,
     4.764587714560409699789377,
     {0.5844899014489196395341167, 1.070732888938452389355636,
      -0.4466133997452453360735857}},
    {"lu scalar",
     -0.8381843256027496747589788,
     2.174559869939081868128497,
     {-0.1146626710432231396524899}},
    {"lu shared jac",
     3.401316616587360983596332,
     6.249044468091567467405834,
     {0.7678336352169790416366653, 1.204153719423556669179139,
      -0.3678682106926154480621176, 0.5132851887094762065330445,
      2.486714811290523793466955}},
    {"lu per-element jac",
     2.86212447560593892110798,
     5.847838070084048307864321,
     {0.7678336352169790416366653, 1.204153719423556669179139,
      -0.3941166070434920773992736, 0.1588908165216743488952945,
      0.5018581168323509683641458, -0.1665113636921681583454434,
      0.8411091834783256511047055, 0.4981418831676490316358542,
      1.166511363692168158345443}},
    {"lu scalar jac",
     1.821087887842026538285648,
     2.190320403419219186850043,
     {0.4950477305128267580693366, 0.06514556116516723664857448,
      0.9348544388348327633514255}},
    {"lu mixed inf jac",
     5.726490479633191225719084,
     8.753586159833967506112533,
     {-0.349858807576003088997301, 1.301194211912202110020688, 1.0,
      0.6703176317682909833159466, 0.0, 1.0, 0.0, 0.1226940993841113423959094,
      1.0, 0.0, 0.0, 0.8773059006158886576040906}},
    {"lu scalar lower mixed inf jac",
     -47.63748528012583595144293,
     56.63174657205478560277091,
     {1.000000000609668620726453, -0.9959845509887809928502715,
      0.9999999999999999999982898, 2.300573870777863037424867, 0.0,
      1.199426129192894965132798, 0.5000000000292419974423351}},
    {"lu scalar upper mixed inf jac",
     -42.61411688874873235520857,
     62.11124753349386993941966,
     {0.9999999993903313792735468, -0.9974184046872854615579338,
      1.0000000000950364916831, 0.0, -0.3994261291928949651327981,
      0.8095238094945675263671887, 3.589902319698327438765609}},
    {"lu shared nojac",
     4.825180542339464225501083,
     4.825180542339464225501083,
     {0.9167186688402970105127429, 0.6671041524255213991175143,
      0.3937259452631494400573407, 1.313285188709476206533045,
      1.686714811290523793466955}},
    {"lu per-element nojac",
     4.354981272844993614486151,
     4.354981272844993614486151,
     {0.9167186688402970105127429, 0.6671041524255213991175143,
      0.3674775489122728107201846, 0.4255574831883410155619612,
      0.7685247834990176350308125, 0.1192029220221175559402709,
      0.5744425168116589844380388, 0.2314752165009823649691875,
      0.8807970779778824440597291}},
    {"lu scalar nojac",
     2.005704145630622862567846,
     2.005704145630622862567846,
     {0.8314232748491589514388543, 0.3318122278318339033152411,
      0.6681877721681660966847589}},
    {"lu mixed inf nojac",
     6.741232531645781487038726,
     7.138844107821377266997351,
     {-1.349858807576003088997301, 0.3011942119122021100206876, 1.0,
      0.8915960996667349651907945, 0.0, 1.0, 0.0, 0.3893607660507780090625761,
      1.0, 0.0, 0.0, 0.6106392339492219909374239}},
    {"lu scalar lower mixed inf nojac",
     2.997130646632627441275114,
     5.997130645296322210052867,
     {6.09668620726453243240923e-10, 0.002867707397008937415324594,
      5.848399488296004099790972e-11, 3.000573870777863037424867, 0.0,
      0.9994261291928949651327981, 2.924199744233511491337239e-11}},
    {"lu scalar upper mixed inf nojac",
     7.748565322526089278677801,
     11.74856532221904830553328,
     {-6.09668620726453243240923e-10, 0.001433853698504468707662297,
      1.53520486567770107619513e-10, 0.0, 0.0005738708071050348672019385,
      0.9999999999707580025576649, 2.999426129222136962575133}},
};

// "lu scalar" has one gradient entry, -0.115 = 0.223 - 0.338, so its own
// size is the scale; Stan Math's arithmetic is 10.1 ULP from it there.
constexpr double kLuCaseLpUlp = 1, kLuCaseGradUlp = 8;
static double lu_case_worst_lp = 0, lu_case_worst_grad = 0;

static double ulps_of_scale(double got, double want, double scale) {
  scale = std::abs(scale);
  return std::abs(got - want) / (std::nextafter(scale, INFINITY) - scale);
}

static void expect_within(const std::string& what, double distance,
                          double bound) {
  if (!(distance <= bound)) {
    ++failures;
    std::printf("FAIL %s: %g ULP over the bound %g\n", what.c_str(), distance,
                bound);
  }
}

static const LuCaseTruth* lu_case_truth(const std::string& tag) {
  for (const LuCaseTruth& c : kLuCaseTruth)
    if (tag == c.tag) return &c;
  return nullptr;
}

static void check_lu_case(const LuCaseTruth& t, double lp, const double* grad,
                          int n_grad) {
  const std::string tag = t.tag;
  const double d = ulps_of_scale(lp, t.lp, t.lp_scale);
  lu_case_worst_lp = std::max(lu_case_worst_lp, d);
  expect_within(tag + " lp", d, kLuCaseLpUlp);
  double scale = 0.0;
  for (int i = 0; i < n_grad; ++i) scale = std::max(scale, std::abs(t.grad[i]));
  for (int i = 0; i < n_grad; ++i) {
    const double g = ulps_of_scale(grad[i], t.grad[i], scale);
    lu_case_worst_grad = std::max(lu_case_worst_grad, g);
    expect_within(tag + " g" + std::to_string(i), g, kLuCaseGradUlp);
  }
}

// OpList: lp = sum(constrained) + jac, via OP_SUM_VEC then OPLIST_ADD.
static void run_case(const std::string& tag, uint16_t opcode, int n,
                     const double* x0, double lb, double ub) {
  using namespace stanli;
  using stan::math::var;

  OpList g;
  const int x = g.add_slot(n, true);
  const int b1 = g.add_slot(1, false);
  const int b2 = g.add_slot(1, false);
  const int con = g.add_slot(n, false);
  const int jac = g.add_slot(1, false);
  const int s = g.add_slot(1, false);
  const int lp = g.add_slot(1, false);
  {
    OpListOp op;
    op.opcode = opcode;
    op.out = con;
    op.out2 = jac;
    op.n_in = 0;
    op.in[op.n_in++] = x;
    op.in[op.n_in++] = b1;
    if (opcode == OP_CONSTRAIN_LU) op.in[op.n_in++] = b2;
    g.ops.push_back(op);
  }
  g.add_op(OP_SUM_VEC, {con}, s);
  g.add_op(OPLIST_ADD, {s, jac}, lp);
  g.result_slot = lp;

  OpListRunner ex(std::move(g));
  for (int i = 0; i < n; ++i) ex.param_ptr(x)[i] = x0[i];
  ex.value_ptr(b1)[0] = lb;
  ex.value_ptr(b2)[0] = ub;
  double grad[8];
  const double got = ex.gradient(grad);
  if (const LuCaseTruth* t = lu_case_truth(tag)) {
    check_lu_case(*t, got, grad, n);
    return;
  }

  // Var reference: lp_ref = sum(constrain(x)) + jac, via *_constrain<true>.
  Eigen::Matrix<var, -1, 1> vx(n);
  for (int i = 0; i < n; ++i) vx(i) = x0[i];
  var vjac = 0.0;
  Eigen::Matrix<var, -1, 1> vcon;
  if (opcode == OP_CONSTRAIN_LOWER) {
    vcon = stan::math::lb_constrain<true>(vx, lb, vjac);
  } else if (opcode == OP_CONSTRAIN_UPPER) {
    vcon = stan::math::ub_constrain<true>(vx, lb, vjac);
  } else {
    vcon = stan::math::lub_constrain<true>(vx, lb, ub, vjac);
  }
  var vlp = stan::math::sum(vcon) + vjac;
  vlp.grad();

  expect_eq(tag + " lp", got, vlp.val());
  for (int i = 0; i < n; ++i)
    expect_eq(tag + " g" + std::to_string(i), grad[i], vx(i).adj());

  // out2 carries the Jacobian adjoint. A second reverse sweep must start
  // from a clean compact arena just like an ordinary single-output op.
  double grad2[8];
  const double got2 = ex.gradient(grad2);
  expect_eq(tag + " lp repeat", got2, got);
  for (int i = 0; i < n; ++i)
    expect_eq(tag + " g repeat" + std::to_string(i), grad2[i], grad[i]);
  stan::math::recover_memory();
}

// The same three kernels with the bounds themselves as parameters, at both
// bound widths. A bound with one value per element is what
// `vector<lower=vlb>[N]` declares and what `lower_bound_constrain(v, vlb)`
// passes; the kernels used to read element 0 of it for every element, so a
// vector-bounded declaration silently used its first bound everywhere.
// `jacobian` chooses between the with-lp and no-lp overloads: the callable
// `*_constrain` leaves the jacobian output unrooted, which is the same
// thing as seeding its adjoint with zero.
static void run_bound_case(const std::string& tag, uint16_t opcode, int n,
                           const double* x0, int nb, const double* b1v,
                           const double* b2v, bool jacobian) {
  using namespace stanli;
  using stan::math::var;
  const bool lu = opcode == OP_CONSTRAIN_LU;

  OpList g;
  const int x = g.add_slot(n, true);
  const int b1 = g.add_slot(nb, true);
  const int b2 = g.add_slot(lu ? nb : 1, true);
  const int con = g.add_slot(n, false);
  const int jac = g.add_slot(1, false);
  const int s = g.add_slot(1, false);
  const int lp = g.add_slot(1, false);
  {
    OpListOp op;
    op.opcode = opcode;
    op.out = con;
    op.out2 = jac;
    op.n_in = 0;
    op.in[op.n_in++] = x;
    op.in[op.n_in++] = b1;
    if (lu) op.in[op.n_in++] = b2;
    g.ops.push_back(op);
  }
  g.add_op(OP_SUM_VEC, {con}, s);
  // Without the jacobian the sum IS the result, which is what leaving the
  // op's second output unrooted comes to in a lowered model.
  if (jacobian)
    g.add_op(OPLIST_ADD, {s, jac}, lp);
  else
    g.add_op(OPLIST_ADD, {s}, lp);
  g.result_slot = lp;

  OpListRunner ex(std::move(g));
  for (int i = 0; i < n; ++i) ex.param_ptr(x)[i] = x0[i];
  for (int i = 0; i < nb; ++i) ex.param_ptr(b1)[i] = b1v[i];
  for (int i = 0; i < (lu ? nb : 1); ++i) ex.param_ptr(b2)[i] = b2v[i];
  double grad[16];
  const double got = ex.gradient(grad);
  if (const LuCaseTruth* t = lu_case_truth(tag)) {
    check_lu_case(*t, got, grad, n + nb + (lu ? nb : 1));
    return;
  }

  Eigen::Matrix<var, -1, 1> vx(n), vb1(nb), vb2(nb);
  for (int i = 0; i < n; ++i) vx(i) = x0[i];
  for (int i = 0; i < nb; ++i) vb1(i) = b1v[i];
  for (int i = 0; i < nb; ++i) vb2(i) = b2v[i];
  var vjac = 0.0;
  Eigen::Matrix<var, -1, 1> vcon;
  // stan-math spells a shared bound as a scalar overload and a per-element
  // one as a matrix overload; the kernel's 0/1 stride has to reproduce both.
  const auto apply = [&](auto&& lo, auto&& hi) {
    if (opcode == OP_CONSTRAIN_LOWER)
      vcon = jacobian ? stan::math::lb_constrain<true>(vx, lo, vjac)
                      : stan::math::lb_constrain(vx, lo);
    else if (opcode == OP_CONSTRAIN_UPPER)
      vcon = jacobian ? stan::math::ub_constrain<true>(vx, lo, vjac)
                      : stan::math::ub_constrain(vx, lo);
    else
      vcon = jacobian ? stan::math::lub_constrain<true>(vx, lo, hi, vjac)
                      : stan::math::lub_constrain(vx, lo, hi);
  };
  if (nb == 1)
    apply(vb1(0), vb2(0));
  else
    apply(vb1, vb2);
  var vlp = jacobian ? stan::math::sum(vcon) + vjac : stan::math::sum(vcon);
  vlp.grad();

  expect_eq(tag + " lp", got, vlp.val());
  for (int i = 0; i < n; ++i)
    expect_eq(tag + " gx" + std::to_string(i), grad[i], vx(i).adj());
  for (int i = 0; i < nb; ++i)
    expect_eq(tag + " gb1_" + std::to_string(i), grad[n + i], vb1(i).adj());
  if (lu)
    for (int i = 0; i < nb; ++i)
      expect_eq(tag + " gb2_" + std::to_string(i), grad[n + nb + i],
                vb2(i).adj());
  stan::math::recover_memory();
}

// lub with one shared and one per-element bound. Besides covering the two
// mixed-shape overloads, `reuse_shared` gives the scalar bound an adjoint
// before the constrain callback runs. Stan Math reduces the constrain terms
// first and adds that reduction once; adding them directly to a nonzero lane
// rounds differently at adversarial points.
static void run_mixed_lu_case(const std::string& tag, int n, const double* x0,
                              int nlb, const double* lbv, int nub,
                              const double* ubv, bool jacobian,
                              bool reuse_shared) {
  using namespace stanli;
  using stan::math::var;

  OpList g;
  const int x = g.add_slot(n, true);
  const int lb = g.add_slot(nlb, true);
  const int ub = g.add_slot(nub, true);
  const int con = g.add_slot(n, false);
  const int jac = g.add_slot(1, false);
  const int s = g.add_slot(1, false);
  const int lp = g.add_slot(1, false);
  {
    OpListOp op;
    op.opcode = OP_CONSTRAIN_LU;
    op.out = con;
    op.out2 = jac;
    op.n_in = 3;
    op.in[0] = x;
    op.in[1] = lb;
    op.in[2] = ub;
    g.ops.push_back(op);
  }
  g.add_op(OP_SUM_VEC, {con}, s);
  const int shared = nlb == 1 ? lb : ub;
  if (jacobian && reuse_shared)
    g.add_op(OPLIST_ADD, {s, jac, shared}, lp);
  else if (jacobian)
    g.add_op(OPLIST_ADD, {s, jac}, lp);
  else if (reuse_shared)
    g.add_op(OPLIST_ADD, {s, shared}, lp);
  else
    g.add_op(OPLIST_ADD, {s}, lp);
  g.result_slot = lp;

  OpListRunner ex(std::move(g));
  for (int i = 0; i < n; ++i) ex.param_ptr(x)[i] = x0[i];
  for (int i = 0; i < nlb; ++i) ex.param_ptr(lb)[i] = lbv[i];
  for (int i = 0; i < nub; ++i) ex.param_ptr(ub)[i] = ubv[i];
  std::vector<double> grad(n + nlb + nub);
  const double got = ex.gradient(grad.data());
  if (const LuCaseTruth* t = lu_case_truth(tag)) {
    check_lu_case(*t, got, grad.data(), n + nlb + nub);
    return;
  }

  Eigen::Matrix<var, -1, 1> vx(n), vlb(nlb), vub(nub);
  for (int i = 0; i < n; ++i) vx(i) = x0[i];
  for (int i = 0; i < nlb; ++i) vlb(i) = lbv[i];
  for (int i = 0; i < nub; ++i) vub(i) = ubv[i];
  var vjac = 0.0;
  Eigen::Matrix<var, -1, 1> vcon;
  if (nlb == 1)
    vcon = jacobian ? stan::math::lub_constrain<true>(vx, vlb(0), vub, vjac)
                    : stan::math::lub_constrain(vx, vlb(0), vub);
  else
    vcon = jacobian ? stan::math::lub_constrain<true>(vx, vlb, vub(0), vjac)
                    : stan::math::lub_constrain(vx, vlb, vub(0));
  var vlp = stan::math::sum(vcon);
  if (jacobian) vlp += vjac;
  if (reuse_shared) vlp += nlb == 1 ? vlb(0) : vub(0);
  vlp.grad();

  expect_eq(tag + " lp", got, vlp.val());
  for (int i = 0; i < n; ++i)
    expect_eq(tag + " gx" + std::to_string(i), grad[i], vx(i).adj());
  for (int i = 0; i < nlb; ++i)
    expect_eq(tag + " glb" + std::to_string(i), grad[n + i], vlb(i).adj());
  for (int i = 0; i < nub; ++i)
    expect_eq(tag + " gub" + std::to_string(i), grad[n + nlb + i],
              vub(i).adj());
  stan::math::recover_memory();
}

static void test_out2_is_result() {
  using namespace stanli;
  OpList g;
  const int x = g.add_slot(1, true);
  const int lb = g.add_slot(1, false);
  const int constrained = g.add_slot(1, false);
  const int jac = g.add_slot(1, false);
  OpListOp op;
  op.opcode = OP_CONSTRAIN_LOWER;
  op.out = constrained;
  op.out2 = jac;
  op.n_in = 2;
  op.in[0] = x;
  op.in[1] = lb;
  g.ops.push_back(op);
  g.result_slot = jac;

  OpListRunner ex(std::move(g));
  *ex.param_ptr(x) = 0.7;
  *ex.value_ptr(lb) = -2.0;
  double grad = 0.0;
  expect_eq("out2 result lp", ex.gradient(&grad), 0.7);
  expect_eq("out2 result grad", grad, 1.0);
}

// A zero-size container with zero-size bounds, offsets or multipliers.
// Stan applies the transform to no elements: the value is empty and the
// jacobian is 0. Each zero-size buffer points at a poisoned neighbour (a
// lower bound above the upper one, a negative multiplier, a NaN offset), so
// a kernel that reads element 0 anyway fails the check, and each adjoint
// buffer at a sentinel, so a write to element 0 shows.
static void run_zero_size_case(const std::string& tag, uint16_t opcode,
                               int lb_len, int ub_len) {
  using namespace stanli;
  double x = 0.4, out = -7.0, jac = -7.0, scratch[2] = {0, 0};
  double lb[1] = {1.0}, ub[1] = {0.0};
  if (opcode == OP_CONSTRAIN_OFFSET_MULT) {
    lb[0] = std::numeric_limits<double>::quiet_NaN();
    ub[0] = -1.0;
  }
  // A scalar bound has to be valid: Stan checks it even for no elements.
  if (lb_len == 1) lb[0] = opcode == OP_CONSTRAIN_OFFSET_MULT ? 0.5 : -1.0;
  if (ub_len == 1) ub[0] = 2.0;
  double x_adj = 0.125, lb_adj = 0.125, ub_adj = 0.125, dout = 5.0;
  KernelCtx ctx;
  ctx.n_in =
      opcode == OP_CONSTRAIN_LOWER || opcode == OP_CONSTRAIN_UPPER ? 2 : 3;
  ctx.in[0] = {&x, 0};
  ctx.in[1] = {opcode == OP_CONSTRAIN_UPPER ? ub : lb,
               opcode == OP_CONSTRAIN_UPPER ? ub_len : lb_len};
  ctx.in[2] = {ub, ub_len};
  ctx.out = {&out, 0};
  ctx.out2 = {&jac, 1};
  ctx.scratch = scratch;
  const Kernel& k = *find_kernel(opcode);
  try {
    k.forward(ctx);
  } catch (const std::exception& error) {
    ++failures;
    std::printf("FAIL %s forward threw: %s\n", tag.c_str(), error.what());
    return;
  }
  expect_eq(tag + " jacobian", jac, 0.0);
  expect_eq(tag + " value untouched", out, -7.0);
  ctx.in_adj[0] = {&x_adj, 0};
  ctx.in_adj[1] = {&lb_adj, ctx.in[1].len};
  ctx.in_adj[2] = {&ub_adj, ctx.in[2].len};
  ctx.out_adj_vec = {&dout, 0};
  ctx.out2_adj = 1.0;
  k.backward(ctx);
  expect_eq(tag + " x adjoint untouched", x_adj, 0.125);
  // A scalar bound collects the sum over no elements, which is zero.
  expect_eq(tag + " first bound adjoint", lb_adj, 0.125);
  expect_eq(tag + " second bound adjoint", ub_adj, 0.125);
}

static void run_zero_size_cumsum() {
  using namespace stanli;
  double x = 0.4, out = -7.0, x_adj = 0.125, dout = 5.0;
  KernelCtx ctx;
  ctx.n_in = 1;
  ctx.in[0] = {&x, 0};
  ctx.out = {&out, 0};
  const Kernel& k = *find_kernel(OP_CUMSUM);
  k.forward(ctx);
  expect_eq("cumsum empty value untouched", out, -7.0);
  ctx.in_adj[0] = {&x_adj, 0};
  ctx.out_adj_vec = {&dout, 0};
  k.backward(ctx);
  expect_eq("cumsum empty adjoint untouched", x_adj, 0.125);
}

// With idata [groups, width, 0], OP_CUMSUM sums each row on its own: its
// values and adjoints are those of one call per row, bit for bit.
static void run_grouped_cumsum() {
  using namespace stanli;
  const int64_t rows = 3, width = 4, n = rows * width;
  std::vector<double> x(n), dout(n);
  for (int64_t k = 0; k < n; ++k) {
    x[k] = 0.1 * (double)(k * 7 % 11) - 0.3;
    dout[k] = 0.25 * (double)(k % 5) + 0.125;
  }
  const Kernel& k = *find_kernel(OP_CUMSUM);
  const int idata[3] = {(int)rows, (int)width, 0};
  std::vector<double> out(n), x_adj(n, 0.5), radj = dout;
  KernelCtx ctx;
  ctx.n_in = 1;
  ctx.idata = idata;
  ctx.n_idata = 3;
  ctx.in[0] = {x.data(), n};
  ctx.out = {out.data(), n};
  k.forward(ctx);
  ctx.in_adj[0] = {x_adj.data(), n};
  ctx.out_adj_vec = {radj.data(), n};
  k.backward(ctx);
  for (int64_t r = 0; r < rows; ++r) {
    std::vector<double> o(width), a(width, 0.5),
        d(dout.begin() + r * width, dout.begin() + (r + 1) * width);
    KernelCtx one;
    one.n_in = 1;
    one.in[0] = {x.data() + r * width, width};
    one.out = {o.data(), width};
    k.forward(one);
    one.in_adj[0] = {a.data(), width};
    one.out_adj_vec = {d.data(), width};
    k.backward(one);
    for (int64_t j = 0; j < width; ++j) {
      const std::string at =
          " row " + std::to_string(r) + " element " + std::to_string(j);
      expect_eq("grouped cumsum value" + at, out[r * width + j], o[j]);
      expect_eq("grouped cumsum adjoint" + at, x_adj[r * width + j], a[j]);
    }
  }
}

// OP_CUMSUM's backward pass reads the output adjoints and must not write
// them: the StanLIR effect model counts them as reads, so a later reader of
// the same cells would see the suffix sums instead. The input adjoints are
// the suffix sums, added right to left, on top of what the cells held.
static void run_cumsum_bwd_keeps_out_adj() {
  using namespace stanli;
  const Kernel& k = *find_kernel(OP_CUMSUM);
  struct Case {
    int64_t rows, width;
    bool grouped;
  };
  for (const Case c : {Case{1, 7, false}, Case{3, 5, true}, Case{4, 1, true},
                       Case{1, 2, true}}) {
    const int64_t n = c.rows * c.width;
    std::vector<double> x(n), dout(n), out(n);
    for (int64_t i = 0; i < n; ++i) {
      x[i] = 0.3 * (double)(i % 4) - 0.7;
      dout[i] = 0.1 * (double)(i * 3 % 7) - 0.2 + 1e-17 * (double)i;
    }
    const std::vector<double> dout_before = dout;
    std::vector<double> x_adj(n, 0.25);
    const int idata[3] = {(int)c.rows, (int)c.width, 0};
    KernelCtx ctx;
    ctx.n_in = 1;
    if (c.grouped) {
      ctx.idata = idata;
      ctx.n_idata = 3;
    }
    ctx.in[0] = {x.data(), n};
    ctx.out = {out.data(), n};
    k.forward(ctx);
    ctx.in_adj[0] = {x_adj.data(), n};
    ctx.out_adj_vec = {dout.data(), n};
    k.backward(ctx);
    const std::string tag = "cumsum bwd rows=" + std::to_string(c.rows) +
                            " width=" + std::to_string(c.width);
    expect_true(tag + " leaves out_adj_vec unchanged",
                std::memcmp(dout.data(), dout_before.data(),
                            sizeof(double) * (size_t)n) == 0);
    std::vector<double> suffix(n);
    for (int64_t r = 0; r < c.rows; ++r) {
      double acc = 0.0;
      for (int64_t j = c.width - 1; j >= 0; --j) {
        const int64_t i = r * c.width + j;
        acc = j == c.width - 1 ? dout_before[i] : dout_before[i] + acc;
        suffix[i] = acc;
        expect_eq(tag + " adjoint " + std::to_string(i), x_adj[i], 0.25 + acc);
      }
    }
    // A second backward call over the same seeds adds the same amounts
    // again; when the first call turned the seeds into suffix sums, the
    // second call added more.
    k.backward(ctx);
    for (int64_t i = 0; i < n; ++i)
      expect_eq(tag + " second backward adds the same " + std::to_string(i),
                x_adj[i], (0.25 + suffix[i]) + suffix[i]);
  }
}

// The lower-upper bound transform against its true values, for x out to the
// tails where inv_logit underflows and for bounds whose result crosses zero.
// Each row holds x, lb and ub, then the value lb + (ub - lb) * inv_logit(x),
// the log Jacobian log(ub - lb) + log(il) + log(1 - il), and the partials
// d value / dx = (ub - lb) il (1 - il), d value / dlb = 1 - il,
// d value / dub = il and d jac / dx = 1 - 2 il, computed with mpmath at 80
// digits. Each bound is the largest distance that CI measured over macOS,
// Linux and Windows on x86-64 and arm64.
struct LuTruth {
  double x, lb, ub, value, jac, dvalue_dx, dvalue_dlb, dvalue_dub, djac_dx;
};
const LuTruth kLuTruth[] = {
    {-745.0, 0.0, 1.0, 2.82235073047193707635344e-324, -745.0,
     2.82235073047193707635344e-324, 1.0, 2.82235073047193707635344e-324, 1.0},
    {-700.0, 0.0, 1.0, 9.859676543759770856705373e-305, -700.0,
     9.859676543759770856705373e-305, 1.0, 9.859676543759770856705373e-305,
     1.0},
    {-40.0, 0.0, 1.0, 4.248354255291588977280721e-18,
     -40.00000000000000000849671, 4.248354255291588959232207e-18,
     0.9999999999999999957516457, 4.248354255291588977280721e-18,
     0.9999999999999999915032915},
    {-20.0, 0.0, 1.0, 2.061153618190203581430862e-9,
     -20.00000000412230724062876, 2.061153613941849343652295e-9,
     0.9999999979388463818097964, 2.061153618190203581430862e-9,
     0.9999999958776927636195928},
    {-3.7, 0.0, 1.0, 0.02412702141766919709796437, -3.748845691867558488052704,
     0.02354490825518052894464536, 0.9758729785823308029020356,
     0.02412702141766919709796437, 0.9517459571646616058040713},
    {-0.73, 0.0, 1.0, 0.3251947274176864795936438, -1.516662229585333923424603,
     0.2194431166774230690130897, 0.6748052725823135204063562,
     0.3251947274176864795936438, 0.3496105451646270408127124},
    {-1e-3, 0.0, 1.0, 0.499750000020833331244796, -1.386294611119880202168502,
     0.2499999375000104166651884, 0.500249999979166668755204,
     0.499750000020833331244796, 0.0004999999583333375104079166},
    {-1e-9, 0.0, 1.0, 0.49999999975, -1.386294361119890619084464,
     0.2499999999999999999375, 0.50000000025, 0.49999999975,
     5.000000000000000310991291e-10},
    {0.0, 0.0, 1.0, 0.5, -1.386294361119890618834464, 0.25, 0.5, 0.5, 0.0},
    {1e-9, 0.0, 1.0, 0.50000000025, -1.386294361119890619084464,
     0.2499999999999999999375, 0.49999999975, 0.50000000025,
     -5.000000000000000310991291e-10},
    {1e-3, 0.0, 1.0, 0.500249999979166668755204, -1.386294611119880202168502,
     0.2499999375000104166651884, 0.499750000020833331244796,
     0.500249999979166668755204, -0.0004999999583333375104079166},
    {0.15, 0.0, 1.0, 0.537429845343749548065014, -1.391914095579064154612129,
     0.2485990066775429902760492, 0.462570154656250451934986,
     0.537429845343749548065014, -0.07485969068749909613002798},
    {0.35, 0.0, 1.0, 0.5866175789173300524096535, -1.416764310837554060413514,
     0.2424973950225001004258311, 0.4133824210826699475903465,
     0.5866175789173300524096535, -0.1732351578346601048193069},
    {0.73, 0.0, 1.0, 0.6748052725823135204063562, -1.516662229585333923424603,
     0.2194431166774230690130897, 0.3251947274176864795936438,
     0.6748052725823135204063562, -0.3496105451646270408127124},
    {3.7, 0.0, 1.0, 0.9758729785823308029020356, -3.748845691867558488052704,
     0.02354490825518052894464536, 0.02412702141766919709796437,
     0.9758729785823308029020356, -0.9517459571646616058040713},
    {20.0, 0.0, 1.0, 0.9999999979388463818097964, -20.00000000412230724062876,
     2.061153613941849343652295e-9, 2.061153618190203581430862e-9,
     0.9999999979388463818097964, -0.9999999958776927636195928},
    {40.0, 0.0, 1.0, 0.9999999999999999957516457, -40.00000000000000000849671,
     4.248354255291588959232207e-18, 4.248354255291588977280721e-18,
     0.9999999999999999957516457, -0.9999999999999999915032915},
    {700.0, 0.0, 1.0, 1.0, -700.0, 9.859676543759770856705373e-305,
     9.859676543759770856705373e-305, 1.0, -1.0},
    {-745.0, -1.0, 1.0, -1.0, -744.3068528194400546905828,
     5.64470146094387415270688e-324, 1.0, 2.82235073047193707635344e-324, 1.0},
    {-700.0, -1.0, 1.0, -1.0, -699.3068528194400546905828,
     1.971935308751954171341075e-304, 1.0, 9.859676543759770856705373e-305,
     1.0},
    {-40.0, -1.0, 1.0, -0.9999999999999999915032915,
     -39.30685281944005469907948, 8.496708510583177918464414e-18,
     0.9999999999999999957516457, 4.248354255291588977280721e-18,
     0.9999999999999999915032915},
    {-20.0, -1.0, 1.0, -0.9999999958776927636195928,
     -19.30685282356236193121153, 4.122307227883698687304589e-9,
     0.9999999979388463818097964, 2.061153618190203581430862e-9,
     0.9999999958776927636195928},
    {-3.7, -1.0, 1.0, -0.9517459571646616058040713, -3.055698511307613178635471,
     0.04708981651036105788929072, 0.9758729785823308029020356,
     0.02412702141766919709796437, 0.9517459571646616058040713},
    {-0.73, -1.0, 1.0, -0.3496105451646270408127124,
     -0.8235150490253886140073708, 0.4388862333548461380261793,
     0.6748052725823135204063562, 0.3251947274176864795936438,
     0.3496105451646270408127124},
    {-1e-3, -1.0, 1.0, -0.0004999999583333375104079166,
     -0.6931474305599348927512703, 0.4999998750000208333303767,
     0.500249999979166668755204, 0.499750000020833331244796,
     0.0004999999583333375104079166},
    {-1e-9, -1.0, 1.0, -5.000000000000000310991291e-10,
     -0.6931471805599453096672321, 0.499999999999999999875, 0.50000000025,
     0.49999999975, 5.000000000000000310991291e-10},
    {0.0, -1.0, 1.0, 0.0, -0.6931471805599453094172321, 0.5, 0.5, 0.5, 0.0},
    {1e-9, -1.0, 1.0, 5.000000000000000310991291e-10,
     -0.6931471805599453096672321, 0.499999999999999999875, 0.49999999975,
     0.50000000025, -5.000000000000000310991291e-10},
    {1e-3, -1.0, 1.0, 0.0004999999583333375104079166,
     -0.6931474305599348927512703, 0.4999998750000208333303767,
     0.499750000020833331244796, 0.500249999979166668755204,
     -0.0004999999583333375104079166},
    {0.15, -1.0, 1.0, 0.07485969068749909613002798,
     -0.6987669150191188451948968, 0.4971980133550859805520984,
     0.462570154656250451934986, 0.537429845343749548065014,
     -0.07485969068749909613002798},
    {0.35, -1.0, 1.0, 0.1732351578346601048193069, -0.7236171302776087509962821,
     0.4849947900450002008516622, 0.4133824210826699475903465,
     0.5866175789173300524096535, -0.1732351578346601048193069},
    {0.73, -1.0, 1.0, 0.3496105451646270408127124, -0.8235150490253886140073708,
     0.4388862333548461380261793, 0.3251947274176864795936438,
     0.6748052725823135204063562, -0.3496105451646270408127124},
    {3.7, -1.0, 1.0, 0.9517459571646616058040713, -3.055698511307613178635471,
     0.04708981651036105788929072, 0.02412702141766919709796437,
     0.9758729785823308029020356, -0.9517459571646616058040713},
    {20.0, -1.0, 1.0, 0.9999999958776927636195928, -19.30685282356236193121153,
     4.122307227883698687304589e-9, 2.061153618190203581430862e-9,
     0.9999999979388463818097964, -0.9999999958776927636195928},
    {40.0, -1.0, 1.0, 0.9999999999999999915032915, -39.30685281944005469907948,
     8.496708510583177918464414e-18, 4.248354255291588977280721e-18,
     0.9999999999999999957516457, -0.9999999999999999915032915},
    {700.0, -1.0, 1.0, 1.0, -699.3068528194400546905828,
     1.971935308751954171341075e-304, 9.859676543759770856705373e-305, 1.0,
     -1.0},
    {-745.0, -10.0, 10.0, -10.0, -742.0042677264460090065648,
     5.64470146094387415270688e-323, 1.0, 2.82235073047193707635344e-324, 1.0},
    {-700.0, -10.0, 10.0, -10.0, -697.0042677264460090065648,
     1.971935308751954171341075e-303, 1.0, 9.859676543759770856705373e-305,
     1.0},
    {-40.0, -10.0, 10.0, -9.999999999999999915032915,
     -37.00426772644600901506148, 8.496708510583177918464414e-17,
     0.9999999999999999957516457, 4.248354255291588977280721e-18,
     0.9999999999999999915032915},
    {-20.0, -10.0, 10.0, -9.999999958776927636195928,
     -17.00426773056831624719354, 4.122307227883698687304589e-8,
     0.9999999979388463818097964, 2.061153618190203581430862e-9,
     0.9999999958776927636195928},
    {-3.7, -10.0, 10.0, -9.517459571646616058040713,
     -0.7531134183135674946174799, 0.4708981651036105788929072,
     0.9758729785823308029020356, 0.02412702141766919709796437,
     0.9517459571646616058040713},
    {-0.73, -10.0, 10.0, -3.496105451646270408127124,
     1.479070043968657070010621, 4.388862333548461380261793,
     0.6748052725823135204063562, 0.3251947274176864795936438,
     0.3496105451646270408127124},
    {-1e-3, -10.0, 10.0, -0.004999999583333375104079166,
     1.609437662434110791266721, 4.999998750000208333303767,
     0.500249999979166668755204, 0.499750000020833331244796,
     0.0004999999583333375104079166},
    {-1e-9, -10.0, 10.0, -5.000000000000000310991291e-9,
     1.609437912434100374350759, 4.99999999999999999875, 0.50000000025,
     0.49999999975, 5.000000000000000310991291e-10},
    {0.0, -10.0, 10.0, 0.0, 1.609437912434100374600759, 5.0, 0.5, 0.5, 0.0},
    {1e-9, -10.0, 10.0, 5.000000000000000310991291e-9,
     1.609437912434100374350759, 4.99999999999999999875, 0.49999999975,
     0.50000000025, -5.000000000000000310991291e-10},
    {1e-3, -10.0, 10.0, 0.004999999583333375104079166,
     1.609437662434110791266721, 4.999998750000208333303767,
     0.499750000020833331244796, 0.500249999979166668755204,
     -0.0004999999583333375104079166},
    {0.15, -10.0, 10.0, 0.7485969068749909613002798, 1.603818177974926838823095,
     4.971980133550859805520984, 0.462570154656250451934986,
     0.537429845343749548065014, -0.07485969068749909613002798},
    {0.35, -10.0, 10.0, 1.732351578346601048193069, 1.578967962716436933021709,
     4.849947900450002008516622, 0.4133824210826699475903465,
     0.5866175789173300524096535, -0.1732351578346601048193069},
    {0.73, -10.0, 10.0, 3.496105451646270408127124, 1.479070043968657070010621,
     4.388862333548461380261793, 0.3251947274176864795936438,
     0.6748052725823135204063562, -0.3496105451646270408127124},
    {3.7, -10.0, 10.0, 9.517459571646616058040713, -0.7531134183135674946174799,
     0.4708981651036105788929072, 0.02412702141766919709796437,
     0.9758729785823308029020356, -0.9517459571646616058040713},
    {20.0, -10.0, 10.0, 9.999999958776927636195928, -17.00426773056831624719354,
     4.122307227883698687304589e-8, 2.061153618190203581430862e-9,
     0.9999999979388463818097964, -0.9999999958776927636195928},
    {40.0, -10.0, 10.0, 9.999999999999999915032915, -37.00426772644600901506148,
     8.496708510583177918464414e-17, 4.248354255291588977280721e-18,
     0.9999999999999999957516457, -0.9999999999999999915032915},
    {700.0, -10.0, 10.0, 10.0, -697.0042677264460090065648,
     1.971935308751954171341075e-303, 9.859676543759770856705373e-305, 1.0,
     -1.0},
    {-745.0, -5.0, 0.0, -5.0, -743.3905620875658996253992,
     1.41117536523596853817672e-323, 1.0, 2.82235073047193707635344e-324, 1.0},
    {-700.0, -5.0, 0.0, -5.0, -698.3905620875658996253992,
     4.929838271879885428352686e-304, 1.0, 9.859676543759770856705373e-305,
     1.0},
    {-40.0, -5.0, 0.0, -4.999999999999999978758229, -38.39056208756589963389595,
     2.124177127645794479616104e-17, 0.9999999999999999957516457,
     4.248354255291588977280721e-18, 0.9999999999999999915032915},
    {-20.0, -5.0, 0.0, -4.999999989694231909048982, -18.390562091688206866028,
     1.030576806970924671826147e-8, 0.9999999979388463818097964,
     2.061153618190203581430862e-9, 0.9999999958776927636195928},
    {-3.7, -5.0, 0.0, -4.879364892911654014510178, -2.139407779433458113451944,
     0.1177245412759026447232268, 0.9758729785823308029020356,
     0.02412702141766919709796437, 0.9517459571646616058040713},
    {-0.73, -5.0, 0.0, -3.374026362911567602031781,
     0.09277568284876645117615638, 1.097215583387115345065448,
     0.6748052725823135204063562, 0.3251947274176864795936438,
     0.3496105451646270408127124},
    {-1e-3, -5.0, 0.0, -2.50124999989583334377602, 0.2231433013142201724322569,
     1.249999687500052083325942, 0.500249999979166668755204,
     0.499750000020833331244796, 0.0004999999583333375104079166},
    {-1e-9, -5.0, 0.0, -2.50000000125, 0.2231435513142097555162951,
     1.2499999999999999996875, 0.50000000025, 0.49999999975,
     5.000000000000000310991291e-10},
    {0.0, -5.0, 0.0, -2.5, 0.2231435513142097557662951, 1.25, 0.5, 0.5, 0.0},
    {1e-9, -5.0, 0.0, -2.49999999875, 0.2231435513142097555162951,
     1.2499999999999999996875, 0.49999999975, 0.50000000025,
     -5.000000000000000310991291e-10},
    {1e-3, -5.0, 0.0, -2.49875000010416665622398, 0.2231433013142201724322569,
     1.249999687500052083325942, 0.499750000020833331244796,
     0.500249999979166668755204, -0.0004999999583333375104079166},
    {0.15, -5.0, 0.0, -2.31285077328125225967493, 0.2175238168550362199886304,
     1.242995033387714951380246, 0.462570154656250451934986,
     0.537429845343749548065014, -0.07485969068749909613002798},
    {0.35, -5.0, 0.0, -2.066912105413349737951733, 0.1926736015965463141872452,
     1.212486975112500502129155, 0.4133824210826699475903465,
     0.5866175789173300524096535, -0.1732351578346601048193069},
    {0.73, -5.0, 0.0, -1.625973637088432397968219, 0.09277568284876645117615638,
     1.097215583387115345065448, 0.3251947274176864795936438,
     0.6748052725823135204063562, -0.3496105451646270408127124},
    {3.7, -5.0, 0.0, -0.1206351070883459854898218, -2.139407779433458113451944,
     0.1177245412759026447232268, 0.02412702141766919709796437,
     0.9758729785823308029020356, -0.9517459571646616058040713},
    {20.0, -5.0, 0.0, -1.030576809095101790715431e-8, -18.390562091688206866028,
     1.030576806970924671826147e-8, 2.061153618190203581430862e-9,
     0.9999999979388463818097964, -0.9999999958776927636195928},
    {40.0, -5.0, 0.0, -2.12417712764579448864036e-17,
     -38.39056208756589963389595, 2.124177127645794479616104e-17,
     4.248354255291588977280721e-18, 0.9999999999999999957516457,
     -0.9999999999999999915032915},
    {700.0, -5.0, 0.0, -4.929838271879885428352686e-304,
     -698.3905620875658996253992, 4.929838271879885428352686e-304,
     9.859676543759770856705373e-305, 1.0, -1.0},
    {-745.0, 1.0, 5.0, 1.0, -743.6137056388801093811655,
     1.128940292188774830541376e-323, 1.0, 2.82235073047193707635344e-324, 1.0},
    {-700.0, 1.0, 5.0, 1.0, -698.6137056388801093811655,
     3.943870617503908342682149e-304, 1.0, 9.859676543759770856705373e-305,
     1.0},
    {-40.0, 1.0, 5.0, 1.000000000000000016993417, -38.61370563888010938966224,
     1.699341702116635583692883e-17, 0.9999999999999999957516457,
     4.248354255291588977280721e-18, 0.9999999999999999915032915},
    {-20.0, 1.0, 5.0, 1.000000008244614472760814, -18.6137056430024166217943,
     8.244614455767397374609178e-9, 0.9999999979388463818097964,
     2.061153618190203581430862e-9, 0.9999999958776927636195928},
    {-3.7, 1.0, 5.0, 1.096508085670676788391857, -2.362551330747667869218239,
     0.09417963302072211577858143, 0.9758729785823308029020356,
     0.02412702141766919709796437, 0.9517459571646616058040713},
    {-0.73, 1.0, 5.0, 2.300778909670745918374575, -0.1303678684654433045901387,
     0.8777724667096922760523587, 0.6748052725823135204063562,
     0.3251947274176864795936438, 0.3496105451646270408127124},
    {-1e-3, 1.0, 5.0, 2.999000000083333324979184,
     -0.0000002499999895833340381860651, 0.9999997500000416666607535,
     0.500249999979166668755204, 0.499750000020833331244796,
     0.0004999999583333375104079166},
    {-1e-9, 1.0, 5.0, 2.999999999, -2.500000000000000311303791e-19,
     0.99999999999999999975, 0.50000000025, 0.49999999975,
     5.000000000000000310991291e-10},
    {0.0, 1.0, 5.0, 3.0, 0.0, 1.0, 0.5, 0.5, 0.0},
    {1e-9, 1.0, 5.0, 3.000000001, -2.500000000000000311303791e-19,
     0.99999999999999999975, 0.49999999975, 0.50000000025,
     -5.000000000000000310991291e-10},
    {1e-3, 1.0, 5.0, 3.000999999916666675020816,
     -0.0000002499999895833340381860651, 0.9999997500000416666607535,
     0.499750000020833331244796, 0.500249999979166668755204,
     -0.0004999999583333375104079166},
    {0.15, 1.0, 5.0, 3.149719381374998192260056, -0.005619734459173535777664713,
     0.9943960267101719611041968, 0.462570154656250451934986,
     0.537429845343749548065014, -0.07485969068749909613002798},
    {0.35, 1.0, 5.0, 3.346470315669320209638614, -0.03046994971766344157904994,
     0.9699895800900004017033243, 0.4133824210826699475903465,
     0.5866175789173300524096535, -0.1732351578346601048193069},
    {0.73, 1.0, 5.0, 3.699221090329254081625425, -0.1303678684654433045901387,
     0.8777724667096922760523587, 0.3251947274176864795936438,
     0.6748052725823135204063562, -0.3496105451646270408127124},
    {3.7, 1.0, 5.0, 4.903491914329323211608143, -2.362551330747667869218239,
     0.09417963302072211577858143, 0.02412702141766919709796437,
     0.9758729785823308029020356, -0.9517459571646616058040713},
    {20.0, 1.0, 5.0, 4.999999991755385527239186, -18.6137056430024166217943,
     8.244614455767397374609178e-9, 2.061153618190203581430862e-9,
     0.9999999979388463818097964, -0.9999999958776927636195928},
    {40.0, 1.0, 5.0, 4.999999999999999983006583, -38.61370563888010938966224,
     1.699341702116635583692883e-17, 4.248354255291588977280721e-18,
     0.9999999999999999957516457, -0.9999999999999999915032915},
    {700.0, 1.0, 5.0, 5.0, -698.6137056388801093811655,
     3.943870617503908342682149e-304, 9.859676543759770856705373e-305, 1.0,
     -1.0},
    {-745.0, 0.0, 10.0, 2.82235073047193707635344e-323,
     -742.697414907005954315982, 2.82235073047193707635344e-323, 1.0,
     2.82235073047193707635344e-324, 1.0},
    {-700.0, 0.0, 10.0, 9.859676543759770856705373e-304,
     -697.697414907005954315982, 9.859676543759770856705373e-304, 1.0,
     9.859676543759770856705373e-305, 1.0},
    {-40.0, 0.0, 10.0, 4.248354255291588977280721e-17,
     -37.69741490700595432447872, 4.248354255291588959232207e-17,
     0.9999999999999999957516457, 4.248354255291588977280721e-18,
     0.9999999999999999915032915},
    {-20.0, 0.0, 10.0, 2.061153618190203581430862e-8,
     -17.69741491112826155661077, 2.061153613941849343652295e-8,
     0.9999999979388463818097964, 2.061153618190203581430862e-9,
     0.9999999958776927636195928},
    {-3.7, 0.0, 10.0, 0.2412702141766919709796437, -1.446260598873512804034712,
     0.2354490825518052894464536, 0.9758729785823308029020356,
     0.02412702141766919709796437, 0.9517459571646616058040713},
    {-0.73, 0.0, 10.0, 3.251947274176864795936438, 0.7859228634087117605933885,
     2.194431166774230690130897, 0.6748052725823135204063562,
     0.3251947274176864795936438, 0.3496105451646270408127124},
    {-1e-3, 0.0, 10.0, 4.99750000020833331244796, 0.916290481874165481849489,
     2.499999375000104166651884, 0.500249999979166668755204,
     0.499750000020833331244796, 0.0004999999583333375104079166},
    {-1e-9, 0.0, 10.0, 4.9999999975, 0.9162907318741550649335272,
     2.499999999999999999375, 0.50000000025, 0.49999999975,
     5.000000000000000310991291e-10},
    {0.0, 0.0, 10.0, 5.0, 0.9162907318741550651835272, 2.5, 0.5, 0.5, 0.0},
    {1e-9, 0.0, 10.0, 5.0000000025, 0.9162907318741550649335272,
     2.499999999999999999375, 0.49999999975, 0.50000000025,
     -5.000000000000000310991291e-10},
    {1e-3, 0.0, 10.0, 5.00249999979166668755204, 0.916290481874165481849489,
     2.499999375000104166651884, 0.499750000020833331244796,
     0.500249999979166668755204, -0.0004999999583333375104079166},
    {0.15, 0.0, 10.0, 5.37429845343749548065014, 0.9106709974149815294058625,
     2.485990066775429902760492, 0.462570154656250451934986,
     0.537429845343749548065014, -0.07485969068749909613002798},
    {0.35, 0.0, 10.0, 5.866175789173300524096535, 0.8858207821564916236044773,
     2.424973950225001004258311, 0.4133824210826699475903465,
     0.5866175789173300524096535, -0.1732351578346601048193069},
    {0.73, 0.0, 10.0, 6.748052725823135204063562, 0.7859228634087117605933885,
     2.194431166774230690130897, 0.3251947274176864795936438,
     0.6748052725823135204063562, -0.3496105451646270408127124},
    {3.7, 0.0, 10.0, 9.758729785823308029020356, -1.446260598873512804034712,
     0.2354490825518052894464536, 0.02412702141766919709796437,
     0.9758729785823308029020356, -0.9517459571646616058040713},
    {20.0, 0.0, 10.0, 9.999999979388463818097964, -17.69741491112826155661077,
     2.061153613941849343652295e-8, 2.061153618190203581430862e-9,
     0.9999999979388463818097964, -0.9999999958776927636195928},
    {40.0, 0.0, 10.0, 9.999999999999999957516457, -37.69741490700595432447872,
     4.248354255291588959232207e-17, 4.248354255291588977280721e-18,
     0.9999999999999999957516457, -0.9999999999999999915032915},
    {700.0, 0.0, 10.0, 10.0, -697.697414907005954315982,
     9.859676543759770856705373e-304, 9.859676543759770856705373e-305, 1.0,
     -1.0},
    {-745.0, -1.39, 1.19, -1.389999999999999902300374,
     -744.052210601066474002274, 7.281664884617597230844203e-324, 1.0,
     2.82235073047193707635344e-324, 1.0},
    {-700.0, -1.39, 1.19, -1.389999999999999902300374,
     -699.052210601066474002274, 2.543796548290020732158403e-304, 1.0,
     9.859676543759770856705373e-305, 1.0},
    {-40.0, -1.39, 1.19, -1.38999999999999989133962,
     -39.05221060106647401077076, 1.096075397865229887335868e-17,
     0.9999999999999999957516457, 4.248354255291588977280721e-18,
     0.9999999999999999915032915},
    {-20.0, -1.39, 1.19, -1.389999994682223567369649,
     -19.05221060518878124290281, 5.317776323969970995408653e-9,
     0.9999999979388463818097964, 2.061153618190203581430862e-9,
     0.9999999958776927636195928},
    {-3.7, -1.39, 1.19, -1.327752284742413377430573,
     -2.801056292934032490326751, 0.06074586329836576112213152,
     0.9758729785823308029020356, 0.02412702141766919709796437,
     0.9517459571646616058040713},
    {-0.73, -1.39, 1.19, -0.5509976032623688340500325,
     -0.5688728306518079256986502, 0.5661632410277514849199825,
     0.6748052725823135204063562, 0.3251947274176864795936438,
     0.3496105451646270408127124},
    {-1e-3, -1.39, 1.19, -0.1006449999462499831462181,
     -0.4385052121863542044425497, 0.6449998387500268372486126,
     0.500249999979166668755204, 0.499750000020833331244796,
     0.0004999999583333375104079166},
    {-1e-9, -1.39, 1.19, -0.1000000006449999777955395,
     -0.4385049621863646213585115, 0.6449999999999999620911672, 0.50000000025,
     0.49999999975, 5.000000000000000310991291e-10},
    {0.0, -1.39, 1.19, -0.09999999999999997779553951,
     -0.4385049621863646211085115, 0.6449999999999999622524172, 0.5, 0.5, 0.0},
    {1e-9, -1.39, 1.19, -0.09999999935499997779553951,
     -0.4385049621863646213585115, 0.6449999999999999620911672, 0.49999999975,
     0.50000000025, -5.000000000000000310991291e-10},
    {1e-3, -1.39, 1.19, -0.09935500005374997244486087,
     -0.4385052121863542044425497, 0.6449998387500268372486126,
     0.499750000020833331244796, 0.500249999979166668755204,
     -0.0004999999583333375104079166},
    {0.15, -1.39, 1.19, -0.003430999013126149439348169,
     -0.4441246966455381568861762, 0.6413854372280608773761605,
     0.462570154656250451934986, 0.537429845343749548065014,
     -0.07485969068749909613002798},
    {0.35, -1.39, 1.19, 0.1234733536067115443429495,
     -0.4689749119040280626875615, 0.6256432791580502224838822,
     0.4133824210826699475903465, 0.5866175789173300524096535,
     -0.1732351578346601048193069},
    {0.73, -1.39, 1.19, 0.3509976032623688784589535,
     -0.5688728306518079256986502, 0.5661632410277514849199825,
     0.3251947274176864795936438, 0.6748052725823135204063562,
     -0.3496105451646270408127124},
    {3.7, -1.39, 1.19, 1.127752284742413421839494, -2.801056292934032490326751,
     0.06074586329836576112213152, 0.02412702141766919709796437,
     0.9758729785823308029020356, -0.9517459571646616058040713},
    {20.0, -1.39, 1.19, 1.18999999468222361177857, -19.05221060518878124290281,
     5.317776323969970995408653e-9, 2.061153618190203581430862e-9,
     0.9999999979388463818097964, -0.9999999958776927636195928},
    {40.0, -1.39, 1.19, 1.189999999999999935748541, -39.05221060106647401077076,
     1.096075397865229887335868e-17, 4.248354255291588977280721e-18,
     0.9999999999999999957516457, -0.9999999999999999915032915},
    {700.0, -1.39, 1.19, 1.189999999999999946709295, -699.052210601066474002274,
     2.543796548290020732158403e-304, 9.859676543759770856705373e-305, 1.0,
     -1.0},
};

struct LuRun {
  std::vector<double> value, x_adj, lb_adj, ub_adj;
  double jac = 0.0;
};

// One OP_CONSTRAIN_LU call over xs with shared bounds; the reverse pass is
// seeded with d(value) = dout for every element and d(jac) = jac_adj.
static LuRun run_lu_kernel(const std::vector<double>& xs, double lb, double ub,
                           double dout, double jac_adj) {
  using namespace stanli;
  const int64_t n = static_cast<int64_t>(xs.size());
  LuRun r;
  r.value.assign(n, 0.0);
  r.x_adj.assign(n, 0.0);
  std::vector<double> scratch(n + 1), seed(n, dout), x = xs;
  double lb_v = lb, ub_v = ub, lb_adj = 0.0, ub_adj = 0.0;
  KernelCtx ctx;
  ctx.n_in = 3;
  ctx.in[0] = {x.data(), n};
  ctx.in[1] = {&lb_v, 1};
  ctx.in[2] = {&ub_v, 1};
  ctx.out = {r.value.data(), n};
  ctx.out2 = {&r.jac, 1};
  ctx.scratch = scratch.data();
  const Kernel& k = *find_kernel(OP_CONSTRAIN_LU);
  k.forward(ctx);
  ctx.in_adj[0] = {r.x_adj.data(), n};
  ctx.in_adj[1] = {&lb_adj, 1};
  ctx.in_adj[2] = {&ub_adj, 1};
  ctx.out_adj_vec = {seed.data(), n};
  ctx.out2_adj = jac_adj;
  k.backward(ctx);
  r.lb_adj = {lb_adj};
  r.ub_adj = {ub_adj};
  return r;
}

static void test_lu_true_values() {
  // Values and partials are held to a few ULP of their own size, except in
  // two places where the inputs limit them. Below the smallest normal
  // double, exp(-|x|) itself is rounded to a few subnormal steps. With
  // bounds (-1.39, 1.19) the value crosses zero at x = 0.155; near there it
  // is the difference of two terms up to 350 times its size, so it is
  // measured in ULP of the larger bound. The log Jacobian keeps Stan Math's
  // formula, log(ub - lb) + (-|x| - 2 log1p(exp(-|x|))), whose parts can
  // cancel, so it is measured in ULP of the larger part. 1 - 2 il cancels near
  // x = 0 when it is formed from a rounded il, in Stan Math's form and in ours
  // alike, so d jac / dx is checked where |x| >= 1 only.
  enum { kValue, kSubnormal, kCrossing, kJac, kDx, kBound, kJacDx, kKinds };
  const char* names[kKinds] = {"value",  "subnormal", "crossing zero",
                               "jac",    "dvalue/dx", "dvalue/dbound",
                               "djac/dx"};
  // The subnormal bound is Windows x86-64's; the other platforms of CI
  // measured 9.
  const double bounds[kKinds] = {1, 11, 1.25, 1.25, 2, 1, 0};
  double worst[kKinds] = {};
  for (const LuTruth& c : kLuTruth) {
    const std::string tag = "lu true x=" + std::to_string(c.x) + " (" +
                            std::to_string(c.lb) + ", " + std::to_string(c.ub) +
                            ")";
    const LuRun v = run_lu_kernel({c.x}, c.lb, c.ub, 1.0, 0.0);
    const LuRun j = run_lu_kernel({c.x}, c.lb, c.ub, 0.0, 1.0);
    const auto check = [&](int kind, const std::string& what, double d) {
      worst[kind] = std::max(worst[kind], d);
      if (d > bounds[kind]) {
        ++failures;
        std::printf("FAIL %s %s: %g ULP over the bound %g\n", tag.c_str(),
                    what.c_str(), d, bounds[kind]);
      }
    };
    const auto own = [](double got, double want) {
      return static_cast<double>(ulp_distance(got, want));
    };
    const auto ulps_of = [](double got, double want, double scale) {
      return std::abs(got - want) / (std::nextafter(scale, INFINITY) - scale);
    };
    if (std::abs(c.value) < DBL_MIN)
      check(kSubnormal, "value", own(v.value[0], c.value));
    else if (c.lb == -1.39)
      check(kCrossing, "value", ulps_of(v.value[0], c.value, 1.39));
    else
      check(kValue, "value", own(v.value[0], c.value));
    const double parts =
        std::max(std::abs(std::log(c.ub - c.lb)),
                 std::abs(c.x) + 2.0 * std::log1p(std::exp(-std::abs(c.x))));
    check(kJac, "jac", ulps_of(v.jac, c.jac, parts));
    check(std::abs(c.dvalue_dx) < DBL_MIN ? kSubnormal : kDx, "dvalue/dx",
          own(v.x_adj[0], c.dvalue_dx));
    check(kBound, "dvalue/dlb", own(v.lb_adj[0], c.dvalue_dlb));
    check(kBound, "dvalue/dub", own(v.ub_adj[0], c.dvalue_dub));
    if (std::abs(c.x) >= 1.0)
      check(kJacDx, "djac/dx", own(j.x_adj[0], c.djac_dx));
  }
  for (int q = 0; q < kKinds; ++q)
    print_ulp_measure("test_transforms", std::string("lu true ") + names[q],
                      worst[q], bounds[q]);

  // A container of any length takes the same per-element arithmetic as a
  // single element, so its values and partials are the scalar call's bits.
  for (size_t b = 0; b < std::size(kLuTruth);) {
    const double lb = kLuTruth[b].lb, ub = kLuTruth[b].ub;
    std::vector<double> xs;
    size_t e = b;
    for (; e < std::size(kLuTruth) && kLuTruth[e].lb == lb &&
           kLuTruth[e].ub == ub;
         ++e)
      xs.push_back(kLuTruth[e].x);
    const LuRun vec = run_lu_kernel(xs, lb, ub, 1.0, 0.0);
    for (size_t i = 0; i < xs.size(); ++i) {
      const LuRun one = run_lu_kernel({xs[i]}, lb, ub, 1.0, 0.0);
      const std::string tag = "lu vector element " + std::to_string(i) + " (" +
                              std::to_string(lb) + ", " + std::to_string(ub) +
                              ")";
      expect_eq(tag + " value", vec.value[i], one.value[0]);
      expect_eq(tag + " dvalue/dx", vec.x_adj[i], one.x_adj[0]);
    }
    b = e;
  }
}

// The log Jacobian of a long container is a sum of one term per element.
// Added in one running sum, as Stan Math adds
// them, 2000 terms lose up to about 300 ULP; the kernels add them pairwise.
// Each case compares the summed Jacobian with the exact sum of the terms
// that the same kernel forms for one element at a time, except the first,
// whose true value -4000 log(2) needs no per-term reference. Each bound is
// the largest distance that CI measured over macOS, Linux and Windows on
// x86-64 and arm64.
static double kernel_jacobian(uint16_t opcode, const std::vector<double>& x,
                              std::vector<double> b1, std::vector<double> b2) {
  using namespace stanli;
  const int64_t n = static_cast<int64_t>(x.size());
  std::vector<double> in = x, out(n), scratch(n + 1);
  double jac = 0.0;
  KernelCtx ctx;
  ctx.n_in = opcode == OP_CONSTRAIN_LOWER ? 2 : 3;
  ctx.in[0] = {in.data(), n};
  ctx.in[1] = {b1.data(), static_cast<int64_t>(b1.size())};
  ctx.in[2] = {b2.data(), static_cast<int64_t>(b2.size())};
  ctx.out = {out.data(), n};
  ctx.out2 = {&jac, 1};
  ctx.scratch = scratch.data();
  find_kernel(opcode)->forward(ctx);
  return jac;
}

static void test_long_jacobian_sums() {
  using namespace stanli;
  constexpr int64_t n = 2000;
  // Doubles with full mantissas, formed the same way on every platform.
  const auto arg = [](int64_t i) {
    return static_cast<double>((i * 7919) % 10007) / 10007.0;
  };
  struct Case {
    const char* name;
    double got, want;
    uint64_t bound;
  };
  std::vector<Case> cases;
  {
    const std::vector<double> zeros(n, 0.0);
    cases.push_back({"lu zeros",
                     kernel_jacobian(OP_CONSTRAIN_LU, zeros, {0.0}, {1.0}),
                     -2772.588722239781237668928, 0});
  }
  {
    std::vector<double> x(n);
    ExactSum exact;
    for (int64_t i = 0; i < n; ++i) {
      x[i] = 8.0 * arg(i) - 4.0;
      exact.add(kernel_jacobian(OP_CONSTRAIN_LU, {x[i]}, {-1.5}, {2.0}));
    }
    cases.push_back({"lu varied",
                     kernel_jacobian(OP_CONSTRAIN_LU, x, {-1.5}, {2.0}),
                     exact.value(), 0});
  }
  {
    std::vector<double> x(n);
    ExactSum exact;
    for (int64_t i = 0; i < n; ++i) {
      x[i] = arg(i);
      exact.add(x[i]);
    }
    cases.push_back({"lower", kernel_jacobian(OP_CONSTRAIN_LOWER, x, {0.0}, {}),
                     exact.value(), 0});
  }
  {
    std::vector<double> x(n, 0.25), sigma(n), mu(n, 0.0);
    ExactSum exact;
    for (int64_t i = 0; i < n; ++i) {
      sigma[i] = 0.5 + arg(i);
      exact.add(std::log(sigma[i]));
    }
    cases.push_back({"offset multiplier",
                     kernel_jacobian(OP_CONSTRAIN_OFFSET_MULT, x, mu, sigma),
                     exact.value(), 0});
  }
  for (const Case& c : cases)
    expect_ulp_measured("test_transforms",
                        std::string("jacobian sum ") + c.name, c.got, c.want,
                        c.bound);
}

// A callable bound transform (lower_bound_jacobian, ...) runs on the graph
// kernel, or through run_transform_call in an island or the interpreter,
// and both must give the same bits: the values, the log Jacobian and, on
// vars, the adjoints of x and of each bound. The cases cover a scalar and a
// container longer than kPairwiseBlock, shared and per-element bounds,
// bounds -c and c, values near zero and both tails.
struct PathCase {
  const char* name;
  stanli::CallableTransformKind kind;
  std::vector<double> x, b1, b2;
};

static void check_paths(const PathCase& c) {
  using namespace stanli;
  using stan::math::var;
  const int64_t n = static_cast<int64_t>(c.x.size());
  const bool two = c.kind == CallableTransformKind::LowerUpper ||
                   c.kind == CallableTransformKind::OffsetMultiplier;
  const uint16_t opcode =
      c.kind == CallableTransformKind::Lower        ? OP_CONSTRAIN_LOWER
      : c.kind == CallableTransformKind::Upper      ? OP_CONSTRAIN_UPPER
      : c.kind == CallableTransformKind::LowerUpper ? OP_CONSTRAIN_LU
                                                    : OP_CONSTRAIN_OFFSET_MULT;
  std::vector<double> dout(n);
  for (int64_t i = 0; i < n; ++i) dout[i] = 0.75 + 0.125 * double(i % 5);
  const double jac_adj = 1.0;
  // The graph kernel.
  std::vector<double> x = c.x, b1 = c.b1, b2 = c.b2, out(n), scratch(n + 1);
  std::vector<double> x_adj(n, 0.0), b1_adj(b1.size(), 0.0),
      b2_adj(b2.size(), 0.0);
  double jac = 0.0;
  KernelCtx ctx;
  ctx.n_in = two ? 3 : 2;
  ctx.in[0] = {x.data(), n};
  ctx.in[1] = {b1.data(), static_cast<int64_t>(b1.size())};
  ctx.in[2] = {b2.data(), static_cast<int64_t>(b2.size())};
  ctx.out = {out.data(), n};
  ctx.out2 = {&jac, 1};
  ctx.scratch = scratch.data();
  const Kernel& k = *find_kernel(opcode);
  k.forward(ctx);
  ctx.in_adj[0] = {x_adj.data(), n};
  ctx.in_adj[1] = {b1_adj.data(), static_cast<int64_t>(b1.size())};
  ctx.in_adj[2] = {b2_adj.data(), static_cast<int64_t>(b2.size())};
  ctx.out_adj_vec = {dout.data(), n};
  ctx.out2_adj = jac_adj;
  k.backward(ctx);
  // The register program: x, the bounds, the result and the Jacobian in one
  // register file.
  TransformCall tr;
  tr.kind = c.kind;
  tr.direction = TransformDirection::Jacobian;
  tr.n_in = two ? 3 : 2;
  const int32_t nb1 = static_cast<int32_t>(b1.size());
  const int32_t nb2 = static_cast<int32_t>(b2.size());
  tr.in[0] = 0;
  tr.in_len[0] = static_cast<int32_t>(n);
  tr.in[1] = static_cast<int32_t>(n);
  tr.in_len[1] = nb1;
  tr.in[2] = static_cast<int32_t>(n) + nb1;
  tr.in_len[2] = nb2;
  tr.out = static_cast<int32_t>(n) + nb1 + nb2;
  tr.out_len = static_cast<int32_t>(n);
  tr.jac = tr.out + tr.out_len;
  const auto fill = [&](auto* reg) {
    for (int64_t i = 0; i < n; ++i) reg[i] = c.x[i];
    for (int32_t i = 0; i < nb1; ++i) reg[tr.in[1] + i] = c.b1[i];
    for (int32_t i = 0; i < nb2; ++i) reg[tr.in[2] + i] = c.b2[i];
  };
  std::vector<double> dreg(tr.jac + 1, 0.0);
  fill(dreg.data());
  run_transform_call(tr, dreg.data());
  const std::string tag = std::string("paths ") + c.name;
  for (int64_t i = 0; i < n; ++i)
    expect_eq(tag + " double value " + std::to_string(i), dreg[tr.out + i],
              out[i]);
  expect_eq(tag + " double jacobian", dreg[tr.jac], jac);
  {
    stan::math::nested_rev_autodiff nested;
    std::vector<var> vreg(tr.jac + 1, var(0.0));
    fill(vreg.data());
    run_transform_call(tr, vreg.data());
    var objective = jac_adj * vreg[tr.jac];
    for (int64_t i = 0; i < n; ++i)
      objective = objective + dout[i] * vreg[tr.out + i];
    objective.grad();
    for (int64_t i = 0; i < n; ++i) {
      expect_eq(tag + " var value " + std::to_string(i), vreg[tr.out + i].val(),
                out[i]);
      expect_eq(tag + " var x adjoint " + std::to_string(i), vreg[i].adj(),
                x_adj[i]);
    }
    expect_eq(tag + " var jacobian", vreg[tr.jac].val(), jac);
    for (int32_t i = 0; i < nb1; ++i)
      expect_eq(tag + " var bound adjoint " + std::to_string(i),
                vreg[tr.in[1] + i].adj(), b1_adj[i]);
    for (int32_t i = 0; i < nb2; ++i)
      expect_eq(tag + " var second bound adjoint " + std::to_string(i),
                vreg[tr.in[2] + i].adj(), b2_adj[i]);
  }
}

// free_leaf_shape against the sizes that Stan Math's *_free functions take.
// A K by 0 sum_to_zero matrix is a matrix, not a vector of K (whose
// unconstrained leaf would read K values from a leaf that holds none), and
// no accepted leaf has an unconstrained leaf of negative size.
static void test_free_leaf_shape_sizes() {
  using namespace stanli;
  using K = CallableTransformKind;
  struct Case {
    const char* name;
    K kind;
    int64_t rows, cols;
    bool matrix;
    bool ok;
    int64_t out_rows, out_cols;
    bool out_matrix;
  };
  const Case cases[] = {
      {"ordered 0", K::Ordered, 0, 0, false, true, 0, 0, false},
      {"ordered matrix", K::Ordered, 3, 2, true, false, 0, 0, false},
      {"positive_ordered 3", K::PositiveOrdered, 3, 0, false, true, 3, 0,
       false},
      {"unit_vector 3x0 matrix", K::UnitVector, 3, 0, true, false, 0, 0, false},
      {"unit_vector 0", K::UnitVector, 0, 0, false, true, 0, 0, false},
      {"simplex 0", K::Simplex, 0, 0, false, false, 0, 0, false},
      {"simplex 1", K::Simplex, 1, 0, false, true, 0, 0, false},
      {"simplex matrix", K::Simplex, 3, 3, true, false, 0, 0, false},
      {"sum_to_zero vector 0", K::SumToZero, 0, 0, false, false, 0, 0, false},
      {"sum_to_zero vector 1", K::SumToZero, 1, 0, false, true, 0, 0, false},
      {"sum_to_zero vector 4", K::SumToZero, 4, 0, false, true, 3, 0, false},
      {"sum_to_zero 3x0", K::SumToZero, 3, 0, true, false, 0, 0, true},
      {"sum_to_zero 0x3", K::SumToZero, 0, 3, true, false, 0, 0, true},
      {"sum_to_zero 1x1", K::SumToZero, 1, 1, true, true, 0, 0, true},
      {"sum_to_zero 3x4", K::SumToZero, 3, 4, true, true, 2, 3, true},
      {"stochastic_column 0x0", K::StochasticColumn, 0, 0, true, false, 0, 0,
       true},
      {"stochastic_column 0x3", K::StochasticColumn, 0, 3, true, false, 0, 0,
       true},
      {"stochastic_column 2x0", K::StochasticColumn, 2, 0, true, true, 1, 0,
       true},
      {"stochastic_column vector", K::StochasticColumn, 3, 0, false, false, 0,
       0, false},
      {"stochastic_row 3x0", K::StochasticRow, 3, 0, true, false, 0, 0, true},
      {"stochastic_row 0x2", K::StochasticRow, 0, 2, true, true, 0, 1, true},
      {"cholesky_factor_corr 0x0", K::CholeskyFactorCorr, 0, 0, true, true, 0,
       0, false},
      {"cholesky_factor_corr 2x3", K::CholeskyFactorCorr, 2, 3, true, false, 0,
       0, false},
      {"corr_matrix 2x3", K::CorrMatrix, 2, 3, true, false, 0, 0, false},
      {"corr_matrix 3x3", K::CorrMatrix, 3, 3, true, true, 3, 0, false},
      {"cov_matrix 0x0", K::CovMatrix, 0, 0, true, true, 0, 0, false},
      {"cov_matrix 3x2", K::CovMatrix, 3, 2, true, false, 0, 0, false},
      {"cholesky_factor_cov 1x4", K::CholeskyFactorCov, 1, 4, true, false, 0, 0,
       false},
      {"cholesky_factor_cov 0x0", K::CholeskyFactorCov, 0, 0, true, true, 0, 0,
       false},
      {"cholesky_factor_cov 3x0", K::CholeskyFactorCov, 3, 0, true, true, 0, 0,
       false},
      {"cholesky_factor_cov 4x2", K::CholeskyFactorCov, 4, 2, true, true, 7, 0,
       false},
      {"negative rows", K::Ordered, -1, 0, false, false, 0, 0, false},
      {"negative cols", K::StochasticRow, 2, -1, true, false, 0, 0, true},
  };
  for (const Case& c : cases) {
    int64_t rows = -7, cols = -7;
    bool matrix = !c.out_matrix;
    const char* why = nullptr;
    const bool ok = free_leaf_shape(c.kind, c.rows, c.cols, c.matrix, &rows,
                                    &cols, &matrix, &why);
    const std::string tag = std::string("free_leaf_shape ") + c.name;
    expect_true(tag + " accepts as Stan Math does", ok == c.ok);
    expect_true(tag + " gives a reason when it refuses",
                ok || (why != nullptr && why[0] != '\0'));
    expect_true(tag + " output is never negative", rows >= 0 && cols >= 0);
    expect_true(tag + " output kind", matrix == c.out_matrix);
    if (c.ok) {
      expect_true(tag + " output rows", rows == c.out_rows);
      expect_true(tag + " output cols", cols == c.out_cols);
    }
  }
}

// OP_FREE_STRUCTURED refuses a leaf that Stan Math refuses, before it reads
// any input, and an empty batch of such leaves (Stan Math checks no leaf of
// an empty array) runs nothing.
static void test_free_structured_kernel_sizes() {
  using namespace stanli;
  using K = CallableTransformKind;
  const Kernel& free_k = *find_kernel(OP_FREE_STRUCTURED);
  struct Case {
    const char* name;
    K kind;
    int in_rows, in_cols, batch, out_rows, out_cols, matrix;
  };
  const Case refused[] = {
      // Two 3 by 0 matrices hold no values; read as vectors of 3 they would
      // be read past the end.
      {"sum_to_zero 2 x (3x0) as matrices", K::SumToZero, 3, 0, 2, 2, 0, 1},
      {"sum_to_zero 2 x (3x0) as matrices, -1 cols", K::SumToZero, 3, 0, 2, 2,
       -1, 1},
      {"simplex 0", K::Simplex, 0, 0, 1, 0, 0, 0},
      {"stochastic_column 0x0", K::StochasticColumn, 0, 0, 1, 0, 0, 1},
      {"stochastic_row 2x0", K::StochasticRow, 2, 0, 1, 2, 0, 1},
      {"cholesky_factor_cov 1x4", K::CholeskyFactorCov, 1, 4, 1, 0, 0, 1},
      {"corr_matrix 2x3", K::CorrMatrix, 2, 3, 1, 1, 0, 1},
      {"unit_vector as a 3x0 matrix", K::UnitVector, 3, 0, 1, 3, 0, 1},
  };
  // A guard value after the (empty) input: any read of it is a bug that
  // AddressSanitizer would also report for a heap buffer.
  std::vector<double> in(8, std::numeric_limits<double>::quiet_NaN());
  std::vector<double> out(8, 0.0), adj(8, 0.0), seed(8, 1.0);
  for (const Case& c : refused) {
    const int idata[7] = {static_cast<int>(c.kind),
                          c.in_rows,
                          c.in_cols,
                          c.batch,
                          c.out_rows,
                          c.out_cols,
                          c.matrix};
    KernelCtx ctx;
    ctx.n_in = 1;
    ctx.in[0] = {in.data(), 0};
    ctx.out = {out.data(), 8};
    ctx.in_adj[0] = {adj.data(), 0};
    ctx.out_adj_vec = {seed.data(), 8};
    ctx.idata = idata;
    ctx.n_idata = 7;
    for (const bool backward : {false, true}) {
      bool threw = false;
      try {
        if (backward)
          free_k.backward(ctx);
        else
          free_k.forward(ctx);
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      expect_true(std::string("free_structured refuses ") + c.name +
                      (backward ? " (backward)" : " (forward)"),
                  threw);
    }
  }
  // An empty array of 3 by 0 sum_to_zero matrices: nothing to check or run.
  {
    const int idata[7] = {static_cast<int>(K::SumToZero), 3, 0, 0, 0, 0, 1};
    KernelCtx ctx;
    ctx.n_in = 1;
    ctx.in[0] = {in.data(), 0};
    ctx.out = {out.data(), 0};
    ctx.in_adj[0] = {adj.data(), 0};
    ctx.out_adj_vec = {seed.data(), 0};
    ctx.idata = idata;
    ctx.n_idata = 7;
    bool threw = false;
    try {
      free_k.forward(ctx);
      free_k.backward(ctx);
    } catch (const std::exception&) {
      threw = true;
    }
    expect_true("free_structured runs an empty batch of 3x0 sum_to_zero",
                !threw);
  }
  // A 2 by 3 sum_to_zero matrix stays a matrix when it is a single leaf,
  // and gives sum_to_zero_free's 1 by 2 result.
  {
    Eigen::MatrixXd z(2, 3);
    z << 0.5, -0.25, 0.125, -0.5, 0.25, -0.125;
    const Eigen::MatrixXd want = stan::math::sum_to_zero_free(z);
    const int idata[7] = {static_cast<int>(K::SumToZero), 2, 3, 1, 1, 2, 1};
    std::vector<double> got(2, 0.0);
    KernelCtx ctx;
    ctx.n_in = 1;
    ctx.in[0] = {z.data(), 6};
    ctx.out = {got.data(), 2};
    ctx.idata = idata;
    ctx.n_idata = 7;
    free_k.forward(ctx);
    for (int i = 0; i < 2; ++i)
      expect_eq("free_structured sum_to_zero 2x3 " + std::to_string(i),
                got[(size_t)i], want.data()[i]);
  }
}

// Verify OP_FREE_STRUCTURED (all 12 structured transforms, plus SumToZeroMat)
// forward + backward gradients + edge cases, and OP_CONSTRAIN_SUM_TO_ZERO_MAT
// through the unified structured transform helper.
static void test_structured_free_kernel() {
  using namespace stanli;
  using K = CallableTransformKind;
  using stan::math::var;

  struct FreeCase {
    const char* name;
    K kind;
    uint16_t constrain_op;
    int batch;
    int in_rows;
    int in_cols;
    int out_rows;
    int out_cols;
    std::vector<double> raw;
  };

  const std::vector<FreeCase> cases = {
      {"ordered",
       K::Ordered,
       OP_CONSTRAIN_ORDERED,
       2,
       4,
       0,
       4,
       0,
       {-0.5, 0.2, -0.3, 0.4, 0.1, -0.4, 0.3, -0.2}},
      {"positive_ordered",
       K::PositiveOrdered,
       OP_CONSTRAIN_POS_ORDERED,
       2,
       4,
       0,
       4,
       0,
       {-0.2, 0.3, -0.1, 0.5, 0.4, -0.3, 0.2, -0.5}},
      {"simplex",
       K::Simplex,
       OP_CONSTRAIN_SIMPLEX,
       2,
       4,
       0,
       3,
       0,
       {0.2, -0.4, 0.7, -0.3, 0.5, -0.1}},
      {"unit_vector",
       K::UnitVector,
       OP_CONSTRAIN_UNIT_VECTOR,
       2,
       3,
       0,
       3,
       0,
       {0.4, -0.6, 0.8, -0.5, 0.2, 0.9}},
      {"sum_to_zero_vec",
       K::SumToZero,
       OP_CONSTRAIN_SUM_TO_ZERO,
       2,
       4,
       0,
       3,
       0,
       {0.3, -0.5, 0.2, -0.4, 0.6, -0.1}},
      {"sum_to_zero_mat",
       K::SumToZero,
       OP_CONSTRAIN_SUM_TO_ZERO_MAT,
       2,
       3,
       4,
       2,
       3,
       {0.2, -0.3, 0.4, -0.1, 0.5, -0.2, -0.4, 0.1, -0.2, 0.3, -0.5, 0.6}},
      {"stochastic_column",
       K::StochasticColumn,
       OP_CONSTRAIN_STOCHASTIC_COLUMN,
       2,
       3,
       2,
       2,
       2,
       {0.2, -0.4, 0.5, -0.1, -0.3, 0.6, -0.2, 0.4}},
      {"stochastic_row",
       K::StochasticRow,
       OP_CONSTRAIN_STOCHASTIC_ROW,
       2,
       2,
       3,
       2,
       2,
       {0.3, -0.2, 0.4, -0.5, -0.1, 0.5, -0.3, 0.2}},
      {"cholesky_corr",
       K::CholeskyFactorCorr,
       OP_CONSTRAIN_CHOL_CORR,
       2,
       3,
       3,
       3,
       0,
       {0.2, -0.3, 0.4, -0.4, 0.1, -0.2}},
      {"corr_matrix",
       K::CorrMatrix,
       OP_CONSTRAIN_CORR_MATRIX,
       2,
       3,
       3,
       3,
       0,
       {0.2, -0.3, 0.4, -0.4, 0.1, -0.2}},
      {"cov_matrix",
       K::CovMatrix,
       OP_CONSTRAIN_COV_MATRIX,
       2,
       3,
       3,
       6,
       0,
       {0.1, -0.2, 0.3, 0.2, -0.1, 0.25, -0.15, 0.2, -0.1, 0.3, 0.05, -0.2}},
      {"cholesky_cov",
       K::CholeskyFactorCov,
       OP_CONSTRAIN_CHOL_COV,
       2,
       3,
       2,
       5,
       0,
       {0.1, -0.2, 0.3, 0.4, -0.1, -0.2, 0.15, -0.25, 0.3, 0.2}},
  };

  const Kernel& free_k = *find_kernel(OP_FREE_STRUCTURED);
  for (const FreeCase& c : cases) {
    const int inner_raw = static_cast<int>(c.raw.size()) / c.batch;
    const int inner_con = c.in_cols ? c.in_rows * c.in_cols : c.in_rows;
    const int con_len = c.batch * inner_con;
    const int free_len = static_cast<int>(c.raw.size());

    // 1. Constrain via graph kernel to obtain valid constrained inputs.
    std::vector<double> con(static_cast<size_t>(con_len), 0.0);
    double jac = 0.0;
    const std::vector<int> con_idata =
        c.in_cols ? std::vector<int>{c.batch, inner_raw, c.in_rows, c.in_cols}
                  : std::vector<int>{c.batch, inner_raw, c.in_rows};
    std::vector<double> scratch(
        static_cast<size_t>(1 + c.batch * (3 * inner_raw + c.in_rows + 1)),
        0.0);
    KernelCtx con_ctx;
    con_ctx.n_in = 1;
    con_ctx.in[0] = {const_cast<double*>(c.raw.data()),
                     static_cast<int64_t>(c.raw.size())};
    con_ctx.out = {con.data(), con_len};
    con_ctx.out2 = {&jac, 1};
    con_ctx.scratch = scratch.data();
    con_ctx.idata = con_idata.data();
    con_ctx.n_idata = static_cast<int>(con_idata.size());
    const Kernel& ck = *find_kernel(c.constrain_op);
    ck.forward(con_ctx);

    // For SumToZeroMat, also verify constrain backward gradients against
    // run_transform_call(var*) and confirm non-finite out2_adj is ignored.
    if (c.kind == K::SumToZero && c.in_cols != 0) {
      expect_eq("sum_to_zero_mat jac is 0", jac, 0.0);
      std::vector<double> dout(static_cast<size_t>(con_len));
      for (int i = 0; i < con_len; ++i)
        dout[static_cast<size_t>(i)] = 0.5 - 0.125 * double(i % 7);
      std::vector<double> raw_adj(c.raw.size(), 0.0);
      con_ctx.in_adj[0] = {raw_adj.data(),
                           static_cast<int64_t>(raw_adj.size())};
      con_ctx.out_adj_vec = {dout.data(), con_len};
      con_ctx.out2_adj = std::numeric_limits<double>::quiet_NaN();
      ck.backward(con_ctx);

      TransformCall ctr;
      ctr.kind = K::SumToZero;
      ctr.direction = TransformDirection::Constrain;
      ctr.n_in = 1;
      ctr.batch = c.batch;
      ctr.inner_raw = inner_raw;
      ctr.out_rows = c.in_rows;
      ctr.out_cols = c.in_cols;
      ctr.matrix = true;
      ctr.in[0] = 0;
      ctr.in_len[0] = free_len;
      ctr.out = free_len;
      ctr.out_len = con_len;
      ctr.jac = free_len + con_len;
      stan::math::nested_rev_autodiff nested;
      std::vector<var> vreg(static_cast<size_t>(ctr.jac + 1), var(0.0));
      for (int i = 0; i < free_len; ++i)
        vreg[static_cast<size_t>(i)] = c.raw[static_cast<size_t>(i)];
      run_transform_call(ctr, vreg.data());
      var obj = 0.0;
      for (int i = 0; i < con_len; ++i)
        obj += dout[static_cast<size_t>(i)] *
               vreg[static_cast<size_t>(ctr.out + i)];
      obj.grad();
      for (int i = 0; i < con_len; ++i)
        expect_eq("sum_to_zero_mat con val " + std::to_string(i),
                  con[static_cast<size_t>(i)],
                  vreg[static_cast<size_t>(ctr.out + i)].val());
      for (int i = 0; i < free_len; ++i)
        expect_within("sum_to_zero_mat con adj " + std::to_string(i),
                      std::fabs(raw_adj[static_cast<size_t>(i)] -
                                vreg[static_cast<size_t>(i)].adj()),
                      1e-13);
      // Independent central FD check on OP_CONSTRAIN_SUM_TO_ZERO_MAT.
      const double eps = 1e-6;
      for (int i = 0; i < free_len; ++i) {
        auto eval_obj = [&](double delta) {
          std::vector<double> r = c.raw;
          r[static_cast<size_t>(i)] += delta;
          std::vector<double> o(static_cast<size_t>(con_len), 0.0);
          double j = 0.0;
          KernelCtx kctx = con_ctx;
          kctx.in[0] = {r.data(), static_cast<int64_t>(r.size())};
          kctx.out = {o.data(), con_len};
          kctx.out2 = {&j, 1};
          ck.forward(kctx);
          double acc = 0.0;
          for (int m = 0; m < con_len; ++m)
            acc += dout[static_cast<size_t>(m)] * o[static_cast<size_t>(m)];
          return acc;
        };
        const double fd = (eval_obj(eps) - eval_obj(-eps)) / (2.0 * eps);
        expect_within("sum_to_zero_mat con fd " + std::to_string(i),
                      std::fabs(raw_adj[static_cast<size_t>(i)] - fd), 1e-8);
      }
    }

    // 2. Run OP_FREE_STRUCTURED forward and backward.
    std::vector<double> freed(static_cast<size_t>(free_len), 0.0);
    std::vector<double> seed(static_cast<size_t>(free_len));
    for (int i = 0; i < free_len; ++i)
      seed[static_cast<size_t>(i)] = 0.6 + 0.1 * double(i % 5);
    std::vector<double> in_adj(static_cast<size_t>(con_len), 0.0);
    // sum_to_zero's leaf is a matrix only in its matrix case; the other
    // kinds take one kind of leaf.
    const bool c_matrix =
        c.kind == K::SumToZero ? c.in_cols != 0 : free_leaf_takes(c.kind, true);
    const int free_idata[7] = {static_cast<int>(c.kind),
                               c.in_rows,
                               c.in_cols,
                               c.batch,
                               c.out_rows,
                               c.out_cols,
                               c_matrix ? 1 : 0};
    KernelCtx fctx;
    fctx.n_in = 1;
    fctx.in[0] = {con.data(), con_len};
    fctx.out = {freed.data(), free_len};
    fctx.in_adj[0] = {in_adj.data(), con_len};
    fctx.out_adj_vec = {seed.data(), free_len};
    fctx.idata = free_idata;
    fctx.n_idata = 7;
    free_k.forward(fctx);
    free_k.backward(fctx);

    // 3. Compare against run_transform_call (double and var) and round-trip.
    TransformCall ftr;
    ftr.kind = c.kind;
    ftr.direction = TransformDirection::Unconstrain;
    ftr.n_in = 1;
    ftr.in_rows = c.in_rows;
    ftr.in_cols = c.in_cols;
    ftr.batch = c.batch;
    ftr.out_rows = c.out_rows;
    ftr.out_cols = c.out_cols;
    ftr.matrix = c_matrix;
    ftr.inner_raw = inner_con;
    ftr.in[0] = 0;
    ftr.in_len[0] = con_len;
    ftr.out = con_len;
    ftr.out_len = free_len;
    ftr.jac = con_len + free_len;
    std::vector<double> dreg(static_cast<size_t>(ftr.jac + 1), 0.0);
    std::copy(con.begin(), con.end(), dreg.begin());
    run_transform_call(ftr, dreg.data());

    const std::string tag = std::string("free_structured ") + c.name;
    for (int i = 0; i < free_len; ++i) {
      expect_eq(tag + " fwd parity " + std::to_string(i),
                freed[static_cast<size_t>(i)],
                dreg[static_cast<size_t>(ftr.out + i)]);
      // UnitVector is scale-invariant (norm is lost on constrain).
      if (c.kind != K::UnitVector)
        expect_within(tag + " roundtrip " + std::to_string(i),
                      std::fabs(freed[static_cast<size_t>(i)] -
                                c.raw[static_cast<size_t>(i)]),
                      1e-11);
    }

    {
      stan::math::nested_rev_autodiff nested;
      std::vector<var> vreg(static_cast<size_t>(ftr.jac + 1), var(0.0));
      for (int i = 0; i < con_len; ++i)
        vreg[static_cast<size_t>(i)] = con[static_cast<size_t>(i)];
      run_transform_call(ftr, vreg.data());
      var obj = 0.0;
      for (int i = 0; i < free_len; ++i)
        obj += seed[static_cast<size_t>(i)] *
               vreg[static_cast<size_t>(ftr.out + i)];
      obj.grad();
      for (int i = 0; i < con_len; ++i)
        expect_within(tag + " bwd adj " + std::to_string(i),
                      std::fabs(in_adj[static_cast<size_t>(i)] -
                                vreg[static_cast<size_t>(i)].adj()),
                      1e-13);
    }
    if (c.kind == K::Ordered || c.kind == K::PositiveOrdered) {
      const double eps = 1e-6;
      for (int i = 0; i < con_len; ++i) {
        auto eval_free = [&](double delta) {
          std::vector<double> inp = con;
          inp[static_cast<size_t>(i)] += delta;
          std::vector<double> out(static_cast<size_t>(free_len), 0.0);
          KernelCtx kctx = fctx;
          kctx.in[0] = {inp.data(), con_len};
          kctx.out = {out.data(), free_len};
          free_k.forward(kctx);
          double acc = 0.0;
          for (int m = 0; m < free_len; ++m)
            acc += seed[static_cast<size_t>(m)] * out[static_cast<size_t>(m)];
          return acc;
        };
        const double fd = (eval_free(eps) - eval_free(-eps)) / (2.0 * eps);
        expect_within(tag + " bwd fd " + std::to_string(i),
                      std::fabs(in_adj[static_cast<size_t>(i)] - fd), 1e-7);
      }
    }
  }

  // Edge case: zero-batch OP_FREE_STRUCTURED (fwd + bwd no-op).
  {
    const int idata[7] = {static_cast<int>(K::Simplex), 4, 0, 0, 3, 0, 0};
    KernelCtx fctx;
    fctx.n_in = 1;
    fctx.in[0] = {nullptr, 0};
    fctx.out = {nullptr, 0};
    fctx.in_adj[0] = {nullptr, 0};
    fctx.out_adj_vec = {nullptr, 0};
    fctx.idata = idata;
    fctx.n_idata = 7;
    free_k.forward(fctx);
    free_k.backward(fctx);
  }

  // Edge case: 1x3 and 3x1 SumToZero matrix have empty raw input (0x2 / 2x0).
  // Verify graph kernel AND callable double/var paths fill all 3 zeros with no
  // OOB read from Stan Math rev 1x1 empty-input return.
  for (const auto& rc : std::vector<std::pair<int, int>>{{1, 3}, {3, 1}}) {
    const int R = rc.first, C = rc.second;
    const std::string tag =
        "sum_to_zero_mat " + std::to_string(R) + "x" + std::to_string(C);
    const Kernel& ck = *find_kernel(OP_CONSTRAIN_SUM_TO_ZERO_MAT);
    std::vector<double> out(static_cast<size_t>(R * C), 1.0);
    double jac = 1.0;
    const int idata[4] = {1, 0, R, C};
    KernelCtx ctx;
    ctx.n_in = 1;
    ctx.in[0] = {nullptr, 0};
    ctx.out = {out.data(), R * C};
    ctx.out2 = {&jac, 1};
    ctx.idata = idata;
    ctx.n_idata = 4;
    ck.forward(ctx);
    expect_eq(tag + " kernel jac", jac, 0.0);
    for (int i = 0; i < R * C; ++i)
      expect_eq(tag + " kernel out " + std::to_string(i),
                out[static_cast<size_t>(i)], 0.0);
    std::vector<double> dout(static_cast<size_t>(R * C), 1.0);
    ctx.in_adj[0] = {nullptr, 0};
    ctx.out_adj_vec = {dout.data(), R * C};
    ck.backward(ctx);

    TransformCall tr;
    tr.kind = K::SumToZero;
    tr.direction = TransformDirection::Constrain;
    tr.n_in = 1;
    tr.batch = 1;
    tr.inner_raw = 0;
    tr.out_rows = R;
    tr.out_cols = C;
    tr.matrix = true;
    tr.in[0] = 0;
    tr.in_len[0] = 0;
    tr.out = 0;
    tr.out_len = R * C;
    tr.jac = R * C;
    std::vector<double> dreg(static_cast<size_t>(tr.jac + 1), 1.0);
    run_transform_call(tr, dreg.data());
    expect_eq(tag + " double jac", dreg[static_cast<size_t>(tr.jac)], 0.0);
    for (int i = 0; i < R * C; ++i)
      expect_eq(tag + " double out " + std::to_string(i),
                dreg[static_cast<size_t>(tr.out + i)], 0.0);
    {
      stan::math::nested_rev_autodiff nested;
      std::vector<var> vreg(static_cast<size_t>(tr.jac + 1), var(1.0));
      run_transform_call(tr, vreg.data());
      expect_eq(tag + " var jac", vreg[static_cast<size_t>(tr.jac)].val(), 0.0);
      for (int i = 0; i < R * C; ++i)
        expect_eq(tag + " var out " + std::to_string(i),
                  vreg[static_cast<size_t>(tr.out + i)].val(), 0.0);
    }
  }

  // Edge case: shifted 1-element overlapping in/out buffer (batch = 2).
  // Leaf 0 writes buf[1..3], overlapping leaf 1 unread input buf[3..5].
  {
    std::vector<double> buf = {-1.0, 0.2, 1.5, -0.5, 0.1, 0.9, 0.0};
    std::vector<double> ref(6, 0.0);
    const int idata[7] = {static_cast<int>(K::Ordered), 3, 0, 2, 3, 0, 0};
    KernelCtx ref_ctx;
    ref_ctx.n_in = 1;
    ref_ctx.in[0] = {buf.data(), 6};
    ref_ctx.out = {ref.data(), 6};
    ref_ctx.idata = idata;
    ref_ctx.n_idata = 7;
    free_k.forward(ref_ctx);

    KernelCtx ov_ctx = ref_ctx;
    ov_ctx.out = {buf.data() + 1, 6};
    free_k.forward(ov_ctx);
    for (int i = 0; i < 6; ++i)
      expect_eq("free_structured shifted overlap " + std::to_string(i),
                buf[static_cast<size_t>(i + 1)], ref[static_cast<size_t>(i)]);
  }

  // Edge cases: incomplete idata, mismatched in_rows/out_rows, and short spans
  // in both forward and backward (including truncated out.len == 0).
  const auto expect_invalid = [&](const char* label, KernelCtx fctx,
                                  bool backward, const char* substr = "") {
    bool threw = false;
    std::string msg;
    try {
      if (backward)
        free_k.backward(fctx);
      else
        free_k.forward(fctx);
    } catch (const std::invalid_argument& e) {
      threw = true;
      msg = e.what();
    }
    expect_true(std::string("free_structured invalid ") + label,
                threw && msg.find(substr) != std::string::npos);
  };
  {
    std::vector<double> in(3, 0.0), out(3, 0.0), adj(3, 0.0), seed(3, 1.0);
    const int ok_idata[7] = {static_cast<int>(K::Ordered), 3, 0, 1, 3, 0, 0};
    const int bad_shape[7] = {static_cast<int>(K::Ordered), 2, 0, 1, 3, 0, 0};
    KernelCtx base;
    base.n_in = 1;
    base.in[0] = {in.data(), 3};
    base.out = {out.data(), 3};
    base.in_adj[0] = {adj.data(), 3};
    base.out_adj_vec = {seed.data(), 3};
    base.idata = ok_idata;
    base.n_idata = 7;

    KernelCtx short_in = base;
    short_in.in[0].len = 2;
    expect_invalid("fwd short in", short_in, false);
    expect_invalid("bwd short in", short_in, true);

    KernelCtx zero_out = base;
    zero_out.out.len = 0;
    expect_invalid("bwd truncated out.len=0", zero_out, true);

    KernelCtx short_adj = base;
    short_adj.in_adj[0].len = 2;
    expect_invalid("bwd short in_adj", short_adj, true);

    KernelCtx mismatch = base;
    mismatch.idata = bad_shape;
    expect_invalid("fwd mismatched dims", mismatch, false);
    expect_invalid("bwd mismatched dims", mismatch, true);

    KernelCtx bad_idata = base;
    bad_idata.n_idata = 6;
    expect_invalid("fwd short idata", bad_idata, false);
    expect_invalid("bwd short idata", bad_idata, true);

    const int neg_out[7] = {
        static_cast<int>(K::StochasticColumn), 0, 0, 1, -1, 0, 1};
    KernelCtx neg_ctx = base;
    neg_ctx.idata = neg_out;
    expect_invalid("fwd negative out_rows", neg_ctx, false);
    expect_invalid("bwd negative out_rows", neg_ctx, true);

    const int neg_cols[7] = {
        static_cast<int>(K::StochasticRow), 0, 0, 1, 0, -1, 1};
    KernelCtx neg_col_ctx = base;
    neg_col_ctx.idata = neg_cols;
    expect_invalid("fwd negative out_cols", neg_col_ctx, false);
    expect_invalid("bwd negative out_cols", neg_col_ctx, true);

    // 100001 x 100000 -> 100000 x 100000; INT_MAX * 1e10 overflows int64_t.
    const int ovf_batch[7] = {static_cast<int>(K::StochasticColumn),
                              100001,
                              100000,
                              std::numeric_limits<int>::max(),
                              100000,
                              100000,
                              1};
    KernelCtx ovf_ctx = base;
    ovf_ctx.idata = ovf_batch;
    expect_invalid("fwd overflow batch", ovf_ctx, false, "overflow");
    expect_invalid("bwd overflow batch", ovf_ctx, true, "overflow");
  }

  // Edge errors: invalid / NaN / Inf constrained inputs throw std::domain_error
  // with expected diagnostic substrings.
  const auto expect_free_throws = [&](const char* label, K kind, int in_r,
                                      int in_c, int out_r, int out_c,
                                      std::vector<double> bad,
                                      const char* substr) {
    const int out_len = out_c ? out_r * out_c : out_r;
    std::vector<double> out(static_cast<size_t>(out_len), 0.0);
    const bool matrix =
        kind == K::SumToZero ? in_c != 0 : free_leaf_takes(kind, true);
    const int idata[7] = {static_cast<int>(kind), in_r, in_c, 1, out_r, out_c,
                          matrix ? 1 : 0};
    KernelCtx fctx;
    fctx.n_in = 1;
    fctx.in[0] = {bad.data(), static_cast<int64_t>(bad.size())};
    fctx.out = {out.data(), out_len};
    fctx.idata = idata;
    fctx.n_idata = 7;
    bool threw = false;
    std::string msg;
    try {
      free_k.forward(fctx);
    } catch (const std::domain_error& e) {
      threw = true;
      msg = e.what();
    }
    expect_true(std::string("free_structured throws ") + label,
                threw && msg.find(substr) != std::string::npos);
  };
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  expect_free_throws("unordered", K::Ordered, 3, 0, 3, 0, {1.0, 0.5, 2.0},
                     "ordered");
  expect_free_throws("nan ordered", K::Ordered, 3, 0, 3, 0, {0.0, nan, 2.0},
                     "ordered");
  expect_free_throws("bad simplex", K::Simplex, 3, 0, 2, 0, {0.5, 0.5, 0.5},
                     "simplex");
  expect_free_throws("inf simplex", K::Simplex, 3, 0, 2, 0, {inf, 0.0, 0.0},
                     "simplex");
  expect_free_throws("bad unit_vector", K::UnitVector, 3, 0, 3, 0,
                     {1.0, 1.0, 1.0}, "unit_vector");
  expect_free_throws("bad sum_to_zero_mat", K::SumToZero, 2, 2, 1, 1,
                     {1.0, 2.0, 3.0, 4.0}, "sum_to_zero");
}

static void test_offset_multiplier_validation() {
  using namespace stanli;
  const double inf = std::numeric_limits<double>::infinity();
  const auto expect_om_throws =
      [&](const char* label, const std::vector<double>& mu,
          const std::vector<double>& sg, uint8_t eigen, int rows,
          const char* substr) {
        TransformCall tr;
        tr.kind = CallableTransformKind::OffsetMultiplier;
        tr.direction = TransformDirection::Constrain;
        tr.n_in = 3;
        tr.eigen = eigen;
        tr.rows = rows;
        const int n = static_cast<int>(std::max(mu.size(), sg.size()));
        tr.in[0] = 0;
        tr.in_len[0] = n;
        tr.in[1] = n;
        tr.in_len[1] = static_cast<int>(mu.size());
        tr.in[2] = n + tr.in_len[1];
        tr.in_len[2] = static_cast<int>(sg.size());
        tr.out = tr.in[2] + tr.in_len[2];
        tr.out_len = n;
        tr.jac = tr.out + n;
        std::vector<double> reg(static_cast<size_t>(tr.jac + 1), 0.0);
        std::copy(mu.begin(), mu.end(), reg.begin() + tr.in[1]);
        std::copy(sg.begin(), sg.end(), reg.begin() + tr.in[2]);
        bool threw = false;
        std::string msg;
        try {
          run_transform_call(tr, reg.data());
        } catch (const std::domain_error& e) {
          threw = true;
          msg = e.what();
        }
        expect_true(std::string("om throws ") + label,
                    threw && msg.find(substr) != std::string::npos);
      };
  expect_om_throws("scalar inf offset", {inf}, {1.0}, 0, 0, "offset");
  expect_om_throws("scalar zero mult", {0.0}, {0.0}, 0, 0, "multiplier");
  expect_om_throws("vec bad offset", {0.0, inf}, {1.0, 1.0}, 1, 0, "offset[2]");
  expect_om_throws("mat bad mult", {0.0, 0.0, 0.0, 0.0}, {1.0, 1.0, -1.0, 1.0},
                   3, 2, "multiplier[1, 2]");
}

static void test_program_transform_paths() {
  using K = stanli::CallableTransformKind;
  const double inf = std::numeric_limits<double>::infinity();
  const std::vector<double> xs = {0.0,  1e-9, -1e-9, 0.1,  -0.35,  0.73,
                                  -2.5, 3.7,  -20.0, 40.0, -700.0, 700.0};
  std::vector<double> lo(xs.size()), hi(xs.size()), sg(xs.size());
  for (size_t i = 0; i < xs.size(); ++i) {
    lo[i] = -1.0 - 0.25 * double(i % 3);
    hi[i] = i % 4 == 0 ? -lo[i] : 2.0 + 0.5 * double(i % 2);
    sg[i] = 0.5 + 0.25 * double(i % 4);
  }
  std::vector<double> lo_inf = lo, hi_inf = hi;
  lo_inf[2] = -inf;
  hi_inf[5] = inf;
  lo_inf[7] = -inf;
  hi_inf[7] = inf;
  const std::vector<PathCase> cases = {
      {"lu scalar symmetric near 0", K::LowerUpper, {1e-9}, {-1.0}, {1.0}},
      {"lu scalar symmetric", K::LowerUpper, {0.1}, {-1.0}, {1.0}},
      {"lu scalar general", K::LowerUpper, {0.35}, {-0.5}, {2.0}},
      {"lu scalar upper tail", K::LowerUpper, {40.0}, {-0.5}, {2.0}},
      {"lu scalar lower tail", K::LowerUpper, {-745.0}, {0.0}, {1.0}},
      {"lu container symmetric", K::LowerUpper, xs, {-1.0}, {1.0}},
      {"lu container general", K::LowerUpper, xs, {-0.5}, {2.0}},
      {"lu container per-element", K::LowerUpper, xs, lo, hi},
      {"lu container infinite", K::LowerUpper, xs, lo_inf, hi_inf},
      {"lu container shared lower", K::LowerUpper, xs, {-0.5}, hi},
      {"lower scalar", K::Lower, {0.3}, {-2.0}, {}},
      {"upper scalar", K::Upper, {0.3}, {2.0}, {}},
      {"lower container", K::Lower, xs, {0.5}, {}},
      {"lower container per-element", K::Lower, xs, lo_inf, {}},
      {"upper container", K::Upper, xs, {0.5}, {}},
      {"upper container per-element", K::Upper, xs, hi_inf, {}},
      {"offset multiplier scalar", K::OffsetMultiplier, {0.3}, {0.5}, {1.5}},
      {"offset multiplier shared", K::OffsetMultiplier, xs, {0.5}, {1.5}},
      {"offset multiplier per-element", K::OffsetMultiplier, xs, lo, sg},
  };
  for (const PathCase& c : cases) check_paths(c);
}

// Lower-upper bounds that are known when the model is prepared reach
// OP_CONSTRAIN_LU as a fourth input, log(ub - lb) from constant_lub_log_diff,
// and the kernel then skips the check and the log. The four-input call must
// give the same bits as the three-input one: values, log Jacobian and every
// adjoint, for one element and for more than kPairwiseBlock, with shared,
// per-element and mixed bounds.
struct ConstLuCall {
  std::vector<double> out, x_adj, lb_adj, ub_adj;
  double jac = 0.0;
};

static ConstLuCall call_const_lu(const std::vector<double>& x,
                                 const std::vector<double>& lb,
                                 const std::vector<double>& ub,
                                 const std::vector<double>* log_diff) {
  using namespace stanli;
  const int64_t n = (int64_t)x.size();
  const int64_t nl = (int64_t)lb.size(), nu = (int64_t)ub.size();
  ConstLuCall r;
  r.out.assign(n, 0.0);
  r.x_adj.assign(n, 0.0);
  r.lb_adj.assign(nl, 0.0);
  r.ub_adj.assign(nu, 0.0);
  std::vector<double> xv = x, lv = lb, uv = ub, scratch(n + 1, 0.0), dout(n);
  std::vector<double> ld = log_diff ? *log_diff : std::vector<double>{};
  for (int64_t i = 0; i < n; ++i) dout[i] = 0.75 + 0.125 * double(i % 5);
  KernelCtx ctx;
  ctx.n_in = log_diff ? 4 : 3;
  ctx.in[0] = {xv.data(), n};
  ctx.in[1] = {lv.data(), nl};
  ctx.in[2] = {uv.data(), nu};
  if (log_diff) ctx.in[3] = {ld.data(), (int64_t)ld.size()};
  ctx.out = {r.out.data(), n};
  ctx.out2 = {&r.jac, 1};
  ctx.scratch = scratch.data();
  const Kernel& k = *find_kernel(OP_CONSTRAIN_LU);
  k.forward(ctx);
  ctx.in_adj[0] = {r.x_adj.data(), n};
  ctx.in_adj[1] = {r.lb_adj.data(), nl};
  ctx.in_adj[2] = {r.ub_adj.data(), nu};
  ctx.out_adj_vec = {dout.data(), n};
  ctx.out2_adj = 1.0;
  k.backward(ctx);
  return r;
}

static void expect_same_vec(const std::string& what,
                            const std::vector<double>& got,
                            const std::vector<double>& want) {
  expect_true(what + " size", got.size() == want.size());
  for (size_t i = 0; i < got.size() && i < want.size(); ++i)
    expect_eq(what + " " + std::to_string(i), got[i], want[i]);
}

static void const_lu_case(const std::string& name, const std::vector<double>& x,
                          const std::vector<double>& lb,
                          const std::vector<double>& ub) {
  std::vector<double> log_diff;
  const bool ok = stanli::constant_lub_log_diff(lb.data(), (int64_t)lb.size(),
                                                ub.data(), (int64_t)ub.size(),
                                                (int64_t)x.size(), &log_diff);
  expect_true(name + ": bounds accepted", ok);
  if (!ok) return;
  const bool shared = lb.size() == 1 && ub.size() == 1;
  expect_true(name + ": one log_diff per varying bound",
              log_diff.size() == (shared ? 1 : x.size()));
  const ConstLuCall want = call_const_lu(x, lb, ub, nullptr);
  const ConstLuCall got = call_const_lu(x, lb, ub, &log_diff);
  expect_same_vec(name + " value", got.out, want.out);
  expect_eq(name + " jacobian", got.jac, want.jac);
  expect_same_vec(name + " x adjoint", got.x_adj, want.x_adj);
  expect_same_vec(name + " lb adjoint", got.lb_adj, want.lb_adj);
  expect_same_vec(name + " ub adjoint", got.ub_adj, want.ub_adj);
}

// Both signs, zero of both signs, and both tails.
static std::vector<double> bound_points(int64_t n) {
  const double pool[] = {0.0,  -0.0, 0.7,   -0.7, 40.0,  -40.0, 3.5,
                         -3.5, 1e-9, -1e-9, 12.0, -12.0, 0.25,  -0.25};
  std::vector<double> x(n);
  for (int64_t i = 0; i < n; ++i) x[i] = pool[i % 14];
  return x;
}

static std::vector<double> ramp(int64_t n, double start, double step) {
  std::vector<double> v(n);
  for (int64_t i = 0; i < n; ++i) v[i] = start + step * double(i);
  return v;
}

static void test_constant_lu_bounds() {
  for (double x : {0.0, -0.0, 0.7, -0.7, 40.0, -40.0, 1e-9}) {
    const std::string at =
        " x=" + std::to_string(x) + (std::signbit(x) ? " (negative)" : "");
    const_lu_case("const scalar (0, 1)" + at, {x}, {0.0}, {1.0});
    const_lu_case("const scalar (-2.5, 2.5)" + at, {x}, {-2.5}, {2.5});
    const_lu_case("const scalar (1e3, 1e3 + 1e-6)" + at, {x}, {1e3},
                  {1e3 + 1e-6});
    const_lu_case("const scalar (-1e308, 1e308)" + at, {x}, {-1e308}, {1e308});
  }
  for (int64_t n : {1, 3, 8, 9, 12, 40}) {
    const std::string at = " n=" + std::to_string(n);
    const auto x = bound_points(n);
    const_lu_case("const shared" + at, x, {-1.5}, {2.0});
    const_lu_case("const shared symmetric" + at, x, {-3.0}, {3.0});
    const_lu_case("const per-element" + at, x, ramp(n, -2.0, 0.25),
                  ramp(n, 1.0, 0.5));
    const_lu_case("const shared lb, per-element ub" + at, x, {-1.0},
                  ramp(n, 0.5, 0.125));
    const_lu_case("const per-element lb, shared ub" + at, x,
                  ramp(n, -4.0, 0.0625), {5.0});
  }

  // constant_lub_log_diff refuses every bound that the kernel would reject
  // or send to its infinite-bound path.
  constexpr double nan = std::numeric_limits<double>::quiet_NaN();
  constexpr double inf = std::numeric_limits<double>::infinity();
  std::vector<double> out;
  const auto accepts = [&](const std::vector<double>& lb,
                           const std::vector<double>& ub, int64_t n) {
    return stanli::constant_lub_log_diff(
        lb.data(), (int64_t)lb.size(), ub.data(), (int64_t)ub.size(), n, &out);
  };
  expect_true("const lu accepts lb < ub", accepts({0.0}, {1.0}, 1));
  expect_true("const lu refuses lb > ub", !accepts({1.0}, {0.0}, 1));
  expect_true("const lu refuses lb == ub", !accepts({1.0}, {1.0}, 1));
  expect_true("const lu refuses a NaN lb", !accepts({nan}, {1.0}, 1));
  expect_true("const lu refuses a NaN ub", !accepts({0.0}, {nan}, 1));
  expect_true("const lu refuses an infinite lb", !accepts({-inf}, {1.0}, 1));
  expect_true("const lu refuses an infinite ub", !accepts({0.0}, {inf}, 1));
  expect_true("const lu refuses no elements", !accepts({0.0}, {1.0}, 0));
  expect_true("const lu refuses one bad element of three",
              !accepts({0.0, 1.0, 2.0}, {1.0, 0.5, 3.0}, 3));
  expect_true("const lu refuses one infinite element of three",
              !accepts({0.0, -inf, 2.0}, {1.0, 0.5, 3.0}, 3));
  expect_true("const lu refuses a bound of the wrong length",
              !accepts({0.0, 1.0}, {2.0}, 3));
  expect_true("const lu accepts per-element bounds",
              accepts({0.0, 1.0, 2.0}, {1.0, 2.0, 3.0}, 3) && out.size() == 3);
  expect_true("const lu accepts shared bounds over three elements",
              accepts({0.0}, {1.0}, 3) && out.size() == 1);
}

// The one-sided and offset-multiplier transforms add a one-element sum
// inline (bound::sum_terms). It must give pairwise_sum's bits, so 0.0 + x:
// x = -0.0 gives a +0.0 log Jacobian.
static void test_one_element_sums() {
  using namespace stanli;
  for (uint16_t opcode :
       {OP_CONSTRAIN_LOWER, OP_CONSTRAIN_UPPER, OP_CONSTRAIN_OFFSET_MULT}) {
    const bool om = opcode == OP_CONSTRAIN_OFFSET_MULT;
    const std::string name = om                             ? "offset-mult"
                             : opcode == OP_CONSTRAIN_LOWER ? "lower"
                                                            : "upper";
    for (int64_t n : {1, 3, 9, 40}) {
      std::vector<double> x = bound_points(n), dout(n);
      for (int64_t i = 0; i < n; ++i) dout[i] = 0.75 + 0.125 * double(i % 5);
      // Offset 0.5 and multiplier 1.5, or one bound of 0.5.
      std::vector<double> a = {0.5}, b = {1.5}, out(n), scratch(n + 1);
      std::vector<double> x_adj(n, 0.0), a_adj(1, 0.0), b_adj(1, 0.0);
      double jac = 0.0;
      KernelCtx ctx;
      ctx.n_in = om ? 3 : 2;
      ctx.in[0] = {x.data(), n};
      ctx.in[1] = {a.data(), 1};
      ctx.in[2] = {b.data(), 1};
      ctx.out = {out.data(), n};
      ctx.out2 = {&jac, 1};
      ctx.scratch = scratch.data();
      const Kernel& k = *find_kernel(opcode);
      k.forward(ctx);
      ctx.in_adj[0] = {x_adj.data(), n};
      ctx.in_adj[1] = {a_adj.data(), 1};
      ctx.in_adj[2] = {b_adj.data(), 1};
      ctx.out_adj_vec = {dout.data(), n};
      ctx.out2_adj = 1.0;
      k.backward(ctx);
      const std::string at = name + " n=" + std::to_string(n);
      if (!om) {
        expect_eq(at + " jacobian", jac, pairwise_sum(x.data(), n));
        // Both bounds take ret.adj straight through.
        expect_eq(at + " shared bound adjoint", a_adj[0],
                  pairwise_sum(dout.data(), n));
      } else {
        expect_eq(at + " shared offset adjoint", a_adj[0],
                  pairwise_sum(dout.data(), n));
        expect_eq(at + " shared multiplier adjoint", b_adj[0],
                  pairwise_sum(0, n, [&](int64_t i) {
                    return dout[i] * x[i];
                  }) + 1.0 * (double)n / 1.5);
      }
    }
  }
  // n = 1 at x = -0.0: the sum is 0.0 + -0.0.
  std::vector<double> x = {-0.0}, lb = {0.0}, out(1), scratch(2);
  double jac = -1.0;
  KernelCtx ctx;
  ctx.n_in = 2;
  ctx.in[0] = {x.data(), 1};
  ctx.in[1] = {lb.data(), 1};
  ctx.out = {out.data(), 1};
  ctx.out2 = {&jac, 1};
  ctx.scratch = scratch.data();
  find_kernel(OP_CONSTRAIN_LOWER)->forward(ctx);
  expect_eq("lower n=1 x=-0 jacobian is +0", jac, 0.0);
}

int main() {
  const double xs[3] = {0.3, -1.2, 2.0};
  const double x1[1] = {0.7};
  run_case("lower vec", stanli::OP_CONSTRAIN_LOWER, 3, xs, 0.0, 0.0);
  run_case("lower scalar", stanli::OP_CONSTRAIN_LOWER, 1, x1, 2.5, 0.0);
  run_case("upper vec", stanli::OP_CONSTRAIN_UPPER, 3, xs, 1.5, 0.0);
  run_case("lu vec", stanli::OP_CONSTRAIN_LU, 3, xs, -1.0, 2.0);
  run_case("lu scalar", stanli::OP_CONSTRAIN_LU, 1, x1, 0.0, 1.0);
  test_out2_is_result();

  // Parameter-dependent bounds, shared and per-element, with and without
  // the jacobian.
  const double b1_1[1] = {-0.5};
  const double b2_1[1] = {3.25};
  const double b1_3[3] = {-0.5, 0.75, -2.0};
  const double b2_3[3] = {3.25, 4.5, 1.5};
  for (bool jacobian : {true, false}) {
    const std::string j = jacobian ? " jac" : " nojac";
    for (int nb : {1, 3}) {
      const std::string w = nb == 1 ? " shared" : " per-element";
      const double* lo = nb == 1 ? b1_1 : b1_3;
      const double* hi = nb == 1 ? b2_1 : b2_3;
      run_bound_case("lower" + w + j, stanli::OP_CONSTRAIN_LOWER, 3, xs, nb, lo,
                     hi, jacobian);
      run_bound_case("upper" + w + j, stanli::OP_CONSTRAIN_UPPER, 3, xs, nb, hi,
                     lo, jacobian);
      run_bound_case("lu" + w + j, stanli::OP_CONSTRAIN_LU, 3, xs, nb, lo, hi,
                     jacobian);
    }
    // A length-1 value takes stan-math's scalar overloads on both sides.
    run_bound_case("lower scalar" + j, stanli::OP_CONSTRAIN_LOWER, 1, x1, 1,
                   b1_1, b2_1, jacobian);
    run_bound_case("lu scalar" + j, stanli::OP_CONSTRAIN_LU, 1, x1, 1, b1_1,
                   b2_1, jacobian);
  }

  // Infinite bounds. Every *_constrain overload reads one as no bound at
  // all and hands the element back untouched, adding no jacobian term; the
  // kernels used to exponentiate through it and return inf, which reached
  // lp as -inf. A constant bound is the `real<lower=negative_infinity()>`
  // and `vector<lower=lb>[N]` declaration shape.
  const double ninf = -std::numeric_limits<double>::infinity();
  const double pinf = std::numeric_limits<double>::infinity();
  run_case("lower ninf vec", stanli::OP_CONSTRAIN_LOWER, 3, xs, ninf, 0.0);
  run_case("lower ninf scalar", stanli::OP_CONSTRAIN_LOWER, 1, x1, ninf, 0.0);
  run_case("upper pinf vec", stanli::OP_CONSTRAIN_UPPER, 3, xs, pinf, 0.0);
  run_case("upper pinf scalar", stanli::OP_CONSTRAIN_UPPER, 1, x1, pinf, 0.0);
  // lub resolves per element: lower infinite alone is the upper transform,
  // upper infinite alone the lower one, and both together the identity.
  run_case("lu ninf lower", stanli::OP_CONSTRAIN_LU, 3, xs, ninf, 2.0);
  run_case("lu pinf upper", stanli::OP_CONSTRAIN_LU, 3, xs, -1.0, pinf);
  run_case("lu both inf", stanli::OP_CONSTRAIN_LU, 3, xs, ninf, pinf);
  run_case("lu both inf scalar", stanli::OP_CONSTRAIN_LU, 1, x1, ninf, pinf);

  // The same through parameter-valued bounds, where an infinite bound also
  // has an adjoint lane: having taken no part in the value, it must collect
  // nothing. The per-element vectors mix infinite and finite entries, which
  // is what a `vector<lower=lb>[N]` with one negative_infinity() declares --
  // the finite entries still have to transform.
  const double x4[4] = {0.3, -1.2, 2.0, 0.45};
  const double ninf_1[1] = {ninf};
  const double pinf_1[1] = {pinf};
  const double lo_inf3[3] = {ninf, 0.75, -2.0};
  const double hi_inf3[3] = {3.25, pinf, 1.5};
  // Lower-only infinite, upper-only infinite, both, neither -- all four
  // element branches of lub in one call.
  const double lo_mix4[4] = {ninf, -0.5, ninf, 0.75};
  const double hi_mix4[4] = {3.25, pinf, pinf, 4.5};
  for (bool jacobian : {true, false}) {
    const std::string j = jacobian ? " jac" : " nojac";
    run_bound_case("lower ninf shared" + j, stanli::OP_CONSTRAIN_LOWER, 3, xs,
                   1, ninf_1, b2_1, jacobian);
    run_bound_case("lower ninf per-element" + j, stanli::OP_CONSTRAIN_LOWER, 3,
                   xs, 3, lo_inf3, b2_3, jacobian);
    run_bound_case("upper pinf shared" + j, stanli::OP_CONSTRAIN_UPPER, 3, xs,
                   1, pinf_1, b1_1, jacobian);
    run_bound_case("upper pinf per-element" + j, stanli::OP_CONSTRAIN_UPPER, 3,
                   xs, 3, hi_inf3, b1_3, jacobian);
    run_bound_case("lu ninf shared" + j, stanli::OP_CONSTRAIN_LU, 3, xs, 1,
                   ninf_1, b2_1, jacobian);
    run_bound_case("lu pinf shared" + j, stanli::OP_CONSTRAIN_LU, 3, xs, 1,
                   b1_1, pinf_1, jacobian);
    run_bound_case("lu both inf shared" + j, stanli::OP_CONSTRAIN_LU, 3, xs, 1,
                   ninf_1, pinf_1, jacobian);
    run_bound_case("lu mixed inf" + j, stanli::OP_CONSTRAIN_LU, 4, x4, 4,
                   lo_mix4, hi_mix4, jacobian);
  }

  // One scalar bound and one vector bound dispatch different Stan Math
  // overloads from the both-scalar and both-vector cases above. Reusing the
  // scalar in the objective makes its preexisting adjoint nonzero and pins
  // the overload's reduce-then-add rounding order.
  const double xr[3] = {-21.218105551082793, 7.4625322261737495,
                        -24.25541517136952};
  const double lo_shared[1] = {-0.5};
  const double hi_mixed[3] = {pinf, 4.5, 1.5};
  const double lo_mixed[3] = {ninf, 0.75, -2.0};
  const double hi_shared[1] = {3.25};
  for (bool jacobian : {true, false}) {
    const std::string j = jacobian ? " jac" : " nojac";
    run_mixed_lu_case("lu scalar lower mixed inf" + j, 3, xr, 1, lo_shared, 3,
                      hi_mixed, jacobian, true);
    run_mixed_lu_case("lu scalar upper mixed inf" + j, 3, xr, 3, lo_mixed, 1,
                      hi_shared, jacobian, true);
  }

  using stanli::OP_CONSTRAIN_LOWER, stanli::OP_CONSTRAIN_UPPER,
      stanli::OP_CONSTRAIN_LU, stanli::OP_CONSTRAIN_OFFSET_MULT;
  run_zero_size_case("lower empty", OP_CONSTRAIN_LOWER, 0, 0);
  run_zero_size_case("lower empty scalar", OP_CONSTRAIN_LOWER, 1, 0);
  run_zero_size_case("upper empty", OP_CONSTRAIN_UPPER, 0, 0);
  run_zero_size_case("upper empty scalar", OP_CONSTRAIN_UPPER, 0, 1);
  run_zero_size_case("lu empty", OP_CONSTRAIN_LU, 0, 0);
  run_zero_size_case("lu empty scalar lower", OP_CONSTRAIN_LU, 1, 0);
  run_zero_size_case("lu empty scalar upper", OP_CONSTRAIN_LU, 0, 1);
  run_zero_size_case("lu empty scalars", OP_CONSTRAIN_LU, 1, 1);
  run_zero_size_case("offset multiplier empty", OP_CONSTRAIN_OFFSET_MULT, 0, 0);
  run_zero_size_case("offset empty scalar multiplier", OP_CONSTRAIN_OFFSET_MULT,
                     0, 1);
  run_zero_size_case("multiplier empty scalar offset", OP_CONSTRAIN_OFFSET_MULT,
                     1, 0);
  run_zero_size_cumsum();
  run_grouped_cumsum();
  run_cumsum_bwd_keeps_out_adj();
  test_lu_true_values();
  {
    const LuRun wide = run_lu_kernel({0.0, 1.0}, -1e308, 1e308, 1.0, 1.0);
    expect_true("wide LU value finite", std::isfinite(wide.value[0]) &&
                                            std::isfinite(wide.value[1]) &&
                                            std::fabs(wide.value[0]) <= 1e-12);
    expect_true("wide LU jac finite", std::isfinite(wide.jac));
    expect_true("wide LU adjoints finite", std::isfinite(wide.x_adj[0]) &&
                                               std::isfinite(wide.x_adj[1]) &&
                                               std::isfinite(wide.lb_adj[0]) &&
                                               std::isfinite(wide.ub_adj[0]));
  }
  test_long_jacobian_sums();
  test_program_transform_paths();
  test_structured_free_kernel();
  test_free_leaf_shape_sizes();
  test_free_structured_kernel_sizes();
  test_offset_multiplier_validation();
  test_constant_lu_bounds();
  test_one_element_sums();
  print_ulp_measure("test_transforms", "lu cases lp", lu_case_worst_lp,
                    kLuCaseLpUlp);
  print_ulp_measure("test_transforms", "lu cases gradient", lu_case_worst_grad,
                    kLuCaseGradUlp);

  return finish("test_transforms");
}
