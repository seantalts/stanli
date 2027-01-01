// Native C API regression for issue #1010: sweeps m across 0.5..4.5 so the
// dynamic keep-index slice y[keep[1:nk]] shrinks from nk = 4 down to nk = 0.
// Runs directly against the linked libstanli with zero Python dlopen skips.
#include "expect.hpp"

#include <stanli/capi.h>

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <issue1010.mir> <issue1010.json>\n",
                 argc > 0 ? argv[0] : "test_dyn_issue1010_sweep");
    return 2;
  }
  const std::string mir = slurp(argv[1]);
  const std::string data = slurp(argv[2]);
  expect_true("issue1010 MIR non-empty", !mir.empty());
  expect_true("issue1010 data non-empty", !data.empty());
  if (failures != 0) return 1;

  char err[2048] = {};
  stanli_model* model = stanli_model_new_with_opts(mir.c_str(), data.c_str(),
                                                   nullptr, err, sizeof(err));
  if (!model) {
    std::fprintf(stderr, "FAIL issue1010_sweep compile: %s\n", err);
    return 1;
  }

  const std::vector<double> ys = {3.0, 1.0, 4.0, 2.0};
  const std::vector<double> ms = {0.5, 1.5, 2.5, 3.5, 4.5};
  for (double m_val : ms) {
    double want_lp = 0.0;
    double want_g = 0.0;
    for (double y : ys) {
      if (y > m_val) {
        want_lp += (y - m_val);
        want_g -= 1.0;
      }
    }
    double lp = 0.0;
    double g = 0.0;
    const int rc = stanli_grad(model, &m_val, 1, &lp, &g, err, sizeof(err));
    if (rc != 0) {
      std::fprintf(stderr, "FAIL issue1010_sweep m=%.1f rc=%d: %s\n", m_val, rc,
                   err);
      ++failures;
      continue;
    }
    if (!(std::fabs(lp - want_lp) <= 1e-11) ||
        !(std::fabs(g - want_g) <= 1e-11)) {
      std::fprintf(stderr,
                   "FAIL issue1010_sweep m=%.1f lp=%.17g (want %.17g) "
                   "g=%.17g (want %.17g)\n",
                   m_val, lp, want_lp, g, want_g);
      ++failures;
    }
  }
  stanli_model_free(model);
  if (failures != 0) return 1;
  std::printf("test_dyn_issue1010_sweep: 5/5 PASS (nk=4..0)\n");
  return 0;
}
