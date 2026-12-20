#include <veclift/blas.hpp>

int main() {
  const auto info = veclift::blas::compile_info("a64-neon");
  if (!info.available || info.spills_beta0 != 0 || info.spills_betagen != 0)
    return 1;
  return 0;
}
