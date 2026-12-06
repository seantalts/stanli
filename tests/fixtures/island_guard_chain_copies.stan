// A guard chain whose guards hold a max() and rejects, followed by a
// statement with no reject of its own that sums parameters (lower_stmt.cpp,
// guard-chain merge). Alone, the last statement's program gets copy
// propagation, and the sum's first term goes straight to its live-in's
// cell. A reject or a max() would turn copy propagation off for the merged
// island, so the copy would stay and the check would refuse the chain;
// the merged lowering propagates copies across them instead.
// test_island.cpp compares the merged island with the separate ones bit for
// bit, with c = 0.0 and c = -0.0, and STANLI_NO_GUARD_CHAIN_COPY_PROP
// shows the refusal.
data {
  int<lower=1> N;
  vector[N] y;
  // Scales the last statement, so a test can seed it with 0.0 or -0.0.
  real c;
}
parameters {
  real a;
  real b;
  vector[3] w;
}
model {
  if (a < 0 && max(y - a) / b > 10) {
    reject("max too far; found a, b = ", a, b);
  }
  if (a < -1) {
    reject("a too low; found a = ", a);
  }
  if (a > 0) {
    target += c * sum(w);
  } else {
    target += c * (b - a);
  }
}
