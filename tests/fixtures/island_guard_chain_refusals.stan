// Guard chains that must keep their separate islands (lower_stmt.cpp,
// guard-chain merge). Each case is the shape of island_guard_chain.stan, which
// merges, changed by the one feature its rule refuses. A declaration between
// cases keeps them from joining. test_island.cpp checks that the graph,
// the islands and the gradient are the same with and without the merge.
data {
  int<lower=1> N;
  vector[N] y;
  vector[N] v1;
  vector[N] v2;
  vector[N] v3;
  vector[N] v4;
  vector[N] v5;
  vector[N] v6;
}
parameters {
  real a;
  real b;
  vector[3] w;
}
model {
  real s = 0.5 * a;
  // A guard that assigns an outer name.
  if (b <= 0) {
    s = 1;
    reject("assigning guard; found b = ", b);
  }
  if (a > 0) {
    if (a > 9.5) reject("edge; found a = ", a);
    target += sum(log1p(y * (a / b))) + s;
  } else {
    target += -sum(y) / b * a;
  }
  real sep1 = a;
  // Two statements with a target term.
  if (a > 1) {
    target += -square(a);
  } else {
    target += -a;
  }
  if (b > 1) {
    if (b > 9.5) reject("edge; found b = ", b);
    target += -square(b);
  } else {
    target += -b;
  }
  real sep2 = a;
  // A live-in that the last statement rewrites.
  real t = sep1 * b;
  if (b <= 0) reject("rewritten; found b = ", b);
  if (a > 0) {
    if (a > 9.5) reject("edge; found a = ", a);
    t = t * a;
  } else {
    t = t - a;
  }
  target += t;
  // Two names on one slot.
  real u = s;
  if (s > 10) reject("aliased; found s = ", s);
  if (a > 0) {
    if (a > 9.5) reject("edge; found a = ", a);
    target += u * a;
  } else {
    target += u - a;
  }
  real sep3 = b;
  // More than six inputs together.
  if (a > 0 && sum(v1) + sum(v2) + sum(v3) > a * 1e6) {
    reject("wide; found a = ", a);
  }
  if (b > 0) {
    if (b > 9.5) reject("edge; found b = ", b);
    target += b * (sum(v4) + sum(v5) + sum(v6)) + sep3;
  } else {
    target += -b;
  }
  real sep4 = b;
  // The last statement sums parameters with no reject of its own. Alone, its
  // program gets copy propagation and the sum's first term goes straight to
  // the live-in's cell; merged with a rejecting guard, the copy would stay.
  if (b <= 0) reject("pass mismatch; found b = ", b);
  if (a > 0) {
    target += sum(w);
  } else {
    target += -a;
  }
  target += normal_lpdf(w | 0, 1);
}
generated quantities {
  // write_array lowers its own graph without merging.
  real r;
  if (b <= 0) reject("gq; found b = ", b);
  if (a > 10) reject("gq; found a = ", a);
  if (a > 0) {
    if (a > 9.5) reject("gq edge; found a = ", a);
    r = log1p(a);
  } else {
    r = -a;
  }
}
