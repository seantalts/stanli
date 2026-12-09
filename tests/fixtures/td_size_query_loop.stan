// A loop bound that asks for the size of a long array (as brms's sequence()
// does) must not copy the array on every iteration.
functions {
  array[] int sequence(int start, int end) {
    array[end - start + 1] int seq;
    for (n in 1:num_elements(seq)) {
      seq[n] = n + start - 1;
    }
    return seq;
  }
}
data {
  int<lower=1> N;
}
transformed data {
  array[N] int seq = sequence(1, N);
  int last = seq[N];
}
parameters {
  real mu;
}
model {
  mu ~ normal(last, 1);
}
