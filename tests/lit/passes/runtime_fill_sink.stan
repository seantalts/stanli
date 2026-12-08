// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: OK
// Its checks of the legacy graph engine's pass dumps were removed with
// that engine; the case now checks the result only.
// The 128 NaNs that declare terms are copied in only after the early
// return on x > 0 (unary sub=9 is square).
functions {
  real conditional_series(real x) {
    vector[128] terms;
    int k = 1;
    if (x > 0) return square(x);
    terms[1] = x;
    while (k < 3 && x < 0) {
      k += 1;
      terms[k] = k * x;
    }
    return log_sum_exp(terms[1:k]);
  }
}
parameters { real x; }
model { target += conditional_series(x); }
