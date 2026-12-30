parameters { real x; }
model {
  int i = 0;
  real acc = 0.0;
  while (i < 4) {
    i += 1;
    vector[i] v = rep_vector(x, i);
    if (i == 2 && x < 0.0) reject("early_neg");
    acc += sum(v);
  }
  target += acc - 0.5 * x * x;
}
