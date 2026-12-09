// atan2 and hypot of parameters, each parameter in one term only, so its
// derivative is Stan Math's rule (summed over the elements for a scalar
// broadcast against a vector).
parameters {
  real a;
  real b;
  real c;
  real d;
  vector[3] u;
  vector[3] w;
  vector[3] x;
  vector[3] z;
  real e;
  real f;
  real g;
  vector[3] h;
  real k;
}
model {
  target += atan2(a, b);
  target += hypot(c, d);
  target += sum(atan2(u, w));
  target += sum(hypot(x, z));
  target += atan2(e, 2.5);
  target += hypot(3.5, f);
  target += sum(atan2(g, h));
  target += sum(hypot(k, [1, 2, 3]'));
  target += atan2(1, 2) + hypot(2, 3);
}
