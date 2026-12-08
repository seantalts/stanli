// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: OK
// Its checks of the legacy graph engine's pass dumps were removed with
// that engine; the case now checks the result only.
// The branch reads x[3], x[5] and x[7], so the island takes only x[3:7].
parameters { vector[8] x; }
model {
  real selected;
  if (x[3] > 0) selected = x[5];
  else selected = x[7];
  target += selected;
  x ~ std_normal();
}
