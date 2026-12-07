// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: OK
// STANLI-LIT-DUMP: log_prob:reduce
// The branch reads x[3], x[5] and x[7], so the island takes only x[3:7].
// STANLI-LIT-CHECK: live-ins: x[in0+2 len 5]
parameters { vector[8] x; }
model {
  real selected;
  if (x[3] > 0) selected = x[5];
  else selected = x[7];
  target += selected;
  x ~ std_normal();
}
