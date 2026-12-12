# Censored ordinal regression benchmarks

Two models of an ordinal outcome with 50 levels, three covariates, 30
cluster intercepts, and censored rows: an exact level or an interval of
levels (two cut points), or one bound (`Y > c` or `Y <= c`). They were
written for stanli under its BSD-3-Clause license to time the likelihood
shapes of cumulative link models such as those of `rmsb::borm()` (GH #807),
without copying that GPL code.

| model | likelihood |
| --- | --- |
| `ordinal_censored_probit.stan` | a scalar loop over the 1000 rows: `log_diff_exp(std_normal_lcdf(.), std_normal_lcdf(.))` for two cut points, `std_normal_lcdf` for one; cut points from `inv_Phi` |
| `ordinal_censored_logistic.stan` | vectorized: `log_inv_logit_diff` over the rows with two cut points, `log_inv_logit` over the others; cut points from `logit` |

Both read `ordinal_censored.json`, which `gen_data.py` writes from a fixed
seed (789 rows with two cut points, 211 with one):

```sh
python3 harnesses/ordinal/gen_data.py > harnesses/ordinal/ordinal_censored.json
build-rel/stanli_check --emit-mir harnesses/ordinal/ordinal_censored_probit.stan > probit.mir
build-rel/bench_grad probit.mir harnesses/ordinal/ordinal_censored.json --timed \
  --warmup-ms 500 --measure-ms 3000 --points 3
```

They are not in the numerical corpus and have no CmdStan reference.

On an Apple M-series machine at `44ed93703` (Release, JIT), a gradient took
about 122 µs for the probit model and 68 µs for the logistic model (two
rounds of three points each).
