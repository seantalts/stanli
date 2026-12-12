# Model from rmsb

[rmsb](https://github.com/harrelfe/rmsb) fits Bayesian regression models,
including general-link cumulative ordinal regression (`ormcon.stan`) with
Dirichlet intercept priors, censoring, cluster random intercepts, and
Y-dependent predictor effects (`yde`). The corpus includes `ormcon.stan` with
two link configurations matching GH #807:

| Entry | Data | Branch |
| --- | --- | --- |
| `rmsb_ormcon_logistic` | 1000 rows, 3 covariates, 50 levels, 30 clusters, `q = 1`, `m = 1` | `link = 1`: vectorized `log_inv_logit_diff` / `log_inv_logit` likelihood and `logit` cut points |
| `rmsb_ormcon_probit` | the same data | `link = 2`: scalar loop over `log_diff_exp(std_normal_lcdf(.), std_normal_lcdf(.))` and `inv_Phi` cut points |

The model comes from `harrelfe/rmsb` (version 2.0-0, commit
`5ec10045e0ca90f63c680c33fc359ca9aec1c45d`):

- `inst/stan/ormcon.stan`, SHA-256
  `c46064fef24638d7783192a4f99f12d43846cb1270b9b97f1c49cd4b8caac4de`
- By Frank Harrell and contributors, license GPL (>= 3), text in
  [`licenses/GPL-3`](licenses/GPL-3) and
  [`THIRD_PARTY_LICENSES.md`](../../THIRD_PARTY_LICENSES.md)

The file has no `#include`. Each entry has its own verbatim copy of it because
the corpus pairs one `.stan` file with one `.json` file.

## Data

[`tools/gen_rmsb_data.py`](../../tools/gen_rmsb_data.py) writes both JSON data
files from a fixed seed (`seed = 807`) with `N = 1000`, `p = 3`, `k = 50`,
`Nc = 30`, `q = 1`, `m = 1`, `use_mre = 0`, `psigma = 2`, `cn = 0`, `cn2 = 0`,
and exact, interval, and one-sided censored outcomes.

```sh
python3 tools/gen_rmsb_data.py
```

## References

The references are CmdStan 2.40.0 values at the three shared points, recorded
in `docs/internal/artifacts/corpus-refs.json.gz` and replayed by
`tools/verify_refs.py`. Both entries are also benchmarked by
`harnesses/corpus_bench.py`.
