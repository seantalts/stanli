# 2026-12-07 · M5C.1c: direct MIR-to-StanLIR lowering meets the frozen truth ledger

Branch `feat/stanlir-unified-engine` at `bd7ddca9` (base `origin/HEAD` =
`f68a927b`, an ancestor). Build `build-rel`, macOS arm64. This note records
an experiment, not shipped code. The probe, the experiment switch
(`STANLI_DIRECT_EXPERIMENT=1`, `STANLI_DIRECT_PROBE=FILE`), the
compensated-sum variant (`compensate_loops`, `compensated_unroll`,
`compensated_total`) and the drivers
(`harnesses/diagnostics/m5c1c_region_probe.py`,
`m5c1c_truth_table.py`) are only on the local branch
`wip/m5c1c-direct-experiment` (`7feb21bf`). They are not in the shipped
tree.

## Question

M5C.1c asks for one direct lowering of `log_prob` and `write_array` from
MIR to StanLIR, with no flat `Graph`, reroll or partition, and for
`STANLI_STRICT=1` to keep passing `verify_refs.py` on all 482 models.
Before writing the new entry point, we measured two things:

1. How much of each model the existing region lowerer
   (`lower_mir_island`) already lowers.
2. Whether its order of operations passes the strict gate. That order is
   CmdStan's: target terms one at a time, adjoints one use at a time.

## Method

- **Probe.** After the parameter reads, all remaining `log_prob` statements
  went to `lower_mir_island` as one `SList`, using the graph lowering's
  `island_options`. The probe recorded the refusal reason and exited.
  Driver: run `stanli_check MODEL DATA --point 0` for each posteriordb
  model with a reference.
- **Experiment.** The same region was committed as the model's single
  island. Parameter reads stayed as graph ops, with their Jacobians added
  last, as before. `write_array` was unchanged. Then:
  - `STANLI_STRICT=1 tools/verify_refs.py deps/posteriordb --check build-rel/stanli_check --jobs 8`
  - the same command with `--corpus fixtures` and with `--corpus oncobayes2`
  - `ctest -R signature_refs`
  - `--fast-math` instead of `STANLI_STRICT=1`
- **Second sum rule.** A variant added each target-adding loop of more than
  `kPlainSumMax` trips with `CompensatedSum`'s grouping (`compensate_loops`
  in `MirIslandOptions`, `compensated_unroll`/`compensated_total` in the
  lowerer). Graph lowering gets the same grouping when reroll turns such a
  loop into one vector kernel.

## Results

Baseline at `bd7ddca9`: strict posteriordb passes 416/416 in 41 s.

**Coverage.** 345 of 416 posteriordb `log_prob` bodies lower as one region.
The probe output is in
[data/2026-12-07-m5c1c-region-probe-posteriordb.tsv](data/2026-12-07-m5c1c-region-probe-posteriordb.tsv).
The 71 refusals:

| Refusals | Reason |
| ---: | --- |
| 34 | `statement function FnCheck` (checks in transformed parameters) |
| 9 | `quad_form_diag on different logical views` |
| 9 | `gp_exp_quad_cov` (8), `gp_matern32_cov` (1) |
| 5 | frame larger than `max_plain_cells` (1.3M to 99M value cells) |
| 3 | `tcrossprod` |
| 3 | an extent or index that is not a compile-time integer |
| 2 each | `gaussian_dlm_obs_lpdf`, `csr_matrix_times_vector`, a parameter read after other statements |
| 1 each | `check_matching_dims`, `prod` |

After commits `4d3b8775` and `0886a748` (the lowerer handles `FnCheck`,
`check_matching_dims`, `tcrossprod`, `quad_form_diag`, the GP
covariances, `csr_matrix_times_vector` and `gaussian_dlm_obs_lpdf`),
399 of 416 bodies lower. The `region_eval` fix then made two solver
calls inside inlined functions refuse instead of lowering wrongly, which
leaves 397. The probe output from before that fix is in
[data/2026-12-07-m5c1c-region-probe-posteriordb-after.tsv](data/2026-12-07-m5c1c-region-probe-posteriordb-after.tsv).
The 17 refusals that remain:

| Refusals | Reason |
| ---: | --- |
| 7 | an extent or index that is not a compile-time integer |
| 6 | frame larger than `max_plain_cells` |
| 2 | a parameter read after other statements (the direct lowerer reads parameters itself) |
| 1 | `prod`, which needs the graph's reduction grouping |
| 1 | a range index with run-time bounds |

`beeguts_guts_sd` now refuses at its ODE call. In the probe it lowered
with a wrong lp, because the solver hook read the model's `conc` instead
of the inlined function's formal. To lower that model, data containers
must become known values in the region.

The region programs are large because known loops of up to 256 trips are
unrolled. For example, `ch12_m12_5` has 427k ops and the radon models have
88k to 176k.

**Numerics, plain (CmdStan) order:**

| Corpus | Result |
| --- | --- |
| Signatures | 74/74 |
| Fixtures | 61/63 (both failures are refusals of `gp_*_cov`) |
| oncobayes2 | 0/3 (all refusals) |
| Fast-math posteriordb | 345/416. The 71 failures are exactly the refusals, with no numeric failures. |
| Strict posteriordb | 298/416: 71 refusals, 44 models fail `TRUTH_GATE`, 3 fail `ULP_GATE` |

The 186 values that fail `TRUTH_GATE` are in
[data/2026-12-07-m5c1c-plain-order-truth-failures.tsv](data/2026-12-07-m5c1c-plain-order-truth-failures.tsv).
**168 of them are bit-identical to CmdStan's value.** Most of the rest are
1 or 2 ULP from it. `examplemodels_probit_multi_good` lp and
`election88_full` gradients are the exceptions, at 27 to 150 raw ULP.

The truth gate (`truth_gate` in `verify_refs.py`) checks each value that
has an entry in `tests/ulp_ledger.json` against its 80-digit true value,
within `max(bound, 10)` scaled ULP, whatever CmdStan's value is. The
bounds record the graph engine's accuracy. Reroll and partition turned
loops into vector kernels, and those kernels sum the target and the
adjoint of a broadcast scalar with `CompensatedSum` once they have more
than 32 terms (`elementwise.cpp`, `pairwise_sum.hpp`). Those values are
closer to the truth than CmdStan's. For example, `M0_model` lp is 1 scaled
ULP from the truth with the graph engine and 60 with CmdStan's order.

The 3 `ULP_GATE` models differ from CmdStan by a little more than allowed:
`radon_hierarchical_intercept_noncentered` grad[388] by 17 against an
allowed 16, `s2_sar` and `s2_sar_error` grad[4] by 12 and 15. These are
real differences in the lowerer's order. They are not explained yet.

**Numerics, compensated loop sums:** 297/416. 36 models fail
`TRUTH_GATE`, mostly on gradients, because the adjoints still accumulate
in plain order. 12 models fail `ULP_GATE` against CmdStan with no ledger
entry. Examples: `sw_acat` lp at 26 scaled ULP, `sw_cratio` at 28,
`normal_mixture_k` at 14. In those models graph lowering did not vectorize
the loop, so it matched CmdStan's plain sum. Compensated summation moves
the value away from CmdStan.

## After the lowerer extensions (`0886a748`)

Commit `0886a748` sends a run-time scalar combined with a container of
more than 8 elements (`+`, `-`, `*`) through the graph's elementwise
kernel. That kernel adds the scalar's adjoint with `add_sum`, which groups
the terms pairwise; the native op added them one at a time. With the same
experiment and plain target order:

| Corpus | Result |
| --- | --- |
| Strict posteriordb | 367/416: 19 refusals, **28** models fail `TRUTH_GATE` (down from 48), 2 fail `ULP_GATE` |
| Fast-math posteriordb | 397/416; the 19 failures are the refusals |
| Strict fixtures | 63/63 |
| Strict oncobayes2 | 3/3 |
| Signatures | 74/74 (measured before `0886a748`) |

Of the 163 values that still fail the truth gate, 147 are bit-identical to
CmdStan. Much of the graph's extra accuracy came from adding adjoints
pairwise inside kernels, which a direct lowering can reproduce op by op.
The 28 models that remain need what reroll did to whole loops.

`s2_sar` and `s2_sar_error` were open until the next commit fixed them
(see below). They fail the CmdStan gate itself
(grad[4], 12 and 15 scaled ULP, with no ledger entry), so every way out
below has to fix them. The shipped build equals CmdStan bit for bit at
that point. `0886a748` made two of the four differing values agree. lp
and the gradient of sigma still differ by 1 to 2 raw ULP. Both come from
`normal_lagsar_lpdf`, which has `add_diag(-rho * W, 1)`, a var matrix
times a data vector, and `dot_self`.

## Conclusion

Neither summation rule passes the strict posteriordb gate while
`tests/ulp_ledger.json` stays frozen:

- CmdStan's order fails the truth entries that record the graph's better
  accuracy.
- Compensating every long loop fails models where the graph kept CmdStan's
  order.

Which loops need compensation follows from what reroll and partition
happened to vectorize. A direct lowerer would therefore have to reproduce
those passes' lane matching, which the M5C.1c task rules out.

Each way out gives up one stated constraint:

1. Keep CmdStan's order in the strict tier and re-measure the truth entries
   of the ledger. After `0886a748`, 147 of the 163 values would equal
   CmdStan exactly (168 of 186 before it).
2. Compensate long loops (target and broadcast adjoints) and add ledger
   entries for models such as `sw_acat`.
3. Reproduce the old vector reductions in strict mode, which is a lane
   matcher on StanLIR.

The fast-math gate and the signature and fixture corpora are not affected
by this conflict. Their only failures were refusals.

A fourth way out changes the rule and not the ledger. TESTING.md ("True
values") says that a value with a stored true value is checked against it
"and does not check the distance from CmdStan", and `truth_gate` in
`tools/verify_refs.py` does so on purpose. The default tier's formula
also passes a value within 10 ULP of CmdStan. Applying the same clause to
the strict truth check would pass the 147 identical values. It would not
pass the other 16, nor `s2_sar`.

### What the shipped program does for the 28 models

`dump_ops` of the shipped build (clean tree at `21f76f7e`) for the 28
models that fail the truth gate:

- 26 run only graph ops that reroll and the elementwise kernels produce:
  vector likelihoods over `GATHER`ed operands (`BERNOULLI_LPMF`,
  `NORMAL_LPDF`, `POISSON_LOG_LPMF` and others), `LSE2`, `LOG_MIX`,
  `SUM_VEC`, `SUM_ROWS` and `LOG_SUM_EXP_ROWS`.
- `gpcm_latent_reg_irt` and `grsm_latent_reg_irt` also run
  `CATEGORICAL_LOGIT_GLM_LPMF`, which GLM fusion produces.
- `ch12_m12_6` and `examplemodels_ms` also keep a `LOOP`.

The experiment ran neither the loop-table pass nor GLM fusion on the
region. The op names above show what the shipped program runs, not which
passes a direct pipeline would need. The section on rolled loops below
measures that more directly.

### `s2_sar` fixed

The region lowering gave `dot_self` `OP_DOT` variant 0. The graph lowering
(`lower_funapp.cpp`) selects variant 1 for an active `dot_self` of an Eigen
value, which is the `Matrix<var>` overload: it sums the squares in source
order, and its adjoint is `(2 * seed) * x`. With the region lowering doing
the same, `s2_sar` and `s2_sar_error` pass the strict gate under the
experiment switch (worst 4 ULP). The shipped gates stay green. No model
now fails the CmdStan gate itself under the experiment. What remains
is the 28 truth-gate models and the 19 refusals.

## Rolled loops and the unroll retry

`lower_mir_island` first rolls every loop of more than `kUnrollMax` (256)
trips into a StanLIR `For`. If that program refuses, it lowers the region
again with loops unrolled up to `kUnrollRetryMax` (65,536) trips. The probe
was run again at `81c1de23` with that retry turned off by a temporary
switch, which was not committed
([data](data/2026-12-07-m5c1c-region-probe-posteriordb-noretry.tsv)):

- 383 of 416 bodies lower rolled, against 397 with the retry. The retry
  rescues 14 models.
- 11 of the 14 refuse rolled because an lpmf in the loop needs its integer
  outcomes known at compile time (`poisson_lpmf`, `bernoulli_lpmf`,
  `ordered_logistic_lpmf` and others). The per-trip data table that
  `pass_loop_data_tables` should build is the rolled form of those
  outcomes. `ch12_m12_6` needs a range index with run-time bounds, and
  `gpcm_latent_reg_irt` an extent known only at run time.
- Loops of up to 256 trips unroll even without the retry, so "lower
  without the retry" does not mean "rolled". 45 of the 383 bodies have
  more than 20,000 StanLIR ops. Not all of that comes from loops:
  `radon_county` has 88,036 ops and no `For` whether or not loops are
  forced to roll. `cm_rdm` has 901,689 ops and no `For` by default, and
  5,386 ops with 21 `For` loops when forced to roll. The preparation time
  and memory of a direct path have not been measured.

12 of the 14 models that need the retry are among the 28 that fail the
truth gate. So is every model below that refuses when loops are forced to
roll for "integer outcomes must be known".

### Forcing every loop to roll

`MirIslandOptions::roll_loops` makes the lowerer roll every loop into a
`For`, whatever its trip count. With it set in the experiment by a
temporary switch ([probe](data/2026-12-07-m5c1c-region-probe-posteriordb-rolled.tsv)):

- 340 of 416 bodies lower, against 397 by default.
- Of the 28 models that fail the truth gate, 18 refuse because an lpmf in a
  rolled loop needs its integer outcomes at compile time. Two need a range
  index with run-time bounds and one an extent known only at run time.
- The other 7 (`ch11_m11_5`, `election88_full`, `examplemodels_ms`,
  `grsm_latent_reg_irt`, `ldaK2`, `ldaK5`, `low_dim_gauss_mix`) lower
  rolled. All 7 still fail the truth gate with the same 33 values as
  unrolled.

`pass_vectorize_for_interp` is off on every path (no caller sets
`PassOptions::vectorize_for_interp`). Even when on, it vectorizes only
loops that write a container elementwise, not scalar sums into the
target, so it would not change these values either. A rolled loop alone
does not reproduce the graph's accuracy. A pass that turns a rolled target
sum into a vector reduction with the graph's grouping would be the lane
matcher of way 3, applied to `For` loops rather than to unrolled code. It
needs the per-trip data table first, so that the 18 rolled loops with
integer outcomes lower at all.

