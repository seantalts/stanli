# stanc3's test models against CmdStan

stanc3 keeps 1,382 models in `test/integration/good` to test that they
compile, not counting the pretty-printed copies in its `expected_*`
directories. They cover syntax and type combinations that posteriordb and the
signature generators never produce. This suite runs every one of them
through stanli and compares the results with CmdStan's answers at five
unconstrained points (`eval_point` variants 0 to 4 in
`tools/stanli_check.cpp` and `tools/ref_driver.cpp`):

- the log density and its full gradient,
- the full write_array row: constrained parameters, transformed
  parameters and generated quantities, RNG draws included (both sides
  seed Stan's generator with `create_rng(1234, 0)` at each point),
- and, where CmdStan throws, its error message: stanli has to throw at the
  same point with a message containing CmdStan's (paths, numbers and the
  `Exception:` prefix removed). When nothing is left of CmdStan's message
  after that, stanli's message has to be empty as well: CmdStan returning
  NaN does not agree with stanli throwing.

Values agree when `|a - b| / max(1, |a|, |b|) <= 1e-9`; NaN agrees with
NaN, and an infinity only with the same infinity.

## Files

| file | what it holds |
| --- | --- |
| `data.json.gz` | the data for each model, keyed by its path under `good/`, with the source sha256 |
| `references.json.xz` | CmdStan's answers per model and point, or how CmdStan failed, with toolchain provenance |
| `ledger.json` | every model where stanli differs from CmdStan, with its status and a short cause |
| `overrides.json`, `overrides/` | hand-adapted sources or data, and points whose CmdStan values are platform dependent, with a note saying why |

## Data

`data.json.gz` holds frozen data for every model in stanc3's
`test/integration/good`, keyed by path relative to that directory and stamped
with `corpus_sha256` (the SHA-256 of the sorted `(relpath, source_sha256)`
entries across `test/integration/good/**/*.stan`). `stanc3_sha` is recorded
for provenance only, so bumping `STANC3_SRC_SHA` without changing any model in
`test/integration/good` does not invalidate `data.json.gz`:

```
{"schema": 1, "corpus_sha256": "...", "stanc3_sha": "...", "models": {"<path>": {
  "source_sha256": "...", "data": {...} | null,
  "origin": "generated" | "hand" | "none_needed",
  "attempts": N, "accepted": true | false, "note": "..."}}}
```

`tools/gen_stanc3_good_data.py` writes it. Each model's data comes from
`stanc --debug-generate-data`, retried up to `--max-attempts` times until
CmdStan's reference driver (`tools/ref_driver.cpp`) loads it without a
`DATA_FAIL`. Among loadable candidates it keeps the one that evaluates at
the most of the five points, then the one finite at the most. Candidates are
stanc's draws, then the same draws with small repairs (ints in containers
made 0/1, reals moved into (0, 1), sizes cut to 1, square matrices made the
identity, vectors made a simplex or ascending). Each candidate is then
steered by CmdStan's own messages: a value that breaks a bound ("is 6, but
must be in the interval [0, 1]") is moved inside it in every data leaf that
holds it, or the bound's leaf moves when the value is a parameter; unsorted
vectors are sorted, and a size mismatch sets the int leaves of one size to
the other.
`accepted: false` means no candidate loaded; `note` then holds the most
common `DATA_FAIL` message, or why the model never built, and `data` is the
last rejected candidate; the suite runs it only to check that stanli
rejects it too. An accepted entry that is not finite at every point says so
in `note`. A model with no data has `origin: none_needed` and `data: {}`.
The generator also reads hand data from an optional `hand_data.json`
(`{"<path>": {"note": "...", "data": {...}}}`); hand data for this suite
belongs in `overrides.json`, which wins over `data.json.gz`.

A rerun keeps accepted entries whose source is unchanged, since stanc has
no seed; `--regenerate` redoes them. `--improve` retries the accepted
entries that are not finite at every point and keeps a new candidate only
if it evaluates at more points, or as many and is finite at more;
`attempts` accumulates across such runs. `--check` (ctest
`test_stanc3_good_data`) verifies the file covers exactly the corpus under
`test/integration/good` with matching `corpus_sha256` and per-model source
hashes, and needs no CmdStan. `--check-static` verifies schema, canonical JSON,
`corpus_sha256`, accepted entries, and cross-references to `ledger.json` and
`overrides.json` without needing `deps/stanc3-src` (run in CI `static project
checks`). `--refresh-metadata` updates top-level `corpus_sha256` and
`stanc3_sha` without touching any model entry.

### The generator's reference binaries

`build-stanc3-ref/` (gitignored) keeps one linked reference binary per
model, keyed by the sha256 of the model source:

```
build-stanc3-ref/<sha256>/ref          ref_driver linked against the model
build-stanc3-ref/<sha256>/stamp.json   what it was built from
build-stanc3-ref/driver-<sha16>.o      ref_driver.cpp object (--objs only)
```

Models are translated with plain `stanc` (no `--O1`). Reuse a binary only
when `stamp.json` matches what you would build: it records the driver's
sha256 plus either the prebuilt object directory (`--objs DIR`, holding
`<sha256>/{model.o,status}` and a `FLAGS` file) with the size and mtime of
the `model.o` it linked, or the stanc sha256, CmdStan HEAD, stanc flags and
optimisation level.

## Running it

`ctest -R test_stanc3_good` runs 16 shards. Each one fails, not skips,
when `deps/stanc3-src` is missing or not at `STANC3_SRC_SHA`. By hand:

```
python3 tools/check_stanc3_good.py --build build-rel            # all
python3 tools/check_stanc3_good.py --filter tuples/ --times     # some
```

At each point stanli agrees with CmdStan when both return values within
the tolerance, or both throw with matching messages. A model that agrees
needs no ledger entry. The ledger lists only where stanli is wrong or has
not implemented something.

A model fails when it diverges and has no ledger entry, or when its entry
no longer matches in either direction. Getting worse is a regression.
Getting better, up to agreeing with CmdStan, means the ledger entry is
stale: delete it, or run with `--update-ledger` and review the diff.
Point-level entries name the points: `{"points": {"2": "mismatch"}}`. An
entry whose cause starts with `UNTRIAGED` fails until someone names the
cause.

| status | meaning |
| --- | --- |
| `verified` | values agree at every point |
| `rejected_both` | every point throws on both sides with matching messages |
| `data_rejected` | CmdStan rejects every data candidate and stanli rejects the last one with a matching message |

Those three agree and take no entry. These have no CmdStan answer to
compare with and take none either; they come from the references and data,
never from the ledger:

| status | meaning |
| --- | --- |
| `cmdstan_timeout`, `cmdstan_crashed` | CmdStan does not finish or dies; stanli is not run |
| `data_unavailable` | stanc could not generate data; not run |
| `stanc_rejected` | stanc rejects the program and stanli does too |

The rest diverge and need an entry with a cause:

| status | meaning |
| --- | --- |
| `unsupported` | stanli refuses to compile the model; the cause is its message |
| `data_message_mismatch` | both reject the data, with different messages |
| `one_side_threw` | one side rejects the data or the compile, the other does not |
| `points` | per point: `mismatch`, `one_side_threw`, `message_mismatch`, or `wa_unsupported` (stanli's write_array refuses a feature) |
| `timeout`, `crashed` | stanli does not finish or dies |

A mismatch with CmdStan is a bug report, not a ledger line; ledger it only
with the cause found.

The run prints how many models agree on values, agree on the error path,
cannot be checked, are ledgered divergences, and fail. `--times` adds the
count for each status.

`"platform_dependent": ["4"]` in a model's `overrides.json` entry marks
points where CmdStan's own values depend on the platform's libm or
`long double`, so references recorded on one machine can't match
everywhere. A value mismatch at those points counts as agreement; a throw
on one side still fails. Use it only with the mechanism named in the
note.

`"cmdstan_nan_grad": {"4": [1, 3, 9, 15]}` maps each point to the
gradient components it waives, as indices into the reference's `lp_grad`
row (entry 0 is `lp`, so components start at 1), where
CmdStan's reference gradient is `NaN` because of an intermediate underflow
(such as `erfc` underflowing to 0 on an unread transformed parameter, which
propagates `0 * (0/0) = NaN`) while stanli's asymptotic form stays finite.
At a listed point, only the listed components may differ from the
reference, and only where CmdStan recorded `NaN` and stanli's entry is
exactly `0.0`; any other stanli value there (another finite number, `NaN`
or an infinity) is a mismatch. `lp`, every unlisted component, every
listed component that CmdStan did not record as `NaN`, and `write_array`
are still checked strictly.

## Recording

Recording needs the pinned CmdStan in `deps/cmdstan`. Nothing else in the
suite runs CmdStan.

```
python3 tools/check_stanc3_good.py --record --ref-objs DIR --jobs 28
```

Only models whose source or data changed are recorded, unless
`tools/ref_driver.cpp` changed or `--all` is given.

`DIR` holds prebuilt CmdStan model objects as `<source sha256>/model.o`,
with `status` and an optional `opt` file per model, and a `FLAGS` file
giving the compile and link flags. The largest models do not fit many
parallel compiles in memory, so `--record` builds a missing model object
only for an adapted override source, or for every model with
`--build-objects` (and a small `--jobs`); it writes them in the same layout
into `build-stanc3-ref/objs`. Without a `FLAGS` file the flags are
`tools/cmdstan_ref.py`'s. References use plain `stanc`, CmdStan's
default; each model's C++ optimization level is kept in its reference. A model
CmdStan does not finish within `--ref-timeout` seconds is recorded as a
timeout and not run through stanli. `--filter` records part of the corpus
and keeps the other references.

## Adding an override

Add an entry to `overrides.json` keyed by the upstream path, with `data`
(a JSON file in `overrides/`), `source` (an adapted copy of the model) or
both (or `platform_dependent`, above), and a `note` saying what was changed and why. `copy` names a
byte-identical copy of the upstream source kept for another harness; the
suite checks that it still matches. Then re-record that model with
`--filter`.
