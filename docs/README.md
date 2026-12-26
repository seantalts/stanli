# Documentation

Start with the [project overview](../README.md), then pick the guide for your
language: [Python](../python/README.md), [R](../r/README.md), or
[JavaScript](../js/README.md).

## User Guides

| Page | Read it when |
| --- | --- |
| [Python guide](../python/README.md) | You want to install and run Stan models from Python (`pip install stanli`). |
| [R guide](../r/README.md) | You want to run Stan models from R, including `brms`, `rstan`, `rmsb`, `loo`, and `posterior`. |
| [JavaScript / WASM guide](../js/README.md) | You want to run Stan in the browser, Node, or webR with WebAssembly. |
| [Command line](cli.md) | You want to run models from the shell with CmdStan's arguments and CSV files, or summarize CSV files. |
| [Coming from cmdstanr](from-cmdstanr.md) | You have `cmdstanr` code and want the `stanli` equivalent of each call. |
| [Teaching with stanli](teaching.md) | You are setting up a class or lab, including `brms` and Rethinking models. |
| [Within-chain parallelism](within-chain-parallelism.md) | You want several threads per chain, for `reduce_sum` or for heavy loops that stanli parallelizes on its own. |
| [Laplace whitening](laplace-whitening.md) | You have a hierarchical model with correlated random effects and want to try an experimental preconditioner. |

## Reference & Benchmarks

| Page | Read it when |
| --- | --- |
| [Testing](../TESTING.md) | You want the verification contract, what is checked against CmdStan, and known limits. |
| [Every model](../TESTING.md#every-model) | You want to check whether a specific corpus model runs and how closely it matches CmdStan. |
| [Distribution coverage](coverage.md) | You want to see which densities, CDFs, and transforms are supported. |
| [Stan language extensions](language-extensions.md) | You want to write custom derivatives with `@vjp` or `@grad`, vectorize functions with `@vectorize`, or mark parameters with `@latent`. |
| [Standard library in Stan](../runtime/stdlib/README.md) | You want to read the Stan source of a distribution or helper that stanli uses. |
| [Comparing `lp__` & accuracy against CmdStan](lp-constant.md) | You want to know why `lp__` can differ from CmdStan/`rstan` by a constant under `~`, or why `stanli` can be more accurate in tails. |
| [Benchmarks](benchmarks.md) | You want native speed numbers across the model corpus and how they are measured. |
| [Interpreter & WASM benchmarks](interpreter-wasm-benchmarks.md) | You want WebAssembly and interpreter performance numbers. |
| [Install size](install-size.md) | You want to know what makes up the shared library and wheels. |

## Architecture & Contributing

| Page | Read it when |
| --- | --- |
| [How it works](how-it-works.md) | You want to understand the StanLIR architecture and why it is faster than compiled C++. |
| [Optimization passes](optimizations.md) | You want a plain-English guide to the major optimization passes `stanli` runs on your model. |
| [Lowering walkthrough](lowering-walkthrough.md) | You want to trace three small models through every compiler and runtime layer. |
| [Hacking on stanli](hacking.md) | You want to build `stanli`, modify it, or verify a change. |
| [Multi-objective hill climbing](hill-climbing.md) | You want to improve speed, code simplicity, build cost, and architectural unity together without overfitting. |
| [Runtime source map](../runtime/src/README.md) | You are looking for a specific file in the runtime. |
| [The `stanli-compile` CLI](stanli-compile.md) | You want to supply a custom Stan compiler executable for a source build. |
| [Releasing](../RELEASING.md) | You are cutting a release. |
| [Changelog](../CHANGELOG.md) | You want to see what changed between versions. |
| [Third-party licenses](../THIRD_PARTY_LICENSES.md) | You are redistributing `stanli`. |

Dated experiment notes live in [notes/](../notes/README.md), and internal
design history (including the archived pre-StanLIR op-graph notes) lives under
[internal/](internal/README.md). Neither is needed to use `stanli`.
