# The stanli-compile command line

`stanli-compile` turns Stan source into the portable MIR that the stanli
runtime reads. Released runtimes embed the compiler and never spawn
`stanli-compile`. A runtime built without the embedded compiler — or a custom
build supplying its own compiler — uses it.

This page documents the contract the R package expects. The reference
implementation is
[`compiler/native/stanli_compiler_cli.ml`](../compiler/native/stanli_compiler_cli.ml).
The native CLI tools call it the same way from
[`tools/stanc_process.cpp`](../tools/stanc_process.cpp).

## Where R looks for it

R looks in one place only: the directory containing the runtime library
(`dirname(stanli_runtime_path())`). The executable must be named
`stanli-compile` on macOS/Linux or `stanli-compile.exe` on Windows. R does not
search `PATH`, because a compiler from another stanli commit could emit MIR
incompatible with this runtime.

R uses `stanli-compile` only when the runtime has no embedded compiler. If the
binary is absent, R falls back to the bundled JavaScript compiler via V8 or
QuickJSR. Under webR, R never spawns `stanli-compile`.

## How R calls it

R writes the model source to a temporary UTF-8 file (`model.stan`) and runs:

```sh
stanli-compile [--filename NAME] [--include-path DIR]... \
  --messages-json FILE SOURCE
```

Flags always appear in this order, with `SOURCE` last:

| Flag | When R passes it | Meaning |
| --- | --- | --- |
| `--filename NAME` | Model came from a file | File name to print in errors and warnings (defaults to `string`). |
| `--include-path DIR` | Model has `#include`, or `include_paths` was passed | Directory to search for included files (repeatable, in search order; all paths are absolute). |
| `--messages-json FILE` | Always | Write compiler warnings to `FILE` as JSON. |
| `SOURCE` | Always | The Stan source file to compile (exactly one file; a second is an error). |

The reference binary also searches the directory of `SOURCE` after any
`--include-path` directories.

The reference binary accepts four additional flags that R never passes:

| Flag | Meaning |
| --- | --- |
| `--model-only` | Omit user-defined functions not called by any model block. Native tools pass this; the embedded compiler does the same. |
| `--stdlib` | Compile stanli's Stan standard library (stanc3's `--stdlib` mode). |
| `--passes SPEC` | Override optimization passes: `none`, `o1` (default), or a comma-separated list of pass names (optionally starting with `o1` and using `-<pass>` to disable passes; `preserve_stability` cannot be disabled). |
| `-o PATH`, `--output PATH` | Write portable MIR to `PATH` instead of standard output. |

## Output contract

- **Standard output:** Portable MIR and nothing else, with **no trailing
  newline** (the runtime rejects any trailing bytes). R reads stdout as UTF-8
  and normalizes `\r\n` to `\n`.
- **Messages file (`--messages-json`):** Required on every successful run (R
  fails if it is missing or invalid JSON). Contains one JSON object:

  ```json
  {"warnings": ["warning: Unknown annotation '@foo'.\n    ┌─ model.stan:1:14\n..."]}
  ```

  `warnings` is a list of formatted warning strings (each without a trailing
  newline; empty list for no warnings). R displays all warnings together as one
  R warning and ignores other keys.
- **Standard error:** Holds error diagnostics on failure, which R displays
  verbatim. On success R ignores stderr, so warnings may also be printed there.
- **Exit status:** `0` on success; non-zero or empty stdout is a failure. Every
  failure must write a diagnostic to stderr. The reference binary exits `1` for
  compilation errors and `2` for invalid CLI arguments.

## Matching MIR and runtime versions

Portable MIR is text of the form `STANLI6:` followed by standard base64 (with
`=` padding and no line breaks), encoding the binary IR written by
[`compiler/ocaml/portable_mir.ml`](../compiler/ocaml/portable_mir.ml) and read
by [`runtime/src/portable_mir_reader.cpp`](../runtime/src/portable_mir_reader.cpp).

The runtime currently accepts `STANLI5:` and `STANLI6:` headers and rejects
anything else with `"missing STANLI5 or STANLI6 header"`. Because two commits
can share a wire header while changing lowered operations, build
`stanli-compile` from the exact same stanli commit and pinned stanc3 revision
as the runtime:

1. Check out `STANC3_SRC_REPO` at `STANC3_SRC_SHA` from
   [`deps/pins.env`](../deps/pins.env).
2. Install stanli's OCaml overlay with
   `tools/stanc_embed/install_overlay.sh native <stanc3 checkout>`.
3. Build `src/stanc_embed/stanli_compiler_cli.exe` with dune (as
   [`tools/dev_setup.sh`](../tools/dev_setup.sh) does) and install it as
   `stanli-compile`.

A wrapper built around `stanc.js` must call the `stanli_compile` export from
the matching commit and read `#include` files from `--include-path` directories
itself (see [`r/R/stanc.R`](../r/R/stanc.R)).

To verify a custom compiler binary:

- `stanli_check MODEL.stan DATA.json --stanli-compile PATH` compiles the model
  and prints `OK` and the log density on success.
- Set `STANLI_TEST_PORTABLE_COMPILER=PATH` to enable the R test covering a
  native compiler with include files.
