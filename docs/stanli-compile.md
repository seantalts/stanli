# The stanli-compile command line

`stanli-compile` turns Stan source into the portable MIR that the stanli
runtime reads. Released runtimes embed the compiler and never spawn
`stanli-compile`. A runtime built without the embedded compiler — or a custom
build supplying its own compiler — uses it.

This page documents the `stanli-compile` command-line contract used by the
native CLI and test tools via
[`tools/stanc_process.cpp`](../tools/stanc_process.cpp). The reference
implementation is
[`compiler/native/stanli_compiler_cli.ml`](../compiler/native/stanli_compiler_cli.ml).

The R package does not spawn `stanli-compile`: prebuilt runtimes embed
`stanc3` in-process, and source builds without an embedded compiler use the
bundled `stanc.js` via V8, QuickJSR, or webR.

## Command line

```sh
stanli-compile [--model-only] [--filename NAME] [--include-path DIR]... \
  --messages-json FILE SOURCE
```

Flags passed by the native tools, with `SOURCE` last:

| Flag | When passed | Meaning |
| --- | --- | --- |
| `--filename NAME` | Model came from a file | File name to print in errors and warnings (defaults to `string`). |
| `--include-path DIR` | Model has `#include`, or include paths were given | Directory to search for included files (repeatable, in search order; all paths are absolute). |
| `--messages-json FILE` | Always | Write compiler warnings to `FILE` as JSON. |
| `SOURCE` | Always | The Stan source file to compile (exactly one file; a second is an error). |

The reference binary also searches the directory of `SOURCE` after any
`--include-path` directories.

The reference binary accepts four additional flags:

| Flag | Meaning |
| --- | --- |
| `--model-only` | Omit user-defined functions not called by any model block. Native tools pass this; the embedded compiler does the same. |
| `--stdlib` | Compile stanli's Stan standard library (stanc3's `--stdlib` mode). |
| `--passes SPEC` | Override optimization passes: `none`, `o1` (default), or a comma-separated list of pass names (optionally starting with `o1` and using `-<pass>` to disable passes; `preserve_stability` cannot be disabled). |
| `-o PATH`, `--output PATH` | Write portable MIR to `PATH` instead of standard output. |

## Output contract

- **Standard output:** Portable MIR and nothing else, with **no trailing
  newline** (the runtime rejects any trailing bytes). Callers read stdout as
  UTF-8 and normalize `\r\n` to `\n`.
- **Messages file (`--messages-json`):** Required on every successful run.
  Contains one JSON object:

  ```json
  {"warnings": ["warning: Unknown annotation '@foo'.\n    ┌─ model.stan:1:14\n..."]}
  ```

  `warnings` is a list of formatted warning strings (each without a trailing
  newline; empty list for no warnings). Callers display all warnings together
  and ignore other keys.
- **Standard error:** Holds error diagnostics on failure. On success stderr may
  be ignored, so warnings may also be printed there.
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
