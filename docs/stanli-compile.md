# The stanli-compile command line

`stanli-compile` is a small program that turns Stan source into the
portable MIR that the stanli runtime reads. The released runtimes have the
compiler built in and never run it. A runtime built without the embedded
compiler needs it, and so does a build that wants to supply its own
compiler, for example one based on a different JavaScript engine.

This page describes what the R package expects from that program. The
reference implementation is
[`compiler/js/stanli_compiler_cli.ml`](../compiler/js/stanli_compiler_cli.ml).
The native tools call it the same way from
[`tools/stanc_process.cpp`](../tools/stanc_process.cpp).

## Where R looks for it

R looks in one place only: the folder that holds the runtime library, which
is `dirname(stanli_runtime_path())`. The file must be named
`stanli-compile` on macOS and Linux and `stanli-compile.exe` on Windows, and
it must be executable. R does not search `PATH`, because a compiler from
another stanli version could write MIR that this runtime reads differently.

R uses it only when the runtime has no embedded compiler. If the file is
missing, R uses the bundled JavaScript compiler through V8 or QuickJSR.
Under webR, R never runs it.

## How R calls it

R writes the model source to a temporary file named `model.stan`, in UTF-8,
and runs:

```
stanli-compile [--fast-math] [--filename NAME] [--include-path DIR]... \
  --messages-json FILE SOURCE
```

The flags always come in this order, and the source path is always last.

| Flag | When R passes it | Meaning |
| --- | --- | --- |
| `--fast-math` | `fast_math = TRUE` | Run the fast-math rewrites. See [Fast mode](fast-mode.md). |
| `--filename NAME` | The model came from a file | Print `NAME` as the file name in errors and warnings. Without it, the compiler prints `string`. |
| `--include-path DIR` | The model has an `#include`, or the user passed `include_paths` | A folder to search for included files. R passes it once per folder, in search order. The list is the user's folders followed by the model file's folder, or the working directory for inline code. All paths are absolute. |
| `--messages-json FILE` | Always | Write the warnings to `FILE` as JSON. |
| `SOURCE` | Always | The Stan file to compile. |

The reference program also searches the folder of `SOURCE` after the
`--include-path` folders. Since R compiles a copy in a temporary folder,
that adds nothing for R.

The reference program accepts two more flags. R never passes them.

| Flag | Meaning |
| --- | --- |
| `--model-only` | Leave out user-defined functions that no block of the model calls. The native tools pass it. The R package's embedded compiler does the same, but R does not pass this flag to `stanli-compile`. |
| `--passes SPEC` | Run other optimization passes: `none`, `o1` (the default), or a comma-separated list of pass names. This is for testing. |

The program compiles exactly one source file. A second file is an error.

## What it must write

**Standard output** is the portable MIR and nothing else. It must not end
with a newline. The runtime rejects any byte after the MIR, including a
trailing newline. R reads the bytes as UTF-8 and turns `\r\n` into `\n`.

**The messages file** is required whenever the program succeeds. R reads it
after a run that succeeded and fails if it is missing or is not JSON. It
holds one object:

```json
{"warnings": ["warning: Unknown annotation '@foo'.\n    ┌─ model.stan:1:14\n..."]}
```

`warnings` is a list of strings, one per warning, each formatted as the
compiler would print it. A warning can span several lines. It has no
trailing newline. An empty list means no
warnings. R shows all of them as one R warning. R ignores any other keys.
The reference program writes the file even when compilation fails, but R
does not read it then.

**Standard error** holds the error message when compilation fails. R shows
it unchanged. On success R ignores standard error, so the program may print
warnings there too, as the reference program does.

**Exit status** is 0 on success. R treats any other status as a failure. It
also treats an empty standard output as a failure, whatever the status.
If a failed run printed nothing on standard error, R reports that the
program did not run to completion. So the program must print an error
message for every failure. The reference program exits with 1 for a model
that does not compile and with 2 for a bad command line.

## Making sure the MIR matches the runtime

Portable MIR is text of the form `STANLI5:` followed by standard base64,
with `=` padding and no line breaks. The base64 decodes to a binary
encoding of the program. It is written by
[`compiler/ocaml/portable_mir.ml`](../compiler/ocaml/portable_mir.ml) and
read by
[`runtime/src/portable_mir_reader.cpp`](../runtime/src/portable_mir_reader.cpp).

The number after `STANLI` is the format version. It changes whenever the
binary encoding changes. The runtime reads only its own version. Text with
another version fails with "is from a different stanli compiler", and
anything else fails with "not portable MIR".

The version number alone is not enough. Two stanli commits can share a
format version while the runtime gains new functions or changes how it
lowers them. R does not ask the compiler for its version, so nothing checks
this at run time. A third-party build should follow this rule: build
`stanli-compile` from the same stanli commit as the runtime, against the
stanc3 fork revision that commit pins.

1. Check out `STANC3_SRC_REPO` at `STANC3_SRC_SHA` from
   [`deps/pins.env`](../deps/pins.env).
2. Copy stanli's OCaml compiler into it with
   `tools/stanc_embed/install_overlay.sh js <stanc3 checkout>`.
3. Build `src/stanli_stancjs/stanli_compiler_cli.exe` with dune, as
   [`tools/dev_setup.sh`](../tools/dev_setup.sh) does, and install it as
   `stanli-compile`.

A compiler built from stanc.js instead must call the `stanli_compile`
export of the `stanc.js` from the same commit (`stanli_compile_fast` for
`--fast-math`). That export takes the include files as a map from name to
source, so the wrapper has to read them from the `--include-path` folders
itself. [`r/R/stanc.R`](../r/R/stanc.R) does this for the JavaScript path.

To check a compiler, point the test tools at it:

- `stanli_check MODEL.stan DATA.json --stanli-compile PATH` compiles the
  model with it and prints `OK` and the log density on success.
- The R test that runs a native compiler with include files is skipped
  unless `STANLI_TEST_PORTABLE_COMPILER` names it.
