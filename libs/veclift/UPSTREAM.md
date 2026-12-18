# Where libs/veclift comes from

`libs/veclift` is a copy of the [veclift](https://github.com/seantalts/veclift)
repository, the JIT compiler that stanli uses. Every file here except this
one is identical to the file in veclift at the commit below. Stanli builds
the copy with `add_subdirectory` and turns on its tests, benchmark and
example, so stanli's `ctest` runs them (label `veclift`).

Commit: 29fe91afb8dcd8f05203ebfafcd86834907e0d8c

## Changing veclift

1. Make the change in a checkout of veclift, test it there, and commit it.
2. Copy it here: `tools/sync_veclift.sh PATH_TO_VECLIFT_CHECKOUT`. The script
   replaces `cmake/`, `examples/`, `include/`, `src/`, `tests/`,
   `CMakeLists.txt`, `LICENSE` and `README.md`, and writes the commit
   above.
3. Build stanli and run its tests, then commit the copy and this file
   together.

`tools/sync_veclift.sh --check PATH_TO_VECLIFT_CHECKOUT` reports any
difference between this directory and the checkout.

Stanli-specific code does not belong here. The StanLIR frontend that lowers
programs to veclift's IR is in `runtime/src/jit_veclift*.{hpp,cpp}`.
