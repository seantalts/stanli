# Where libs/veclift comes from

`libs/veclift` is a copy of the [veclift](https://github.com/seantalts/veclift)
repository, the JIT compiler that stanli uses. Stanli builds the copy with
`add_subdirectory` and turns on its tests, benchmark and example, so
stanli's `ctest` runs them (label `veclift`).

Every file here except this one is the same in veclift at the commit
below, unless a merged stanli PR has changed it since and the export
described below has not happened yet.

Commit: edcf47c1183d15bb56b3bc57f27afbc73abb9daa

## Changing veclift

Changes start in stanli, so that one PR holds a veclift change, the
frontend that uses it, and the tests of both:

1. In a stanli branch, edit `libs/veclift` directly, along with
   `runtime/src/jit_veclift*.{hpp,cpp}` where the change needs them.
2. Keep `libs/veclift` standalone. It must not include stanli headers or
   use stanli's namespaces, macros, targets or files. Check with
   `tools/sync_veclift.sh --hygiene` and, from a build of `libs/veclift`
   on its own, `tests/consumer/check.sh BUILD_DIR WORK_DIR`.
3. Build stanli and run `ctest` (at least `-L veclift` and `-R jit`), then
   open the PR as usual.
4. After the PR merges, copy `libs/veclift` out to a clean checkout of
   veclift:

   ```sh
   tools/sync_veclift.sh --export PATH_TO_VECLIFT_CHECKOUT
   ```

   It runs the hygiene check, replaces `cmake/`, `examples/`, `include/`,
   `src/`, `tests/`, `CMakeLists.txt`, `LICENSE` and `README.md` in the
   checkout, and does not commit. Review the diff, commit it in veclift
   (with a message that names the stanli PR) and push.
5. Record the veclift commit here, in a small stanli PR:

   ```sh
   tools/sync_veclift.sh --record PATH_TO_VECLIFT_CHECKOUT
   ```

   It fails unless the checkout is committed and matches `libs/veclift`.

`tools/sync_veclift.sh --check PATH_TO_VECLIFT_CHECKOUT` reports any
difference between this directory and the checkout.

A change made in veclift first (from another user of veclift, for example)
comes in the other way: `tools/sync_veclift.sh PATH_TO_VECLIFT_CHECKOUT`
copies the checkout over `libs/veclift` and records its commit. Export any
stanli-side changes that have not been exported before you pull, or the
pull overwrites them.

Stanli-specific code does not belong here. The StanLIR frontend that lowers
programs to veclift's IR is in `runtime/src/jit_veclift*.{hpp,cpp}`.
