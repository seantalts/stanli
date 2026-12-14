/* Executable memory for the code that stanli_jit_compile returns.
 *
 * stanli_jit.h is the locked contract between the runtime and the code
 * generator; it ends at position-independent bytes in a stanli_jit_code.
 * This companion header maps those bytes into executable memory under W^X
 * and calls an entry point:
 *
 *   macOS arm64     mmap(MAP_JIT), pthread_jit_write_protect_np, then
 *                   sys_icache_invalidate
 *   Linux, macOS    mmap read-write, copy, mprotect read-execute
 *   x86_64
 *   Windows         VirtualAlloc read-write, copy, VirtualProtect
 *                   execute-read, FlushInstructionCache
 *
 * A process that forbids executable memory (a hardened runtime without the
 * allow-jit entitlement, SELinux execmem, Windows Arbitrary Code Guard) gets
 * an error code and keeps running; the runtime then uses the interpreter.
 *
 * Fork: a mapping belongs to the process and fork epoch that made it.
 * stanli_jit_exec_run refuses a mapping from before a fork with
 * STANLI_JIT_EXEC_ERR_FORKED; the child installs the same stanli_jit_code
 * again. A child never unmaps the parent's copy.
 *
 * An installed exec is immutable, so any number of threads may run it at
 * once, each with its own frame. */
#ifndef STANLI_JIT_EXEC_H
#define STANLI_JIT_EXEC_H

#include <stanli/stanli_jit.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Errors of the functions below. They are negative, so they never collide
 * with the STANLI_JIT_OK (0) and STANLI_JIT_ERR_RUNTIME (1) that a
 * generated entry returns. */
#define STANLI_JIT_EXEC_ERR_INVALID (-1)     /* a NULL or malformed argument */
#define STANLI_JIT_EXEC_ERR_UNAVAILABLE (-2) /* W^X memory was refused */
#define STANLI_JIT_EXEC_ERR_FORKED (-3)      /* installed before a fork */
#define STANLI_JIT_EXEC_ERR_NO_ENTRY (-4)    /* the module has no such entry */
#define STANLI_JIT_EXEC_ERR_PANIC (-5)       /* an internal error was caught */

/* stanli_jit_code.entry_offset of an entry whose function index in the
 * SLR1 header was UINT32_MAX. stanli_jit_compile always sets n_entries to
 * STANLI_JIT_ENTRY_COUNT. */
#define STANLI_JIT_NO_ENTRY UINT64_MAX

/* Test only: stanli_jit_options.flags bit that makes stanli_jit_compile
 * panic inside Rust, to check that the panic comes back as
 * STANLI_JIT_ERR_INTERNAL instead of unwinding into C. */
#define STANLI_JIT_FLAG_TEST_PANIC (1u << 31)

typedef struct stanli_jit_exec stanli_jit_exec;

/* 1 when this process can map executable memory, else 0. The probe runs
 * once per process and again after a fork. */
int32_t stanli_jit_available(void);

/* Copies code->code into fresh W^X memory. Returns STANLI_JIT_OK or a
 * STANLI_JIT_EXEC_ERR_* code, with a NUL-terminated message in err (when
 * err_len > 0). The exec does not refer to `code` afterwards. */
int32_t stanli_jit_exec_install(const stanli_jit_code* code,
                                stanli_jit_exec** out, char* err,
                                size_t err_len);

/* Calls entry `entry_idx` (STANLI_JIT_ENTRY_*) with `frame`. Returns the
 * entry's STANLI_JIT_OK or STANLI_JIT_ERR_RUNTIME, or a negative
 * STANLI_JIT_EXEC_ERR_* code without running anything. The Jacobian entry
 * takes a sink, so it runs only through stanli_jit_exec_entry
 * (STANLI_JIT_EXEC_ERR_INVALID here). */
int32_t stanli_jit_exec_run(const stanli_jit_exec* exec, uint32_t entry_idx,
                            stanli_jit_frame* frame);

/* An entry point that a caller runs directly: entry(frame, base) returns
 * STANLI_JIT_OK or STANLI_JIT_ERR_RUNTIME, as stanli_jit_exec_run does. */
typedef int32_t (*stanli_jit_entry_fn)(stanli_jit_frame* frame,
                                       const void* base);

/* The Jacobian entry (STANLI_JIT_ENTRY_JACOBIAN). It copies io->inputs
 * into the forward's parameters, empties the tape, sets lp and lp_adj to 0
 * and mode to 0, and runs the forward entry once. Then, for each element r
 * of the forward's results in order, it zeroes the adjoint cells that the
 * SLR1 buffer lists, sets the element's cell (if it has one) to 1, rewinds
 * the tape cursors, runs the backward entry and writes row r where `io`
 * says. Returns what the entries return; on 1 the rows from the failure on
 * are not written. */
typedef int32_t (*stanli_jit_jacobian_fn)(stanli_jit_frame* frame,
                                          const void* base,
                                          const stanli_jit_jacobian_io* io);

/* For a caller that runs one entry many times (a solver callback): the
 * address of entry `entry_idx` in *fn and the base that it takes in *base.
 * Returns STANLI_JIT_OK or a negative STANLI_JIT_EXEC_ERR_* code. The
 * address stays valid while `exec` lives; call it only while
 * stanli_jit_exec_current(exec) returns 1. */
int32_t stanli_jit_exec_entry(const stanli_jit_exec* exec, uint32_t entry_idx,
                              const void** fn, const void** base);

/* 1 when `exec` was installed in this process and fork epoch, else 0: the
 * check that stanli_jit_exec_run makes before every call. */
int32_t stanli_jit_exec_current(const stanli_jit_exec* exec);

/* A value that differs between this process and any process forked from
 * it: the fork epoch, with the pid where fork tracking is unavailable.
 * Never 0. */
uint64_t stanli_jit_process_token(void);

/* Unmaps the code. NULL is allowed. */
void stanli_jit_exec_free(stanli_jit_exec* exec);

#ifdef __cplusplus
}
#endif

#endif
