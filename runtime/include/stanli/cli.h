/* The stanli command line, exported by the shared library (libstanli).
 *
 * stanli_cli_run runs one command line exactly as the standalone `stanli`
 * executable does: argv[0] is the program name and is ignored, and the
 * rest are the arguments, as in {"stanli", "model.stan", "sample", ...}.
 * Arguments are UTF-8. Output goes to the process's stdout and stderr,
 * which are flushed before the call returns. The return value is the exit
 * code: 0 success, 1 a failed run or unreadable input, 2 a usage error.
 *
 * Not thread-safe with respect to other calls that write to stdout.
 */
#ifndef STANLI_CLI_H
#define STANLI_CLI_H

#ifdef __cplusplus
extern "C" {
#endif

int stanli_cli_run(int argc, const char* const* argv);

#ifdef __cplusplus
}
#endif

#endif /* STANLI_CLI_H */
