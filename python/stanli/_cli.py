"""The ``stanli`` command, installed by ``pip install stanli``.

It runs the same C++ program as the standalone ``stanli`` executable,
through ``stanli_cli_run`` in the runtime library that this package already
ships, so the command adds no second copy of the runtime to the wheel.
See docs/cli.md for the arguments.
"""
import ctypes
import os
import signal
import sys


def _encode(arg):
    # POSIX passes argv to C as bytes; fsencode gives back the bytes that
    # Python decoded, even for names that are not valid UTF-8. Windows
    # hands Python text, and the runtime reads UTF-8.
    if sys.platform == "win32":
        return arg.encode("utf-8")
    return os.fsencode(arg)


def run(args):
    """Runs ``stanli ARGS...`` in this process and returns its exit code."""
    from ._runtime import _lib as lib

    argv = ["stanli", *args]
    c_argv = (ctypes.c_char_p * (len(argv) + 1))(
        *[_encode(a) for a in argv], None)
    # Anything Python printed first must come out before the C output.
    sys.stdout.flush()
    sys.stderr.flush()
    # Python's own SIGINT handler only sets a flag, and nothing checks it
    # while the C call runs, so Ctrl-C would not stop a long run. Restore
    # the default, which stops the process as it stops the executable.
    restore = None
    if hasattr(signal, "SIGINT"):
        try:
            restore = signal.signal(signal.SIGINT, signal.SIG_DFL)
        except ValueError:  # not the main thread
            restore = None
    try:
        return int(lib.stanli_cli_run(len(argv), c_argv))
    finally:
        if restore is not None:
            signal.signal(signal.SIGINT, restore)


def main():
    sys.exit(run(sys.argv[1:]))


if __name__ == "__main__":
    main()
