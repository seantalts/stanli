"""Native message routing, interrupt/service-call guards, formatting, and JSON."""
from collections.abc import Mapping
import ctypes
import json
import math
import os
import pathlib
import signal
import sys
import threading

import numpy as np

from ._runtime import (
    _LogCallback,
    _SamplePollCallback,
    _dptr,
    _lib,
    _warn_caller,
)

_thread_output = threading.local()


def _flush_messages(show=True, queue=None):
    """Write the active thread's queued messages to the current sys.stdout.

    With show false the messages are taken and dropped.
    """
    if queue is None:
        queue = getattr(_thread_output, "queue", None)
    if not queue:
        return
    p = _lib.stanli_message_queue_take(queue)
    if not p:
        return
    try:
        text = ctypes.cast(p, ctypes.c_char_p).value.decode("utf-8", "replace")
    finally:
        _lib.stanli_string_free(p)
    if not show:
        return
    out = sys.stdout
    if out is not None:
        out.write(text)
        out.flush()


class _QueuePool(list):
    """This thread's spare native message queues, reused across calls.

    A queue that a call has finished with, uninstalled and drained is kept
    here instead of freed, so the next call on the thread need not allocate
    one. Nested calls each take their own. The pool lives in a
    threading.local, so its __del__ frees the queues when the thread ends.

    The pool stores the pid of the process that made it. The child of a
    fork drops its forking thread's pool in an at-fork hook, and a pool
    never frees queues in a process other than its own: they belong to the
    parent. (A fork made from C runs no hook, so its child may reuse the
    pooled queues it inherited. That is safe: a pooled queue is installed
    on no thread and holds no lock or text.)
    """

    __slots__ = ("pid",)
    MAX = 4

    def __init__(self):
        super().__init__()
        self.pid = os.getpid()

    def __del__(self):
        try:
            if self.pid != os.getpid():
                return
            while self:
                _lib.stanli_message_queue_free(self.pop())
        except Exception:  # noqa: BLE001 - e.g. at interpreter shutdown
            pass


def _new_queue_pool():
    pool = _thread_output.pool = _QueuePool()
    return pool


def _new_queue():
    q = _lib.stanli_message_queue_new()
    if not q:
        raise MemoryError("failed to allocate stanli message queue")
    return q


def _drop_queue_pool_in_child():
    _thread_output.__dict__.pop("pool", None)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_drop_queue_pool_in_child)


class _native_output:
    """Routes a native call's printed messages to this thread's stdout.

    Installs a thread-scoped message queue for the duration of the call so
    concurrent Python handles and BridgeStan callers sharing this runtime
    never steal, drop, or accumulate each other's messages. Outside a call
    no queue is installed. The queue comes from this thread's pool and goes
    back to it when the call ends cleanly; any other ending frees it, which
    also uninstalls it from the thread.
    """

    __slots__ = ("show", "_queue", "_prev_native", "_prev_py", "_pool")

    def __init__(self, show=True):
        self.show = show
        self._queue = None
        self._prev_native = None
        self._prev_py = None
        self._pool = None

    def __enter__(self):
        try:
            pool = _thread_output.pool
        except AttributeError:
            pool = _new_queue_pool()
        q = pool.pop() if pool else _new_queue()
        prev_py = getattr(_thread_output, "queue", None)
        try:
            # Native stanli_set_thread_message_queue records the previous queue
            # atomically with the swap, so stanli_message_queue_free(q)
            # restores the exact outer queue even if KeyboardInterrupt fires
            # before the return value is assigned in Python.
            prev_native = _lib.stanli_set_thread_message_queue(q)
            self._queue = q
            self._prev_native = prev_native
            self._prev_py = prev_py
            self._pool = pool
            _thread_output.queue = q
            return self
        except BaseException:
            _thread_output.queue = prev_py
            self._queue = None
            self._prev_native = None
            self._prev_py = None
            _lib.stanli_message_queue_free(q)
            raise

    def __exit__(self, exc_type, *_rest):
        clean = False
        try:
            q = self._queue
            prev_native = self._prev_native
            prev_py = self._prev_py
            if not q:
                return False
            installed = _lib.stanli_set_thread_message_queue(prev_native)
            _thread_output.queue = prev_py
            try:
                _flush_messages(self.show, q)
            except Exception:
                if exc_type is None:
                    raise
            else:
                # Only a queue that was still the installed one has left the
                # native restore stack; any other is freed, which also
                # removes the stack's entries for it.
                clean = installed == q
        finally:
            q = self._queue
            prev_py = self._prev_py
            pool = self._pool
            self._queue = None
            self._prev_native = None
            self._prev_py = None
            self._pool = None
            if q:
                if getattr(_thread_output, "queue", None) == q:
                    _thread_output.queue = prev_py
                if clean and len(pool) < pool.MAX:
                    # Uninstalled and drained: safe to hand to the next call.
                    pool.append(q)
                else:
                    _lib.stanli_message_queue_free(q)
        return False


class _InterruptWatch:
    """Turns Ctrl-C during a native call into a stop the sampler polls.

    Python only runs its SIGINT handler when the main thread executes
    bytecode, which during a foreign call is exactly the poll callback. A
    handler that raised there would be swallowed by ctypes, so this one
    records the signal and the poll answers it; the caller raises once the
    sampler has returned. Off the main thread no handler can be installed
    and the poll simply never fires.
    """

    def __init__(self, show_messages=True):
        self.tripped = False
        self.previous = None
        self.flush_error = None
        self.show_messages = show_messages
        self.poll = _SamplePollCallback(self._poll)

    def _poll(self, _user):
        if self.flush_error is None:
            try:
                _flush_messages(self.show_messages)
            except BaseException as exc:  # ctypes cannot propagate it
                self.flush_error = exc
        return 1 if self.tripped else 0

    def _handle(self, _signum, _frame):
        self.tripped = True

    def __enter__(self):
        if threading.current_thread() is threading.main_thread():
            self.previous = signal.signal(signal.SIGINT, self._handle)
        return self

    def __exit__(self, *_exc):
        if self.previous is not None:
            signal.signal(signal.SIGINT, self.previous)
        return False

    def raise_interrupt(self):
        previous = self.previous
        if callable(previous) and previous is not signal.default_int_handler:
            previous(signal.SIGINT, None)
        raise KeyboardInterrupt


class _NativeRun:
    """Ctrl-C, message output and callback errors for one native call.

    Inside the ``with`` block the call gets ``poll``, ``interrupted`` (pass
    ``ctypes.byref`` of it) and ``log_cb``, and wraps any other callback in
    ``guarded``. ctypes cannot raise through a callback, so each callback
    records its first error instead. On leaving the block this raises, in
    order: KeyboardInterrupt if Ctrl-C stopped the call, the first callback
    error, then an error from flushing the model's messages. The caller
    checks the native return code only after that, so a Python error is
    never hidden behind the failure it may have caused. ``notes`` collects
    Stan's warning-level log lines.
    """

    def __init__(self, show_messages=True, verbose=False):
        self.show_messages = show_messages
        self.verbose = verbose
        self.watch = _InterruptWatch(show_messages)
        self.poll = self.watch.poll
        self.interrupted = ctypes.c_int(0)
        self.errors = []
        self.notes = []
        self.log_cb = _LogCallback(self.guarded(self._on_log))
        self._output = None

    def guarded(self, fn):
        def call(*args):
            if self.errors:
                return
            try:
                fn(*args)
            except BaseException as exc:  # ctypes cannot propagate it
                self.errors.append(exc)
        return call

    def _on_log(self, level, text_ptr, _user):
        _flush_messages(self.show_messages)
        text = text_ptr.decode("utf-8", "replace") if text_ptr else ""
        if level >= 1 and text:
            self.notes.append(text)
        if self.verbose and level == 0 and self.show_messages and text:
            out = sys.stdout
            if out is not None:
                out.write(text + "\n")
                out.flush()

    def __enter__(self):
        self.watch.__enter__()
        self._output = _native_output(self.show_messages)
        try:
            self._output.__enter__()
        except BaseException:
            self.watch.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc):
        try:
            self._output.__exit__(*exc)
        finally:
            self.watch.__exit__(*exc)
        if exc[0] is not None:
            return False
        if self.interrupted.value or self.watch.tripped:
            self.watch.raise_interrupt()
        if self.errors:
            raise self.errors[0]
        if self.watch.flush_error is not None:
            raise self.watch.flush_error
        return False


def _interruptible(call, *, show_messages=True):
    """call(poll, interrupted) for a native entry point that takes a poll.

    Raises KeyboardInterrupt when Ctrl-C stopped the call, else returns
    what the call returned. Not for calls on a Model handle: those go
    through Model._run_native.
    """
    with _NativeRun(show_messages) as run:
        rc = call(run.poll, ctypes.byref(run.interrupted))
    return rc


def _run_service_call(call, *, verbose=False, show_messages=True):
    """Run a Stan service entry point taking (log_cb, poll_cb, interrupted).

    Handles Ctrl-C interruption, stdout flushing, optional progress logging,
    and warning notes emitted by Stan (level >= 1). Not for calls on a
    Model handle: those go through Model._run_native.
    """
    with _NativeRun(show_messages, verbose) as run:
        rc = call(run.log_cb, run.poll, ctypes.byref(run.interrupted))
    if rc == 0 and run.notes and show_messages:
        _warn_caller("\n".join(run.notes))
    return rc


def _data_to_json(data) -> str:
    """Accept what callers naturally have: a dict, a path, or JSON text.

    numpy arrays are converted, since data almost always arrives as one.
    """
    if data is None:
        return "{}"
    if isinstance(data, pathlib.Path):
        return data.read_text()
    if isinstance(data, str):
        stripped = data.lstrip()
        if stripped.startswith("{"):
            return data
        return pathlib.Path(data).read_text()

    def encode(value):
        if hasattr(value, "tolist"):
            return value.tolist()
        raise TypeError(f"cannot serialise {type(value).__name__} as Stan data")

    return json.dumps(_stan_json_value(data), default=encode)


def _stan_json_value(value):
    """Tuples as CmdStan's JSON objects keyed "1", "2", ..., as CmdStanPy
    writes them, including inside lists and object arrays."""
    if isinstance(value, tuple):
        return {str(i): _stan_json_value(v) for i, v in enumerate(value, 1)}
    if isinstance(value, Mapping):
        return {k: _stan_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_stan_json_value(v) for v in value]
    if isinstance(value, np.ndarray) and value.dtype == object:
        return _stan_json_value(value.tolist())
    return value


def _fmt(v, prec=4):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "nan"
    if abs(v) >= 1e5 or (v != 0 and abs(v) < 1e-3):
        return f"{v:.{prec}g}"
    return f"{v:.{prec}f}"


def _print_sample_progress(chain_id, iteration, total, warmup,
                           n_divergent=0, n_max_treedepth=0, max_depth=10):
    """One CmdStan-shaped progress line, through Python's live stdout."""
    width = max(1, len(str(total)))
    percent = 100 if total == 0 else 100 * iteration // total
    phase = "Warmup" if warmup else "Sampling"
    problems = []
    if n_divergent:
        problems.append(f"{n_divergent} divergent")
    if n_max_treedepth:
        problems.append(f"{n_max_treedepth} at max treedepth ({max_depth})")
    suffix = "  " + ", ".join(problems) if problems else ""
    print(f"Chain [{chain_id}] Iteration: {iteration:{width}d} / {total} "
          f"[{percent:3d}%]  ({phase}){suffix}", flush=True)


def _sampling_warnings(opts, reports, stats):
    """The runtime's warnings for a finished run, "" when there are none."""
    need = _lib.stanli_sampling_warnings(ctypes.byref(opts), reports,
                                         _dptr(stats), None, 0)
    buf = ctypes.create_string_buffer(max(int(need), 1))
    _lib.stanli_sampling_warnings(ctypes.byref(opts), reports, _dptr(stats),
                                  buf, len(buf))
    return buf.value.decode()


def _print_sample_reports(reports, first_chain, warnings):
    """Per-chain timing, then the sampler warnings the runtime wrote."""
    print()
    for c, report in enumerate(reports):
        label = f"Chain [{first_chain + c}] Elapsed Time: "
        indent = " " * len(label)
        total = report.warmup_seconds + report.sampling_seconds
        print(f"{label}{report.warmup_seconds:.3f} seconds (Warm-up)")
        print(f"{indent}{report.sampling_seconds:.3f} seconds (Sampling)")
        print(f"{indent}{total:.3f} seconds (Total)")
        print()
    if warnings:
        print(warnings)
