"""Persistent client for `stanli_check --batch` JSONL worker processes.

Requests and responses are one compact UTF-8 JSON object per line over pipes.
On timeout, EOF, protocol desync, or worker exit, the worker is terminated and
reaped so the next request starts cleanly on a fresh process, and the caller
attributes the failure to the exact model that was in flight.
"""
from __future__ import annotations

import collections
import json
import queue
import subprocess
import threading

import check_status


def status_from_text(raw):
    """Parse JSONL status text into a check_status.CheckStatus.

    Mirrors check_status.read(): each line is decoded independently and the
    first malformed line sets `torn` while keeping earlier records.
    """
    status = check_status.CheckStatus()
    if not raw:
        return status
    data = raw.encode("utf-8", errors="replace") if isinstance(raw, str) else raw
    for line in data.split(b"\n"):
        if not line.strip():
            continue
        try:
            record = json.loads(line.decode("utf-8"))
        except ValueError:
            status.torn = True
            break
        if not isinstance(record, dict) or "record" not in record:
            status.torn = True
            break
        if record["record"] == "compile":
            status.compile = record
        elif record["record"] == "point" and "point" in record:
            status.points[record["point"]] = record
        else:
            status.torn = True
            break
    return status


def _reader_loop(stream, out_queue):
    try:
        while True:
            line = stream.readline()
            if not line:
                out_queue.put((None, "eof"))
                return
            out_queue.put((line, None))
    except Exception as exc:  # pragma: no cover - defensive pipe teardown
        out_queue.put((None, f"read error: {exc}"))


def _drain_stderr(stream, tail):
    try:
        while True:
            chunk = stream.read(4096)
            if not chunk:
                return
            tail.append(chunk)
    except Exception:  # pragma: no cover - defensive pipe teardown
        return


class BatchWorker:
    """Single-request-at-a-time client for one `stanli_check --batch` process."""

    def __init__(self, argv, env=None, cwd=None):
        self.argv = [str(a) for a in argv]
        self.env = env
        self.cwd = str(cwd) if cwd is not None else None
        self._proc = None
        self._queue = None
        self._stderr_tail = None
        self._reader = None
        self._err_thread = None
        self._next_id = 0

    def _start(self):
        if self._proc is not None and self._proc.poll() is None:
            return
        self.close()
        self._queue = queue.Queue()
        self._stderr_tail = collections.deque(maxlen=4)
        self._proc = subprocess.Popen(
            self.argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=-1,
            env=self.env,
            cwd=self.cwd,
        )
        self._reader = threading.Thread(
            target=_reader_loop, args=(self._proc.stdout, self._queue),
            daemon=True,
        )
        self._err_thread = threading.Thread(
            target=_drain_stderr, args=(self._proc.stderr, self._stderr_tail),
            daemon=True,
        )
        self._reader.start()
        self._err_thread.start()

    def _stderr_summary(self):
        if not self._stderr_tail:
            return ""
        raw = b"".join(self._stderr_tail)
        return raw.decode("utf-8", errors="replace").strip()

    def close(self):
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        if self._reader is not None:
            self._reader.join(timeout=0.5)
            self._reader = None
        if self._err_thread is not None:
            self._err_thread.join(timeout=0.5)
            self._err_thread = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def request(self, payload, timeout=None):
        """Send one JSON object and return (response_dict, error_kind, detail).

        On success: (resp, None, "").
        On timeout: (None, "timeout", "..."). Worker is closed for restart.
        On crash / EOF / protocol error: (None, "crash", "..."). Worker is
        closed for restart.
        """
        self._next_id += 1
        req_id = f"{self._next_id}:{payload.get('id', '')}"
        msg = dict(payload)
        msg["id"] = req_id
        encoded = (json.dumps(msg, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            self._start()
        except OSError as exc:
            return None, "crash", f"failed to start batch worker: {exc}"
        try:
            self._proc.stdin.write(encoded)
            self._proc.stdin.flush()
        except OSError as exc:
            err = self._stderr_summary()
            self.close()
            detail = f"batch worker write failed: {exc}"
            if err:
                detail = f"{detail}; stderr: {err[-240:]}"
            return None, "crash", detail
        try:
            line, read_err = self._queue.get(timeout=timeout)
        except queue.Empty:
            self.close()
            return None, "timeout", "batch worker timed out"
        if line is None:
            rc = None
            try:
                rc = self._proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                rc = None
            err = self._stderr_summary()
            self.close()
            detail = f"batch worker exited unexpectedly ({read_err}, rc={rc})"
            if err:
                detail = f"{detail}; stderr: {err[-240:]}"
            return None, "crash", detail
        try:
            resp = json.loads(line.decode("utf-8", errors="replace"))
        except ValueError as exc:
            err = self._stderr_summary()
            self.close()
            detail = f"batch worker emitted invalid JSON: {exc}"
            if err:
                detail = f"{detail}; stderr: {err[-240:]}"
            return None, "crash", detail
        if not isinstance(resp, dict) or resp.get("id") != req_id:
            self.close()
            return None, "crash", "batch worker response id mismatch"
        if "error" in resp:
            return None, "crash", str(resp["error"])
        return resp, None, ""
