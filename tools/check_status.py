"""What stanli_check reports: its --status-json file, its stdout protocol,
and the evaluation points it shares with tools/ref_driver.cpp.

The status file stanli_check --status-json PATH writes.

One JSON record per line, flushed as written, so a run that crashed keeps
the records it finished:

  {"record": "compile", "ok": false, "stage": "stanc" | "data" | "model",
   "error": KIND, "message": str}
  {"record": "compile", "ok": true, "has_propto": bool,
   "interpreter_fallbacks": [str, ...],
   "write_array": {"section": "none"}
                | {"section": "graph" | "interpreted", "columns": int,
                   "truncated": null | str}}
  {"record": "point", "point": int, "ok": bool,
   "error": KIND, "message": str,            only when ok is false
   "write_array": {"ok": true, "columns": int, "values": int,
                   "nonfinite": int}
                | {"ok": false, "error": KIND, "message": str}}

A point record has no write_array entry when the model has no section or
no columns. KIND is the C++ type of the exception: compile_error (stanli
cannot lower the model), mir_error (stanli cannot read the MIR), or the
Stan Math classes domain_error, out_of_range, invalid_argument and
runtime_error. A size or index error the compiler finds before evaluation
reports the class Stan Math would throw. "truncated" names what the
write_array graph could not express, or is null when it expresses the
whole section.

The stdout protocol, which tools/ref_driver.cpp and tools/wasm_check.cjs
print too:

  OK <lp> <g0> <g1> ...      evaluation returned values (maybe nonfinite)
  EVAL_FAIL <what>           evaluation threw
  COMPILE_FAIL <what>        stanli could not compile the model
  DATA_FAIL <what>           ref_driver: the model constructor threw
  WANAMES <n0,n1,...>        write_array columns, or WANAMES FAIL <what>
  WAVALS <v0> <v1> ...       their values, or WAVALS FAIL
  POINT <k>                  with --points: starts the lines of point k

A model's print statements land on the same stdout, so each reader below
takes care that a printed line cannot pass for a protocol line. The
readers differ on purpose, and each documents what it does.
"""
from __future__ import annotations

import dataclasses
import json
import pathlib
import re


@dataclasses.dataclass
class CheckStatus:
    compile: dict | None = None
    points: dict = dataclasses.field(default_factory=dict)
    # A line of the file did not decode as a record: the run died while it
    # wrote one. The records before it are kept.
    torn: bool = False

    @property
    def interpreted(self):
        """Does any part of the model run through the MIR interpreter?"""
        c = self.compile or {}
        return bool(c.get("interpreter_fallbacks")) or (
            c.get("write_array", {}).get("section") == "interpreted")

    @property
    def has_propto(self):
        """Does the model MIR contain any propto (~ / _lupdf / _lupmf) call?"""
        return bool((self.compile or {}).get("has_propto", False))

    def write_array(self):
        return (self.compile or {}).get("write_array", {"section": "none"})


def read(path):
    """The records in `path`; empty when the run wrote none.

    Each line is decoded on its own and split only at a newline byte, so a
    U+2028 inside a message stays inside its record. A run that died while
    writing a record leaves it torn, perhaps in the middle of a UTF-8
    character. The first line that does not decode as a record sets `torn`
    and ends the reading; the records before it are kept.
    """
    status = CheckStatus()
    path = pathlib.Path(path)
    if not path.exists():
        return status
    for line in path.read_bytes().split(b"\n"):
        if not line.strip():
            continue
        try:
            record = json.loads(line.decode("utf-8"))
        except ValueError:  # UnicodeDecodeError and JSONDecodeError
            status.torn = True
            break
        if record["record"] == "compile":
            status.compile = record
        else:
            status.points[record["point"]] = record
    return status


# Failures that mean stanli lacks something, as opposed to Stan Math
# rejecting the model's values.
UNSUPPORTED = frozenset({"compile_error", "mir_error"})


# --- evaluation points --------------------------------------------------------

def _mix(i):
    """The splitmix64 hash of index i, as a double in [0, 1)."""
    m = (1 << 64) - 1
    z = (i + 0x9E3779B97F4A7C15) & m
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & m
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & m
    z ^= z >> 31
    return float(z >> 11) * 2.0 ** -53


def eval_point(i, variant):
    """Coordinate i of evaluation point `variant`, as eval_point in
    tools/check_protocol.hpp computes it: 0 to 2 are the points with
    recorded CmdStan references, 3 and 4 are stanli_check's extra points."""
    if variant == 1:
        return 0.02 * float((i % 5) - 2)
    if variant == 2:
        return 0.0
    if variant in (3, 4):
        u = _mix(i)
        return -1.5 + 3.0 * u if variant == 3 else 0.1 + 0.8 * u
    return 0.1 + 0.05 * float(i % 7) - 0.15 * float(i % 3)


# --- the stdout protocol ------------------------------------------------------

STATUS_KINDS = ("OK", "COMPILE_FAIL", "EVAL_FAIL", "DATA_FAIL")


def lines(out, keepends=False):
    """The lines of `out`, split only at "\n". str.splitlines also splits
    at U+2028 and other Unicode line breaks, which a model's message can
    hold and stanli_check prints as they are; a reader that split there
    would take the rest of a message for a line of its own. Without
    keepends a trailing "\r" is dropped."""
    parts = out.split("\n")
    if keepends:
        return [part + "\n" for part in parts[:-1]] + (
            [parts[-1]] if parts[-1] else [])
    if not parts[-1]:
        parts.pop()
    return [part.removesuffix("\r") for part in parts]


def point_header(line):
    """k when `line` reads as `POINT k`, else None. Surrounding spaces are
    allowed. split_points is stricter."""
    head, _, tail = line.partition(" ")
    if head == "POINT" and tail.strip().isdigit():
        return int(tail)
    return None


def one_line(s):
    """`s` as one line, the way one_line in tools/check_protocol.hpp prints
    an error under --points: trailing newlines and spaces dropped, and each
    inner line break replaced by " | "."""
    s = s.rstrip("\r\n ")
    return re.sub(r"\r\n|\n|\r", " | ", s)


def parse_status(out):
    """Fields of the final machine-readable result line, or [].

    stanli_check and ref_driver both print it after any Stan print output,
    and a user `print("OK ...")` must not shadow it, so read backwards.
    """
    for line in reversed(lines(out)):
        fields = line.split()
        if fields and fields[0] in STATUS_KINDS:
            return fields
    return []


def parse_wa(out):
    """(names_csv, value_strings) from WANAMES/WAVALS lines, or None."""
    names, vals = None, None
    for line in lines(out):
        if line.startswith("WANAMES "):
            names = line[8:]
        elif line.startswith("WAVALS"):
            vals = line[6:].split()
    if names is None or vals is None or names.startswith("FAIL"):
        return None
    if vals and vals[0] == "FAIL":
        return None
    return (names, vals)


def accepted(fields):
    """Did this engine accept the point, per its own way of saying no?
    `fields` is what parse_status returns.

    The two spell a rejection differently. stanli_check prints EVAL_FAIL
    and no OK line when evaluation threw, and prints the values when it
    did not, so a point it cannot evaluate also arrives as OK with a row
    of nan. CmdStan's log_prob hands back that same row and only throws
    later, out of write_array, so ref_driver prints OK first. A
    unit_vector at the origin is one; s2_invgaussian is another, since
    its inverse-square link takes inv_sqrt of a linear predictor that no
    evaluation point keeps positive. Reading the all-nan row as a value
    would record a reference no engine can be held to.
    """
    if not fields or fields[0] != "OK":
        return False
    values = [float(x) for x in fields[1:]]
    return not (values and all(v != v for v in values))


_POINT_HEADER = re.compile(r"POINT (\d+)")


def split_points(out):
    """Split `--points` output of stanli_check or ref_driver per point.

    Returns {point: text} in the order the points ran, where text is
    exactly what `--point k` would have printed after the prelude (see
    prelude). A failure that precedes every point (COMPILE_FAIL, DATA_FAIL)
    leaves the result empty; read it with parse_status on the whole output.
    Only an exact `POINT k` line opens a block, and only for a point not
    seen yet. So a model print
    that repeats the header of a point already seen stays inside the
    current block. A print of `POINT k` for a point not seen yet still
    opens a new block; the parser cannot tell that line from a real
    header.
    """
    blocks, current = {}, None
    for line in lines(out, keepends=True):
        m = _POINT_HEADER.fullmatch(line.rstrip("\r\n"))
        if m and (current is None or int(m.group(1)) not in blocks):
            current = int(m.group(1))
            blocks[current] = ""
        elif current is not None:
            blocks[current] += line
    return blocks


def strict_points(out, points):
    """{point: text} like split_points, or None when the framing of
    `--points` output is in any doubt.

    A model print can read as `POINT k` or as a result line, and
    split_points cannot tell it from the real one. This trusts the output
    only when every line that reads as `POINT k` is a header for one of
    `points`, in that order and once each, and each block ends with its
    result line (OK or EVAL_FAIL), which stanli_check prints last. The
    caller still has to check each result against the point's status
    record.
    """
    headers = [int(m.group(1)) for m in
               (_POINT_HEADER.fullmatch(line.rstrip("\r\n"))
                for line in lines(out)) if m]
    if headers != list(points):
        return None
    blocks = split_points(out)
    for text in blocks.values():
        last = lines(text)[-1:]
        if not last or last[0].split()[:1] not in (["OK"], ["EVAL_FAIL"]):
            return None
    return blocks


def prelude(out):
    """What `--points` output prints before its first `POINT k` line: the
    model's transformed data print output, which a `--point k` run prints
    ahead of its result. split_points leaves it out of every block."""
    split = lines(out, keepends=True)
    for i, line in enumerate(split):
        if _POINT_HEADER.fullmatch(line.rstrip("\r\n")):
            return "".join(split[:i])
    return out


def point_results(out):
    """{point: result fields} for `--points` output; see parse_status."""
    return {k: parse_status(text) for k, text in split_points(out).items()}


def parse_sections(text):
    """{'pre': status, 'points': {k: {'status', 'wa'}}} from --points output.

    A status is (kind, payload). For OK the payload is the value strings,
    otherwise the message. 'wa' is ('ok', names, values), ('threw', msg) or
    None. The last status line of a section wins, so a Stan print earlier
    in the section cannot shadow it.
    """
    sections = {"pre": {"status": None, "wa": None}}
    order, current = [], "pre"
    names = None
    for line in lines(text):
        head, _, tail = line.partition(" ")
        k = point_header(line)
        if k is not None:
            current = k
            sections[current] = {"status": None, "wa": None}
            order.append(current)
            names = None
        elif head in STATUS_KINDS:
            sections[current]["status"] = (
                head, tail.split() if head == "OK" else tail.strip())
        elif head == "WANAMES":
            if tail.startswith("FAIL"):
                sections[current]["wa"] = ("threw", tail[4:].strip())
                names = None
            else:
                names = tail.split(",") if tail else []
        elif head == "WAVALS" and names is not None:
            values = tail.split()
            sections[current]["wa"] = ("ok", names, values)
        elif line == "WANAMES":
            names = []
        elif line == "WAVALS" and names is not None:
            sections[current]["wa"] = ("ok", names, [])
    return {"pre": sections["pre"]["status"],
            "points": {k: sections[k] for k in order}}


def parse_points_strict(stdout, expected_points):
    """({point: (kind, values, message)}, error or None) from
    `stanli_check --points` output, for a caller that wants any surprise
    reported rather than read past: a malformed POINT line, a result
    outside a POINT block, two results for one point, a missing or an
    unexpected point. Only OK and EVAL_FAIL lines count as results. With
    exactly one expected point, a result needs no POINT line."""
    parsed = {}
    cur_pt = None
    for raw in lines(stdout):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("POINT "):
            toks = line.split()
            if len(toks) != 2 or not toks[1].lstrip("-").isdigit():
                return parsed, f"malformed POINT line: {line!r}"
            cur_pt = int(toks[1])
            continue
        if line.startswith("OK "):
            pt_key = cur_pt if cur_pt is not None else (
                expected_points[0] if len(expected_points) == 1 else None)
            if pt_key is None:
                return parsed, ("OK line without preceding POINT header: "
                                f"{line!r}")
            if pt_key in parsed:
                return parsed, f"duplicate result for point {pt_key}"
            try:
                vals = [float(tok) for tok in line.split()[1:]]
            except ValueError as exc:
                return parsed, (f"non-numeric OK line for point {pt_key}: "
                                f"{exc}")
            parsed[pt_key] = ("OK", vals, "")
        elif line.startswith("EVAL_FAIL"):
            pt_key = cur_pt if cur_pt is not None else (
                expected_points[0] if len(expected_points) == 1 else None)
            if pt_key is None:
                return parsed, ("EVAL_FAIL without preceding POINT header: "
                                f"{line!r}")
            if pt_key in parsed:
                return parsed, f"duplicate result for point {pt_key}"
            parsed[pt_key] = ("EVAL_FAIL", [], line[len("EVAL_FAIL"):].strip())
    missing = [p for p in expected_points if p not in parsed]
    if missing:
        return parsed, (f"missing evaluation rows for points {missing} "
                        f"(stdout={stdout.strip()[:200]!r})")
    extra = [p for p in parsed if p not in expected_points]
    if extra:
        return parsed, f"unexpected point rows {extra}"
    return parsed, None
