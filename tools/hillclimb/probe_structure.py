#!/usr/bin/env python3
"""Stroke-2 structural clone, mirror, and template-tier scanner.

Scans runtime/ and libs/veclift/ for:
  1. Overlapping switch statements on OP_* opcodes (parallel dispatch tables).
  2. Repeated helper/mirror function definitions across files.
  3. Explicit AOT-vs-JIT mirror guards (#ifdef / #if defined).
  4. High-instantiation C++ template families and .text size per family when
     given an unstripped library (reusing tools/binary_size.py).
  5. Source-LOC bloat targets: top files by non-comment LOC, recent net LOC
     growth vs --base-ref, narrow pattern matchers, and duplicated tiled loops
     or helper bodies.
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import subprocess
import sys
from typing import Any

TOOLS_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(TOOLS_DIR) not in sys.path:
  sys.path.insert(0, str(TOOLS_DIR))

import binary_size  # noqa: E402
from hillclimb.scorecard import (  # noqa: E402
    iter_source_files,
    mask_c_literals_lines,
    strip_c_comments_preserve_lines,
)

RE_SWITCH_TOKEN = re.compile(
    r"(?P<switch>\bswitch\s*\()|"
    r"(?P<case>\bcase\s+(?P<op>OP_[A-Z0-9_]+)\s*:)|"
    r"(?P<open>\{)|"
    r"(?P<close>\})"
)

RE_CASE_OP = re.compile(r"\bcase\s+(OP_[A-Z0-9_]+)\s*:")
RE_FUNC_DEF = re.compile(
    r"^[ \t]*(?:static\s+|inline\s+)?(?:[A-Za-z_][A-Za-z0-9_:<>,*& \t]+?)\s+"
    r"([a-z][A-Za-z0-9_]{5,})\s*\([^;{}]*\)\s*(?:const\s*)?(?:noexcept\s*)?\{\s*$",
    re.MULTILINE,
)
RE_ARCH_GUARD = re.compile(
    r"^\s*#\s*(?:ifdef|ifndef|if)\b[^\n]*"
    r"(?:STANLI_FGLM_NEON|__aarch64__|__ARM_NEON|__AVX2__|__AVX512__|"
    r"__SSE4_2__|__wasm_simd128__|STANLI_BLOCK_MATH)",
    re.MULTILINE,
)
RE_NARROW_MATCHER_NAME = re.compile(
    r"\b(?:inline_short_[a-z0-9_]+|lower_local_short_[a-z0-9_]+|"
    r"try_[a-z0-9_]+(?:_short|_fast|_special|_narrow|_dead|_k2)[a-z0-9_]*|"
    r"[a-z0-9_]+_(?:narrow|special_case|single_model|k2_fast|drop_chain)[a-z0-9_]*)\b"
)
RE_SMALL_LEN_GUARD = re.compile(
    r"\b(?:len|size|n|k|K|count|ndim)\s*(?:==|<=)\s*[1-8]\b"
)
RE_TILED_LOOP_HINT = re.compile(r"\b(?:for|while)\s*\(")
RE_NORM_IDENT = re.compile(r"\s+")
RE_TRIVIAL_LINE = re.compile(r"^[\{\}\(\)\[\];,\s]*(?:break;|continue;|return;|else)?[\{\}\s]*$")

REFLECTION_QUESTIONS = (
    "Pattern collapse: Are 2+ recent fast paths or matchers instances of one general abstraction?",
    "Layer unification: Are multiple wins coming from one tier (interp, block_math, JIT, or stanc3) lagging a canonical single-source table?",
    "Goodhart / metric drift: Is any axis creeping while another improves (e.g. +LOC hiding behind RSS, compile time, or modest speed wins)?",
    "Dead-end synthesis: What missing lower-layer primitive do recent ledger rejections point to?",
    "Next Stroke-2 mandate: Emit 2-4 concrete unification/compression tickets with target net-negative LOC budgets.",
)

SKIP_HELPER_NAMES = {
    "operator",
    "return",
    "switch",
    "default",
    "validate",
    "dispatch",
    "execute",
    "prepare",
    "compute",
    "evaluate",
}


def extract_opcode_switches(
    text: str,
    rel: str,
    min_ops: int = 5,
) -> list[dict[str, Any]]:
  """Extract switch blocks attributing each case OP_* to its owning switch."""
  lines = mask_c_literals_lines(text.splitlines())
  switches: list[dict[str, Any]] = []
  stack: list[dict[str, Any]] = []
  pending_switch_line: int | None = None
  depth = 0
  for idx, line in enumerate(lines):
    for m in RE_SWITCH_TOKEN.finditer(line):
      if m.group("switch"):
        pending_switch_line = idx + 1
      elif m.group("open"):
        depth += 1
        if pending_switch_line is not None:
          stack.append(
              {
                  "file": rel,
                  "line": pending_switch_line,
                  "open_depth": depth,
                  "ops": set(),
              }
          )
          pending_switch_line = None
      elif m.group("close"):
        while stack and stack[-1]["open_depth"] == depth:
          closed = stack.pop()
          if len(closed["ops"]) >= min_ops:
            switches.append(
                {
                    "file": closed["file"],
                    "line": closed["line"],
                    "op_count": len(closed["ops"]),
                    "ops": sorted(closed["ops"]),
                }
            )
        if depth > 0:
          depth -= 1
      elif m.group("case") and stack:
        stack[-1]["ops"].add(m.group("op"))
  switches.sort(key=lambda s: (s["file"], s["line"]))
  return switches


def find_overlapping_switches(
    switches: list[dict[str, Any]],
    min_jaccard: float = 0.5,
    min_shared: int = 5,
) -> list[dict[str, Any]]:
  pairs: list[dict[str, Any]] = []
  for idx in range(len(switches)):
    a = switches[idx]
    sa = set(a["ops"])
    for jdx in range(idx + 1, len(switches)):
      b = switches[jdx]
      sb = set(b["ops"])
      shared = sa & sb
      if len(shared) < min_shared:
        continue
      union = sa | sb
      jacc = len(shared) / len(union) if union else 0.0
      if jacc >= min_jaccard:
        pairs.append(
            {
                "a": f"{a['file']}:{a['line']}",
                "b": f"{b['file']}:{b['line']}",
                "shared_count": len(shared),
                "jaccard": round(jacc, 3),
                "sample_ops": sorted(shared)[:8],
            }
        )
  pairs.sort(key=lambda p: (p["jaccard"], p["shared_count"]), reverse=True)
  return pairs


def _strip_trailing_params(name: str) -> str:
  """Drop a trailing function parameter list while preserving (anonymous namespace)."""
  s = name.rstrip()
  # Strip optional trailing cv/ref qualifiers after ')'.
  m = re.match(r"^(.*\))(?:\s*(?:const|volatile|noexcept|&&?|override|final))*$", s)
  if not m:
    return s
  s = m.group(1)
  depth = 0
  for i in range(len(s) - 1, -1, -1):
    if s[i] == ")":
      depth += 1
    elif s[i] == "(":
      depth -= 1
      if depth == 0:
        # Preserve `(anonymous namespace)` if it is the entire parenthesized group.
        if s[i:] == "(anonymous namespace)":
          return name
        return s[:i].rstrip()
  return s


def normalize_template_family(name: str) -> str:
  """Collapse nested C++ template argument lists to '<*>'."""
  base = _strip_trailing_params(name)
  out: list[str] = []
  depth = 0
  for i, ch in enumerate(base):
    if ch == "<":
      # Ignore stream/shift operator names like operator<<.
      if i >= 8 and base[i - 8 : i] == "operator":
        out.append(ch)
        continue
      if depth == 0:
        out.append("<*>")
      depth += 1
    elif ch == ">" and depth > 0:
      depth -= 1
    elif depth == 0:
      out.append(ch)
  return "".join(out).strip()


def scan_template_families(
    rows: list[tuple[int, str]],
    top_n: int = 20,
) -> list[dict[str, Any]]:
  counts: collections.Counter[str] = collections.Counter()
  bytes_by_family: collections.Counter[str] = collections.Counter()
  for size, sym in rows:
    if "<" not in sym or ">" not in sym:
      continue
    fam = normalize_template_family(sym)
    counts[fam] += 1
    bytes_by_family[fam] += size
  ranked = sorted(
      bytes_by_family.items(),
      key=lambda kv: (kv[1], counts[kv[0]]),
      reverse=True,
  )
  return [
      {
          "family": fam,
          "instantiations": counts[fam],
          "bytes": size,
      }
      for fam, size in ranked[:top_n]
  ]


def _normalize_code_line(line: str) -> str:
  return RE_NORM_IDENT.sub(" ", line.strip())


def scan_narrow_matchers(code: str, rel: str) -> list[dict[str, Any]]:
  """Flag likely narrow/special-case pattern matchers for Stroke-2 audit."""
  hits: list[dict[str, Any]] = []
  seen: set[tuple[str, int]] = set()
  for m in RE_FUNC_DEF.finditer(code):
    name = m.group(1)
    line_no = code.count("\n", 0, m.start()) + 1
    if RE_NARROW_MATCHER_NAME.search(name):
      key = (name, line_no)
      if key not in seen:
        seen.add(key)
        hits.append(
            {
                "file": rel,
                "line": line_no,
                "name": name,
                "reason": "narrow_matcher_name",
            }
        )
      continue
    # Heuristic: function name hints at matching/inlining and body has both
    # small fixed-length checks and OP_* checks.
    if not any(tok in name for tok in ("inline_", "match_", "try_", "lower_", "fold_")):
      continue
    body_start = m.end()
    depth = 1
    pos = body_start
    n = len(code)
    while pos < n and depth > 0:
      ch = code[pos]
      if ch == "{":
        depth += 1
      elif ch == "}":
        depth -= 1
      pos += 1
    body = code[body_start:pos]
    small_hits = len(RE_SMALL_LEN_GUARD.findall(body))
    op_hits = len(re.findall(r"\bOP_[A-Z0-9_]+\b", body))
    if small_hits >= 2 and op_hits >= 2:
      key = (name, line_no)
      if key not in seen:
        seen.add(key)
        hits.append(
            {
                "file": rel,
                "line": line_no,
                "name": name,
                "reason": f"small_len_guards={small_hits},op_checks={op_hits}",
            }
        )
  return hits


def scan_duplicated_blocks(
    file_lines: list[tuple[str, list[str]]],
    *,
    min_window: int = 8,
    top_n: int = 20,
) -> list[dict[str, Any]]:
  """Find repeated normalized multi-line loop/helper windows across source files."""
  buckets: dict[tuple[str, ...], list[tuple[str, int, bool]]] = collections.defaultdict(list)
  for rel, raw_lines in file_lines:
    norm_entries: list[tuple[int, str]] = []
    for idx, line in enumerate(raw_lines, start=1):
      norm = _normalize_code_line(line)
      if not norm or RE_TRIVIAL_LINE.match(norm):
        continue
      norm_entries.append((idx, norm))
    if len(norm_entries) < min_window:
      continue
    for i in range(len(norm_entries) - min_window + 1):
      window = tuple(norm_entries[j][1] for j in range(i, i + min_window))
      has_loop = any(RE_TILED_LOOP_HINT.search(w) for w in window)
      buckets[window].append((rel, norm_entries[i][0], has_loop))

  seen_spans: list[tuple[str, int, str, int]] = []
  findings: list[dict[str, Any]] = []
  for window, occs in sorted(buckets.items(), key=lambda kv: (kv[1][0][0], kv[1][0][1])):
    if len(occs) < 2:
      continue
    first = occs[0]
    for other in occs[1:]:
      if first[0] == other[0] and abs(first[1] - other[1]) < min_window:
        continue
      if any(
          sa == first[0]
          and sb == other[0]
          and abs(sl - first[1]) < min_window
          and abs(ol - other[1]) < min_window
          for sa, sl, sb, ol in seen_spans
      ):
        continue
      seen_spans.append((first[0], first[1], other[0], other[1]))
      findings.append(
          {
              "a": f"{first[0]}:{first[1]}",
              "b": f"{other[0]}:{other[1]}",
              "lines": min_window,
              "has_loop": first[2] or other[2],
              "sample": window[0][:90],
          }
      )
  findings.sort(key=lambda f: (f["has_loop"], f["a"] != f["b"]), reverse=True)
  return findings[:top_n]


def scan_recent_loc_growth(
    repo: pathlib.Path,
    base_ref: str,
    *,
    subdirs: tuple[str, ...] = ("runtime", "libs/veclift"),
    top_n: int = 20,
) -> dict[str, Any] | None:
  """Measure net source LOC growth vs base_ref using git diff --numstat."""
  cmd = [
      "git",
      "-C",
      str(repo),
      "diff",
      "--numstat",
      base_ref,
      "--",
      *subdirs,
      ":(exclude)libs/veclift/tests/*",
      ":(exclude)runtime/tests/*",
  ]
  try:
    proc = subprocess.run(cmd, text=True, capture_output=True, check=False, timeout=30.0)
  except OSError:
    return None
  if proc.returncode != 0:
    return None
  total_add = 0
  total_del = 0
  files: list[dict[str, Any]] = []
  for line in proc.stdout.splitlines():
    parts = line.split("\t", 2)
    if len(parts) != 3 or parts[0] == "-" or parts[1] == "-":
      continue
    add = int(parts[0])
    delete = int(parts[1])
    total_add += add
    total_del += delete
    files.append(
        {
            "file": parts[2],
            "added": add,
            "deleted": delete,
            "net": add - delete,
        }
    )
  files.sort(key=lambda f: (f["net"], f["added"]), reverse=True)
  by_dir: dict[str, dict[str, int]] = {}
  for f in files:
    parts = pathlib.PurePosixPath(f["file"]).parts
    dkey = "/".join(parts[:2]) if len(parts) >= 2 else (parts[0] if parts else ".")
    slot = by_dir.setdefault(dkey, {"added": 0, "deleted": 0, "net": 0})
    slot["added"] += f["added"]
    slot["deleted"] += f["deleted"]
    slot["net"] += f["net"]
  net_loc_by_dir = [
      {"dir": d, **vals}
      for d, vals in sorted(by_dir.items(), key=lambda kv: kv[1]["net"], reverse=True)
  ]
  return {
      "base_ref": base_ref,
      "added": total_add,
      "deleted": total_del,
      "net": total_add - total_del,
      "net_loc_by_dir": net_loc_by_dir,
      "top_growing_files": files[:top_n],
  }


def _summarize_ledger_for_reflection(
    ledger_path: pathlib.Path,
    tail: int = 20,
) -> dict[str, Any]:
  """Load recent ledger entries into compact kept/rejected & trajectory lists."""
  if not ledger_path.is_file():
    return {
        "entries_total": 0,
        "recent_kept": [],
        "recent_rejected": [],
        "scorecard_trajectory": [],
    }
  rows: list[dict[str, Any]] = []
  for raw in ledger_path.read_text(encoding="utf-8", errors="replace").splitlines():
    line = raw.strip()
    if not line:
      continue
    try:
      obj = json.loads(line)
    except json.JSONDecodeError:
      continue
    if isinstance(obj, dict):
      rows.append(obj)
  recent = rows[-tail:] if tail > 0 else rows
  kept: list[dict[str, Any]] = []
  rejected: list[dict[str, Any]] = []
  trajectory: list[dict[str, Any]] = []
  for e in recent:
    status = str(e.get("outcome") or e.get("status") or e.get("verdict") or "").lower()
    deltas = e.get("deltas") if isinstance(e.get("deltas"), dict) else {}
    compact = {
        "id": e.get("id") or e.get("hypothesis") or e.get("candidate_sha") or "?",
        "verdict": e.get("verdict") or e.get("outcome") or e.get("status"),
        "reason": e.get("reason") or (",".join(e["reasons"]) if isinstance(e.get("reasons"), list) else ""),
        "text_bytes": deltas.get("text_bytes", e.get("text_bytes_delta")),
        "loc": deltas.get("runtime_plus_veclift_loc", deltas.get("loc_total", e.get("runtime_plus_veclift_loc_delta"))),
    }
    if status in {"keep", "kept", "compress", "layer_lower"}:
      kept.append(compact)
    elif status in {"reject", "rejected", "vetoed", "dead_end"}:
      rejected.append(compact)
    perf = deltas.get("performance") if isinstance(deltas.get("performance"), dict) else {}
    x64 = perf.get("x86_64") if isinstance(perf.get("x86_64"), dict) else {}
    arm = perf.get("arm64") if isinstance(perf.get("arm64"), dict) else {}
    ho = e.get("heldout") if isinstance(e.get("heldout"), dict) else {}
    trajectory.append(
        {
            "id": compact["id"],
            "verdict": compact["verdict"],
            "text_bytes": compact["text_bytes"],
            "loc": compact["loc"],
            "max_function_loc": deltas.get("max_function_loc"),
            "arm64_geomean_pct": arm.get("geomean_pct"),
            "x86_64_geomean_pct": x64.get("geomean_pct"),
            "heldout_geomean": ho.get("geomean", ho.get("geomean_pct")),
            "unity": deltas.get("unity"),
        }
    )
  return {
      "entries_total": len(rows),
      "recent_kept": kept,
      "recent_rejected": rejected,
      "scorecard_trajectory": trajectory,
  }


def build_reflection_packet(
    repo: pathlib.Path,
    *,
    base_ref: str | None = None,
    lib: pathlib.Path | None = None,
    ledger_path: pathlib.Path | None = None,
    ledger_tail: int = 20,
    min_switch_ops: int = 5,
    min_jaccard: float = 0.5,
    min_dup_window: int = 8,
    top_n: int = 10,
    loc_stroke2_threshold: int = 1000,
) -> dict[str, Any]:
  """Build a compact Architectural Reflection Packet for zoom-out review."""
  probe = probe_repo(
      repo,
      lib=lib,
      base_ref=base_ref,
      min_switch_ops=min_switch_ops,
      min_jaccard=min_jaccard,
      min_dup_window=min_dup_window,
      top_n=top_n,
  )
  bloat = probe["source_loc_bloat"]
  recent = bloat.get("recent_loc_growth")
  net_loc = int(recent["net"]) if isinstance(recent, dict) else 0
  ledger_summary = (
      _summarize_ledger_for_reflection(ledger_path, tail=ledger_tail)
      if ledger_path is not None
      else None
  )
  return {
      "kind": "reflection_packet",
      "base_ref": base_ref,
      "net_loc_delta": recent["net"] if isinstance(recent, dict) else None,
      "net_loc_by_dir": recent["net_loc_by_dir"] if isinstance(recent, dict) else [],
      "top_growing_files": recent["top_growing_files"] if isinstance(recent, dict) else [],
      "narrow_matchers": bloat["narrow_matchers"],
      "duplicated_blocks": bloat["duplicated_blocks"],
      "overlapping_switches": probe["overlapping_switches"],
      "template_families": probe["template_families"],
      "ledger_summary": ledger_summary,
      "forcing_questions": list(REFLECTION_QUESTIONS),
      "recommended_next_stroke": "stroke2" if net_loc >= loc_stroke2_threshold else "review",
  }


def format_reflection_markdown(packet: dict[str, Any]) -> str:
  """Render an Architectural Reflection Packet as concise Markdown."""
  lines = [
      "### Architectural Reflection Packet",
      f"- Base ref: `{packet.get('base_ref') or 'none'}`",
      f"- Recommended next stroke: **`{packet['recommended_next_stroke']}`**",
  ]
  if packet.get("net_loc_delta") is not None:
    lines.append(f"- Cumulative production net LOC delta: `{packet['net_loc_delta']:+}`")
  if packet.get("net_loc_by_dir"):
    lines.extend(["", "| Directory | Added | Deleted | Net |", "| --- | ---: | ---: | ---: |"])
    for d in packet["net_loc_by_dir"][:10]:
      lines.append(f"| `{d['dir']}` | +{d['added']} | -{d['deleted']} | `{d['net']:+}` |")
  if packet.get("top_growing_files"):
    lines.extend(["", "| Top growing file | Added | Deleted | Net |", "| --- | ---: | ---: | ---: |"])
    for f in packet["top_growing_files"][:10]:
      lines.append(f"| `{f['file']}` | +{f['added']} | -{f['deleted']} | `{f['net']:+}` |")
  if packet.get("narrow_matchers"):
    lines.extend(["", "| Narrow matcher | Location | Reason |", "| --- | --- | --- |"])
    for nm in packet["narrow_matchers"][:10]:
      lines.append(f"| `{nm['name']}` | `{nm['file']}:{nm['line']}` | `{nm['reason']}` |")
  if packet.get("duplicated_blocks"):
    lines.extend(["", "| Duplicate A | Duplicate B | Loop | Sample |", "| --- | --- | --- | --- |"])
    for db in packet["duplicated_blocks"][:10]:
      lines.append(
          f"| `{db['a']}` | `{db['b']}` | {'yes' if db['has_loop'] else 'no'} | `{db['sample'][:48]}` |"
      )
  if packet.get("overlapping_switches"):
    lines.extend(["", "| Switch A | Switch B | Shared | Jaccard |", "| --- | --- | ---: | ---: |"])
    for sw in packet["overlapping_switches"][:10]:
      lines.append(f"| `{sw['a']}` | `{sw['b']}` | {sw['shared_count']} | {sw['jaccard']:.2f} |")
  ls = packet.get("ledger_summary")
  if isinstance(ls, dict):
    lines.extend([
        "",
        f"- Ledger entries scanned: `{ls['entries_total']}` "
        f"(recent kept: `{len(ls['recent_kept'])}`, recent rejected: `{len(ls['recent_rejected'])}`)",
    ])
    if ls["recent_rejected"]:
      lines.extend(["", "Recent rejections:"])
      for r in ls["recent_rejected"][-8:]:
        lines.append(f"- `{r['id']}` (`{r['verdict']}`): {r['reason']}")
  lines.extend(["", "#### Five Architectural Forcing Questions"])
  for idx, q in enumerate(packet["forcing_questions"], start=1):
    lines.append(f"{idx}. {q}")
  return "\n".join(lines)


def scan_source_loc_bloat(
    repo: pathlib.Path,
    *,
    base_ref: str | None = None,
    min_dup_window: int = 8,
    top_n: int = 20,
) -> dict[str, Any]:
  """Scan runtime/ and libs/veclift/ for LOC bloat targets."""
  file_stats: list[dict[str, Any]] = []
  file_lines: list[tuple[str, list[str]]] = []
  narrow_matchers: list[dict[str, Any]] = []
  for path in iter_source_files(repo, ("runtime", "libs/veclift")):
    rel = path.relative_to(repo).as_posix()
    rel_parts = path.relative_to(repo).parts
    if "tests" in rel_parts:
      continue
    text = path.read_text(encoding="utf-8", errors="replace")
    code_lines = strip_c_comments_preserve_lines(text)
    code = "\n".join(code_lines)
    non_comment = sum(1 for ln in code_lines if ln.strip())
    raw_lines = text.count("\n") + (1 if text and not text.endswith("\n") else 0)
    bucket = rel.split("/", 1)[0]
    file_stats.append(
        {
            "file": rel,
            "loc": non_comment,
            "raw_lines": raw_lines,
            "bucket": bucket,
        }
    )
    masked = mask_c_literals_lines(code_lines)
    file_lines.append((rel, masked))
    narrow_matchers.extend(scan_narrow_matchers(code, rel))

  file_stats.sort(key=lambda f: f["loc"], reverse=True)
  total_loc = sum(f["loc"] for f in file_stats)
  recent = scan_recent_loc_growth(repo, base_ref, top_n=top_n) if base_ref else None
  dup_blocks = scan_duplicated_blocks(file_lines, min_window=min_dup_window, top_n=top_n)
  return {
      "total_non_comment_loc": total_loc,
      "file_count": len(file_stats),
      "top_files_by_loc": file_stats[:top_n],
      "recent_loc_growth": recent,
      "narrow_matchers": narrow_matchers[:top_n],
      "narrow_matcher_count": len(narrow_matchers),
      "duplicated_blocks": dup_blocks,
      "duplicated_block_count": len(dup_blocks),
  }


def probe_repo(
    repo: pathlib.Path,
    *,
    lib: pathlib.Path | None = None,
    base_ref: str | None = None,
    min_switch_ops: int = 5,
    min_jaccard: float = 0.5,
    min_dup_window: int = 8,
    top_n: int = 20,
) -> dict[str, Any]:
  switches: list[dict[str, Any]] = []
  helper_files: dict[str, set[str]] = collections.defaultdict(set)
  guard_sites: list[dict[str, Any]] = []

  for path in iter_source_files(repo, ("runtime", "libs/veclift")):
    rel = path.relative_to(repo).as_posix()
    rel_parts = path.relative_to(repo).parts
    if "tests" in rel_parts:
      continue
    text = path.read_text(encoding="utf-8", errors="replace")
    code = "\n".join(strip_c_comments_preserve_lines(text))
    switches.extend(extract_opcode_switches(code, rel, min_ops=min_switch_ops))
    for m in RE_FUNC_DEF.finditer(code):
      name = m.group(1)
      if name not in SKIP_HELPER_NAMES:
        helper_files[name].add(rel)
    for m in RE_ARCH_GUARD.finditer(text):
      line_no = text.count("\n", 0, m.start()) + 1
      guard_sites.append({"file": rel, "line": line_no, "directive": m.group(0).strip()})

  overlapping = find_overlapping_switches(switches, min_jaccard=min_jaccard)
  duplicate_helpers = [
      {"name": name, "files": sorted(files)}
      for name, files in sorted(helper_files.items())
      if len(files) >= 2
  ]
  duplicate_helpers.sort(key=lambda d: (len(d["files"]), d["name"]), reverse=True)

  template_families: list[dict[str, Any]] | None = None
  symbol_buckets: dict[str, int] | None = None
  if lib is not None and lib.is_file():
    rows = binary_size.symbol_sizes(lib)
    template_families = scan_template_families(rows, top_n=top_n)
    symbol_buckets = dict(binary_size.attribute(rows).most_common())

  bloat = scan_source_loc_bloat(
      repo,
      base_ref=base_ref,
      min_dup_window=min_dup_window,
      top_n=top_n,
  )

  return {
      "switch_count": len(switches),
      "overlapping_switches": overlapping[:top_n],
      "duplicate_helpers": duplicate_helpers[:top_n],
      "arch_mirror_guards": guard_sites[:top_n],
      "arch_mirror_guard_count": len(guard_sites),
      "template_families": template_families,
      "symbol_buckets": symbol_buckets,
      "source_loc_bloat": bloat,
  }


def format_markdown(report: dict[str, Any]) -> str:
  lines = [
      "### Structural clone & tier-collapse probe",
      f"- Opcode switches scanned: `{report['switch_count']}`",
      f"- Overlapping switch pairs: `{len(report['overlapping_switches'])}`",
      f"- Duplicate helper names across files: `{len(report['duplicate_helpers'])}`",
      f"- Arch/mirror `#if` guard sites: `{report['arch_mirror_guard_count']}`",
  ]
  bloat = report.get("source_loc_bloat")
  if isinstance(bloat, dict):
    lines.append(
        f"- Scanned `runtime/` + `libs/veclift/` non-comment LOC: "
        f"`{bloat['total_non_comment_loc']:,}` across `{bloat['file_count']}` files"
    )
    lines.append(f"- Narrow pattern matchers flagged: `{bloat['narrow_matcher_count']}`")
    lines.append(f"- Duplicated loop/helper blocks flagged: `{bloat['duplicated_block_count']}`")
    recent = bloat.get("recent_loc_growth")
    if isinstance(recent, dict):
      lines.append(
          f"- Net LOC growth vs `{recent['base_ref']}`: `{recent['net']:+}` "
          f"(`+{recent['added']}` / `-{recent['deleted']}`)"
      )
      if recent["top_growing_files"]:
        lines.extend(["", "| Growing file | Added | Deleted | Net |", "| --- | ---: | ---: | ---: |"])
        for g in recent["top_growing_files"][:10]:
          lines.append(f"| `{g['file']}` | +{g['added']} | -{g['deleted']} | `{g['net']:+}` |")
    if bloat["top_files_by_loc"]:
      lines.extend(["", "| Largest file | LOC | Raw lines |", "| --- | ---: | ---: |"])
      for f in bloat["top_files_by_loc"][:10]:
        lines.append(f"| `{f['file']}` | {f['loc']:,} | {f['raw_lines']:,} |")
    if bloat["narrow_matchers"]:
      lines.extend(["", "| Narrow matcher | Location | Reason |", "| --- | --- | --- |"])
      for nm in bloat["narrow_matchers"][:10]:
        lines.append(f"| `{nm['name']}` | `{nm['file']}:{nm['line']}` | `{nm['reason']}` |")
    if bloat["duplicated_blocks"]:
      lines.extend(["", "| Duplicate A | Duplicate B | Loop | Sample |", "| --- | --- | --- | --- |"])
      for db in bloat["duplicated_blocks"][:10]:
        lines.append(
            f"| `{db['a']}` | `{db['b']}` | {'yes' if db['has_loop'] else 'no'} | `{db['sample'][:48]}` |"
        )
  if report["overlapping_switches"]:
    lines.extend(["", "| Switch A | Switch B | Shared | Jaccard |", "| --- | --- | ---: | ---: |"])
    for p in report["overlapping_switches"][:10]:
      lines.append(f"| `{p['a']}` | `{p['b']}` | {p['shared_count']} | {p['jaccard']:.2f} |")
  if report["template_families"]:
    lines.extend(["", "| Template family | Insts | Bytes |", "| --- | ---: | ---: |"])
    for tf in report["template_families"][:10]:
      lines.append(f"| `{tf['family'][:70]}` | {tf['instantiations']} | {tf['bytes']:,} |")
  return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--repo", type=pathlib.Path, default=pathlib.Path("."))
  ap.add_argument("--lib", type=pathlib.Path, default=None)
  ap.add_argument("--base-ref", default=None, help="Git ref for recent net LOC growth diff.")
  ap.add_argument("--min-switch-ops", type=int, default=5)
  ap.add_argument("--min-jaccard", type=float, default=0.5)
  ap.add_argument("--min-dup-window", type=int, default=8)
  ap.add_argument("--top", type=int, default=20)
  ap.add_argument(
      "--reflect-packet",
      action="store_true",
      help="Emit a compact Architectural Reflection Packet for zoom-out review.",
  )
  ap.add_argument("--ledger", type=pathlib.Path, default=None, help="Optional ledger.jsonl for --reflect-packet.")
  ap.add_argument("--ledger-tail", type=int, default=20)
  ap.add_argument("--markdown", action="store_true")
  ap.add_argument("-o", "--output", type=pathlib.Path, default=None)
  args = ap.parse_args(argv)

  if args.reflect_packet:
    packet = build_reflection_packet(
        args.repo.resolve(),
        base_ref=args.base_ref,
        lib=args.lib.resolve() if args.lib else None,
        ledger_path=args.ledger.resolve() if args.ledger else None,
        ledger_tail=args.ledger_tail,
        min_switch_ops=args.min_switch_ops,
        min_jaccard=args.min_jaccard,
        min_dup_window=args.min_dup_window,
        top_n=args.top,
    )
    text = (
        format_reflection_markdown(packet) + "\n"
        if args.markdown
        else json.dumps(packet, indent=2, sort_keys=True) + "\n"
    )
  else:
    report = probe_repo(
        args.repo.resolve(),
        lib=args.lib.resolve() if args.lib else None,
        base_ref=args.base_ref,
        min_switch_ops=args.min_switch_ops,
        min_jaccard=args.min_jaccard,
        min_dup_window=args.min_dup_window,
        top_n=args.top,
    )
    text = (
        format_markdown(report) + "\n"
        if args.markdown
        else json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
  if args.output:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
  else:
    sys.stdout.write(text)
  return 0


if __name__ == "__main__":
  sys.exit(main())
