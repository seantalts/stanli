#!/usr/bin/env python3
"""Stroke-2 structural clone, mirror, and template-tier scanner.

Scans runtime/ and libs/veclift/ for:
  1. Overlapping switch statements on OP_* opcodes (parallel dispatch tables).
  2. Repeated helper/mirror function definitions across files.
  3. Explicit AOT-vs-JIT mirror guards (#ifdef / #if defined).
  4. High-instantiation C++ template families and .text size per family when
     given an unstripped library (reusing tools/binary_size.py).
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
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


def probe_repo(
    repo: pathlib.Path,
    *,
    lib: pathlib.Path | None = None,
    min_switch_ops: int = 5,
    min_jaccard: float = 0.5,
    top_n: int = 20,
) -> dict[str, Any]:
  switches: list[dict[str, Any]] = []
  helper_files: dict[str, set[str]] = collections.defaultdict(set)
  guard_sites: list[dict[str, Any]] = []

  for path in iter_source_files(repo, ("runtime", "libs/veclift")):
    rel = path.relative_to(repo).as_posix()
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

  return {
      "switch_count": len(switches),
      "overlapping_switches": overlapping[:top_n],
      "duplicate_helpers": duplicate_helpers[:top_n],
      "arch_mirror_guards": guard_sites[:top_n],
      "arch_mirror_guard_count": len(guard_sites),
      "template_families": template_families,
      "symbol_buckets": symbol_buckets,
  }


def format_markdown(report: dict[str, Any]) -> str:
  lines = [
      "### Structural clone & tier-collapse probe",
      f"- Opcode switches scanned: `{report['switch_count']}`",
      f"- Overlapping switch pairs: `{len(report['overlapping_switches'])}`",
      f"- Duplicate helper names across files: `{len(report['duplicate_helpers'])}`",
      f"- Arch/mirror `#if` guard sites: `{report['arch_mirror_guard_count']}`",
  ]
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
  ap.add_argument("--min-switch-ops", type=int, default=5)
  ap.add_argument("--min-jaccard", type=float, default=0.5)
  ap.add_argument("--top", type=int, default=20)
  ap.add_argument("--markdown", action="store_true")
  ap.add_argument("-o", "--output", type=pathlib.Path, default=None)
  args = ap.parse_args(argv)

  report = probe_repo(
      args.repo.resolve(),
      lib=args.lib.resolve() if args.lib else None,
      min_switch_ops=args.min_switch_ops,
      min_jaccard=args.min_jaccard,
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
