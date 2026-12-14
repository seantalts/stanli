#!/usr/bin/env python3
"""Generate checked-in C++ and Rust IR schema files from tools/ir_schema/ops.py.

Usage:
    python3 tools/ir_schema/gen_ir.py          # write generated files
    python3 tools/ir_schema/gen_ir.py --check  # fail if checked-in files drift
"""

import argparse
import difflib
import pathlib
import sys

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

import ops  # noqa: E402

CPP_OUT = REPO / "runtime" / "include" / "stanli" / "stanlir_ops_gen.hpp"
RS_OUT = REPO / "rust" / "stanli_jit" / "src" / "slr1_gen.rs"


def _fmt_mask(names, mapping, empty_lit):
  if not names:
    return empty_lit
  return " | ".join(mapping[n] for n in names)


def _fmt_cpp_enum(enum_name, items, include_count=True):
  lines = [f"enum class {enum_name} : uint16_t {{"]
  for item in items:
    lines.append(f"  {item[1]} = {item[0]},")
  if include_count:
    lines.append("  Count_,")
  lines.append("};")
  return "\n".join(lines)


def _fmt_cpp_name_fn(fn_name, enum_name, items):
  lines = [
      f"inline constexpr const char* {fn_name}({enum_name} v) {{",
      "  switch (v) {",
  ]
  for item in items:
    lines.append(f"    case {enum_name}::{item[1]}:")
    lines.append(f'      return "{item[1]}";')
  lines.append(f"    case {enum_name}::Count_:")
  lines.append("      break;")
  lines.append("  }")
  lines.append('  return "?";')
  lines.append("}")
  return "\n".join(lines)


def _fmt_u32_expr(v):
  if v == 0:
    return "0"
  if v & (v - 1) == 0 and v >= 8:
    return f"1u << {v.bit_length() - 1}"
  return str(v)


def _fmt_u8_expr(v):
  if v == 0:
    return "0"
  if v & (v - 1) == 0:
    return f"1u << {v.bit_length() - 1}"
  return str(v)


_READ_BITS = (("a", "kReadsA"), ("b", "kReadsB"), ("y", "kReadsY"),
              ("c", "kReadsC"))


def _cpp_reads(reads):
  names = [c for r, c in _READ_BITS if r in reads]
  if not names:
    return "0"
  if len(names) == 1:
    return names[0]
  return "static_cast<uint8_t>(" + " | ".join(names) + ")"


def _fmt_cpp_switch(sig, enum_name, items, value, count_val, default_val):
  """A constexpr switch over a sub-op enum with one case per line, grouped
  by the value that `value(item)` gives, in first-seen order. Count_ gives
  count_val and a value outside the enum gives default_val."""
  groups = {}
  for item in items:
    groups.setdefault(value(item), []).append(item[1])
  groups.setdefault(count_val, []).append("Count_")
  lines = [f"inline constexpr {sig} {{", "  switch (op) {"]
  for val, names in groups.items():
    for n in names:
      lines.append(f"    case {enum_name}::{n}:")
    lines.append(f"      return {val};")
  lines.extend(["  }", f"  return {default_val};", "}"])
  return "\n".join(lines)


def _cpp_bool(b):
  return "true" if b else "false"


def gen_cpp_ad() -> str:
  """What each sub-op's reverse-mode rule reads and writes (SubOp)."""
  rule_mode = {"UnaryRule": ("UnaryOp", "unary_rule_overwrites"),
               "BinaryRule": ("BinaryOp", "binary_rule_overwrites")}
  parts = [
      "// The primal values that a pullback reads: bit 0 the first operand (x or",
      "// a), bit 1 the second (b), bit 2 the result, bit 3 a third operand (c).",
      "inline constexpr uint8_t kReadsA = 1, kReadsB = 2, kReadsY = 4, kReadsC = 8;",
      _fmt_cpp_switch("uint8_t unary_reads(UnaryOp op)", "UnaryOp", ops.UNARY_OPS,
                      lambda u: _cpp_reads(u.reads), "0", "kReadsA"),
      _fmt_cpp_switch("bool unary_has_pullback(UnaryOp op)", "UnaryOp",
                      ops.UNARY_OPS, lambda u: _cpp_bool(u.pullback), "false",
                      "true"),
      _fmt_cpp_switch("uint8_t binary_reads(BinaryOp op)", "BinaryOp",
                      ops.BINARY_OPS, lambda b: _cpp_reads(b.reads), "0",
                      _cpp_reads("aby")),
      _fmt_cpp_switch("bool binary_has_pullback(BinaryOp op)", "BinaryOp",
                      ops.BINARY_OPS, lambda b: _cpp_bool(b.pullback), "false",
                      "false"),
      _fmt_cpp_switch("uint8_t ternary_reads(TernaryOp op)", "TernaryOp",
                      ops.TERNARY_OPS, lambda t: _cpp_reads(t.reads),
                      _cpp_reads("abc"), _cpp_reads("abc")),
      _fmt_cpp_switch("uint8_t reduce_reads(ReduceOp op)", "ReduceOp",
                      ops.REDUCE_OPS, lambda r: _cpp_reads(r.reads),
                      _cpp_reads("ay"), _cpp_reads("ay")),
      "// Whether a UnaryRule or BinaryRule AdjAccum may store its result in",
      "// full (kAdjOverwrite): the rule has a pullback that writes every",
      "// active operand's cell.",
      _fmt_cpp_switch("bool unary_rule_overwrites(UnaryOp op)", "UnaryOp",
                      ops.UNARY_OPS,
                      lambda u: _cpp_bool(u.pullback and u.writes_all),
                      "false", "true"),
      _fmt_cpp_switch("bool binary_rule_overwrites(BinaryOp op)", "BinaryOp",
                      ops.BINARY_OPS,
                      lambda b: _cpp_bool(b.pullback and b.writes_all),
                      "false", "false"),
      "// Whether an AdjAccum in `mode`, with the op's aux, may store its",
      "// result in full (kAdjOverwrite) instead of adding it.",
      "inline constexpr bool adj_supports_overwrite(AdjMode mode, uint32_t aux) {",
      "  switch (mode) {",
  ]
  groups = {"true": [], "false": []}
  rules = []
  for m in ops.ADJ_MODES:
    if m.overwrite == "rule":
      rules.append(m.name)
    else:
      groups[_cpp_bool(m.overwrite == "always")].append(m.name)
  groups["false"].append("Count_")
  for name in rules:
    enum, fn = rule_mode[name]
    parts.append(f"    case AdjMode::{name}:")
    parts.append(f"      return {fn}(static_cast<{enum}>(aux & 0xFFFFu));")
  for val in ("true", "false"):
    for name in groups[val]:
      parts.append(f"    case AdjMode::{name}:")
    parts.append(f"      return {val};")
  parts.extend(["  }", "  return false;", "}"])
  return "\n".join(parts)


def gen_cpp() -> str:
  stage_cpp = {s[0]: s[1] for s in ops.STAGES}
  trait_cpp = {t[0]: t[1] for t in ops.TRAITS}

  parts = [
      "// Generated by tools/ir_schema/gen_ir.py from tools/ir_schema/ops.py.",
      "// Do not edit by hand; run `python3 tools/ir_schema/gen_ir.py`.",
      "#ifndef STANLI_STANLIR_OPS_GEN_HPP",
      "#define STANLI_STANLIR_OPS_GEN_HPP",
      "",
      "#include <stanli/kernel_types.hpp>",
      "#include <stanli/optable.hpp>",
      "#include <stanli/stanli_jit.h>",
      "",
      "#include <cstddef>",
      "#include <cstdint>",
      "",
      "namespace stanli {",
      "namespace ir {",
      "",
      _fmt_cpp_enum("OpKind", [(o.id, o.name, o.rust) for o in ops.OPS]),
      "inline constexpr size_t kOpKindCount = static_cast<size_t>(OpKind::Count_);",
      "",
      _fmt_cpp_name_fn("op_kind_name", "OpKind", [(o.id, o.name, o.rust) for o in ops.OPS]),
      "",
      _fmt_cpp_enum("UnaryOp", ops.UNARY_OPS),
      _fmt_cpp_name_fn("unary_op_name", "UnaryOp", ops.UNARY_OPS),
      "",
      _fmt_cpp_enum("BinaryOp", ops.BINARY_OPS),
      _fmt_cpp_name_fn("binary_op_name", "BinaryOp", ops.BINARY_OPS),
      "",
      _fmt_cpp_enum("TernaryOp", ops.TERNARY_OPS),
      _fmt_cpp_name_fn("ternary_op_name", "TernaryOp", ops.TERNARY_OPS),
      "",
      _fmt_cpp_enum("CmpOp", ops.CMP_OPS),
      _fmt_cpp_name_fn("cmp_op_name", "CmpOp", ops.CMP_OPS),
      "",
      _fmt_cpp_enum("ReduceOp", ops.REDUCE_OPS),
      _fmt_cpp_name_fn("reduce_op_name", "ReduceOp", ops.REDUCE_OPS),
      "",
      _fmt_cpp_enum("CastOp", ops.CAST_OPS),
      _fmt_cpp_name_fn("cast_op_name", "CastOp", ops.CAST_OPS),
      "",
      _fmt_cpp_enum("KernelCall", ops.KERNEL_CALLS, include_count=False),
      f"inline constexpr size_t kKernelCallCount = {len(ops.KERNEL_CALLS)};",
      "",
      _fmt_cpp_enum("AdjMode", ops.ADJ_MODES),
      _fmt_cpp_name_fn("adj_mode_name", "AdjMode", ops.ADJ_MODES),
      "",
      gen_cpp_ad(),
      "",
      "enum ForLaw : uint8_t {",
  ]
  for cpp_name, _, val in ops.FOR_LAW:
    parts.append(f"  {cpp_name} = {_fmt_u8_expr(val)},")
  parts.append("};")
  parts.append("")

  for cpp_name, _, val in ops.LAW_CONSTS:
    parts.append(f"inline constexpr uint8_t {cpp_name} = {_fmt_u8_expr(val)};")
  parts.append("")

  for cpp_name, _, val in ops.AUX_CONSTS:
    parts.append(f"inline constexpr uint32_t {cpp_name} = {_fmt_u32_expr(val)};")
  parts.append("")

  parts.append("enum OpFlags : uint8_t {")
  for cpp_name, _, val in ops.OP_FLAGS:
    parts.append(f"  {cpp_name} = {_fmt_u8_expr(val)},")
  parts.append("};")
  parts.append("")

  parts.extend([
      f"inline constexpr int64_t kFoldMinTerms = {ops.FOLD_MIN_TERMS};",
      f"inline constexpr int64_t kShortLogSumExp = {ops.SHORT_LOG_SUM_EXP_MAX};",
      "",
      "enum StageMask : uint8_t {",
  ])
  for _, cpp_name, bit in ops.STAGES:
    parts.append(f"  {cpp_name} = 1u << {bit},")
  parts.append("};")
  parts.append("")

  parts.append("enum OpTrait : uint16_t {")
  parts.append("  kTraitNone = 0,")
  for _, cpp_name, bit in ops.TRAITS:
    parts.append(f"  {cpp_name} = 1u << {bit},")
  parts.append("};")
  parts.append("")

  parts.extend([
      "struct OpTraits {",
      "  uint8_t stages;",
      "  uint16_t traits;",
      "  int8_t min_in;",
      "  int8_t max_in;",
      "  int8_t min_out;",
      "  int8_t max_out;",
      "  int8_t regions;",
      "};",
      "",
      "inline constexpr OpTraits kOpTraits[kOpKindCount] = {",
  ])
  for o in ops.OPS:
    sm = _fmt_mask(o.stages, stage_cpp, "0")
    tm = _fmt_mask(o.traits, trait_cpp, "kTraitNone")
    max_in = -1 if o.max_in is None else o.max_in
    max_out = -1 if o.max_out is None else o.max_out
    fields = [
        sm,
        tm,
        str(o.min_in),
        str(max_in),
        str(o.min_out),
        str(max_out),
        str(o.regions),
    ]
    parts.append(f"    // {o.name}")
    cur = "    {"
    for i, f in enumerate(fields):
      sep = "}," if i == len(fields) - 1 else ","
      tok = f + sep
      if cur == "    {":
        cur += tok
      elif len(cur) + 1 + len(tok) <= 80:
        cur += " " + tok
      else:
        parts.append(cur)
        cur = "     " + tok
    parts.append(cur)
  parts.append("};")
  parts.append("")

  parts.extend([
      "inline constexpr const OpTraits& op_traits(OpKind kind) {",
      "  return kOpTraits[static_cast<size_t>(kind)];",
      "}",
      "inline constexpr bool op_has_trait(OpKind kind, OpTrait trait) {",
      "  return (kOpTraits[static_cast<size_t>(kind)].traits &",
      "          static_cast<uint16_t>(trait)) != 0;",
      "}",
      "inline constexpr bool op_legal_in(OpKind kind, StageMask stage) {",
      "  return (kOpTraits[static_cast<size_t>(kind)].stages &",
      "          static_cast<uint8_t>(stage)) != 0;",
      "}",
      "",
      "struct BlockCalloutInfo {",
      "  const char* name;",
      "  OpKind op_kind;",
      "  uint16_t sub;",
      "  uint32_t jit_fn_id;",
      "  uint8_t arity;",
      "  bool for_block_req_aux0;",
      "  bool vec_callout;",
      "  int32_t adj_slope_fn_id;  // -1 if none",
      "};",
      "",
      f"inline constexpr size_t kBlockCalloutCount = {len(ops.BLOCK_CALLOUTS)};",
      "inline constexpr BlockCalloutInfo kBlockCallouts[kBlockCalloutCount] = {",
  ])
  bc_id_by_name = {bc.name: bc.jit_fn_id for bc in ops.BLOCK_CALLOUTS}
  for bc in ops.BLOCK_CALLOUTS:
    sub_expr = (
        f"static_cast<uint16_t>(UnaryOp::{bc.sub})"
        if bc.op_kind == "Unary"
        else f"static_cast<uint16_t>(BinaryOp::{bc.sub})"
    )
    slope_id = -1 if bc.adj_slope_fn is None else bc_id_by_name[bc.adj_slope_fn]
    req_aux0 = "true" if bc.for_block_req_aux0 else "false"
    vec_c = "true" if bc.vec_callout else "false"
    parts.append(
        f'    {{"{bc.name}", OpKind::{bc.op_kind}, {sub_expr},'
    )
    parts.append(
        f"     STANLI_JIT_FN_{bc.name}, {bc.arity}, {req_aux0}, {vec_c}, {slope_id}}},"
    )
  parts.append("};")
  parts.append("")

  parts.extend([
      "static_assert(kCompensated == STANLI_SLR1_OP_COMPENSATED,",
      '              "kCompensated must match stanli_jit.h");',
      f"static_assert(STANLI_JIT_FN_COUNT == {len(ops.JIT_FNS)},",
      '              "JIT_FNS count must match stanli_jit.h");',
      f"static_assert(STANLI_JIT_SPECIAL_LOG_MIX == {len(ops.JIT_SPECIAL) - 1},",
      '              "JIT_SPECIAL must match stanli_jit.h");',
      f"static_assert(stanli::kDivSafeGrouping == {ops.DIV_SAFE_GROUPING},",
      '              "DIV_SAFE_GROUPING must match optable.hpp");',
      f"static_assert(stanli::kDynamicRange == {_fmt_u8_expr(ops.DYN_RANGE)},",
      '              "DYN_RANGE must match kernel_types.hpp");',
  ])
  for bc in ops.BLOCK_CALLOUTS:
    parts.append(
        f"static_assert(STANLI_JIT_FN_{bc.name} == {bc.jit_fn_id},"
    )
    parts.append(f'              "{bc.name} id must match stanli_jit.h");')
  for cpp_name, rust_name, val in ops.CTX_FLAGS:
    parts.append(
        f"static_assert(stanli::{cpp_name} == {_fmt_u8_expr(val)},"
    )
    parts.append(f'              "{rust_name} must match kernel_types.hpp");')
  parts.extend([
      "",
      "}  // namespace ir",
      "}  // namespace stanli",
      "",
      "// X-macros for single-source BLOCK_* JIT callout wiring.",
      "// clang-format off",
      "#define STANLI_BLOCK_UNARY_CALLOUTS(X) \\",
  ])
  unary_bcs = [bc for bc in ops.BLOCK_CALLOUTS if bc.arity == 1]
  for i, bc in enumerate(unary_bcs):
    cont = " \\" if i + 1 < len(unary_bcs) else ""
    parts.append(
        f"  X({bc.name}, {bc.jit_wrapper}, {bc.c_fn}, {bc.sub}){cont}"
    )
  parts.append("")
  parts.append("#define STANLI_BLOCK_BINARY_CALLOUTS(X) \\")
  binary_bcs = [bc for bc in ops.BLOCK_CALLOUTS if bc.arity == 2]
  for i, bc in enumerate(binary_bcs):
    cont = " \\" if i + 1 < len(binary_bcs) else ""
    parts.append(
        f"  X({bc.name}, {bc.jit_wrapper}, {bc.c_fn}, {bc.sub}){cont}"
    )
  parts.append("")
  parts.append("#define STANLI_BLOCK_CALLOUTS(X) \\")
  for i, bc in enumerate(ops.BLOCK_CALLOUTS):
    abi_ty = (
        "stanli_jit_block_unary_fn"
        if bc.arity == 1
        else "stanli_jit_block_binary_fn"
    )
    cont = " \\" if i + 1 < len(ops.BLOCK_CALLOUTS) else ""
    parts.append(
        f"  X({bc.name}, {bc.jit_wrapper}, {bc.c_fn}, {bc.arity}, {abi_ty}){cont}"
    )
  parts.extend([
      "// clang-format on",
      "",
      "#endif",
      "",
  ])
  return "\n".join(parts)


def _fmt_rs_mod(mod_name, items, ty="u16", with_count=True):
  lines = [f"pub mod {mod_name} {{"]
  for item in items:
    idx, rust_name = item[0], item[1] if len(item) == 2 else item[2]
    lines.append(f"    pub const {rust_name}: {ty} = {idx};")
  if with_count:
    lines.append(f"    pub const COUNT: {ty} = {len(items)};")
  lines.append("}")
  return "\n".join(lines)


def _fmt_rs_bit(v):
  if v == 0:
    return "0"
  if v & (v - 1) == 0 and v >= 1:
    shift = v.bit_length() - 1
    if shift == 0:
      return "1 << 0"
    return f"1 << {shift}"
  return str(v)


def _fmt_rs_sub_mod(mod_name, items):
  """A sub-op module: the ids, COUNT, and the rule facts of SubOp as a
  table with one commented row per op, which rustfmt leaves as it is."""
  lines = _fmt_rs_mod(mod_name, items).splitlines()[:-1]
  b = lambda v: "true" if v else "false"
  lines += [
      "",
      "    /// Per op: has a pullback, the JIT computes the value with the",
      "    /// runtime's callout, the JIT computes the pullback with the runtime's",
      "    /// callout (SubOp.pullback, .value_via_runtime, .pullback_via_runtime).",
      "    const RULES: [[bool; 3]; COUNT as usize] = [",
  ]
  rows = ["[" + ", ".join(b(v) for v in (o.pullback, o.value_via_runtime,
                                          o.pullback_via_runtime)) + "],"
          for o in items]
  width = max(len(r) for r in rows)  # rustfmt aligns the comments
  for o, row in zip(items, rows):
    lines.append(f"        {row.ljust(width)} // {o.rust}")
  lines += [
      "    ];",
      "",
      "    const fn rule(sub: u16, k: usize) -> bool {",
      "        (sub as usize) < RULES.len() && RULES[sub as usize][k]",
      "    }",
  ]
  for k, (fn, doc) in enumerate((
      ("has_pullback", "Whether the op has a pullback."),
      ("value_via_runtime",
       "Whether the JIT computes the value with the runtime's callout."),
      ("pullback_via_runtime",
       "Whether the JIT computes the pullback with the runtime's callout."),
  )):
    lines += [
        "",
        f"    /// {doc}",
        f"    pub const fn {fn}(sub: u16) -> bool {{",
        f"        rule(sub, {k})",
        "    }",
    ]
  lines.append("}")
  return "\n".join(lines)


def gen_rust() -> str:
  parts = [
      "//! Generated by `tools/ir_schema/gen_ir.py` from `tools/ir_schema/ops.py`.",
      "//! Do not edit by hand; run `python3 tools/ir_schema/gen_ir.py`.",
      "#![allow(dead_code)]",
      "",
      "use crate::header::define;",
      "",
      "pub mod op {",
  ]
  for o in ops.OPS:
    parts.append(f"    pub const {o.rust}: u16 = {o.id};")
  parts.append(f"    pub const COUNT: u16 = {len(ops.OPS)};")
  parts.append("")
  parts.append("    pub fn name(kind: u16) -> &'static str {")
  parts.append("        const NAMES: [&str; COUNT as usize] = [")
  for o in ops.OPS:
    parts.append(f'            "{o.name}",')
  parts.append("        ];")
  parts.append('        NAMES.get(kind as usize).copied().unwrap_or("?")')
  parts.append("    }")
  parts.append("}")
  parts.append("")

  parts.append("pub const CORE_LEGAL: [bool; op::COUNT as usize] = [")
  has_false = any("Core" not in o.stages for o in ops.OPS)
  for o in ops.OPS:
    if "Core" in o.stages:
      tok = "true, " if has_false else "true,"
    else:
      tok = "false,"
    parts.append(f"    {tok} // {o.name}")
  parts.append("];")
  parts.append("")

  parts.append(_fmt_rs_sub_mod("un", ops.UNARY_OPS))
  parts.append("")
  parts.append(_fmt_rs_sub_mod("bin", ops.BINARY_OPS))
  parts.append("")
  parts.append(_fmt_rs_mod("ternary", ops.TERNARY_OPS))
  parts.append("")
  parts.append(_fmt_rs_mod("cmp", ops.CMP_OPS))
  parts.append("")
  parts.append(_fmt_rs_mod("reduce", ops.REDUCE_OPS))
  parts.append("")
  parts.append(_fmt_rs_mod("cast", ops.CAST_OPS))
  parts.append("")
  parts.append(_fmt_rs_mod("call", ops.KERNEL_CALLS))
  parts.append("")
  parts.append(_fmt_rs_mod("adj", ops.ADJ_MODES))
  parts.append("")
  parts.append(_fmt_rs_mod("fns", ops.JIT_FNS, ty="u32"))
  parts.append("")
  parts.append(_fmt_rs_mod("special", ops.JIT_SPECIAL, ty="u32"))
  parts.append("")

  unary_rust = {u.name: u.rust for u in ops.UNARY_OPS}
  binary_rust = {b.name: b.rust for b in ops.BINARY_OPS}
  parts.extend([
      "pub mod block_callout {",
      "    use super::{bin, fns, op, un};",
      "",
      "    #[derive(Clone, Copy, Debug, PartialEq, Eq)]",
      "    pub struct BlockCalloutMeta {",
      "        pub name: &'static str,",
      "        pub op_kind: u16,",
      "        pub sub: u16,",
      "        pub fn_id: u32,",
      "        pub arity: u8,",
      "        pub for_block_req_aux0: bool,",
      "        pub vec_callout: bool,",
      "        pub adj_slope_fn_id: Option<u32>,",
      "    }",
      "",
      f"    pub const COUNT: usize = {len(ops.BLOCK_CALLOUTS)};",
      "    pub const ALL: [BlockCalloutMeta; COUNT] = [",
  ])
  for bc in ops.BLOCK_CALLOUTS:
    op_const = "op::UNARY" if bc.op_kind == "Unary" else "op::BINARY"
    sub_const = (
        f"un::{unary_rust[bc.sub]}"
        if bc.op_kind == "Unary"
        else f"bin::{binary_rust[bc.sub]}"
    )
    req_aux0 = "true" if bc.for_block_req_aux0 else "false"
    vec_c = "true" if bc.vec_callout else "false"
    slope = (
        "None"
        if bc.adj_slope_fn is None
        else f"Some(fns::{bc.adj_slope_fn})"
    )
    parts.extend([
        "        BlockCalloutMeta {",
        f'            name: "{bc.name}",',
        f"            op_kind: {op_const},",
        f"            sub: {sub_const},",
        f"            fn_id: fns::{bc.name},",
        f"            arity: {bc.arity},",
        f"            for_block_req_aux0: {req_aux0},",
        f"            vec_callout: {vec_c},",
        f"            adj_slope_fn_id: {slope},",
        "        },",
    ])
  parts.append("    ];")
  parts.append("")
  parts.append("    pub const fn unary_fn_id(sub: u16) -> Option<u32> {")
  parts.append("        match sub {")
  for bc in ops.BLOCK_CALLOUTS:
    if bc.op_kind == "Unary":
      parts.append(f"            un::{unary_rust[bc.sub]} => Some(fns::{bc.name}),")
  parts.append("            _ => None,")
  parts.append("        }")
  parts.append("    }")
  parts.append("")
  parts.append("    pub const fn unary_for_block_ok(sub: u16, aux: u32) -> bool {")
  parts.append("        match sub {")
  req_aux0_bcs = [bc for bc in ops.BLOCK_CALLOUTS if bc.op_kind == "Unary" and bc.for_block_req_aux0]
  no_req_bcs = [bc for bc in ops.BLOCK_CALLOUTS if bc.op_kind == "Unary" and not bc.for_block_req_aux0]
  for bc in req_aux0_bcs:
    parts.append(f"            un::{unary_rust[bc.sub]} => aux == 0,")
  if no_req_bcs:
    for i, bc in enumerate(no_req_bcs):
      prefix = "            " if i == 0 else "            | "
      suffix = " => true," if i + 1 == len(no_req_bcs) else ""
      parts.append(f"{prefix}un::{unary_rust[bc.sub]}{suffix}")
  parts.append("            _ => false,")
  parts.append("        }")
  parts.append("    }")
  parts.append("")
  parts.append("    pub const fn binary_fn_id(sub: u16) -> Option<u32> {")
  parts.append("        match sub {")
  for bc in ops.BLOCK_CALLOUTS:
    if bc.op_kind == "Binary":
      parts.append(f"            bin::{binary_rust[bc.sub]} => Some(fns::{bc.name}),")
  parts.append("            _ => None,")
  parts.append("        }")
  parts.append("    }")
  parts.append("")
  parts.append("    pub const fn vec_unary_fn_id(sub: u16) -> Option<u32> {")
  parts.append("        match sub {")
  for bc in ops.BLOCK_CALLOUTS:
    if bc.op_kind == "Unary" and bc.vec_callout:
      parts.append(f"            un::{unary_rust[bc.sub]} => Some(fns::{bc.name}),")
  parts.append("            _ => None,")
  parts.append("        }")
  parts.append("    }")
  parts.append("")
  parts.append("    pub const fn adj_unary_slope_fn_id(sub: u16) -> Option<u32> {")
  parts.append("        match sub {")
  for bc in ops.BLOCK_CALLOUTS:
    if bc.op_kind == "Unary" and bc.adj_slope_fn is not None:
      parts.append(
          f"            un::{unary_rust[bc.sub]} => Some(fns::{bc.adj_slope_fn}),"
      )
  parts.append("            _ => None,")
  parts.append("        }")
  parts.append("    }")
  parts.append("}")
  parts.append("")

  for _, rust_name, val in ops.FOR_LAW:
    parts.append(f"pub const {rust_name}: u8 = {_fmt_rs_bit(val)};")
  for _, rust_name, val in ops.LAW_CONSTS:
    parts.append(f"pub const {rust_name}: u8 = {_fmt_rs_bit(val)};")
  parts.append(f"pub const DIV_SAFE_GROUPING: u8 = {ops.DIV_SAFE_GROUPING};")
  parts.append("")

  for _, rust_name, val in ops.AUX_CONSTS:
    val_s = _fmt_rs_bit(val) if val >= 8 else str(val)
    parts.append(f"pub const {rust_name}: u32 = {val_s};")
  parts.append("")

  for _, rust_name, val in ops.OP_FLAGS:
    parts.append(f"pub const OP_FLAG_{rust_name}: u8 = {_fmt_rs_bit(val)};")
  parts.append("pub const K_COMPENSATED: u8 = OP_FLAG_COMPENSATED;")
  parts.append(f"pub const FOLD_MIN_TERMS: i64 = {ops.FOLD_MIN_TERMS};")
  parts.append(f"pub const DYN_FORWARD: i64 = {_fmt_rs_bit(ops.DYN_FORWARD)};")
  parts.append(f"pub const DYN_RANGE: u8 = {_fmt_rs_bit(ops.DYN_RANGE)};")
  for _, rust_name, val in ops.CTX_FLAGS:
    parts.append(f"pub const {rust_name}: u8 = {_fmt_rs_bit(val)};")
  parts.append("")

  parts.extend([
      "const _: () = assert!(K_COMPENSATED == define(\"STANLI_SLR1_OP_COMPENSATED\") as u8);",
      "const _: () = assert!(CORE_LEGAL.len() == op::COUNT as usize);",
      "",
  ])
  return "\n".join(parts)


def check_or_write(path: pathlib.Path, content: str, check: bool) -> bool:
  if check:
    if not path.exists():
      sys.stderr.write(f"gen_ir: missing generated file {path}\n")
      return False
    existing = path.read_text(encoding="utf-8")
    if existing != content:
      diff = "".join(
          difflib.unified_diff(
              existing.splitlines(keepends=True),
              content.splitlines(keepends=True),
              fromfile=str(path),
              tofile=f"{path} (generated)",
          )
      )
      sys.stderr.write(f"gen_ir: {path} is out of date:\n{diff}\n")
      return False
    return True
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(content, encoding="utf-8")
  return True


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      "--check",
      action="store_true",
      help="exit non-zero if checked-in files differ from generated output",
  )
  args = parser.parse_args()
  ops.validate_schema()
  ok_cpp = check_or_write(CPP_OUT, gen_cpp(), args.check)
  ok_rs = check_or_write(RS_OUT, gen_rust(), args.check)
  return 0 if (ok_cpp and ok_rs) else 1


if __name__ == "__main__":
  sys.exit(main())
