#!/usr/bin/env python3
"""Generate OCaml, C++, and Python Portable MIR wire tags and codecs.

Source of truth: compiler/portable_ir/wire_spec.json
Outputs:
  - compiler/ocaml/portable_mir_tags.ml
  - runtime/include/stanli/portable_mir_tags.hpp
  - runtime/src/portable_mir_reader_gen.inc
  - tests/portable_mir_writer_gen.inc
  - tools/hp/portable_mir_wire.py

Pass --check to verify all generated files are up to date without writing.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from typing import Any, Dict, List, Tuple

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
SPEC_PATH = HERE / "wire_spec.json"
OCAML_OUT = REPO / "compiler" / "ocaml" / "portable_mir_tags.ml"
CPP_TAGS_OUT = REPO / "runtime" / "include" / "stanli" / "portable_mir_tags.hpp"
CPP_READER_OUT = REPO / "runtime" / "src" / "portable_mir_reader_gen.inc"
CPP_WRITER_OUT = REPO / "tests" / "portable_mir_writer_gen.inc"
PY_WIRE_OUT = REPO / "tools" / "hp" / "portable_mir_wire.py"

OCAML_PREFIX = {
    "leaf": "leaf",
    "library": "lib",
    "suffix": "suffix",
    "expr": "expr",
    "transform": "transform",
    "decl_type": "decl",
    "print_item": "print_item",
    "stmt_payload": "stmt_payload",
    "stmt": "stmt",
    "block": "block",
}

CPP_PREFIX = {
    "leaf": "Leaf",
    "library": "Lib",
    "suffix": "Suffix",
    "expr": "Expr",
    "transform": "Transform",
    "decl_type": "DeclType",
    "print_item": "PrintItem",
    "stmt_payload": "StmtPayload",
    "stmt": "Stmt",
    "block": "Block",
}

CPP_ENUM_TYPES = {
    "leaf": ("UnsizedLeaf", "UnsizedLeaf::", "kLeafTags", "unsized-view"),
    "library": ("Expr::Lib", "Expr::Lib::", "kLibraryTags", "function-library"),
    "suffix": ("FnSuffix", "FnSuffix::", "kSuffixTags", "function-suffix"),
    "expr": ("Expr::Kind", "Expr::", "kExprTags", "expression"),
    "transform": ("Transform::Kind", "Transform::", "kTransformTags", "transform"),
    "stmt": ("Stmt::Kind", "Stmt::", "kStmtTags", "statement"),
    "block": ("OutputVar::Block", "OutputVar::Block::", "kBlockTags", "output-block"),
}

CPP_ENUM_SPECIAL = {
    ("stmt", "JacobianPE"): "TargetPE",
}

PY_TAG_CONST = {
    "leaf": "LEAF_TAGS",
    "library": "LIB_TAGS",
    "suffix": "SUFFIX_TAGS",
    "expr": "EXPR_TAGS",
    "transform": "TRANSFORM_TAGS",
    "stmt": "STMT_TAGS",
    "block": "BLOCK_TAGS",
}

PY_ENUM_LABELS = {
    "leaf": "unsized-view",
    "library": "function-library",
    "suffix": "function-suffix",
    "expr": "expression",
    "transform": "transform",
    "stmt": "statement",
    "block": "output-block",
}

PRIMITIVES = {"u8", "bool", "u32", "i32", "f64", "string"}
BUILTIN_TYPES = {"InterfaceType"}


def snake_case(name: str) -> str:
    s1 = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()


def _parse_type(type_str: str) -> Tuple[str, str]:
    if type_str.startswith("list<") and type_str.endswith(">"):
        return ("list", type_str[5:-1])
    if type_str.startswith("optional<") and type_str.endswith(">"):
        return ("optional", type_str[9:-1])
    if type_str.startswith("enum:"):
        return ("enum", type_str[5:])
    if type_str in PRIMITIVES:
        return ("prim", type_str)
    return ("ref", type_str)


def _case_fields(case_spec: Any) -> Tuple[List[Dict[str, Any]], str | None]:
    if isinstance(case_spec, list):
        return case_spec, None
    if isinstance(case_spec, dict):
        return case_spec.get("fields", []), case_spec.get("reject_on_decode")
    raise ValueError(f"invalid variant case spec: {case_spec!r}")


def _validate_field_list(
    spec: dict,
    fields: List[Dict[str, Any]],
    known_types: set[str],
    context: str,
) -> None:
    tables = spec["tables"]
    min_ver = spec["min_version"]
    max_ver = spec["version"]
    seen: set[str] = set()
    for field in fields:
        name = field["name"]
        if name in seen:
            raise ValueError(f"duplicate field {name!r} in {context}")
        seen.add(name)
        if "min_version" in field:
            mv = field["min_version"]
            if not isinstance(mv, int) or mv < min_ver or mv > max_ver:
                raise ValueError(
                    f"field {name!r} in {context} has invalid min_version {mv!r}"
                )
        kind, arg = _parse_type(field["type"])
        if kind in ("list", "optional"):
            inner_kind, inner_arg = _parse_type(arg)
            if inner_kind == "enum" and inner_arg not in tables:
                raise ValueError(
                    f"unknown enum table {inner_arg!r} in {context}.{name}"
                )
            if inner_kind == "ref" and inner_arg not in known_types:
                raise ValueError(f"unknown type {inner_arg!r} in {context}.{name}")
            if inner_kind in ("list", "optional"):
                raise ValueError(
                    f"nested container type {field['type']!r} not supported in {context}.{name}"
                )
        elif kind == "enum":
            if arg not in tables:
                raise ValueError(f"unknown enum table {arg!r} in {context}.{name}")
        elif kind == "ref":
            if arg not in known_types:
                raise ValueError(f"unknown type {arg!r} in {context}.{name}")


def validate_spec(spec: dict) -> None:
    if spec["magic_size"] != len(spec["magic_v5"]) or spec["magic_size"] != len(
        spec["magic_v6"]
    ):
        raise ValueError("magic strings must match magic_size")
    if spec["min_version"] > spec["version"]:
        raise ValueError("min_version exceeds version")
    tables = spec["tables"]
    for table_name, entries in tables.items():
        if table_name not in OCAML_PREFIX or table_name not in CPP_PREFIX:
            raise ValueError(f"unknown table {table_name!r}")
        if not entries:
            raise ValueError(f"table {table_name!r} is empty")
        expected_tags = list(range(len(entries)))
        actual_tags = [entry["tag"] for entry in entries]
        if actual_tags != expected_tags:
            raise ValueError(
                f"table {table_name!r} tags must be contiguous 0..{len(entries) - 1}, got {actual_tags}"
            )
        names = [entry["name"] for entry in entries]
        if len(names) != len(set(names)):
            raise ValueError(f"duplicate name in table {table_name!r}")

    schema = spec.get("schema")
    if not schema:
        raise ValueError("missing schema section")
    records = schema["records"]
    variants = schema["variants"]
    known_types = set(records) | set(variants) | BUILTIN_TYPES
    for rec_name, fields in records.items():
        _validate_field_list(spec, fields, known_types, f"record {rec_name}")
    for var_name, var_spec in variants.items():
        table_name = var_spec["table"]
        if table_name not in tables:
            raise ValueError(
                f"variant {var_name!r} references unknown table {table_name!r}"
            )
        table_names = [e["name"] for e in tables[table_name]]
        case_names = list(var_spec["cases"].keys())
        if set(table_names) != set(case_names):
            missing = set(table_names) - set(case_names)
            extra = set(case_names) - set(table_names)
            raise ValueError(
                f"variant {var_name!r} cases mismatch table {table_name!r}: "
                f"missing={sorted(missing)} extra={sorted(extra)}"
            )
        if "suffix" in var_spec:
            _validate_field_list(
                spec, var_spec["suffix"], known_types, f"variant {var_name}.suffix"
            )
        for case_name, case_spec in var_spec["cases"].items():
            fields, _ = _case_fields(case_spec)
            _validate_field_list(
                spec, fields, known_types, f"variant {var_name}.{case_name}"
            )


def render_ocaml(spec: dict) -> str:
    lines = [
        "(* Generated by compiler/portable_ir/gen_wire_tags.py from wire_spec.json.",
        "   Do not edit by hand. *)",
        "",
        f"let version = {spec['version']}",
        f"let min_version = {spec['min_version']}",
        f"let magic_size = {spec['magic_size']}",
        f'let magic_v5 = "{spec["magic_v5"]}"',
        f'let magic_v6 = "{spec["magic_v6"]}"',
        f"let envelope_max_payload_bytes = {spec['envelope_max_payload_bytes']}",
    ]
    for table_name, entries in spec["tables"].items():
        prefix = OCAML_PREFIX[table_name]
        lines.append("")
        for entry in entries:
            lines.append(f"let {prefix}_{snake_case(entry['name'])} = {entry['tag']}")
    lines.append("")
    return "\n".join(lines)


def render_cpp_tags(spec: dict) -> str:
    lines = [
        "// Generated by compiler/portable_ir/gen_wire_tags.py from wire_spec.json.",
        "// Do not edit by hand.",
        "#ifndef STANLI_PORTABLE_MIR_TAGS_HPP",
        "#define STANLI_PORTABLE_MIR_TAGS_HPP",
        "",
        "#include <cstddef>",
        "#include <cstdint>",
        "#include <string_view>",
        "",
        "namespace stanli {",
        "namespace mir {",
        "namespace wire {",
        "",
        f"constexpr int kVersion = {spec['version']};",
        f"constexpr int kMinVersion = {spec['min_version']};",
        f"constexpr size_t kMagicSize = {spec['magic_size']};",
        f'constexpr std::string_view kMagicV5 = "{spec["magic_v5"]}";',
        f'constexpr std::string_view kMagicV6 = "{spec["magic_v6"]}";',
        "static_assert(kMagicV5.size() == kMagicSize && kMagicV6.size() == kMagicSize);",
    ]
    for table_name, entries in spec["tables"].items():
        prefix = CPP_PREFIX[table_name]
        lines.append("")
        for entry in entries:
            lines.append(f"constexpr uint8_t k{prefix}{entry['name']} = {entry['tag']};")
        lines.append(f"constexpr size_t k{prefix}Count = {len(entries)};")
    lines.extend(
        [
            "",
            "}  // namespace wire",
            "}  // namespace mir",
            "}  // namespace stanli",
            "",
            "#endif  // STANLI_PORTABLE_MIR_TAGS_HPP",
            "",
        ]
    )
    return "\n".join(lines)


def _cpp_tag_table(spec: dict, table_name: str) -> List[str]:
    cpp_type, cpp_prefix, arr_name, _ = CPP_ENUM_TYPES[table_name]
    wire_prefix = CPP_PREFIX[table_name]
    entries = spec["tables"][table_name]
    lines: List[str] = []
    if table_name == "stmt":
        lines.append("// kStmtJacobianPE is `jacobian +=`, a TargetPE with its jacobian flag set.")
    items = [
        f"{cpp_prefix}{CPP_ENUM_SPECIAL.get((table_name, e['name']), e['name'])}"
        for e in entries
    ]
    lines.append(f"constexpr std::array<{cpp_type}, wire::k{wire_prefix}Count> {arr_name} = {{")
    lines.append("    " + ", ".join(items) + "};")
    for e in entries:
        mapped = CPP_ENUM_SPECIAL.get((table_name, e["name"]), e["name"])
        lines.append(
            f"static_assert({arr_name}[wire::k{wire_prefix}{e['name']}] == {cpp_prefix}{mapped});"
        )
    return lines


def _cpp_read_expr(type_str: str, reader: str = "reader", extra: str = "") -> str:
    kind, arg = _parse_type(type_str)
    if kind == "prim":
        return {"u8": f"{reader}.u8()", "bool": f"{reader}.boolean()", "u32": f"{reader}.u32()", "i32": f"{reader}.i32()", "f64": f"{reader}.f64()", "string": f"{reader}.string()"}[arg]
    if kind == "enum":
        _, _, arr_name, label = CPP_ENUM_TYPES[arg]
        return f'read_tag({reader}, {reader}.u8(), {arr_name}, "unknown {label} tag")'
    if kind == "optional" and arg == "Transform":
        return f"read_optional_transform({reader})"
    if kind == "list":
        ik, ia = _parse_type(arg)
        cpp_t = {
            "UnsizedView": "UnsizedView",
            "Expr": "Expr",
            "Stmt": "Stmt",
            "PrintItem": "PrintItem",
            "FunDef": "FunDef",
            "OutputVar": "OutputVar",
            "TupleSlot": "TupleSlot",
            "TupleLeaf": "WireTupleLeaf",
            "FunAnnotation": "FunAnnotation",
            "InterfaceType": "TupleType",
            "string": "std::string",
            "bool": "bool",
        }.get(ia, ia)
        if ia == "bool":
            return f"read_bools({reader})"
        if ia == "string":
            return f"read_strings({reader})"
        if ia == "Expr":
            return f"read_exprs({reader})"
        if ia == "Stmt":
            return f"read_stmts({reader})"
        if ia == "PrintItem":
            return f"read_print_layout({reader})"
        inner_call = _cpp_read_expr(arg, reader, extra)
        return f"{reader}.list<{cpp_t}>([&] {{ return {inner_call}; }})"
    if kind == "ref":
        fn = {
            "UnsizedView": "read_view",
            "FunctionType": "read_function_type",
            "Transform": "read_transform",
            "SizedType": "read_sized",
            "InterfaceType": "read_interface_type",
            "DeclType": "read_decl_type",
            "PrintItem": "read_print_item",
            "Expr": "read_expr",
            "Stmt": "read_stmt",
            "FunDef": "read_fun",
            "FunAnnotation": "read_fun_annotation",
            "OutputVar": "read_output_var",
            "TupleSlot": "read_tuple_slot",
            "TupleLeaf": "read_tuple_leaf",
        }[arg]
        if extra:
            return f"{fn}({reader}, {extra})"
        return f"{fn}({reader})"
    raise ValueError(f"unsupported C++ read type {type_str!r}")


def _cpp_read_optional(type_str: str, assign: str) -> List[str]:
    if type_str == "Transform":
        return [f"{assign} = read_optional_transform(reader);"]
    inner = _cpp_read_expr(type_str)
    return [
        "const uint8_t present = reader.u8();",
        'if (present > 1) reader.fail("optional marker is not 0 or 1");',
        f"if (present) {assign} = {inner};",
    ]


def _cpp_expr_target(var_name: str, field_name: str) -> str:
    return {
        "lit_i": f"{var_name}.lit_i",
        "lit": f"{var_name}.lit",
        "lit_s": f"{var_name}.lit_s",
        "name": f"{var_name}.name",
        "fn_lib": f"{var_name}.fn_lib",
        "fn_suffix": f"{var_name}.fn_suffix",
        "fn_propto": f"{var_name}.fn_propto",
        "fn_type": f"{var_name}.fn_type",
        "args": f"{var_name}.args",
        "unsized": f"{var_name}.unsized",
        "data_only": f"{var_name}.data_only",
        "promoted": f"{var_name}.promoted",
        "raw": f"{var_name}.raw",
    }[field_name]


def render_cpp_reader_inc(spec: dict) -> str:
    schema = spec["schema"]
    records = schema["records"]
    variants = schema["variants"]

    lines = [
        "// Generated by compiler/portable_ir/gen_wire_tags.py from wire_spec.json.",
        "// Do not edit by hand.",
        "",
    ]
    for tbl in ("leaf", "expr", "library", "suffix", "transform", "stmt", "block"):
        lines.extend(_cpp_tag_table(spec, tbl))
        lines.append("")

    # Forward declarations for mutual recursion
    lines.extend(
        [
            "Expr read_expr(Reader& reader);",
            "Stmt read_stmt(Reader& reader);",
            "",
        ]
    )

    # UnsizedView
    lines.append("UnsizedView read_view(Reader& reader) {")
    lines.append("  UnsizedView value;")
    for f in records["UnsizedView"]:
        lines.append(f"  value.{f['name']} = {_cpp_read_expr(f['type'])};")
    lines.extend(["  return value;", "}", ""])

    # Primitive list helpers
    lines.extend(
        [
            "std::vector<bool> read_bools(Reader& reader) {",
            "  return reader.list<bool>([&] { return reader.boolean(); });",
            "}",
            "",
            "std::vector<std::string> read_strings(Reader& reader) {",
            "  return reader.list<std::string>([&] { return reader.string(); });",
            "}",
            "",
            "std::vector<Expr> read_exprs(Reader& reader) {",
            "  return reader.list<Expr>([&] { return read_expr(reader); });",
            "}",
            "",
            "std::vector<Stmt> read_stmts(Reader& reader) {",
            "  return reader.list<Stmt>([&] { return read_stmt(reader); });",
            "}",
            "",
        ]
    )

    # FunctionType
    lines.append("FunctionType read_function_type(Reader& reader) {")
    lines.append("  Reader::Depth depth(reader);")
    lines.append("  FunctionType value;")
    for f in records["FunctionType"]:
        lines.append(f"  value.{f['name']} = {_cpp_read_expr(f['type'])};")
    lines.extend(["  return value;", "}", ""])

    # Expr suffix
    expr_var = variants["Expr"]
    lines.append("void read_meta(Reader& reader, Expr& value) {")
    for f in expr_var["suffix"]:
        lines.append(f"  value.{f['name']} = {_cpp_read_expr(f['type'])};")
    lines.extend(["}", ""])

    # Expr variant (group identical single-field list<Expr> cases cleanly)
    lines.extend(
        [
            "Expr read_expr(Reader& reader) {",
            "  Reader::Depth depth(reader);",
            "  Expr value;",
            "  const uint8_t tag = reader.u8();",
            '  value.kind = read_tag(reader, tag, kExprTags, "unknown expression tag");',
            "  switch (value.kind) {",
        ]
    )
    args_only_cases: List[str] = []
    for entry in spec["tables"]["expr"]:
        cname = entry["name"]
        fields, reject = _case_fields(expr_var["cases"][cname])
        if reject:
            lines.append(f"    case Expr::{cname}:")
            lines.append(f'      reader.fail("{reject}");')
        elif (
            len(fields) == 1
            and fields[0]["name"] == "args"
            and fields[0]["type"] == "list<Expr>"
        ):
            args_only_cases.append(cname)
        elif not fields:
            lines.append(f"    case Expr::{cname}:")
            lines.append("      break;")
        else:
            lines.append(f"    case Expr::{cname}: {{")
            for f in fields:
                fname = f["name"]
                ftype = f["type"]
                if ftype.startswith("optional<"):
                    inner = ftype[9:-1]
                    for ol in _cpp_read_optional(inner, _cpp_expr_target("value", fname)):
                        lines.append(f"      {ol}")
                    if cname == "Var" and fname == "fn_type":
                        lines.append("      if (value.fn_type) value.fn_propto = value.fn_type->propto;")
                else:
                    lines.append(
                        f"      {_cpp_expr_target('value', fname)} = {_cpp_read_expr(ftype)};"
                    )
                    if cname == "LitInt" and fname == "lit_i":
                        lines.append("      value.lit = static_cast<double>(value.lit_i);")
            lines.append("      break;")
            lines.append("    }")
    for cname in args_only_cases:
        lines.append(f"    case Expr::{cname}:")
    lines.extend(
        [
            "      value.args = read_exprs(reader);",
            "      break;",
            "  }",
            "  read_meta(reader, value);",
            "  return value;",
            "}",
            "",
        ]
    )

    # Transform
    lines.append("Transform read_transform(Reader& reader) {")
    lines.append("  Reader::Depth depth(reader);")
    lines.append("  Transform value;")
    for f in records["Transform"]:
        lines.append(f"  value.{f['name']} = {_cpp_read_expr(f['type'])};")
    lines.extend(
        [
            "  return value;",
            "}",
            "",
            "std::optional<Transform> read_optional_transform(Reader& reader) {",
            "  const uint8_t present = reader.u8();",
            '  if (present > 1) reader.fail("optional marker is not 0 or 1");',
            "  if (!present) return std::nullopt;",
            "  return read_transform(reader);",
            "}",
            "",
        ]
    )

    # InterfaceType & SizedType
    lines.append("TupleType read_interface_type(Reader& reader) {")
    lines.append("  Reader::Depth depth(reader);")
    lines.append("  TupleType value;")
    for f in records["SizedType"]:
        lines.append(f"  value.type.{f['name']} = {_cpp_read_expr(f['type'])};")
    lines.extend(
        [
            "  if (is_tuple(value.type))",
            "    value.components = reader.list<TupleType>([&] { return read_interface_type(reader); });",
            "  return value;",
            "}",
            "",
            "SizedType read_sized(Reader& reader) {",
            "  Reader::Depth depth(reader);",
            "  SizedType value;",
        ]
    )
    for f in records["SizedType"]:
        lines.append(f"  value.{f['name']} = {_cpp_read_expr(f['type'])};")
    lines.extend(
        [
            "  if (is_tuple(value))",
            '    reader.fail("a tuple type outside the input and output variables");',
            "  return value;",
            "}",
            "",
        ]
    )

    # DeclType
    lines.extend(
        [
            "SizedType read_decl_type(Reader& reader) {",
            "  const uint8_t tag = reader.u8();",
            "  if (tag == wire::kDeclTypeSized) return read_sized(reader);",
            "  if (tag != wire::kDeclTypeUnsized)",
            '    reader.fail("unknown declaration-type tag");',
        ]
    )
    for f in _case_fields(variants["DeclType"]["cases"]["Unsized"])[0]:
        cpp_t = "const UnsizedView" if f["name"] == "unsized" else "std::string"
        var_n = "view" if f["name"] == "unsized" else "raw"
        lines.append(f"  {cpp_t} {var_n} = {_cpp_read_expr(f['type'])};")
    lines.extend(["  return unsized_declaration(view, std::move(raw));", "}", ""])

    # PrintItem
    lines.extend(
        [
            "PrintItem read_print_item(Reader& reader);",
            "",
            "std::vector<PrintItem> read_print_layout(Reader& reader) {",
            "  return reader.list<PrintItem>([&] { return read_print_item(reader); });",
            "}",
            "",
            "PrintItem read_print_item(Reader& reader) {",
            "  Reader::Depth depth(reader);",
            "  PrintItem item;",
            "  const uint8_t kind = reader.u8();",
            "  if (kind != wire::kPrintItemArg && kind != wire::kPrintItemTuple)",
            '    reader.fail("unknown print-item tag");',
            "  if (kind == wire::kPrintItemTuple) {",
            "    item.kind = PrintItem::Kind::Tuple;",
        ]
    )
    for f in _case_fields(variants["PrintItem"]["cases"]["Tuple"])[0]:
        lines.append(f"    item.{f['name']} = {_cpp_read_expr(f['type'])};")
    lines.extend(
        [
            "  }",
            "  return item;",
            "}",
            "",
        ]
    )

    # Stmt
    stmt_var = variants["Stmt"]
    payload_var = variants["StmtPayload"]
    lines.extend(
        [
            "Stmt read_stmt(Reader& reader) {",
            "  Reader::Depth depth(reader);",
            "  Stmt value;",
            "  const uint8_t tag = reader.u8();",
            '  value.kind = read_tag(reader, tag, kStmtTags, "unknown statement tag");',
            "  value.jacobian = tag == wire::kStmtJacobianPE;",
            "  switch (value.kind) {",
        ]
    )

    def emit_stmt_case(cname: str, fields: List[Dict[str, Any]]) -> None:
        if cname == "NRFunApp":
            lines.append("    case Stmt::NRFunApp: {")
            for f in fields:
                fname, ftype = f["name"], f["type"]
                if fname == "args":
                    lines.append(f"      value.fn_args = {_cpp_read_expr(ftype)};")
                elif fname == "payload":
                    lines.append("      const uint8_t payload = reader.u8();")
                    lines.append("      validate_stmt_payload_tag(reader, value, payload);")
                    for pe in spec["tables"]["stmt_payload"]:
                        pname = pe["name"]
                        pfields, _ = _case_fields(payload_var["cases"][pname])
                        if pname == "None":
                            continue
                        lines.append(
                            f"      if (payload == wire::kStmtPayload{pname}) {{"
                        )
                        for pf in pfields:
                            pfname, pftype = pf["name"], pf["type"]
                            if pfname == "value":
                                lines.append(
                                    f"        value.fn_args.insert(value.fn_args.begin(), {_cpp_read_expr(pftype)});"
                                )
                            else:
                                lines.append(
                                    f"        value.{pfname} = {_cpp_read_expr(pftype)};"
                                )
                                if pfname == "print_layout":
                                    lines.append(
                                        '        if (value.print_layout.empty()) reader.fail("empty print layout");'
                                    )
                        lines.append("      }")
                else:
                    lines.append(f"      value.{fname} = {_cpp_read_expr(ftype)};")
            lines.extend(["      break;", "    }"])
        elif cname == "Return":
            lines.append("    case Stmt::Return: {")
            lines.append("      std::vector<Expr> values = read_exprs(reader);")
            lines.append("      if (values.size() == 1) {")
            lines.append("        value.has_init = true;")
            lines.append("        value.rhs = std::move(values[0]);")
            lines.append("      } else {")
            lines.append("        value.fn_args = std::move(values);")
            lines.append("      }")
            lines.append("      value.raw = reader.string();")
            lines.extend(["      break;", "    }"])
        elif cname == "MultiAssign":
            lines.append("    case Stmt::MultiAssign: {")
            lines.append("      const std::vector<std::string> targets = read_strings(reader);")
            lines.append("      value.rhs = read_expr(reader);")
            lines.append("      value.raw = reader.string();")
            lines.append("      if (targets.size() < 2)")
            lines.append('        reader.fail("MultiAssign of fewer than two values");')
            lines.append("      for (const std::string& name : targets) {")
            lines.append("        Expr target;")
            lines.append("        target.kind = Expr::Var;")
            lines.append("        target.name = name;")
            lines.append("        value.fn_args.push_back(std::move(target));")
            lines.append("      }")
            lines.extend(["      break;", "    }"])
        else:
            lines.append(f"    case Stmt::{cname}:")
            for f in fields:
                fname, ftype = f["name"], f["type"]
                if fname == "init" and ftype == "optional<Expr>":
                    lines.append("      value.has_init = reader.boolean();")
                    lines.append("      if (value.has_init) value.init = read_expr(reader);")
                elif fname == "lhs_indices":
                    lines.append(f"      value.lhs_idx = {_cpp_read_expr(ftype)};")
                else:
                    lines.append(f"      value.{fname} = {_cpp_read_expr(ftype)};")
            lines.append("      break;")

    emitted_stmt_cases: set[str] = set()
    for entry in spec["tables"]["stmt"]:
        cname = entry["name"]
        if cname == "JacobianPE" or cname in emitted_stmt_cases:
            continue
        fields, _ = _case_fields(stmt_var["cases"][cname])
        if cname == "Block":
            lines.append("    case Stmt::Block:")
            lines.append("    case Stmt::SList:")
            emitted_stmt_cases.add("SList")
            for f in fields:
                lines.append(f"      value.{f['name']} = {_cpp_read_expr(f['type'])};")
            lines.append("      break;")
            emitted_stmt_cases.add(cname)
        elif cname == "IfElse":
            lines.append("    case Stmt::IfElse:")
            lines.append("    case Stmt::While:")
            emitted_stmt_cases.add("While")
            for f in fields:
                lines.append(f"      value.{f['name']} = {_cpp_read_expr(f['type'])};")
            lines.append("      break;")
            emitted_stmt_cases.add(cname)
        elif cname == "Break":
            lines.append("    case Stmt::Break:")
            lines.append("    case Stmt::Continue:")
            lines.append("      break;")
            emitted_stmt_cases.update(("Break", "Continue"))
        elif cname == "Skip":
            lines.append("    case Stmt::Skip:")
            lines.append("    case Stmt::Unsupported:")
            lines.append("      value.raw = reader.string();")
            lines.append("      break;")
            emitted_stmt_cases.update(("Skip", "Unsupported"))
        else:
            emit_stmt_case(cname, fields)
            emitted_stmt_cases.add(cname)

    lines.extend(["  }", "  return value;", "}", ""])

    # FunAnnotation
    lines.append("FunAnnotation read_fun_annotation(Reader& reader) {")
    lines.append("  FunAnnotation annotation;")
    for f in records["FunAnnotation"]:
        lines.append(f"  annotation.{f['name']} = {_cpp_read_expr(f['type'])};")
    lines.extend(["  return annotation;", "}", ""])

    # FunDef
    lines.append("FunDef read_fun(Reader& reader, WireVersion version) {")
    lines.append("  Reader::Depth depth(reader);")
    lines.append("  FunDef value;")
    for f in records["FunDef"]:
        fname, ftype = f["name"], f["type"]
        if f.get("min_version", 5) >= 6:
            lines.append("  if (version >= WireVersion::V6)")
            lines.append(f"    value.{fname} = {_cpp_read_expr(ftype)};")
        else:
            lines.append(f"  value.{fname} = {_cpp_read_expr(ftype)};")
            if fname == "arg_data_only":
                lines.append("  const size_t arity = value.arg_names.size();")
                lines.append(
                    "  if (value.arg_views.size() != arity || value.arg_data_only.size() != arity)"
                )
                lines.append('    reader.fail("function argument field lengths disagree");')
    lines.extend(
        [
            "  finalize_fun_def(reader, value);",
            "  return value;",
            "}",
            "",
        ]
    )

    # OutputVar
    lines.append("OutputVar read_output_var(Reader& reader, Interface& interface) {")
    lines.append("  Reader::Depth depth(reader);")
    lines.append("  OutputVar value;")
    for f in records["OutputVar"]:
        fname, ftype = f["name"], f["type"]
        if fname == "constrained_type":
            lines.append("  TupleType type = read_interface_type(reader);")
            lines.append("  attach_output_tuple_type(reader, interface, value, std::move(type));")
        else:
            lines.append(f"  value.{fname} = {_cpp_read_expr(ftype)};")
    lines.extend(["  return value;", "}", ""])

    # InputVar
    lines.append(
        "std::pair<std::string, SizedType> read_input(Reader& reader, Interface& interface, size_t position) {"
    )
    lines.append("  Reader::Depth depth(reader);")
    lines.append("  std::string name = reader.string();")
    lines.append("  TupleType type = read_interface_type(reader);")
    lines.append(
        "  return attach_input_tuple_type(reader, interface, position, std::move(name), std::move(type));"
    )
    lines.extend(["}", ""])

    # TupleSlot & TupleLeaf
    lines.append("TupleSlot read_tuple_slot(Reader& reader) {")
    lines.append("  TupleSlot slot;")
    for f in records["TupleSlot"]:
        fname, ftype = f["name"], f["type"]
        if fname == "component":
            lines.append(f"  slot.component = static_cast<int>({_cpp_read_expr(ftype)});")
            lines.append('  if (slot.component < 1) reader.fail("tuple component numbered below 1");')
        else:
            lines.append(f"  slot.{fname} = {_cpp_read_expr(ftype)};")
    lines.extend(["  return slot;", "}", ""])

    lines.append("WireTupleLeaf read_tuple_leaf(Reader& reader) {")
    lines.append("  Reader::Depth depth(reader);")
    lines.append("  WireTupleLeaf leaf;")
    for f in records["TupleLeaf"]:
        lines.append(f"  leaf.{f['name']} = {_cpp_read_expr(f['type'])};")
    lines.extend(
        [
            '  if (leaf.path.empty()) reader.fail("tuple leaf without a path");',
            "  return leaf;",
            "}",
            "",
        ]
    )

    # Program
    lines.extend(
        [
            "Program read_program(Reader& reader, WireVersion version) {",
            "  Program result;",
            "  Interface interface;",
            "  size_t position = 0;",
        ]
    )
    for f in records["Program"]:
        fname, ftype = f["name"], f["type"]
        if fname == "input_vars":
            lines.append(
                "  result.input_vars = reader.list<std::pair<std::string, SizedType>>("
            )
            lines.append("      [&] { return read_input(reader, interface, position++); });")
        elif fname == "fun_defs":
            lines.append(
                "  result.fun_defs = reader.list<FunDef>([&] { return read_fun(reader, version); });"
            )
        elif fname == "output_vars":
            lines.append(
                "  result.output_vars = reader.list<OutputVar>([&] { return read_output_var(reader, interface); });"
            )
        elif fname == "tuple_leaves":
            lines.append(
                "  std::vector<WireTupleLeaf> leaves = reader.list<WireTupleLeaf>([&] { return read_tuple_leaf(reader); });"
            )
        else:
            lines.append(f"  result.{fname} = {_cpp_read_expr(ftype)};")
            if fname == "generated_quantities_begin":
                lines.append(
                    "  if (result.transformed_parameters_begin > result.generated_quantities_begin ||"
                )
                lines.append(
                    "      result.generated_quantities_begin > result.generate_quantities.size())"
                )
                lines.append(
                    '    reader.fail("write_array section boundaries out of order");'
                )
    lines.extend(
        [
            "  result.nesting = (reader.peak_depth() + 1) / 2;",
            "  attach_tuple_interface(result, std::move(interface.tuple_types),",
            "                         std::move(interface.tuple_inputs), std::move(leaves));",
            "  return result;",
            "}",
            "",
        ]
    )
    return "\n".join(lines)


def _cpp_write_expr(type_str: str, val: str, out: str = "bytes") -> str:
    kind, arg = _parse_type(type_str)
    if kind == "prim":
        if arg == "u8":
            return f"append_u8({out}, {val});"
        if arg == "bool":
            return f"append_bool({out}, {val});"
        if arg == "u32":
            return f"append_u32({out}, static_cast<uint32_t>({val}));"
        if arg == "i32":
            return f"append_u32({out}, static_cast<uint32_t>(static_cast<int32_t>({val})));"
        if arg == "f64":
            return f"{{ uint64_t bits = 0; std::memcpy(&bits, &{val}, sizeof(bits)); append_u64({out}, bits); }}"
        if arg == "string":
            return f"append_string({out}, {val});"
    if kind == "enum":
        tag_fn = {
            "leaf": "leaf_tag",
            "library": "lib_tag",
            "suffix": "suffix_tag",
            "transform": "transform_tag",
            "block": "block_tag",
        }[arg]
        return f"append_u8({out}, {tag_fn}({val}));"
    if kind == "list":
        ik, ia = _parse_type(arg)
        if ia == "Expr":
            return f"append_expr_list({out}, {val});"
        if ia == "Stmt":
            return f"append_stmt_list({out}, {val});"
        if ia == "string":
            return f"append_strings({out}, {val});"
        if ia == "bool":
            return f"append_bools({out}, {val});"
        if ia == "UnsizedView":
            return f"append_list({out}, {val}, append_view);"
        if ia == "PrintItem":
            return f"append_list({out}, {val}, append_print_item);"
        if ia == "FunAnnotation":
            return f"append_list({out}, {val}, append_fun_annotation);"
        if ia == "TupleSlot":
            return f"append_list({out}, {val}, append_tuple_slot);"
        if ia == "TupleLeaf":
            return f"append_list({out}, {val}, append_tuple_leaf);"
        if ia == "InterfaceType":
            return f"append_list({out}, {val}, append_interface_type);"
        raise ValueError(f"unsupported C++ write list {type_str!r}")
    if kind == "ref":
        fn = {
            "UnsizedView": "append_view",
            "FunctionType": "append_function_type",
            "Transform": "append_transform",
            "SizedType": "append_sized",
            "InterfaceType": "append_interface_type",
            "PrintItem": "append_print_item",
            "Expr": "append_expr",
            "Stmt": "append_stmt",
        }[arg]
        return f"{fn}({out}, {val});"
    raise ValueError(f"unsupported C++ write type {type_str!r}")


def _cpp_tag_fn(spec: dict, table_name: str, fn_name: str, cpp_type: str, cpp_prefix: str, fallback: str) -> List[str]:
    wire_prefix = CPP_PREFIX[table_name]
    lines = [f"inline uint8_t {fn_name}({cpp_type} value) {{"]
    lines.append("  switch (value) {")
    for entry in spec["tables"][table_name]:
        name = entry["name"]
        if (table_name, name) in CPP_ENUM_SPECIAL:
            continue
        lines.append(f"    case {cpp_prefix}{name}:")
        lines.append(f"      return mir::wire::k{wire_prefix}{name};")
    lines.extend(["  }", f"  return mir::wire::k{wire_prefix}{fallback};", "}", ""])
    return lines


def render_cpp_writer_inc(spec: dict) -> str:
    schema = spec["schema"]
    records = schema["records"]
    variants = schema["variants"]

    lines = [
        "// Generated by compiler/portable_ir/gen_wire_tags.py from wire_spec.json.",
        "// Do not edit by hand.",
        "",
    ]
    lines.extend(_cpp_tag_fn(spec, "leaf", "leaf_tag", "mir::UnsizedLeaf", "mir::UnsizedLeaf::", "Unknown"))
    lines.extend(_cpp_tag_fn(spec, "library", "lib_tag", "mir::Expr::Lib", "mir::Expr::Lib::", "StanLib"))
    lines.extend(_cpp_tag_fn(spec, "suffix", "suffix_tag", "mir::FnSuffix", "mir::FnSuffix::", "Plain"))
    lines.extend(_cpp_tag_fn(spec, "expr", "expr_tag", "mir::Expr::Kind", "mir::Expr::", "Unsupported"))
    lines.extend(_cpp_tag_fn(spec, "transform", "transform_tag", "mir::Transform::Kind", "mir::Transform::", "Unsupported"))
    lines.extend(
        [
            "inline uint8_t stmt_tag(mir::Stmt::Kind kind, bool jacobian) {",
            "  if (jacobian) return mir::wire::kStmtJacobianPE;",
            "  switch (kind) {",
        ]
    )
    for entry in spec["tables"]["stmt"]:
        if entry["name"] == "JacobianPE":
            continue
        lines.append(f"    case mir::Stmt::{entry['name']}:")
        lines.append(f"      return mir::wire::kStmt{entry['name']};")
    lines.extend(["  }", "  return mir::wire::kStmtUnsupported;", "}", ""])
    lines.extend(_cpp_tag_fn(spec, "block", "block_tag", "mir::OutputVar::Block", "mir::OutputVar::Block::", "Parameters"))

    # UnsizedView
    lines.append("inline void append_view(std::string& bytes, const mir::UnsizedView& value) {")
    for f in records["UnsizedView"]:
        lines.append(f"  {_cpp_write_expr(f['type'], 'value.' + f['name'])}")
    lines.extend(["}", ""])

    # FunctionType
    lines.append("inline void append_function_type(std::string& bytes, const mir::FunctionType& value) {")
    for f in records["FunctionType"]:
        lines.append(f"  {_cpp_write_expr(f['type'], 'value.' + f['name'])}")
    lines.extend(["}", ""])

    # Forward decls
    lines.extend(
        [
            "inline void append_expr(std::string& bytes, const mir::Expr& value);",
            "inline void append_stmt(std::string& bytes, const mir::Stmt& value);",
            "",
            "inline void append_expr_list(std::string& bytes, const std::vector<mir::Expr>& values) {",
            "  append_list(bytes, values, [](std::string& out, const mir::Expr& expression) {",
            "    append_expr(out, expression);",
            "  });",
            "}",
            "",
            "inline void append_stmt_list(std::string& bytes, const std::vector<mir::Stmt>& values) {",
            "  append_list(bytes, values, [](std::string& out, const mir::Stmt& statement) {",
            "    append_stmt(out, statement);",
            "  });",
            "}",
            "",
        ]
    )

    # Expr
    expr_var = variants["Expr"]
    lines.extend(
        [
            "inline void append_expr(std::string& bytes, const mir::Expr& value) {",
            "  append_u8(bytes, expr_tag(value.kind));",
            "  switch (value.kind) {",
        ]
    )
    expr_args_cases: List[str] = []
    for entry in spec["tables"]["expr"]:
        cname = entry["name"]
        fields, _ = _case_fields(expr_var["cases"][cname])
        if (
            len(fields) == 1
            and fields[0]["name"] == "args"
            and fields[0]["type"] == "list<Expr>"
        ):
            expr_args_cases.append(cname)
        elif not fields:
            lines.append(f"    case mir::Expr::{cname}:")
            lines.append("      break;")
        else:
            lines.append(f"    case mir::Expr::{cname}:")
            for f in fields:
                fname, ftype = f["name"], f["type"]
                if ftype.startswith("optional<"):
                    inner = ftype[9:-1]
                    lines.append(f"      append_bool(bytes, value.{fname}.has_value());")
                    lines.append(
                        f"      if (value.{fname}) {_cpp_write_expr(inner, '*value.' + fname)}"
                    )
                else:
                    lines.append(f"      {_cpp_write_expr(ftype, 'value.' + fname)}")
            lines.append("      break;")
    for cname in expr_args_cases:
        lines.append(f"    case mir::Expr::{cname}:")
    lines.extend(["      append_expr_list(bytes, value.args);", "      break;", "  }"])
    for f in expr_var["suffix"]:
        lines.append(f"  {_cpp_write_expr(f['type'], 'value.' + f['name'])}")
    lines.extend(["}", ""])

    # Transform
    lines.append("inline void append_transform(std::string& bytes, const mir::Transform& value) {")
    for f in records["Transform"]:
        lines.append(f"  {_cpp_write_expr(f['type'], 'value.' + f['name'])}")
    lines.extend(
        [
            "}",
            "",
            "inline void append_optional_transform(std::string& bytes, const std::optional<mir::Transform>& value) {",
            "  append_bool(bytes, value.has_value());",
            "  if (value) append_transform(bytes, *value);",
            "}",
            "",
        ]
    )

    # SizedType & InterfaceType
    lines.append("inline void append_sized(std::string& bytes, const mir::SizedType& value) {")
    for f in records["SizedType"]:
        lines.append(f"  {_cpp_write_expr(f['type'], 'value.' + f['name'])}")
    lines.extend(
        [
            "}",
            "",
            "inline void append_interface_type(std::string& bytes, const mir::detail::TupleType& value) {",
            "  append_sized(bytes, value.type);",
            "  if (mir::detail::is_tuple(value.type))",
            "    append_list(bytes, value.components, append_interface_type);",
            "}",
            "",
        ]
    )

    # PrintItem
    lines.extend(
        [
            "inline void append_print_item(std::string& bytes, const mir::PrintItem& item) {",
            "  const bool is_tuple = item.kind == mir::PrintItem::Kind::Tuple;",
            "  append_u8(bytes, is_tuple ? mir::wire::kPrintItemTuple : mir::wire::kPrintItemArg);",
            "  if (is_tuple) {",
        ]
    )
    for f in _case_fields(variants["PrintItem"]["cases"]["Tuple"])[0]:
        lines.append(f"    {_cpp_write_expr(f['type'], 'item.' + f['name'])}")
    lines.extend(["  }", "}", ""])

    # Stmt
    stmt_var = variants["Stmt"]
    payload_var = variants["StmtPayload"]
    lines.extend(
        [
            "inline void append_stmt(std::string& bytes, const mir::Stmt& value) {",
            "  append_u8(bytes, stmt_tag(value.kind, value.jacobian));",
            "  switch (value.kind) {",
        ]
    )
    emitted: set[str] = set()
    for entry in spec["tables"]["stmt"]:
        cname = entry["name"]
        if cname == "JacobianPE" or cname in emitted:
            continue
        fields, _ = _case_fields(stmt_var["cases"][cname])
        if cname == "Block":
            lines.append("    case mir::Stmt::Block:")
            lines.append("    case mir::Stmt::SList:")
            emitted.update(("Block", "SList"))
            for f in fields:
                lines.append(f"      {_cpp_write_expr(f['type'], 'value.' + f['name'])}")
            lines.append("      break;")
        elif cname == "IfElse":
            lines.append("    case mir::Stmt::IfElse:")
            lines.append("    case mir::Stmt::While:")
            emitted.update(("IfElse", "While"))
            for f in fields:
                lines.append(f"      {_cpp_write_expr(f['type'], 'value.' + f['name'])}")
            lines.append("      break;")
        elif cname == "Break":
            lines.append("    case mir::Stmt::Break:")
            lines.append("    case mir::Stmt::Continue:")
            lines.append("      break;")
            emitted.update(("Break", "Continue"))
        elif cname == "Skip":
            lines.append("    case mir::Stmt::Skip:")
            lines.append("    case mir::Stmt::Unsupported:")
            lines.append("      append_string(bytes, value.raw);")
            lines.append("      break;")
            emitted.update(("Skip", "Unsupported"))
        elif cname == "Decl":
            lines.append("    case mir::Stmt::Decl:")
            for f in fields:
                fname, ftype = f["name"], f["type"]
                if fname == "decl_type":
                    lines.extend(
                        [
                            "      if (!value.decl_type.base.empty() ||",
                            "          value.decl_type.unsized.leaf == mir::UnsizedLeaf::Unknown) {",
                            "        append_u8(bytes, mir::wire::kDeclTypeSized);",
                            "        append_sized(bytes, value.decl_type);",
                            "      } else {",
                            "        append_u8(bytes, mir::wire::kDeclTypeUnsized);",
                            "        append_view(bytes, value.decl_type.unsized);",
                            "        append_string(bytes, value.decl_type.raw);",
                            "      }",
                        ]
                    )
                elif fname == "init":
                    lines.append("      append_bool(bytes, value.has_init);")
                    lines.append("      if (value.has_init) append_expr(bytes, value.init);")
                elif fname == "read_transform":
                    lines.append("      append_optional_transform(bytes, value.read_transform);")
                else:
                    lines.append(f"      {_cpp_write_expr(ftype, 'value.' + fname)}")
            lines.append("      break;")
            emitted.add(cname)
        elif cname == "Assignment":
            lines.append("    case mir::Stmt::Assignment:")
            for f in fields:
                val = "value.lhs_idx" if f["name"] == "lhs_indices" else "value." + f["name"]
                lines.append(f"      {_cpp_write_expr(f['type'], val)}")
            lines.append("      break;")
            emitted.add(cname)
        elif cname == "NRFunApp":
            lines.append("    case mir::Stmt::NRFunApp:")
            for f in fields:
                fname, ftype = f["name"], f["type"]
                if fname == "args":
                    continue
                elif fname == "payload":
                    lines.extend(
                        [
                            '      if (mir::internal_name(value) == "FnCheck" ||',
                            '          mir::internal_name(value) == "FnWriteParam") {',
                            '        const bool check = mir::internal_name(value) == "FnCheck";',
                            "        const std::vector<mir::Expr> args =",
                            "            value.fn_args.empty()",
                            "                ? std::vector<mir::Expr>{}",
                            "                : std::vector<mir::Expr>(value.fn_args.begin() + 1,",
                            "                                         value.fn_args.end());",
                            "        append_expr_list(bytes, args);",
                            "        append_u8(bytes, check ? mir::wire::kStmtPayloadCheck",
                            "                               : mir::wire::kStmtPayloadWriteParam);",
                            "        if (check) {",
                        ]
                    )
                    for pf in _case_fields(payload_var["cases"]["Check"])[0]:
                        if pf["name"] == "check_transform":
                            lines.append(
                                "          append_transform(bytes, value.check_transform.value_or(mir::Transform{}));"
                            )
                        elif pf["name"] == "value":
                            continue
                        else:
                            lines.append(f"          {_cpp_write_expr(pf['type'], 'value.' + pf['name'])}")
                    lines.append("        } else {")
                    for pf in _case_fields(payload_var["cases"]["WriteParam"])[0]:
                        if pf["name"] == "write_transform":
                            lines.append("          append_optional_transform(bytes, value.write_transform);")
                        elif pf["name"] == "value":
                            continue
                        else:
                            lines.append(f"          {_cpp_write_expr(pf['type'], 'value.' + pf['name'])}")
                    lines.extend(
                        [
                            "        }",
                            "        append_expr(bytes, value.fn_args.empty() ? mir::Expr{} : value.fn_args.front());",
                            "      } else {",
                            "        append_expr_list(bytes, value.fn_args);",
                            "        append_u8(bytes, value.print_layout.empty()",
                            "                             ? mir::wire::kStmtPayloadNone",
                            "                             : mir::wire::kStmtPayloadPrintLayout);",
                            "        if (!value.print_layout.empty())",
                            "          append_list(bytes, value.print_layout, append_print_item);",
                            "      }",
                        ]
                    )
                else:
                    lines.append(f"      {_cpp_write_expr(ftype, 'value.' + fname)}")
            lines.append("      break;")
            emitted.add(cname)
        elif cname == "Return":
            lines.append("    case mir::Stmt::Return:")
            lines.append(
                "      append_expr_list(bytes, value.has_init ? std::vector<mir::Expr>{value.rhs} : value.fn_args);"
            )
            lines.append("      append_string(bytes, value.raw);")
            lines.append("      break;")
            emitted.add(cname)
        elif cname == "MultiAssign":
            lines.append("    case mir::Stmt::MultiAssign:")
            lines.append(
                "      append_list(bytes, value.fn_args, [](std::string& out, const mir::Expr& target) { append_string(out, target.name); });"
            )
            lines.append("      append_expr(bytes, value.rhs);")
            lines.append("      append_string(bytes, value.raw);")
            lines.append("      break;")
            emitted.add(cname)
        else:
            lines.append(f"    case mir::Stmt::{cname}:")
            for f in fields:
                lines.append(f"      {_cpp_write_expr(f['type'], 'value.' + f['name'])}")
            lines.append("      break;")
            emitted.add(cname)

    lines.extend(["  }", "}", ""])

    # FunAnnotation & FunDef
    lines.append("inline void append_fun_annotation(std::string& bytes, const mir::FunAnnotation& annotation) {")
    for f in records["FunAnnotation"]:
        lines.append(f"  {_cpp_write_expr(f['type'], 'annotation.' + f['name'])}")
    lines.extend(["}", ""])

    lines.append("inline void append_fun(std::string& bytes, const mir::FunDef& value, int version = mir::wire::kVersion) {")
    for f in records["FunDef"]:
        if f.get("min_version", 5) >= 6:
            lines.append("  if (version < mir::wire::kVersion) return;")
        lines.append(f"  {_cpp_write_expr(f['type'], 'value.' + f['name'])}")
    lines.extend(["}", ""])

    # TupleSlot & TupleLeaf
    lines.append("inline void append_tuple_slot(std::string& bytes, const mir::detail::TupleSlot& slot) {")
    for f in records["TupleSlot"]:
        lines.append(f"  {_cpp_write_expr(f['type'], 'slot.' + f['name'])}")
    lines.extend(["}", ""])

    lines.append("inline void append_tuple_leaf(std::string& bytes, const mir::detail::WireTupleLeaf& leaf) {")
    for f in records["TupleLeaf"]:
        lines.append(f"  {_cpp_write_expr(f['type'], 'leaf.' + f['name'])}")
    lines.extend(["}", ""])

    # write_portable
    lines.extend(
        [
            "inline std::string write_portable(const mir::Program& value,",
            "                                  const WireTuples& tuples = {},",
            "                                  int version = mir::wire::kVersion) {",
            "  const auto append_type = [&](std::string& out, const std::string& name,",
            "                               const mir::SizedType& type) {",
            "    const auto found = tuples.types.find(name);",
            "    if (found != tuples.types.end())",
            "      append_interface_type(out, found->second);",
            "    else",
            "      append_sized(out, type);",
            "  };",
            "  std::string payload;",
        ]
    )
    for f in records["Program"]:
        fname, ftype = f["name"], f["type"]
        if fname == "input_vars":
            lines.extend(
                [
                    "  append_u32(payload, static_cast<uint32_t>(value.input_vars.size()));",
                    "  for (const auto& input : value.input_vars) {",
                    "    append_string(payload, input.first);",
                    "    append_type(payload, input.first, input.second);",
                    "  }",
                ]
            )
        elif fname == "fun_defs":
            lines.extend(
                [
                    "  append_list(payload, value.fun_defs,",
                    "              [&](std::string& out, const mir::FunDef& definition) {",
                    "                append_fun(out, definition, version);",
                    "              });",
                ]
            )
        elif fname == "output_vars":
            lines.extend(
                [
                    "  append_list(payload, value.output_vars,",
                    "              [&](std::string& out, const mir::OutputVar& var) {",
                ]
            )
            for of in records["OutputVar"]:
                ofname, oftype = of["name"], of["type"]
                if ofname == "constrained_type":
                    lines.append("                append_type(out, var.name, var.type);")
                else:
                    lines.append(f"                {_cpp_write_expr(oftype, 'var.' + ofname, 'out')}")
            lines.append("              });")
        elif fname == "tuple_leaves":
            lines.append(f"  {_cpp_write_expr(ftype, 'tuples.leaves', 'payload')}")
        else:
            lines.append(f"  {_cpp_write_expr(ftype, 'value.' + fname, 'payload')}")
    lines.extend(["  return wire_envelope(payload, version);", "}", ""])
    return "\n".join(lines)


def _py_read_expr(type_str: str, r: str = "r") -> str:
    kind, arg = _parse_type(type_str)
    if kind == "prim":
        return {"u8": f"{r}.u8()", "bool": f"{r}.boolean()", "u32": f"{r}.u32()", "i32": f"{r}.i32()", "f64": f"{r}.f64()", "string": f"{r}.string()"}[arg]
    if kind == "enum":
        return f'{r}.tag({PY_TAG_CONST[arg]}, "{PY_ENUM_LABELS[arg]}")'
    if kind == "list":
        inner = _py_read_expr(arg, r)
        return f"{r}.read_list(lambda: {inner})"
    if kind == "ref":
        fn = {
            "UnsizedView": "read_view",
            "FunctionType": "read_function_type",
            "Transform": "read_transform",
            "SizedType": "read_sized_strict",
            "InterfaceType": "read_interface_type",
            "DeclType": "read_decl_type",
            "PrintItem": "read_print_item",
            "Expr": "read_expr",
            "Stmt": "read_stmt",
            "FunAnnotation": "read_fun_annotation",
            "FunDef": "read_fun",
            "OutputVar": "read_output_var",
            "TupleSlot": "read_tuple_slot",
            "TupleLeaf": "read_tuple_leaf",
        }[arg]
        return f"{fn}({r})"
    raise ValueError(f"unsupported Python read type {type_str!r}")


def _py_write_expr(type_str: str, val: str, w: str = "w") -> str:
    kind, arg = _parse_type(type_str)
    if kind == "prim":
        return f"{w}.{arg}({val})"
    if kind == "enum":
        return f"{w}.u8({PY_TAG_CONST[arg]}_BY_NAME[{val}])"
    if kind == "list":
        inner = _py_write_expr(arg, "item", w)
        return f"{w}.write_list({val}, lambda item: {inner})"
    if kind == "ref":
        fn = {
            "UnsizedView": "write_view",
            "FunctionType": "write_function_type",
            "Transform": "write_transform",
            "SizedType": "write_sized_type",
            "InterfaceType": "write_interface_type",
            "DeclType": "write_decl_type",
            "PrintItem": "write_print_item",
            "Expr": "write_expr",
            "Stmt": "write_stmt",
            "FunAnnotation": "write_fun_annotation",
            "FunDef": "write_fun_def",
            "OutputVar": "write_output_var",
            "TupleSlot": "write_tuple_slot",
            "TupleLeaf": "write_tuple_leaf",
        }[arg]
        return f"{fn}({w}, {val})"
    raise ValueError(f"unsupported Python write type {type_str!r}")


def render_python_wire(spec: dict) -> str:
    schema = spec["schema"]
    records = schema["records"]
    variants = schema["variants"]

    lines = [
        '"""Generated by compiler/portable_ir/gen_wire_tags.py from wire_spec.json.',
        "",
        "Do not edit by hand.",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        "import base64",
        "import dataclasses",
        "import struct",
        "from typing import Callable, Dict, List, Optional, Sequence, Tuple, TypeVar",
        "",
        f"VERSION: int = {spec['version']}",
        f"MIN_VERSION: int = {spec['min_version']}",
        f"MAGIC_SIZE: int = {spec['magic_size']}",
        f'MAGIC_V5: str = "{spec["magic_v5"]}"',
        f'MAGIC_V6: str = "{spec["magic_v6"]}"',
        f"ENVELOPE_MAX_PAYLOAD_BYTES: int = {spec['envelope_max_payload_bytes']}",
        "",
        "_T = TypeVar(\"_T\")",
        "",
    ]

    # Tag tables
    for table_name, entries in spec["tables"].items():
        names = ", ".join(repr(e["name"]) for e in entries)
        const_name = table_name.upper() + "_TAGS" if table_name != "library" else "LIB_TAGS"
        if table_name in ("decl_type", "print_item", "stmt_payload"):
            by_name = ", ".join(f'{e["name"]!r}: {e["tag"]}' for e in entries)
            lines.append(f"{table_name.upper()}: Dict[str, int] = {{{by_name}}}")
        else:
            lines.append(f"{const_name}: Tuple[str, ...] = ({names},)")
            by_name = ", ".join(f'{e["name"]!r}: {e["tag"]}' for e in entries)
            lines.append(f"{const_name}_BY_NAME: Dict[str, int] = {{{by_name}}}")
    lines.append("")

    # Dataclasses
    lines.extend(
        [
            "@dataclasses.dataclass(frozen=True)",
            "class UnsizedView:",
            "    depth: int",
            "    leaf: str",
            "",
            "",
            "@dataclasses.dataclass",
            "class FunctionType:",
            "    args: List[UnsizedView]",
            "    suffix: str",
            "    propto: bool",
            "",
            "",
            "@dataclasses.dataclass",
            "class Expr:",
            "    kind: str",
            "    unsized: UnsizedView",
            "    data_only: bool",
            "    promoted: bool",
            "    raw: str",
            '    name: str = ""',
            "    lit_i: int = 0",
            "    lit_f: float = 0.0",
            '    lit_s: str = ""',
            '    fn_lib: str = ""',
            '    fn_suffix: str = ""',
            "    fn_propto: bool = False",
            "    fn_type: Optional[FunctionType] = None",
            "    args: List[Expr] = dataclasses.field(default_factory=list)",
            "",
            "",
            "@dataclasses.dataclass",
            "class Transform:",
            "    kind: str",
            "    args: List[Expr]",
            "    raw: str",
            "",
            "",
            "@dataclasses.dataclass",
            "class SizedType:",
            "    base: str",
            "    dims: List[Expr]",
            "    elem_base: str",
            "    raw: str",
            "    components: List[SizedType] = dataclasses.field(default_factory=list)",
            "",
            "",
            "@dataclasses.dataclass",
            "class DeclType:",
            "    is_sized: bool",
            "    sized: Optional[SizedType] = None",
            "    unsized: Optional[UnsizedView] = None",
            '    raw: str = ""',
            "",
            "",
            "@dataclasses.dataclass",
            "class PrintItem:",
            "    is_tuple: bool",
            "    depth: int = 0",
            "    components: List[PrintItem] = dataclasses.field(default_factory=list)",
            "",
            "",
            "@dataclasses.dataclass",
            "class Stmt:",
            "    kind: str",
            '    raw: str = ""',
            "    jacobian: bool = False",
            '    decl_id: str = ""',
            "    decl_type: Optional[DeclType] = None",
            "    decl_data_only: bool = False",
            "    has_init: bool = False",
            "    init: Optional[Expr] = None",
            "    read_transform: Optional[Transform] = None",
            "    read_dims: List[Expr] = dataclasses.field(default_factory=list)",
            '    lhs: str = ""',
            "    lhs_indices: List[Expr] = dataclasses.field(default_factory=list)",
            "    rhs: Optional[Expr] = None",
            "    target: Optional[Expr] = None",
            "    body: List[Stmt] = dataclasses.field(default_factory=list)",
            '    loopvar: str = ""',
            "    lower: Optional[Expr] = None",
            "    upper: Optional[Expr] = None",
            "    cond: Optional[Expr] = None",
            '    fn_lib: str = ""',
            '    fn_name: str = ""',
            '    fn_suffix: str = ""',
            "    args: List[Expr] = dataclasses.field(default_factory=list)",
            "    check_transform: Optional[Transform] = None",
            '    check_var_name: str = ""',
            "    write_transform: Optional[Transform] = None",
            "    print_layout: List[PrintItem] = dataclasses.field(default_factory=list)",
            "    values: List[Expr] = dataclasses.field(default_factory=list)",
            "    targets: List[str] = dataclasses.field(default_factory=list)",
            "    call: Optional[Expr] = None",
            "",
            "",
            "@dataclasses.dataclass",
            "class FunAnnotation:",
            "    name: str",
            "    args: List[str]",
            "",
            "",
            "@dataclasses.dataclass",
            "class FunDef:",
            "    name: str",
            "    arg_names: List[str]",
            "    arg_views: List[UnsizedView]",
            "    arg_data_only: List[bool]",
            "    results: List[UnsizedView]",
            "    body: List[Stmt]",
            "    annotations: List[FunAnnotation]",
            "",
            "",
            "@dataclasses.dataclass",
            "class OutputVar:",
            "    name: str",
            "    block: str",
            "    constrained_type: SizedType",
            "    annotations: List[str]",
            "",
            "",
            "@dataclasses.dataclass(frozen=True)",
            "class TupleSlot:",
            "    before: int",
            "    component: int",
            "",
            "",
            "@dataclasses.dataclass",
            "class TupleLeaf:",
            "    variable: str",
            "    base: str",
            "    path: List[TupleSlot]",
            "",
            "",
            "@dataclasses.dataclass",
            "class Program:",
            "    input_vars: List[Tuple[str, SizedType]]",
            "    prepare_data: List[Stmt]",
            "    log_prob: List[Stmt]",
            "    generate_quantities: List[Stmt]",
            "    transformed_parameters_begin: int",
            "    generated_quantities_begin: int",
            "    fun_defs: List[FunDef]",
            "    output_vars: List[OutputVar]",
            "    transform_inits: List[Stmt]",
            "    tuple_leaves: List[TupleLeaf]",
            "",
            "",
            "def is_tuple_sized(sized: SizedType) -> bool:",
            '    return sized.base == "STuple" or sized.elem_base == "STuple"',
            "",
            "",
            "class Reader:",
            "    def __init__(self, data: bytes) -> None:",
            "        self.data = data",
            "        self.pos = 0",
            "",
            "    def fail(self, message: str) -> None:",
            '        raise ValueError(f"portable mir at byte {self.pos}: {message}")',
            "",
            "    def _take(self, n: int) -> bytes:",
            "        end = self.pos + n",
            "        if end > len(self.data):",
            '            self.fail("truncated input")',
            "        chunk = self.data[self.pos:end]",
            "        self.pos = end",
            "        return chunk",
            "",
            "    def u8(self) -> int:",
            "        return self._take(1)[0]",
            "",
            "    def boolean(self) -> bool:",
            "        value = self.u8()",
            "        if value > 1:",
            '            self.fail("boolean is not 0 or 1")',
            "        return value == 1",
            "",
            "    def u32(self) -> int:",
            '        return struct.unpack("<I", self._take(4))[0]',
            "",
            "    def i32(self) -> int:",
            '        return struct.unpack("<i", self._take(4))[0]',
            "",
            "    def f64(self) -> float:",
            '        return struct.unpack("<d", self._take(8))[0]',
            "",
            "    def string(self) -> str:",
            "        length = self.u32()",
            "        try:",
            '            return self._take(length).decode("utf-8")',
            "        except UnicodeDecodeError as exc:",
            '            self.fail(f"invalid UTF-8 string: {exc}")',
            "",
            "    def read_list(self, item_fn: Callable[[], _T]) -> List[_T]:",
            "        count = self.u32()",
            "        return [item_fn() for _ in range(count)]",
            "",
            "    def tag(self, table: Tuple[str, ...], label: str) -> str:",
            "        value = self.u8()",
            "        if value >= len(table):",
            '            self.fail(f"unknown {label} tag {value}")',
            "        return table[value]",
            "",
            "    def finish(self) -> None:",
            "        if self.pos != len(self.data):",
            '            self.fail(f"trailing bytes ({len(self.data) - self.pos})")',
            "",
            "",
            "def decode_envelope(text: str) -> Tuple[int, bytes]:",
            "    if len(text) < MAGIC_SIZE:",
            '        raise ValueError("portable mir: missing STANLI5 or STANLI6 header")',
            "    prefix = text[:MAGIC_SIZE]",
            "    if prefix == MAGIC_V6:",
            "        version = 6",
            "    elif prefix == MAGIC_V5:",
            "        version = 5",
            "    else:",
            '        raise ValueError(f"portable mir: unsupported header {prefix!r}")',
            "    encoded = text[MAGIC_SIZE:]",
            "    if len(encoded) % 4 != 0:",
            '        raise ValueError("portable mir: base64 length is not a multiple of 4")',
            "    try:",
            '        payload = base64.b64decode(encoded.encode("ascii"), validate=True)',
            "    except (UnicodeEncodeError, ValueError) as exc:",
            '        raise ValueError(f"portable mir: invalid base64 payload: {exc}") from exc',
            '    if base64.b64encode(payload).decode("ascii") != encoded:',
            '        raise ValueError("portable mir: non-canonical base64 payload")',
            "    return version, payload",
            "",
            "",
            "def encode_envelope(payload: bytes, version: int = VERSION) -> str:",
            "    if len(payload) > ENVELOPE_MAX_PAYLOAD_BYTES:",
            '        raise ValueError("portable mir: payload exceeds envelope limit")',
            "    magic = MAGIC_V5 if version < VERSION else MAGIC_V6",
            '    return magic + base64.b64encode(payload).decode("ascii")',
            "",
            "",
            "class Writer:",
            "    def __init__(self) -> None:",
            "        self.buf = bytearray()",
            "",
            "    def raw(self, data: bytes) -> None:",
            "        self.buf.extend(data)",
            "",
            "    def u8(self, value: int) -> None:",
            "        if value < 0 or value > 0xFF:",
            '            raise ValueError(f"invalid u8: {value}")',
            "        self.buf.append(value)",
            "",
            "    def bool(self, value: bool) -> None:",
            "        self.buf.append(1 if value else 0)",
            "",
            "    def u32(self, value: int) -> None:",
            '        self.buf.extend(struct.pack("<I", value))',
            "",
            "    def i32(self, value: int) -> None:",
            '        self.buf.extend(struct.pack("<i", value))',
            "",
            "    def f64(self, value: float) -> None:",
            '        self.buf.extend(struct.pack("<d", value))',
            "",
            "    def string(self, text: str) -> None:",
            '        data = text.encode("utf-8")',
            "        self.u32(len(data))",
            "        self.buf.extend(data)",
            "",
            "    def write_list(self, items: Sequence[_T], item_fn: Callable[[_T], None]) -> None:",
            "        self.u32(len(items))",
            "        for item in items:",
            "            item_fn(item)",
            "",
            "    def to_bytes(self) -> bytes:",
            "        return bytes(self.buf)",
            "",
            "    def envelope(self, version: int = VERSION) -> str:",
            "        return encode_envelope(bytes(self.buf), version=version)",
            "",
        ]
    )

    # Read functions
    lines.append("")
    lines.append("def read_view(r: Reader) -> UnsizedView:")
    for f in records["UnsizedView"]:
        lines.append(f"    {f['name']} = {_py_read_expr(f['type'])}")
    lines.append("    return UnsizedView(" + ", ".join(f["name"] for f in records["UnsizedView"]) + ")")
    lines.extend(["", "", "def read_function_type(r: Reader) -> FunctionType:"])
    for f in records["FunctionType"]:
        lines.append(f"    {f['name']} = {_py_read_expr(f['type'])}")
    lines.append("    return FunctionType(" + ", ".join(f["name"] for f in records["FunctionType"]) + ")")
    lines.extend(["", "", "def read_expr(r: Reader) -> Expr:"])
    lines.extend(
        [
            '    kind = r.tag(EXPR_TAGS, "expression")',
            '    name = ""',
            "    lit_i = 0",
            "    lit_f = 0.0",
            '    lit_s = ""',
            '    fn_lib = ""',
            '    fn_suffix = ""',
            "    fn_propto = False",
            "    fn_type: Optional[FunctionType] = None",
            "    args: List[Expr] = []",
        ]
    )
    expr_var = variants["Expr"]
    py_args_only: List[str] = []
    first_branch = True
    for entry in spec["tables"]["expr"]:
        cname = entry["name"]
        fields, reject = _case_fields(expr_var["cases"][cname])
        if (
            not reject
            and len(fields) == 1
            and fields[0]["name"] == "args"
            and fields[0]["type"] == "list<Expr>"
        ):
            py_args_only.append(cname)
            continue
        kw = "if" if first_branch else "elif"
        first_branch = False
        lines.append(f'    {kw} kind == "{cname}":')
        if reject:
            lines.append(f'        r.fail("{reject}")')
        elif not fields:
            lines.append("        pass")
        else:
            for f in fields:
                fname, ftype = f["name"], f["type"]
                target = "lit_f" if fname == "lit" else fname
                if ftype.startswith("optional<"):
                    inner = ftype[9:-1]
                    lines.append("        if r.boolean():")
                    lines.append(f"            {target} = {_py_read_expr(inner)}")
                    if cname == "Var" and fname == "fn_type":
                        lines.append("            fn_propto = fn_type.propto")
                else:
                    lines.append(f"        {target} = {_py_read_expr(ftype)}")
                    if cname == "LitInt" and fname == "lit_i":
                        lines.append("        lit_f = float(lit_i)")
    if py_args_only:
        lines.append("    else:")
        lines.append("        args = r.read_list(lambda: read_expr(r))")
    for f in expr_var["suffix"]:
        lines.append(f"    {f['name']} = {_py_read_expr(f['type'])}")
    lines.extend(
        [
            "    return Expr(",
            "        kind=kind,",
            "        unsized=unsized,",
            "        data_only=data_only,",
            "        promoted=promoted,",
            "        raw=raw,",
            "        name=name,",
            "        lit_i=lit_i,",
            "        lit_f=lit_f,",
            "        lit_s=lit_s,",
            "        fn_lib=fn_lib,",
            "        fn_suffix=fn_suffix,",
            "        fn_propto=fn_propto,",
            "        fn_type=fn_type,",
            "        args=args,",
            "    )",
            "",
            "",
            "def read_transform(r: Reader) -> Transform:",
        ]
    )
    for f in records["Transform"]:
        lines.append(f"    {f['name']} = {_py_read_expr(f['type'])}")
    lines.extend(
        [
            "    return Transform(kind, args, raw)",
            "",
            "",
            "def read_optional_transform(r: Reader) -> Optional[Transform]:",
            "    return read_transform(r) if r.boolean() else None",
            "",
            "",
            "def read_sized(r: Reader, allow_tuple: bool) -> SizedType:",
        ]
    )
    for f in records["SizedType"]:
        lines.append(f"    {f['name']} = {_py_read_expr(f['type'])}")
    lines.extend(
        [
            "    result = SizedType(base, dims, elem_base, raw)",
            "    if is_tuple_sized(result):",
            "        if not allow_tuple:",
            '            r.fail("a tuple type outside the input and output variables")',
            "        result.components = r.read_list(lambda: read_sized(r, allow_tuple=True))",
            "    return result",
            "",
            "",
            "def read_sized_strict(r: Reader) -> SizedType:",
            "    return read_sized(r, allow_tuple=False)",
            "",
            "",
            "def read_interface_type(r: Reader) -> SizedType:",
            "    return read_sized(r, allow_tuple=True)",
            "",
            "",
            "def read_decl_type(r: Reader) -> DeclType:",
            "    tag = r.u8()",
            '    if tag == DECL_TYPE["Sized"]:',
            "        return DeclType(is_sized=True, sized=read_sized_strict(r))",
            '    if tag == DECL_TYPE["Unsized"]:',
            "        return DeclType(is_sized=False, unsized=read_view(r), raw=r.string())",
            '    r.fail(f"unknown declaration-type tag {tag}")',
            "",
            "",
            "def read_print_item(r: Reader) -> PrintItem:",
            "    tag = r.u8()",
            '    if tag == PRINT_ITEM["Arg"]:',
            "        return PrintItem(is_tuple=False)",
            '    if tag == PRINT_ITEM["Tuple"]:',
        ]
    )
    for f in _case_fields(variants["PrintItem"]["cases"]["Tuple"])[0]:
        lines.append(f"        {f['name']} = {_py_read_expr(f['type'])}")
    lines.extend(
        [
            "        return PrintItem(is_tuple=True, depth=depth, components=components)",
            '    r.fail(f"unknown print-item tag {tag}")',
            "",
            "",
            "def read_stmt(r: Reader) -> Stmt:",
            '    kind = r.tag(STMT_TAGS, "statement")',
        ]
    )
    stmt_var = variants["Stmt"]
    payload_var = variants["StmtPayload"]
    for entry in spec["tables"]["stmt"]:
        cname = entry["name"]
        fields, _ = _case_fields(stmt_var["cases"][cname])
        if cname == "JacobianPE":
            lines.append('    if kind == "JacobianPE":')
            lines.append("        target = read_expr(r)")
            lines.append('        return Stmt(kind="TargetPE", jacobian=True, target=target, raw=r.string())')
        elif cname == "Decl":
            lines.append('    if kind == "Decl":')
            for f in fields:
                fname, ftype = f["name"], f["type"]
                if fname == "init":
                    lines.append("        has_init = r.boolean()")
                    lines.append("        init = read_expr(r) if has_init else None")
                elif fname == "read_transform":
                    lines.append("        read_tr = read_optional_transform(r)")
                else:
                    lines.append(f"        {fname} = {_py_read_expr(ftype)}")
            lines.append("        return Stmt(kind=kind, decl_id=decl_id, decl_type=decl_type, decl_data_only=decl_data_only, has_init=has_init, init=init, read_transform=read_tr, read_dims=read_dims, raw=raw)")
        elif cname == "NRFunApp":
            lines.append('    if kind == "NRFunApp":')
            for f in fields:
                fname, ftype = f["name"], f["type"]
                if fname == "payload":
                    lines.extend(
                        [
                            "        payload = r.u8()",
                            "        check_transform = None",
                            '        check_var_name = ""',
                            "        write_transform = None",
                            "        print_layout: List[PrintItem] = []",
                            '        internal = fn_name if fn_lib == "Internal" else ""',
                            '        prints = internal in ("FnPrint", "FnReject", "FnFatalError")',
                            "        expected = (",
                            '            STMT_PAYLOAD["Check"]',
                            '            if internal == "FnCheck"',
                            '            else STMT_PAYLOAD["WriteParam"]',
                            '            if internal == "FnWriteParam"',
                            '            else STMT_PAYLOAD["PrintLayout"]',
                            '            if prints and payload == STMT_PAYLOAD["PrintLayout"]',
                            '            else STMT_PAYLOAD["None"]',
                            "        )",
                            "        if payload != expected:",
                            '            r.fail("statement payload does not match its function")',
                            '        if payload == STMT_PAYLOAD["PrintLayout"]:',
                        ]
                    )
                    for pf in _case_fields(payload_var["cases"]["PrintLayout"])[0]:
                        lines.append(f"            {pf['name']} = {_py_read_expr(pf['type'])}")
                    lines.append('        elif payload == STMT_PAYLOAD["Check"]:')
                    for pf in _case_fields(payload_var["cases"]["Check"])[0]:
                        if pf["name"] == "value":
                            lines.append("            args.insert(0, read_expr(r))")
                        else:
                            lines.append(f"            {pf['name']} = {_py_read_expr(pf['type'])}")
                    lines.append('        elif payload == STMT_PAYLOAD["WriteParam"]:')
                    for pf in _case_fields(payload_var["cases"]["WriteParam"])[0]:
                        if pf["name"] == "value":
                            lines.append("            args.insert(0, read_expr(r))")
                        elif pf["name"] == "write_transform":
                            lines.append("            write_transform = read_optional_transform(r)")
                        else:
                            lines.append(f"            {pf['name']} = {_py_read_expr(pf['type'])}")
                else:
                    lines.append(f"        {fname} = {_py_read_expr(ftype)}")
            lines.append("        return Stmt(kind=kind, fn_lib=fn_lib, fn_name=fn_name, fn_suffix=fn_suffix, args=args, check_transform=check_transform, check_var_name=check_var_name, write_transform=write_transform, print_layout=print_layout, raw=raw)")
        elif cname in ("SList", "While", "Continue"):
            continue
        elif cname == "Block":
            lines.append('    if kind in ("Block", "SList"):')
            lines.append("        body = r.read_list(lambda: read_stmt(r))")
            lines.append("        return Stmt(kind=kind, body=body, raw=r.string())")
        elif cname == "IfElse":
            lines.append('    if kind in ("IfElse", "While"):')
            lines.append("        cond = read_expr(r)")
            lines.append("        body = r.read_list(lambda: read_stmt(r))")
            lines.append("        return Stmt(kind=kind, cond=cond, body=body, raw=r.string())")
        elif cname == "Break":
            lines.append('    if kind in ("Break", "Continue"):')
            lines.append("        return Stmt(kind=kind)")
        elif cname == "Skip":
            lines.append('    if kind == "Skip":')
            lines.append("        return Stmt(kind=kind, raw=r.string())")
        elif cname == "Unsupported":
            lines.append('    if kind == "Unsupported":')
            lines.append("        return Stmt(kind=kind, raw=r.string())")
        else:
            lines.append(f'    if kind == "{cname}":')
            for f in fields:
                lines.append(f"        {f['name']} = {_py_read_expr(f['type'])}")
            kwargs = ", ".join(f"{f['name']}={f['name']}" for f in fields)
            lines.append(f"        return Stmt(kind=kind, {kwargs})")
    lines.append('    r.fail(f"unknown statement kind {kind!r}")')

    # Remaining read functions
    lines.extend(["", "", "def read_fun_annotation(r: Reader) -> FunAnnotation:"])
    for f in records["FunAnnotation"]:
        lines.append(f"    {f['name']} = {_py_read_expr(f['type'])}")
    lines.append("    return FunAnnotation(name, args)")

    lines.extend(["", "", "def read_fun(r: Reader, version: int) -> FunDef:"])
    for f in records["FunDef"]:
        fname, ftype = f["name"], f["type"]
        if f.get("min_version", 5) >= 6:
            lines.append("    annotations: List[FunAnnotation] = []")
            lines.append("    if version >= VERSION:")
            lines.append(f"        {fname} = {_py_read_expr(ftype)}")
        else:
            lines.append(f"    {fname} = {_py_read_expr(ftype)}")
            if fname == "arg_data_only":
                lines.append("    if not (len(arg_names) == len(arg_views) == len(arg_data_only)):")
                lines.append('        r.fail("function argument field lengths disagree")')
    lines.append("    return FunDef(" + ", ".join(f["name"] for f in records["FunDef"]) + ")")

    lines.extend(["", "", "def read_output_var(r: Reader) -> OutputVar:"])
    for f in records["OutputVar"]:
        lines.append(f"    {f['name']} = {_py_read_expr(f['type'])}")
    lines.append("    return OutputVar(" + ", ".join(f["name"] for f in records["OutputVar"]) + ")")

    lines.extend(["", "", "def read_tuple_slot(r: Reader) -> TupleSlot:"])
    for f in records["TupleSlot"]:
        lines.append(f"    {f['name']} = {_py_read_expr(f['type'])}")
    lines.append("    return TupleSlot(" + ", ".join(f["name"] for f in records["TupleSlot"]) + ")")

    lines.extend(["", "", "def read_tuple_leaf(r: Reader) -> TupleLeaf:"])
    for f in records["TupleLeaf"]:
        lines.append(f"    {f['name']} = {_py_read_expr(f['type'])}")
    lines.append("    return TupleLeaf(" + ", ".join(f["name"] for f in records["TupleLeaf"]) + ")")

    lines.extend(
        [
            "",
            "",
            "def decode_program(text: str) -> Program:",
            '    """Decode a STANLI5:/STANLI6: portable MIR string into a Program tree."""',
            "    version, payload = decode_envelope(text)",
            "    r = Reader(payload)",
        ]
    )
    for f in records["Program"]:
        fname, ftype = f["name"], f["type"]
        if fname == "input_vars":
            lines.append("    input_vars = r.read_list(lambda: (r.string(), read_interface_type(r)))")
        elif fname == "fun_defs":
            lines.append("    fun_defs = r.read_list(lambda: read_fun(r, version))")
        else:
            lines.append(f"    {fname} = {_py_read_expr(ftype)}")
            if fname == "generated_quantities_begin":
                lines.append(
                    "    if transformed_parameters_begin > generated_quantities_begin or generated_quantities_begin > len(generate_quantities):"
                )
                lines.append('        r.fail("write_array section boundaries out of order")')
    lines.extend(
        [
            "    r.finish()",
            "    return Program(",
        ]
    )
    for f in records["Program"]:
        lines.append(f"        {f['name']}={f['name']},")
    lines.extend(["    )", ""])

    # Writer functions (both object-tree AND streaming helpers driven by wire_spec.json)
    lines.extend(["", "def write_view(w: Writer, value: UnsizedView) -> None:"])
    for f in records["UnsizedView"]:
        lines.append(f"    {_py_write_expr(f['type'], 'value.' + f['name'])}")

    lines.extend(["", "", "def write_function_type(w: Writer, value: FunctionType) -> None:"])
    for f in records["FunctionType"]:
        lines.append(f"    {_py_write_expr(f['type'], 'value.' + f['name'])}")

    lines.extend(["", "", "def write_expr_meta(w: Writer, unsized: UnsizedView, data_only: bool, promoted: bool, raw: str = \"\") -> None:"])
    for f in expr_var["suffix"]:
        lines.append(f"    {_py_write_expr(f['type'], f['name'])}")

    lines.extend(
        [
            "",
            "",
            'def write_expr_fun_app_head(w: Writer, name: str, n_args: int, fn_lib: str = "StanLib", fn_suffix: str = "Plain", fn_propto: bool = False) -> None:',
            '    w.u8(EXPR_TAGS_BY_NAME["FunApp"])',
            "    w.u8(LIB_TAGS_BY_NAME[fn_lib])",
            "    w.string(name)",
            "    w.u8(SUFFIX_TAGS_BY_NAME[fn_suffix])",
            "    w.bool(fn_propto)",
            "    w.u32(n_args)",
            "",
            "",
            "def write_expr(w: Writer, value: Expr) -> None:",
            "    w.u8(EXPR_TAGS_BY_NAME[value.kind])",
        ]
    )
    py_w_args: List[str] = []
    first_w = True
    for entry in spec["tables"]["expr"]:
        cname = entry["name"]
        fields, _ = _case_fields(expr_var["cases"][cname])
        if len(fields) == 1 and fields[0]["name"] == "args" and fields[0]["type"] == "list<Expr>":
            py_w_args.append(cname)
            continue
        kw = "if" if first_w else "elif"
        first_w = False
        lines.append(f'    {kw} value.kind == "{cname}":')
        if not fields:
            lines.append("        pass")
        else:
            for f in fields:
                fname, ftype = f["name"], f["type"]
                src = "value.lit_f" if fname == "lit" else "value." + fname
                if ftype.startswith("optional<"):
                    inner = ftype[9:-1]
                    lines.append(f"        w.bool({src} is not None)")
                    lines.append(f"        if {src} is not None:")
                    lines.append(f"            {_py_write_expr(inner, src)}")
                else:
                    lines.append(f"        {_py_write_expr(ftype, src)}")
    if py_w_args:
        lines.append("    else:")
        lines.append("        w.write_list(value.args, lambda item: write_expr(w, item))")
    lines.append("    write_expr_meta(w, value.unsized, value.data_only, value.promoted, value.raw)")

    lines.extend(["", "", "def write_transform(w: Writer, value: Transform) -> None:"])
    for f in records["Transform"]:
        lines.append(f"    {_py_write_expr(f['type'], 'value.' + f['name'])}")

    lines.extend(
        [
            "",
            "",
            "def write_optional_transform(w: Writer, value: Optional[Transform]) -> None:",
            "    w.bool(value is not None)",
            "    if value is not None:",
            "        write_transform(w, value)",
            "",
            "",
            "def write_sized_type(w: Writer, value: SizedType) -> None:",
        ]
    )
    for f in records["SizedType"]:
        lines.append(f"    {_py_write_expr(f['type'], 'value.' + f['name'])}")

    lines.extend(
        [
            "",
            "",
            "def write_interface_type(w: Writer, value: SizedType) -> None:",
            "    write_sized_type(w, value)",
            "    if is_tuple_sized(value):",
            "        w.write_list(value.components, lambda item: write_interface_type(w, item))",
            "",
            "",
            "def write_decl_type(w: Writer, value: DeclType) -> None:",
            "    if value.is_sized:",
            '        w.u8(DECL_TYPE["Sized"])',
            "        assert value.sized is not None",
            "        write_sized_type(w, value.sized)",
            "    else:",
            '        w.u8(DECL_TYPE["Unsized"])',
            "        assert value.unsized is not None",
            "        write_view(w, value.unsized)",
            "        w.string(value.raw)",
            "",
            "",
            "def write_print_item(w: Writer, value: PrintItem) -> None:",
            "    if value.is_tuple:",
            '        w.u8(PRINT_ITEM["Tuple"])',
            "        w.u8(value.depth)",
            "        w.write_list(value.components, lambda item: write_print_item(w, item))",
            "    else:",
            '        w.u8(PRINT_ITEM["Arg"])',
            "",
            "",
            "def write_stmt(w: Writer, value: Stmt) -> None:",
            '    tag_name = "JacobianPE" if value.jacobian else value.kind',
            "    w.u8(STMT_TAGS_BY_NAME[tag_name])",
        ]
    )
    for entry in spec["tables"]["stmt"]:
        cname = entry["name"]
        if cname == "JacobianPE":
            continue
        fields, _ = _case_fields(stmt_var["cases"][cname])
        if cname == "Decl":
            lines.append('    if value.kind == "Decl":')
            lines.append("        w.string(value.decl_id)")
            lines.append("        assert value.decl_type is not None")
            lines.append("        write_decl_type(w, value.decl_type)")
            lines.append("        w.bool(value.decl_data_only)")
            lines.append("        w.bool(value.has_init)")
            lines.append("        if value.has_init:")
            lines.append("            assert value.init is not None")
            lines.append("            write_expr(w, value.init)")
            lines.append("        write_optional_transform(w, value.read_transform)")
            lines.append("        w.write_list(value.read_dims, lambda item: write_expr(w, item))")
            lines.append("        w.string(value.raw)")
        elif cname == "NRFunApp":
            lines.extend(
                [
                    '    elif value.kind == "NRFunApp":',
                    "        w.u8(LIB_TAGS_BY_NAME[value.fn_lib])",
                    "        w.string(value.fn_name)",
                    "        w.u8(SUFFIX_TAGS_BY_NAME[value.fn_suffix])",
                    '        if value.fn_lib == "Internal" and value.fn_name in ("FnCheck", "FnWriteParam"):',
                    '            is_check = value.fn_name == "FnCheck"',
                    "            w.write_list(value.args[1:], lambda item: write_expr(w, item))",
                    '            w.u8(STMT_PAYLOAD["Check" if is_check else "WriteParam"])',
                    "            if is_check:",
                    "                assert value.check_transform is not None",
                    "                write_transform(w, value.check_transform)",
                    "                w.string(value.check_var_name)",
                    "            else:",
                    "                write_optional_transform(w, value.write_transform)",
                    "            write_expr(w, value.args[0])",
                    "        else:",
                    "            w.write_list(value.args, lambda item: write_expr(w, item))",
                    "            if value.print_layout:",
                    '                w.u8(STMT_PAYLOAD["PrintLayout"])',
                    "                w.write_list(value.print_layout, lambda item: write_print_item(w, item))",
                    "            else:",
                    '                w.u8(STMT_PAYLOAD["None"])',
                    "        w.string(value.raw)",
                ]
            )
        else:
            lines.append(f'    elif value.kind == "{cname}":')
            if not fields:
                lines.append("        pass")
            else:
                for f in fields:
                    lines.append(f"        {_py_write_expr(f['type'], 'value.' + f['name'])}")
    lines.append("    else:")
    lines.append('        raise ValueError(f"unknown statement kind: {value.kind!r}")')

    lines.extend(["", "", "def write_fun_annotation(w: Writer, value: FunAnnotation) -> None:"])
    for f in records["FunAnnotation"]:
        lines.append(f"    {_py_write_expr(f['type'], 'value.' + f['name'])}")

    lines.extend(["", "", "def write_fun_def(w: Writer, value: FunDef, version: int = VERSION) -> None:"])
    for f in records["FunDef"]:
        if f.get("min_version", 5) >= 6:
            lines.append("    if version < VERSION:")
            lines.append("        return")
        lines.append(f"    {_py_write_expr(f['type'], 'value.' + f['name'])}")

    lines.extend(["", "", "def write_output_var(w: Writer, value: OutputVar) -> None:"])
    for f in records["OutputVar"]:
        lines.append(f"    {_py_write_expr(f['type'], 'value.' + f['name'])}")

    lines.extend(["", "", "def write_tuple_slot(w: Writer, value: TupleSlot) -> None:"])
    for f in records["TupleSlot"]:
        lines.append(f"    {_py_write_expr(f['type'], 'value.' + f['name'])}")

    lines.extend(["", "", "def write_tuple_leaf(w: Writer, value: TupleLeaf) -> None:"])
    for f in records["TupleLeaf"]:
        lines.append(f"    {_py_write_expr(f['type'], 'value.' + f['name'])}")

    lines.extend(
        [
            "",
            "",
            "def encode_program(prog: Program, version: int = VERSION) -> str:",
            '    """Encode a Program tree as a canonical STANLI6: (or STANLI5:) envelope."""',
            "    w = Writer()",
        ]
    )
    for f in records["Program"]:
        fname, ftype = f["name"], f["type"]
        if fname == "input_vars":
            lines.append("    def _write_input(item: Tuple[str, SizedType]) -> None:")
            lines.append("        w.string(item[0])")
            lines.append("        write_interface_type(w, item[1])")
            lines.append("    w.write_list(prog.input_vars, _write_input)")
        elif fname == "fun_defs":
            lines.append("    w.write_list(prog.fun_defs, lambda item: write_fun_def(w, item, version))")
        else:
            lines.append(f"    {_py_write_expr(ftype, 'prog.' + fname)}")
    lines.extend(["    return w.envelope(version=version)", ""])

    # Raw-bytes streaming helpers (for huge deep-expression tests that avoid deep Python ASTs)
    lines.extend(
        [
            "",
            "def encode_program_bytes(",
            "    log_prob_stmts: Sequence[bytes],",
            "    outputs: Sequence[Tuple[str, str]],",
            "    generated_stmts: Sequence[bytes] = (),",
            "    first_generated: int = 0,",
            "    version: int = VERSION,",
            ") -> str:",
            '    """Encode a minimal program with pre-encoded statement byte blobs."""',
            "    w = Writer()",
            "    w.u32(0)  # input_vars",
            "    w.u32(0)  # prepare_data",
            "    w.write_list(log_prob_stmts, w.raw)",
            "    w.write_list(generated_stmts, w.raw)",
            "    w.u32(first_generated)",
            "    w.u32(first_generated)",
            "    w.u32(0)  # fun_defs",
            '    w.write_list(outputs, lambda pair: write_output_var(w, OutputVar(pair[0], pair[1], SizedType("SReal", [], "", ""), [])))',
            "    w.u32(0)  # transform_inits",
            "    w.u32(0)  # tuple_leaves",
            "    return w.envelope(version=version)",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail if generated files differ from wire_spec.json",
    )
    args = parser.parse_args()

    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    validate_spec(spec)
    outputs = [
        (OCAML_OUT, render_ocaml(spec)),
        (CPP_TAGS_OUT, render_cpp_tags(spec)),
        (CPP_READER_OUT, render_cpp_reader_inc(spec)),
        (CPP_WRITER_OUT, render_cpp_writer_inc(spec)),
        (PY_WIRE_OUT, render_python_wire(spec)),
    ]
    stale = []
    for path, content in outputs:
        if args.check:
            current = path.read_text(encoding="utf-8") if path.exists() else None
            if current != content:
                stale.append(path)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
    if stale:
        for path in stale:
            print(f"out of date: {path.relative_to(REPO)}", file=sys.stderr)
        print("run: python3 compiler/portable_ir/gen_wire_tags.py", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
