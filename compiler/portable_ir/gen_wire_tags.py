#!/usr/bin/env python3
"""Generate OCaml, C++, and Python Portable MIR wire tags and codecs.

Source of truth: compiler/portable_ir/wire_spec.json
Outputs:
  - compiler/ocaml/portable_mir_tags.ml
  - compiler/ocaml/portable_mir_gen.ml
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
OCAML_TAGS_OUT = REPO / "compiler" / "ocaml" / "portable_mir_tags.ml"
OCAML_GEN_OUT = REPO / "compiler" / "ocaml" / "portable_mir_gen.ml"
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

# (cpp_type, enum_prefix, array_name, diagnostic_label, tag_fn_name, fallback)
CPP_ENUMS = {
    "leaf": ("UnsizedLeaf", "UnsizedLeaf::", "kLeafTags", "unsized-view", "leaf_tag", "Unknown"),
    "library": ("Expr::Lib", "Expr::Lib::", "kLibraryTags", "function-library", "lib_tag", "StanLib"),
    "suffix": ("FnSuffix", "FnSuffix::", "kSuffixTags", "function-suffix", "suffix_tag", "Plain"),
    "expr": ("Expr::Kind", "Expr::", "kExprTags", "expression", "expr_tag", "Unsupported"),
    "transform": ("Transform::Kind", "Transform::", "kTransformTags", "transform", "transform_tag", "Unsupported"),
    "stmt": ("Stmt::Kind", "Stmt::", "kStmtTags", "statement", "stmt_tag", "Unsupported"),
    "block": ("OutputVar::Block", "OutputVar::Block::", "kBlockTags", "output-block", "block_tag", "Parameters"),
}

CPP_ENUM_SPECIAL = {("stmt", "JacobianPE"): "TargetPE"}

CPP_TYPES = {
    "UnsizedView": "UnsizedView",
    "FunctionType": "FunctionType",
    "Transform": "Transform",
    "SizedType": "SizedType",
    "InterfaceType": "TupleType",
    "DeclType": "SizedType",
    "PrintItem": "PrintItem",
    "Expr": "Expr",
    "Stmt": "Stmt",
    "FunAnnotation": "FunAnnotation",
    "FunDef": "FunDef",
    "OutputVar": "OutputVar",
    "TupleSlot": "TupleSlot",
    "TupleLeaf": "WireTupleLeaf",
    "string": "std::string",
    "bool": "bool",
}

CPP_READ_FN = {
    "UnsizedView": "read_view",
    "FunctionType": "read_function_type",
    "Transform": "read_transform",
    "SizedType": "read_sized",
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
}

CPP_WRITE_FN = {k: v.replace("read_", "append_", 1) for k, v in CPP_READ_FN.items()}

PY_TAG_CONST = {
    "leaf": "LEAF_TAGS",
    "library": "LIB_TAGS",
    "suffix": "SUFFIX_TAGS",
    "expr": "EXPR_TAGS",
    "transform": "TRANSFORM_TAGS",
    "stmt": "STMT_TAGS",
    "block": "BLOCK_TAGS",
}

PY_ENUM_LABELS = {k: v[3] for k, v in CPP_ENUMS.items()}
PRIMITIVES = {"u8", "bool", "u32", "i32", "f64", "string"}
BUILTIN_TYPES = {"InterfaceType"}

# OCaml Stanli_ir mapping hooks.
OCAML_ENUM_CTORS = {
    "leaf": (
        "Stanli_ir.",
        [
            ("Unknown", "Unknown"),
            ("Int", "Int"),
            ("Real", "Real"),
            ("Complex", "Complex"),
            ("Vector", "Vector"),
            ("RowVector", "RowVector"),
            ("Matrix", "Matrix"),
            ("ComplexVector", "ComplexVector"),
            ("ComplexRowVector", "ComplexRowVector"),
            ("ComplexMatrix", "ComplexMatrix"),
        ],
    ),
    "suffix": (
        "Stanli_ir.",
        [
            ("FnPlain", "Plain"),
            ("FnRng", "Rng"),
            ("FnLpdf", "Lpdf"),
            ("FnLpmf", "Lpmf"),
            ("FnTarget", "Target"),
            ("FnJacobian", "Jacobian"),
        ],
    ),
    "block": (
        "Stanli_ir.",
        [
            ("Parameters", "Parameters"),
            ("TransformedParameters", "TransformedParameters"),
            ("GeneratedQuantities", "GeneratedQuantities"),
        ],
    ),
}

OCAML_TRANSFORM_PATTERNS = {
    "Identity": ("Identity", [], '"Identity"'),
    "Lower": ("Lower arg", ["arg"], ""),
    "Upper": ("Upper arg", ["arg"], ""),
    "LowerUpper": ("LowerUpper (lo, hi)", ["lo", "hi"], ""),
    "Offset": ("Offset arg", ["arg"], ""),
    "Multiplier": ("Multiplier arg", ["arg"], ""),
    "OffsetMultiplier": ("OffsetMultiplier (off, mul)", ["off", "mul"], ""),
    "Simplex": ("Simplex", [], '"Simplex"'),
    "Ordered": ("Ordered", [], '"Ordered"'),
    "PositiveOrdered": ("PositiveOrdered", [], '"PositiveOrdered"'),
    "CholeskyCorr": ("CholeskyCorr", [], '"CholeskyCorr"'),
    "UnitVector": ("UnitVector", [], '"UnitVector"'),
    "SumToZero": ("SumToZero", [], '"SumToZero"'),
    "Correlation": ("Correlation", [], '"Correlation"'),
    "Covariance": ("Covariance", [], '"Covariance"'),
    "CholeskyCov": ("CholeskyCov", [], '"CholeskyCov"'),
    "StochasticColumn": ("StochasticColumn", [], '"StochasticColumn"'),
    "StochasticRow": ("StochasticRow", [], '"StochasticRow"'),
    "Unsupported": ("Unsupported raw", [], "raw"),
}

OCAML_RECORD_META = {
    "UnsizedView": ("Stanli_ir.unsized_view", "view", {}),
    "FunctionType": ("Stanli_ir.fun_type", "ft", {}),
    "FunAnnotation": ("Stanli_ir.fun_annotation", "a", {}),
    "FunDef": ("Stanli_ir.fun_def", "fn", {}),
    "InputVar": ("Stanli_ir.input_var", "v", {"type": "typ"}),
    "OutputVar": ("Stanli_ir.output_var", "v", {}),
    "TupleSlot": ("Stanli_ir.tuple_slot", "slot", {}),
    "TupleLeaf": ("Stanli_ir.tuple_leaf", "leaf", {}),
}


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
    spec: dict, fields: List[Dict[str, Any]], known_types: set[str], context: str
) -> None:
    tables = spec["tables"]
    seen: set[str] = set()
    for field in fields:
        name = field["name"]
        if name in seen:
            raise ValueError(f"duplicate field {name!r} in {context}")
        seen.add(name)
        kind, arg = _parse_type(field["type"])
        if kind in ("list", "optional"):
            ik, ia = _parse_type(arg)
            if ik == "enum" and ia not in tables:
                raise ValueError(f"unknown enum table {ia!r} in {context}.{name}")
            if ik == "ref" and ia not in known_types:
                raise ValueError(f"unknown type {ia!r} in {context}.{name}")
            if ik in ("list", "optional"):
                raise ValueError(f"nested container {field['type']!r} in {context}.{name}")
        elif kind == "enum" and arg not in tables:
            raise ValueError(f"unknown enum table {arg!r} in {context}.{name}")
        elif kind == "ref" and arg not in known_types:
            raise ValueError(f"unknown type {arg!r} in {context}.{name}")


def validate_spec(spec: dict) -> None:
    if spec["magic_size"] != len(spec["magic_v6"]):
        raise ValueError("magic_v6 must match magic_size")
    tables = spec["tables"]
    for table_name, entries in tables.items():
        if table_name not in OCAML_PREFIX or table_name not in CPP_PREFIX:
            raise ValueError(f"unknown table {table_name!r}")
        if not entries or [e["tag"] for e in entries] != list(range(len(entries))):
            raise ValueError(f"table {table_name!r} tags must be contiguous 0..n-1")
        if len({e["name"] for e in entries}) != len(entries):
            raise ValueError(f"duplicate name in table {table_name!r}")
    schema = spec.get("schema")
    if not schema:
        raise ValueError("missing schema section")
    known = set(schema["records"]) | set(schema["variants"]) | BUILTIN_TYPES
    for rec_name, fields in schema["records"].items():
        _validate_field_list(spec, fields, known, f"record {rec_name}")
    for var_name, var_spec in schema["variants"].items():
        tname = var_spec["table"]
        if tname not in tables:
            raise ValueError(f"variant {var_name!r} references unknown table {tname!r}")
        tnames = {e["name"] for e in tables[tname]}
        cnames = set(var_spec["cases"])
        if tnames != cnames:
            raise ValueError(f"variant {var_name!r} cases mismatch table {tname!r}")
        if "suffix" in var_spec:
            _validate_field_list(spec, var_spec["suffix"], known, f"variant {var_name}.suffix")
        for cname, cspec in var_spec["cases"].items():
            fields, _ = _case_fields(cspec)
            _validate_field_list(spec, fields, known, f"variant {var_name}.{cname}")
    limits = spec.get("limits")
    required_limits = (
        "max_input_bytes",
        "max_string_bytes",
        "max_total_string_bytes",
        "max_list_items",
        "max_total_list_items",
        "max_values",
    )
    if not isinstance(limits, dict):
        raise ValueError("missing limits section")
    for key in required_limits:
        if not isinstance(limits.get(key), int) or limits[key] <= 0:
            raise ValueError(f"limit {key!r} must be a positive integer")
    stmt_cases = schema["variants"]["Stmt"]["cases"]
    for a, b in (("Block", "SList"), ("IfElse", "While"), ("Break", "Continue"), ("Skip", "Unsupported")):
        if stmt_cases[a] != stmt_cases[b]:
            raise ValueError(f"Stmt.{a} and Stmt.{b} share emitter logic and must match in wire_spec.json")


# ---------------------------------------------------------------------------
# OCaml tags + schema-driven codec functor
# ---------------------------------------------------------------------------

def render_ocaml_tags(spec: dict) -> str:
    lines = [
        "(* Generated by compiler/portable_ir/gen_wire_tags.py from wire_spec.json.",
        "   Do not edit by hand. *)",
        "",
        f"let version = {spec['version']}",
        f"let magic_size = {spec['magic_size']}",
        f'let magic_v6 = "{spec["magic_v6"]}"',
        f"let envelope_max_payload_bytes = {spec['envelope_max_payload_bytes']}",
    ]
    for key, val in spec["limits"].items():
        lines.append(f"let {key} = {val}")
    for table_name, entries in spec["tables"].items():
        prefix = OCAML_PREFIX[table_name]
        lines.append("")
        lines.extend(f"let {prefix}_{snake_case(e['name'])} = {e['tag']}" for e in entries)
    lines.append("")
    return "\n".join(lines)


def _ocaml_write_expr(type_str: str, val: str) -> str:
    kind, arg = _parse_type(type_str)
    if kind == "prim":
        fn = {
            "u8": "W.add_u8",
            "bool": "W.add_bool",
            "u32": "W.add_u32",
            "i32": "W.add_i32",
            "f64": "W.add_i64_bits",
            "string": "W.add_string",
        }[arg]
        return f"{fn} w {val}"
    if kind == "enum":
        return f"W.add_u8 w ({arg}_tag {val})"
    if kind == "list":
        ik, ia = _parse_type(arg)
        item_fn = {
            "string": "W.add_string",
            "bool": "W.add_bool",
            "UnsizedView": "write_unsized_view",
            "Expr": "write_expr",
            "Stmt": "write_stmt",
            "PrintItem": "add_print_item",
            "FunAnnotation": "write_fun_annotation",
            "FunDef": "write_fun",
            "InputVar": "write_input_var",
            "OutputVar": "write_output_var",
            "TupleSlot": "write_tuple_slot",
            "TupleLeaf": "write_tuple_leaf",
        }.get(ia)
        if not item_fn:
            raise ValueError(f"unsupported OCaml list element type {arg!r}")
        return f"W.add_list {item_fn} w {val}"
    if kind == "optional":
        inner_fn = {
            "Expr": "write_expr",
            "Transform": "write_transform",
            "FunctionType": "write_function_type",
        }[arg]
        return f"W.add_optional {inner_fn} w {val}"
    if kind == "ref":
        fn = {
            "UnsizedView": "write_unsized_view",
            "FunctionType": "write_function_type",
            "Transform": "write_transform",
            "SizedType": "write_sized",
            "InterfaceType": "write_sized",
            "DeclType": "write_decl_type",
            "Expr": "write_expr",
            "StmtPayload": "write_payload",
        }[arg]
        return f"{fn} w {val}"
    raise ValueError(f"unsupported OCaml type {type_str!r}")


def _ocaml_emit_record(name: str, fields: List[Dict[str, Any]], rec: bool = False) -> List[str]:
    ty, param, rename = OCAML_RECORD_META[name]
    fn_name = {
        "UnsizedView": "write_unsized_view",
        "FunctionType": "write_function_type",
        "FunAnnotation": "write_fun_annotation",
        "FunDef": "write_fun",
        "InputVar": "write_input_var",
        "OutputVar": "write_output_var",
        "TupleSlot": "write_tuple_slot",
        "TupleLeaf": "write_tuple_leaf",
    }[name]
    kw = "let rec" if rec else "let"
    body = []
    for f in fields:
        attr = rename.get(f["name"], f["name"])
        body.append(f"    {_ocaml_write_expr(f['type'], param + '.' + attr)}")
    return [f"  {kw} {fn_name} w ({param} : {ty}) =", ";\n".join(body), ""]


def render_ocaml_gen(spec: dict) -> str:
    records = spec["schema"]["records"]
    variants = spec["schema"]["variants"]
    lines = [
        "(* Generated by compiler/portable_ir/gen_wire_tags.py from wire_spec.json.",
        "   Do not edit by hand. *)",
        "",
        "open Std",
        "",
        "module type WRITER = sig",
        "  type t",
        "  val add_u8 : t -> int -> unit",
        "  val add_u32 : t -> int -> unit",
        "  val add_i32 : t -> int32 -> unit",
        "  val add_i64_bits : t -> float -> unit",
        "  val add_string : t -> string -> unit",
        "  val add_empty_string : t -> unit",
        "  val add_bool : t -> bool -> unit",
        "  val add_list : (t -> 'a -> unit) -> t -> 'a list -> unit",
        "  val add_optional : (t -> 'a -> unit) -> t -> 'a option -> unit",
        "  val write_if_chain : write_expr:(t -> Stanli_ir.expr -> unit) -> write_stmt:(t -> Stanli_ir.stmt -> unit) -> t -> Stanli_ir.stmt -> unit",
        "end",
        "",
        "module Make (W : WRITER) = struct",
    ]
    for tbl, (mod_pfx, mapping) in OCAML_ENUM_CTORS.items():
        tag_pfx = OCAML_PREFIX[tbl]
        lines.append(f"  let {tbl}_tag = function")
        for i, (ctor, wire_name) in enumerate(mapping):
            head = f"{mod_pfx}{ctor}" if i == 0 else ctor
            lines.append(f"    | {head} -> Portable_mir_tags.{tag_pfx}_{snake_case(wire_name)}")
        lines.append("")

    lines.extend(_ocaml_emit_record("UnsizedView", records["UnsizedView"]))
    lines.extend(_ocaml_emit_record("FunctionType", records["FunctionType"]))

    # Expr meta (suffix)
    lines.append("  let write_expr_meta w (meta : Stanli_ir.expr_meta) =")
    lines.append(";\n".join(f"    {_ocaml_write_expr(f['type'], 'meta.' + f['name'])}" for f in variants["Expr"]["suffix"]))
    lines.extend([
        "",
        "  let write_fun_kind_header w = function",
        "    | Stanli_ir.StanLib (name, suffix) ->",
        "        W.add_u8 w Portable_mir_tags.lib_stan_lib;",
        "        W.add_string w name;",
        "        W.add_u8 w (suffix_tag suffix)",
        "    | Internal name ->",
        "        W.add_u8 w Portable_mir_tags.lib_internal;",
        "        W.add_string w name;",
        "        W.add_u8 w Portable_mir_tags.suffix_plain",
        "    | UserDefined (name, suffix) ->",
        "        W.add_u8 w Portable_mir_tags.lib_user_defined;",
        "        W.add_string w name;",
        "        W.add_u8 w (suffix_tag suffix)",
        "",
        "  let rec write_expr w (expr : Stanli_ir.expr) =",
        "    (match expr.desc with",
        "    | Stanli_ir.Var (name, ft) ->",
        "        W.add_u8 w Portable_mir_tags.expr_var;",
        "        W.add_string w name;",
        "        W.add_optional write_function_type w ft",
        "    | LitInt value ->",
        "        W.add_u8 w Portable_mir_tags.expr_lit_int;",
        "        W.add_i32 w value",
        "    | LitReal value ->",
        "        W.add_u8 w Portable_mir_tags.expr_lit_real;",
        "        W.add_i64_bits w value",
        "    | LitStr value ->",
        "        W.add_u8 w Portable_mir_tags.expr_lit_str;",
        "        W.add_string w value",
        "    | FunApp {kind; propto; args} ->",
        "        W.add_u8 w Portable_mir_tags.expr_fun_app;",
        "        write_fun_kind_header w kind;",
        "        W.add_bool w propto;",
        "        W.add_list write_expr w args",
        "    | Indexed args ->",
        "        W.add_u8 w Portable_mir_tags.expr_indexed;",
        "        W.add_list write_expr w args",
        "    | TernaryIf (c, t, f) ->",
        "        W.add_u8 w Portable_mir_tags.expr_ternary_if;",
        "        W.add_u32 w 3; write_expr w c; write_expr w t; write_expr w f",
        "    | EOr (lhs, rhs) ->",
        "        W.add_u8 w Portable_mir_tags.expr_e_or;",
        "        W.add_u32 w 2; write_expr w lhs; write_expr w rhs",
        "    | EAnd (lhs, rhs) ->",
        "        W.add_u8 w Portable_mir_tags.expr_e_and;",
        "        W.add_u32 w 2; write_expr w lhs; write_expr w rhs",
        "    | Unsupported -> W.add_u8 w Portable_mir_tags.expr_unsupported",
        "    | IndexAll -> W.add_u8 w Portable_mir_tags.expr_index_all; W.add_u32 w 0",
        "    | IndexSingle e -> W.add_u8 w Portable_mir_tags.expr_index_single; W.add_u32 w 1; write_expr w e",
        "    | IndexUpfrom e -> W.add_u8 w Portable_mir_tags.expr_index_upfrom; W.add_u32 w 1; write_expr w e",
        "    | IndexBetween (lo, hi) -> W.add_u8 w Portable_mir_tags.expr_index_between; W.add_u32 w 2; write_expr w lo; write_expr w hi",
        "    | IndexMulti e -> W.add_u8 w Portable_mir_tags.expr_index_multi; W.add_u32 w 1; write_expr w e);",
        "    write_expr_meta w expr.meta",
        "",
        "  let rec write_sized w (s : Stanli_ir.sized_type) =",
        ";\n".join(f"    {_ocaml_write_expr(f['type'], 's.' + f['name'])}" for f in records["SizedType"]) + ";",
        "    Option.iter s.components ~f:(W.add_list write_sized w)",
        "",
        "  let write_transform w = function",
    ])
    for i, entry in enumerate(spec["tables"]["transform"]):
        name = entry["name"]
        pat, args, raw_expr = OCAML_TRANSFORM_PATTERNS[name]
        head = f"Stanli_ir.{pat}" if i == 0 else pat
        tag = f"Portable_mir_tags.transform_{snake_case(name)}"
        stmts = [f"W.add_u8 w {tag}", f"W.add_u32 w {len(args)}"]
        stmts.extend(f"write_expr w {a}" for a in args)
        stmts.append(f"W.add_string w {raw_expr}" if raw_expr else "W.add_empty_string w")
        lines.append(f"    | {head} -> " + "; ".join(stmts))
    lines.extend([
        "",
        "  let write_decl_type w = function",
        "    | Stanli_ir.Sized sized -> W.add_u8 w Portable_mir_tags.decl_sized; write_sized w sized",
        "    | Unsized (view, raw) -> W.add_u8 w Portable_mir_tags.decl_unsized; write_unsized_view w view; W.add_string w raw",
        "",
        "  let rec add_print_item w = function",
        "    | Stanli_ir.Print_arg -> W.add_u8 w Portable_mir_tags.print_item_arg",
        "    | Print_tuple (depth, components) -> W.add_u8 w Portable_mir_tags.print_item_tuple; W.add_u8 w depth; W.add_list add_print_item w components",
        "",
        "  let write_payload w = function",
        "    | Stanli_ir.Payload_none -> W.add_u8 w Portable_mir_tags.stmt_payload_none",
        "    | Payload_check {trans; var_name; value} -> W.add_u8 w Portable_mir_tags.stmt_payload_check; write_transform w trans; W.add_string w var_name; write_expr w value",
        "    | Payload_write_param {unconstrain; value} -> W.add_u8 w Portable_mir_tags.stmt_payload_write_param; W.add_optional write_transform w unconstrain; write_expr w value",
        "    | Payload_print_layout layout -> W.add_u8 w Portable_mir_tags.stmt_payload_print_layout; W.add_list add_print_item w layout",
        "",
        "  let rec write_stmt w (stmt : Stanli_ir.stmt) =",
        "    match stmt with",
        "    | Stanli_ir.Decl {id; typ; data_only; init; read_transform; read_dims} ->",
        "        W.add_u8 w Portable_mir_tags.stmt_decl; W.add_string w id; write_decl_type w typ; W.add_bool w data_only;",
        "        W.add_optional write_expr w init; W.add_optional write_transform w read_transform; W.add_list write_expr w read_dims; W.add_empty_string w",
        "    | Assignment {lhs; indices; rhs} ->",
        "        W.add_u8 w Portable_mir_tags.stmt_assignment; W.add_string w lhs; W.add_list write_expr w indices; write_expr w rhs; W.add_empty_string w",
        "    | MultiAssign {targets; call} ->",
        "        W.add_u8 w Portable_mir_tags.stmt_multi_assign; W.add_list W.add_string w targets; write_expr w call; W.add_empty_string w",
        "    | TargetPE expr -> W.add_u8 w Portable_mir_tags.stmt_target_pe; write_expr w expr; W.add_empty_string w",
        "    | JacobianPE expr -> W.add_u8 w Portable_mir_tags.stmt_jacobian_pe; write_expr w expr; W.add_empty_string w",
        "    | Block body -> W.add_u8 w Portable_mir_tags.stmt_block; W.add_list write_stmt w body; W.add_empty_string w",
        "    | SList body -> W.add_u8 w Portable_mir_tags.stmt_s_list; W.add_list write_stmt w body; W.add_empty_string w",
        "    | For {loopvar; lower; upper; body} -> W.add_u8 w Portable_mir_tags.stmt_for; W.add_string w loopvar; write_expr w lower; write_expr w upper; W.add_u32 w 1; write_stmt w body; W.add_empty_string w",
        "    | IfElse _ -> W.write_if_chain ~write_expr ~write_stmt w stmt",
        "    | While {cond; body} -> W.add_u8 w Portable_mir_tags.stmt_while; write_expr w cond; W.add_u32 w 1; write_stmt w body; W.add_empty_string w",
        "    | NRFunApp {kind; args; payload} -> W.add_u8 w Portable_mir_tags.stmt_nr_fun_app; write_fun_kind_header w kind; W.add_list write_expr w args; write_payload w payload; W.add_empty_string w",
        "    | Return values -> W.add_u8 w Portable_mir_tags.stmt_return; W.add_list write_expr w values; W.add_empty_string w",
        "    | Break -> W.add_u8 w Portable_mir_tags.stmt_break",
        "    | Continue -> W.add_u8 w Portable_mir_tags.stmt_continue",
        "    | Skip -> W.add_u8 w Portable_mir_tags.stmt_skip; W.add_empty_string w",
        "    | Unsupported raw -> W.add_u8 w Portable_mir_tags.stmt_unsupported; W.add_string w raw",
        "",
    ])
    for rec_name in ("FunAnnotation", "FunDef", "InputVar", "OutputVar", "TupleSlot", "TupleLeaf"):
        lines.extend(_ocaml_emit_record(rec_name, records[rec_name]))
    lines.extend([
        "  let write_program_payload w (program : Stanli_ir.program) =",
        "    let n_before = List.length program.wa_before_tp in",
        "    let n_tp = List.length program.wa_tp in",
        "    let n_gq = List.length program.wa_gq in",
    ])
    prog_stmts = []
    for f in records["Program"]:
        fn = f["name"]
        if fn == "generate_quantities":
            prog_stmts.append(
                "    W.add_u32 w (n_before + n_tp + n_gq);\n"
                "    List.iter program.wa_before_tp ~f:(write_stmt w);\n"
                "    List.iter program.wa_tp ~f:(write_stmt w);\n"
                "    List.iter program.wa_gq ~f:(write_stmt w)"
            )
        elif fn == "transformed_parameters_begin":
            prog_stmts.append("    W.add_u32 w n_before")
        elif fn == "generated_quantities_begin":
            prog_stmts.append("    W.add_u32 w (n_before + n_tp)")
        else:
            prog_stmts.append(f"    {_ocaml_write_expr(f['type'], 'program.' + fn)}")
    lines.append(";\n".join(prog_stmts))
    lines.extend(["end", ""])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# C++ tags + schema-driven reader/writer
# ---------------------------------------------------------------------------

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
        f"constexpr size_t kMagicSize = {spec['magic_size']};",
        f'constexpr std::string_view kMagicV6 = "{spec["magic_v6"]}";',
        "static_assert(kMagicV6.size() == kMagicSize);",
        "",
        f"constexpr size_t kEnvelopeMaxPayloadBytes = {spec['envelope_max_payload_bytes']};",
    ]
    for key, val in spec["limits"].items():
        cname = "k" + "".join(part.capitalize() for part in key.split("_"))
        lines.append(f"constexpr size_t {cname} = {val};")
    for table_name, entries in spec["tables"].items():
        prefix = CPP_PREFIX[table_name]
        lines.append("")
        lines.extend(f"constexpr uint8_t k{prefix}{e['name']} = {e['tag']};" for e in entries)
        lines.append(f"constexpr size_t k{prefix}Count = {len(entries)};")
    lines.extend(["", "}  // namespace wire", "}  // namespace mir", "}  // namespace stanli", "", "#endif  // STANLI_PORTABLE_MIR_TAGS_HPP", ""])
    return "\n".join(lines)


def _cpp_read_expr(type_str: str, reader: str = "reader") -> str:
    kind, arg = _parse_type(type_str)
    if kind == "prim":
        return f"{reader}.{'boolean' if arg == 'bool' else arg}()"
    if kind == "enum":
        _, _, arr_name, label, _, _ = CPP_ENUMS[arg]
        return f'read_tag({reader}, {reader}.u8(), {arr_name}, "unknown {label} tag")'
    if kind == "optional" and arg == "Transform":
        return f"read_optional_transform({reader})"
    if kind == "list":
        _, ia = _parse_type(arg)
        special = {"bool": "read_bools", "string": "read_strings", "Expr": "read_exprs", "Stmt": "read_stmts", "PrintItem": "read_print_layout"}.get(ia)
        if special:
            return f"{special}({reader})"
        return f"{reader}.list<{CPP_TYPES[ia]}>([&] {{ return {_cpp_read_expr(arg, reader)}; }})"
    if kind == "ref":
        return f"{CPP_READ_FN[arg]}({reader})"
    raise ValueError(f"unsupported C++ read type {type_str!r}")


def _cpp_write_expr(type_str: str, val: str, out: str = "bytes") -> str:
    kind, arg = _parse_type(type_str)
    if kind == "prim":
        if arg in ("u8", "bool", "string"):
            return f"append_{arg}({out}, {val});"
        if arg == "u32":
            return f"append_u32({out}, static_cast<uint32_t>({val}));"
        if arg == "i32":
            return f"append_u32({out}, static_cast<uint32_t>(static_cast<int32_t>({val})));"
        if arg == "f64":
            return f"{{ uint64_t bits = 0; std::memcpy(&bits, &{val}, sizeof(bits)); append_u64({out}, bits); }}"
    if kind == "enum":
        return f"append_u8({out}, {CPP_ENUMS[arg][4]}({val}));"
    if kind == "optional":
        if arg == "Transform":
            return f"append_optional_transform({out}, {val});"
        return f"append_bool({out}, {val}.has_value()); if ({val}) {_cpp_write_expr(arg, '*' + val, out)}"
    if kind == "list":
        _, ia = _parse_type(arg)
        special = {"bool": "append_bools", "string": "append_strings", "Expr": "append_expr_list", "Stmt": "append_stmt_list"}.get(ia)
        if special:
            return f"{special}({out}, {val});"
        return f"append_list({out}, {val}, {CPP_WRITE_FN[ia]});"
    if kind == "ref":
        return f"{CPP_WRITE_FN[arg]}({out}, {val});"
    raise ValueError(f"unsupported C++ write type {type_str!r}")


def _cpp_emit_record_reader(name: str, fields: List[Dict[str, Any]], use_depth: bool = True, hooks: Dict[str, List[str]] | None = None, post: List[str] | None = None, extra_params: str = "") -> List[str]:
    cpp_t = CPP_TYPES[name]
    fn = CPP_READ_FN[name]
    params = f"Reader& reader{extra_params}"
    lines = [f"{cpp_t} {fn}({params}) {{"]
    if use_depth:
        lines.append("  Reader::Depth depth(reader);")
    lines.append(f"  {cpp_t} value;")
    for f in fields:
        fname, ftype = f["name"], f["type"]
        if hooks and fname in hooks:
            lines.extend(f"  {line}" for line in hooks[fname])
        else:
            lines.append(f"  value.{fname} = {_cpp_read_expr(ftype)};")
    if post:
        lines.extend(f"  {line}" for line in post)
    lines.extend(["  return value;", "}", ""])
    return lines


def _cpp_emit_record_writer(name: str, fields: List[Dict[str, Any]]) -> List[str]:
    cpp_t = "mir::detail::" + CPP_TYPES[name] if name in ("InterfaceType", "TupleSlot", "TupleLeaf") else "mir::" + CPP_TYPES[name]
    lines = [f"inline void {CPP_WRITE_FN[name]}(std::string& bytes, const {cpp_t}& value) {{"]
    lines.extend(f"  {_cpp_write_expr(f['type'], 'value.' + f['name'])}" for f in fields)
    lines.extend(["}", ""])
    return lines


def render_cpp_reader_inc(spec: dict) -> str:
    records = spec["schema"]["records"]
    variants = spec["schema"]["variants"]
    lines = ["// Generated by compiler/portable_ir/gen_wire_tags.py from wire_spec.json.", "// Do not edit by hand.", ""]
    for tbl in ("leaf", "expr", "library", "suffix", "transform", "stmt", "block"):
        cpp_type, cpp_prefix, arr_name, _, _, _ = CPP_ENUMS[tbl]
        wpfx = CPP_PREFIX[tbl]
        entries = spec["tables"][tbl]
        if tbl == "stmt":
            lines.append("// kStmtJacobianPE is `jacobian +=`, a TargetPE with its jacobian flag set.")
        mapped = [f"{cpp_prefix}{CPP_ENUM_SPECIAL.get((tbl, e['name']), e['name'])}" for e in entries]
        lines.append(f"constexpr std::array<{cpp_type}, wire::k{wpfx}Count> {arr_name} = {{{', '.join(mapped)}}};")
        for e, m in zip(entries, mapped):
            lines.append(f"static_assert({arr_name}[wire::k{wpfx}{e['name']}] == {m});")
        lines.append("")

    lines.extend([
        "Expr read_expr(Reader& reader);",
        "Stmt read_stmt(Reader& reader);",
        "PrintItem read_print_item(Reader& reader);",
        "",
        "std::vector<bool> read_bools(Reader& reader) { return reader.list<bool>([&] { return reader.boolean(); }); }",
        "std::vector<std::string> read_strings(Reader& reader) { return reader.list<std::string>([&] { return reader.string(); }); }",
        "std::vector<Expr> read_exprs(Reader& reader) { return reader.list<Expr>([&] { return read_expr(reader); }); }",
        "std::vector<Stmt> read_stmts(Reader& reader) { return reader.list<Stmt>([&] { return read_stmt(reader); }); }",
        "std::vector<PrintItem> read_print_layout(Reader& reader) { return reader.list<PrintItem>([&] { return read_print_item(reader); }); }",
        "",
    ])
    lines.extend(_cpp_emit_record_reader("UnsizedView", records["UnsizedView"], use_depth=False))
    lines.extend(_cpp_emit_record_reader("FunctionType", records["FunctionType"]))
    lines.extend(_cpp_emit_record_reader("Transform", records["Transform"]))
    lines.extend([
        "std::optional<Transform> read_optional_transform(Reader& reader) {",
        "  const uint8_t present = reader.u8();",
        '  if (present > 1) reader.fail("optional marker is not 0 or 1");',
        "  return present ? std::optional<Transform>(read_transform(reader)) : std::nullopt;",
        "}",
        "",
        "void read_meta(Reader& reader, Expr& value) {",
    ])
    lines.extend(f"  value.{f['name']} = {_cpp_read_expr(f['type'])};" for f in variants["Expr"]["suffix"])
    lines.extend([
        "}",
        "",
        "Expr read_expr(Reader& reader) {",
        "  Reader::Depth depth(reader);",
        "  Expr value;",
        '  value.kind = read_tag(reader, reader.u8(), kExprTags, "unknown expression tag");',
        "  switch (value.kind) {",
    ])
    args_only: List[str] = []
    for e in spec["tables"]["expr"]:
        cn = e["name"]
        fields, reject = _case_fields(variants["Expr"]["cases"][cn])
        if reject:
            lines.extend([f"    case Expr::{cn}:", f'      reader.fail("{reject}");'])
        elif len(fields) == 1 and fields[0]["name"] == "args":
            args_only.append(cn)
        elif not fields:
            lines.extend([f"    case Expr::{cn}:", "      break;"])
        else:
            lines.append(f"    case Expr::{cn}: {{")
            for f in fields:
                fn, ft = f["name"], f["type"]
                if ft.startswith("optional<"):
                    lines.extend([
                        "      const uint8_t present = reader.u8();",
                        '      if (present > 1) reader.fail("optional marker is not 0 or 1");',
                        f"      if (present) value.{fn} = {_cpp_read_expr(ft[9:-1])};",
                    ])
                    if cn == "Var" and fn == "fn_type":
                        lines.append("      if (value.fn_type) value.fn_propto = value.fn_type->propto;")
                else:
                    lines.append(f"      value.{fn} = {_cpp_read_expr(ft)};")
                    if cn == "LitInt" and fn == "lit_i":
                        lines.append("      value.lit = static_cast<double>(value.lit_i);")
            lines.extend(["      break;", "    }"])
    lines.extend(f"    case Expr::{cn}:" for cn in args_only)
    lines.extend(["      value.args = read_exprs(reader);", "      break;", "  }", "  read_meta(reader, value);", "  return value;", "}", ""])

    # SizedType & InterfaceType
    lines.append("TupleType read_interface_type(Reader& reader) {")
    lines.append("  Reader::Depth depth(reader);")
    lines.append("  TupleType value;")
    lines.extend(f"  value.type.{f['name']} = {_cpp_read_expr(f['type'])};" for f in records["SizedType"])
    lines.extend([
        "  if (is_tuple(value.type))",
        "    value.components = reader.list<TupleType>([&] { return read_interface_type(reader); });",
        "  return value;",
        "}",
        "",
    ])
    lines.extend(_cpp_emit_record_reader("SizedType", records["SizedType"], post=['if (is_tuple(value)) reader.fail("a tuple type outside the input and output variables");']))
    lines.extend([
        "SizedType read_decl_type(Reader& reader) {",
        "  const uint8_t tag = reader.u8();",
        "  if (tag == wire::kDeclTypeSized) return read_sized(reader);",
        '  if (tag != wire::kDeclTypeUnsized) reader.fail("unknown declaration-type tag");',
        "  const UnsizedView view = read_view(reader);",
        "  std::string raw = reader.string();",
        "  return unsized_declaration(view, std::move(raw));",
        "}",
        "",
        "PrintItem read_print_item(Reader& reader) {",
        "  Reader::Depth depth(reader);",
        "  PrintItem item;",
        "  const uint8_t kind = reader.u8();",
        '  if (kind != wire::kPrintItemArg && kind != wire::kPrintItemTuple) reader.fail("unknown print-item tag");',
        "  if (kind == wire::kPrintItemTuple) {",
        "    item.kind = PrintItem::Kind::Tuple;",
    ])
    lines.extend(f"    item.{f['name']} = {_cpp_read_expr(f['type'])};" for f in _case_fields(variants["PrintItem"]["cases"]["Tuple"])[0])
    lines.extend([
        "  }",
        "  return item;",
        "}",
        "",
        "Stmt read_stmt(Reader& reader) {",
        "  Reader::Depth depth(reader);",
        "  Stmt value;",
        "  const uint8_t tag = reader.u8();",
        '  value.kind = read_tag(reader, tag, kStmtTags, "unknown statement tag");',
        "  value.jacobian = tag == wire::kStmtJacobianPE;",
        "  switch (value.kind) {",
    ])
    payload_var = variants["StmtPayload"]
    done_stmt: set[str] = set()
    for e in spec["tables"]["stmt"]:
        cn = e["name"]
        if cn == "JacobianPE" or cn in done_stmt:
            continue
        fields, _ = _case_fields(variants["Stmt"]["cases"][cn])
        if cn == "Block":
            lines.extend(["    case Stmt::Block:", "    case Stmt::SList:"])
            done_stmt.update(("Block", "SList"))
        elif cn == "IfElse":
            lines.extend(["    case Stmt::IfElse:", "    case Stmt::While:"])
            done_stmt.update(("IfElse", "While"))
        elif cn == "Break":
            lines.extend(["    case Stmt::Break:", "    case Stmt::Continue:", "      break;"])
            done_stmt.update(("Break", "Continue"))
            continue
        elif cn == "Skip":
            lines.extend(["    case Stmt::Skip:", "    case Stmt::Unsupported:", "      value.raw = reader.string();", "      break;"])
            done_stmt.update(("Skip", "Unsupported"))
            continue
        elif cn == "NRFunApp":
            lines.append("    case Stmt::NRFunApp: {")
            for f in fields:
                fn, ft = f["name"], f["type"]
                if fn == "args":
                    lines.append(f"      value.fn_args = {_cpp_read_expr(ft)};")
                elif fn == "payload":
                    lines.append("      const uint8_t payload = reader.u8();")
                    lines.append("      validate_stmt_payload_tag(reader, value, payload);")
                    for pe in spec["tables"]["stmt_payload"]:
                        pn = pe["name"]
                        if pn == "None":
                            continue
                        lines.append(f"      if (payload == wire::kStmtPayload{pn}) {{")
                        for pf in _case_fields(payload_var["cases"][pn])[0]:
                            pfn, pft = pf["name"], pf["type"]
                            if pfn == "value":
                                lines.append(f"        value.fn_args.insert(value.fn_args.begin(), {_cpp_read_expr(pft)});")
                            else:
                                lines.append(f"        value.{pfn} = {_cpp_read_expr(pft)};")
                                if pfn == "print_layout":
                                    lines.append('        if (value.print_layout.empty()) reader.fail("empty print layout");')
                        lines.append("      }")
                else:
                    lines.append(f"      value.{fn} = {_cpp_read_expr(ft)};")
            lines.extend(["      break;", "    }"])
            done_stmt.add(cn)
            continue
        elif cn == "Return":
            lines.extend([
                "    case Stmt::Return: {",
                "      std::vector<Expr> values = read_exprs(reader);",
                "      if (values.size() == 1) { value.has_init = true; value.rhs = std::move(values[0]); }",
                "      else { value.fn_args = std::move(values); }",
                "      value.raw = reader.string();",
                "      break;",
                "    }",
            ])
            done_stmt.add(cn)
            continue
        elif cn == "MultiAssign":
            lines.extend([
                "    case Stmt::MultiAssign: {",
                "      const std::vector<std::string> targets = read_strings(reader);",
                "      value.rhs = read_expr(reader);",
                "      value.raw = reader.string();",
                '      if (targets.size() < 2) reader.fail("MultiAssign of fewer than two values");',
                "      for (const std::string& name : targets) { Expr t; t.kind = Expr::Var; t.name = name; value.fn_args.push_back(std::move(t)); }",
                "      break;",
                "    }",
            ])
            done_stmt.add(cn)
            continue
        else:
            lines.append(f"    case Stmt::{cn}:")
            done_stmt.add(cn)
        for f in fields:
            fn, ft = f["name"], f["type"]
            if fn == "init" and ft == "optional<Expr>":
                lines.append("      value.has_init = reader.boolean();")
                lines.append("      if (value.has_init) value.init = read_expr(reader);")
            elif fn == "lhs_indices":
                lines.append(f"      value.lhs_idx = {_cpp_read_expr(ft)};")
            else:
                lines.append(f"      value.{fn} = {_cpp_read_expr(ft)};")
        lines.append("      break;")
    lines.extend(["  }", "  return value;", "}", ""])

    lines.extend(_cpp_emit_record_reader("FunAnnotation", records["FunAnnotation"], use_depth=False))
    lines.extend(_cpp_emit_record_reader(
        "FunDef",
        records["FunDef"],
        hooks={
            "arg_data_only": [
                "value.arg_data_only = read_bools(reader);",
                "const size_t arity = value.arg_names.size();",
                'if (value.arg_views.size() != arity || value.arg_data_only.size() != arity) reader.fail("function argument field lengths disagree");',
            ]
        },
        post=["finalize_fun_def(reader, value);"],
    ))
    lines.extend(_cpp_emit_record_reader(
        "OutputVar",
        records["OutputVar"],
        extra_params=", Interface& interface",
        hooks={"constrained_type": ["TupleType type = read_interface_type(reader);", "attach_output_tuple_type(reader, interface, value, std::move(type));"]},
    ))
    lines.extend([
        "std::pair<std::string, SizedType> read_input(Reader& reader, Interface& interface, size_t position) {",
        "  Reader::Depth depth(reader);",
        "  std::string name = reader.string();",
        "  TupleType type = read_interface_type(reader);",
        "  return attach_input_tuple_type(reader, interface, position, std::move(name), std::move(type));",
        "}",
        "",
    ])
    lines.extend(_cpp_emit_record_reader(
        "TupleSlot",
        records["TupleSlot"],
        use_depth=False,
        hooks={"component": ["value.component = static_cast<int>(reader.u32());", 'if (value.component < 1) reader.fail("tuple component numbered below 1");']},
    ))
    lines.extend(_cpp_emit_record_reader(
        "TupleLeaf",
        records["TupleLeaf"],
        post=['if (value.path.empty()) reader.fail("tuple leaf without a path");'],
    ))
    lines.extend(["Program read_program(Reader& reader) {", "  Program result;", "  Interface interface;", "  size_t position = 0;"])
    for f in records["Program"]:
        fn, ft = f["name"], f["type"]
        if fn == "input_vars":
            lines.append("  result.input_vars = reader.list<std::pair<std::string, SizedType>>([&] { return read_input(reader, interface, position++); });")
        elif fn == "output_vars":
            lines.append("  result.output_vars = reader.list<OutputVar>([&] { return read_output_var(reader, interface); });")
        elif fn == "tuple_leaves":
            lines.append("  std::vector<WireTupleLeaf> leaves = reader.list<WireTupleLeaf>([&] { return read_tuple_leaf(reader); });")
        else:
            lines.append(f"  result.{fn} = {_cpp_read_expr(ft)};")
            if fn == "generated_quantities_begin":
                lines.append("  if (result.transformed_parameters_begin > result.generated_quantities_begin || result.generated_quantities_begin > result.generate_quantities.size())")
                lines.append('    reader.fail("write_array section boundaries out of order");')
    lines.extend([
        "  result.nesting = (reader.peak_depth() + 1) / 2;",
        "  attach_tuple_interface(result, std::move(interface.tuple_types), std::move(interface.tuple_inputs), std::move(leaves));",
        "  return result;",
        "}",
        "",
    ])
    return "\n".join(lines)


def render_cpp_writer_inc(spec: dict) -> str:
    records = spec["schema"]["records"]
    variants = spec["schema"]["variants"]
    lines = ["// Generated by compiler/portable_ir/gen_wire_tags.py from wire_spec.json.", "// Do not edit by hand.", ""]
    for tbl, (cpp_type, cpp_prefix, _, _, fn_name, fallback) in CPP_ENUMS.items():
        wpfx = CPP_PREFIX[tbl]
        sig = "inline uint8_t stmt_tag(mir::Stmt::Kind kind, bool jacobian) {\n  if (jacobian) return mir::wire::kStmtJacobianPE;" if tbl == "stmt" else f"inline uint8_t {fn_name}(mir::{cpp_type} value) {{"
        scrut = "kind" if tbl == "stmt" else "value"
        lines.append(sig)
        lines.append(f"  switch ({scrut}) {{")
        for e in spec["tables"][tbl]:
            if tbl == "stmt" and e["name"] == "JacobianPE":
                continue
            lines.append(f"    case mir::{cpp_prefix}{e['name']}: return mir::wire::k{wpfx}{e['name']};")
        lines.extend(["  }", f"  return mir::wire::k{wpfx}{fallback};", "}", ""])

    lines.extend(_cpp_emit_record_writer("UnsizedView", records["UnsizedView"]))
    lines.extend(_cpp_emit_record_writer("FunctionType", records["FunctionType"]))
    lines.extend([
        "inline void append_expr(std::string& bytes, const mir::Expr& value);",
        "inline void append_stmt(std::string& bytes, const mir::Stmt& value);",
        "inline void append_expr_list(std::string& bytes, const std::vector<mir::Expr>& values) { append_list(bytes, values, [](std::string& out, const mir::Expr& e) { append_expr(out, e); }); }",
        "inline void append_stmt_list(std::string& bytes, const std::vector<mir::Stmt>& values) { append_list(bytes, values, [](std::string& out, const mir::Stmt& s) { append_stmt(out, s); }); }",
        "",
        "inline void append_expr(std::string& bytes, const mir::Expr& value) {",
        "  append_u8(bytes, expr_tag(value.kind));",
        "  switch (value.kind) {",
    ])
    args_only: List[str] = []
    for e in spec["tables"]["expr"]:
        cn = e["name"]
        fields, _ = _case_fields(variants["Expr"]["cases"][cn])
        if len(fields) == 1 and fields[0]["name"] == "args":
            args_only.append(cn)
        elif not fields:
            lines.extend([f"    case mir::Expr::{cn}:", "      break;"])
        else:
            lines.append(f"    case mir::Expr::{cn}:")
            lines.extend(f"      {_cpp_write_expr(f['type'], 'value.' + f['name'])}" for f in fields)
            lines.append("      break;")
    lines.extend(f"    case mir::Expr::{cn}:" for cn in args_only)
    lines.extend(["      append_expr_list(bytes, value.args);", "      break;", "  }"])
    lines.extend(f"  {_cpp_write_expr(f['type'], 'value.' + f['name'])}" for f in variants["Expr"]["suffix"])
    lines.extend(["}", ""])

    lines.extend(_cpp_emit_record_writer("Transform", records["Transform"]))
    lines.extend([
        "inline void append_optional_transform(std::string& bytes, const std::optional<mir::Transform>& value) {",
        "  append_bool(bytes, value.has_value());",
        "  if (value) append_transform(bytes, *value);",
        "}",
        "",
    ])
    lines.extend(_cpp_emit_record_writer("SizedType", records["SizedType"]))
    lines.extend([
        "inline void append_interface_type(std::string& bytes, const mir::detail::TupleType& value) {",
        "  append_sized(bytes, value.type);",
        "  if (mir::detail::is_tuple(value.type)) append_list(bytes, value.components, append_interface_type);",
        "}",
        "",
        "inline void append_print_item(std::string& bytes, const mir::PrintItem& item) {",
        "  const bool is_tuple = item.kind == mir::PrintItem::Kind::Tuple;",
        "  append_u8(bytes, is_tuple ? mir::wire::kPrintItemTuple : mir::wire::kPrintItemArg);",
        "  if (is_tuple) {",
    ])
    lines.extend(f"    {_cpp_write_expr(f['type'], 'item.' + f['name'])}" for f in _case_fields(variants["PrintItem"]["cases"]["Tuple"])[0])
    lines.extend(["  }", "}", ""])

    # Stmt
    lines.extend(["inline void append_stmt(std::string& bytes, const mir::Stmt& value) {", "  append_u8(bytes, stmt_tag(value.kind, value.jacobian));", "  switch (value.kind) {"])
    payload_var = variants["StmtPayload"]
    done: set[str] = set()
    for e in spec["tables"]["stmt"]:
        cn = e["name"]
        if cn == "JacobianPE" or cn in done:
            continue
        fields, _ = _case_fields(variants["Stmt"]["cases"][cn])
        if cn == "Block":
            lines.extend(["    case mir::Stmt::Block:", "    case mir::Stmt::SList:"])
            done.update(("Block", "SList"))
        elif cn == "IfElse":
            lines.extend(["    case mir::Stmt::IfElse:", "    case mir::Stmt::While:"])
            done.update(("IfElse", "While"))
        elif cn == "Break":
            lines.extend(["    case mir::Stmt::Break:", "    case mir::Stmt::Continue:", "      break;"])
            done.update(("Break", "Continue"))
            continue
        elif cn == "Skip":
            lines.extend(["    case mir::Stmt::Skip:", "    case mir::Stmt::Unsupported:", "      append_string(bytes, value.raw);", "      break;"])
            done.update(("Skip", "Unsupported"))
            continue
        elif cn == "Decl":
            lines.append("    case mir::Stmt::Decl:")
            for f in fields:
                fn, ft = f["name"], f["type"]
                if fn == "decl_type":
                    lines.extend([
                        "      if (!value.decl_type.base.empty() || value.decl_type.unsized.leaf == mir::UnsizedLeaf::Unknown) {",
                        "        append_u8(bytes, mir::wire::kDeclTypeSized); append_sized(bytes, value.decl_type);",
                        "      } else {",
                        "        append_u8(bytes, mir::wire::kDeclTypeUnsized); append_view(bytes, value.decl_type.unsized); append_string(bytes, value.decl_type.raw);",
                        "      }",
                    ])
                elif fn == "init":
                    lines.append("      append_bool(bytes, value.has_init); if (value.has_init) append_expr(bytes, value.init);")
                else:
                    lines.append(f"      {_cpp_write_expr(ft, 'value.' + fn)}")
            lines.append("      break;")
            done.add(cn)
            continue
        elif cn == "Assignment":
            lines.append("    case mir::Stmt::Assignment:")
            for f in fields:
                lines.append(f"      {_cpp_write_expr(f['type'], 'value.lhs_idx' if f['name'] == 'lhs_indices' else 'value.' + f['name'])}")
            lines.append("      break;")
            done.add(cn)
            continue
        elif cn == "NRFunApp":
            lines.extend([
                "    case mir::Stmt::NRFunApp:",
                "      append_u8(bytes, lib_tag(value.fn_lib)); append_string(bytes, value.fn_name); append_u8(bytes, suffix_tag(value.fn_suffix));",
                '      if (mir::internal_name(value) == "FnCheck" || mir::internal_name(value) == "FnWriteParam") {',
                '        const bool check = mir::internal_name(value) == "FnCheck";',
                "        const std::vector<mir::Expr> args = value.fn_args.empty() ? std::vector<mir::Expr>{} : std::vector<mir::Expr>(value.fn_args.begin() + 1, value.fn_args.end());",
                "        append_expr_list(bytes, args);",
                "        append_u8(bytes, check ? mir::wire::kStmtPayloadCheck : mir::wire::kStmtPayloadWriteParam);",
                "        if (check) {",
            ])
            for pf in _case_fields(payload_var["cases"]["Check"])[0]:
                if pf["name"] == "value":
                    continue
                if pf["name"] == "check_transform":
                    lines.append("          append_transform(bytes, value.check_transform.value_or(mir::Transform{}));")
                else:
                    lines.append(f"          {_cpp_write_expr(pf['type'], 'value.' + pf['name'])}")
            lines.append("        } else {")
            for pf in _case_fields(payload_var["cases"]["WriteParam"])[0]:
                if pf["name"] != "value":
                    lines.append(f"          {_cpp_write_expr(pf['type'], 'value.' + pf['name'])}")
            lines.extend([
                "        }",
                "        append_expr(bytes, value.fn_args.empty() ? mir::Expr{} : value.fn_args.front());",
                "      } else {",
                "        append_expr_list(bytes, value.fn_args);",
                "        append_u8(bytes, value.print_layout.empty() ? mir::wire::kStmtPayloadNone : mir::wire::kStmtPayloadPrintLayout);",
                "        if (!value.print_layout.empty()) append_list(bytes, value.print_layout, append_print_item);",
                "      }",
                "      append_string(bytes, value.raw);",
                "      break;",
            ])
            done.add(cn)
            continue
        elif cn == "Return":
            lines.extend([
                "    case mir::Stmt::Return:",
                "      append_expr_list(bytes, value.has_init ? std::vector<mir::Expr>{value.rhs} : value.fn_args);",
                "      append_string(bytes, value.raw);",
                "      break;",
            ])
            done.add(cn)
            continue
        elif cn == "MultiAssign":
            lines.extend([
                "    case mir::Stmt::MultiAssign:",
                "      append_list(bytes, value.fn_args, [](std::string& out, const mir::Expr& target) { append_string(out, target.name); });",
                "      append_expr(bytes, value.rhs);",
                "      append_string(bytes, value.raw);",
                "      break;",
            ])
            done.add(cn)
            continue
        else:
            lines.append(f"    case mir::Stmt::{cn}:")
            done.add(cn)
        lines.extend(f"      {_cpp_write_expr(f['type'], 'value.' + f['name'])}" for f in fields)
        lines.append("      break;")
    lines.extend(["  }", "}", ""])

    lines.extend(_cpp_emit_record_writer("FunAnnotation", records["FunAnnotation"]))
    lines.extend(_cpp_emit_record_writer("FunDef", records["FunDef"]))
    lines.extend(_cpp_emit_record_writer("TupleSlot", records["TupleSlot"]))
    lines.extend(_cpp_emit_record_writer("TupleLeaf", records["TupleLeaf"]))
    lines.extend([
        "inline std::string write_portable(const mir::Program& value, const WireTuples& tuples = {}) {",
        "  const auto append_type = [&](std::string& out, const std::string& name, const mir::SizedType& type) {",
        "    const auto found = tuples.types.find(name);",
        "    if (found != tuples.types.end()) append_interface_type(out, found->second);",
        "    else append_sized(out, type);",
        "  };",
        "  std::string payload;",
    ])
    for f in records["Program"]:
        fn, ft = f["name"], f["type"]
        if fn == "input_vars":
            lines.extend([
                "  append_u32(payload, static_cast<uint32_t>(value.input_vars.size()));",
                "  for (const auto& input : value.input_vars) { append_string(payload, input.first); append_type(payload, input.first, input.second); }",
            ])
        elif fn == "output_vars":
            lines.append("  append_list(payload, value.output_vars, [&](std::string& out, const mir::OutputVar& var) {")
            for of in records["OutputVar"]:
                ofn, oft = of["name"], of["type"]
                lines.append("    append_type(out, var.name, var.type);" if ofn == "constrained_type" else f"    {_cpp_write_expr(oft, 'var.' + ofn, 'out')}")
            lines.append("  });")
        elif fn == "tuple_leaves":
            lines.append(f"  {_cpp_write_expr(ft, 'tuples.leaves', 'payload')}")
        else:
            lines.append(f"  {_cpp_write_expr(ft, 'value.' + fn, 'payload')}")
    lines.extend(["  return wire_envelope(payload);", "}", ""])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Python tags, dataclasses & schema-driven read/write codecs
# Static primitives (Reader, Writer, envelope, is_tuple_sized,
# encode_program_bytes) live in tools/hp/portable_mir.py.
# ---------------------------------------------------------------------------

def _py_type(type_str: str) -> str:
    kind, arg = _parse_type(type_str)
    if kind == "prim":
        return {"u8": "int", "u32": "int", "i32": "int", "bool": "bool", "f64": "float", "string": "str"}[arg]
    if kind == "enum":
        return "str"
    if kind == "list":
        return f"List[{_py_type(arg)}]"
    if kind == "optional":
        return f"Optional[{_py_type(arg)}]"
    return "SizedType" if arg == "InterfaceType" else arg


def _py_default(type_str: str) -> str:
    kind, arg = _parse_type(type_str)
    if kind == "list":
        return "dataclasses.field(default_factory=list)"
    if kind == "optional":
        return "None"
    if kind == "prim":
        return {"u8": "0", "u32": "0", "i32": "0", "bool": "False", "f64": "0.0", "string": '""'}[arg]
    if kind == "enum":
        return '""'
    return "None"


def _py_read_expr(type_str: str, r: str = "r") -> str:
    kind, arg = _parse_type(type_str)
    if kind == "prim":
        return f"{r}.{'boolean' if arg == 'bool' else arg}()"
    if kind == "enum":
        return f'{r}.tag({PY_TAG_CONST[arg]}, "{PY_ENUM_LABELS[arg]}")'
    if kind == "list":
        return f"{r}.read_list(lambda: {_py_read_expr(arg, r)})"
    if kind == "optional":
        return f"{_py_read_expr(arg, r)} if {r}.boolean() else None"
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
        "FunAnnotation": "read_fun_annotation",
        "FunDef": "read_fun_def",
        "OutputVar": "read_output_var",
        "TupleSlot": "read_tuple_slot",
        "TupleLeaf": "read_tuple_leaf",
    }[arg]
    return f"{fn}({r})"


def _py_write_expr(type_str: str, val: str, w: str = "w") -> str:
    kind, arg = _parse_type(type_str)
    if kind == "prim":
        return f"{w}.{arg}({val})"
    if kind == "enum":
        return f"{w}.u8({PY_TAG_CONST[arg]}_BY_NAME[{val}])"
    if kind == "list":
        return f"{w}.write_list({val}, lambda item: {_py_write_expr(arg, 'item', w)})"
    if kind == "optional":
        return f"({w}.bool({val} is not None), {_py_write_expr(arg, val, w)} if {val} is not None else None)"
    fn = {
        "UnsizedView": "write_view",
        "FunctionType": "write_function_type",
        "Transform": "write_transform",
        "SizedType": "write_sized",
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


def _py_field_attr(field_name: str, var_name: str) -> str:
    return "lit_f" if (var_name == "Expr" and field_name == "lit") else field_name


def render_python_wire(spec: dict) -> str:
    records = spec["schema"]["records"]
    variants = spec["schema"]["variants"]
    lines = [
        '"""Generated by compiler/portable_ir/gen_wire_tags.py from wire_spec.json.',
        "",
        "Tags, dataclasses, and schema-driven STANLI6 codecs. Static Reader/Writer",
        "and envelope helpers live in tools/hp/portable_mir.py.",
        "Do not edit by hand.",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        "import dataclasses",
        "from typing import Any, Dict, List, Optional, Tuple",
        "",
        f"VERSION: int = {spec['version']}",
        f"MAGIC_SIZE: int = {spec['magic_size']}",
        f'MAGIC_V6: str = "{spec["magic_v6"]}"',
        f"ENVELOPE_MAX_PAYLOAD_BYTES: int = {spec['envelope_max_payload_bytes']}",
    ]
    for key, val in spec["limits"].items():
        lines.append(f"{key.upper()}: int = {val}")
    lines.append("")
    for tname, entries in spec["tables"].items():
        by_name = ", ".join(f"{e['name']!r}: {e['tag']}" for e in entries)
        if tname in ("decl_type", "print_item", "stmt_payload"):
            lines.append(f"{tname.upper()}: Dict[str, int] = {{{by_name}}}")
        else:
            cname = "LIB_TAGS" if tname == "library" else f"{tname.upper()}_TAGS"
            names = ", ".join(repr(e["name"]) for e in entries)
            lines.append(f"{cname}: Tuple[str, ...] = ({names},)")
            lines.append(f"{cname}_BY_NAME: Dict[str, int] = {{{by_name}}}")
    lines.append("")

    # Dataclasses generated from schema (preserving exact field shapes).
    def emit_dc(name: str, fields: List[Tuple[str, str, str | None]], frozen: bool = False) -> None:
        lines.append("@dataclasses.dataclass(frozen=True)" if frozen else "@dataclasses.dataclass")
        lines.append(f"class {name}:")
        for fn, ft, default in fields:
            lines.append(f"    {fn}: {ft} = {default}" if default is not None else f"    {fn}: {ft}")
        lines.extend(["", ""])

    for rec_name, fields in records.items():
        if rec_name == "InputVar":
            continue
        extra: List[Tuple[str, str, str | None]] = []
        dc_fields: List[Tuple[str, str, str | None]] = []
        for f in fields:
            ft = "List[Tuple[str, SizedType]]" if (rec_name == "Program" and f["name"] == "input_vars") else _py_type(f["type"])
            dc_fields.append((f["name"], ft, None))
        if rec_name == "SizedType":
            extra.append(("components", "List[SizedType]", "dataclasses.field(default_factory=list)"))
        emit_dc(rec_name, dc_fields + extra, frozen=rec_name in ("UnsizedView", "TupleSlot"))

    # Variant dataclasses
    expr_req = [("kind", "str", None)] + [(f["name"], _py_type(f["type"]), None) for f in variants["Expr"]["suffix"]]
    expr_opt: Dict[str, str] = {}
    for cspec in variants["Expr"]["cases"].values():
        for f in _case_fields(cspec)[0]:
            fn = _py_field_attr(f["name"], "Expr")
            expr_opt.setdefault(fn, f"{_py_type(f['type'])} = {_py_default(f['type'])}")
    emit_dc("Expr", expr_req + [(k, v.split(" = ")[0], v.split(" = ")[1]) for k, v in expr_opt.items()])

    emit_dc("DeclType", [("is_sized", "bool", None), ("sized", "Optional[SizedType]", "None"), ("unsized", "Optional[UnsizedView]", "None"), ("raw", "str", '""')])
    emit_dc("PrintItem", [("is_tuple", "bool", None), ("depth", "int", "0"), ("components", "List[PrintItem]", "dataclasses.field(default_factory=list)")])

    stmt_fields: Dict[str, Tuple[str, str]] = {"raw": ("str", '""'), "jacobian": ("bool", "False"), "has_init": ("bool", "False")}
    for cspec in variants["Stmt"]["cases"].values():
        for f in _case_fields(cspec)[0]:
            if f["name"] in ("payload", "raw"):
                continue
            stmt_fields.setdefault(f["name"], (_py_type(f["type"]), _py_default(f["type"])))
            if f["type"].startswith("ref") or (not f["type"].startswith(("list<", "optional<", "enum:")) and f["type"] not in PRIMITIVES):
                t = stmt_fields[f["name"]][0]
                stmt_fields[f["name"]] = (f"Optional[{t}]", "None")
    for pspec in variants["StmtPayload"]["cases"].values():
        for f in _case_fields(pspec)[0]:
            if f["name"] == "value":
                continue
            pt = _py_type(f["type"])
            if f["type"] == "Transform":
                stmt_fields.setdefault(f["name"], (f"Optional[{pt}]", "None"))
            else:
                stmt_fields.setdefault(f["name"], (pt, _py_default(f["type"])))
    emit_dc("Stmt", [("kind", "str", None)] + [(k, v[0], v[1]) for k, v in stmt_fields.items()])

    # Helper
    lines.extend(["def is_tuple_sized(sized: SizedType) -> bool:", '    return sized.base == "STuple" or sized.elem_base == "STuple"', "", ""])

    # Readers (generated via concise schema loops)
    def emit_py_rec_reader(name: str, fn_name: str, fields: List[Dict[str, Any]], extra: str = "") -> None:
        lines.append(f"def {fn_name}(r: Any) -> {name}:")
        for f in fields:
            lines.append(f"    {f['name']} = {_py_read_expr(f['type'])}")
        args = ", ".join(f["name"] for f in fields) + extra
        lines.extend([f"    return {name}({args})", "", ""])

    emit_py_rec_reader("UnsizedView", "read_view", records["UnsizedView"])
    emit_py_rec_reader("FunctionType", "read_function_type", records["FunctionType"])
    emit_py_rec_reader("Transform", "read_transform", records["Transform"])
    emit_py_rec_reader("SizedType", "read_sized", records["SizedType"])
    lines.extend([
        "def read_interface_type(r: Any) -> SizedType:",
        "    st = read_sized(r)",
        "    if is_tuple_sized(st):",
        "        st.components = r.read_list(lambda: read_interface_type(r))",
        "    return st",
        "",
        "",
        "def read_decl_type(r: Any) -> DeclType:",
        "    tag = r.u8()",
        '    if tag == DECL_TYPE["Sized"]:',
        "        return DeclType(True, sized=read_sized(r))",
        '    if tag == DECL_TYPE["Unsized"]:',
        "        return DeclType(False, unsized=read_view(r), raw=r.string())",
        '    r.fail(f"unknown declaration-type tag {tag}")',
        "",
        "",
        "def read_print_item(r: Any) -> PrintItem:",
        "    tag = r.u8()",
        '    if tag == PRINT_ITEM["Arg"]:',
        "        return PrintItem(False)",
        '    if tag == PRINT_ITEM["Tuple"]:',
        "        return PrintItem(True, depth=r.u8(), components=r.read_list(lambda: read_print_item(r)))",
        '    r.fail(f"unknown print-item tag {tag}")',
        "",
        "",
    ])

    # read_expr
    lines.extend(["def read_expr(r: Any) -> Expr:", '    kind = r.tag(EXPR_TAGS, "expression")', "    kw: Dict[str, Any] = {}"])
    for i, e in enumerate(spec["tables"]["expr"]):
        cn = e["name"]
        fields, reject = _case_fields(variants["Expr"]["cases"][cn])
        lines.append(f"    {'if' if i == 0 else 'elif'} kind == {cn!r}:")
        if reject:
            lines.append(f'        r.fail("{reject}")')
        elif not fields:
            lines.append("        pass")
        else:
            for f in fields:
                attr = _py_field_attr(f["name"], "Expr")
                lines.append(f"        kw[{attr!r}] = {_py_read_expr(f['type'])}")
                if cn == "LitInt" and f["name"] == "lit_i":
                    lines.append('        kw["lit_f"] = float(kw["lit_i"])')
    for f in variants["Expr"]["suffix"]:
        lines.append(f"    {f['name']} = {_py_read_expr(f['type'])}")
    s_args = ", ".join(f"{f['name']}={f['name']}" for f in variants["Expr"]["suffix"])
    lines.extend([f"    return Expr(kind=kind, {s_args}, **kw)", "", ""])

    # read_stmt
    lines.extend(["def read_stmt(r: Any) -> Stmt:", '    kind = r.tag(STMT_TAGS, "statement")', '    jacobian = kind == "JacobianPE"', '    if jacobian:', '        kind = "TargetPE"', "    kw: Dict[str, Any] = {}"])
    pvar = variants["StmtPayload"]
    for i, e in enumerate([x for x in spec["tables"]["stmt"] if x["name"] != "JacobianPE"]):
        cn = e["name"]
        fields, _ = _case_fields(variants["Stmt"]["cases"][cn])
        lines.append(f"    {'if' if i == 0 else 'elif'} kind == {cn!r}:")
        if not fields:
            lines.append("        pass")
        for f in fields:
            fn, ft = f["name"], f["type"]
            if cn == "Decl" and fn == "init":
                lines.append('        kw["has_init"] = r.boolean()')
                lines.append('        if kw["has_init"]: kw["init"] = read_expr(r)')
            elif cn == "NRFunApp" and fn == "payload":
                lines.append("        ptag = r.u8()")
                lines.append('        fn_name = kw["fn_name"]')
                lines.append('        is_int = kw["fn_lib"] == "Internal"')
                lines.append('        prints = is_int and fn_name in ("FnPrint", "FnReject", "FnFatalError")')
                lines.append('        expected = STMT_PAYLOAD["Check"] if (is_int and fn_name == "FnCheck") else STMT_PAYLOAD["WriteParam"] if (is_int and fn_name == "FnWriteParam") else STMT_PAYLOAD["PrintLayout"] if (prints and ptag == STMT_PAYLOAD["PrintLayout"]) else STMT_PAYLOAD["None"]')
                lines.append('        if ptag != expected: r.fail("statement payload does not match its function")')
                for pe in spec["tables"]["stmt_payload"]:
                    pn = pe["name"]
                    if pn == "None":
                        continue
                    lines.append(f'        if ptag == STMT_PAYLOAD[{pn!r}]:')
                    for pf in _case_fields(pvar["cases"][pn])[0]:
                        pfn, pft = pf["name"], pf["type"]
                        if pfn == "value":
                            lines.append(f'            kw["args"].insert(0, {_py_read_expr(pft)})')
                        else:
                            lines.append(f"            kw[{pfn!r}] = {_py_read_expr(pft)}")
                            if pfn == "print_layout":
                                lines.append('            if not kw["print_layout"]: r.fail("empty print layout")')
            else:
                lines.append(f"        kw[{fn!r}] = {_py_read_expr(ft)}")
    lines.extend(["    return Stmt(kind=kind, jacobian=jacobian, **kw)", "", ""])

    emit_py_rec_reader("FunAnnotation", "read_fun_annotation", records["FunAnnotation"])
    emit_py_rec_reader("FunDef", "read_fun_def", records["FunDef"])
    emit_py_rec_reader("OutputVar", "read_output_var", records["OutputVar"])
    emit_py_rec_reader("TupleSlot", "read_tuple_slot", records["TupleSlot"])
    emit_py_rec_reader("TupleLeaf", "read_tuple_leaf", records["TupleLeaf"])

    lines.append("def read_program(r: Any) -> Program:")
    for f in records["Program"]:
        if f["name"] == "input_vars":
            lines.append("    input_vars = r.read_list(lambda: (r.string(), read_interface_type(r)))")
        else:
            lines.append(f"    {f['name']} = {_py_read_expr(f['type'])}")
    lines.extend([
        "    if transformed_parameters_begin > generated_quantities_begin or generated_quantities_begin > len(generate_quantities):",
        '        r.fail("write_array section boundaries out of order")',
        "    return Program(" + ", ".join(f["name"] for f in records["Program"]) + ")",
        "",
        "",
    ])

    # Writers
    def emit_py_rec_writer(name: str, fn_name: str, fields: List[Dict[str, Any]], extra: List[str] | None = None) -> None:
        lines.append(f"def {fn_name}(w: Any, value: {name}) -> None:")
        for f in fields:
            lines.append(f"    {_py_write_expr(f['type'], 'value.' + f['name'])}")
        for line in extra or []:
            lines.append(f"    {line}")
        lines.extend(["", ""])

    emit_py_rec_writer("UnsizedView", "write_view", records["UnsizedView"])
    emit_py_rec_writer("FunctionType", "write_function_type", records["FunctionType"])
    emit_py_rec_writer("Transform", "write_transform", records["Transform"])
    emit_py_rec_writer("SizedType", "write_sized", records["SizedType"])
    lines.extend([
        "def write_optional_transform(w: Any, value: Optional[Transform]) -> None:",
        "    w.bool(value is not None)",
        "    if value is not None: write_transform(w, value)",
        "",
        "",
        "def write_interface_type(w: Any, value: SizedType) -> None:",
        "    write_sized(w, value)",
        "    if is_tuple_sized(value): w.write_list(value.components, lambda item: write_interface_type(w, item))",
        "",
        "",
        "def write_decl_type(w: Any, value: DeclType) -> None:",
        "    if value.is_sized:",
        '        w.u8(DECL_TYPE["Sized"]); write_sized(w, value.sized)',
        "    else:",
        '        w.u8(DECL_TYPE["Unsized"]); write_view(w, value.unsized); w.string(value.raw)',
        "",
        "",
        "def write_print_item(w: Any, value: PrintItem) -> None:",
        "    if value.is_tuple:",
        '        w.u8(PRINT_ITEM["Tuple"]); w.u8(value.depth); w.write_list(value.components, lambda item: write_print_item(w, item))',
        "    else:",
        '        w.u8(PRINT_ITEM["Arg"])',
        "",
        "",
        "def write_expr_meta(w: Any, unsized: UnsizedView, data_only: bool, promoted: bool, raw: str = \"\") -> None:",
        "    write_view(w, unsized); w.bool(data_only); w.bool(promoted); w.string(raw)",
        "",
        "",
        'def write_expr_fun_app_head(w: Any, name: str, n_args: int, fn_lib: str = "StanLib", fn_suffix: str = "Plain", fn_propto: bool = False) -> None:',
        '    w.u8(EXPR_TAGS_BY_NAME["FunApp"]); w.u8(LIB_TAGS_BY_NAME[fn_lib]); w.string(name); w.u8(SUFFIX_TAGS_BY_NAME[fn_suffix]); w.bool(fn_propto); w.u32(n_args)',
        "",
        "",
        "def write_expr(w: Any, value: Expr) -> None:",
        "    w.u8(EXPR_TAGS_BY_NAME[value.kind])",
    ])
    for i, e in enumerate(spec["tables"]["expr"]):
        cn = e["name"]
        fields, _ = _case_fields(variants["Expr"]["cases"][cn])
        lines.append(f"    {'if' if i == 0 else 'elif'} value.kind == {cn!r}:")
        if not fields:
            lines.append("        pass")
        for f in fields:
            attr = _py_field_attr(f["name"], "Expr")
            lines.append(f"        {_py_write_expr(f['type'], 'value.' + attr)}")
    lines.append("    write_expr_meta(w, value.unsized, value.data_only, value.promoted, value.raw)")
    lines.extend(["", ""])

    lines.extend([
        "def write_stmt(w: Any, value: Stmt) -> None:",
        '    w.u8(STMT_TAGS_BY_NAME["JacobianPE" if value.jacobian else value.kind])',
    ])
    for i, e in enumerate([x for x in spec["tables"]["stmt"] if x["name"] != "JacobianPE"]):
        cn = e["name"]
        fields, _ = _case_fields(variants["Stmt"]["cases"][cn])
        lines.append(f"    {'if' if i == 0 else 'elif'} value.kind == {cn!r}:")
        if not fields:
            lines.append("        pass")
        for f in fields:
            fn, ft = f["name"], f["type"]
            if cn == "Decl" and fn == "init":
                lines.append("        w.bool(value.has_init)")
                lines.append("        if value.has_init: write_expr(w, value.init)")
            elif cn == "NRFunApp" and fn == "args":
                continue
            elif cn == "NRFunApp" and fn == "payload":
                lines.extend([
                    '        is_check = value.fn_lib == "Internal" and value.fn_name == "FnCheck"',
                    '        is_write = value.fn_lib == "Internal" and value.fn_name == "FnWriteParam"',
                    "        if is_check or is_write:",
                    "            w.write_list(value.args[1:], lambda item: write_expr(w, item))",
                    '            w.u8(STMT_PAYLOAD["Check" if is_check else "WriteParam"])',
                    "            if is_check:",
                    "                write_transform(w, value.check_transform); w.string(value.check_var_name)",
                    "            else:",
                    "                write_optional_transform(w, value.write_transform)",
                    "            write_expr(w, value.args[0])",
                    "        else:",
                    "            w.write_list(value.args, lambda item: write_expr(w, item))",
                    "            if value.print_layout:",
                    '                w.u8(STMT_PAYLOAD["PrintLayout"]); w.write_list(value.print_layout, lambda item: write_print_item(w, item))',
                    "            else:",
                    '                w.u8(STMT_PAYLOAD["None"])',
                ])
            else:
                lines.append(f"        {_py_write_expr(ft, 'value.' + fn)}")
    lines.extend(["", ""])

    emit_py_rec_writer("FunAnnotation", "write_fun_annotation", records["FunAnnotation"])
    emit_py_rec_writer("FunDef", "write_fun_def", records["FunDef"])
    emit_py_rec_writer("OutputVar", "write_output_var", records["OutputVar"])
    emit_py_rec_writer("TupleSlot", "write_tuple_slot", records["TupleSlot"])
    emit_py_rec_writer("TupleLeaf", "write_tuple_leaf", records["TupleLeaf"])

    lines.append("def write_program(w: Any, prog: Program) -> None:")
    for f in records["Program"]:
        if f["name"] == "input_vars":
            lines.append("    w.write_list(prog.input_vars, lambda pair: (w.string(pair[0]), write_interface_type(w, pair[1])))")
        else:
            lines.append(f"    {_py_write_expr(f['type'], 'prog.' + f['name'])}")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    validate_spec(spec)
    outputs = [
        (OCAML_TAGS_OUT, render_ocaml_tags(spec)),
        (OCAML_GEN_OUT, render_ocaml_gen(spec)),
        (CPP_TAGS_OUT, render_cpp_tags(spec)),
        (CPP_READER_OUT, render_cpp_reader_inc(spec)),
        (CPP_WRITER_OUT, render_cpp_writer_inc(spec)),
        (PY_WIRE_OUT, render_python_wire(spec)),
    ]
    stale = []
    for path, content in outputs:
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != content:
                stale.append(path)
        else:
            path.write_text(content, encoding="utf-8")
    if stale:
        for path in stale:
            print(f"stale: {path.relative_to(REPO)}", file=sys.stderr)
        print("run: python3 compiler/portable_ir/gen_wire_tags.py", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
