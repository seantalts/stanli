#!/usr/bin/env python3
"""Generate python/stanli/_abi.py, the ctypes view of stanli's C ABI.

The Python package talks to libstanli through ctypes. Before this tool, each
struct, callback type, constant and function prototype was copied by hand from
the C headers, and a copy that drifted was a silent misread. This tool reads
the headers and writes all of them into one module:

  * a ctypes.Structure for each C struct, field for field;
  * a ctypes.CFUNCTYPE for each callback typedef;
  * a constant for each enum member and each integer #define;
  * PROTOTYPES, the restype and argtypes of each exported function, and
    bind(lib), which sets them on a loaded library.

Run it after changing a header. With --check it changes nothing and exits 1
when the module on disk differs from what the headers give.

It reads only the subset of C that the ABI headers use, and it stops with an
error on a declaration or a type that it does not recognise, rather than
guessing a ctypes type for it.
"""
import argparse
import difflib
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUTPUT = "python/stanli/_abi.py"
# Each header, and whether to read only its extern "C" block (function.hpp
# is C++ beyond that block).
HEADERS = [
    ("runtime/include/stanli/capi.h", False),
    ("runtime/include/stanli/function.hpp", True),
    ("runtime/include/stanli/cli.h", False),
]

SCALARS = {
    "char": "ctypes.c_char",
    "int": "ctypes.c_int",
    "int32_t": "ctypes.c_int32",
    "int64_t": "ctypes.c_int64",
    "uint32_t": "ctypes.c_uint32",
    "size_t": "ctypes.c_size_t",
    "double": "ctypes.c_double",
}
# Types that reach Python only behind a pointer, as an address.
OPAQUE_CXX = {"stanli::DataMap"}


class AbiError(Exception):
    pass


class Header:
    """What one pass over the headers found, in declaration order."""

    def __init__(self):
        self.constants = []   # (name, value, header)
        self.opaque = set()   # struct names only ever used by pointer
        self.enums = set()    # enum typedef names, passed as int
        self.structs = []     # (name, [(field, ctype)], header)
        self.callbacks = []   # (name, restype, [argtypes], header)
        self.functions = []   # (name, restype, [argtypes], header)
        self.struct_names = set()
        self.callback_names = set()


def strip_comments(text):
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", " ", text)


def extern_c_block(text, path):
    m = re.search(r'extern\s+"C"\s*\{', text)
    if not m:
        raise AbiError(f"{path}: no extern \"C\" block")
    depth, i = 1, m.end()
    while depth:
        if i >= len(text):
            raise AbiError(f"{path}: unterminated extern \"C\" block")
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        i += 1
    return text[m.end():i - 1]


def c_int(literal, where):
    """The value of a C integer literal: decimal, 0x hex, 0b binary or 0
    octal, with an optional leading minus. Suffixes are not supported.

    Python's int() would read '010' as ten, where C reads eight, so the base
    comes from the prefix, and a malformed literal such as '09' is an error.
    """
    m = re.fullmatch(r"(-?)(?:0[xX]([0-9a-fA-F]+)|0[bB]([01]+)|(0[0-7]*)"
                     r"|([1-9][0-9]*))", literal.strip())
    if not m:
        raise AbiError(f"{where}: cannot read the integer literal "
                       f"{literal.strip()!r}")
    sign, hexa, binary, octal, decimal = m.groups()
    if hexa is not None:
        value = int(hexa, 16)
    elif binary is not None:
        value = int(binary, 2)
    elif octal is not None:
        value = int(octal, 8)
    else:
        value = int(decimal)
    return -value if sign else value


def defines(text, header, out):
    for name, value in re.findall(
            r"^[ \t]*#[ \t]*define[ \t]+(STANLI_\w+)[ \t]+(-?[0-9]\w*)"
            r"[ \t]*$",
            text, flags=re.M):
        out.constants.append((name, c_int(value, f"{header}: {name}"), header))


def statements(text):
    """Top-level declarations, each without its closing semicolon."""
    text = re.sub(r"^[ \t]*#[^\n]*(\\\n[^\n]*)*", " ", text, flags=re.M)
    text = re.sub(r'extern\s+"C"\s*\{', " ", text)
    depth, start, out = 0, 0, []
    for i, ch in enumerate(text):
        if ch == "{":
            depth += 1
        elif ch == "}":
            if depth == 0:  # the close of an extern "C" block
                text = text[:i] + " " + text[i + 1:]
                continue
            depth -= 1
        elif ch == ";" and depth == 0:
            stmt = " ".join(text[start:i].split())
            if stmt:
                out.append(stmt)
            start = i + 1
    if text[start:].strip():
        raise AbiError(f"declaration without a semicolon: {text[start:]!r}")
    return out


def split_params(params):
    params = params.strip()
    if params in ("", "void"):
        return []
    return [p.strip() for p in params.split(",")]


def split_decl(decl):
    """'const char* const* names' -> ('const char* const*', 'names')."""
    m = re.fullmatch(r"(.*?[\s*])(\w+)", decl.strip())
    if not m:
        raise AbiError(f"cannot read the declaration {decl!r}")
    return m.group(1).strip(), m.group(2)


def ctype(spec, h, role):
    """The ctypes expression for the C type spec.

    role is 'arg', 'field', 'return' or 'freed'. It matters for char*: a
    returned non-const char* is memory that the caller frees with
    stanli_string_free, so it is kept as an address (c_void_p) rather than
    copied to bytes, and the argument of a *_free function ('freed') is that
    address. Every other pointer is the same in each role.
    """
    if role == "freed" and "*" in spec:
        return "ctypes.c_void_p"
    stars = spec.count("*")
    words = spec.replace("*", " ").split()
    # The pointee is const when 'const' comes before the first '*', as in
    # both 'const char*' and 'char const*'.
    base_const = "const" in spec.split("*", 1)[0].split()
    words = [w for w in words if w not in ("const", "struct")]
    if len(words) != 1:
        raise AbiError(f"unsupported C type {spec!r}")
    base = words[0]
    if base == "void":
        if stars == 0:
            if role != "return":
                raise AbiError(f"void used as a value type in {spec!r}")
            return "None"
        if stars == 1:
            return "ctypes.c_void_p"
    elif base == "char":
        if stars == 1:
            if role == "return" and not base_const:
                return "ctypes.c_void_p"
            return "ctypes.c_char_p"
        if stars == 2:
            return "ctypes.POINTER(ctypes.c_char_p)"
    elif base == "uint8_t":
        # Bytes the runtime reads or writes: passed as an address.
        if stars == 1:
            return "ctypes.c_void_p"
        if stars == 2:
            return "ctypes.POINTER(ctypes.c_void_p)"
    elif base in h.struct_names:
        if stars == 1:
            return f"ctypes.POINTER({base})"
    elif base in h.opaque or base in OPAQUE_CXX:
        if stars == 1:
            return "ctypes.c_void_p"
    elif base in h.enums:
        if stars == 0:
            return "ctypes.c_int"
    elif base in h.callback_names:
        if stars == 0:
            return base
    elif base in SCALARS and base != "char":
        if stars == 0:
            return SCALARS[base]
        if stars == 1:
            return f"ctypes.POINTER({SCALARS[base]})"
    raise AbiError(f"unsupported C type {spec!r}")


def parse_enum(body, header, h):
    value = -1
    for item in body.split(","):
        item = item.strip()
        if not item:
            continue
        m = re.fullmatch(r"(STANLI_\w+)(?:\s*=\s*(-?[0-9]\w*))?", item)
        if not m:
            raise AbiError(f"{header}: cannot read the enum member {item!r}")
        value = (c_int(m.group(2), f"{header}: {m.group(1)}")
                 if m.group(2) is not None else value + 1)
        h.constants.append((m.group(1), value, header))


def parse_struct(name, body, header, h):
    fields = []
    for decl in body.split(";"):
        decl = " ".join(decl.split())
        if not decl:
            continue
        spec, field = split_decl(decl)
        fields.append((field, ctype(spec, h, "field")))
    h.structs.append((name, fields, header))
    h.struct_names.add(name)


def parse_statement(stmt, header, h):
    m = re.fullmatch(r"typedef struct (\w+) (\w+)", stmt)
    if m:
        h.opaque.add(m.group(2))
        return
    m = re.fullmatch(r"struct (\w+)", stmt)
    if m:
        h.opaque.add(m.group(1))
        return
    m = re.fullmatch(r"typedef enum \{(.*)\} (\w+)", stmt)
    if m:
        parse_enum(m.group(1), header, h)
        h.enums.add(m.group(2))
        return
    m = re.fullmatch(r"enum \{(.*)\}", stmt)
    if m:
        parse_enum(m.group(1), header, h)
        return
    m = (re.fullmatch(r"typedef struct \{(.*)\} (\w+)", stmt)
         or re.fullmatch(r"struct (\w+) \{(.*)\}", stmt))
    if m:
        name, body = ((m.group(2), m.group(1)) if stmt.startswith("typedef")
                      else (m.group(1), m.group(2)))
        h.opaque.discard(name)
        parse_struct(name, body, header, h)
        return
    m = re.fullmatch(r"typedef (.+?)\(\s*\*\s*(\w+)\s*\)\s*\((.*)\)", stmt)
    if m:
        name = m.group(2)
        res = ctype(m.group(1).strip(), h, "return")
        args = [ctype(split_decl(p)[0], h, "arg")
                for p in split_params(m.group(3))]
        h.callbacks.append((name, res, args, header))
        h.callback_names.add(name)
        return
    m = re.fullmatch(r"(.+?[\s*])(stanli_\w+)\s*\((.*)\)", stmt)
    if m:
        res = ctype(m.group(1).strip(), h, "return")
        # A *_free function takes back what the runtime handed out, which
        # Python holds as an address.
        role = "freed" if m.group(2).endswith("_free") else "arg"
        args = [ctype(split_decl(p)[0], h, role)
                for p in split_params(m.group(3))]
        h.functions.append((m.group(2), res, args, header))
        return
    raise AbiError(f"{header}: cannot read the declaration {stmt!r}")


def collect_struct_names(stmts, h):
    """Record every concrete struct name before resolving signatures, so a
    forward declaration ahead of a callback still produces POINTER(struct)."""
    for stmt in stmts:
        m = (re.fullmatch(r"typedef struct \{(.*)\} (\w+)", stmt)
             or re.fullmatch(r"struct (\w+) \{(.*)\}", stmt))
        if m:
            name = m.group(2) if stmt.startswith("typedef") else m.group(1)
            h.struct_names.add(name)


def parse(root=ROOT):
    h = Header()
    parsed_headers = []
    for header, extern_only in HEADERS:
        raw = (root / header).read_text(encoding="utf-8")
        text = strip_comments(raw)
        defines(text, header, h)
        if extern_only:
            # The block uses handle types declared ahead of it.
            h.opaque.update(re.findall(r"^struct (stanli_\w+);", text,
                                       flags=re.M))
            text = extern_c_block(text, header)
        stmts = statements(text)
        collect_struct_names(stmts, h)
        parsed_headers.append((header, stmts))
    for header, stmts in parsed_headers:
        for stmt in stmts:
            parse_statement(stmt, header, h)
    names = [n for n, *_ in h.constants]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise AbiError(f"constants defined twice: {dupes}")
    return h


def wrap(head, items, tail, indent):
    """head + items joined by commas + tail, wrapped at 79 columns.

    Lines that do not fit put the items on their own lines, indent + 4
    columns in, with the tail on a line of its own.
    """
    one = " " * indent + head + ", ".join(items) + tail
    if len(one) <= 79:
        return [one]
    pad = " " * (indent + 4)
    lines, line = [" " * indent + head], pad
    for item in items:
        piece = item + ","
        if line.strip() and len(line) + 1 + len(piece) > 79:
            lines.append(line)
            line = pad
        line += (" " if line.strip() else "") + piece
    lines += [line, " " * indent + tail.lstrip()]
    return lines


def short(header):
    """runtime/include/stanli/capi.h -> stanli/capi.h"""
    return header.split("include/", 1)[1]


def render(h):
    out = [
        '"""The C ABI of libstanli for ctypes: structs, callbacks, constants',
        "and function prototypes.",
        "",
        "GENERATED by tools/gen_python_abi.py from the stanli C headers.",
        "Do not edit; change the header and run the tool again. CI fails",
        'when this file is out of date (tools/gen_python_abi.py --check)."""',
        "import ctypes",
        "",
        "",
        "# Constants: #define values and enum members.",
    ]
    header = None
    for name, value, src in h.constants:
        if src != header:
            out.append(f"# {src}")
            header = src
        out.append(f"{name} = {value}")
    # The struct classes come first and their fields last, so that a
    # callback can take a pointer to a struct and a struct can hold a
    # callback, in any order.
    out += ["", "", "# Struct classes; their _fields_ are set after the "
            "callback types."]
    for name, fields, src in h.structs:
        out += ["", "", f"class {name}(ctypes.Structure):",
                f'    """Mirrors {name} in {short(src)}."""']
    out += ["", "", "# Callback types."]
    for name, res, args, src in h.callbacks:
        out += wrap(f"{name} = ctypes.CFUNCTYPE(", [res] + args, ")", 0)
    out += ["", "", "# Struct fields."]
    for name, fields, src in h.structs:
        out += ["", f"{name}._fields_ = ["]
        for field, ct in fields:
            out.append(f'    ("{field}", {ct}),')
        out.append("]")
    out += ["", "",
            "# Every struct above, by its C name.",
            "STRUCTS = {"]
    for name, _, _ in h.structs:
        out.append(f'    "{name}": {name},')
    out += ["}", "", "",
            "# Each exported function: (restype, argtypes), in header order.",
            "PROTOTYPES = {"]
    header = None
    for name, res, args, src in h.functions:
        if src != header:
            out.append(f"    # {src}")
            header = src
        out += wrap(f'"{name}": ({res}, [', args, "]),", 4)
    out += [
        "}",
        "",
        "",
        "def bind(lib):",
        '    """Set restype and argtypes on each function that lib exports.',
        "",
        "    A function that lib does not export is left out, so that a",
        "    runtime from before the function was added still loads; calling",
        "    it then fails with ctypes' AttributeError, which names it.",
        '    """',
        "    for name, (restype, argtypes) in PROTOTYPES.items():",
        "        try:",
        "            fn = getattr(lib, name)",
        "        except AttributeError:",
        "            continue",
        "        fn.restype = restype",
        "        fn.argtypes = argtypes",
        "    return lib",
        "",
        "",
        "def check_layouts(lib, mirrors=None):",
        '    """Refuse a runtime whose structs differ from the mirrors.',
        "",
        "    Call bind(lib) first so the layout accessors have prototypes.",
        "    A mirror with a field at the wrong offset does not fail: it",
        "    reads the wrong bytes and runs with the wrong settings.",
        '    """',
        "    if mirrors is None:",
        "        mirrors = {name: cls for name, cls in STRUCTS.items()",
        '                   if name != "stanli_field_layout"}',
        "    table = lib.stanli_field_layouts()",
        "    runtime = {}",
        "    for i in range(lib.stanli_n_field_layouts()):",
        "        e = table[i]",
        "        runtime.setdefault(e.type.decode(), (e.type_size, {}))[1][",
        "            e.field.decode()] = (e.offset, e.size)",
        "    for name, mirror in mirrors.items():",
        '        if (name == "stanli_pathfinder_init_opts"',
        '                and not hasattr(',
        '                    lib, "stanli_pathfinder_init_opts_init")):',
        "            continue",
        "        type_size, fields = runtime.get(name, (None, {}))",
        "        ours = {f: (getattr(mirror, f).offset,",
        "                    getattr(mirror, f).size)",
        "                for f, _ in mirror._fields_}",
        "        if type_size != ctypes.sizeof(mirror) or ours != fields:",
        "            raise ImportError(",
        '                f"the stanli runtime\'s {name} differs from this "',
        '                f"package\'s copy (runtime {type_size} bytes "',
        '                f"{fields}, package {ctypes.sizeof(mirror)} bytes "',
        '                f"{ours}); reinstall stanli")',
        "",
    ]
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true",
                    help="exit 1 if the module on disk is out of date")
    ap.add_argument("--root", type=pathlib.Path, default=ROOT,
                    help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    try:
        text = render(parse(args.root))
    except AbiError as e:
        print(f"gen_python_abi: {e}", file=sys.stderr)
        return 2
    path = args.root / OUTPUT
    current = path.read_text(encoding="utf-8") if path.exists() else ""
    if args.check:
        if current == text:
            return 0
        diff = difflib.unified_diff(
            current.splitlines(keepends=True), text.splitlines(keepends=True),
            f"{OUTPUT} (on disk)", f"{OUTPUT} (from the headers)", n=2)
        sys.stderr.writelines(list(diff)[:200])
        print(f"\n{OUTPUT} is out of date with the C headers; run "
              "python3 tools/gen_python_abi.py and commit the result.",
              file=sys.stderr)
        return 1
    if current != text:
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        print(f"wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
