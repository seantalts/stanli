"""Shared parser for stanli's public C ABI headers.

Consumed by:
  * tools/gen_python_abi.py (Python ctypes bindings, C++ and R struct layout
    tables, and JS worker/wrapper ABI metadata blocks)
  * tools/gen_exported_symbols.py (Windows PE .def export list)

Reads only the C subset used in the public ABI headers and raises AbiError on
any unrecognised declaration or type rather than guessing.
"""
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent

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

# wasm32 JS typed-array access kinds for scalar fields.
WASM32_SCALAR_KINDS = {
    "int": "i32",
    "int32_t": "i32",
    "int64_t": "i64",
    "uint32_t": "u32",
    "size_t": "u32",
    "double": "f64",
}

# Types that reach Python only behind a pointer, as an address.
OPAQUE_CXX = {"stanli::DataMap"}

# Public exported C symbols across stanli_* and BridgeStan bs_* headers.
# Comments are stripped first; callback typedefs ("(*stanli_cb)(") do not match.
EXPORT_DECLARATION = re.compile(
    r"\b((?:stanli|bs)_\w+)\s*\(|\bextern\s+const\s+int\s+(bs_\w+)\s*;"
)


class AbiError(Exception):
    pass


class Header:
    """What one pass over the headers found, in declaration order."""

    def __init__(self):
        self.constants = []      # (name, value, header)
        self.opaque = set()      # struct names only ever used by pointer
        self.enums = set()       # enum typedef names, passed as int
        self.structs = []        # (name, [(field, ctype)], header)
        self.raw_structs = []    # (name, [(field, raw_c_spec)], header)
        self.callbacks = []      # (name, restype, [argtypes], header)
        self.functions = []      # (name, restype, [argtypes], header)
        self.struct_names = set()
        self.callback_names = set()

    def constant_map(self):
        return {name: value for name, value, _ in self.constants}

    def raw_struct_map(self):
        return {name: fields for name, fields, _ in self.raw_structs}


def strip_comments(text):
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", " ", text)


def declared_symbols(source):
    """[(name, is_data), ...] in the order that `source` declares them."""
    source = strip_comments(source)
    out, seen = [], set()
    for match in EXPORT_DECLARATION.finditer(source):
        name = match.group(1) or match.group(2)
        if name not in seen:
            seen.add(name)
            out.append((name, match.group(2) is not None))
    return out


def extern_c_block(text, path):
    m = re.search(r'extern\s+"C"\s*\{', text)
    if not m:
        raise AbiError(f'{path}: no extern "C" block')
    depth, i = 1, m.end()
    while depth:
        if i >= len(text):
            raise AbiError(f'{path}: unterminated extern "C" block')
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


def wasm32_field_kind(spec, h):
    """Map a C struct field type spec to its wasm32 typed-array view kind.

    Returns one of: 'u32', 'i32', 'i64', 'f64'. Pointers, callback function
    pointers, and size_t are 32-bit unsigned addresses/counts on wasm32.
    """
    stars = spec.count("*")
    if stars > 0:
        return "u32"
    words = [w for w in spec.replace("*", " ").split()
             if w not in ("const", "struct")]
    if len(words) != 1:
        raise AbiError(f"unsupported wasm32 field type {spec!r}")
    base = words[0]
    if base in h.callback_names:
        return "u32"
    if base in h.enums:
        return "i32"
    if base in WASM32_SCALAR_KINDS:
        return WASM32_SCALAR_KINDS[base]
    raise AbiError(f"unsupported wasm32 field type {spec!r}")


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
    raw_fields = []
    for decl in body.split(";"):
        decl = " ".join(decl.split())
        if not decl:
            continue
        spec, field = split_decl(decl)
        fields.append((field, ctype(spec, h, "field")))
        raw_fields.append((field, spec))
    h.structs.append((name, fields, header))
    h.raw_structs.append((name, raw_fields, header))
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
