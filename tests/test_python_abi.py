"""Check python/stanli/_abi.py against the C headers that it is generated from.

Needs only the Python standard library: no numpy and no built runtime, so it
runs in the static checks. tests/test_python.py checks the same module
against a loaded runtime.
"""
import contextlib
import ctypes
import importlib.util
import io
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Loaded by path: importing the stanli package would need numpy and the
# runtime library.
abi = load("stanli_abi", "python/stanli/_abi.py")
gen = load("gen_python_abi", "tools/gen_python_abi.py")


def header_text(path):
    """The header without comments; for function.hpp, its extern "C" block."""
    text = (ROOT / path).read_text(encoding="utf-8")
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//[^\n]*", " ", text)
    if path.endswith(".hpp"):
        text = text.split('extern "C" {', 1)[1].split("namespace stanli", 1)[0]
    return text


def declared_functions():
    """{name: number of parameters} for every function in the headers.

    Written apart from the generator's parser so that the two can disagree.
    A callback typedef, "(*name)(", does not match.
    """
    out = {}
    for path, _ in gen.HEADERS:
        for name, params in re.findall(r"\b(stanli_\w+)\s*\(([^()]*)\)\s*;",
                                       header_text(path)):
            params = params.strip()
            out[name] = 0 if params in ("", "void") else params.count(",") + 1
    return out


class GeneratedModuleTest(unittest.TestCase):
    def test_the_module_is_up_to_date(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "tools/gen_python_abi.py"), "--check"],
            capture_output=True, text=True)
        self.assertEqual(result.returncode, 0,
                         result.stderr + "\nrun tools/gen_python_abi.py")

    def test_check_reports_a_header_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            for path, _ in gen.HEADERS:
                (tmp / path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(ROOT / path, tmp / path)
            for out_rel in gen.OUTPUTS:
                (tmp / out_rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(ROOT / out_rel, tmp / out_rel)
            self.assertEqual(gen.main(["--check", "--root", str(tmp)]), 0)
            capi = tmp / "runtime/include/stanli/capi.h"
            text = capi.read_text(encoding="utf-8")
            capi.write_text(text.replace("  int parallel_blas;\n",
                                         "  double parallel_blas;\n"),
                            encoding="utf-8")
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(gen.main(["--check", "--root", str(tmp)]), 1)
            self.assertIn("out of date", err.getvalue())
            self.assertIn(gen.OUTPUT, err.getvalue())
            self.assertIn(gen.JS_WORKER_OUTPUT, err.getvalue())
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(gen.main(["--root", str(tmp)]), 0)
            self.assertIn('("parallel_blas", ctypes.c_double)',
                          (tmp / gen.OUTPUT).read_text(encoding="utf-8"))
            self.assertIn('"parallel_blas": "f64"',
                          (tmp / gen.JS_WORKER_OUTPUT).read_text(
                              encoding="utf-8"))
            self.assertEqual(gen.main(["--check", "--root", str(tmp)]), 0)

    def test_generated_c_and_r_layout_tables_cover_expected_structs(self):
        h = gen.parse()
        capi_inc = (ROOT / gen.CAPI_LAYOUTS_OUTPUT).read_text(encoding="utf-8")
        r_inc = (ROOT / gen.R_LAYOUTS_OUTPUT).read_text(encoding="utf-8")
        for name, fields, _ in h.structs:
            if name == "stanli_field_layout":
                continue
            for field, _ in fields:
                self.assertIn(f"STANLI_FIELD({name}, {field}),", capi_inc)
        capi_lines = [l.strip() for l in capi_inc.splitlines()
                      if l.strip().startswith("STANLI_FIELD(")]
        self.assertEqual(capi_lines[0],
                         "STANLI_FIELD(stanli_model_opts, struct_size),")
        self.assertEqual(capi_lines[20],
                         "STANLI_FIELD(stanli_sample_opts, struct_size),")
        for name in (gen.R_REQUIRED_STRUCTS + gen.R_WALNUTS_OUT_STRUCTS
                     + gen.R_WHITEN_STRUCTS):
            fields = dict(h.raw_struct_map()[name])
            for field in fields:
                self.assertIn(f"LAYOUT({name}, {field}),", r_inc)
        self.assertIn("k_whiten_layouts[]", r_inc)
        self.assertIn("LAYOUT(stanli_laplace_whiten_opts, struct_size),", r_inc)
        self.assertIn("LAYOUT(stanli_whitening_report, struct_size),", r_inc)

    def test_generated_js_meta_blocks_match_headers(self):
        worker_js = (ROOT / gen.JS_WORKER_OUTPUT).read_text(encoding="utf-8")
        index_mjs = (ROOT / gen.JS_INDEX_OUTPUT).read_text(encoding="utf-8")
        self.assertIn("const FIELD_LAYOUT_WORDS = 5;", worker_js)
        self.assertIn("const FIELD_LAYOUT_STRIDE = 20;", worker_js)
        self.assertIn(f"const N_SAMPLER_COLS = {abi.STANLI_N_SAMPLER_COLS};",
                      worker_js)
        self.assertIn(
            f"const N_PATHFINDER_SUMMARY = {abi.STANLI_N_PATHFINDER_SUMMARY};",
            worker_js)
        self.assertIn(
            f"const STANLI_N_SAMPLER_COLS = {abi.STANLI_N_SAMPLER_COLS};",
            index_mjs)

    def test_an_unknown_type_is_an_error_not_a_guess(self):
        h = gen.Header()
        with self.assertRaises(gen.AbiError):
            gen.parse_statement("float stanli_f(long double x)", "x.h", h)
        with self.assertRaises(gen.AbiError):
            gen.parse_statement("int stanli_g(unknown_t* x)", "x.h", h)

    def test_trailing_const_char_return_is_a_string(self):
        h = gen.Header()
        for spec in ("const char*", "char const*", "const char* const",
                     "char const* const"):
            with self.subTest(spec=spec):
                self.assertEqual(gen.ctype(spec, h, "return"),
                                 "ctypes.c_char_p")
        # Only the pointer is const: the caller frees the string.
        for spec in ("char*", "char* const"):
            with self.subTest(spec=spec):
                self.assertEqual(gen.ctype(spec, h, "return"),
                                 "ctypes.c_void_p")

    def test_callbacks_and_structs_may_refer_to_each_other(self):
        # A struct that holds a callback, and a later callback that takes
        # a pointer to that struct: the module must import either way.
        h = gen.Header()
        for stmt in [
                "typedef void (*stanli_t_cb)(void* user)",
                "struct stanli_t_a { stanli_t_cb cb; int n; }",
                "typedef int (*stanli_t_cb2)(const struct stanli_t_a* a, "
                "void* user)",
                "int stanli_t_run(struct stanli_t_a* a, stanli_t_cb2 f)"]:
            gen.parse_statement(stmt, "t.h", h)
        h.structs = [(n, f, "include/stanli/t.h") for n, f, _ in h.structs]
        module = {}
        exec(compile(gen.render(h), "<generated>", "exec"), module)
        a = module["stanli_t_a"]
        self.assertEqual(module["stanli_t_cb2"]._argtypes_,
                         (ctypes.POINTER(a), ctypes.c_void_p))
        self.assertIs(dict(a._fields_)["cb"], module["stanli_t_cb"])
        self.assertEqual(module["PROTOTYPES"]["stanli_t_run"],
                         (ctypes.c_int,
                          [ctypes.POINTER(a), module["stanli_t_cb2"]]))

    def test_forward_declared_struct_keeps_pointer_type_in_callback(self):
        h = gen.Header()
        stmts = [
            "struct stanli_t_fwd",
            "typedef int (*stanli_t_fwd_cb)(const struct stanli_t_fwd* a)",
            "struct stanli_t_fwd { int n; }",
        ]
        gen.collect_struct_names(stmts, h)
        for stmt in stmts:
            gen.parse_statement(stmt, "t.h", h)
        h.structs = [(n, f, "include/stanli/t.h") for n, f, _ in h.structs]
        module = {}
        exec(compile(gen.render(h), "<generated>", "exec"), module)
        fwd = module["stanli_t_fwd"]
        self.assertEqual(module["stanli_t_fwd_cb"]._argtypes_,
                         (ctypes.POINTER(fwd),))

    def test_integer_literals_follow_c_bases(self):
        for literal, value in [("0", 0), ("10", 10), ("-7", -7),
                               ("010", 8), ("-010", -8), ("0x1F", 31),
                               ("0X10", 16), ("0b101", 5), ("0B11", 3)]:
            with self.subTest(literal=literal):
                self.assertEqual(gen.c_int(literal, "t.h"), value)
        for literal in ("09", "08", "0x", "0b2", "1u", "12abc"):
            with self.subTest(literal=literal):
                with self.assertRaises(gen.AbiError):
                    gen.c_int(literal, "t.h")
        h = gen.Header()
        gen.defines("#define STANLI_T_OCT 010\n#define STANLI_T_HEX 0x10\n",
                    "t.h", h)
        gen.parse_statement("enum { STANLI_T_E = 010, STANLI_T_F }", "t.h", h)
        self.assertEqual(h.constants, [
            ("STANLI_T_OCT", 8, "t.h"), ("STANLI_T_HEX", 16, "t.h"),
            ("STANLI_T_E", 8, "t.h"), ("STANLI_T_F", 9, "t.h")])
        with self.assertRaises(gen.AbiError):
            gen.defines("#define STANLI_T_BAD 09\n", "t.h", gen.Header())
        with self.assertRaises(gen.AbiError):
            gen.parse_statement("enum { STANLI_T_BAD = 09 }", "t.h",
                                gen.Header())

    def test_output_does_not_depend_on_where_it_runs(self):
        text = gen.render(gen.parse())
        self.assertNotIn(str(ROOT), text)
        self.assertNotIn("\r", text)
        self.assertTrue(all(len(line) <= 79 for line in text.splitlines()))


class FunctionsTest(unittest.TestCase):
    def test_every_header_function_is_bound_with_its_arity(self):
        declared = declared_functions()
        self.assertGreater(len(declared), 100)
        self.assertEqual(sorted(declared), sorted(abi.PROTOTYPES))
        for name, n in declared.items():
            with self.subTest(function=name):
                self.assertEqual(len(abi.PROTOTYPES[name][1]), n)

    def test_bound_functions_are_the_exported_ones(self):
        # tools/exported_symbols.def lists what stanli.dll exports, from its
        # own reading of the same headers (BridgeStan's bs_* aside).
        exported = {line.strip() for line in
                    (ROOT / "tools/exported_symbols.def").read_text(
                        encoding="utf-8").splitlines()
                    if line.strip().startswith("stanli_")}
        self.assertEqual(exported, set(abi.PROTOTYPES))

    def test_memory_the_caller_frees_stays_an_address(self):
        # c_char_p would copy the string and lose the pointer to free.
        for name in ("stanli_take_messages", "stanli_message_queue_take",
                     "stanli_model_bridgestan_data"):
            self.assertIs(abi.PROTOTYPES[name][0], ctypes.c_void_p, name)
        self.assertEqual(abi.PROTOTYPES["stanli_string_free"],
                         (None, [ctypes.c_void_p]))
        self.assertIs(abi.PROTOTYPES["stanli_build_id"][0], ctypes.c_char_p)

    def test_callbacks_are_typed(self):
        args = abi.PROTOTYPES["stanli_sample"][1]
        self.assertIn(ctypes.POINTER(abi.stanli_run_callbacks), args)
        self.assertIn(ctypes.POINTER(abi.stanli_sample_report), args)

    def test_bind_sets_prototypes_and_skips_missing_functions(self):
        class Fn:
            restype = argtypes = None

        class Lib:
            stanli_build_id = Fn()

        lib = abi.bind(Lib())
        self.assertIs(lib.stanli_build_id.restype, ctypes.c_char_p)
        self.assertEqual(lib.stanli_build_id.argtypes, [])


class StructsAndConstantsTest(unittest.TestCase):
    def test_struct_fields_follow_the_header(self):
        for path, _ in gen.HEADERS:
            text = header_text(path)
            bodies = re.findall(r"typedef struct \{([^{}]*)\}\s*(\w+)\s*;",
                                text)
            bodies += [(b, n) for n, b in
                       re.findall(r"struct (\w+) \{([^{}]*)\}\s*;", text)]
            for body, name in bodies:
                with self.subTest(struct=name):
                    fields = re.findall(r"(\w+)\s*;", body)
                    self.assertEqual(
                        [f for f, _ in abi.STRUCTS[name]._fields_], fields)

    def test_struct_field_types(self):
        types = dict(abi.stanli_sample_opts._fields_)
        self.assertIs(types["seed"], ctypes.c_uint32)
        self.assertIs(types["delta"], ctypes.c_double)
        self.assertIs(types["inits"], ctypes.POINTER(ctypes.c_double))
        self.assertIs(types["resume_in"], ctypes.POINTER(ctypes.c_void_p))
        self.assertIs(types["resume_in_len"], ctypes.POINTER(ctypes.c_size_t))
        self.assertIs(types["resume_out"], ctypes.c_void_p)
        self.assertIs(dict(abi.stanli_field_layout._fields_)["type"],
                      ctypes.c_char_p)

    def test_constants_follow_the_header(self):
        text = (ROOT / "runtime/include/stanli/capi.h").read_text(
            encoding="utf-8")
        defines = re.findall(r"^#define (STANLI_\w+) (-?\d+)$", text, re.M)
        self.assertIn(("STANLI_ABI_VERSION", str(abi.STANLI_ABI_VERSION)),
                      defines)
        for name, value in defines:
            self.assertEqual(getattr(abi, name), int(value), name)
        for name, value in re.findall(r"^\s+(STANLI_\w+) = (-?\d+)", text,
                                      re.M):
            self.assertEqual(getattr(abi, name), int(value), name)
        # Members without a value count up from the one before.
        self.assertEqual(abi.STANLI_STAT_RHAT, 9)
        self.assertEqual(abi.STANLI_N_SUMMARY_STATS, 10)
        self.assertEqual(abi.STANLI_N_SUMMARY_STATS, len(
            re.findall(r"^\s+STANLI_STAT_\w+", text, re.M)))


if __name__ == "__main__":
    unittest.main()
