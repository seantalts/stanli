"""Preparing a model must stay linear in the depth of an expression, and a
very deep expression must prepare at the default 8 MB stack or fail cleanly.

The first model has a left-associated sum 20000 terms deep inside a branch that
a literal condition never takes. Preparation still reads, decodes and probes
the whole log_prob block, so a per-node walk of every subtree is quadratic in
the depth: seconds here, tens of milliseconds when linear.
"""
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools" / "hp"))
import portable_mir_wire as wire  # noqa: E402

DEPTH = 20000
TOO_DEEP = 100000
BOUND_SECONDS = 3.0

# The programs are streamed straight to STANLI6 portable MIR via the
# spec-driven Python writer (tools/hp/portable_mir_wire.py, generated from
# compiler/portable_ir/wire_spec.json), because stanc3 takes seconds to compile
# an expression 100000 levels deep and building 100000-deep Python dataclass
# trees would hit Python's recursion limit.
_REAL_VIEW = wire.UnsizedView(0, "Real")
_INT_VIEW = wire.UnsizedView(0, "Int")


def _encode(fn) -> bytes:
    w = wire.Writer()
    fn(w)
    return w.to_bytes()


def real_meta(data_only: bool) -> bytes:
    return _encode(lambda w: wire.write_expr_meta(w, _REAL_VIEW, data_only, False))


def var(name: str, data_only: bool = False) -> bytes:
    return _encode(
        lambda w: wire.write_expr(
            w, wire.Expr(kind="Var", unsized=_REAL_VIEW, data_only=data_only,
                         promoted=False, raw="", name=name)
        )
    )


def lit(value: float) -> bytes:
    return _encode(
        lambda w: wire.write_expr(
            w, wire.Expr(kind="LitReal", unsized=_REAL_VIEW, data_only=True,
                         promoted=False, raw="", lit_f=value)
        )
    )


def lit_int(value: int) -> bytes:
    return _encode(
        lambda w: wire.write_expr(
            w, wire.Expr(kind="LitInt", unsized=_INT_VIEW, data_only=True,
                         promoted=False, raw="", lit_i=value)
        )
    )


def call_head(name: str, n_args: int, fn_lib: str = "StanLib",
              fn_suffix: str = "Plain", fn_propto: bool = False) -> bytes:
    return _encode(
        lambda w: wire.write_expr_fun_app_head(
            w, name, n_args, fn_lib=fn_lib, fn_suffix=fn_suffix,
            fn_propto=fn_propto
        )
    )


def call(name: str, args, data_only: bool = False, **kwargs) -> bytes:
    return (call_head(name, len(args), **kwargs) + b"".join(args) +
            real_meta(data_only))


def read_param() -> bytes:
    """real NAME = FnReadParam(), an unconstrained real parameter."""
    return call("FnReadParam", [], fn_lib="Internal")


def declare(name: str, init: bytes, data_only: bool = False,
            read: bool = False) -> bytes:
    """A real declaration with an initial value; `read` marks a parameter."""
    def _emit(w: wire.Writer) -> None:
        w.u8(wire.STMT_TAGS_BY_NAME["Decl"])
        w.string(name)
        wire.write_decl_type(
            w, wire.DeclType(is_sized=True,
                             sized=wire.SizedType("SReal", [], "", ""))
        )
        w.bool(data_only)
        w.bool(True)
        w.raw(init)
        wire.write_optional_transform(
            w, wire.Transform("Identity", [], "") if read else None
        )
        w.u32(0)  # read_dims
        w.string("")  # raw
    return _encode(_emit)


def target(value: bytes) -> bytes:
    def _emit(w: wire.Writer) -> None:
        w.u8(wire.STMT_TAGS_BY_NAME["TargetPE"])
        w.raw(value)
        w.string("")  # raw
    return _encode(_emit)


def block(statements) -> bytes:
    def _emit(w: wire.Writer) -> None:
        w.u8(wire.STMT_TAGS_BY_NAME["Block"])
        w.write_list(statements, w.raw)
        w.string("")  # raw
    return _encode(_emit)


def write(name: str) -> bytes:
    """FnWriteParam(NAME), one write_array column."""
    return _encode(
        lambda w: wire.write_stmt(
            w,
            wire.Stmt(
                kind="NRFunApp",
                fn_lib="Internal",
                fn_name="FnWriteParam",
                fn_suffix="Plain",
                args=[
                    wire.Expr(kind="Var", unsized=_REAL_VIEW, data_only=True,
                              promoted=False, raw="", name=name)
                ],
                write_transform=None,
            ),
        )
    )


def program(log_prob, outputs, generated=(), first_generated: int = 0) -> str:
    """The STANLI6 document of a program with no data and no functions.
    `outputs` are (name, block) pairs."""
    return wire.encode_program_bytes(
        log_prob_stmts=log_prob,
        outputs=outputs,
        generated_stmts=generated,
        first_generated=first_generated,
    )


def model(depth: int) -> str:
    """theta ~ normal(0, 1), and inside if (0) a target increment of a
    left-associated sum of depth + 1 thetas."""
    theta = var("theta")
    chain = (call_head("Plus__", 2) * depth + theta +
             (theta + real_meta(False)) * depth)
    density = call("normal_lpdf", [theta, lit(0.0), lit(1.0)],
                   fn_suffix="Lpdf", fn_propto=True)
    condition = lit_int(0)
    def _emit_branch(w: wire.Writer) -> None:
        w.u8(wire.STMT_TAGS_BY_NAME["IfElse"])
        w.raw(condition)
        w.write_list([block([target(chain)])], w.raw)
        w.string("")  # raw
    branch = _encode(_emit_branch)
    return program([declare("theta", read_param(), read=True),
                    target(density), branch], [("theta", "Parameters")])


def default_stack():
    import resource
    soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
    want = 8 * 1024 * 1024
    if hard != resource.RLIM_INFINITY:
        want = min(want, hard)
    resource.setrlimit(resource.RLIMIT_STACK, (want, hard))


def deep_expr(kind: str, depth: int, data_only: bool) -> bytes:
    """A depth-deep sum of sin(mu * k), or sin(sin(...(mu)))."""
    mu = var("mu", data_only)
    if kind == "call":
        return (call_head("sin", 1) * depth + mu +
                real_meta(data_only) * depth)

    def term(k: int) -> bytes:
        return call("sin", [call("Times__", [mu, lit(float(k))], data_only)],
                    data_only)
    parts = [call_head("Plus__", 2) * (depth - 1), term(1)]
    parts += [term(k) + real_meta(data_only) for k in range(2, depth + 1)]
    return b"".join(parts)


def live_model(kind: str, depth: int, gq_depth: int = 0) -> str:
    """target += a depth-deep expression of mu; with gq_depth, generated
    quantities also computes a gq_depth-deep expression of mu."""
    log_prob = [declare("mu", read_param(), read=True),
                target(deep_expr(kind, depth, False))]
    if not gq_depth:
        return program(log_prob, [("mu", "Parameters")])
    generated = [declare("mu", read_param(), data_only=True, read=True),
                 write("mu"),
                 declare("g", deep_expr(kind, gq_depth, True), data_only=True),
                 write("g")]
    return program(
        log_prob,
        [("mu", "Parameters"), ("g", "GeneratedQuantities")],
        generated,
        2,
    )


def prepare(text, parallel_wa="auto"):
    with tempfile.TemporaryDirectory() as directory:
        mir = Path(directory) / "deep.mir"
        data = Path(directory) / "data.json"
        mir.write_text(text)
        data.write_text("{}")
        start = time.perf_counter()
        run = subprocess.run([BENCH_GRAD, str(mir), str(data), "--prep",
                              f"--parallel-wa={parallel_wa}"],
                             capture_output=True, text=True,
                             preexec_fn=default_stack)
        return run, time.perf_counter() - start


# CTest runs this class alone, since it checks a time bound.
@unittest.skipIf(sys.platform == "win32", "needs setrlimit for the stack")
class DeepExpressionPrepTime(unittest.TestCase):
    def test_prep_is_linear_in_depth(self):
        run, elapsed = prepare(model(DEPTH))
        self.assertEqual(run.returncode, 0, run.stderr[-400:])
        self.assertLess(elapsed, BOUND_SECONDS,
                        f"prep of a {DEPTH}-deep expression took {elapsed:.2f} s")


@unittest.skipIf(sys.platform == "win32", "needs setrlimit for the stack")
class DeepExpressionPrep(unittest.TestCase):
    def test_deep_sum_prepares_at_default_stack(self):
        run, _ = prepare(live_model("sum", DEPTH))
        self.assertEqual(run.returncode, 0, run.stderr[-400:])

    def test_deep_call_prepares_at_default_stack(self):
        run, _ = prepare(live_model("call", DEPTH))
        self.assertEqual(run.returncode, 0, run.stderr[-400:])

    def test_excessive_depth_is_a_clean_error(self):
        for kind in ("sum", "call"):
            with self.subTest(kind=kind):
                run, _ = prepare(live_model(kind, TOO_DEEP))
                self.assertEqual(run.returncode, 1, f"signal {-run.returncode}")
                self.assertIn("nested too deeply", run.stderr)

    def test_deep_generated_quantities_prepare_beside_log_prob(self):
        for kind in ("sum", "call"):
            cases = [(2, "force")] + [(DEPTH, mode) for mode in ("auto", "off")]
            for depth, mode in cases:
                with self.subTest(kind=kind, depth=depth, mode=mode):
                    run, _ = prepare(live_model(kind, depth, gq_depth=DEPTH),
                                     mode)
                    self.assertEqual(run.returncode, 0, run.stderr[-400:])

    def test_excessive_generated_quantities_depth_is_the_same_error(self):
        for kind in ("sum", "call"):
            with self.subTest(kind=kind):
                text = live_model(kind, 2, gq_depth=TOO_DEEP)
                beside, _ = prepare(text, "force")
                alone, _ = prepare(text, "off")
                self.assertEqual(beside.returncode, 1, f"signal {-beside.returncode}")
                self.assertIn("nested too deeply", beside.stderr)
                self.assertEqual(beside.stderr, alone.stderr)


if __name__ == "__main__":
    BENCH_GRAD = sys.argv.pop(1)
    unittest.main()
