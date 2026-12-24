"""Matrix callbacks preserve engines, solver outputs, and direct-RK parity."""
from collections import Counter
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import check_status  # noqa: E402


def callbacks(node):
    if isinstance(node, dict):
        if "callback" in node:
            yield node
        for value in node.values():
            yield from callbacks(value)
    elif isinstance(node, list):
        for value in node:
            yield from callbacks(value)


def main(check, manifest):
    for family in ("matrix_callback_contexts", "nested_callback_contexts"):
        for suffix in ("", "_fallback"):
            stem = ROOT / "tests/fixtures" / (family + suffix)
            report = json.loads(subprocess.check_output(
                [manifest, str(stem.with_suffix(".mir")),
                 str(stem.with_suffix(".json"))], text=True))
            selected = list(callbacks(report["log_prob"]))
            assert Counter(node["operation"] for node in selected) == {
                "OP_ODE": 2, "OP_DAE": 2, "OP_ALGEBRA_SOLVER": 2,
                "OP_QUADRATURE": 2, "OP_ODE_ADJOINT": 2}, selected
            # The _fallback twins size a local at run time; that lowers to
            # StanLIR too, and no callback runs in the MIR interpreter.
            for node in selected:
                callback = node["callback"]
                assert callback["value_engine"] == "stanlir", callback
            # Runtime data-only reals stay in the output graph.
            wa = report["write_array"]
            assert wa.get("value_engine") != "mir_interpreter", wa
            wa_callbacks = list(callbacks(wa))
            assert len(wa_callbacks) == 5, wa
            for node in wa_callbacks:
                assert node["callback"]["value_engine"] == "stanlir", node
                # Generated quantities solve on data: no input is active.
                assert node["variant"] == 0, node
    for name in ("ode_runtime_for", "for_bound_semantics", "ode_integer_arithmetic",
                 "ode_nested_callback", "ode_runtime_index",
                 "ode_constant_loop", "ode_retained_loop", "ode_nested_for"):
        stem = ROOT / "tests/fixtures" / name
        report = json.loads(subprocess.check_output(
            [manifest, str(stem.with_suffix(".mir")),
             str(stem.with_suffix(".json"))], text=True))
        for phase in ("log_prob", "write_array"):
            assert report[phase].get("value_engine") != "mir_interpreter", report
            selected = list(callbacks(report[phase]))
            assert selected, (phase, report)
            assert all(n["callback"]["value_engine"] == "stanlir"
                       for n in selected), (phase, selected)

    for name in ("gq_callback_runtime_integer", "gq_callback_runtime_control",
                 "gq_callback_ode_controls", "gq_callback_solver_controls",
                 "gq_callback_integer_contexts",
                 "gq_callback_integer_contexts_fallback"):
        stem = ROOT / "tests/fixtures" / name
        report = json.loads(subprocess.check_output(
            [manifest, str(stem.with_suffix(".mir")),
             str(stem.with_suffix(".json"))], text=True))
        wa = report["write_array"]
        assert wa.get("value_engine") != "mir_interpreter", wa
        selected = list(callbacks(wa))
        expected_count = {"gq_callback_ode_controls": 7, "gq_callback_solver_controls": 9,
                          "gq_callback_runtime_integer": 1, "gq_callback_runtime_control": 1}.get(name, 5)
        assert len(selected) == expected_count, wa
        for node in selected:
            assert node["callback"]["value_engine"] == "stanlir", node
            assert node.get("input_adjoint_mask", 0) == 0, node

    stem = ROOT / "tests/fixtures/gq_callback_shared_function"
    report = json.loads(subprocess.check_output(
        [manifest, str(stem.with_suffix(".mir")),
         str(stem.with_suffix(".json"))], text=True))
    selected = list(callbacks(report["write_array"]))
    assert Counter(n["operation"] for n in selected) == {"OP_ODE": 1, "OP_ALGEBRA_SOLVER": 1}
    for node in selected:
        assert node["variant"] == 0, node
        assert node.get("input_adjoint_mask", 0) == 0, node

    stem = ROOT / "tests/fixtures/matrix_callback_value_fallback"
    report = json.loads(subprocess.check_output(
        [manifest, str(stem.with_suffix(".mir")),
         str(stem.with_suffix(".json"))], text=True))
    # Its generated quantities size a local at run time too, and lower.
    assert report["write_array"].get("value_engine") != "mir_interpreter", report

    for name in ("ode_matrix_callback", "ode_matrix_callback_flat"):
        stem = ROOT / "tests/fixtures" / name
        report = json.loads(subprocess.check_output(
            [manifest, str(stem.with_suffix(".mir")),
             str(stem.with_suffix(".json"))], text=True))
        selected = list(callbacks(report["log_prob"]))
        assert selected and all(n["callback"]["value_engine"] == "stanlir" for n in selected)
        assert all(n["direct_rk_enabled"] for n in selected)
        for point in range(3):
            results = []
            for disabled in (False, True):
                env = os.environ.copy()
                env.pop("STANLI_NO_ODE_DIRECT_RK", None)
                if disabled:
                    env["STANLI_NO_ODE_DIRECT_RK"] = "1"
                run, status = check_status.run_check(
                    [check, str(stem.with_suffix(".stan")),
                     str(stem.with_suffix(".json")), "--mir",
                     str(stem.with_suffix(".mir")), "--wa-values",
                     "--point", str(point)],
                    env=env)
                assert run.returncode == 0, run.stderr
                values = status.point_lp_grad(point)
                assert values is not None, status.points
                wa = status.point_wa(point)
                assert wa is not None, status.points
                results.append((",".join(wa[0]), [struct.pack("d", float(v)) for v in [*values, *wa[1]]]))
            assert results[0] == results[1], (name, point, results)
    print("Matrix callback engine selection and direct-RK bitwise parity OK")


if __name__ == "__main__":
    main(*sys.argv[1:])
