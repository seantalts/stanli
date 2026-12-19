#!/usr/bin/env python3
"""Selection of the corpus models that a compiler-pipeline change must time."""
import csv
import pathlib
import statistics
import sys
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import bench_select as select

# Text in the format of execution_manifest --program.
OPS = """program log_prob forward_only=0 parallel_blas=0 slots 2 4
function 0 role=0 params %0 results %3
  region 0 args
    %1:e0r1l0f3s0[4] = CallKernel.0 law=0 flags=2 aux=0 (OP_ADD_DIAG) %0 %0
    %2:e0r1l0f3s0[6] = CallKernel.0 law=0 flags=2 aux=1 (OP_ADD_DIAG) %1 %0
    %3:e0r1l0f3s0[6] = CallKernel.0 law=0 flags=2 aux=2 (OP_TRANSPOSE) %2
site 0 OP_ADD_DIAG variant=0 mask=3 unit=0 udata=0 in 2 2 out 4 idata
"""
NEW_OPS = OPS.replace("(OP_ADD_DIAG) %0 %0", "(OP_DIAG_MATRIX) %0").replace(
    "(OP_ADD_DIAG) %1 %0", "(OP_CUMSUM) %1 %0").replace(
    "(OP_TRANSPOSE) %2", "(OP_CUMSUM) %2 %0")

LOOP_OPS = """program log_prob forward_only=0 parallel_blas=0 slots 1 1
function 0 role=0 params %0 results %4
  region 0 args
    %1:e0r0l0f3s0 = For.0 law=0 flags=0 aux=0 %0
      region 1 args %2:e1r0l0f4s0
        %3:e0r1l0f3s0[4] = CallKernel.0 law=0 flags=2 aux=0 (OP_MATRIX_EXP) %0
    %4:e0r0l0f3s0 = CallKernel.0 law=0 flags=2 aux=1 (OP_GATHER) %1
"""


def program(ops=OPS, mir="aa", wa_ops=OPS):
    return dict(mir=mir, ops=ops, wa_ops=wa_ops)


class OpcodeTests(unittest.TestCase):
    def test_counts_kernel_calls_and_skips_the_site_table(self):
        self.assertEqual(select.opcode_counts(OPS), {"ADD_DIAG": 2, "TRANSPOSE": 1})

    def test_model_prints_before_the_dump_are_ignored(self):
        printed = "Number of groups: 1\n\nGroup 1: [1,2]\n" + OPS
        self.assertEqual(select.opcode_counts(printed), {"ADD_DIAG": 2, "TRANSPOSE": 1})

    def test_the_two_programs_split_at_the_write_array_header(self):
        wa = OPS.replace("program log_prob", "program write_array")
        self.assertEqual(select.split_programs(OPS + wa), (OPS, wa))
        self.assertEqual(select.split_programs(OPS), (OPS, ""))

    def test_named_opcodes_match_whole_names_with_or_without_the_prefix(self):
        ops = "    %1:e0r0l0f3s0 = CallKernel.0 law=0 flags=2 aux=0 (OP_CATEGORICAL_LOGIT) %0\n"
        self.assertEqual(select.used_opcodes(ops, ["OP_CATEGORICAL"]), [])
        self.assertEqual(select.used_opcodes(ops, ["CATEGORICAL_LOGIT"]), ["CATEGORICAL_LOGIT"])

    def test_opcodes_inside_a_loop_body_count(self):
        self.assertEqual(select.opcode_counts(LOOP_OPS), {"MATRIX_EXP": 1, "GATHER": 1})
        self.assertEqual(select.used_opcodes(LOOP_OPS, ["OP_MATRIX_EXP", "OP_ADD"]),
                         ["MATRIX_EXP"])

    def test_opcode_names_come_from_the_op_table(self):
        table = "  X(OP_MATVEC)                        \\\n  X(OP_CATEGORICAL)   \\\n"
        self.assertEqual(select.table_opcodes(table), {"MATVEC", "CATEGORICAL"})

    def test_list_entries_with_arguments_are_opcodes_too(self):
        table = ("  X(OP_NORMAL_LPDF, normal_lpdf, 3, 3)         \\\n"
                 "  X(OP_LOGIT)  \\\n")
        self.assertEqual(select.table_opcodes(table), {"NORMAL_LPDF", "LOGIT"})


class ChangeTests(unittest.TestCase):
    def test_identical_programs_are_unchanged(self):
        self.assertIsNone(select.program_change(program(), program()))

    def test_summary_names_the_opcode_count_changes(self):
        self.assertEqual(select.program_change(program(), program(ops=NEW_OPS)),
                         "ops 3 -> 3: -ADD_DIAG x2, -TRANSPOSE, +DIAG_MATRIX, "
                         "+CUMSUM x2")

    def test_a_change_only_inside_a_loop_body_is_a_program_change(self):
        replaced = LOOP_OPS.replace("MATRIX_EXP", "QUAD_FORM_SYM")
        self.assertEqual(select.program_change(program(LOOP_OPS), program(replaced)),
                         "ops 2 -> 2: -MATRIX_EXP, +QUAD_FORM_SYM")
        moved = LOOP_OPS.replace("(OP_MATRIX_EXP) %0", "(OP_MATRIX_EXP) %2")
        self.assertEqual(select.program_change(program(LOOP_OPS), program(moved)),
                         "ops 2 -> 2: same opcodes, different operands")

    def test_a_change_only_in_the_write_array_program_is_a_program_change(self):
        replaced = LOOP_OPS.replace("MATRIX_EXP", "QUAD_FORM_SYM")
        self.assertEqual(select.program_change(program(wa_ops=LOOP_OPS),
                                               program(wa_ops=replaced)),
                         "write_array ops 2 -> 2: -MATRIX_EXP, +QUAD_FORM_SYM")
        self.assertEqual(select.program_change(program(wa_ops=""), program()),
                         "write_array ops 0 -> 3: +ADD_DIAG x2, +TRANSPOSE")
        both = select.program_change(program(), program(ops=NEW_OPS, wa_ops=NEW_OPS))
        self.assertTrue(both.startswith("ops 3 -> 3: "), both)
        self.assertIn("; write_array ops 3 -> 3: ", both)

    def test_opcodes_used_only_by_the_write_array_count(self):
        self.assertEqual(select.program_opcodes(program(wa_ops=LOOP_OPS),
                                                ["OP_MATRIX_EXP", "OP_ADD"]),
                         ["MATRIX_EXP"])

    def test_operand_and_mir_differences_are_reported(self):
        moved = OPS.replace("(OP_ADD_DIAG) %1 %0", "(OP_ADD_DIAG) %0 %1")
        self.assertEqual(select.program_change(program(), program(ops=moved)),
                         "ops 3 -> 3: same opcodes, different operands")
        site = OPS.replace("mask=3", "mask=1")
        self.assertEqual(select.program_change(program(), program(ops=site)),
                         "ops 3 -> 3: same opcodes, different operands")
        self.assertEqual(select.program_change(program(), program(mir="bb")),
                         "MIR differs; programs identical")


class PreparationTests(unittest.TestCase):
    def test_regression_needs_two_percent_and_five_milliseconds(self):
        self.assertFalse(select.prep_regressed(0.010, 0.014))
        self.assertTrue(select.prep_regressed(0.010, 0.0151))
        self.assertFalse(select.prep_regressed(1.0, 1.019))
        self.assertTrue(select.prep_regressed(1.0, 1.021))


SUMMARY = REPO / "output/corpus-performance/benchmark-summary.tsv"
MAX_SPREAD = 0.04
MAX_SPREAD_MULTIPLE = 2.5


def relative_spread(summary):
    with open(summary, newline="") as stream:
        return {row["model"]: float(row["paired_speedup_mad"]) / float(row["paired_speedup"])
                for row in csv.DictReader(stream, delimiter="\t") if row["paired_speedup"]}


class ControlTests(unittest.TestCase):
    def test_the_control_set_is_pinned(self):
        self.assertEqual(select.CONTROLS, (
            "i319_pois_re2", "sw_ar", "eight_schools_noncentered", "hmm_example",
            "one_comp_mm_elim_abs", "gpcm_latent_reg_irt", "cm_lba2",
            "mlumr_survival_mspline_relaxed", "hierarchical_gp", "kronecker_gp",
            "oncobayes2_blrm_exnex_combo3"))

    def test_every_control_is_quiet_in_the_published_run(self):
        spread = relative_spread(SUMMARY)
        limit = max(MAX_SPREAD, MAX_SPREAD_MULTIPLE * statistics.median(spread.values()))
        for name in select.CONTROLS:
            self.assertIn(name, spread)
            self.assertLessEqual(spread[name], limit, name)


class SelectionTests(unittest.TestCase):
    def test_every_reason_selects_and_failures_are_never_dropped(self):
        chosen = select.selection(
            models=["a", "b", "c", "d", "e", "f"],
            changes={"a": "ops 3 -> 2: -TRANSPOSE"},
            opcode_users={"a": ["CATEGORICAL"], "b": ["CATEGORICAL"]},
            prep_flags={"c": "preparation 10.0 -> 20.0 ms"},
            failures={"d": "base manifest failed (exit -6)"},
            controls=["e"])
        self.assertEqual(chosen, {
            "a": ["program: ops 3 -> 2: -TRANSPOSE", "uses CATEGORICAL"],
            "b": ["uses CATEGORICAL"],
            "c": ["preparation 10.0 -> 20.0 ms"],
            "d": ["unresolved: base manifest failed (exit -6)"],
            "e": ["control"]})

    def test_unknown_controls_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "zz"):
            select.selection(models=["a"], changes={}, opcode_users={}, prep_flags={},
                             failures={}, controls=["zz"])



class CompilerResolutionTests(unittest.TestCase):
    def test_prefers_stanli_compile_and_falls_back_to_vectorize_probe(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            embed = pathlib.Path(tmp)
            probe = embed / "stanli-vectorize-probe"
            probe.write_text("#!/bin/sh\n")
            self.assertEqual(select.resolve_compiler(embed),
                             (probe, ["--vectorize-loops", "on"]))
            cli = embed / "stanli-compile"
            cli.write_text("#!/bin/sh\n")
            self.assertEqual(select.resolve_compiler(embed), (cli, ["--model-only"]))

if __name__ == "__main__":
    unittest.main()
