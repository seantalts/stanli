"""Declarative single source of truth for StanLIR ops, sub-ops, traits, and
shared C++/Rust constants (TableGen-lite).

Run `python3 tools/ir_schema/gen_ir.py` to regenerate:
  - runtime/include/stanli/stanlir_ops_gen.hpp
  - rust/stanli_jit/src/slr1_gen.rs
"""

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

# Pipeline legality stages (bit positions).
STAGES: Tuple[Tuple[str, str, int], ...] = (
    ("High", "kStageHigh", 0),
    ("PostAD", "kStagePostAD", 1),
    ("Core", "kStageCore", 2),
)

ALL_STAGES = ("High", "PostAD", "Core")
PRE_CORE_STAGES = ("High", "PostAD")
POST_AD_STAGES = ("PostAD", "Core")

# Semantic op traits (bit positions).
TRAITS: Tuple[Tuple[str, str, int], ...] = (
    ("Pure", "kTraitPure", 0),
    ("MayThrow", "kTraitMayThrow", 1),
    ("NonDet", "kTraitNonDet", 2),
    ("Terminator", "kTraitTerminator", 3),
    ("HasRegions", "kTraitHasRegions", 4),
    ("WritesAdj", "kTraitWritesAdj", 5),
    ("ReadsTape", "kTraitReadsTape", 6),
    ("PassesPointers", "kTraitPassesPointers", 7),
    ("SideEffect", "kTraitSideEffect", 8),
)


@dataclass(frozen=True)
class OpDef:
  id: int
  name: str        # C++ OpKind enumerator & display name
  rust: str        # Rust slr1_gen::op constant name
  stages: Tuple[str, ...]
  traits: Tuple[str, ...]
  min_in: int
  max_in: Optional[int]   # None = unbounded (-1 in C++)
  min_out: int
  max_out: Optional[int]  # None = unbounded (-1 in C++)
  regions: int = 0


# Wire IDs 0..41 must stay stable for SLR1 binary compatibility.
# Reduce and Copy are lowered away by lower_to_core and forbidden in Core.
OPS: Tuple[OpDef, ...] = (
    OpDef(0, "Const", "CONST", ALL_STAGES, ("Pure",), 0, 0, 1, 1),
    OpDef(1, "Arg", "ARG", ALL_STAGES, ("Pure",), 0, 0, 1, 1),
    OpDef(2, "Unary", "UNARY", ALL_STAGES, ("Pure",), 1, 1, 1, 1),
    OpDef(3, "Binary", "BINARY", ALL_STAGES, ("Pure",), 2, 2, 1, 1),
    OpDef(4, "Ternary", "TERNARY", ALL_STAGES, ("Pure",), 3, 3, 1, 1),
    OpDef(5, "Cmp", "CMP", ALL_STAGES, ("Pure",), 2, 2, 1, 1),
    OpDef(6, "Select", "SELECT", ALL_STAGES, ("Pure",), 3, 3, 1, 1),
    OpDef(7, "Cast", "CAST", ALL_STAGES, ("Pure",), 1, 1, 1, 1),
    OpDef(8, "Extract", "EXTRACT", ALL_STAGES, ("Pure",), 2, 5, 1, 1),
    OpDef(9, "Insert", "INSERT", ALL_STAGES, ("Pure",), 3, 6, 1, 1),
    OpDef(10, "Gather", "GATHER", ALL_STAGES, ("Pure",), 2, 2, 1, 1),
    OpDef(11, "ScatterAdd", "SCATTER_ADD", ALL_STAGES, ("Pure",), 3, 3, 1, 1),
    OpDef(12, "Broadcast", "BROADCAST", ALL_STAGES, ("Pure",), 1, 1, 1, 1),
    OpDef(13, "Reshape", "RESHAPE", ALL_STAGES, ("Pure",), 1, 1, 1, 1),
    OpDef(14, "Concat", "CONCAT", ALL_STAGES, ("Pure",), 0, None, 1, 1),
    OpDef(15, "Reduce", "REDUCE", PRE_CORE_STAGES, ("Pure",), 1, 1, 1, 1),
    OpDef(16, "CallKernel", "CALL_KERNEL", ALL_STAGES, ("PassesPointers",), 0, None, 0, None),
    OpDef(17, "For", "FOR", ALL_STAGES, ("HasRegions",), 1, None, 0, None, regions=1),
    OpDef(18, "While", "WHILE", ALL_STAGES, ("HasRegions",), 0, None, 0, None, regions=2),
    OpDef(19, "If", "IF", ALL_STAGES, ("HasRegions",), 1, 1, 0, None, regions=2),
    OpDef(20, "Yield", "YIELD", ALL_STAGES, ("Terminator",), 0, None, 0, 0),
    OpDef(21, "TargetAdd", "TARGET_ADD", ALL_STAGES, ("SideEffect",), 1, 1, 0, 0),
    OpDef(22, "Reject", "REJECT", ALL_STAGES, ("MayThrow", "SideEffect"), 0, None, 0, 0),
    OpDef(23, "FatalError", "FATAL_ERROR", ALL_STAGES, ("MayThrow", "SideEffect"), 0, None, 0, 0),
    OpDef(24, "Print", "PRINT", ALL_STAGES, ("PassesPointers", "SideEffect"), 0, None, 0, 0),
    OpDef(25, "Rng", "RNG", ALL_STAGES, ("MayThrow", "NonDet", "PassesPointers", "SideEffect"), 0, None, 0, None),
    OpDef(26, "TapePushF64", "TAPE_PUSH_F64", POST_AD_STAGES, ("SideEffect",), 1, None, 0, 0),
    OpDef(27, "TapePopF64", "TAPE_POP_F64", POST_AD_STAGES, ("ReadsTape", "SideEffect"), 0, 0, 1, None),
    OpDef(28, "TapePushBit", "TAPE_PUSH_BIT", POST_AD_STAGES, ("SideEffect",), 1, 1, 0, 0),
    OpDef(29, "TapePopBit", "TAPE_POP_BIT", POST_AD_STAGES, ("ReadsTape", "SideEffect"), 0, 0, 1, 1),
    OpDef(30, "TapePushTrip", "TAPE_PUSH_TRIP", POST_AD_STAGES, ("SideEffect",), 1, 1, 0, 0),
    OpDef(31, "TapePopTrip", "TAPE_POP_TRIP", POST_AD_STAGES, ("ReadsTape", "SideEffect"), 0, 0, 1, 1),
    OpDef(32, "TapeReadF64", "TAPE_READ_F64", POST_AD_STAGES, ("ReadsTape", "SideEffect"), 0, 0, 1, None),
    OpDef(33, "TapeReadBit", "TAPE_READ_BIT", POST_AD_STAGES, ("ReadsTape", "SideEffect"), 0, 0, 1, 1),
    OpDef(34, "TapeReadTrip", "TAPE_READ_TRIP", POST_AD_STAGES, ("ReadsTape", "SideEffect"), 0, 0, 1, 1),
    OpDef(35, "AdjAccum", "ADJ_ACCUM", POST_AD_STAGES, ("WritesAdj", "SideEffect"), 1, 8, 0, 0),
    OpDef(36, "AdjZero", "ADJ_ZERO", POST_AD_STAGES, ("WritesAdj", "SideEffect"), 0, 5, 0, 0),
    OpDef(37, "AdjRead", "ADJ_READ", POST_AD_STAGES, (), 1, 5, 1, 1),
    OpDef(38, "Copy", "COPY", PRE_CORE_STAGES, ("Pure",), 1, 1, 1, 1),
    OpDef(39, "CheckIndex", "CHECK_INDEX", ALL_STAGES, ("MayThrow",), 1, 1, 1, 1),
    OpDef(40, "DotRun", "DOT_RUN", ALL_STAGES, ("Pure", "PassesPointers"), 4, 4, 1, 1),
    # A call of a function with a custom pullback (@vjp). Inputs: the m
    # differentiable arguments (aux = m), then the q primal results, which
    # the parent computes inline. Outputs: q values equal to those results.
    # Region 0 is the pullback, with one argument per output (its adjoint)
    # and a Yield of one adjoint per differentiable argument. Not Pure:
    # calls of different functions on equal inputs must stay apart.
    # build_reverse_ad replaces it, so it never reaches PostAD or Core.
    OpDef(41, "CustomVjp", "CUSTOM_VJP", ("High",), ("HasRegions",), 2, None, 1, None, regions=1),
)

# Sub-op enumerations: (id, C++ name, Rust const name).
UNARY_OPS: Tuple[Tuple[int, str, str], ...] = (
    (0, "Neg", "NEG"),
    (1, "Exp", "EXP"),
    (2, "Log", "LOG"),
    (3, "Log1p", "LOG1P"),
    (4, "Expm1", "EXPM1"),
    (5, "Sin", "SIN"),
    (6, "Cos", "COS"),
    (7, "Tan", "TAN"),
    (8, "Sqrt", "SQRT"),
    (9, "Square", "SQUARE"),
    (10, "Fabs", "FABS"),
    (11, "Tanh", "TANH"),
    (12, "Sinh", "SINH"),
    (13, "Cosh", "COSH"),
    (14, "Atan", "ATAN"),
    (15, "Asin", "ASIN"),
    (16, "Acos", "ACOS"),
    (17, "Lgamma", "LGAMMA"),
    (18, "Erf", "ERF"),
    (19, "Erfc", "ERFC"),
    (20, "Floor", "FLOOR"),
    (21, "Ceil", "CEIL"),
    (22, "Trunc", "TRUNC"),
    (23, "Round", "ROUND"),
    (24, "Inv", "INV"),
    (25, "InvLogit", "INV_LOGIT"),
    (26, "Logit", "LOGIT"),
    (27, "INeg", "INEG"),
    (28, "Not", "NOT"),
    (29, "Log1m", "LOG1M"),
    (30, "IAbs", "IABS"),
    (31, "Table", "TABLE"),
    (32, "Digamma", "DIGAMMA"),
    (33, "Log1pExp", "LOG1P_EXP"),
)

BINARY_OPS: Tuple[Tuple[int, str, str], ...] = (
    (0, "Add", "ADD"),
    (1, "Sub", "SUB"),
    (2, "Mul", "MUL"),
    (3, "Div", "DIV"),
    (4, "Pow", "POW"),
    (5, "Fmax", "FMAX"),
    (6, "Fmin", "FMIN"),
    (7, "Atan2", "ATAN2"),
    (8, "Hypot", "HYPOT"),
    (9, "IAdd", "IADD"),
    (10, "ISub", "ISUB"),
    (11, "IMul", "IMUL"),
    (12, "IDiv", "IDIV"),
    (13, "IMod", "IMOD"),
    (14, "And", "AND"),
    (15, "Or", "OR"),
    (16, "TripCount", "TRIP_COUNT"),
    (17, "LogSumExp", "LOG_SUM_EXP"),
    (18, "LogDiffExp", "LOG_DIFF_EXP"),
    (19, "MultiplyLog", "MULTIPLY_LOG"),
    (20, "Lbeta", "LBETA"),
)

TERNARY_OPS: Tuple[Tuple[int, str, str], ...] = (
    (0, "Fma", "FMA"),
    (1, "LogMix", "LOG_MIX"),
)

CMP_OPS: Tuple[Tuple[int, str, str], ...] = (
    (0, "Lt", "LT"),
    (1, "Le", "LE"),
    (2, "Gt", "GT"),
    (3, "Ge", "GE"),
    (4, "Eq", "EQ"),
    (5, "Ne", "NE"),
)

REDUCE_OPS: Tuple[Tuple[int, str, str], ...] = (
    (0, "Sum", "SUM"),
    (1, "Max", "MAX"),
    (2, "Min", "MIN"),
    (3, "LogSumExp", "LOG_SUM_EXP"),
)

CAST_OPS: Tuple[Tuple[int, str, str], ...] = (
    (0, "ToF64", "TO_F64"),
    (1, "ToI32", "TO_I32"),
    (2, "ToI1", "TO_I1"),
)

KERNEL_CALLS: Tuple[Tuple[int, str, str], ...] = (
    (0, "Forward", "FORWARD"),
    (1, "ForwardSaveScratch", "FORWARD_SAVE_SCRATCH"),
    (2, "BackwardPop", "BACKWARD_POP"),
    (3, "BackwardRead", "BACKWARD_READ"),
    (4, "DensityBackwardPop", "DENSITY_BACKWARD_POP"),
    (5, "DensityBackwardRead", "DENSITY_BACKWARD_READ"),
)

ADJ_MODES: Tuple[Tuple[int, str, str], ...] = (
    (0, "Whole", "WHOLE"),
    (1, "Assign", "ASSIGN"),
    (2, "Index", "INDEX"),
    (3, "Slice", "SLICE"),
    (4, "Scatter", "SCATTER"),
    (5, "GatherFrom", "GATHER_FROM"),
    (6, "InsertPull", "INSERT_PULL"),
    (7, "Lp", "LP"),
    (8, "SelectRoute", "SELECT_ROUTE"),
    (9, "UnaryRule", "UNARY_RULE"),
    (10, "BinaryRule", "BINARY_RULE"),
    (11, "TernaryRule", "TERNARY_RULE"),
    (12, "ReduceRule", "REDUCE_RULE"),
    (13, "DotRule", "DOT_RULE"),
)

@dataclass(frozen=True)
class BlockCalloutDef:
  """Single-source metadata for 64-lane BLOCK_* SIMD callouts (ABI 6-7)."""
  name: str                            # JIT_FNS suffix, e.g. "BLOCK_LOG"
  op_kind: str                         # "Unary" or "Binary"
  sub: str                             # C++ sub-op name in UNARY_OPS / BINARY_OPS
  jit_fn_id: int                       # Stable numeric ID in stanli_jit_fn_id
  arity: int                           # 1 (block_unary_fn) or 2 (block_binary_fn)
  c_fn: str                            # Unchecked C++ stdlib fn name (stanli::stdlib::*)
  jit_wrapper: str                     # C++ extern "C" wrapper in stanlir_interp.cpp
  checked_c_fn: Optional[str] = None   # Checked C++ stdlib fn name, if any
  checked_cond: Optional[str] = None   # None | "aux_log1p_checked" | "may_throw"
  for_block_req_aux0: bool = False     # True if JIT kForBlock requires o.aux == 0
  vec_callout: bool = False            # True if bit-exact scalar-vector callout (ops.rs)
  adj_slope_fn: Optional[str] = None   # BLOCK_* name for UnaryRule pullback slope
  emit_core_cpp: bool = True           # True if stdlib_core_emit.hpp / gen_stdlib emits it


# Single-source BLOCK_* callout registry.
# Numeric jit_fn_id values 48..58 must stay stable (zero ABI bump).
BLOCK_CALLOUTS: Tuple[BlockCalloutDef, ...] = (
    BlockCalloutDef(
        "BLOCK_LOG", "Unary", "Log", 48, 1, "block_log", "jit_block_log",
    ),
    BlockCalloutDef(
        "BLOCK_EXP", "Unary", "Exp", 49, 1, "block_exp", "jit_block_exp",
    ),
    BlockCalloutDef(
        "BLOCK_LOG1P", "Unary", "Log1p", 50, 1, "block_log1p_unchecked", "jit_block_log1p",
        checked_c_fn="block_log1p", checked_cond="aux_log1p_checked",
        for_block_req_aux0=True,
    ),
    BlockCalloutDef(
        "BLOCK_POW", "Binary", "Pow", 51, 2, "block_pow", "jit_block_pow",
    ),
    BlockCalloutDef(
        "BLOCK_LOG1M", "Unary", "Log1m", 52, 1, "block_log1m_unchecked", "jit_block_log1m",
        checked_c_fn="block_log1m", checked_cond="may_throw",
    ),
    BlockCalloutDef(
        "BLOCK_LGAMMA", "Unary", "Lgamma", 53, 1, "block_lgamma", "jit_block_lgamma",
        vec_callout=True, adj_slope_fn="BLOCK_DIGAMMA",
    ),
    BlockCalloutDef(
        "BLOCK_DIGAMMA", "Unary", "Digamma", 54, 1, "block_digamma", "jit_block_digamma",
        vec_callout=True,
    ),
    BlockCalloutDef(
        "BLOCK_ERFC", "Unary", "Erfc", 55, 1, "block_erfc", "jit_block_erfc",
        vec_callout=True,
    ),
    BlockCalloutDef(
        "BLOCK_LOG1P_EXP", "Unary", "Log1pExp", 56, 1, "block_log1p_exp", "jit_block_log1p_exp",
        vec_callout=True, adj_slope_fn="BLOCK_INV_LOGIT",
    ),
    BlockCalloutDef(
        "BLOCK_INV_LOGIT", "Unary", "InvLogit", 57, 1, "block_inv_logit", "jit_block_inv_logit",
        vec_callout=True,
    ),
    BlockCalloutDef(
        "BLOCK_LBETA", "Binary", "Lbeta", 58, 2, "block_lbeta", "jit_block_lbeta",
        emit_core_cpp=False,
    ),
)

# stanli_jit_fn_id table (stanli_jit.h). Must match the C enum order exactly.
_JIT_FNS_BASE: Tuple[Tuple[int, str], ...] = (
    (0, "CALL_KERNEL"),
    (1, "TAPE_GROW"),
    (2, "REJECT"),
    (3, "PRINT"),
    (4, "DIV_ZERO"),
    (5, "INDEX_ERR"),
    (6, "EXP"),
    (7, "LOG"),
    (8, "LOG1P"),
    (9, "EXPM1"),
    (10, "SIN"),
    (11, "COS"),
    (12, "TAN"),
    (13, "SQRT"),
    (14, "POW"),
    (15, "LGAMMA"),
    (16, "ERF"),
    (17, "ERFC"),
    (18, "FLOOR"),
    (19, "CEIL"),
    (20, "TRUNC"),
    (21, "ROUND"),
    (22, "FABS"),
    (23, "TANH"),
    (24, "SINH"),
    (25, "COSH"),
    (26, "ATAN"),
    (27, "ASIN"),
    (28, "ACOS"),
    (29, "TABLE_VALUE"),
    (30, "TABLE_PULLBACK"),
    (31, "SPECIAL_VALUE"),
    (32, "SPECIAL_PULLBACK"),
    (33, "MESSAGE_SPEC"),
    (34, "CALL_KERNEL_DYN"),
    (35, "CHECK_INDEX"),
    (36, "UNARY_VALUE"),
    (37, "UNARY_PULLBACK"),
    (38, "BINARY_VALUE"),
    (39, "BINARY_PULLBACK"),
    (40, "DOT_VALUE"),
    (41, "DOT_PULLBACK"),
    (42, "BULK_ZERO"),
    (43, "BULK_COPY"),
    (44, "BULK_FILL"),
    (45, "BULK_ADD_ADJ"),
    (46, "BULK_GATHER"),
    (47, "BULK_SCATTER_ADD"),
)

JIT_FNS: Tuple[Tuple[int, str], ...] = _JIT_FNS_BASE + tuple(
    (bc.jit_fn_id, bc.name) for bc in BLOCK_CALLOUTS
)

# stanli_jit_special_id (stanli_jit.h).
JIT_SPECIAL: Tuple[Tuple[int, str], ...] = (
    (0, "LOG1M"),
    (1, "LOG_SUM_EXP"),
    (2, "LOG_DIFF_EXP"),
    (3, "MULTIPLY_LOG"),
    (4, "LOG_MIX"),
)

# Shared Op::law, Op::aux, Op::flags, and algorithmic threshold constants.
FOR_LAW: Tuple[Tuple[str, str, int], ...] = (
    ("kForReverse", "FOR_REVERSE", 1 << 0),
    ("kLoopPushTrip", "LOOP_PUSH_TRIP", 1 << 1),
    ("kForBlock", "FOR_BLOCK", 1 << 2),
    ("kForChunkReduce", "FOR_CHUNK_REDUCE", 1 << 3),
)

LAW_CONSTS: Tuple[Tuple[str, str, int], ...] = (
    ("kIfPushBit", "IF_PUSH_BIT", 1 << 1),
    ("kInsertSaveOld", "INSERT_SAVE_OLD", 1 << 0),
    ("kInsertRun", "INSERT_RUN", 1 << 1),
    ("kAdjZeroPrefix", "ADJ_ZERO_PREFIX", 1 << 2),
    ("kDescending", "DESCENDING", 1 << 0),
    ("kGatherRun", "GATHER_RUN", 1 << 1),
)

AUX_CONSTS: Tuple[Tuple[str, str, int], ...] = (
    ("kLog1pChecked", "LOG1P_CHECKED", 1),
    ("kFmaContracted", "FMA_CONTRACTED", 1),
    ("kFmaNegProduct", "FMA_NEG_PRODUCT", 2),
    ("kFmaNegAddend", "FMA_NEG_ADDEND", 4),
    ("kRuleNegProduct", "RULE_NEG_PRODUCT", 1 << 19),
    ("kRuleNegAddend", "RULE_NEG_ADDEND", 1 << 20),
)

OP_FLAGS: Tuple[Tuple[str, str, int], ...] = (
    ("kNoOpFlags", "NO_OP_FLAGS", 0),
    ("kEffect", "EFFECT", 1 << 0),
    ("kMayThrow", "MAY_THROW", 1 << 1),
    ("kNoAdjoint", "NO_ADJOINT", 1 << 2),
    ("kAdjOverwrite", "ADJ_OVERWRITE", 1 << 3),
    ("kKeepUnread", "KEEP_UNREAD", 1 << 4),
    ("kCompensated", "COMPENSATED", 1 << 5),
    ("kRequiresCompensatedAdjoint", "REQUIRES_COMPENSATED_ADJOINT", 1 << 6),
)

# Shared numeric thresholds & ABI flags verified against stanli_jit.h / optable.hpp / kernel_types.hpp.
FOLD_MIN_TERMS = 256
PLAIN_SUM_MAX = 32
SHORT_LOG_SUM_EXP_MAX = 8
DIV_SAFE_GROUPING = 1
DYN_FORWARD = 1 << 16
DYN_RANGE = 1 << 7
CTX_FLAGS: Tuple[Tuple[str, str, int], ...] = (
    ("kCtxUnitSeed", "CTX_UNIT_SEED", 1 << 0),
    ("kCtxAdjOverwrite", "CTX_ADJ_OVERWRITE", 1 << 1),
)


UNARY_ID_BY_NAME: Dict[str, int] = {name: idx for idx, name, _ in UNARY_OPS}
BINARY_ID_BY_NAME: Dict[str, int] = {name: idx for idx, name, _ in BINARY_OPS}
BLOCK_UNARY_BY_SUB: Dict[int, BlockCalloutDef] = {
    UNARY_ID_BY_NAME[bc.sub]: bc
    for bc in BLOCK_CALLOUTS
    if bc.op_kind == "Unary" and bc.emit_core_cpp
}
BLOCK_BINARY_BY_SUB: Dict[int, BlockCalloutDef] = {
    BINARY_ID_BY_NAME[bc.sub]: bc
    for bc in BLOCK_CALLOUTS
    if bc.op_kind == "Binary" and bc.emit_core_cpp
}


def resolve_block_cpp_fn(
    op_kind: str,
    sub: int,
    aux: int,
    flags: int,
    *,
    check_may_throw_for_log1p: bool = True,
) -> Optional[str]:
  """Resolve the C++ `block_*` stdlib helper name for a core-emit op, or None."""
  if op_kind == "Unary":
    bc = BLOCK_UNARY_BY_SUB.get(sub)
  elif op_kind == "Binary":
    bc = BLOCK_BINARY_BY_SUB.get(sub)
  else:
    return None
  if bc is None:
    return None
  if bc.checked_cond == "aux_log1p_checked":
    is_checked = (aux == 1 and bool(flags & 2)) if check_may_throw_for_log1p else (aux == 1)
    return bc.checked_c_fn if is_checked else bc.c_fn
  if bc.checked_cond == "may_throw":
    return bc.checked_c_fn if (flags & 2) else bc.c_fn
  return bc.c_fn


def validate_schema() -> None:
  """Sanity-check contiguous IDs, unique names, and valid stage/trait refs."""
  stage_names = {s[0] for s in STAGES}
  trait_names = {t[0] for t in TRAITS}

  def check_seq(seq: Sequence, kind: str) -> None:
    seen = set()
    for idx, item in enumerate(seq):
      item_id = item.id if isinstance(item, OpDef) else item[0]
      if item_id != idx:
        raise ValueError(f"{kind}: expected id {idx}, got {item_id}")
      name = item.name if isinstance(item, OpDef) else item[1]
      if name in seen:
        raise ValueError(f"{kind}: duplicate name {name}")
      seen.add(name)

  check_seq(OPS, "OPS")
  for op in OPS:
    for s in op.stages:
      if s not in stage_names:
        raise ValueError(f"Op {op.name}: unknown stage {s}")
    for t in op.traits:
      if t not in trait_names:
        raise ValueError(f"Op {op.name}: unknown trait {t}")
    if op.max_in is not None and op.max_in < op.min_in:
      raise ValueError(f"Op {op.name}: max_in < min_in")
    if op.max_out is not None and op.max_out < op.min_out:
      raise ValueError(f"Op {op.name}: max_out < min_out")

  for name, seq in (
      ("UNARY_OPS", UNARY_OPS),
      ("BINARY_OPS", BINARY_OPS),
      ("TERNARY_OPS", TERNARY_OPS),
      ("CMP_OPS", CMP_OPS),
      ("REDUCE_OPS", REDUCE_OPS),
      ("CAST_OPS", CAST_OPS),
      ("KERNEL_CALLS", KERNEL_CALLS),
      ("ADJ_MODES", ADJ_MODES),
      ("JIT_FNS", JIT_FNS),
      ("JIT_SPECIAL", JIT_SPECIAL),
  ):
    check_seq(seq, name)

  # Validate BLOCK_CALLOUTS consistency against UNARY_OPS, BINARY_OPS, JIT_FNS.
  unary_names = {u[1] for u in UNARY_OPS}
  binary_names = {b[1] for b in BINARY_OPS}
  bc_by_name = {bc.name: bc for bc in BLOCK_CALLOUTS}
  if len(bc_by_name) != len(BLOCK_CALLOUTS):
    raise ValueError("BLOCK_CALLOUTS: duplicate name")
  seen_sub = set()
  for bc in BLOCK_CALLOUTS:
    if not bc.name.startswith("BLOCK_"):
      raise ValueError(f"BLOCK_CALLOUTS {bc.name}: name must start with BLOCK_")
    if bc.op_kind == "Unary":
      if bc.arity != 1:
        raise ValueError(f"BLOCK_CALLOUTS {bc.name}: Unary must have arity 1")
      if bc.sub not in unary_names:
        raise ValueError(f"BLOCK_CALLOUTS {bc.name}: unknown UnaryOp {bc.sub}")
    elif bc.op_kind == "Binary":
      if bc.arity != 2:
        raise ValueError(f"BLOCK_CALLOUTS {bc.name}: Binary must have arity 2")
      if bc.sub not in binary_names:
        raise ValueError(f"BLOCK_CALLOUTS {bc.name}: unknown BinaryOp {bc.sub}")
    else:
      raise ValueError(f"BLOCK_CALLOUTS {bc.name}: invalid op_kind {bc.op_kind}")
    key = (bc.op_kind, bc.sub)
    if key in seen_sub:
      raise ValueError(f"BLOCK_CALLOUTS {bc.name}: duplicate (op_kind, sub) {key}")
    seen_sub.add(key)
    if (bc.checked_c_fn is None) != (bc.checked_cond is None):
      raise ValueError(f"BLOCK_CALLOUTS {bc.name}: checked_c_fn and checked_cond must both be set or None")
    if bc.checked_cond not in (None, "aux_log1p_checked", "may_throw"):
      raise ValueError(f"BLOCK_CALLOUTS {bc.name}: unknown checked_cond {bc.checked_cond}")
    if bc.adj_slope_fn is not None:
      if bc.op_kind != "Unary":
        raise ValueError(f"BLOCK_CALLOUTS {bc.name}: adj_slope_fn only valid for Unary")
      slope = bc_by_name.get(bc.adj_slope_fn)
      if slope is None or slope.arity != 1:
        raise ValueError(f"BLOCK_CALLOUTS {bc.name}: invalid adj_slope_fn {bc.adj_slope_fn}")
    if JIT_FNS[bc.jit_fn_id] != (bc.jit_fn_id, bc.name):
      raise ValueError(f"BLOCK_CALLOUTS {bc.name}: mismatch with JIT_FNS[{bc.jit_fn_id}]")
