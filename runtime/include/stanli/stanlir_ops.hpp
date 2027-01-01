// Single source of truth for StanLIR op kinds, sub-ops, effect traits,
// legal stages, pullback metadata, and BLOCK_* JIT callout descriptors.
// Hand-authored in C++17 (no code generator).
#ifndef STANLI_STANLIR_OPS_HPP
#define STANLI_STANLIR_OPS_HPP

#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanli_jit.h>

#include <cstddef>
#include <cstdint>

namespace stanli {
namespace ir {

// The primal values that a pullback reads: bit 0 the first operand (x or
// a), bit 1 the second (b), bit 2 the result, bit 3 a third operand (c).
inline constexpr uint8_t kReadsA = 1, kReadsB = 2, kReadsY = 4, kReadsC = 8;

enum ForLaw : uint8_t {
  kForReverse = 1u << 0,
  kLoopPushTrip = 1u << 1,
  kForBlock = 1u << 2,
  kForChunkReduce = 1u << 3,
  kForRowPanel = 1u << 4,
};

inline constexpr uint8_t kIfPushBit = 1u << 1;
inline constexpr uint8_t kInsertSaveOld = 1u << 0;
inline constexpr uint8_t kInsertRun = 1u << 1;
inline constexpr uint8_t kInsertSkipBase = 1u << 2;
inline constexpr uint8_t kAdjZeroPrefix = 1u << 2;
inline constexpr uint8_t kAdjZeroRange = 1u << 3;
inline constexpr uint8_t kDescending = 1u << 0;
inline constexpr uint8_t kGatherRun = 1u << 1;

// Explicit initialization mode for DynAlloc (Op::aux).
enum class DynInitKind : uint8_t {
  Zero = 0,
  SentinelNaN = 1,
  SentinelIntMin = 2,
  ScalarFill = 3,
};

// Law flags for DynStore (Op::law).
inline constexpr uint8_t kDynStoreInPlace = 1u << 0;
inline constexpr uint8_t kDynStoreSaveOld = 1u << 1;

// Law flag for DynMaterialize (Op::law): borrow the static frame buffer
// directly as a read-only DynBuf::view (safe only when the source value is
// immutable for the lifetime of the frame, e.g., OpKind::Arg or OpKind::Const).
inline constexpr uint8_t kDynMaterializeBorrow = 1u << 0;

// Law flag for AdjAccum(DynStorePull): operand 1 is the adjoint-owning value
// itself (read via C(in(1))) instead of an AdjRead snapshot (read via
// K(in(1))).
inline constexpr uint8_t kDynStorePullFromCell = 1u << 0;

inline constexpr uint32_t kLog1pChecked = 1;
inline constexpr uint32_t kLgammaSortedRec = 1;
inline constexpr uint32_t kFmaContracted = 1;
inline constexpr uint32_t kFmaNegProduct = 2;
inline constexpr uint32_t kFmaNegAddend = 4;
inline constexpr uint32_t kRuleNegProduct = 1u << 19;
inline constexpr uint32_t kRuleNegAddend = 1u << 20;

enum OpFlags : uint8_t {
  kNoOpFlags = 0,
  kEffect = 1u << 0,
  kMayThrow = 1u << 1,
  kNoAdjoint = 1u << 2,
  kAdjOverwrite = 1u << 3,
  kKeepUnread = 1u << 4,
  kCompensated = 1u << 5,
  kRequiresCompensatedAdjoint = 1u << 6,
};

// Block-SIMD execution traits for UnaryOp and BinaryOp entries.
enum BlockOpFlags : uint8_t {
  kBlockNoFlags = 0,
  // Emitted inline as vector/lane IR in JIT block runs.
  kBlockInline = 1u << 0,
  // Pullback emitted inline as vector/lane IR in JIT block runs.
  kBlockInlinePb = 1u << 1,
  // Scalar lane evaluator (unary_value_of / binary_value_of) may throw a C++
  // exception (so it is only eligible in blocks with a non-throwing BLOCK_*
  // callout and kMayThrow cleared / aux == 0).
  kBlockMayThrowLane = 1u << 2,
  // Pullback is inlined directly into blk::*_pb_loop rather than dispatched
  // through out-of-line jit_*_pullback per lane (keeps simple rules fast in
  // block loops without claiming JIT inline emission).
  kBlockFastPb = 1u << 3,
  // Heavy transcendental op whose presence justifies data-guard loop
  // partitioning when unique to one branch arm.
  kBlockHeavy = 1u << 4,
};

inline constexpr int64_t kFoldMinTerms = 256;
inline constexpr int64_t kShortLogSumExp = 8;
inline constexpr uint32_t kMaxDynRank = 12;

enum StageMask : uint8_t {
  kStageHigh = 1u << 0,
  kStagePostAD = 1u << 1,
  kStageCore = 1u << 2,
};

enum OpTrait : uint16_t {
  kTraitNone = 0,
  kTraitPure = 1u << 0,
  kTraitMayThrow = 1u << 1,
  kTraitNonDet = 1u << 2,
  kTraitTerminator = 1u << 3,
  kTraitHasRegions = 1u << 4,
  kTraitWritesAdj = 1u << 5,
  kTraitReadsTape = 1u << 6,
  kTraitPassesPointers = 1u << 7,
  kTraitSideEffect = 1u << 8,
};

struct OpTraits {
  uint8_t stages;
  uint16_t traits;
  int8_t min_in;
  int8_t max_in;
  int8_t min_out;
  int8_t max_out;
  int8_t regions;
};

// clang-format off
// X(name, id, stages, traits, min_in, max_in, min_out, max_out, regions)
#define STANLI_IR_OPS(X)                                                                           \
  X(Const,        0,  kStageHigh | kStagePostAD | kStageCore, kTraitPure,                                                0,  0, 1,  1, 0) \
  X(Arg,          1,  kStageHigh | kStagePostAD | kStageCore, kTraitPure,                                                0,  0, 1,  1, 0) \
  X(Unary,        2,  kStageHigh | kStagePostAD | kStageCore, kTraitPure,                                                1,  1, 1,  1, 0) \
  X(Binary,       3,  kStageHigh | kStagePostAD | kStageCore, kTraitPure,                                                2,  2, 1,  1, 0) \
  X(Ternary,      4,  kStageHigh | kStagePostAD | kStageCore, kTraitPure,                                                3,  3, 1,  1, 0) \
  X(Cmp,          5,  kStageHigh | kStagePostAD | kStageCore, kTraitPure,                                                2,  2, 1,  1, 0) \
  X(Select,       6,  kStageHigh | kStagePostAD | kStageCore, kTraitPure,                                                3,  3, 1,  1, 0) \
  X(Cast,         7,  kStageHigh | kStagePostAD | kStageCore, kTraitPure,                                                1,  1, 1,  1, 0) \
  X(Extract,      8,  kStageHigh | kStagePostAD | kStageCore, kTraitPure,                                                2,  5, 1,  1, 0) \
  X(Insert,       9,  kStageHigh | kStagePostAD | kStageCore, kTraitPure,                                                3,  6, 1,  1, 0) \
  X(Gather,       10, kStageHigh | kStagePostAD | kStageCore, kTraitPure,                                                2,  2, 1,  1, 0) \
  X(ScatterAdd,   11, kStageHigh | kStagePostAD | kStageCore, kTraitPure,                                                3,  3, 1,  1, 0) \
  X(Broadcast,    12, kStageHigh | kStagePostAD | kStageCore, kTraitPure,                                                1,  1, 1,  1, 0) \
  X(Reshape,      13, kStageHigh | kStagePostAD | kStageCore, kTraitPure,                                                1,  1, 1,  1, 0) \
  X(Concat,       14, kStageHigh | kStagePostAD | kStageCore, kTraitPure,                                                0, -1, 1,  1, 0) \
  X(Reduce,       15, kStageHigh | kStagePostAD,              kTraitPure,                                                1,  1, 1,  1, 0) \
  X(CallKernel,   16, kStageHigh | kStagePostAD | kStageCore, kTraitPassesPointers,                                      0, -1, 0, -1, 0) \
  X(For,          17, kStageHigh | kStagePostAD | kStageCore, kTraitHasRegions,                                          1, -1, 0, -1, 1) \
  X(While,        18, kStageHigh | kStagePostAD | kStageCore, kTraitHasRegions,                                          0, -1, 0, -1, 2) \
  X(If,           19, kStageHigh | kStagePostAD | kStageCore, kTraitHasRegions,                                          1,  1, 0, -1, 2) \
  X(Yield,        20, kStageHigh | kStagePostAD | kStageCore, kTraitTerminator,                                          0, -1, 0,  0, 0) \
  X(TargetAdd,    21, kStageHigh | kStagePostAD | kStageCore, kTraitSideEffect,                                          1,  1, 0,  0, 0) \
  X(Reject,       22, kStageHigh | kStagePostAD | kStageCore, kTraitMayThrow | kTraitSideEffect,                         0, -1, 0,  0, 0) \
  X(FatalError,   23, kStageHigh | kStagePostAD | kStageCore, kTraitMayThrow | kTraitSideEffect,                         0, -1, 0,  0, 0) \
  X(Print,        24, kStageHigh | kStagePostAD | kStageCore, kTraitPassesPointers | kTraitSideEffect,                   0, -1, 0,  0, 0) \
  X(Rng,          25, kStageHigh | kStagePostAD | kStageCore, kTraitMayThrow | kTraitNonDet | kTraitPassesPointers | kTraitSideEffect, 0, -1, 0, -1, 0) \
  X(TapePushF64,  26, kStagePostAD | kStageCore,              kTraitSideEffect,                                          1, -1, 0,  0, 0) \
  X(TapePopF64,   27, kStagePostAD | kStageCore,              kTraitReadsTape | kTraitSideEffect,                        0,  0, 1, -1, 0) \
  X(TapePushBit,  28, kStagePostAD | kStageCore,              kTraitSideEffect,                                          1,  1, 0,  0, 0) \
  X(TapePopBit,   29, kStagePostAD | kStageCore,              kTraitReadsTape | kTraitSideEffect,                        0,  0, 1,  1, 0) \
  X(TapePushTrip, 30, kStagePostAD | kStageCore,              kTraitSideEffect,                                          1,  1, 0,  0, 0) \
  X(TapePopTrip,  31, kStagePostAD | kStageCore,              kTraitReadsTape | kTraitSideEffect,                        0,  0, 1,  1, 0) \
  X(TapeReadF64,  32, kStagePostAD | kStageCore,              kTraitReadsTape | kTraitSideEffect,                        0,  0, 1, -1, 0) \
  X(TapeReadBit,  33, kStagePostAD | kStageCore,              kTraitReadsTape | kTraitSideEffect,                        0,  0, 1,  1, 0) \
  X(TapeReadTrip, 34, kStagePostAD | kStageCore,              kTraitReadsTape | kTraitSideEffect,                        0,  0, 1,  1, 0) \
  X(AdjAccum,     35, kStagePostAD | kStageCore,              kTraitWritesAdj | kTraitSideEffect,                        1, 15, 0,  0, 0) \
  X(AdjZero,      36, kStagePostAD | kStageCore,              kTraitWritesAdj | kTraitSideEffect,                        0,  5, 0,  0, 0) \
  X(AdjRead,      37, kStagePostAD | kStageCore,              kTraitNone,                                                1,  5, 1,  1, 0) \
  X(Copy,         38, kStageHigh | kStagePostAD,              kTraitPure,                                                1,  1, 1,  1, 0) \
  X(CheckIndex,   39, kStageHigh | kStagePostAD | kStageCore, kTraitMayThrow,                                            1,  1, 1,  1, 0) \
  X(DotRun,            40, kStageHigh | kStagePostAD | kStageCore, kTraitPure | kTraitPassesPointers,                     4,  4, 1,  1, 0) \
  X(CustomVjp,         41, kStageHigh,                             kTraitHasRegions,                                      2, -1, 1, -1, 1) \
  X(DynAlloc,          42, kStageHigh | kStagePostAD | kStageCore, kTraitMayThrow | kTraitPassesPointers,                 1, 13, 1,  1, 0) \
  X(DynView,           43, kStageHigh | kStagePostAD | kStageCore, kTraitMayThrow | kTraitPassesPointers,                 3, 15, 1,  1, 0) \
  X(DynDim,            44, kStageHigh | kStagePostAD | kStageCore, kTraitPure,                                            1,  1, 1,  1, 0) \
  X(DynLoad,           45, kStageHigh | kStagePostAD | kStageCore, kTraitMayThrow,                                        2, 13, 1,  1, 0) \
  X(DynStore,          46, kStageHigh | kStagePostAD | kStageCore, kTraitMayThrow | kTraitPassesPointers,                 3, 14, 1,  1, 0) \
  X(DynGather,         47, kStageHigh | kStagePostAD | kStageCore, kTraitMayThrow | kTraitPassesPointers,                 2,  2, 1,  1, 0) \
  X(DynScatterAdd,     48, kStageHigh | kStagePostAD | kStageCore, kTraitMayThrow | kTraitPassesPointers,                 3,  3, 1,  1, 0) \
  X(DynScatterAssign,  49, kStageHigh | kStagePostAD | kStageCore, kTraitMayThrow | kTraitPassesPointers,                 3,  3, 1,  1, 0) \
  X(DynMaterialize,    50, kStageHigh | kStagePostAD | kStageCore, kTraitMayThrow | kTraitPassesPointers,                 1,  1, 1,  1, 0) \
  X(DynNarrowToStatic, 51, kStageHigh | kStagePostAD | kStageCore, kTraitMayThrow | kTraitPassesPointers,                 1,  1, 1,  1, 0) \
  X(CallUdf,           52, kStageHigh | kStagePostAD | kStageCore, kTraitMayThrow | kTraitPassesPointers,                 0, -1, 0, -1, 0)

// X(name, id, reads, has_pullback, overwrites, block_flags)
#define STANLI_IR_UNARY_OPS(X)                                                                           \
  X(Neg,      0,  0,                 true,  true,  kBlockInline | kBlockInlinePb)                        \
  X(Exp,      1,  kReadsY,           true,  true,  kBlockInlinePb | kBlockHeavy)                         \
  X(Log,      2,  kReadsA,           true,  true,  kBlockInlinePb | kBlockHeavy)                         \
  X(Log1p,    3,  kReadsA,           true,  true,  kBlockMayThrowLane | kBlockFastPb | kBlockHeavy)      \
  X(Expm1,    4,  kReadsA | kReadsY, true,  true,  kBlockNoFlags)                                        \
  X(Sin,      5,  kReadsA,           true,  true,  kBlockNoFlags)                                        \
  X(Cos,      6,  kReadsA,           true,  true,  kBlockNoFlags)                                        \
  X(Tan,      7,  kReadsY,           true,  true,  kBlockNoFlags)                                        \
  X(Sqrt,     8,  kReadsY,           true,  true,  kBlockInline | kBlockFastPb)                          \
  X(Square,   9,  kReadsA,           true,  true,  kBlockInline | kBlockInlinePb)                        \
  X(Fabs,     10, kReadsA,           true,  true,  kBlockInline | kBlockFastPb)                          \
  X(Tanh,     11, kReadsA,           true,  true,  kBlockNoFlags)                                        \
  X(Sinh,     12, kReadsA,           true,  true,  kBlockNoFlags)                                        \
  X(Cosh,     13, kReadsA,           true,  true,  kBlockNoFlags)                                        \
  X(Atan,     14, kReadsA,           true,  true,  kBlockNoFlags)                                        \
  X(Asin,     15, kReadsA,           true,  true,  kBlockNoFlags)                                        \
  X(Acos,     16, kReadsA,           true,  true,  kBlockNoFlags)                                        \
  X(Lgamma,   17, kReadsA,           true,  true,  kBlockHeavy)                                          \
  X(Erf,      18, kReadsA,           true,  true,  kBlockNoFlags)                                        \
  X(Erfc,     19, kReadsA,           true,  true,  kBlockHeavy)                                          \
  X(Floor,    20, 0,                 false, false, kBlockInline)                                         \
  X(Ceil,     21, 0,                 false, false, kBlockInline)                                         \
  X(Trunc,    22, 0,                 false, false, kBlockInline)                                         \
  X(Round,    23, 0,                 false, false, kBlockInline)                                         \
  X(Inv,      24, kReadsA,           true,  true,  kBlockInline | kBlockFastPb)                          \
  X(InvLogit, 25, kReadsA | kReadsY, true,  true,  kBlockHeavy)                                          \
  X(Logit,    26, kReadsA,           true,  true,  kBlockNoFlags)                                        \
  X(INeg,     27, 0,                 false, false, kBlockNoFlags)                                        \
  X(Not,      28, 0,                 false, false, kBlockInline)                                         \
  X(Log1m,    29, kReadsA,           true,  true,  kBlockInlinePb | kBlockMayThrowLane | kBlockHeavy)    \
  X(IAbs,     30, 0,                 false, false, kBlockNoFlags)                                        \
  X(Table,    31, kReadsA | kReadsY, true,  true,  kBlockMayThrowLane)                                   \
  X(Digamma,  32, kReadsA,           true,  true,  kBlockHeavy)                                          \
  X(Log1pExp, 33, kReadsA,           true,  true,  kBlockHeavy)                                          \
  X(Phi,      34, kReadsA,           true,  true,  kBlockMayThrowLane | kBlockHeavy)                     \
  X(InvPhi,   35, kReadsA | kReadsY, true,  true,  kBlockMayThrowLane | kBlockHeavy)

// X(name, id, reads, has_pullback, overwrites, block_flags)
#define STANLI_IR_BINARY_OPS(X)                                                                          \
  X(Add,         0,  0,                           true,  true,  kBlockInline | kBlockInlinePb)           \
  X(Sub,         1,  0,                           true,  true,  kBlockInline | kBlockInlinePb)           \
  X(Mul,         2,  kReadsA | kReadsB,           true,  true,  kBlockInline | kBlockInlinePb)           \
  X(Div,         3,  kReadsA | kReadsB | kReadsY, true,  true,  kBlockInline | kBlockInlinePb)           \
  X(Pow,         4,  kReadsA | kReadsB | kReadsY, true,  true,  kBlockHeavy)                             \
  X(Fmax,        5,  kReadsA | kReadsB,           true,  false, kBlockInline | kBlockInlinePb)           \
  X(Fmin,        6,  kReadsA | kReadsB,           true,  false, kBlockInline | kBlockInlinePb)           \
  X(Atan2,       7,  kReadsA | kReadsB,           true,  true,  kBlockNoFlags)                           \
  X(Hypot,       8,  kReadsA | kReadsB | kReadsY, true,  true,  kBlockNoFlags)                           \
  X(IAdd,        9,  0,                           false, false, kBlockNoFlags)                           \
  X(ISub,        10, 0,                           false, false, kBlockNoFlags)                           \
  X(IMul,        11, 0,                           false, false, kBlockNoFlags)                           \
  X(IDiv,        12, 0,                           false, false, kBlockMayThrowLane)                      \
  X(IMod,        13, 0,                           false, false, kBlockMayThrowLane)                      \
  X(And,         14, 0,                           false, false, kBlockInline)                            \
  X(Or,          15, 0,                           false, false, kBlockInline)                            \
  X(TripCount,   16, 0,                           false, false, kBlockNoFlags)                           \
  X(LogSumExp,   17, kReadsA | kReadsB,           true,  true,  kBlockNoFlags)                           \
  X(LogDiffExp,  18, kReadsA | kReadsB,           true,  true,  kBlockNoFlags)                           \
  X(MultiplyLog, 19, kReadsA | kReadsB,           true,  true,  kBlockNoFlags)                           \
  X(Lbeta,       20, kReadsA | kReadsB,           true,  true,  kBlockMayThrowLane | kBlockHeavy)

// X(name, id, reads)
#define STANLI_IR_TERNARY_OPS(X)            \
  X(Fma,    0, kReadsA | kReadsB)           \
  X(LogMix, 1, kReadsA | kReadsB | kReadsC)

#define STANLI_IR_CMP_OPS(X) \
  X(Lt, 0) X(Le, 1) X(Gt, 2) X(Ge, 3) X(Eq, 4) X(Ne, 5)

// X(name, id, reads)
#define STANLI_IR_REDUCE_OPS(X)      \
  X(Sum,       0, 0)                 \
  X(Max,       1, kReadsA | kReadsY) \
  X(Min,       2, kReadsA | kReadsY) \
  X(LogSumExp, 3, kReadsA | kReadsY)

#define STANLI_IR_CAST_OPS(X) \
  X(ToF64, 0) X(ToI32, 1) X(ToI1, 2)

// Operand mask rule for AdjAccum write-mask and cell-operand queries.
enum class AdjMaskRule : uint8_t {
  Slot0,           // {0}
  Slots01,         // {0, 1}
  Slots012,        // {0, 1, 2}
  AuxHigh2,        // (aux >> 16) & 0x3
  AuxHigh3,        // (aux >> 16) & 0x7
  LawLow2,         // law & 0x3
  Slot0OrLawBit0,  // 0x1 | ((law & kDynStorePullFromCell) ? 0x2 : 0)
};

struct AdjModeSchema {
  uint8_t min_in;
  uint8_t max_in;
  bool supports_overwrite;
  AdjMaskRule write_mask;
  AdjMaskRule cell_mask;
};

// X(name, id, min_in, max_in, supports_overwrite, write_mask, cell_mask)
#define STANLI_IR_ADJ_MODES(X)                                                                           \
  X(Whole,                0,  2, 2,                         true,  Slot0,    Slot0)                      \
  X(Assign,               1,  2, 2,                         true,  Slot0,    Slot0)                      \
  X(Index,                2,  3, 6,                         true,  Slot0,    Slot0)                      \
  X(Slice,                3,  2, 2,                         true,  Slot0,    Slot0)                      \
  X(Scatter,              4,  3, 3,                         true,  Slot0,    Slot0)                      \
  X(GatherFrom,           5,  3, 3,                         true,  Slot0,    Slot0)                      \
  X(InsertPull,           6,  3, 6,                         true,  Slot0,    Slots01)                    \
  X(Lp,                   7,  1, 1,                         true,  Slot0,    Slot0)                      \
  X(SelectRoute,          8,  3, 3,                         true,  Slot0,    Slot0)                      \
  X(UnaryRule,            9,  4, 4,                         false, Slot0,    Slot0)                      \
  X(BinaryRule,           10, 6, 6,                         false, AuxHigh2, Slots01)                    \
  X(TernaryRule,          11, 8, 8,                         true,  AuxHigh3, Slots012)                   \
  X(ReduceRule,           12, 4, 4,                         true,  Slot0,    Slot0)                      \
  X(DotRule,              13, 7, 7,                         false, LawLow2,  Slots01)                    \
  X(DynFillPull,          14, 2, 2,                         false, Slot0,    Slot0)                      \
  X(DynViewPull,          15, 4, 4,                         false, Slot0,    Slot0)                      \
  X(DynLoadPull,          16, 4, 3 + kMaxDynRank,           false, Slot0,    Slot0)                      \
  X(DynStorePull,         17, 3, 2 + kMaxDynRank,           false, Slot0,    Slot0OrLawBit0)             \
  X(DynSkipIdx,           18, 3, 2 + kMaxDynRank,           true,  Slot0,    Slot0)                      \
  X(DynGatherPull,        19, 4, 4,                         false, Slot0,    Slot0)                      \
  X(DynScatterAddPull,    20, 4, 4,                         false, Slot0,    Slot0)                      \
  X(DynScatterAssignPull, 21, 6, 6,                         false, LawLow2,  LawLow2)                    \
  X(DynZeroSlot,          22, 2, 1 + kMaxDynRank,           false, Slot0,    Slot0)
// clang-format on

#define STANLI_ENUM_ENTRY_ID(name, id, ...) name = id,
#define STANLI_ENUM_CASE_NAME(name, ...) \
  case EnumT::name:                      \
    return #name;

enum class OpKind : uint16_t {
  STANLI_IR_OPS(STANLI_ENUM_ENTRY_ID) Count_,
};
inline constexpr size_t kOpKindCount = static_cast<size_t>(OpKind::Count_);

inline constexpr const char* op_kind_name(OpKind v) {
  using EnumT = OpKind;
  switch (v) {
    STANLI_IR_OPS(STANLI_ENUM_CASE_NAME)
    case OpKind::Count_:
      break;
  }
  return "?";
}

enum class UnaryOp : uint16_t {
  STANLI_IR_UNARY_OPS(STANLI_ENUM_ENTRY_ID) Count_,
};
inline constexpr const char* unary_op_name(UnaryOp v) {
  using EnumT = UnaryOp;
  switch (v) {
    STANLI_IR_UNARY_OPS(STANLI_ENUM_CASE_NAME)
    case UnaryOp::Count_:
      break;
  }
  return "?";
}

enum class BinaryOp : uint16_t {
  STANLI_IR_BINARY_OPS(STANLI_ENUM_ENTRY_ID) Count_,
};
inline constexpr const char* binary_op_name(BinaryOp v) {
  using EnumT = BinaryOp;
  switch (v) {
    STANLI_IR_BINARY_OPS(STANLI_ENUM_CASE_NAME)
    case BinaryOp::Count_:
      break;
  }
  return "?";
}

enum class TernaryOp : uint16_t {
  STANLI_IR_TERNARY_OPS(STANLI_ENUM_ENTRY_ID) Count_,
};
inline constexpr const char* ternary_op_name(TernaryOp v) {
  using EnumT = TernaryOp;
  switch (v) {
    STANLI_IR_TERNARY_OPS(STANLI_ENUM_CASE_NAME)
    case TernaryOp::Count_:
      break;
  }
  return "?";
}

enum class CmpOp : uint16_t {
  STANLI_IR_CMP_OPS(STANLI_ENUM_ENTRY_ID) Count_,
};
inline constexpr const char* cmp_op_name(CmpOp v) {
  using EnumT = CmpOp;
  switch (v) {
    STANLI_IR_CMP_OPS(STANLI_ENUM_CASE_NAME)
    case CmpOp::Count_:
      break;
  }
  return "?";
}

enum class ReduceOp : uint16_t {
  STANLI_IR_REDUCE_OPS(STANLI_ENUM_ENTRY_ID) Count_,
};
inline constexpr const char* reduce_op_name(ReduceOp v) {
  using EnumT = ReduceOp;
  switch (v) {
    STANLI_IR_REDUCE_OPS(STANLI_ENUM_CASE_NAME)
    case ReduceOp::Count_:
      break;
  }
  return "?";
}

enum class CastOp : uint16_t {
  STANLI_IR_CAST_OPS(STANLI_ENUM_ENTRY_ID) Count_,
};
inline constexpr const char* cast_op_name(CastOp v) {
  using EnumT = CastOp;
  switch (v) {
    STANLI_IR_CAST_OPS(STANLI_ENUM_CASE_NAME)
    case CastOp::Count_:
      break;
  }
  return "?";
}

enum class KernelCall : uint16_t {
  Forward = 0,
  ForwardSaveScratch = 1,
  BackwardPop = 2,
  BackwardRead = 3,
  DensityBackwardPop = 4,
  DensityBackwardRead = 5,
};
inline constexpr size_t kKernelCallCount = 6;

enum class AdjMode : uint16_t {
  STANLI_IR_ADJ_MODES(STANLI_ENUM_ENTRY_ID) Count_,
};
inline constexpr size_t kAdjModeCount = static_cast<size_t>(AdjMode::Count_);
inline constexpr const char* adj_mode_name(AdjMode v) {
  using EnumT = AdjMode;
  switch (v) {
    STANLI_IR_ADJ_MODES(STANLI_ENUM_CASE_NAME)
    case AdjMode::Count_:
      break;
  }
  return "?";
}

inline constexpr uint8_t unary_reads(UnaryOp op) {
  switch (op) {
#define STANLI_UNARY_READS(name, id, reads, pb, ow, bf) \
  case UnaryOp::name:                                   \
    return static_cast<uint8_t>(reads);
    STANLI_IR_UNARY_OPS(STANLI_UNARY_READS)
#undef STANLI_UNARY_READS
    case UnaryOp::Count_:
      return 0;
  }
  return kReadsA;
}

inline constexpr bool unary_has_pullback(UnaryOp op) {
  switch (op) {
#define STANLI_UNARY_PB(name, id, reads, pb, ow, bf) \
  case UnaryOp::name:                                \
    return pb;
    STANLI_IR_UNARY_OPS(STANLI_UNARY_PB)
#undef STANLI_UNARY_PB
    case UnaryOp::Count_:
      return false;
  }
  return true;
}

inline constexpr uint8_t unary_block_flags(UnaryOp op) {
  switch (op) {
#define STANLI_UNARY_BF(name, id, reads, pb, ow, bf) \
  case UnaryOp::name:                                \
    return static_cast<uint8_t>(bf);
    STANLI_IR_UNARY_OPS(STANLI_UNARY_BF)
#undef STANLI_UNARY_BF
    case UnaryOp::Count_:
      return kBlockMayThrowLane;
  }
  return kBlockMayThrowLane;
}

inline constexpr bool unary_is_heavy(UnaryOp op) {
  return (unary_block_flags(op) & kBlockHeavy) != 0;
}

inline constexpr uint8_t binary_reads(BinaryOp op) {
  switch (op) {
#define STANLI_BINARY_READS(name, id, reads, pb, ow, bf) \
  case BinaryOp::name:                                   \
    return static_cast<uint8_t>(reads);
    STANLI_IR_BINARY_OPS(STANLI_BINARY_READS)
#undef STANLI_BINARY_READS
    case BinaryOp::Count_:
      return 0;
  }
  return static_cast<uint8_t>(kReadsA | kReadsB | kReadsY);
}

inline constexpr bool binary_has_pullback(BinaryOp op) {
  switch (op) {
#define STANLI_BINARY_PB(name, id, reads, pb, ow, bf) \
  case BinaryOp::name:                                \
    return pb;
    STANLI_IR_BINARY_OPS(STANLI_BINARY_PB)
#undef STANLI_BINARY_PB
    case BinaryOp::Count_:
      return false;
  }
  return false;
}

inline constexpr uint8_t binary_block_flags(BinaryOp op) {
  switch (op) {
#define STANLI_BINARY_BF(name, id, reads, pb, ow, bf) \
  case BinaryOp::name:                                \
    return static_cast<uint8_t>(bf);
    STANLI_IR_BINARY_OPS(STANLI_BINARY_BF)
#undef STANLI_BINARY_BF
    case BinaryOp::Count_:
      return kBlockMayThrowLane;
  }
  return kBlockMayThrowLane;
}

inline constexpr bool binary_is_heavy(BinaryOp op) {
  return (binary_block_flags(op) & kBlockHeavy) != 0;
}

inline constexpr uint8_t ternary_reads(TernaryOp op) {
  switch (op) {
#define STANLI_TERNARY_READS(name, id, reads) \
  case TernaryOp::name:                       \
    return static_cast<uint8_t>(reads);
    STANLI_IR_TERNARY_OPS(STANLI_TERNARY_READS)
#undef STANLI_TERNARY_READS
    case TernaryOp::Count_:
      return static_cast<uint8_t>(kReadsA | kReadsB | kReadsC);
  }
  return static_cast<uint8_t>(kReadsA | kReadsB | kReadsC);
}

inline constexpr uint8_t reduce_reads(ReduceOp op) {
  switch (op) {
#define STANLI_REDUCE_READS(name, id, reads) \
  case ReduceOp::name:                       \
    return static_cast<uint8_t>(reads);
    STANLI_IR_REDUCE_OPS(STANLI_REDUCE_READS)
#undef STANLI_REDUCE_READS
    case ReduceOp::Count_:
      return static_cast<uint8_t>(kReadsA | kReadsY);
  }
  return static_cast<uint8_t>(kReadsA | kReadsY);
}

// Whether a UnaryRule or BinaryRule AdjAccum may store its result in
// full (kAdjOverwrite): the rule has a pullback that writes every
// active operand's cell.
inline constexpr bool unary_rule_overwrites(UnaryOp op) {
  switch (op) {
#define STANLI_UNARY_OW(name, id, reads, pb, ow, bf) \
  case UnaryOp::name:                                \
    return ow;
    STANLI_IR_UNARY_OPS(STANLI_UNARY_OW)
#undef STANLI_UNARY_OW
    case UnaryOp::Count_:
      return false;
  }
  return true;
}

inline constexpr bool binary_rule_overwrites(BinaryOp op) {
  switch (op) {
#define STANLI_BINARY_OW(name, id, reads, pb, ow, bf) \
  case BinaryOp::name:                                \
    return ow;
    STANLI_IR_BINARY_OPS(STANLI_BINARY_OW)
#undef STANLI_BINARY_OW
    case BinaryOp::Count_:
      return false;
  }
  return false;
}

// Single source of truth for AdjAccum arity bounds, overwrite capability,
// written-cell masks, and cell-operand masks.
inline constexpr AdjModeSchema kAdjModeSchemas[kAdjModeCount] = {
#define STANLI_ADJ_MODE_SCHEMA_ROW(name, id, min_in, max_in, ow, wmask, cmask) \
  {static_cast<uint8_t>(min_in), static_cast<uint8_t>(max_in), (ow),           \
   AdjMaskRule::wmask, AdjMaskRule::cmask},
    STANLI_IR_ADJ_MODES(STANLI_ADJ_MODE_SCHEMA_ROW)
#undef STANLI_ADJ_MODE_SCHEMA_ROW
};

inline constexpr AdjModeSchema kFallbackAdjModeSchema{
    0, 0, false, AdjMaskRule::Slot0, AdjMaskRule::Slot0};

inline constexpr const AdjModeSchema& adj_mode_schema(AdjMode mode) noexcept {
  const size_t idx = static_cast<size_t>(mode);
  return idx < kAdjModeCount ? kAdjModeSchemas[idx] : kFallbackAdjModeSchema;
}

inline constexpr uint8_t eval_adj_mask_rule(AdjMaskRule rule, uint32_t aux,
                                            uint8_t law) noexcept {
  switch (rule) {
    case AdjMaskRule::Slot0:
      return 0x1u;
    case AdjMaskRule::Slots01:
      return 0x3u;
    case AdjMaskRule::Slots012:
      return 0x7u;
    case AdjMaskRule::AuxHigh2:
      return static_cast<uint8_t>((aux >> 16) & 0x3u);
    case AdjMaskRule::AuxHigh3:
      return static_cast<uint8_t>((aux >> 16) & 0x7u);
    case AdjMaskRule::LawLow2:
      return static_cast<uint8_t>(law & 0x3u);
    case AdjMaskRule::Slot0OrLawBit0:
      return static_cast<uint8_t>(
          0x1u | ((law & kDynStorePullFromCell) != 0 ? 0x2u : 0u));
  }
  return 0x1u;
}

inline constexpr uint8_t adj_writes_mask(AdjMode mode, uint32_t aux,
                                         uint8_t law) noexcept {
  return eval_adj_mask_rule(adj_mode_schema(mode).write_mask, aux, law);
}

inline constexpr uint8_t adj_cell_mask(AdjMode mode, uint32_t aux,
                                       uint8_t law) noexcept {
  return eval_adj_mask_rule(adj_mode_schema(mode).cell_mask, aux, law);
}

// Whether an AdjAccum in `mode`, with the op's aux, may store its
// result in full (kAdjOverwrite) instead of adding it.
inline constexpr bool adj_supports_overwrite(AdjMode mode, uint32_t aux) {
  if (mode == AdjMode::UnaryRule)
    return unary_rule_overwrites(static_cast<UnaryOp>(aux & 0xFFFFu));
  if (mode == AdjMode::BinaryRule)
    return binary_rule_overwrites(static_cast<BinaryOp>(aux & 0xFFFFu));
  return adj_mode_schema(mode).supports_overwrite;
}

inline constexpr OpTraits kOpTraits[kOpKindCount] = {
#define STANLI_OP_TRAIT_ROW(name, id, stages, traits, min_in, max_in, min_out, \
                            max_out, regions)                                  \
  {static_cast<uint8_t>(stages),                                               \
   static_cast<uint16_t>(traits),                                              \
   min_in,                                                                     \
   max_in,                                                                     \
   min_out,                                                                    \
   max_out,                                                                    \
   regions},
    STANLI_IR_OPS(STANLI_OP_TRAIT_ROW)
#undef STANLI_OP_TRAIT_ROW
};

#undef STANLI_ENUM_ENTRY_ID
#undef STANLI_ENUM_CASE_NAME
#undef STANLI_IR_OPS
#undef STANLI_IR_TERNARY_OPS
#undef STANLI_IR_CMP_OPS
#undef STANLI_IR_REDUCE_OPS
#undef STANLI_IR_CAST_OPS
#undef STANLI_IR_ADJ_MODES
// STANLI_IR_UNARY_OPS and STANLI_IR_BINARY_OPS stay defined for
// stanlir_semantics.hpp dispatch switches.

inline constexpr const OpTraits& op_traits(OpKind kind) {
  return kOpTraits[static_cast<size_t>(kind)];
}
inline constexpr bool op_has_trait(OpKind kind, OpTrait trait) {
  return (kOpTraits[static_cast<size_t>(kind)].traits &
          static_cast<uint16_t>(trait)) != 0;
}
inline constexpr bool op_legal_in(OpKind kind, StageMask stage) {
  return (kOpTraits[static_cast<size_t>(kind)].stages &
          static_cast<uint8_t>(stage)) != 0;
}
inline constexpr bool op_is_control(OpKind kind) {
  return op_has_trait(kind, kTraitHasRegions) && kind != OpKind::CustomVjp;
}
inline constexpr bool op_has_side_effect(OpKind kind) {
  return op_has_trait(kind, kTraitSideEffect);
}
inline constexpr bool op_is_effect_or_throw(OpKind kind) {
  return (op_traits(kind).traits & (kTraitSideEffect | kTraitMayThrow)) != 0;
}
inline constexpr bool is_tape_op(OpKind kind) noexcept {
  return static_cast<uint16_t>(kind) >=
             static_cast<uint16_t>(OpKind::TapePushF64) &&
         static_cast<uint16_t>(kind) <=
             static_cast<uint16_t>(OpKind::TapeReadTrip);
}

enum class TapeChannel : uint8_t { F64 = 0, Bit = 1, Trip = 2 };

inline constexpr OpKind tape_push_op(TapeChannel ch) noexcept {
  switch (ch) {
    case TapeChannel::F64:
      return OpKind::TapePushF64;
    case TapeChannel::Bit:
      return OpKind::TapePushBit;
    case TapeChannel::Trip:
      return OpKind::TapePushTrip;
  }
  return OpKind::TapePushF64;
}

inline constexpr OpKind tape_pop_op(TapeChannel ch, bool multi_sweep) noexcept {
  switch (ch) {
    case TapeChannel::F64:
      return multi_sweep ? OpKind::TapeReadF64 : OpKind::TapePopF64;
    case TapeChannel::Bit:
      return multi_sweep ? OpKind::TapeReadBit : OpKind::TapePopBit;
    case TapeChannel::Trip:
      return multi_sweep ? OpKind::TapeReadTrip : OpKind::TapePopTrip;
  }
  return OpKind::TapePopF64;
}

struct BlockCalloutInfo {
  const char* name;
  OpKind op_kind;
  uint16_t sub;
  uint32_t jit_fn_id;
  uint8_t arity;
  bool for_block_req_aux0;
  bool vec_callout;
  int32_t adj_slope_fn_id;  // -1 if none
  // True for a slope callout that only a pullback uses, never an op.
  bool slope_only;
};

inline constexpr size_t kBlockCalloutCount = STANLI_JIT_FN_COUNT;
#define STANLI_BLOCK_CALLOUT_ROW(suffix, wrapper, c_fn, kind, sub, arity, \
                                 abi_ty, req_aux0, vec_co, adj_slope,     \
                                 slope_only)                              \
  {#suffix,                                                               \
   OpKind::kind,                                                          \
   static_cast<uint16_t>(kind##Op::sub),                                  \
   STANLI_JIT_FN_##suffix,                                                \
   arity,                                                                 \
   (req_aux0) != 0,                                                       \
   (vec_co) != 0,                                                         \
   (adj_slope),                                                           \
   (slope_only) != 0},
inline constexpr BlockCalloutInfo kBlockCallouts[kBlockCalloutCount] = {
    STANLI_BLOCK_CALLOUT_LIST(STANLI_BLOCK_CALLOUT_ROW)};
#undef STANLI_BLOCK_CALLOUT_ROW

inline constexpr const BlockCalloutInfo* find_block_callout(OpKind kind,
                                                            uint16_t sub,
                                                            uint32_t aux = 0) {
  (void)aux;
  for (size_t i = 0; i < kBlockCalloutCount; ++i) {
    const BlockCalloutInfo& info = kBlockCallouts[i];
    if (info.op_kind == kind && info.sub == sub && !info.slope_only)
      return &info;
  }
  return nullptr;
}

inline constexpr bool op_has_block_callout(OpKind kind, uint16_t sub,
                                           uint32_t aux = 0) {
  const BlockCalloutInfo* info = find_block_callout(kind, sub, aux);
  return info != nullptr && (!info->for_block_req_aux0 || aux == 0);
}

inline constexpr bool op_has_adj_slope_callout(OpKind kind, uint16_t sub,
                                               uint32_t aux = 0) {
  const BlockCalloutInfo* info = find_block_callout(kind, sub, aux);
  return info != nullptr && info->adj_slope_fn_id >= 0;
}

inline constexpr bool unary_block_inline(UnaryOp op) {
  return (unary_block_flags(op) & kBlockInline) != 0;
}
inline constexpr bool binary_block_inline(BinaryOp op) {
  return (binary_block_flags(op) & kBlockInline) != 0;
}
inline constexpr bool unary_block_inline_pb(UnaryOp op) {
  return (unary_block_flags(op) & kBlockInlinePb) != 0;
}
inline constexpr bool binary_block_inline_pb(BinaryOp op) {
  return (binary_block_flags(op) & kBlockInlinePb) != 0;
}
inline constexpr bool unary_block_fast_pb(UnaryOp op) {
  return (unary_block_flags(op) & kBlockFastPb) != 0;
}
inline constexpr bool unary_block_lane_may_throw(UnaryOp op) {
  return (unary_block_flags(op) & kBlockMayThrowLane) != 0;
}
inline constexpr bool binary_block_lane_may_throw(BinaryOp op) {
  return (binary_block_flags(op) & kBlockMayThrowLane) != 0;
}

inline constexpr bool unary_block_lane_call(UnaryOp op, uint32_t aux) {
  if (static_cast<uint16_t>(op) >= static_cast<uint16_t>(UnaryOp::Count_))
    return false;
  return aux == 0 && !unary_block_inline(op) &&
         !op_has_block_callout(OpKind::Unary, static_cast<uint16_t>(op), aux) &&
         !unary_block_lane_may_throw(op);
}
inline constexpr bool binary_block_lane_call(BinaryOp op) {
  if (static_cast<uint16_t>(op) >= static_cast<uint16_t>(BinaryOp::Count_))
    return false;
  return !binary_block_inline(op) &&
         !op_has_block_callout(OpKind::Binary, static_cast<uint16_t>(op), 0) &&
         !binary_block_lane_may_throw(op);
}

inline constexpr bool unary_block_fwd_ok(UnaryOp op, uint32_t aux) {
  if (static_cast<uint16_t>(op) >= static_cast<uint16_t>(UnaryOp::Count_))
    return false;
  return unary_block_inline(op) ||
         op_has_block_callout(OpKind::Unary, static_cast<uint16_t>(op), aux) ||
         unary_block_lane_call(op, aux);
}
inline constexpr bool binary_block_fwd_ok(BinaryOp op) {
  if (static_cast<uint16_t>(op) >= static_cast<uint16_t>(BinaryOp::Count_))
    return false;
  return binary_block_inline(op) ||
         op_has_block_callout(OpKind::Binary, static_cast<uint16_t>(op), 0) ||
         binary_block_lane_call(op);
}

inline constexpr bool unary_block_pb_ok(UnaryOp op, uint32_t aux = 0) {
  if (static_cast<uint16_t>(op) >= static_cast<uint16_t>(UnaryOp::Count_))
    return false;
  return !unary_block_lane_may_throw(op) ||
         find_block_callout(OpKind::Unary, static_cast<uint16_t>(op), aux) !=
             nullptr;
}
inline constexpr bool binary_block_pb_ok(BinaryOp op) {
  if (static_cast<uint16_t>(op) >= static_cast<uint16_t>(BinaryOp::Count_))
    return false;
  return binary_has_pullback(op) &&
         (!binary_block_lane_may_throw(op) ||
          find_block_callout(OpKind::Binary, static_cast<uint16_t>(op)) !=
              nullptr);
}

inline constexpr bool unary_block_pb_lane_call(UnaryOp op, uint32_t aux = 0) {
  if (static_cast<uint16_t>(op) >= static_cast<uint16_t>(UnaryOp::Count_))
    return false;
  return unary_has_pullback(op) && !unary_block_inline_pb(op) &&
         !unary_block_fast_pb(op) &&
         !op_has_adj_slope_callout(OpKind::Unary, static_cast<uint16_t>(op),
                                   aux) &&
         (!unary_block_lane_may_throw(op) ||
          find_block_callout(OpKind::Unary, static_cast<uint16_t>(op), aux) !=
              nullptr);
}
inline constexpr bool binary_block_pb_lane_call(BinaryOp op) {
  if (static_cast<uint16_t>(op) >= static_cast<uint16_t>(BinaryOp::Count_))
    return false;
  return binary_has_pullback(op) && !binary_block_inline_pb(op) &&
         (!binary_block_lane_may_throw(op) ||
          find_block_callout(OpKind::Binary, static_cast<uint16_t>(op)) !=
              nullptr);
}

static_assert(STANLI_JIT_FN_COUNT == 35,
              "JIT_FNS count must match stanli_jit.h");
static_assert(STANLI_JIT_SPECIAL_LOG_MIX == 4,
              "JIT_SPECIAL must match stanli_jit.h");
static_assert(stanli::kDivSafeGrouping == 1,
              "DIV_SAFE_GROUPING must match optable.hpp");
static_assert(stanli::kCtxUnitSeed == 1u << 0,
              "kCtxUnitSeed must match kernel_types.hpp");
static_assert(stanli::kCtxAdjOverwrite == 1u << 1,
              "kCtxAdjOverwrite must match kernel_types.hpp");

// CallUdf sub/law encoding.
enum class CallUdfMode : uint16_t {
  Forward = 0,
  Backward = 1,
  ReadTarget = 2,
  AccumLpAdj = 3
};
inline constexpr uint8_t kCallUdfLp = 1u << 0;
inline constexpr uint8_t kCallUdfCompensated = 1u << 1;

}  // namespace ir
}  // namespace stanli

#endif
