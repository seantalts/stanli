"""Deterministic type-directed cases and content-addressed Stan shards."""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
from typing import Callable, Dict, Optional, Sequence, Tuple, Union

from .domains import (probability_values, scalar_values,
                      semantic_inapplicability)
from .signatures import (COMPLEX_ATOMS, ArrayType, AtomicType, Inventory,
                         Signature, StanType, TupleType)
from .structured import StructuredCaseSpec, structured_case_for


POINT_LANES = (
    (),  # Expanded to all-zero after the shard has a known parameter width.
    (0.30, -0.20, 0.10, -0.35, 0.25, -0.15, 0.40, -0.05),
    (-0.40, 0.15, -0.25, 0.05, -0.10, 0.35, -0.30, 0.20),
)

GENERATED_CONTAINERS = frozenset({"vector", "row_vector", "matrix"})
ELEMENT_OFFSETS = (-0.05, 0.04, -0.02, 0.06)
IMAG_ELEMENT_OFFSETS = (0.03, -0.04, 0.05, -0.02)
GENERATED_ATOMS = frozenset({"int", "real", *GENERATED_CONTAINERS})
COMPOSITE_ATOMS = frozenset({*GENERATED_ATOMS, *COMPLEX_ATOMS})

COMPLEX_REAL_CENTERS = (0.65, 1.25, 0.85, 1.45, 0.55, 1.15, 0.95, 1.35)
COMPLEX_IMAG_CENTERS = (0.35, 0.45, -0.55, 0.25, -0.45, 0.35, -0.25, 0.55)
COMPLEX_PERTURBATION = 0.0625

SYMMETRIC_MATRIX_NAMES = frozenset(
    {"eigendecompose_sym", "eigenvalues_sym", "eigenvectors_sym"}
)
WELL_CONDITIONED_MATRIX_NAMES = frozenset(
    {
        "complex_schur_decompose",
        "complex_schur_decompose_t",
        "complex_schur_decompose_u",
        "csr_extract",
        "eigendecompose",
        "eigenvalues",
        "eigenvectors",
        "mdivide_right",
        "qr",
        "qr_thin",
        "singular_values",
        "svd",
        "svd_U",
        "svd_V",
    }
)
WELL_CONDITIONED_REAL_2X2 = (2.4, 0.35, -0.25, 3.7)
WELL_CONDITIONED_COMPLEX_2X2 = (
    (2.4, 0.3),
    (0.35, -0.2),
    (-0.25, 0.4),
    (3.7, -0.6),
)


@dataclasses.dataclass(frozen=True)
class ScalarCaseSpec:
    signature: Signature
    centers: Tuple[object, ...]
    domain_profile: str
    perturbation: float
    data_positions: Tuple[int, ...] = ()
    expected_zero_lanes: Tuple[int, ...] = ()

    @property
    def case_id(self) -> str:
        return self.signature.case_id

    @property
    def inventory_id(self) -> str:
        return self.signature.canonical_id

    @property
    def parameter_count(self) -> int:
        return sum(isinstance(argument, AtomicType)
                   and argument.name == "real"
                   and index not in self.data_positions
                   for index, argument in enumerate(self.signature.arguments))

    def render_call(self, offset: int) -> str:
        arguments = []
        lane = 0
        for index, (argument, center) in enumerate(
                zip(self.signature.arguments, self.centers)):
            if (isinstance(argument, AtomicType) and argument.name == "real"
                    and index not in self.data_positions):
                arguments.append(
                    f"({float(center):.17g} + {self.perturbation:.17g} "
                    f"* theta[{offset + lane + 1}])")
                lane += 1
            elif isinstance(argument, AtomicType) \
                    and argument.name in ("int", "real"):
                arguments.append(str(int(center)) if argument.name == "int"
                                 else f"{float(center):.17g}")
            else:  # guarded by scalar_case_for, kept loud for direct callers
                raise ValueError(f"{self.inventory_id}: non-scalar argument")
        if self.signature.is_probability and len(arguments) > 1:
            rendered = arguments[0] + " | " + ", ".join(arguments[1:])
        else:
            rendered = ", ".join(arguments)
        return f"{self.signature.name}({rendered})"

    def render_body(self, offset: int, weight: float) -> Tuple[str, ...]:
        return (f"contribution += {weight:.17g} * {self.render_call(offset)};",)


def _collapsed_atom(value: StanType) -> Optional[str]:
    """Collapse an array/container type to its scalar overload atom."""
    while isinstance(value, ArrayType):
        value = value.element
    if not isinstance(value, AtomicType) or value.name not in GENERATED_ATOMS:
        return None
    return "real" if value.name in {"vector", "row_vector", "matrix"} \
        else value.name


def _vectorization_depth(value: StanType) -> int:
    if isinstance(value, ArrayType):
        return value.rank + _vectorization_depth(value.element)
    if not isinstance(value, AtomicType):
        return 0
    if value.name in ("vector", "row_vector"):
        return 1
    if value.name == "matrix":
        return 2
    return 0


def _shape_dimensions(signature: Signature) -> Tuple[int, ...]:
    depths = [_vectorization_depth(value)
              for value in signature.arguments + (signature.result,)]
    depth = max(depths)
    if depth == 0:
        return ()
    if depth <= 2:
        # Keep ordinary vectors length two and matrices 2x2. Square shapes
        # also cover Stan's mixed-depth matrix multiplication overloads.
        return (2,) * depth
    # Exactly one axis has a later lane, so even rank-eight overloads remain
    # tiny.  Hashing the chosen axis distributes that lane across every depth
    # in the exhaustive inventory rather than always exercising the outside.
    digest = hashlib.sha256(signature.canonical_id.encode("utf-8")).digest()
    selected = int.from_bytes(digest[:4], "big") % depth
    return tuple(2 if index == selected else 1 for index in range(depth))


def _real_lane_count(value: StanType, dimensions: Sequence[int],
                     axis: int = 0) -> int:
    if isinstance(value, ArrayType):
        array_dimensions = dimensions[axis:axis + value.rank]
        return (_product(array_dimensions)
                * _real_lane_count(value.element, dimensions,
                                   axis + value.rank))
    if not isinstance(value, AtomicType):
        return 0
    if value.name == "real":
        return 1
    if value.name in ("vector", "row_vector"):
        return dimensions[axis]
    if value.name == "matrix":
        return dimensions[axis] * dimensions[axis + 1]
    return 0


def _product(values: Sequence[int]) -> int:
    result = 1
    for value in values:
        result *= value
    return result


def _type_declaration(value: StanType, name: str,
                      dimensions: Sequence[int], axis: int = 0) -> str:
    if isinstance(value, ArrayType):
        array_dimensions = ", ".join(
            str(x) for x in dimensions[axis:axis + value.rank])
        return (f"array[{array_dimensions}] "
                f"{_type_declaration(value.element, name, dimensions, axis + value.rank)}")
    if not isinstance(value, AtomicType):
        raise ValueError(f"cannot declare generated {value.canonical()}")
    if value.name in ("int", "real"):
        return f"{value.name} {name}"
    if value.name in ("vector", "row_vector"):
        return f"{value.name}[{dimensions[axis]}] {name}"
    if value.name == "matrix":
        return f"matrix[{dimensions[axis]}, {dimensions[axis + 1]}] {name}"
    raise ValueError(f"cannot declare generated {value.canonical()}")


def _numeric_literal(value: StanType, integer: int,
                     next_real: Callable[[], str],
                     dimensions: Sequence[int], axis: int = 0) -> str:
    if isinstance(value, ArrayType):
        array_dimensions = dimensions[axis:axis + value.rank]

        def array_at(dimension: int) -> str:
            if dimension == len(array_dimensions):
                return _numeric_literal(value.element, integer, next_real,
                                        dimensions, axis + value.rank)
            members = (array_at(dimension + 1)
                       for _ in range(array_dimensions[dimension]))
            return "{" + ", ".join(members) + "}"

        return array_at(0)
    if not isinstance(value, AtomicType):
        raise ValueError(f"cannot initialize generated {value.canonical()}")
    if value.name == "int":
        return str(integer)
    if value.name == "real":
        return next_real()
    if value.name == "vector":
        return "[" + ", ".join(
            next_real() for _ in range(dimensions[axis])) + "]'"
    if value.name == "row_vector":
        return "[" + ", ".join(
            next_real() for _ in range(dimensions[axis])) + "]"
    if value.name == "matrix":
        rows = ("[" + ", ".join(
            next_real() for _ in range(dimensions[axis + 1])) + "]"
                for _ in range(dimensions[axis]))
        return "[" + ", ".join(rows) + "]"
    raise ValueError(f"cannot initialize generated {value.canonical()}")


def _result_lanes(value: StanType, expression: str,
                  dimensions: Sequence[int], axis: int = 0) \
        -> Tuple[str, ...]:
    if isinstance(value, ArrayType):
        lanes = []
        array_dimensions = dimensions[axis:axis + value.rank]
        ranges = (range(1, dimension + 1)
                  for dimension in array_dimensions)
        for indices in itertools.product(*ranges):
            suffix = ", ".join(str(index) for index in indices)
            lanes.extend(_result_lanes(value.element,
                                       f"{expression}[{suffix}]", dimensions,
                                       axis + value.rank))
        return tuple(lanes)
    if not isinstance(value, AtomicType):
        raise ValueError(f"cannot reduce generated {value.canonical()}")
    if value.name == "real":
        return (expression,)
    if value.name in ("vector", "row_vector"):
        return tuple(f"{expression}[{index}]"
                     for index in range(1, dimensions[axis] + 1))
    if value.name == "matrix":
        return tuple(f"{expression}[{row}, {column}]"
                     for row in range(1, dimensions[axis] + 1)
                     for column in range(1, dimensions[axis + 1] + 1))
    raise ValueError(f"cannot reduce generated {value.canonical()}")


@dataclasses.dataclass(frozen=True)
class VectorizedCaseSpec:
    """A recursively numeric overload backed by an accepted scalar case.

    Array dimensions are deterministic and bounded, and every real leaf has
    its own unconstrained parameter.  The exact collapsed scalar overload is
    the domain oracle; this does not inspect any stanli implementation table.
    """

    signature: Signature
    scalar: ScalarCaseSpec

    @property
    def case_id(self) -> str:
        return self.signature.case_id

    @property
    def inventory_id(self) -> str:
        return self.signature.canonical_id

    @property
    def centers(self) -> Tuple[object, ...]:
        centers = self.scalar.centers
        if (self.scalar.domain_profile == "probability:wiener"
                and len(centers) >= 8):
            # Keep vectorized inter-trial nondecision variability strictly
            # positive after ELEMENT_OFFSETS[0] = -0.05 without disturbing
            # legacy scalar 8/9-arg shard hashes.
            return centers[:7] + (0.1,) + centers[8:]
        return centers

    @property
    def domain_profile(self) -> str:
        return "vectorized:" + self.scalar.domain_profile

    @property
    def perturbation(self) -> float:
        return self.scalar.perturbation

    @property
    def data_positions(self) -> Tuple[int, ...]:
        return self.scalar.data_positions

    @property
    def dimensions(self) -> Tuple[int, ...]:
        return _shape_dimensions(self.signature)

    @property
    def parameter_count(self) -> int:
        return sum(_real_lane_count(argument, self.dimensions)
                   for index, argument in enumerate(self.signature.arguments)
                   if index not in self.data_positions)

    @property
    def expected_zero_lanes(self) -> Tuple[int, ...]:
        zero_scalar_lanes = frozenset(self.scalar.expected_zero_lanes)
        scalar_lane = 0
        parameter_lane = 0
        result = []
        for index, argument in enumerate(self.signature.arguments):
            if index in self.data_positions:
                continue
            count = _real_lane_count(argument, self.dimensions)
            if _collapsed_atom(argument) == "real":
                if scalar_lane in zero_scalar_lanes:
                    result.extend(range(parameter_lane,
                                        parameter_lane + count))
                scalar_lane += 1
            parameter_lane += count
        return tuple(result)

    def point_patterns(self) -> Optional[Tuple[Tuple[float, ...], ...]]:
        if self.signature.name not in {"fdim", "fmax", "fmin"}:
            return None
        lanes = []
        for index, argument in enumerate(self.signature.arguments):
            if index in self.data_positions \
                    or _collapsed_atom(argument) != "real":
                continue
            lanes.extend([2.0 if index % 2 == 0 else -2.0]
                         * _real_lane_count(argument, self.dimensions))
        return ((), tuple(lanes), tuple(-value for value in lanes))

    def render_body(self, offset: int, weight: float) -> Tuple[str, ...]:
        declarations = []
        arguments = []
        theta_lane = 0
        for index, (argument, center) in enumerate(
                zip(self.signature.arguments, self.centers)):
            real_lanes = _real_lane_count(argument, self.dimensions)
            value_lane = 0
            data_only = index in self.data_positions

            def next_real() -> str:
                nonlocal theta_lane, value_lane
                element_offset = (ELEMENT_OFFSETS[
                    value_lane % len(ELEMENT_OFFSETS)]
                                  if real_lanes > 1 else 0.0)
                value_lane += 1
                element_center = float(center) + element_offset
                if data_only:
                    return f"{element_center:.17g}"
                expression = (
                    f"({element_center:.17g} + {self.perturbation:.17g} "
                    f"* theta[{offset + theta_lane + 1}])")
                theta_lane += 1
                return expression

            name = f"conformance_arg_{index + 1}"
            literal = _numeric_literal(argument, int(center), next_real,
                                       self.dimensions)
            if data_only:
                # Pass the literal straight to the call. A local is never
                # data-only in Stan however it was initialized, so binding
                # this one to a name loses exactly the property the
                # signature requires -- "the Nth argument must be data-only"
                # -- and stanc rejects the whole shard, taking every
                # unrelated case packed beside it down as a generator gap.
                # The scalar renderer already inlines these; this is the
                # vectorized half catching up.
                arguments.append(literal)
            else:
                declarations.append(
                    f"{_type_declaration(argument, name, self.dimensions)} "
                    f"= {literal};")
                arguments.append(name)

        if theta_lane != self.parameter_count:
            raise ValueError(f"{self.inventory_id}: vectorized lane mismatch")
        if self.signature.is_probability and len(arguments) > 1:
            rendered = arguments[0] + " | " + ", ".join(arguments[1:])
        else:
            rendered = ", ".join(arguments)
        call = f"{self.signature.name}({rendered})"
        if (isinstance(self.signature.result, AtomicType)
                and self.signature.result.name == "real"):
            declarations.append(
                f"contribution += {weight:.17g} * {call};")
            return tuple(declarations)

        declarations.append(
            f"{_type_declaration(self.signature.result, 'conformance_result', self.dimensions)} "
            f"= {call};")
        terms = []
        for index, lane in enumerate(
                _result_lanes(self.signature.result, "conformance_result",
                              self.dimensions), 1):
            lane_weight = 1.0 + ((index * 5) % 11) / 32.0
            terms.append(f"{lane_weight:.17g} * {lane}")
        declarations.append(
            f"contribution += {weight:.17g} * ({' + '.join(terms)});")
        return tuple(declarations)


def _is_composite_type(value: StanType) -> bool:
    if isinstance(value, AtomicType):
        return value.name in COMPOSITE_ATOMS
    if isinstance(value, ArrayType):
        return _is_composite_type(value.element)
    if isinstance(value, TupleType):
        return bool(value.elements) and all(
            _is_composite_type(element) for element in value.elements)
    return False


def _composite_depth(value: StanType) -> int:
    if isinstance(value, ArrayType):
        return value.rank + _composite_depth(value.element)
    if isinstance(value, TupleType):
        return max((_composite_depth(el) for el in value.elements), default=0)
    if not isinstance(value, AtomicType):
        return 0
    if value.name in ("vector", "row_vector", "complex_vector",
                      "complex_row_vector"):
        return 1
    if value.name in ("matrix", "complex_matrix"):
        return 2
    return 0


def _composite_dimensions(signature: Signature) -> Tuple[int, ...]:
    if signature.name == "to_matrix" and len(signature.arguments) >= 3:
        first = signature.arguments[0]
        if _composite_depth(first) == 1:
            return (4,)
    depths = [_composite_depth(value)
              for value in signature.arguments + (signature.result,)]
    depth = max(depths)
    if depth == 0:
        return ()
    if depth <= 2:
        return (2,) * depth
    if signature.name in {"head", "tail", "segment"}:
        return (2,) + (1,) * (depth - 1)
    digest = hashlib.sha256(signature.canonical_id.encode("utf-8")).digest()
    selected = int.from_bytes(digest[:4], "big") % depth
    return tuple(2 if index == selected else 1 for index in range(depth))


def _composite_arg_lane_count(value: StanType, dimensions: Sequence[int],
                              axis: int = 0) -> int:
    if isinstance(value, ArrayType):
        array_dimensions = dimensions[axis:axis + value.rank]
        return (_product(array_dimensions)
                * _composite_arg_lane_count(value.element, dimensions,
                                            axis + value.rank))
    if isinstance(value, TupleType):
        return sum(_composite_arg_lane_count(el, dimensions, axis)
                   for el in value.elements)
    if not isinstance(value, AtomicType):
        return 0
    if value.name == "real":
        return 1
    if value.name == "complex":
        return 2
    if value.name in ("vector", "row_vector"):
        return dimensions[axis]
    if value.name in ("complex_vector", "complex_row_vector"):
        return 2 * dimensions[axis]
    if value.name == "matrix":
        return dimensions[axis] * dimensions[axis + 1]
    if value.name == "complex_matrix":
        return 2 * dimensions[axis] * dimensions[axis + 1]
    return 0


def _composite_type_decl(value: StanType, name: str,
                         dimensions: Sequence[int], axis: int = 0) -> str:
    if isinstance(value, ArrayType):
        array_dimensions = ", ".join(
            str(x) for x in dimensions[axis:axis + value.rank])
        return (f"array[{array_dimensions}] "
                f"{_composite_type_decl(value.element, name, dimensions, axis + value.rank)}")
    if isinstance(value, TupleType):
        inner = ", ".join(
            _composite_sized_type(el, dimensions, axis)
            for el in value.elements)
        return f"tuple({inner}) {name}"
    return f"{_composite_sized_type(value, dimensions, axis)} {name}"


def _composite_sized_type(value: StanType, dimensions: Sequence[int],
                          axis: int = 0) -> str:
    if isinstance(value, ArrayType):
        array_dimensions = ", ".join(
            str(x) for x in dimensions[axis:axis + value.rank])
        return (f"array[{array_dimensions}] "
                f"{_composite_sized_type(value.element, dimensions, axis + value.rank)}")
    if isinstance(value, TupleType):
        inner = ", ".join(
            _composite_sized_type(el, dimensions, axis)
            for el in value.elements)
        return f"tuple({inner})"
    if not isinstance(value, AtomicType):
        raise ValueError(f"cannot declare composite {value.canonical()}")
    if value.name in ("int", "real", "complex"):
        return value.name
    if value.name in ("vector", "row_vector", "complex_vector",
                      "complex_row_vector"):
        return f"{value.name}[{dimensions[axis]}]"
    if value.name in ("matrix", "complex_matrix"):
        return f"{value.name}[{dimensions[axis]}, {dimensions[axis + 1]}]"
    raise ValueError(f"cannot declare composite {value.canonical()}")


def _stan_unsized_type(value: StanType) -> str:
    if isinstance(value, ArrayType):
        return (f"array[{',' * (value.rank - 1)}] "
                f"{_stan_unsized_type(value.element)}")
    if isinstance(value, TupleType):
        return ("tuple("
                + ", ".join(_stan_unsized_type(el) for el in value.elements)
                + ")")
    if isinstance(value, AtomicType):
        return value.name
    raise ValueError(f"cannot spell unsized Stan type {value.canonical()}")


def _helper_name_for(value: StanType, tag: str = "") -> str:
    key = (tag + ":" if tag else "") + value.canonical()
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
    prefix = f"conformance_reduce_{tag}_" if tag else "conformance_reduce_"
    return prefix + digest


def _emit_generic_reduce_body(value: StanType, expr: str,
                              indent: str,
                              seq: Optional[list[int]] = None,
                              *, quadratic: bool = False) \
        -> Tuple[str, ...]:
    if seq is None:
        seq = [0]
    uid = seq[0]
    seq[0] += 1
    if isinstance(value, ArrayType):
        lines = []
        cur = expr
        cur_indent = indent
        for dim in range(value.rank):
            var = f"el_{uid}_{dim}"
            lines.append(f"{cur_indent}for ({var} in {cur}) {{")
            cur = var
            cur_indent += "  "
        lines.extend(_emit_generic_reduce_body(value.element, cur,
                                               cur_indent, seq,
                                               quadratic=quadratic))
        for dim in range(value.rank - 1, -1, -1):
            lines.append(f"{indent}{'  ' * dim}}}")
        return tuple(lines)
    if isinstance(value, TupleType):
        lines = []
        for idx, element in enumerate(value.elements, 1):
            lines.extend(_emit_generic_reduce_body(
                element, f"{expr}.{idx}", indent, seq, quadratic=quadratic))
        return tuple(lines)
    if not isinstance(value, AtomicType):
        raise ValueError(f"cannot reduce composite {value.canonical()}")
    if value.name in ("real", "int"):
        term = f"({expr} + 0.25 * square({expr}))" if quadratic else expr
        return (
            f"{indent}idx += 1;",
            f"{indent}acc += (1.0 + ((idx * idx * 3 + idx * 5) % 17) / 32.0) * {term};",
        )
    if value.name == "complex":
        return (
            f"{indent}idx += 1;",
            f"{indent}real w_{uid} = 1.0 + ((idx * idx * 3 + idx * 5) % 17) / 32.0;",
            f"{indent}acc += w_{uid} * get_real({expr}) "
            f"+ (w_{uid} + 0.15625) * get_imag({expr});",
        )
    if value.name in ("vector", "row_vector"):
        size_fn = "rows" if value.name == "vector" else "cols"
        v = f"k_{uid}"
        elem = f"{expr}[{v}]"
        term = f"({elem} + 0.25 * square({elem}))" if quadratic else elem
        return (
            f"{indent}for ({v} in 1:{size_fn}({expr})) {{",
            f"{indent}  idx += 1;",
            f"{indent}  acc += (1.0 + ((idx * idx * 3 + idx * 5) % 17) / 32.0) * {term};",
            f"{indent}}}",
        )
    if value.name in ("complex_vector", "complex_row_vector"):
        size_fn = "rows" if value.name == "complex_vector" else "cols"
        v = f"k_{uid}"
        return (
            f"{indent}for ({v} in 1:{size_fn}({expr})) {{",
            f"{indent}  idx += 1;",
            f"{indent}  real w_{uid} = 1.0 + ((idx * idx * 3 + idx * 5) % 17) / 32.0;",
            f"{indent}  acc += w_{uid} * get_real({expr}[{v}]) "
            f"+ (w_{uid} + 0.15625) * get_imag({expr}[{v}]);",
            f"{indent}}}",
        )
    if value.name == "matrix":
        r = f"r_{uid}"
        c = f"c_{uid}"
        elem = f"{expr}[{r}, {c}]"
        term = f"({elem} + 0.25 * square({elem}))" if quadratic else elem
        return (
            f"{indent}for ({r} in 1:rows({expr})) {{",
            f"{indent}  for ({c} in 1:cols({expr})) {{",
            f"{indent}    idx += 1;",
            f"{indent}    acc += (1.0 + ((idx * idx * 3 + idx * 5) % 17) / 32.0) * {term};",
            f"{indent}  }}",
            f"{indent}}}",
        )
    if value.name == "complex_matrix":
        r = f"r_{uid}"
        c = f"c_{uid}"
        return (
            f"{indent}for ({r} in 1:rows({expr})) {{",
            f"{indent}  for ({c} in 1:cols({expr})) {{",
            f"{indent}    idx += 1;",
            f"{indent}    real w_{uid} = 1.0 + ((idx * idx * 3 + idx * 5) % 17) / 32.0;",
            f"{indent}    acc += w_{uid} * get_real({expr}[{r}, {c}]) "
            f"+ (w_{uid} + 0.15625) * get_imag({expr}[{r}, {c}]);",
            f"{indent}  }}",
            f"{indent}}}",
        )
    raise ValueError(f"cannot reduce composite {value.canonical()}")


def _generic_reduce_helper(value: StanType) -> Tuple[str, str]:
    name = _helper_name_for(value)
    param = _stan_unsized_type(value)
    body = _emit_generic_reduce_body(value, "x", "    ")
    source = "\n".join((
        f"  real {name}({param} x) {{",
        "    real acc = 0;",
        "    int idx = 0;",
        *body,
        "    return acc;",
        "  }",
    ))
    return name, source


_COL_PROJ_REAL_HELPER = (
    "conformance_reduce_col_proj_real",
    "\n".join((
        "  real conformance_reduce_col_proj_real(matrix V) {",
        "    real acc = 0;",
        "    int idx = 0;",
        "    for (k in 1:cols(V)) {",
        "      real wk = 1.0 + ((k * 3) % 7) / 32.0;",
        "      for (i in 1:rows(V)) {",
        "        for (j in i:rows(V)) {",
        "          idx += 1;",
        "          real w = wk * (1.0 + ((idx * 5) % 11) / 32.0);",
        "          acc += w * (V[i, k] * V[j, k]);",
        "        }",
        "      }",
        "    }",
        "    return acc;",
        "  }",
    )),
)

_COL_PROJ_COMPLEX_HELPER = (
    "conformance_reduce_col_proj_complex",
    "\n".join((
        "  real conformance_reduce_col_proj_complex(complex_matrix V) {",
        "    real acc = 0;",
        "    int idx = 0;",
        "    for (k in 1:cols(V)) {",
        "      real wk = 1.0 + ((k * 3) % 7) / 32.0;",
        "      for (i in 1:rows(V)) {",
        "        idx += 1;",
        "        real wd = wk * (1.0 + ((idx * 5) % 11) / 32.0);",
        "        acc += wd * norm(V[i, k]);",
        "        for (j in (i + 1):rows(V)) {",
        "          idx += 1;",
        "          real w = wk * (1.0 + ((idx * 5) % 11) / 32.0);",
        "          complex p = V[i, k] * conj(V[j, k]);",
        "          acc += w * get_real(p) + (w + 0.15625) * get_imag(p);",
        "        }",
        "      }",
        "    }",
        "    return acc;",
        "  }",
    )),
)

_SCHUR_T_HELPER = (
    "conformance_reduce_schur_t",
    "\n".join((
        "  real conformance_reduce_schur_t(complex_matrix T) {",
        "    real acc = 0;",
        "    int idx = 0;",
        "    for (i in 1:rows(T)) {",
        "      idx += 1;",
        "      real wd = 1.0 + ((idx * 5) % 11) / 32.0;",
        "      acc += wd * get_real(T[i, i]) + (wd + 0.15625) * get_imag(T[i, i]);",
        "      for (j in 1:cols(T)) {",
        "        if (j != i) {",
        "          idx += 1;",
        "          real w = 1.0 + ((idx * 5) % 11) / 32.0;",
        "          acc += w * norm(T[i, j]);",
        "        }",
        "      }",
        "    }",
        "    return acc;",
        "  }",
    )),
)

_QR_HELPER = (
    "conformance_reduce_qr",
    "\n".join((
        "  real conformance_reduce_qr(tuple(matrix, matrix) qr_res) {",
        "    real acc = 0;",
        "    int idx = 0;",
        "    for (k in 1:cols(qr_res.1)) {",
        "      real wk = 1.0 + ((k * 3) % 7) / 32.0;",
        "      for (i in 1:rows(qr_res.1)) {",
        "        for (j in i:rows(qr_res.1)) {",
        "          idx += 1;",
        "          acc += wk * (1.0 + ((idx * 5) % 11) / 32.0) * (qr_res.1[i, k] * qr_res.1[j, k]);",
        "        }",
        "        for (j in 1:cols(qr_res.2)) {",
        "          idx += 1;",
        "          acc += wk * (1.0 + ((idx * 7) % 13) / 32.0) * (qr_res.1[i, k] * qr_res.2[k, j]);",
        "        }",
        "      }",
        "      for (i in 1:cols(qr_res.2)) {",
        "        for (j in i:cols(qr_res.2)) {",
        "          idx += 1;",
        "          acc += wk * (1.0 + ((idx * 5) % 11) / 32.0) * (qr_res.2[k, i] * qr_res.2[k, j]);",
        "        }",
        "      }",
        "    }",
        "    return acc;",
        "  }",
    )),
)


def _reduction_plan(signature: Signature) \
        -> Tuple[Optional[str], Tuple[Tuple[str, str], ...]]:
    """Return (helper_call_name_or_None_for_inline_real, required_helpers)."""
    name = signature.name
    result = signature.result
    if isinstance(result, AtomicType) and result.name == "real":
        return None, ()
    if name in ("eigenvectors", "eigenvectors_sym", "svd_U", "svd_V",
                "complex_schur_decompose_u"):
        if isinstance(result, AtomicType) and result.name == "complex_matrix":
            return _COL_PROJ_COMPLEX_HELPER[0], (_COL_PROJ_COMPLEX_HELPER,)
        if isinstance(result, AtomicType) and result.name == "matrix":
            return _COL_PROJ_REAL_HELPER[0], (_COL_PROJ_REAL_HELPER,)
    if name == "complex_schur_decompose_t":
        return _SCHUR_T_HELPER[0], (_SCHUR_T_HELPER,)
    if name in ("qr", "qr_thin"):
        return _QR_HELPER[0], (_QR_HELPER,)
    if name in ("eigendecompose", "eigendecompose_sym"):
        if isinstance(result, TupleType) and len(result.elements) == 2:
            vec_h_name, vec_h_src = _generic_reduce_helper(result.elements[1])
            is_c = (isinstance(result.elements[0], AtomicType)
                    and result.elements[0].name == "complex_matrix")
            proj = _COL_PROJ_COMPLEX_HELPER if is_c else _COL_PROJ_REAL_HELPER
            h_name = _helper_name_for(result, "eigen")
            h_src = "\n".join((
                f"  real {h_name}({_stan_unsized_type(result)} e) {{",
                f"    return {proj[0]}(e.1) + 1.21875 * {vec_h_name}(e.2);",
                "  }",
            ))
            return h_name, (proj, (vec_h_name, vec_h_src), (h_name, h_src))
    if name == "complex_schur_decompose":
        h_name = _helper_name_for(result, "schur")
        # Include the gauge-invariant coupled contraction U * T * U^H so a sign
        # flip on T[1, 2] or phase desynchronization between U and T is caught.
        h_src = "\n".join((
            f"  real {h_name}({_stan_unsized_type(result)} s) {{",
            "    real coupled = 0;",
            "    int idx = 0;",
            "    for (a in 1:rows(s.1)) {",
            "      for (b in 1:rows(s.1)) {",
            "        complex entry = to_complex(0, 0);",
            "        for (i in 1:cols(s.1)) {",
            "          for (j in 1:cols(s.2)) {",
            "            entry += s.1[a, i] * s.2[i, j] * conj(s.1[b, j]);",
            "          }",
            "        }",
            "        idx += 1;",
            "        real w = 1.0 + ((idx * idx * 3 + idx * 5) % 17) / 32.0;",
            "        coupled += w * get_real(entry) + (w + 0.15625) * get_imag(entry);",
            "      }",
            "    }",
            f"    return {_COL_PROJ_COMPLEX_HELPER[0]}(s.1) "
            f"+ 1.21875 * {_SCHUR_T_HELPER[0]}(s.2) + 0.5 * coupled;",
            "  }",
        ))
        return h_name, (_COL_PROJ_COMPLEX_HELPER, _SCHUR_T_HELPER,
                        (h_name, h_src))
    if name == "svd" and isinstance(result, TupleType) and len(result.elements) == 3:
        s_name, s_src = _generic_reduce_helper(result.elements[1])
        is_c = (isinstance(result.elements[0], AtomicType)
                and result.elements[0].name == "complex_matrix")
        proj = _COL_PROJ_COMPLEX_HELPER if is_c else _COL_PROJ_REAL_HELPER
        h_name = _helper_name_for(result, "svd")
        if is_c:
            cross_lines = (
                "    real cross = 0;",
                "    int idx = 0;",
                "    for (k in 1:rows(s.2)) {",
                "      for (i in 1:rows(s.1)) {",
                "        for (j in 1:rows(s.3)) {",
                "          idx += 1;",
                "          real w = 1.0 + ((idx * 5) % 11) / 32.0;",
                "          complex p = s.1[i, k] * conj(s.3[j, k]);",
                "          cross += w * get_real(p) + (w + 0.15625) * get_imag(p);",
                "        }",
                "      }",
                "    }",
            )
        else:
            cross_lines = (
                "    real cross = 0;",
                "    int idx = 0;",
                "    for (k in 1:rows(s.2)) {",
                "      for (i in 1:rows(s.1)) {",
                "        for (j in 1:rows(s.3)) {",
                "          idx += 1;",
                "          cross += (1.0 + ((idx * 5) % 11) / 32.0) * (s.1[i, k] * s.3[j, k]);",
                "        }",
                "      }",
                "    }",
            )
        h_src = "\n".join((
            f"  real {h_name}({_stan_unsized_type(result)} s) {{",
            *cross_lines,
            f"    return {proj[0]}(s.1) + 1.21875 * {s_name}(s.2) "
            f"+ 1.34375 * {proj[0]}(s.3) + 0.5 * cross;",
            "  }",
        ))
        return h_name, (proj, (s_name, s_src), (h_name, h_src))
    helper = _generic_reduce_helper(result)
    return helper[0], (helper,)


def _count_int_leaves(value: StanType, dimensions: Sequence[int],
                      axis: int = 0) -> int:
    if isinstance(value, ArrayType):
        return (_product(dimensions[axis:axis + value.rank])
                * _count_int_leaves(value.element, dimensions,
                                    axis + value.rank))
    if isinstance(value, TupleType):
        return sum(_count_int_leaves(el, dimensions, axis)
                   for el in value.elements)
    if isinstance(value, AtomicType) and value.name == "int":
        return 1
    return 0


def _composite_int_args(signature: Signature,
                        dimensions: Sequence[int]) -> Tuple[int, ...]:
    n_ints = sum(_count_int_leaves(arg, dimensions)
                 for arg in signature.arguments)
    if n_ints == 0:
        return ()
    name = signature.name
    if name == "block" and n_ints == 4:
        return (1, 1, dimensions[0], dimensions[1])
    if name in ("col", "row") and n_ints == 1:
        return (1,)
    if name == "sub_col" and n_ints == 3:
        return (1, 1, dimensions[0])
    if name == "sub_row" and n_ints == 3:
        return (1, 1, dimensions[1])
    if name in ("head", "tail") and n_ints == 1:
        return (dimensions[0],)
    if name == "segment" and n_ints == 2:
        return (1, dimensions[0])
    if name in ("rep_vector", "rep_row_vector") and n_ints == 1:
        return (2,)
    if name == "rep_matrix":
        return (2,) * n_ints
    if name == "rep_array":
        return (2,) + (1,) * (n_ints - 1)
    if name == "to_matrix":
        if n_ints == 2:
            return (2, 2)
        if n_ints == 3:
            return (2, 2, 1)
    return (2,) * n_ints


def _composite_literal(value: StanType, next_int: Callable[[], int],
                       next_real: Callable[[], str],
                       next_complex: Callable[[], str],
                       dimensions: Sequence[int], axis: int = 0) -> str:
    if isinstance(value, ArrayType):
        array_dimensions = dimensions[axis:axis + value.rank]

        def array_at(dimension: int) -> str:
            if dimension == len(array_dimensions):
                return _composite_literal(value.element, next_int, next_real,
                                          next_complex, dimensions,
                                          axis + value.rank)
            members = (array_at(dimension + 1)
                       for _ in range(array_dimensions[dimension]))
            return "{" + ", ".join(members) + "}"

        return array_at(0)
    if isinstance(value, TupleType):
        members = (_composite_literal(el, next_int, next_real, next_complex,
                                      dimensions, axis)
                   for el in value.elements)
        return "(" + ", ".join(members) + ")"
    if not isinstance(value, AtomicType):
        raise ValueError(f"cannot initialize composite {value.canonical()}")
    if value.name == "int":
        return str(next_int())
    if value.name == "real":
        return next_real()
    if value.name == "complex":
        return next_complex()
    if value.name == "vector":
        return "[" + ", ".join(
            next_real() for _ in range(dimensions[axis])) + "]'"
    if value.name == "row_vector":
        return "[" + ", ".join(
            next_real() for _ in range(dimensions[axis])) + "]"
    if value.name == "matrix":
        rows = ("[" + ", ".join(
            next_real() for _ in range(dimensions[axis + 1])) + "]"
                for _ in range(dimensions[axis]))
        return "[" + ", ".join(rows) + "]"
    if value.name == "complex_vector":
        return "[" + ", ".join(
            next_complex() for _ in range(dimensions[axis])) + "]'"
    if value.name == "complex_row_vector":
        return "[" + ", ".join(
            next_complex() for _ in range(dimensions[axis])) + "]"
    if value.name == "complex_matrix":
        rows = ("[" + ", ".join(
            next_complex() for _ in range(dimensions[axis + 1])) + "]"
                for _ in range(dimensions[axis]))
        return "[" + ", ".join(rows) + "]"
    raise ValueError(f"cannot initialize composite {value.canonical()}")


@dataclasses.dataclass(frozen=True)
class CompositeCaseSpec:
    """Type-directed case for complex and/or tuple signatures."""

    signature: Signature
    dimensions: Tuple[int, ...]
    domain_profile: str
    perturbation: float = COMPLEX_PERTURBATION

    @property
    def case_id(self) -> str:
        return self.signature.case_id

    @property
    def inventory_id(self) -> str:
        return self.signature.canonical_id

    @property
    def _is_sym_real(self) -> bool:
        return (self.signature.name in SYMMETRIC_MATRIX_NAMES
                and len(self.signature.arguments) == 1
                and isinstance(self.signature.arguments[0], AtomicType)
                and self.signature.arguments[0].name == "matrix")

    @property
    def _is_hermitian_complex(self) -> bool:
        return (self.signature.name in SYMMETRIC_MATRIX_NAMES
                and len(self.signature.arguments) == 1
                and isinstance(self.signature.arguments[0], AtomicType)
                and self.signature.arguments[0].name == "complex_matrix")

    @property
    def parameter_count(self) -> int:
        if self._is_sym_real or self._is_hermitian_complex:
            return 3
        return sum(_composite_arg_lane_count(arg, self.dimensions)
                   for arg in self.signature.arguments)

    @property
    def expected_zero_lanes(self) -> Tuple[int, ...]:
        name = self.signature.name
        if name == "get_real":
            return tuple(range(1, self.parameter_count, 2))
        if name == "get_imag":
            return tuple(range(0, self.parameter_count, 2))
        if name in ("diagonal", "trace") and self.dimensions == (2, 2):
            if self.signature.contains_complex:
                return (2, 3, 4, 5)
            return (1, 2)
        if name == "symmetrize_from_lower_tri" and self.dimensions == (2, 2):
            if self.signature.contains_complex:
                return (2, 3)
            return (1,)
        if name in ("col", "sub_col") and self.dimensions == (2, 2):
            if self.signature.contains_complex:
                return (2, 3, 6, 7)
            return (1, 3)
        if name in ("row", "sub_row") and self.dimensions == (2, 2):
            if self.signature.contains_complex:
                return (4, 5, 6, 7)
            return (2, 3)
        return ()

    def helper_definitions(self) -> Tuple[Tuple[str, str], ...]:
        _, helpers = _reduction_plan(self.signature)
        return helpers

    def render_body(self, offset: int, weight: float) -> Tuple[str, ...]:
        declarations = []
        arguments = []
        theta_lane = 0
        int_values = _composite_int_args(self.signature, self.dimensions)
        int_index = 0

        def next_int() -> int:
            nonlocal int_index
            value = int_values[int_index]
            int_index += 1
            return value

        if self._is_sym_real:
            d1 = f"(1.5 + {self.perturbation:.17g} * theta[{offset + 1}])"
            off = f"(0.45 + {self.perturbation:.17g} * theta[{offset + 2}])"
            d2 = f"(3.2 + {self.perturbation:.17g} * theta[{offset + 3}])"
            declarations.append(
                f"matrix[2, 2] conformance_arg_1 = [[{d1}, {off}], [{off}, {d2}]];")
            arguments.append("conformance_arg_1")
            theta_lane = 3
        elif self._is_hermitian_complex:
            # Stan Math checks `m[i, j] == m[j, i]` (not conjugate) before
            # invoking SelfAdjointEigenSolver, so a real-symmetric matrix in
            # complex_matrix satisfies both symmetry and Hermitian invariants.
            d1 = f"(1.5 + {self.perturbation:.17g} * theta[{offset + 1}])"
            off = f"(0.45 + {self.perturbation:.17g} * theta[{offset + 2}])"
            d2 = f"(3.2 + {self.perturbation:.17g} * theta[{offset + 3}])"
            declarations.append(
                "complex_matrix[2, 2] conformance_arg_1 = "
                f"[[to_complex({d1}, 0), to_complex({off}, 0)], "
                f"[to_complex({off}, 0), to_complex({d2}, 0)]];")
            arguments.append("conformance_arg_1")
            theta_lane = 3
        else:
            well_cond = self.signature.name in WELL_CONDITIONED_MATRIX_NAMES
            for index, argument in enumerate(self.signature.arguments):
                base_re = COMPLEX_REAL_CENTERS[index % len(COMPLEX_REAL_CENTERS)]
                base_im = COMPLEX_IMAG_CENTERS[index % len(COMPLEX_IMAG_CENTERS)]
                real_lanes = _composite_arg_lane_count(argument, self.dimensions)
                elem_idx = 0
                use_wc_real = (well_cond and isinstance(argument, AtomicType)
                               and argument.name == "matrix"
                               and self.dimensions == (2, 2))
                use_wc_cplx = (well_cond and isinstance(argument, AtomicType)
                               and argument.name == "complex_matrix"
                               and self.dimensions == (2, 2))

                def next_real() -> str:
                    nonlocal theta_lane, elem_idx
                    if use_wc_real:
                        center = WELL_CONDITIONED_REAL_2X2[elem_idx % 4]
                    else:
                        off = (ELEMENT_OFFSETS[elem_idx % len(ELEMENT_OFFSETS)]
                               if real_lanes > 1 else 0.0)
                        center = base_re + off
                    elem_idx += 1
                    expr = (f"({center:.17g} + {self.perturbation:.17g} "
                            f"* theta[{offset + theta_lane + 1}])")
                    theta_lane += 1
                    return expr

                def next_complex() -> str:
                    nonlocal theta_lane, elem_idx
                    if use_wc_cplx:
                        re_c, im_c = WELL_CONDITIONED_COMPLEX_2X2[elem_idx % 4]
                    else:
                        re_off = (ELEMENT_OFFSETS[elem_idx % len(ELEMENT_OFFSETS)]
                                  if real_lanes > 2 else 0.0)
                        im_off = (IMAG_ELEMENT_OFFSETS[
                                      elem_idx % len(IMAG_ELEMENT_OFFSETS)]
                                  if real_lanes > 2 else 0.0)
                        re_c = base_re + re_off
                        im_c = base_im + im_off
                    elem_idx += 1
                    re_expr = (f"({re_c:.17g} + {self.perturbation:.17g} "
                               f"* theta[{offset + theta_lane + 1}])")
                    im_expr = (f"({im_c:.17g} + {self.perturbation:.17g} "
                               f"* theta[{offset + theta_lane + 2}])")
                    theta_lane += 2
                    return f"to_complex({re_expr}, {im_expr})"

                literal = _composite_literal(argument, next_int, next_real,
                                             next_complex, self.dimensions)
                if isinstance(argument, AtomicType) and argument.name == "int":
                    arguments.append(literal)
                else:
                    arg_name = f"conformance_arg_{index + 1}"
                    declarations.append(
                        f"{_composite_type_decl(argument, arg_name, self.dimensions)} "
                        f"= {literal};")
                    arguments.append(arg_name)

        if theta_lane != self.parameter_count:
            raise ValueError(f"{self.inventory_id}: composite lane mismatch")
        call = f"{self.signature.name}({', '.join(arguments)})"
        helper_name, _ = _reduction_plan(self.signature)
        if helper_name is None:
            declarations.append(f"contribution += {weight:.17g} * {call};")
        else:
            declarations.append(
                f"contribution += {weight:.17g} * {helper_name}({call});")
        return tuple(declarations)


GeneratedSpec = Union[ScalarCaseSpec, VectorizedCaseSpec, CompositeCaseSpec,
                      StructuredCaseSpec]


@dataclasses.dataclass(frozen=True)
class GeneratedCase:
    spec: GeneratedSpec
    active_case: int
    parameter_offset: int
    parameter_count: int
    weight: float
    points: Tuple[Tuple[float, ...], ...]

    @property
    def case_id(self) -> str:
        return self.spec.case_id

    @property
    def inventory_id(self) -> str:
        return self.spec.inventory_id

    def active_slice(self, values: Sequence[float]) -> Tuple[float, ...]:
        start = self.parameter_offset
        return tuple(values[start:start + self.parameter_count])


@dataclasses.dataclass(frozen=True)
class GeneratedShard:
    shard_index: int
    cases: Tuple[GeneratedCase, ...]
    source: str
    parameter_count: int
    source_sha256: str

    @property
    def id(self) -> str:
        return f"scalar-{self.shard_index:04d}-{self.source_sha256[:16]}"

    @property
    def case_ids(self) -> Tuple[str, ...]:
        return tuple(case.case_id for case in self.cases)

    def metadata(self) -> Dict[str, object]:
        return {
            "id": self.id,
            "source_sha256": self.source_sha256,
            "parameter_count": self.parameter_count,
            "case_ids": list(self.case_ids),
        }

    def result_metadata(self) -> Dict[str, object]:
        """Compact shard identity repeated on each result row."""
        return {
            "id": self.id,
            "source_sha256": self.source_sha256,
            "parameter_count": self.parameter_count,
            "case_count": len(self.cases),
        }


def scalar_case_for(signature: Signature) -> Optional[ScalarCaseSpec]:
    """Generate ordinary and support-profiled probability scalar cases.

    Probability functions use domain metadata rather than generic centers.
    Containers route to the later recursive generator.  This function never
    inspects stanli support tables.
    """
    if signature.structural_inapplicability() is not None:
        return None
    if semantic_inapplicability(signature) is not None:
        return None
    if signature.is_rng:
        return None
    if not isinstance(signature.result, AtomicType) \
            or signature.result.name != "real":
        return None
    if not signature.arguments:
        return None
    if any(not isinstance(argument, AtomicType)
           or argument.name not in ("real", "int")
           for argument in signature.arguments):
        return None
    if not any(argument.name == "real" for argument in signature.arguments):
        return None
    if signature.is_probability and probability_values(signature) is None:
        return None
    (centers, domain_profile, perturbation, data_positions,
     expected_zero_lanes) = scalar_values(signature)
    return ScalarCaseSpec(signature, centers, domain_profile, perturbation,
                          data_positions, expected_zero_lanes)


def scalar_inventory(inventory: Inventory) -> Tuple[ScalarCaseSpec, ...]:
    cases = [case for signature in inventory.signatures
             for case in [scalar_case_for(signature)] if case is not None]
    return tuple(sorted(cases, key=lambda case: case.inventory_id))


def vectorized_case_for(signature: Signature,
                        scalar_signatures: Dict[str, Signature]) \
        -> Optional[VectorizedCaseSpec]:
    """Generate recursive array/container overloads with a scalar analogue."""
    if (signature.structural_inapplicability() is not None
            or semantic_inapplicability(signature) is not None
            or signature.is_rng or not signature.arguments):
        return None
    collapsed_arguments = tuple(_collapsed_atom(argument)
                                for argument in signature.arguments)
    if any(argument is None for argument in collapsed_arguments):
        return None
    if _collapsed_atom(signature.result) != "real":
        return None
    if (all(isinstance(argument, AtomicType)
            and argument.name in ("int", "real")
            for argument in signature.arguments)
            and isinstance(signature.result, AtomicType)
            and signature.result.name == "real"):
        return None
    scalar_id = (f"{signature.name}({','.join(collapsed_arguments)})"
                 "=>real")
    scalar_signature = scalar_signatures.get(scalar_id)
    if scalar_signature is None:
        return None
    scalar = scalar_case_for(scalar_signature)
    if scalar is None:
        return None
    return VectorizedCaseSpec(signature, scalar)


def composite_case_for(signature: Signature) -> Optional[CompositeCaseSpec]:
    """Generate type-directed cases for complex and/or tuple signatures."""
    if (signature.structural_inapplicability() is not None
            or semantic_inapplicability(signature) is not None
            or signature.is_rng or not signature.arguments):
        return None
    has_tuple = (signature.result.contains_kind("tuple")
                 or any(arg.contains_kind("tuple")
                        for arg in signature.arguments))
    if not signature.contains_complex and not has_tuple:
        return None
    if not _is_composite_type(signature.result):
        return None
    if any(not _is_composite_type(arg) for arg in signature.arguments):
        return None
    dimensions = _composite_dimensions(signature)
    if signature.contains_complex and has_tuple:
        profile = "complex-tuple"
    elif has_tuple:
        profile = "tuple"
    else:
        profile = "complex"
    spec = CompositeCaseSpec(signature, dimensions, profile)
    if spec.parameter_count <= 0:
        return None
    return spec


def generated_inventory(inventory: Inventory) -> Tuple[GeneratedSpec, ...]:
    scalar_by_id = {signature.canonical_id: signature
                    for signature in inventory.signatures}
    cases: list[GeneratedSpec] = list(scalar_inventory(inventory))
    cases.extend(
        case for signature in inventory.signatures
        for case in [vectorized_case_for(signature, scalar_by_id)]
        if case is not None)
    cases.extend(
        case for signature in inventory.signatures
        for case in [composite_case_for(signature)]
        if case is not None)
    claimed = {case.inventory_id for case in cases}
    cases.extend(
        case for signature in inventory.signatures
        if signature.canonical_id not in claimed
        for case in [structured_case_for(signature)]
        if case is not None)
    ids = [case.inventory_id for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("type-directed generators produced duplicate cases")
    return tuple(sorted(cases, key=lambda case: case.inventory_id))


def _point(width: int, offset: int, lanes: int,
           pattern: Sequence[float]) -> Tuple[float, ...]:
    point = [0.0] * width
    for lane in range(lanes):
        point[offset + lane] = pattern[lane % len(pattern)] if pattern else 0.0
    return tuple(point)


def _case_points(spec: GeneratedSpec, width: int, offset: int) \
        -> Tuple[Tuple[float, ...], ...]:
    patterns = (spec.point_patterns()
                if isinstance(spec, (VectorizedCaseSpec, StructuredCaseSpec))
                else None)
    return tuple(_point(width, offset, spec.parameter_count, pattern)
                 for pattern in (patterns or POINT_LANES))


def _source(specs: Sequence[GeneratedSpec], offsets: Sequence[int],
            weights: Sequence[float], parameter_count: int) -> str:
    helpers: Dict[str, str] = {}
    helper_order: list[str] = []
    branches = []
    for index, (spec, offset, weight) in enumerate(
            zip(specs, offsets, weights), 1):
        if isinstance(spec, (CompositeCaseSpec, StructuredCaseSpec)):
            for h_name, h_src in spec.helper_definitions():
                if h_name not in helpers:
                    helpers[h_name] = h_src
                    helper_order.append(h_name)
        prefix = "if" if index == 1 else "else if"
        branches.extend([
            f"  {prefix} (active_case == {index}) {{",
            f"    // {spec.case_id}",
        ])
        branches.extend(f"    {line}"
                        for line in spec.render_body(offset, weight))
        branches.append("  }")
    helper_block = (
        "\n".join(helpers[h_name] for h_name in helper_order) + "\n"
        if helper_order else ""
    )
    return (
        "// Generated by harnesses/conformance/generate.py; do not edit.\n"
        "functions {\n"
        + helper_block
        + "  real conformance_generated_jacobian(int active_case, vector theta) {\n"
        "    real contribution = 0;\n"
        + "\n".join("  " + line for line in branches) + "\n"
        "    return contribution;\n"
        "  }\n"
        "}\n"
        "data {\n"
        f"  int<lower=1, upper={len(specs)}> active_case;\n"
        "}\n"
        "parameters {\n"
        f"  vector[{parameter_count}] theta;\n"
        "}\n"
        "transformed parameters {\n"
        "  real conformance_contribution =\n"
        "    conformance_generated_jacobian(active_case, theta);\n"
        "}\n"
        "model {\n"
        "  target += conformance_contribution;\n"
        "}\n"
    )


def make_subshard_source(cases: Sequence[GeneratedCase],
                         parameter_count: int) -> str:
    """Render a stanli retry shard while preserving reference lane offsets."""
    if not cases:
        raise ValueError("cannot render an empty retry shard")
    return _source(
        tuple(case.spec for case in cases),
        tuple(case.parameter_offset for case in cases),
        tuple(case.weight for case in cases), parameter_count)


def make_scalar_shards(specs: Sequence[GeneratedSpec], shard_size: int = 128) \
        -> Tuple[GeneratedShard, ...]:
    if shard_size < 1:
        raise ValueError("generated shard size must be positive")
    all_ids = [case.case_id for case in specs]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("scalar generator received duplicate case IDs")
    # Partition legacy (scalar/vectorized/composite) and structured specs into
    # disjoint shard sequences so adding structured coverage never perturbs any
    # existing verified shard's boundaries, offsets, or content hash.
    legacy = tuple(sorted(
        (case for case in specs if not isinstance(case, StructuredCaseSpec)),
        key=lambda case: case.inventory_id))
    structured = tuple(sorted(
        (case for case in specs if isinstance(case, StructuredCaseSpec)),
        key=lambda case: case.inventory_id))
    chunks = [
        group[start:start + shard_size]
        for group in (legacy, structured)
        for start in range(0, len(group), shard_size)
    ]
    shards = []
    for shard_index, chunk in enumerate(chunks):
        offsets = []
        parameter_count = 0
        for spec in chunk:
            offsets.append(parameter_count)
            parameter_count += spec.parameter_count
        # Unequal, exactly representable dyadic weights avoid a repeated
        # reduction pattern while keeping last-bit comparison meaningful.
        weights = tuple(1.0 + ((index * 7) % 13) / 32.0
                        for index in range(1, len(chunk) + 1))
        source = _source(chunk, offsets, weights, parameter_count)
        generated = []
        for active_case, (spec, offset, weight) in enumerate(
                zip(chunk, offsets, weights), 1):
            points = _case_points(spec, parameter_count, offset)
            generated.append(GeneratedCase(spec, active_case, offset,
                                           spec.parameter_count, weight, points))
        digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
        shards.append(GeneratedShard(shard_index, tuple(generated), source,
                                     parameter_count, digest))
    return tuple(shards)
