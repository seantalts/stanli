#!/usr/bin/env python3
"""Write tests/fixtures/stdlib_matrix_densities.stan, its default data, and
tests/fixtures/stdlib_matrix_overloads_<density>.stan and
stdlib_matrix_ported.stan with theirs.

    python3 tests/gen_stdlib_matrix_fixture.py [--check]

The fixture calls one matrix-argument density per dataset, chosen by the
data: `family` (an index into FAMILIES), `mask` (bit k: argument k + 1 is a
parameter, otherwise data) and `propto` (_lupdf rather than _lpdf).
Argument slot k comes in each type as data and as a parameter, sized by the
data, so test_stdlib_matrix can put any value of any shape in any slot. The
branches fold away when the model is lowered with the data.

stdlib_matrix_overloads_<density>.stan take the same data and call the
other overloads of multi_student_t, multi_student_t_cholesky,
multi_normal_prec, multi_normal and multi_normal_cholesky (OVERLOADS), one
family for each pair of types of y and mu other than (vector, vector),
numbered after FAMILIES. An array argument comes from a matrix slot, one
vector per column; a row vector comes from a vector slot. Each density has
a file of its own because test_stdlib_matrix lowers the whole file for
every case, and the time that lowering takes grows with the number of
branches: in one file for all five, the overload cases took four times as
long as those of the densities above. The default data of each picks its
(vector | row_vector) overload with only y a parameter.

stdlib_matrix_ported.stan does the same for PORTED_FAMILIES: categorical,
the ordered densities and dirichlet, numbered after BASE_FAMILIES. They
take arrays of vectors, and the cols_of calls that build those would
double the size of the densities file, which every test case lowers. Its
default data picks categorical_logit with only beta a parameter.

The default data (the .json beside it, which the interpreter oracle and
the corpus tools read) picks multi_gp_cholesky with only y a parameter, so
that every parameter value is in the support.
"""
import json
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
OUT = REPO / "tests" / "fixtures" / "stdlib_matrix_densities.stan"
DATA = OUT.with_suffix(".json")
PORTED_OUT = OUT.with_name("stdlib_matrix_ported.stan")
PORTED_DATA = PORTED_OUT.with_suffix(".json")


def overloads_out(name):
    return OUT.with_name(f"stdlib_matrix_overloads_{name}.stan")

# name, argument types (M matrix, V vector, R real, A int array, W row
# vector, Y array of vectors, Z array of row vectors). test_stdlib_matrix.cpp numbers the families in this order.
BASE_FAMILIES = [
    ("wishart", "MRM"),
    ("inv_wishart", "MRM"),
    ("wishart_cholesky", "MRM"),
    ("inv_wishart_cholesky", "MRM"),
    ("lkj_corr", "MR"),
    ("lkj_corr_cholesky", "MR"),
    ("multi_gp", "MMV"),
    ("multi_gp_cholesky", "MMV"),
    ("multi_student_t", "VRVM"),
    ("multi_student_t_cholesky", "VRVM"),
    ("lkj_cov", "MVVR"),
    ("multi_normal_prec", "VVM"),
    ("multinomial", "AV"),
    ("multinomial_logit", "AV"),
    ("dirichlet_multinomial", "AV"),
    ("multi_normal", "VVM"),
    ("multi_normal_cholesky", "VVM"),
]
# The densities that run as stdlib Stan only for some argument types, in
# stdlib_matrix_ported.stan, numbered after BASE_FAMILIES.
PORTED_FAMILIES = [
    ("categorical", "AV"),
    ("categorical_logit", "AV"),
    ("ordered_logistic", "AVY"),
    ("ordered_probit", "AVY"),
    ("ordered_probit", "ARY"),
    ("dirichlet", "VV"),
    ("dirichlet", "YY"),
    ("dirichlet", "YV"),
    ("dirichlet", "VY"),
    ("dirichlet", "ZW"),
]
FAMILIES = BASE_FAMILIES + PORTED_FAMILIES
# The other overloads, in this order: for each family, y's type, then mu's,
# over MV_TYPES, skipping (V, V). V vector, W row vector, Y array of
# vectors, Z array of row vectors. test_stdlib_matrix.cpp's
# overload_family() numbers them the same way.
OVERLOADS = ["multi_student_t", "multi_student_t_cholesky", "multi_normal_prec",
             "multi_normal", "multi_normal_cholesky"]
MV_TYPES = "VWYZ"


def overload_families():
    out = []
    for name in OVERLOADS:
        types = dict(FAMILIES)[name]
        at = types.index("V", 1)
        for ty in MV_TYPES:
            for tmu in MV_TYPES:
                if (ty, tmu) != ("V", "V"):
                    out.append((name, ty + types[1:at] + tmu + types[at + 1:]))
    return out


SLOTS = 4
# The slot that holds each argument type, and how a call reads it.
NAME = {"M": "m", "V": "v", "R": "r", "A": "a", "W": "v", "Y": "m", "Z": "m"}
WRAP = {"W": "{}'", "Y": "cols_of({})", "Z": "rows_of({})"}
FUNCTIONS = [
    "functions {",
    "  array[] vector cols_of(matrix m) {",
    "    array[cols(m)] vector[rows(m)] out;",
    "    for (j in 1:cols(m)) out[j] = col(m, j);",
    "    return out;",
    "  }",
    "  array[] row_vector rows_of(matrix m) {",
    "    array[cols(m)] row_vector[rows(m)] out;",
    "    for (j in 1:cols(m)) out[j] = col(m, j)';",
    "    return out;",
    "  }",
    "}",
]


def masks(types, n_bits):
    """The masks that a family gets. An overload with a row vector (W or Z)
    only transposes it and calls another overload, so it gets the masks with
    at most one parameter and the one with all of them, which keeps this
    fixture small enough to lower once per test case."""
    if not any(t in "WZ" for t in types):
        return range(1 << n_bits)
    return [m for m in range(1 << n_bits)
            if m & (m - 1) == 0 or m == (1 << n_bits) - 1]


def text(families, first_family, functions):
    out = ["// Generated by tests/gen_stdlib_matrix_fixture.py; do not edit.",
           "// One matrix-argument density per dataset (test_stdlib_matrix).",
           *functions,
           "data {", "  int family;", "  int mask;", "  int propto;"]
    for k in range(1, SLOTS + 1):
        out.append(f"  int R{k};")
        out.append(f"  int C{k};")
        out.append(f"  int N{k};")
    out.append("  int A1;")
    out.append("  array[A1] int a1_d;")
    for k in range(1, SLOTS + 1):
        out.append(f"  matrix[R{k}, C{k}] m{k}_d;")
        out.append(f"  vector[N{k}] v{k}_d;")
        out.append(f"  real r{k}_d;")
    out.append("}")
    out.append("parameters {")
    for k in range(1, SLOTS + 1):
        out.append(f"  matrix[R{k}, C{k}] m{k}_p;")
        out.append(f"  vector[N{k}] v{k}_p;")
        out.append(f"  real r{k}_p;")
    out.append("}")
    out.append("model {")
    first = True
    for f, (name, types) in enumerate(families, start=first_family):
        is_pmf = types[0] == "A"
        suf = ("lupmf", "lpmf") if is_pmf else ("lupdf", "lpdf")
        n_bits = len(types) - (1 if is_pmf else 0)
        for mask in masks(types, n_bits):
            for propto in (0, 1):
                args = []
                bit = 0
                for k, t in enumerate(types):
                    if t == "A":
                        args.append(f"a{k + 1}_d")
                    else:
                        v = NAME[t] + str(k + 1) + ("_p" if mask >> bit & 1
                                                    else "_d")
                        args.append(WRAP.get(t, "{}").format(v))
                        bit += 1
                call = (f"{name}_{suf[0] if propto else suf[1]}"
                        f"({args[0]} | {', '.join(args[1:])})")
                kw = "if" if first else "else if"
                first = False
                out.append(f"  {kw} (family == {f} && mask == {mask} && "
                           f"propto == {propto})")
                out.append(f"    target += {call};")
    out.append("}")
    return "\n".join(out) + "\n"


def data():
    d = slot_data(8, {1: (2, 3, 0), 2: (3, 3, 0), 3: (0, 0, 2)})
    # A Cholesky factor and positive scales.
    d["m2_d"] = [[1.3, 0.0, 0.0], [0.2, 1.1, 0.0], [-0.4, 0.3, 0.9]]
    d["v3_d"] = [0.7, 1.6]
    return json.dumps(d, indent=1) + "\n"


def ported_data():
    # categorical_logit with only beta a parameter: any beta is in support.
    family = len(BASE_FAMILIES) + 1 + PORTED_FAMILIES.index(
        ("categorical_logit", "AV"))
    d = slot_data(family, {2: (0, 0, 3)})
    d["A1"] = 2
    d["a1_d"] = [1, 3]
    return json.dumps(d, indent=1) + "\n"


def overloads_data(name):
    """y a vector and mu a row vector, of size 2, with only y a parameter."""
    types = dict(FAMILIES)[name]
    at = types.index("V", 1)
    family = len(FAMILIES) + 1 + overload_families().index(
        (name, "V" + types[1:at] + "W" + types[at + 1:]))
    shapes = {1: (0, 0, 2), at + 1: (0, 0, 2), len(types): (2, 2, 0)}
    d = slot_data(family, shapes)
    d[f"v{at + 1}_d"] = [0.3, -0.2]
    cholesky = name.endswith("_cholesky")
    d[f"m{len(types)}_d"] = ([[1.2, 0.0], [0.3, 0.9]] if cholesky
                             else [[1.5, 0.4], [0.4, 0.9]])
    if at == 2:  # multi_student_t: nu
        d["r2_d"] = 4.5
    return json.dumps(d, indent=1) + "\n"


def slot_data(family, shapes):
    """Data for `family` with only y a parameter, slots sized by `shapes`
    (slot: rows, columns, vector length) and filled with zeros."""
    d = {"family": family, "mask": 1, "propto": 0, "A1": 0, "a1_d": []}
    for k in range(1, SLOTS + 1):
        r, c, n = shapes.get(k, (0, 0, 0))
        d.update({f"R{k}": r, f"C{k}": c, f"N{k}": n})
    for k in range(1, SLOTS + 1):
        r, c, n = shapes.get(k, (0, 0, 0))
        d[f"m{k}_d"] = [[0.0] * c for _ in range(r)]
        d[f"v{k}_d"] = [0.0] * n
        d[f"r{k}_d"] = 0.0
    return d


def main():
    files = {OUT: text(BASE_FAMILIES, 1, []), DATA: data(),
             PORTED_OUT: text(PORTED_FAMILIES, len(BASE_FAMILIES) + 1,
                              FUNCTIONS),
             PORTED_DATA: ported_data()}
    families = overload_families()
    for name in OVERLOADS:
        first = next(i for i, f in enumerate(families) if f[0] == name)
        mine = [f for f in families if f[0] == name]
        stan = overloads_out(name)
        files[stan] = text(mine, len(FAMILIES) + 1 + first, FUNCTIONS)
        files[stan.with_suffix(".json")] = overloads_data(name)
    if "--check" in sys.argv[1:]:
        return 0 if all(p.is_file() and p.read_text() == t
                        for p, t in files.items()) else 1
    for p, t in files.items():
        p.write_text(t)
    return 0


if __name__ == "__main__":
    sys.exit(main())
