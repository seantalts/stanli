#!/usr/bin/env python3
"""Scale the data of a Stan model along one size variable.

The model source stays the same; only the data JSON changes. Growing rows
or columns either tiles them cyclically (mode "tile"), which makes exact
duplicate rows, or resamples them with replacement and adds small seeded
noise to real values so that the new rows are distinct (mode "resample").
Integer and index values are resampled as they are. Groups are scaled by
replicating every group together with the rows that point into it, with
the same noise on the real values of each copy in resample mode. Shrinking
truncates. Anything this cannot keep consistent is refused with a reason.

  scale_data.py MODEL.stan DATA.json --list
  scale_data.py MODEL.stan DATA.json --set N=1000 [--set J=64] [--mode tile] --out OUT.json
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
import random
import re
import statistics
import sys

try:
    from stan_source import (
        BASETYPES,
        IDENT,
        MATRIX_TYPES,
        SQUARE_TYPES,
        VECTOR_TYPES,
        Decl,
        blocks,
        find_closing as _close,
        parse_data_block,
        parse_decl,
        parse_dims_elsewhere,
        split_angle as _angle,
        split_brackets as _brackets,
        split_top as _split,
        strip_comments,
        type_axes as _type_axes,
    )
except ImportError:
    from .stan_source import (
        BASETYPES,
        IDENT,
        MATRIX_TYPES,
        SQUARE_TYPES,
        VECTOR_TYPES,
        Decl,
        blocks,
        find_closing as _close,
        parse_data_block,
        parse_decl,
        parse_dims_elsewhere,
        split_angle as _angle,
        split_brackets as _brackets,
        split_top as _split,
        strip_comments,
        type_axes as _type_axes,
    )

# Tiling these along their own dimensions breaks the constraint.
CONSTRAINED = {"simplex", "unit_vector", "sum_to_zero_vector", "ordered",
               "positive_ordered", "sum_to_zero_matrix",
               "column_stochastic_matrix", "row_stochastic_matrix",
               "cholesky_factor_cov"} | SQUARE_TYPES
MODES = ("tile", "resample")
# Noise on a resampled real value, as a fraction of the spread of its column.
NOISE = 0.01
REAL_TYPES = {"real", "vector", "row_vector", "matrix"}
KIND_ORDER = {"groups": 0, "rows": 1, "columns": 2}


class Refused(Exception):
    @property
    def reason(self):
        return self.args[0]


@dataclass
class SizeVar:
    name: str
    kind: str | None
    value: int | None
    lower: int | None
    upper: int | None
    inferred: bool = False
    refused: str | None = None


def _idents(expr):
    return set(re.findall(IDENT, expr or ""))


def _flat(value):
    if isinstance(value, list):
        for x in value:
            yield from _flat(x)
    else:
        yield value


def _lengths(value, depth):
    if depth == 0:
        return [len(value)] if isinstance(value, list) else [None]
    if not isinstance(value, list):
        return [None]
    return [n for x in value for n in _lengths(x, depth - 1)]


def _at_depth(value, depth, fn):
    if depth == 0:
        return fn(value)
    return [_at_depth(x, depth - 1, fn) for x in value]


def _shift(value, by):
    if isinstance(value, list):
        return [_shift(x, by) for x in value]
    return value + by


def _int_bound(expr):
    if expr is None:
        return None
    if re.fullmatch(r"-?\d+", expr):
        return int(expr)
    raise Refused(f"non-numeric bound: {expr}")


class Analysis:
    """Everything about the model and its original data that scaling needs."""

    def __init__(self, stan_text, data):
        self.decls = {d.name: d for d in parse_data_block(stan_text)}
        self.data = data
        self.text = strip_comments(stan_text)
        self.elsewhere = parse_dims_elsewhere(stan_text)
        elsewhere = set().union(*map(_idents, self.elsewhere))
        self.scalars = [n for n, d in self.decls.items()
                        if d.basetype == "int" and not d.axes
                        and not d.unsupported]
        self.index = {}
        self.inferred = set()
        for d in self.decls.values():
            if (d.basetype == "int" and d.array_dims and d.upper in
                    self.scalars):
                self.index[d.name] = d.upper
        used = set()
        for d in self.decls.values():
            for a in d.axes:
                used |= _idents(a)
        self.candidates = [n for n in self.scalars
                           if n in used or n in elsewhere
                           or n in self.index.values()]
        self._infer()
        self.vars = {n: self._size_var(n) for n in self.candidates}

    def value(self, name):
        v = self.data.get(name)
        return v if isinstance(v, int) and not isinstance(v, bool) else None

    def _infer(self):
        for d in self.decls.values():
            if (d.basetype != "int" or not d.array_dims or d.unsupported
                    or d.upper is not None or d.lower != "1"
                    or d.name not in self.data):
                continue
            values = list(_flat(self.data[d.name]))
            if not values:
                continue
            own = set().union(*map(_idents, d.axes))
            hits = [c for c in self.candidates if c not in own
                    and self.value(c) == max(values)]
            if len(hits) == 1:
                self.index[d.name] = hits[0]
                self.inferred.add(d.name)

    def zero_sized(self, d, data):
        """Stan JSON may write a container with a zero dimension as [].
        A dimension given by an expression may be that zero."""
        return data.get(d.name) == [] and any(
            a == "0" or (a in self.scalars and data.get(a) == 0)
            or not re.fullmatch(rf"\d+|{IDENT}", a) for a in d.axes)

    def containers(self, var):
        """(decl, axis position) for every bare use of var as an axis."""
        return [(d, i) for d in self.decls.values()
                for i, a in enumerate(d.axes) if a == var]

    def _size_var(self, name):
        d = self.decls[name]
        into = [a for a, up in self.index.items() if up == name]
        rows = any(i == 0 for _, i in self.containers(name))
        kind = "groups" if into else "rows" if rows else "columns"
        sv = SizeVar(name, kind, self.value(name), None, None,
                     inferred=bool(into) and all(a in self.inferred
                                                 for a in into))
        try:
            sv.lower, sv.upper = _int_bound(d.lower), _int_bound(d.upper)
            if not into and not self.containers(name) and (
                    name not in self.elsewhere):
                dims = [a for x in self.decls.values() for a in x.axes]
                expr = next(a for a in dims + self.elsewhere
                            if name in _idents(a))
                raise Refused(f"compound dimension only: {name} sizes "
                              f"nothing directly, only {expr}")
            self._check_basic(name)
            if kind == "groups":
                self.closure(name)
            else:
                self._check_axes(name, {name})
        except Refused as e:
            sv.refused = e.reason
        return sv

    def _check_basic(self, var):
        value = self.value(var)
        if value is None:
            raise Refused(f"data has no integer value for {var}")
        for d in self.decls.values():
            if d.unsupported:
                if var in _idents(d.text):
                    raise Refused(f"unsupported declaration {d.name} uses "
                                  f"{var} ({d.unsupported})")
                continue
            for a in d.axes:
                if a != var and var in _idents(a):
                    raise Refused(f"compound dimension {a} of {d.name} "
                                  f"uses {var}")
            for b in d.bounds():
                if var in _idents(b) and not (
                        d.name in self.index and b == d.upper == var):
                    raise Refused(f"bound of {d.name} uses {var}")
        for d, i in self.containers(var):
            if d.name not in self.data:
                raise Refused(f"data has no value for {d.name}, which "
                              f"{var} sizes")
            if self.zero_sized(d, self.data):
                continue
            bad = [n for n in _lengths(self.data[d.name], i) if n != value]
            if bad:
                raise Refused(f"shape mismatch: {d.name} has length {bad[0]} "
                              f"along {var}, which is {value}")
        if value == 0 and self.containers(var):
            raise Refused(f"empty containers: {var} is 0, so there is "
                          f"nothing to tile")
        for d in self.decls.values():
            if (d.basetype == "int" and d.array_dims and not d.unsupported
                    and d.name not in self.index and d.name in self.data):
                why = self.ragged(d, var, value)
                if why:
                    raise Refused(why)
        for other in self.scalars:
            if other != var and self.checked_together(var, other):
                raise Refused(f"checked relation: a condition in the program "
                              f"compares {var} with {other}")

    def sliced(self, name):
        """Is the int array `name` used in segment() or in a slice a:b?"""
        for stmt in re.split(r"[;{}]", self.text):
            if "segment" in stmt and re.search(rf"\bsegment\s*\(", stmt) \
                    and name in _idents(stmt):
                return True
        return any(":" in inner and name in _idents(inner)
                   for inner in re.findall(r"\[([^\[\]]*)\]", self.text))

    def ragged(self, d, var, value):
        """Why the int array d looks like ragged group sizes for var, or
        None. Values of only 0 and 1 are flags, not sizes, unless the array
        is used to cut slices."""
        values = list(_flat(self.data[d.name]))
        flags = all(v in (0, 1) for v in values)
        sums = value > 0 and sum(values) == value
        if sums and (not flags or self.sliced(d.name)):
            return f"ragged group sizes {d.name} sum to {var}"
        if self.sliced(d.name) and any(
                c.axes and c.axes[0] == var for c in self.decls.values()):
            return (f"ragged group sizes: {d.name} cuts slices, and {var} "
                    f"sizes the rows it may cut")
        return None

    def checked_together(self, a, b):
        """Does an if-condition compare a and b? Such a check (usually with
        a reject) ties their values; equal values alone do not."""
        for cond in re.findall(r"\bif\s*\(((?:[^()]|\([^()]*\))*)\)",
                               self.text):
            names = _idents(cond)
            if a in names and b in names and re.search(r"==|!=|<|>", cond):
                return True
        return False

    def _check_axes(self, var, members):
        for d in self.decls.values():
            touched = [i for i, a in enumerate(d.axes) if a in members]
            if len(touched) > 1:
                raise Refused(f"two scaled axes: {d.name} has more than one "
                              f"axis that scaling {var} would change")
            if (touched and d.basetype in CONSTRAINED
                    and touched[0] >= len(d.array_dims)):
                raise Refused(f"constrained type: {d.basetype} {d.name} "
                              f"would not stay valid if tiled along "
                              f"{d.axes[touched[0]]}")

    def closure(self, var):
        members, todo = [var], [var]
        while todo:
            u = todo.pop()
            for arr, up in self.index.items():
                if up != u:
                    continue
                lead = self.decls[arr].axes[0]
                if lead not in self.scalars:
                    raise Refused(f"index array {arr} into {u} has leading "
                                  f"dimension {lead}, not a data variable")
                if lead not in members:
                    members.append(lead)
                    todo.append(lead)
        for m in members[1:]:
            try:
                self._check_basic(m)
            except Refused as e:
                raise Refused(f"replicating {var} changes {m}: "
                              f"{e.reason}") from None
        self._check_axes(var, set(members))
        return members


def size_variables(stan_text, data):
    return Analysis(stan_text, data).vars


def _resize(xs, n, name, picks=None, noisy=None):
    """xs grown or truncated to n. Growth copies xs[i % len] (tile) or, with
    picks, the rows picks[i - len] passed through noisy (resample)."""
    if n and not xs:
        raise Refused(f"cannot tile empty {name}")
    if picks is None or n <= len(xs):
        return [xs[i % len(xs)] for i in range(n)]
    return xs + [noisy(xs[picks[i] % len(xs)]) for i in range(n - len(xs))]


def _float_bound(expr):
    try:
        return float(expr) if expr is not None else None
    except ValueError:
        return None


def _rows_at(value, depth):
    """Every list element at `depth`, across the outer levels."""
    if depth == 0:
        return list(value) if isinstance(value, list) else []
    return [r for x in value if isinstance(x, list) for r in _rows_at(x, depth - 1)]


class Noise:
    """Distinct copies of the real rows of one container along one axis:
    each value moves by NOISE times the spread of its position across the
    rows, unless that would leave the declared bounds or change its sign.
    A constant position (an intercept column) stays constant."""

    def __init__(self, decl, value, depth, rng):
        self.rng = rng
        self.lower, self.upper = _float_bound(decl.lower), _float_bound(decl.upper)
        rows = [list(_flat(r)) for r in _rows_at(value, depth)]
        width = max((len(r) for r in rows), default=0)
        self.spread = [statistics.pstdev([r[q] for r in rows if q < len(r)])
                       if rows else 0.0 for q in range(width)]
        self.q = 0

    def __call__(self, row):
        self.q = 0
        return self._walk(row)

    def _walk(self, x):
        if isinstance(x, list):
            return [self._walk(v) for v in x]
        q, self.q = self.q, self.q + 1
        s = self.spread[q] if q < len(self.spread) else 0.0
        if not isinstance(x, (int, float)) or s == 0:
            return x
        y = x + NOISE * s * self.rng.gauss(0, 1)
        if ((self.lower is not None and y < self.lower)
                or (self.upper is not None and y > self.upper)
                or (x > 0 > y) or (x < 0 < y)):
            return x
        return y


def _noise_for(an, d, data, depth, rng):
    if d.basetype not in REAL_TYPES:
        return lambda row: row
    return Noise(d, data[d.name], depth, rng)


def _check_target(sv, target):
    if sv.lower is not None and target < sv.lower:
        raise Refused(f"{sv.name}={target} is below its lower bound "
                      f"{sv.lower}")
    if sv.upper is not None and target > sv.upper:
        raise Refused(f"{sv.name}={target} is above its upper bound "
                      f"{sv.upper}")


def _scale_axis(an, data, var, target, mode="tile", seed=0):
    old = an.value(var) or 0
    picks = None
    if mode == "resample" and target > old > 0:
        rng = random.Random(f"{seed}/{var}")
        picks = [rng.randrange(old) for _ in range(target - old)]
    for d, i in an.containers(var):
        if an.zero_sized(d, data):
            continue
        noisy = (_noise_for(an, d, data, i, random.Random(f"{seed}/{var}/{d.name}"))
                 if picks else None)
        data[d.name] = _at_depth(
            data[d.name], i,
            lambda xs, n=d.name: _resize(xs, target, n, picks, noisy))
    data[var] = target


def _scale_groups(an, data, var, target, mode="tile", seed=0):
    members = an.closure(var)
    old = {m: data[m] for m in members}
    k = max(1, math.ceil(target / max(old[var], 1)))
    for d in an.decls.values():
        touched = [i for i, a in enumerate(d.axes) if a in members]
        if not touched or d.name not in data:
            continue
        shift = old[an.index[d.name]] if an.index.get(d.name) in old else 0
        noisy = lambda x: x  # noqa: E731
        if mode == "resample":
            noisy = _noise_for(an, d, data, touched[0],
                               random.Random(f"{seed}/{var}/{d.name}"))
        data[d.name] = _at_depth(
            data[d.name], touched[0],
            lambda xs, s=shift, f=noisy: [
                _shift(x if r == 0 else f(x), r * s)
                for r in range(k) for x in xs])
    for m in members:
        data[m] = old[m] * k
    if target < data[var]:
        _shrink(an, data, var, members, target)


def _shrink(an, data, var, members, target):
    for m in members[1:]:
        into = [a for a, up in an.index.items() if up == m]
        if into:
            raise Refused(f"cannot shrink {var}: {into[0]} indexes into "
                          f"{m}, which replication also scales")
    for m in members[1:]:
        arrays = [a for a, up in an.index.items()
                  if up == var and an.decls[a].axes[0] == m]
        keep = [all(x <= target for a in arrays for x in _flat(data[a][j]))
                for j in range(data[m])]
        for d, i in an.containers(m):
            data[d.name] = _at_depth(
                data[d.name], i, lambda xs: [x for x, k in zip(xs, keep) if k])
        data[m] = sum(keep)
        if m in an.vars:
            _check_target(an.vars[m], data[m])
    for d, i in an.containers(var):
        if an.zero_sized(d, data):
            continue
        data[d.name] = _at_depth(data[d.name], i, lambda xs: xs[:target])
    data[var] = target


def _problems(an, data):
    found = set()
    for d in an.decls.values():
        if d.unsupported or d.name not in data or an.zero_sized(d, data):
            continue
        for i, a in enumerate(d.axes):
            if a in an.scalars and isinstance(data.get(a), int):
                if any(n != data[a] for n in _lengths(data[d.name], i)):
                    found.add(f"{d.name} does not have length {a} along "
                              f"axis {i}")
        up = an.index.get(d.name)
        if up and isinstance(data.get(up), int):
            if any(x > data[up] for x in _flat(data[d.name])):
                found.add(f"{d.name} has an index above {up}")
    return found


def scale_many(stan_text, data, targets, mode="tile", seed=0):
    """Scale several size variables; mode is "tile" or "resample"."""
    if mode not in MODES:
        raise ValueError(f"mode is one of {MODES}")
    an = Analysis(stan_text, data)
    order = {n: i for i, n in enumerate(an.decls)}
    for var in targets:
        sv = an.vars.get(var)
        if sv is None:
            raise Refused(f"{var} is not a size variable")
        if sv.refused:
            raise Refused(sv.refused)
        _check_target(sv, targets[var])
    groups = [v for v in targets if an.vars[v].kind == "groups"]
    for i, a in enumerate(groups):
        for b in groups[i + 1:]:
            shared = set(an.closure(a)) & set(an.closure(b))
            if shared:
                raise Refused(f"{a} and {b} conflict: replicating either "
                              f"changes {', '.join(sorted(shared))}")
    before = _problems(an, data)
    new = dict(data)
    for var in sorted(targets, key=lambda v: (KIND_ORDER[an.vars[v].kind],
                                              order[v])):
        if an.vars[var].kind == "groups":
            _scale_groups(an, new, var, targets[var], mode, seed)
        else:
            _scale_axis(an, new, var, targets[var], mode, seed)
    after = _problems(an, new) - before
    if after:
        raise Refused(f"scaled data is inconsistent: {sorted(after)[0]}")
    info = {n: new[n] for n in an.vars if new.get(n) != data.get(n)}
    return new, info


def scale(stan_text, data, var, target, mode="tile", seed=0):
    return scale_many(stan_text, data, {var: target}, mode, seed)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("model")
    p.add_argument("data")
    p.add_argument("--list", action="store_true")
    p.add_argument("--set", action="append", default=[], metavar="VAR=N")
    p.add_argument("--mode", choices=MODES, default="resample")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out")
    args = p.parse_args(argv)
    with open(args.model) as f:
        text = f.read()
    with open(args.data) as f:
        data = json.load(f)
    if args.list:
        for sv in size_variables(text, data).values():
            if sv.refused:
                print(f"{sv.name}\t{sv.kind}\trefused: {sv.refused}")
            else:
                print(f"{sv.name}\t{sv.kind}\tvalue={sv.value}\t"
                      f"lower={sv.lower}"
                      + ("\tinferred" if sv.inferred else ""))
        return 0
    if not args.set or not args.out:
        p.error("give --list, or --set VAR=N with --out")
    targets = {}
    for item in args.set:
        name, _, value = item.partition("=")
        targets[name] = int(float(value))
    try:
        new, info = scale_many(text, data, targets, args.mode, args.seed)
    except Refused as e:
        print(f"refused: {e.reason}", file=sys.stderr)
        return 1
    with open(args.out, "w") as f:
        json.dump(new, f)
    print(" ".join(f"{n}={v}" for n, v in info.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
