"""Variable names, column indexing, and tuple shapes for Stan output."""
import numpy as np


def _split_part(part):
    """Split a tuple segment into (head, numeric_indices, complex_component)."""
    head, *index = part.split(".")
    comp = None
    if index and index[-1] in ("real", "imag"):
        comp = index.pop()
    return head, index, comp


def _bracket(name):
    """CmdStan's CSV name in CmdStanPy's form: theta.1.2 -> theta[1,2],
    g.1:2.3 -> g[1].2[3], z:1.real -> z.1.real."""
    if "[" in name:
        return name
    parts = name.split(":")
    for i, part in enumerate(parts):
        head, index, comp = _split_part(part)
        rendered = head + ("[" + ",".join(index) + "]" if index else "")
        if comp is not None:
            rendered += "." + comp
        parts[i] = rendered
    return ".".join(parts)


def _scalar_variables(names):
    """Every column a scalar variable under its own name."""
    return {n: ((), np.array(i, dtype=np.int64)) for i, n in enumerate(names)}


def _variable_columns(shapes):
    """Column names in Stan's order, ``theta[1,2]`` for an element."""
    out = []
    for name, dims in shapes:
        name = _bracket(name)
        if not dims:
            out.append(name)
            continue
        for col in np.ndindex(*reversed(dims)):
            out.append(name + "[" + ",".join(str(i + 1) for i in reversed(col))
                       + "]")
    return out


class _TupleArray:
    """An array of tuples: its dims and its elements, first index fastest."""

    def __init__(self, dims, elements):
        self.dims = dims
        self.elements = elements


class _ComplexLeaf:
    """A complex leaf inside a tuple: its real and imaginary index arrays."""

    def __init__(self, real, imag):
        self.real = real
        self.imag = imag


def _tuple_path(name):
    """A CmdStan tuple column name as its base and its steps: an int for a
    slot, a tuple of ints for an array index, or 'real'/'imag' for a complex
    component. h.1.2:2 -> h, [(1, 2), 2]."""
    head, *rest = name.split(":")
    base, index, comp = _split_part(head)
    path = [tuple(int(i) for i in index)] if index else []
    if comp is not None:
        path.append(comp)
    for part in rest:
        slot, index, comp = _split_part(part)
        path.append(int(slot))
        if index:
            path.append(tuple(int(i) for i in index))
        if comp is not None:
            path.append(comp)
    return base, path


def _tuple_node(entries):
    """A tuple (a Python tuple of nodes), a _ComplexLeaf, or a _TupleArray
    from nested {step: entry}; a leaf is its array of column indices."""
    if not isinstance(entries, dict):
        return entries
    keys = list(entries)
    if isinstance(keys[0], str):
        return _ComplexLeaf(entries["real"], entries["imag"])
    if isinstance(keys[0], int):
        return tuple(_tuple_node(entries[k]) for k in sorted(keys))
    dims = tuple(max(k[d] for k in keys) for d in range(len(keys[0])))
    order = sorted(keys, key=lambda k: tuple(reversed(k)))
    return _TupleArray(dims, [_tuple_node(entries[k]) for k in order])


def _tuple_values(node, draws):
    """CmdStanPy's stan_variable values for a tuple node: an object array
    of (rows, *dims) from draws of (rows, columns)."""
    if isinstance(node, _ComplexLeaf):
        return draws[:, node.real] + 1j * draws[:, node.imag]
    if isinstance(node, np.ndarray):
        return draws[:, node]
    rows = draws.shape[0]
    if isinstance(node, _TupleArray):
        out = np.empty((rows,) + node.dims, dtype=object)
        for pos, element in zip(np.ndindex(*reversed(node.dims)),
                                node.elements):
            out[(slice(None),) + tuple(reversed(pos))] = \
                _tuple_values(element, draws)
        return out
    parts = [_tuple_values(slot, draws) for slot in node]
    out = np.empty(rows, dtype=object)
    for k in range(rows):
        out[k] = tuple(part[k] for part in parts)
    return out


def _tuple_leaves(name, node):
    """[(column-style name, column indices)] for each leaf of a tuple."""
    if isinstance(node, _ComplexLeaf):
        return [(f"{name}.real", node.real), (f"{name}.imag", node.imag)]
    if isinstance(node, np.ndarray):
        return [(name, node)]
    if isinstance(node, _TupleArray):
        return [leaf for pos, element in zip(np.ndindex(*reversed(node.dims)),
                                             node.elements)
                for leaf in _tuple_leaves(
                    name + "[" + ",".join(str(i + 1) for i in reversed(pos))
                    + "]", element)]
    return [leaf for i, slot in enumerate(node, 1)
            for leaf in _tuple_leaves(f"{name}.{i}", slot)]


def _variable_indices(idx):
    """The columns of a variable, in column order."""
    if isinstance(idx, np.ndarray):
        return [int(c) for c in np.atleast_1d(idx).flatten("F")]
    return [int(c) for _, leaf in _tuple_leaves("", idx)
            for c in np.atleast_1d(leaf).flatten("F")]


def _variables_from_shapes(shapes):
    """{variable: (dims, index_array)} from the runtime's (name, dims) list.

    Variables cover consecutive columns in order, first index fastest. A
    tuple is one variable under its base name, with the dims of its array
    (none for a plain tuple) and its slots as a tree of index arrays.
    """
    out, tuples, start = {}, {}, 0
    for name, dims in shapes:
        size = int(np.prod(dims, dtype=np.int64)) if dims else 1
        cols = np.arange(start, start + size, dtype=np.int64)
        idx = (cols.reshape(dims, order="F") if dims
               else np.array(start, dtype=np.int64))
        start += size
        if ":" not in name:
            out[name] = (dims, idx)
            continue
        base, path = _tuple_path(name)
        out.setdefault(base, None)
        node = tuples.setdefault(base, {})
        for step in path[:-1]:
            node = node.setdefault(step, {})
        node[path[-1]] = idx
    for base, entries in tuples.items():
        node = _tuple_node(entries)
        out[base] = (node.dims if isinstance(node, _TupleArray) else (), node)
    return out


def _resolve(name, variables, columns):
    """(dims, index_array) for a variable, flat bracket, or dot name."""
    if name in variables:
        return variables[name]
    if name in columns:
        return (), np.array(columns[name], dtype=np.int64)
    bracketed = _bracket(name)
    if bracketed in variables:
        return variables[bracketed]
    if bracketed in columns:
        return (), np.array(columns[bracketed], dtype=np.int64)
    raise ValueError(f"{name!r} is not a column or variable of this fit")
