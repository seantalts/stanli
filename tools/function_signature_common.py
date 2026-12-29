"""Shared registry and fixture machinery for exhaustive function coverage."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import pathlib
import subprocess
from typing import Sequence, TypeVar

from conformance.signatures import (
    ArrayType,
    AtomicType,
    DataType,
    FunctionType,
    StanType,
    TupleType,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
LEDGER_PATH = REPO_ROOT / "tools" / "stanc3_signature_ledger.json"


def signature_leaf_partition(inventory) -> dict[str, list[str]]:
    """Explicitly partition signatures into numeric, complex, tuple, or other
    so non-real overloads are never silently dropped."""
    parts: dict[str, list[str]] = {
        "numeric": [],
        "complex": [],
        "tuple": [],
        "higher_order": [],
        "other": [],
    }
    for sig in inventory.signatures:
        types = list(sig.arguments) + [sig.result]
        has_tuple = False
        has_complex = False
        has_fn = False
        for t in types:
            cur, _ = unwrap_data(t)
            while isinstance(cur, ArrayType):
                cur, _ = unwrap_data(cur.element)
            if isinstance(cur, FunctionType):
                has_fn = True
            elif isinstance(cur, TupleType):
                has_tuple = True
            elif isinstance(cur, AtomicType) and cur.name.startswith("complex"):
                has_complex = True
        if has_fn:
            parts["higher_order"].append(sig.canonical_id)
        elif has_tuple:
            parts["tuple"].append(sig.canonical_id)
        elif has_complex:
            parts["complex"].append(sig.canonical_id)
        elif all(numeric_leaf_kind(t) is not None for t in types):
            parts["numeric"].append(sig.canonical_id)
        else:
            parts["other"].append(sig.canonical_id)
    return parts


def verify_stanc3_ledger(inventory, registry: pathlib.Path,
                         ledger_path: pathlib.Path = LEDGER_PATH) -> dict[str, int]:
    """Fail loudly if any stanc3 function name is unaccounted for outside
    FunctionSpec or if any ledger entry is stale or now registered."""
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    handled = set(ledger.get("handled_outside_registry", {}))
    unsupported = set(ledger.get("unsupported_allowlist", {}))
    overlap = sorted(handled & unsupported)
    if overlap:
        raise RuntimeError(
            "stanc3_signature_ledger.json lists names in both "
            "handled_outside_registry and unsupported_allowlist: "
            + ", ".join(overlap)
        )
    specs = load_registry(registry)
    registered = {spec.name for spec in specs if spec.family in ("builtin", "density")}
    dumped = {sig.name for sig in inventory.signatures}
    accounted = registered | handled | unsupported
    unaccounted = sorted(dumped - accounted)
    if unaccounted:
        raise RuntimeError(
            "unaccounted stanc3 function names outside FunctionSpec and "
            "tools/stanc3_signature_ledger.json: " + ", ".join(unaccounted)
        )
    stale_missing = sorted((handled | unsupported) - dumped)
    if stale_missing:
        raise RuntimeError(
            "stale stanc3_signature_ledger.json entries no longer in stanc3: "
            + ", ".join(stale_missing)
        )
    stale_registered = sorted((handled | unsupported) & registered)
    if stale_registered:
        raise RuntimeError(
            "stale stanc3_signature_ledger.json entries now in FunctionSpec: "
            + ", ".join(stale_registered)
        )
    parts = signature_leaf_partition(inventory)
    if parts["other"]:
        raise RuntimeError(
            "signatures with unclassified leaf types: "
            + ", ".join(sorted(parts["other"])[:10])
        )
    return {k: len(v) for k, v in parts.items()}


@dataclasses.dataclass(frozen=True)
class RegistrySpec:
    name: str
    family: str
    opcode: int
    arity: int
    arguments: tuple[str, ...]
    result: str
    activity_mask: int
    evaluation: str
    layout: str


def load_registry(executable: pathlib.Path) -> tuple[RegistrySpec, ...]:
    completed = subprocess.run(
        [str(executable)], check=True, capture_output=True, text=True)
    raw = json.loads(completed.stdout)
    return tuple(RegistrySpec(
        name=item["name"], family=item["family"], opcode=item["opcode"],
        arity=item["arity"], arguments=tuple(item["arguments"]),
        result=item["result"], activity_mask=item["activity_mask"],
        evaluation=item["evaluation"], layout=item["layout"],
    ) for item in raw)


def registry_by_name(executable: pathlib.Path, family: str) \
        -> dict[str, tuple[RegistrySpec, ...]]:
    grouped: dict[str, list[RegistrySpec]] = {}
    for spec in load_registry(executable):
        if spec.family != family:
            continue
        entries = grouped.setdefault(spec.name, [])
        if spec in entries:
            raise ValueError(f"duplicate registry entry for {spec.name}")
        entries.append(spec)
    return {name: tuple(entries) for name, entries in grouped.items()}


def unwrap_data(value: StanType) -> tuple[StanType, bool]:
    data_only = False
    while isinstance(value, DataType):
        data_only = True
        value = value.value
    return value, data_only


def numeric_leaf_kind(value: StanType) -> str | None:
    value, _ = unwrap_data(value)
    while isinstance(value, ArrayType):
        value, _ = unwrap_data(value.element)
    if not isinstance(value, AtomicType):
        return None
    if value.name == "int":
        return "int"
    if value.name in {"real", "vector", "row_vector", "matrix"}:
        return "real"
    return None


def resolve_registry_spec(
        candidates: Sequence[RegistrySpec],
        arguments: Sequence[str | None], result: str | None,
        identity: str) -> tuple[RegistrySpec | None, str | None]:
    """Select the most specific numeric registry overload for a signature."""
    def incompatibility(spec: RegistrySpec) -> str | None:
        if len(arguments) != spec.arity:
            return "arity mismatch"
        if any(value is None for value in arguments):
            return "unsupported argument type"
        if any(expected == "int" and found != "int"
               for found, expected in zip(arguments, spec.arguments)):
            return "integer argument contract mismatch"
        if result != spec.result:
            return "result kind mismatch"
        return None

    matches = [spec for spec in candidates if incompatibility(spec) is None]
    if not matches:
        reasons = {incompatibility(spec) for spec in candidates}
        reason = (next(iter(reasons)) if len(reasons) == 1 else
                  "no compatible registry overload")
        return None, reason

    def promotions(spec: RegistrySpec) -> int:
        return sum(found == "int" and expected == "real"
                   for found, expected in zip(arguments, spec.arguments))

    best_promotions = min(map(promotions, matches))
    best = [spec for spec in matches
            if promotions(spec) == best_promotions]
    if len(best) != 1:
        raise ValueError(f"ambiguous registry overload for {identity}")
    return best[0], None


T = TypeVar("T")


def partitions(items: Sequence[tuple[str, T]], size: int) \
        -> list[list[tuple[str, T]]]:
    """Sort the cases by id and split them into models of `size` cases.

    Ids sort by function name, so one function lands in as few models as
    possible and the ledger's per-model scoping stays tight.
    """
    items = sorted(items, key=lambda value: value[0])
    return [items[start:start + size] for start in range(0, len(items), size)]


# The data every generated model reads; the replay gate writes it to a
# file for stanli_check and the CmdStan reference driver.
CONTEXT_DATA = {"context_seed": 0.0}


def all_context_model(function_name: str, case_count: int, body: str,
                      provenance: str, partition: str = "") -> str:
    partition_line = f"// {partition}\n" if partition else ""
    return f"""// {provenance}
// and `stanc --dump-stan-math-signatures`. Do not edit by hand.
{partition_line}functions {{
  vector {function_name}(vector probe) {{
    vector[{case_count}] out = rep_vector(0, {case_count});
{body}
    return out;
  }}
}}
data {{
  real context_seed;
}}
transformed data {{
  vector[{case_count}] transformed_data_result = {function_name}(rep_vector(context_seed, {case_count}));
}}
parameters {{
  vector[{case_count}] probe;
}}
model {{
  probe ~ std_normal();
  target += sum({function_name}(probe));
  if (probe[1] > -1e100)
    target += sum({function_name}(probe));
}}
generated quantities {{
  vector[{case_count}] generated_quantities_result = {function_name}(probe);
}}
"""


def write_or_check(path: pathlib.Path, content: str, check: bool,
                   touch_unchanged: bool = True) -> bool:
    if check:
        if not path.exists() or path.read_text() != content:
            print(f"stale generated file: {path}")
            return False
        return True
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text() == content:
        # The models are build-rule outputs whose timestamps must advance
        # when the rule runs; the manifests are configure inputs whose
        # timestamps must move only on real content changes, or every
        # build would re-run configuration.
        if touch_unchanged:
            os.utime(path, None)
        return True
    with path.open("w", newline="\n") as handle:
        handle.write(content)
    return True


def by_reason(excluded: Sequence[dict[str, str]]) -> dict[str, list[str]]:
    """Exclusions keyed by reason, so a manifest diff reads by cause."""
    grouped: dict[str, list[str]] = {}
    for item in excluded:
        grouped.setdefault(item["reason"], []).append(item["signature"])
    return {reason: sorted(ids) for reason, ids in sorted(grouped.items())}


def display_path(path: pathlib.Path, root: pathlib.Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def generated_model_record(path: pathlib.Path, source: str,
                           ids: Sequence[str], root: pathlib.Path) \
        -> dict[str, object]:
    # The cases themselves live in the fixture and the source hash already
    # detects any change to them; the replay gate needs only the function
    # names, to scope ledger entries to the models that contain them.
    return {
        "file": display_path(path, root),
        "source_bytes": len(source.encode("utf-8")),
        "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "case_count": len(ids),
        "functions": sorted({value.split("(", 1)[0] for value in ids}),
    }


def write_generated_outputs(
        expected: dict[pathlib.Path, str], output_dir: pathlib.Path,
        file_glob: str, manifest_path: pathlib.Path,
        manifest: dict[str, object], check: bool,
        root: pathlib.Path) -> bool:
    okay = True
    for path, source in expected.items():
        okay = write_or_check(path, source, check) and okay
    stale = set(output_dir.glob(file_glob)) - set(expected)
    if stale:
        if check:
            for path in sorted(stale):
                print(f"unexpected generated file: {display_path(path, root)}")
            okay = False
        else:
            for path in stale:
                path.unlink()
    manifest_source = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    if not write_or_check(manifest_path, manifest_source, check,
                          touch_unchanged=False):
        print(f"regenerate with: python3 {manifest['generator']}")
        return False
    return okay
