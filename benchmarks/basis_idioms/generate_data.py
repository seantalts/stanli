#!/usr/bin/env python3
"""Deterministic pure-stdlib data generator for benchmarks/basis_idioms/.

Usage:
  python3 benchmarks/basis_idioms/generate_data.py --all --out-dir DIR [--seed 20261226]
  python3 benchmarks/basis_idioms/generate_data.py --model ID --out-dir DIR [--seed 20261226]
"""
import argparse
import hashlib
import json
import math
import pathlib
import random
import sys

HERE = pathlib.Path(__file__).resolve().parent
MANIFEST_PATH = HERE / "manifest.json"
DEFAULT_SEED = 20261226


def _rng_for(base_seed, key):
  h = hashlib.sha256(f"{base_seed}:{key}".encode("utf-8")).digest()
  return random.Random(int.from_bytes(h[:8], "big"))


def _vec(rng, n, scale=1.0):
  return [round(rng.gauss(0.0, scale), 6) for _ in range(n)]


def _mat(rng, rows, cols, scale=1.0):
  return [[round(rng.gauss(0.0, scale), 6) for _ in range(cols)] for _ in range(rows)]


def _spd_mat(rng, n, diag_boost=1.0):
  """Construct a well-conditioned symmetric positive-definite matrix."""
  raw = [[rng.gauss(0.0, 0.25 / math.sqrt(n)) for _ in range(n)] for _ in range(n)]
  out = []
  for i in range(n):
    row = []
    for j in range(i + 1):
      s = sum(raw[i][k] * raw[j][k] for k in range(n))
      if i == j:
        s += diag_boost
      row.append(round(s, 8))
    out.append(row)
  for i in range(n):
    for j in range(i + 1, n):
      out[i].append(out[j][i])
  return out


def _bernoulli_from_linear(rng, x_mat, alpha=0.1, scale=0.3):
  k = len(x_mat[0])
  beta = [rng.gauss(0.0, scale) for _ in range(k)]
  y = []
  for row in x_mat:
    eta = alpha + sum(r * b for r, b in zip(row, beta))
    p = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, eta))))
    y.append(1 if rng.random() < p else 0)
  return y


def _poisson_sample(rng, lam):
  lam = min(lam, 30.0)
  limit = math.exp(-lam)
  k = 0
  prod = 1.0
  while True:
    k += 1
    prod *= rng.random()
    if prod <= limit:
      return k - 1


def generate_preset(preset, params, seed=DEFAULT_SEED, key=""):
  """Generate a deterministic Stan JSON data dictionary for one preset."""
  rng = _rng_for(seed, f"{preset}:{key}:{json.dumps(params, sort_keys=True)}")
  if preset == "rt_bounds":
    return {"N": params["N"], "lo": params["lo"], "hi": params["hi"]}
  if preset == "rt_vec_y":
    n = params["N"]
    return {"N": n, "lo": params["lo"], "hi": params["hi"], "y": _vec(rng, n)}
  if preset == "rt_vec_w":
    n = params["N"]
    return {
        "N": n,
        "lo": params["lo"],
        "hi": params["hi"],
        "w": [round(0.2 + rng.random(), 6) for _ in range(n)],
    }
  if preset == "rt_vec_c":
    n = params["N"]
    return {"N": n, "lo": params["lo"], "hi": params["hi"], "c": _vec(rng, n)}
  if preset == "rt_flag_y":
    n = params["N"]
    return {
        "N": n,
        "lo": params["lo"],
        "hi": params["hi"],
        "flag": params["flag"],
        "y": _vec(rng, n),
    }
  if preset == "rt_xy":
    n = params["N"]
    x = _vec(rng, n)
    y = [round(0.2 + 0.5 * xi + rng.gauss(0.0, 0.7), 6) for xi in x]
    return {"N": n, "lo": params["lo"], "hi": params["hi"], "x": x, "y": y}
  if preset == "rt_gather":
    n, g = params["N"], params["G"]
    idx = [rng.randint(1, g) for _ in range(n)]
    return {
        "N": n,
        "G": g,
        "lo": params["lo"],
        "hi": params["hi"],
        "idx": idx,
        "y": _vec(rng, n),
    }
  if preset == "rt_mask_y":
    n = params["N"]
    return {
        "N": n,
        "lo": params["lo"],
        "hi": params["hi"],
        "mask": [rng.randint(0, 1) for _ in range(n)],
        "y": _vec(rng, n),
    }
  if preset == "matrix_y":
    m, n = params["M"], params["N"]
    return {"M": m, "N": n, "Y": _mat(rng, m, n)}
  if preset == "vec_slice":
    n, start_idx, seg_len = params["N"], params["start_idx"], params["seg_len"]
    return {
        "N": n,
        "start_idx": start_idx,
        "seg_len": seg_len,
        "y": _vec(rng, seg_len),
    }
  if preset == "mat_slice":
    return {
        "R": params["R"],
        "C": params["C"],
        "i0": params["i0"],
        "j0": params["j0"],
        "br": params["br"],
        "bc": params["bc"],
        "y": _vec(rng, params["br"]),
    }
  if preset == "array_vec_y":
    m, k = params["M"], params["K"]
    return {"M": m, "K": k, "y": _mat(rng, m, k)}
  if preset == "glm_normal":
    n, k = params["N"], params["K"]
    x_mat = _mat(rng, n, k, scale=0.5)
    beta = [rng.gauss(0.0, 0.3) for _ in range(k)]
    y = [
        round(0.1 + sum(r * b for r, b in zip(row, beta)) + rng.gauss(0.0, 0.8), 6)
        for row in x_mat
    ]
    return {"N": n, "K": k, "X": x_mat, "y": y}
  if preset == "glm_normal_weighted":
    data = generate_preset("glm_normal", params, seed=seed, key=key)
    data["w"] = [round(0.5 + rng.random(), 6) for _ in range(params["N"])]
    return data
  if preset == "glm_bernoulli":
    n, k = params["N"], params["K"]
    x_mat = _mat(rng, n, k, scale=0.6)
    return {"N": n, "K": k, "X": x_mat, "y": _bernoulli_from_linear(rng, x_mat)}
  if preset == "glm_bernoulli_offset_weight":
    data = generate_preset("glm_bernoulli", params, seed=seed, key=key)
    n = params["N"]
    data["offset_v"] = [0.0] * n
    data["w"] = [1.0] * n
    return data
  if preset == "glm_poisson_offset":
    n, k = params["N"], params["K"]
    x_mat = _mat(rng, n, k, scale=0.25)
    offset_v = [round(rng.uniform(-0.3, 0.3), 6) for _ in range(n)]
    beta = [rng.gauss(0.0, 0.2) for _ in range(k)]
    y = []
    for row, off in zip(x_mat, offset_v):
      eta = 0.2 + sum(r * b for r, b in zip(row, beta)) + off
      y.append(_poisson_sample(rng, math.exp(max(-5.0, min(3.0, eta)))))
    return {"N": n, "K": k, "X": x_mat, "offset_v": offset_v, "y": y}
  if preset == "hier_xy":
    n, g = params["N"], params["G"]
    group = [(i % g) + 1 for i in range(n)]
    rng.shuffle(group)
    x = _vec(rng, n)
    y = [round(0.3 * xi + rng.gauss(0.0, 0.8), 6) for xi in x]
    return {"N": n, "G": g, "group": group, "x": x, "y": y}
  if preset == "spd_y":
    n = params["n"]
    return {"n": n, "S": _spd_mat(rng, n), "y": _vec(rng, n)}
  if preset == "gp_1d":
    n = params["n"]
    xs = [round(-2.0 + 4.0 * i / max(1, n - 1), 6) for i in range(n)]
    y = [round(math.sin(x) + rng.gauss(0.0, 0.2), 6) for x in xs]
    return {"n": n, "x": xs, "y": y}
  if preset == "quad_form_ab":
    n = params["n"]
    b_mat = _mat(rng, n, n, scale=0.1)
    for i in range(n):
      b_mat[i][i] = round(b_mat[i][i] + 1.0, 6)
    return {"n": n, "A": _spd_mat(rng, n, diag_boost=0.5), "B": b_mat}
  if preset == "ode_ts":
    t = params["T"]
    ts = [round(0.2 * (i + 1), 6) for i in range(t)]
    y = [round(math.exp(-0.5 * ti) + rng.gauss(0.0, 0.05), 6) for ti in ts]
    return {"T": t, "ts": ts, "y": y}
  if preset == "scalar_y":
    return {"y": float(params["y"])}
  if preset == "reduce_sum_xy":
    n = params["N"]
    x = _vec(rng, n)
    y = [round(0.5 * xi + rng.gauss(0.0, 0.6), 6) for xi in x]
    return {"N": n, "x": x, "y": y}
  if preset == "vec_y":
    n = params["N"]
    return {"N": n, "y": _vec(rng, n)}
  if preset == "series_y":
    t = params["T"]
    y = []
    cur = 0.0
    for _ in range(t):
      cur += rng.gauss(0.0, 0.3)
      y.append(round(cur + rng.gauss(0.0, 0.2), 6))
    return {"T": t, "y": y}
  raise ValueError(f"unknown data preset: {preset}")


def load_manifest(path=MANIFEST_PATH):
  return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def write_json(path, payload):
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--manifest", type=pathlib.Path, default=MANIFEST_PATH)
  ap.add_argument("--out-dir", type=pathlib.Path, required=True)
  ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
  ap.add_argument("--all", action="store_true", help="Generate data for all models and perturbation pairs.")
  ap.add_argument("--model", action="append", default=[], help="Generate data for specific model or pair ID(s).")
  args = ap.parse_args(argv)
  manifest = load_manifest(args.manifest)
  wanted = set(args.model)
  if not args.all and not wanted:
    ap.error("pass --all or at least one --model ID")
  count = 0
  for entry in manifest["models"]:
    if args.all or entry["id"] in wanted:
      data = generate_preset(entry["data_preset"], entry["data_params"], seed=args.seed, key=entry["id"])
      write_json(args.out_dir / f"{entry['id']}.json", data)
      count += 1
  for pair in manifest.get("perturbation_pairs", []):
    if args.all or pair["id"] in wanted or pair["base_id"] in wanted or pair["perturbed_id"] in wanted:
      if "base_data_params" in pair and "perturbed_data_params" in pair:
        write_json(
            args.out_dir / f"{pair['id']}_base.json",
            generate_preset(pair["data_preset"], pair["base_data_params"], seed=args.seed, key=f"{pair['id']}:base"),
        )
        write_json(
            args.out_dir / f"{pair['id']}_perturbed.json",
            generate_preset(pair["data_preset"], pair["perturbed_data_params"], seed=args.seed, key=f"{pair['id']}:perturbed"),
        )
        count += 2
      else:
        data = generate_preset(pair["data_preset"], pair["data_params"], seed=args.seed, key=pair["id"])
        write_json(args.out_dir / f"{pair['id']}.json", data)
        count += 1
  if count == 0:
    print(f"no matching models/pairs for {sorted(wanted)}", file=sys.stderr)
    return 1
  print(f"wrote {count} data file(s) to {args.out_dir}")
  return 0


if __name__ == "__main__":
  sys.exit(main())
