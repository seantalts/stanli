#!/usr/bin/env python3
"""Write the synthetic data files of tests/rmsb.

Both entries use rmsb 2.0-0's inst/stan/ormcon.stan with synthetic data matching
the GH #807 benchmark shape (N = 1000, p = 3, k = 50, Nc = 30, q = 1, m = 1)
for link = 1 (logistic) and link = 2 (probit).

    python3 tools/gen_rmsb_data.py [outdir]     # default tests/rmsb
"""

import json
import math
import pathlib
import random
import statistics
import sys


def upper_bound(y, k):
    """Row for Y <= c with c at or above level y (Y > k - 1 at the top)."""
    return (y, 0, -1.0) if y < k else (k - 1, 0, 1.0)


def center_and_scale(col):
    mean = sum(col) / len(col)
    centered = [v - mean for v in col]
    sd = math.sqrt(sum(v * v for v in centered) / (len(centered) - 1))
    return [round(v / sd, 6) for v in centered]


def generate(link, n=1000, p=3, k=50, n_clusters=30, q=1, m=1, seed=807):
    rng = random.Random(seed)
    beta = [0.5, -0.3, 0.2, 0.1, -0.1][:p] + [0.0] * max(0, p - 5)
    cluster_sd = 0.5
    shift = [rng.gauss(0, cluster_sd) for _ in range(n_clusters)]
    normal = statistics.NormalDist()
    cuts = [normal.inv_cdf(j / k) for j in range(1, k)]

    raw_cols = [[rng.gauss(0, 1) for _ in range(n)] for _ in range(p)]
    scaled_cols = [center_and_scale(col) for col in raw_cols]
    X = [[scaled_cols[j][i] for j in range(p)] for i in range(n)]

    # yde design matrix Z (N x q, centered/scaled) and ytransmat (k x m).
    z_cols = [center_and_scale([rng.gauss(0, 1) for _ in range(n)]) for _ in range(q)]
    Z = [[z_cols[j][i] for j in range(q)] for i in range(n)]
    # Small auto-centered/scaled ytransmat so alpha[ia] + ydeterm1 > alpha[ia2] + ydeterm2
    # remains well-behaved across evaluation points and NUTS exploration.
    y_raw = [float(j) for j in range(1, k + 1)]
    y_scaled = [round(v * 0.01, 6) for v in center_and_scale(y_raw)]
    ytransmat = [[y_scaled[j] for _ in range(m)] for j in range(k)]

    cluster, ia, ia2, sgn = [], [], [], []
    for i in range(n):
        c = rng.randrange(n_clusters)
        eta = sum(b * v for b, v in zip(beta, X[i])) + shift[c]
        score = eta + rng.gauss(0, 1)
        y = 1 + sum(score > t for t in cuts)  # level 1..k
        u = rng.random()
        if u < 0.8 and 1 < y < k:  # exact level: ia = y - 1, ia2 = y
            row = (y - 1, y, 1.0)
        elif u < 0.9:  # interval of up to five levels around y
            a = max(1, y - rng.randrange(1, 4))
            b = min(k, y + rng.randrange(1, 4))
            if 1 < a and b < k:
                row = (a - 1, b, 1.0)
            elif a == 1 and b < k:  # Y <= b
                row = (b, 0, -1.0)
            elif a > 1:  # b == k: Y > a - 1
                row = (a - 1, 0, 1.0)
            else:
                row = upper_bound(y, k)
        elif u < 0.95:  # Y > c for some c below y
            row = (y - 1, 0, 1.0) if y > 1 else (1, 0, -1.0)
        else:  # Y <= c for some c at or above y
            row = upper_bound(y, k)
        cluster.append(c + 1)
        ia.append(row[0])
        ia2.append(row[1])
        sgn.append(row[2])

    return {
        "N": n,
        "p": p,
        "k": k,
        "link": link,
        "X": X,
        "q": q,
        "m": m,
        "Z": Z,
        "ytransmat": ytransmat,
        "tausd": 2.5,
        "ia": ia,
        "ia2": ia2,
        "sgn": sgn,
        "conc": 1.0,
        "cn": 0,
        "C": [],
        "cmus": [],
        "csds": [],
        "cn2": 0,
        "C2": [],
        "cmus2": [],
        "csds2": [],
        "Nc": n_clusters,
        "cluster": cluster,
        "use_mre": 0,
        "mre": [],
        "psigma": 2,
        "rsdmean": [1.0],
        "rsdsd": [],
    }


def main():
    out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "tests/rmsb")
    out.mkdir(parents=True, exist_ok=True)
    for name, link in (("rmsb_ormcon_logistic", 1), ("rmsb_ormcon_probit", 2)):
        data = generate(link=link)
        (out / f"{name}.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
