#!/usr/bin/env python3
"""Write the synthetic data of the censored ordinal benchmark models.

N rows with p covariates fall in Nc clusters. A latent normal score puts each
row in one of k levels; most rows report their level exactly, and the rest
report an interval of levels or one bound (Y > c or Y <= c). The levels are
coded as in ordinal_censored_probit.stan: lo, hi and tail.

    python3 harnesses/ordinal/gen_data.py > harnesses/ordinal/ordinal_censored.json
"""

import argparse
import json
import random
import statistics


def upper_bound(y, k):
    """The row for Y <= c with c at or above level y (Y > k - 1 at the top)."""
    return (y, 0, -1) if y < k else (k - 1, 0, 1)


def generate(n=1000, p=3, k=50, n_clusters=30, seed=807):
    rng = random.Random(seed)
    beta = [0.5, -0.3, 0.2, 0.1, -0.1][:p] + [0.0] * max(0, p - 5)
    cluster_sd = 0.5
    shift = [rng.gauss(0, cluster_sd) for _ in range(n_clusters)]
    # Cut points of the latent score, equally likely levels at eta = 0.
    normal = statistics.NormalDist()
    cuts = [normal.inv_cdf(j / k) for j in range(1, k)]
    X, cluster, lo, hi, tail = [], [], [], [], []
    for _ in range(n):
        x = [round(rng.gauss(0, 1), 6) for _ in range(p)]
        c = rng.randrange(n_clusters)
        eta = sum(b * v for b, v in zip(beta, x)) + shift[c]
        score = eta + rng.gauss(0, 1)
        y = 1 + sum(score > t for t in cuts)  # level 1..k
        u = rng.random()
        if u < 0.8 and 1 < y < k:  # exact level: lo = y - 1, hi = y
            row = (y - 1, y, 1)
        elif u < 0.9:  # interval of up to five levels around y
            a = max(1, y - rng.randrange(1, 4))
            b = min(k, y + rng.randrange(1, 4))
            if 1 < a and b < k:
                row = (a - 1, b, 1)
            elif a == 1 and b < k:  # Y <= b
                row = (b, 0, -1)
            elif a > 1:  # b == k: Y > a - 1
                row = (a - 1, 0, 1)
            else:  # every level (only for a small k): a bound instead
                row = upper_bound(y, k)
        elif u < 0.95:  # Y > c for some c below y
            row = (y - 1, 0, 1) if y > 1 else (1, 0, -1)
        else:  # Y <= c for some c at or above y
            row = upper_bound(y, k)
        X.append(x)
        cluster.append(c + 1)
        lo.append(row[0])
        hi.append(row[1])
        tail.append(row[2])
    return {"N": n, "p": p, "k": k, "Nc": n_clusters, "X": X,
            "cluster": cluster, "lo": lo, "hi": hi, "tail": tail}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--p", type=int, default=3)
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--clusters", type=int, default=30)
    parser.add_argument("--seed", type=int, default=807)
    args = parser.parse_args()
    data = generate(args.n, args.p, args.k, args.clusters, args.seed)
    print(json.dumps(data, separators=(",", ":")))


if __name__ == "__main__":
    main()
