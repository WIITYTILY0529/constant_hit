"""Is a batter's year-to-year W2D in a spray zone itself stable?

Correlates W2D(N -> N+1) with W2D(N+2 -> N+3) for the same batter-side and zone, and compares
the correlation with a no-change permutation null. It corrects three problems of
scripts/w2d/w2d_zone_corr.py:
- sample size: every W2D uses fixed K-ball subsamples (mean of R exact W2Ds), so W2D does not
  depend on how many balls a batter hit;
- shared season: the two pairs do not overlap (2021-22 with 2023-24, 2022-23 with 2024-25);
- handedness: zones are mirrored for left-handed batters (zone 1 = pull line, 5 = opposite-field line).

Null: within each season pair, the season labels of the batter's balls are permuted, keeping each
season's size, and the statistic is recomputed exactly as observed (no change
for any batter). It keeps each batter-zone's own spread, which alone makes subsample W2Ds
correlate across pairs. r_obs above the null means the size of a batter's change persists.

- Data: shared Statcast, regular season, 2021-2025 (loader and exact W2D from zone_group_w2d.py).
- Units: EV / league SD, LA / league SD (pooled 2021-2025).
- Eligibility: >= K balls in the zone in all four seasons of a quadruple.
- --unit group: the same analysis on the zone-group experiment's groups of two adjacent zones
  (G1 = 5&4 ... G4 = 2&1); the `zone` column then holds the group number.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np
import ot
import pandas as pd
from scipy.stats import pearsonr, spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "zone_groups"))
import zone_group_w2d as zg  # noqa: E402

DEFAULT_OUT_DIR = PROJECT_ROOT / "outputs" / "w2d_stability"
QUADS = [(2021, 2022, 2023, 2024), (2022, 2023, 2024, 2025)]
ZONES = [1, 2, 3, 4, 5]
ZONE_LABELS = {1: "1 pull line", 2: "2 pull", 3: "3 center", 4: "4 oppo", 5: "5 oppo line"}
# unit -> (ids, labels, points of one id from a batter-season's {zone: points} dict, or None)
UNITS = {
    "zone": (ZONES, {z: "zone " + s for z, s in ZONE_LABELS.items()}, lambda zones, z: zones.get(z)),
    "group": (list(zg.GROUPS), zg.GROUP_LABELS,
              lambda zones, g: zg.group_points(zones, g) if zg.n_in_group(zones, g) else None),
}
R = 10            # subsamples averaged per W2D
NB = 200          # null replicates of the whole correlation
BOOT = 2000       # cluster-bootstrap resamples (by batter-side) for the CI of r_obs
MIN_CELLS = 30    # zones with fewer cells are reported but not tested
NAIVE_MIN = 50    # naive design: full-sample W2D, overlapping pairs, >= 50 balls in both seasons
SEED = 0

_CELLS = None


# ---------- statistics ----------

def fixed_k_w2d(a, b, k, rng, reps=R):
    """Mean of `reps` exact W2Ds between k-ball subsamples of a and b."""
    return float(np.mean([zg.emd(a[rng.choice(len(a), k, replace=False)],
                                 b[rng.choice(len(b), k, replace=False)]) for _ in range(reps)]))


def null_w2d(a, b, k, rng, reps=R):
    """Same statistic after permuting the season labels of a and b (sizes kept)."""
    pool = np.vstack([a, b])
    idx = rng.permutation(len(pool))
    return fixed_k_w2d(pool[idx[:len(a)]], pool[idx[len(a):]], k, rng, reps)


def centered(df, col):
    """Values centered within (zone, quad), so pooling zones does not add between-zone variance."""
    return df[col] - df.groupby(["zone", "quad"])[col].transform("mean")


def corr_table(df, a="w_a", b="w_b"):
    """Pearson r per zone and pooled (centered within zone and quad)."""
    out = {z: pearsonr(g[a], g[b])[0] if len(g) >= 3 else np.nan for z, g in df.groupby("zone")}
    out["pooled"] = pearsonr(centered(df, a), centered(df, b))[0]
    return out


def init_worker(cells):
    global _CELLS
    _CELLS = cells


def null_replicate(args):
    rep, k = args
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 1, rep]))
    rows = [{"zone": c["zone"], "quad": c["quad"],
             "w_a": null_w2d(c["p1"], c["p2"], k, rng), "w_b": null_w2d(c["p3"], c["p4"], k, rng)}
            for c in _CELLS]
    return corr_table(pd.DataFrame(rows))


def cluster_boot_ci(df, zone, rng):
    sub = df if zone == "pooled" else df[df["zone"] == zone]
    if zone == "pooled":
        sub = sub.assign(w_a=centered(sub, "w_a"), w_b=centered(sub, "w_b"))
    groups = [g[["w_a", "w_b"]].to_numpy() for _, g in sub.groupby(["batter", "stand"])]
    if len(groups) < 3:
        return np.nan, np.nan
    rs = []
    for _ in range(BOOT):
        pick = np.vstack([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        rs.append(np.corrcoef(pick[:, 0], pick[:, 1])[0, 1])
    return tuple(np.nanpercentile(rs, [2.5, 97.5]))


# ---------- designs ----------

def build_cells(data, k, unit="zone"):
    ids, _, get = UNITS[unit]
    cells = []
    for qi, (y1, y2, y3, y4) in enumerate(QUADS):
        keys = sorted(set(data[y1]) & set(data[y2]) & set(data[y3]) & set(data[y4]))
        for key in keys:
            for z in ids:
                pts = [get(data[y].get(key, {}), z) for y in (y1, y2, y3, y4)]
                if all(p is not None and len(p) >= k for p in pts):
                    cells.append({"quad": f"{y1 % 100}-{y2 % 100}|{y3 % 100}-{y4 % 100}", "qi": qi,
                                  "batter": key[0], "stand": key[1], "zone": z,
                                  "p1": pts[0], "p2": pts[1], "p3": pts[2], "p4": pts[3]})
    return cells


def observed(cells, k):
    rows = []
    for i, c in enumerate(cells):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 0, i]))
        rows.append({"quad": c["quad"], "batter": c["batter"], "stand": c["stand"], "zone": c["zone"],
                     "n1": len(c["p1"]), "n2": len(c["p2"]), "n3": len(c["p3"]), "n4": len(c["p4"]),
                     "w_a": fixed_k_w2d(c["p1"], c["p2"], k, rng),
                     "w_b": fixed_k_w2d(c["p3"], c["p4"], k, rng)})
    return pd.DataFrame(rows)


def naive(data, unit="zone"):
    """The w2d_zone_corr.py design on this data: full-sample W2D, overlapping consecutive pairs."""
    ids, _, get = UNITS[unit]
    pairs = zg.PAIRS
    rows = []
    for (y1, y2) in pairs:
        for key in sorted(set(data[y1]) & set(data[y2])):
            for z in ids:
                a, b = get(data[y1][key], z), get(data[y2][key], z)
                if a is None or b is None or len(a) < NAIVE_MIN or len(b) < NAIVE_MIN:
                    continue
                w = ot.emd2(np.full(len(a), 1 / len(a)), np.full(len(b), 1 / len(b)), ot.dist(a, b, metric="euclidean"))
                rows.append({"pair": f"{y1}-{y2}", "batter": key[0], "stand": key[1], "zone": z,
                             "n_min": min(len(a), len(b)), "w2d": float(w)})
    full = pd.DataFrame(rows)
    piv = full.pivot_table(index=["batter", "stand", "zone"], columns="pair", values="w2d")
    xy = []
    for p, q in zip(piv.columns[:-1], piv.columns[1:]):
        sub = piv[[p, q]].dropna().reset_index()
        xy.append(pd.DataFrame({"zone": sub["zone"], "quad": f"{p}|{q}", "w_a": sub[p], "w_b": sub[q]}))
    xy = pd.concat(xy, ignore_index=True)
    return full, xy


# ---------- output ----------

def plot(obs, summary, null_r, k, path, unit="zone"):
    ids, labels, _ = UNITS[unit]
    zones = [z for z in ids if summary.loc[summary["zone"] == str(z), "cells"].iloc[0] >= MIN_CELLS]
    fig, axes = plt.subplots(2, len(zones) + 1, figsize=(4.2 * (len(zones) + 1), 8))
    for j, z in enumerate(zones + ["pooled"]):
        s = summary[summary["zone"] == str(z)].iloc[0]
        ax = axes[0, j]
        sub = obs if z == "pooled" else obs[obs["zone"] == z]
        x = centered(obs, "w_a") if z == "pooled" else sub["w_a"]
        y = centered(obs, "w_b") if z == "pooled" else sub["w_b"]
        ax.scatter(x, y, s=12, alpha=0.4)
        ax.set_title(f"{'pooled (centered)' if z == 'pooled' else labels[z]}\n"
                     f"r = {s['r_obs']:.2f}, n = {int(s['cells'])}")
        ax.set_xlabel("W2D 1st pair")
        ax.set_ylabel("W2D 2nd pair")
        ax = axes[1, j]
        ax.hist(null_r[str(z)], bins=30, color="0.7", label="no-change null")
        ax.axvline(s["r_obs"], color="red", label=f"observed (p = {s['p_perm']:.3f})")
        ax.set_xlabel("Pearson r")
        ax.legend(fontsize=8)
    fig.suptitle(f"Year-to-year W2D stability, K = {k}, non-overlapping season pairs", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--statcast-dir", type=Path, default=zg.DEFAULT_STATCAST_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--unit", choices=list(UNITS), default="zone", help="single zones or zone groups")
    parser.add_argument("--k", type=int, default=30, help="balls per subsample")
    parser.add_argument("--nb", type=int, default=NB, help="null replicates")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    t0 = time.time()
    k = args.k
    tag = f"k{k}" if args.unit == "zone" else f"groups_k{k}"
    tables, figures, logs = (args.out_dir / d for d in ("tables", "figures", "logs"))
    for d in (tables, figures, logs):
        d.mkdir(parents=True, exist_ok=True)

    df = pd.concat([zg.load_season(args.statcast_dir, y) for y in zg.SEASONS], ignore_index=True)
    sd_ev, sd_la = df["launch_speed"].std(), df["launch_angle"].std()
    data = zg.build_data(df, sd_ev, sd_la)
    print(f"loaded {len(df):,} batted balls; SD_EV={sd_ev:.2f} mph, SD_LA={sd_la:.2f} deg")

    cells = build_cells(data, k, args.unit)
    obs = observed(cells, k)
    r_obs = corr_table(obs)
    print(f"{len(cells)} cells; observed done ({time.time() - t0:.0f}s)")

    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(cells,)) as ex:
        nulls = list(ex.map(null_replicate, [(rep, k) for rep in range(args.nb)]))
    null_r = {str(key): np.array([n[key] for n in nulls]) for key in r_obs}
    print(f"null done ({time.time() - t0:.0f}s)")

    full, naive_xy = naive(data, args.unit)
    r_naive = corr_table(naive_xy)
    r_naive_n = corr_table(full.assign(quad=full["pair"], w_a=full["w2d"], w_b=full["n_min"]))

    rng = np.random.default_rng(np.random.SeedSequence([SEED, 2]))
    rows = []
    for key in UNITS[args.unit][0] + ["pooled"]:
        sub = obs if key == "pooled" else obs[obs["zone"] == key]
        nz = null_r[str(key)]
        tested = len(sub) >= MIN_CELLS
        lo, hi = cluster_boot_ci(obs, key, rng) if tested else (np.nan, np.nan)
        rows.append({"zone": str(key), "cells": len(sub), "batter_sides": sub.groupby(["batter", "stand"]).ngroups,
                     "r_obs": r_obs[key], "r_obs_ci_lo": lo, "r_obs_ci_hi": hi,
                     "spearman_obs": spearmanr(sub["w_a"], sub["w_b"])[0] if key != "pooled" and len(sub) >= 3 else np.nan,
                     "r_null_mean": np.nanmean(nz), "r_null_p95": np.nanpercentile(nz, 95),
                     "r_excess": r_obs[key] - np.nanmean(nz),
                     "p_perm": (np.sum(nz >= r_obs[key]) + 1) / (len(nz) + 1) if tested else np.nan,
                     "r_naive": r_naive[key], "naive_cells": len(naive_xy) if key == "pooled" else int((naive_xy["zone"] == key).sum()),
                     "r_naive_w2d_vs_n": r_naive_n[key]})
    summary = pd.DataFrame(rows)

    col = {"zone": "group"} if args.unit == "group" else {}
    obs.rename(columns=col).to_csv(tables / f"w2d_stability_cells_{tag}.csv", index=False)
    summary.rename(columns=col).to_csv(tables / f"w2d_stability_summary_{tag}.csv", index=False)
    pd.DataFrame(null_r).to_csv(tables / f"w2d_stability_null_r_{tag}.csv", index=False)
    plot(obs, summary, null_r, k, figures / f"w2d_stability_{tag}.png", args.unit)
    statcast_dir = ("<workspace>/07_Datasets/01_Statcast/raw/pitch_by_pitch"
                    if args.statcast_dir == zg.DEFAULT_STATCAST_DIR else args.statcast_dir.name)
    settings = {"unit": args.unit, "K": k, "R": R, "NB": args.nb, "boot": BOOT, "min_cells": MIN_CELLS, "naive_min": NAIVE_MIN,
                "seed": SEED, "quads": QUADS, "zones_mirrored": "L: z' = 6 - z (zone 1 = pull line)",
                "sd_ev": sd_ev, "sd_la": sd_la, "statcast_dir": statcast_dir, "batted_balls": len(df),
                "cells": len(cells), "seconds": round(time.time() - t0)}
    (logs / f"w2d_stability_settings_{tag}.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(summary.round(3).to_string(index=False))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
