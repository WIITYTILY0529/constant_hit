"""Year-to-year W2D within overlapping groups of adjacent spray zones.

Spec approved by the user on 2026-12-05 (documented in status.md):
- Data: shared Statcast (07_Datasets), regular season only (game_type R), 2021-2025.
- Units: EV and LA divided by one league SD each, pooled over 2021-2025.
- Unit of analysis: batter x batting side (switch hitters split).
- Five 18-degree zones; left-handed batters mirrored (z' = 6 - z), so zone 1 is
  the pull line. Groups: G1 = 5&4 (oppo side), G2 = 4&3, G3 = 3&2, G4 = 2&1 (pull).
- Eligible cell: at least K balls in the group in both seasons of a pair.
- Statistic T: mean of R W2Ds between K-ball subsamples.
- Main test (self vs others): is a batter's season N+1 closer to their own season N
  than other same-side batters' season N+1 is? Overlap across groups is handled
  with a min-p correction that treats each reference batter as a pseudo-self.
- Change test (beside it): season labels permuted within each zone, the same
  permutation for all groups, B permutations, Westfall-Young min-p across groups.
- Self-vs-others p-values are parametric (decided 2026-12-05 after the first run
  showed rank p-values cannot fall below 1/(reference batters + 1)): log-normal
  predictive tail of d_self against the reference distances; the overlap correction
  is its multivariate-normal analogue, with the correlation across groups estimated
  from the pseudo-selves. Rank-based p-values are kept beside them.
- Across season pairs: Cauchy combination with each p capped at 0.9 (plain Cauchy
  collapses to ~1 when one p is near 1). BH-FDR across batters, separately for each group.
- Baselines: within-season split-half noise, other batters, league shift.
"""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.stats import multivariate_normal, norm, t as student_t

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STATCAST_DIR = PROJECT_ROOT.parents[1] / "07_Datasets" / "01_Statcast" / "raw" / "pitch_by_pitch"
DEFAULT_OUT_DIR = PROJECT_ROOT / "outputs" / "zone_groups"
NAMES_FILE = PROJECT_ROOT / "data" / "raw" / "19-25bbe.csv"

SEASONS = [2021, 2022, 2023, 2024, 2025]
PAIRS = [(2021, 2022), (2022, 2023), (2023, 2024), (2024, 2025)]
SPRAY_BINS = [-45, -27, -9, 9, 27, 45]
GROUPS = {1: (5, 4), 2: (4, 3), 3: (3, 2), 4: (2, 1)}
GROUP_LABELS = {1: "G1 5&4 (oppo)", 2: "G2 4&3", 3: "G3 3&2", 4: "G4 2&1 (pull)"}
K = 100          # balls per subsample
R = 10           # subsamples averaged in T
B = 1000         # permutations in the change test
LEAGUE_REPS = 200
ALPHA = 0.05
CAUCHY_CAP = 0.9  # p-values above this are capped before Cauchy combination
SEED = 0
COLUMNS = ["game_type", "batter", "stand", "des", "launch_speed", "launch_angle", "hc_x", "hc_y"]

_DATA = None  # season -> {(batter, stand): {zone: (n, 2) array}}, set in each worker


# ---------- data ----------

def load_season(statcast_dir: Path, year: int) -> pd.DataFrame:
    files = sorted((statcast_dir / str(year)).glob("*/statcast_*.parquet"))
    frames = [pd.read_parquet(f, columns=COLUMNS) for f in files]
    df = pd.concat([f for f in frames if len(f)], ignore_index=True)  # off-season months are empty
    df = df[df["game_type"] == "R"]
    df = df[~df["des"].str.contains("bunt", case=False, na=False)]
    df = df.dropna(subset=["launch_speed", "launch_angle", "hc_x", "hc_y"])
    df = df[df["stand"].isin(["L", "R"])].copy()
    spray = np.round(np.degrees(np.arctan((df["hc_x"] - 125.42) / (198.27 - df["hc_y"]))) * 0.75, 1)
    zone = pd.cut(spray, bins=SPRAY_BINS, labels=[1, 2, 3, 4, 5], include_lowest=True)
    df = df[zone.notna()].copy()
    df["zone"] = zone[zone.notna()].astype(int)
    df.loc[df["stand"] == "L", "zone"] = 6 - df.loc[df["stand"] == "L", "zone"]  # zone 1 = pull line
    df["season"] = year
    return df[["season", "batter", "stand", "zone", "launch_speed", "launch_angle"]]


def build_data(df: pd.DataFrame, sd_ev: float, sd_la: float) -> dict:
    pts = np.column_stack([df["launch_speed"].to_numpy() / sd_ev, df["launch_angle"].to_numpy() / sd_la])
    data = {y: {} for y in SEASONS}
    for (season, batter, stand, zone), idx in df.groupby(["season", "batter", "stand", "zone"]).indices.items():
        data[season].setdefault((int(batter), stand), {})[int(zone)] = pts[idx]
    return data


def group_points(zones: dict, g: int) -> np.ndarray:
    parts = [zones[z] for z in GROUPS[g] if z in zones]
    return np.vstack(parts) if parts else np.empty((0, 2))


def n_in_group(zones: dict, g: int) -> int:
    return sum(len(zones[z]) for z in GROUPS[g] if z in zones)


# ---------- statistics ----------

def emd(a: np.ndarray, b: np.ndarray) -> float:
    # Exact W2D for two equal-size samples with uniform weights: the optimal plan is a
    # permutation, so it is an assignment problem. Same value as ot.emd2 (checked to
    # 1e-15) and about 2.5x faster.
    if len(a) != len(b):
        raise ValueError("emd() needs equal-size samples")
    cost = cdist(a, b)
    rows, cols = linear_sum_assignment(cost)
    return float(cost[rows, cols].mean())


def mean_w2d(a: np.ndarray, b: np.ndarray, rng, reps: int = R) -> float:
    return float(np.mean([emd(a[rng.choice(len(a), K, replace=False)],
                              b[rng.choice(len(b), K, replace=False)]) for _ in range(reps)]))


def cauchy_combine(p, cap: float = CAUCHY_CAP) -> float:
    p = np.minimum(np.clip(np.asarray(p, float), 1e-15, 1.0), cap)
    t = np.mean(np.tan((0.5 - p) * np.pi))
    return float(0.5 - np.arctan(t) / np.pi)


def bh(p) -> np.ndarray:
    p = np.asarray(p, float)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p)
    q = p[order] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1].clip(max=1.0)
    out = np.empty(m)
    out[order] = q
    return out


def predictive_p(x: float, ref: np.ndarray) -> float:
    """Lower-tail p of log(x) as a new draw from the log-normal fitted to ref (Student t)."""
    logs = np.log(ref)
    n = len(logs)
    return float(student_t.cdf((np.log(x) - logs.mean()) / (logs.std(ddof=1) * np.sqrt(1 + 1 / n)), df=n - 1))


def mvn_min_p_adjust(p: dict, corr: np.ndarray, groups: list) -> dict:
    """P(min over groups of p <= observed p_g) for correlated normal scores."""
    if len(groups) == 1:
        return {groups[0]: p[groups[0]]}
    eigval, eigvec = np.linalg.eigh(corr)
    corr = eigvec @ np.diag(np.clip(eigval, 1e-6, None)) @ eigvec.T
    d = np.sqrt(np.diag(corr))
    corr = corr / np.outer(d, d)
    out = {}
    for g in groups:
        q = norm.ppf(max(p[g], 1e-300))
        all_above = multivariate_normal(mean=np.zeros(len(groups)), cov=corr).cdf(np.full(len(groups), -q))
        out[g] = float(np.clip(1 - all_above, p[g], 1.0))
    return out


def task_rng(*parts) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([SEED, *parts]))


def init_worker(data):
    global _DATA
    _DATA = data


# ---------- tests (run in worker processes) ----------

def change_test(args):
    """Permutation test of 'no change' for one batter-side and season pair."""
    pair_idx, key, groups = args
    y1, y2 = PAIRS[pair_idx]
    a_zones, b_zones = _DATA[y1][key], _DATA[y2][key]
    rng = task_rng(1, pair_idx, key[0], 0 if key[1] == "L" else 1)
    zones = sorted({z for g in groups for z in GROUPS[g]})
    pools = {z: np.vstack([a_zones.get(z, np.empty((0, 2))), b_zones.get(z, np.empty((0, 2)))]) for z in zones}
    n_a = {z: len(a_zones.get(z, ())) for z in zones}

    def stats(split):
        return [mean_w2d(np.vstack([split[z][0] for z in GROUPS[g]]),
                         np.vstack([split[z][1] for z in GROUPS[g]]), rng) for g in groups]

    observed = {z: (pools[z][:n_a[z]], pools[z][n_a[z]:]) for z in zones}
    values = np.empty((B + 1, len(groups)))
    values[0] = stats(observed)
    for b in range(1, B + 1):
        split = {}
        for z in zones:
            perm = rng.permutation(len(pools[z]))
            split[z] = (pools[z][perm[:n_a[z]]], pools[z][perm[n_a[z]:]])
        values[b] = stats(split)

    # p for every draw (observed = row 0): share of draws at least as large
    p_all = np.empty_like(values)
    for j in range(len(groups)):
        s = np.sort(values[:, j])
        p_all[:, j] = (B + 1 - np.searchsorted(s, values[:, j], side="left")) / (B + 1)
    min_p = p_all.min(axis=1)
    rows = []
    for j, g in enumerate(groups):
        rows.append({"pair": f"{y1}-{y2}", "batter": key[0], "stand": key[1], "group": g,
                     "n1": n_in_group(a_zones, g), "n2": n_in_group(b_zones, g),
                     "w2d_obs": values[0, j], "null_mean": values[1:, j].mean(),
                     "null_p95": np.quantile(values[1:, j], 0.95),
                     "p_raw": p_all[0, j], "p_adj": float(np.mean(min_p <= p_all[0, j]))})
    return rows


def self_vs_others(args):
    """Rank of a batter's own season-to-season W2D among same-side reference batters."""
    pair_idx, key, groups, refs = args  # refs: {group: [reference keys, excluding key]}
    y1, y2 = PAIRS[pair_idx]
    rng = task_rng(2, pair_idx, key[0], 0 if key[1] == "L" else 1)
    own_n = _DATA[y1][key]
    d = {}
    for g in groups:
        base = group_points(own_n, g)
        cands = [key] + refs[g]
        d[g] = dict(zip(cands, [mean_w2d(base, group_points(_DATA[y2][c], g), rng) for c in cands]))

    # per-group rank p for every candidate: share of candidates at least as close
    p = {}
    for g in groups:
        vals = np.array(list(d[g].values()))
        s = np.sort(vals)
        p[g] = dict(zip(d[g].keys(), np.searchsorted(s, vals, side="right") / len(vals)))
    pseudo = set.intersection(*(set(refs[g]) for g in groups)) | {key}
    min_p = np.array([min(p[g][c] for g in groups) for c in pseudo])

    # parametric version: each candidate scored against the other references (leave-one-out)
    pseudo_refs = sorted(pseudo - {key})
    par = {g: predictive_p(d[g][key], np.array([d[g][r] for r in refs[g]])) for g in groups}
    pseudo_par = {g: np.array([predictive_p(d[g][c], np.array([d[g][r] for r in refs[g] if r != c]))
                               for c in pseudo_refs]) for g in groups}
    scores = np.column_stack([norm.ppf(np.clip(pseudo_par[g], 1e-12, 1 - 1e-12)) for g in groups])
    corr = np.corrcoef(scores, rowvar=False) if len(groups) > 1 else np.ones((1, 1))
    par_adj = mvn_min_p_adjust(par, np.atleast_2d(corr), groups)
    rows = []
    for g in groups:
        others = np.array([v for c, v in d[g].items() if c != key])
        rows.append({"pair": f"{y1}-{y2}", "batter": key[0], "stand": key[1], "group": g,
                     "n1": n_in_group(own_n, g), "n2": n_in_group(_DATA[y2][key], g),
                     "d_self": d[g][key], "d_others_median": float(np.median(others)),
                     "d_others_p05": float(np.quantile(others, 0.05)), "n_refs": len(others),
                     "n_pseudo": len(pseudo), "p_raw": p[g][key],
                     "p_adj": float(np.mean(min_p <= p[g][key])),
                     "p_par_raw": par[g], "p_par_adj": par_adj[g],
                     "pseudo_par_lt_05": int(np.sum(pseudo_par[g] < ALPHA)),
                     "pseudo_par_n": len(pseudo_refs)})
    return rows


# ---------- baselines (main process) ----------

def split_half_noise(data) -> pd.DataFrame:
    rows = []
    for y in SEASONS:
        for key, zones in data[y].items():
            for g in GROUPS:
                pts = group_points(zones, g)
                if len(pts) < 2 * K:
                    continue
                rng = task_rng(3, y, key[0], 0 if key[1] == "L" else 1, g)
                vals = []
                for _ in range(R):
                    idx = rng.permutation(len(pts))
                    vals.append(emd(pts[idx[:K]], pts[idx[K:2 * K]]))
                rows.append({"season": y, "batter": key[0], "stand": key[1], "group": g,
                             "n": len(pts), "w2d_noise": float(np.mean(vals))})
    return pd.DataFrame(rows)


def league_shift(data) -> pd.DataFrame:
    rows = []
    for i, (y1, y2) in enumerate(PAIRS):
        for g in GROUPS:
            a = np.vstack([group_points(z, g) for z in data[y1].values()])
            b = np.vstack([group_points(z, g) for z in data[y2].values()])
            rng = task_rng(4, i, g)
            noise = []
            for _ in range(LEAGUE_REPS):
                idx = rng.choice(len(a), 2 * K, replace=False)
                noise.append(emd(a[idx[:K]], a[idx[K:]]))
            rows.append({"pair": f"{y1}-{y2}", "group": g, "n1": len(a), "n2": len(b),
                         "w2d_league": mean_w2d(a, b, rng, reps=LEAGUE_REPS),
                         "w2d_league_noise": float(np.mean(noise))})
    return pd.DataFrame(rows)


# ---------- summaries ----------

def combine_pairs(cells: pd.DataFrame, test: str, col: str) -> pd.DataFrame:
    comb = (cells.groupby(["batter", "stand", "group"])
            .agg(n_pairs=(col, "size"), p_comb=(col, cauchy_combine))
            .reset_index())
    comb["q"] = np.nan
    for g in GROUPS:
        m = comb["group"] == g
        comb.loc[m, "q"] = bh(comb.loc[m, "p_comb"])
    comb["significant"] = comb["q"] < ALPHA
    comb["test"] = test
    return comb


def summarize(svo, chg, svo_comb, chg_comb, noise, league) -> pd.DataFrame:
    noise_key = noise.set_index(["season", "batter", "stand", "group"])["w2d_noise"]
    svo = svo.copy()
    svo["season1"] = svo["pair"].str[:4].astype(int)
    svo["noise_n"] = [noise_key.get((s, b, st, g), np.nan)
                      for s, b, st, g in svo[["season1", "batter", "stand", "group"]].itertuples(index=False)]
    rows = []
    for g in GROUPS:
        s, c = svo[svo["group"] == g], chg[chg["group"] == g]
        sc, cc = svo_comb[svo_comb["group"] == g], chg_comb[chg_comb["group"] == g]
        lg = league[league["group"] == g]
        matched = s.dropna(subset=["noise_n"])
        rows.append({
            "group": GROUP_LABELS[g],
            "cells": len(s),
            "batters": len(sc),
            "d_self_mean": s["d_self"].mean(),
            "d_others_median_mean": s["d_others_median"].mean(),
            "noise_matched_cells": len(matched),
            "d_self_mean_matched": matched["d_self"].mean(),
            "split_half_noise_mean_matched": matched["noise_n"].mean(),
            "change_null_mean": c["null_mean"].mean(),
            "league_shift_mean": lg["w2d_league"].mean(),
            "league_noise_mean": lg["w2d_league_noise"].mean(),
            "svo_share_p_raw_lt_05": (s["p_raw"] < ALPHA).mean(),
            "svo_share_p_adj_lt_05": (s["p_adj"] < ALPHA).mean(),
            "svo_share_p_par_raw_lt_05": (s["p_par_raw"] < ALPHA).mean(),
            "svo_share_p_par_adj_lt_05": (s["p_par_adj"] < ALPHA).mean(),
            "svo_pseudo_calibration_lt_05": s["pseudo_par_lt_05"].sum() / s["pseudo_par_n"].sum(),
            "svo_spearman_rank_vs_par_p": s[["p_raw", "p_par_raw"]].corr(method="spearman").iloc[0, 1],
            "svo_cells_bh_sig_pair": int((s["q_pair"] < ALPHA).sum()),
            "svo_batters_bh_sig": int(sc["significant"].sum()),
            "chg_share_p_raw_lt_05": (c["p_raw"] < ALPHA).mean(),
            "chg_share_p_adj_lt_05": (c["p_adj"] < ALPHA).mean(),
            "chg_cells_bh_sig_pair": int((c["q_pair"] < ALPHA).sum()),
            "chg_batters_bh_sig": int(cc["significant"].sum()),
            "svo_spearman_n_vs_p": s[["p_raw"]].assign(n=s[["n1", "n2"]].min(axis=1)).corr(method="spearman").iloc[0, 1],
            "chg_spearman_n_vs_p": c[["p_raw"]].assign(n=c[["n1", "n2"]].min(axis=1)).corr(method="spearman").iloc[0, 1],
        })
    return pd.DataFrame(rows)


def plot_distributions(svo, noise, path):
    colors = {"self": "#257de0", "others": "#f47230", "noise": "#00b894"}
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharex=True, sharey=True)
    for ax, g in zip(axes, GROUPS):
        s = svo[svo["group"] == g]
        bins = np.linspace(0, max(svo["d_others_median"].max(), svo["d_self"].max()) * 1.02, 40)
        ax.hist(noise.loc[noise["group"] == g, "w2d_noise"], bins=bins, density=True, histtype="step",
                lw=2, color=colors["noise"], label="split-half noise (same season)")
        ax.hist(s["d_self"], bins=bins, density=True, histtype="step", lw=2, color=colors["self"],
                label="own season N vs N+1")
        ax.hist(s["d_others_median"], bins=bins, density=True, histtype="step", lw=2, color=colors["others"],
                label="season N vs other batters' N+1 (median)")
        ax.set_title(GROUP_LABELS[g], color="#191919")
        ax.set_xlabel("W2D (league SD units), K=100", color="#666666")
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("density", color="#666666")
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("Year-to-year W2D by zone group, against baselines", color="#191919")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pvalues(svo, chg, path):
    fig, axes = plt.subplots(2, 4, figsize=(16, 6.5), sharex=True)
    bins = np.linspace(0, 1, 21)
    for row, (df, label, color) in enumerate([(svo, "self vs others", "#257de0"), (chg, "change test", "#f47230")]):
        for ax, g in zip(axes[row], GROUPS):
            p = df.loc[df["group"] == g, "p_raw"]
            ax.hist(p, bins=bins, color=color, edgecolor="white", lw=2)
            ax.axhline(len(p) / 20, color="#666666", ls="--", lw=1, label="uniform (no effect)")
            ax.set_title(f"{GROUP_LABELS[g]}: {label}", color="#191919", fontsize=10)
            ax.grid(axis="y", color="#e6e6e6", lw=0.8)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        axes[row][0].set_ylabel("cells", color="#666666")
    for ax in axes[1]:
        ax.set_xlabel("raw p-value", color="#666666")
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.suptitle("Per-cell p-values (batter x side x season pair); small = consistent (top) or changed (bottom)",
                 color="#191919")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------- main ----------

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--statcast-dir", type=Path, default=DEFAULT_STATCAST_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--max-batters", type=int, default=None,
                        help="Smoke runs only: test the first N eligible batter-sides per pair.")
    args = parser.parse_args()
    t0 = time.time()
    tables, figures, logs = (args.out_dir / d for d in ("tables", "figures", "logs"))
    for d in (tables, figures, logs):
        d.mkdir(parents=True, exist_ok=True)

    df = pd.concat([load_season(args.statcast_dir, y) for y in SEASONS], ignore_index=True)
    sd_ev, sd_la = df["launch_speed"].std(), df["launch_angle"].std()
    data = build_data(df, sd_ev, sd_la)
    print(f"loaded {len(df):,} batted balls; SD_EV={sd_ev:.2f} mph, SD_LA={sd_la:.2f} deg")

    svo_tasks, chg_tasks = [], []
    for i, (y1, y2) in enumerate(PAIRS):
        keys = sorted(set(data[y1]) & set(data[y2]))
        elig = {k: [g for g in GROUPS if n_in_group(data[y1][k], g) >= K and n_in_group(data[y2][k], g) >= K]
                for k in keys}
        elig = {k: gs for k, gs in elig.items() if gs}
        if args.max_batters:
            elig = dict(list(elig.items())[:args.max_batters])
        ref_pool = {(side, g): [k for k, z in data[y2].items() if k[1] == side and n_in_group(z, g) >= K]
                    for side in ("L", "R") for g in GROUPS}
        for k, gs in elig.items():
            chg_tasks.append((i, k, gs))
            svo_tasks.append((i, k, gs, {g: [r for r in ref_pool[(k[1], g)] if r != k] for g in gs}))
        print(f"{y1}-{y2}: {len(elig)} batter-sides, {sum(map(len, elig.values()))} cells")

    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(data,)) as ex:
        svo = pd.DataFrame([r for rows in ex.map(self_vs_others, svo_tasks, chunksize=4) for r in rows])
        print(f"self vs others done ({time.time() - t0:.0f}s)")
        chg = pd.DataFrame([r for rows in ex.map(change_test, chg_tasks, chunksize=2) for r in rows])
        print(f"change test done ({time.time() - t0:.0f}s)")
    noise = split_half_noise(data)
    league = league_shift(data)

    svo_comb = combine_pairs(svo, "self_vs_others", "p_par_adj")
    chg_comb = combine_pairs(chg, "change", "p_adj")
    for df_, col in ((svo, "p_par_adj"), (chg, "p_adj")):
        df_["q_pair"] = np.nan
        for (pair, g), idx in df_.groupby(["pair", "group"]).groups.items():
            df_.loc[idx, "q_pair"] = bh(df_.loc[idx, col])
    summary = summarize(svo, chg, svo_comb, chg_comb, noise, league)

    if NAMES_FILE.exists():
        names = pd.read_csv(NAMES_FILE, usecols=["player_id", "player_name"]).drop_duplicates("player_id")
        names = names.set_index("player_id")["player_name"]
        for df_ in (svo, chg, svo_comb, chg_comb):
            df_.insert(1, "batter_name", df_["batter"].map(names))

    svo.to_csv(tables / "zone_group_self_vs_others.csv", index=False)
    chg.to_csv(tables / "zone_group_change_test.csv", index=False)
    pd.concat([svo_comb, chg_comb]).to_csv(tables / "zone_group_combined.csv", index=False)
    noise.to_csv(tables / "zone_group_split_half_noise.csv", index=False)
    league.to_csv(tables / "zone_group_league_shift.csv", index=False)
    summary.to_csv(tables / "zone_group_summary.csv", index=False)
    plot_distributions(svo, noise, figures / "zone_group_w2d_distributions.png")
    plot_pvalues(svo, chg, figures / "zone_group_pvalues.png")
    settings = {"K": K, "R": R, "B": B, "league_reps": LEAGUE_REPS, "alpha": ALPHA, "seed": SEED,
                "cauchy_cap": CAUCHY_CAP, "self_vs_others_p": "log-normal predictive (Student t), MVN min-p",
                "pairs": PAIRS, "groups": GROUPS, "sd_ev": sd_ev, "sd_la": sd_la,
                "statcast_dir": str(args.statcast_dir), "max_batters": args.max_batters,
                "batted_balls": len(df), "seconds": round(time.time() - t0)}
    (logs / "zone_group_w2d_settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(summary.round(3).T)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
