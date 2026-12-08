"""
Year-to-year distribution consistency test, demo for one player (pull/center/oppo).
- Observed W2D: season N vs season N+1
- Noise baseline (option A): W2D of bootstrap pairs of sizes (n1, n2) drawn within one season (no-change reference)
- Permutation null (option B): W2D after pooling both seasons and re-splitting into sizes (n1, n2)
Both references keep the sample sizes at n1, n2, so the finite-sample bias of W2D is matched.
"""
import pandas as pd
import numpy as np
import ot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "w2d" / "figures" / "wasserstein"

PLAYER = 'arráez'   # substring match on batter_name (lowercase, with accent)
B = 500             # number of resamples
rng = np.random.default_rng(42)

pairs = [(2021, 2022), (2022, 2023), (2023, 2024), (2024, 2025)]


def load_year(year):
    df = pd.read_parquet(RAW_DATA_DIR / f'statcast_{year}_raw.parquet')
    df = df[~df['des'].str.contains('bunt', case=False, na=False)]
    df = df.dropna(subset=['launch_speed', 'launch_angle', 'hc_x', 'hc_y'])
    df['spray_angle'] = np.round(
        np.degrees(np.arctan((df['hc_x'] - 125.42) / (198.27 - df['hc_y']))) * 0.75, 1)
    bins = [-45, -27, -9, 9, 27, 45]
    df['spray_zone'] = pd.cut(df['spray_angle'], bins=bins, labels=[1, 2, 3, 4, 5], include_lowest=True)
    return df


dfs = {y: load_year(y) for y in [2021, 2022, 2023, 2024, 2025]}


def emd(a, b):
    M = ot.dist(a, b, metric='euclidean')
    return ot.emd2(np.ones(len(a)) / len(a), np.ones(len(b)) / len(b), M)


def zscore_pts(ev, la, ev_m, ev_s, la_m, la_s):
    x = (ev - ev_m) / ev_s if ev_s > 0 else ev * 0
    y = (la - la_m) / la_s if la_s > 0 else la * 0
    return np.column_stack([x, y])


def get_zones(stand, side):
    if side == 'center':
        return [3]
    if side == 'pull':
        return [4, 5] if stand == 'L' else [1, 2]
    return [1, 2] if stand == 'L' else [4, 5]


def batter_season(df, name_sub):
    sub = df[df['batter_name'].str.contains(name_sub, case=False, na=False)]
    return sub


sides = ['pull', 'center', 'oppo']
fig, axes = plt.subplots(len(sides), len(pairs), figsize=(20, 11))

print(f"{'pair':>6} {'side':>7} {'n1':>5} {'n2':>5} {'W_obs':>8} {'noise_med':>9} {'perm_p':>8} {'verdict':>10}")
print("-" * 70)

for r_i, side in enumerate(sides):
    for c_i, (yr1, yr2) in enumerate(pairs):
        ax = axes[r_i, c_i]
        a_all = batter_season(dfs[yr1], PLAYER)
        b_all = batter_season(dfs[yr2], PLAYER)
        if len(a_all) == 0 or len(b_all) == 0:
            ax.set_title(f'{yr1%100}-{yr2%100} {side}\n(no data)')
            continue
        stand = a_all['stand'].mode().iloc[0]
        zs = get_zones(stand, side)

        # z-score using the full-season EV/LA mean and SD
        evm1, evs1 = a_all['launch_speed'].mean(), a_all['launch_speed'].std()
        lam1, las1 = a_all['launch_angle'].mean(), a_all['launch_angle'].std()
        evm2, evs2 = b_all['launch_speed'].mean(), b_all['launch_speed'].std()
        lam2, las2 = b_all['launch_angle'].mean(), b_all['launch_angle'].std()

        s1 = a_all[a_all['spray_zone'].isin(zs)]
        s2 = b_all[b_all['spray_zone'].isin(zs)]
        n1, n2 = len(s1), len(s2)
        if n1 < 5 or n2 < 5:
            ax.set_title(f'{yr1%100}-{yr2%100} {side}\n(n1={n1},n2={n2} too few)')
            continue

        P1 = zscore_pts(s1['launch_speed'].values, s1['launch_angle'].values, evm1, evs1, lam1, las1)
        P2 = zscore_pts(s2['launch_speed'].values, s2['launch_angle'].values, evm2, evs2, lam2, las2)

        w_obs = emd(P1, P2)

        # Noise baseline (option A): bootstrap pairs of sizes n1, n2 within each season
        noise = []
        for _ in range(B):
            src = P1 if rng.random() < 0.5 else P2
            i1 = rng.integers(0, len(src), n1)
            i2 = rng.integers(0, len(src), n2)
            noise.append(emd(src[i1], src[i2]))
        noise = np.array(noise)

        # Permutation null (option B): pool, then re-split into n1, n2
        pool = np.vstack([P1, P2])
        perm = []
        for _ in range(B):
            idx = rng.permutation(len(pool))
            perm.append(emd(pool[idx[:n1]], pool[idx[n1:n1 + n2]]))
        perm = np.array(perm)
        perm_p = (np.sum(perm >= w_obs) + 1) / (B + 1)

        # Rule: "consistent" if the observed W2D is at or below the 95th percentile of the noise baseline
        noise_p95 = np.percentile(noise, 95)
        verdict = 'consistent' if w_obs <= noise_p95 else 'changed'

        ax.hist(noise, bins=30, alpha=0.5, color='steelblue', label='noise (within)')
        ax.hist(perm, bins=30, alpha=0.4, color='orange', label='perm null')
        ax.axvline(w_obs, color='red', lw=2, label=f'obs={w_obs:.3f}')
        ax.axvline(noise_p95, color='navy', ls='--', lw=1, label='noise p95')
        ax.set_title(f'{yr1%100}-{yr2%100} {side} (n={n1}/{n2})\nperm_p={perm_p:.3f}, {verdict}', fontsize=9)
        if r_i == 0 and c_i == 0:
            ax.legend(fontsize=7)

        print(f"{yr1%100}-{yr2%100:>3} {side:>7} {n1:>5} {n2:>5} {w_obs:>8.3f} "
              f"{np.median(noise):>9.3f} {perm_p:>8.3f} {verdict:>10}")

plt.suptitle(f'Year-to-Year Consistency Test Demo: {PLAYER} (B={B})', fontsize=14)
plt.tight_layout()
plt.savefig(FIGURES_DIR / f'w2d_consistency_demo_{PLAYER}.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"\nSaved: w2d_consistency_demo_{PLAYER}.png")
