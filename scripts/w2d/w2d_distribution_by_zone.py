"""
Distribution of year-to-year Wasserstein distance (W2D) per zone (1-5).
- For each consecutive season pair (21-22, 22-23, 23-24, 24-25),
- compute the per-zone W2D for every qualifying batter and pool them,
- then report the W2D distribution per zone (histogram + summary statistics).
z-scores use the batter's full-season EV/LA mean and SD.
"""
import pandas as pd
import numpy as np
import ot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from _paths import ensure_directories, PROCESSED_DATA_DIR, RAW_DATA_DIR, W2D_FIGURES_DIR

NOISE_REPS = 5           # noise (bootstrap) W2D draws per cell
B = 200                  # number of permutations
ALPHA = 0.05


def load_year(year):
    df = pd.read_parquet(RAW_DATA_DIR / f'statcast_{year}_raw.parquet')
    df = df[~df['des'].str.contains('bunt', case=False, na=False)]
    df = df.dropna(subset=['launch_speed', 'launch_angle', 'hc_x', 'hc_y'])
    df['spray_angle'] = np.round(
        np.degrees(np.arctan((df['hc_x'] - 125.42) / (198.27 - df['hc_y']))) * 0.75, 1)
    df['spray_zone'] = pd.cut(df['spray_angle'], bins=[-45, -27, -9, 9, 27, 45],
                              labels=[1, 2, 3, 4, 5], include_lowest=True)
    return df


def emd(a, b):
    M = ot.dist(a, b, metric='euclidean')
    return ot.emd2(np.ones(len(a)) / len(a), np.ones(len(b)) / len(b), M)


def zpts(s, ev_m, ev_s, la_m, la_s):
    x = (s['launch_speed'].values - ev_m) / ev_s if ev_s > 0 else s['launch_speed'].values * 0
    y = (s['launch_angle'].values - la_m) / la_s if la_s > 0 else s['launch_angle'].values * 0
    return np.column_stack([x, y])


def main():
    ensure_directories()

    # Minimum batted balls per zone (lower for the sparse edge zones 1 and 5, higher for the middle zones 2-4)
    min_zone_bbe = {1: 30, 2: 50, 3: 50, 4: 50, 5: 30}
    rng = np.random.default_rng(0)

    pairs = [(2021, 2022), (2022, 2023), (2023, 2024), (2024, 2025)]
    zones = [1, 2, 3, 4, 5]


    dfs = {y: load_year(y) for y in range(2021, 2026)}
    for y in dfs:
        print(f"{y}: {len(dfs[y]):,} batted balls")


    # === W2D per zone (observed + noise) ===
    records = []       # observed: season N vs season N+1
    noise_records = [] # noise: bootstrap pairs of the same sizes within one season
    for yr1, yr2 in pairs:
        a, b = dfs[yr1], dfs[yr2]
        common = set(a['batter'].unique()) & set(b['batter'].unique())
        pname = f'{yr1 % 100}-{yr2 % 100}'
        for bid in common:
            aa = a[a['batter'] == bid]
            bb = b[b['batter'] == bid]
            if len(aa) == 0 or len(bb) == 0:
                continue
            evm1, evs1 = aa['launch_speed'].mean(), aa['launch_speed'].std()
            lam1, las1 = aa['launch_angle'].mean(), aa['launch_angle'].std()
            evm2, evs2 = bb['launch_speed'].mean(), bb['launch_speed'].std()
            lam2, las2 = bb['launch_angle'].mean(), bb['launch_angle'].std()
            name = aa['batter_name'].iloc[0] if pd.notna(aa['batter_name'].iloc[0]) else str(bid)
            for z in zones:
                s1 = aa[aa['spray_zone'] == z]
                s2 = bb[bb['spray_zone'] == z]
                n1, n2 = len(s1), len(s2)
                if n1 < min_zone_bbe[z] or n2 < min_zone_bbe[z]:
                    continue
                P1 = zpts(s1, evm1, evs1, lam1, las1)
                P2 = zpts(s2, evm2, evs2, lam2, las2)
                # Observed W2D
                w2d = emd(P1, P2)
                # Noise W2D: bootstrap pairs of sizes n1, n2 within one season (no-change reference)
                for _ in range(NOISE_REPS):
                    src = P1 if rng.random() < 0.5 else P2
                    i1 = rng.integers(0, len(src), n1)
                    i2 = rng.integers(0, len(src), n2)
                    noise_records.append({'zone': z, 'w2d': emd(src[i1], src[i2])})
                # Permutation p-value: pool both seasons, re-split into n1, n2 (H0: both seasons have the same distribution)
                pool = np.vstack([P1, P2]); npool = len(pool)
                null = np.empty(B)
                for k in range(B):
                    idx = rng.permutation(npool)
                    null[k] = emd(pool[idx[:n1]], pool[idx[n1:n1 + n2]])
                p = (np.sum(null >= w2d) + 1) / (B + 1)
                records.append({'pair': pname, 'batter_id': bid, 'batter_name': name,
                                'zone': z, 'n1': n1, 'n2': n2, 'w2d': w2d, 'p': p})

    res = pd.DataFrame(records)
    noise = pd.DataFrame(noise_records)

    # === BH-FDR adjustment (over all cells) ===
    res = res.sort_values('p').reset_index(drop=True)
    m = len(res)
    res['q'] = (res['p'] * m / np.arange(1, m + 1))[::-1].cummin()[::-1].clip(upper=1.0)
    res['changed'] = res['q'] < ALPHA

    res.to_csv(PROCESSED_DATA_DIR / 'w2d_distribution_by_zone.csv', index=False)
    print(f"\nObserved records: {len(res)}, Noise records: {len(noise)}")

    # === Per-zone summary (observed vs noise + permutation p-value) ===
    print("\n=== Per-zone W2D summary (obs = year to year, noise = within-season bootstrap) ===")
    print(f"{'zone':>5} {'n':>6} {'obs_mean':>9} {'obs_med':>8} {'noise_mean':>11} {'noise_p95':>10} "
          f"{'obs>p95%':>9} {'p<.05%':>8} {'FDR chg':>8}")
    print("-" * 84)
    for z in zones:
        zd = res[res['zone'] == z]
        obs = zd['w2d']
        nz = noise[noise['zone'] == z]['w2d']
        p95 = nz.quantile(0.95)
        frac_above = (obs > p95).mean() * 100
        frac_sig = (zd['p'] < 0.05).mean() * 100
        print(f"{z:>5} {len(obs):>6} {obs.mean():>9.3f} {obs.median():>8.3f} "
              f"{nz.mean():>11.3f} {p95:>10.3f} {frac_above:>8.1f}% {frac_sig:>7.1f}% "
              f"{int(zd['changed'].sum()):>8}")

    print(f"\nOverall: mean permutation p={res['p'].mean():.3f}, share p<0.05={100*(res['p']<0.05).mean():.1f}%, "
          f"FDR-significant (changed) cells={int(res['changed'].sum())}/{m}")

    # === Plot: per-zone histograms (observed + noise overlay) ===
    plt.rcParams.update({'font.size': 15, 'axes.titlesize': 18, 'axes.labelsize': 16,
                         'legend.fontsize': 13, 'xtick.labelsize': 13, 'ytick.labelsize': 13})

    fig, axes = plt.subplots(2, 3, figsize=(22, 13))
    axes = axes.ravel()

    # Same x-axis range for every zone (easier comparison)
    xmax = max(res['w2d'].max(), noise['w2d'].max()) * 1.02

    for i, z in enumerate(zones):
        ax = axes[i]
        obs = res[res['zone'] == z]['w2d']
        nz = noise[noise['zone'] == z]['w2d']
        p95 = nz.quantile(0.95)
        ax.hist(obs, bins=35, color='steelblue', alpha=0.7, density=True, label='Observed (YtY)')
        ax.hist(nz, bins=35, color='orange', alpha=0.5, density=True, label='Noise (within-season)')
        ax.axvline(obs.median(), color='navy', ls='--', lw=2.5, label=f'obs median = {obs.median():.3f}')
        ax.axvline(p95, color='red', ls=':', lw=2.5, label=f'noise p95 = {p95:.3f}')
        ax.set_title(f'Zone {z}  (n={len(obs)}, min bbe={min_zone_bbe[z]})', fontweight='bold')
        ax.set_xlabel('Wasserstein distance (Year N → N+1)')
        ax.set_ylabel('Density')
        ax.set_xlim(0, xmax)
        ax.legend(loc='upper right', framealpha=0.9)
        ax.grid(True, alpha=0.25)

    # Leave the 6th panel empty (only 5 zones)
    axes[5].axis('off')

    thr_label = f"1,5={min_zone_bbe[1]}_2,3,4={min_zone_bbe[2]}"
    plt.suptitle(f'Year-to-Year Batted-Ball W2D: Observed vs Noise Floor by Zone  (min bbe: {thr_label})',
                 fontsize=21, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(W2D_FIGURES_DIR / f'w2d_distribution_by_zone ({thr_label}).png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nSaved: w2d_distribution_by_zone ({thr_label}).png, w2d_distribution_by_zone.csv")


if __name__ == "__main__":
    main()
