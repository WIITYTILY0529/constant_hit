"""
Year-to-year (N -> N+1) distribution consistency check per direction (pull / center / oppo).
- Observed W2D: season N vs season N+1
- Noise distribution: bootstrap pairs of the same sizes (n1, n2) within one season (no-change reference)
- Permutation p-value: pool both seasons, re-split into n1, n2 (H0: both seasons have the same distribution)
z-scores use the batter's full-season EV/LA mean and SD. (A per-direction significance test in place of year-to-year correlation.)
"""
import pandas as pd
import numpy as np
import ot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from _paths import ensure_directories, PROCESSED_DATA_DIR, RAW_DATA_DIR, W2D_FIGURES_DIR

NOISE_REPS = 5     # noise (bootstrap) draws per cell
B = 200            # number of permutations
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


def get_zones(stand, side):
    if side == 'center':
        return [3]
    if side == 'pull':
        return [4, 5] if stand == 'L' else [1, 2]
    return [1, 2] if stand == 'L' else [4, 5]


def main():
    ensure_directories()

    min_bbe = int(input('min bbe per side: '))
    rng = np.random.default_rng(0)

    pairs = [(2021, 2022), (2022, 2023), (2023, 2024), (2024, 2025)]
    sides = ['pull', 'center', 'oppo']


    dfs = {y: load_year(y) for y in range(2021, 2026)}
    for y in dfs:
        print(f"{y}: {len(dfs[y]):,} batted balls")


    records, noise_records = [], []
    for yr1, yr2 in pairs:
        a, b = dfs[yr1], dfs[yr2]
        common = set(a['batter'].unique()) & set(b['batter'].unique())
        pname = f'{yr1 % 100}-{yr2 % 100}'
        cnt = 0
        for bid in common:
            aa = a[a['batter'] == bid]
            bb = b[b['batter'] == bid]
            if len(aa) == 0 or len(bb) == 0:
                continue
            st = aa['stand'].mode().iloc[0] if len(aa['stand'].mode()) else None
            if st not in ('L', 'R'):
                continue
            name = aa['batter_name'].iloc[0] if pd.notna(aa['batter_name'].iloc[0]) else str(bid)
            evm1, evs1 = aa['launch_speed'].mean(), aa['launch_speed'].std()
            lam1, las1 = aa['launch_angle'].mean(), aa['launch_angle'].std()
            evm2, evs2 = bb['launch_speed'].mean(), bb['launch_speed'].std()
            lam2, las2 = bb['launch_angle'].mean(), bb['launch_angle'].std()

            for side in sides:
                zs = get_zones(st, side)
                s1 = aa[aa['spray_zone'].isin(zs)]
                s2 = bb[bb['spray_zone'].isin(zs)]
                n1, n2 = len(s1), len(s2)
                if n1 < min_bbe or n2 < min_bbe:
                    continue
                P1 = zpts(s1, evm1, evs1, lam1, las1)
                P2 = zpts(s2, evm2, evs2, lam2, las2)
                w_obs = emd(P1, P2)

                # Noise (no-change reference)
                for _ in range(NOISE_REPS):
                    src = P1 if rng.random() < 0.5 else P2
                    noise_records.append({'side': side,
                                          'w2d': emd(src[rng.integers(0, len(src), n1)],
                                                     src[rng.integers(0, len(src), n2)])})
                # Permutation p-value
                pool = np.vstack([P1, P2]); npool = len(pool)
                null = np.empty(B)
                for k in range(B):
                    idx = rng.permutation(npool)
                    null[k] = emd(pool[idx[:n1]], pool[idx[n1:n1 + n2]])
                p = (np.sum(null >= w_obs) + 1) / (B + 1)

                records.append({'pair': pname, 'batter_id': bid, 'batter_name': name,
                                'side': side, 'n1': n1, 'n2': n2, 'w_obs': w_obs, 'p': p})
                cnt += 1
        print(f"{pname}: {cnt} cells")

    res = pd.DataFrame(records)
    noise = pd.DataFrame(noise_records)

    # === BH-FDR ===
    res = res.sort_values('p').reset_index(drop=True)
    m = len(res)
    res['q'] = (res['p'] * m / np.arange(1, m + 1))[::-1].cummin()[::-1].clip(upper=1.0)
    res['changed'] = res['q'] < ALPHA
    res.to_csv(PROCESSED_DATA_DIR / 'w2d_distribution_by_side.csv', index=False)

    # === Summary ===
    print(f"\nTotal cells: {m}")
    print(f"\n{'side':>7} {'n':>6} {'obs_mean':>9} {'obs_med':>8} {'noise_mean':>11} {'noise_p95':>10} {'obs>p95%':>9} {'p<.05%':>8} {'FDR_chg':>7}")
    print("-" * 82)
    for side in sides:
        o = res[res['side'] == side]
        nz = noise[noise['side'] == side]['w2d']
        p95 = nz.quantile(0.95)
        print(f"{side:>7} {len(o):>6} {o['w_obs'].mean():>9.3f} {o['w_obs'].median():>8.3f} "
              f"{nz.mean():>11.3f} {p95:>10.3f} {(o['w_obs'] > p95).mean() * 100:>8.1f}% "
              f"{(o['p'] < 0.05).mean() * 100:>7.1f}% {int(o['changed'].sum()):>7}")

    # === Plot ===
    plt.rcParams.update({'font.size': 15, 'axes.titlesize': 18, 'axes.labelsize': 16,
                         'legend.fontsize': 13, 'xtick.labelsize': 13, 'ytick.labelsize': 13})
    fig, axes = plt.subplots(2, 2, figsize=(18, 13))
    axes = axes.ravel()
    xmax = max(res['w_obs'].max(), noise['w2d'].max()) * 1.02

    for i, side in enumerate(sides):
        ax = axes[i]
        o = res[res['side'] == side]['w_obs']
        nz = noise[noise['side'] == side]['w2d']
        p95 = nz.quantile(0.95)
        ax.hist(o, bins=35, color='steelblue', alpha=0.7, density=True, label='Observed (YtY)')
        ax.hist(nz, bins=35, color='orange', alpha=0.5, density=True, label='Noise (within-season)')
        ax.axvline(o.median(), color='navy', ls='--', lw=2.5, label=f'obs median = {o.median():.3f}')
        ax.axvline(p95, color='red', ls=':', lw=2.5, label=f'noise p95 = {p95:.3f}')
        ax.set_title(f'{side.upper()}  (n={len(o)})', fontweight='bold')
        ax.set_xlabel('Wasserstein distance (Year N → N+1)')
        ax.set_ylabel('Density')
        ax.set_xlim(0, xmax)
        ax.legend(loc='upper right', framealpha=0.9)
        ax.grid(True, alpha=0.25)

    # Leave the 4th panel empty (only 3 directions)
    axes[3].axis('off')

    plt.suptitle(f'Pull/Center/Oppo Year-to-Year Consistency: Observed vs Noise (min bbe={min_bbe})',
                 fontsize=19, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(W2D_FIGURES_DIR / f'w2d_distribution_by_side (min_bbe={min_bbe}).png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nSaved: w2d_distribution_by_side (min_bbe={min_bbe}).png, w2d_distribution_by_side.csv")


if __name__ == "__main__":
    main()
