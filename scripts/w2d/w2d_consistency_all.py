"""
Year-to-year distribution consistency test for all batters (pull/center/oppo).
- Fix the sample size at K by subsampling: removes the sample-size bias of W2D and makes batters comparable.
- Observed W2D: mean over OBS_REPS draws of the W2D between K-ball subsamples of season N and season N+1.
- Permutation null: pool both seasons, re-split K/K, compute W2D (B times).
- p-value -> BH-FDR over all cells -> 'changed' if q < 0.05, otherwise 'consistent' (H0 not rejected).
"""
import pandas as pd
import numpy as np
import ot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from _paths import ensure_directories, PROCESSED_DATA_DIR, RAW_DATA_DIR, W2D_FIGURES_DIR

K = 60          # fixed subsample size (both seasons need at least K balls)
B = 200         # number of permutations
OBS_REPS = 10   # number of subsample draws averaged for the observed W2D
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

    rng = np.random.default_rng(0)

    pairs = [(2021, 2022), (2022, 2023), (2023, 2024), (2024, 2025)]


    dfs = {y: load_year(y) for y in range(2021, 2026)}
    print("loaded")


    rows = []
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

            for side in ['pull', 'center', 'oppo']:
                zs = get_zones(st, side)
                s1 = aa[aa['spray_zone'].isin(zs)]
                s2 = bb[bb['spray_zone'].isin(zs)]
                n1, n2 = len(s1), len(s2)
                if n1 < K or n2 < K:
                    continue
                P1 = zpts(s1, evm1, evs1, lam1, las1)
                P2 = zpts(s2, evm2, evs2, lam2, las2)

                # Observed W2D: mean over K-ball subsample pairs
                obs = np.mean([
                    emd(P1[rng.choice(n1, K, replace=False)], P2[rng.choice(n2, K, replace=False)])
                    for _ in range(OBS_REPS)])

                # Permutation null: pool, then re-split K/K
                pool = np.vstack([P1, P2])
                npool = len(pool)
                null = np.empty(B)
                for k in range(B):
                    idx = rng.permutation(npool)
                    null[k] = emd(pool[idx[:K]], pool[idx[K:2 * K]])
                p = (np.sum(null >= obs) + 1) / (B + 1)

                rows.append({'pair': pname, 'batter_id': bid, 'batter_name': name,
                             'side': side, 'n1': n1, 'n2': n2, 'w_obs': obs, 'p': p})
                cnt += 1
        print(f"{pname}: {cnt} cells done")

    res = pd.DataFrame(rows)

    # === BH-FDR adjustment ===
    res = res.sort_values('p').reset_index(drop=True)
    m = len(res)
    res['rank'] = np.arange(1, m + 1)
    res['q'] = res['p'] * m / res['rank']
    # Enforce monotonicity
    res['q'] = res['q'][::-1].cummin()[::-1].clip(upper=1.0)
    res['changed'] = res['q'] < ALPHA
    res['verdict'] = np.where(res['changed'], 'changed', 'consistent')

    res.to_csv(PROCESSED_DATA_DIR / 'w2d_consistency_all.csv', index=False)
    print(f"\nTotal cells: {m}")

    # === Summary ===
    print("\n=== Share 'consistent' (q>=0.05) by direction ===")
    summ = res.groupby('side')['changed'].agg(['size', 'sum'])
    summ['consistent_pct'] = (1 - summ['sum'] / summ['size']) * 100
    print(summ.rename(columns={'size': 'n_cells', 'sum': 'n_changed'}).to_string())

    print("\n=== Share 'consistent' by season pair ===")
    summ2 = res.groupby('pair')['changed'].agg(['size', 'sum'])
    summ2['consistent_pct'] = (1 - summ2['sum'] / summ2['size']) * 100
    print(summ2.rename(columns={'size': 'n_cells', 'sum': 'n_changed'}).to_string())

    overall = (1 - res['changed'].mean()) * 100
    print(f"\nOverall share consistent: {overall:.1f}%  ({(~res['changed']).sum()}/{m})")

    # === Plot: p-value distribution by direction + summary ===
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    for i, side in enumerate(['pull', 'center', 'oppo']):
        sd = res[res['side'] == side]
        axes[i].hist(sd['p'], bins=20, color='steelblue', alpha=0.7)
        axes[i].axvline(ALPHA, color='red', ls='--', label='α=0.05')
        cpct = (1 - sd['changed'].mean()) * 100
        axes[i].set_title(f'{side}  consistent={cpct:.0f}%  (n={len(sd)})')
        axes[i].set_xlabel('permutation p-value')
        axes[i].legend(fontsize=8)

    axes[3].bar(summ.index, summ['consistent_pct'], color='seagreen')
    axes[3].set_ylim(0, 100)
    axes[3].set_ylabel('consistent %')
    axes[3].set_title('Consistent % by side (FDR corrected)')
    for x, v in zip(range(len(summ)), summ['consistent_pct']):
        axes[3].text(x, v + 1, f'{v:.0f}%', ha='center')

    plt.suptitle(f'Year-to-Year Distribution Consistency (K={K}, B={B}, BH-FDR)', fontsize=14)
    plt.tight_layout()
    plt.savefig(W2D_FIGURES_DIR / f'w2d_consistency_all_K{K}.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nSaved: w2d_consistency_all_K{K}.png, w2d_consistency_all.csv")


if __name__ == "__main__":
    main()
