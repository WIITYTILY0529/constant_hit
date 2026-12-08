import pandas as pd
import numpy as np
import ot
from scipy.stats import pearsonr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from _paths import ensure_directories, RAW_DATA_DIR, W2D_FIGURES_DIR

pairs = [(2021, 2022), (2022, 2023), (2023, 2024), (2024, 2025)]
pair_names = [f'{y1 % 100}-{y2 % 100}' for y1, y2 in pairs]
consecutive = [(pair_names[i], pair_names[i + 1]) for i in range(len(pair_names) - 1)]


# === Load data & preprocess (raw Statcast) ===
def load_year(year):
    df = pd.read_parquet(RAW_DATA_DIR / f'statcast_{year}_raw.parquet')
    df = df[~df['des'].str.contains('bunt', case=False, na=False)]
    df = df.dropna(subset=['launch_speed', 'launch_angle', 'hc_x', 'hc_y'])
    df['spray_angle'] = np.round(
        np.degrees(np.arctan((df['hc_x'] - 125.42) / (198.27 - df['hc_y']))) * 0.75, 1)
    bins = [-45, -27, -9, 9, 27, 45]
    df['spray_zone'] = pd.cut(df['spray_angle'], bins=bins, labels=[1, 2, 3, 4, 5], include_lowest=True)
    return df


# === 2D Wasserstein (z-score using the batter's full-season mean and SD) ===
def wasserstein_2d(s1_ev, s1_la, s2_ev, s2_la,
                   ev_m1, ev_s1, la_m1, la_s1, ev_m2, ev_s2, la_m2, la_s2):
    x1 = (s1_ev - ev_m1) / ev_s1 if ev_s1 > 0 else s1_ev * 0
    y1 = (s1_la - la_m1) / la_s1 if la_s1 > 0 else s1_la * 0
    x2 = (s2_ev - ev_m2) / ev_s2 if ev_s2 > 0 else s2_ev * 0
    y2 = (s2_la - la_m2) / la_s2 if la_s2 > 0 else s2_la * 0
    a = np.column_stack([x1, y1])
    b = np.column_stack([x2, y2])
    M = ot.dist(a, b, metric='euclidean')
    w_a = np.ones(len(a)) / len(a)
    w_b = np.ones(len(b)) / len(b)
    return ot.emd2(w_a, w_b, M)


def collect_xy(df):
    """Match W2D(N->N+1) with W2D(N+1->N+2) per (batter_id, zone) across consecutive pairs."""
    pivot = df.pivot_table(index=['batter_id', 'zone'], columns='pair', values='w2d')
    x_all, y_all = [], []
    for p1, p2 in consecutive:
        if p1 not in pivot.columns or p2 not in pivot.columns:
            continue
        sub = pivot[[p1, p2]].dropna()
        x_all.extend(sub[p1].values)
        y_all.extend(sub[p2].values)
    return np.array(x_all), np.array(y_all)


def scatter_corr(ax, x, y, title):
    if len(x) < 3:
        ax.set_title(f'{title}\n(n={len(x)}, insufficient)')
        ax.scatter(x, y, alpha=0.4, s=25)
        return np.nan
    r, p = pearsonr(x, y)
    ax.scatter(x, y, alpha=0.35, s=25, edgecolors='black', linewidth=0.3)
    m, b = np.polyfit(x, y, 1)
    xl = np.linspace(x.min(), x.max(), 100)
    ax.plot(xl, m * xl + b, color='red', linewidth=2)
    ax.set_title(f'{title}\nr = {r:.3f}, n = {len(x)}')
    ax.set_xlabel('W2D (N -> N+1)')
    ax.set_ylabel('W2D (N+1 -> N+2)')
    ax.grid(True, alpha=0.3)
    return r


def main():
    ensure_directories()

    # Minimum batted balls per zone: compute W2D only for zones at or above this in both seasons
    min_zone_bbe = int(input('min bbe per zone: '))
    zones = [1, 2, 3, 4, 5]


    dfs = {}
    for year in [2021, 2022, 2023, 2024, 2025]:
        dfs[year] = load_year(year)
        print(f"{year}: {len(dfs[year]):,} batted balls")


    # === Compute W2D per pair, batter, and zone ===
    records = []
    for (yr1, yr2), pname in zip(pairs, pair_names):
        df_a, df_b = dfs[yr1], dfs[yr2]
        common = set(df_a['batter'].unique()) & set(df_b['batter'].unique())
        for bid in common:
            a = df_a[df_a['batter'] == bid]
            b = df_b[df_b['batter'] == bid]
            ev_m1, ev_s1 = a['launch_speed'].mean(), a['launch_speed'].std()
            la_m1, la_s1 = a['launch_angle'].mean(), a['launch_angle'].std()
            ev_m2, ev_s2 = b['launch_speed'].mean(), b['launch_speed'].std()
            la_m2, la_s2 = b['launch_angle'].mean(), b['launch_angle'].std()
            for z in zones:
                s1 = a[a['spray_zone'] == z]
                s2 = b[b['spray_zone'] == z]
                # Minimum batted balls per zone: at or above the threshold in both seasons
                if len(s1) < min_zone_bbe or len(s2) < min_zone_bbe:
                    continue
                w2d = wasserstein_2d(
                    s1['launch_speed'].values, s1['launch_angle'].values,
                    s2['launch_speed'].values, s2['launch_angle'].values,
                    ev_m1, ev_s1, la_m1, la_s1, ev_m2, ev_s2, la_m2, la_s2)
                records.append({'pair': pname, 'batter_id': bid, 'zone': z, 'w2d': w2d})

    res_df = pd.DataFrame(records)
    print(f"Total records: {len(res_df)}, batters: {res_df['batter_id'].nunique()}")


    # === Plot: 6 panels (pooled + zones 1-5) ===
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    axes = axes.ravel()

    x_pool, y_pool = collect_xy(res_df)
    scatter_corr(axes[0], x_pool, y_pool, 'All zones (pooled)')

    print(f"{'zone':>6} {'r':>8} {'n':>8}")
    print("-" * 26)
    rp = pearsonr(x_pool, y_pool)[0] if len(x_pool) >= 3 else float('nan')
    print(f"{'pooled':>6} {rp:>8.3f} {len(x_pool):>8}")

    for i, z in enumerate(zones):
        zx, zy = collect_xy(res_df[res_df['zone'] == z])
        r = scatter_corr(axes[i + 1], zx, zy, f'Zone {z}')
        print(f"{z:>6} {r:>8.3f} {len(zx):>8}")

    plt.suptitle(f'Batted Ball W2D YtY Consistency (min bbe per zone = {min_zone_bbe})', fontsize=15)
    plt.tight_layout()
    plt.savefig(W2D_FIGURES_DIR / f'w2d_zone_corr (min_zone_bbe={min_zone_bbe}).png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: w2d_zone_corr (min_zone_bbe={min_zone_bbe}).png")


if __name__ == "__main__":
    main()
