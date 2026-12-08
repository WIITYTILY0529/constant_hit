import pandas as pd
import numpy as np
import ot
from scipy.stats import pearsonr
from _paths import ensure_directories, PROCESSED_DATA_DIR, RAW_DATA_DIR, W2D_FIGURES_DIR

# === 2D Wasserstein (z-score per batter-season) ===
def wasserstein_2d(s1_ev, s1_la, s2_ev, s2_la,
                   ev_mean1, ev_std1, la_mean1, la_std1,
                   ev_mean2, ev_std2, la_mean2, la_std2):
    x1 = (s1_ev - ev_mean1) / ev_std1 if ev_std1 > 0 else s1_ev * 0
    y1 = (s1_la - la_mean1) / la_std1 if la_std1 > 0 else s1_la * 0
    x2 = (s2_ev - ev_mean2) / ev_std2 if ev_std2 > 0 else s2_ev * 0
    y2 = (s2_la - la_mean2) / la_std2 if la_std2 > 0 else s2_la * 0
    a = np.column_stack([x1, y1])
    b = np.column_stack([x2, y2])
    M = ot.dist(a, b, metric='euclidean')
    w_a = np.ones(len(a)) / len(a)
    w_b = np.ones(len(b)) / len(b)
    return ot.emd2(w_a, w_b, M)

# === Year-to-year correlation (pooled) ===
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    ensure_directories()

    num_bbe = int(input('num of bbe: '))
    min_zone_bbe = int(input('min bbe per zone: '))

    # === Load data & preprocess ===
    dfs = {}
    for year in [2021, 2022, 2023, 2024, 2025]:
        df = pd.read_parquet(RAW_DATA_DIR / f'statcast_{year}_raw.parquet')
        # Drop bunts
        df = df[~df['des'].str.contains('bunt', case=False, na=False)]
        # Keep batters with at least 300 hit_into_play
        hip_counts = df[df['bb_type'].notna()].groupby('batter').size()
        qualified = hip_counts[hip_counts >= num_bbe].index
        df = df[df['batter'].isin(qualified)]
        # spray zone
        df['spray_angle'] = np.round(
            np.degrees(np.arctan((df['hc_x'] - 125.42) / (198.27 - df['hc_y']))) * 0.75, 1)
        bins = [-45, -27, -9, 9, 27, 45]
        df['spray_zone'] = pd.cut(df['spray_angle'], bins=bins, labels=[1, 2, 3, 4, 5], include_lowest=True)
        dfs[year] = df
        print(f"{year}: {len(df):,} rows, {df['batter'].nunique()} batters")

    # === Compute the 4 season pairs ===
    pairs = [(2021, 2022), (2022, 2023), (2023, 2024), (2024, 2025)]
    results = []

    for yr1, yr2 in pairs:
        df_a, df_b = dfs[yr1], dfs[yr2]
        common = set(df_a['batter'].unique()) & set(df_b['batter'].unique())
        pair_name = f'{yr1 % 100}-{yr2 % 100}'
        print(f"{pair_name}: {len(common)} batters")

        for bid in sorted(common):
            all_a = df_a[df_a['batter'] == bid].dropna(subset=['launch_speed', 'launch_angle', 'hc_x', 'hc_y'])
            all_b = df_b[df_b['batter'] == bid].dropna(subset=['launch_speed', 'launch_angle', 'hc_x', 'hc_y'])

            ev_mean1, ev_std1 = all_a['launch_speed'].mean(), all_a['launch_speed'].std()
            la_mean1, la_std1 = all_a['launch_angle'].mean(), all_a['launch_angle'].std()
            ev_mean2, ev_std2 = all_b['launch_speed'].mean(), all_b['launch_speed'].std()
            la_mean2, la_std2 = all_b['launch_angle'].mean(), all_b['launch_angle'].std()

            stand = all_a['stand'].mode().iloc[0] if 'stand' in all_a.columns else None

            for zone in [1, 2, 3, 4, 5]:
                s1 = all_a[all_a['spray_zone'] == zone]
                s2 = all_b[all_b['spray_zone'] == zone]
                if len(s1) < min_zone_bbe or len(s2) < min_zone_bbe:
                    continue
                w2d = wasserstein_2d(
                    s1['launch_speed'].values, s1['launch_angle'].values,
                    s2['launch_speed'].values, s2['launch_angle'].values,
                    ev_mean1, ev_std1, la_mean1, la_std1,
                    ev_mean2, ev_std2, la_mean2, la_std2
                )
                name = all_a['batter_name'].iloc[0] if 'batter_name' in all_a.columns and pd.notna(all_a['batter_name'].iloc[0]) else str(bid)
                results.append({
                    'pair': pair_name, 'batter_id': bid, 'batter_name': name,
                    'stand': stand, 'zone': zone, 'w2d': w2d
                })

    res_df = pd.DataFrame(results)
    res_df.to_parquet(PROCESSED_DATA_DIR / 'spray_zone_w2d_all_pairs.parquet', index=False)
    print(f"Total records: {len(res_df)}")
    print("Saved: spray_zone_w2d_all_pairs.parquet")

    batter_avg = res_df.groupby(['pair', 'batter_id'])['w2d'].mean().reset_index()
    pivot = batter_avg.pivot(index='batter_id', columns='pair', values='w2d')

    pair_names = [f'{yr1%100}-{yr2%100}' for yr1, yr2 in pairs]
    consecutive = [(pair_names[i], pair_names[i+1]) for i in range(len(pair_names)-1)]

    x_all, y_all = [], []
    for p1, p2 in consecutive:
        sub = pivot[[p1, p2]].dropna()
        x_all.extend(sub[p1].values)
        y_all.extend(sub[p2].values)

    x_all = np.array(x_all)
    y_all = np.array(y_all)
    r, p = pearsonr(x_all, y_all)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(x_all, y_all, alpha=0.4, s=30, edgecolors='black', linewidth=0.3)
    m, b = np.polyfit(x_all, y_all, 1)
    x_line = np.linspace(x_all.min(), x_all.max(), 100)
    ax.plot(x_line, m * x_line + b, color='red', linewidth=2)
    ax.set_xlabel('W2D (Year N → N+1)')
    ax.set_ylabel('W2D (Year N+1 → N+2)')
    ax.set_title(f'Batted Ball Distribution Consistency YtY\nr = {r:.3f}, n = {len(x_all)}')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(W2D_FIGURES_DIR / f'w2d_yty_correlation, (min bbe = {num_bbe}, min zone = {min_zone_bbe}).png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"r = {r:.3f}, n = {len(x_all)}")
    print("Saved: w2d_yty_correlation.png")


if __name__ == "__main__":
    main()
