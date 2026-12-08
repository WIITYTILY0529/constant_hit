import pandas as pd
import numpy as np
import ot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from _paths import ensure_directories, PROCESSED_DATA_DIR, RAW_DATA_DIR, W2D_FIGURES_DIR


# === Wasserstein 2D ===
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


def main():
    ensure_directories()

    min_bbe = 50  # minimum batted balls allowed by a pitcher

    # === Load data & preprocess ===
    dfs = {}
    for year in [2021, 2022, 2023, 2024, 2025]:
        df = pd.read_parquet(RAW_DATA_DIR / f'statcast_{year}_raw.parquet')
        df = df[~df['des'].str.contains('bunt', case=False, na=False)]
        df['spray_angle'] = np.round(
            np.degrees(np.arctan((df['hc_x'] - 125.42) / (198.27 - df['hc_y']))) * 0.75, 1)
        bins = [-45, -27, -9, 9, 27, 45]
        df['spray_zone'] = pd.cut(df['spray_angle'], bins=bins, labels=[1, 2, 3, 4, 5], include_lowest=True)
        dfs[year] = df
        print(f"{year}: {len(df):,} rows, {df['player_name'].nunique()} pitchers")


    # === Compute: overall + per spray zone ===
    pairs = [(2021, 2022), (2022, 2023), (2023, 2024), (2024, 2025)]
    results = []

    for yr1, yr2 in pairs:
        df_a, df_b = dfs[yr1], dfs[yr2]
        # pitcher = player_name
        common = set(df_a['player_name'].dropna().unique()) & set(df_b['player_name'].dropna().unique())
        pair_name = f'{yr1 % 100}-{yr2 % 100}'
        print(f"\n{pair_name}: {len(common)} common pitchers")

        for pitcher in sorted(common):
            all_a = df_a[df_a['player_name'] == pitcher].dropna(subset=['launch_speed', 'launch_angle', 'hc_x', 'hc_y'])
            all_b = df_b[df_b['player_name'] == pitcher].dropna(subset=['launch_speed', 'launch_angle', 'hc_x', 'hc_y'])

            if len(all_a) < min_bbe or len(all_b) < min_bbe:
                continue

            # z-score using the full-season mean and SD
            ev_mean1, ev_std1 = all_a['launch_speed'].mean(), all_a['launch_speed'].std()
            la_mean1, la_std1 = all_a['launch_angle'].mean(), all_a['launch_angle'].std()
            ev_mean2, ev_std2 = all_b['launch_speed'].mean(), all_b['launch_speed'].std()
            la_mean2, la_std2 = all_b['launch_angle'].mean(), all_b['launch_angle'].std()

            # Overall W2D
            w2d_all = wasserstein_2d(
                all_a['launch_speed'].values, all_a['launch_angle'].values,
                all_b['launch_speed'].values, all_b['launch_angle'].values,
                ev_mean1, ev_std1, la_mean1, la_std1,
                ev_mean2, ev_std2, la_mean2, la_std2
            )
            results.append({
                'pair': pair_name, 'pitcher_name': pitcher,
                'side': 'all', 'w2d': w2d_all, 'n1': len(all_a), 'n2': len(all_b)
            })

            # W2D per spray zone
            for zone in [1, 2, 3, 4, 5]:
                s1 = all_a[all_a['spray_zone'] == zone]
                s2 = all_b[all_b['spray_zone'] == zone]
                if len(s1) < 15 or len(s2) < 15:
                    continue
                w2d_zone = wasserstein_2d(
                    s1['launch_speed'].values, s1['launch_angle'].values,
                    s2['launch_speed'].values, s2['launch_angle'].values,
                    ev_mean1, ev_std1, la_mean1, la_std1,
                    ev_mean2, ev_std2, la_mean2, la_std2
                )
                results.append({
                    'pair': pair_name, 'pitcher_name': pitcher,
                    'side': f'zone_{zone}', 'w2d': w2d_zone, 'n1': len(s1), 'n2': len(s2)
                })

    res_df = pd.DataFrame(results)
    res_df.to_parquet(PROCESSED_DATA_DIR / 'pitcher_w2d.parquet', index=False)
    print(f"\nTotal records: {len(res_df)}")
    print(res_df.groupby('side')['w2d'].describe().round(3))

    # === Year-to-year correlation plot ===
    sides_to_plot = ['all', 'zone_1', 'zone_2', 'zone_3', 'zone_4', 'zone_5']
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    pair_names = [f'{yr1%100}-{yr2%100}' for yr1, yr2 in pairs]
    consecutive = [(pair_names[j], pair_names[j+1]) for j in range(len(pair_names)-1)]

    for i, side in enumerate(sides_to_plot):
        ax = axes[i]
        side_df = res_df[res_df['side'] == side]
        batter_avg = side_df.groupby(['pair', 'pitcher_name'])['w2d'].mean().reset_index()
        pivot = batter_avg.pivot(index='pitcher_name', columns='pair', values='w2d')

        x_all, y_all = [], []
        for p1, p2 in consecutive:
            if p1 in pivot.columns and p2 in pivot.columns:
                sub = pivot[[p1, p2]].dropna()
                x_all.extend(sub[p1].values)
                y_all.extend(sub[p2].values)

        x_all = np.array(x_all)
        y_all = np.array(y_all)

        if len(x_all) < 10:
            ax.set_title(f'{side} (n<10, skip)')
            continue

        r, p = pearsonr(x_all, y_all)
        ax.scatter(x_all, y_all, alpha=0.4, s=20, edgecolors='black', linewidth=0.3)
        m, b = np.polyfit(x_all, y_all, 1)
        x_line = np.linspace(x_all.min(), x_all.max(), 100)
        ax.plot(x_line, m * x_line + b, color='red', linewidth=2)
        ax.set_xlabel('W2D (Year N → N+1)')
        ax.set_ylabel('W2D (Year N+1 → N+2)')
        ax.set_title(f'{side}\nr = {r:.3f}, n = {len(x_all)}')
        ax.grid(True, alpha=0.3)
        print(f"{side}: r = {r:.3f}, n = {len(x_all)}")

    plt.suptitle(f'Pitcher W2D Year-to-Year Consistency (min BIP: {min_bbe})', fontsize=13)
    plt.tight_layout()
    plt.savefig(W2D_FIGURES_DIR / 'pitcher_w2d_yty_correlation.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\nSaved: pitcher_w2d_yty_correlation.png")


if __name__ == "__main__":
    main()
