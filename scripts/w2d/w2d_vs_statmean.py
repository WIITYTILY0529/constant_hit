"""
Correlation, per direction (pull/center/oppo), between W2D and the 'mean' of a stat over seasons N and N+1.
- run_w2d_correlation.py used the delta (v2 - v1); this script uses the two-season mean (v1 + v2) / 2.
- W2D is taken as is from the per-cell observed values (w_obs) in w2d_distribution_by_side.csv.
"""
import pandas as pd
import numpy as np
from scipy.stats import pearsonr
from _paths import ensure_directories, EXTERNAL_DATA_DIR, PROCESSED_DATA_DIR, W2D_FIGURES_DIR

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    ensure_directories()

    stats = pd.read_csv(EXTERNAL_DATA_DIR / 'stats.csv')
    stat_cols = ['avg_swing_speed', 'ideal_angle_rate', 'vertical_swing_path',
                 'sweet_spot_percent', 'barrel_batted_rate', 'flareburner_percent',
                 'hard_hit_percent', 'pull_percent', 'opposite_percent',
                 'groundballs_percent', 'flyballs_percent', 'linedrives_percent']

    w = pd.read_csv(PROCESSED_DATA_DIR / 'w2d_distribution_by_side.csv')  # pair, batter_id, side, w_obs ...
    pair_years = {'21-22': (2021, 2022), '22-23': (2022, 2023),
                  '23-24': (2023, 2024), '24-25': (2024, 2025)}

    # Index stats by (player_id, year)
    st = stats.set_index(['player_id', 'year'])

    rows = []
    for _, r in w.iterrows():
        y1, y2 = pair_years[r['pair']]
        bid = r['batter_id']
        try:
            s1 = st.loc[(bid, y1)]
            s2 = st.loc[(bid, y2)]
        except KeyError:
            continue
        entry = {'side': r['side'], 'w2d': r['w_obs']}
        for c in stat_cols:
            v1, v2 = s1[c], s2[c]
            entry[f'mean_{c}'] = (v1 + v2) / 2 if pd.notna(v1) and pd.notna(v2) else np.nan
        rows.append(entry)

    df = pd.DataFrame(rows)

    for side in ['pull', 'center', 'oppo']:
        d = df[df['side'] == side]
        print(f"\n=== {side.upper()} (n={len(d)})  W2D vs mean(stat) ===")
        print(f"{'variable':<28} {'r':>8} {'p':>10}")
        print("-" * 48)
        res = []
        for c in stat_cols:
            sub = d[['w2d', f'mean_{c}']].dropna()
            if len(sub) > 10:
                r, p = pearsonr(sub['w2d'], sub[f'mean_{c}'])
                res.append((c, r, p))
        for c, r, p in sorted(res, key=lambda x: -abs(x[1])):
            sig = '*' if p < 0.05 else ''
            print(f"{c:<28} {r:>8.3f} {p:>10.4f} {sig}")

        # === Scatter plots (one per stat, ordered by |correlation|) ===
        order = [c for c, _, _ in sorted(res, key=lambda x: -abs(x[1]))]
        fig, axes = plt.subplots(3, 4, figsize=(22, 15))
        axes = axes.ravel()
        for i, c in enumerate(order):
            ax = axes[i]
            sub = d[['w2d', f'mean_{c}']].dropna()
            x = sub[f'mean_{c}'].values
            y = sub['w2d'].values
            r, p = pearsonr(x, y)
            ax.scatter(x, y, alpha=0.4, s=25, edgecolors='black', linewidth=0.3, color='steelblue')
            m, b = np.polyfit(x, y, 1)
            xl = np.linspace(x.min(), x.max(), 100)
            ax.plot(xl, m * xl + b, color='red', lw=2)
            sig = ' *' if p < 0.05 else ''
            ax.set_title(f'{c}\nr = {r:.3f}{sig}', fontweight='bold', fontsize=13)
            ax.set_xlabel(f'mean {c} (N, N+1)', fontsize=11)
            ax.set_ylabel('W2D', fontsize=11)
            ax.grid(True, alpha=0.25)
        plt.suptitle(f'{side.upper()} : W2D vs mean(stat)  (n={len(d)})', fontsize=20, fontweight='bold')
        plt.tight_layout(rect=[0, 0, 1, 0.97])
        plt.savefig(W2D_FIGURES_DIR / f'w2d_vs_statmean_{side}.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: w2d_vs_statmean_{side}.png")


if __name__ == "__main__":
    main()
