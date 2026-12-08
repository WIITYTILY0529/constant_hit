import pandas as pd
import numpy as np
import ot
from scipy.stats import pearsonr
from _paths import ensure_directories, EXTERNAL_DATA_DIR, RAW_DATA_DIR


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


# Pull/oppo zone definitions
# Left-handed batter (L): pull = zones 4,5 / oppo = zones 1,2
# Right-handed batter (R): pull = zones 1,2 / oppo = zones 4,5
def get_zones(stand, side):
    if side == 'pull':
        return [4, 5] if stand == 'L' else [1, 2]
    else:  # oppo
        return [1, 2] if stand == 'L' else [4, 5]


def main():
    ensure_directories()

    num_bbe = int(input('num of bbe: '))
    min_pull = int(input('min bbe (pull): '))
    min_center = int(input('min bbe (center): '))
    min_oppo = int(input('min bbe (oppo): '))
    min_side_bbe = {'pull': min_pull, 'center': min_center, 'oppo': min_oppo}

    # === Load stats ===
    stats = pd.read_csv(EXTERNAL_DATA_DIR / 'stats.csv')
    stat_cols = ['avg_swing_speed', 'ideal_angle_rate', 'vertical_swing_path',
                 'sweet_spot_percent', 'barrel_batted_rate', 'flareburner_percent',
                 'hard_hit_percent', 'pull_percent', 'opposite_percent',
                 'groundballs_percent', 'flyballs_percent', 'linedrives_percent']

    # === Load BBE counts (the pitches column of 19-25bbe.csv) ===
    bbe = pd.read_csv(RAW_DATA_DIR / '19-25bbe.csv')[['player_id', 'year', 'pitches']]
    bbe = bbe.rename(columns={'pitches': 'bbe_count'})

    pair_years = {'21-22': (2021, 2022), '22-23': (2022, 2023),
                  '23-24': (2023, 2024), '24-25': (2024, 2025)}

    # === Load data & preprocess (raw Statcast) ===
    dfs = {}
    for year in [2021, 2022, 2023, 2024, 2025]:
        df = pd.read_parquet(RAW_DATA_DIR / f'statcast_{year}_raw.parquet')
        df = df[~df['des'].str.contains('bunt', case=False, na=False)]
        hip_counts = df[df['bb_type'].notna()].groupby('batter').size()
        qualified = hip_counts[hip_counts >= num_bbe].index
        df = df[df['batter'].isin(qualified)]
        df['spray_angle'] = np.round(
            np.degrees(np.arctan((df['hc_x'] - 125.42) / (198.27 - df['hc_y']))) * 0.75, 1)
        bins = [-45, -27, -9, 9, 27, 45]
        df['spray_zone'] = pd.cut(df['spray_angle'], bins=bins, labels=[1, 2, 3, 4, 5], include_lowest=True)
        dfs[year] = df
        print(f"{year}: {len(df):,} rows, {df['batter'].nunique()} batters")


    # === Compute W2D per direction ===
    pairs = [(2021, 2022), (2022, 2023), (2023, 2024), (2024, 2025)]
    w2d_records = []
    for yr1, yr2 in pairs:
        df_a, df_b = dfs[yr1], dfs[yr2]
        common = set(df_a['batter'].unique()) & set(df_b['batter'].unique())
        pair_name = f'{yr1 % 100}-{yr2 % 100}'
        print(f"{pair_name}: {len(common)} batters")

        for bid in sorted(common):
            all_a = df_a[df_a['batter'] == bid].dropna(subset=['launch_speed', 'launch_angle', 'hc_x', 'hc_y'])
            all_b = df_b[df_b['batter'] == bid].dropna(subset=['launch_speed', 'launch_angle', 'hc_x', 'hc_y'])
            if len(all_a) == 0 or len(all_b) == 0:
                continue
            stand = all_a['stand'].mode().iloc[0] if 'stand' in all_a.columns else None
            if stand not in ('L', 'R'):
                continue

            ev_m1, ev_s1 = all_a['launch_speed'].mean(), all_a['launch_speed'].std()
            la_m1, la_s1 = all_a['launch_angle'].mean(), all_a['launch_angle'].std()
            ev_m2, ev_s2 = all_b['launch_speed'].mean(), all_b['launch_speed'].std()
            la_m2, la_s2 = all_b['launch_angle'].mean(), all_b['launch_angle'].std()
            name = all_a['batter_name'].iloc[0] if 'batter_name' in all_a.columns and pd.notna(all_a['batter_name'].iloc[0]) else str(bid)

            for side in ['pull', 'center', 'oppo']:
                zones = [3] if side == 'center' else get_zones(stand, side)
                s1 = all_a[all_a['spray_zone'].isin(zones)]
                s2 = all_b[all_b['spray_zone'].isin(zones)]
                if len(s1) < min_side_bbe[side] or len(s2) < min_side_bbe[side]:
                    continue
                w2d = wasserstein_2d(
                    s1['launch_speed'].values, s1['launch_angle'].values,
                    s2['launch_speed'].values, s2['launch_angle'].values,
                    ev_m1, ev_s1, la_m1, la_s1, ev_m2, ev_s2, la_m2, la_s2)
                w2d_records.append({
                    'pair': pair_name, 'batter_id': bid, 'batter_name': name,
                    'stand': stand, 'side': side, 'w2d': w2d})

    w2d_pco = pd.DataFrame(w2d_records)
    print(f"\nTotal W2D records: {len(w2d_pco)}")

    # === Per pull / center / oppo: delta stat and BBE vs W2D ===
    for side in ['pull', 'center', 'oppo']:
        side_df = w2d_pco[w2d_pco['side'] == side]
        batter_side = side_df.groupby(['pair', 'batter_id', 'batter_name'])['w2d'].mean().reset_index()

        rows = []
        for pair, (yr1, yr2) in pair_years.items():
            pair_batters = batter_side[batter_side['pair'] == pair]
            for _, row in pair_batters.iterrows():
                bid = row['batter_id']
                s1 = stats[(stats['player_id'] == bid) & (stats['year'] == yr1)]
                s2 = stats[(stats['player_id'] == bid) & (stats['year'] == yr2)]
                if len(s1) == 0 or len(s2) == 0:
                    continue
                entry = {'w2d': row['w2d']}
                for col in stat_cols:
                    v1 = s1[col].values[0]
                    v2 = s2[col].values[0]
                    entry[f'delta_{col}'] = v2 - v1 if pd.notna(v1) and pd.notna(v2) else np.nan
                # BBE count (the smaller of the two seasons = the limiting sample size)
                b1 = bbe[(bbe['player_id'] == bid) & (bbe['year'] == yr1)]['bbe_count']
                b2 = bbe[(bbe['player_id'] == bid) & (bbe['year'] == yr2)]['bbe_count']
                if len(b1) > 0 and len(b2) > 0:
                    entry['min_bbe'] = min(b1.values[0], b2.values[0])
                else:
                    entry['min_bbe'] = np.nan
                rows.append(entry)

        df_side = pd.DataFrame(rows)
        print(f"\n=== {side.upper()} (n={len(df_side)}) ===")
        print(f"{'variable':<30} {'r':>8} {'p':>10}")
        print("-" * 50)
        # BBE first
        sub = df_side[['w2d', 'min_bbe']].dropna()
        if len(sub) > 10:
            r, p = pearsonr(sub['w2d'], sub['min_bbe'])
            sig = '*' if p < 0.05 else ''
            print(f"{'min_bbe':<30} {r:>8.3f} {p:>10.4f} {sig}")
        for col in stat_cols:
            dcol = f'delta_{col}'
            sub = df_side[['w2d', dcol]].dropna()
            if len(sub) > 10:
                r, p = pearsonr(sub['w2d'], sub[dcol])
                sig = '*' if p < 0.05 else ''
                print(f"{dcol:<30} {r:>8.3f} {p:>10.4f} {sig}")


if __name__ == "__main__":
    main()
