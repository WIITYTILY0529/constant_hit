import pandas as pd
from pybaseball import statcast, playerid_reverse_lookup
from _paths import ensure_directories, RAW_DATA_DIR


def main():
    ensure_directories()

    cols = ['batter', 'player_name', 'game_date', 'stand', 'des', 'bb_type',
            'launch_speed', 'launch_angle', 'hc_x', 'hc_y', 'events']

    for year in [2021, 2022, 2023, 2024, 2025]:
        print(f"\n=== Fetching {year} ===")
        df = statcast(start_dt=f'{year}-03-01', end_dt=f'{year}-10-31')
        print(f"Raw: {len(df):,}")

        df = df[cols].copy()
        print(f"Cols selected: {len(df):,}")

        # batter_name
        batter_ids = df['batter'].unique().tolist()
        try:
            lookup = playerid_reverse_lookup(batter_ids, key_type='mlbam')
            lookup['batter_name'] = lookup['name_first'] + ' ' + lookup['name_last']
            name_map = dict(zip(lookup['key_mlbam'], lookup['batter_name']))
            df['batter_name'] = df['batter'].map(name_map)
        except:
            df['batter_name'] = None

        df.to_parquet(RAW_DATA_DIR / f'statcast_{year}_raw.parquet', index=False)
        print(f"Saved: statcast_{year}_raw.parquet ({df.shape[0]:,} rows)")

    print("\nDone!")


if __name__ == "__main__":
    main()
