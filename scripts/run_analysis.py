
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pybaseball import cache, playerid_reverse_lookup
from tqdm import tqdm
import traceback

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from constant_hit import calculate_raw_dist_wasserstein, preprocess_data
from constant_hit.analysis import EV_RANGE, LA_RANGE  # plot axis ranges (same as preprocessing)

# Enable pybaseball cache
cache.enable()

# --- Configuration ---
RAW_DATA_FILE = PROJECT_ROOT / "data" / "raw" / "statcast_raw.csv"
RESULTS_FILE = PROJECT_ROOT / "outputs" / "tables" / "wasserstein_results.csv"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures" / "wasserstein"
MIN_HITS = 50  # raised minimum batted balls for a more reliable raw distribution

def fetch_statcast_data():
    cols = ["game_date", "batter", "events", "hc_x", "hc_y", "launch_angle", "launch_speed"]
    if os.path.exists(RAW_DATA_FILE):
        print(f"📦 Loading cached data from {RAW_DATA_FILE}...")
        return pd.read_csv(RAW_DATA_FILE, usecols=lambda c: c in cols, low_memory=False)
    # If the data file is missing, point to download_statcast.py
    print("❌ Data file not found. Run download_statcast.py first.")
    return None

def analyze_consistency(df):
    try:
        print("📊 Analyzing consistency using Raw Hitting Distribution (Wasserstein)...")
        # Dictionary for the raw data
        raw_data_dict = {}
        group_cols = ["batter", "angle_bucket", "year"]

        grouped = df.groupby(group_cols)
        for keys, grp in tqdm(grouped, desc="Processing raw samples"):
            if len(grp) < MIN_HITS: continue 
            raw_data_dict[keys] = grp[["launch_speed", "launch_angle"]].values

        results = []
        batter_bucket_pairs = {}
        for (bid, bkt, yr) in raw_data_dict.keys():
            if (bid, bkt) not in batter_bucket_pairs:
                batter_bucket_pairs[(bid, bkt)] = []
            batter_bucket_pairs[(bid, bkt)].append(yr)

        for (bid, bkt), years in tqdm(batter_bucket_pairs.items(), desc="Comparing years"):
            years = sorted(years)
            for i in range(len(years)-1):
                y1, y2 = years[i], years[i+1]
                if y2 == y1 + 1:
                    d1, d2 = raw_data_dict[(bid, bkt, y1)], raw_data_dict[(bid, bkt, y2)]
                    d = calculate_raw_dist_wasserstein(d1, d2)
                    if not np.isnan(d):
                        results.append({
                            "batter": bid,
                            "angle_bucket": bkt,
                            "yr1": y1,
                            "yr2": y2,
                            "wass_dist": round(d, 4),
                            "n1": len(d1),
                            "n2": len(d2)
                        })

        res_df = pd.DataFrame(results)
        if not res_df.empty:
            print("🔍 Looking up batter names...")
            unique_bids = res_df["batter"].unique().tolist()
            try:
                names_df = playerid_reverse_lookup(unique_bids, key_type='mlbam')
                names_df["player_name"] = names_df["name_last"].str.title() + ", " + names_df["name_first"].str.title()
                name_map = dict(zip(names_df["key_mlbam"], names_df["player_name"]))
                res_df["player_name"] = res_df["batter"].map(name_map)
            except Exception as e:
                print(f"⚠ Name lookup failed: {e}")
                res_df["player_name"] = res_df["batter"].astype(str)

            res_df = res_df.sort_values("wass_dist")
            res_df.to_csv(RESULTS_FILE, index=False)
            print(f"✅ Saved results to {RESULTS_FILE}")
        return res_df, raw_data_dict
    except Exception as e:
        print(f"❌ Analysis Error: {e}")
        traceback.print_exc()
        return None, None

def plot_extremes(df, results_df, raw_data_dict):
    if results_df is None or results_df.empty: return
    
    inconsistent = results_df.nlargest(3, "wass_dist")
    consistent = results_df.nsmallest(3, "wass_dist")
    
    for label, subset in [("Inconsistent", inconsistent), ("Consistent", consistent)]:
        print(f"\n🏆 Top 3 {label} Cases (Raw Wasserstein Distance):")
        print(subset[["player_name", "angle_bucket", "yr1", "yr2", "wass_dist"]])

        for _, row in subset.iterrows():
            bid, name, bkt, y1, y2 = int(row["batter"]), str(row["player_name"]), row["angle_bucket"], int(row["yr1"]), int(row["yr2"])
            
            fig, ax = plt.subplots(figsize=(10, 8))
            fig.suptitle(f"{name} | Bucket: {bkt.upper()} | {y1} vs {y2}\nRaw Wass Distance: {row['wass_dist']} ({label})", fontsize=14)
            
            colors = {y1: "blue", y2: "red"}
            for yr, color in colors.items():
                key = (bid, bkt, yr)
                if key in raw_data_dict:
                    vals = raw_data_dict[key]
                    # Scatter of the raw data points
                    ax.scatter(vals[:, 0], vals[:, 1], color=color, alpha=0.4, s=20, label=f"{yr} Hits (n={len(vals)})")
                    # KDE plot to show density (reflects the actual data density, not a fitted Gaussian)
                    sns.kdeplot(x=vals[:, 0], y=vals[:, 1], color=color, alpha=0.5, levels=5, ax=ax)
            
            ax.set_xlabel("Launch Speed (mph)")
            ax.set_ylabel("Launch Angle (°)")
            ax.set_xlim(EV_RANGE)
            ax.set_ylim(LA_RANGE)
            ax.legend()
            ax.grid(True, alpha=0.2)
            
            FIGURES_DIR.mkdir(parents=True, exist_ok=True)
            filename = FIGURES_DIR / f"raw_wass_{label.lower()}_{name.replace(', ', '_').replace(' ', '_')}_{bkt}_{y1}_{y2}.png"
            plt.savefig(filename)
            print(f"💾 Saved plot: {filename}")

if __name__ == "__main__":
    raw_df = fetch_statcast_data()
    if raw_df is not None:
        processed_data = preprocess_data(raw_df)
        if processed_data is not None:
            res_df, raw_dict = analyze_consistency(processed_data)
            plot_extremes(processed_data, res_df, raw_dict)
