
import pandas as pd
from pybaseball import statcast, cache
import os
import time
from pathlib import Path

# Enable the pybaseball cache
cache.enable()

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_FILE = PROJECT_ROOT / "data" / "raw" / "statcast_raw.csv"
# Keep only the columns the analysis needs (smaller file)
COLS = ["game_date", "batter", "events", "hc_x", "hc_y", "launch_angle", "launch_speed", "player_name"]

def download_statcast_range(start_year, end_year):
    """
    Download Statcast data for the given range of years and save it as a CSV file.
    """
    RAW_DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    if os.path.exists(RAW_DATA_FILE):
        print(f"🗑 Deleting the existing {RAW_DATA_FILE} and creating a new one.")
        os.remove(RAW_DATA_FILE)

    for year in range(start_year, end_year + 1):
        # Approximate regular-season window (late March to early October)
        start_dt = f"{year}-03-25"
        end_dt = f"{year}-10-05"
        
        print(f"\n📥 Downloading {year} data ({start_dt} ~ {end_dt})...")
        
        success = False
        retries = 3
        while retries > 0 and not success:
            try:
                # Download
                df = statcast(start_dt=start_dt, end_dt=end_dt, verbose=False)
                
                if df is not None and not df.empty:
                    # Keep only the requested columns that exist
                    available_cols = [c for c in COLS if c in df.columns]
                    df_filtered = df[available_cols]
                    
                    # Append to the CSV (mode='a' to save memory)
                    header = not os.path.exists(RAW_DATA_FILE)
                    df_filtered.to_csv(RAW_DATA_FILE, mode='a', index=False, header=header)
                    
                    print(f"✅ {year} done: {len(df_filtered):,} rows saved.")
                    success = True
                else:
                    print(f"⚠ No data found for {year}.")
                    success = True
            except Exception as e:
                retries -= 1
                print(f"❌ Error for {year}: {e}. Retrying... (retries left: {retries})")
                time.sleep(5)
        
        if not success:
            print(f"❗ Download failed for {year}.")

    if os.path.exists(RAW_DATA_FILE):
        final_size = os.path.getsize(RAW_DATA_FILE) / (1024 * 1024 * 1024)
        print(f"\n✨ All done! File: {RAW_DATA_FILE} (size: {final_size:.2f} GB)")
    else:
        print("\n❌ Download failed; no file was created.")

if __name__ == "__main__":
    # Run for 2015 through 2025
    download_statcast_range(2015, 2025)
