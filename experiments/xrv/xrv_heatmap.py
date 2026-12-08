import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = PROJECT_ROOT / "data" / "external" / "pitches_with_xrv.parquet"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "w2d" / "figures" / "sensitivity"

# Load data (hit_into_play only)
df = pd.read_parquet(DATA_FILE, columns=['launch_speed', 'launch_angle', 'xRV', 'description', 'bb_type'])
df = df[df['description'] == 'hit_into_play']
df = df.dropna(subset=['launch_speed', 'launch_angle', 'xRV'])

# Round to 1-degree / 1-mph bins
df['ev_bin'] = df['launch_speed'].round(0).astype(int)
df['la_bin'] = df['launch_angle'].round(0).astype(int)

# Mean xRV per bin
grouped = df.groupby(['ev_bin', 'la_bin'])['xRV'].mean().reset_index()
pivot = grouped.pivot(index='la_bin', columns='ev_bin', values='xRV')

# Heatmap
fig, ax = plt.subplots(figsize=(14, 10))
im = ax.pcolormesh(
    pivot.columns, pivot.index, pivot.values,
    cmap='RdYlBu_r', shading='auto'
)
cbar = fig.colorbar(im, ax=ax, label='Mean xRV')

ax.set_xlabel('Exit Velocity (mph)', fontsize=12)
ax.set_ylabel('Launch Angle (°)', fontsize=12)
ax.set_title('Mean xRV by Exit Velocity & Launch Angle (1° bin, hit_into_play only)', fontsize=14)
ax.grid(False)

plt.tight_layout()
plt.savefig(FIGURES_DIR / 'xrv_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()

print(f"Data points: {len(df):,}")
print(f"EV range: {pivot.columns.min()} ~ {pivot.columns.max()} mph")
print(f"LA range: {pivot.index.min()} ~ {pivot.index.max()}°")
print("Saved: xrv_heatmap.png")

# Color bins with xRV > 0.35 by their most frequent bb_type
pivot_high = pivot.where(pivot > 0.35)

fig, ax = plt.subplots(figsize=(14, 10))
im = ax.pcolormesh(
    pivot.columns, pivot.index, pivot_high.values,
    cmap='RdYlBu_r', shading='auto'
)
cbar = fig.colorbar(im, ax=ax, label='Mean xRV (> 0.35)')

ax.set_xlabel('Exit Velocity (mph)', fontsize=12)
ax.set_ylabel('Launch Angle (°)', fontsize=12)
ax.set_title('Mean xRV > 0.35 by Exit Velocity & Launch Angle', fontsize=14)
ax.grid(False)

plt.tight_layout()
plt.savefig(FIGURES_DIR / 'xrv_heatmap_above035.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: xrv_heatmap_above035.png")

# Scatter colored by most frequent bb_type
# Most frequent bb_type in each bin
dominant_bb = df.groupby(['ev_bin', 'la_bin'])['bb_type'].agg(
    lambda x: x.value_counts().index[0] if len(x.dropna()) > 0 else None
).reset_index()
dominant_bb.columns = ['ev_bin', 'la_bin', 'dominant_bb_type']

# Keep only bins with xRV > 0.35
high_bins = grouped[grouped['xRV'] > 0.35].merge(dominant_bb, on=['ev_bin', 'la_bin'])

color_map = {
    'line_drive': '#2196F3',
    'fly_ball': '#F44336',
    'ground_ball': '#4CAF50',
    'popup': '#FF9800'
}

fig, ax = plt.subplots(figsize=(14, 10))

for bb_type, color in color_map.items():
    subset = high_bins[high_bins['dominant_bb_type'] == bb_type]
    if len(subset) > 0:
        ax.scatter(subset['ev_bin'], subset['la_bin'], c=color, label=bb_type,
                   s=20, alpha=0.7, edgecolors='none')

ax.set_xlabel('Exit Velocity (mph)', fontsize=12)
ax.set_ylabel('Launch Angle (°)', fontsize=12)
ax.set_title('xRV > 0.35 Bins — Colored by Dominant bb_type', fontsize=14)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(FIGURES_DIR / 'xrv_bbtype_colored.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: xrv_bbtype_colored.png")
