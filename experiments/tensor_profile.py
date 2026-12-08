"""
Per-batter 3D batted-ball tensor profile: year-to-year correlation analysis
===========================================================
Profile structure:
    axis-0 : Exit Velocity  (5 mph bins, global min~max)
    axis-1 : Launch Angle   (5 °  bins, global min~max)
    axis-2 : Spray Angle    (5 °  bins, -45 ~ +45 °)

YtoY Correlation:
    Flatten each batter's season-n and season-n+1 tensors to 1D -> Pearson r

Requirements:
    pip install pandas numpy matplotlib seaborn scipy pybaseball tqdm
"""

# ──────────────────────────────────────────────────────────
# 0. Imports & Config
# ──────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats
from scipy.stats import pearsonr
from tqdm import tqdm
import warnings
from pathlib import Path
warnings.filterwarnings("ignore")

# ── Analysis parameters ──────────────────────────────────────────
EV_BIN_SIZE  = 5          # mph
LA_BIN_SIZE  = 5          # degrees
SA_MIN, SA_MAX, SA_BIN_SIZE = -45, 45, 5   # fixed spray-angle range

MIN_PA       = 100        # minimum batted balls per season
PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR   = PROJECT_ROOT / "outputs" / "tables"            # table output folder
FIGURES_DIR  = PROJECT_ROOT / "outputs" / "figures" / "tensor" # figure output folder
TABLES_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────────────────
# 1. Load data: pybaseball statcast (requested month by month)
# ──────────────────────────────────────────────────────────
from pybaseball import statcast, cache
import time

cache.enable()

# Monthly date ranges per season
SEASON_MONTHS = {
    2021: [("2021-04-01","2021-04-30"),("2021-05-01","2021-05-31"),
           ("2021-06-01","2021-06-30"),("2021-07-01","2021-07-31"),
           ("2021-08-01","2021-08-31"),("2021-09-01","2021-10-03")],
    2022: [("2022-04-07","2022-04-30"),("2022-05-01","2022-05-31"),
           ("2022-06-01","2022-06-30"),("2022-07-01","2022-07-31"),
           ("2022-08-01","2022-08-31"),("2022-09-01","2022-10-05")],
    2023: [("2023-03-30","2023-04-30"),("2023-05-01","2023-05-31"),
           ("2023-06-01","2023-06-30"),("2023-07-01","2023-07-31"),
           ("2023-08-01","2023-08-31"),("2023-09-01","2023-10-01")],
    2024: [("2024-03-20","2024-04-30"),("2024-05-01","2024-05-31"),
           ("2024-06-01","2024-06-30"),("2024-07-01","2024-07-31"),
           ("2024-08-01","2024-08-31"),("2024-09-01","2024-09-29")],
}

def fetch_with_retry(start, end, retries=3, delay=5):
    for attempt in range(retries):
        try:
            df = statcast(start_dt=start, end_dt=end, verbose=False)
            if df is not None and len(df) > 0:
                return df
        except Exception as e:
            print(f"    ⚠ Retry {attempt+1}/{retries}: {start}~{end} ({e})")
            time.sleep(delay)
    print(f"    ✗ Failed, skipped: {start}~{end}")
    return None

print("📥 Downloading Statcast data...")
chunks = []
for yr, months in SEASON_MONTHS.items():
    print(f"  → Season {yr}")
    for start, end in months:
        result = fetch_with_retry(start, end)
        if result is not None:
            chunks.append(result)
        time.sleep(1)  # avoid overloading the server

df_raw = pd.concat(chunks, ignore_index=True)
print(f"✅ Raw data: {len(df_raw):,} rows")

# ──────────────────────────────────────────────────────────
# 2. Preprocessing: keep only real balls in play
# ──────────────────────────────────────────────────────────
IN_PLAY = [
    "single", "double", "triple", "home_run",
    "field_out", "grounded_into_double_play", "double_play",
    "triple_play", "field_error", "fielders_choice",
    "fielders_choice_out", "force_out", "sac_fly",
    "sac_fly_double_play", "sac_bunt", "sac_bunt_double_play",
]
df = df_raw[[c for c in ["game_date", "batter", "events", "hc_x", "hc_y",
                          "launch_angle", "launch_speed"] if c in df_raw.columns]].copy()
df = df[df["events"].isin(IN_PLAY)].reset_index(drop=True)
df["year"] = pd.to_datetime(df["game_date"]).dt.year

# Derive spray_angle
df["spray_angle"] = np.round(
    np.arctan((df["hc_x"] - 125.42) / (198.27 - df["hc_y"])) * 180 / np.pi * 0.75, 1
)

# Drop NaN and filter the spray_angle range
df = df.dropna(subset=["launch_speed", "launch_angle", "spray_angle"]).reset_index(drop=True)
df = df[df["spray_angle"].between(SA_MIN, SA_MAX)].reset_index(drop=True)

# ──────────────────────────────────────────────────────────
# 3. Global bins (EV and LA from the data; SA fixed)
# ──────────────────────────────────────────────────────────
def make_bins(series, step, lo=None, hi=None):
    lo = lo if lo is not None else np.floor(series.min() / step) * step
    hi = hi if hi is not None else np.ceil(series.max()  / step) * step
    edges = np.arange(lo, hi + step, step)
    return edges

EV_EDGES = make_bins(df["launch_speed"], EV_BIN_SIZE)
LA_EDGES = make_bins(df["launch_angle"], LA_BIN_SIZE)
SA_EDGES = make_bins(pd.Series([SA_MIN, SA_MAX]), SA_BIN_SIZE, lo=SA_MIN, hi=SA_MAX)

N_EV = len(EV_EDGES) - 1
N_LA = len(LA_EDGES) - 1
N_SA = len(SA_EDGES) - 1

print(f"📦 Tensor shape: ({N_EV}, {N_LA}, {N_SA})  "
      f"= EV {N_EV}bins × LA {N_LA}bins × SA {N_SA}bins")
print(f"   EV: {EV_EDGES[0]:.0f}~{EV_EDGES[-1]:.0f} mph")
print(f"   LA: {LA_EDGES[0]:.0f}~{LA_EDGES[-1]:.0f} °")
print(f"   SA: {SA_EDGES[0]:.0f}~{SA_EDGES[-1]:.0f} °")

# ──────────────────────────────────────────────────────────
# 4. Build a 3D tensor per batter-year
# ──────────────────────────────────────────────────────────
def build_tensor(grp: pd.DataFrame) -> np.ndarray:
    """
    grp: one batter-year group
    return: shape (N_EV, N_LA, N_SA), normalized probability tensor
    """
    ev_idx = np.digitize(grp["launch_speed"].values, EV_EDGES) - 1
    la_idx = np.digitize(grp["launch_angle"].values, LA_EDGES) - 1
    sa_idx = np.digitize(grp["spray_angle"].values,  SA_EDGES) - 1

    # Clip at the boundaries (include the last edge)
    ev_idx = np.clip(ev_idx, 0, N_EV - 1)
    la_idx = np.clip(la_idx, 0, N_LA - 1)
    sa_idx = np.clip(sa_idx, 0, N_SA - 1)

    T = np.zeros((N_EV, N_LA, N_SA), dtype=np.float32)
    np.add.at(T, (ev_idx, la_idx, sa_idx), 1)

    total = T.sum()
    if total > 0:
        T /= total          # normalize to a probability distribution
    return T

print("\n🔧 Building batter-year tensors...")
tensor_dict = {}   # key: (batter, year)  value: ndarray (N_EV, N_LA, N_SA)
count_dict  = {}   # key: (batter, year)  value: int (number of batted balls)

for (batter, year), grp in tqdm(df.groupby(["batter", "year"])):
    if len(grp) >= MIN_PA:
        tensor_dict[(batter, year)] = build_tensor(grp)
        count_dict[(batter, year)]  = len(grp)

print(f"✅ Tensors built: {len(tensor_dict)} batter-years")

# ──────────────────────────────────────────────────────────
# 5. Year-to-year correlation for all batters
# ──────────────────────────────────────────────────────────
print("\n📐 Computing year-to-year correlations...")
records = []
keys = list(tensor_dict.keys())
batters_in_dict = set(b for b, y in keys)

for batter in tqdm(batters_in_dict):
    years = sorted(y for b, y in keys if b == batter)
    for i in range(len(years) - 1):
        yr1, yr2 = years[i], years[i + 1]
        if yr2 != yr1 + 1:
            continue                        # consecutive seasons only

        v1 = tensor_dict[(batter, yr1)].ravel()
        v2 = tensor_dict[(batter, yr2)].ravel()

        # Pearson r (guard against zero variance)
        if v1.std() < 1e-9 or v2.std() < 1e-9:
            continue
        r, p = pearsonr(v1, v2)

        # Also: cosine similarity
        denom = (np.linalg.norm(v1) * np.linalg.norm(v2))
        cosine = float(np.dot(v1, v2) / denom) if denom > 0 else np.nan

        records.append({
            "batter": batter,
            "yr1": yr1, "yr2": yr2,
            "n_yr1": count_dict[(batter, yr1)],
            "n_yr2": count_dict[(batter, yr2)],
            "pearson_r": round(r, 4),
            "pearson_p": round(p, 4),
            "cosine":    round(cosine, 4),
        })

ytoy = pd.DataFrame(records).sort_values("pearson_r", ascending=False).reset_index(drop=True)
print(f"✅ Year-to-year pairs: {len(ytoy)}")
print(f"\n📊 Pearson r summary:")
print(ytoy["pearson_r"].describe().round(3).to_string())
print(f"\nTop 10 (highest r):\n{ytoy.head(10)[['batter','yr1','yr2','pearson_r','cosine','n_yr1','n_yr2']].to_string(index=False)}")

ytoy.to_csv(TABLES_DIR / "ytoy_results.csv", index=False)
print(f"\n💾 Saved ytoy_results.csv")

# ══════════════════════════════════════════════════════════
# 6. Visualization
# ══════════════════════════════════════════════════════════
BG, FG = "#0D1117", "#E6EDF3"
C1, C2, C3 = "#E63946", "#457B9D", "#2A9D8F"

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG,
    "text.color": FG, "axes.labelcolor": FG,
    "xtick.color": FG, "ytick.color": FG,
    "axes.edgecolor": "#30363D",
    "grid.color": "#21262D", "grid.linewidth": 0.6,
    "font.family": "DejaVu Sans",
})

# ─────────────────────────────────────────────────────────
# Fig 1: distribution of year-to-year Pearson r, and by season pair
# ─────────────────────────────────────────────────────────
fig1, axes1 = plt.subplots(1, 2, figsize=(14, 5))
fig1.suptitle("3D Tensor Profile — Year-to-Year Pearson r", fontsize=14,
              fontweight="bold", color=FG)

# (a) Histogram
ax = axes1[0]
r_vals = ytoy["pearson_r"].dropna()
ax.hist(r_vals, bins=40, color=C1, alpha=0.8, edgecolor=BG, linewidth=0.4)
median_r = r_vals.median()
ax.axvline(median_r, color="white", ls="--", lw=1.5, label=f"Median = {median_r:.3f}")
ax.axvline(r_vals.mean(), color="#FFD700", ls=":", lw=1.5, label=f"Mean = {r_vals.mean():.3f}")
ax.set_xlabel("Pearson r  (yr N vs yr N+1)", fontsize=11)
ax.set_ylabel("Count", fontsize=11)
ax.set_title("Distribution of YtoY Pearson r", fontsize=11, color=FG)
ax.legend(fontsize=9, framealpha=0.2)
ax.grid(True)

# (b) Box plot per season pair
ax2 = axes1[1]
ytoy["pair"] = ytoy["yr1"].astype(str) + "→" + ytoy["yr2"].astype(str)
pairs_order = sorted(ytoy["pair"].unique())
data_per_pair = [ytoy[ytoy["pair"] == p]["pearson_r"].values for p in pairs_order]
bp = ax2.boxplot(data_per_pair, labels=pairs_order, patch_artist=True,
                 medianprops=dict(color="white", lw=2))
colors_box = [C1, C2, C3, "#9B5DE5"]
for i, patch in enumerate(bp["boxes"]):
    patch.set_facecolor(colors_box[i % len(colors_box)])
    patch.set_alpha(0.7)
ax2.set_xlabel("Season Pair", fontsize=11)
ax2.set_ylabel("Pearson r", fontsize=11)
ax2.set_title("YtoY r by Season Pair", fontsize=11, color=FG)
ax2.grid(True)

plt.tight_layout()
plt.savefig(FIGURES_DIR / "fig1_ytoy_distribution.png", dpi=150, bbox_inches="tight")
print("💾 fig1_ytoy_distribution.png")

# ─────────────────────────────────────────────────────────
# Fig 2: Pearson r vs cosine similarity scatter
# ─────────────────────────────────────────────────────────
fig2, ax3 = plt.subplots(figsize=(7, 6))
fig2.suptitle("Pearson r vs Cosine Similarity (per Batter-Year Pair)",
              fontsize=13, fontweight="bold", color=FG)

sc = ax3.scatter(ytoy["pearson_r"], ytoy["cosine"],
                 c=ytoy["n_yr1"], cmap="plasma", s=18, alpha=0.7, linewidths=0)
cbar = plt.colorbar(sc, ax=ax3)
cbar.set_label("PA (yr1)", fontsize=9, color=FG)
m, b, r_reg, *_ = stats.linregress(ytoy["pearson_r"].dropna(), ytoy["cosine"].dropna())
xline = np.linspace(ytoy["pearson_r"].min(), ytoy["pearson_r"].max(), 100)
ax3.plot(xline, m * xline + b, color="white", lw=1.5, ls="--",
         label=f"r = {r_reg:.3f}")
ax3.set_xlabel("Pearson r", fontsize=11)
ax3.set_ylabel("Cosine Similarity", fontsize=11)
ax3.legend(fontsize=9, framealpha=0.2)
ax3.grid(True)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "fig2_pearson_vs_cosine.png", dpi=150, bbox_inches="tight")
print("💾 fig2_pearson_vs_cosine.png")

# ─────────────────────────────────────────────────────────
# Fig 3: one batter's tensors (EV × LA heatmap, SA marginal)
#   → picks the batters with the most batted balls, or a given batter
# ─────────────────────────────────────────────────────────
def plot_tensor_profile(batter_id, years_to_plot=None, save_prefix="fig3"):
    """
    Plot a batter's tensor for each season as 2D heatmap slices.
    Shows the EV(y) × LA(x) marginal next to the SA marginal.
    """
    avail_years = sorted(y for b, y in tensor_dict if b == batter_id)
    if not avail_years:
        print(f"  ⚠ No data for batter {batter_id}"); return

    if years_to_plot is None:
        years_to_plot = avail_years

    n_yr = len(years_to_plot)
    fig, axes = plt.subplots(2, n_yr, figsize=(5.5 * n_yr, 9))
    if n_yr == 1:
        axes = axes.reshape(2, 1)
    fig.patch.set_facecolor(BG)
    fig.suptitle(f"Batter {batter_id}  |  Tensor Profile", fontsize=13,
                 fontweight="bold", color=FG, y=1.01)

    ev_centers = (EV_EDGES[:-1] + EV_EDGES[1:]) / 2
    la_centers = (LA_EDGES[:-1] + LA_EDGES[1:]) / 2
    sa_centers = (SA_EDGES[:-1] + SA_EDGES[1:]) / 2

    for col, yr in enumerate(years_to_plot):
        if (batter_id, yr) not in tensor_dict:
            continue
        T = tensor_dict[(batter_id, yr)]   # (N_EV, N_LA, N_SA)

        # ── Top: EV × LA marginal (summed over SA) ──
        ev_la = T.sum(axis=2)              # (N_EV, N_LA)
        ax_top = axes[0][col]
        ax_top.set_facecolor(BG)
        sns.heatmap(ev_la, ax=ax_top,
                    xticklabels=[f"{v:.0f}" for v in la_centers],
                    yticklabels=[f"{v:.0f}" for v in ev_centers],
                    cmap="YlOrRd", linewidths=0, cbar_kws={"shrink": 0.7})
        ax_top.set_title(f"{yr}  (n={count_dict[(batter_id, yr)]})",
                         fontsize=11, color=FG)
        ax_top.set_xlabel("Launch Angle (°)", fontsize=9)
        ax_top.set_ylabel("Exit Velocity (mph)", fontsize=9)
        ax_top.tick_params(labelsize=7)
        # Show only 5 tick labels
        ax_top.set_xticks(np.linspace(0, N_LA - 1, 5))
        ax_top.set_xticklabels([f"{la_centers[int(i)]:.0f}" for i in np.linspace(0, N_LA - 1, 5)])
        ax_top.set_yticks(np.linspace(0, N_EV - 1, 5))
        ax_top.set_yticklabels([f"{ev_centers[int(i)]:.0f}" for i in np.linspace(0, N_EV - 1, 5)])

        # ── Bottom: SA marginal (summed over EV × LA) ──
        sa_margin = T.sum(axis=(0, 1))     # (N_SA,)
        ax_bot = axes[1][col]
        ax_bot.set_facecolor(BG)
        ax_bot.bar(sa_centers, sa_margin, width=SA_BIN_SIZE * 0.85,
                   color=C2, alpha=0.8, edgecolor=BG, linewidth=0.3)
        ax_bot.axvline(0, color="white", lw=0.8, ls="--", alpha=0.6)
        ax_bot.set_xlabel("Spray Angle (°)", fontsize=9)
        ax_bot.set_ylabel("Probability", fontsize=9)
        ax_bot.set_title(f"SA Distribution  {yr}", fontsize=10, color=FG)
        ax_bot.grid(axis="y")
        # Labels: negative = pull side / positive = opposite field
        ax_bot.text(SA_MIN + 2, sa_margin.max() * 0.92, "Pull",
                    color="#E63946", fontsize=8, alpha=0.9)
        ax_bot.text(SA_MAX - 10, sa_margin.max() * 0.92, "Oppo",
                    color="#2A9D8F", fontsize=8, alpha=0.9)

    plt.tight_layout()
    out_path = FIGURES_DIR / f"{save_prefix}_batter{batter_id}.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"💾 {out_path}")


# Plot the 3 batters with the most batted balls
top3_batters = (
    pd.Series(count_dict)
    .reset_index()
    .rename(columns={"level_0": "batter", "level_1": "year", 0: "n"})
    .groupby("batter")["n"].sum()
    .nlargest(3).index.tolist()
)

for bid in top3_batters:
    avail = sorted(y for b, y in tensor_dict if b == bid)
    plot_tensor_profile(bid, years_to_plot=avail, save_prefix="fig3_tensor")

# ─────────────────────────────────────────────────────────
# Fig 4: heatmaps of the 10 batters with the highest vs lowest mean Pearson r
# ─────────────────────────────────────────────────────────
# Mean r per batter
mean_r = (ytoy.groupby("batter")["pearson_r"]
          .mean().sort_values(ascending=False))

top10    = mean_r.head(10).index.tolist()
bottom10 = mean_r.tail(10).index.tolist()

def ev_la_marginal(batter_id):
    """EV×LA marginal of the batter's tensor averaged over all seasons"""
    tensors = [tensor_dict[(batter_id, y)]
               for _, y in [(b, yr) for b, yr in tensor_dict if b == batter_id]]
    if not tensors: return None
    return np.mean(tensors, axis=0).sum(axis=2)   # (N_EV, N_LA)

fig4, axes4 = plt.subplots(4, 5, figsize=(18, 14))
fig4.patch.set_facecolor(BG)
fig4.suptitle("Top-10 (Highest YtoY r)  vs  Bottom-10 (Lowest YtoY r)\n"
              "EV × LA Marginal (averaged across seasons)",
              fontsize=13, fontweight="bold", color=FG)

for i, (bid, color_title) in enumerate(
        [(b, C3) for b in top10] + [(b, C1) for b in bottom10]):
    row, col = divmod(i, 5)
    ax4 = axes4[row][col]
    ax4.set_facecolor(BG)

    M = ev_la_marginal(bid)
    if M is None:
        ax4.axis("off"); continue

    sns.heatmap(M, ax=ax4, cmap="YlOrRd", linewidths=0,
                cbar=False, xticklabels=False, yticklabels=False)
    label = "▲ HIGH r" if i < 10 else "▼ LOW r"
    avg_r = mean_r.get(bid, np.nan)
    ax4.set_title(f"Batter {bid}\n{label}  r={avg_r:.3f}",
                  fontsize=8, color=color_title)

plt.tight_layout()
plt.savefig(FIGURES_DIR / "fig4_top_bottom_heatmap.png", dpi=150, bbox_inches="tight")
print("💾 fig4_top_bottom_heatmap.png")

plt.show()
print("\n✅ All analyses done")