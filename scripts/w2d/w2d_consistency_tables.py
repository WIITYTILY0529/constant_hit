"""
One tall PNG with the 5 most and 5 least consistent cells for each direction (pull/center/oppo).
The tables show only Batter and W2D.
"""
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from _paths import ensure_directories, PROCESSED_DATA_DIR, W2D_FIGURES_DIR


def render(ax, dft, title, header):
    ax.axis('off')
    ax.set_title(title, fontweight='bold', fontsize=15, pad=8)
    cell = dft[['batter_name']].copy()
    cell['W2D'] = dft['w_obs'].map(lambda x: f'{x:.3f}')
    tbl = ax.table(cellText=cell.values,
                   colLabels=['Batter', 'W2D'],
                   cellLoc='center', loc='center')
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(13)
    tbl.scale(1, 2.4)
    for j in range(2):
        tbl[0, j].set_facecolor(header)
        tbl[0, j].set_text_props(color='white', weight='bold')


def main():
    ensure_directories()

    r = pd.read_csv(PROCESSED_DATA_DIR / 'w2d_distribution_by_side.csv')
    sides = ['pull', 'center', 'oppo']


    # 6 blocks (3 directions × most/least consistent) laid out tall (3 rows × 2 columns)
    fig, axes = plt.subplots(3, 2, figsize=(9, 11))
    for i, side in enumerate(sides):
        d = r[r['side'] == side]
        best = d.nsmallest(5, 'w_obs').reset_index(drop=True)
        worst = d.nlargest(5, 'w_obs').reset_index(drop=True)
        render(axes[i, 0], best, f'{side.upper()} — Most consistent', '#2C7BB6')
        render(axes[i, 1], worst, f'{side.upper()} — Least consistent', '#D7191C')

    plt.suptitle('Year-to-Year Batted-Ball Consistency by Direction',
                 fontsize=17, fontweight='bold')
    plt.subplots_adjust(left=0.05, right=0.95, top=0.93, bottom=0.03, hspace=0.15, wspace=0.15)
    plt.savefig(W2D_FIGURES_DIR / 'w2d_consistency_tables.png', dpi=150, bbox_inches='tight')
    plt.close()
    print('Saved: w2d_consistency_tables.png')


if __name__ == "__main__":
    main()
