"""Create a presentation-ready Del Monte pallet damage dashboard from damage_summary.csv.
Run: python pallet_dashboard.py --input results/damage_summary.csv --output results
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyBboxPatch

SIDES = ['Front', 'Left', 'Back', 'Right']
COLS, ROWS = 15, 12
COLORS = ['#f4f7f7', '#fff2bd', '#ffbc65', '#ed6546', '#a80d36']
CMAP = LinearSegmentedColormap.from_list('damage', COLORS)

def dashboard(data, output, metric):
    count_mode = metric == 'count'
    value_col = 'damage_count' if count_mode else 'damage_frequency_pct'
    max_value = max(int(data['pallets_inspected'].max()), 1) if count_mode else 100
    n = int(data['pallets_inspected'].max())
    marked = int(data['damage_count'].sum())
    unique_locations = int((data['damage_count'] > 0).sum())
    side_totals = data.groupby('side')['damage_count'].sum()
    top_side = side_totals.idxmax() if marked else 'None yet'

    fig = plt.figure(figsize=(15, 12), facecolor='#f5f7fa')
    fig.text(.055, .953, 'DEL MONTE  /  QUALITY INSPECTION', fontsize=12, weight='bold', color='#b31036')
    fig.text(.055, .912, 'Pallet Damage Location Dashboard', fontsize=25, weight='bold', color='#14253d')
    fig.text(.055, .879, f'{"Marked pallets per cell" if count_mode else "Frequency of marked cells"}  •  All scanned inspection sheets', fontsize=11, color='#65748a')

    cards = [('PALLETS INSPECTED', f'{n:,}'), ('MARKED CELL OCCURRENCES', f'{marked:,}'),
             ('LOCATIONS EVER MARKED', f'{unique_locations:,} / 720'), ('MOST MARKED SIDE', top_side)]
    for i, (label, val) in enumerate(cards):
        x = .055 + i*.235
        patch = FancyBboxPatch((x, .782), .218, .077, boxstyle='round,pad=0.009,rounding_size=0.012',
                               facecolor='white', edgecolor='#e0e5ed', transform=fig.transFigure, linewidth=.9)
        fig.patches.append(patch)
        fig.text(x+.013, .831, label, fontsize=9, color='#6c7889', weight='bold')
        fig.text(x+.013, .797, val, fontsize=20, color='#152840', weight='bold')

    positions = [(0.055, .432), (0.535, .432), (0.055, .09), (0.535, .09)]
    im = None
    for side, (x, y) in zip(SIDES, positions):
        ax = fig.add_axes([x, y, .405, .267])
        sub = data[data.side.str.lower() == side.lower()]
        mat = np.zeros((ROWS, COLS))
        for r in sub.itertuples(index=False):
            row, col = int(r.row), int(r.col)
            if 1 <= row <= ROWS and 1 <= col <= COLS:
                mat[row-1, col-1] = float(getattr(r, value_col))
        im = ax.imshow(mat, cmap=CMAP, norm=Normalize(0, max_value), interpolation='nearest', aspect='auto')
        ax.set_title(f'{side.upper()}   •   {int(sub.damage_count.sum()):,} marks', loc='left',
                     fontsize=12, weight='bold', color='#14253d', pad=12)
        ax.set_xticks(np.arange(COLS), np.arange(1, COLS+1), fontsize=8, color='#63738a')
        ax.set_yticks(np.arange(ROWS), np.arange(1, ROWS+1), fontsize=8, color='#63738a')
        ax.set_xticks(np.arange(-.5, COLS, 1), minor=True)
        ax.set_yticks(np.arange(-.5, ROWS, 1), minor=True)
        ax.grid(which='minor', color='#ffffff', linewidth=1.3)
        ax.tick_params(which='both', length=0)
        for spine in ax.spines.values(): spine.set_visible(False)
        ax.set_xlabel('Column  →', fontsize=9, color='#63738a')
    cb_ax = fig.add_axes([.285, .048, .43, .015])
    cb = fig.colorbar(im, cax=cb_ax, orientation='horizontal')
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=9, length=0, colors='#65748a')
    cb.set_label('Number of pallets marked at this cell' if count_mode else 'Pallets marked at this cell (%)',
                 fontsize=10, color='#52637b', labelpad=8)
    fig.text(.055, .015, 'A mark indicates an observed area of concern, not a confirmed count of damaged cans.',
             fontsize=9, color='#68798b')
    path = output / ('pallet_dashboard_counts.png' if count_mode else 'pallet_dashboard_frequency.png')
    fig.savefig(path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    print('Created:', path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='results/damage_summary.csv')
    parser.add_argument('--output', default='results')
    args = parser.parse_args()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.input)
    for mode in ('frequency', 'count'):
        dashboard(data, out, mode)
