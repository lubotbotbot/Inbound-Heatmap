"""Del Monte pallet quality dashboard: counts, occurrence rates and relative intensity.
Run: python delmonte_dashboard_updated.py --input results/damage_summary.csv --output results
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, PowerNorm
from matplotlib.patches import FancyBboxPatch

SIDES = ['Front', 'Left', 'Back', 'Right']
COLS, ROWS = 15, 12
COLORS = ['#f4f7f7', '#fff2bd', '#ffbc65', '#ed6546', '#a80d36']
CMAP = LinearSegmentedColormap.from_list('damage', COLORS)


def prepare_data(raw):
    required = {'side', 'row', 'col', 'damage_count', 'pallets_inspected'}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f'Missing CSV columns: {sorted(missing)}')
    data = raw.copy()
    data['side'] = data['side'].astype(str).str.strip().str.title()
    if not data['side'].isin(SIDES).all():
        raise ValueError('Unexpected pallet side in CSV')
    for c in ['row', 'col', 'damage_count', 'pallets_inspected']:
        data[c] = pd.to_numeric(data[c], errors='raise')
    if data.duplicated(['side', 'row', 'col']).any():
        raise ValueError('Duplicate side/row/col locations in CSV')
    if not data['row'].between(1, ROWS).all() or not data['col'].between(1, COLS).all():
        raise ValueError('Out-of-range row or column')
    if (data['damage_count'] < 0).any() or (data['pallets_inspected'] <= 0).any():
        raise ValueError('Counts must be nonnegative and inspected totals positive')
    if (data['damage_count'] > data['pallets_inspected']).any():
        raise ValueError('Damage count exceeds inspections for a cell')
    maximum = float(data['damage_count'].max())
    data['relative_intensity_pct'] = (data['damage_count'] / maximum * 100 if maximum else 0).round(2)
    data['occurrence_rate_pct'] = (data['damage_count'] / data['pallets_inspected'] * 100).round(2)
    return data


def dashboard(data, output, metric):
    settings = {
        'count': ('damage_count', 'Marked pallets per cell', 'Number of inspected sheets marked at this cell', 'pallet_dashboard_counts.png'),
        'occurrence': ('occurrence_rate_pct', 'Defect occurrence rate', 'Inspections with a mark at this cell (%)', 'pallet_dashboard_frequency.png'),
        'intensity': ('relative_intensity_pct', 'Relative defect intensity', 'Relative to most frequently marked cell (%)', 'pallet_dashboard_relative_intensity.png'),
    }
    value_col, subtitle, legend, filename = settings[metric]
    n = int(data['pallets_inspected'].max())
    marked = int(data['damage_count'].sum())
    unique_locations = int((data['damage_count'] > 0).sum())
    side_totals = data.groupby('side')['damage_count'].sum()
    top_side = side_totals.idxmax() if marked else 'None yet'
    max_value = max(float(data[value_col].max()), 1) if metric == 'count' else 100
    # Same linear scale for counts/intensity: preserves honest comparability.
    norm = Normalize(vmin=0, vmax=max_value)

    fig = plt.figure(figsize=(15, 12), facecolor='#f5f7fa')
    fig.text(.055, .953, 'DEL MONTE  /  QUALITY INSPECTION', fontsize=12, weight='bold', color='#b31036')
    fig.text(.055, .912, 'Pallet Damage Location Dashboard', fontsize=25, weight='bold', color='#14253d')
    fig.text(.055, .879, f'{subtitle}  •  All successfully scanned inspection sheets', fontsize=11, color='#65748a')

    cards = [('INSPECTIONS PROCESSED', f'{n:,}'), ('MARKED CELL OCCURRENCES', f'{marked:,}'),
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
        sub = data[data.side == side]
        mat = np.zeros((ROWS, COLS))
        for r in sub.itertuples(index=False):
            mat[int(r.row)-1, int(r.col)-1] = float(getattr(r, value_col))
        im = ax.imshow(mat, cmap=CMAP, norm=norm, interpolation='nearest', aspect='auto')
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
    cb.set_label(legend, fontsize=10, color='#52637b', labelpad=8)
    fig.text(.055, .015, 'Marks represent observed areas of concern, not confirmed counts of damaged cans.',
             fontsize=9, color='#68798b')
    path = output / filename
    fig.savefig(path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    print('Created:', path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='results/damage_summary.csv')
    parser.add_argument('--output', default='results')
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    data = prepare_data(pd.read_csv(args.input))
    data.to_csv(out / 'damage_metrics_extended.csv', index=False)
    for mode in ('count', 'occurrence', 'intensity'):
        dashboard(data, out, mode)
    print('Created:', out / 'damage_metrics_extended.csv')

if __name__ == '__main__':
    main()
