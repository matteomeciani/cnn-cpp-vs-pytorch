"""Regenerates every figure in assets/ from the measurements in results/santis/."""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results' / 'santis'
ASSETS = ROOT / 'assets'

LADDER_C = '#257de0'
BRANCH_C = '#f47230'
TEXT = '#191919'
MUTED = '#666666'
GRID = '#e6e6e6'

LADDER = ['Baseline Nested-Loop', 'Restructured Nested-Loop', 'Hoisted Vars + restrict',
          'Reordered Nested-Loop', 'Specialized Implementation', 'NEON Blocked Implementation',
          'Specialized MaxPool2D']
BRANCHES = ['Baseline w. blocking', 'Baseline w. im2col matrix multiplication']
SHORT = {
    'Baseline Nested-Loop': 'Baseline',
    'Restructured Nested-Loop': 'Restructured',
    'Hoisted Vars + restrict': 'Hoisted + restrict',
    'Reordered Nested-Loop': 'Reordered',
    'Specialized Implementation': 'Specialized',
    'NEON Blocked Implementation': 'NEON blocked',
    'Specialized MaxPool2D': 'NEON + spec. MaxPool',
    'Baseline w. blocking': 'Blocked (side branch)',
    'Baseline w. im2col matrix multiplication': 'im2col + GEMM (side branch)',
}

# Table 1 of the report: FLOPs per sample.
LAYER_FLOPS = [('Conv2d 1→32', 389_376), ('Conv2d 32→64', 4_460_544),
               ('Conv2d 64→128', 1_327_104), ('Linear 128→10', 2_560)]

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 11, 'text.color': TEXT,
    'axes.labelcolor': MUTED, 'xtick.color': MUTED, 'ytick.color': TEXT,
    'axes.edgecolor': GRID, 'axes.spines.top': False, 'axes.spines.right': False,
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
})


def load_timing(batch):
    with open(RESULTS / f'cpp_timing_batch{batch}.json') as f:
        return {e['name']: e for e in json.load(f)}


def pytorch_ms():
    text = (RESULTS / 'run_batch1.txt').read_text()
    return float(re.search(r'Python/PyTorch\s+\|\s+([\d.]+) s', text).group(1)) * 1e3


def color(name):
    return BRANCH_C if name in BRANCHES else LADDER_C


def legend_handles():
    return [plt.Rectangle((0, 0), 1, 1, color=LADDER_C, label='Cumulative ladder'),
            plt.Rectangle((0, 0), 1, 1, color=BRANCH_C, label='Side branch from baseline'),
            plt.Line2D([0], [0], color=TEXT, ls='--', lw=1.5, label='PyTorch (1 thread)')]


def draw_time_bars(ax, names, ms, py_ms, shown=None):
    shown = len(names) if shown is None else shown
    y = list(range(len(names)))[::-1]
    ax.barh(y[:shown], ms[:shown], color=[color(n) for n in names[:shown]], height=0.7,
            edgecolor='white', linewidth=2)
    for yi, v in zip(y[:shown], ms[:shown]):
        ax.text(v + 0.06, yi, f'{v:.2f} ms', va='center', fontsize=10, color=TEXT)
    ax.axvline(py_ms, color=TEXT, ls='--', lw=1.5)
    ax.text(py_ms + 0.06, len(names) - 0.35, f'PyTorch {py_ms:.2f} ms', fontsize=10, color=TEXT)
    ax.set_yticks(y, [SHORT[n] for n in names])
    ax.set_xlim(0, max(ms) * 1.18)
    ax.set_ylim(-0.6, len(names) - 0.1)
    ax.set_xlabel('Median time per inference, batch size 1 (ms, lower is better)')
    ax.grid(axis='x', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis='y', length=0)


def fig_time_per_variant(t1, py_ms):
    names = LADDER[:1] + BRANCHES + LADDER[1:]
    names = sorted(names, key=lambda n: -t1[n]['median_time_sec'])
    ms = [t1[n]['median_time_sec'] * 1e3 for n in names]

    fig, ax = plt.subplots(figsize=(10, 5.2))
    draw_time_bars(ax, names, ms, py_ms)
    ax.legend(handles=legend_handles(), loc='lower right', frameon=False)
    ax.set_title('C++ forward-pass variants vs PyTorch on one Neoverse V2 core',
                 loc='left', fontsize=13, pad=12)
    fig.tight_layout()
    fig.savefig(ASSETS / 'time_per_variant.png', dpi=150)
    plt.close(fig)


def fig_hero_gif(t1, py_ms):
    names = LADDER[:1] + BRANCHES + LADDER[1:]
    names = sorted(names, key=lambda n: -t1[n]['median_time_sec'])
    ms = [t1[n]['median_time_sec'] * 1e3 for n in names]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    frames = list(range(1, len(names) + 1)) + [len(names)] * 6

    def update(k):
        ax.clear()
        draw_time_bars(ax, names, ms, py_ms, shown=k)
        ax.legend(handles=legend_handles(), loc='lower right', frameon=False)
        ax.set_title('From naive loops to NEON: 4.49 ms → 0.33 ms (13.5×)',
                     loc='left', fontsize=13, pad=12)
        fig.tight_layout()

    FuncAnimation(fig, update, frames=frames).save(ASSETS / 'hero.gif', writer=PillowWriter(fps=2), dpi=90)
    plt.close(fig)


def fig_speedup_ladder(t1):
    base = t1['Baseline Nested-Loop']['median_cycles']
    sp = [base / t1[n]['median_cycles'] for n in LADDER]
    xb = [len(LADDER) + 0.6, len(LADDER) + 1.6]
    spb = [base / t1[n]['median_cycles'] for n in BRANCHES]

    fig, ax = plt.subplots(figsize=(10, 5))
    bands = [(-0.5, 3.5, 'General: any stride / padding'),
             (3.5, 4.5, 'Stride 1,\nno padding'),
             (4.5, 6.5, 'AArch64 NEON only')]
    for i, (a, b, label) in enumerate(bands):
        ax.axvspan(a, b, color='#f4f4f4' if i % 2 == 0 else '#fafafa', lw=0)
        ax.text((a + b) / 2, 15.2, label, ha='center', va='top', fontsize=9.5, color=MUTED)
    ax.plot(range(len(LADDER)), sp, color=LADDER_C, lw=2, marker='o', ms=8,
            markeredgecolor='white', markeredgewidth=2, label='Cumulative ladder')
    ax.plot(xb, spb, ls='none', color=BRANCH_C, marker='o', ms=8,
            markeredgecolor='white', markeredgewidth=2, label='Side branch from baseline')
    for x, v in list(zip(range(len(LADDER)), sp)) + list(zip(xb, spb)):
        ax.text(x, v + 0.55, f'{v:.2f}×', ha='center', fontsize=10, color=TEXT)
    ax.set_xticks(list(range(len(LADDER))) + xb,
                  [SHORT[n].replace(' + ', '\n+ ') for n in LADDER] + ['Blocked', 'im2col\n+ GEMM'],
                  fontsize=9.5)
    ax.set_ylim(0, 15.5)
    ax.set_xlim(-0.5, xb[-1] + 0.6)
    ax.set_ylabel('Speedup over baseline (median cycles)')
    ax.grid(axis='y', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc='center left', bbox_to_anchor=(0.0, 0.62), frameon=False)
    ax.set_title('Where the speedup comes from: the last, non-portable step',
                 loc='left', fontsize=13, pad=12)
    fig.tight_layout()
    fig.savefig(ASSETS / 'speedup_ladder.png', dpi=150)
    plt.close(fig)


def fig_batch_scaling(t1, t100):
    names = LADDER[:1] + BRANCHES + LADDER[1:]
    names = sorted(names, key=lambda n: -t1[n]['median_time_sec'])
    b1 = [t1[n]['median_time_sec'] * 1e3 for n in names]
    b100 = [t100[n]['median_time_sec'] * 1e3 / 100 for n in names]

    fig, ax = plt.subplots(figsize=(10, 5.2))
    y = list(range(len(names)))[::-1]
    h = 0.36
    ax.barh([v + h / 2 for v in y], b1, height=h, color=LADDER_C, label='Batch size 1',
            edgecolor='white', linewidth=1)
    ax.barh([v - h / 2 for v in y], b100, height=h, color=BRANCH_C, label='Batch size 100 (per image)',
            edgecolor='white', linewidth=1)
    ax.set_yticks(y, [SHORT[n] for n in names])
    ax.tick_params(axis='y', length=0)
    ax.set_xlabel('Median time per image (ms)')
    ax.grid(axis='x', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc='lower right', frameon=False)
    ax.set_title('C++ cost per image barely changes with batch size', loc='left', fontsize=13, pad=12)
    fig.tight_layout()
    fig.savefig(ASSETS / 'batch_scaling.png', dpi=150)
    plt.close(fig)


def fig_flops():
    total = sum(f for _, f in LAYER_FLOPS)
    names = [n for n, _ in LAYER_FLOPS][::-1]
    mflop = [f / 1e6 for _, f in LAYER_FLOPS][::-1]

    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.barh(names, mflop, color=LADDER_C, height=0.6)
    for i, v in enumerate(mflop):
        amount = f'{v:.2f} MFLOP' if v >= 0.01 else f'{v * 1e6:,.0f} FLOP'
        ax.text(v + 0.05, i, f'{amount} ({100 * v * 1e6 / total:.2g} %)', va='center', fontsize=10)
    ax.set_xlim(0, max(mflop) * 1.45)
    ax.set_xlabel('FLOPs per image (millions); pooling and ReLU are negligible')
    ax.grid(axis='x', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis='y', length=0)
    ax.set_title(f'Cost per image: {total / 1e6:.2f} MFLOP, 99.96 % in the convolutions',
                 loc='left', fontsize=13, pad=12)
    fig.tight_layout()
    fig.savefig(ASSETS / 'flops_per_layer.png', dpi=150)
    plt.close(fig)


def fig_social_preview(t1, py_ms):
    fig = plt.figure(figsize=(12.8, 6.4), dpi=100)
    fig.text(0.06, 0.78, 'CNN inference: C++ vs PyTorch', fontsize=34, weight='bold', color=TEXT)
    fig.text(0.06, 0.68, 'Nine hand-written forward passes for an MNIST CNN, on one Arm Neoverse V2 core',
             fontsize=16, color=MUTED)
    stats = [('13.5×', 'faster than the\nnaive C++ baseline'),
             ('within 3 %', 'of single-thread\nPyTorch'),
             ('9 / 9', 'variants match PyTorch\non 10,000 images')]
    for x, (big, small) in zip([0.06, 0.20, 0.38], stats):
        fig.text(x, 0.47, big, fontsize=24, weight='bold', color=LADDER_C)
        fig.text(x, 0.43, small, fontsize=12, color=MUTED, va='top')
    fig.text(0.06, 0.08, 'C++17  ·  ARM NEON  ·  PyTorch  ·  HPC4WC, ETH Zurich', fontsize=14, color=MUTED)

    ax = fig.add_axes([0.63, 0.14, 0.33, 0.46])
    ms = [t1[n]['median_time_sec'] * 1e3 for n in LADDER]
    ax.bar(range(len(LADDER)), ms, color=LADDER_C, width=0.7, edgecolor='white', linewidth=2)
    ax.axhline(py_ms, color=TEXT, ls='--', lw=1.5)
    ax.text(len(LADDER) - 0.5, py_ms + 0.12, 'PyTorch', ha='right', fontsize=11)
    ax.set_xticks([0, len(LADDER) - 2], ['Baseline', 'NEON'], fontsize=11)
    ax.set_ylabel('ms per image', fontsize=11)
    ax.tick_params(axis='x', length=0)
    ax.grid(axis='y', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.savefig(ASSETS / 'social_preview.png', dpi=100)
    plt.close(fig)


def main():
    ASSETS.mkdir(exist_ok=True)
    t1, t100, py_ms = load_timing(1), load_timing(100), pytorch_ms()
    fig_time_per_variant(t1, py_ms)
    fig_hero_gif(t1, py_ms)
    fig_speedup_ladder(t1)
    fig_batch_scaling(t1, t100)
    fig_flops()
    fig_social_preview(t1, py_ms)


if __name__ == '__main__':
    main()
