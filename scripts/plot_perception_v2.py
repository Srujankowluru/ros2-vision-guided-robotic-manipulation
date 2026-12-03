#!/usr/bin/env python3
"""Coverage-vs-accuracy plots from outputs/metrics/perception_v2/results_<tag>.json (SYNTHETIC benchmark).

    python scripts/plot_perception_v2.py [--tag v2]

For each condition and mask source: poses are ranked by the reported sigma_xy (most trusted first); x = share of ALL
scenes covered, y = share of the covered poses with xy error <= 5 mm (solid) and <= 10 mm (dashed). A flat high
curve means the uncertainty ranks poses well. The marker is the pipeline's own accept decision (its operating point).
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
COL = {'gt_exact': '#1d3557', 'gt': '#2a9d8f', 'rule': '#e76f51', 'yolo_ft': '#264653', 'yolo_coco': '#999999'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='v2')
    a = ap.parse_args()
    res = json.loads((REPO / 'outputs' / 'metrics' / 'perception_v2' / f'results_{a.tag}.json').read_text())['summary']
    conds = list(res)
    fig, axs = plt.subplots(1, len(conds), figsize=(4.2 * len(conds), 3.8), sharey=True)
    for ax, key in zip(axs, conds):
        for s, u in res[key]['uncertainty'].items():
            cov = [p['coverage_of_all_scenes'] for p in u['curve']]
            ax.plot(cov, [p['frac_le_5mm'] for p in u['curve']], '-', color=COL[s], label=f'{s} <=5 mm')
            ax.plot(cov, [p['frac_le_10mm'] for p in u['curve']], '--', color=COL[s], label=f'{s} <=10 mm')
            src = res[key]['overall']['sources'].get(s)
            if src and src.get('accepted_n'):
                ax.plot([src['accept_rate']], [1 - src.get('false_accept_rate_10mm', 0)], 'o', color=COL[s], mfc='none', ms=9)
        ax.set_title(key, fontsize=10)
        ax.set_xlabel('coverage (share of all scenes)')
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
    axs[0].set_ylabel('share of covered poses within threshold')
    axs[-1].legend(fontsize=6, loc='lower left')
    fig.suptitle('Uncertainty-ranked coverage vs accuracy (synthetic). Circles: pipeline accept decision, y = 1 - false-accept(10 mm)', fontsize=9)
    fig.tight_layout()
    out = REPO / 'outputs' / 'figures' / f'perception_{a.tag}_coverage.png'
    fig.savefig(out, dpi=140)
    print('wrote', out)


if __name__ == '__main__':
    main()
