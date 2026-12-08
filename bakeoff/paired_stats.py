"""Per-clip paired statistics from an evaluate.py --per-clip CSV.

    python3 bakeoff/paired_stats.py results/round1_perclip.csv [--ref runs/realesr_animevideov3/subset50]

Per model and metric: the reference is the input row when the input has a value for that metric (NR-IQA),
else --ref (the base model; flicker, flicker_norm, resid and psnr_in are undefined for the input).
win = clips where the model is better than the reference (strictly); for resid and psnr_in "better" means
closer to the input. diff = model - reference, mean over clips with a 95% paired bootstrap CI
(1000 resamples of the clips, seed 0 per comparison).
"""
import argparse
import csv
import math
from collections import defaultdict

import numpy as np

META = ('dir', 'clip', 'format_ok')
LOWER = {'niqe', 'flicker', 'flicker_norm', 'resid'}


def paired(model, ref, lower, n_boot=1000, seed=0):
    """(n, wins, mean diff, ci lo, ci hi) over clips with finite values in both; model, ref: {clip: value}."""
    clips = [c for c in model if c in ref and math.isfinite(model[c]) and math.isfinite(ref[c])]
    if not clips:
        return None
    d = np.array([model[c] - ref[c] for c in clips])
    wins = int(((d < 0) if lower else (d > 0)).sum())
    boot = d[np.random.default_rng(seed).integers(0, len(d), (n_boot, len(d)))].mean(1)
    return len(d), wins, float(d.mean()), *np.percentile(boot, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv')
    ap.add_argument('--ref', default='runs/realesr_animevideov3/subset50', help='reference where the input has no value')
    a = ap.parse_args()
    vals = defaultdict(lambda: defaultdict(dict))  # dir -> metric -> clip -> value
    rows = list(csv.DictReader(open(a.csv)))
    metrics = [k for k in rows[0] if k not in META]
    for r in rows:
        for k in metrics:
            if r[k] != '':
                vals[r['dir']][k][r['clip']] = float(r[k])
    print(f'{a.csv}: paired per-clip comparisons, 95% bootstrap CI (1000 resamples, seed 0)')
    print(f"{'model':<36}{'metric':<14}{'reference':<10}{'n':>4}{'win':>8}{'mean diff':>12}{'95% CI':>22}")
    for d in list(vals):
        if d == 'input':
            continue
        for k in metrics:
            ref_dir = 'input' if vals.get('input', {}).get(k) else a.ref
            if ref_dir == d or not vals[d][k]:
                continue
            s = paired(vals[d][k], vals[ref_dir][k], k in LOWER)
            if s:
                n, w, m, lo, hi = s
                print(f"{d:<36}{k:<14}{'input' if ref_dir == 'input' else 'base':<10}{n:>4}{w / n:>8.2f}{m:>12.4f}"
                      f"{f'[{lo:.4f}, {hi:.4f}]':>22}")


if __name__ == '__main__':
    main()
