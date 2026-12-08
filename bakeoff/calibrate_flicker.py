"""calibrate evaluate.py's flicker columns with deterministic filters (CPU, OpenCV, no files written).

    nice python bakeoff/calibrate_flicker.py > results/flicker_calibration_v2.txt

(v1, results/flicker_calibration.txt, has the first four columns only; v2 adds flicker_mr, flicker_mr_norm.)

First 10 clips of data/subset50, every frame. Each case maps the input clip to an output clip in memory; flicker,
flicker_norm, resid, psnr_in, flicker_mr and flicker_mr_norm use evaluate.py's own pair_stats/temporal_row, per clip, then the mean over clips
(as evaluate.py's table). Consistent edits (offset, unsharp) should give low flicker_norm; jitter about 2.
The jitter is a global brightness shift, so its mean-removed flicker_mr is about 0, as the constant offset's.
"""
import math
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from evaluate import frames, pair_stats, temporal_row  # noqa: E402
from inference import list_clips, windows  # noqa: E402  (submission/, put on the path by evaluate)

DATA, N_CLIPS, JIT = os.path.join(ROOT, 'data', 'subset50'), 10, 3


def unsharp(amount):
    return lambda w, rng: cv2.addWeighted(w[1], 1 + amount, cv2.GaussianBlur(w[1], (0, 0), 1.0), -amount, 0)


def shift(f, d):
    return np.clip(f.astype(np.int16) + d, 0, 255).astype(np.uint8)


CASES = {  # name -> f(window (prev, cur, next), rng) -> output frame
    'Identity': lambda w, rng: w[1],
    'Offset': lambda w, rng: shift(w[1], 3),
    'UnsharpHalf': unsharp(0.5),
    'UnsharpOnePointFive': unsharp(1.5),
    'Jitter': lambda w, rng: shift(w[1], rng.choice((-JIT, JIT))),
    'TemporalMedian': lambda w, rng: np.maximum(np.minimum(w[0], w[1]), np.minimum(np.maximum(w[0], w[1]), w[2])),  # median of 3
}
LABEL = {'Identity': 'identity', 'Offset': 'constant +3', 'UnsharpHalf': 'unsharp 0.5', 'UnsharpOnePointFive':
         'unsharp 1.5', 'Jitter': 'jitter +-3 (seed 0)', 'TemporalMedian': 'temporal median 3'}


def main():
    rng = np.random.default_rng(0)
    rows = {c: [] for c in CASES}
    clips = list_clips(DATA)[:N_CLIPS]
    for name in clips:
        acc = {c: [0.0, 0, [], [], [], [], None] for c in CASES}  # se, n_px, resid, flick, resid_mr, flick_mr, prev
        for a, w in windows(frames(os.path.join(DATA, name)), 3):
            for c, f in CASES.items():
                s = acc[c]
                e, ar, fl, s[6], arm, flm = pair_stats(a, f(w, rng), s[6])
                s[0] += e
                s[1] += a.size
                s[2].append(ar)
                s[4].append(arm)
                if fl is not None:
                    s[3].append(fl)
                    s[5].append(flm)
        for c, s in acc.items():
            rows[c].append(temporal_row(*s[:6]))
        print(f'{name} done', file=sys.stderr)
    cols = ('flicker', 'flicker_norm', 'resid', 'psnr_in', 'flicker_mr', 'flicker_mr_norm')
    print(f'flicker calibration: {len(clips)} clips of data/subset50 ({", ".join(clips)}), every frame; '
          'mean over clips of the per-clip value, evaluate.py formulas')
    print(f"{'case':<22}{'macro':<22}" + ''.join(f'{k:>16}' for k in cols))
    for c in CASES:
        m = {k: float(np.nanmean([r[k] for r in rows[c]])) if not all(math.isnan(r[k]) for r in rows[c]) else math.nan
             for k in cols}
        print(f'{LABEL[c]:<22}{c:<22}' + ''.join(f"{'--' if math.isnan(m[k]) else f'{m[k]:.4f}':>16}" for k in cols))


if __name__ == '__main__':
    main()
