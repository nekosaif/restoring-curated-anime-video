"""Local scoring: checks output videos against the submission rules and scores them.

    python evaluate.py --input submission/val --output submission/val_output [other_output_dirs ...]

Per output folder:
  format    clips that pass every rule check (same name, resolution, frame count, fps; lossless)
  niqe, maniqa, clipiqa, hyperiqa    no-reference quality (pyiqa), mean over sampled frames
  flicker       mean |(O_t - O_t-1) - (I_t - I_t-1)| = mean |R_t - R_t-1|, R = O - I the residual, 0-255 units:
                temporal change of the model's edit. It grows with the edit's size too (see flicker_norm)
  flicker_norm  (mean over frames of mean |R_t - R_t-1|) / (mean over frames of mean |R_t|): temporal roughness
                per unit residual, dimensionless (0: the same edit every frame; ~2: an edit that flips sign
                every frame). -- when the residual is zero (identity)
  resid         mean |R_t|, 0-255: how much the model changes the input
  flicker_mr    flicker of the mean-removed residual R'_t = R_t - mean(R_t) (per-channel mean over the frame):
                a global brightness/colour drift between frames does not count, only spatially varying change
  flicker_mr_norm  flicker_mr / mean |R'_t|, as flicker_norm. -- when R' is zero (identity, constant offsets)
  psnr_in       PSNR of output vs input: how far the model moved from the source content
The input folder is scored too, as the baseline row (--skip-input-row drops it: it is identical every run).
--metrics none skips the IQA metrics (no pyiqa, no GPU): format and the temporal/psnr_in columns only.
--per-clip CSV writes one row per (output dir, clip) with every column, for paired statistics.
"""
import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
from fractions import Fraction
from itertools import zip_longest

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'submission'))
from inference import list_clips, read_frames  # noqa: E402  same decoding as the submission

FFPROBE = shutil.which('ffprobe') or os.path.expanduser('~/.local/bin/ffprobe')  # workers without a system ffprobe


def frames(path):
    cap = cv2.VideoCapture(path)
    yield from read_frames(cap)
    cap.release()


def probe(path):
    out = subprocess.run([FFPROBE, '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                          'stream=codec_name,profile,pix_fmt,width,height,r_frame_rate,nb_frames',
                          '-of', 'json', path], capture_output=True, text=True).stdout
    streams = json.loads(out or '{}').get('streams')
    return streams[0] if streams else None  # None: ffprobe cannot read it


def is_lossless(path, info):
    if info['codec_name'] == 'ffv1':
        return True
    if info['codec_name'] != 'h264':
        return False
    # x264 writes its settings into the stream; qp=0 (crf 0 maps to it) means lossless
    with open(path, 'rb') as f:
        head = f.read(4 << 20)
    m = re.search(rb'x264 - core.*?options: ([^\x00]*)', head, re.S)
    return bool(m) and re.search(rb'(^| )qp=0( |$)', m.group(1)) is not None


def check_format(src, dst, n_src, n_dst):
    if not os.path.isfile(dst):
        return ['missing']
    a, b = probe(src), probe(dst)
    problems = [f'{k} {b.get(k)} != {a.get(k)}' for k in ('width', 'height') if a.get(k) != b.get(k)]
    if Fraction(a['r_frame_rate']) != Fraction(b['r_frame_rate']):
        problems.append(f"fps {b['r_frame_rate']} != {a['r_frame_rate']}")
    if n_src != n_dst:
        problems.append(f'decoded frames {n_dst} != {n_src}')
    if b.get('nb_frames') and int(b['nb_frames']) != n_src:
        problems.append(f"container frames {b['nb_frames']} != {n_src}")
    if not is_lossless(dst, b):
        problems.append(f"not lossless ({b['codec_name']} {b.get('profile')})")
    elif b['pix_fmt'].startswith(('yuv420', 'yuv422', 'nv12')):
        problems.append(f"chroma subsampled ({b['pix_fmt']})")
    return problems


def iqa(metrics, img, device):
    import torch  # lazy, as pyiqa: --metrics none runs without either
    x = torch.from_numpy(img).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
    scores = {}
    for name, m in metrics.items():
        torch.manual_seed(0)  # MANIQA/HyperIQA score random crops: same crops for every model
        try:
            with torch.no_grad():
                scores[name] = m(x).item()
        except (torch.linalg.LinAlgError, np.linalg.LinAlgError):  # NIQE on flat frames (fades, solid cards)
            scores[name] = math.nan
    return scores


def pair_stats(a, b, prev=None):
    """One (input, output) frame pair, uint8. R = b - a, the residual; R' = R minus its per-channel frame mean.
    Returns (sum of squared error, mean |R_t|, mean |R_t - R_t-1| or None on the first frame, (R_t, R'_t) to pass
    as prev for the next frame, mean |R'_t|, mean |R'_t - R'_t-1| or None).
    |R_t - R_t-1| = |(O_t - O_t-1) - (I_t - I_t-1)|: the flicker term. int16 holds both differences exactly."""
    r = b.astype(np.int16) - a.astype(np.int16)
    rc = r - r.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    se = float(np.square(r, dtype=np.int32).sum())
    fl, flmr = (None, None) if prev is None else (float(np.abs(r - prev[0]).mean()), float(np.abs(rc - prev[1]).mean()))
    return se, float(np.abs(r).mean()), fl, (r, rc), float(np.abs(rc).mean()), flmr


def temporal_row(se, n_px, resid, flick, resid_mr, flick_mr):
    """Clip columns from the per-frame terms of pair_stats: se summed, the rest as per-frame lists."""
    mean = lambda v: float(np.mean(v)) if v else 0.0
    f, r, fm, rm = mean(flick), mean(resid), mean(flick_mr), mean(resid_mr)
    return {'flicker': f, 'flicker_norm': f / r if r else math.nan, 'resid': r,
            'psnr_in': 10 * math.log10(255 ** 2 / (se / n_px)) if se else math.inf,
            'flicker_mr': fm, 'flicker_mr_norm': fm / rm if rm > 1e-6 else math.nan}


def score_clip(src, dst, metrics, stride, device):
    """Quality of dst (dst=None scores src alone), plus flicker, flicker_norm, resid and PSNR vs src."""
    q = {k: [] for k in metrics}
    se, n_px, flick, resid, flick_mr, resid_mr, n_src, n_dst, prev = 0.0, 0, [], [], [], [], 0, 0, None
    for i, (a, b) in enumerate(zip_longest(frames(src), frames(dst) if dst else [])):
        n_src += a is not None
        n_dst += b is not None
        if dst is None:
            b = a
        if a is None or b is None:
            continue
        if metrics and i % stride == 0:
            for k, v in iqa(metrics, b, device).items():
                q[k].append(v)
        if dst:
            e, ar, fl, prev, arm, flm = pair_stats(a, b, prev)
            se += e
            n_px += a.size
            resid.append(ar)
            resid_mr.append(arm)
            if fl is not None:
                flick.append(fl)
                flick_mr.append(flm)
    row = {k: float(np.nanmean(v)) for k, v in q.items() if v}
    if dst:
        row.update(temporal_row(se, n_px, resid, flick, resid_mr, flick_mr))
    return row, n_src, n_dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', default='submission/val')
    ap.add_argument('--output', nargs='+', default=['submission/val_output'])
    ap.add_argument('--metrics', nargs='+', default=['niqe', 'maniqa', 'clipiqa', 'hyperiqa'],
                    help="pyiqa metric names, or 'none' to skip IQA (CPU only, no pyiqa)")
    ap.add_argument('--stride', type=int, default=4, help='score every N-th frame with the IQA metrics '
                    "(the organizers' paper samples at 1 FPS: --stride 24 for 23.976-fps clips)")
    ap.add_argument('--skip-input-row', action='store_true', help='do not score or print the input baseline row')
    ap.add_argument('--per-clip', metavar='CSV', help='also write one row per (output dir, clip) with every column')
    args = ap.parse_args()

    if args.metrics == ['none']:
        args.metrics, metrics, device = [], {}, 'cpu'
        print(f'{len(list_clips(args.input))} clips, no IQA metrics (--metrics none)')
    else:
        import pyiqa
        import torch
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        metrics = {k: pyiqa.create_metric(k, device=device) for k in args.metrics}
        print(f'{len(list_clips(args.input))} clips, metrics on every {args.stride}th frame ({device})')
    clips = list_clips(args.input)
    cols = [*args.metrics, 'flicker', 'flicker_norm', 'resid', 'psnr_in', 'flicker_mr', 'flicker_mr_norm']
    per_clip = []

    table = []
    for label, out_dir in ([] if args.skip_input_row else [('input', None)]) + [(d, d) for d in args.output]:
        rows, ok = [], 0
        for name in clips:
            src = os.path.join(args.input, name)
            dst = os.path.join(out_dir, name) if out_dir else None
            if dst and not os.path.isfile(dst):
                print(f'  {label}/{name}: missing')
                continue
            if dst and (lambda a, b: not b or (a['width'], a['height']) != (b['width'], b['height']))(probe(src), probe(dst)):
                print(f'  {label}/{name}: unreadable or wrong resolution, not scored')
                continue
            row, n_src, n_dst = score_clip(src, dst, metrics, args.stride, device)
            problems = check_format(src, dst, n_src, n_dst) if dst else []
            ok += not problems
            if problems:
                print(f'  {label}/{name}: ' + '; '.join(problems))
            rows.append(row)
            per_clip.append({'dir': label, 'clip': name, 'format_ok': int(not problems), **row})
        mean = {k: float(np.nanmean([r[k] for r in rows if k in r])) for k in rows[0]} if rows else {}
        table.append((label, f'{ok}/{len(clips)}' if out_dir else '-', mean))

    if args.per_clip:
        with open(args.per_clip, 'w', newline='') as f:
            w = csv.DictWriter(f, ['dir', 'clip', 'format_ok', *cols])
            w.writeheader()
            w.writerows(per_clip)

    arrows = {k: '↓' if getattr(metrics.get(k), 'lower_better', False) or k in ('flicker', 'flicker_norm', 'flicker_mr', 'flicker_mr_norm') else '↑'
              for k in cols}
    arrows['psnr_in'] = arrows['resid'] = ''
    width, cw = max(len(t[0]) for t in table), {k: max(10, len(k) + 2) for k in cols}
    cell = lambda m, k: '-' if k not in m else '--' if math.isnan(m[k]) else f'{m[k]:.4f}'  # --: undefined (identity)
    print(f"\n{'':{width}}  format  " + ''.join(f'{k + arrows[k]:>{cw[k]}}' for k in cols))
    for label, fmt, mean in table:
        print(f'{label:{width}}  {fmt:>6}  ' + ''.join(f'{cell(mean, k):>{cw[k]}}' for k in cols))


if __name__ == '__main__':
    main()
