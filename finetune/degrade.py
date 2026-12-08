"""Synthetic degradation pairs for self-supervised fine-tuning.

    python finetune/degrade.py   # make_pairs(data/train, finetune/pairs, 120, seed 0)
    # finetune/pairs_hard: same clips, harsher degradation
    python -c "import os; from finetune.degrade import make_pairs; make_pairs('data/train', 'finetune/pairs_hard', 120, 1, \
        crf_range=(25, 35), sigma_range=(0, 1.0), scale_jitter=True, clips=sorted(os.listdir('finetune/pairs/lr')))"

LR = HR re-encoded with an optional bicubic down/upscale, a Gaussian blur and libx264 at a random CRF;
same resolution, frame count and timestamps as HR, so frame i of lr/<clip>.mp4 pairs with frame i of hr/<clip>.mp4.
"""
import json
import os
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import cv2
import imageio_ffmpeg

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def degrade_clip(src_mp4, dst_mp4, crf: int, blur_sigma: float, down: float = 1.0):
    """down < 1: bicubic downscale by `down` and back up to the source size, before the blur."""
    vf = []
    if down < 1:
        cap = cv2.VideoCapture(src_mp4)
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        vf.append(f'scale=trunc(iw*{down}/2)*2:trunc(ih*{down}/2)*2:flags=bicubic,scale={w}:{h}:flags=bicubic')
    if blur_sigma > 0:
        vf.append(f'gblur=sigma={blur_sigma}')
    vf = ','.join(vf) or 'null'
    # passthrough: never drop/duplicate frames, so frame indices stay aligned with src.
    # ponytail: pixel format follows src (yuv420p for every clip in data/train, all even-sized);
    # an odd-sized yuv420p src makes libx264 error out loudly rather than resize silently.
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-i', src_mp4,
                    '-map', '0:v:0', '-vf', vf, '-fps_mode', 'passthrough',
                    '-c:v', 'libx264', '-crf', str(crf), '-preset', 'medium', '-threads', '2', dst_mp4],
                   check=True)


def seekable(path):
    """True if cv2's CAP_PROP_POS_FRAMES seek lands on the frame sequential decoding gives at that index.
    cv2 numbers a frame round((pts - start) * avg_frame_rate); on VFR clips that drifts 1-3 frames,
    and differently in HR and LR, so finetune/train.py's seeked pairs would be misaligned."""
    j = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                                   'stream=time_base,avg_frame_rate:packet=pts', '-of', 'json', path],
                                  capture_output=True, text=True, check=True).stdout)
    s = j['streams'][0]
    pts = sorted(int(p['pts']) for p in j['packets'])
    step = Fraction(s['time_base']) * Fraction(s['avg_frame_rate'])
    return all(abs((t - pts[0]) * step - i) < 0.25 for i, t in enumerate(pts))


def make_pairs(train_dir, out_dir, n_clips, seed, crf_range=(20, 30), sigma_range=(0, 0.8), scale_jitter=False,
               clips=None):
    """Per clip: crf ~ U{crf_range}, blur sigma ~ U(sigma_range), with scale_jitter a down/upscale s ~ U(0.6, 0.9).
    clips: reuse this clip list (e.g. another pair set's) instead of sampling n_clips seekable ones."""
    held_out = set(os.listdir(os.path.join(ROOT, 'data', 'subset50')))
    rng = random.Random(seed)
    if clips is None:
        pool = sorted(c for c in os.listdir(train_dir) if c.endswith('.mp4') and c not in held_out)
        with ThreadPoolExecutor(16) as ex:
            pool = [c for c, ok in zip(pool, ex.map(lambda c: seekable(os.path.join(train_dir, c)), pool)) if ok]
        clips = rng.sample(pool, n_clips)
    assert not held_out & set(clips), 'held-out clips in the pair set'
    # the jitter draw comes last, so the defaults reproduce finetune/pairs exactly
    params = {c: (rng.randint(*crf_range), round(rng.uniform(*sigma_range), 3))
              + ((round(rng.uniform(0.6, 0.9), 3),) if scale_jitter else ()) for c in clips}
    os.makedirs(os.path.join(out_dir, 'lr'), exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'hr'), exist_ok=True)

    def one(clip):
        hr = os.path.join(out_dir, 'hr', clip)
        if not os.path.exists(hr):
            os.link(os.path.join(train_dir, clip), hr)
        degrade_clip(hr, os.path.join(out_dir, 'lr', clip), *params[clip])

    with ThreadPoolExecutor(16) as ex:
        list(ex.map(one, clips))
    with open(os.path.join(out_dir, 'params.json'), 'w') as f:
        json.dump(params, f, indent=1)
    return params


if __name__ == '__main__':
    make_pairs(os.path.join(ROOT, 'data', 'train'), os.path.join(ROOT, 'finetune', 'pairs'), 120, 0)
