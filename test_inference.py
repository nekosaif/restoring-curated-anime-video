"""Checks submission/inference.py I/O with an identity model: output must equal input bit for bit,
with the same frame count and frame rate, and a failed clip must leave no file behind.

    python test_inference.py
"""
import os
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import cv2
import imageio_ffmpeg
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'submission'))
import inference  # noqa: E402


def decode(path):
    cap = cv2.VideoCapture(path)
    frames = list(inference.read_frames(cap))
    cap.release()
    return frames


def rate(path):
    return subprocess.run([shutil.which('ffprobe'), '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                           'stream=r_frame_rate', '-of', 'csv=p=0', path], capture_output=True, text=True).stdout.strip()


def make_clip(path, size, fps, n):
    # format=rgb24: a yuv420p source would round odd sizes down to even
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-f', 'lavfi',
                    '-i', f'testsrc2=size={size}:rate={fps},format=rgb24', '-frames:v', str(n),
                    '-c:v', 'libx264rgb', '-qp', '0', path], check=True)


def check_identity(src, dst, window=1):
    """window=3: a model with `window = 3` gets (previous, frame, next); returning the centre must stay frame-aligned."""
    if window == 1:
        model, inference.restore = None, lambda model, img, device: img
    else:
        model, inference.restore = SimpleNamespace(window=window), lambda model, x, device: x[len(x) // 2]
    n = inference.process_clip(model, 'cpu', src, dst)
    a, b = decode(src), decode(dst)
    assert n == len(a) == len(b), (n, len(a), len(b))
    assert all(np.array_equal(x, y) for x, y in zip(a, b)), f'{src}: output differs from input'
    assert rate(src) == rate(dst), (rate(src), rate(dst))
    print(f'ok  {os.path.basename(src)}: {n} frames, {rate(dst)} fps, bit-exact (window {window})')
    return n


def check_vfr_rate(src, dst):
    """Real clip whose container average rate (8440000/352873) differs from its nominal rate (24000/1001)."""
    inference.restore = lambda model, img, device: img
    n = inference.process_clip(None, 'cpu', src, dst)
    assert rate(src) == rate(dst), (rate(src), rate(dst))
    assert n == len(decode(src)) == len(decode(dst)), (n, len(decode(src)), len(decode(dst)))
    print(f'ok  {os.path.basename(src)}: nominal rate {rate(dst)} kept, {n} frames')


def check_fps_fallback(src, dst):
    """PyAV failing must not fail the clip: nominal_fps returns None and the cv2 rate is used."""
    bad = dst + '.bad.mp4'
    with open(bad, 'wb') as f:
        f.write(b'not a video')
    assert inference.nominal_fps(bad) is None
    nominal_fps = inference.nominal_fps
    inference.nominal_fps = lambda p: None
    try:
        check_identity(src, dst)
    finally:
        inference.nominal_fps = nominal_fps
    print('ok  PyAV failure falls back to the cv2 rate')


def check_failure_cleanup(src, dst):
    calls = []

    def fail_on_second_frame(model, img, device):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError('boom')
        return img

    inference.restore = fail_on_second_frame
    try:
        inference.process_clip(None, 'cpu', src, dst)
    except RuntimeError:
        pass
    assert not os.path.exists(dst), 'partial output left behind'
    print('ok  failed clip leaves no output file')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        check_identity(os.path.join(HERE, 'submission', 'val', 'sample.mp4'), os.path.join(tmp, 'a.mp4'))
        check_identity(os.path.join(HERE, 'submission', 'val', 'sample.mp4'), os.path.join(tmp, 'w.mp4'), window=3)
        odd = os.path.join(tmp, 'odd.mp4')
        make_clip(odd, '321x241', '24000/1001', 10)
        assert decode(odd)[0].shape == (241, 321, 3), 'test clip lost its odd size'
        check_identity(odd, os.path.join(tmp, 'b.mp4'))
        vfr = os.path.join(HERE, 'data', 'train', '10299.mp4')
        if os.path.isfile(vfr):
            check_vfr_rate(vfr, os.path.join(tmp, 'd.mp4'))
        else:
            print('skip check_vfr_rate: data/train/10299.mp4 not found')
        check_fps_fallback(odd, os.path.join(tmp, 'e.mp4'))
        check_failure_cleanup(odd, os.path.join(tmp, 'c.mp4'))
