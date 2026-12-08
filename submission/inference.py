"""AINIME @ WACV 2027 challenge submission.

    python inference.py

Reads every clip (.mp4) in ./val and writes ./val_output/<same file name>: a lossless video
(H.264 RGB, qp 0) with the same resolution, frame count and frame rate as the input.
Uses every visible GPU (one process per GPU, clips split between them), else the CPU.

Model: realesr-animevideov3 (SRVGGNetCompact, Real-ESRGAN, BSD-3-Clause) 4x super-resolution,
area-downscaled back to the input size; pretrained weights used zero-shot. To use another model,
replace load_model() and restore(); keep the rest. A model object with `window = 3` gets restore(model,
(previous, frame, next), device) for each frame instead (see windows()).
"""
import argparse
import os
import re
import subprocess
import time
from fractions import Fraction

import cv2
import imageio_ffmpeg
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

from srvgg_arch import SRVGGNetCompact

VID_EXT = ('.mp4', '.mkv', '.avi', '.mov')


# ----------------------------------------------------------------------------------------
# Model-specific part: replace these two functions with your own model.
# ----------------------------------------------------------------------------------------
SCALE = 4


def load_model(checkpoint, device):
    model = SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=16, upscale=SCALE, act_type='prelu')
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['params'], strict=True)
    return model.eval().to(device)


@torch.no_grad()
def restore(model, img, device):
    """RGB uint8 (H, W, 3) -> RGB uint8 (H, W, 3), same size: 4x SR, then INTER_AREA back to H, W."""
    h, w = img.shape[:2]
    x = torch.from_numpy(img).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
    x = F.pad(x, (0, -w % 4, 0, -h % 4), mode='replicate')  # right/bottom to a multiple of 4; cropped below
    out = model(x)[0, :, :h * SCALE, :w * SCALE]
    out = out.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_AREA)


# ----------------------------------------------------------------------------------------
# I/O and multi-GPU.
# ----------------------------------------------------------------------------------------
def natural_key(name):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', name)]


def list_clips(root):
    """Sorted video file names in root."""
    return sorted((f for f in os.listdir(root) if f.lower().endswith(VID_EXT)), key=natural_key)


def read_frames(cap):
    """Yield RGB uint8 frames of an opened cv2.VideoCapture."""
    while True:
        ok, img = cap.read()
        if not ok:
            break
        yield cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def windows(frames, n=1):
    """(frame, model input) per frame: the frame itself (n = 1) or (previous, frame, next) with the clip's first/last
    frame repeated at the ends (n = 3). Reads one frame ahead, so memory stays O(1)."""
    if n == 1:
        yield from ((f, f) for f in frames)
        return
    if n != 3:
        raise ValueError(f'unsupported window {n}')
    prev = cur = None
    for nxt in frames:
        if cur is not None:
            yield cur, (prev, cur, nxt)
        prev, cur = (nxt if cur is None else cur), nxt
    if cur is not None:
        yield cur, (prev, cur, cur)


def open_writer(path, width, height, fps):
    """ffmpeg process encoding raw RGB frames from stdin. libx264rgb at qp 0 is bit-exact:
    no RGB->YUV conversion or chroma subsampling, so decoded frames equal the model output."""
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error',
           '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{width}x{height}', '-r', str(fps), '-i', '-',
           '-c:v', 'libx264rgb', '-qp', '0', '-pix_fmt', 'rgb24', path]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def nominal_fps(path):
    """ffprobe's r_frame_rate (e.g. 24000/1001) as a Fraction, or None if unknown. Unlike cv2's
    CAP_PROP_FPS (the container's average rate, which is off for some clips) this is the exact nominal rate.
    Any PyAV failure (import, open, probe) returns None so the caller falls back to the cv2 rate:
    a slightly wrong declared rate beats a missing clip."""
    try:
        import av
        with av.open(path) as container:
            return container.streams.video[0].guessed_rate
    except Exception:
        return None


def process_clip(model, device, src, dst):
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise IOError(f'cannot open video {src}')
    fps = nominal_fps(src)
    if fps is None or fps <= 0:
        # cv2 reports the container's average rate, snapped to the nearest n/d with d <= 1001
        fps = Fraction(cap.get(cv2.CAP_PROP_FPS)).limit_denominator(1001)
    if fps <= 0:
        raise ValueError('input has no frame rate')
    expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    writer, count = None, 0
    try:
        for frame, x in windows(read_frames(cap), getattr(model, 'window', 1)):
            out = restore(model, x, device)
            if out.shape != frame.shape:
                raise ValueError(f'output {out.shape[1]}x{out.shape[0]} != input {frame.shape[1]}x{frame.shape[0]}')
            if writer is None:
                writer = open_writer(dst, frame.shape[1], frame.shape[0], fps)
            writer.stdin.write(out.tobytes())
            count += 1
        if writer is None:
            raise ValueError('no frames decoded')
        writer.stdin.close()
        if writer.wait() != 0:
            raise RuntimeError(f'ffmpeg exited with code {writer.returncode}')
    except BaseException:
        if writer is not None:
            writer.kill()
            writer.wait()
        if os.path.exists(dst):
            os.remove(dst)  # never leave a truncated video behind
        raise
    finally:
        cap.release()
    if count != expected:
        print(f'  warning: {os.path.basename(src)} has {count} decoded frames, container says {expected}', flush=True)
    return count


def worker(rank, devices, clips, checkpoint, input_dir, output_dir):
    device = devices[rank]
    model = load_model(checkpoint, device)
    for name in clips[rank::len(devices)]:
        t0 = time.time()
        try:
            count = process_clip(model, device, os.path.join(input_dir, name), os.path.join(output_dir, name))
        except Exception as e:  # keep going with the other clips
            print(f'[{device}] {name}: FAILED ({e})', flush=True)
            continue
        dt = time.time() - t0
        print(f'[{device}] {name}: {count} frames, {dt:.1f}s ({dt / max(count, 1):.2f} s/frame)', flush=True)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default=os.path.join(here, 'model_zoo', 'realesr-animevideov3.pth'))
    ap.add_argument('--input', default=os.path.join(here, 'val'))
    ap.add_argument('--output', default=os.path.join(here, 'val_output'))
    ap.add_argument('--cpu', action='store_true')
    args = ap.parse_args()

    if not os.path.isfile(args.checkpoint):
        raise SystemExit(f'checkpoint not found: {args.checkpoint}')
    if not os.path.isdir(args.input):
        raise SystemExit(f'input folder not found: {args.input}')
    clips = list_clips(args.input)
    if not clips:
        raise SystemExit(f'no clips found in {args.input}')
    os.makedirs(args.output, exist_ok=True)

    n_gpu = 0 if args.cpu else torch.cuda.device_count()
    devices = [torch.device(f'cuda:{i}') for i in range(n_gpu)] or [torch.device('cpu')]
    devices = devices[:len(clips)]
    print(f'{len(clips)} clips on {", ".join(map(str, devices))}')

    if len(devices) == 1:
        worker(0, devices, clips, args.checkpoint, args.input, args.output)
    else:
        mp.spawn(worker, args=(devices, clips, args.checkpoint, args.input, args.output), nprocs=len(devices))


if __name__ == '__main__':
    main()
