"""Memory/speed probe: peak GPU memory and seconds per frame for one candidate at one frame size.

    python bakeoff/probe.py --model NAME [--size 1920x1080] [--mem-gb 15.5]

--mem-gb caps this process's GPU memory (16 GB P5000 emulation: 15.5 leaves room for the driver).
Runs 2 warm-up frames, then times 10; prints one line, or `... OOM` if the cap is hit.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # run as a script

import numpy as np  # noqa: E402
import torch  # noqa: E402

from bakeoff.models import MODELS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=list(MODELS))
    ap.add_argument('--size', default='1920x1080', help='WxH')
    ap.add_argument('--mem-gb', type=float, help='cap GPU memory at this many GB (default: no cap)')
    args = ap.parse_args()
    w, h = map(int, args.size.split('x'))
    dev = torch.device('cuda')  # ponytail: GPU only, the probe exists to measure GPU memory and speed
    tag = f'model={args.model} size={w}x{h}'

    if args.mem_gb:  # before any allocation
        torch.cuda.set_per_process_memory_fraction(args.mem_gb / (torch.cuda.get_device_properties(0).total_memory / 2**30))
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 256, (h, w, 3), dtype=np.uint8) for _ in range(12)]
    try:
        c = MODELS[args.model]
        model = c.load(dev)
        for i, img in enumerate(frames):
            if i == 2:  # restore() ends with .cpu(), so the GPU is idle here
                t0 = time.time()
            c.restore(model, img, dev)
        dt = time.time() - t0
    except torch.OutOfMemoryError:
        print(f'{tag} OOM')
        return
    print(f'{tag} peak_gb={torch.cuda.max_memory_allocated() / 2**30:.2f} s_per_frame={dt / 10:.3f}')


if __name__ == '__main__':
    main()
