"""Fine-tune an SR candidate on synthetic (LR, HR) pairs made by finetune/degrade.py.

    env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python finetune/train.py \
        --base realesr_animevideov3 --pairs finetune/pairs --out finetune/ckpt/realesr_animevideov3_ft.pth --hours 10

Loss at input resolution, as shipped (SR, then area-downscale by `scale`): L1 + 0.1 * L1 on VGG19
relu3_3 features. 10 pair clips are held back for validation (500 fixed crops, L1), run at start, every
30 min and at the end: --out is saved when val L1 beats the best so far (the base model's at start),
<out>_last.pth at every validation. Both hold {'params': state_dict}, loadable as MODELS['<base>_ft'].
Log: finetune/<out name>.log (and stdout).

--temporal W (> 0): each sample is two consecutive frames (i, i+1) at one crop, and the loss adds
W * L1((out_{i+1} - out_i) - (hr_{i+1} - hr_i)): frame-to-frame change the model adds relative to the
clean sequence (training-time analogue of evaluate.py's flicker column). L1 + perceptual stay on frame i.

--frames 3 (realesr_animevideov3 only): multi-frame model (bakeoff.archs.srvgg.SRVGGNetCompactMF, 9 input channels),
initialised from the base with zero weights on the neighbours so it starts as the base exactly. Each output frame i
gets LR frames (i-1, i, i+1), edge-replicated at the clip ends; with --temporal, i+1 gets (i, i+1, i+2). Loadable as
MODELS['realesr_animevideov3_mf'].
"""
import argparse
import os
import random
import sys
import time

import cv2
cv2.setNumThreads(0)  # OpenCV thread pools inside forked DataLoader workers segfault on long runs
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models import VGG19_Weights, vgg19

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bakeoff.archs.srvgg import make_mf_from_single  # noqa: E402
from bakeoff.models import MODELS  # noqa: E402

VAL_CLIPS, VAL_CROPS, VAL_EVERY = 10, 500, 1800


def read_crop(path, i, y, x, crop, n=1):
    """[n, crop, crop, 3] RGB uint8 crops of frames i..i+n-1, or None if a read fails (past the real end of a VFR clip)."""
    # single-threaded decode: multi-threaded libavcodec workers crashed with SIGILL/SIGSEGV on one training machine
    cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    out = []
    for _ in range(n):
        ok, img = cap.read()
        if not ok:
            return None
        out.append(cv2.cvtColor(img[y:y + crop, x:x + crop], cv2.COLOR_BGR2RGB))
    return np.stack(out)


class Pairs(Dataset):
    """(lr, hr) uint8 [frames, 3, crop, crop] crops of `frames` consecutive frames at the same (clip, first frame,
    offset), first frame uniform over all frames. fixed: item k is always the same crop (validation);
    else random crop + horizontal flip. window > 1: lr also has the window // 2 frames before and after
    ([frames + window - 1, 3, crop, crop]), edge-replicated at the clip ends; the sampled crops do not change."""

    def __init__(self, pairs, clips, crop, n, fixed, frames=1, window=1):
        self.pairs, self.clips, self.crop, self.n, self.fixed, self.frames = pairs, clips, crop, n, fixed, frames
        self.window = window
        self.weights = [c[1] for c in clips]

    def __len__(self):
        return self.n

    def __getitem__(self, k):
        rng = random.Random(k) if self.fixed else random  # workers seed `random` differently
        r = self.window // 2
        while True:
            name, frames, h, w = rng.choices(self.clips, weights=self.weights)[0]
            i = rng.randrange(frames - self.frames + 1)
            y, x = rng.randrange(h - self.crop + 1), rng.randrange(w - self.crop + 1)
            lo, hi = max(i - r, 0), min(i + self.frames + r, frames)  # lr frames that exist
            crops = [read_crop(os.path.join(self.pairs, 'lr', name), lo, y, x, self.crop, hi - lo),
                     read_crop(os.path.join(self.pairs, 'hr', name), i, y, x, self.crop, self.frames)]
            if crops[0] is not None and crops[1] is not None:
                break
        crops[0] = crops[0][np.clip(np.arange(i - r, i + self.frames + r), lo, hi - 1) - lo]  # edge-replicate
        if not self.fixed and rng.random() < 0.5:
            crops = [c[:, :, ::-1] for c in crops]
        return [torch.from_numpy(np.ascontiguousarray(c)).permute(0, 3, 1, 2) for c in crops]


def clip_info(pairs, name):
    lr, hr = (cv2.VideoCapture(os.path.join(pairs, s, name)) for s in ('lr', 'hr'))
    frames = min(int(lr.get(cv2.CAP_PROP_FRAME_COUNT)), int(hr.get(cv2.CAP_PROP_FRAME_COUNT)))
    return name, frames, int(hr.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(hr.get(cv2.CAP_PROP_FRAME_WIDTH))


def batch_loss(restore, feat, lr, hr, temporal=0.0, window=1, perc=0.1):
    """Loss on a loader batch as float in [0, 1]: lr [B, nf + window - 1, 3, h, w], hr [B, nf, 3, h, w] (nf = 2 with
    --temporal). L1 + 0.1 * L1(feat) on frame 0, + temporal * frame-difference L1 if nf == 2.
    Returns (loss, l1, perceptual, temporal term or None)."""
    nf = hr.shape[1]
    if window > 1:  # each target frame's input: its `window` LR frames stacked channel-wise
        lr = torch.stack([lr[:, j:j + window].flatten(1, 2) for j in range(nf)], 1)
    out = restore(lr.flatten(0, 1)).view_as(hr)
    l1 = F.l1_loss(out[:, 0], hr[:, 0])
    pc = F.l1_loss(feat(out[:, 0]), feat(hr[:, 0]))
    loss = l1 + perc * pc
    tc = None
    if nf == 2:
        tc = F.l1_loss(out[:, 1] - out[:, 0], hr[:, 1] - hr[:, 0])
        loss = loss + temporal * tc
    return loss, l1, pc, tc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True, choices=['realesr_animevideov3', 'apisr_rrdb2x'])
    ap.add_argument('--pairs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--hours', type=float, default=10)
    ap.add_argument('--seed', type=int, default=None, help='torch seed (data order, crops); default: unseeded as before')
    ap.add_argument('--max-steps', type=int, default=0, help='stop at this step count (0: only --hours)')
    ap.add_argument('--crop', type=int, default=192)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--temporal', type=float, default=0, help='weight of the frame-difference L1 (0 = single frames)')
    ap.add_argument('--perceptual', type=float, default=0.1, help='weight of the VGG19 relu3_3 L1 term (recipe default 0.1)')
    ap.add_argument('--init', default=None, help="start from this checkpoint's weights instead of the base (resume after a crash; optimizer state restarts)")
    ap.add_argument('--frames', type=int, default=1, choices=[1, 3], help='input frames per output frame (3: multi-frame model)')
    args = ap.parse_args()
    if args.frames > 1 and args.base != 'realesr_animevideov3':
        ap.error('--frames 3 needs --base realesr_animevideov3')

    if args.seed is not None:
        torch.manual_seed(args.seed)  # DataLoader workers derive their python `random` seeds from this
    deadline = time.time() + args.hours * 3600
    stem = os.path.splitext(args.out)[0]
    last = stem + '_last.pth'
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    logf = open(os.path.join(ROOT, 'finetune', os.path.basename(stem) + '.log'), 'a')

    def log(msg):
        line = f'{time.strftime("%Y-%m-%d %H:%M:%S")} {msg}'
        print(line, flush=True)
        print(line, file=logf, flush=True)

    log(f'start {vars(args)}')
    names = sorted(os.listdir(os.path.join(args.pairs, 'lr')))
    val_names = set(random.Random(0).sample(names, VAL_CLIPS))
    clips = [clip_info(args.pairs, n) for n in names]
    train_clips = [c for c in clips if c[0] not in val_names]
    val_clips = [c for c in clips if c[0] in val_names]
    log(f'{len(train_clips)} train clips ({sum(c[1] for c in train_clips)} frames), val clips {sorted(val_names)}')

    dev = torch.device('cuda')
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    cand = MODELS[args.base]
    model = cand.load(dev)
    if args.init:
        sd = torch.load(args.init, map_location=dev)
        model.load_state_dict(sd.get('params', sd), strict=True)
        log(f'init weights from {args.init}')
    if args.frames > 1:  # neighbours' first-conv weights start at zero: same output as the base
        model = make_mf_from_single(model.state_dict(), args.frames).to(dev)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    vgg = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features[:16].eval().to(dev).requires_grad_(False)  # ..relu3_3
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    def restore(lr):  # [B,3,h,w] in [0,1] -> SR -> back to [B,3,h,w], as sr_then_downscale does
        return F.interpolate(model(lr), scale_factor=1 / cand.scale, mode='area')

    feat = lambda x: vgg((x - mean) / std)  # noqa: E731
    c = args.frames // 2 * 3  # centre frame's channels in a stacked window
    # same crops for every --frames (Pairs keeps them); lr: the window stacked channel-wise, [B, 3 * frames, h, w]
    val = [(lr.flatten(1, 2).to(dev), hr[:, 0].to(dev)) for lr, hr in
           DataLoader(Pairs(args.pairs, val_clips, args.crop, VAL_CROPS, fixed=True, window=args.frames), batch_size=50, num_workers=8)]
    log(f'val identity L1 (lr vs hr): {sum((hr.float() - lr[:, c:c + 3].float()).abs().mean().item() for lr, hr in val) / len(val) / 255:.5f}')

    @torch.no_grad()
    def validate():
        model.eval()
        l1 = sum(F.l1_loss(restore(lr.float() / 255).clamp(0, 1), hr.float() / 255).item() for lr, hr in val) / len(val)
        model.train()
        return l1

    def save(path):
        torch.save({'params': model.state_dict()}, path + '.tmp')
        os.replace(path + '.tmp', path)  # never leave a half-written checkpoint behind

    best = validate()
    log(f'val step 0 L1 {best:.5f} (base model, not saved)')
    next_val = time.time() + VAL_EVERY
    nf = 2 if args.temporal > 0 else 1
    loader = DataLoader(Pairs(args.pairs, train_clips, args.crop, 10 ** 9, fixed=False, frames=nf, window=args.frames),
                        batch_size=args.batch, num_workers=8, persistent_workers=True, pin_memory=True)
    step, s_l1, s_pc, s_tc, t_log = 0, 0.0, 0.0, 0.0, time.time()
    for lr, hr in loader:  # lr [B, nf + frames - 1, 3, h, w], hr [B, nf, 3, h, w]
        lr = lr.to(dev, non_blocking=True).float() / 255
        hr = hr.to(dev, non_blocking=True).float() / 255
        loss, l1, pc, tc = batch_loss(restore, feat, lr, hr, args.temporal, args.frames, args.perceptual)
        if tc is not None:
            s_tc += tc.item()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step += 1
        s_l1 += l1.item()
        s_pc += pc.item()
        if step % 100 == 0:
            log(f'step {step} train L1 {s_l1 / 100:.5f} perceptual {s_pc / 100:.5f} '
                + (f'temporal {s_tc / 100:.5f} ' if nf == 2 else '')
                + f'({100 / (time.time() - t_log):.2f} it/s, {torch.cuda.max_memory_allocated() / 2**30:.1f} GB peak)')
            s_l1, s_pc, s_tc, t_log = 0.0, 0.0, 0.0, time.time()
        done = time.time() >= deadline or (args.max_steps > 0 and step >= args.max_steps)
        if done or time.time() >= next_val:
            v = validate()
            saved = v < best
            if saved:
                best = v
                save(args.out)
            save(last)
            log(f'val step {step} L1 {v:.5f} best {best:.5f} {"saved" if saved else "not saved"}')
            next_val = time.time() + VAL_EVERY
        if done:
            break
    log(f'done after {step} steps, best val L1 {best:.5f}')


if __name__ == '__main__':
    main()
