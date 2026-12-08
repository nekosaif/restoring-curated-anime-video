"""Candidate registry: MODELS[name] = Candidate(load, restore, scale).

load(device) -> eval fp32 nn.Module on device (None for identity).
restore(model, img, device): RGB uint8 (H, W, 3) -> RGB uint8 (H, W, 3), same H, W. A model with `window = 3`
(multi-frame) gets img = (previous, frame, next) instead; submission/inference.py process_clip builds the windows.
SR models upscale by `scale` then box-downscale (INTER_AREA) back to the input size.
"""
import os
import sys
from collections import namedtuple
from functools import partial

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from bakeoff.archs.fbcnn_arch import FBCNN
from bakeoff.archs.rrdbnet import RRDBNet
from bakeoff.archs.srvgg import SRVGGNetCompact, SRVGGNetCompactMF

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'submission'))  # bakeoff/run.py imports inference through this

Candidate = namedtuple('Candidate', 'load restore scale')


def _load_sr(ctor, weights, key, device):
    sd = torch.load(os.path.join(ROOT, 'bakeoff', 'weights', weights), map_location='cpu', weights_only=True)
    model = ctor()
    model.load_state_dict(sd[key], strict=True)
    return model.eval().to(device)


def _load_fbcnn(device):
    # FBCNN's load_model / restore, copied from the pre-Task-8 submission/inference.py
    model = FBCNN(in_nc=3, out_nc=3, nc=[64, 128, 256, 512], nb=4, act_mode='R')
    sd = torch.load(os.path.join(ROOT, 'bakeoff', 'weights', 'fbcnn_color.pth'), map_location='cpu', weights_only=True)
    model.load_state_dict(sd, strict=True)
    return model.eval().to(device)


@torch.no_grad()
def _restore_fbcnn(model, img, device):
    x = torch.from_numpy(img).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
    out = model(x)[0]  # FBCNN returns (image, predicted quality factor)
    return out.squeeze(0).clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()


@torch.no_grad()
def sr_then_downscale(model, img, device, scale):
    """Run an SR model on img, then INTER_AREA-downscale back to the input H, W."""
    h, w = img.shape[:2]
    x = torch.from_numpy(img).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
    # pad right/bottom (replicate) to a multiple of 4: the 2x RRDB pixel-unshuffles, so it needs even input
    x = F.pad(x, (0, -w % 4, 0, -h % 4), mode='replicate')
    out = model(x)[0, :, :h * scale, :w * scale]
    out = out.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_AREA)


def _sr(ctor, weights, key, scale):
    return Candidate(partial(_load_sr, ctor, weights, key),
                     lambda m, img, dev: sr_then_downscale(m, img, dev, scale), scale)


MODELS = {
    'identity': Candidate(lambda device: None, lambda m, img, dev: img.copy(), 1),
    'fbcnn': Candidate(_load_fbcnn, _restore_fbcnn, 1),
    'apisr_rrdb2x': _sr(lambda: RRDBNet(3, 3, 2, num_block=6), '2x_APISR_RRDB_GAN_generator.pth', 'model_state_dict', 2),
    'apisr_rrdb4x': _sr(lambda: RRDBNet(3, 3, 4, num_block=6), '4x_APISR_RRDB_GAN_generator.pth', 'model_state_dict', 4),
    'realesr_animevideov3': _sr(SRVGGNetCompact, 'realesr-animevideov3.pth', 'params', 4),
    'realesrgan_anime6b': _sr(lambda: RRDBNet(3, 3, 4, num_block=6), 'RealESRGAN_x4plus_anime_6B.pth', 'params_ema', 4),
    # fine-tuned by finetune/train.py; an absolute path makes os.path.join in _load_sr ignore bakeoff/weights
    'realesr_animevideov3_ft': _sr(SRVGGNetCompact, os.path.join(ROOT, 'finetune', 'ckpt', 'realesr_animevideov3_ft.pth'), 'params', 4),
    'apisr_rrdb2x_ft': _sr(lambda: RRDBNet(3, 3, 2, num_block=6), os.path.join(ROOT, 'finetune', 'ckpt', 'apisr_rrdb2x_ft.pth'), 'params', 2),
    # --temporal 1.0 (tft), finetune/pairs_hard degradation (hft)
    'realesr_animevideov3_tft': _sr(SRVGGNetCompact, os.path.join(ROOT, 'finetune', 'ckpt', 'realesr_animevideov3_tft.pth'), 'params', 4),
    'realesr_animevideov3_hft': _sr(SRVGGNetCompact, os.path.join(ROOT, 'finetune', 'ckpt', 'realesr_animevideov3_hft.pth'), 'params', 4),
    'realesr_animevideov3_tft03': _sr(SRVGGNetCompact, os.path.join(ROOT, 'finetune', 'ckpt', 'realesr_animevideov3_tft03.pth'), 'params', 4),
    'realesr_animevideov3_mft': _sr(SRVGGNetCompact, os.path.join(ROOT, 'finetune', 'ckpt', 'realesr_animevideov3_mft.pth'), 'params', 4),
    'realesr_animevideov3_ft_s2': _sr(SRVGGNetCompact, os.path.join(ROOT, 'finetune', 'ckpt', 'realesr_animevideov3_ft_s2.pth'), 'params', 4),
    'realesr_animevideov3_ft_s3': _sr(SRVGGNetCompact, os.path.join(ROOT, 'finetune', 'ckpt', 'realesr_animevideov3_ft_s3.pth'), 'params', 4),
    'realesr_animevideov3_hft_p05': _sr(SRVGGNetCompact, os.path.join(ROOT, 'finetune', 'ckpt', 'realesr_animevideov3_hft_p05.pth'), 'params', 4),
    'realesr_animevideov3_vhft': _sr(SRVGGNetCompact, os.path.join(ROOT, 'finetune', 'ckpt', 'realesr_animevideov3_vhft.pth'), 'params', 4),
    'realesr_animevideov3_hft_long': _sr(SRVGGNetCompact, os.path.join(ROOT, 'finetune', 'ckpt', 'realesr_animevideov3_hft_long.pth'), 'params', 4),
    'realesr_animevideov3_hft_p10': _sr(SRVGGNetCompact, os.path.join(ROOT, 'finetune', 'ckpt', 'realesr_animevideov3_hft_p10.pth'), 'params', 4),
    'realesr_animevideov3_hft_p05_300': _sr(SRVGGNetCompact, os.path.join(ROOT, 'finetune', 'ckpt', 'realesr_animevideov3_hft_p05_300.pth'), 'params', 4),
    'realesr_animevideov3_hft_p05_t1': _sr(SRVGGNetCompact, os.path.join(ROOT, 'finetune', 'ckpt', 'realesr_animevideov3_hft_p05_t1.pth'), 'params', 4),
    'realesr_animevideov3_hft_p05_300_t1': _sr(SRVGGNetCompact, os.path.join(ROOT, 'finetune', 'ckpt', 'realesr_animevideov3_hft_p05_300_t1.pth'), 'params', 4),
    'realesr_animevideov3_hft_p05_300_t1b': _sr(SRVGGNetCompact, os.path.join(ROOT, 'finetune', 'ckpt', 'realesr_animevideov3_hft_p05_300_t1b.pth'), 'params', 4),
    'realesr_animevideov3_hft_p05_300_t1c': _sr(SRVGGNetCompact, os.path.join(ROOT, 'finetune', 'ckpt', 'realesr_animevideov3_hft_p05_300_t1c.pth'), 'params', 4),
    'realesr_animevideov3_hft_p05_300_t1d': _sr(SRVGGNetCompact, os.path.join(ROOT, 'finetune', 'ckpt', 'realesr_animevideov3_hft_p05_300_t1d.pth'), 'params', 4),
    'realesr_animevideov3_hft_p05_300_t1e': _sr(SRVGGNetCompact, os.path.join(ROOT, 'finetune', 'ckpt', 'realesr_animevideov3_hft_p05_300_t1e.pth'), 'params', 4),
    # 3-frame input (t-1, t, t+1 stacked to 9 channels), finetune/train.py --frames 3; restore gets a window
    'realesr_animevideov3_mf': Candidate(
        partial(_load_sr, SRVGGNetCompactMF, os.path.join(ROOT, 'finetune', 'ckpt', 'realesr_animevideov3_mf.pth'), 'params'),
        lambda m, imgs, dev: sr_then_downscale(m, np.concatenate(imgs, axis=2), dev, 4), 4),
}
