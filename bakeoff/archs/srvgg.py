# Vendored from Real-ESRGAN (https://github.com/xinntao/Real-ESRGAN, realesrgan/archs/srvgg_arch.py),
# Copyright (c) 2021, Xintao Wang, BSD-3-Clause licence.
# Local changes: removed basicsr ARCH_REGISTRY import and decorator; added SRVGGNetCompactMF and make_mf_from_single.
import torch
from torch import nn as nn
from torch.nn import functional as F


class SRVGGNetCompact(nn.Module):
    """A compact VGG-style network structure for super-resolution.

    It is a compact network structure, which performs upsampling in the last layer and no convolution is
    conducted on the HR feature space.

    Args:
        num_in_ch (int): Channel number of inputs. Default: 3.
        num_out_ch (int): Channel number of outputs. Default: 3.
        num_feat (int): Channel number of intermediate features. Default: 64.
        num_conv (int): Number of convolution layers in the body network. Default: 16.
        upscale (int): Upsampling factor. Default: 4.
        act_type (str): Activation type, options: 'relu', 'prelu', 'leakyrelu'. Default: prelu.
    """

    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=16, upscale=4, act_type='prelu'):
        super(SRVGGNetCompact, self).__init__()
        self.num_in_ch = num_in_ch
        self.num_out_ch = num_out_ch
        self.num_feat = num_feat
        self.num_conv = num_conv
        self.upscale = upscale
        self.act_type = act_type

        self.body = nn.ModuleList()
        # the first conv
        self.body.append(nn.Conv2d(num_in_ch, num_feat, 3, 1, 1))
        # the first activation
        if act_type == 'relu':
            activation = nn.ReLU(inplace=True)
        elif act_type == 'prelu':
            activation = nn.PReLU(num_parameters=num_feat)
        elif act_type == 'leakyrelu':
            activation = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        self.body.append(activation)

        # the body structure
        for _ in range(num_conv):
            self.body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
            # activation
            if act_type == 'relu':
                activation = nn.ReLU(inplace=True)
            elif act_type == 'prelu':
                activation = nn.PReLU(num_parameters=num_feat)
            elif act_type == 'leakyrelu':
                activation = nn.LeakyReLU(negative_slope=0.1, inplace=True)
            self.body.append(activation)

        # the last conv
        self.body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
        # upsample
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x):
        out = x
        for i in range(0, len(self.body)):
            out = self.body[i](out)

        out = self.upsampler(out)
        # add the nearest upsampled image, so that the network learns the residual
        base = F.interpolate(x, scale_factor=self.upscale, mode='nearest')
        out += base
        return out


class SRVGGNetCompactMF(SRVGGNetCompact):
    """Multi-frame SRVGGNetCompact: num_in_ch = 3 * window RGB frames stacked channel-wise (oldest first); restores the
    centre frame, whose nearest upsample is the residual base. The first conv runs as centre + neighbours, so with the
    neighbours' weights at zero (make_mf_from_single) the output equals the single-frame model's bit for bit."""

    def __init__(self, num_in_ch=9, **kw):
        super().__init__(num_in_ch=num_in_ch, **kw)
        self.window = num_in_ch // 3  # submission/inference.py process_clip feeds this many frames to restore

    def forward(self, x):
        c = x.shape[1] // 2 - 1  # centre frame's first channel
        w, b = self.body[0].weight, self.body[0].bias
        out = F.conv2d(x[:, c:c + 3], w[:, c:c + 3], b, padding=1) + F.conv2d(
            torch.cat([x[:, :c], x[:, c + 3:]], 1), torch.cat([w[:, :c], w[:, c + 3:]], 1), padding=1)
        for m in self.body[1:]:
            out = m(out)
        return self.upsampler(out) + F.interpolate(x[:, c:c + 3], scale_factor=self.upscale, mode='nearest')


def make_mf_from_single(sd, window=3):
    """SRVGGNetCompactMF (eval, CPU) from a single-frame SRVGGNetCompact state dict: first-conv weights on the centre
    frame's channels, zero on the neighbours'; everything else copied."""
    sd = dict(sd)
    w = sd['body.0.weight']
    c = window // 2 * 3
    sd['body.0.weight'] = w.new_zeros(w.shape[0], 3 * window, *w.shape[2:])
    sd['body.0.weight'][:, c:c + 3] = w
    model = SRVGGNetCompactMF(num_in_ch=3 * window)
    model.load_state_dict(sd, strict=True)
    return model.eval()
