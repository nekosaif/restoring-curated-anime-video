import numpy as np, torch, pytest
from bakeoff.models import MODELS

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

@pytest.mark.parametrize('name', list(MODELS))
@pytest.mark.parametrize('h,w', [(480, 854), (478, 1146), (33, 47)])
def test_restore_keeps_shape(name, h, w):
    c = MODELS[name]
    try:
        m = c.load(DEV)
    except FileNotFoundError as e:  # <base>_ft before finetune/train.py has written it
        pytest.skip(str(e))
    img = np.random.randint(0, 256, (h, w, 3), np.uint8)
    out = c.restore(m, (img,) * m.window if hasattr(m, 'window') else img, DEV)  # multi-frame: a window
    assert out.shape == img.shape and out.dtype == np.uint8

def test_identity_is_exact():
    img = np.random.randint(0, 256, (48, 64, 3), np.uint8)
    assert np.array_equal(MODELS['identity'].restore(None, img, DEV), img)

SR = ['apisr_rrdb2x', 'apisr_rrdb4x', 'realesr_animevideov3', 'realesrgan_anime6b']

@pytest.mark.parametrize('name', SR)
@pytest.mark.parametrize('h,w', [(64, 96), (33, 47)])
def test_flat_stays_flat(name, h, w):
    # a flat image, upscaled and downscaled back, must stay flat (no ringing); 33x47 exercises the pad path
    c = MODELS[name]
    out = c.restore(c.load(DEV), np.full((h, w, 3), 128, np.uint8), DEV).astype(int)
    assert np.abs(out - 128).max() <= 8

def _crossing(profile, level):
    # sub-pixel position where a 1-D profile crosses `level` upward; exactly one crossing allowed
    i = np.flatnonzero((profile[:-1] < level) & (profile[1:] >= level))
    assert len(i) == 1, profile
    i = i[0]
    return i + (level - profile[i]) / (profile[i + 1] - profile[i])

@pytest.mark.parametrize('name', SR)
@pytest.mark.parametrize('axis', [1, 0])
def test_step_edge_not_shifted(name, axis):
    # 66x94 is not a multiple of 4. 50 | 200 step with its first bright pixel at index 48, so the
    # 50% crossing sits at 47.5 (pixel centres at integers). Any offset in pad/crop/downscale moves it.
    c = MODELS[name]
    img = np.full((66, 94, 3), 50, np.uint8)
    if axis == 1:
        img[:, 48:] = 200
    else:
        img[48:, :] = 200
    out = c.restore(c.load(DEV), img, DEV).astype(float)
    profile = out.mean(axis=(1 - axis, 2))  # mean over the other spatial axis and channels
    assert abs(_crossing(profile, 125.0) - 47.5) <= 0.3
