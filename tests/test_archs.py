import torch, pytest
from bakeoff.archs.rrdbnet import RRDBNet
from bakeoff.archs.srvgg import SRVGGNetCompact

@pytest.mark.parametrize('scale,h,w', [(2, 16, 24), (4, 16, 24)])
def test_rrdbnet_shape(scale, h, w):
    m = RRDBNet(3, 3, scale, num_block=1)
    assert m(torch.rand(1, 3, h, w)).shape == (1, 3, h * scale, w * scale)

def test_srvgg_shape():
    m = SRVGGNetCompact(num_conv=2)
    assert m(torch.rand(1, 3, 16, 24)).shape == (1, 3, 64, 96)

@pytest.mark.parametrize('name,ctor', [
    ('2x_APISR_RRDB_GAN_generator.pth', lambda: RRDBNet(3, 3, 2, num_block=6)),
    ('4x_APISR_RRDB_GAN_generator.pth', lambda: RRDBNet(3, 3, 4, num_block=6)),
    ('RealESRGAN_x4plus_anime_6B.pth', lambda: RRDBNet(3, 3, 4, num_block=6)),
    ('realesr-animevideov3.pth', lambda: SRVGGNetCompact()),
])
def test_weights_load_strict(name, ctor):
    sd = torch.load(f'bakeoff/weights/{name}', map_location='cpu', weights_only=True)
    sd = sd.get('params_ema', sd.get('params', sd.get('model_state_dict', sd)))  # actual wrappers: see bakeoff/weights/README.md
    ctor().load_state_dict(sd, strict=True)
