# Bake-off weights

Git-ignored (`*.pth`). Fetch and verify with `bash bakeoff/weights/download.sh`.
Wrapper = top-level key of the state dict (`weights_only=True` load); the arch is loaded with `strict=True`.

| file | URL | sha256 | licence | wrapper | arch |
|---|---|---|---|---|---|
| `2x_APISR_RRDB_GAN_generator.pth` | https://github.com/Kiteretsu77/APISR/releases/download/v0.1.0/2x_APISR_RRDB_GAN_generator.pth | `3b0d2b3a3c0461ac17d00f4f32240666fb832b738ea5a48449b1acf07fbb07e5` | GPL-3.0 (APISR repo) | `model_state_dict` | `RRDBNet(3,3,2,num_block=6)` |
| `4x_APISR_RRDB_GAN_generator.pth` | https://github.com/Kiteretsu77/APISR/releases/download/v0.2.0/4x_APISR_RRDB_GAN_generator.pth | `6bd14a66224c90d4754011f378ac828b18e221f2d031026ec99cb5facdf40c19` | GPL-3.0 (APISR repo) | `model_state_dict` | `RRDBNet(3,3,4,num_block=6)` |
| `realesr-animevideov3.pth` | https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth | `b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d` | BSD-3-Clause (Real-ESRGAN repo) | `params` | `SRVGGNetCompact()` |
| `RealESRGAN_x4plus_anime_6B.pth` | https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth | `f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da` | BSD-3-Clause (Real-ESRGAN repo) | `params_ema` | `RRDBNet(3,3,4,num_block=6)` |

Note: the 4x APISR RRDB asset lives under tag v0.2.0, not v0.1.0 (only the 2x one is v0.1.0).
