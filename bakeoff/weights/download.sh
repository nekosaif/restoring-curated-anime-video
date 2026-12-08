#!/usr/bin/env bash
# Download bake-off weights into this directory and verify sha256 (see README.md).
set -euo pipefail
cd "$(dirname "$0")"
A=https://github.com/Kiteretsu77/APISR/releases/download
R=https://github.com/xinntao/Real-ESRGAN/releases/download
curl -L -o 2x_APISR_RRDB_GAN_generator.pth     $A/v0.1.0/2x_APISR_RRDB_GAN_generator.pth
curl -L -o 4x_APISR_RRDB_GAN_generator.pth     $A/v0.2.0/4x_APISR_RRDB_GAN_generator.pth
curl -L -o realesr-animevideov3.pth            $R/v0.2.5.0/realesr-animevideov3.pth
curl -L -o RealESRGAN_x4plus_anime_6B.pth      $R/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth
sha256sum -c <<'SUMS'
3b0d2b3a3c0461ac17d00f4f32240666fb832b738ea5a48449b1acf07fbb07e5  2x_APISR_RRDB_GAN_generator.pth
6bd14a66224c90d4754011f378ac828b18e221f2d031026ec99cb5facdf40c19  4x_APISR_RRDB_GAN_generator.pth
b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d  realesr-animevideov3.pth
f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da  RealESRGAN_x4plus_anime_6B.pth
SUMS
