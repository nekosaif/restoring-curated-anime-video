# Restoring Curated Anime Video

Code and results for the paper **"Restoring Curated Anime Video: A Conservative Recipe and What No-Reference
Metrics Reward"** (AINIME workshop at WACV 2027), by Mollah Md Saif. The challenge entries were submitted under the
team name Lynx Robotics Lab.

The paper asks two things about the AINIME Anime Restoration Challenge, whose clips come from Re-Anime600:

1. Which pretrained per-frame restorers improve curated anime clips on four no-reference metrics (NIQE, MANIQA,
   CLIP-IQA, HyperIQA) without large or unstable edits?
2. Does a conservative fine-tune without an adversarial loss improve on the one that passes?

## Method in brief

- **Two gates.** A candidate must beat the input on at least 3 of the 4 metrics, and its *residual flicker* must
  stay at or below 1.0. Residual flicker is the mean frame-to-frame change of the edit `output − input`, on a 0–255
  scale. It grows with edit size, so it screens for small edits and is not a temporal quality score.
- **Base model.** Only `realesr-animevideov3` (SRVGGNetCompact, about 0.62M parameters) passes both gates. Each
  frame is upscaled 4× and area-downscaled back to the input size.
- **Degrade-and-recover fine-tuning.** The training clips are the targets. Inputs are the same clips blurred and
  re-encoded with x264. The loss is L1 plus a VGG19 perceptual term, computed after the downscale, with an optional
  temporal consistency term. No adversarial loss.

## Results

All numbers below are produced by `python scripts/make_results.py` from the raw scoring logs in `results/`.
Flicker is residual flicker, Resid is the mean absolute edit, Norm is their ratio, and PSNR-in is PSNR against the
input (how far a model moves from the source). A dash marks a value that is undefined or was not computed.

![Metric change against residual magnitude](assets/metric_change.png)

Each point is one model on the 50 held-out clips, as the change against the unprocessed input. NIQE is flipped so
that up is better in every panel. Hollow markers are the variants trained after the workshop submission.

**Pretrained candidates, held-out subset (50 clips)**

| Model | NIQE ↓ | MANIQA ↑ | CLIP-IQA ↑ | HyperIQA ↑ | Flicker ↓ | Norm | Resid | PSNR-in |
|---|---|---|---|---|---|---|---|---|
| Input | 4.727 | 0.523 | 0.717 | 0.680 | – | – | – | – |
| FBCNN | 5.336 | 0.543 | 0.710 | 0.706 | 0.46 | 0.41 | 1.10 | 40.3 |
| Base | 6.063 | 0.596 | 0.745 | 0.754 | 0.89 | 0.27 | 3.35 | 34.6 |
| Anime6B | 7.817 | 0.663 | 0.713 | 0.786 | 1.16 | 0.34 | 3.39 | 32.3 |
| APISR RRDB 2x | 6.150 | 0.651 | 0.702 | 0.770 | 1.96 | 0.34 | 5.84 | 26.5 |
| APISR RRDB 4x | 7.728 | 0.681 | 0.731 | 0.792 | 1.60 | 0.34 | 4.73 | 28.7 |

**Fine-tuned variants, held-out subset**

| Model | NIQE ↓ | MANIQA ↑ | CLIP-IQA ↑ | HyperIQA ↑ | Flicker ↓ | Norm | Resid | PSNR-in |
|---|---|---|---|---|---|---|---|---|
| Input | 4.727 | 0.523 | 0.717 | 0.680 | – | – | – | – |
| Fine-tuned | 4.871 | 0.547 | 0.757 | 0.710 | 0.41 | 0.49 | 0.82 | 44.7 |
| Temporal loss | 4.788 | 0.543 | 0.750 | 0.707 | 0.37 | 0.49 | 0.75 | 45.3 |
| Hard degradation | 4.952 | 0.578 | 0.782 | 0.734 | 0.81 | 0.44 | 1.85 | 37.4 |
| APISR 2x fine-tuned | 4.908 | 0.538 | 0.764 | 0.704 | 0.53 | 0.44 | 1.18 | 41.9 |
| Three-frame input | 4.825 | 0.546 | 0.752 | 0.708 | 0.38 | 0.48 | 0.77 | 45.0 |
| Low temporal weight | 4.835 | 0.549 | 0.760 | 0.710 | 0.42 | 0.48 | 0.84 | 44.5 |
| Mild degradation | 4.757 | 0.539 | 0.742 | 0.700 | 0.20 | 0.53 | 0.37 | 50.1 |

**Later variants (after the workshop submission), held-out subset**

| Model | NIQE ↓ | MANIQA ↑ | CLIP-IQA ↑ | HyperIQA ↑ | Flicker ↓ | Norm | Resid | PSNR-in |
|---|---|---|---|---|---|---|---|---|
| Input | 4.727 | 0.523 | 0.717 | 0.680 | – | – | – | – |
| Hard, perc. 0.5 | 4.937 | 0.586 | 0.797 | 0.738 | 0.89 | 0.44 | 2.02 | 36.5 |
| Hard, perc. 1.0 | 4.946 | 0.586 | 0.799 | 0.740 | 0.90 | 0.44 | 2.04 | 36.5 |
| Very hard degradation | 5.163 | 0.583 | 0.783 | 0.739 | 0.95 | 0.41 | 2.34 | 35.6 |
| Hard 0.5, 241 clips | 4.919 | 0.597 | 0.802 | 0.745 | 0.90 | 0.44 | 2.07 | 36.3 |
| Temporal second stage | 4.885 | 0.598 | 0.804 | 0.746 | 0.90 | 0.44 | 2.06 | 36.3 |

**Full training set (350 clips), in-distribution for the fine-tuned rows**

| Model | NIQE ↓ | MANIQA ↑ | CLIP-IQA ↑ | HyperIQA ↑ | Flicker ↓ | Norm | Resid | PSNR-in |
|---|---|---|---|---|---|---|---|---|
| Input | 4.565 | 0.517 | 0.719 | 0.681 | – | – | – | – |
| Base | 6.000 | 0.595 | 0.747 | 0.758 | 0.94 | – | – | 34.4 |
| APISR RRDB 2x | 6.072 | 0.650 | 0.707 | 0.772 | 2.04 | 0.34 | 6.11 | 26.3 |
| Fine-tuned | 4.768 | 0.543 | 0.759 | 0.713 | 0.44 | 0.50 | 0.85 | 44.4 |
| Temporal loss | 4.694 | 0.540 | 0.752 | 0.709 | 0.40 | 0.50 | 0.78 | 45.1 |
| Hard degradation | 4.865 | 0.576 | 0.784 | 0.737 | 0.87 | 0.45 | 1.93 | 37.1 |
| APISR 2x fine-tuned | 4.843 | 0.533 | 0.764 | 0.706 | 0.56 | 0.45 | 1.22 | 41.8 |
| Three-frame input | 4.720 | 0.543 | 0.754 | 0.711 | 0.41 | 0.49 | 0.80 | 44.7 |

### Reading

- Every pretrained candidate worsens NIQE against the unprocessed input. Only the base model passes both gates.
- Fine-tuned on 120 clips, the recipe becomes a small-edit denoiser: it keeps NIQE near the input and beats its base
  on at most two of the four metrics.
- With harder training pairs on 241 clips, the two later models beat the base on NIQE and CLIP-IQA and edge it on
  MANIQA, but by a margin smaller than the spread between repeated continuations, and they lose on HyperIQA.
- The held-out subset also selected the base model and the challenge entries, so these rows are not a clean test.
- Each model was trained once. Training time is not matched across rows.

No challenge leaderboard result is reported here.

## Repository layout

| Path | What it is |
|---|---|
| `submission/inference.py` | The challenge entry: reads `val/*.mp4`, writes lossless H.264 RGB outputs with the same size, frame count and frame rate, one process per GPU |
| `evaluate.py` | Rule checks and scoring: the four metrics (IQA-PyTorch), residual flicker, residual magnitude and PSNR-to-input |
| `bakeoff/models.py`, `bakeoff/run.py` | Registry of the candidate models and the runner that applies one to a folder of clips |
| `bakeoff/probe.py` | Peak GPU memory and time per frame under a memory cap |
| `bakeoff/calibrate_flicker.py`, `bakeoff/paired_stats.py` | Calibration of the flicker measure with known filters, and per-clip paired statistics |
| `finetune/degrade.py` | Builds the degraded and target training pairs |
| `finetune/train.py` | Fine-tuning with L1, perceptual and optional temporal loss |
| `results/` | Raw scoring logs, per-clip CSVs, `summary.csv` and `tables.md` |
| `scripts/make_results.py` | Rebuilds the tables and the chart from `results/` |
| `tests/`, `test_inference.py` | Tests of the architectures, the runner, the scorer and the I/O path |

## Running it

```bash
pip install -r submission/requirements.txt pyiqa matplotlib pytest av
bash bakeoff/weights/download.sh                      # pretrained weights from their upstream releases
python bakeoff/run.py --model realesr_animevideov3 --input <clips> --output runs/base
python evaluate.py --input <clips> --output runs/base
python scripts/make_results.py                        # tables and chart from results/
```

`submission/inference.py` expects the weights at `submission/model_zoo/realesr-animevideov3.pth` and clips in
`submission/val/`.

## What is not included

- **Video clips.** Re-Anime600 is released for non-commercial research, and its clips are copyrighted animation.
  Get the data from the challenge organizers. Several tests expect one clip at `submission/val/sample.mp4`.
- **Fine-tuned weights.** They were trained on Re-Anime600 clips and are not released here.
- **The paper.** A link will be added here once it is public.

## Citation

```bibtex
@inproceedings{saif2027restoring,
  author    = {Mollah Md Saif},
  title     = {Restoring Curated Anime Video: A Conservative Recipe and What No-Reference Metrics Reward},
  booktitle = {WACV Workshops},
  year      = {2027},
}
```

Third-party code and licences are listed in `NOTICE.md`.
