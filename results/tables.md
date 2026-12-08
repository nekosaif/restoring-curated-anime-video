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
