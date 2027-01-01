# ScaleHyperprior width screen on DIV2K

21 December 2026 · Training code [51c0863](https://github.com/MohamedAbdelAzeem/Digial_Image_Processing_Project_CSE681/tree/51c08634cfb519a1daa690fe84f948cef6531ac0) · [Earlier CPU studies](../results_summary.md)

**Advance A2 (112, 64) to the rate sweep.** It had the lowest median validation loss over epochs 48–50. This screen ranks architectures at one training objective. A comparison with JPEG still requires actual bitstreams at multiple rates.

## Three trials and one scoring window

| Rank | Trial and config | N | M | Epochs run | Median validation loss, 48–50 | Training environment |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 1 | [A2](../configs/experiments/A2.yaml) | 112 | 64 | 150 | **2.116159** | Colab |
| 2 | [A3](../configs/experiments/A3.yaml) | 96 | 64 | 50 | 2.330489 | Kaggle |
| 3 | [A1](../configs/experiments/A1.yaml) | 112 | 32 | 50 | 2.396025 | Colab through epoch 2, then Kaggle |

The earlier CPU grid suggested that wider transforms helped consistently while the benefit of more latent channels varied. We used A2 as a common reference to test each width with three runs on a limited GPU budget.

- **A1 vs A2 — latent capacity.** M counts the main latent channels. At N = 112, increasing M from 32 to 64 reduced the median loss by 11.68% relative to A1. More channels allow more coefficients, but compressed bytes depend on their probability distribution and the side information.
- **A3 vs A2 — transform capacity.** N controls the width of intermediate feature maps. At M = 64, increasing N from 96 to 112 reduced the median loss by 9.20% relative to A3. The added compute still needs a latency check.
- A1 and A3 differ on both axes. A single seed, mixed runtimes and the missing (96, 32) combination limit causal conclusions. These percentages describe loss reductions only.

## How we scored the models

All three used 800 DIV2K training images and 100 validation images, 256 × 256 crops, batch 8, seed 0, two workers, Adam learning rates 0.0001 and 0.001 (auxiliary), and main gradient norm limit 1.0. Each screening window ends at step 5,000. Kodak and Tecnick were excluded from selection.

The [training loop](../src/training/engine.py) evaluates a rate–distortion loss on held-out crops. Lower is better at fixed λ.

```text
validation loss = estimated bits per pixel + λ × 255² × normalized RGB MSE
λ = 0.0067
score = median(validation losses at epochs 48, 49 and 50)
```

The rate term estimates how many bits the model needs. The distortion term penalizes reconstruction errors. A three-epoch median limits the influence of one noisy epoch. For A2, the losses were 2.116159, 2.107101 and 2.140994. Ranking by its epoch-150 loss would give A2 an extra 100 epochs.

**Evidence and limits.** A2 values come from the completed Colab summary. A1 and A3 medians were transcribed from the final Kaggle comparison table at six decimals. Their complete histories were unavailable for independent recalculation. Colab reported PyTorch 2.14.1+cu130 and CompressAI 1.2.8. The Kaggle notebook pinned Python 3.11, PyTorch 2.8.0+cu126 and CompressAI 1.2.8. The presets below reproduce the intended screening settings in the project environment. Hardware and library differences may affect results.

## A2 after the screen

| Epoch | Validation loss | Estimated validation bpp | Normalized MSE |
| ---: | ---: | ---: | ---: |
| 150 (best observed) | 1.480421 | 0.435771 | 0.002398 |

The separate 256 × 256 crop check produced 2,308 bytes (0.281738 actual bpp) and 32.49 dB PSNR. These numbers describe one crop. They cannot establish a Kodak average or JPEG savings. Main gradient clipping occurred on every recorded step through epoch 131 and again throughout epoch 150. Keep clipping fixed for the comparison and test its threshold separately.

## Reproduce the 50-epoch screen

Follow the [project setup](../README.md), activate `dip-project1`, and run from the repository root with both DIV2K splits under `data/`. Each command starts a new run. Use the saved run directory with `--resume` to continue interrupted work.

```bash
python -m scripts.train --config configs/experiments/A1.yaml
python -m scripts.train --config configs/experiments/A2.yaml
python -m scripts.train --config configs/experiments/A3.yaml
```

For each completed run, read the three matching records in `summary.json` → `history`, select by `epoch` and take the median of `val_loss`. Check the training log for divergence. To reproduce the longer A2 run, extend the completed A2 screen with `python -m scripts.train --resume runs/<A2-run-folder> --set max_epochs=150` after replacing the folder placeholder.

## Next decision

Train independent A2 models from scratch at λ = 0.013 and 0.025. Preserve the exact epoch-150 state before continuing each to 250. Compare full DIV2K validation images using complete SH01 bytes including side information and headers, RGB PSNR and MS-SSIM. Record latency and model size. Avoid comparing raw loss across different λ values.

Target 0.20–0.60 bpp and disclose actual coverage. Two rates support pointwise comparisons only. Complete the curves before [BD-rate analysis](../src/evaluation/bd_rate.py), which requires at least four non-dominated points per curve and sufficient common PSNR support. Freeze the protocol before final Kodak and independent Tecnick evaluation.
