# Learned Image Compression Results Summary

**21 December follow-up** — [A1, A2 and A3 GPU screening results](docs/lic_gpu_screen.md). A2 ranked first at a median validation loss of 2.116159. The CPU study below retains its original cutoff.

**Snapshot: 2026-12-20 00:11 local time (UTC+02:00).** The historical study stopped before its JPEG comparison. The new grid is still screening: **9 complete, 1 running, 5 waiting, 0 failed**. Neither study has a completed JPEG BD-rate report in its output folder.

Both studies train a reduced-width CompressAI ScaleHyperprior from scratch on 800 DIV2K training images and use 100 DIV2K validation images for model selection. Screening uses CPU, zero data-loader workers, seed 0, batch size 8, 256-pixel crops, lambda `0.0067`, and a 50-epoch budget. Both recorded Python 3.10.22, PyTorch 2.13.0, CompressAI 1.2.8 and Optuna 4.9.0. Training and validation loss use **estimated** bitrate plus weighted MSE; they do not measure actual JPEG savings.

## Before: `compact-screen`

### Phase 1: 24-trial Optuna screen

The old study varied widths and learning rates. Its score was the **lowest validation loss at any epoch**. Optuna listed all 24 trials as `COMPLETE`, including Trials 17 and 21, whose losses later exploded. `COMPLETE` did not mean those models finished in a healthy state.

| Trial | `(N,M)` | Best validation loss | Best epoch | Epoch 50 loss |
| ---: | :--- | ---: | ---: | ---: |
| 0 | `(64,96)` | 3.2402 | 48 | 3.2981 |
| 1 | `(32,48)` | 3.6615 | 50 | 3.6615 |
| 2 | `(70,137)` | 2.9612 | 50 | 2.9612 |
| 3 | `(54,124)` | 3.4040 | 50 | 3.4040 |
| 4 | `(123,74)` | 2.5665 | 48 | 2.6388 |
| 5 | `(73,177)` | 4.0262 | 50 | 4.0262 |
| 6 | `(3,160)` | 8.7956 | 50 | 8.7956 |
| 7 | `(125,153)` | 2.9626 | 50 | 2.9626 |
| 8 | `(16,123)` | 7.0759 | 50 | 7.0759 |
| 9 | `(67,80)` | 3.4456 | 50 | 3.4456 |
| 10 | `(121,8)` | 3.1265 | 49 | 3.1370 |
| 11 | `(92,51)` | 2.6013 | 50 | 2.6013 |
| 12 | `(100,55)` | 2.5882 | 50 | 2.5882 |
| 13 | `(102,46)` | 2.4569 | 48 | 2.6272 |
| 14 | `(103,2)` | 5.4521 | 48 | 5.4747 |
| 15 | `(111,30)` | 2.3909 | 50 | 2.3909 |
| 16 | `(86,22)` | 2.7414 | 48 | 2.7579 |
| 17 | `(110,28)` | 2.3265 | 35 | 8.61e13 |
| 18 | `(112,28)` | 3.3376 | 50 | 3.3376 |
| 19 | `(86,28)` | 2.5687 | 48 | 2.7077 |
| 20 | `(109,70)` | 2.4792 | 48 | 2.5212 |
| 21 | `(95,39)` | 2.6700 | 30 | 3501.5911 |
| 22 | `(109,96)` | 2.6183 | 50 | 2.6183 |
| 23 | `(81,20)` | 2.6108 | 48 | 2.7138 |

The old ranking selected **Trial 17** (main LR `0.0002876`, auxiliary LR `0.0007228`) and **Trial 15** (main LR `0.0001414`, auxiliary LR `0.0006232`). Trial 17's validation loss jumped from 2.3265 to 4396.37 at epoch 36, but the ranking still used its epoch-35 result. Trial 21's first comparably large spike was at epoch 32. Trial 15 finished screening at its best loss; no Phase 2 result exists for it.

### Phase 2: Old finalist curves, incomplete

| Trial | Lambda | Progress | Best epoch / loss | First major spike | Latest validation loss | Latest single-crop codec PSNR |
| ---: | ---: | :--- | :--- | ---: | ---: | ---: |
| 17 | 0.0035 | 150/150 epochs | 93 / 1.0911 | 95 | 2.07e8 | 4.86 dB |
| 17 | 0.0067 | 150/150 epochs, continued from Phase 1 | 35 / 2.3265 | 36, in Phase 1 | 5.12e11 | 4.75 dB |
| 17 | 0.013 | 122/150 validated; log ends during epoch 123 at step 12,240 | 69 / 3.5820 | 74 | 6.68e7 at epoch 122 | Not recorded |

The old curve ledger records the two runs that reached 150 epochs. No runs were found for Trial 17 at `0.025`, `0.0483` or `0.0932`, or for Trial 15 at any lambda. The three started runs retained earlier `best.pt` files. The very low PSNR values above are from **latest weights on one validation crop**, not from evaluating those earlier best checkpoints. The old finalist schedule did not produce a JPEG BD-rate.

## Now: `compact-grid32-v1`

### Phase 1: 15-pair screen, in progress

The new study tests all pairs with `N = {32, 64, 96}` and `M = {32, 64, 96, 128, 160}`. The main and auxiliary learning rates are fixed at `0.0001` and `0.001`; clipping is off. A completed healthy trial is ranked by the **median validation loss of epochs 48 to 50**. Nonfinite values or a validation loss above 100 times the best earlier positive loss stop the affected trial before either checkpoint is replaced. An interrupted trial resumes under the same identity.

| Trial | `(N,M)` | Status | Validated epochs | Median score | Best epoch / loss | Latest validation loss |
| ---: | :--- | :--- | ---: | ---: | :--- | ---: |
| 0 | `(32,32)` | Complete | 50 | 4.3331 | 50 / 4.2804 | 4.2804 |
| 1 | `(32,64)` | Complete | 50 | 3.6410 | 50 / 3.5686 | 3.5686 |
| 2 | `(32,96)` | Complete | 50 | 3.6332 | 50 / 3.5774 | 3.5774 |
| 3 | `(32,128)` | Complete | 50 | 3.8047 | 50 / 3.7487 | 3.7487 |
| 4 | `(32,160)` | Complete | 50 | 3.9554 | 50 / 3.8737 | 3.8737 |
| 5 | `(64,32)` | Complete | 50 | 3.2491 | 50 / 3.2023 | 3.2023 |
| 6 | `(64,64)` | Complete | 50 | 3.0889 | 50 / 3.0410 | 3.0410 |
| 7 | `(64,96)` | Complete | 50 | 3.2981 | 48 / 3.2402 | 3.2981 |
| 8 | `(64,128)` | Complete | 50 | 3.2348 | 50 / 3.1744 | 3.1744 |
| 9 | `(64,160)` | Running | 2 | n/a | 2 / 17.3774 | 17.3774 |
| 10 | `(96,32)` | Waiting | 0 | n/a | n/a | n/a |
| 11 | `(96,64)` | Waiting | 0 | n/a | n/a | n/a |
| 12 | `(96,96)` | Waiting | 0 | n/a | n/a | n/a |
| 13 | `(96,128)` | Waiting | 0 | n/a | n/a | n/a |
| 14 | `(96,160)` | Waiting | 0 | n/a | n/a | n/a |

**What was running:** Trial 9 had completed validation for epoch 2 at step 200 (`val_loss=17.3774`, estimated BPP `0.3610`, MSE `0.039058`). The last batch line in the snapshot showed **epoch 3, step 300**, with training loss `9.9339`. That is a batch loss, not an epoch-3 validation result or a screening score. A live tuner process was confirmed at the time of the check.

**Provisional leaders:** Trial 6 `(64,64)` and Trial 8 `(64,128)` have the two lowest median scores among the nine completed runs. They are **not yet finalists**. As a cross-check, `(64,96)` appears in both studies and has the same best and epoch-50 losses to the precision shown; its ranking score differs because the scoring rule changed. Do not compare the two studies' rankings as though they searched the same widths, rates or objective.

### Phase 2: Not started

There is no finalist selection, curve ledger or BD-rate report for the new grid yet. Once all 15 trials are accounted for, the two highest-ranked eligible architectures advance. Each is evaluated across six lambdas with a 150-epoch budget per point; the `0.0067` point continues from screening, and the other points train from scratch. The JPEG comparison uses actual complete bitstream bytes and matched PSNR on the same full DIV2K validation images. Only a valid negative BD-rate qualifies for the separate Kodak-24 handoff; no such result exists yet.

## Evidence

- Historical [study database](results/tuning/studies.sqlite3), [finalist selection](results/tuning/compact-screen/curves/selection.json), and [curve ledger](results/tuning/compact-screen/curves/curves.json), cross-checked against saved run summaries and training logs.
- Current [study database](results/tuning-grid32/studies.sqlite3) and [Trial 9 log](results/tuning-grid32/compact-grid32-v1/runs/trial-000009/base-20261219-235953/logs/train.log). The databases and logs are local, generated artifacts. This document is a point-in-time summary.
