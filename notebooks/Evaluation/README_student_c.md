# Student C — Image Compression Evaluation

CSE681 — Lightweight Learned Image Compression for Laptop-Class Training.

## Reproduce the benchmark

Open [LIC_Colab_Refactored_v3.3.ipynb](LIC_Colab_Refactored_v3.3.ipynb) in Google Colab using a CPU runtime. Execute Sections 1–8 in order. The notebook creates the evaluation package, installs pinned dependencies in an isolated environment, obtains the Student B source and checkpoints, prepares the dataset, runs regression tests and evaluation, and generates plots. No training is required. Save generated outputs outside the temporary Colab filesystem before disconnecting.

## Evaluation

The unified adapter interface supports JPEG, Student B Scale Hyperprior models, and an optional CompressAI reference. Metrics include actual compressed bit rate (BPP), PSNR, MS-SSIM, and encoding/decoding latency. Manifest-based experiment identity and per-image resume support reproducible execution. The notebook contains the evaluation source and tests; this contribution does not modify the team's training implementation.

## Reported Kodak results

See [benchmark/kodak_summary.csv](benchmark/kodak_summary.csv). This CSV was reconstructed from the aggregate table reported by the experiment operator, for run ID 435c0dbbb290550e2044. It contains five learned and six JPEG operating points, with values rounded to six decimal places as reported. The original per-image files and run manifest were lost during a Colab reset, so this archive is not a substitute for those raw artifacts.

M3 (full_reduced_cpu_3) achieved 0.240245 bpp, 27.127317 dB PSNR and 0.931841 MS-SSIM versus JPEG Q10 at 0.326589 bpp, 26.671820 dB and 0.894242. This is a 26.44% point-to-point bitrate reduction, not BD-rate. M4 achieved the highest PSNR and MS-SSIM among the five learned models; M5 is dominated by M4 in rate-distortion but not necessarily latency. JPEG is substantially faster in the reported CPU evaluation. The learned and JPEG size definitions both include their respective complete bitstreams.

## Status and limitations

The notebook includes the tolerance-based fix for CSV floating-point round-trip comparisons. That final patch has not been independently executed in a fresh Colab runtime here. Per-image results, original figures, manifest, pretrained CompressAI/ELIC comparisons, BD-rate, and model complexity measurements remain to be archived or completed. No claims of general superiority or verified lightweight complexity are made.
