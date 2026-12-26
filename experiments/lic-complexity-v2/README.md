# Kodak-24 | CPU and hybrid GPU benchmark

[Quick guide (PDF)](LIC_Complexity_Quick_Guide.pdf) · [Kaggle notebook](LIC_Complexity_v2.ipynb) · [Original results ZIP](LIC_Complexity_results.zip) · [All 30 settings](results/summary.csv)

All five 112 × 64 models met the 750 ms mean CPU decode target. A2 decoded in 439.12 ms on CPU and 66.55 ms with T4 assistance (6.60×). JPEG remained faster. All 240 image-level quality checks passed.

## Reading the charts

Left to right, the circles show C1, A2, B1, B2 and C2. Squares show JPEG. The horizontal axis is actual bits per pixel. The vertical axis is milliseconds per image on a logarithmic scale. Lower is faster. These plots zoom in on the model bitrate range.

### Encoding
![Encoding time versus actual bpp](figures/encode.png)

### Decoding
![Decoding time versus actual bpp with the 750 ms CPU target](figures/decode.png)

## Reproduce the run

1. Import the notebook into Kaggle. Attach the five epoch-250 checkpoints as a private input named LIC_Five_250.zip. Weights and Kodak images are excluded from this directory.
2. Enable Internet and a T4. Run All once. The notebook uses GPU 0, prepares codec revision 51c0863 and downloads Kodak-24. No training is required.
3. Compare the new output with [the environment](results/environment.json), [measurements](results/measurements.csv) and [quality checks](results/quality_audit.csv). Keep timing sessions separate.

The notebook embeds the [benchmark script](lic_benchmark_v2.py) and [reference metrics](reference.json). These exports are for review. Edit the notebook cell when changing the Kaggle run.

## Measurement scope

Two CPU threads, batch size one, two warm-ups and three timed repeats per image. Hybrid LIC runs the main transforms on the GPU and keeps the hyperprior and entropy coding on CPU. Wall times include transfers. JPEG uses Pillow on CPU and TorchVision on CUDA at Q5, Q10, Q15, Q20, Q25, Q30, Q40, Q50, Q70 and Q90. The same Q can yield different bitrates across implementations.

[Matched results](results/matched.csv) interpolate JPEG at equal mean bitrate. See [model cost](results/complexity.csv), [method](results/method.txt) and [combined plot](results/profile.png) for details.
