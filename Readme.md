# Classical Image Denoising

## Overview

This project implements and evaluates six classical image denoising algorithms for RGB images corrupted by additive Gaussian noise. The objective is to investigate the trade-off between reconstruction quality, structural preservation, and computational efficiency.

The Non-Local Means algorithms are inspired by the IPOL publication *Non-Local Means Denoising* by Buades, Coll and Morel (2011).

## Implemented Algorithms

- Mean Filter
- Gaussian Filter
- Median Filter
- Bilateral Filter
- Pixelwise Non-Local Means
- Patchwise Non-Local Means

All denoising algorithms are implemented from scratch using NumPy.

## Methodology

- Pixel-wise denoising
- Patch-wise denoising
- Self-weight correction for both NLM variants
- Overlapping patch aggregation for Patch-wise NLM

## Experimental Setup

| Parameter | Value |
|---|---|
| Image resolution | 64 x 64 RGB |
| Gaussian noise mean | 0 |
| Noise standard deviation | 25 |
| Random seed | 42 |
| Local filter window | 5 x 5 |
| Gaussian spatial sigma | 1 |
| Bilateral spatial sigma | 1 |
| Bilateral color sigma | 25 |
| NLM patch size | 3 x 3 |
| NLM search window | 11 x 11 |
| NLM filtering parameter | 13.75 |
| Runtime measurement | Median of 3 executions |

## Experimental Results

| Method | MSE | RMSE | PSNR (dB) | SSIM | Runtime (s) |
|---|---:|---:|---:|---:|---:|
| Noisy | 578.50 | 24.05 | 20.51 | 0.6989 | - |
| Mean | 757.01 | 27.51 | 19.34 | 0.4646 | 0.0235 |
| Gaussian | 474.24 | 21.78 | 21.37 | 0.6702 | 0.0216 |
| Median | 699.86 | 26.45 | 19.68 | 0.5008 | 0.1248 |
| Bilateral | 449.17 | 21.19 | 21.61 | 0.7427 | 0.0620 |
| Pixelwise NLM | 207.45 | 14.40 | 24.96 | 0.8524 | 3.5680 |
| Patchwise NLM | **168.27** | **12.97** | **25.87** | **0.8694** | 3.7626 |

## Visual Comparison

![Denoising comparison](results/denoising_comparison.png)

## Quantitative Evaluation

![PSNR comparison](results/PSNR_comparison.png)

![SSIM comparison](results/SSIM_comparison.png)

## Quality-Cost Trade-off

![PSNR vs Runtime](results/PSNR_vs_runtime.png)

![SSIM vs Runtime](results/SSIM_vs_runtime.png)

## Conclusion

Patchwise NLM achieved the highest reconstruction quality under the tested conditions, improving PSNR by 5.36 dB and reducing MSE by approximately 70.91% compared with the noisy image.

Compared with Pixelwise NLM, patchwise aggregation reduced MSE by 18.89% and improved PSNR by 0.91 dB.

Gaussian filtering achieved the shortest execution time, while bilateral filtering provided a compromise between quality and computational efficiency.

## Limitations

- Evaluation is limited to one image and one noise level.
- Parameters have not been systematically optimized.
- NLM implementations use explicit Python loops without acceleration.
- Numerical equivalence with the original IPOL implementation has not been established.
- Runtime measurements depend on the execution environment.

## Installation and Usage

Tested with Python 3.15.

```bash
python -m pip install -r requirements.txt
python main.py
```

Place an input image named `test.jpg` in the project root. Experimental results are saved automatically in the `results/` directory.

## References

A. Buades, B. Coll, and J.-M. Morel, Non-Local Means Denoising, Image Processing On Line, 2011.
