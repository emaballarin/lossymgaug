# Output clamp probe (`experiments/output_clamp_probe.py`)

lossymgaug 0.1.dev2+g2b4d9930f.d20261127 (/home/emaballarin/repositories/lossymgaug/lossymgaug/__init__.py), torch 2.16.0.dev20261102+cu134.

Worst-case excess outside [0, 1] of the upscale of a small image in range (sides (32, 224, 320), scales 0.01-0.99):

| interpolation | worst excess | reached by the extremal small image | at side | scale | low side |
| --- | --- | --- | --- | --- | --- |
| BICUBIC | 0.2812 | 0.2812 | 224 | 0.57 | 128 |
| BILINEAR | 0.0000 | – | – | – | – |
| NEAREST_EXACT | 0.0000 | – | – | – | – |

ImageNette val (md5 3df6f0d01a2c9592104656642f5e78a3), 198 images (names SHA-256 ea4a09b5e90351d2…), centre 320 x 320, float64, `clip=True`. Without `clip_output`: the largest excess outside [0, 1] and the outputs rejected by the range guard of a following transform (same transform / `low_rank_approximation` / `rgb_to_luminance_grayscale`). With it (default): the pixels it clamps, the PSNR change against the original, and the consistency and idempotency gaps (max over images / mean RMS).

| interpolation | scale | excess | rejected | images clamped | pixels clamped | ΔPSNR dB mean [min] | consistency max / RMS | idempotency max / RMS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BICUBIC | 0.9 | 0.1104 | 0 / 0 / 0 | 196/198 | 0.92% | +0.0126 [+0.0000] | 0.1059 / 5.2e-04 | 0.0322 / 1.8e-04 |
| BICUBIC | 0.75 | 0.1204 | 0 / 0 / 0 | 196/198 | 1.13% | +0.0155 [+0.0000] | 0.0750 / 6.7e-04 | 0.0456 / 3.1e-04 |
| BICUBIC | 0.5 | 0.1226 | 0 / 0 / 0 | 197/198 | 1.16% | +0.0160 [+0.0000] | 0.0482 / 8.5e-04 | 0.0360 / 5.2e-04 |
| BICUBIC | 0.37 | 0.1754 | 0 / 0 / 0 | 197/198 | 1.28% | +0.0098 [+0.0000] | 0.0512 / 7.5e-04 | 0.0436 / 4.6e-04 |
| BICUBIC | 0.25 | 0.1367 | 0 / 0 / 0 | 197/198 | 1.34% | +0.0085 [+0.0000] | 0.0497 / 9.2e-04 | 0.0448 / 5.6e-04 |
| BICUBIC | 0.125 | 0.2009 | 1 / 1 / 1 | 196/198 | 1.50% | +0.0080 [+0.0000] | 0.0533 / 1.3e-03 | 0.0532 / 7.8e-04 |
| BILINEAR | 0.9 | 0.0000 | 0 / 0 / 0 | 0/198 | 0.00% | +0.0000 [+0.0000] | 0.0000 / 3.2e-16 | 0.0000 / 1.9e-16 |
| BILINEAR | 0.75 | 0.0000 | 0 / 0 / 0 | 0/198 | 0.00% | +0.0000 [+0.0000] | 0.0000 / 2.7e-16 | 0.0000 / 1.8e-16 |
| BILINEAR | 0.5 | 0.0000 | 0 / 0 / 0 | 0/198 | 0.00% | +0.0000 [+0.0000] | 0.0000 / 2.0e-16 | 0.0000 / 1.2e-16 |
| BILINEAR | 0.37 | 0.0000 | 0 / 0 / 0 | 0/198 | 0.00% | +0.0000 [+0.0000] | 0.0000 / 2.9e-16 | 0.0000 / 1.9e-16 |
| BILINEAR | 0.25 | 0.0000 | 0 / 0 / 0 | 0/198 | 0.00% | +0.0000 [+0.0000] | 0.0000 / 2.8e-16 | 0.0000 / 1.9e-16 |
| BILINEAR | 0.125 | 0.0000 | 0 / 0 / 0 | 0/198 | 0.00% | +0.0000 [+0.0000] | 0.0000 / 3.5e-16 | 0.0000 / 2.4e-16 |
| NEAREST_EXACT | 0.9 | 0.0000 | 0 / 0 / 0 | 0/198 | 0.00% | +0.0000 [+0.0000] | 0.0000 / 5.8e-17 | 0.0000 / 8.1e-17 |
| NEAREST_EXACT | 0.75 | 0.0000 | 0 / 0 / 0 | 0/198 | 0.00% | +0.0000 [+0.0000] | 0.0000 / 1.1e-16 | 0.0000 / 1.4e-16 |
| NEAREST_EXACT | 0.5 | 0.0000 | 0 / 0 / 0 | 0/198 | 0.00% | +0.0000 [+0.0000] | 0.0000 / 2.3e-16 | 0.0000 / 2.3e-16 |
| NEAREST_EXACT | 0.37 | 0.0000 | 0 / 0 / 0 | 0/198 | 0.00% | +0.0000 [+0.0000] | 0.0000 / 2.2e-16 | 0.0000 / 2.3e-16 |
| NEAREST_EXACT | 0.25 | 0.0000 | 0 / 0 / 0 | 0/198 | 0.00% | +0.0000 [+0.0000] | 0.0000 / 0.0e+00 | 0.0000 / 0.0e+00 |
| NEAREST_EXACT | 0.125 | 0.0000 | 0 / 0 / 0 | 0/198 | 0.00% | +0.0000 [+0.0000] | 0.0000 / 2.1e-16 | 0.0000 / 2.1e-16 |

Synthetic 0/1 images, 3 x 224 x 224, 10 seeds, default `BICUBIC`: the largest consistency and idempotency gaps.

| family | scale | consistency max | idempotency max |
| --- | --- | --- | --- |
| noise | 0.95 | 0.2458 | 0.0606 |
| noise | 0.9 | 0.2065 | 0.0606 |
| noise | 0.75 | 0.1090 | 0.0643 |
| noise | 0.5 | 0.0715 | 0.0592 |
| noise | 0.25 | 0.0127 | 0.0109 |
| noise | 0.125 | 0.0000 | 0.0000 |
| blocks | 0.95 | 0.0551 | 0.0164 |
| blocks | 0.9 | 0.0528 | 0.0243 |
| blocks | 0.75 | 0.0149 | 0.0116 |
| blocks | 0.5 | 0.0682 | 0.0453 |
| blocks | 0.25 | 0.0810 | 0.0795 |
| blocks | 0.125 | 0.0845 | 0.0839 |
