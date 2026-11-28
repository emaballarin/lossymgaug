# `lossymgaug` — lossy image augmentations that keep the pixel grid

Three [torchvision v2](https://pytorch.org/vision/stable/transforms.html)
transforms that remove information from an image without changing its
size:

| Transform                                        | What it does                                                                                                                                         |
| ------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| `SimulateLowResolution`                          | makes an image look upscaled from a lower resolution: the most faithful (least-squares) downscale for torchvision's own upscaler, then that upscaler |
| `LowRankApproximation`                           | replaces each plane (or the image) by a rank-k truncated SVD, by default around its row and column means                                             |
| `LuminanceGrayscale`, `RandomLuminanceGrayscale` | colour to grey by linear-light luminance, bit-exact with the greyscale CIFAR (CIFARGS)                                                               |

Each comes with a functional (`simulate_low_resolution`,
`low_rank_approximation`, `rgb_to_luminance_grayscale`). They accept
tensors `(..., C, H, W)` (floating, `uint8`, `uint16`), `tv_tensors.Image`,
`tv_tensors.Video` and PIL images; masks, boxes and keypoints pass through.

## Install

```bash
pip install -e .
```

Requires Python ≥ 3.10, `torch` ≥ 2.6 and `torchvision` ≥ 0.21.

## Use

```python
import torch
from torchvision.transforms import v2
from lossymgaug import LowRankApproximation, RandomLuminanceGrayscale, SimulateLowResolution

augment = v2.Compose([
    v2.ToImage(),
    v2.RandomResizedCrop(224),
    v2.ToDtype(torch.float32, scale=True),
    SimulateLowResolution(scale=(0.25, 0.75)),  # LS downscale + bicubic upscale
    LowRankApproximation(energy=(0.9, 0.99)),   # keep 90-99% of the centred energy
    RandomLuminanceGrayscale(p=0.1),
    v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Every randomly drawn value can also be given per call:
image = torch.rand(3, 224, 224)
low = SimulateLowResolution((0.2, 0.6))(image, scale=0.3)
```

### `SimulateLowResolution(scale, interpolation=BICUBIC, clip=True, *, downscale="least_squares", smoothing=0.0, value_range=None, clip_output=True)`

- The small image is `D x` with `D = U⁺`, the least-squares inverse of
  torchvision's upscaler `U` (`BICUBIC`, `BILINEAR` or `NEAREST_EXACT`);
  the output is `U` of it. For the unclamped output (below), downscaling
  it with `D` returns the small image exactly, and applying the transform
  twice equals applying it once.
- `clip` clamps the small image to the valid range (`[0, 1]`,
  `[0, max]`, or `value_range`, scalar or per channel). Floating inputs
  more than 0.2 outside `[0, 1]` raise unless `value_range` or
  `clip=False` is given (typically normalised tensors).
- `clip_output` (default; it acts only with `clip`) also clamps the output
  to that range: `BICUBIC` upscaling overshoots even a small image in
  range, by up to 0.28 (0.201 on 198 ImageNette val images, past the 0.2
  that a following transform's range check admits). Where it bites
  (`BICUBIC` only) the two exact properties above become approximate:
  measured at scales 0.125-0.9 on those images (0.9-1.5% of the pixels
  clamped), reapplying moves the output by up to 0.053 and the round trip
  misses the small image by up to 0.106; on synthetic 0/1 images (scales up
  to 0.95), by up to 0.084 and 0.246 ([`results/output_clamp_probe.md`](./results/output_clamp_probe.md)).
  `clip_output=False` keeps them exact.
- `smoothing=κ` trades the exact properties for less ringing.
  `downscale="resize"` is the conventional pipeline (antialiased resize
  down and up), for comparison.
- Large sides use a banded build and a row-block form of `D`.

On ImageNette val (3,925 images, measured before `clip_output`, i.e. with
`clip_output=False`), the default beats the conventional
bicubic pipeline by +0.37 to +1.05 dB PSNR and keeps about twice its fine
detail, with more ringing at mid-tone edges (11-16% against 7-8%). With
`smoothing=0.6` it rings less than the conventional pipeline at every
scale and still gains +0.04 to +0.14 dB. With `BILINEAR` there is no gain
without ringing. Details in [`NOTES.md`](./NOTES.md).

### `LowRankApproximation(rank=None, *, energy=None, layout="channel", centre=True, shared_rank=False, clip=True, value_range=None)`

- `rank`: an `int` (absolute) or a `float` in `(0, 1]` (a fraction of
  `min(H, W)`), or a `(min, max)` range; or `energy`: the fraction of the
  squared singular values to keep.
- `layout`: `"channel"` (one SVD per plane), `"joint"` (the channels side
  by side, `H × C·W`) or `"luma"` (BT.601 luma only, chroma kept).
- `centre` removes row and column means before the truncation (output
  rank at most `k + 2`); `centre=False` gives the plain
  `A_k = Σ_{i≤k} σᵢ uᵢ vᵢᵀ`. At a fixed rank and without `clip` the
  transform is idempotent (an `energy` target is not: it picks a smaller
  rank on its own output).
- `shared_rank`: with `energy` and the channel layout, one rank per image.

### `LuminanceGrayscale(num_output_channels=1, *, check_range=True)` and `RandomLuminanceGrayscale(p=0.1, *, check_range=True)`

sRGB decode, `Y = 0.2126 R + 0.7152 G + 0.0722 B`, sRGB encode. On
`uint8` it equals the CIFARGS conversion on all 2²⁴ RGB triples.
torchvision's `Grayscale` instead weighs the encoded values with BT.601 and
truncates 8-bit results. The random variant makes the same decision as
`RandomGrayscale` under the same seed.

## Development

```bash
uv pip install -e . --group dev
pytest                                   # contracts (CUDA rows skip without CUDA)
python experiments/mutation_check.py     # every mutant must be caught
pre-commit run --all-files
```

`experiments/` holds the scripts behind every number in `NOTES.md`; they
run from the repo root with `PYTHONPATH=.` (an installed copy may be an
older release), and their outputs are in `results/`.
