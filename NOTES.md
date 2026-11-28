# lossymgaug — notes

> Packaged into this repository on 27/11/2026 from the trial directory
> `~/tries/2026-11-27-pixelated_aug`: the package moved from `src/lossymgaug/`
> (earlier `src/lowres_aug.py`) to `lossymgaug/`; tests, experiments and
> results kept their names, except the 28-image smoke-run outputs
> (`imagenette_validation_val28.*`) and the per-image shards
> (`results/imagenette/`), which were not carried over. Paths below are as
> they were when written. See §Packaging.

Lossy image augmentations that keep the pixel grid. The first one, the
low-resolution simulation, is logged in the sections up to §Review 2; later
work is in §Session 2 onwards.

Log started 27/11/2026 02:46; revised 27/11/2026 03:16 and 03:40 after two
fresh-context reviews (findings and outcomes in §Review).

## Goal

A torchvision-compatible augmentation that makes an image look upscaled from a
lower resolution without changing its size: a faithful (as lossless as
possible) downscale, then an upscale that is lossless with respect to the
small image but lossy with respect to the original. It must not add
sharpness or detail, must use a realistic upscaler, and must handle greyscale
and RGB.

## Existing work (checked 27/11/2026)

None of these is round-trip consistent, and none is a torchvision v2 transform.

| Where                                                                                                                                                                                                                                        | What                                                                                                       | Round trip                          |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- | ----------------------------------- |
| torchvision 0.30.0.dev (`transforms.v2`, installed source)                                                                                                                                                                                   | nothing of the kind: only `Resize`, `GaussianBlur`, `JPEG`, …                                              | –                                   |
| Kornia 0.9.0 (`kornia.augmentation`, installed source)                                                                                                                                                                                       | nothing of the kind                                                                                        | –                                   |
| [Albumentations `Downscale`](https://albumentations.ai/explore/transform/Downscale/docs/)                                                                                                                                                    | OpenCV resize down then up; `interpolation_pair` defaults to nearest/nearest                               | not consistent; aliasing by default |
| MONAI `RandSimulateLowResolution` ([PR #6806](https://github.com/Project-MONAI/MONAI/pull/6806))                                                                                                                                             | MONAI `Resize` down then up with a random zoom                                                             | not consistent                      |
| nnU-Net `SimulateLowResolutionTransform` (e.g. the [Cerebras port](https://docs.cerebras.net/en/latest/wsc/port/_autosummary/cerebras.modelzoo.data.vision.segmentation.transforms.resample_transforms.SimulateLowResolutionTransform.html)) | spline-order down then up                                                                                  | not consistent                      |
| Least-squares spline resizing: [Muñoz Barrutia, Blu & Unser, IEEE TIP 10(9), 2001](https://bigwww.epfl.ch/publications/munoz0101.html); [Lee, Eden & Unser, IEEE TIP 7(5), 1998](https://bigwww.epfl.ch/publications/lee9801.html)           | optimal L2 (orthogonal) and oblique projections onto spline spaces; a resizing method, not an augmentation | this is the theory used here        |

The MONAI and nnU-Net default interpolation modes were not verified, so the
experiments name baselines by what they do, not by which library does it.

## Design (`src/lossymgaug/lowres.py`, formerly `src/lowres_aug.py`)

Per axis, `size` is the original side and `low = low_resolution_size(size, scale)`
is the low-resolution side: `size·scale` rounded half up, at least 1.

- **`U` (size×low)** is torchvision's upscaler. The output is literally
  `torchvision.transforms.v2.functional.resize` (default `antialias=True`,
  computed in float) of the low-resolution image.
- **`D = U⁺ = (UᵀU)⁻¹Uᵀ`** is the least-squares downscale: `Dx` is the
  low-resolution image whose upscaling is closest to `x`. It is built from
  `U`, which is obtained by calling `resize` on the identity basis in the
  working dtype and on the working device (exactly the `U` that is
  applied), followed by a float64 Cholesky solve of the Gram matrix.
- **`clip` (default `True`)** clamps `Dx` to the valid range: [0, 1] for
  floating dtypes (torchvision's convention), [0, max] for integer dtypes.
  With `clip=True` and no `value_range`, a floating input outside
  [−0.2, 1.2] (session 1: [−0.5, 1.5]; see §Session 2), or containing NaN,
  raises a `ValueError` that points to `value_range` and `clip=False`. An
  explicit `value_range` (session 2) sets the clip bounds instead and skips
  the range check. At scale 1, `clip` clamps the image itself.
- **The range guard is a heuristic.**
    - It rejects most normalised tensors: ImageNet statistics map [0, 1] to
      [−2.12, 2.64], and none of 224 px crops of the test photo evade it.
    - A low-contrast normalised image passes and is clamped silently. Values in
      [0.4, 0.6] normalise to [−0.37, 0.86]; there the output changes by up to
      0.277.
    - With mean = std = 0.5, crops of the photo evade it 14.3% of the time at
      16 px and 0% at 224 px (second review, probe not kept).
    - Inputs not in [0, 1] need `value_range` (session 2) or `clip=False`.
    - The figures in this list were measured at the session-1 slack of ±0.5.
      The slack is ±0.2 since session 2 (§Session 2, decisions and the
      clip-guard probe). It admits the overshoot an earlier `resize` leaves:
      on a 0→1 edge at most 0.074 for BICUBIC (the analytic maximum of |K| for
      a = −0.5) and 0.118 for LANCZOS; on real images upscaled in float to
      224 px, at most 0.132 (BICUBIC) and 0.229 (LANCZOS, 0.3% of images
      rejected).

Exact properties of floating outputs. They hold to float64 round-off, and in
float32 to at most 1.5e-6 (round trip) and 7.7e-7 (idempotency), measured at
224–1080 px and scales 0.25–0.99 on CPU and CUDA. They were up to 2.6e-4
before `D` was derived from the float32 `U`: torchvision's float32 upscale
weights differ from the float64 ones by up to 3.4e-5 at sizes that are not
powers of two, amplified by ‖D‖₂ up to 7.5.

Other outputs lose exactness to rounding: float16/bfloat16 idempotency
reaches 4.9e-4 and 3.9e-3, and uint8 at hard edges is up to 4.6 levels (round
trip) and 5 levels (idempotency).

- `D(output) = low` for any low-resolution image, so it holds with and
  without `clip`. This is consistency: the upscale loses nothing with respect
  to the small image.
- Applying the augmentation twice at the same scale gives the same result as
  applying it once, with or without `clip`.
- (Since 28/11/2026 both hold for the unclamped output only: with the default
  `clip_output`, `BICUBIC` outputs are clamped and both become approximate,
  §Output clamp.)
- With `clip=False`, `P = UD` is the orthogonal projector onto `range(U)`:
  symmetric, with `‖P‖₂ = 1`. The 2D operator is the Kronecker product of the
  per-axis ones, so it is the 2D orthogonal projector too.

How the spec maps to the design:

- "Lossless w.r.t. the smaller version" is read as pair consistency,
  `D(U y) = y`. Every injective `U` can be inverted by `U⁺`, so that alone
  would be vacuous. The pair condition is what conventional pipelines fail:
  the conventional output is also some `U y′`, but its own antialiased
  downscale does not return `y′` (33–38 dB).
- "Downscale as faithfully as possible": `D = U⁺` is the L2-optimal downscale
  for the chosen upscaler. The higher PSNR of the exact variant over every
  pipeline that ends in the same `U` is guaranteed by construction, so it is
  not evidence on its own. The measured gap is what quantifies it.
- "No artificial sharpness or detail": among the consistent projectors onto
  `range(U)`, the orthogonal one is the only one with norm 1.
  `experiments/probe_operators.py` measures `‖U(D′U)⁻¹D′‖₂` = 1.010–1.020
  for the oblique projector built on torchvision's antialiased downscale
  `D′`, against 1.000000 for ours. Norm 1 bounds total energy only, not
  energy per band. Per band, the results below show gains of at most 0.9999
  for every BILINEAR/BICUBIC variant. NEAREST_EXACT moves energy above the
  low-resolution Nyquist frequency (blocks); see below.
- "Realistic": the upscaler is torchvision's. `clip` makes the simulated
  small image a valid image.

Facts checked from the source before relying on them:

- PyTorch's raw `F.interpolate(mode="bicubic")` is Keys a = −0.75 with
  clamped borders.
- torchvision's tensor `resize(BICUBIC, antialias=True)` upscales with
  **a = −0.5** (Catmull-Rom, as PIL does), with PIL-style border truncation
  and weight renormalisation. This was matched to 1e-15 against an analytic
  model, and is the upscaler used here.
- BILINEAR is the triangle kernel and NEAREST_EXACT replicates by
  pixel-centre rounding.
- `NEAREST` (rounding down) is rejected, because it shifts content by up to
  half a low-resolution pixel.

Implementation notes:

- **Subnormal flush.** Entries of `D` decay exponentially away from its
  band. In float32, 23,772 of the 388,096 entries for 1024→379 BICUBIC
  underflow to subnormals, which made the multiply 9× slower (167.5 ms →
  18.8 ms, with identical results). Entries below 1e-20 of the maximum are
  now zeroed; about 80% of `D` is below that threshold.
- **Cache.** `D` is cached per `(size, low, mode, device, dtype, smoothing)`, 32 entries
  at most, and built outside inference mode.
- **Scope (session 1): images up to about 1–2k px per side.** Building `D`
  for a new low-resolution side was dense. On one thread, the second review
  measured 0.11–1.04 s per miss at 2048 px and 0.8–8.1 s at 4096 px, with a
  cache of up to 1.8 GiB per worker at 4096 px. Since session 2 large sides
  use a banded build and row-block storage (§Session 2, large images:
  0.15–0.7 s per build and 3.3 MiB per cache entry at 4096 px on 16
  threads). Random scales miss often; placing the transform after cropping
  or resizing to the training resolution remains the cheap option.
- **Other limits:**
    - Without `clip`, one NaN pixel turns its whole plane into NaN (`D` is
      dense); on sides stored as row blocks (session 2) it spreads over a
      wide band instead (27% of a 1000 × 50 plane at scale 0.95, in a
      reviewer's probe, not kept).
    - TF32 or fp16 autocast loosens the exactness to about 1e-3.
    - Channels-last layout and PIL `.info` are not preserved.

API:

- `SimulateLowResolution(scale, interpolation=BICUBIC, clip=True, *, downscale="least_squares", smoothing=0.0, value_range=None, clip_output=True)`,
  a `v2.Transform` (`value_range` since session 2, `clip_output` since
  28/11/2026). `scale` is a float or a
  `(min, max)` range, drawn uniformly in float64 from torch's global RNG, as
  every v2 transform does, or given per call (`t(x, scale=s)`, session 2).
- `simulate_low_resolution(inpt, scale, interpolation, clip, *, downscale, smoothing, value_range, clip_output)`,
  the functional.
- `resampling_operators(size, low, interpolation, *, smoothing)` returns
  `(D, U)`.
- `interpolation` selects among BICUBIC (default), BILINEAR and
  NEAREST_EXACT. `downscale="resize"` selects the conventional pipeline as a
  whole. `smoothing` is the ringing knob (§Options).

Behaviour:

- Images and videos (tensor, `tv_tensors.Image`, `tv_tensors.Video`, PIL
  `L`/`RGB`) are degraded. Masks, boxes and keypoints pass through.
- Inputs of shape `(..., C, H, W)` with any `C` are processed plane by plane.
- Floating outputs are not clamped (same as torchvision `resize`; until
  28/11/2026, now `clip_output=False`, §Output clamp). uint8 and
  uint16 outputs are rounded and clamped. The operation is differentiable.

## Results (`experiments/compare.py` → `results/compare.md`, `results/compare.json`, `results/crops.png`)

Test image: Grace Hopper (matplotlib sample data, 3×600×512), as RGB and as
greyscale. **This is a single image, so every comparison is provisional.**

Metrics:

- **PSNR** is measured against the original.
- **Consistency** is the PSNR of each method's own downscale of the output
  against its small image.
- **Idempotency** is the PSNR of T(T(x)) against T(x).
- **Gains** are the energy ratios output/original (Hann window, mean removed)
  in three square frequency bands relative to the low-resolution Nyquist
  frequency f: [0, f/2], [f/2, f] and above f.
- **Halo** is the share of pixels lying more than 2/255 outside the
  original's local [min, max] over a (2⌈1/s⌉+1)² window, on unclamped
  floats.
- **Edge overshoot** is the worst case, as a share of the edge height, over
  edge positions spanning a full low-resolution pixel. It is reported for a
  full-range 0→1 edge and a mid-tone 0.3→0.7 edge.

Default (LS + bicubic, clip) against the alternatives, RGB:

| scale | PSNR (dB): default / exact (clip off) / LS bilinear clip / conv. | gain [f/2, f]: default / conv. | gain > f: default / conv. | halo px: default / exact / LS bilinear clip / conv. | overshoot 0→1: default / exact / LS bilinear clip / conv. | overshoot 0.3→0.7: default / exact / LS bilinear clip / conv. |
| ----- | ---------------------------------------------------------------- | ------------------------------ | ------------------------- | --------------------------------------------------- | --------------------------------------------------------- | ------------------------------------------------------------- |
| 0.5   | 30.11 / 30.19 / 29.61 / 29.16                                    | 0.819 / 0.411                  | 0.231 / 0.066             | 0.74% / 0.94% / 0.29% / 0.20%                       | 6.3% / 11.1% / 0.0% / 7.6%                                | 11.1% / 11.1% / 11.1% / 7.6%                                  |
| 0.37  | 27.65 / 27.70 / 27.29 / 26.98                                    | 0.831 / 0.437                  | 0.154 / 0.045             | 0.70% / 1.00% / 0.29% / 0.24%                       | 6.5% / 15.6% / 0.0% / 7.3%                                | 15.6% / 15.6% / 16.4% / 7.3%                                  |
| 0.25  | 25.27 / 25.31 / 24.99 / 24.68                                    | 0.847 / 0.446                  | 0.126 / 0.039             | 0.98% / 1.30% / 0.31% / 0.31%                       | 6.3% / 14.8% / 0.0% / 7.0%                                | 14.8% / 14.8% / 16.5% / 7.0%                                  |
| 0.125 | 21.52 / 21.55 / 21.29 / 21.05                                    | 0.809 / 0.411                  | 0.105 / 0.031             | 1.51% / 2.09% / 0.28% / 0.60%                       | 6.6% / 14.7% / 0.0% / 7.6%                                | 14.7% / 14.7% / 17.0% / 7.6%                                  |

"conv." is antialiased bicubic down followed by bicubic up, which is the best
of the five conventional pipelines in PSNR at every scale, on both images.

- **Consistency and idempotency** are exact for every LS variant with
  `smoothing = 0` at every scale, against 33.3–38.5 dB and 35.6–40.7 dB for
  the conventional pipeline. The smoothing rows (§Options) are not exact.
- **PSNR:**
    - the default is +0.47 to +0.95 dB over the conventional pipeline (grey:
      +0.47 to +0.97);
    - clipping costs 0.03–0.08 dB against the exact variant;
    - LS bilinear clip is +0.24 to +0.45 dB over the conventional pipeline
      (grey: +0.25 to +0.51).
- **Detail the small image can represent** (gain in [f/2, f]):
    - the default keeps 0.81–0.85 and the exact variant 0.84–0.87;
    - the conventional pipeline keeps 0.41–0.45, because it blurs twice, once
      with the antialias filter and once with the interpolation;
    - gain in [0, f/2] is 0.988–0.997 for the default and 0.987–0.995 for the
      conventional pipeline.
- **No band amplified:** the largest gain in any band for any BILINEAR or
  BICUBIC LS variant is 0.9999 (RGB and grey).
- **Energy above f:**
    - the default carries 0.10–0.23 of the original's energy above f, the
      conventional pipeline 0.03–0.07;
    - both stay below the original. In ours this is spectral imaging from
      upscaling a sharper small image, not retained original detail.
- **Halos, the cost:**
    - the default has 2.5–3.7× the conventional pipeline's halo pixels (grey:
      2.9–4.8×), the exact variant 3.5–4.7× (grey: 3.8–5.5×);
    - on full-range edges `clip` brings overshoot down to 6.3–6.6%, below the
      conventional 7.0–7.6%;
    - **on mid-tone edges `clip` does nothing:** the default rings at
      11.1–15.6% against 7.0–7.6% for the conventional pipeline.
    - LS bilinear clip has a halo share near the conventional pipeline's
      (0.47–1.45×) and no overshoot on full-range edges, but 11.1–17.0% on
      mid-tone edges.
- **NEAREST_EXACT (pixelation):**
    - it never overshoots;
    - it carries 0.55–1.38× the original's energy above f (blocks are
      artificial high-frequency content);
    - it is 1.6–2.8 dB worse than the default (grey: 1.6–2.8).
- **Nearest ↓ nearest ↑** (the Albumentations default pair) is 5.9–9.4 dB
  worse than the default, with 1.10–2.04× the original's energy above f.
- **Greyscale and RGB** differ by at most 0.02 dB in PSNR and 0.21
  percentage points in halo share, for the default and the conventional
  pipeline.
- **Visual check:** `results/crops.png` (scale 0.25, clamped to [0, 1] for
  display, which hides undershoot): the LS variants are crisper than the
  conventional pipelines, with no visible halo at 3× zoom.
- **CPU time** (3×side×side float32, one thread, median ms; latest run in
  `compare.json`):

    | call                             | 224  | 512   | 1024  |
    | -------------------------------- | ---- | ----- | ----- |
    | ours, scale 0.37                 | 1.30 | 8.40  | 56.75 |
    | ours, random scale in (0.2, 0.6) | 2.17 | 14.72 | 79.12 |
    | resize pair                      | 1.26 | 6.20  | 25.10 |

    As a ratio to the resize pair:

    - fixed scale: 1.03 / 1.35 / 2.26× across the three sizes;
    - random scales, which add operator-cache misses: 1.72 / 2.37 / 3.15×.

    Only the latest run is recorded. Absolute times varied visibly with
    machine load between runs.

Side findings:

- At an exact factor of 2, LS + bilinear and LS + bicubic give the same
  exact projector away from the borders (1.8e-5 at 8 px in). The Keys
  (a = −0.5) generator sampled at the ±¼ and ±¾ phases equals
  1.1875·hat − 0.09375·(hat shifted ±1 low-resolution pixel).
- At integer factors, LS + nearest-exact equals area-average downscale
  followed by nearest-exact upscale.

## Trade-off (why ringing cannot simply be removed)

- **Elementary result:** if `D ≥ 0`, `U ≥ 0` and `DU = I`, then every fine
  pixel that coarse pixel i reads is written by coarse pixel i alone. A
  non-negative consistent pair therefore either reads isolated pixels
  (aliasing) or writes blocks (pixelation).
- **Any linear operator with a negative weight** that preserves constants
  overshoots on some 0/1 input.
- Smooth, alias-free and consistent therefore implies some overshoot at
  edges. The upscaler choice and `clip` only move it.

Further options. Option (a), Tikhonov smoothing, is implemented as
`smoothing` (§Options); the `value_range` alternative of (c) and a banded
form of (d) were implemented in session 2 (§Session 2); (b) and the
data-dependent bounds of (c) are not:

- (b) Non-linear de-ringing of the output, clamping it to the local range of
  the small image. This breaks exact consistency slightly.
- (c) Data-dependent clip bounds (each plane's own [min, max]). This is
  range-agnostic (safe after `Normalize`), but loses exact idempotency.
  Alternatively, an explicit `value_range` argument.
- (d) For large images: compute `D x = (UᵀU)⁻¹Uᵀx` with the adjoint of
  `resize` and a banded Cholesky solve. This is linear-time and needs no
  dense `D` and no cache.

## Verification

- `tests/test_lowres.py` (formerly `tests/test_lowres_aug.py`): 75 tests pass, including CUDA.
- `experiments/mutation_check.py` → `results/mutation_check.txt`: all 28
  mutants make a test fail.
    - The failures are assertions or `pytest.raises` that did not raise.
      "Cache cast inside inference mode" fails on the bug's own
      `RuntimeError`.
    - The second review checked the checker itself: a no-op mutant is
      reported as surviving, and an import-error mutant is not counted as
      caught.
    - The mutants:
        - Downscale: the standard antialiased downscale; the oblique consistent
          downscale; operators built from the a = −0.75 upscaler; the a = −0.75
          upscale; a flush threshold of 1e-3.
        - Output handling: a missing integer clamp; truncation instead of
          rounding; flooring the low-resolution side; ties rounded to even; half
          precision returned as float32.
        - Transform and clip: a fixed-seed scale draw; the cache cast inside
          inference mode; no range guard for `clip`; no NaN guard; the identity
          path ignoring `clip`; `clip` ignored; an integer clip bound of 1.
        - Precision: `D` derived from the float64 upscaler.
        - Options:
            - `smoothing` ignored;
            - an unnormalised smoothing weight;
            - second differences;
            - smoothing dropped on one axis;
            - `downscale="resize"` ignored;
            - smoothing allowed with `"resize"`;
            - the transform dropping `smoothing`;
            - the smoothing guard dropping `low > 1`;
            - smoothing skipped at low side 2;
            - the resize path skipping clip. These last three survived until
              review 3; the tests now exercise them.
        - One further mutant, removing an inner inference-mode wrapper, was
          equivalent (the outer wrapper covers it). The redundant wrapper was
          deleted.
- `experiments/probe_operators.py` → `results/probe_operators.txt`: the
  projector norms above, and the `smoothing` properties and calibration in
  §Options.

## Options: conventional pipeline and smoothing (added 27/11/2026, 04:28; corrected after review 3)

Decided by the maintainer:

- the upscaler stays selectable, BICUBIC (default) or BILINEAR (NEAREST_EXACT
  kept);
- the conventional pipeline is selectable as a whole;
- clipping stays on by default;
- a mid-tone ringing knob is implemented, defaulting to off.

**`downscale="resize"`** runs torchvision's antialiased `resize` down, the
optional clip, then the same upscale. It is tested to equal that pipeline
built by hand (1e-12), including a case where clipping bites. `smoothing`
cannot be combined with it (raises).

- It is computed in floating point. With uint8 input it therefore differs
  from torchvision's own uint8 resize pair by up to 2 levels on 26–30% of
  pixels (review 3).
- With NEAREST_EXACT, the downscale is point sampling, not an antialiased
  resize.

**`smoothing=κ`** (least-squares downscale only) uses the Tikhonov operator
`D_κ = (UᵀU + λΔᵀΔ)⁻¹Uᵀ`, where:

- `Δ` is the first difference on the low-resolution grid;
- `λ = κ·(vᵀUᵀUv)/(vᵀΔᵀΔv)`, with `v = (1, −1, 1, …)` the Nyquist pattern;
- κ is capped at 1e6: at 1e15 constants already drift by ~3e-2;
- the penalty applies only to axes that are reduced and longer than 1 pixel.
  An unreduced axis is passed through, as without smoothing, and
  `resampling_operators` agrees.

What `probe_operators.txt` verifies (sizes 200→74, 200→25, 64→32; κ = 0.5, 1,
4; both kernels):

- `U D_κ` is symmetric (≤ 2e-16) with eigenvalues in [−5e-16, 1.000000]: it
  never amplifies;
- `D_κ` preserves constants (≤ 2e-15);
- the small image's response to the Nyquist pattern is 0.906–0.988 of
  `1/(1 + κ)` at those sizes.

Over a wider grid (64–512 px, scales 0.0625–0.95, κ ≤ 4, both kernels), the
ratio depends on the low-resolution side:

| low side | ratio     | cases |
| -------- | --------- | ----- |
| ≥ 32     | 0.83–1.07 | 126   |
| 16–31    | 0.85–0.96 | 24    |
| 8–15     | 0.77–0.90 | 12    |
| 4–7      | 0.24–0.82 | 6     |

So "κ divides the Nyquist response by about `1 + κ`" holds for low sides of
16 pixels or more; below that the effect is stronger.

The exact least-squares downscale still recovers the small image from the
output (tested). What is lost for κ > 0:

- idempotency;
- `D_κ(output) = small` (the pair is no longer consistent).

Measured on the photo (`compare.json`, both images, four scales):

|              | consistency (dB) | idempotency (dB) |
| ------------ | ---------------- | ---------------- |
| κ = 0.5      | 33.4–38.7        | 35.4–40.7        |
| κ = 2        | 30.2–34.9        | 31.0–35.7        |
| conventional | 33.3–38.5        | 35.6–40.7        |

So κ = 2 is less consistent than the conventional pipeline.

§Trade-off says a consistent, smooth, alias-free scheme must overshoot on
some input. Giving up consistency is therefore what lets ringing on ideal
edges reach zero. That result says nothing about how far ringing can fall
while staying consistent, or about idempotency.

**First differences, not second** (`experiments/smoothing_sweep.py` →
`results/smoothing_sweep.md`; four scales, both kernels; second differences
swept up to κ = 64).

At κ = 1, second differences roughly reproduce the conventional bicubic
pipeline (BICUBIC):

- PSNR within −0.01 to +0.05 dB;
- similar detail, halo share and mid-tone overshoot (6.7–7.6% against
  7.0–7.6%);
- lower full-range overshoot (4.7–5.6% against 7.0–7.6%).

They never remove mid-tone ringing; it plateaus while PSNR keeps falling:

| kernel   | κ   | mid-tone overshoot | ΔPSNR (dB)     |
| -------- | --- | ------------------ | -------------- |
| BICUBIC  | 4   | 3.1–3.3%           | −1.1 to −1.9   |
| BICUBIC  | 16  | 3.05–3.06%         | −2.4 to −4.0   |
| BICUBIC  | 64  | 3.15–3.17%         | −3.8 to −6.1   |
| BILINEAR | 4   | 4.0–4.3%           | −0.10 to +0.59 |
| BILINEAR | 16  | 3.6–3.8%           | −1.3 to −1.9   |
| BILINEAR | 64  | 3.45–3.54%         | −2.6 to −3.6   |

First differences at κ = 2 reach 0.0–0.2% (BICUBIC, −1.1 to −2.0 dB) and
0.0–2.4% (BILINEAR, −0.02 to +0.78 dB).

The sweep's own first-order operator matches the shipped one to 1.7e-16.

**Dose-response, BICUBIC + clip** (one photo, provisional; differences against
the conventional bicubic pipeline over scales 0.5 / 0.37 / 0.25 / 0.125):

| κ           | ΔPSNR (dB)     | gain [f/2, f] (conv. 0.41–0.45) | halo px (conv. 0.20–0.60%) | overshoot 0→1 (conv. 7.0–7.6%) | overshoot 0.3→0.7 (conv. 7.0–7.6%) |
| ----------- | -------------- | ------------------------------- | -------------------------- | ------------------------------ | ---------------------------------- |
| 0 (default) | +0.47 to +0.95 | 0.81–0.85                       | 0.70–1.51%                 | 6.1–6.6%                       | 11.1–15.6%                         |
| 0.25        | +0.37 to +0.76 | 0.61–0.65                       | 0.28–0.73%                 | 5.8–6.4%                       | 9.1–11.5%                          |
| 0.5         | +0.16 to +0.35 | 0.47–0.51                       | 0.11–0.29%                 | 4.9–5.6%                       | 7.2–8.2%                           |
| 1           | −0.31 to −0.55 | 0.31–0.34                       | 0.01%                      | 3.5–4.0%                       | 3.7–4.5%                           |
| 2           | −1.09 to −1.96 | 0.16–0.18                       | 0.00%                      | 0.0–0.2%                       | 0.0–0.2%                           |

- **κ ≈ 0.5** has the conventional pipeline's mid-tone ringing (within 1
  point) but beats it at every scale on PSNR, retained detail, halo share and
  full-range overshoot.
- **κ ≈ 2** removes ringing on ideal edges, at 1.1–2.0 dB below the
  conventional pipeline.
- **BILINEAR, κ = 2**, against the conventional bilinear pipeline, which has
  0 overshoot (scales 0.5 / 0.37 / 0.25 / 0.125):

    |                    | 0.5            | 0.37           | 0.25           | 0.125          |
    | ------------------ | -------------- | -------------- | -------------- | -------------- |
    | ΔPSNR (dB)         | +0.78          | −0.02          | +0.11          | −0.02          |
    | detail             | 0.209 vs 0.138 | 0.176 vs 0.179 | 0.191 vs 0.178 | 0.162 vs 0.165 |
    | mid-tone overshoot | 2.4%           | 0.0%           | 0.3%           | 0.0%           |

    It matches the conventional bilinear pipeline at 0.37 and 0.125, and is
    sharper with a little ringing at 0.5 and 0.25.

(The 0→1 overshoot column comes from the sweep at 8 phases per low-resolution
pixel; `compare.md` uses 16, hence 6.1% here against 6.3% there at
scale 0.5.)

## Review 1 (fresh context, 27/11/2026)

| Finding                                                                                                                                                  | Outcome                                                                                                                                     |
| -------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| Operators cached under `inference_mode` broke later autograd                                                                                             | fixed; regression test seen red first                                                                                                       |
| 19–28× slower than resize at 512–1024 px; cache up to ~1.4 GB per worker                                                                                 | root cause was subnormals in `D` (9×); fixed by the flush, a resize-based upscale, both downscales first, and caching only `D` (32 entries) |
| LS small image out of range (BICUBIC, RGB photo: [−0.224, 1.222] at scale 0.5, [−0.212, 1.235] at 0.37; BILINEAR up to [−0.564, 1.506]), source of halos | `clip` added (default on) with a range guard; it removes the excess ringing only at saturated edges (see table)                             |
| Docstring overclaimed ("no detail added", "~10% overshoot")                                                                                              | corrected; per-band gain ≤ 1 claimed only as measured, for BILINEAR/BICUBIC                                                                 |
| Step overshoot swept only one original pixel                                                                                                             | now sweeps a full low-resolution pixel, plus a mid-tone edge                                                                                |
| Scale drawn in float32 could exceed the range                                                                                                            | float64 draw, clamped to the range                                                                                                          |
| Test helper rounded ties to even; several mutants survived                                                                                               | helper uses `low_resolution_size`; new tests for half precision, tie rounding, scale draws, a 1-pixel low-resolution side                   |
| Operators followed `set_default_device`                                                                                                                  | built on the CPU explicitly                                                                                                                 |
| Write-up ratios and ranges off                                                                                                                           | recomputed from `compare.json` in this revision                                                                                             |
| Channels-last layout not preserved; PIL `.info` dropped; TF32 loosens exactness to ~1e-3                                                                 | not fixed (minor), recorded here                                                                                                            |

## Review 2 (fresh context, 27/11/2026)

The second review verified all 80 cells of the results table and every range
in §Results against `compare.json`. Rerunning `compare.py` after the fixes
below left all 80 deterministic rows bit-identical.

| Finding                                                      | Outcome                                                                                                          |
| ------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------- |
| float32 round trip up to 2.6e-4 at 1000 px (not "≤ 1e-5")    | fixed: `D` is derived from the `U` actually applied; now ≤ 1.5e-6; regression test seen red first                |
| Range guard does not reliably catch normalised input         | documented as a heuristic, with numbers; `clip=False` required off [0, 1]; explicit range left as an open option |
| Exactness claims had no dtype scope                          | scoped to floating outputs; integer and half precision figures recorded                                          |
| Large images with random scales: build cost and cache memory | scope documented (≤ 1–2k px, place after crop/resize); linear-time banded solve left as open option (d)          |
| Timing ratio sentence matched no row                         | rewritten from the JSON, both rows                                                                               |
| Out-of-range envelope stated as if at one scale              | per-scale figures given                                                                                          |
| Mutation check said "by assertions"                          | 17 by assertions, 1 by the bug's own exception; checker docstring corrected                                      |
| Overshoot of a prior resize under-measured (0.073 / 0.112)   | worst case 0.074 / 0.118                                                                                         |
| NaN slipped past the guard and spreads over the plane        | `clip=True` raises on NaN; documented for `clip=False`                                                           |
| Identity path ignored `clip`                                 | clamps at scale 1 when `clip=True`                                                                               |
| Autocast fp16 deviates ~9e-4                                 | recorded with TF32                                                                                               |

## Session 2: package `lossymgaug` (27/11/2026, from 15:10)

### Decisions (maintainer, 27/11/2026)

- One package, `src/lossymgaug/`: `lowres.py` (the former `lowres_aug.py`,
  moved unchanged: 75 tests pass, 28/28 mutants caught after the move), plus
  a low-rank and a greyscale module.
- Clip guard: an explicit `value_range` (scalars or per-channel bounds:
  clamp to it, no guard), and the default float guard tightened from ±0.5 to
  ±0.1.
- Low-rank transform: per-channel by default; rank as an int or a fraction of
  `min(H, W)`, or an energy target; `layout` options; an option to keep one
  rank for all planes of an image; mean-centred by default (`centre=True`),
  plain `A_k` on opt-out.
- Greyscale transform: two classes mirroring torchvision's `Grayscale` and
  `RandomGrayscale`, with the CIFARGS linear-light luminance.
- Multi-image validation on ImageNette (`data/imagenette2-320.tgz`, from
  `https://bucket.ballarin.cc/data/imagenette/imagenette2-320.tgz`; md5
  `3df6f0d01a2c9592104656642f5e78a3`, torchvision's canonical value).

### Clip guard probe (`experiments/clip_guard_probe.py` → `results/clip_guard_probe.md`)

600 ImageNette val images, one random crop per image and size. No slack
separates normalised crops from valid ones at small sizes: with
mean = std = 0.5, a crop whose pixels are all ≥ 0.5 normalises into [0, 1]
itself.

| crop px | evade, ImageNet stats, slack 0.5 → 0.1 | evade, mean=std=0.5, slack 0.5 → 0.1 |
| ------- | -------------------------------------- | ------------------------------------ |
| 8       | 9.8% → 2.2%                            | 41.5% → 25.3%                        |
| 32      | 3.3% → 1.3%                            | 19.0% → 10.8%                        |
| 64      | 0.7% → 0.3%                            | 9.2% → 4.7%                          |
| 224     | 0.0% → 0.0%                            | 0.7% → 0.0%                          |

(The slack adopted later is 0.2: its column is in `results/clip_guard_probe.md`
and in §Review 4.) Valid crops after a float BICUBIC antialiased resize to
0.7× overshoot by at most 0.076: none is rejected at slack ≥ 0.1; slack 0.05 rejects 1.3–8.8% at
64–320 px.

### Banded `D` for large images (prototypes, CPU, 16 threads, BICUBIC)

- The Gram `UᵀU` has half-bandwidth 1 (BILINEAR) and 3 (BICUBIC). Rows of `D`
  fall below 1e-8 of their peak within about 33 low-resolution pixels at
  every scale (66 fine pixels at scale 0.5, 262 at 0.125; 2048 px).
- Exact banded solve at apply time (option (d)): 5e-7 from dense in float32,
  6e-8 in float64, but no faster than the dense matmul below 4096 px (2048 px:
  78 vs 48 ms per axis; 4096 px: 332-387 vs 387 ms). Rejected as the apply
  path.
- The flushed `D` stored as row blocks over fine-pixel windows, one gather and
  one batched matmul per axis: 2048 px 53.6 → 24-28 ms, 4096 px 326 → 118 ms
  at scale 0.5; 1.0-1.5× at scale 0.25; 1.4× slower at 224 px. Build per
  cache miss at 4096 px: 745 ms now; block Cholesky 16 ms plus block solve
  230 ms plus a Gram that can be formed in banded form.

### Low-rank: existing work (survey, 27/11/2026)

No rank-k SVD augmentation in torchvision 0.30 (installed source checked),
kornia, albumentations(X), imgaug, timm, MONAI, AugLy, keras, `tf.image`,
DALI or ImageNet-C's corruptions (source-checked by the survey agent).
Precedents: [Jere et al. 2020](https://arxiv.org/abs/2012.03516) (per
channel, fixed k), [ME-Net, ICML 2019](https://arxiv.org/abs/1905.11971)
(H×3W concatenation, 0.8·h singular values kept, output clipped), [Chen et
al., ICML 2025](https://arxiv.org/abs/2507.11161) (fixed q, randomised SVD).
None draws k at random per call. Survey probe on 32 crops
(`experiments/svd_lowrank_probe.py`, provisional): ranks for 90 / 99 / 99.9%
of Σσ² are 1 / 12 / 44 uncentred and 6 / 30 / 71 centred (median of 224);
3.1-5.7% of pixels leave [0, 1] before clipping.

### Greyscale: `src/lossymgaug/grayscale.py` (done 27/11/2026, 15:18)

- API, mirroring torchvision: `LuminanceGrayscale(num_output_channels=1)`,
  `RandomLuminanceGrayscale(p=0.1)` (keeps each input's channel count, and
  converts on the same `torch.rand(1) < p` draw as `RandomGrayscale`, so
  under one seed both convert the same calls), and the functional
  `rgb_to_luminance_grayscale`. Inputs: `(..., 1 or 3, H, W)` tensors
  (floating, uint8, uint16), `Image`, `Video`, PIL `L`/`RGB`; masks, boxes
  and keypoints pass through. Single-channel inputs are copied unchanged.
- The conversion is CIFARGS's: sRGB decode, Y = 0.2126 R + 0.7152 G +
  0.0722 B, sRGB encode. Integer images: float64 on the decoded levels,
  rounded half to even. Floating images: own precision (half → float32),
  unrounded, differentiable; the range guard (slack 0.1, shared with the
  low-resolution clip guard) raises on normalised input, and values within
  the slack are clamped to [0, 1].
- `experiments/grayscale_vs_cifargs.py` → `results/grayscale_vs_cifargs.txt`:
  all 16,777,216 uint8 RGB triples equal `grey.luminance` from the CIFARGS
  builder (0 mismatches; decoded levels within 1.1e-16). The same check
  against `grey.luma709` (a known-wrong formula) finds 62,861 mismatches in
  65,536 random triples, so it separates. CUDA equals CPU on all 2²⁴
  triples; float32 CPU vs CUDA within 2.4e-7.
- For contrast: torchvision's `Grayscale` uses BT.601 weights on the
  encoded values and truncates 8-bit results (`.to(uint8)` after a float
  multiply), checked in its 0.30 source.
- `torch.clamp` passes zero gradient at exactly its bounds, so pure black
  and pure white get gradient 0; everywhere else the gradient is finite and
  positive (test). A `clamp_min` that kept the encoder's power branch off
  y = 0 was redundant (the clamps before it already block that gradient):
  its removal was a mutant no test could catch, so it was deleted.
- Tests: `tests/test_grayscale.py`, 31. Mutants: 10 in `grayscale.py` and 2
  in `_common.py`, all caught (`results/mutation_check_grayscale.txt`).

### `value_range` and the tightened guard (done 27/11/2026, 15:26)

- `simulate_low_resolution(..., value_range=None)` and
  `SimulateLowResolution(..., value_range=None)`. `(low, high)`, each a
  number or a per-channel sequence (or tensor), in the input's own units;
  `clip` then clamps the small image to it (per channel as `(C, 1, 1)`
  bounds) and the range guard is skipped. NaN still raises with `clip`.
  Rejected: `value_range` with `clip=False`, `low >= high`, non-finite
  bounds, mismatched channel counts (at construction, and against the
  image's channels at call time).
- Without `value_range`, the float guard is `_common.check_unit_range` with
  slack 0.1 (was 0.5), shared with the greyscale transform.
  `test_clip_also_clamps_at_scale_one` used inputs in [−0.2, 1.2]; its
  input is now [−0.08, 1.08], still clamping on both sides.
- **Open tension:** torchvision 0.30 runs `LANCZOS` on float tensors, and
  an upscaled 0→1 edge overshoots by 0.111 (0.118 worst case, §Design). A
  float image resized that way before this transform is now rejected
  unless `value_range` or `clip=False` is passed; at slack 0.5 it was
  admitted. Put to the maintainer.
- Tests: 119 pass. Mutation check: 48/48 caught over all three modules
  (`results/mutation_check.txt`), including `value_range` ignored, bounds on
  the wrong axis, `value_range` without `clip`, the guard kept with
  `value_range`, the transform dropping it, the channel-count check
  skipped, NaN allowed with `value_range`, and the slack back at 0.5.

### Large images: banded build and row-block storage of `D` (done 27/11/2026, 15:56)

`experiments/large_images.py` → `results/large_images.md` (BICUBIC, float32,
one axis of a (3, side, side) image, median of 7; CPU timings on this laptop
vary by up to ±30% between runs, the ratios less).

- **Build** (`_build_operators`): above `low · size = 2¹⁹` the Gram `UᵀU` is
  formed from its non-zero diagonals (half-bandwidth 1 for BILINEAR, 3 for
  BICUBIC, plus 1 with smoothing), the smoothing penalty `ΔᵀΔ` is written
  down directly (it was `diff.T @ diff`, an `O(low³)` product), and `D` is
  solved by a block-tridiagonal Cholesky (blocks of 64). Below that limit
  the dense Gram and dense Cholesky solve are kept: the banded solve's
  Python-level steps made builds about 2× slower at 224 px (0.24 → 0.47 ms
  at 224 → 56), which matters because random scales rarely hit the cache.
  Measured: 2048-4096 px 1.2-2.7× faster (4096 at 0.95: 1574 → 667 ms);
  ≤ 1024 px at parity within noise (0.8-1.5×). The new `D` equals the
  previous one to ≤ 1.1e-15 (float64).
- **Storage and apply** (`_blocked`, `_apply_down`): the flushed `D` is
  stored as blocks of 128 rows over the window of input pixels they read,
  applied by one gather and one batched matmul, when the blocks hold at
  most a fraction of the dense entries: 0.5 on CPU, 0.15 on other devices
  (dense GPU matmul is relatively cheaper: blocks lose at fill ≥ 0.2 on
  CUDA up to 2048 px). Where chosen: CPU 1.3-6.9× faster (4096 at 0.5:
  801 → 147 ms; 1024 at 0.95: 16.8 → 5.2 ms), CUDA 1.2-4.2×; cache entries
  at 4096 px 16-61 MiB → 3.3 MiB. Blocks agree with dense `D` to 1.1e-15
  (float64) and 3.6e-7 (float32), all three upscalers, with and without
  smoothing.
- Rejected: the exact apply-time banded solve (no `D` at all, option (d)):
  no faster than the dense matmul below 4096 px on CPU, launch-bound on GPU.
  Not done: a build linear in the side (the dense `U`, its Gram and the
  dense right-hand side `Uᵀ` keep it `O(low · size)` in memory and time).
- CUDA vs CPU differs by 6.35e-6 at 2048 px in float32, dense or blocked
  (device rounding of torchvision's float32 weights); the CUDA tests allow
  1e-5.
- Tests: 139 pass; new rows `banded` (1100 → 700) and
  `banded-partial-block` (900 → 899) in the smoothing-formula test, a
  banded exact-pseudo-inverse test, a row-block equality test at
  1000 × 990 (asserting the blocks engage), and a CUDA row-block test.
  Mutation check: 59/59 caught (`results/mutation_check.txt`), including
  blocks never used (on CPU and on CUDA), the window start unclamped at the
  border, padding rows kept, the width axis applied as height, the Gram
  missing a diagonal or its lower half, the banded solve skipping its Schur
  update or either substitution's coupling, and the penalty with fixed ends
  or without couplings. Forcing the dense build everywhere is an equivalent
  mutant (same `D`, slower), so it is not in the list.

### Low-rank: `src/lossymgaug/lowrank.py` (done 27/11/2026, 16:39)

- API: `LowRankApproximation(rank=None, *, energy=None, layout="channel",
centre=True, shared_rank=False, clip=True, value_range=None)` and the
  functional `low_rank_approximation`. `rank`: an int (absolute), a float
  in (0, 1] (fraction of `min(H, W)`, rounded half up, at least 1), or a
  `(min, max)` range of two ints (drawn inclusive) or two floats; `energy`
  (instead of `rank`): the fraction of the squared singular values to keep,
  fixed or a range. Layouts: `channel` (one SVD per plane), `joint` (one per
  image, channels side by side, H × C·W, as ME-Net), `luma` (BT.601 luma
  only; with Cb and Cr unchanged the output is the input plus the luma's
  error on every channel, verified to 4.4e-16). `shared_rank`: with
  `energy` and the channel layout, one rank per image from the pooled
  energy of its planes.
- **Centring (decision revised, 27/11/2026):** the agreed scalar-mean
  centring is not idempotent (reapplying moved the output by up to 1.7e-2
  on 40 × 30 noise, k = 5: the rank-k part of the centred plane keeps a mean
  of 5.9e-3). On that finding the maintainer chose double centring
  (row + column means, grand mean added back): idempotent (2.4e-15 per
  channel, 1.2e-15 joint), symmetric under transposing (3.5e-14), output
  rank ≤ k + 2. `centre=False` gives the plain `A_k`.
- Exact `torch.linalg.svd`, one per matrix for both rank and energy modes.
  Timing (`experiments/lowrank_timing.py` → `results/lowrank_timing.md`,
  float32 3 × 224 × 224, laptop): CPU 13 ms (channel), 8 ms (joint), 4.5 ms
  (luma), against 0.27 ms for a resize round trip; CUDA 9-26 ms, no faster.
  float32 CUDA vs CPU within 1.9e-5. NaN raises (the SVD would spread it).
- Tests: `tests/test_lowrank.py`: each plane equals numpy's truncated SVD
  (plain and double-centred) with the Eckart-Young error; joint and luma
  layouts against independent numpy constructions; idempotency for every
  layout, centred or not; fractions rounded half up; the energy rank the
  smallest reaching the target; pooled shared ranks; clip never increasing
  the error; full rank returning the input; integer, PIL and video inputs;
  draws per call; CUDA; invalid arguments.

### Per-call parameters (done 27/11/2026, 16:39)

Every randomly drawn parameter can be given per call instead
(`_common.GivenParamsTransform`): `SimulateLowResolution(...)(*inputs,
scale=s)`, `LowRankApproximation(...)(*inputs, rank=k)` or `energy=η`,
`RandomLuminanceGrayscale(...)(*inputs, apply=True/False)`. A given value
draws nothing (the global RNG state is unchanged, tested); masks, boxes
and pytrees go through torchvision's own `forward`, which the override only
wraps (it sets the given values in a context variable read by
`make_params`). Values are validated where they are used (the
functionals); unknown keywords raise `TypeError`.

### Verification after session 2 (27/11/2026, 16:39)

- 181 tests pass (CPU and CUDA). `ruff check` clean.
- `experiments/mutation_check.py`: 80/80 caught in one full run
  (`results/mutation_check.txt`): 36 in `lowres.py`, 11 in `grayscale.py`,
  15 in `_common.py`, 18 in `lowrank.py`. The clip, `value_range`, dtype
  and rounding helpers moved from `lowres.py` to `_common.py` (shared with
  `lowrank.py`); their mutants moved with them.

### ImageNette validation, first attempt (27/11/2026, 16:50): stopped at κ*_edge

The train phase (500 images) finished; the run then stopped: "BILINEAR at
0.5: overshoot does not cross the conventional level in [0, 4]". Cause, a
premise of the design rather than a bug in the metric:

| mid-tone overshoot (%)     | conventional | LS κ=0      | κ=1       | κ=4  |
| -------------------------- | ------------ | ----------- | --------- | ---- |
| BICUBIC, scales 0.5-0.125  | 6.97-7.59    | 11.11-15.64 | 3.69-4.53 | 0.00 |
| BILINEAR, scales 0.5-0.125 | 0.00         | 11.11-17.03 | 4.68-5.94 | 0.00 |

- Antialiased bilinear down and bilinear up have non-negative kernels, so
  the conventional BILINEAR pipeline never overshoots: "ringing like the
  conventional pipeline" means no ringing, which the smoothed downscale
  reaches by κ = 4. The bisection's guard rejected an overshoot that reaches
  the target exactly at the bracket's end. Fix: match at "overshoot ≤
  conventional + 1e-4 of the step height", accepting the bracket's end
  (image-free criterion; no image data involved).
- The halo share (train means) is not monotone in κ: BICUBIC at 0.5 falls
  0.896% (κ=0) → 0.012% (κ=2) and rises to 0.150% (κ=4); BILINEAR at 0.125
  0.555% (κ=0) → 0.007% (κ=1.5, its minimum) → 0.210% (κ=4). At large κ the blur moves values
  beyond the original's local [min, max] window, so the metric also counts
  over-smoothing, not only ringing. κ*_halo takes the first crossing of the
  conventional level, which is on the ringing side.

## Review 4 (fresh context, 27/11/2026) and follow-ups (logged 17:11)

Scope: every file touched in session 2, judged whole (no git). Outcomes:

| Finding                                                                                                                                     | Outcome                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| ------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Blocker: κ*_edge cannot exist for BILINEAR (conventional overshoot 0)                                                                       | fixed: "rings like the conventional pipeline" = overshoot ≤ conventional + 1e-4 of the step; for BILINEAR the smallest κ without ringing; computed first, before any image                                                                                                                                                                                                                                                                                                                        |
| Blocker: κ*_halo for BILINEAR rests on a few pixels per image, non-monotone curve                                                           | fixed: κ*_halo for BICUBIC only; first crossing (ringing side) documented                                                                                                                                                                                                                                                                                                                                                                                                                         |
| Resume with another worker count double-counts; shards carry no configuration                                                               | fixed: done images read from every shard of the phase; duplicates refused; each phase records its configuration and refuses shards made with another (old train shards deleted and recomputed)                                                                                                                                                                                                                                                                                                    |
| Guard comment and NOTES: "admits the overshoot of an earlier resize" held for downscales only                                               | fixed: probe extended with float upscales of real images (BICUBIC ≤ 0.132; LANCZOS ≤ 0.229, 7-14% rejected at 0.1); put to the maintainer, who set the slack to **0.2** (BICUBIC 0%, LANCZOS ≤ 0.3% rejected; synthetic saturated detail, up to 0.27 in the reviewer's probes, not kept, still raises). Normalised crops accepted at 0.2 (re-measured): ImageNet statistics 4.3 / 3.0 / 1.8% at 8 / 16 / 32 px, 0% from 128 px; mean = std = 0.5 27.8 / 21.2 / 12.2 / 5.5% at 8 / 16 / 32 / 64 px |
| NOTES present-tense statements stale (guard ±0.5, `clip=False` required, dense scope, API without `value_range`, (c)/(d) "not implemented") | fixed, with session qualifiers                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `LowRankApproximation` forwarding of `shared_rank` / `value_range` untested                                                                 | fixed: test (asserting that both options change the result) and two mutants                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `bounded` assertion in the low-rank clip test passes with wrong bounds                                                                      | fixed: equality with the clamp of the unclipped output, clamping shown to bite                                                                                                                                                                                                                                                                                                                                                                                                                    |
| Note: docstring build time 0.15-0.55 s at 4096 px vs 148-667 ms measured                                                                    | fixed: 0.15-0.7 s                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| Note: NaN spread is size-dependent with row blocks                                                                                          | fixed in the docstring and NOTES (27% of a 1000 × 50 plane at 0.95, in the reviewer's probe, not kept)                                                                                                                                                                                                                                                                                                                                                                                            |
| Note: scalar-low/per-channel-high and tensor bounds never run                                                                               | fixed: test of both spellings and two mutants (the tensor row first failed because `torch.tensor` defaults to float32: test corrected, implementation right)                                                                                                                                                                                                                                                                                                                                      |
| Note: κ*_edge ran after the costly phase                                                                                                    | fixed: first                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| Note: `--val-limit` took one class; reporting phase never run                                                                               | fixed: seeded random subset; smoke run on 28 images completed (self-check 0, tables written)                                                                                                                                                                                                                                                                                                                                                                                                      |
| Note: dead `STANDARD_DOWN` / `LS_DOWN` constants                                                                                            | removed                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| Note: numpy missing from the dev extras                                                                                                     | added                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| Note: `p` rejects numpy scalars                                                                                                             | fixed: any `numbers.Real`                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| Note: `shared_rank` is a no-op outside energy with the channel layout                                                                       | reported: documented in the docstrings, kept                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| Note: "CUDA equals CPU on all 2²⁴ triples" not reproducible                                                                                 | fixed: `grayscale_vs_cifargs.py` checks CUDA too when present                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| Note: clip-guard probe reimplements the guard                                                                                               | kept: it sweeps the slack, which the shared guard fixes                                                                                                                                                                                                                                                                                                                                                                                                                                           |

Pyright (project venv): 7 errors fixed (a possibly unbound name, two
unnarrowed optionals, a loose return type, `_BlockedDown.index` shadowing
`tuple.index`, renamed `columns`) or annotated as stub artefacts
(`tv_tensors.wrap`'s keyword-only `like`; `torch.linalg.LinAlgError`,
documented but not in `__all__`). Now 0 errors.

Further decisions (maintainer, 27/11/2026): range-guard slack **0.2**;
the greyscale transforms get `check_range=True` (False clamps float input to
[0, 1] silently instead of raising).

Side notes raised during the work:

- With `clip=True` (the low-rank default, chosen for consistency with the
  low-resolution transform), the low-rank transform is not idempotent:
  on the test photo reapplying moves the output by up to 0.040-0.068 (RMS
  0.0015-0.0051) at k = 60-5, where clipping changed 1.3-5.5% of the pixels;
  with `clip=False` reapplying moves it by at most 6.9e-15. Double centring
  was chosen for idempotency, which therefore holds without `clip` only.

## ImageNette validation (27/11/2026, 18:08)

`experiments/imagenette_validation.py` → `results/imagenette_validation.md`
and `.json` (per-image records in `results/imagenette/`). 3,925 val images
(all), centre 320 × 320, float64; κ*_halo selected on 500 seeded train
images (no overlap with val); κ*_edge selected on synthetic edges (no
images). Nothing reported here was selected on val. "Conventional" =
antialiased resize down and up with the same kernel, unclipped
(`compare.py`), as in every earlier table; ours runs with `clip=True` (the
default), which costs it 0.03-0.08 dB (§Results), so the asymmetry
favours the conventional pipeline. ΔPSNR is per image against it, with a
paired percentile bootstrap over images (95%); conventional against itself
gives exactly 0, which holds by construction, and the pairing was checked
by an independent recomputation from the shards (review 5).

**BICUBIC.** Matched mid-tone ringing (κ*_edge: the smallest κ whose
overshoot is at most the conventional one plus 1e-4 of the step height,
i.e. 0.01 points, which is where every κ*_edge lands) beats the
conventional pipeline at every scale:

| scale | κ*_edge | ΔPSNR dB [95% CI]       | wins  | ΔPSNR p05 | overshoot vs conv. | halo px vs conv. | gain [f/2, f] vs conv. |
| ----- | ------- | ----------------------- | ----- | --------- | ------------------ | ---------------- | ---------------------- |
| 0.5   | 0.470   | +0.392 [+0.387, +0.398] | 98.4% | +0.247    | 7.59 / 7.58%       | 0.206 / 0.247%   | 0.507 / 0.411          |
| 0.37  | 0.586   | +0.085 [+0.079, +0.091] | 95.6% | +0.020    | 7.28 / 7.27%       | 0.137 / 0.291%   | 0.455 / 0.426          |
| 0.25  | 0.532   | +0.132 [+0.129, +0.135] | 99.4% | +0.072    | 6.98 / 6.97%       | 0.241 / 0.419%   | 0.463 / 0.408          |
| 0.125 | 0.506   | +0.110 [+0.108, +0.111] | 99.9% | +0.053    | 7.60 / 7.59%       | 0.405 / 0.708%   | 0.452 / 0.390          |

The per-image tails are heavy, and the mean of per-image dB weights every
image's log-MSE ratio equally, however small its error. Pooling the MSE over
all images instead (the ΔPSNR of the mean MSE) keeps every gain:

| scale | images losing (of 3,925) | worst ΔPSNR | p01   | losses below -0.5 dB | their median conventional PSNR | pooled-MSE ΔPSNR |
| ----- | ------------------------ | ----------- | ----- | -------------------- | ------------------------------ | ---------------- |
| 0.5   | 61                       | -1.40       | -0.22 | 24                   | 47.4 dB                        | +0.358           |
| 0.37  | 173                      | -3.03       | -0.61 | 49                   | 41.3 dB                        | +0.105           |
| 0.25  | 22                       | -2.74       | +0.04 | 7                    | 41.0 dB                        | +0.121           |
| 0.125 | 4                        | -0.05       | +0.03 | 0                    | –                              | +0.100           |

The large losses fall on near-flat images that the conventional pipeline
already reconstructs at 39-47 dB (median over all images: 21-28 dB),
mostly two classes (at 0.37, 26 of the 49 are n03000684 and 19 are
n02979186, per review 5).

- One κ for every scale: κ = 0.6 (the grid value at or above every
  κ*_edge, so its overshoot is below the conventional one at every scale:
  6.43-7.13% against 6.97-7.59%) gives +0.135 / +0.065 / +0.060 / +0.038 dB
  at 0.5 / 0.37 / 0.25 / 0.125 (pooled-MSE: +0.180 / +0.091 / +0.066 /
  +0.040), intervals above 0, wins 94-97%, but a heavier tail than
  κ*_edge: 242 / 221 / 134 / 226 images lose, 5th percentile -0.098 /
  -0.016 / +0.015 / -0.002 dB, 1st percentile -1.18 / -0.70 / -0.15 /
  -0.04 dB, worst image -2.41 / -3.14 / -3.42 / -0.58 dB.
- The window is narrow: κ = 0.7 already loses at every scale (-0.039 to
  -0.079 dB, wins 10-67%); κ = 0.5 (the one-photo pick) gains +0.114 to
  +0.333 dB but rings slightly more than the conventional pipeline at three
  scales (8.25 vs 7.27% at 0.37, 7.24 vs 6.97% at 0.25, 7.66 vs 7.59% at
  0.125; 7.40 vs 7.58% at 0.5). Those overshoots are computed on
  synthetic edges and were already in the one-photo section (7.2-8.2% vs
  7.0-7.6%); what ImageNette newly establishes is the PSNR side: +0.114 to
  +0.333 dB on 3,925 images, against +0.16 to +0.35 dB on the one photo.
- Matched halo share instead (κ*_halo = 0.419 / 0.316 / 0.315 / 0.250,
  chosen on train): +0.494 / +0.465 / +0.351 / +0.284 dB, wins 99.3-100%,
  the val halo share matched on held-out images (0.241 / 0.291 / 0.411 /
  0.703% against 0.247 / 0.291 / 0.419 / 0.708%), but mid-tone edge
  overshoot 7.93-10.55% against 6.97-7.59%. Which κ "rings like the
  conventional pipeline" depends on the ringing measure: by synthetic
  mid-tone edges κ ≈ 0.5-0.6 and +0.085 to +0.392 dB (κ*_edge), +0.038 to
  +0.135 dB (κ = 0.6); by the share of halo pixels on photos κ ≈ 0.25-0.42
  and +0.28 to +0.49 dB.
- Dose-response is monotone in κ for PSNR and for overshoot; κ = 0 gives
  +0.37 to +1.05 dB at 11.1-15.6% overshoot, κ = 2 -0.91 to -1.96 dB at
  0.00-0.21%.

**BILINEAR.** The conventional bilinear pipeline never overshoots (its
kernels are non-negative), so matched ringing means no ringing:
κ*_edge = 2.904 / 2.005 / 2.091 / 1.862 gives +0.020 / -0.034 / +0.020 /
+0.027 dB (intervals exclude 0 but are within ±0.035 dB; at 0.37 the loss
is consistent, 98.0% of images lose by up to 0.18 dB, while at the other
scales ≥ 99.9% win by under 0.03 dB; pooled-MSE +0.015 / -0.028 / +0.016 /
+0.024 dB): **no practical PSNR gain at zero ringing.** The gains of the least-squares downscale with
BILINEAR (κ = 0: +1.03 to +2.99 dB) come with 11.1-17.0% overshoot, and
fall to +0.22 to +1.24 dB at κ = 1.5 (1.6-4.1% overshoot). The conventional
BILINEAR pipeline itself is 0.8-2.2 dB below the conventional BICUBIC one
(e.g. 27.06 vs 29.21 dB at 0.5).

Verdict on the question "can a specific κ improve PSNR at the conventional
pipeline's ringing?": **yes for BICUBIC** (κ*_edge per scale, +0.09 to
+0.39 dB as a mean of per-image dB and +0.10 to +0.36 dB pooled, winning on
95.6-99.9% of images, with losses of up to 3 dB on a few near-flat images;
a single κ = 0.6, +0.04 to +0.14 dB (pooled +0.04 to +0.18) with ringing
below the conventional pipeline's at every scale, and a heavier tail);
**no for BILINEAR**, where the conventional pipeline does not ring and the
least-squares downscale only matches it (within ±0.035 dB) without
ringing.

Run notes: the first full attempt stopped at κ*_edge (§ImageNette
validation, first attempt); the fixed run took 57 minutes on 14 worker
processes for val (about 12 s per image per worker, against about 2 s in a
one-image calibration on an otherwise idle machine, not kept, which had
15 variants per cell instead of 17 for BICUBIC and 16 for BILINEAR).

## Review 5 (fresh context, 27/11/2026): the validation write-up

All 132 cells were recomputed from the val shards (maximum difference 0
against the JSON), the bootstrap re-run with another seed, κ*_halo
recomputed from the train shards, and train/val overlap checked (none).
Outcomes:

| Finding                                                                                                            | Outcome                                                                                                                                 |
| ------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------- |
| Conventional overshoot range 6.97-7.58% (7.59% at 0.125)                                                           | fixed                                                                                                                                   |
| κ*_edge defined as "at most the conventional overshoot", but every κ*_edge sits 0.01 points above (tolerance 1e-4) | fixed: tolerance stated                                                                                                                 |
| "The one-photo claim holds only approximately" credited ImageNette with a synthetic-edge result                    | fixed: reworded; ImageNette establishes the PSNR side                                                                                   |
| Heavy per-image tails not mentioned; "96-100%" really 95.6-99.9%                                                   | fixed: tail table, pooled-MSE ΔPSNR (every BICUBIC gain stays positive), verdict reworded; tails recomputed independently and identical |
| κ = 0.6 tail understated ("slightly")                                                                              | fixed: counts and percentiles quoted                                                                                                    |
| "+0.04 to +0.39 dB" mixed κ*_edge and κ = 0.6                                                                      | fixed                                                                                                                                   |
| BILINEAR "ties" hides a consistent loss at 0.37 (98% of images)                                                    | fixed: stated with pooled values                                                                                                        |
| Ours clipped, conventional not: unstated                                                                           | fixed: stated, with its direction (favours the conventional pipeline)                                                                   |
| Self-check holds by construction                                                                                   | fixed: said so, with the independent pairing check                                                                                      |
| "17 variants"; "2.1 s calibrated" unsourced                                                                        | fixed: 17 / 16; calibration described as not kept                                                                                       |
| BILINEAR 0.125 halo minimum at κ = 1.5, not 1                                                                      | fixed                                                                                                                                   |
| Slack 0.2 evasion never measured                                                                                   | fixed: probe re-run with a 0.2 column (other columns identical)                                                                         |
| 0.27 and 27% figures unsourced                                                                                     | fixed: labelled as reviewer probes, not kept                                                                                            |

### Final verification of session 2 (27/11/2026, 18:20)

On the final tree: 185 tests pass (CPU and CUDA); `ruff check` and
`pyright src/lossymgaug` clean; `experiments/mutation_check.py` 88/88
caught in one full run (`results/mutation_check.txt`): 36 in `lowres.py`,
14 in `grayscale.py`, 18 in `_common.py`, 20 in `lowrank.py`;
`experiments/grayscale_vs_cifargs.py` 0 mismatches on all 2²⁴ triples on
CPU and on CUDA.

Next experiment (suggested): the downstream effect, since PSNR is not the
goal of an augmentation. Train one classifier on ImageNette with
`SimulateLowResolution` at κ = 0, κ = 0.6 and the conventional pipeline
(`downscale="resize"`), same scale range and seeds, and compare clean and
low-resolution test accuracy.

## Packaging (27/11/2026, 18:53)

Into this repository, following the conventions of `jrmt`: flat
`lossymgaug/` package with `py.typed`; hatchling + hatch-vcs (version file
`lossymgaug/_version.py`, generated and gitignored; `__version__` falls back
to `0.0.0.dev0`); Python ≥ 3.10, torch ≥ 2.6, torchvision ≥ 0.21 (the v2
`make_params` / `transform` hooks the transforms override are public from
0.21.0; 0.20.1 still calls `_get_params` / `_transform`, so the overrides
would be ignored there); `build.yml` builds a wheel on every push to `main`
and uploads it to Gemfury, `pypipublish.yml` publishes `v*` tags to PyPI;
`.pre-commit-config.yaml`, `AGENTS.md` (`CLAUDE.md` a symlink to it) and
`PROJECT.md` as in `jrmt`.

Changes against the trial, besides paths:

- `lowrank.py`: the two type-narrowing `assert`s became explicit
  `ValueError`s (the project runs under `python -O`). Behaviour is
  unchanged: every caller checks for exactly one of `rank` / `energy`
  before those lines (traced by review 6).
- `build.yml` (also in `jrmt`): the Fury upload now uses
  `curl --fail-with-body` and a quoted URL; without it a rejected upload
  left the job green.
- `experiments/grayscale_vs_cifargs.py` takes the CIFARGS `grey.py` as an
  argument (or `CIFARGS_GREY`) and records it by SHA-256 instead of a local
  path; JSON results end with a newline, as pre-commit leaves them.
- `pytest` has the repo root on `pythonpath`; the mutation harness overrides
  it with its own copy (20/20 low-rank mutants still caught after the
  change, so the harness imports the mutated copy).

Verification in the repository: 185 tests pass; ruff (all but the generated
`_version.py`) and pyright clean; `pre-commit run --all-files` clean; the
mutation check 88/88 caught (`results/mutation_check.txt`); the wheel
`lossymgaug-0.1.dev2+g2b4d9930f…` holds the five modules, `py.typed` and
`_version.py`, with the declared requirements; the README example runs on a
PIL image; the exhaustive greyscale check still finds 0 mismatches on CPU
and CUDA.

Review 6 (fresh context, the packaged repository): the should-fix findings
(silent Fury upload failure, two overstated idempotency claims in README
and PROJECT, the README example failing on PIL input, `pytest` needing an
install, unrecorded changes) were fixed as above. Notes kept: the
dependency floors are checked statically only (no run on Python 3.10/3.11,
torch 2.6 or torchvision 0.21; CI builds without testing); Gemfury's
`public=true` and the PyPI trusted publisher are unverified; the workflow
grants `contents: write` on every push, as `jrmt` does.

## Output clamp: `clip_output` (28/11/2026, 01:41)

Request: wherever a transform's output can leave `[0, 1]`, add an option
clamping it there, on by default.

Where outputs can leave the range (checked in the code): only the floating
output of `SimulateLowResolution`. `LowRankApproximation` already clamps its
output with `clip` (default); the greyscale transforms stay in `[0, 1]` by
construction; integer outputs are rounded and clamped. Among the
interpolations, only `BICUBIC` has negative weights: `BILINEAR` and
`NEAREST_EXACT` never leave the range of the small image.

`experiments/output_clamp_probe.py` → `results/output_clamp_probe.md` and
`.json`:

- Worst case: the `BICUBIC` upscale of a small image in `[0, 1]` leaves it
  by up to `2N + 2N²` (`N` the largest per-axis sum of negative weights):
  0.281 at 224 px, scale 0.57 (sides 32, 224, 320; scales 0.01-0.99),
  reached exactly by the extremal small image (1 where the product of the
  two axis weights is positive).
- A defect of the previous default: on 198 ImageNette val images (centre
  320², float64), the unclamped default output left `[0, 1]` by up to
  0.110 / 0.120 / 0.123 / 0.175 / 0.137 / 0.201 at scales 0.9 / 0.75 / 0.5 /
  0.37 / 0.25 / 0.125 (0.9 and 0.75 added after review 8). One
  output at 0.125 exceeds the range guard's slack (0.2): feeding it to the
  same transform, to `low_rank_approximation` or to
  `rgb_to_luminance_grayscale` (their defaults) raised `ValueError`. A
  pipeline of the package's own default transforms could therefore fail on
  a rare image, and the stated idempotency failed there by raising.
- What the clamp costs (`BICUBIC`; the other two interpolations are
  unchanged, bit for bit): 0.92-1.50% of the pixels clamped, in 196-197 of
  the 198 images; PSNR against the original +0.008 to +0.016 dB on
  average, never lower on any image (clamping never moves a pixel away from
  an original in range); consistency (the least-squares downscale of the
  output against the clamped small image, on the low-resolution grid) from
  exact to at most 0.106 (at scale 0.9; 0.053 at 0.125-0.5), whole-image
  RMS 5.2e-4 to 1.3e-3; idempotency to at most 0.053 (at 0.125),
  whole-image RMS 1.8e-4 to 7.8e-4. All are maxima over this grid of
  scales and images, not bounds.
  The same trade was already taken for `LowRankApproximation` (reapplying
  with `clip` moves it by up to 0.040-0.068, RMS 0.0015-0.0051, §Session 2).
- Synthetic hard edges (added after review 7, scales widened after review
  8; 3 x 224² images of 0/1 noise and of 8-pixel 0/1 blocks, 10 seeds each,
  scales 0.95 / 0.9 / 0.75 / 0.5 / 0.25 / 0.125) move further than the
  photos: consistency up to 0.246 (noise at 0.95), idempotency up to 0.084
  (blocks at 0.125). The ImageNette figures are therefore not general
  bounds.

Decision (maintainer, 28/11/2026): keyword-only `clip_output=True` on
`simulate_low_resolution` and `SimulateLowResolution`. It acts only with
`clip` (`clip=False` clamps nothing) and clamps to the same bounds
(`[0, 1]`, `[0, max]` or `value_range`; a fixed `[0, 1]` would wreck
normalised inputs given with `value_range`). Rejected alternative: making
`clip` clamp the output as well. It needs no new parameter, but makes the
previous `clip=True` behaviour unreachable, on which every recorded
experiment rests (their halo and overshoot metrics are defined on
unclamped floats).

Consequences:

- The exact properties (round trip `D U = I` on the output, idempotency)
  now hold for the unclamped output: `clip=False`, `clip_output=False`, or
  any `BILINEAR` / `NEAREST_EXACT` output. Docstrings, README and PROJECT
  say so. κ = 0.6 was not adopted partly because it drops idempotency
  (§ImageNette validation); with the default `clip_output`, κ = 0 now keeps
  it only approximately under `BICUBIC` (0.053 on ImageNette, 0.084 on
  synthetic edges), and only where the clamp bites, where κ = 0.6 loses it
  everywhere. The main reasons (0.33-0.92 dB and half the fine detail)
  stand.
- Experiments: `compare.ours`, `smoothing_sweep` (order 1) and
  `imagenette_validation` pass `clip_output=False`, so they reproduce the
  recorded results; their `results/` were not regenerated.
  `experiments/clip_output_equivalence.py` →
  `results/clip_output_equivalence.txt`: 243 of 243 outputs are identical
  in dtype, shape and bytes to the defaults at `f715e53` (3 interpolations
  x scales 0.5, 0.37, 0.125, 1.0 x 4 option sets, on random and hard-edged
  float64 inputs and a photo in float64, float32 and uint8, plus normalised
  float64 inputs with `value_range`; the 60 rows at scale 1.0 and the 60
  with `clip=False` never reach the clamp), and the new default differs
  from the old one for `BICUBIC` on the photo (negative control). Not
  covered: PIL and `tv_tensors` inputs, uint16, half precision, batches,
  CUDA, row-block sides. Rerunning `compare.py` leaves every value of
  `results/compare.json` unchanged except the 9 timings; `smoothing_sweep.py`
  leaves 897 of 897 values unchanged. "(default)" in `results/compare.md`
  names the defaults of 27/11/2026. `compare.py`'s timing rows time the
  shipped default, which now includes the output clamp.
- `cifar_grid.py` works on uint8 images: unaffected.
- Tests: the tests of the previous exact contract under `clip` pass
  `clip_output=False`: the round trip with clip, float32 large sides, the
  conventional pipeline and `value_range` (twice), the seven failures
  without it; and, after review 7, reapplying at the same scale and the exact
  recovery under smoothing, which passed only because the clamp never bites
  on their inputs (0 pixels; on the reapplying test's input it bites on 2
  of 200 seeds, 1 pixel each, on the smoothing test's on none). Nine new tests: the clamp of the `BICUBIC`
  overshoot (float64 and float32) and nothing clamped with `clip=False`;
  no change and idempotency for `BILINEAR` and `NEAREST_EXACT`; clamping to
  `value_range` (per channel and scalar); integer outputs changed only
  through `value_range`; the transform forwarding the option and its
  default; and the regression: a 32 px image of 3-pixel 0/1 blocks whose
  unclamped output (overshoot 0.24) the guard rejects, while the default
  output passes it. Six new mutants.
- Verification on the final tree (28/11/2026, 02:13): 194 tests pass; ruff,
  pyright and `pre-commit run --all-files` clean; the mutation check 94/94
  caught in one full run (`results/mutation_check.txt`): 42 in `lowres.py`
  (6 new), 14 in `grayscale.py`, 18 in `_common.py`, 20 in `lowrank.py`.
  The regression test is among those catching the mutant that drops the
  output clamp (the previous behaviour).
- Fixed in passing: the docstring of `simulate_low_resolution` still gave
  the guard's slack as 0.1 (0.2 since session 2), as did a test comment.
- Pitfall found: the `minilit` venv held the published wheel
  (`0.1.dev4+gf715e5375`, a build of `f715e53`) instead of the editable
  install, so `python experiments/<name>.py` ran the published code;
  experiments were run with `PYTHONPATH=.` (PROJECT.md, known pitfalls).
- Kept as documented: `clip=False` ignores `clip_output` (no bounds are
  known without `clip`, and the input may be normalised). The clamp runs in
  the working dtype: a float16 output with `value_range=(0.1, 0.9)` can sit
  at float16's rounding of a bound (0.0999756), not strictly inside it.

### Review 7 (fresh context, 28/11/2026): the `clip_output` change

No blocker; the reviewer reproduced the equivalence independently (972
configurations bit-identical at `clip_output=False`, in its own uncommitted
check; the worst case 0.28125
reached by explicit small images, every quoted number matching
`results/output_clamp_probe.md`, HEAD's tests failing exactly 7 times on the
new code).

| Finding                                                                                                                     | Outcome                                                                                                                   |
| --------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| README and PROJECT gave the ImageNette gap (0.053) as a general bound; synthetic hard edges reach 0.08 / 0.19 | fixed: scoped to ImageNette; synthetic hard edges measured by the probe and quoted (scales widened after review 8) |
| NOTES §Design still said both exact properties hold with or without `clip`                                                  | fixed, with a session qualifier                                                                                           |
| NOTES API signatures lacked `clip_output`                                                                                   | fixed                                                                                                                     |
| NOTES gave the installed wheel as `0.1.dev3+g85a79ea7f`                                                                     | fixed: `0.1.dev4+gf715e5375` (dist-info `METADATA`)                                                                       |
| Two tests asserted exact idempotency / recovery under the default, passing only because the clamp never bit on their inputs | fixed: `clip_output=False`                                                                                                |
| The cited bit-identity check had no committed script                                                                        | fixed: `experiments/clip_output_equivalence.py` (243/243, negative control)                                               |
| The probe's run command omitted `PYTHONPATH=.`; PROJECT and README said "with the package installed"                        | fixed                                                                                                                     |
| The probe counted any `ValueError` as a guard rejection                                                                     | fixed: only the guard's message counts, others raise                                                                      |
| The probe neither checked nor recorded the archive                                                                          | fixed: md5 checked; md5 and the SHA-256 of the image names recorded                                                       |
| "0.20 on ImageNette" gave no subset size                                                                                    | fixed: "198 ImageNette val images"                                                                                        |
| README called the measured configuration "the default"                                                                      | fixed: "measured before `clip_output`, i.e. with `clip_output=False`"                                                     |
| `compare.py` timing rows now time the clamped default                                                                       | reported in §Output clamp; kept (they time the shipped default)                                                           |
| `clip=False` silently ignores `clip_output=True`                                                                            | kept: documented                                                                                                          |
| float16 outputs can sit at the dtype's rounding of a `value_range` bound                                                    | kept: documented in §Output clamp                                                                                         |

### Review 8 (fresh context, 28/11/2026): the fixes after review 7

No blocker. The reviewer recomputed the probe's worst case, synthetic rows
and three ImageNette cells from scratch copies (identical), confirmed the
negative control is real (a mutant ignoring `clip_output` gives 216/243 and
exit 1), and found every quoted number matching the results files.

| Finding | Outcome |
| --- | --- |
| `torch.equal` promotes dtypes and equates -0.0 with +0.0: a mutant returning float64 for float32 input still read 243/243 | fixed: dtype, shape and raw bytes compared; the comparator rejects a dtype change, -0.0 and a shape change |
| "round trip by up to 0.21" exceeded at scales the probe did not measure (0.246 at 0.95) | fixed: synthetic scales widened to 0.95-0.125; 0.246 quoted, with the grid |
| The ImageNette gaps had no scale range, and exceed 0.053 above 0.5 (0.106 at 0.9); the README example draws up to 0.75 | fixed: ImageNette scales widened to 0.9-0.125; figures quoted with the range, as maxima over the grid |
| The equivalence script left a stale results file when the grids differ | fixed: the file is written (FAILED) before exiting 1 |
| Its header mislabelled the `clip=False` rows | fixed: "clip_output=False wherever clip is on" |
| Scale-1.0 rows cannot reach the clamp; the grid misses PIL, uint16, half precision, batches, CUDA, row blocks | reported in §Output clamp |
| NOTES overstated the equivalence grid's dtypes | fixed |
| Neither script recorded the package and torch it ran | fixed: both record `lossymgaug.__file__` / version and torch |
| The worst case was a formula, never built | fixed: the probe builds the extremal small image (0.28125 reached) |
| RMS figures are whole-image means; consistency is on the low-resolution grid | fixed: stated |
| "0.20 ... past the 0.2" read as a contradiction | fixed: 0.201 |
| "bites on 2 of 200 seeds" held for one of the two tests | fixed |
| "972 configurations" is the reviewer's uncommitted check | fixed: stated |
