"""Simulated loss of resolution, as a torchvision v2 transform.

An image of side ``size`` is reduced to side ``low`` and brought back to
``size``, per axis:

- the upscale ``U`` (``size x low``) is torchvision's own: the output is
  ``torchvision.transforms.v2.functional.resize`` (default ``antialias=True``,
  computed in floating point) of the low-resolution image, for the chosen
  ``InterpolationMode``;
- the downscale ``D = U⁺ = (UᵀU)⁻¹Uᵀ`` (``low x size``) is its least-squares
  inverse: ``D x`` is the low-resolution image whose upscaling is closest to
  ``x`` in L2, i.e. the most faithful downscale there is for that upscaler.

For floating outputs left unclamped (``clip=False`` or ``clip_output=False``,
and always with ``BILINEAR`` and ``NEAREST_EXACT``: see ``clip_output``
below), exact up to rounding (float32: at most 1.5e-6, measured at 224-1080
px and scales up to 0.99 on CPU and CUDA; integer outputs add their own
rounding, a few levels at saturated edges):

- ``D U = I``: downscaling the output with ``D`` returns the low-resolution
  image, so the upscale loses nothing with respect to it. This holds for any
  low-resolution image, hence also with ``clip``.
- Applying the augmentation twice at the same scale equals applying it once.
- With ``clip=False``, ``P = U D`` is the orthogonal projector onto the images
  ``U`` can produce from ``low`` pixels (symmetric, ``‖P‖₂ = 1``): the output
  never carries more energy than the input, and what is lost is exactly the
  input's component that no ``low``-pixel image can express. The 2D operator
  is the Kronecker product of the per-axis ones, itself the 2D orthogonal
  projector.

``D x`` can leave the valid pixel range, since it pre-compensates the blur of
``U``; with ``BILINEAR`` and ``BICUBIC`` edges ring (Gibbs-like: 11-17% of the
edge height measured on ideal edges, against 7-8% for a plain antialiased
bicubic resize pair). ``clip=True`` (default) clamps the low-resolution image
to the valid range, as a real low-resolution image would be: ``[0, 1]`` for
floating images, ``[0, max]`` for integer ones, or an explicit ``value_range``
(scalar or per-channel bounds, e.g. for normalised tensors). At saturated
edges that leaves only the upscaler's own overshoot (6-7% for BICUBIC, none
for BILINEAR), but mid-tone edges still ring.
``clip_output=True`` (default; it acts only with ``clip``) then clamps the
output to the same range, as a stored image would be: ``BICUBIC`` upscaling of
a small image in range can overshoot it by up to 0.28 (the largest found, at
224 px and scale 0.57; 0.201 on 198 ImageNette val images), beyond the 0.2
that the range guard of a following transform admits. ``BILINEAR`` and
``NEAREST_EXACT`` never leave the range, so it changes nothing for them. For
``BICUBIC`` it never moves a pixel away from an original in range, but where
it bites the exact properties above hold only approximately. Measured at
scales 0.125-0.9 on 198 ImageNette val images (0.9-1.5% of the pixels
clamped), reapplying the augmentation moves the output by up to 0.053 and the
round trip misses the small image by up to 0.106; on synthetic 0/1 images
(scales up to 0.95), by up to 0.084 and 0.246
(``results/output_clamp_probe.md``).
``NEAREST_EXACT`` never rings but produces blocks. ``NOTES.md`` records the
measurements and why no linear scheme can be consistent, smooth, alias-free
and overshoot-free at once.

Two options trade those exact properties for less ringing:

- ``smoothing=κ > 0`` uses ``D_κ = (UᵀU + λΔᵀΔ)⁻¹Uᵀ`` with ``Δ`` the first
  difference on the low-resolution grid and ``λ = κ·(vᵀUᵀUv)/(vᵀΔᵀΔv)`` for
  the Nyquist pattern ``v = (1, -1, 1, ...)``: for low-resolution sides of 16
  pixels or more, the small image's response at the low-resolution Nyquist
  frequency is divided by about ``1 + κ`` (measured: 0.83-1.07 of
  ``1/(1 + κ)``; the effect is stronger on smaller sides). ``U D_κ`` stays
  symmetric with eigenvalues in [0, 1] (it never amplifies) and preserves
  constants exactly, but is no longer idempotent, and ``D_κ`` no longer
  returns the small image. Only reduced axes longer than one pixel are
  smoothed; ``κ`` is capped at 1e6.
- ``downscale="resize"`` is the conventional pipeline: torchvision's
  antialiased ``resize`` down (point sampling for ``NEAREST_EXACT``), then the
  same upscale, computed in floating point.

Whatever the other options, the output left unclamped by ``clip_output`` is
torchvision's upscaling of a small image,
and the exact least-squares downscale (``resampling_operators`` with
``smoothing=0``) recovers that small image from it exactly; only the
least-squares downscale with ``smoothing=0`` also produces the small image
with it, which is what makes it idempotent.
"""

import functools
import math
import numbers
from collections.abc import Sequence
from typing import Any
from typing import Literal
from typing import NamedTuple
from typing import overload

import PIL.Image
import torch
from torchvision.transforms.v2 import functional as F
from torchvision.transforms.v2 import InterpolationMode

from lossymgaug._common import check_clip_input
from lossymgaug._common import check_value_range
from lossymgaug._common import clip_bounds
from lossymgaug._common import dispatch
from lossymgaug._common import finish
from lossymgaug._common import GivenParamsTransform
from lossymgaug._common import is_image
from lossymgaug._common import ValueRange
from lossymgaug._common import work_dtype

__all__ = [
    "DOWNSCALES",
    "SUPPORTED_INTERPOLATIONS",
    "SimulateLowResolution",
    "low_resolution_size",
    "resampling_operators",
    "simulate_low_resolution",
]

SUPPORTED_INTERPOLATIONS = (
    InterpolationMode.NEAREST_EXACT,
    InterpolationMode.BILINEAR,
    InterpolationMode.BICUBIC,
)
DOWNSCALES = ("least_squares", "resize")
_PIL_MODES = ("L", "RGB")
# Entries of D decay exponentially away from its band. Those far out underflow
# to subnormals in float32, which slow CPU matmul about 9x; entries below this
# fraction of the largest are far under rounding error and are set to zero.
_FLUSH_RELATIVE = 1e-20
_CACHE_SIZE = 32
# Once flushed, D is non-zero only near its diagonal. Large sides store it as
# blocks of this many rows, each over the window of input pixels its rows read,
# when the blocks hold at most this fraction of the dense D's entries, per
# device type: measured, blocks are faster below it and not above it
# (``experiments/large_images.py``; dense matmul is relatively cheaper on GPU).
_BLOCK_ROWS = 128
_BLOCK_MAX_FILL = {"cpu": 0.5}
_BLOCK_MAX_FILL_OTHER = 0.15
# Block size of the block-tridiagonal Cholesky solve that builds D (at least
# the Gram's half-bandwidth, so that consecutive blocks are its only coupling).
# Systems with low * size up to _DENSE_BUILD_MAX are solved densely instead:
# below it the banded solve's Python-level steps cost more than they save
# (about 2x slower at 224 px; measured crossover near 512 x 1024).
_SOLVE_BLOCK = 64
_DENSE_BUILD_MAX = 1 << 19
# Above this, the regularised system loses constants to rounding (1e15 already
# shifts them by ~3e-2); useful values are below about 4.
_MAX_SMOOTHING = 1e6
_GUARD_REMEDY = "Apply the augmentation before Normalize, pass its value_range, or pass clip=False."


def _check_interpolation(interpolation: InterpolationMode | str) -> InterpolationMode:
    """Return ``interpolation`` as a supported ``InterpolationMode``, or raise."""
    try:
        mode = InterpolationMode(interpolation)
    except ValueError:
        raise ValueError(f"Unknown interpolation {interpolation!r}.") from None
    if mode not in SUPPORTED_INTERPOLATIONS:
        hint = (
            " NEAREST rounds indices down, which shifts the content by up to half a"
            " low-resolution pixel; use NEAREST_EXACT."
            if mode is InterpolationMode.NEAREST
            else ""
        )
        names = ", ".join(m.name for m in SUPPORTED_INTERPOLATIONS)
        raise ValueError(f"interpolation must be one of {names}, got {mode.name}.{hint}")
    return mode


def _check_scale(scale: Any) -> float:
    """Return ``scale`` as a float in ``(0, 1]``, or raise."""
    if isinstance(scale, bool) or not isinstance(scale, numbers.Real):
        raise TypeError(f"scale must be a real number, got {type(scale).__name__}.")
    scale = float(scale)
    if not 0.0 < scale <= 1.0:
        raise ValueError(f"scale must lie in (0, 1], got {scale}.")
    return scale


def _check_smoothing(smoothing: Any) -> float:
    """Return ``smoothing`` as a float in ``[0, _MAX_SMOOTHING]``, or raise."""
    if isinstance(smoothing, bool) or not isinstance(smoothing, numbers.Real):
        raise TypeError(f"smoothing must be a real number, got {type(smoothing).__name__}.")
    smoothing = float(smoothing)
    if not 0.0 <= smoothing <= _MAX_SMOOTHING:
        raise ValueError(f"smoothing must lie in [0, {_MAX_SMOOTHING:g}], got {smoothing}.")
    return smoothing


class _Options(NamedTuple):
    """Validated settings shared by every kernel."""

    mode: InterpolationMode
    clip: bool
    downscale: str
    smoothing: float
    value_range: ValueRange | None
    clip_output: bool


def _check_options(
    interpolation: Any, clip: Any, downscale: Any, smoothing: Any, value_range: Any = None, clip_output: Any = True
) -> _Options:
    """Validate the user-facing settings together."""
    mode = _check_interpolation(interpolation)
    if downscale not in DOWNSCALES:
        raise ValueError(f"downscale must be one of {', '.join(DOWNSCALES)}, got {downscale!r}.")
    smoothing = _check_smoothing(smoothing)
    if downscale == "resize" and smoothing > 0.0:
        raise ValueError("smoothing applies to the least-squares downscale only, not to downscale='resize'.")
    return _Options(
        mode, bool(clip), downscale, smoothing, check_value_range(value_range, bool(clip)), bool(clip_output)
    )


def low_resolution_size(size: int, scale: float) -> int:
    """Side of the simulated low-resolution grid: ``size * scale`` rounded half up, at least 1."""
    return max(1, math.floor(size * _check_scale(scale) + 0.5))


def _build_operators(
    size: int, low: int, mode: InterpolationMode, device: torch.device, dtype: torch.dtype, smoothing: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(D, U)`` on ``device`` in ``dtype``; ``D`` is ``D_κ`` for ``smoothing=κ``.

    ``U`` is torchvision's upscaler as it runs on that device and dtype (its
    float32 weights differ from the float64 ones by up to ~3e-5), and ``D`` is
    the float64 pseudo-inverse of exactly that ``U``, so ``D U = I`` holds to
    the working precision.
    """
    basis = torch.eye(low, dtype=dtype, device=device).reshape(low, 1, 1, low)
    upscaled = F.resize(basis, [1, size], interpolation=mode, antialias=True)
    up = upscaled.reshape(low, size).T.contiguous()
    up64 = up.to(device="cpu", dtype=torch.float64)
    banded = low * size > _DENSE_BUILD_MAX
    normal, reach = _gram(up64) if banded else (up64.T @ up64, low - 1)
    if smoothing > 0.0 and 1 < low < size:
        penalty = _first_difference_penalty(low)
        nyquist = torch.ones(low, dtype=torch.float64)
        nyquist[1::2] = -1.0
        weight = smoothing * (nyquist @ normal @ nyquist) / (nyquist @ penalty @ nyquist)
        normal = normal + weight * penalty
        reach = max(reach, 1)
    rhs = up64.T.contiguous()
    try:
        if banded:
            down = _banded_cholesky_solve(normal, rhs, max(_SOLVE_BLOCK, reach))
        else:
            down = torch.cholesky_solve(rhs, torch.linalg.cholesky(normal))
    except torch.linalg.LinAlgError:  # pyright: ignore[reportPrivateImportUsage]  (documented, not in __all__)
        raise RuntimeError(
            f"Least-squares system for the {mode.name} upscaler {low} -> {size} (smoothing {smoothing}) "
            "is not positive definite; its downscale is undefined."
        ) from None
    down = torch.where(down.abs() < _FLUSH_RELATIVE * down.abs().max(), 0.0, down)
    return down.to(device=device, dtype=dtype), up


def _gram(up: torch.Tensor) -> tuple[torch.Tensor, int]:
    """``UᵀU`` and its half-bandwidth, from its non-zero diagonals only.

    Each row of ``U`` reads a few consecutive low-resolution pixels, so ``UᵀU``
    is zero beyond the widest such span.
    """
    low = up.shape[1]
    nonzero = up != 0
    columns = torch.arange(low)
    first = torch.where(nonzero, columns, low).amin(1)
    last = torch.where(nonzero, columns, -1).amax(1)
    reach = min(int((last - first).max().clamp_min(0)), low - 1)
    normal = up.new_zeros(low, low)
    for offset in range(reach + 1):
        diagonal = (up[:, : low - offset] * up[:, offset:]).sum(0)
        normal.diagonal(offset).copy_(diagonal)
        normal.diagonal(-offset).copy_(diagonal)
    return normal, reach


def _first_difference_penalty(n: int) -> torch.Tensor:
    """``ΔᵀΔ`` for the first difference ``Δ`` on ``n >= 2`` points: tridiagonal, ``(1, 2, ..., 2, 1)`` and ``-1``."""
    penalty = torch.zeros(n, n, dtype=torch.float64)
    penalty.diagonal().fill_(2.0)
    penalty[0, 0] = penalty[-1, -1] = 1.0
    penalty.diagonal(1).fill_(-1.0)
    penalty.diagonal(-1).fill_(-1.0)
    return penalty


def _banded_cholesky_solve(normal: torch.Tensor, rhs: torch.Tensor, block: int) -> torch.Tensor:
    """Solve ``normal X = rhs`` for symmetric positive definite ``normal`` of half-bandwidth at most ``block``.

    With blocks of ``block`` rows, ``normal`` is block-tridiagonal: its Cholesky
    factor has lower-triangular diagonal blocks ``L_k`` and sub-diagonal blocks
    ``C_k`` only, so factoring and solving cost ``O(n block^2)`` and
    ``O(n block)`` per right-hand side instead of ``O(n^3)`` and ``O(n^2)``.
    Raises ``torch.linalg.LinAlgError`` if a block is not positive definite.
    """
    n = normal.shape[0]
    spans = [(start, min(start + block, n)) for start in range(0, n, block)]
    factors: list[torch.Tensor] = []
    couplings: list[torch.Tensor] = []  # couplings[k - 1] = C_k, the sub-diagonal block of row block k
    for k, (start, end) in enumerate(spans):
        diagonal = normal[start:end, start:end]
        if k:
            previous_start, previous_end = spans[k - 1]
            lower = normal[start:end, previous_start:previous_end]
            coupling = torch.linalg.solve_triangular(factors[-1], lower.mT, upper=False).mT
            couplings.append(coupling)
            diagonal = diagonal - coupling @ coupling.mT
        factors.append(torch.linalg.cholesky(diagonal))
    forward: list[torch.Tensor] = []
    for k, (start, end) in enumerate(spans):
        part = rhs[start:end] if not k else rhs[start:end] - couplings[k - 1] @ forward[-1]
        forward.append(torch.linalg.solve_triangular(factors[k], part, upper=False))
    solution: list[torch.Tensor] = [rhs.new_empty(0)] * len(spans)
    for k in reversed(range(len(spans))):
        part = forward[k] if k + 1 == len(spans) else forward[k] - couplings[k].mT @ solution[k + 1]
        solution[k] = torch.linalg.solve_triangular(factors[k].mT, part, upper=True)
    return torch.cat(solution)


class _BlockedDown(NamedTuple):
    """``D`` as row blocks: block ``k`` holds rows ``k B, ..., (k + 1) B - 1`` over a window of ``width`` input pixels."""

    weights: torch.Tensor  # (blocks, B, width); rows past ``low`` in the last block are zero
    columns: torch.Tensor  # (blocks * width,): every window's input-pixel indices, concatenated
    low: int


def _blocked(down: torch.Tensor) -> torch.Tensor | _BlockedDown:
    """``down`` as row blocks when that is at most ``_BLOCK_MAX_FILL`` of its size; otherwise ``down`` itself."""
    low, size = down.shape
    if low <= _BLOCK_ROWS:
        return down
    nonzero = down != 0
    spans = []
    for row in range(0, low, _BLOCK_ROWS):
        read = nonzero[row : row + _BLOCK_ROWS].any(0).nonzero()
        spans.append((int(read.min()), int(read.max()) + 1))
    width = max(end - start for start, end in spans)
    if len(spans) * _BLOCK_ROWS * width > _BLOCK_MAX_FILL.get(down.device.type, _BLOCK_MAX_FILL_OTHER) * low * size:
        return down
    starts = [min(start, size - width) for start, _ in spans]
    weights = down.new_zeros(len(spans), _BLOCK_ROWS, width)
    for block, start in enumerate(starts):
        rows = down[block * _BLOCK_ROWS : (block + 1) * _BLOCK_ROWS, start : start + width]
        weights[block, : rows.shape[0]] = rows
    columns = (torch.tensor(starts)[:, None] + torch.arange(width)).flatten().to(down.device)
    return _BlockedDown(weights, columns, low)


def _apply_down(down: torch.Tensor | _BlockedDown, x: torch.Tensor, dim: int) -> torch.Tensor:
    """``D`` applied along ``dim`` (-2 or -1) of ``x``."""
    if isinstance(down, torch.Tensor):
        return down @ x if dim == -2 else x @ down.mT
    if dim == -1:
        return _apply_down(down, x.mT, -2).mT
    blocks, _, width = down.weights.shape
    windows = x.index_select(-2, down.columns).unflatten(-2, (blocks, width))
    return (down.weights @ windows).flatten(-3, -2)[..., : down.low, :]


@functools.lru_cache(maxsize=_CACHE_SIZE)
def _down_operator(
    size: int, low: int, mode: InterpolationMode, device: torch.device, dtype: torch.dtype, smoothing: float
) -> torch.Tensor | _BlockedDown:
    """Cached ``D`` on ``device`` in ``dtype``, dense or as row blocks; callers never mutate it.

    Built outside inference mode even when called inside it, so the cached
    tensors stay usable by autograd in later calls.
    """
    with torch.inference_mode(False):
        return _blocked(_build_operators(size, low, mode, device, dtype, smoothing)[0])


def resampling_operators(
    size: int,
    low: int,
    interpolation: InterpolationMode | str = InterpolationMode.BICUBIC,
    *,
    smoothing: float = 0.0,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(D, U)`` for one axis: the least-squares downscale and torchvision's upscale.

    With ``smoothing > 0``, ``D`` is the regularised ``D_κ`` (module docstring).

    Both are built for ``device`` and ``dtype``, as the transform uses them.

    ``U`` has shape ``(size, low)`` and ``D = U⁺`` has shape ``(low, size)``, so
    for a column signal ``x`` of length ``size`` the low-resolution signal is
    ``D @ x`` and the simulated one (with ``clip=False``) is ``U @ D @ x``.
    """
    if isinstance(size, bool) or isinstance(low, bool) or not (isinstance(size, int) and isinstance(low, int)):
        raise TypeError("size and low must be integers.")
    if not 1 <= low <= size:
        raise ValueError(f"Need 1 <= low <= size, got low={low}, size={size}.")
    device = torch.device("cpu") if device is None else torch.device(device)
    mode, smoothing = _check_interpolation(interpolation), _check_smoothing(smoothing)
    return _build_operators(size, low, mode, device, dtype, smoothing)


def _simulate_tensor(image: torch.Tensor, scale: float, opts: _Options) -> torch.Tensor:
    """Kernel for plain tensors of shape ``(..., H, W)``."""
    if image.ndim < 2 or image.shape[-1] == 0 or image.shape[-2] == 0:
        raise ValueError(f"Expected a tensor of shape (..., H, W) with H, W >= 1, got {tuple(image.shape)}.")
    dtype = image.dtype
    work = work_dtype(dtype)
    if opts.clip:
        check_clip_input(image, opts.value_range, remedy=_GUARD_REMEDY)
    lowest, highest = clip_bounds(image, opts.value_range, work)

    height, width = image.shape[-2:]
    low_h, low_w = low_resolution_size(height, scale), low_resolution_size(width, scale)
    if (low_h, low_w) == (height, width):
        if not opts.clip:
            return image.clone()
        return finish(image.to(work).clamp(lowest, highest), dtype)

    low = image.to(work)
    if opts.downscale == "resize":
        planes = F.resize(low.reshape(-1, 1, height, width), [low_h, low_w], interpolation=opts.mode, antialias=True)
        low = planes.reshape(*image.shape[:-2], low_h, low_w)
    else:
        if low_h != height:
            low = _apply_down(_down_operator(height, low_h, opts.mode, image.device, work, opts.smoothing), low, -2)
        if low_w != width:
            low = _apply_down(_down_operator(width, low_w, opts.mode, image.device, work, opts.smoothing), low, -1)
    if opts.clip:
        low = low.clamp(lowest, highest)

    flat = low.reshape(-1, 1, low_h, low_w)
    out = F.resize(flat, [height, width], interpolation=opts.mode, antialias=True).reshape(image.shape)
    if opts.clip and opts.clip_output:
        out = out.clamp(lowest, highest)
    return finish(out, dtype)


def _simulate_pil(image: PIL.Image.Image, scale: float, opts: _Options) -> PIL.Image.Image:
    """Kernel for PIL images of mode ``L`` or ``RGB``."""
    if image.mode not in _PIL_MODES:
        raise TypeError(f"Unsupported PIL mode {image.mode!r}; convert to one of {', '.join(_PIL_MODES)} first.")
    out = _simulate_tensor(F.pil_to_tensor(image), scale, opts)
    return F.to_pil_image(out, mode=image.mode)


@overload
def simulate_low_resolution(
    inpt: torch.Tensor,
    scale: float,
    interpolation: InterpolationMode | str = ...,
    clip: bool = ...,
    *,
    downscale: Literal["least_squares", "resize"] = ...,
    smoothing: float = ...,
    value_range: Sequence[Any] | None = ...,
    clip_output: bool = ...,
) -> torch.Tensor: ...


@overload
def simulate_low_resolution(
    inpt: PIL.Image.Image,
    scale: float,
    interpolation: InterpolationMode | str = ...,
    clip: bool = ...,
    *,
    downscale: Literal["least_squares", "resize"] = ...,
    smoothing: float = ...,
    value_range: Sequence[Any] | None = ...,
    clip_output: bool = ...,
) -> PIL.Image.Image: ...


def simulate_low_resolution(
    inpt: torch.Tensor | PIL.Image.Image,
    scale: float,
    interpolation: InterpolationMode | str = InterpolationMode.BICUBIC,
    clip: bool = True,
    *,
    downscale: Literal["least_squares", "resize"] = "least_squares",
    smoothing: float = 0.0,
    value_range: Sequence[Any] | None = None,
    clip_output: bool = True,
) -> torch.Tensor | PIL.Image.Image:
    """Simulate an image upscaled from ``scale`` times its resolution, at unchanged size.

    Accepts tensors of shape ``(..., C, H, W)`` (any ``C``, e.g. 1 for greyscale
    or 3 for RGB; every channel and leading index is processed identically),
    ``tv_tensors.Image``, ``tv_tensors.Video`` and PIL images of mode ``L`` or
    ``RGB``; the output has the input's type, shape and dtype. The
    low-resolution side is ``low_resolution_size(side, scale)``.

    ``clip`` clamps the low-resolution image to the valid range: ``[0, 1]`` for
    floating dtypes (torchvision's convention), ``[0, max]`` for integer ones,
    or ``value_range=(low, high)`` in the input's own units, each bound a
    number or a per-channel sequence (e.g. the normalised range of each
    channel). Without ``value_range``, floating inputs outside ``[0, 1]`` by
    more than 0.2 (typically normalised tensors) raise a ``ValueError``; the
    check is a heuristic (a normalised crop near the top of the range can pass
    it and be clamped), so pass ``value_range`` or ``clip=False`` for inputs
    not in ``[0, 1]``. With ``clip``, NaN pixels raise; without it, a NaN
    pixel spreads over its whole plane (over a wide band of it on large
    sides, where the downscale is stored as row blocks). ``clip=False`` gives the exact
    linear projection.
    ``clip_output`` (default) clamps the output to the same range too, when
    ``clip`` is on (``clip=False`` clamps nothing): ``BICUBIC`` upscaling
    overshoots even a small image in range (module docstring).
    ``clip_output=False`` leaves the floating output unclamped, as
    torchvision's ``resize`` does, keeping the exact round trip and
    idempotency. Integer outputs are rounded and clamped either way.
    Differentiable for floating tensors (no gradient through clamped pixels).

    ``downscale="resize"`` runs the conventional pipeline (torchvision's
    antialiased resize down, then up) instead of the least-squares downscale;
    ``smoothing`` (least-squares only) trades its exactness for less ringing.
    Both are described in the module docstring.
    """
    scale = _check_scale(scale)
    opts = _check_options(interpolation, clip, downscale, smoothing, value_range, clip_output)
    return dispatch(
        inpt,
        lambda t: _simulate_tensor(t, scale, opts),
        lambda p: _simulate_pil(p, scale, opts),
        "simulate_low_resolution",
    )


class SimulateLowResolution(GivenParamsTransform):
    """Make images look upscaled from a lower resolution, at unchanged size.

    Each call draws one ``scale`` uniformly from the ``scale`` range (from
    torch's global RNG, as every v2 transform does) and applies
    ``simulate_low_resolution`` with it to every image and video in the sample;
    ``transform(*inputs, scale=s)`` uses ``s`` instead and draws nothing.
    Masks, bounding boxes and keypoints pass through unchanged: the geometry is
    untouched. Each new pair of side and low-resolution side builds its
    downscale once (cached, 32 entries per process). Measured on one CPU, per
    build: under 1 ms at 224 px, 5-40 ms at 1024 px, 0.15-0.7 s at 4096 px.
    Large sides store it as row blocks of a few MiB and apply it in time
    linear in the side. With random scales the cache rarely hits, so builds
    dominate: place the transform after cropping or resizing to the training
    resolution where possible.

    Args:
        scale: Linear resolution factor in ``(0, 1]``, or a ``(min, max)`` range
            to draw it from. ``0.25`` simulates an image four times smaller per
            side; ``1`` is the identity.
        interpolation: Upscaler to simulate, as ``torchvision``'s ``resize``
            implements it for tensors: ``BICUBIC`` (default), ``BILINEAR`` or
            ``NEAREST_EXACT`` (which gives pixelation).
        clip: Clamp the simulated low-resolution image to the valid range
            (``[0, 1]`` for floating images, unless ``value_range`` is given).
            For inputs outside ``[0, 1]``, such as normalised tensors, pass
            ``value_range`` or disable it (most of them raise rather than
            being clamped).
        downscale: ``"least_squares"`` (default) or ``"resize"`` for the
            conventional antialiased-resize pipeline.
        smoothing: Ringing reduction ``κ >= 0`` for the least-squares
            downscale; ``0`` (default) keeps it exact. Measured with BICUBIC
            on a test photo: ``0.5`` rings like the conventional pipeline on
            mid-tone edges while beating it on PSNR and detail; ``2`` removes
            ringing on ideal edges at about 1-2 dB below it (``NOTES.md``).
        value_range: ``(low, high)`` bounds for ``clip`` in the input's own
            units, each a number or a per-channel sequence; ``None``
            (default) means ``[0, 1]`` for floating and ``[0, max]`` for
            integer images.
        clip_output: With ``clip``, also clamp the output to the same range
            (default): ``BICUBIC`` upscaling overshoots it. ``False`` keeps
            torchvision's unclamped floating output and the exact round
            trip; it changes nothing for ``BILINEAR``, ``NEAREST_EXACT`` or
            integer images without ``value_range``.
    """

    def __init__(
        self,
        scale: float | Sequence[float],
        interpolation: InterpolationMode | str = InterpolationMode.BICUBIC,
        clip: bool = True,
        *,
        downscale: Literal["least_squares", "resize"] = "least_squares",
        smoothing: float = 0.0,
        value_range: Sequence[Any] | None = None,
        clip_output: bool = True,
    ) -> None:
        super().__init__()
        if isinstance(scale, Sequence) and not isinstance(scale, str):
            if len(scale) != 2:
                raise ValueError(f"scale range must have 2 elements, got {len(scale)}.")
            low, high = (_check_scale(s) for s in scale)
        else:
            low = high = _check_scale(scale)
        if low > high:
            raise ValueError(f"scale range must satisfy min <= max, got {(low, high)}.")
        self.scale = (low, high)
        opts = _check_options(interpolation, clip, downscale, smoothing, value_range, clip_output)
        self.interpolation = opts.mode
        self.clip = opts.clip
        self.downscale = opts.downscale
        self.smoothing = opts.smoothing
        self.value_range = opts.value_range
        self.clip_output = opts.clip_output

    def draw_params(self, flat_inputs: list[Any]) -> dict[str, Any]:
        """Draw the scale shared by every input of the sample."""
        low, high = self.scale
        if low == high:
            return {"scale": low}
        scale = torch.empty((), dtype=torch.float64).uniform_(low, high).item()
        return {"scale": min(max(scale, low), high)}

    def check_given(self, given: dict[str, Any]) -> dict[str, Any]:
        """A given ``scale`` (its value is checked where it is used)."""
        if set(given) != {"scale"}:
            raise TypeError(f"SimulateLowResolution takes scale= per call, got {sorted(given)}.")
        return {"scale": given["scale"]}

    def transform(self, inpt: Any, params: dict[str, Any]) -> Any:
        """Apply to images and videos; pass everything else through."""
        if not is_image(inpt):
            return inpt
        return simulate_low_resolution(
            inpt,
            params["scale"],
            self.interpolation,
            self.clip,
            downscale=self.downscale,  # type: ignore[arg-type]
            smoothing=self.smoothing,
            value_range=self.value_range,
            clip_output=self.clip_output,
        )
