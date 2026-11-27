"""Low-rank approximation at unchanged resolution, as a torchvision v2 transform.

Each plane, seen as an ``H x W`` matrix ``A``, is replaced by its best rank-``k`` approximation in the Frobenius and
spectral norms (Eckart-Young): the truncated singular value decomposition ``A_k = sum_{i <= k} s_i u_i v_iᵀ``. It
keeps the global structure an image's ``k`` strongest separable components carry and drops the rest; small ``k``
gives the familiar streaky look of SVD compression.

- ``centre=True`` (default) first removes each plane's row and column means (double centring: ``A - r 1ᵀ - 1 cᵀ +
  g``), approximates the remainder and adds them back. Brightness and the mean row and column profiles are kept, the
  rank-``k`` part describes the structure around them (output rank at most ``k + 2``), and an energy target measures
  that structure rather than the mean. ``centre=False`` gives the plain ``A_k``.
- Without ``clip``, the result is a projection: applying it again at the same rank changes nothing (to rounding).
- ``layout`` chooses the matrices: ``"channel"`` (default), one per plane; ``"joint"``, one per image, the channels
  side by side (``H x C W``, as in ME-Net); ``"luma"``, the ITU-R BT.601 luma ``Y = 0.299 R + 0.587 G + 0.114 B``
  only, chroma kept: with ``Cb`` and ``Cr`` unchanged, the output is the input plus the luma's error on every channel.
- The rank is an int (absolute), a float in ``(0, 1]`` (a fraction of ``min(H, W)``, rounded half up, at least 1), or
  given by ``energy=η``: the smallest ``k`` keeping a fraction ``η`` of ``sum s_i²`` (of the centred matrix with
  ``centre``). With ``shared_rank`` and the channel layout, the energy rank is chosen once per image from the energy
  of all its planes together, instead of once per plane.
- ``clip`` (default) clamps the output to the valid range (``[0, 1]`` for floating images, ``[0, max]`` for integer
  ones, or ``value_range``), with the same range guard as ``SimulateLowResolution``. Clamping only moves pixels
  towards a valid original, so it never increases the error, but the clamped output is no longer of rank ``k``.

No standard library has this augmentation (checked 27/11/2026: torchvision, kornia, albumentations, imgaug, timm,
MONAI, AugLy, keras, ``tf.image``, DALI, ImageNet-C); ``NOTES.md`` records the precedents in the literature.
"""

import math
import numbers
from collections.abc import Sequence
from typing import Any
from typing import Literal
from typing import NamedTuple

import PIL.Image
import torch
from torchvision.transforms.v2 import functional as F

from lossymgaug._common import check_clip_input
from lossymgaug._common import check_value_range
from lossymgaug._common import clip_bounds
from lossymgaug._common import dispatch
from lossymgaug._common import finish
from lossymgaug._common import GivenParamsTransform
from lossymgaug._common import is_image
from lossymgaug._common import ValueRange
from lossymgaug._common import work_dtype

__all__ = ["LAYOUTS", "LUMA_WEIGHTS", "LowRankApproximation", "low_rank_approximation"]

LAYOUTS = ("channel", "joint", "luma")
LUMA_WEIGHTS = (0.299, 0.587, 0.114)  # ITU-R BT.601, as in JPEG's YCbCr
_PIL_MODES = ("L", "RGB")
_GUARD_REMEDY = "Apply the augmentation before Normalize, pass its value_range, or pass clip=False."


class _Options(NamedTuple):
    """Validated settings shared by every kernel."""

    layout: str
    centre: bool
    shared_rank: bool
    clip: bool
    value_range: ValueRange | None


def _check_rank(rank: Any) -> int | float:
    """Return ``rank`` as an int >= 1 or a float fraction in ``(0, 1]``, or raise."""
    if isinstance(rank, bool) or not isinstance(rank, numbers.Real):
        raise TypeError(f"rank must be an int or a float fraction, got {type(rank).__name__}.")
    if isinstance(rank, numbers.Integral):
        if rank < 1:
            raise ValueError(f"An integer rank must be at least 1, got {rank}.")
        return int(rank)
    fraction = float(rank)
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"A float rank is a fraction of min(H, W) in (0, 1], got {fraction}.")
    return fraction


def _check_energy(energy: Any) -> float:
    """Return ``energy`` as a float in ``(0, 1]``, or raise."""
    if isinstance(energy, bool) or not isinstance(energy, numbers.Real):
        raise TypeError(f"energy must be a real number, got {type(energy).__name__}.")
    energy = float(energy)
    if not 0.0 < energy <= 1.0:
        raise ValueError(f"energy must lie in (0, 1], got {energy}.")
    return energy


def _check_target(rank: Any, energy: Any) -> None:
    """Exactly one of ``rank`` and ``energy`` must be given."""
    if (rank is None) == (energy is None):
        raise ValueError("Give exactly one of rank and energy.")


def _check_options(layout: Any, centre: Any, shared_rank: Any, clip: Any, value_range: Any) -> _Options:
    """Validate the user-facing settings together."""
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {', '.join(LAYOUTS)}, got {layout!r}.")
    return _Options(layout, bool(centre), bool(shared_rank), bool(clip), check_value_range(value_range, bool(clip)))


def _double_centre(planes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(planes - means, means)`` with ``means = r 1ᵀ + 1 cᵀ - g`` per plane (row, column and grand means)."""
    rows = planes.mean(-1, keepdim=True)
    columns = planes.mean(-2, keepdim=True)
    grand = planes.mean((-2, -1), keepdim=True)
    means = rows + columns - grand
    return planes - means, means


def _energy_rank(squares: torch.Tensor, energy: float) -> torch.Tensor:
    """Smallest ``k >= 1`` whose leading ``squares`` (sorted descending, last dim) reach ``energy`` of their sum."""
    cumulative = squares.cumsum(-1)
    reached = cumulative >= energy * cumulative[..., -1:]
    return (~reached).sum(-1).clamp_(max=squares.shape[-1] - 1) + 1


def _truncate(u: torch.Tensor, s: torch.Tensor, vh: torch.Tensor, ranks: torch.Tensor | int) -> torch.Tensor:
    """Rank-``ranks`` truncation of a batch of SVDs (``ranks`` broadcast over the batch)."""
    keep = torch.arange(s.shape[-1], device=s.device) < torch.as_tensor(ranks, device=s.device)[..., None]
    return (u * (s * keep)[..., None, :]) @ vh


def _low_rank_tensor(
    image: torch.Tensor,
    rank: int | float | None,  # noqa: PYI041 (an int is a rank, a float a fraction)
    energy: float | None,
    opts: _Options,
) -> torch.Tensor:
    """Kernel for plain tensors of shape ``(..., H, W)`` (``(..., C, H, W)`` for the joint and luma layouts)."""
    if image.ndim < 2 or image.shape[-1] == 0 or image.shape[-2] == 0:
        raise ValueError(f"Expected a tensor of shape (..., H, W) with H, W >= 1, got {tuple(image.shape)}.")
    if opts.layout != "channel" and image.ndim < 3:
        raise ValueError(f"layout={opts.layout!r} needs a channel dimension, got shape {tuple(image.shape)}.")
    if opts.layout == "luma" and image.shape[-3] not in (1, 3):
        raise ValueError(f"layout='luma' needs 1 or 3 channels, got {image.shape[-3]}.")
    dtype = image.dtype
    work = work_dtype(dtype)
    if dtype.is_floating_point and image.isnan().any():
        raise ValueError("Got NaN pixels; the SVD would spread them over the whole plane.")
    if opts.clip:
        check_clip_input(image, opts.value_range, remedy=_GUARD_REMEDY)
    lowest, highest = clip_bounds(image, opts.value_range, work)

    x = image.to(work)
    height, width = x.shape[-2:]
    luma = opts.layout == "luma" and x.shape[-3] == 3
    if luma:
        weights = torch.tensor(LUMA_WEIGHTS, dtype=work, device=x.device).reshape(3, 1, 1)
        planes = (x * weights).sum(-3, keepdim=True)
    else:
        planes = x
    centred, means = _double_centre(planes) if opts.centre else (planes, torch.zeros_like(planes[..., :1, :1]))
    channels = centred.shape[-3] if centred.ndim >= 3 else 1
    if opts.layout == "joint":
        matrices = centred.movedim(-3, -2).reshape(*centred.shape[:-3], height, channels * width)
    else:
        matrices = centred

    u, s, vh = torch.linalg.svd(matrices, full_matrices=False)
    if rank is not None:
        ranks = rank if isinstance(rank, int) else max(1, math.floor(rank * min(height, width) + 0.5))
    elif energy is not None:
        squares = s.square()
        if opts.shared_rank and opts.layout == "channel" and matrices.ndim >= 3:
            ranks = _energy_rank(squares.sum(-2), energy)[..., None]  # one rank per image, for all its planes
        else:
            ranks = _energy_rank(squares, energy)
    else:
        raise ValueError("Give exactly one of rank and energy.")
    approximated = _truncate(u, s, vh, ranks)

    if opts.layout == "joint":
        approximated = approximated.reshape(*centred.shape[:-3], height, channels, width).movedim(-2, -3)
    approximated = approximated + means
    out = x + (approximated - planes) if luma else approximated
    if opts.clip:
        out = out.clamp(lowest, highest)
    return finish(out, dtype)


def _low_rank_pil(
    image: PIL.Image.Image,
    rank: int | float | None,  # noqa: PYI041 (an int is a rank, a float a fraction)
    energy: float | None,
    opts: _Options,
) -> PIL.Image.Image:
    """Kernel for PIL images of mode ``L`` or ``RGB``."""
    if image.mode not in _PIL_MODES:
        raise TypeError(f"Unsupported PIL mode {image.mode!r}; convert to one of {', '.join(_PIL_MODES)} first.")
    out = _low_rank_tensor(F.pil_to_tensor(image), rank, energy, opts)
    return F.to_pil_image(out, mode=image.mode)


def low_rank_approximation(
    inpt: Any,
    rank: int | float | None = None,  # noqa: PYI041 (an int is a rank, a float a fraction)
    *,
    energy: float | None = None,
    layout: Literal["channel", "joint", "luma"] = "channel",
    centre: bool = True,
    shared_rank: bool = False,
    clip: bool = True,
    value_range: Sequence[Any] | None = None,
) -> Any:
    """Replace images by their rank-``k`` approximation at unchanged size (module docstring).

    Give exactly one of ``rank`` (an int, or a float fraction of ``min(H, W)``) and ``energy`` (a fraction of the
    squared singular values to keep). Accepts tensors of shape ``(..., C, H, W)`` (floating, uint8 or uint16; any
    ``C`` for the channel layout, ``(..., H, W)`` too), ``tv_tensors.Image``, ``tv_tensors.Video`` and PIL images of
    mode ``L`` or ``RGB``; the output has the input's type, shape and dtype. NaN pixels raise. Integer outputs are
    rounded and clamped. Gradients flow through ``torch.linalg.svd``, which is unstable where singular values
    (nearly) coincide.
    """
    _check_target(rank, energy)
    rank = None if rank is None else _check_rank(rank)
    energy = None if energy is None else _check_energy(energy)
    opts = _check_options(layout, centre, shared_rank, clip, value_range)
    return dispatch(
        inpt,
        lambda t: _low_rank_tensor(t, rank, energy, opts),
        lambda p: _low_rank_pil(p, rank, energy, opts),
        "low_rank_approximation",
    )


def _check_range(value: Any, check: Any, name: str) -> tuple[Any, Any]:
    """A fixed value or a ``(min, max)`` range, each end validated by ``check``, as ``(min, max)``."""
    if isinstance(value, Sequence) and not isinstance(value, str):
        if len(value) != 2:
            raise ValueError(f"{name} range must have 2 elements, got {len(value)}.")
        low, high = (check(v) for v in value)
        if type(low) is not type(high):
            raise TypeError(f"{name} range must be two ints or two floats, got {value!r}.")
        if low > high:
            raise ValueError(f"{name} range must satisfy min <= max, got {value!r}.")
        return low, high
    fixed = check(value)
    return fixed, fixed


class LowRankApproximation(GivenParamsTransform):
    """Replace images and videos by their rank-``k`` approximation at unchanged size.

    Each call draws one target (from torch's global RNG, as every v2 transform does) and applies
    ``low_rank_approximation`` with it to every image and video in the sample; ``transform(*inputs, rank=k)`` or
    ``transform(*inputs, energy=η)`` uses that target instead and draws nothing. Masks, bounding boxes and keypoints
    pass through unchanged. It uses an exact SVD: for a float32 3 x 224 x 224 image, measured on a laptop CPU, about
    13 ms (channel layout), 8 ms (joint) and 4.5 ms (luma), some 15-50 times a resize round trip; CUDA is no faster
    at these sizes (``experiments/lowrank_timing.py``).

    Args:
        rank: An int ``k >= 1``, a float fraction of ``min(H, W)`` in ``(0, 1]``, or a ``(min, max)`` range of two
            ints (drawn uniformly, both ends included) or two floats (drawn uniformly).
        energy: Instead of ``rank``: the fraction of the squared singular values to keep, in ``(0, 1]``, or a
            ``(min, max)`` range to draw it from.
        layout: ``"channel"`` (default), ``"joint"`` or ``"luma"`` (module docstring).
        centre: Approximate around the row and column means (default) instead of around zero.
        shared_rank: With ``energy`` and the channel layout, one rank per image instead of one per plane.
        clip: Clamp the output to the valid range (default).
        value_range: ``(low, high)`` bounds for ``clip`` in the input's own units, each a number or a per-channel
            sequence; ``None`` (default) means ``[0, 1]`` for floating and ``[0, max]`` for integer images.
    """

    def __init__(
        self,
        rank: int | float | Sequence[int] | Sequence[float] | None = None,  # noqa: PYI041 (an int is a rank, a float a fraction)
        *,
        energy: float | Sequence[float] | None = None,
        layout: Literal["channel", "joint", "luma"] = "channel",
        centre: bool = True,
        shared_rank: bool = False,
        clip: bool = True,
        value_range: Sequence[Any] | None = None,
    ) -> None:
        super().__init__()
        _check_target(rank, energy)
        self.rank = None if rank is None else _check_range(rank, _check_rank, "rank")
        self.energy = None if energy is None else _check_range(energy, _check_energy, "energy")
        opts = _check_options(layout, centre, shared_rank, clip, value_range)
        self.layout = opts.layout
        self.centre = opts.centre
        self.shared_rank = opts.shared_rank
        self.clip = opts.clip
        self.value_range = opts.value_range

    def draw_params(self, flat_inputs: list[Any]) -> dict[str, Any]:
        """Draw the rank or energy shared by every input of the sample."""
        if self.rank is not None:
            low, high = self.rank
            if low == high:
                return {"rank": low, "energy": None}
            if isinstance(low, int):
                return {"rank": int(torch.randint(low, high + 1, ()).item()), "energy": None}
            drawn = torch.empty((), dtype=torch.float64).uniform_(low, high).item()
            return {"rank": min(max(drawn, low), high), "energy": None}
        if self.energy is None:
            raise ValueError("Give exactly one of rank and energy.")
        low, high = self.energy
        if low == high:
            return {"rank": None, "energy": low}
        drawn = torch.empty((), dtype=torch.float64).uniform_(low, high).item()
        return {"rank": None, "energy": min(max(drawn, low), high)}

    def check_given(self, given: dict[str, Any]) -> dict[str, Any]:
        """A given ``rank`` or ``energy`` (their values are checked where they are used)."""
        if not set(given) <= {"rank", "energy"}:
            raise TypeError(f"LowRankApproximation takes rank= or energy= per call, got {sorted(given)}.")
        return {"rank": given.get("rank"), "energy": given.get("energy")}

    def transform(self, inpt: Any, params: dict[str, Any]) -> Any:
        """Apply to images and videos; pass everything else through."""
        if not is_image(inpt):
            return inpt
        return low_rank_approximation(
            inpt,
            params["rank"],
            energy=params["energy"],
            layout=self.layout,  # type: ignore[arg-type]
            centre=self.centre,
            shared_rank=self.shared_rank,
            clip=self.clip,
            value_range=self.value_range,
        )
