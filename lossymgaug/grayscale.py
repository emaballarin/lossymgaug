"""Colour to grey by linear-light luminance, as in the greyscale CIFAR (CIFARGS), as torchvision v2 transforms.

The conversion decodes the stored sRGB values to linear light (IEC 61966-2-1), takes the relative luminance
``Y = 0.2126 R + 0.7152 G + 0.0722 B`` (the Y row of sRGB's RGB -> XYZ matrix: Rec. 709 primaries, D65 white), and
re-encodes ``Y`` with the sRGB curve. Neutral greys map to themselves.

- 8-bit images give exactly the CIFARGS levels (``grey.luminance`` in the CIFARGS builder): float64 arithmetic on the
  256 decoded levels, rounded half to even.
- 16-bit images use the same arithmetic on their 65536 levels.
- Floating images in ``[0, 1]`` are converted in their own precision (float32 for half precision), unrounded and
  differentiable. Values within the guard's slack outside ``[0, 1]`` are clamped first (the sRGB curve is defined
  on ``[0, 1]`` only); values beyond it raise, since normalised input would be silently wrong, unless
  ``check_range=False``, which clamps every floating input.

torchvision's ``Grayscale`` differs: ITU-R BT.601 weights (0.2989, 0.587, 0.114) on the encoded values, and 8-bit
results truncated rather than rounded.
"""

import functools
import numbers
from typing import Any

import PIL.Image
import torch
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as F

from lossymgaug._common import check_unit_range
from lossymgaug._common import dispatch
from lossymgaug._common import GivenParamsTransform
from lossymgaug._common import is_image

__all__ = [
    "LUMINANCE_WEIGHTS",
    "LuminanceGrayscale",
    "RandomLuminanceGrayscale",
    "rgb_to_luminance_grayscale",
]

LUMINANCE_WEIGHTS = (0.2126, 0.7152, 0.0722)  # IEC 61966-2-1
_PIL_MODES = ("L", "RGB")
_INTEGER_DTYPES = (torch.uint8, torch.uint16)
_WORK_DTYPES = (torch.float32, torch.float64)


def _srgb_decode(v: torch.Tensor) -> torch.Tensor:
    """sRGB-encoded values in [0, 1] -> linear light in [0, 1]."""
    return torch.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def _srgb_encode(y: torch.Tensor) -> torch.Tensor:
    """Linear light in [0, 1] -> sRGB-encoded values in [0, 1].

    The power branch's gradient is infinite at ``y = 0``, which only pure black reaches; the clamps before it pass no
    gradient there, so none reaches the input.
    """
    return torch.where(y <= 0.0031308, 12.92 * y, 1.055 * y ** (1 / 2.4) - 0.055)


@functools.lru_cache(maxsize=8)
def _decoded_levels(levels: int, device: torch.device) -> torch.Tensor:
    """Linear light of every integer level ``0 .. levels - 1``, in float64."""
    with torch.inference_mode(False):
        return _srgb_decode(torch.arange(levels, dtype=torch.float64, device=device) / (levels - 1))


def _luminance(r: torch.Tensor, g: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Relative luminance of linear-light channels, clamped to [0, 1] against rounding."""
    kr, kg, kb = LUMINANCE_WEIGHTS
    return (r * kr + g * kg + b * kb).clamp(0.0, 1.0)


def _grayscale_tensor(image: torch.Tensor, num_output_channels: int, check_range: bool) -> torch.Tensor:
    """Kernel for plain tensors of shape ``(..., 1 or 3, H, W)``."""
    if image.ndim < 3 or image.shape[-3] not in (1, 3):
        raise ValueError(f"Expected a tensor of shape (..., 1 or 3, H, W), got {tuple(image.shape)}.")
    dtype = image.dtype
    if not (dtype.is_floating_point or dtype in _INTEGER_DTYPES):
        raise TypeError(f"Unsupported image dtype {dtype}; expected a floating dtype, uint8 or uint16.")
    if image.shape[-3] == 1:
        grey = image.clone()
    elif dtype.is_floating_point:
        if check_range:
            check_unit_range(image, reject_nan=False, remedy="Apply it before Normalize, or pass check_range=False.")
        work = dtype if dtype in _WORK_DTYPES else torch.float32
        r, g, b = _srgb_decode(image.to(work).clamp(0.0, 1.0)).unbind(-3)
        grey = _srgb_encode(_luminance(r, g, b)).unsqueeze(-3).to(dtype)
    else:
        top = torch.iinfo(dtype).max
        levels = _decoded_levels(top + 1, image.device)
        r, g, b = (levels[c.long()] for c in image.unbind(-3))
        grey = (_srgb_encode(_luminance(r, g, b)) * top).round_().to(dtype).unsqueeze(-3)
    if num_output_channels == 3:
        return grey.expand(*grey.shape[:-3], 3, *grey.shape[-2:]).contiguous()
    return grey


def _check_channels(num_output_channels: Any) -> int:
    """Return ``num_output_channels`` if it is 1 or 3, or raise."""
    if isinstance(num_output_channels, bool) or num_output_channels not in (1, 3):
        raise ValueError(f"num_output_channels must be 1 or 3, got {num_output_channels!r}.")
    return int(num_output_channels)


def _grayscale_pil(image: PIL.Image.Image, num_output_channels: int, check_range: bool) -> PIL.Image.Image:
    """Kernel for PIL images of mode ``L`` or ``RGB``."""
    if image.mode not in _PIL_MODES:
        raise TypeError(f"Unsupported PIL mode {image.mode!r}; convert to one of {', '.join(_PIL_MODES)} first.")
    out = _grayscale_tensor(F.pil_to_tensor(image), num_output_channels, check_range)
    return F.to_pil_image(out, mode="L" if num_output_channels == 1 else "RGB")


def rgb_to_luminance_grayscale(inpt: Any, num_output_channels: int = 1, *, check_range: bool = True) -> Any:
    """Convert RGB images to grey by linear-light luminance (module docstring).

    Accepts tensors of shape ``(..., 1 or 3, H, W)`` (floating, uint8 or uint16), ``tv_tensors.Image``,
    ``tv_tensors.Video`` and PIL images of mode ``L`` or ``RGB``; the output has the input's type and dtype and
    ``num_output_channels`` (1 or 3) identical channels. Single-channel inputs are already grey and are copied
    unchanged. Floating inputs are clamped to ``[0, 1]`` first, where the sRGB curve is defined; with
    ``check_range`` (default), inputs beyond the range guard's slack (typically normalised tensors) raise instead.
    """
    channels = _check_channels(num_output_channels)
    return dispatch(
        inpt,
        lambda t: _grayscale_tensor(t, channels, check_range),
        lambda p: _grayscale_pil(p, channels, check_range),
        "rgb_to_luminance_grayscale",
    )


def _num_channels(inpt: Any) -> int:
    """Channel count of an image input."""
    if isinstance(inpt, PIL.Image.Image):
        return 1 if inpt.mode == "L" else 3
    return int(inpt.shape[-3]) if inpt.ndim >= 3 else 1


class LuminanceGrayscale(v2.Transform):
    """Convert images and videos to grey by linear-light luminance, like torchvision's ``Grayscale``.

    Masks, bounding boxes and keypoints pass through unchanged.

    Args:
        num_output_channels: 1 (default) or 3 identical channels.
        check_range: Raise on floating inputs beyond the range guard's slack around ``[0, 1]`` (default), instead
            of clamping them silently.
    """

    def __init__(self, num_output_channels: int = 1, *, check_range: bool = True) -> None:
        super().__init__()
        self.num_output_channels = _check_channels(num_output_channels)
        self.check_range = bool(check_range)

    def transform(self, inpt: Any, params: dict[str, Any]) -> Any:
        """Convert images and videos; pass everything else through."""
        if not is_image(inpt):
            return inpt
        return rgb_to_luminance_grayscale(inpt, self.num_output_channels, check_range=self.check_range)


class RandomLuminanceGrayscale(GivenParamsTransform):
    """With probability ``p``, convert images and videos to grey by linear-light luminance, like ``RandomGrayscale``.

    The output keeps each input's number of channels. The decision is one ``torch.rand(1) < p`` draw per call, the
    same draw torchvision's ``RandomGrayscale`` makes, so under the same seed both convert the same calls.
    ``transform(*inputs, apply=True)`` (or ``False``) decides instead and draws nothing.

    Args:
        p: Probability of converting, in ``[0, 1]`` (default 0.1).
        check_range: As for ``LuminanceGrayscale``.
    """

    def __init__(self, p: float = 0.1, *, check_range: bool = True) -> None:
        super().__init__()
        self.check_range = bool(check_range)
        if isinstance(p, bool) or not isinstance(p, numbers.Real) or not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be a probability in [0, 1], got {p!r}.")
        self.p = float(p)

    def draw_params(self, flat_inputs: list[Any]) -> dict[str, Any]:
        """Draw whether this call converts."""
        return {"apply": bool(torch.rand(1) < self.p)}

    def check_given(self, given: dict[str, Any]) -> dict[str, Any]:
        """A given ``apply``, True or False."""
        if set(given) != {"apply"} or not isinstance(given["apply"], bool):
            raise TypeError(f"RandomLuminanceGrayscale takes apply=True or apply=False per call, got {given!r}.")
        return {"apply": given["apply"]}

    def transform(self, inpt: Any, params: dict[str, Any]) -> Any:
        """Convert images and videos when drawn; pass everything else through."""
        if not params["apply"] or not is_image(inpt):
            return inpt
        return rgb_to_luminance_grayscale(inpt, _num_channels(inpt), check_range=self.check_range)
