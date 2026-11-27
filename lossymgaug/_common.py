"""Helpers shared by the transforms: per-call parameters, image-type dispatch, dtypes, the range guard, clip bounds."""

import contextvars
import math
import numbers
from collections.abc import Callable
from collections.abc import Sequence
from typing import Any

import PIL.Image
import torch
from torchvision import tv_tensors
from torchvision.transforms import v2

# Floating images are expected in [0, 1] up to this slack. Measured on
# ImageNette (``experiments/clip_guard_probe.py``), it admits the overshoot of
# every float BICUBIC resize (at most 0.076 down, 0.132 up from 32 px to 224)
# and of all but 0.3% of float LANCZOS upscales (up to 0.229). Synthetic
# saturated detail can overshoot more (0.27 for binary noise upscaled 32 ->
# 224): such inputs need clip=False or value_range. It rejects most normalised
# tensors, as a heuristic: a normalised crop whose pixels all lie near the top
# of the range normalises into [0, 1] and passes
# (``experiments/clip_guard_probe.py``).
FLOAT_RANGE_SLACK = 0.2
INTEGER_DTYPES = (torch.uint8, torch.uint16)
WORK_DTYPES = (torch.float32, torch.float64)
# Per-channel ``(lows, highs)`` for ``clip``; length 1 for scalar bounds.
ValueRange = tuple[tuple[float, ...], tuple[float, ...]]


def is_image(inpt: Any) -> bool:
    """Whether a transform should treat ``inpt`` as an image: PIL, ``Image``, ``Video`` or a plain tensor."""
    return isinstance(inpt, (PIL.Image.Image, tv_tensors.Image, tv_tensors.Video)) or (
        isinstance(inpt, torch.Tensor) and not isinstance(inpt, tv_tensors.TVTensor)
    )


def dispatch(
    inpt: Any,
    tensor_kernel: Callable[[torch.Tensor], torch.Tensor],
    pil_kernel: Callable[[PIL.Image.Image], PIL.Image.Image],
    name: str,
) -> Any:
    """Apply the kernel for ``inpt``'s type; ``Image`` and ``Video`` are unwrapped and wrapped back."""
    if isinstance(inpt, PIL.Image.Image):
        return pil_kernel(inpt)
    if isinstance(inpt, (tv_tensors.Image, tv_tensors.Video)):
        out = tensor_kernel(inpt.as_subclass(torch.Tensor))
        return tv_tensors.wrap(out, like=inpt)  # pyright: ignore[reportCallIssue]  (``like`` is keyword-only at run time)
    if isinstance(inpt, tv_tensors.TVTensor):
        raise TypeError(f"{name} applies to images, not {type(inpt).__name__}.")
    if isinstance(inpt, torch.Tensor):
        return tensor_kernel(inpt)
    raise TypeError(f"Expected a tensor or a PIL image, got {type(inpt).__name__}.")


def check_unit_range(image: torch.Tensor, *, reject_nan: bool, remedy: str) -> None:
    """Raise if floating ``image`` lies outside ``[0, 1]`` beyond the slack (or holds NaN, if ``reject_nan``)."""
    if not image.dtype.is_floating_point or image.numel() == 0:
        return
    lowest, highest = image.amin().item(), image.amax().item()
    if math.isnan(lowest) or math.isnan(highest):
        if reject_nan:
            raise ValueError(f"Got NaN pixels; they would spread over the whole plane. {remedy}")
        return
    if lowest < -FLOAT_RANGE_SLACK or highest > 1 + FLOAT_RANGE_SLACK:
        raise ValueError(
            f"Expected floating images in [0, 1], got values in [{lowest:.3g}, {highest:.3g}] "
            f"(normalised input?). {remedy}"
        )


def check_clip_input(image: torch.Tensor, value_range: ValueRange | None, *, remedy: str) -> None:
    """Checks before ``clip``: the ``[0, 1]`` guard without ``value_range``, NaN rejected either way."""
    if value_range is None:
        check_unit_range(image, reject_nan=True, remedy=remedy)
    elif image.dtype.is_floating_point and image.isnan().any():
        raise ValueError("Got NaN pixels; they would spread over the whole plane. Pass clip=False to keep them.")


def work_dtype(dtype: torch.dtype) -> torch.dtype:
    """Floating dtype to compute in: float32 and float64 as they are, others in float32; or raise."""
    if dtype.is_floating_point:
        return dtype if dtype in WORK_DTYPES else torch.float32
    if dtype in INTEGER_DTYPES:
        return torch.float32
    raise TypeError(f"Unsupported image dtype {dtype}; expected a floating dtype, uint8 or uint16.")


def _bound_values(bound: Any) -> tuple[float, ...]:
    """One side of ``value_range`` (a real number, a sequence or a tensor of them) as a tuple of floats."""
    if isinstance(bound, torch.Tensor):
        bound = bound.flatten().tolist()
    values = tuple(bound) if isinstance(bound, Sequence) and not isinstance(bound, str) else (bound,)
    if not values or any(isinstance(v, bool) or not isinstance(v, numbers.Real) for v in values):
        raise TypeError(f"value_range bounds must be real numbers or sequences of them, got {bound!r}.")
    return tuple(float(v) for v in values)


def check_value_range(value_range: Any, clip: bool) -> ValueRange | None:
    """Return ``value_range`` as per-channel ``(lows, highs)`` (length 1 for scalar bounds), or raise."""
    if value_range is None:
        return None
    if not clip:
        raise ValueError("value_range sets the bounds clip clamps to; it needs clip=True.")
    if isinstance(value_range, str) or not isinstance(value_range, Sequence) or len(value_range) != 2:
        raise ValueError(f"value_range must be a (low, high) pair, got {value_range!r}.")
    lows, highs = (_bound_values(b) for b in value_range)
    if len(lows) != len(highs):
        if len(lows) == 1:
            lows = lows * len(highs)
        elif len(highs) == 1:
            highs = highs * len(lows)
        else:
            raise ValueError(f"value_range bounds have {len(lows)} and {len(highs)} channels.")
    if not all(math.isfinite(lo) and math.isfinite(hi) and lo < hi for lo, hi in zip(lows, highs, strict=True)):
        raise ValueError(f"value_range needs finite bounds with low < high in every channel, got {value_range!r}.")
    return lows, highs


def clip_bounds(image: torch.Tensor, value_range: ValueRange | None, work: torch.dtype) -> tuple[Any, Any]:
    """Bounds ``clip`` clamps to: floats, or per-channel ``(C, 1, 1)`` tensors in ``work``.

    Without ``value_range``: ``[0, 1]`` for floating images, ``[0, max]`` for integer ones.
    """
    if value_range is None:
        return 0.0, (1.0 if image.dtype.is_floating_point else float(torch.iinfo(image.dtype).max))
    lows, highs = value_range
    if len(lows) == 1:
        return lows[0], highs[0]
    if image.ndim < 3 or image.shape[-3] != len(lows):
        raise ValueError(
            f"value_range has bounds for {len(lows)} channels; got an image of shape {tuple(image.shape)}."
        )
    shape = (len(lows), 1, 1)
    low_bounds = torch.tensor(lows, dtype=work, device=image.device).reshape(shape)
    high_bounds = torch.tensor(highs, dtype=work, device=image.device).reshape(shape)
    return low_bounds, high_bounds


def finish(out: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Floating results in the input's dtype; integer results rounded and clamped."""
    if dtype.is_floating_point:
        return out.to(dtype)
    return out.round_().clamp_(0, torch.iinfo(dtype).max).to(dtype)


# The parameters given to the call of ``GivenParamsTransform.forward`` in progress, with the transform they belong to.
_GIVEN_PARAMS: contextvars.ContextVar[tuple[Any, dict[str, Any]] | None] = contextvars.ContextVar(
    "lossymgaug_given_params", default=None
)


class GivenParamsTransform(v2.Transform):
    """A v2 transform whose randomly drawn parameters can instead be given per call, as keyword arguments.

    ``transform(*inputs)`` draws them (``draw_params``), as any v2 transform does; ``transform(*inputs, name=value)``
    uses the given values (checked by ``check_given``) and draws nothing. ``forward`` only routes the keyword
    arguments: flattening the inputs and choosing which to transform stay torchvision's.
    """

    def forward(self, *inputs: Any, **given: Any) -> Any:
        """Apply the transform, with the drawn parameters replaced by ``given`` if any."""
        if not given:
            return super().forward(*inputs)
        token = _GIVEN_PARAMS.set((self, self.check_given(given)))
        try:
            return super().forward(*inputs)
        finally:
            _GIVEN_PARAMS.reset(token)

    def make_params(self, flat_inputs: list[Any]) -> dict[str, Any]:
        """The parameters given to this call, or freshly drawn ones."""
        given = _GIVEN_PARAMS.get()
        if given is not None and given[0] is self:
            return given[1]
        return self.draw_params(flat_inputs)

    def draw_params(self, flat_inputs: list[Any]) -> dict[str, Any]:
        """Draw the parameters of one call."""
        raise NotImplementedError

    def check_given(self, given: dict[str, Any]) -> dict[str, Any]:
        """Validate the keyword arguments of one call and return them as the parameters ``transform`` expects."""
        raise NotImplementedError
