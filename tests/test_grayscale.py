"""Contracts of the linear-light luminance greyscale (CIFARGS conversion)."""

import numpy as np
import PIL.Image
import pytest
import torch
from torchvision import tv_tensors
from torchvision.transforms import v2

from lossymgaug import LuminanceGrayscale
from lossymgaug import RandomLuminanceGrayscale
from lossymgaug import rgb_to_luminance_grayscale


def _decode(v):
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def _reference_levels(rgb: np.ndarray, top: int) -> np.ndarray:
    """The documented conversion by a route that never re-encodes: the output level is the one whose half-level
    interval, decoded to linear light, holds the luminance."""
    y = _decode(rgb.astype(np.float64) / top) @ np.array([0.2126, 0.7152, 0.0722])
    thresholds = _decode((np.arange(top) + 0.5) / top)
    return np.searchsorted(thresholds, y, side="right")


def _rgb(shape, seed, dtype=torch.uint8):
    g = torch.Generator().manual_seed(seed)
    if dtype.is_floating_point:
        return torch.rand(shape, generator=g, dtype=dtype)
    return torch.randint(0, torch.iinfo(dtype).max + 1, shape, generator=g, dtype=torch.int64).to(dtype)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.uint16], ids=["uint8", "uint16"])
def test_integer_images_follow_the_documented_conversion(dtype):
    top = torch.iinfo(dtype).max
    x = _rgb((3, 300, 400), 0, dtype)
    x[:, 0, :256] = torch.arange(256).to(dtype)  # dark ramps, where the linear sRGB branch applies
    x[:, 1, :3] = torch.tensor([[0, top, 0], [top, 0, 0], [0, 0, top]]).to(dtype)
    expected = _reference_levels(x.permute(1, 2, 0).numpy().astype(np.int64), top)
    assert np.array_equal(rgb_to_luminance_grayscale(x)[0].numpy().astype(np.int64), expected)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.uint16], ids=["uint8", "uint16"])
def test_neutral_greys_map_to_themselves(dtype):
    levels = torch.arange(torch.iinfo(dtype).max + 1).to(dtype)
    grey = levels.reshape(1, 1, -1).expand(3, 1, -1)
    assert torch.equal(rgb_to_luminance_grayscale(grey)[0, 0], levels)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.float16], ids=["float32", "float64", "float16"])
def test_floating_images_agree_with_the_8bit_levels_before_rounding(dtype):
    x8 = _rgb((3, 64, 64), 1)
    levels = rgb_to_luminance_grayscale(x8).double()
    out = rgb_to_luminance_grayscale(x8.to(dtype) / 255)
    assert out.dtype == dtype
    tolerance = 0.5 + (0.2 if dtype == torch.float16 else 1e-3)
    assert (out.double() * 255 - levels).abs().max() <= tolerance


def _kinds():
    rgb = _rgb((3, 5, 7), 2)
    return {
        "tensor": rgb,
        "batch": _rgb((2, 3, 5, 7), 3),
        "image": tv_tensors.Image(rgb),
        "video": tv_tensors.Video(_rgb((4, 3, 5, 7), 4)),
        "pil-rgb": PIL.Image.fromarray(rgb.permute(1, 2, 0).numpy(), mode="RGB"),
    }


@pytest.mark.parametrize("kind", list(_kinds()))
@pytest.mark.parametrize("channels", [1, 3])
def test_every_input_kind_gets_identical_output_channels_and_keeps_its_type(kind, channels):
    inpt = _kinds()[kind]
    out = LuminanceGrayscale(num_output_channels=channels)(inpt)
    assert type(out) is type(inpt)
    if isinstance(inpt, PIL.Image.Image):
        assert out.mode == ("L" if channels == 1 else "RGB")
        out = torch.from_numpy(np.array(out)).reshape(5, 7, channels).permute(2, 0, 1)
        reference = rgb_to_luminance_grayscale(torch.from_numpy(np.array(inpt)).permute(2, 0, 1))
    else:
        reference = rgb_to_luminance_grayscale(inpt.as_subclass(torch.Tensor))
    assert out.shape[-3] == channels
    assert torch.equal(out, reference.expand_as(out))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32], ids=["uint8", "float32"])
def test_cuda_gives_the_cpu_result(dtype):
    x = _rgb((2, 3, 64, 64), 8, dtype)
    cpu = rgb_to_luminance_grayscale(x)
    cuda = rgb_to_luminance_grayscale(x.cuda())
    assert cuda.device.type == "cuda"
    torch.testing.assert_close(cuda.cpu(), cpu, rtol=0, atol=0 if dtype == torch.uint8 else 1e-6)


def test_single_channel_inputs_are_copied_unchanged():
    x = _rgb((2, 1, 5, 7), 5)
    out = rgb_to_luminance_grayscale(x)
    assert torch.equal(out, x)
    assert out.data_ptr() != x.data_ptr()
    assert torch.equal(rgb_to_luminance_grayscale(x, 3), x.expand(2, 3, 5, 7))
    pil = PIL.Image.fromarray(x[0, 0].numpy(), mode="L")
    assert np.array_equal(np.array(rgb_to_luminance_grayscale(pil)), x[0, 0].numpy())


def test_random_variant_converts_the_same_calls_as_torchvision_and_keeps_channels():
    x = tv_tensors.Image(_rgb((3, 6, 6), 6))
    converted = {}
    for name, transform in (("ours", RandomLuminanceGrayscale(p=0.4)), ("torchvision", v2.RandomGrayscale(p=0.4))):
        with torch.random.fork_rng():
            torch.manual_seed(0)
            outs = [transform(x) for _ in range(60)]
        assert all(o.shape == x.shape for o in outs)
        converted[name] = [not torch.equal(o, x) for o in outs]
    assert converted["ours"] == converted["torchvision"]
    assert 10 < sum(converted["ours"]) < 50


def test_masks_and_boxes_pass_through():
    image = tv_tensors.Image(_rgb((3, 8, 8), 7))
    mask = tv_tensors.Mask(torch.ones(8, 8, dtype=torch.uint8))
    boxes = tv_tensors.BoundingBoxes(torch.tensor([[1, 1, 4, 4]]), format="XYXY", canvas_size=(8, 8))
    out_image, out_mask, out_boxes = LuminanceGrayscale()(image, mask, boxes)
    assert out_image.shape == (1, 8, 8)
    assert torch.equal(out_mask, mask)
    assert torch.equal(out_boxes, boxes)


def test_gradients_stay_finite_at_black_white_and_the_curve_joins():
    x = torch.tensor([0.0, 1.0, 0.04045, 0.0031308, 1e-6, 0.5], dtype=torch.float64)
    x = x.reshape(1, 1, 6).expand(3, 1, 6).clone().requires_grad_(True)
    rgb_to_luminance_grayscale(x).sum().backward()
    assert torch.isfinite(x.grad).all()
    assert (x.grad[..., 2:] > 0).all()  # torch's clamp passes no gradient at exactly 0 and 1


@pytest.mark.parametrize(
    ("call", "error"),
    [
        (lambda: LuminanceGrayscale(num_output_channels=2), ValueError),
        (lambda: LuminanceGrayscale(num_output_channels=True), ValueError),
        (lambda: RandomLuminanceGrayscale(p=1.5), ValueError),
        (lambda: rgb_to_luminance_grayscale(torch.rand(2, 4, 4)), ValueError),
        (lambda: rgb_to_luminance_grayscale(torch.zeros(3, 4, 4, dtype=torch.int32)), TypeError),
        (lambda: rgb_to_luminance_grayscale(PIL.Image.new("CMYK", (4, 4))), TypeError),
        (lambda: rgb_to_luminance_grayscale(torch.rand(3, 4, 4) * 2 - 1), ValueError),
        (lambda: rgb_to_luminance_grayscale(tv_tensors.Mask(torch.zeros(3, 4, 4))), TypeError),
    ],
    ids=["channels-2", "channels-bool", "p", "two-channels", "int32", "cmyk", "normalised", "mask"],
)
def test_invalid_arguments_are_rejected(call, error):
    with pytest.raises(error):
        call()


def test_the_decision_given_per_call_replaces_the_draw_and_consumes_no_randomness():
    image = tv_tensors.Image(_rgb((3, 6, 6), 9))
    with torch.random.fork_rng():
        state = torch.get_rng_state()
        forced = RandomLuminanceGrayscale(p=0.0)(image, apply=True)
        skipped = RandomLuminanceGrayscale(p=1.0)(image, apply=False)
        assert torch.equal(torch.get_rng_state(), state)
    assert torch.equal(forced, rgb_to_luminance_grayscale(image, 3))
    assert torch.equal(skipped, image)
    with pytest.raises(TypeError):
        RandomLuminanceGrayscale()(image, apply=1)


def test_check_range_false_clamps_instead_of_raising_in_the_functional_and_both_transforms():
    x = _rgb((3, 6, 6), 10, torch.float32) * 2 - 0.5  # [-0.5, 1.5]: beyond the guard
    expected = rgb_to_luminance_grayscale(x.clamp(0, 1))
    with pytest.raises(ValueError, match="check_range"):
        rgb_to_luminance_grayscale(x)
    assert torch.equal(rgb_to_luminance_grayscale(x, check_range=False), expected)
    assert torch.equal(LuminanceGrayscale(check_range=False)(x), expected)
    assert torch.equal(RandomLuminanceGrayscale(check_range=False)(x, apply=True), expected.expand(3, 6, 6))
