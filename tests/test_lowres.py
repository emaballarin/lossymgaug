"""Contracts of the least-squares low-resolution simulation."""

import PIL.Image
import pytest
import torch
from torchvision import tv_tensors
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as F
from torchvision.transforms.v2 import InterpolationMode

from lossymgaug import low_resolution_size
from lossymgaug import resampling_operators
from lossymgaug import simulate_low_resolution
from lossymgaug import SimulateLowResolution
from lossymgaug import SUPPORTED_INTERPOLATIONS

MODES = pytest.mark.parametrize("mode", SUPPORTED_INTERPOLATIONS, ids=lambda m: m.name)
# Non-square, non-integer ratios, so a transposed axis or a rounding slip shows.
SHAPE = (3, 41, 29)
SCALE = 0.37


def _rand(shape, seed, dtype=torch.float64):
    return torch.rand(shape, generator=torch.Generator().manual_seed(seed), dtype=dtype)


def _low(x, scale, mode):
    """The low-resolution image, built from the public per-axis operators."""
    h, w = x.shape[-2:]
    lh, lw = low_resolution_size(h, scale), low_resolution_size(w, scale)
    d_h, _ = resampling_operators(h, lh, mode)
    d_w, _ = resampling_operators(w, lw, mode)
    return d_h @ x @ d_w.mT


# Second row: a 1-pixel low-resolution side on one axis, 2 pixels on the other.
SHAPES_SCALES = pytest.mark.parametrize(("shape", "scale"), [(SHAPE, SCALE), ((2, 9, 4), 0.2)], ids=["main", "tiny"])


@MODES
@SHAPES_SCALES
def test_output_is_torchvision_resize_of_the_low_resolution_image(mode, shape, scale):
    x = _rand(shape, 0)
    low = _low(x, scale, mode)
    expected = F.resize(low, list(shape[-2:]), interpolation=mode, antialias=True)
    torch.testing.assert_close(simulate_low_resolution(x, scale, mode, clip=False), expected, rtol=0, atol=1e-12)


@MODES
@pytest.mark.parametrize("clip", [False, True], ids=["exact", "clip"])
def test_reapplying_at_the_same_scale_changes_nothing(mode, clip):
    once = simulate_low_resolution(_rand(SHAPE, 1), SCALE, mode, clip=clip, clip_output=False)
    twice = simulate_low_resolution(once, SCALE, mode, clip=clip, clip_output=False)
    torch.testing.assert_close(twice, once, rtol=0, atol=1e-12)


@MODES
@SHAPES_SCALES
def test_residual_is_orthogonal_to_every_low_resolution_upscaling(mode, shape, scale):
    """Least-squares optimality: no upscaled low-resolution image fits x better."""
    x = _rand(shape, 2)
    residual = x - simulate_low_resolution(x, scale, mode, clip=False)
    h, w = shape[-2:]
    _, u_h = resampling_operators(h, low_resolution_size(h, scale), mode)
    _, u_w = resampling_operators(w, low_resolution_size(w, scale), mode)
    probes = u_h @ _rand((8, 1, u_h.shape[1], u_w.shape[1]), 3) @ u_w.mT
    inner = (probes * residual).sum(dim=(-2, -1))
    assert inner.abs().max() < 1e-12 * residual.norm()


def test_scale_one_is_the_identity():
    x = _rand(SHAPE, 4, torch.float32)
    assert torch.equal(simulate_low_resolution(x, 1.0), x)


@pytest.mark.parametrize(
    "shape", [(1, 23, 31), (3, 23, 31), (2, 3, 23, 31), (4, 3, 23, 31)], ids=["grey", "rgb", "batch", "video"]
)
def test_every_channel_and_leading_index_is_processed_alone(shape):
    x = _rand(shape, 5, torch.float32)
    out = simulate_low_resolution(x, SCALE)
    flat_x, flat_out = x.reshape(-1, *shape[-2:]), out.reshape(-1, *shape[-2:])
    for plane, result in zip(flat_x, flat_out, strict=True):
        torch.testing.assert_close(result, simulate_low_resolution(plane, SCALE), rtol=0, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.uint16])
def test_integer_images_round_and_clamp_the_float_result(dtype):
    top = torch.iinfo(dtype).max
    # Hard 0/top edges overshoot under BICUBIC, so clamping is exercised at both ends.
    x = ((_rand(SHAPE, 6) > 0.5) * top).to(dtype)
    out = simulate_low_resolution(x, SCALE, clip=False)
    reference = simulate_low_resolution(x.to(torch.float32), SCALE, clip=False)
    assert out.dtype == dtype
    assert (reference > top).any() and (reference < 0).any()
    assert torch.equal(out, reference.round().clamp(0, top).to(dtype))


@pytest.mark.parametrize("pil_mode", ["L", "RGB"])
def test_pil_images_match_the_uint8_tensor_path(pil_mode):
    x = (_rand(SHAPE, 7) * 255).to(torch.uint8)
    x = x[:1] if pil_mode == "L" else x
    out = simulate_low_resolution(F.to_pil_image(x, mode=pil_mode), SCALE)
    assert isinstance(out, PIL.Image.Image) and out.mode == pil_mode
    assert torch.equal(F.pil_to_tensor(out), simulate_low_resolution(x, SCALE))


def test_v2_pipeline_degrades_images_only_and_draws_scale_from_global_rng():
    image = tv_tensors.Image((_rand(SHAPE, 8) * 255).to(torch.uint8))
    video = tv_tensors.Video(_rand((2, *SHAPE), 9, torch.float32))
    mask = tv_tensors.Mask(torch.ones(SHAPE[-2:], dtype=torch.uint8))
    boxes = tv_tensors.BoundingBoxes([[1, 2, 10, 20]], format="XYXY", canvas_size=SHAPE[-2:])
    transform = v2.Compose([SimulateLowResolution((0.2, 0.6))])

    torch.manual_seed(10)
    scale = transform.transforms[0].make_params([])["scale"]
    torch.manual_seed(10)
    out = transform({"image": image, "video": video, "mask": mask, "boxes": boxes})

    assert 0.2 <= scale <= 0.6
    assert type(out["image"]) is tv_tensors.Image and type(out["video"]) is tv_tensors.Video
    assert torch.equal(out["image"], simulate_low_resolution(image, scale))
    assert torch.equal(out["video"], simulate_low_resolution(video, scale))
    assert out["mask"] is mask and out["boxes"] is boxes


def test_output_is_differentiable_in_the_input():
    x = _rand((1, 7, 6), 11).requires_grad_()
    assert torch.autograd.gradcheck(lambda t: simulate_low_resolution(t, 0.5, clip=False), (x,))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_matches_cpu():
    x = _rand(SHAPE, 12, torch.float32)
    out = simulate_low_resolution(x.cuda(), SCALE)
    assert out.device.type == "cuda"
    torch.testing.assert_close(out.cpu(), simulate_low_resolution(x, SCALE), rtol=0, atol=1e-5)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"scale": 0.0}, ValueError),
        ({"scale": 1.5}, ValueError),
        ({"scale": (0.6, 0.2)}, ValueError),
        ({"scale": True}, TypeError),
        ({"scale": 0.5, "interpolation": InterpolationMode.NEAREST}, ValueError),
        ({"scale": 0.5, "smoothing": -0.1}, ValueError),
        ({"scale": 0.5, "smoothing": float("nan")}, ValueError),
        ({"scale": 0.5, "smoothing": 1e7}, ValueError),
        ({"scale": 0.5, "downscale": "area"}, ValueError),
        ({"scale": 0.5, "downscale": "resize", "smoothing": 0.5}, ValueError),
        ({"scale": 0.5, "clip": False, "value_range": (0.0, 1.0)}, ValueError),
        ({"scale": 0.5, "value_range": (1.0, 0.0)}, ValueError),
        ({"scale": 0.5, "value_range": (0.0, float("inf"))}, ValueError),
        ({"scale": 0.5, "value_range": ((0.0, 0.0), (1.0, 1.0, 1.0))}, ValueError),
        ({"scale": 0.5, "value_range": (0.0, 0.5, 1.0)}, ValueError),
        ({"scale": 0.5, "value_range": ("0", 1.0)}, TypeError),
    ],
    ids=[
        "zero",
        "above-one",
        "reversed-range",
        "bool",
        "nearest",
        "negative-smoothing",
        "nan-smoothing",
        "huge-smoothing",
        "unknown-downscale",
        "smoothing-with-resize",
        "value-range-without-clip",
        "value-range-reversed",
        "value-range-infinite",
        "value-range-channel-mismatch",
        "value-range-not-a-pair",
        "value-range-not-numbers",
    ],
)
def test_invalid_arguments_are_rejected(kwargs, error):
    with pytest.raises(error):
        SimulateLowResolution(**kwargs)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_operators_first_built_under_inference_mode_still_support_autograd(dtype):
    x = _rand((1, 19, 17), 13, dtype)  # shape used by no other test, so the operator cache is cold
    with torch.inference_mode():
        simulate_low_resolution(x, 0.41)
    leaf = x.clone().requires_grad_()
    simulate_low_resolution(leaf, 0.41).sum().backward()
    assert leaf.grad is not None and leaf.grad.abs().sum() > 0


@pytest.mark.parametrize("mode", [InterpolationMode.BILINEAR, InterpolationMode.BICUBIC], ids=lambda m: m.name)
@pytest.mark.parametrize(("dtype", "top"), [(torch.float64, 1.0), (torch.uint8, 255)], ids=["float", "uint8"])
def test_clip_keeps_the_low_resolution_image_in_range_and_the_round_trip_exact(mode, dtype, top):
    # Hard 0/top edges make the least-squares low-resolution image leave the range.
    x = ((_rand(SHAPE, 14) > 0.5) * top).to(dtype)
    work = torch.float64 if dtype.is_floating_point else torch.float32
    h, w = SHAPE[-2:]
    d_h, _ = resampling_operators(h, low_resolution_size(h, SCALE), mode, dtype=work)
    d_w, _ = resampling_operators(w, low_resolution_size(w, SCALE), mode, dtype=work)
    unclipped = d_h @ x.to(work) @ d_w.mT
    assert (unclipped < 0).any() and (unclipped > top).any()
    low = unclipped.clamp(0, top)

    out = simulate_low_resolution(x, SCALE, mode, clip_output=False)
    expected = F.resize(low, [h, w], interpolation=mode, antialias=True)
    if dtype.is_floating_point:
        torch.testing.assert_close(out, expected, rtol=0, atol=1e-12)
        torch.testing.assert_close(d_h @ out @ d_w.mT, low, rtol=0, atol=1e-12)
    else:
        assert torch.equal(out, expected.round().clamp(0, top).to(dtype))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half_precision_images_keep_their_dtype(dtype):
    x = _rand(SHAPE, 15, torch.float32)
    out = simulate_low_resolution(x.to(dtype), SCALE)
    assert out.dtype == dtype
    torch.testing.assert_close(out.float(), simulate_low_resolution(x.to(dtype).float(), SCALE).to(dtype).float())


def test_low_resolution_side_rounds_half_up():
    assert [low_resolution_size(n, 0.25) for n in (10, 50, 2)] == [3, 13, 1]


def test_scale_draws_vary_and_stay_in_range():
    torch.manual_seed(16)
    wide = SimulateLowResolution((0.2, 0.6))
    narrow = SimulateLowResolution((0.1, 0.1 + 1e-9))
    wide_draws = [wide.make_params([])["scale"] for _ in range(50)]
    narrow_draws = [narrow.make_params([])["scale"] for _ in range(50)]
    assert len(set(wide_draws)) == 50 and all(0.2 <= s <= 0.6 for s in wide_draws)
    assert all(0.1 <= s <= 0.1 + 1e-9 for s in narrow_draws)


def test_clip_rejects_normalised_floats_instead_of_clamping_them():
    x = v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(_rand(SHAPE, 17, torch.float32))
    with pytest.raises(ValueError, match="clip=False"):
        simulate_low_resolution(x, SCALE)
    out = simulate_low_resolution(x, SCALE, clip=False)
    assert out.amin() < -1 and out.amax() > 1.5


@pytest.mark.parametrize("mode", [InterpolationMode.BILINEAR, InterpolationMode.BICUBIC], ids=lambda m: m.name)
def test_float32_round_trip_is_exact_to_float32_rounding_at_large_sides(mode):
    # 1000 is not a power of two: torchvision's float32 upscale weights differ
    # there from the float64 ones, so D must be the inverse of the U applied.
    x = _rand((1, 1000, 1000), 18, torch.float32)
    scale = 0.95
    out = simulate_low_resolution(x, scale, mode, clip_output=False)
    d, _ = resampling_operators(1000, low_resolution_size(1000, scale), mode, dtype=torch.float32)
    low = (d @ x @ d.mT).clamp(0, 1)
    assert (d @ out @ d.mT - low).abs().max() < 2e-6


def test_clip_rejects_nan_pixels():
    x = _rand(SHAPE, 19, torch.float32)
    x[0, 3, 4] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        simulate_low_resolution(x, SCALE)


def test_clip_also_clamps_at_scale_one():
    x = _rand(SHAPE, 20, torch.float32) * 1.16 - 0.08  # inside the guard's slack, outside [0, 1]
    assert x.amin() < 0 and x.amax() > 1
    assert torch.equal(simulate_low_resolution(x, 1.0), x.clamp(0, 1))
    assert torch.equal(simulate_low_resolution(x, 1.0, clip=False), x)


def _nyquist(n, dtype=torch.float64):
    v = torch.ones(n, dtype=dtype)
    v[1::2] = -1.0
    return v


@pytest.mark.parametrize("mode", [InterpolationMode.BILINEAR, InterpolationMode.BICUBIC], ids=lambda m: m.name)
@pytest.mark.parametrize("clip", [False, True], ids=["exact", "clip"])
def test_resize_downscale_is_the_conventional_pipeline(mode, clip):
    # 6-pixel 0/1 blocks: hard enough edges for BICUBIC's downscale to leave [0, 1].
    x = (_rand((3, 7, 5), 21) > 0.5).double().repeat_interleave(6, -2).repeat_interleave(6, -1)
    h, w = x.shape[-2:]
    low = F.resize(x, [low_resolution_size(h, SCALE), low_resolution_size(w, SCALE)], interpolation=mode)
    if mode is InterpolationMode.BICUBIC:
        assert (low < 0).any() and (low > 1).any()
    low = low.clamp(0, 1) if clip else low
    expected = F.resize(low, [h, w], interpolation=mode)
    out = simulate_low_resolution(x, SCALE, mode, clip, downscale="resize", clip_output=False)
    torch.testing.assert_close(out, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("mode", [InterpolationMode.BILINEAR, InterpolationMode.BICUBIC], ids=lambda m: m.name)
@pytest.mark.parametrize(
    ("size", "low"),
    [(61, 23), (9, 2), (4, 1), (5, 5), (1100, 700), (900, 899)],
    ids=["main", "low-2", "low-1", "unreduced", "banded", "banded-partial-block"],
)
def test_smoothed_downscale_follows_its_documented_formula(mode, size, low):
    kappa = 0.7
    _, up = resampling_operators(size, low, mode)
    normal = up.T @ up
    if 1 < low < size:
        diff = torch.diff(torch.eye(low, dtype=torch.float64), dim=0)
        penalty, v = diff.T @ diff, _nyquist(low)
        normal = normal + kappa * (v @ normal @ v) / (v @ penalty @ v) * penalty
    # A 1-pixel side has nothing to penalise; an unreduced side has no downscale to regularise.
    expected = torch.linalg.solve(normal, up.T)
    down, _ = resampling_operators(size, low, mode, smoothing=kappa)
    torch.testing.assert_close(down, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("kappa", [0.5, 4.0])
def test_smoothing_never_amplifies_and_keeps_constants(kappa):
    down, up = resampling_operators(61, 23, smoothing=kappa)
    projector = up @ down
    torch.testing.assert_close(projector, projector.T, rtol=0, atol=1e-12)
    eigenvalues = torch.linalg.eigvalsh(projector)
    assert eigenvalues.min() > -1e-12 and eigenvalues.max() < 1 + 1e-12
    torch.testing.assert_close(down @ torch.ones(61, dtype=torch.float64), torch.ones(23, dtype=torch.float64))


@pytest.mark.parametrize("kappa", [0.5, 1.0, 4.0])
def test_smoothing_divides_the_nyquist_response_by_about_one_plus_kappa(kappa):
    size, low = 200, 74
    exact, up = resampling_operators(size, low)
    smoothed, _ = resampling_operators(size, low, smoothing=kappa)
    pattern = up @ _nyquist(low)  # exact downscale returns the alternating pattern itself
    interior = slice(low // 4, 3 * low // 4)
    gain = (smoothed @ pattern)[interior].abs().mean() / (exact @ pattern)[interior].abs().mean()
    assert 0.85 <= gain * (1 + kappa) <= 1.0


def test_exact_downscale_recovers_the_small_image_under_smoothing():
    x = _rand(SHAPE, 22)
    h, w = SHAPE[-2:]
    lh, lw = low_resolution_size(h, SCALE), low_resolution_size(w, SCALE)
    out = simulate_low_resolution(x, SCALE, smoothing=1.0, clip_output=False)
    smooth_h, _ = resampling_operators(h, lh, smoothing=1.0)
    smooth_w, _ = resampling_operators(w, lw, smoothing=1.0)
    exact_h, _ = resampling_operators(h, lh)
    exact_w, _ = resampling_operators(w, lw)
    small = (smooth_h @ x @ smooth_w.mT).clamp(0, 1)
    torch.testing.assert_close(exact_h @ out @ exact_w.mT, small, rtol=0, atol=1e-12)
    again = simulate_low_resolution(out, SCALE, smoothing=1.0, clip_output=False)
    assert (again - out).abs().max() > 1e-3  # no longer idempotent


@pytest.mark.parametrize("options", [{"downscale": "resize"}, {"smoothing": 0.5}], ids=["resize", "smoothing"])
def test_transform_passes_its_options_to_the_functional(options):
    x = _rand(SHAPE, 23, torch.float32)
    transform = SimulateLowResolution(SCALE, InterpolationMode.BILINEAR, clip=False, **options)
    expected = simulate_low_resolution(x, SCALE, InterpolationMode.BILINEAR, clip=False, **options)
    assert torch.equal(transform(x), expected)


IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
NORMALISED_LOWS = tuple(-m / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD, strict=True))
NORMALISED_HIGHS = tuple((1 - m) / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD, strict=True))


@pytest.mark.parametrize(
    ("value_range", "per_channel"),
    [((NORMALISED_LOWS, NORMALISED_HIGHS), True), ((min(NORMALISED_LOWS), max(NORMALISED_HIGHS)), False)],
    ids=["per-channel", "scalar"],
)
@pytest.mark.parametrize("shape", [SHAPE, (2, 2, *SHAPE)], ids=["image", "batched-video"])
def test_value_range_clamps_normalised_images_and_skips_the_guard(value_range, per_channel, shape):
    # Hard 0/1 edges, normalised: the least-squares small image leaves every channel's normalised range.
    x = v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)((_rand(shape, 24) > 0.5).double())
    lows, highs = (torch.tensor(b, dtype=torch.float64).reshape(-1, 1, 1) for b in value_range)
    unclipped = _low(x, SCALE, InterpolationMode.BICUBIC)
    low = torch.maximum(torch.minimum(unclipped, highs), lows)
    assert ((unclipped < lows) | (unclipped > highs)).any(), "clipping must bite"
    if per_channel:
        assert all((unclipped[..., c, :, :] > highs[c]).any() for c in range(3))

    out = simulate_low_resolution(x, SCALE, value_range=value_range, clip_output=False)
    h, w = x.shape[-2:]
    expected = F.resize(low, [h, w], interpolation=InterpolationMode.BICUBIC, antialias=True)
    torch.testing.assert_close(out, expected, rtol=0, atol=1e-12)
    assert torch.equal(SimulateLowResolution(SCALE, value_range=value_range, clip_output=False)(x), out)


def test_default_guard_admits_a_resize_overshoot_and_rejects_beyond_a_fifth():
    x = _rand(SHAPE, 25)
    x[0, 0, 0], x[1, 0, 0] = 1.19, -0.19  # float upscales of real images overshoot by up to 0.13 (BICUBIC)
    simulate_low_resolution(x, SCALE)
    for value in (1.21, -0.21):
        x[2, 0, 0] = value
        with pytest.raises(ValueError, match="value_range"):
            simulate_low_resolution(x, SCALE)


@pytest.mark.parametrize(
    ("image", "value_range"),
    [
        (_rand((1, 9, 8), 26, torch.float32), (NORMALISED_LOWS, NORMALISED_HIGHS)),
        (torch.full((3, 9, 8), float("nan")), (-3.0, 3.0)),
    ],
    ids=["channel-count", "nan"],
)
def test_value_range_is_checked_against_the_image(image, value_range):
    with pytest.raises(ValueError):
        simulate_low_resolution(image, SCALE, value_range=value_range)


@MODES
@pytest.mark.parametrize("kappa", [0.0, 1.0], ids=["exact", "smoothed"])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=["float64", "float32"])
def test_large_sides_store_the_downscale_as_row_blocks_with_the_dense_result(mode, kappa, dtype):
    from lossymgaug import lowres

    # Non-square, both sides reduced to a non-multiple of the block height: the last block is partial and its window
    # meets the image border.
    x = _rand((1, 1000, 990), 27, dtype)
    scale = 0.95
    lh, lw = low_resolution_size(1000, scale), low_resolution_size(990, scale)
    for size, low in ((1000, lh), (990, lw)):  # the row-block form must actually engage, or the check below is vacuous
        down = lowres._down_operator(size, low, mode, torch.device("cpu"), dtype, kappa)
        assert isinstance(down, lowres._BlockedDown)
    d_h, _ = resampling_operators(1000, lh, mode, smoothing=kappa, dtype=dtype)
    d_w, _ = resampling_operators(990, lw, mode, smoothing=kappa, dtype=dtype)
    expected = F.resize(d_h @ x @ d_w.mT, [1000, 990], interpolation=mode, antialias=True)
    out = simulate_low_resolution(x, scale, mode, clip=False, smoothing=kappa)
    tolerance = 1e-12 if dtype == torch.float64 else 2e-6
    torch.testing.assert_close(out, expected, rtol=0, atol=tolerance)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_row_blocks_match_cpu():
    from lossymgaug import lowres

    x = _rand((1, 2048, 96), 28, torch.float32)
    down = lowres._down_operator(2048, 1946, InterpolationMode.BICUBIC, torch.device("cuda"), torch.float32, 0.0)
    assert isinstance(down, lowres._BlockedDown)
    out = simulate_low_resolution(x.cuda(), 0.95)
    # Same tolerance as the dense CUDA test: float32 device rounding (6e-6 here, dense or blocked).
    torch.testing.assert_close(out.cpu(), simulate_low_resolution(x, 0.95), rtol=0, atol=1e-5)


@MODES
def test_banded_build_of_the_exact_downscale_is_the_pseudo_inverse(mode):
    size, low = 1100, 700  # low * size above the dense-build limit
    down, up = resampling_operators(size, low, mode)
    torch.testing.assert_close(down, torch.linalg.solve(up.T @ up, up.T), rtol=0, atol=1e-12)


def test_a_scale_given_per_call_replaces_the_draw_and_consumes_no_randomness():
    image = tv_tensors.Image(_rand(SHAPE, 29, torch.float32))
    mask = tv_tensors.Mask(torch.ones(SHAPE[-2:], dtype=torch.uint8))
    transform = SimulateLowResolution((0.2, 0.6))
    with torch.random.fork_rng():
        state = torch.get_rng_state()
        out_image, out_mask = transform(image, mask, scale=0.33)
        assert torch.equal(torch.get_rng_state(), state)
    assert torch.equal(out_image, simulate_low_resolution(image, 0.33))
    assert torch.equal(out_mask, mask)
    with pytest.raises(ValueError):
        transform(image, scale=1.5)
    with pytest.raises(TypeError):
        transform(image, rank=3)


@pytest.mark.parametrize(
    ("given", "spelled_out"),
    [
        ((min(NORMALISED_LOWS), NORMALISED_HIGHS), ((min(NORMALISED_LOWS),) * 3, NORMALISED_HIGHS)),
        (
            (torch.tensor(NORMALISED_LOWS, dtype=torch.float64), torch.tensor(NORMALISED_HIGHS, dtype=torch.float64)),
            (NORMALISED_LOWS, NORMALISED_HIGHS),
        ),
    ],
    ids=["scalar-low-with-per-channel-highs", "tensors"],
)
def test_every_spelling_of_value_range_gives_the_same_bounds(given, spelled_out):
    x = v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)((_rand(SHAPE, 30) > 0.5).double())
    assert torch.equal(
        simulate_low_resolution(x, SCALE, value_range=given), simulate_low_resolution(x, SCALE, value_range=spelled_out)
    )


# Hard 0/1 edges: the BICUBIC upscale of the clamped small image leaves [0, 1] (by 0.04 below, 0.09 above).
def _hard_edges(dtype=torch.float64):
    return (_rand(SHAPE, 27) > 0.5).to(dtype)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_clip_output_clamps_the_bicubic_overshoot_and_clip_false_clamps_nothing(dtype):
    x = _hard_edges(dtype)
    unclamped = simulate_low_resolution(x, SCALE, clip_output=False)
    assert unclamped.amin() < -0.03 and unclamped.amax() > 1.05, "the clamp must bite"
    assert torch.equal(simulate_low_resolution(x, SCALE), unclamped.clamp(0, 1))
    free = simulate_low_resolution(x, SCALE, clip=False)
    assert free.amin() < 0 and free.amax() > 1


@pytest.mark.parametrize("mode", [InterpolationMode.BILINEAR, InterpolationMode.NEAREST_EXACT], ids=lambda m: m.name)
def test_clip_output_changes_nothing_without_negative_lobes_and_keeps_idempotency(mode):
    x = _hard_edges()
    out = simulate_low_resolution(x, SCALE, mode)
    assert torch.equal(out, simulate_low_resolution(x, SCALE, mode, clip_output=False))
    torch.testing.assert_close(simulate_low_resolution(out, SCALE, mode), out, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    ("value_range", "per_channel"),
    [((NORMALISED_LOWS, NORMALISED_HIGHS), True), ((min(NORMALISED_LOWS), max(NORMALISED_HIGHS)), False)],
    ids=["per-channel", "scalar"],
)
def test_clip_output_clamps_to_value_range(value_range, per_channel):
    x = v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)(_hard_edges())
    lows, highs = (torch.tensor(b, dtype=torch.float64).reshape(-1, 1, 1) for b in value_range)
    unclamped = simulate_low_resolution(x, SCALE, value_range=value_range, clip_output=False)
    assert ((unclamped < lows) | (unclamped > highs)).any(), "the clamp must bite"
    if per_channel:
        assert all((unclamped[c] > highs[c]).any() for c in range(3))
    expected = torch.maximum(torch.minimum(unclamped, highs), lows)
    assert torch.equal(simulate_low_resolution(x, SCALE, value_range=value_range), expected)


def test_clip_output_changes_integer_outputs_only_through_value_range():
    x = (_hard_edges() * 255).to(torch.uint8)
    assert torch.equal(simulate_low_resolution(x, SCALE), simulate_low_resolution(x, SCALE, clip_output=False))
    unclamped = simulate_low_resolution(x, SCALE, value_range=(16, 235), clip_output=False)
    assert unclamped.amin() < 16 and unclamped.amax() > 235, "the clamp must bite"
    assert torch.equal(simulate_low_resolution(x, SCALE, value_range=(16, 235)), unclamped.clamp(16, 235))


def test_transform_passes_clip_output_to_the_functional():
    x = _hard_edges(torch.float32)
    expected = simulate_low_resolution(x, SCALE, clip_output=False)
    assert not torch.equal(expected, simulate_low_resolution(x, SCALE)), "the option must matter here"
    assert torch.equal(SimulateLowResolution(SCALE, clip_output=False)(x), expected)
    assert torch.equal(SimulateLowResolution(SCALE)(x), simulate_low_resolution(x, SCALE))


def test_default_output_passes_the_range_guard_of_a_following_transform():
    # 3-pixel 0/1 blocks at 32 px: the unclamped BICUBIC output overshoots by 0.24, beyond the guard's 0.2.
    x = (_rand((1, 11, 11), 17) > 0.5).double().repeat_interleave(3, -2).repeat_interleave(3, -1)[..., :32, :32]
    unclamped = simulate_low_resolution(x, SCALE, clip_output=False)
    with pytest.raises(ValueError, match="value_range"):
        simulate_low_resolution(unclamped, SCALE)
    out = simulate_low_resolution(x, SCALE)
    assert out.amin() >= 0 and out.amax() <= 1
    simulate_low_resolution(out, SCALE)
