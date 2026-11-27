"""Contracts of the rank-k (truncated SVD) approximation."""

import math

import numpy as np
import PIL.Image
import pytest
import torch
from torchvision import tv_tensors
from torchvision.transforms import v2

from lossymgaug import low_rank_approximation
from lossymgaug import LowRankApproximation

SHAPE = (3, 40, 30)  # non-square, so a transposed axis shows


def _rand(shape, seed, dtype=torch.float64):
    return torch.rand(shape, generator=torch.Generator().manual_seed(seed), dtype=dtype)


def _truncated(matrix: np.ndarray, k: int) -> np.ndarray:
    u, s, vh = np.linalg.svd(matrix, full_matrices=False)
    return (u[:, :k] * s[:k]) @ vh[:k]


def _double_centred(plane: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    means = plane.mean(1, keepdims=True) + plane.mean(0, keepdims=True) - plane.mean()
    return plane - means, means


def _numpy_rank(matrix: np.ndarray) -> int:
    return int(np.linalg.matrix_rank(matrix, tol=1e-9 * np.abs(matrix).max()))


@pytest.mark.parametrize("centre", [False, True], ids=["plain", "centred"])
@pytest.mark.parametrize("shape", [SHAPE, (2, 2, 1, 17, 23)], ids=["image", "batched-video"])
def test_each_plane_becomes_its_truncated_svd(centre, shape):
    x, k = _rand(shape, 0), 5
    out = low_rank_approximation(x, k, centre=centre, clip=False)
    planes, out_planes = x.reshape(-1, *shape[-2:]).numpy(), out.reshape(-1, *shape[-2:]).numpy()
    for plane, got in zip(planes, out_planes, strict=True):
        centred, means = _double_centred(plane) if centre else (plane, 0.0)
        np.testing.assert_allclose(got, _truncated(centred, k) + means, rtol=0, atol=1e-12)
        s = np.linalg.svd(centred, compute_uv=False)
        assert math.isclose(((got - plane) ** 2).sum(), (s[k:] ** 2).sum(), rel_tol=1e-9)  # Eckart-Young


def test_joint_layout_is_one_svd_of_the_centred_channels_side_by_side():
    x, k = _rand(SHAPE, 1), 6
    out = low_rank_approximation(x, k, layout="joint", clip=False).numpy()
    centred, means = zip(*(_double_centred(c) for c in x.numpy()), strict=True)
    side_by_side = _truncated(np.concatenate(centred, axis=1), k)
    expected = np.stack(np.split(side_by_side, 3, axis=1)) + np.stack(means)
    np.testing.assert_allclose(out, expected, rtol=0, atol=1e-12)


def test_luma_layout_changes_the_luma_only():
    x, k = _rand(SHAPE, 2), 4
    out = low_rank_approximation(x, k, layout="luma", clip=False)

    def ycbcr(rgb):
        y = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
        return y, (rgb[2] - y) / 1.772, (rgb[0] - y) / 1.402

    (y_in, cb_in, cr_in), (y_out, cb_out, cr_out) = ycbcr(x.numpy()), ycbcr(out.numpy())
    np.testing.assert_allclose(cb_out, cb_in, rtol=0, atol=1e-12)
    np.testing.assert_allclose(cr_out, cr_in, rtol=0, atol=1e-12)
    centred, means = _double_centred(y_in)
    np.testing.assert_allclose(y_out, _truncated(centred, k) + means, rtol=0, atol=1e-12)
    grey = x[:1]
    assert torch.equal(low_rank_approximation(grey, k, layout="luma"), low_rank_approximation(grey, k))


@pytest.mark.parametrize("layout", ["channel", "joint", "luma"])
@pytest.mark.parametrize("centre", [False, True], ids=["plain", "centred"])
def test_reapplying_at_the_same_rank_changes_nothing(layout, centre):
    once = low_rank_approximation(_rand(SHAPE, 3), 5, layout=layout, centre=centre, clip=False)
    twice = low_rank_approximation(once, 5, layout=layout, centre=centre, clip=False)
    torch.testing.assert_close(twice, once, rtol=0, atol=1e-12)


@pytest.mark.parametrize(("fraction", "expected"), [(0.25, 8), (0.05, 2), (0.01, 1), (1.0, 30)])
def test_a_float_rank_is_a_fraction_of_the_short_side_rounded_half_up(fraction, expected):
    out = low_rank_approximation(_rand(SHAPE, 4), fraction, centre=False, clip=False)  # 30 * 0.05 = 1.5 -> 2
    assert all(_numpy_rank(plane) == expected for plane in out.numpy())


@pytest.mark.parametrize("energy", [0.3, 0.9, 0.999])
def test_energy_keeps_the_smallest_rank_reaching_the_target(energy):
    x = _rand(SHAPE, 5) ** 3  # planes with different spectra
    out = low_rank_approximation(x, energy=energy, centre=False, clip=False)
    for plane, got in zip(x.numpy(), out.numpy(), strict=True):
        cumulative = np.cumsum(np.linalg.svd(plane, compute_uv=False) ** 2)
        k = int(np.searchsorted(cumulative, energy * cumulative[-1]) + 1)
        assert _numpy_rank(got) == k
        np.testing.assert_allclose(got, _truncated(plane, k), rtol=0, atol=1e-12)


def test_shared_rank_uses_one_rank_per_image_from_its_pooled_energy():
    nearly_rank_one = _rand((3, 40, 1), 7) * _rand((3, 1, 30), 8) + 0.01 * _rand(SHAPE, 9)
    x = torch.stack([_rand(SHAPE, 6) ** 3, nearly_rank_one])  # two images with very different spectra
    out = low_rank_approximation(x, energy=0.95, centre=False, shared_rank=True, clip=False)
    ranks = []
    for image, got in zip(x.numpy(), out.numpy(), strict=True):
        pooled = np.cumsum((np.linalg.svd(image, compute_uv=False) ** 2).sum(0))
        k = int(np.searchsorted(pooled, 0.95 * pooled[-1]) + 1)
        assert [_numpy_rank(plane) for plane in got] == [k, k, k]
        ranks.append(k)
    assert ranks[0] != ranks[1]
    unshared = low_rank_approximation(x[0], energy=0.95, centre=False, clip=False).numpy()
    assert len({_numpy_rank(plane) for plane in unshared}) > 1  # without sharing, the planes differ


def test_clip_keeps_the_valid_range_and_never_increases_the_error():
    x = (_rand(SHAPE, 8) > 0.5).double()  # hard edges: the approximation leaves [0, 1]
    free = low_rank_approximation(x, 3, clip=False)
    assert free.amin() < 0 and free.amax() > 1
    clipped = low_rank_approximation(x, 3)
    assert torch.equal(clipped, free.clamp(0, 1))
    assert ((clipped - x).abs() <= (free - x).abs()).all()
    normalised = v2.Normalize([0.5] * 3, [0.25] * 3)(x)  # values -2 and 2
    free_normalised = low_rank_approximation(normalised, 3, clip=False)
    assert free_normalised.amin() < -2 and free_normalised.amax() > 2
    bounded = low_rank_approximation(normalised, 3, value_range=(-2.0, 2.0))
    assert torch.equal(bounded, free_normalised.clamp(-2.0, 2.0))
    with pytest.raises(ValueError, match="value_range"):
        low_rank_approximation(normalised, 3)


def test_full_rank_returns_the_input():
    x = _rand(SHAPE, 9)
    torch.testing.assert_close(low_rank_approximation(x, 30, clip=False), x, rtol=0, atol=1e-12)
    torch.testing.assert_close(low_rank_approximation(x, energy=1.0, clip=False), x, rtol=0, atol=1e-12)


def test_integer_pil_and_tv_tensor_inputs_follow_the_float_result():
    x8 = (_rand(SHAPE, 10) * 255).round().to(torch.uint8)
    expected = low_rank_approximation(x8.float(), 4, value_range=(0, 255)).round().to(torch.uint8)  # same float32 work
    assert torch.equal(low_rank_approximation(x8, 4), expected)
    pil = PIL.Image.fromarray(x8.permute(1, 2, 0).numpy(), mode="RGB")
    assert np.array_equal(np.array(low_rank_approximation(pil, 4)), expected.permute(1, 2, 0).numpy())
    video = tv_tensors.Video(torch.stack([x8, x8]))
    out = low_rank_approximation(video, 4)
    assert isinstance(out, tv_tensors.Video) and torch.equal(out[1], expected)


def test_transform_draws_one_target_per_call_and_passes_other_inputs_through():
    image = tv_tensors.Image(_rand(SHAPE, 11))
    mask = tv_tensors.Mask(torch.ones(40, 30, dtype=torch.uint8))
    with torch.random.fork_rng():
        torch.manual_seed(0)
        ranks = [LowRankApproximation((2, 5)).make_params([])["rank"] for _ in range(200)]
        fractions = [LowRankApproximation((0.1, 0.2)).make_params([])["rank"] for _ in range(50)]
        energies = [LowRankApproximation(energy=(0.5, 0.9)).make_params([])["energy"] for _ in range(50)]
    assert set(ranks) == {2, 3, 4, 5}
    assert all(0.1 <= f <= 0.2 for f in fractions) and len(set(fractions)) == 50
    assert all(0.5 <= e <= 0.9 for e in energies) and len(set(energies)) == 50
    transform = LowRankApproximation(energy=0.9, layout="joint", centre=False, clip=False)
    out_image, out_mask = transform(image, mask)
    expected = low_rank_approximation(image, energy=0.9, layout="joint", centre=False, clip=False)
    assert torch.equal(out_image, expected) and torch.equal(out_mask, mask)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_matches_cpu():
    x = _rand((2, *SHAPE), 12, torch.float32)
    out = low_rank_approximation(x.cuda(), energy=0.9)
    assert out.device.type == "cuda"
    torch.testing.assert_close(out.cpu(), low_rank_approximation(x, energy=0.9), rtol=0, atol=1e-4)


@pytest.mark.parametrize(
    ("call", "error"),
    [
        (LowRankApproximation, ValueError),
        (lambda: LowRankApproximation(3, energy=0.9), ValueError),
        (lambda: LowRankApproximation(0), ValueError),
        (lambda: LowRankApproximation(1.5), ValueError),
        (lambda: LowRankApproximation(True), TypeError),
        (lambda: LowRankApproximation((2, 0.5)), TypeError),
        (lambda: LowRankApproximation((5, 2)), ValueError),
        (lambda: LowRankApproximation(energy=0.0), ValueError),
        (lambda: LowRankApproximation(energy=1.2), ValueError),
        (lambda: LowRankApproximation(3, layout="ycbcr"), ValueError),
        (lambda: LowRankApproximation(3, clip=False, value_range=(0, 1)), ValueError),
        (lambda: low_rank_approximation(torch.rand(2, 8, 8), 2, layout="luma"), ValueError),
        (lambda: low_rank_approximation(torch.rand(8, 8), 2, layout="joint"), ValueError),
        (lambda: low_rank_approximation(torch.full((3, 8, 8), float("nan")), 2, clip=False), ValueError),
    ],
    ids=[
        "no-target",
        "two-targets",
        "rank-0",
        "fraction-above-1",
        "bool",
        "mixed-range",
        "reversed-range",
        "energy-0",
        "energy-above-1",
        "layout",
        "value-range-without-clip",
        "luma-2-channels",
        "joint-no-channels",
        "nan",
    ],
)
def test_invalid_arguments_are_rejected(call, error):
    with pytest.raises(error):
        call()


def test_a_target_given_per_call_replaces_the_draw_and_consumes_no_randomness():
    image = tv_tensors.Image(_rand(SHAPE, 13))
    transform = LowRankApproximation(energy=(0.5, 0.9))
    with torch.random.fork_rng():
        state = torch.get_rng_state()
        by_rank = transform(image, rank=4)
        by_energy = transform(image, energy=0.7)
        assert torch.equal(torch.get_rng_state(), state)
    assert torch.equal(by_rank, low_rank_approximation(image, 4))
    assert torch.equal(by_energy, low_rank_approximation(image, energy=0.7))
    with pytest.raises(ValueError):
        transform(image, rank=4, energy=0.7)
    with pytest.raises(TypeError):
        transform(image, scale=0.5)


def test_transform_passes_shared_rank_and_value_range_to_the_functional():
    x = v2.Normalize([0.5] * 3, [0.25] * 3)(torch.stack([_rand(SHAPE, 14) ** 3, _rand(SHAPE, 15) ** 5]))
    options = {"energy": 0.95, "shared_rank": True, "value_range": (-2.0, 2.0)}
    expected = low_rank_approximation(x, **options)
    assert not torch.equal(expected, low_rank_approximation(x, energy=0.95, value_range=(-2.0, 2.0)))  # sharing bites
    assert torch.equal(LowRankApproximation(**options)(x), expected)
