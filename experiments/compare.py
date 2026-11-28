"""Compare the least-squares low-resolution simulation with downscale→upscale baselines.

Writes ``results/compare.md`` (metric tables) and ``results/crops.png`` (visual
crops). Run from the project root: ``python experiments/compare.py``.
"""

import json
import math
import pathlib
import time
from collections.abc import Callable

import matplotlib.image
import PIL.Image
import torch
import torch.nn.functional as nnf
from torchvision.transforms.v2 import functional as F
from torchvision.transforms.v2 import InterpolationMode as IM

from lossymgaug import low_resolution_size
from lossymgaug import resampling_operators
from lossymgaug import simulate_low_resolution
from lossymgaug import SimulateLowResolution

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SCALES = (0.5, 0.37, 0.25, 0.125)
HALO_TOL = 2 / 255

Pipeline = Callable[[torch.Tensor, float], tuple[torch.Tensor, torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]]


def _sizes(x: torch.Tensor, scale: float) -> list[int]:
    return [low_resolution_size(s, scale) for s in x.shape[-2:]]


def ours(mode: IM, clip: bool, smoothing: float = 0.0) -> Pipeline:
    """Least-squares downscale (optionally smoothed, clipped to [0, 1]) + torchvision upscale (this module).

    The output is left unclamped (``clip_output=False``, the behaviour of every recorded result, which predates the
    option): the halo and overshoot metrics are defined on unclamped floats.
    """

    def run(x, scale):
        lh, lw = _sizes(x, scale)
        d_h, _ = resampling_operators(x.shape[-2], lh, mode, smoothing=smoothing)
        d_w, _ = resampling_operators(x.shape[-1], lw, mode, smoothing=smoothing)

        def down(t):
            return d_h @ t @ d_w.mT

        low = down(x).clamp(0, 1) if clip else down(x)
        return simulate_low_resolution(x, scale, mode, clip=clip, smoothing=smoothing, clip_output=False), low, down

    return run


def resize_pair(down_mode: IM | str, up_mode: IM) -> Pipeline:
    """Plain torchvision resize down (antialiased where torchvision supports it) then up."""

    def run(x, scale):
        size, low_size = list(x.shape[-2:]), _sizes(x, scale)

        def down(t):
            if down_mode == "area":
                return nnf.interpolate(t.unsqueeze(0), size=low_size, mode="area").squeeze(0)
            return F.resize(t, low_size, interpolation=down_mode, antialias=True)

        low = down(x)
        return F.resize(low, size, interpolation=up_mode, antialias=True), low, down

    return run


METHODS: dict[str, Pipeline] = {
    # "(default)": the defaults when the results were recorded (27/11/2026), before ``clip_output`` existed.
    "LS + bicubic, clip (default)": ours(IM.BICUBIC, clip=True),
    "LS + bicubic, exact": ours(IM.BICUBIC, clip=False),
    "LS + bicubic, clip, smoothing 0.5": ours(IM.BICUBIC, clip=True, smoothing=0.5),
    "LS + bicubic, clip, smoothing 2": ours(IM.BICUBIC, clip=True, smoothing=2.0),
    "LS + bilinear, clip": ours(IM.BILINEAR, clip=True),
    "LS + bilinear, exact": ours(IM.BILINEAR, clip=False),
    "LS + nearest-exact": ours(IM.NEAREST_EXACT, clip=True),
    "bicubic-aa ↓ bicubic ↑": resize_pair(IM.BICUBIC, IM.BICUBIC),
    "bilinear-aa ↓ bilinear ↑": resize_pair(IM.BILINEAR, IM.BILINEAR),
    "area ↓ nearest-exact ↑": resize_pair("area", IM.NEAREST_EXACT),
    "nearest ↓ nearest ↑": resize_pair(IM.NEAREST, IM.NEAREST),
    "nearest ↓ bilinear ↑": resize_pair(IM.NEAREST, IM.BILINEAR),
}


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    """PSNR in dB for signals in [0, 1]; capped at 300 dB (float64 round-off)."""
    mse = (a - b).square().mean().item()
    return min(300.0, 10 * math.log10(1 / mse)) if mse > 0 else 300.0


def band_energy(x: torch.Tensor, lo: float, hi: float) -> float:
    """Hann-windowed power in the square annulus lo < max(|fx|, |fy|) <= hi (cycles/pixel)."""
    h, w = x.shape[-2:]
    window = torch.outer(
        torch.hann_window(h, periodic=False, dtype=x.dtype), torch.hann_window(w, periodic=False, dtype=x.dtype)
    )
    spec = torch.fft.fft2((x - x.mean(dim=(-2, -1), keepdim=True)) * window).abs().square()
    fy, fx = torch.fft.fftfreq(h, dtype=x.dtype), torch.fft.fftfreq(w, dtype=x.dtype)
    radius = torch.maximum(fy.abs()[:, None], fx.abs()[None, :])
    return spec[..., (radius > lo) & (radius <= hi)].sum().item()


def halo_bounds(x: torch.Tensor, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The original's local [min, max] over a (2 ceil(1/scale) + 1)-pixel square, per pixel."""
    k = 2 * math.ceil(1 / scale) + 1
    local_max = nnf.max_pool2d(x.unsqueeze(0), k, stride=1, padding=k // 2).squeeze(0)
    local_min = -nnf.max_pool2d(-x.unsqueeze(0), k, stride=1, padding=k // 2).squeeze(0)
    return local_min, local_max


def halo_share(out: torch.Tensor, bounds: tuple[torch.Tensor, torch.Tensor]) -> float:
    """Fraction of pixels outside ``bounds`` (from ``halo_bounds``) by more than HALO_TOL."""
    local_min, local_max = bounds
    return ((out > local_max + HALO_TOL) | (out < local_min - HALO_TOL)).double().mean().item()


def halo_fraction(out: torch.Tensor, x: torch.Tensor, scale: float) -> float:
    """Fraction of pixels outside the original's local [min, max] by more than HALO_TOL."""
    return halo_share(out, halo_bounds(x, scale))


def step_overshoot(
    method: Pipeline, scale: float, low: float = 0.0, high: float = 1.0, phases_per_pixel: int = 16
) -> float:
    """Worst overshoot (fraction of step height) of a low→high edge over positions spanning a low-resolution pixel."""
    n = 256
    coords = torch.arange(n, dtype=torch.float64)
    span = math.ceil(1 / scale)
    worst = 0.0
    for phase in torch.linspace(0, span, span * phases_per_pixel + 1, dtype=torch.float64)[:-1]:
        # Ideal edge, box-integrated over each pixel so it is a faithful image of a step.
        edge = low + (high - low) * (coords + 1 - (n / 2 + phase)).clamp(0, 1)
        image = edge.expand(1, 8, n).contiguous()
        out = method(image, scale)[0][0, 4]
        worst = max(worst, ((out.max() - high) / (high - low)).item(), ((low - out.min()) / (high - low)).item())
    return worst


def evaluate(images: dict[str, torch.Tensor]) -> list[dict]:
    """Metrics for every image × scale × method."""
    rows = []
    for image_name, x in images.items():
        for scale in SCALES:
            nyq = scale / 2
            x_pass_lo, x_pass_hi = band_energy(x, 0, nyq / 2), band_energy(x, nyq / 2, nyq)
            x_stop = band_energy(x, nyq, 0.5)
            for name, method in METHODS.items():
                out, low, down = method(x, scale)
                again = method(out, scale)[0]
                rows.append({
                    "image": image_name,
                    "scale": scale,
                    "method": name,
                    "psnr_vs_original_db": psnr(out, x),
                    "consistency_psnr_db": psnr(down(out), low),
                    "idempotency_psnr_db": psnr(again, out),
                    "gain_low_band": band_energy(out, 0, nyq / 2) / x_pass_lo,
                    "gain_high_band": band_energy(out, nyq / 2, nyq) / x_pass_hi,
                    "gain_stop_band": band_energy(out, nyq, 0.5) / x_stop,
                    "halo_fraction": halo_fraction(out, x, scale),
                    "step_overshoot": step_overshoot(method, scale) if image_name == "photo-rgb" else None,
                    "midtone_step_overshoot": (
                        step_overshoot(method, scale, 0.3, 0.7) if image_name == "photo-rgb" else None
                    ),
                })
    return rows


def timing(repeats: int = 30) -> dict[str, dict[int, float]]:
    """Median ms per 3×side×side float32 image on CPU, one thread.

    "fixed" uses scale 0.37 with warm caches; "random" draws scales in
    (0.2, 0.6) per call, so operator-cache misses are included.
    """
    torch.set_num_threads(1)
    random_ours = SimulateLowResolution((0.2, 0.6))
    result: dict[str, dict[int, float]] = {
        "LS + bicubic, fixed": {},
        "LS + bicubic, random": {},
        "resize pair, fixed": {},
    }
    for side in (224, 512, 1024):
        x = torch.rand(3, side, side, generator=torch.Generator().manual_seed(side))
        low = _sizes(x, 0.37)
        calls = {
            "LS + bicubic, fixed": lambda x=x: simulate_low_resolution(x, 0.37, IM.BICUBIC),
            "LS + bicubic, random": lambda x=x: random_ours(x),
            "resize pair, fixed": lambda x=x, low=low, side=side: F.resize(
                F.resize(x, low, interpolation=IM.BICUBIC), [side, side], interpolation=IM.BICUBIC
            ),
        }
        torch.manual_seed(side)
        for name, call in calls.items():
            call()
            samples = []
            for _ in range(repeats):
                start = time.perf_counter()
                call()
                samples.append((time.perf_counter() - start) * 1e3)
            result[name][side] = sorted(samples)[repeats // 2]
    return result


def fmt(v: float | None, digits: int = 2) -> str:
    if v is None:
        return "–"
    return "exact" if v >= 300 else f"{v:.{digits}f}"


def write_tables(rows: list[dict], times: dict[str, dict[int, float]]) -> str:
    """Markdown tables: one per image, methods × scales for the key metrics."""
    lines = ["# Comparison (generated by `experiments/compare.py`)", ""]
    for image_name in dict.fromkeys(r["image"] for r in rows):
        lines += [f"## {image_name}", ""]
        for scale in SCALES:
            sub = [r for r in rows if r["image"] == image_name and r["scale"] == scale]
            lines += [
                f"### scale {scale}",
                "",
                "| method | PSNR vs original (dB) | consistency (dB) | idempotency (dB) | gain [0, f/2] | gain [f/2, f] | gain > f | halo px | step 0→1 overshoot | step 0.3→0.7 overshoot |",
                "|---|---|---|---|---|---|---|---|---|---|",
            ]
            for r in sub:
                lines.append(
                    f"| {r['method']} | {fmt(r['psnr_vs_original_db'])} | {fmt(r['consistency_psnr_db'], 1)} | "
                    f"{fmt(r['idempotency_psnr_db'], 1)} | {fmt(r['gain_low_band'], 3)} | {fmt(r['gain_high_band'], 3)} | "
                    f"{fmt(r['gain_stop_band'], 3)} | {fmt(100 * r['halo_fraction'], 2)}% | "
                    f"{'–' if r['step_overshoot'] is None else fmt(100 * r['step_overshoot'], 1) + '%'} | "
                    f"{'–' if r['midtone_step_overshoot'] is None else fmt(100 * r['midtone_step_overshoot'], 1) + '%'} |"
                )
            lines.append("")
    lines += [
        "## CPU time, 3×side×side float32, one thread (median ms)",
        "",
        "| call | 224 | 512 | 1024 |",
        "|---|---|---|---|",
    ]
    lines += [f"| {k} | " + " | ".join(f"{v[side]:.2f}" for side in (224, 512, 1024)) + " |" for k, v in times.items()]
    return "\n".join(lines) + "\n"


def crops(x: torch.Tensor, scale: float, box: tuple[int, int, int, int]) -> None:
    """Save a strip of crops (original + every method) at 3× nearest zoom."""
    top, left, h, w = box
    tiles = [x[..., top : top + h, left : left + w]]
    names = ["original"]
    for name, method in METHODS.items():
        tiles.append(method(x, scale)[0][..., top : top + h, left : left + w].clamp(0, 1))
        names.append(name)
    zoom = [nnf.interpolate(t.unsqueeze(0), scale_factor=3, mode="nearest").squeeze(0) for t in tiles]
    gap = torch.ones(3, zoom[0].shape[-2], 6, dtype=x.dtype)
    strip = torch.cat([c for t in zoom for c in (t, gap)][:-1], dim=-1)
    matplotlib.image.imsave(RESULTS / "crops.png", strip.permute(1, 2, 0).numpy())
    (RESULTS / "crops.txt").write_text(
        f"scale {scale}, box {box}, clamped to [0, 1] for display, left to right: " + " | ".join(names) + "\n"
    )


def load_photo() -> torch.Tensor:
    """The test photo (matplotlib sample data) as float64 RGB in [0, 1]."""
    photo_path = pathlib.Path(matplotlib.get_data_path()) / "sample_data" / "grace_hopper.jpg"
    return F.pil_to_tensor(PIL.Image.open(photo_path).convert("RGB")).double() / 255


def main() -> None:
    """Run every comparison and write the results."""
    RESULTS.mkdir(exist_ok=True)
    photo = load_photo()
    images = {"photo-rgb": photo, "photo-grey": F.rgb_to_grayscale(photo)}
    rows = evaluate(images)
    times = timing()
    (RESULTS / "compare.json").write_text(json.dumps({"rows": rows, "timing_ms": times}, indent=1) + "\n")
    (RESULTS / "compare.md").write_text(write_tables(rows, times))
    crops(photo, 0.25, (60, 170, 120, 100))
    print((RESULTS / "compare.md").read_text())


if __name__ == "__main__":
    main()
