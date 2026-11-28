"""What ``clip_output`` (clamping the floating output of ``simulate_low_resolution``) changes, and why it is the default.

1. Worst case: the upscale of a small image in ``[0, 1]`` leaves the range by at most ``2N + 2N²`` (2D, separable;
   ``N`` the largest sum of an output pixel's negative weights per axis, the bound being reached by a small image of 1
   under the positive weights and 0 under the negative ones), over sides 32, 224 and 320 and scales 0.01-0.99.
2. On ImageNette val (``data/imagenette2-320.tgz``, md5 3df6f0d01a2c9592104656642f5e78a3, checked; the 1/20 of the
   val images whose member name hashes (CRC-32) to 0 mod 20, recorded by the SHA-256 of their names; centre 320 x 320,
   float64), per interpolation and scale, with ``clip`` on:

   - without ``clip_output``: how far the output leaves ``[0, 1]``, and how many outputs the range guard of a following
     transform rejects (the same transform again, ``low_rank_approximation``, ``rgb_to_luminance_grayscale``);
   - with ``clip_output`` (default): the share of pixels it clamps, the PSNR change against the original, and how far
     it moves the exact properties: the least-squares downscale of the output against the clamped small image
     (consistency), and reapplying against the output (idempotency).
3. The same two gaps under ``BICUBIC`` on synthetic hard edges, which real photos rarely reach: 3 x 224 x 224 images of
   0/1 noise and of 8-pixel 0/1 blocks, 10 seeds each, at scales 0.95, 0.9, 0.75, 0.5, 0.25 and 0.125.

Every figure is a maximum or mean over the grid measured; other scales, sides or images can give larger gaps.

Writes ``results/output_clamp_probe.md`` and ``.json``. Run from the project root, on the working tree:
``PYTHONPATH=. python experiments/output_clamp_probe.py [--archive path/to/imagenette2-320.tgz]``.
"""

import argparse
import hashlib
import io
import json
import tarfile
import zlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.v2 import functional as F
from torchvision.transforms.v2 import InterpolationMode as IM

import lossymgaug
from lossymgaug import low_rank_approximation
from lossymgaug import low_resolution_size
from lossymgaug import resampling_operators
from lossymgaug import rgb_to_luminance_grayscale
from lossymgaug import simulate_low_resolution

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = ROOT / "data" / "imagenette2-320.tgz"
ARCHIVE_MD5 = "3df6f0d01a2c9592104656642f5e78a3"
RESULTS = ROOT / "results"
MODES = (IM.BICUBIC, IM.BILINEAR, IM.NEAREST_EXACT)
SCALES = (0.9, 0.75, 0.5, 0.37, 0.25, 0.125)
SIDE = 320
BOUND_SIDES = (32, 224, 320)
SYNTHETIC_SIDE, SYNTHETIC_BLOCK, SYNTHETIC_SEEDS = 224, 8, 10
SYNTHETIC_SCALES = (0.95, 0.9, 0.75, 0.5, 0.25, 0.125)
GUARD_MESSAGE = "Expected floating images in [0, 1]"
FOLLOWERS = {
    "same transform": simulate_low_resolution,
    "low_rank_approximation": lambda out, scale, mode: low_rank_approximation(out, 20),
    "rgb_to_luminance_grayscale": lambda out, scale, mode: rgb_to_luminance_grayscale(out),
}


def worst_case_excess() -> dict[str, dict]:
    """Per interpolation, the largest ``2N + 2N²`` over the probed sides and scales, and where it occurs."""
    result = {}
    for mode in MODES:
        worst = {"excess": 0.0, "side": None, "scale": None, "low": None}
        for side in BOUND_SIDES:
            for k in range(1, 100):
                low = low_resolution_size(side, k / 100)
                if low == side:
                    continue
                _, up = resampling_operators(side, low, mode, dtype=torch.float64)
                n = up.clamp(max=0).abs().sum(1).max().item()
                if 2 * n + 2 * n * n > worst["excess"]:
                    worst = {"excess": 2 * n + 2 * n * n, "side": side, "scale": k / 100, "low": low}
        if worst["side"] is not None:
            # The extremal small image: 1 where the product of the two axis weights of the worst row is positive.
            side, low = worst["side"], worst["low"]
            _, up = resampling_operators(side, low, mode, dtype=torch.float64)
            row = up[up.clamp(max=0).abs().sum(1).argmax()]
            pos, neg = (row > 0).double(), (row < 0).double()
            small = (torch.outer(pos, pos) + torch.outer(neg, neg))[None]
            out = F.resize(small, [side, side], interpolation=mode, antialias=True)
            worst["realised"] = out.max().item() - 1
        result[mode.name] = worst
    return result


def load_images(archive: Path) -> tuple[list[torch.Tensor], str]:
    """The val images whose member name hashes to 0 mod 20, centre-cropped to ``SIDE``, as float64 RGB in [0, 1].

    Also returns the SHA-256 of their member names. Raises if the archive is not the expected release.
    """
    md5 = hashlib.md5()
    with archive.open("rb") as raw:
        for chunk in iter(lambda: raw.read(1 << 20), b""):
            md5.update(chunk)
    if md5.hexdigest() != ARCHIVE_MD5:
        raise ValueError(f"{archive} has md5 {md5.hexdigest()}, expected {ARCHIVE_MD5} (imagenette2-320).")
    images, names = [], []
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            name = member.name
            if not (member.isfile() and "/val/" in name and name.endswith(".JPEG")):
                continue
            if zlib.crc32(name.encode()) % 20:
                continue
            data = tar.extractfile(member)
            if data is None:
                raise ValueError(f"Cannot read {name} from {archive}.")
            image = Image.open(io.BytesIO(data.read())).convert("RGB")
            x = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).double() / 255
            top, left = (x.shape[-2] - SIDE) // 2, (x.shape[-1] - SIDE) // 2
            images.append(x[:, top : top + SIDE, left : left + SIDE])
            names.append(name)
    return images, hashlib.sha256("\n".join(names).encode()).hexdigest()


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    """PSNR in dB for signals in [0, 1]."""
    return -10 * torch.log10(((a - b) ** 2).mean()).item()


def cell(images: list[torch.Tensor], mode: IM, scale: float) -> dict:
    """Every measurement of one (interpolation, scale) cell over the images."""
    low = low_resolution_size(SIDE, scale)
    down, _ = resampling_operators(SIDE, low, mode, dtype=torch.float64)
    rejected = dict.fromkeys(FOLLOWERS, 0)
    excess, clamped_px, clamped_images, mismatch = 0.0, 0, 0, 0
    dpsnr, consistency_max, consistency_rms, idempotency_max, idempotency_rms = [], 0.0, [], 0.0, []
    for x in images:
        unclamped = simulate_low_resolution(x, scale, mode, clip_output=False)
        out = simulate_low_resolution(x, scale, mode)
        mismatch += not torch.equal(out, unclamped.clamp(0, 1))
        excess = max(excess, (unclamped - out).abs().max().item())
        changed = int((out != unclamped).sum())
        clamped_px += changed
        clamped_images += changed > 0
        for name, follow in FOLLOWERS.items():
            try:
                follow(unclamped, scale, mode)
            except ValueError as error:
                if GUARD_MESSAGE not in str(error):
                    raise
                rejected[name] += 1
        dpsnr.append(psnr(out, x) - psnr(unclamped, x))
        small = (down @ x @ down.mT).clamp(0, 1)
        gap = (down @ out @ down.mT - small).abs()
        consistency_max = max(consistency_max, gap.max().item())
        consistency_rms.append(gap.pow(2).mean().sqrt().item())
        moved = (simulate_low_resolution(out, scale, mode) - out).abs()
        idempotency_max = max(idempotency_max, moved.max().item())
        idempotency_rms.append(moved.pow(2).mean().sqrt().item())
    if mismatch:
        raise RuntimeError(f"{mismatch} outputs differ from the clamp of the unclamped output ({mode.name}, {scale}).")
    return {
        "mode": mode.name,
        "scale": scale,
        "images": len(images),
        "unclamped_excess_max": excess,
        "rejected_by_follower": rejected,
        "images_clamped": clamped_images,
        "pixels_clamped_share": clamped_px / (len(images) * images[0].numel()),
        "dpsnr_mean": float(np.mean(dpsnr)),
        "dpsnr_min": min(dpsnr),
        "consistency_max": consistency_max,
        "consistency_rms_mean": float(np.mean(consistency_rms)),
        "idempotency_max": idempotency_max,
        "idempotency_rms_mean": float(np.mean(idempotency_rms)),
    }


def gaps(x: torch.Tensor, scale: float) -> tuple[float, float]:
    """Largest consistency and idempotency gaps of the default ``BICUBIC`` output of ``x``."""
    side = x.shape[-1]
    down, _ = resampling_operators(side, low_resolution_size(side, scale), IM.BICUBIC, dtype=x.dtype)
    out = simulate_low_resolution(x, scale)
    consistency = (down @ out @ down.mT - (down @ x @ down.mT).clamp(0, 1)).abs().max().item()
    return consistency, (simulate_low_resolution(out, scale) - out).abs().max().item()


def synthetic() -> list[dict]:
    """Largest gaps per synthetic family and scale, over the seeds."""
    rows = []
    blocks = -(-SYNTHETIC_SIDE // SYNTHETIC_BLOCK)
    for family in ("noise", "blocks"):
        for scale in SYNTHETIC_SCALES:
            worst = [0.0, 0.0]
            for seed in range(SYNTHETIC_SEEDS):
                g = torch.Generator().manual_seed(seed)
                if family == "noise":
                    x = torch.rand(3, SYNTHETIC_SIDE, SYNTHETIC_SIDE, generator=g, dtype=torch.float64) > 0.5
                else:
                    x = torch.rand(3, blocks, blocks, generator=g, dtype=torch.float64) > 0.5
                    x = x.repeat_interleave(SYNTHETIC_BLOCK, -2).repeat_interleave(SYNTHETIC_BLOCK, -1)
                    x = x[..., :SYNTHETIC_SIDE, :SYNTHETIC_SIDE]
                worst = [max(w, g_) for w, g_ in zip(worst, gaps(x.double(), scale), strict=True)]
            rows.append({"family": family, "scale": scale, "consistency_max": worst[0], "idempotency_max": worst[1]})
    return rows


def write(bounds: dict, rows: list[dict], synthetic_rows: list[dict], names_sha256: str) -> None:
    """Write the Markdown tables and the JSON record."""
    n = rows[0]["images"]
    lines = [
        "# Output clamp probe (`experiments/output_clamp_probe.py`)",
        "",
        f"lossymgaug {lossymgaug.__version__} ({lossymgaug.__file__}), torch {torch.__version__}.",
        "",
        (
            f"Worst-case excess outside [0, 1] of the upscale of a small image in range (sides {BOUND_SIDES}, "
            "scales 0.01-0.99):"
        ),
        "",
        "| interpolation | worst excess | reached by the extremal small image | at side | scale | low side |",
        "| --- | --- | --- | --- | --- | --- |",
        *(
            f"| {m} | {b['excess']:.4f} | {b['realised']:.4f} | {b['side']} | {b['scale']} | {b['low']} |"
            if b["side"] is not None
            else f"| {m} | {b['excess']:.4f} | – | – | – | – |"
            for m, b in bounds.items()
        ),
        "",
        (
            f"ImageNette val (md5 {ARCHIVE_MD5}), {n} images (names SHA-256 {names_sha256[:16]}…), centre {SIDE} x "
            f"{SIDE}, float64, `clip=True`. Without `clip_output`: the "
            "largest excess outside [0, 1] and the outputs rejected by the range guard of a following transform (same "
            "transform / `low_rank_approximation` / `rgb_to_luminance_grayscale`). With it (default): the pixels it "
            "clamps, the PSNR change against the original, and the consistency and idempotency gaps (max over images / "
            "mean RMS)."
        ),
        "",
        (
            "| interpolation | scale | excess | rejected | images clamped | pixels clamped | ΔPSNR dB mean [min] "
            "| consistency max / RMS | idempotency max / RMS |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        rejected = " / ".join(str(v) for v in r["rejected_by_follower"].values())
        lines.append(
            f"| {r['mode']} | {r['scale']} | {r['unclamped_excess_max']:.4f} | {rejected} | "
            f"{r['images_clamped']}/{r['images']} | {100 * r['pixels_clamped_share']:.2f}% | "
            f"{r['dpsnr_mean']:+.4f} [{r['dpsnr_min']:+.4f}] | "
            f"{r['consistency_max']:.4f} / {r['consistency_rms_mean']:.1e} | "
            f"{r['idempotency_max']:.4f} / {r['idempotency_rms_mean']:.1e} |"
        )
    lines += [
        "",
        (
            f"Synthetic 0/1 images, 3 x {SYNTHETIC_SIDE} x {SYNTHETIC_SIDE}, {SYNTHETIC_SEEDS} seeds, default "
            "`BICUBIC`: the largest consistency and idempotency gaps."
        ),
        "",
        "| family | scale | consistency max | idempotency max |",
        "| --- | --- | --- | --- |",
        *(
            f"| {r['family']} | {r['scale']} | {r['consistency_max']:.4f} | {r['idempotency_max']:.4f} |"
            for r in synthetic_rows
        ),
    ]
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "output_clamp_probe.md").write_text("\n".join(lines) + "\n")
    (RESULTS / "output_clamp_probe.json").write_text(
        json.dumps(
            {
                "archive_md5": ARCHIVE_MD5,
                "names_sha256": names_sha256,
                "worst_case": bounds,
                "rows": rows,
                "synthetic": synthetic_rows,
            },
            indent=1,
        )
        + "\n"
    )


def main() -> None:
    """Run the probe and write the results."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    bounds = worst_case_excess()
    images, names_sha256 = load_images(args.archive)
    rows = [cell(images, mode, scale) for mode in MODES for scale in SCALES]
    write(bounds, rows, synthetic(), names_sha256)
    print((RESULTS / "output_clamp_probe.md").read_text())


if __name__ == "__main__":
    main()
