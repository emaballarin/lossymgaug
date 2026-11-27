"""How well the clip guard (float input must lie in [-slack, 1 + slack]) separates [0, 1] images from normalised ones.

On ImageNette val (``data/imagenette2-320.tgz``), a fixed random sample of images and one random square crop per image and
size, measures for each slack:

- evasion: the share of *normalised* crops (ImageNet statistics; mean = std = 0.5) that the guard accepts, i.e. that
  would be clamped silently;
- false rejection: the share of valid crops that the guard rejects after a float ``resize`` (BICUBIC, antialias) to
  0.7x, whose overshoot is the legitimate reason for any slack;
- false rejection after a float upscale: each image's centre 320 x 320, reduced to a small side (antialiased) and
  upscaled in float to 224 with BICUBIC or LANCZOS, as when small-image datasets are resized for a larger model.

Writes ``results/clip_guard_probe.md`` and ``.json``. Run from the project root:
``python experiments/clip_guard_probe.py``.
"""

import io
import json
import tarfile
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.v2 import functional as F
from torchvision.transforms.v2 import InterpolationMode as IM

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = ROOT / "data" / "imagenette2-320.tgz"
RESULTS = ROOT / "results"
N_IMAGES = 600
CROPS = (8, 16, 32, 64, 128, 224, 320)
SLACKS = (0.5, 0.25, 0.2, 0.15, 0.1, 0.05)
NORMALISATIONS = {
    "ImageNet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "mean=std=0.5": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
}
SEED = 0
UPSCALE_SMALL = (32, 64, 112)
UPSCALE_TARGET = 224
UPSCALE_SLACKS = (0.1, 0.15, 0.2, 0.3, 0.5)


def load_val_sample(n: int, seed: int) -> list[torch.Tensor]:
    """``n`` ImageNette val images as float RGB tensors in [0, 1], drawn without replacement by a seeded generator."""
    with tarfile.open(ARCHIVE, "r:gz") as t:
        members = sorted(
            (m for m in t.getmembers() if m.isfile() and m.name.split("/")[1] == "val" and m.name.endswith(".JPEG")),
            key=lambda m: m.name,
        )
        pick = torch.randperm(len(members), generator=torch.Generator().manual_seed(seed))[:n].tolist()
        out = []
        for i in sorted(pick):
            img = Image.open(io.BytesIO(t.extractfile(members[i]).read())).convert("RGB")
            out.append(F.to_dtype(F.pil_to_tensor(img), torch.float32, scale=True))
    return out


def random_crop(x: torch.Tensor, side: int, g: torch.Generator) -> torch.Tensor:
    """A ``side`` x ``side`` crop at a uniformly random position."""
    h, w = x.shape[-2:]
    top = int(torch.randint(0, h - side + 1, (), generator=g))
    left = int(torch.randint(0, w - side + 1, (), generator=g))
    return x[..., top : top + side, left : left + side]


def accepted(x: torch.Tensor, slack: float) -> bool:
    """Whether the guard with this slack lets ``x`` through."""
    return bool(x.min() >= -slack) and bool(x.max() <= 1 + slack)


def main() -> None:
    """Run the probe and write the tables."""
    images = load_val_sample(N_IMAGES, SEED)
    g = torch.Generator().manual_seed(SEED + 1)
    rows = []
    for side in CROPS:
        crops = [random_crop(x, side, g) for x in images]
        row: dict[str, float] = {"crop": side, "n": len(crops)}
        for name, (mean, std) in NORMALISATIONS.items():
            normed = [F.normalize(c, list(mean), list(std)) for c in crops]
            for slack in SLACKS:
                row[f"evade {name} slack={slack}"] = sum(accepted(c, slack) for c in normed) / len(normed)
        resized = [
            F.resize(c, [max(1, round(0.7 * side))] * 2, interpolation=IM.BICUBIC, antialias=True) for c in crops
        ]
        row["max overshoot after resize"] = max(max(-float(r.min()), float(r.max()) - 1.0, 0.0) for r in resized)
        for slack in SLACKS:
            row[f"reject valid slack={slack}"] = sum(not accepted(r, slack) for r in resized) / len(resized)
        rows.append(row)
    upscale_rows = []
    for small in UPSCALE_SMALL:
        for mode in (IM.BICUBIC, IM.LANCZOS):
            outs = []
            for x in images:
                reduced = F.resize(
                    F.center_crop(x, [320, 320]), [small, small], interpolation=IM.BICUBIC, antialias=True
                )
                outs.append(F.resize(reduced.clamp(0, 1), [UPSCALE_TARGET] * 2, interpolation=mode, antialias=True))
            overshoot = torch.tensor([max(-float(o.min()), float(o.max()) - 1.0, 0.0) for o in outs])
            row = {"small": small, "mode": mode.name, "max": float(overshoot.max())}
            row |= {f"p{q}": float(overshoot.quantile(q / 100)) for q in (50, 95, 99)}
            row |= {f"reject slack={slack}": float((overshoot > slack).double().mean()) for slack in UPSCALE_SLACKS}
            upscale_rows.append(row)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "clip_guard_probe.json").write_text(
        json.dumps({"n_images": N_IMAGES, "seed": SEED, "rows": rows, "upscale_rows": upscale_rows}, indent=1) + "\n"
    )
    lines = [
        "# Clip guard probe (generated by `experiments/clip_guard_probe.py`)",
        "",
        f"ImageNette val, {N_IMAGES} images (seed {SEED}), one random crop per image and size.",
        "",
    ]
    for name in NORMALISATIONS:
        lines += [
            f"## Normalised crops ({name}) accepted by the guard",
            "",
            "| crop px | " + " | ".join(f"slack {s}" for s in SLACKS) + " |",
            "|---|" + "---|" * len(SLACKS),
        ]
        lines += [
            f"| {r['crop']} | " + " | ".join(f"{100 * r[f'evade {name} slack={s}']:.1f}%" for s in SLACKS) + " |"
            for r in rows
        ]
        lines.append("")
    lines += [
        "## Valid crops rejected after a float BICUBIC resize to 0.7x",
        "",
        "| crop px | max overshoot | " + " | ".join(f"slack {s}" for s in SLACKS) + " |",
        "|---|---|" + "---|" * len(SLACKS),
    ]
    lines += [
        f"| {r['crop']} | {r['max overshoot after resize']:.3f} | "
        + " | ".join(f"{100 * r[f'reject valid slack={s}']:.1f}%" for s in SLACKS)
        + " |"
        for r in rows
    ]
    lines += [
        "",
        f"## Valid images rejected after a float upscale to {UPSCALE_TARGET} px",
        "",
        "Centre 320 x 320, reduced to the small side (BICUBIC, antialias), clamped to [0, 1], upscaled in float.",
        "",
        "| small side | upscaler | overshoot p50 / p95 / p99 / max | "
        + " | ".join(f"reject, slack {s}" for s in UPSCALE_SLACKS)
        + " |",
        "|---|---|---|" + "---|" * len(UPSCALE_SLACKS),
    ]
    lines += [
        f"| {r['small']} | {r['mode']} | {r['p50']:.3f} / {r['p95']:.3f} / {r['p99']:.3f} / {r['max']:.3f} | "
        + " | ".join(f"{100 * r[f'reject slack={s}']:.1f}%" for s in UPSCALE_SLACKS)
        + " |"
        for r in upscale_rows
    ]
    (RESULTS / "clip_guard_probe.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
