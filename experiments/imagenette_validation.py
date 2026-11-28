"""Multi-image validation on ImageNette: does a smoothing κ that rings like the conventional pipeline beat it on PSNR?

Data: ``data/imagenette2-320.tgz`` (md5 3df6f0d01a2c9592104656642f5e78a3), images as RGB in [0, 1], centre crop
320 x 320 (every short side is 320). Upscalers BICUBIC and BILINEAR, scales 0.5 / 0.37 / 0.25 / 0.125. "Conventional"
is ``compare.py``'s antialiased resize down then up with the same kernel, unclipped, as in every earlier table.

1. κ*_edge, without images: the smallest κ whose mid-tone (0.3 -> 0.7) edge overshoot is at most the conventional
   pipeline's (plus ``EDGE_TOLERANCE``), by bisection on ``compare.step_overshoot``. For BILINEAR the conventional
   pipeline never overshoots, so this is the smallest κ without ringing.
2. Train sample (500 images, seeded): metrics on the κ grid, used only to pick κ*_halo for BICUBIC, the κ at which
   the mean halo share first falls to the conventional pipeline's (linear on the grid). Not for BILINEAR: its
   conventional halo share is a few pixels per image, too few to match. The halo share is not monotone in κ (heavy
   smoothing moves values beyond the local window too), so the first crossing is the ringing side.
3. Validation split (all 3925 images): metrics on the κ grid and at both κ*, never used for any choice. Per image
   and cell: PSNR against the original, the [f/2, f] band gain, the halo share. Paired statistics against the
   conventional pipeline: mean ΔPSNR with a 95% bootstrap interval over images, win rate, 5th percentile.

Resumable: each worker (one thread) appends one JSONL line per finished image to its own shard under
``results/imagenette/``, with fsync; a restart skips the images in any shard of the phase, whatever the worker count.
Each phase records its configuration (variants, κ values, images) next to its shards and refuses shards made with
another one. Writes ``results/imagenette_validation.md`` and
``.json``. Run from the project root: ``python experiments/imagenette_validation.py
[--workers N] [--val-limit N]`` (``--val-limit``: a seeded random subset of val, for a smoke run).
"""

import argparse
import hashlib
import io
import itertools
import json
import multiprocessing as mp
import os
import tarfile
from pathlib import Path

import numpy as np
import torch
from compare import band_energy
from compare import halo_bounds
from compare import halo_share
from compare import METHODS
from compare import ours
from compare import psnr
from compare import step_overshoot
from PIL import Image
from torchvision.transforms.v2 import functional as F
from torchvision.transforms.v2 import InterpolationMode as IM

from lossymgaug import simulate_low_resolution

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = ROOT / "data" / "imagenette2-320.tgz"
OUT = ROOT / "results" / "imagenette"
SIDE = 320
MODES = (IM.BICUBIC, IM.BILINEAR)
SCALES = (0.5, 0.37, 0.25, 0.125)
KAPPAS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.5, 2.0, 4.0)
TRAIN_SAMPLE = 500
SEED = 0
BOOTSTRAP = 2000
# "Rings like the conventional pipeline": mid-tone overshoot at most the conventional one plus this fraction of the
# step height. The conventional BILINEAR pipeline (non-negative kernels) never overshoots, so for it this means no
# ringing up to round-off.
EDGE_TOLERANCE = 1e-4


def conventional(mode: IM):
    """The conventional pipeline of every earlier table, from ``compare.py``."""
    return METHODS[f"{mode.value}-aa ↓ {mode.value} ↑"]


def members(split: str) -> list[str]:
    """Sorted JPEG member names of one split."""
    with tarfile.open(ARCHIVE, "r:gz") as t:
        return sorted(
            m.name for m in t.getmembers() if m.isfile() and m.name.split("/")[1] == split and m.name.endswith(".JPEG")
        )


def selection(split: str) -> list[str]:
    """The images of a split this study uses: all of val, a seeded sample of train."""
    names = members(split)
    if split == "val":
        return names
    order = torch.randperm(len(names), generator=torch.Generator().manual_seed(SEED))[:TRAIN_SAMPLE].tolist()
    return sorted(names[i] for i in order)


def to_tensor(blob: bytes) -> torch.Tensor:
    """JPEG bytes -> float64 RGB in [0, 1], centre-cropped to SIDE x SIDE."""
    image = Image.open(io.BytesIO(blob)).convert("RGB")
    return F.center_crop(F.to_dtype(F.pil_to_tensor(image), torch.float64, scale=True), [SIDE, SIDE])


def kappa_of(variants: dict, name: str, mode: IM, scale: float) -> float | None:
    """The κ of variant ``name`` for a cell, or None if the variant has none there."""
    kappas = variants[name]
    if isinstance(kappas, dict):
        return kappas.get(f"{mode.name}@{scale}")
    return kappas


def cell_variants(variants: dict, mode: IM, scale: float) -> list[str]:
    """The conventional pipeline and every variant with a κ for this cell."""
    return ["conventional", *(n for n in variants if kappa_of(variants, n, mode, scale) is not None)]


def image_rows(x: torch.Tensor, variants: dict) -> list[dict]:
    """Metrics of every (mode, scale, variant) cell for one image; variants map names to a κ or {cell: κ}.

    Ours is ``simulate_low_resolution`` with ``clip`` (the default), the output unclamped (``clip_output=False``,
    as recorded before the option existed) and the variant's smoothing, exactly what
    ``compare.ours(mode, clip=True, smoothing=κ)`` returns first; the halo bounds of the original are computed once
    per scale.
    """
    rows = []
    for scale in SCALES:
        nyq = scale / 2
        reference_band = band_energy(x, nyq / 2, nyq)
        bounds = halo_bounds(x, scale)
        for mode in MODES:
            outputs = {"conventional": conventional(mode)(x, scale)[0]}
            for name in cell_variants(variants, mode, scale)[1:]:
                kappa = kappa_of(variants, name, mode, scale)
                outputs[name] = simulate_low_resolution(x, scale, mode, smoothing=kappa, clip_output=False)
            for name, out in outputs.items():
                rows.append({
                    "mode": mode.name,
                    "scale": scale,
                    "variant": name,
                    "psnr": psnr(out, x),
                    "gain_high": band_energy(out, nyq / 2, nyq) / reference_band,
                    "halo": halo_share(out, bounds),
                })
    return rows


def worker(split: str, names: list[str], variants: dict, shard: Path) -> None:
    """Process ``names``, one fsynced JSONL line each, appended to ``shard``."""
    torch.set_num_threads(1)
    wanted = set(names)
    if not wanted:
        return
    with tarfile.open(ARCHIVE, "r:gz") as t, shard.open("a") as f:
        for m in t:
            if m.name not in wanted:
                continue
            rows = image_rows(to_tensor(t.extractfile(m).read()), variants)
            f.write(json.dumps({"split": split, "name": m.name, "rows": rows}) + "\n")
            f.flush()
            os.fsync(f.fileno())


def read_records(tag: str) -> list[dict]:
    """Every record in the phase's shards, whatever worker count wrote them."""
    return [
        json.loads(line)
        for shard in sorted(OUT.glob(f"{tag}_shard*.jsonl"))
        for line in shard.read_text().splitlines()
        if line.strip()
    ]


def run_split(split: str, names: list[str], variants: dict, workers: int, tag: str) -> list[dict]:
    """All images of a split through ``workers`` single-threaded processes; returns every record, one per image."""
    OUT.mkdir(parents=True, exist_ok=True)
    config = json.dumps(
        {
            "variants": variants,
            "side": SIDE,
            "modes": [m.name for m in MODES],
            "scales": SCALES,
            "images": hashlib.sha256("\n".join(names).encode()).hexdigest(),
        },
        sort_keys=True,
    )
    config_file = OUT / f"{tag}_config.json"
    existing = read_records(tag)
    if config_file.exists() and config_file.read_text() != config:
        raise SystemExit(f"{tag}: shards were made with another configuration; delete {OUT}/{tag}_* to recompute.")
    if existing and not config_file.exists():
        raise SystemExit(f"{tag}: shards without a recorded configuration; delete {OUT}/{tag}_* to recompute.")
    config_file.write_text(config)
    remaining = sorted(set(names) - {r["name"] for r in existing})
    context = mp.get_context("spawn")
    processes = [
        context.Process(target=worker, args=(split, remaining[i::workers], variants, OUT / f"{tag}_shard{i}.jsonl"))
        for i in range(workers)
    ]
    for p in processes:
        p.start()
    for p in processes:
        p.join()
        if p.exitcode != 0:
            raise SystemExit(f"A {tag} worker failed (exit code {p.exitcode}); rerun to resume.")
    records = read_records(tag)
    found = [r["name"] for r in records]
    if len(found) != len(set(found)):
        raise SystemExit(f"{tag}: some images were processed twice; delete {OUT}/{tag}_* to recompute.")
    if set(found) != set(names):
        raise SystemExit(f"{tag}: {len(set(names) - set(found))} images missing; rerun to resume.")
    return records


def kappa_for_edges(mode: IM, scale: float) -> tuple[float, float]:
    """Smallest κ (bisection) whose mid-tone overshoot is at most the conventional one plus EDGE_TOLERANCE.

    Returns that κ and the conventional overshoot.
    """
    target = step_overshoot(conventional(mode), scale, 0.3, 0.7)

    def excess(kappa: float) -> float:
        return step_overshoot(ours(mode, clip=True, smoothing=kappa), scale, 0.3, 0.7) - target - EDGE_TOLERANCE

    low, high = 0.0, 4.0
    if excess(low) <= 0 or excess(high) > 0:
        raise SystemExit(f"{mode.name} at {scale}: the overshoot does not fall to the conventional level in [0, 4].")
    for _ in range(30):
        middle = (low + high) / 2
        low, high = (middle, high) if excess(middle) > 0 else (low, middle)
    return high, target


def mean_by_cell(records: list[dict], metric: str) -> dict[tuple, float]:
    """Mean of ``metric`` over images for every (mode, scale, variant)."""
    sums: dict[tuple, list[float]] = {}
    for record in records:
        for row in record["rows"]:
            sums.setdefault((row["mode"], row["scale"], row["variant"]), []).append(row[metric])
    return {key: float(np.mean(values)) for key, values in sums.items()}


def kappa_for_halo(train: list[dict], mode: IM, scale: float) -> float:
    """κ at which the mean halo share on the train sample first falls to the conventional one (linear on the grid)."""
    means = mean_by_cell(train, "halo")
    target = means[(mode.name, scale, "conventional")]
    curve = [(k, means[(mode.name, scale, f"κ={k}")]) for k in KAPPAS]
    for (k0, h0), (k1, h1) in itertools.pairwise(curve):
        if (h0 - target) * (h1 - target) <= 0 and h0 != h1:
            return k0 + (target - h0) * (k1 - k0) / (h1 - h0)
    raise SystemExit(f"{mode.name} at {scale}: the halo share never meets the conventional level on the grid.")


def paired(records: list[dict], mode: str, scale: float, variant: str, rng: np.random.Generator) -> dict:
    """Per-image ΔPSNR (variant - conventional): mean, 95% bootstrap interval, win rate, 5th and 95th percentiles."""
    deltas = []
    for record in records:
        cell = {r["variant"]: r for r in record["rows"] if r["mode"] == mode and r["scale"] == scale}
        deltas.append(cell[variant]["psnr"] - cell["conventional"]["psnr"])
    deltas = np.asarray(deltas)
    boot = deltas[rng.integers(0, len(deltas), (BOOTSTRAP, len(deltas)))].mean(1)
    return {
        "mean": float(deltas.mean()),
        "ci": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
        "wins": float((deltas > 0).mean()),
        "p05": float(np.quantile(deltas, 0.05)),
        "p95": float(np.quantile(deltas, 0.95)),
    }


def main() -> None:
    """Run the three phases and write the tables."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--val-limit", type=int, default=0, help="a seeded random subset of N val images (smoke run)")
    args = parser.parse_args()

    edges = {f"{m.name}@{s}": kappa_for_edges(m, s) for m in MODES for s in SCALES}
    print("κ*_edge:", {c: round(k, 4) for c, (k, _) in edges.items()}, flush=True)
    grid = {f"κ={k}": k for k in KAPPAS}
    train = run_split("train", selection("train"), grid, args.workers, "train")
    halos = {f"{IM.BICUBIC.name}@{s}": kappa_for_halo(train, IM.BICUBIC, s) for s in SCALES}
    print("κ*_halo:", {c: round(k, 4) for c, k in halos.items()}, flush=True)
    variants = grid | {"κ*_edge": {c: k for c, (k, _) in edges.items()}, "κ*_halo": halos}
    names = selection("val")
    if args.val_limit:
        pick = torch.randperm(len(names), generator=torch.Generator().manual_seed(SEED + 1))[: args.val_limit]
        names = sorted(names[i] for i in pick.tolist())
    tag = "val" if not args.val_limit else f"val{args.val_limit}"
    val = run_split("val", names, variants, args.workers, tag)

    rng = np.random.default_rng(SEED)
    cells = [(m, s, v) for m in MODES for s in SCALES for v in cell_variants(variants, m, s)]
    means = {metric: mean_by_cell(val, metric) for metric in ("psnr", "gain_high", "halo")}
    overshoot = {}
    for m, s, v in cells:
        method = conventional(m) if v == "conventional" else ours(m, clip=True, smoothing=kappa_of(variants, v, m, s))
        overshoot[(m.name, s, v)] = step_overshoot(method, s, 0.3, 0.7)
    stats = {(m.name, s, v): paired(val, m.name, s, v, rng) for m, s, v in cells}
    self_check = max(
        abs(x)
        for m in MODES
        for s in SCALES
        for x in [stats[(m.name, s, "conventional")]["mean"], *stats[(m.name, s, "conventional")]["ci"]]
    )
    if self_check > 0.0:
        raise SystemExit(f"Conventional against itself gave {self_check}; the paired statistics are wrong.")

    summary = {
        "n_val": len(val),
        "n_train": len(train),
        "edge_tolerance": EDGE_TOLERANCE,
        "kappa_edge": {c: k for c, (k, _) in edges.items()},
        "conventional_midtone_overshoot": {c: o for c, (_, o) in edges.items()},
        "kappa_halo": halos,
        "cells": [
            {
                "mode": m.name,
                "scale": s,
                "variant": v,
                "kappa": None if v == "conventional" else kappa_of(variants, v, m, s),
                "psnr": means["psnr"][(m.name, s, v)],
                "gain_high": means["gain_high"][(m.name, s, v)],
                "halo": means["halo"][(m.name, s, v)],
                "midtone_overshoot": overshoot[(m.name, s, v)],
                "delta_psnr": stats[(m.name, s, v)],
            }
            for m, s, v in cells
        ],
    }
    name = "imagenette_validation" if not args.val_limit else f"imagenette_validation_val{args.val_limit}"
    (ROOT / "results" / f"{name}.json").write_text(json.dumps(summary, indent=1) + "\n")
    lines = [
        "# ImageNette validation (generated by `experiments/imagenette_validation.py`)",
        "",
        (
            f"Val images: {len(val)}; train sample for κ*_halo: {len(train)}. Centre crop {SIDE} x {SIDE}. "
            f"ΔPSNR is per image against the conventional pipeline, mean with 95% bootstrap interval ({BOOTSTRAP} "
            "resamples of images), share of images where the variant wins, and 5th percentile. Conventional against "
            "itself: exactly 0 (checked). κ*_edge: smallest κ with mid-tone overshoot at most the conventional one "
            f"+ {EDGE_TOLERANCE:g}; κ*_halo (BICUBIC only): first κ whose mean halo share on the train sample falls "
            "to the conventional one."
        ),
        "",
    ]
    for m in MODES:
        for s in SCALES:
            cell = f"{m.name}@{s}"
            halo_text = f"{halos[cell]:.3f}" if cell in halos else "n/a"
            lines += [
                f"## {m.name}, scale {s} (κ*_edge = {summary['kappa_edge'][cell]:.3f}, κ*_halo = {halo_text})",
                "",
                "| variant | κ | PSNR (dB) | ΔPSNR (dB) [95% CI] | wins | ΔPSNR p05 | gain [f/2, f] | halo px | overshoot 0.3→0.7 |",
                "|---|---|---|---|---|---|---|---|---|",
            ]
            for c in summary["cells"]:
                if c["mode"] == m.name and c["scale"] == s:
                    d = c["delta_psnr"]
                    kappa = "–" if c["kappa"] is None else f"{c['kappa']:.3f}"
                    lines.append(
                        f"| {c['variant']} | {kappa} | {c['psnr']:.2f} | {d['mean']:+.3f} [{d['ci'][0]:+.3f}, "
                        f"{d['ci'][1]:+.3f}] | {100 * d['wins']:.1f}% | {d['p05']:+.3f} | {c['gain_high']:.3f} | "
                        f"{100 * c['halo']:.3f}% | {100 * c['midtone_overshoot']:.2f}% |"
                    )
            lines.append("")
    (ROOT / "results" / f"{name}.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
