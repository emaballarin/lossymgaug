"""Cost of the least-squares downscale on large images: dense ``D`` against row blocks, and the build per cache miss.

For each side, scale and device: the fill of the row-block form (its entries over the dense ``D``'s), the time to apply
``D`` along one axis of a ``(3, size, size)`` float32 image in both forms (median of repeats), and the build time of
``D`` before (dense Gram, dense Cholesky solve) and now (banded Gram, block-tridiagonal Cholesky solve), with the
largest difference between the two ``D``. Writes ``results/large_images.md`` and ``.json``.
Run from the project root: ``python experiments/large_images.py``.
"""

import json
import statistics
import time
from pathlib import Path

import torch
from torchvision.transforms.v2 import InterpolationMode as IM

from lossymgaug import lowres as L

ROOT = Path(__file__).resolve().parent.parent
SIDES = (512, 1024, 2048, 4096)
SCALES = (0.95, 0.75, 0.5, 0.37, 0.25)
REPEATS = 7
MODE = IM.BICUBIC


def median_ms(fn, device: torch.device) -> float:
    """Median wall time of ``fn`` in milliseconds, after one warm-up call."""
    fn()
    times = []
    for _ in range(REPEATS):
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(1e3 * (time.perf_counter() - start))
    return statistics.median(times)


def forced_blocks(down: torch.Tensor) -> L._BlockedDown:
    """``down`` as row blocks whatever its fill."""
    saved = L._BLOCK_MAX_FILL, L._BLOCK_MAX_FILL_OTHER
    L._BLOCK_MAX_FILL, L._BLOCK_MAX_FILL_OTHER = {}, float("inf")
    try:
        return L._blocked(down)
    finally:
        L._BLOCK_MAX_FILL, L._BLOCK_MAX_FILL_OTHER = saved


def previous_build(size: int, low: int, dtype: torch.dtype) -> torch.Tensor:
    """``D`` as built before the banded solve (dense Gram, dense Cholesky, dense solve, flush), in ``dtype``."""
    basis = torch.eye(low, dtype=dtype).reshape(low, 1, 1, low)
    up = L.F.resize(basis, [1, size], interpolation=MODE, antialias=True).reshape(low, size).T.double()
    down = torch.cholesky_solve(up.T.contiguous(), torch.linalg.cholesky(up.T @ up))
    return torch.where(down.abs() < L._FLUSH_RELATIVE * down.abs().max(), 0.0, down).to(dtype)


def build_ms(size: int, low: int, previous: bool) -> float:
    """Build time of the float32 ``D`` on CPU, by the previous or the current builder."""
    start = time.perf_counter()
    if previous:
        previous_build(size, low, torch.float32)
    else:
        L._build_operators(size, low, MODE, torch.device("cpu"), torch.float32, 0.0)
    return 1e3 * (time.perf_counter() - start)


def build_gap(size: int, low: int) -> float:
    """Largest difference between the float64 ``D`` of the two builders."""
    current = L._build_operators(size, low, MODE, torch.device("cpu"), torch.float64, 0.0)[0]
    return (current - previous_build(size, low, torch.float64)).abs().max().item()


def main() -> None:
    """Run the benchmark and write the tables."""
    devices = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])
    rows = []
    for size in SIDES:
        for scale in SCALES:
            low = L.low_resolution_size(size, scale)
            if low <= L._BLOCK_ROWS:
                continue  # a single block: nothing to compare
            row = {"size": size, "scale": scale, "low": low}
            row["build_previous_ms"] = build_ms(size, low, previous=True)
            row["build_current_ms"] = build_ms(size, low, previous=False)
            row["build_gap"] = build_gap(size, low)
            for device in devices:
                dense, _ = L._build_operators(size, low, MODE, device, torch.float32, 0.0)
                blocks = forced_blocks(dense)
                row["fill"] = blocks.weights.numel() / dense.numel()
                row["dense_mib"] = dense.numel() * 4 / 2**20
                row["blocks_mib"] = blocks.weights.numel() * 4 / 2**20
                x = torch.rand(3, size, size, device=device)
                row[f"apply_dense_ms_{device.type}"] = median_ms(lambda d=dense, x=x: d @ x, device)
                row[f"apply_blocks_ms_{device.type}"] = median_ms(lambda b=blocks, x=x: L._apply_down(b, x, -2), device)
                del dense, blocks, x
            for device in devices:
                chosen = L._blocked(L._build_operators(size, low, MODE, device, torch.float32, 0.0)[0])
                row[f"chosen_{device.type}"] = "blocks" if isinstance(chosen, L._BlockedDown) else "dense"
            rows.append(row)
            print(row, flush=True)
    (ROOT / "results" / "large_images.json").write_text(json.dumps({"mode": MODE.name, "rows": rows}, indent=1) + "\n")
    head = "| side | scale | low | fill | MiB dense → blocks | build ms (before → now, ×) | max ΔD (float64) |"
    sep = "|---|---|---|---|---|---|---|"
    for device in devices:
        head += f" apply ms {device.type} (dense → blocks, ×) | chosen {device.type} |"
        sep += "---|---|"
    lines = [
        "# Large images (generated by `experiments/large_images.py`)",
        "",
        (
            f"{MODE.name}, float32, one axis of a (3, side, side) image; median of {REPEATS}. "
            f"Fill thresholds in use: {L._BLOCK_MAX_FILL}, other devices {L._BLOCK_MAX_FILL_OTHER}."
        ),
        "",
        head,
        sep,
    ]
    for r in rows:
        line = (
            f"| {r['size']} | {r['scale']} | {r['low']} | {r['fill']:.2f} | {r['dense_mib']:.1f} → {r['blocks_mib']:.1f} | "
            f"{r['build_previous_ms']:.0f} → {r['build_current_ms']:.0f} "
            f"({r['build_previous_ms'] / r['build_current_ms']:.1f}×) | {r['build_gap']:.1e} |"
        )
        for device in devices:
            d, b = r[f"apply_dense_ms_{device.type}"], r[f"apply_blocks_ms_{device.type}"]
            line += f" {d:.2f} → {b:.2f} ({d / b:.1f}×) | {r[f'chosen_{device.type}']} |"
        lines.append(line)
    (ROOT / "results" / "large_images.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
