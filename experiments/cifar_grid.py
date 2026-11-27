"""Grid of one CIFAR-10 image under the package defaults: low resolution and low rank, k = 32 down to 1.

Four rows, 32 columns. Rows: the colour image and its CIFARGS greyscale (``LuminanceGrayscale``), each simulated
at a k x k resolution (``SimulateLowResolution`` at ``scale = k / 32``) and approximated at rank k
(``LowRankApproximation(rank=k)``). Columns: k = 32 (the image itself: both transforms are exact there) to 1.
Everything else is the default: BICUBIC, least-squares downscale, ``smoothing=0``, clip; channel layout, double
centring, clip. The image stays uint8 throughout, as in a CIFAR pipeline. Writes ``results/cifar_grid.png`` and
``results/cifar_grid.txt`` (versions, and the PSNR of every tile against its row's source). Run from the project
root: ``python experiments/cifar_grid.py path/to/cifar-10-python.tar.gz [--index 23]``.
"""

import argparse
import hashlib
import math
import pickle
import tarfile
from pathlib import Path

import numpy as np
import torch
import torchvision
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.text import Text
from torchvision import tv_tensors

import lossymgaug
from lossymgaug import LowRankApproximation
from lossymgaug import LuminanceGrayscale
from lossymgaug import SimulateLowResolution
from lossymgaug.lowres import low_resolution_size

ROOT = Path(__file__).resolve().parent.parent
CIFAR10_MD5 = "c58f30108f718f92721af3b95e74349a"
SIDE = 32
KS = list(range(SIDE, 0, -1))
ZOOM, GAP, BAND_GAP = 4, 4, 20  # montage pixels: nearest-neighbour zoom, gap between tiles, gap between bands
DPI = 200
MARGIN_LEFT, MARGIN_RIGHT, MARGIN_TOP, MARGIN_BOTTOM = 330, 20, 120, 16
ROW_LABELS = ["Colour\nlow resolution k × k", "Colour\nrank k", "Greyscale\nlow resolution k × k", "Greyscale\nrank k"]
VERSION = getattr(lossymgaug, "__version__", "unknown")


def unpickle_member(archive: tarfile.TarFile, name: str) -> dict:
    """One pickled member of the CIFAR-10 tarball."""
    member = archive.extractfile(name)
    if member is None:
        raise SystemExit(f"{name} is missing from the tarball.")
    return pickle.load(member, encoding="bytes")


def load_test_image(tarball: Path, index: int) -> tuple[np.ndarray, str]:
    """Test image ``index`` as a ``(3, 32, 32)`` uint8 array, and its class name, from the canonical tarball."""
    digest = hashlib.md5(tarball.read_bytes()).hexdigest()
    if digest != CIFAR10_MD5:
        raise SystemExit(f"{tarball}: md5 {digest}, expected {CIFAR10_MD5} (not the canonical CIFAR-10 tarball).")
    with tarfile.open(tarball) as archive:
        batch = unpickle_member(archive, "cifar-10-batches-py/test_batch")
        meta = unpickle_member(archive, "cifar-10-batches-py/batches.meta")
    image = batch[b"data"][index].reshape(3, SIDE, SIDE)
    return image, meta[b"label_names"][batch[b"labels"][index]].decode()


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    """PSNR in dB between two uint8 images (inf when identical)."""
    mse = (a.double() - b.double()).pow(2).mean().item()
    return math.inf if mse == 0 else 10 * math.log10(255**2 / mse)


def tile(image: torch.Tensor) -> np.ndarray:
    """An RGB uint8 tile from a 1- or 3-channel image, zoomed by ``ZOOM`` with nearest neighbours."""
    rgb = image.expand(3, -1, -1).permute(1, 2, 0).numpy()
    return rgb.repeat(ZOOM, axis=0).repeat(ZOOM, axis=1)


def row_tops() -> list[int]:
    """Top montage row of each grid row: a small gap within a band, a larger one between colour and greyscale."""
    step = SIDE * ZOOM
    return [0, step + GAP, 2 * step + GAP + BAND_GAP, 3 * step + 2 * GAP + BAND_GAP]


def montage(rows: list[list[torch.Tensor]]) -> np.ndarray:
    """The grid as one white-backed RGB array."""
    step = SIDE * ZOOM
    tops = row_tops()
    width = len(KS) * step + (len(KS) - 1) * GAP
    canvas = np.full((tops[-1] + step, width, 3), 255, dtype=np.uint8)
    for top, row in zip(tops, rows):
        for column, image in enumerate(row):
            left = column * (step + GAP)
            canvas[top : top + step, left : left + step] = tile(image)
    return canvas


def build_figure(canvas: np.ndarray, title: str) -> Figure:
    """The montage at one figure pixel per montage pixel, with column (k) and row labels."""
    height, width = canvas.shape[:2]
    fig_w, fig_h = MARGIN_LEFT + width + MARGIN_RIGHT, MARGIN_TOP + height + MARGIN_BOTTOM
    fig = Figure(figsize=(fig_w / DPI, fig_h / DPI), dpi=DPI, facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_axes((MARGIN_LEFT / fig_w, MARGIN_BOTTOM / fig_h, width / fig_w, height / fig_h))
    ax.imshow(canvas, interpolation="nearest", aspect="auto")
    ax.set_axis_off()
    step = SIDE * ZOOM
    for column, k in enumerate(KS):
        ax.text(column * (step + GAP) + step / 2, -10, str(k), ha="center", va="bottom", fontsize=8)
    ax.text(-14, -10, "k", ha="right", va="bottom", fontsize=8)
    for top, label in zip(row_tops(), ROW_LABELS):
        ax.text(-14, top + step / 2, label, ha="right", va="center", fontsize=9)
    fig.text(MARGIN_LEFT / fig_w, 1 - 14 / fig_h, title, ha="left", va="top", fontsize=9)
    return fig


def check_text_layout(fig: Figure) -> None:
    """Raise if two labels overlap or a label leaves the figure."""
    canvas = fig.canvas
    if not isinstance(canvas, FigureCanvasAgg):
        raise SystemExit("The figure needs an Agg canvas.")
    canvas.draw()
    renderer = canvas.get_renderer()
    texts = [t for t in fig.findobj(Text) if isinstance(t, Text) and t.get_text().strip()]
    boxes = [(t.get_text(), t.get_window_extent(renderer)) for t in texts]
    for i, (text, box) in enumerate(boxes):
        if not fig.bbox.contains(box.x0, box.y0) or not fig.bbox.contains(box.x1, box.y1):
            raise SystemExit(f"Label {text!r} leaves the figure.")
        for other, other_box in boxes[i + 1 :]:
            if box.overlaps(other_box):
                raise SystemExit(f"Labels {text!r} and {other!r} overlap.")


def main() -> None:
    """Build the four rows, write the figure and the PSNR table."""
    parser = argparse.ArgumentParser(description="Grid of one CIFAR-10 image under the lossymgaug defaults.")
    parser.add_argument("tarball", type=Path, help="cifar-10-python.tar.gz (canonical, md5-checked)")
    parser.add_argument("--index", type=int, default=23, help="test-set index (default 23, a fire truck)")
    args = parser.parse_args()
    raw, name = load_test_image(args.tarball, args.index)
    colour = tv_tensors.Image(torch.from_numpy(raw.copy()))
    grey = LuminanceGrayscale()(colour)
    lowres = SimulateLowResolution(scale=(1 / SIDE, 1.0))
    lowrank = LowRankApproximation(rank=(1, SIDE))
    if any(low_resolution_size(SIDE, k / SIDE) != k for k in KS):
        raise SystemExit("scale = k / 32 does not give a k x k grid.")
    rows: list[list[torch.Tensor]] = []
    for source in (colour, grey):
        rows += [[lowres(source, scale=k / SIDE) for k in KS], [lowrank(source, rank=k) for k in KS]]
    sources = [colour, colour, grey, grey]
    title = f"CIFAR-10 test image {args.index} ({name}) under lossymgaug {VERSION} defaults"
    fig = build_figure(montage(rows), title)
    check_text_layout(fig)
    out = ROOT / "results" / "cifar_grid.png"
    fig.savefig(out, dpi=DPI, facecolor="white")
    versions = f"torch {torch.__version__}, torchvision {torchvision.__version__}"
    lines = [
        f"lossymgaug {VERSION} ({Path(lossymgaug.__file__).parent}), {versions}",
        f"CIFAR-10 test image {args.index} ({name}), uint8 throughout; greyscale = LuminanceGrayscale()",
        "PSNR (dB) of each tile against its row's source (the colour image, or its greyscale):",
        f"{'k':>3}  {'colour low-res':>14}  {'colour rank':>11}  {'grey low-res':>12}  {'grey rank':>9}",
    ]
    widths = (14, 11, 12, 9)
    for column, k in enumerate(KS):
        values = [psnr(row[column], source) for row, source in zip(rows, sources)]
        lines.append(f"{k:>3}  " + "  ".join(f"{v:>{w}.2f}" for v, w in zip(values, widths)))
    (ROOT / "results" / "cifar_grid.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
