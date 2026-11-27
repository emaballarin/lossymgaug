"""Exhaustive check: ``rgb_to_luminance_grayscale`` on uint8 equals CIFARGS's ``grey.luminance`` on every RGB triple.

Loads ``grey.py`` from the CIFARGS builder (the first argument, or the ``CIFARGS_GREY`` environment variable),
compares all 2**24 triples in chunks, also on CUDA when available, and writes ``results/grayscale_vs_cifargs.txt``
(the reference identified by its SHA-256). Run from the project root:
``python experiments/grayscale_vs_cifargs.py path/to/grey.py``.
"""

import hashlib
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import torch

from lossymgaug import rgb_to_luminance_grayscale
from lossymgaug.grayscale import _decoded_levels

ROOT = Path(__file__).resolve().parent.parent
CHUNK = 1 << 20


def load_grey(path: Path):
    """The CIFARGS ``grey`` module, loaded from its file."""
    spec = importlib.util.spec_from_file_location("cifargs_grey", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Cannot load {path}.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    """Compare every triple and the decoded levels; exit 1 on any difference."""
    source = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("CIFARGS_GREY", "")
    if not source or not Path(source).is_file():
        raise SystemExit("Give the CIFARGS grey.py as the first argument or in CIFARGS_GREY.")
    grey = load_grey(Path(source))
    digest = hashlib.sha256(Path(source).read_bytes()).hexdigest()
    lut_gap = np.abs(_decoded_levels(256, torch.device("cpu")).numpy() - grey._DECODE).max()
    mismatches, worst, cuda_mismatches = 0, 0, 0
    cuda = torch.cuda.is_available()
    codes = np.arange(1 << 24, dtype=np.uint32)
    for start in range(0, codes.size, CHUNK):
        c = codes[start : start + CHUNK]
        rgb = np.stack([(c >> 16) & 255, (c >> 8) & 255, c & 255], axis=-1).astype(np.uint8)
        expected = grey.luminance(rgb)
        got = rgb_to_luminance_grayscale(torch.from_numpy(rgb.T.copy()).reshape(3, 1, -1))[0, 0].numpy()
        diff = np.abs(got.astype(np.int16) - expected.astype(np.int16))
        mismatches += int((diff != 0).sum())
        worst = max(worst, int(diff.max()))
        if cuda:
            on_cuda = rgb_to_luminance_grayscale(torch.from_numpy(rgb.T.copy()).reshape(3, 1, -1).cuda())[0, 0]
            cuda_mismatches += int((on_cuda.cpu().numpy() != expected).sum())
    lines = [
        f"reference: CIFARGS grey.py, sha256 {digest}",
        f"decoded 8-bit levels, max |difference|: {lut_gap:.3e}",
        f"RGB triples compared: {codes.size}",
        f"mismatching triples: {mismatches} (largest difference {worst} levels)",
        f"mismatching triples on CUDA: {cuda_mismatches if cuda else 'not run (no CUDA)'}",
    ]
    (ROOT / "results" / "grayscale_vs_cifargs.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if mismatches or cuda_mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
