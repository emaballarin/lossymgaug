"""Check that ``clip_output=False`` reproduces the package as it was before ``clip_output``, bit for bit.

Exports ``lossymgaug/`` at ``--ref`` (default ``f715e53``, the last commit without the option) with ``git archive``,
then computes ``simulate_low_resolution`` over a grid in two fresh interpreters, one on that copy (its defaults) and
one on the working tree (``clip_output=False`` wherever ``clip`` is on), and compares the outputs with
dtype, shape and raw bytes. Grid: random and hard-edged (0/1) float64 inputs, and a photo (Grace Hopper, matplotlib
sample data) in float64, float32 and uint8; 3 interpolations x scales 0.5, 0.37, 0.125 and 1.0 x options {defaults,
smoothing 0.5, downscale="resize", clip=False}; plus normalised float64 inputs with a per-channel ``value_range``. Rows
at scale 1.0 (the identity path) and with ``clip=False`` (which ignores ``clip_output``, so they run its default) never
reach the output clamp; they check that nothing else changed. Negative control: the
working tree's default must differ from the old default for ``BICUBIC`` on the photo, or the comparison could not
tell them apart. Writes ``results/clip_output_equivalence.txt``. Run from the project root:
``PYTHONPATH=. python experiments/clip_output_equivalence.py [--ref f715e53]``.
"""

import argparse
import inspect
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def compute(out_path: str, pin: bool) -> None:
    """Worker: every output of the grid with the ``lossymgaug`` first on ``sys.path``, saved to ``out_path``."""
    import matplotlib
    import numpy as np
    import PIL.Image
    import torch
    from torchvision.transforms.v2 import InterpolationMode as IM

    from lossymgaug import simulate_low_resolution

    has_option = "clip_output" in inspect.signature(simulate_low_resolution).parameters
    if pin and not has_option:
        raise SystemExit("The working tree has no clip_output: nothing to compare.")
    extra = {"clip_output": False} if pin else {}
    g = torch.Generator().manual_seed(0)
    photo_path = pathlib.Path(matplotlib.get_data_path()) / "sample_data" / "grace_hopper.jpg"
    photo = torch.from_numpy(np.asarray(PIL.Image.open(photo_path).convert("RGB")).copy()).permute(2, 0, 1)
    inputs = {
        "rand": torch.rand(3, 41, 29, generator=g, dtype=torch.float64),
        "edges": (torch.rand(3, 41, 29, generator=g, dtype=torch.float64) > 0.5).double(),
        "photo": photo.double() / 255,
        "photo-float32": photo.float() / 255,
        "photo-uint8": photo,
    }
    value_range = (tuple(-m / s for m, s in zip(MEAN, STD)), tuple((1 - m) / s for m, s in zip(MEAN, STD)))
    out = {}
    for name, x in inputs.items():
        for mode in (IM.BICUBIC, IM.BILINEAR, IM.NEAREST_EXACT):
            for scale in (0.5, 0.37, 0.125, 1.0):
                for opts in ({}, {"smoothing": 0.5}, {"downscale": "resize"}, {"clip": False}):
                    kwargs = opts if opts.get("clip") is False else {**opts, **extra}
                    out[f"{name}/{mode.name}/{scale}/{opts}"] = simulate_low_resolution(x, scale, mode, **kwargs)
        if x.dtype == torch.float64:
            mean = torch.tensor(MEAN, dtype=x.dtype)[:, None, None]
            std = torch.tensor(STD, dtype=x.dtype)[:, None, None]
            out[f"{name}/normalised"] = simulate_low_resolution(
                (x - mean) / std, 0.37, value_range=value_range, **extra
            )
    out["control/photo-default"] = simulate_low_resolution(inputs["photo"], 0.37)
    import lossymgaug

    meta = {"file": lossymgaug.__file__, "version": str(lossymgaug.__version__), "torch": str(torch.__version__)}
    torch.save({"outputs": out, "meta": meta}, out_path)


def run_worker(package_root: pathlib.Path, out_path: pathlib.Path, pin: bool) -> None:
    """Run ``compute`` in a fresh isolated interpreter with ``package_root`` first on ``sys.path``."""
    code = (
        f"import sys; sys.path.insert(0, {str(package_root)!r}); sys.path.insert(1, {str(ROOT / 'experiments')!r}); "
        f"import clip_output_equivalence as e; e.compute({str(out_path)!r}, {pin})"
    )
    subprocess.run([sys.executable, "-I", "-c", code], check=True)


def main() -> None:
    """Export the old package, run both workers, compare, write the report; exit 1 on any mismatch."""
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", default="f715e53")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        old_root = pathlib.Path(tmp) / "old"
        old_root.mkdir()
        archive = subprocess.run(
            ["git", "archive", args.ref, "lossymgaug"], cwd=ROOT, check=True, capture_output=True
        ).stdout
        subprocess.run(["tar", "-x", "-C", str(old_root)], input=archive, check=True)
        version = ROOT / "lossymgaug" / "_version.py"
        if version.exists():  # generated, untracked: absent from the archive
            shutil.copy(version, old_root / "lossymgaug" / "_version.py")
        run_worker(old_root, pathlib.Path(tmp) / "old.pt", pin=False)
        run_worker(ROOT, pathlib.Path(tmp) / "new.pt", pin=True)
        old_run, new_run = torch.load(pathlib.Path(tmp) / "old.pt"), torch.load(pathlib.Path(tmp) / "new.pt")
    old, new = old_run["outputs"], new_run["outputs"]
    old_run["meta"]["version"] = f"{args.ref} (git archive; its _version.py copied from the working tree)"
    lines = [
        f"old: {old_run['meta']}",
        f"new: {new_run['meta']}",
        f"Working tree with clip_output=False wherever clip is on, against the defaults at {args.ref}:",
    ]
    grids_match = old.keys() == new.keys()
    if grids_match:
        control_differs = not identical(old.pop("control/photo-default"), new.pop("control/photo-default"))
        mismatched = [key for key in old if not identical(old[key], new[key])]
        lines += [
            f"{len(old) - len(mismatched)}/{len(old)} outputs bit-identical (dtype, shape and bytes)",
            *(f"MISMATCH {key}" for key in mismatched),
            f"negative control (new default differs from the old one, BICUBIC photo at 0.37): {control_differs}",
        ]
    else:
        control_differs, mismatched = False, []
        lines.append("FAILED: the two workers computed different grids.")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "clip_output_equivalence.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if not grids_match or mismatched or not control_differs:
        raise SystemExit(1)


def identical(a, b) -> bool:
    """Same dtype, shape and raw bytes (``torch.equal`` alone promotes dtypes and equates -0.0 with +0.0)."""
    import torch

    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


if __name__ == "__main__":
    main()
