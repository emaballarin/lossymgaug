"""Check that the test suite catches plausible wrong implementations of the ``lossymgaug`` package.

Each mutant is one exact text replacement in one module of a temporary copy of the package;
the suite must report a failing test on it (a collection or import error does
not count; a test failing on the bug's own exception does). Run from the project root: ``python experiments/mutation_check.py``.
"""

import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "lossymgaug"
LOWRES_MUTANTS = {
    "standard antialiased downscale": (
        "            down = torch.cholesky_solve(rhs, torch.linalg.cholesky(normal))\n",
        "            basis_d = torch.eye(size, dtype=torch.float64).reshape(size, 1, 1, size)\n            std = F.resize(basis_d, [1, low], interpolation=mode, antialias=True).reshape(size, low).T.contiguous()\n            down = std\n",
    ),
    "oblique consistent downscale": (
        "            down = torch.cholesky_solve(rhs, torch.linalg.cholesky(normal))\n",
        "            basis_d = torch.eye(size, dtype=torch.float64).reshape(size, 1, 1, size)\n            std = F.resize(basis_d, [1, low], interpolation=mode, antialias=True).reshape(size, low).T.contiguous()\n            down = torch.linalg.solve(std @ up64, std)\n",
    ),
    "operators from a=-0.75 upscaler": (
        "F.resize(basis, [1, size], interpolation=mode, antialias=True)",
        "F.resize(basis, [1, size], interpolation=mode, antialias=False)",
    ),
    "upscale with a=-0.75": (
        "F.resize(flat, [height, width], interpolation=opts.mode, antialias=True)",
        "F.resize(flat, [height, width], interpolation=opts.mode, antialias=False)",
    ),
    "flush threshold too coarse": (
        "_FLUSH_RELATIVE = 1e-20",
        "_FLUSH_RELATIVE = 1e-3",
    ),
    "floor the low-resolution side": (
        "math.floor(size * _check_scale(scale) + 0.5)",
        "math.floor(size * _check_scale(scale))",
    ),
    "round ties to even": (
        "math.floor(size * _check_scale(scale) + 0.5)",
        "round(size * _check_scale(scale))",
    ),
    "fixed-seed scale draw": (
        ".uniform_(low, high).item()",
        ".uniform_(low, high, generator=torch.Generator().manual_seed(0)).item()",
    ),
    "cache cast inside inference mode": (
        "    with torch.inference_mode(False):\n        return _blocked(_build_operators",
        "    if True:\n        return _blocked(_build_operators",
    ),
    "D from the float64 upscaler": (
        "torch.eye(low, dtype=dtype, device=device)",
        'torch.eye(low, dtype=torch.float64, device="cpu")',
    ),
    "smoothing ignored": (
        "if smoothing > 0.0 and 1 < low < size:",
        "if False:",
    ),
    "smoothing guard drops low > 1": (
        "if smoothing > 0.0 and 1 < low < size:",
        "if smoothing > 0.0 and low < size:",
    ),
    "smoothing skipped at low side 2": (
        "if smoothing > 0.0 and 1 < low < size:",
        "if smoothing > 0.0 and 2 < low < size:",
    ),
    "resize path skips clip": (
        "    if opts.clip:\n        low = low.clamp(lowest, highest)\n",
        '    if opts.clip and opts.downscale != "resize":\n        low = low.clamp(lowest, highest)\n',
    ),
    "unnormalised smoothing weight": (
        "weight = smoothing * (nyquist @ normal @ nyquist) / (nyquist @ penalty @ nyquist)",
        "weight = smoothing",
    ),
    "penalty with fixed ends": (
        "penalty[0, 0] = penalty[-1, -1] = 1.0",
        "penalty[0, 0] = penalty[-1, -1] = 2.0",
    ),
    "penalty without couplings": (
        "    penalty.diagonal(1).fill_(-1.0)\n    penalty.diagonal(-1).fill_(-1.0)\n",
        "",
    ),
    "smoothing dropped on one axis": (
        "image.device, work, opts.smoothing), low, -2)",
        "image.device, work, 0.0), low, -2)",
    ),
    "resize downscale ignored": (
        'if opts.downscale == "resize":',
        "if False:",
    ),
    "smoothing allowed with resize": (
        'if downscale == "resize" and smoothing > 0.0:',
        "if False:",
    ),
    "transform drops smoothing": (
        "            smoothing=self.smoothing,\n",
        "            smoothing=0.0,\n",
    ),
    "clip ignored": (
        "    if opts.clip:\n        low = low.clamp(lowest, highest)\n",
        "    if False:\n        low = low.clamp(lowest, highest)\n",
    ),
    "transform drops value_range": (
        "            value_range=self.value_range,\n",
        "            value_range=None,\n",
    ),
    "output clamp dropped": (
        "    if opts.clip and opts.clip_output:\n        out = out.clamp(lowest, highest)\n",
        "",
    ),
    "output clamped to [0, 1] whatever value_range": (
        "        out = out.clamp(lowest, highest)\n",
        "        out = out.clamp(0.0, 1.0)\n",
    ),
    "output clamp without clip": (
        "if opts.clip and opts.clip_output:",
        "if opts.clip_output:",
    ),
    "transform drops clip_output": (
        "            clip_output=self.clip_output,\n",
        "            clip_output=True,\n",
    ),
    "functional clip_output off by default": (
        "    clip_output: bool = True,\n) -> torch.Tensor | PIL.Image.Image:",
        "    clip_output: bool = False,\n) -> torch.Tensor | PIL.Image.Image:",
    ),
    "transform clip_output off by default": (
        "        clip_output: bool = True,\n    ) -> None:",
        "        clip_output: bool = False,\n    ) -> None:",
    ),
    "row blocks never used": (
        "_BLOCK_MAX_FILL.get(down.device.type, _BLOCK_MAX_FILL_OTHER) * low * size:\n        return down\n",
        "-1:\n        return down\n",
    ),
    "CUDA row blocks never used": (
        "_BLOCK_MAX_FILL_OTHER = 0.15",
        "_BLOCK_MAX_FILL_OTHER = 0.0",
    ),
    "window start not clamped at the border": (
        "starts = [min(start, size - width) for start, _ in spans]",
        "starts = [start for start, _ in spans]",
    ),
    "padding rows of the last block kept": (
        ".flatten(-3, -2)[..., : down.low, :]",
        ".flatten(-3, -2)",
    ),
    "width axis applied as height": (
        "        return _apply_down(down, x.mT, -2).mT\n",
        "        return _apply_down(down, x, -2)\n",
    ),
    "Gram misses its outermost diagonal": (
        "for offset in range(reach + 1):",
        "for offset in range(reach):",
    ),
    "banded factor skips the Schur update": (
        "            diagonal = diagonal - coupling @ coupling.mT\n",
        "",
    ),
    "forward substitution skips the coupling": (
        "rhs[start:end] - couplings[k - 1] @ forward[-1]",
        "rhs[start:end]",
    ),
    "back substitution skips the coupling": (
        "forward[k] - couplings[k].mT @ solution[k + 1]",
        "forward[k]",
    ),
    "Gram without its lower diagonals": (
        "        normal.diagonal(-offset).copy_(diagonal)\n",
        "",
    ),
    "no range guard for clip": (
        "        check_clip_input(image, opts.value_range, remedy=_GUARD_REMEDY)\n",
        "        pass\n",
    ),
    "identity path ignores clip": (
        "        return finish(image.to(work).clamp(lowest, highest), dtype)\n",
        "        return image.clone()\n",
    ),
    "any keyword taken as scale": (
        'if set(given) != {"scale"}:',
        "if False:",
    ),
}


GRAYSCALE_MUTANTS = {
    "BT.601 weights": ("LUMINANCE_WEIGHTS = (0.2126, 0.7152, 0.0722)", "LUMINANCE_WEIGHTS = (0.299, 0.587, 0.114)"),
    "no sRGB decode": (
        "    return torch.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)\n",
        "    return v\n",
    ),
    "encode joins the curves at the decode threshold": ("y <= 0.0031308, 12.92 * y", "y <= 0.04045, 12.92 * y"),
    "integer levels truncated": ("* top).round_().to(dtype)", "* top).to(dtype)"),
    "three channels returned as one": ("    if num_output_channels == 3:\n", "    if False:\n"),
    "random decision inverted": ("torch.rand(1) < self.p", "torch.rand(1) >= self.p"),
    "random variant outputs one channel": (
        "_num_channels(inpt), check_range=self.check_range)",
        "1, check_range=self.check_range)",
    ),
    "no range guard for greyscale": (
        '            check_unit_range(image, reject_nan=False, remedy="Apply it before Normalize, or pass check_range=False.")\n',
        "            pass\n",
    ),
    "single-channel input converted": ("    if image.shape[-3] == 1:\n", "    if False:\n"),
    "uint16 decoded on 8-bit levels": ("_decoded_levels(top + 1, image.device)", "_decoded_levels(256, image.device)"),
    "non-bool decision accepted": (
        'if set(given) != {"apply"} or not isinstance(given["apply"], bool):',
        'if set(given) != {"apply"}:',
    ),
    "check_range ignored": (
        "        if check_range:\n            check_unit_range",
        "        if True:\n            check_unit_range",
    ),
    "LuminanceGrayscale drops check_range": (
        "rgb_to_luminance_grayscale(inpt, self.num_output_channels, check_range=self.check_range)",
        "rgb_to_luminance_grayscale(inpt, self.num_output_channels)",
    ),
    "RandomLuminanceGrayscale drops check_range": (
        "rgb_to_luminance_grayscale(inpt, _num_channels(inpt), check_range=self.check_range)",
        "rgb_to_luminance_grayscale(inpt, _num_channels(inpt))",
    ),
}
COMMON_MUTANTS = {
    "Image and Video not wrapped back": (
        "return tv_tensors.wrap(out, like=inpt)",
        "return out",
    ),
    "range guard disabled": (
        "if lowest < -FLOAT_RANGE_SLACK or highest > 1 + FLOAT_RANGE_SLACK:",
        "if False:",
    ),
    "no NaN guard": (
        "        if reject_nan:\n",
        "        if False:\n",
    ),
    "slack back to 0.5": (
        "FLOAT_RANGE_SLACK = 0.2",
        "FLOAT_RANGE_SLACK = 0.5",
    ),
    "no clamp of integer output": (
        "out.round_().clamp_(0, torch.iinfo(dtype).max).to(dtype)",
        "out.round_().to(dtype)",
    ),
    "truncate instead of round": (
        "out.round_().clamp_(0",
        "out.clamp_(0",
    ),
    "half precision returned as float32": (
        "        return out.to(dtype)\n",
        "        return out\n",
    ),
    "integer clip bound 1": (
        "return 0.0, (1.0 if image.dtype.is_floating_point else float(torch.iinfo(image.dtype).max))",
        "return 0.0, 1.0",
    ),
    "per-channel bounds on the width axis": (
        "shape = (len(lows), 1, 1)",
        "shape = (1, 1, len(lows))",
    ),
    "value_range allowed without clip": (
        '    if not clip:\n        raise ValueError("value_range sets',
        '    if False:\n        raise ValueError("value_range sets',
    ),
    "channel count of value_range unchecked": (
        "    if image.ndim < 3 or image.shape[-3] != len(lows):",
        "    if False:",
    ),
    "value_range ignored": (
        "    if value_range is None:\n        return 0.0",
        "    if True:\n        return 0.0",
    ),
    "value_range keeps the guard": (
        "    if value_range is None:\n        check_unit_range",
        "    if True:\n        check_unit_range",
    ),
    "NaN allowed with value_range": (
        "    elif image.dtype.is_floating_point and image.isnan().any():",
        "    elif False:",
    ),
    "given parameters ignored": (
        "        if given is not None and given[0] is self:\n",
        "        if False:\n",
    ),
    "scalar low not broadcast to the channels": (
        "            lows = lows * len(highs)\n",
        "            pass\n",
    ),
    "tensor bounds rejected": (
        "    if isinstance(bound, torch.Tensor):\n        bound = bound.flatten().tolist()\n",
        "",
    ),
    "slack down to 0.1": (
        "FLOAT_RANGE_SLACK = 0.2",
        "FLOAT_RANGE_SLACK = 0.1",
    ),
}
# Module file -> its mutants (name -> (anchor, replacement)).
LOWRANK_MUTANTS = {
    "centring with the grand mean only": (
        "    means = rows + columns - grand\n",
        "    means = grand\n",
    ),
    "centring with the row means only": (
        "    means = rows + columns - grand\n",
        "    means = rows\n",
    ),
    "centre ignored": (
        "centred, means = _double_centre(planes) if opts.centre else",
        "centred, means = _double_centre(planes) if False else",
    ),
    "energy rank one short": (
        "return (~reached).sum(-1).clamp_(max=squares.shape[-1] - 1) + 1",
        "return (~reached).sum(-1).clamp_(max=squares.shape[-1] - 1)",
    ),
    "energy on singular values, not their squares": (
        "squares = s.square()",
        "squares = torch.linalg.svdvals(matrices)",
    ),
    "shared rank ignored": (
        'if opts.shared_rank and opts.layout == "channel" and matrices.ndim >= 3:',
        "if False:",
    ),
    "fraction rounded down": (
        "max(1, math.floor(rank * min(height, width) + 0.5))",
        "max(1, math.floor(rank * min(height, width)))",
    ),
    "fraction of the long side": (
        "rank * min(height, width)",
        "rank * max(height, width)",
    ),
    "joint layout mixes rows and channels": (
        "matrices = centred.movedim(-3, -2).reshape(",
        "matrices = centred.reshape(",
    ),
    "luma with Rec. 709 weights": (
        "LUMA_WEIGHTS = (0.299, 0.587, 0.114)",
        "LUMA_WEIGHTS = (0.2126, 0.7152, 0.0722)",
    ),
    "luma output is the grey plane": (
        "out = x + (approximated - planes) if luma else approximated",
        "out = approximated.expand_as(x) if luma else approximated",
    ),
    "low-rank clip skipped": (
        "    if opts.clip:\n        out = out.clamp(lowest, highest)\n",
        "    if False:\n        out = out.clamp(lowest, highest)\n",
    ),
    "NaN accepted by the SVD": (
        'if dtype.is_floating_point and image.isnan().any():\n        raise ValueError("Got NaN pixels; the SVD',
        'if False:\n        raise ValueError("Got NaN pixels; the SVD',
    ),
    "low-rank range guard skipped": (
        "        check_clip_input(image, opts.value_range, remedy=_GUARD_REMEDY)\n",
        "        pass\n",
    ),
    "integer rank draws miss the top": (
        "torch.randint(low, high + 1, ())",
        "torch.randint(low, high, ())",
    ),
    "transform drops layout": (
        "            layout=self.layout,  # type: ignore[arg-type]\n",
        '            layout="channel",  # type: ignore[arg-type]\n',
    ),
    "rank mask keeps one too many": (
        "keep = torch.arange(s.shape[-1], device=s.device) < torch.as_tensor(ranks",
        "keep = torch.arange(s.shape[-1], device=s.device) <= torch.as_tensor(ranks",
    ),
    "unknown per-call keywords accepted": (
        'if not set(given) <= {"rank", "energy"}:',
        "if False:",
    ),
    "low-rank transform drops shared_rank": (
        "            shared_rank=self.shared_rank,\n",
        "            shared_rank=False,\n",
    ),
    "low-rank transform drops value_range": (
        "            value_range=self.value_range,\n",
        "            value_range=None,\n",
    ),
}
MUTANTS = {
    "lowres.py": LOWRES_MUTANTS,
    "grayscale.py": GRAYSCALE_MUTANTS,
    "_common.py": COMMON_MUTANTS,
    "lowrank.py": LOWRANK_MUTANTS,
}


def main() -> None:
    """Run every mutant (or those of the module files named as arguments); exit 1 if any survives.

    Every anchor is checked to match exactly once, whichever mutants run.
    """
    plan = [(module, name, old, new) for module, mutants in MUTANTS.items() for name, (old, new) in mutants.items()]
    unknown = set(sys.argv[1:]) - set(MUTANTS)
    if unknown:
        raise SystemExit(f"Unknown module files {sorted(unknown)}; choose among {sorted(MUTANTS)}.")
    for module, name, old, _ in plan:
        count = (PACKAGE / module).read_text().count(old)
        if count != 1:
            raise SystemExit(f"Anchor for {name!r} in {module} matches {count} times; update the mutant.")
    if len({name for _, name, _, _ in plan}) != len(plan):
        raise SystemExit("Mutant names must be unique across modules.")
    if len(sys.argv) > 1:
        plan = [entry for entry in plan if entry[0] in sys.argv[1:]]
    survivors = []
    for module, name, old, new in plan:
        with tempfile.TemporaryDirectory() as tmp:
            copy = pathlib.Path(tmp) / PACKAGE.name
            shutil.copytree(PACKAGE, copy, ignore=shutil.ignore_patterns("__pycache__"))
            target = copy / module
            target.write_text(target.read_text().replace(old, new))
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-q",
                    "-p",
                    "no:cacheprovider",
                    "--tb=line",
                    "-rf",
                    "-o",
                    f"pythonpath={tmp}",
                    str(ROOT / "tests"),
                ],
                check=False,
                capture_output=True,
                text=True,
                cwd=tmp,
            )
        failed = [line.split("::")[-1] for line in result.stdout.splitlines() if line.startswith("FAILED")]
        errors = "error" in result.stdout.splitlines()[-1] if result.stdout else True
        caught = bool(failed) and not errors
        survivors += [] if caught else [name]
        print(f"{'caught  ' if caught else 'SURVIVED'} [{module}] {name}: {', '.join(failed) or result.stdout[-200:]}")
    print(f"{len(plan) - len(survivors)}/{len(plan)} caught")
    if survivors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
