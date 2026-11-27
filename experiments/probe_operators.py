"""Spectral norm of the consistent projectors onto range(U), least-squares vs oblique.

For torchvision's upscaler ``U`` and a standard antialiased downscale ``D'``
(torchvision ``resize`` going down), compare ``P = U U⁺`` (this module) with
the oblique consistent projector ``U (D'U)⁻¹ D'``; then, for ``smoothing=κ``,
the symmetry and eigenvalue range of ``U D_κ``, its action on constants, and
its response to the Nyquist pattern relative to ``1/(1 + κ)``. Run from the
project root: ``python experiments/probe_operators.py``.
"""

import torch
from torchvision.transforms.v2 import functional as F
from torchvision.transforms.v2 import InterpolationMode as IM

from lossymgaug import resampling_operators


def standard_down(size: int, low: int, mode: IM) -> torch.Tensor:
    """Matrix (low × size) of torchvision's antialiased resize from size to low."""
    basis = torch.eye(size, dtype=torch.float64).reshape(size, 1, 1, size)
    return F.resize(basis, [1, low], interpolation=mode, antialias=True).reshape(size, low).T


def main() -> None:
    """Print ‖P‖₂ for both projectors over a few sizes and modes."""
    for mode in (IM.BILINEAR, IM.BICUBIC):
        for size, low in ((64, 32), (64, 23), (128, 47), (200, 25)):
            down, up = resampling_operators(size, low, mode)
            other = standard_down(size, low, mode)
            orthogonal = up @ down
            oblique = up @ torch.linalg.solve(other @ up, other)
            print(
                f"{mode.name:8s} {size:4d}->{low:3d}  ‖P_LS‖₂ = {torch.linalg.matrix_norm(orthogonal, 2):.6f}  "
                f"‖P_oblique‖₂ = {torch.linalg.matrix_norm(oblique, 2):.6f}"
            )


def smoothing_properties() -> None:
    """Print the properties of ``U D_κ`` and the Nyquist calibration of ``κ``."""
    for mode in (IM.BILINEAR, IM.BICUBIC):
        for size, low in ((200, 74), (200, 25), (64, 32)):
            exact, up = resampling_operators(size, low, mode)
            nyquist = torch.ones(low, dtype=torch.float64)
            nyquist[1::2] = -1.0
            pattern = up @ nyquist
            interior = slice(low // 4, 3 * low // 4)
            for kappa in (0.5, 1.0, 4.0):
                down, _ = resampling_operators(size, low, mode, smoothing=kappa)
                projector = up @ down
                eigenvalues = torch.linalg.eigvalsh((projector + projector.T) / 2)
                gain = (down @ pattern)[interior].abs().mean() / (exact @ pattern)[interior].abs().mean()
                print(
                    f"{mode.name:8s} {size:4d}->{low:3d} κ={kappa:3.1f}  asym {(projector - projector.T).abs().max():.0e}  "
                    f"eig [{eigenvalues.min():+.1e}, {eigenvalues.max():.6f}]  "
                    f"const err {(down @ torch.ones(size, dtype=torch.float64) - 1).abs().max():.0e}  "
                    f"Nyquist gain {gain:.3f} = {gain * (1 + kappa):.3f}/(1+κ)"
                )


def nyquist_ratio(size: int, low: int, mode: IM, kappa: float) -> float:
    """Interior Nyquist response of ``D_κ`` relative to ``D_0``, times ``1 + κ``."""
    exact, up = resampling_operators(size, low, mode)
    smoothed, _ = resampling_operators(size, low, mode, smoothing=kappa)
    nyquist = torch.ones(low, dtype=torch.float64)
    nyquist[1::2] = -1.0
    pattern = up @ nyquist
    interior = slice(low // 4, max(3 * low // 4, low // 4 + 1))
    gain = (smoothed @ pattern)[interior].abs().mean() / (exact @ pattern)[interior].abs().mean()
    return (gain * (1 + kappa)).item()


def calibration_grid() -> None:
    """Range of the Nyquist ratio over sizes 64-512, scales 0.0625-0.95, κ ≤ 4, binned by low side."""
    bins: dict[str, list[float]] = {"low 4-7": [], "low 8-15": [], "low 16-31": [], "low >= 32": []}
    for mode in (IM.BILINEAR, IM.BICUBIC):
        for size in (64, 128, 256, 512):
            for scale in (0.0625, 0.125, 0.25, 0.37, 0.5, 0.75, 0.95):
                low = max(1, int(size * scale + 0.5))
                if not 4 <= low < size:
                    continue
                key = "low 4-7" if low < 8 else "low 8-15" if low < 16 else "low 16-31" if low < 32 else "low >= 32"
                bins[key] += [nyquist_ratio(size, low, mode, kappa) for kappa in (0.5, 1.0, 4.0)]
    for key, ratios in bins.items():
        print(
            f"calibration {key:9s}: Nyquist response = [{min(ratios):.3f}, {max(ratios):.3f}] × 1/(1+κ)  ({len(ratios)} cases)"
        )


if __name__ == "__main__":
    main()
    smoothing_properties()
    calibration_grid()
