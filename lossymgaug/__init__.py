"""Lossy image augmentations that keep the pixel grid, as torchvision v2 transforms.

- ``lowres``: simulated loss of resolution (least-squares downscale, torchvision upscale).
- ``grayscale``: colour to grey by linear-light luminance, as in the greyscale CIFAR (CIFARGS).
- ``lowrank``: rank-k (truncated SVD) approximation at unchanged size.
"""

from lossymgaug.grayscale import LUMINANCE_WEIGHTS
from lossymgaug.grayscale import LuminanceGrayscale
from lossymgaug.grayscale import RandomLuminanceGrayscale
from lossymgaug.grayscale import rgb_to_luminance_grayscale
from lossymgaug.lowrank import LAYOUTS
from lossymgaug.lowrank import low_rank_approximation
from lossymgaug.lowrank import LowRankApproximation
from lossymgaug.lowrank import LUMA_WEIGHTS
from lossymgaug.lowres import DOWNSCALES
from lossymgaug.lowres import low_resolution_size
from lossymgaug.lowres import resampling_operators
from lossymgaug.lowres import simulate_low_resolution
from lossymgaug.lowres import SimulateLowResolution
from lossymgaug.lowres import SUPPORTED_INTERPOLATIONS

try:
    from lossymgaug._version import __version__
except ImportError:
    __version__ = "0.0.0.dev0"

__all__ = [
    "DOWNSCALES",
    "LAYOUTS",
    "LUMA_WEIGHTS",
    "LUMINANCE_WEIGHTS",
    "SUPPORTED_INTERPOLATIONS",
    "LowRankApproximation",
    "LuminanceGrayscale",
    "RandomLuminanceGrayscale",
    "SimulateLowResolution",
    "__version__",
    "low_rank_approximation",
    "low_resolution_size",
    "resampling_operators",
    "rgb_to_luminance_grayscale",
    "simulate_low_resolution",
]
