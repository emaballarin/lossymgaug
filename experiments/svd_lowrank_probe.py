"""Probe design choices for a rank-k SVD image degradation on Imagenette crops.

Measures, on 224x224 RGB crops in [0, 1]:
  1. PSNR at equal rank k for per-channel, joint H x 3W, and YCbCr layouts;
  2. fraction of reconstructed pixels outside [0, 1] (clipping need);
  3. rank needed for an energy fraction (sum sigma^2) with and without
     per-channel mean-centring;
  4. wall time of batched torch.linalg.svd vs torch.svd_lowrank.

Run from the project root: python experiments/svd_lowrank_probe.py
"""

import io
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

TGZ = Path(__file__).resolve().parents[1] / "data" / "imagenette2-320.tgz"
N_IMG = 32
SIDE = 224
KS = (1, 2, 5, 10, 20, 50)


def load_crops(n: int) -> torch.Tensor:
    """Return n centre-cropped RGB images as a (n, 3, SIDE, SIDE) float tensor in [0, 1]."""
    out = []
    with tarfile.open(TGZ, "r:gz") as tf:
        for m in tf:
            if not (m.isfile() and m.name.endswith(".JPEG") and "/train/" in m.name):
                continue
            img = Image.open(io.BytesIO(tf.extractfile(m).read())).convert("RGB")
            w, h = img.size
            s = min(w, h)
            img = img.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((SIDE, SIDE), Image.BICUBIC)
            out.append(torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 255.0)
            if len(out) == n:
                break
    return torch.stack(out)


def trunc(a: torch.Tensor, k: int) -> torch.Tensor:
    """Best rank-k approximation of each trailing matrix of a."""
    u, s, vh = torch.linalg.svd(a, full_matrices=False)
    return (u[..., :k] * s[..., None, :k]) @ vh[..., :k, :]


def per_channel(x: torch.Tensor, k: int) -> torch.Tensor:
    """Rank-k per colour channel."""
    return trunc(x, k)


def joint_wide(x: torch.Tensor, k: int) -> torch.Tensor:
    """Rank-k on the H x 3W concatenation [R G B] (ME-Net layout)."""
    b, c, h, w = x.shape
    wide = x.permute(0, 2, 1, 3).reshape(b, h, c * w)
    return trunc(wide, k).reshape(b, h, c, w).permute(0, 2, 1, 3)


M_YCC = torch.tensor([[0.299, 0.587, 0.114], [-0.168736, -0.331264, 0.5], [0.5, -0.418688, -0.081312]])


def ycbcr_luma_only(x: torch.Tensor, k: int) -> torch.Tensor:
    """Rank-k on Y only, chroma untouched (information removed from luma only)."""
    y = torch.einsum("ij,bjhw->bihw", M_YCC.to(x), x)
    y = torch.cat([trunc(y[:, :1], k), y[:, 1:]], dim=1)
    return torch.einsum("ij,bjhw->bihw", torch.linalg.inv(M_YCC.to(x)), y)


def ycbcr_all(x: torch.Tensor, k: int) -> torch.Tensor:
    """Rank-k on each of Y, Cb, Cr."""
    y = torch.einsum("ij,bjhw->bihw", M_YCC.to(x), x)
    return torch.einsum("ij,bjhw->bihw", torch.linalg.inv(M_YCC.to(x)), trunc(y, k))


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    """Mean PSNR (dB) over images, after clipping a to [0, 1]."""
    mse = ((a.clamp(0, 1) - b) ** 2).flatten(1).mean(1)
    return float((10 * torch.log10(1.0 / mse)).mean())


def rank_for_energy(x: torch.Tensor, eta: float, centre: bool) -> float:
    """Median over images and channels of the smallest k with sum_{i<=k} s_i^2 >= eta * sum s_i^2."""
    a = x - x.mean(dim=(-2, -1), keepdim=True) if centre else x
    s2 = torch.linalg.svdvals(a) ** 2
    frac = s2.cumsum(-1) / s2.sum(-1, keepdim=True)
    k = (frac < eta).sum(-1) + 1
    return float(k.float().median())


def main() -> None:
    """Print the probe tables."""
    torch.manual_seed(0)
    x = load_crops(N_IMG).double()
    print(f"images: {x.shape[0]} x {tuple(x.shape[1:])}")

    print("\n1) PSNR (dB) at equal k, output clipped to [0,1]")
    print("k    per-chan  joint-Hx3W  YCbCr-all  Y-only")
    for k in KS:
        print(
            f"{k:<4} {psnr(per_channel(x, k), x):8.2f}  {psnr(joint_wide(x, k), x):10.2f}  "
            f"{psnr(ycbcr_all(x, k), x):9.2f}  {psnr(ycbcr_luma_only(x, k), x):6.2f}"
        )

    print("\n2) fraction of pixels outside [0,1] before clipping (per-channel)")
    for k in KS:
        r = per_channel(x, k)
        print(
            f"k={k:<3} {float(((r < 0) | (r > 1)).double().mean()):.4%}   max overshoot {float(torch.maximum(-r, r - 1).max()):.3f}"
        )

    print("\n3) median rank for energy fraction eta (per channel, 224 = full)")
    for eta in (0.9, 0.99, 0.999):
        print(
            f"eta={eta}: uncentred k={rank_for_energy(x, eta, False):.0f}, mean-centred k={rank_for_energy(x, eta, True):.0f}"
        )

    print("\n4) wall time, batch 64 x 3 x 224 x 224 float32 (median of 5)")
    xb = load_crops(64).float()
    for dev in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        a = xb.to(dev)
        for name, fn in [
            ("linalg.svd (full)", lambda a=a: torch.linalg.svd(a, full_matrices=False)),
            ("svd_lowrank q=20", lambda a=a: torch.svd_lowrank(a.flatten(0, 1), q=20, niter=2)),
            ("svd_lowrank q=60", lambda a=a: torch.svd_lowrank(a.flatten(0, 1), q=60, niter=2)),
        ]:
            ts = []
            for _ in range(6):
                if dev == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                fn()
                if dev == "cuda":
                    torch.cuda.synchronize()
                ts.append(time.perf_counter() - t0)
            print(f"{dev:<5} {name:<20} {1e3 * float(np.median(ts[1:])):8.1f} ms")

    print("\n5) rank-k reconstruction: excess Frobenius error over exact SVD, and time (float32)")
    a64 = xb.flatten(0, 1).double()
    for k in (5, 20, 50):
        exact = trunc(a64, k)
        err_exact = torch.linalg.matrix_norm(a64 - exact)
        for dev in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            a = xb.flatten(0, 1).to(dev)
            methods = {
                "svd_lowrank q=k+10 niter=2": lambda a=a, k=k: _rand_rec(a, k, k + 10, 2),
                "svd_lowrank q=k+10 niter=4": lambda a=a, k=k: _rand_rec(a, k, k + 10, 4),
                "eigh(A^T A) top-k": lambda a=a, k=k: _eigh_rec(a, k),
            }
            if dev == "cuda":
                for drv in ("gesvdj",):  # gesvda fails to converge on some crops (error 208)
                    methods[f"linalg.svd driver={drv}"] = lambda a=a, k=k, drv=drv: _svd_rec(a, k, drv)
            for name, fn in methods.items():
                ts = []
                for _ in range(4):
                    if dev == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    r = fn()
                    if dev == "cuda":
                        torch.cuda.synchronize()
                    ts.append(time.perf_counter() - t0)
                excess = torch.linalg.matrix_norm(a64 - r.double().cpu()) / err_exact - 1
                print(
                    f"k={k:<3} {dev:<5} {name:<28} median excess {float(excess.median()):.2e}  "
                    f"max {float(excess.max()):.2e}  {1e3 * float(np.median(ts[1:])):8.1f} ms"
                )


def _rand_rec(a: torch.Tensor, k: int, q: int, niter: int) -> torch.Tensor:
    """Rank-k reconstruction from torch.svd_lowrank."""
    u, s, v = torch.svd_lowrank(a, q=q, niter=niter)
    return (u[..., :k] * s[..., None, :k]) @ v[..., :k].mT


def _eigh_rec(a: torch.Tensor, k: int) -> torch.Tensor:
    """Rank-k reconstruction A V_k V_k^T from the top-k eigenvectors of A^T A."""
    _, v = torch.linalg.eigh(a.mT @ a)
    vk = v[..., -k:]
    return (a @ vk) @ vk.mT


def _svd_rec(a: torch.Tensor, k: int, driver: str) -> torch.Tensor:
    """Rank-k reconstruction from torch.linalg.svd with an explicit CUDA driver."""
    u, s, vh = torch.linalg.svd(a, full_matrices=False, driver=driver)
    return (u[..., :k] * s[..., None, :k]) @ vh[..., :k, :]


if __name__ == "__main__":
    main()
