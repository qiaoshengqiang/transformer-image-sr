"""Image-quality metrics on RGB images in [0, 1].

MAE / MSE are computed over all pixels. PSNR uses data_range=1.0. SSIM follows
the standard Wang et al. (2004) implementation: 11x11 Gaussian window,
sigma=1.5, K1=0.01, K2=0.03, sample covariance, computed per channel then
averaged (matching skimage.metrics.structural_similarity defaults).

Adapted from the stage-1 ``mlp-image-restoration/metrics.py`` so the two
experiments use identical metric definitions.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter


def mae(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - target)))


def mse(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean((pred - target) ** 2))


def psnr_from_mse(mse_value: float, data_range: float = 1.0) -> float:
    if mse_value <= 0:
        return float("inf")
    return float(10.0 * np.log10((data_range**2) / mse_value))


def ssim_per_image(
    pred: np.ndarray,
    target: np.ndarray,
    data_range: float = 1.0,
    sigma: float = 1.5,
    truncate: float = 3.5,
    K1: float = 0.01,
    K2: float = 0.03,
) -> np.ndarray:
    """pred/target: (N, H, W, 3) float in [0,1]. Returns (N,) SSIM."""
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch: {pred.shape} vs {target.shape}")

    filter_sigma = (0.0, sigma, sigma, 0.0)
    ux = gaussian_filter(pred, sigma=filter_sigma, truncate=truncate)
    uy = gaussian_filter(target, sigma=filter_sigma, truncate=truncate)
    uxx = gaussian_filter(pred * pred, sigma=filter_sigma, truncate=truncate)
    uyy = gaussian_filter(target * target, sigma=filter_sigma, truncate=truncate)
    uxy = gaussian_filter(pred * target, sigma=filter_sigma, truncate=truncate)

    # cov_norm matches skimage's use_sample_covariance=True with an 11x11 window.
    NP = 11 * 11
    cov_norm = NP / (NP - 1)
    vx = cov_norm * (uxx - ux * ux)
    vy = cov_norm * (uyy - uy * uy)
    vxy = cov_norm * (uxy - ux * uy)

    C1 = (K1 * data_range) ** 2
    C2 = (K2 * data_range) ** 2
    ssim_map = ((2 * ux * uy + C1) * (2 * vxy + C2)) / (
        (ux * ux + uy * uy + C1) * (vx + vy + C2)
    )
    pad = 5  # ignore the 11x11 filter border, as skimage does
    return ssim_map[:, pad:-pad, pad:-pad, :].mean(axis=(1, 2, 3))


def compute_metrics(pred: np.ndarray, target: np.ndarray) -> dict:
    """pred/target: (N, H, W, 3) float in [0,1]. Aggregate + per-image arrays."""
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch: {pred.shape} vs {target.shape}")
    diff = pred - target
    per_image_mse = np.mean(diff**2, axis=(1, 2, 3))
    per_image_mae = np.mean(np.abs(diff), axis=(1, 2, 3))
    per_image_psnr = np.array([psnr_from_mse(float(v)) for v in per_image_mse])
    per_image_ssim = ssim_per_image(pred, target)
    global_mse = float(np.mean(per_image_mse))
    return {
        "mae": float(np.mean(per_image_mae)),
        "mse": global_mse,
        "psnr": float(np.mean(per_image_psnr)),
        "psnr_global": psnr_from_mse(global_mse),
        "ssim": float(np.mean(per_image_ssim)),
        "per_image_mae": per_image_mae,
        "per_image_mse": per_image_mse,
        "per_image_psnr": per_image_psnr,
        "per_image_ssim": per_image_ssim,
    }


def summarize(metrics: dict) -> str:
    return (
        f"MAE={metrics['mae']:.6f}  MSE={metrics['mse']:.6f}  "
        f"PSNR={metrics['psnr']:.3f} dB (global {metrics['psnr_global']:.3f})  "
        f"SSIM={metrics['ssim']:.4f}"
    )
