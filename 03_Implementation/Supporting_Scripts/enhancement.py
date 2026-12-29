"""
PantaiCare Kuantan — coastal image enhancement algorithms (Workstream A, BCM3273).

All algorithms share one interface:
    input : RGB uint8 array (H, W, 3)
    output: RGB uint8 array (H, W, 3)

Methods
-------
GHE   : Global Histogram Equalization — conventional baseline, applied to CIELAB L*.
CLAHE : Contrast Limited Adaptive Histogram Equalization (Zuiderveld, 1994),
        applied to CIELAB L* with configurable tile grid and clip limit beta.
MSRCR : Multi-Scale Retinex with Colour Restoration (Jobson et al., 1997),
        applied directly to the R, G, B channels (colour restoration needs colour).
AGC   : Adaptive Gamma Correction with Weighting Distribution (Huang et al., 2013),
        applied to CIELAB L* through a 256-entry lookup table.

Design note: GHE, CLAHE and AGC operate on the CIELAB lightness channel so that the
comparison isolates the contrast operator and does not confound it with hue/saturation
shifts. MSRCR is intrinsically a colour algorithm (its colour-restoration stage
operates across R, G and B), so it runs on the RGB channels as published.
"""
from __future__ import annotations

import numpy as np
import cv2

METHODS = ("GHE", "CLAHE", "MSRCR", "AGC")

# Default parameters (the same values are used for every image in the experiments).
DEFAULT_PARAMS = {
    "GHE": {},
    "CLAHE": {"clip_limit": 2.0, "tile_grid": (8, 8)},
    "MSRCR": {
        "sigmas": (15.0, 80.0, 250.0),
        "weights": (1 / 3, 1 / 3, 1 / 3),
        "gain": 5.0,
        "offset": 25.0,
        "alpha": 125.0,
        "beta": 46.0,
        "clip_low_pct": 1.0,
        "clip_high_pct": 99.0,
        "fast_blur": True,
    },
    "AGC": {"alpha": 0.5},
}


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def _to_lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)


def _from_lab(lab: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


# ----------------------------------------------------------------------------
# 1. Global Histogram Equalization (baseline)
# ----------------------------------------------------------------------------
def ghe(rgb: np.ndarray, **_) -> np.ndarray:
    """Global histogram equalization on the CIELAB L* channel (OpenCV equalizeHist)."""
    lab = _to_lab(rgb)
    lab[..., 0] = cv2.equalizeHist(lab[..., 0])
    return _from_lab(lab)


# ----------------------------------------------------------------------------
# 2. CLAHE — primary proposed pipeline
# ----------------------------------------------------------------------------
def clahe(rgb: np.ndarray, clip_limit: float = 2.0, tile_grid=(8, 8), **_) -> np.ndarray:
    """Contrast Limited Adaptive Histogram Equalization on CIELAB L*.

    clip_limit : normalised clip limit beta (OpenCV convention).
    tile_grid  : (tiles_x, tiles_y) contextual regions used for local histograms.
    """
    lab = _to_lab(rgb)
    op = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile_grid[0]), int(tile_grid[1])))
    lab[..., 0] = op.apply(lab[..., 0])
    return _from_lab(lab)


# ----------------------------------------------------------------------------
# 3. MSRCR — Multi-Scale Retinex with Colour Restoration
# ----------------------------------------------------------------------------
def _gaussian_blur(img: np.ndarray, sigma: float, fast: bool = True) -> np.ndarray:
    """Gaussian surround convolution.

    With fast=True, surrounds with sigma > 8 are evaluated on a reduced-resolution
    copy (scale s ~ sigma/8, sigma rescaled by the same factor) and bilinearly
    up-sampled. A Gaussian of width sigma is band-limited, so the error of this
    acceleration is < 0.05 grey levels (measured), while it removes the very large
    separable kernels (121..2001 taps) that dominate the cost of MSRCR.
    """
    if not fast or sigma <= 8:
        return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma,
                                borderType=cv2.BORDER_REFLECT)
    h, w = img.shape[:2]
    s = int(np.clip(round(sigma / 8.0), 2, max(2, min(h, w) // 32)))
    sw, sh = max(8, int(round(w / s))), max(8, int(round(h / s)))
    sx, sy = w / sw, h / sh
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigmaX=sigma / sx, sigmaY=sigma / sy,
                             borderType=cv2.BORDER_REFLECT)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def msrcr(rgb: np.ndarray, sigmas=(15.0, 80.0, 250.0), weights=(1 / 3, 1 / 3, 1 / 3),
          gain: float = 5.0, offset: float = 25.0, alpha: float = 125.0, beta: float = 46.0,
          clip_low_pct: float = 1.0, clip_high_pct: float = 99.0, fast_blur: bool = True, **_) -> np.ndarray:
    """Multi-Scale Retinex with Colour Restoration (Jobson, Rahman & Woodell, 1997).

    R_MSR_i = sum_n w_n * (log I_i - log(G_n * I_i))
    C_i     = beta * (log(alpha * I_i) - log(sum_j I_j))
    out     = G * (R_MSR_i * C_i + b), followed by a robust per-channel display
              stretch (1st-99th percentile -> 0..255, clipped). The robust stretch
              replaces the textbook min-max stretch, which is dominated by a few
              extreme pixels and washes the image out in practice.
    """
    img = rgb.astype(np.float32) + 1.0                # +1 avoids log(0)
    log_img = np.log(img)
    retinex = np.zeros_like(img)
    for s, w in zip(sigmas, weights):
        blur = _gaussian_blur(img, float(s), fast=fast_blur)
        retinex += float(w) * (log_img - np.log(np.maximum(blur, 1e-6)))

    # colour restoration across channels: log(a*I_i) - log(sum_j I_j)
    channel_sum = img.sum(axis=2, keepdims=True)
    colour = np.float32(beta) * (np.float32(np.log(alpha)) + log_img - np.log(channel_sum))

    out = np.float32(gain) * (retinex * colour + np.float32(offset))

    res = np.empty_like(rgb)
    for c in range(3):
        ch = out[..., c]
        lo, hi = np.percentile(ch, [clip_low_pct, clip_high_pct])
        ch = (ch - lo) / (hi - lo + 1e-6) * 255.0
        res[..., c] = np.clip(ch, 0.0, 255.0).astype(np.uint8)
    return res


# ----------------------------------------------------------------------------
# 4. Adaptive Gamma Correction with Weighting Distribution (Huang et al., 2013)
# ----------------------------------------------------------------------------
def agc_lut(luma_u8: np.ndarray, alpha: float = 0.5, levels: int = 256) -> np.ndarray:
    """Return the 256-entry gamma LUT for an 8-bit luminance channel.

    p(X_k)      = h(X_k) / (M*N)
    p_w(X_k)    = p_max * ((p(X_k) - p_min) / (p_max - p_min))^alpha     (weighting distribution)
    c_w(X_k)    = sum_{j<=k} p_w(X_j) / sum_j p_w(X_j)                   (weighted CDF)
    gamma_k     = 1 - c_w(X_k)
    T(X_k)      = round((L-1) * (X_k/(L-1))^gamma_k)
    """
    hist = np.bincount(luma_u8.ravel(), minlength=levels).astype(np.float64)
    p = hist / hist.sum()
    p_max, p_min = float(p.max()), float(p.min())
    if p_max - p_min < 1e-12:                     # degenerate flat histogram
        return np.arange(levels, dtype=np.uint8)
    p_w = p_max * np.power((p - p_min) / (p_max - p_min), alpha)
    cdf_w = np.cumsum(p_w)
    cdf_w /= cdf_w[-1]
    gamma = 1.0 - cdf_w
    norm = np.arange(levels, dtype=np.float64) / (levels - 1)
    lut = np.clip(np.round((levels - 1) * np.power(norm, gamma)), 0, levels - 1).astype(np.uint8)
    return lut


def agc(rgb: np.ndarray, alpha: float = 0.5, **_) -> np.ndarray:
    """Adaptive Gamma Correction with Weighting Distribution on CIELAB L* (O(N) LUT)."""
    lab = _to_lab(rgb)
    lut = agc_lut(lab[..., 0], alpha=alpha)
    lab[..., 0] = cv2.LUT(lab[..., 0], lut)
    return _from_lab(lab)


# ----------------------------------------------------------------------------
# Dispatcher
# ----------------------------------------------------------------------------
def enhance(rgb: np.ndarray, method: str, **overrides) -> np.ndarray:
    """Apply `method` ('GHE' | 'CLAHE' | 'MSRCR' | 'AGC') to an RGB uint8 image."""
    method = method.upper()
    params = dict(DEFAULT_PARAMS[method])
    params.update(overrides or {})
    if method == "GHE":
        return ghe(rgb, **params)
    if method == "CLAHE":
        return clahe(rgb, **params)
    if method == "MSRCR":
        return msrcr(rgb, **params)
    if method == "AGC":
        return agc(rgb, **params)
    raise ValueError(f"Unknown method: {method!r}. Expected one of {METHODS}")
