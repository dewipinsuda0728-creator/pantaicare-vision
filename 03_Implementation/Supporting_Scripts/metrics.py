"""
PantaiCare Kuantan — quantitative image-quality metrics.

All metric functions consume RGB uint8 images (H, W, 3) and return plain Python floats.
Luminance refers to Rec. 709 luma:  Y = 0.2126 R + 0.7152 G + 0.0722 B  (0..255).

Reference-free / full-reference metrics implemented here
--------------------------------------------------------
brightness            mean luminance (0..255)
rms_contrast          standard deviation of luminance (0..255)
entropy               Shannon entropy (bits) of the 256-bin luminance histogram
ssim                  SSIM(original luminance, enhanced luminance), data_range = 255
highlight_clip_pct    % pixels with luminance >= 250 (blown highlights)
shadow_clip_pct       % pixels with luminance <= 5   (crushed shadows)
sharpness_grad        mean Sobel gradient magnitude of luminance (grey levels / pixel)
shadow_lift           mean luminance gain in pixels that were dark (Y<50) in the original
highlight_recovery_pp drop in blown-highlight area (orig % - enhanced %), percentage points
colour_shift_ab       mean CIELAB (a*, b*) shift relative to the original (colour fidelity)
colourfulness         Hasler & Suessstrunk (2003) colourfulness measure
"""
from __future__ import annotations

import numpy as np
import cv2
from skimage.metrics import structural_similarity
from skimage.color import rgb2lab

LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)


def to_luma(rgb: np.ndarray) -> np.ndarray:
    return rgb.astype(np.float32) @ LUMA.astype(np.float32)


def _entropy(gray: np.ndarray, levels: int = 256) -> float:
    hist = np.bincount(gray.astype(np.uint8).ravel(), minlength=levels).astype(np.float64)
    p = hist / hist.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def _hasler_colourfulness(rgb: np.ndarray) -> float:
    r, g, b = [rgb[..., c].astype(np.float32) for c in range(3)]
    rg = r - g
    yb = 0.5 * (r + g) - b
    std = np.sqrt(rg.std() ** 2 + yb.std() ** 2)
    mean = np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    return float(std + 0.3 * mean)


def compute_metrics(orig: np.ndarray, enh: np.ndarray) -> dict:
    """Return all quality metrics comparing an enhanced image to its original."""
    go = to_luma(orig).astype(np.float64)
    ge = to_luma(enh).astype(np.float64)

    # brightness / contrast / entropy
    brightness = float(ge.mean())
    rms_contrast = float(ge.std(ddof=0))
    entropy = _entropy(ge)

    # structural similarity on luminance
    ssim = float(structural_similarity(go, ge, data_range=255.0))

    # clipping
    hl_o = float(100.0 * (go >= 250).mean())
    hl_e = float(100.0 * (ge >= 250).mean())
    sh_o = float(100.0 * (go <= 5).mean())
    sh_e = float(100.0 * (ge <= 5).mean())
    highlight_recovery_pp = hl_o - hl_e
    shadow_clip_change_pp = sh_o - sh_e

    # edge sharpness (mean Sobel gradient magnitude, grey levels per pixel)
    gx = cv2.Sobel(ge.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8.0)
    gy = cv2.Sobel(ge.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8.0)
    sharpness = float(np.mean(np.sqrt(gx ** 2 + gy ** 2)))

    # glare-to-shadow recovery indicators
    dark = go < 50
    shadow_lift = float((ge[dark] - go[dark]).mean()) if dark.mean() >= 0.005 else float("nan")
    bright = go > 220
    glare_tame = float((go[bright] - ge[bright]).mean()) if bright.mean() >= 0.005 else float("nan")

    # colour fidelity and colourfulness
    lab_o = rgb2lab(orig.astype(np.float32) / 255.0)
    lab_e = rgb2lab(enh.astype(np.float32) / 255.0)
    colour_shift_ab = float(np.mean(np.sqrt((lab_o[..., 1] - lab_e[..., 1]) ** 2 +
                                            (lab_o[..., 2] - lab_e[..., 2]) ** 2)))
    colourfulness = _hasler_colourfulness(enh)

    return {
        "brightness": brightness,
        "rms_contrast": rms_contrast,
        "entropy": entropy,
        "ssim": ssim,
        "highlight_clip_pct": hl_e,
        "shadow_clip_pct": sh_e,
        "sharpness_grad": sharpness,
        "shadow_lift": shadow_lift,
        "glare_tame": glare_tame,
        "highlight_recovery_pp": highlight_recovery_pp,
        "shadow_clip_change_pp": shadow_clip_change_pp,
        "colour_shift_ab": colour_shift_ab,
        "colourfulness": colourfulness,
    }


def original_metrics(orig: np.ndarray) -> dict:
    """Metrics that can be computed for an image without an enhanced counterpart."""
    go = to_luma(orig).astype(np.float64)
    hl_o = float(100.0 * (go >= 250).mean())
    sh_o = float(100.0 * (go <= 5).mean())
    return {
        "brightness": float(go.mean()),
        "rms_contrast": float(go.std(ddof=0)),
        "entropy": _entropy(go),
        "highlight_clip_pct": hl_o,
        "shadow_clip_pct": sh_o,
        "colourfulness": _hasler_colourfulness(orig),
        "mean_luma": float(go.mean()),
        "p5_luma": float(np.percentile(go, 5)),
        "p95_luma": float(np.percentile(go, 95)),
    }
