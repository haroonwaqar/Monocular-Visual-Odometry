"""Synthetic image degradations. level in [0, 1]; 0 = unchanged.

  blur        gaussian blur, sigma = 0.5 + 4.0 * level
  motion_blur horizontal motion blur, kernel length = 1 + 30 * level px
  dark        brightness gain = 1 - 0.95 * level (re-quantised to 8 bit, so detail is lost)
  noise       gaussian sensor noise, sigma = 0.15 * level (image range 0..1)
  fog         uniform haze: I = J*t + A*(1-t), t = 1 - 0.85*level, A = 0.9
              (simplified: no depth map, so haze is the same at every distance)
Each frame uses its own seeded RNG so runs are reproducible.
"""
import cv2
import numpy as np

KINDS = ("none", "blur", "motion_blur", "dark", "noise", "fog")


def degrade(img, kind, level, seed=0):
    if kind == "none" or level <= 0:
        return img
    f = img.astype(np.float32) / 255.0
    if kind == "blur":
        f = cv2.GaussianBlur(f, (0, 0), 0.5 + 4.0 * level)
    elif kind == "motion_blur":
        n = max(1, int(1 + 30 * level))
        f = cv2.filter2D(f, -1, np.full((1, n), 1.0 / n, np.float32))
    elif kind == "dark":
        f = np.round(np.clip(f * (1 - 0.95 * level), 0, 1) * 255) / 255
    elif kind == "noise":
        f = f + np.random.default_rng(seed).normal(0, 0.15 * level, f.shape).astype(np.float32)
    elif kind == "fog":
        t = 1 - 0.85 * level
        f = f * t + 0.9 * (1 - t)
    else:
        raise ValueError(f"unknown degradation {kind}; choose from {KINDS}")
    return (np.clip(f, 0, 1) * 255 + 0.5).astype(np.uint8)
