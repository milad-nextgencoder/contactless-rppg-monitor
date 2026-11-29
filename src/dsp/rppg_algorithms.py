"""
Remote Photoplethysmography (rPPG) Color-to-Pulse Projection Algorithms.
Implements:
  1. POS (Plane-Orthogonal-to-Skin - Wang et al., IEEE TBME 2017)
  2. CHROM (Chrominance-based rPPG - De Haan & Jeanne, IEEE TBME 2013)
  3. GREEN (Normalized Green-channel baseline for comparison)
"""

from typing import Literal

import numpy as np

AlgorithmName = Literal["POS", "CHROM", "GREEN"]


def _overlap_project(rgb, fs, window_sec, method):
    """Vectorized equivalent of the original rectangular overlap-add loops.

    Avoid per-window Python work that can stall live frame processing and cause
    the acquisition gap guard to repeatedly reset its own signal buffer.
    """
    n = len(rgb)
    if n == 0:
        return np.array([], dtype=float)
    width = min(n, max(4, int(round(window_sec*fs))))
    segments = np.lib.stride_tricks.sliding_window_view(np.asarray(rgb, float), width, axis=0)
    normalized = segments/(segments.mean(axis=2, keepdims=True)+1e-8)
    r, g, b = normalized[:,0], normalized[:,1], normalized[:,2]
    if method == "POS":
        x, y = g-b, g+b-2*r
        h = x + (x.std(axis=1)/(y.std(axis=1)+1e-8))[:,None]*y
    else:
        x, y = 3*r-2*g, 1.5*r+g-1.5*b
        h = x - (x.std(axis=1)/(y.std(axis=1)+1e-8))[:,None]*y
    h -= h.mean(axis=1, keepdims=True)
    pulse = np.zeros(n)
    indices = np.arange(len(h))[:,None] + np.arange(width)
    np.add.at(pulse, indices.ravel(), h.ravel())
    return pulse


def extract_pos_signal(rgb: np.ndarray, fs: float = 30.0, window_sec: float = 1.6) -> np.ndarray:
    """
    Plane-Orthogonal-to-Skin (POS) algorithm.
    Projects temporally normalized RGB traces onto a plane orthogonal to
    specular skin reflections to suppress head motion and lighting changes.

    Args:
        rgb: Uniformly sampled RGB array of shape (N, 3) in [R, G, B] order.
        fs: Sampling frequency in Hz.
        window_sec: Temporal normalization overlap-add window length in seconds.

    Returns:
        1D raw BVP pulse array of shape (N,).
    """
    return _overlap_project(rgb, fs, window_sec, "POS")


def extract_chrom_signal(rgb: np.ndarray, fs: float = 30.0, window_sec: float = 1.6) -> np.ndarray:
    """
    Chrominance-based (CHROM) rPPG algorithm.
    Uses standardized skin-tone chrominance combinations X and Y with
    overlap-add alpha tuning to cancel specular reflection noise.

    Args:
        rgb: Uniformly sampled RGB array of shape (N, 3) in [R, G, B] order.
        fs: Sampling frequency in Hz.
        window_sec: Temporal normalization overlap-add window length in seconds.

    Returns:
        1D raw BVP pulse array of shape (N,).
    """
    return _overlap_project(rgb, fs, window_sec, "CHROM")


def extract_green_signal(rgb: np.ndarray) -> np.ndarray:
    """
    Baseline normalized inverted Green channel (-G / mean(G)).
    Inverted because increased blood volume increases green light absorption.
    """
    n = rgb.shape[0]
    if n == 0:
        return np.array([], dtype=np.float64)

    g = rgb[:, 1]
    mean_g = np.mean(g)
    if abs(mean_g) < 1e-8:
        return np.zeros(n, dtype=np.float64)

    normalized = -(g - mean_g) / mean_g
    return normalized


def compute_raw_bvp(
    rgb: np.ndarray,
    method: AlgorithmName = "POS",
    fs: float = 30.0,
) -> np.ndarray:
    """Dispatcher for computing raw Blood Volume Pulse (BVP) from RGB traces."""
    method_upper = method.upper()
    if method_upper == "POS":
        return extract_pos_signal(rgb, fs=fs)
    if method_upper == "CHROM":
        return extract_chrom_signal(rgb, fs=fs)
    if method_upper == "GREEN":
        return extract_green_signal(rgb)
    raise ValueError(f"Unsupported rPPG method '{method}'. Choose from: POS, CHROM, GREEN.")