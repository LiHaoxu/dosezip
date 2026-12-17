"""Detector noise model, quantization table, and the conversion between step size and dose.

Integrating detectors (CT cameras): the variance of a pixel with value x is  V(x) = g (x - p) + r, with the gain g
(detector units per photon), the pedestal p and the read-noise variance r. All three come from the dark and flat
frames that every scan records anyway.
"""
import math
from dataclasses import dataclass

import numpy as np

FB = 20                         # fraction bits of the quantization table and of the dither
_MEDIAN_CHI2_1 = 0.454936       # median of the chi-square distribution with one degree of freedom


@dataclass(frozen=True)
class NoiseModel:
    g: float
    p: float
    r: float

    def __post_init__(self):
        if not (self.g > 0 and self.r >= 0 and all(map(math.isfinite, (self.g, self.p, self.r)))):
            raise ValueError('noise model needs finite g > 0, p, r >= 0; got g=%r p=%r r=%r' % (self.g, self.p, self.r))

    def variance(self, x):
        return np.maximum(self.g * (np.asarray(x, np.float64) - self.p) + self.r, 0.0)

    def sigma(self, x):
        return np.sqrt(self.variance(x))


def calibrate(flats, darks, nbins=40):
    """NoiseModel from repeated flat and dark frames, both (frames, rows, columns).

    Darks give p and r. Differences of consecutive flats (scaled to a common mean level) give the variance at many
    signal levels; g is the slope of the line through the dark point. Medians make the fit robust to hot pixels.
    """
    darks, flats = np.asarray(darks, np.float64), np.asarray(flats, np.float64)
    if darks.ndim != 3 or flats.ndim != 3 or len(darks) < 2 or len(flats) < 2:
        raise ValueError('calibrate needs at least 2 dark and 2 flat frames, each stack (frames, rows, columns)')
    dark = darks.mean(0)
    p = float(np.median(dark))
    r = float(np.median(darks.var(0, ddof=1)))
    sig = flats - dark
    level = sig.mean(axis=(1, 2))
    F = dark + sig * (level.mean() / level)[:, None, None]
    mean = ((F[:-1] + F[1:]) / 2 - p).ravel()
    var = ((F[:-1] - F[1:]) ** 2 / 2).ravel()
    edges = np.unique(np.quantile(mean, np.linspace(0.005, 0.995, nbins + 1)))
    pts = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (mean >= lo) & (mean < hi)
        if sel.sum() > 200:
            pts.append((mean[sel].mean(), np.median(var[sel]) / _MEDIAN_CHI2_1))
    if not pts:
        raise ValueError('too few flat-field pixels for the gain fit')
    m, v = np.array(pts).T
    return NoiseModel(float((m * (v - r)).sum() / (m * m).sum()), p, r)


def dose_loss(k):
    """Share of the dose that quantizing with step k sigma costs: (k^2/12) / (1 + k^2/12). k = 1 -> 7.7 %."""
    a = k * k / 12.0
    return a / (1.0 + a)


def k_for_dose_loss(loss):
    """Step size (in sigmas) that costs the given share of the dose. Inverse of dose_loss."""
    if not 0 < loss < 1:
        raise ValueError('dose loss must be between 0 and 1')
    return math.sqrt(12.0 * loss / (1.0 - loss))


def quant_table(noise, k):
    """T[x] = floor(y(x) / k * 2^20) for x = 0 .. 65535, with y(x) = (2/g) sqrt(V(x)): one unit of y is one sigma.

    This table is the only place where the encoder uses floating point.
    """
    if not k > 0:
        raise ValueError('k must be positive')
    y = (2.0 / noise.g) * np.sqrt(noise.variance(np.arange(65536)))
    t = np.floor(y / k * (1 << FB))
    if t.max() >= 2 ** 31:
        raise ValueError('k = %g is too small for this noise model (more than 2047 quantization levels); '
                         'smallest usable k: %.4g' % (k, y.max() / 2047.9))
    return t.astype(np.uint32)
