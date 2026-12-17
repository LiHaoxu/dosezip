"""Synthetic detector stacks for the tests."""
import numpy as np

import dosezip as dz

NOISE = dz.NoiseModel(g=2.1, p=101.3, r=9.5)


def ct(frames=9, rows=50, cols=70, seed=0, level=3000.0):
    """Smooth structure that drifts from frame to frame, with the noise of NOISE, plus a few hot and dead pixels."""
    rng = np.random.default_rng(seed)
    f, r, c = np.ogrid[:frames, :rows, :cols]
    true = level * (1 + 0.4 * np.sin(c / 17 + f / 9) * np.cos(r / 23))
    x = np.clip(np.rint(rng.normal(true, NOISE.sigma(true))), 0, 65535).astype(np.uint16)
    x[:, rows // 3, cols // 4], x[:, rows // 2, cols // 2] = 65535, 0
    return x


def counts(frames=300, rows=40, cols=50, seed=0, scale=2.0):
    """Photon counts with very different rates per pixel, a detector gap (65535) and one hot pixel."""
    rng = np.random.default_rng(seed)
    x = rng.poisson(rng.gamma(0.5, scale, (rows, cols)), (frames, rows, cols)).astype(np.uint16)
    x[:, 10:13] = 65535
    x[frames // 2, rows // 2, min(3, cols - 1)] = 40000
    return x
