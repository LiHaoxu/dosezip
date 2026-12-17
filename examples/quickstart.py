"""DoseZip on a small synthetic scan. Runs without a GPU (slowly, on the NumPy backend)."""
import numpy as np

import dosezip as dz

rng = np.random.default_rng(0)
gain, pedestal, read_var = 2.0, 100.0, 9.0


def camera(photons):
    """What an integrating detector records: photon noise times gain, plus pedestal and read noise."""
    return np.rint(gain * rng.poisson(photons) + pedestal + rng.normal(0, np.sqrt(read_var), photons.shape)).clip(0, 65535).astype(np.uint16)


# a cylinder that wobbles on the rotation stage; absorption follows the path length through it
f, r, c = np.ogrid[:24, :128, :128]
beam = 3000 * np.exp(-((c - 64) / 120.0) ** 2) * np.ones((24, 128, 128))
path = 2 * np.sqrt(np.maximum(40.0 ** 2 - (c - 64 - 5 * np.sin(f / 8)) ** 2, 0))
darks, flats, scan = camera(0 * beam), camera(beam), camera(beam * np.exp(-0.015 * path))

# 1. CT: fit the noise model on the flats and darks, then quantize with a step of k = 1 noise sigma
noise = dz.calibrate(flats, darks)
print('noise model: gain %.3f (true %.1f), pedestal %.1f, read variance %.1f' % (noise.g, gain, noise.p, noise.r))
for method in ('fast', 'balanced', 'smallest'):
    blob = dz.compress(scan, noise, k=1.0, method=method)
    print('%-9s %.2f bits/pixel, ratio %.1f' % (method, dz.info(blob)['bits_per_pixel'], dz.info(blob)['ratio']))
restored = dz.decompress(blob)
err = (restored - scan.astype(np.float64)) / noise.sigma(scan)
print('error in units of the noise sigma: mean %+.4f, std %.3f (theory 0.289), largest %.2f' % (err.mean(), err.std(), np.abs(err).max()))
print('cost: %.1f %% of the dose; k for a 2 %% cost: %.2f' % (100 * dz.dose_loss(1.0), dz.k_for_dose_loss(0.02)))

# 2. Photon counting: lossless
counts = rng.poisson(rng.gamma(0.3, 2.0, (128, 128)), (200, 128, 128)).astype(np.uint16)
blob = dz.compress_lossless(counts)
assert np.array_equal(dz.decompress(blob), counts)
print('photon counting: method %s, ratio %.1f, bit-exact' % (dz.info(blob)['methods'][0], dz.info(blob)['ratio']))
