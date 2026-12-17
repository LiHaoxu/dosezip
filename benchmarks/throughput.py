"""GPU throughput and size of every method.

    python benchmarks/throughput.py                         synthetic stacks
    python benchmarks/throughput.py --ct x.npy --noise G,P,R     your own CT stack (uint16, frames x rows x columns)
    python benchmarks/throughput.py --counts x.npy               your own photon-counting stack

Times are medians after a warm-up, from raw data on the GPU to the finished stream on the GPU and back (disk and PCIe
transfers are not included). GB/s always refers to the uncompressed uint16 data.
"""
import argparse
import time

import numpy as np

import dosezip as dz
from dosezip import gpu
from dosezip.codec import LOSSLESS, LOSSY, choose, decode_chunk, encode_chunk, menu
from dosezip.noise import quant_table


def median_time(f, n):
    t = time.perf_counter()                                          # compile, then keep the GPU busy until its clock is up
    f()
    while time.perf_counter() - t < 0.5:
        f()
        gpu.sync()
    times = []
    for _ in range(n):
        gpu.sync()
        t = time.perf_counter()
        out = f()
        gpu.sync()
        times.append(time.perf_counter() - t)
    return float(np.median(times)), out


def run(title, x, kind, noise=None, k=1.0, n=15):
    print('\n%s  %s, %.2f GB' % (title, ' x '.join(map(str, x.shape)), x.nbytes / 1e9))
    print('%-16s %10s %8s %16s %18s' % ('method', 'bits/px', 'ratio', 'compress GB/s', 'decompress GB/s'))
    xd = gpu.to_device(x)
    table = gpu.to_device(quant_table(noise, k)) if kind == LOSSY else None
    ref = None
    for m in menu(kind):
        tc, sections = median_time(lambda: encode_chunk(gpu, xd, m, table), n)
        size = sum(s.nbytes for s in sections)
        td, y = median_time(lambda: decode_chunk(gpu, sections, m, x.shape, noise, k), n)
        if kind == LOSSLESS:
            assert (y == xd).all(), 'lossless method is not exact'
        else:                                                        # all lossy methods reconstruct the same values
            ref = y if ref is None else ref
            assert (y == ref).all()
        print('%-16s %10.3f %8.2f %16.0f %18.0f' % (m, 8 * size / x.size, x.nbytes / size, x.nbytes / tc / 1e9, x.nbytes / td / 1e9))
        del y
    if kind == LOSSLESS:
        t, pick = median_time(lambda: choose(gpu, xd), n)
        print('auto picks %s in %.1f ms' % (pick, 1e3 * t))


def synthetic_ct(frames, rows, cols, noise, seed=0):
    xp = gpu.xp
    rng = xp.random.RandomState(seed)
    r, c = xp.ogrid[:rows, :cols]
    out = np.empty((frames, rows, cols), np.uint16)
    for f in range(frames):
        true = 6000 * (1 + 0.4 * xp.sin(c / 170 + f / 40) * xp.cos(r / 230))
        out[f] = xp.asnumpy(xp.rint(true + xp.sqrt(noise.g * (true - noise.p) + noise.r) * rng.randn(rows, cols)).astype(xp.uint16))
    return out


def synthetic_counts(frames, rows, cols, seed=0):
    xp = gpu.xp
    rng = xp.random.RandomState(seed)
    rate = rng.gamma(0.5, 1.0, (rows, cols))
    x = np.stack([xp.asnumpy(rng.poisson(rate).astype(xp.uint16)) for _ in range(frames)])
    x[:, rows // 2:rows // 2 + 17] = 65535
    return x


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ct')
    ap.add_argument('--noise', default='2.1,100,10')
    ap.add_argument('--counts')
    ap.add_argument('-k', type=float, default=1.0)
    ap.add_argument('--frames', type=int, help='use only the first frames')
    a = ap.parse_args()
    noise = dz.NoiseModel(*map(float, a.noise.split(',')))
    print(gpu.xp.cuda.runtime.getDeviceProperties(0)['name'].decode())
    if a.ct or not a.counts:
        run('CT', np.load(a.ct)[:a.frames] if a.ct else synthetic_ct(a.frames or 64, 2160, 2560, noise), LOSSY, noise, a.k)
    if a.counts or not a.ct:
        run('photon counting', np.load(a.counts)[:a.frames] if a.counts else synthetic_counts(a.frames or 256, 1065, 1030), LOSSLESS)
