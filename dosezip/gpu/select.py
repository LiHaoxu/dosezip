"""Sampled size estimate of every lossless method, for method='auto'.

One kernel pass over a 1 % sample gives symbol histograms of 32768-symbol blocks and their bit-plane counts. The sizes of
all methods follow from these histograms, so all methods are compared on the same data.
"""
import cupy as cp
import numpy as np

from ..tables import LANES
from ._build import blocks, kernel
from .counts import count_offset, rate_bins, rate_permute
from .rans import _tables

SUB, WINDOW = 32768, 16                                             # symbols per histogram, histograms per sampled window

_hash01 = cp.ElementwiseKernel('int64 j, uint32 seed', 'float64 u', '''
    unsigned v = (unsigned)j ^ (seed * 0x9E3779B9u);
    v ^= v >> 16; v *= 0x7feb352dU; v ^= v >> 15; v *= 0x846ca68bU; v ^= v >> 16;
    u = v * 2.3283064365386963e-10;''', 'dosezip_hash01')


def _strata(n, m):
    """One random position in each of m equal stretches of 0 .. n - 1."""
    j = cp.arange(m, dtype=cp.int64)
    return cp.minimum(((j + _hash01(j, np.uint32(1))) * (n / m)).astype(cp.int64), n - 1)


def _hist(z, starts, subs, gap=None, offset=-1):
    nb = starts.size * subs
    H, planes = cp.empty(nb * 256, cp.uint32), cp.empty(nb, cp.uint32)
    npx = 0 if gap is None else gap.size
    kernel('sample.cu', 'sample_hist')((nb,), (256,), (z, cp.zeros(1, cp.uint8) if gap is None else gap, np.int64(npx), starts, np.int32(subs),
                                                     np.int64(z.size), H, planes, np.int32(offset)))
    return H.reshape(starts.size, subs, 256), planes


def _rans_bytes(H, family, steps):
    """Bytes of the blocks with histograms H (windows, 32768-symbol parts, 256), same table rule as the encoder.
    Every lane's final state carries about 8 bits of payload; 133 bytes = states, table id and word count of a block."""
    g = steps // 1024
    H = H.reshape(len(H), H.shape[1] // g, g, 256).sum(2).reshape(-1, 256).astype(cp.float64)
    best = (H @ _tables(family)[0].astype(cp.float64).T).min(1)
    B = LANES * steps
    return cp.where(best + 1024 * 256 >= 16 * 256 * B, 2.0 * B + 5, cp.maximum(best / 2048 - 32, 0) + 133).sum()


def _bitpack_bytes(planes):
    return 2.0 * planes.astype(cp.float64).sum() + planes.size * (2048 * 0.5 + 16)


def estimate(x, methods, frac=0.01):
    """{method name: estimated bytes} for a photon-counting chunk."""
    A, npx, n = len(x), x[0].size, x.size
    gap = (x[0].ravel() == 65535).astype(cp.uint8)
    offset = count_offset(x, gap.astype(bool))
    nw = blocks(n, WINDOW * SUB)
    m = min(nw, max(32, int(np.ceil(frac * nw))))
    starts = (_strata(nw, m) if m < nw else cp.arange(nw, dtype=cp.int64)) * WINDOW * SUB
    H, planes = _hist(x, starts, WINDOW, gap)
    est = {'bitpack': _bitpack_bytes(planes) * nw / m, 'gauss': _rans_bytes(H, 'gauss', 1024) * nw / m}
    for steps in (1024, 4096, 16384):
        est['poisson-%d' % steps] = _rans_bytes(H, 'poisson', steps) * nw / m
    if offset > 0:                                                  # offset 0: same streams as the plain methods
        H, planes = _hist(x, starts, WINDOW, gap, offset)
        est['offset-bitpack'] = _bitpack_bytes(planes) * nw / m
        est['offset-gauss'] = _rans_bytes(H, 'gauss', 1024) * nw / m

    # rate order: the same steps as compression, on a random subset of the pixels
    npick = min(npx, max(4096, int(np.ceil(frac * npx))))
    ys = cp.empty((A, npick), cp.uint16)
    kernel('sample.cu', 'sample_gather')((blocks(A * npick, 256),), (256,), (x, _strata(npx, npick), np.int64(npx), np.int32(npick), np.int64(A), ys))
    bins = rate_bins(ys)
    yo = rate_permute(ys, bins)
    H, _ = _hist(yo, cp.arange(blocks(yo.size, 4 * SUB), dtype=cp.int64) * 4 * SUB, 4)
    ranked = cp.sort(cp.bincount(bins + 1, minlength=256))[::-1].astype(cp.float64)
    bin_map = (ranked @ _tables('gauss')[0].astype(cp.float64).T).min() / 2048 * npx / npick + 133 * blocks(npx, SUB) + 128
    for steps in (1024, 4096):
        est['rate-%d' % steps] = _rans_bytes(H, 'poisson', steps) * npx / npick + bin_map
    keys = [name for name in methods if name in est]
    return dict(zip(keys, cp.asnumpy(cp.stack([est[name] for name in keys])).tolist()))
