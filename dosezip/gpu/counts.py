"""Reversible transforms of photon-counting stacks on the GPU. Definitions: cpu/counts.py."""
import cupy as cp
import numpy as np

from ._build import blocks, kernel

NBIN, KEYS = 122, 1024                                              # bins -1 .. 120; pixels per counting-sort task

_map = cp.ElementwiseKernel('uint16 x, bool gap, int32 offset', 'uint16 y', '''
    y = gap ? (unsigned short)~x : x;
    if (offset >= 0) { const short d = (short)(unsigned short)(y - offset); y = (unsigned short)((d << 1) ^ (d >> 15)); }''', 'dosezip_map')

_unmap = cp.ElementwiseKernel('uint16 y, bool gap, int32 offset', 'uint16 x', '''
    x = offset >= 0 ? (unsigned short)(((y >> 1) ^ -(int)(y & 1)) + offset) : y;
    if (gap) x = (unsigned short)~x;''', 'dosezip_unmap')

_bins = cp.ElementwiseKernel('uint32 s, uint16 x0, float32 A', 'int32 bin', '''
    const float m = (float)s / A;
    int b = m > 0.f ? (int)floorf(4.f * log2f(m)) + 60 : 0;
    b = b < 0 ? 0 : (b > 120 ? 120 : b);
    bin = x0 == 65535 ? -1 : b;''', 'dosezip_rate_bins')


def count_offset(x, gap):
    step = max(1, x.size // 65536)
    i = cp.arange(0, x.size, step, dtype=cp.int64)[:65536]
    return int(cp.median(_map(x.ravel()[i], gap.ravel()[i % gap.size], np.int32(-1))))


def count_map(x, gap, offset=None):
    return _map(x, gap, np.int32(-1 if offset is None else offset))


def count_unmap(y, gap, offset=None):
    return _unmap(y, gap, np.int32(-1 if offset is None else offset))


def rate_bins(x, frames_per_block=64):
    x = x.reshape(len(x), -1)
    A, npx = x.shape
    assert A < 65536                                                # 32-bit sums of 16-bit values
    s = cp.zeros(npx, cp.uint32)
    kernel('rate.cu', 'rate_colsum')((blocks(npx, 256), blocks(A, frames_per_block)), (256,),
                                     (x, np.int64(npx), np.int32(A), np.int32(frames_per_block), s))
    return _bins(s, x[0], np.float32(A))


def _rank(bins):
    """Stable counting sort: position of every pixel in the rate order."""
    npx = bins.size
    nt = blocks(npx, KEYS)
    cnt = cp.empty((nt, NBIN), cp.int32)
    kernel('rate.cu', 'sort_count')((blocks(nt, 4),), (128,), (bins, np.int64(npx), cnt))
    tot = cnt.sum(0, dtype=cp.int32)
    off = cp.cumsum(cnt, axis=0, dtype=cp.int32) - cnt + (cp.cumsum(tot, dtype=cp.int32) - tot)[None]
    pos = cp.empty(npx, cp.int32)
    kernel('rate.cu', 'sort_rank')((blocks(nt, 4),), (128,), (bins, np.int64(npx), off, pos))
    return pos


def _launch(name, variant, src, pos, bins, dst, npx, A):
    args = (src, pos, bins, dst, np.int64(npx), np.int32(A))
    if variant == 'a':
        kernel('rate.cu', name + '_a')((blocks(npx, 64), blocks(A, 256)), (256,), args)
        return
    nb, lg = min(256, A), 6                                         # variant b: 64 .. 2048 pixels per block
    while lg < 11 and (2 << lg) * nb <= 8192:
        lg += 1
    tp = 1 << lg
    kernel('rate.cu', name + '_b')((blocks(npx, tp), blocks(A, 256)), (256,), args + (np.int32(lg), np.int32(nb)),
                                   shared_mem=nb * (tp + 2) * 2 + tp * 6)


_fastest = {}


def _run(name, src, pos, bins, dst, npx, A):
    """Both variants give the same result and neither is faster on every shape: time both once per shape."""
    key = (name, A, npx)
    if key not in _fastest:
        times = {}
        for variant in 'ab':
            for rep in range(3):                                    # the first run includes compilation
                t0, t1 = cp.cuda.Event(), cp.cuda.Event()
                t0.record()
                _launch(name, variant, src, pos, bins, dst, npx, A)
                t1.record()
                t1.synchronize()
                times[variant] = min(times.get(variant, np.inf), cp.cuda.get_elapsed_time(t0, t1))
        _fastest[key] = min(times, key=times.get)
    _launch(name, _fastest[key], src, pos, bins, dst, npx, A)


def rate_permute(x, bins):
    A, npx = len(x), bins.size
    ys = cp.empty(A * npx, cp.uint16)
    _run('permute', x, _rank(bins), bins, ys, npx, A)
    return ys


def rate_unpermute(ys, bins, frames):
    npx = bins.size
    y = cp.empty((frames, npx), cp.uint16)
    _run('unpermute', ys, _rank(bins), bins, y, npx, frames)
    return y
