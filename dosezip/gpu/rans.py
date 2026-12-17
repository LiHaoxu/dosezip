"""Interleaved rANS on the GPU. Definition: cpu/rans.py."""
import functools

import cupy as cp
import numpy as np

from ..tables import LANES, RAW, family
from ._build import blocks, kernel

WARPS = 4                                                           # stream blocks per thread block


@functools.lru_cache(None)
def device_tables(name, device):
    """cost, freq | cum << 16, reciprocal, shift, slot -> symbol"""
    f = family(name)
    return (cp.asarray(f.cost.astype(np.uint32)), cp.asarray((f.freq | (f.cum << 16)).astype(np.uint32)), cp.asarray(f.rcp),
            cp.asarray(f.shift), cp.asarray(f.symbol))


def _tables(name):
    return device_tables(name, cp.cuda.runtime.getDevice())


def _offsets(nwords):
    off = cp.zeros(nwords.size + 1, cp.uint64)
    off[1:] = cp.cumsum(nwords.astype(cp.uint64))
    return off


def rans_encode(z, name, steps):
    z = z.ravel()
    if z.data.ptr % 16:                                             # rans_select loads 16 bytes at a time
        z = z.copy()
    n, B, fam = z.size, LANES * steps, family(name)
    assert B * int(fam.cost.max()) < 2 ** 32                        # rans_select sums costs in 32 bits
    cost, fc, rcp, shift, _ = _tables(name)
    nb, cap = blocks(n, B), B + 2048
    tid = cp.empty(nb, cp.uint8)
    kernel('rans.cu', 'rans_select')((nb,), (256,), (z, np.int64(n), np.int32(B), cost, np.int32(fam.nt), tid))
    scratch, nwords = cp.empty(nb * cap, cp.uint16), cp.empty(nb, cp.uint32)
    states, flags = cp.empty(nb * LANES, cp.uint32), cp.zeros(1, cp.uint32)
    kernel('rans.cu', 'rans_encode')((blocks(nb, WARPS),), (32 * WARPS,), (
        z, np.int64(n), np.int32(steps), np.int64(nb), tid, fc, rcp, shift, scratch, np.int32(cap), nwords, states, flags))
    off, coded = _offsets(nwords), tid != RAW
    total, overflow, ncoded = (int(v) for v in cp.asnumpy(cp.stack([off[-1].astype(cp.int64), flags[0].astype(cp.int64), coded.sum()])))
    if overflow:
        raise RuntimeError('rANS block buffer overflow')
    words = cp.empty(total, cp.uint16)
    kernel('rans.cu', 'rans_gather')((nb,), (256,), (scratch, np.int32(cap), nwords, off, tid, z, np.int64(n), np.int32(B), words))
    if ncoded < nb:                                                 # raw blocks have no states in the stream
        states = states.reshape(nb, LANES)[coded].ravel()
    return dict(n=n, tid=tid, nwords=nwords, states=states, words=words)


def rans_decode(c, name, steps):
    _, fc, _, _, symbol = _tables(name)
    tid, states, n = c['tid'], c['states'], c['n']
    nb = tid.size
    if states.size < nb * LANES:
        full = cp.zeros((nb, LANES), cp.uint32)
        full[tid != RAW] = states.reshape(-1, LANES)
        states = full.ravel()
    z = cp.empty(n, cp.uint16)
    kernel('rans.cu', 'rans_decode')((blocks(nb, WARPS),), (32 * WARPS,), (
        c['words'], _offsets(c['nwords']), tid, states, symbol, fc, np.int64(n), np.int32(steps), np.int64(nb), z),
        shared_mem=WARPS * (1024 + 256) * 4)
    return z
