"""Bit-plane packing on the GPU. Definition: cpu/bitpack.py."""
import cupy as cp
import numpy as np

from ..cpu.bitpack import CHUNK, G
from ._build import blocks, kernel


def _offsets(counts):
    off = cp.zeros(counts.size + 1, cp.uint64)
    off[1:] = cp.cumsum(counts.astype(cp.uint64))
    return off


def bitpack_encode(z):
    z = z.ravel()
    if z.data.ptr % 16:
        z = z.copy()
    n = z.size
    ng = blocks(n, G)
    nc = blocks(ng, CHUNK)
    nibbles, counts = cp.empty((ng + 1) // 2, cp.uint8), cp.empty(nc, cp.uint32)
    kernel('bitpack.cu', 'bitpack_count')((nc,), (CHUNK,), (z, np.int64(n), np.int64(ng), nibbles, counts))
    off = _offsets(counts)
    payload = cp.empty(int(off[-1]), cp.uint16)
    kernel('bitpack.cu', 'bitpack_pack')((nc,), (CHUNK,), (z, np.int64(n), np.int64(ng), off, payload))
    return dict(n=n, nibbles=nibbles, counts=counts, payload=payload)


def bitpack_decode(c):
    n = c['n']
    ng = blocks(n, G)
    z = cp.empty(n, cp.uint16)
    kernel('bitpack.cu', 'bitpack_unpack')((blocks(ng, CHUNK),), (CHUNK,), (c['payload'], _offsets(c['counts']), c['nibbles'], np.int64(n),
                                                                         np.int64(ng), z))
    return z
