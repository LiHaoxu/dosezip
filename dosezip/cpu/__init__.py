"""NumPy backend. Slow, but it is the definition of the stream format: the CUDA kernels must produce the same bytes."""
import numpy as xp

from .bitpack import bitpack_decode, bitpack_encode
from .counts import count_map, count_offset, count_unmap, rate_bins, rate_permute, rate_unpermute
from .predict import interp_decode, interp_encode, interp_fit, prev_decode, prev_encode
from .rans import rans_decode, rans_encode

name = 'cpu'


def to_device(a):
    return xp.asarray(a)


def to_host(a):
    return xp.asarray(a)


def sync():
    pass


__all__ = ['xp', 'name', 'to_device', 'to_host', 'sync', 'prev_encode', 'prev_decode', 'interp_fit', 'interp_encode', 'interp_decode',
           'rans_encode', 'rans_decode', 'bitpack_encode', 'bitpack_decode', 'count_map', 'count_offset', 'count_unmap',
           'rate_bins', 'rate_permute', 'rate_unpermute']
