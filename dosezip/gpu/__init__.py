"""CUDA backend (CuPy). Same functions as dosezip.cpu, same bytes, plus the sampled size estimate for method='auto'."""
import cupy as xp

from .bitpack import bitpack_decode, bitpack_encode
from .counts import count_map, count_offset, count_unmap, rate_bins, rate_permute, rate_unpermute
from .predict import interp_decode, interp_encode, interp_fit, prev_decode, prev_encode
from .rans import rans_decode, rans_encode
from .select import estimate

try:
    if xp.cuda.runtime.getDeviceCount() == 0:
        raise ImportError('no CUDA device')
except xp.cuda.runtime.CUDARuntimeError as e:
    raise ImportError('CUDA is not available: %s' % e) from e

name = 'gpu'
to_device = xp.asarray
to_host = xp.asnumpy


def sync():
    xp.cuda.get_current_stream().synchronize()


__all__ = ['xp', 'name', 'to_device', 'to_host', 'sync', 'prev_encode', 'prev_decode', 'interp_fit', 'interp_encode', 'interp_decode',
           'rans_encode', 'rans_decode', 'bitpack_encode', 'bitpack_decode', 'count_map', 'count_offset', 'count_unmap',
           'rate_bins', 'rate_permute', 'rate_unpermute', 'estimate']
