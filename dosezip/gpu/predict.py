"""Quantization with dither and the two predictors on the GPU. Definitions: cpu/predict.py."""
import cupy as cp
import numpy as np

from ..cpu.predict import NCOEF, WONE, default_coef, sample_tiles
from ._build import blocks, kernel, module

_TILE = ('MINB=3', 'DMINB=2')                                        # blocks per SM: encoder, decoder
_ANY = {(32, 64): ('TCOL=64', 'NG=4', 'RPT=8', 'MINB=2'), (4, 256): ('TCOL=256', 'NG=1', 'RPT=4', 'MINB=2')}

_quantize = cp.ElementwiseKernel('uint16 x, raw uint32 T, uint32 seed, int64 i0', 'int32 n', '''
    const unsigned long long j = i0 + i;
    unsigned v = (unsigned)(j >> 32) ^ seed;
    for (int q = 0; q < 2; ++q) {                                     // lowbias32, high word first
        v ^= v >> 16; v *= 0x7feb352dU; v ^= v >> 15; v *= 0x846ca68bU; v ^= v >> 16;
        if (q == 0) v ^= (unsigned)j;
    }
    n = (T[x] + (v >> 12)) >> 20;''', 'dosezip_quantize')


def _scalars(noise, k):
    return np.float32(noise.g), np.float32(noise.p), np.float32(noise.r), np.float32(k)


# ------------------------------------------------------------------ prev
def prev_encode(x, T, seed, L=16):
    A, R, C = x.shape
    first = int(cp.median(_quantize(x[0].ravel(), T, np.uint32(seed), np.int64(0))))
    z = cp.empty(x.shape, cp.uint16)
    kernel('prev.cu', 'prev_encode')((blocks(C, 254), R, blocks(A, L)), (256,), (
        x, T, z, np.int64(A), np.int64(R), np.int64(C), np.int32(L), np.uint32(seed), np.int32(first)))
    return z, first


def prev_decode(z, seed, first, noise, k):
    A, R, C = z.shape
    out = cp.empty(z.shape, cp.float32)
    kernel('prev.cu', 'prev_decode')((R,), (512,), (
        z, out, np.int64(A), np.int64(R), np.int64(C), np.uint32(seed), np.int32(first), *_scalars(noise, k)), shared_mem=8 * C)
    return out


# ------------------------------------------------------------------ interp
def _tiled(R, C):
    """interp_tile.cu: needs C % 4 == 0 (8-byte loads) and wastes work on frames with fewer than 32 rows."""
    return C % 4 == 0 and R >= 32 and R * C < 2 ** 31


def _set_coef(coef):
    """Coefficients -> constant memory of interp_tile.cu."""
    mod = module('interp_tile.cu', *_TILE)
    c = cp.asarray(coef, cp.int32).reshape(2, 5, NCOEF)
    cp.ndarray((60,), cp.int32, mod.get_global('c_cf'))[...] = c.ravel()
    cp.ndarray((10,), cp.int64, mod.get_global('c_k1'))[...] = c[:, :, 5].ravel().astype(cp.int64) * WONE


def interp_fit(x, T, seed, gop=0):
    tiles = sample_tiles(*x.shape, gop=gop)
    if not len(tiles):
        return cp.asarray(default_coef())
    A, R, C = x.shape
    gram = cp.empty((len(tiles), 290), cp.float64)
    kernel('interp_fit.cu', 'interp_gram')((len(tiles),), (256,), (x, T, cp.asarray(tiles.ravel()), gram, np.int32(R), np.int32(C),
                                                                 np.uint32(seed)))
    coef = cp.empty(60, cp.int32)
    kernel('interp_fit.cu', 'interp_solve')((1,), (320,), (gram, np.int32(len(tiles)), coef))
    return coef.reshape(2, 5, NCOEF)


def interp_encode(x, T, seed, coef, gop=0, L=32):
    A, R, C = x.shape
    z = cp.empty(x.shape, cp.uint16)
    tail = np.int64(A), np.int32(R), np.int32(C), np.int32(L), np.int32(gop), np.uint32(seed)
    if _tiled(R, C):
        _set_coef(coef)
        kernel('interp_tile.cu', 'interp_encode_tile', *_TILE)((blocks(C, 64), blocks(R, 64), blocks(A, L)), (256,), (x, T, z) + tail)
    else:
        tr, tc = tile = (32, 64) if R >= 16 else (4, 256)
        kernel('interp_any.cu', 'interp_encode_any', *_ANY[tile])((blocks(C, tc), blocks(R, tr), blocks(A, L)), (256,),
                                                                 (x, T, z, cp.asarray(coef, cp.int32).ravel()) + tail)
    return z


def interp_decode(z, seed, coef, noise, k, gop=0):
    """One launch per position in the group; all groups of the chunk run side by side."""
    A, R, C = z.shape
    ng = blocks(A, gop) if gop else 1
    out = cp.empty(z.shape, cp.float32)
    args = (z, out, cp.empty(ng * 2 * R * C, cp.uint32), cp.empty(ng * 3 * R * C, cp.uint32))      # history: 2 frames, 3 boxes
    if _tiled(R, C):
        _set_coef(coef)
        kern, grid = kernel('interp_tile.cu', 'interp_decode_tile', *_TILE), (blocks(C, 64), blocks(R, 64), ng)
    else:
        tr, tc = tile = (32, 64) if R >= 16 else (4, 256)
        kern, grid = kernel('interp_any.cu', 'interp_decode_any', *_ANY[tile]), (blocks(C, tc), blocks(R, tr), ng)
        args += (cp.asarray(coef, cp.int32).ravel(),)
    for j in range(min(gop, A) if gop else A):
        kern(grid, (256,), args + (np.int64(A), np.int32(R), np.int32(C), np.int32(gop), np.int32(j), np.uint32(seed), *_scalars(noise, k)))
    return out
