"""The CUDA kernels must write the same bytes as the NumPy backend, and read each other's streams."""
import numpy as np
import pytest
from data import NOISE, counts, ct

import dosezip as dz
from dosezip import cpu
from dosezip.codec import LOSSLESS, METHODS, choose, encode_chunk
from dosezip.noise import quant_table

try:
    from dosezip import gpu
except ImportError as e:                                            # no CuPy, no driver or no device
    pytest.skip('no GPU backend: %s' % e, allow_module_level=True)

CT_SHAPES = [(9, 50, 70), (5, 1, 33), (1, 17, 5), (3, 64, 64), (2, 3, 2), (35, 33, 260), (4, 130, 516), (3, 12, 300), (70, 32, 64)]
PC_SHAPES = [(300, 40, 50), (1, 13, 7), (17, 1, 3), (600, 64, 66), (3, 300, 400)]


def equal_sections(x, method, **kw):
    a = encode_chunk(gpu, gpu.to_device(x), method, **kw)
    b = encode_chunk(cpu, x, method, **kw)
    return len(a) == len(b) and all(np.array_equal(gpu.to_host(p), q) for p, q in zip(a, b))


@pytest.mark.parametrize('shape', CT_SHAPES)
@pytest.mark.parametrize('method', ['fast', 'balanced'])
def test_lossy_streams_are_identical(shape, method):
    x, T = ct(*shape), quant_table(NOISE, 1.0)
    z, first = cpu.prev_encode(x, T, 7)
    zg, fg = gpu.prev_encode(gpu.to_device(x), gpu.to_device(T), 7)
    assert fg == first and np.array_equal(gpu.to_host(zg), z)
    a, b = (dz.compress(x, NOISE, 1.0, method, backend=be) for be in ('gpu', 'cpu'))
    assert a == b


@pytest.mark.parametrize('shape', CT_SHAPES)
@pytest.mark.parametrize('gop', [0, 4])
def test_interp_is_identical(shape, gop):
    """The fit may differ in the last digit (different linear solvers), so both backends encode with the same fit."""
    x, T = ct(*shape), quant_table(NOISE, 0.5)
    xd, Td = gpu.to_device(x), gpu.to_device(T)
    coef = gpu.to_host(gpu.interp_fit(xd, Td, 7, gop))
    assert np.abs(coef.astype(np.int64) - cpu.interp_fit(x, T, 7, gop)).max() <= 1
    z = cpu.interp_encode(x, T, 7, coef, gop)
    assert np.array_equal(gpu.to_host(gpu.interp_encode(xd, Td, 7, coef, gop)), z)
    y = cpu.interp_decode(z, 7, coef, NOISE, 0.5, gop)
    assert np.array_equal(gpu.to_host(gpu.interp_decode(gpu.to_device(z), 7, coef, NOISE, 0.5, gop)), y)


@pytest.mark.parametrize('shape', PC_SHAPES)
@pytest.mark.parametrize('method', [m for m in METHODS if METHODS[m].kind == LOSSLESS])
def test_lossless_streams_are_identical(shape, method):
    x = counts(*shape)
    assert equal_sections(x, method)


@pytest.mark.parametrize('method', list(METHODS))
def test_each_backend_reads_the_other(method):
    if METHODS[method].kind == LOSSLESS:
        x = counts()
        blobs = [dz.compress_lossless(x, method, backend=be, chunk_frames=130) for be in ('gpu', 'cpu')]
    else:
        x = ct(20, 64, 72)
        blobs = [dz.compress(x, NOISE, 1.0, method, backend=be, chunk_frames=9, gop=4) for be in ('gpu', 'cpu')]
    for blob in blobs:
        y = dz.decompress(blob, backend='cpu')
        assert np.array_equal(dz.decompress(blob, backend='gpu'), y)
        assert METHODS[method].kind != LOSSLESS or np.array_equal(y, x)


@pytest.mark.parametrize('method', ['bitpack', 'gauss', 'poisson-4096', 'rate-1024', 'offset-gauss'])
def test_random_and_constant_data(method):
    rng = np.random.default_rng(2)
    for x in (rng.integers(0, 65536, (5, 190, 80), dtype=np.uint16), np.zeros((5, 9, 8), np.uint16), np.full((5, 9, 8), 65535, np.uint16)):
        assert equal_sections(x, method)
        assert np.array_equal(dz.decompress(dz.compress_lossless(x, method, backend='gpu'), backend='gpu'), x)


@pytest.mark.parametrize('scale', [0.01, 1.0, 60.0])
def test_automatic_choice_is_close_to_the_best_method(scale):
    x = counts(500, 256, 256, scale=scale)
    size = {m: len(dz.compress_lossless(x, m, backend='gpu')) for m in METHODS if METHODS[m].kind == LOSSLESS}
    assert size[choose(gpu, gpu.to_device(x))] <= 1.03 * min(size.values())
