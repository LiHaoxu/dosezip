"""Format and reconstruction properties, on the NumPy backend (no GPU needed)."""
import hashlib

import numpy as np
import pytest
from data import NOISE, counts, ct

import dosezip as dz
from dosezip import cpu, tables
from dosezip.codec import LOSSLESS, LOSSY, METHODS, encode_chunk, menu
from dosezip.noise import quant_table

SHAPES = [(9, 50, 70), (5, 1, 33), (1, 17, 5), (3, 64, 64), (2, 3, 2)]


def roundtrip(x, method, **kw):
    blob = dz.compress(x, NOISE, method=method, backend='cpu', **kw)
    return blob, dz.decompress(blob, backend='cpu')


@pytest.mark.parametrize('shape', SHAPES)
@pytest.mark.parametrize('k', [0.25, 1.0, 2.0])
def test_lossy_error_bound(shape, k):
    """|x' - x| <= k sigma / 2 + g k^2 / 12 for every pixel whose modelled variance is positive (0 otherwise clamps)."""
    x = ct(*shape)
    y = roundtrip(x, 'smallest', k=k)[1]
    ok = NOISE.variance(x) > 0
    bound = k * NOISE.sigma(x) / 2 + NOISE.g * k * k / 12
    assert (np.abs(y.astype(np.float64) - x) <= bound * 1.0001 + 0.01)[ok].all()


@pytest.mark.parametrize('shape', SHAPES)
@pytest.mark.parametrize('gop', [0, 4])
def test_all_lossy_methods_reconstruct_the_same_values(shape, gop):
    x = ct(*shape)
    ys = [roundtrip(x, m, gop=gop, chunk_frames=7)[1] for m in menu(LOSSY)]
    assert all(np.array_equal(ys[0], y) for y in ys[1:])


def test_error_is_unbiased_and_has_the_predicted_variance():
    x = ct(40, 100, 100)
    ok = (x > 200) & (x < 60000)
    e = (dz.decompress(dz.compress(x, NOISE, 1.0, 'fast', backend='cpu'), backend='cpu') - x.astype(np.float64)) / np.maximum(NOISE.sigma(x), 1)
    n = ok.sum()
    assert abs(e[ok].mean()) < 4 * np.sqrt(1 / 12 / n)                   # no bias
    assert abs(e[ok].var() * 12 - 1) < 0.02                              # k^2 / 12
    assert abs(np.corrcoef(e[ok], x[ok])[0, 1]) < 4 / np.sqrt(n)         # independent of the signal


def test_dose_formulas():
    assert dz.dose_loss(1.0) == pytest.approx(1 / 13)
    assert dz.k_for_dose_loss(dz.dose_loss(0.7)) == pytest.approx(0.7)


def test_calibration_recovers_the_noise_model():
    rng = np.random.default_rng(1)
    level = 500 + 8000 * np.linspace(0, 1, 200)[None, None, :]
    darks = np.rint(rng.normal(NOISE.p, np.sqrt(NOISE.r), (20, 100, 200)))
    flats = np.rint(rng.normal(NOISE.p + level, np.sqrt(NOISE.g * level + NOISE.r), (10, 100, 200)))
    fit = dz.calibrate(flats, darks)
    assert fit.g == pytest.approx(NOISE.g, rel=0.02)
    assert fit.p == pytest.approx(NOISE.p, abs=0.5)
    assert fit.r == pytest.approx(NOISE.r, rel=0.15)


@pytest.mark.parametrize('method', menu(LOSSLESS) + ['auto'])
@pytest.mark.parametrize('shape', [(300, 40, 50), (1, 13, 7), (17, 1, 3)])
def test_lossless_is_exact(method, shape):
    x = counts(300, 40, 50)[:shape[0], :shape[1], :shape[2]]
    assert np.array_equal(dz.decompress(dz.compress_lossless(x, method, backend='cpu'), backend='cpu'), x)


@pytest.mark.parametrize('method', menu(LOSSLESS))
def test_lossless_is_exact_on_random_and_constant_data(method):
    rng = np.random.default_rng(2)
    for x in (rng.integers(0, 65536, (5, 90, 80), dtype=np.uint16), np.zeros((5, 9, 8), np.uint16), np.full((5, 9, 8), 65535, np.uint16)):
        assert np.array_equal(dz.decompress(dz.compress_lossless(x, method, backend='cpu'), backend='cpu'), x)


def test_frozen_tables_match_their_generator():
    with np.load(tables.FILE) as stored:
        for name, t in tables.build().items():
            assert np.array_equal(stored[name], t)


def test_stream_is_frozen():
    """The bytes of version 1 streams must never change. Integer input without numpy's RNG; the zlib-coded gap map of the
    raster methods is left out because zlib builds differ."""
    f, r, c = np.ogrid[:6, :37, :41]
    x = (2000 + 37 * ((f * 7 + r * 5 + c * 3) % 29) + (f * r * c) % 101).astype(np.uint16)
    T = quant_table(NOISE, 1.0)
    parts = [s for m in ('fast', 'balanced') for s in encode_chunk(cpu, x, m, T, 7)]
    parts += [cpu.interp_encode(x, T, 7, np.arange(60).reshape(2, 5, 6) * 500 - 9000, gop=4)]
    parts += [s for m in menu(LOSSLESS) for s in encode_chunk(cpu, x % 23, m)[METHODS[m].front != 'rate':]]
    assert hashlib.sha256(b''.join(p.astype(p.dtype.newbyteorder('<')).tobytes() for p in parts)).hexdigest() == GOLDEN


GOLDEN = 'aa6a8cc3bf8385936e2c9307e7657471fd63c1d125eeaccd3b08f12303b71161'


def test_bad_input():
    x = ct(3, 8, 8)
    blob = dz.compress(x, NOISE, backend='cpu')
    for bad in (b'', blob[:20], blob[:-1], b'x' + blob[1:]):
        with pytest.raises(ValueError):
            dz.decompress(bad, backend='cpu')
    with pytest.raises(ValueError):
        dz.compress(x.astype(np.float32), NOISE)
    with pytest.raises(ValueError):
        dz.compress(x, NOISE, k=0.001)
    with pytest.raises(ValueError):
        dz.compress_lossless(x, 'smallest')
