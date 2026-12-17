"""Frozen rANS frequency tables. They are constants of the stream format, so they are stored, not recomputed.

gauss    36 tables: zig-zag coded Gaussian residuals, sigma_t = 0.25 * 2^(t/4)
poisson  64 tables: photon counts, mean lambda_t = 2^(-11 + t/4)
Every table has 256 entries that sum to 4096; entry 255 is the escape symbol. build() regenerates both families.
"""
import math
import pathlib

import numpy as np

M = 12
SCALE = 1 << M
ESC = 255
RAW = 255                       # table id of a block that is stored uncompressed
LANES = 32
FILE = pathlib.Path(__file__).with_name('tables.npz')


def _quantize(p):
    """Probabilities -> integer frequencies that sum to 4096. A share that rounds to 0 stays 0 (sent as an escape)."""
    f = np.floor(p * SCALE + 0.5).astype(np.int64)
    f[ESC] = max(f[ESC], 1)
    d = SCALE - int(f.sum())
    order = np.argsort(-f, kind='stable')
    i = 0
    while d != 0:
        j = order[i % 256]
        step = 1 if d > 0 else -1
        if f[j] > 0 and f[j] + step >= 1:
            f[j] += step
            d -= step
        i += 1
    return f


def _gauss(sigma):
    r = np.arange(-600, 601)
    phi = np.vectorize(lambda t: 0.5 * (1 + math.erf(t / math.sqrt(2))))
    pr = phi((r + 0.5) / sigma) - phi((r - 0.5) / sigma)
    out = np.zeros(256)
    np.add.at(out, np.minimum(np.where(r >= 0, 2 * r, -2 * r - 1), ESC), pr)
    out[ESC] += max(0.0, 1 - pr.sum())
    return out / out.sum()


def _poisson(lam):
    c = np.arange(255)
    out = np.zeros(256)
    out[:255] = np.exp(-lam + c * math.log(lam) - np.array([math.lgamma(v + 1) for v in c]))
    out[ESC] = max(0.0, 1 - out[:255].sum())
    return out / out.sum()


def build():
    return dict(gauss=np.stack([_quantize(_gauss(s)) for s in 0.25 * 2 ** (np.arange(36) / 4)]).astype(np.uint16),
                poisson=np.stack([_quantize(_poisson(v)) for v in 2.0 ** (-11 + np.arange(64) / 4)]).astype(np.uint16))


class Family:
    """One table family with everything the coders derive from the frequencies."""

    def __init__(self, freq):
        self.freq = freq.astype(np.int64)                                            # (nt, 256)
        self.nt = nt = len(freq)
        assert nt <= 64 and (self.freq.sum(1) == SCALE).all() and (self.freq[:, ESC] >= 1).all()
        self.cum = np.cumsum(self.freq, 1) - self.freq
        # cost of coding each symbol, in 1/256 bit; an escape costs its own code plus 16 raw bits
        esc = M - np.log2(self.freq[:, ESC:].astype(np.float64)) + 16
        bits = np.where(self.freq > 0, M - np.log2(np.maximum(self.freq, 1)), esc)
        bits[:, ESC:] = esc
        self.cost = np.floor(bits * 256 + 0.5).astype(np.int64)
        # slot -> symbol, for the decoder
        self.symbol = np.stack([np.repeat(np.arange(256), f) for f in self.freq]).astype(np.uint8)
        # reciprocals: x // f == mulhi(x, rcp) >> shift for x < 2^31 (f >= 2)
        self.rcp, self.shift = np.zeros((nt, 256), np.uint32), np.zeros((nt, 256), np.uint8)
        for t, s in zip(*np.nonzero(self.freq >= 2)):
            f = int(self.freq[t, s])
            b = int(math.ceil(math.log2(f)))
            self.shift[t, s], self.rcp[t, s] = b - 1, ((1 << (b + 31)) + f - 1) // f


_FAMILIES = {}


def family(name):
    if name not in _FAMILIES:
        with np.load(FILE) as f:
            _FAMILIES[name] = Family(f[name])
    return _FAMILIES[name]
