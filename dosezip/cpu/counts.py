"""Reversible transforms of photon-counting stacks, in NumPy.

Gaps      pixels that are 65535 in frame 0; they are XORed with 65535, so a constant gap becomes a run of zeros.
Offset    for data with a high, even count level: zig-zag code of the difference to one number per chunk.

Rate-sorted order
Every pixel gets a rate bin from its mean count over the stack (4 bins per octave), and pixels are coded in the order of
their bins, so that a coder block holds pixels of similar rate and one Poisson table fits all of it.

bins   -1 for detector gaps (65535 in frame 0), else clip(floor(4 log2(mean)) + 60, 0, 120); 0 for an all-zero pixel
order  stable sort of the pixels by bin; frames in batches of 256; inside a batch: pixel after pixel, all its frames
"""
import numpy as np

BATCH = 256


def _mask(gap):
    return np.where(gap, np.uint16(65535), np.uint16(0))


def count_offset(x, gap):
    """Median of (at most) 65536 evenly spaced values, gaps counted as 0."""
    step = max(1, x.size // 65536)
    return int(np.median((x ^ _mask(gap)).ravel()[::step][:65536]))


def count_map(x, gap, offset=None):
    y = x ^ _mask(gap)
    if offset is None:
        return y
    d = (y - np.uint16(offset)).astype(np.int16)                    # modulo 2^16, so every value survives
    return ((d << 1) ^ (d >> 15)).astype(np.uint16)


def count_unmap(y, gap, offset=None):
    if offset is not None:
        y = ((y >> 1) ^ (np.uint16(0) - (y & np.uint16(1)))) + np.uint16(offset)
    return y ^ _mask(gap)


def rate_bins(x):
    s = x.reshape(len(x), -1).sum(0, dtype=np.uint64)
    mean = s.astype(np.float32) / np.float32(len(x))
    with np.errstate(divide='ignore'):
        b = np.where(mean > 0, np.floor(np.float32(4) * np.log2(mean)) + 60, 0)
    return np.where(x[0].ravel() == 65535, -1, np.clip(b, 0, 120)).astype(np.int32)


def rate_permute(x, bins):
    y = x.reshape(len(x), -1) ^ _mask(bins < 0)
    order = np.argsort(bins, kind='stable')
    return np.concatenate([y[a:a + BATCH][:, order].T.ravel() for a in range(0, len(y), BATCH)])


def rate_unpermute(ys, bins, frames):
    order = np.argsort(bins, kind='stable')
    npx = bins.size
    y = np.empty((frames, npx), np.uint16)
    for a in range(0, frames, BATCH):
        nb = min(BATCH, frames - a)
        y[a:a + nb][:, order] = ys[a * npx:(a + nb) * npx].reshape(npx, nb).T
    return y ^ _mask(bins < 0)
