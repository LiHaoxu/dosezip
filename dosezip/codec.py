"""compress / decompress: the pipelines and the file format.

A stack is split along the frame axis into chunks that are coded independently. Every chunk is a list of sections
(plain arrays); docs/format.md describes the byte layout. The same code drives both backends, dosezip.gpu and dosezip.cpu.
"""
import struct
import zlib
from dataclasses import dataclass

import numpy as np

from .noise import NoiseModel, quant_table
from .tables import LANES, RAW, family

MAGIC, VERSION = b'DOSEZIP\0', 1
HEADER = struct.Struct('<8sHBBIQIIIIdddd')      # magic, version, kind, 0, gop, frames, rows, cols, chunk frames, seed, k, g, p, r
CHUNK = struct.Struct('<BBHI')                  # method id, number of sections, 0, frames
LOSSY, LOSSLESS = 0, 1
CHUNK_BYTES = 512e6


@dataclass(frozen=True)
class Method:
    id: int
    kind: int
    front: str                                  # lossy: predictor; lossless: order / transform of the counts
    coder: str                                  # bitpack or rans
    family: str = 'gauss'
    steps: int = 1024                           # rANS steps per block (32 symbols each)


METHODS = {
    # integrating detectors: quantize in units of the noise, then code losslessly. All three reconstruct the same values.
    'fast': Method(1, LOSSY, 'prev', 'bitpack'),
    'balanced': Method(2, LOSSY, 'prev', 'rans'),
    'smallest': Method(3, LOSSY, 'interp', 'rans'),
    # photon-counting detectors: lossless
    'bitpack': Method(16, LOSSLESS, 'raster', 'bitpack'),
    'gauss': Method(17, LOSSLESS, 'raster', 'rans'),
    'poisson-1024': Method(18, LOSSLESS, 'raster', 'rans', 'poisson', 1024),
    'poisson-4096': Method(19, LOSSLESS, 'raster', 'rans', 'poisson', 4096),
    'poisson-16384': Method(20, LOSSLESS, 'raster', 'rans', 'poisson', 16384),
    'rate-1024': Method(21, LOSSLESS, 'rate', 'rans', 'poisson', 1024),
    'rate-4096': Method(22, LOSSLESS, 'rate', 'rans', 'poisson', 4096),
    'offset-bitpack': Method(23, LOSSLESS, 'offset', 'bitpack'),
    'offset-gauss': Method(24, LOSSLESS, 'offset', 'rans'),
}
BY_ID = {m.id: (name, m) for name, m in METHODS.items()}


def menu(kind):
    return [name for name, m in METHODS.items() if m.kind == kind]


def get_backend(name='auto'):
    """'gpu' (CuPy), 'cpu' (NumPy reference, slow), or 'auto': the GPU if there is one."""
    if name not in ('auto', 'gpu', 'cpu'):
        raise ValueError("backend must be 'auto', 'gpu' or 'cpu'")
    if name != 'cpu':
        try:
            from . import gpu
            return gpu
        except ImportError:
            if name == 'gpu':
                raise
    from . import cpu
    return cpu


# ------------------------------------------------------------------ one chunk
def _code(be, z, m):
    if m.coder == 'bitpack':
        c = be.bitpack_encode(z)
        return [c['nibbles'], c['counts'], c['payload']]
    c = be.rans_encode(z, m.family, m.steps)
    return [c['tid'], c['nwords'], c['states'], c['words']]


def _decode(be, sections, n, m):
    if m.coder == 'bitpack':
        return be.bitpack_decode(dict(zip(('nibbles', 'counts', 'payload'), sections), n=n))
    return be.rans_decode(dict(zip(('tid', 'nwords', 'states', 'words'), sections), n=n), m.family, m.steps)


def encode_chunk(be, x, name, table=None, seed=0, gop=0):
    """x: uint16 chunk on the backend's device. Returns the sections: arrays, the large ones on the device."""
    m, xp = METHODS[name], be.xp
    if m.front == 'prev':
        z, first = be.prev_encode(x, table, seed)
        return [np.array([first], np.int32)] + _code(be, z, m)
    if m.front == 'interp':
        coef = be.interp_fit(x, table, seed, gop)
        return [coef.ravel()] + _code(be, be.interp_encode(x, table, seed, coef, gop), m)
    if m.front == 'rate':
        bins = be.rate_bins(x)
        # the bin map goes through the rANS coder too, with the bins renumbered by frequency (most common bin -> 0)
        order = xp.argsort(-xp.bincount(bins + 1, minlength=256), kind='stable')
        rank = xp.empty(256, xp.uint16)
        rank[order] = xp.arange(256, dtype=xp.uint16)
        return [order[:128].astype(xp.uint8)] + _code(be, rank[bins + 1], METHODS['gauss']) + _code(be, be.rate_permute(x, bins), m)
    gap = x[0] == 65535
    head = [np.frombuffer(zlib.compress(be.to_host(xp.packbits(gap)).tobytes(), 1), np.uint8)]
    offset = be.count_offset(x, gap) if m.front == 'offset' else None
    if offset is not None:
        head.append(np.array([offset], np.uint16))
    return head + _code(be, be.count_map(x, gap, offset), m)


def decode_chunk(be, sections, name, shape, noise=None, k=None, seed=0, gop=0):
    """Inverse of encode_chunk. Sections that come from a file must have passed read_sections."""
    m, xp, n = METHODS[name], be.xp, int(np.prod(shape))
    if m.front == 'prev':
        return be.prev_decode(_decode(be, sections[1:], n, m).reshape(shape), seed, int(sections[0][0]), noise, k)
    if m.front == 'interp':
        return be.interp_decode(_decode(be, sections[1:], n, m).reshape(shape), seed, sections[0].reshape(2, 5, 6), noise, k, gop)
    if m.front == 'rate':
        order, rank = xp.asarray(sections[0]), _decode(be, sections[1:5], shape[1] * shape[2], METHODS['gauss'])
        if rank.max() >= 128 or order[rank].max() > 121:
            raise ValueError('corrupt stream: rate map')
        return be.rate_unpermute(_decode(be, sections[5:], n, m), order[rank].astype(xp.int32) - 1, shape[0]).reshape(shape)
    try:
        gap = np.unpackbits(np.frombuffer(zlib.decompress(sections[0].tobytes()), np.uint8))[:shape[1] * shape[2]]
    except zlib.error as e:
        raise ValueError('corrupt stream: gap map') from e
    offset = int(sections[1][0]) if m.front == 'offset' else None
    y = _decode(be, sections[1 if offset is None else 2:], n, m).reshape(shape)
    return be.count_unmap(y, be.to_device(gap.reshape(shape[1:]).astype(bool)), offset)


# ------------------------------------------------------------------ file <-> sections
HEADS = {'prev': [('<i4', 1)], 'interp': [('<i4', 60)], 'raster': [('u1', None)], 'offset': [('u1', None), ('<u2', 1)], 'rate': [('u1', 128)]}
CODERS = {'bitpack': ['u1', '<u4', '<u2'], 'rans': ['u1', '<u4', '<u4', '<u2']}


def read_sections(raw, name, shape):
    """Bytes -> arrays, and a check that all sizes agree (the kernels do not check bounds)."""
    m, npx, n = METHODS[name], shape[1] * shape[2], int(np.prod(shape))
    coders = ([(METHODS['gauss'], npx)] if m.front == 'rate' else []) + [(m, n)]
    head = HEADS[m.front]
    dtypes = [d for d, _ in head] + [d for c, _ in coders for d in CODERS[c.coder]]
    if len(raw) != len(dtypes) or any(len(b) % np.dtype(d).itemsize for b, d in zip(raw, dtypes)):
        raise ValueError('corrupt stream: sections')
    out = [np.frombuffer(b, d) for b, d in zip(raw, dtypes)]
    ok = all(size in (None, s.size) for (_, size), s in zip(head, out))
    i = len(head)
    for c, count in coders:
        if c.coder == 'bitpack':
            nibbles, counts, payload = out[i:i + 3]
            groups = -(-count // 16)
            ok = ok and nibbles.size == (groups + 1) // 2 and counts.size == -(-groups // 512) and payload.size == counts.sum(dtype=np.int64)
        else:
            tid, nwords, states, words = out[i:i + 4]
            B, raw_block = LANES * c.steps, tid == RAW
            ok = (ok and tid.size == nwords.size == -(-count // B) and bool((raw_block | (tid < family(c.family).nt)).all())
                  and bool((nwords[raw_block] == B).all()) and states.size == LANES * int((~raw_block).sum())
                  and words.size == nwords.sum(dtype=np.int64))
        i += len(CODERS[c.coder])
    if not ok:
        raise ValueError('corrupt stream: section sizes do not match')
    return out


def choose(be, x):
    """Smallest lossless method for this chunk: estimated from a small sample on the GPU, by trying them all on the CPU."""
    if be.name == 'gpu':
        size = be.estimate(x, menu(LOSSLESS))
    else:
        size = {name: sum(s.nbytes for s in encode_chunk(be, x, name)) for name in menu(LOSSLESS)}
    return min(size, key=size.get)


def _pack(be, name, frames, sections):
    data = [be.to_host(s).tobytes() for s in sections]
    return b''.join([CHUNK.pack(METHODS[name].id, len(data), 0, frames), struct.pack('<%dQ' % len(data), *map(len, data))] + data)


# ------------------------------------------------------------------ public functions
def _compress(x, kind, method, noise, k, seed, gop, chunk_frames, backend):
    x = np.asarray(x)
    if x.dtype != np.uint16 or x.ndim != 3 or x.size == 0:
        raise ValueError('expected a non-empty uint16 stack (frames, rows, columns), got %s %s' % (x.dtype, x.shape))
    names = menu(kind)
    if kind == LOSSLESS:
        names.append('auto')
    if method not in names:
        raise ValueError('method must be one of ' + ', '.join(names))
    be = get_backend(backend)
    if chunk_frames is None:
        chunk_frames = min(-(-len(x) // max(1, round(x.nbytes / CHUNK_BYTES))), 65535)
    if not 0 < chunk_frames < 65536:
        raise ValueError('chunk_frames must be 1 .. 65535')
    table = be.to_device(quant_table(noise, k)) if kind == LOSSY else None
    g, p, r = (noise.g, noise.p, noise.r) if kind == LOSSY else (0.0, 0.0, 0.0)
    out = [HEADER.pack(MAGIC, VERSION, kind, 0, gop, *x.shape[:1], *x.shape[1:], chunk_frames, seed, k, g, p, r)]
    for c, a in enumerate(range(0, len(x), chunk_frames)):
        xd = be.to_device(np.ascontiguousarray(x[a:a + chunk_frames]))
        name = method if method != 'auto' else choose(be, xd)
        out.append(_pack(be, name, len(xd), encode_chunk(be, xd, name, table, _chunk_seed(seed, c), gop)))
    return b''.join(out)


def _chunk_seed(seed, c):
    return (seed + c) & 0xFFFFFFFF


def compress(frames, noise, k=1.0, method='smallest', *, seed=7, gop=0, chunk_frames=None, backend='auto'):
    """Noise-aware lossy compression of an integrating-detector stack.

    frames  uint16 array (frames, rows, columns)
    noise   NoiseModel (see calibrate)
    k       quantization step in units of the noise sigma; k = 1 costs 7.7 % of the dose (dose_loss, k_for_dose_loss)
    method  'fast', 'balanced' or 'smallest': same reconstruction, different size and speed
    gop     frames per prediction group; 0 = one group per chunk (smallest)
    Returns bytes.
    """
    if not isinstance(noise, NoiseModel):
        raise TypeError('noise must be a dosezip.NoiseModel')
    return _compress(frames, LOSSY, method, noise, float(k), int(seed), int(gop), chunk_frames, backend)


def compress_lossless(frames, method='auto', *, chunk_frames=None, backend='auto'):
    """Lossless compression of a photon-counting stack: uint16 (frames, rows, columns), detector gaps marked 65535.

    method  'auto' picks one of the lossless METHODS for every chunk, by estimated size
    """
    return _compress(frames, LOSSLESS, method, None, 0.0, 0, 0, chunk_frames, backend)


def _walk(blob):
    """header dict, and a list of (method name, frames, sections) per chunk"""
    mv = memoryview(blob)
    if len(mv) < HEADER.size or bytes(mv[:8]) != MAGIC:
        raise ValueError('not a DoseZip stream')
    _, version, kind, _, gop, A, R, C, cf, seed, k, g, p, r = HEADER.unpack_from(mv)
    if version != VERSION:
        raise ValueError('unsupported stream version %d' % version)
    h = dict(kind='lossy' if kind == LOSSY else 'lossless', shape=(A, R, C), chunk_frames=cf, gop=gop, seed=seed)
    if kind == LOSSY:
        h.update(k=k, noise=NoiseModel(g, p, r))
    pos, chunks, total = HEADER.size, [], 0
    while pos < len(mv):
        try:
            mid, ns, _, frames = CHUNK.unpack_from(mv, pos)
            sizes = struct.unpack_from('<%dQ' % ns, mv, pos + CHUNK.size)
        except struct.error:
            raise ValueError('truncated stream') from None
        pos += CHUNK.size + 8 * ns
        if mid not in BY_ID or BY_ID[mid][1].kind != kind or frames == 0 or pos + sum(sizes) > len(mv):
            raise ValueError('corrupt or truncated stream')
        sections = []
        for s in sizes:
            sections.append(mv[pos:pos + s])
            pos += s
        chunks.append((BY_ID[mid][0], frames, sections))
        total += frames
    if total != A:
        raise ValueError('truncated stream: %d of %d frames' % (total, A))
    return h, chunks


def decompress(blob, *, backend='auto'):
    """The stack: float32 for lossy streams, uint16 (bit-exact) for lossless ones."""
    h, chunks = _walk(blob)
    be = get_backend(backend)
    out = np.empty(h['shape'], np.float32 if h['kind'] == 'lossy' else np.uint16)
    a = 0
    for c, (name, frames, sections) in enumerate(chunks):
        shape = (frames,) + h['shape'][1:]
        heads = len(HEADS[METHODS[name].front])
        sections = [s if i < heads else be.to_device(s) for i, s in enumerate(read_sections(sections, name, shape))]
        x = decode_chunk(be, sections, name, shape, h.get('noise'), h.get('k'), _chunk_seed(h['seed'], c), h['gop'])
        out[a:a + frames] = be.to_host(x)
        a += frames
    return out


def info(blob):
    """Header fields, methods and sizes of a stream, without decoding it."""
    h, chunks = _walk(blob)
    raw = 2 * int(np.prod(h['shape'], dtype=np.int64))
    h.update(methods=[name for name, _, _ in chunks], bytes=len(blob), ratio=raw / len(blob), bits_per_pixel=16.0 * len(blob) / raw)
    return h
