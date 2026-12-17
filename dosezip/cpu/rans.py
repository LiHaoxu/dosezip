"""Interleaved rANS in NumPy: 32 lanes per block, 32-bit states, 16-bit words, tables from dosezip/tables.py.

Symbols  s = min(z, 255). If s = 255 or the table has no entry for s, the symbol is the escape (255) followed by z as
         two uniform bytes (high byte first when decoding).
Blocks   32 * steps symbols; symbol i of block b goes to step i // 32, lane i % 32. The last block is padded with zeros.
Tables   one table id per block: the cheapest table of the family, or 255 (raw) if coding does not pay.
Encoding runs from the last step to the first and writes words backwards, so decoding reads forwards.
"""
import numpy as np

from ..tables import ESC, LANES, M, RAW, SCALE, family

LB = 1 << 15


def _blocks(z, B):
    nb = -(-z.size // B)
    v = np.zeros(nb * B, np.int64)
    v[:z.size] = z
    return v.reshape(nb, -1, LANES)                                     # (blocks, steps, lanes)


def select(z, fam, steps):
    v = np.minimum(_blocks(z, LANES * steps), ESC).reshape(-1, LANES * steps)
    H = np.stack([np.bincount(b, minlength=256) for b in v])
    cost = H @ fam.cost.T
    tid = cost.argmin(1)
    return np.where(cost.min(1) + 1024 * 256 >= 16 * 256 * LANES * steps, RAW, tid).astype(np.uint8)


def rans_encode(z, name, steps):
    z = z.ravel()
    fam, B = family(name), LANES * steps
    tid = select(z, fam, steps)
    v = _blocks(z, B)
    nb = len(v)
    raw = tid == RAW
    t = np.where(raw, 0, tid).astype(np.int64)
    F, K = fam.freq[t], fam.cum[t]
    cap = B + 2048
    W = np.zeros((nb, cap), np.uint16)
    ptr = np.full(nb, cap, np.int64)
    X = np.full((nb, LANES), LB, np.int64)
    rows = np.broadcast_to(np.arange(nb)[:, None], X.shape)

    def put(X, on, f, c):
        e = on & (X >= (f << 19))                                        # lanes that must emit a word first
        ptr[:] -= e.sum(1)
        pos = ptr[:, None] + np.cumsum(e, 1) - e
        W[rows[e], pos[e]] = X[e] & 0xFFFF
        X = np.where(e, X >> 16, X)
        q = X // np.maximum(f, 1)
        return np.where(on, (q << M) + (X - q * f) + c, X)

    for st in range(steps - 1, -1, -1):
        s = np.minimum(v[:, st], ESC)
        esc = (s == ESC) | (np.take_along_axis(F, s, 1) == 0)
        e = esc & ~raw[:, None]
        X = put(X, e, np.full_like(s, 16), (v[:, st] & 255) << 4)
        X = put(X, e, np.full_like(s, 16), (v[:, st] >> 8) << 4)
        s = np.where(esc, ESC, s)
        X = put(X, np.broadcast_to(~raw[:, None], s.shape), np.take_along_axis(F, s, 1), np.take_along_axis(K, s, 1))
    assert (ptr >= 0).all(), 'rANS block buffer overflow'
    words = [v[b].ravel().astype(np.uint16) if raw[b] else W[b, ptr[b]:] for b in range(nb)]
    return dict(n=z.size, tid=tid, nwords=np.array([len(w) for w in words], np.uint32), states=X[~raw].astype(np.uint32).ravel(),
                words=np.concatenate(words))


def rans_decode(c, name, steps):
    fam, B, tid = family(name), LANES * steps, c['tid']
    nb = tid.size
    off = np.cumsum(c['nwords'].astype(np.int64)) - c['nwords']
    out = np.zeros((nb, steps, LANES), np.uint16)
    raw = tid == RAW
    for b in np.flatnonzero(raw):
        out[b] = c['words'][off[b]:off[b] + B].reshape(steps, LANES)
    ids = np.flatnonzero(~raw)
    if len(ids):
        t = tid[ids].astype(np.int64)
        X = c['states'].reshape(-1, LANES).astype(np.int64)
        rp = off[ids].copy()
        words = np.concatenate([c['words'], np.zeros(LANES, np.uint16)]).astype(np.int64)

        def refill(X, on):
            e = on & (X < LB)
            X = np.where(e, (X << 16) | words[np.minimum(rp[:, None] + np.cumsum(e, 1) - e, len(words) - 1)], X)
            rp[:] += e.sum(1)
            return X

        tt = t[:, None]
        for st in range(steps):
            slot = X & (SCALE - 1)
            s = fam.symbol[tt, slot].astype(np.int64)
            X = refill(fam.freq[tt, s] * (X >> M) + slot - fam.cum[tt, s], True)
            esc = s == ESC
            hi = (X & (SCALE - 1)) >> 4
            X = refill(np.where(esc, 16 * (X >> M) + (X & 15), X), esc)
            lo = (X & (SCALE - 1)) >> 4
            X = refill(np.where(esc, 16 * (X >> M) + (X & 15), X), esc)
            out[ids, st] = np.where(esc, (hi << 8) | lo, s)
        if not (X == LB).all():
            raise ValueError('corrupt rANS stream: a lane did not return to its initial state')
    return out.ravel()[:c['n']]
