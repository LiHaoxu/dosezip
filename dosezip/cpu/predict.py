"""Quantization with dither and the two predictors, in NumPy.

Quantization (both predictors, so both give the same reconstruction)
    U_i = 20-bit hash of (seed, pixel number i)            dither, u = U / 2^20 - 1/2
    n_i = (T[x_i] + U_i) >> 20                              quantization index
The predictors work on the dither-removed values n - u of pixels that are already decoded.

prev    mean of columns c-1, c, c+1 of the previous frame
interp  five passes per frame, coarse to fine; every pass is fully parallel
            level 0: r%4 == 0, c%4 == 0      level 1: r%4 == 2, c%4 == 2      level 2: one of r, c %4 == 2, the other %4 == 0
            level 3: r, c odd                level 4: r + c odd
        Six features per pixel, weights fitted per chunk by least squares and stored in the stream:
            s   mean of the (up to 4) neighbours from earlier passes: diagonal for levels 1 and 3, axis for 2 and 4
            p   same pixel, previous frame          b   its 3 x 3 box
            t   mean of b over the same neighbours  b2  3 x 3 box two frames back         1
        The first frame of a group (gop frames; gop = 0: one group) uses s and 1 only.
"""
import numpy as np

from ..noise import FB

ONE = 1 << FB
WONE = 1 << 12                  # Q12
NCOEF = 6
NHMAX = 4095
OFFS = {1: ((-2, -2), (-2, 2), (2, -2), (2, 2)), 2: ((-2, 0), (2, 0), (0, -2), (0, 2)),
        3: ((-1, -1), (-1, 1), (1, -1), (1, 1)), 4: ((-1, 0), (1, 0), (0, -1), (0, 1))}
_M32 = np.uint64(0xFFFFFFFF)


def _lowbias32(v):
    v = v & _M32
    v ^= v >> np.uint64(16)
    v = (v * np.uint64(0x7feb352d)) & _M32
    v ^= v >> np.uint64(15)
    v = (v * np.uint64(0x846ca68b)) & _M32
    v ^= v >> np.uint64(16)
    return v


def dither(seed, start, shape):
    """U (int64, 0 .. 2^20 - 1) of the pixels start, start + 1, ..."""
    i = np.arange(start, start + int(np.prod(shape)), dtype=np.uint64)
    hi = _lowbias32((i >> np.uint64(32)) ^ np.uint64(seed))
    return (_lowbias32((i & _M32) ^ hi) >> np.uint64(12)).astype(np.int64).reshape(shape)


def dequantize(n, U, noise, k):
    """float32 reconstruction x' = p + g ((y/2)^2 - k^2/48) - r/g, y = (n - u) k; same IEEE operations as the kernels."""
    f = np.float32
    g, p, r, k = f(noise.g), f(noise.p), f(noise.r), f(k)
    u = U.astype(f) / f(1048576.0) + f(-0.5)
    h = (n.astype(f) - u) * k * f(0.5)
    return (p + g * (h * h - k * k / f(48.0))) - r / g


def _zigzag(r):
    return np.where(r >= 0, 2 * r, -2 * r - 1).astype(np.uint16)


def _unzigzag(z):
    z = z.astype(np.int64)
    return np.where(z & 1, -((z + 1) >> 1), z >> 1)


# ------------------------------------------------------------------ prev
def _prev_mean(V):
    left = np.concatenate([V[..., :1], V[..., :-1]], -1)
    right = np.concatenate([V[..., 1:], V[..., -1:]], -1)
    return (left + V + right) // 3


def prev_encode(x, T, seed):
    """Residuals z (uint16, shape of x) and the constant predictor of frame 0 (its median index)."""
    U = dither(seed, 0, x.shape)
    n = (T[x].astype(np.int64) + U) >> FB
    first = int(np.median(n[0]))
    V = (n << FB) - U + ONE // 2 + ONE
    pred = np.empty_like(n)
    pred[0] = first
    pred[1:] = ((_prev_mean(V[:-1]) + U[1:]) >> FB) - 1
    return _zigzag(n - pred), first


def prev_decode(z, seed, first, noise, k):
    res = _unzigzag(z)
    out = np.empty(z.shape, np.float32)
    V = None
    for a in range(len(z)):
        U = dither(seed, a * z[0].size, z[0].shape)
        n = res[a] + (first if a == 0 else ((_prev_mean(V) + U) >> FB) - 1)
        V = (n << FB) - U + ONE // 2 + ONE
        out[a] = dequantize(n, U, noise, k)
    return out


# ------------------------------------------------------------------ interp
def levels(R, C):
    r, c = np.ogrid[:R, :C]
    lv = np.full((R, C), 4, np.int64)
    lv[(r % 2 == 1) & (c % 2 == 1)] = 3
    lv[((r % 4 == 0) & (c % 4 == 2)) | ((r % 4 == 2) & (c % 4 == 0))] = 2
    lv[(r % 4 == 2) & (c % 4 == 2)] = 1
    lv[(r % 4 == 0) & (c % 4 == 0)] = 0
    return lv


def role(f, gop):
    """0: first frame of a group, 1: one frame of history, 2: two frames of history."""
    return min(f % gop if gop else f, 2)


def _frame(x, T, seed, f):
    U = dither(seed, f * x[0].size, x[0].shape)
    n = (T[x[f]].astype(np.int64) + U) >> FB
    return n, U, _w(n, U)


def _w(n, U):
    """dither-removed value + 1, Q12"""
    return ((n << FB) - U + ONE // 2 + ONE) >> 8


def _box(W):
    R, C = W.shape
    p = np.pad(W, 1, mode='edge')
    return sum(p[i:i + R, j:j + C] for i in range(3) for j in range(3)) // 9


def _neighbours(V, offs):
    """floor(mean) over the neighbours that lie inside the frame; 0 where there is none"""
    R, C = V.shape
    s, cnt = np.zeros_like(V), np.zeros_like(V)
    for dy, dx in offs:
        ys, yd = (slice(dy, R), slice(0, max(R - dy, 0))) if dy >= 0 else (slice(0, max(R + dy, 0)), slice(-dy, R))
        xs, xd = (slice(dx, C), slice(0, max(C - dx, 0))) if dx >= 0 else (slice(0, max(C + dx, 0)), slice(-dx, C))
        s[yd, xd] += V[ys, xs]
        cnt[yd, xd] += 1
    return np.where(cnt > 0, s // np.maximum(cnt, 1), 0)


def _features(W, hist, lv, ro):
    """(R, C, 6) features of a frame. W needs only the pixels of earlier passes; hist = (W, box) of frames f-1, f-2."""
    zero = np.zeros_like(W)
    s, t = zero.copy(), zero.copy()
    for l in range(1, 5):
        m = lv == l
        s[m] = _neighbours(W, OFFS[l])[m]
        if ro:
            t[m] = _neighbours(hist[0][1], OFFS[l])[m]
    one = np.full_like(W, WONE)
    if ro == 0:
        return np.stack([s, zero, zero, zero, zero, one], -1)
    return np.stack([s, hist[0][0], hist[0][1], t, hist[1 if ro == 2 else 0][1], one], -1)


def _predict(F, coef, lv, U):
    P = (F * coef[lv]).sum(-1) >> 16
    return np.clip((P * 256 + U - ONE) >> FB, 0, NHMAX)


def interp_encode(x, T, seed, coef, gop=0):
    coef = np.asarray(coef, np.int64)                       # (2, 5, 6): [with history, first frame of a group]
    lv = levels(*x.shape[1:])
    z = np.empty(x.shape, np.uint16)
    hist = []
    for f in range(len(x)):
        n, U, W = _frame(x, T, seed, f)
        ro = role(f, gop)
        z[f] = _zigzag(n - _predict(_features(W, hist, lv, ro), coef[0 if ro else 1], lv, U))
        hist = [(W, _box(W))] + hist[:1]
    return z


def interp_decode(z, seed, coef, noise, k, gop=0):
    coef = np.asarray(coef, np.int64)
    lv = levels(*z.shape[1:])
    out = np.empty(z.shape, np.float32)
    hist = []
    for f in range(len(z)):
        res = _unzigzag(z[f])
        U = dither(seed, f * res.size, res.shape)
        ro = role(f, gop)
        n, W = np.zeros_like(res), np.zeros_like(res)
        for l in range(5):
            m = lv == l
            n[m] = (res + _predict(_features(W, hist, lv, ro), coef[0 if ro else 1], lv, U))[m]
            W[m] = _w(n, U)[m]
        out[f] = dequantize(n, U, noise, k)
        hist = [(W, _box(W))] + hist[:1]
    return out


# ------------------------------------------------------------------ fit of the interp coefficients
TILE = (16, 64)


def sample_tiles(A, R, C, gop=0, frac=0.0005, min_px=1 << 16):
    """(n, 3) int32 (frame, tile row, tile column): tiles spread over the frames that have two frames of history."""
    nty, ntx = -(-R // TILE[0]), -(-C // TILE[1])
    want = max(int(frac * A * R * C), min_px)
    nt = max(1, min(-(-want // (TILE[0] * TILE[1])), A * nty * ntx))
    frames = np.array([f for f in range(A) if role(f, gop) == 2], np.int64)
    if not len(frames):
        return np.zeros((0, 3), np.int32)
    i = np.arange(nt)
    return np.stack([frames[(i * len(frames)) // nt], (i * 0.6180339887 % 1.0 * nty).astype(np.int64),
                     (i * 0.7548776662 % 1.0 * ntx).astype(np.int64)], 1).astype(np.int32)


def default_coef():
    """Used when a chunk is too short to fit on: spatial mean, and the previous frame's box for level 0."""
    c = np.zeros((2, 5, NCOEF), np.int32)
    c[0, 0, 2] = 65536
    c[:, 1:, 0] = 65536
    return c


def _gram(x, T, seed, tiles):
    lv = levels(*x.shape[1:])
    G = np.zeros((5, 7, 7))
    cache = {}
    for f, ty, tx in tiles.astype(int):
        if f not in cache:
            cache.clear()
            W = [_frame(x, T, seed, f - d)[2] for d in range(3)]
            F = _features(W[0], [(W[1], _box(W[1])), (W[2], _box(W[2]))], lv, 2)
            cache[f] = np.concatenate([F, W[0][..., None]], -1) / WONE
        sl = (slice(ty * TILE[0], (ty + 1) * TILE[0]), slice(tx * TILE[1], (tx + 1) * TILE[1]))
        for l in range(5):
            X = cache[f][sl][lv[sl] == l]
            G[l] += X.T @ X
    return G


def _solve(G):
    coef = np.zeros((2, 5, NCOEF), np.int64)
    for which, cols in ((0, [0, 1, 2, 3, 4, 5]), (1, [0, 5])):
        for l in range(5):
            cl = cols if l else [c for c in cols if c != 0 and not (which == 0 and c == 3)]     # level 0: no neighbours
            A, b = G[l][np.ix_(cl, cl)], G[l][cl, 6]
            if not np.isfinite(A).all() or np.trace(A) == 0:
                continue
            q = np.round(np.linalg.solve(A + 1e-9 * np.trace(A) * np.eye(len(cl)), b) * 65536)
            lim = np.where(np.array(cl) == 5, 1 << 30, 8 << 16)
            coef[which, l, cl] = np.clip(np.nan_to_num(q), -lim, lim)
    return coef.astype(np.int32)


def interp_fit(x, T, seed, gop=0):
    """Coefficients (2, 5, 6) int32, Q16. Encoder-only: the stream stores them, so backends may differ in the last digit."""
    tiles = sample_tiles(*x.shape, gop=gop)
    return _solve(_gram(x, T, seed, tiles)) if len(tiles) else default_coef()
