// Least-squares fit of the strong predictor's coefficients on a small sample of tiles (default 0.05 % of the pixels).

// gram on sampled 16 x 64 tiles (frame a, role 2): per level, warp-uniform loops over the level's lattice
#define GTR 16
#define GTC 64
#define GVW (GTC + 6)
#define GVH (GTR + 6)
#define GBW (GTC + 4)
#define GBH (GTR + 4)
__device__ void g_load(unsigned* W, const unsigned short* __restrict__ x, const unsigned* __restrict__ T, long long a,
                       int R, int C, int r0, int c0, unsigned seed) {
    const long long base = a * (long long)R * C;
    for (int e = threadIdx.x; e < GVH * GVW; e += blockDim.x) {
        int yy = e / GVW, xx = e - yy * GVW;
        int rr = clampi(r0 - 3 + yy, 0, R - 1), cc = clampi(c0 - 3 + xx, 0, C - 1);
        long long i = base + (long long)rr * C + cc;
        unsigned U = dither20(seed, (unsigned long long)i);
        W[e] = wval((__ldg(&T[x[i]]) + U) >> 20, U);
    }
}
__device__ void g_box(unsigned* B, const unsigned* W) {
    for (int e = threadIdx.x; e < GBH * GBW; e += blockDim.x) {
        int by = e / GBW, bx = e - by * GBW;
        const unsigned* w = W + (by + 1) * GVW + bx + 1;
        B[e] = (w[-GVW - 1] + w[-GVW] + w[-GVW + 1] + w[-1] + w[0] + w[1] + w[GVW - 1] + w[GVW] + w[GVW + 1]) / 9u;
    }
}
extern "C" __global__ void __launch_bounds__(256) interp_gram(const unsigned short* __restrict__ x, const unsigned* __restrict__ T,
        const int* __restrict__ tiles, double* __restrict__ out, int R, int C, unsigned seed) {
    __shared__ unsigned Wb[3][GVH * GVW];
    __shared__ unsigned Bb[2][GBH * GBW];
    __shared__ double acc[290];
    for (int i = threadIdx.x; i < 290; i += blockDim.x) acc[i] = 0.0;
    const long long a = tiles[3 * blockIdx.x];
    const int r0 = tiles[3 * blockIdx.x + 1] * GTR, c0 = tiles[3 * blockIdx.x + 2] * GTC;
    g_load(Wb[0], x, T, a, R, C, r0, c0, seed);
    g_load(Wb[1], x, T, a - 1, R, C, r0, c0, seed);
    g_load(Wb[2], x, T, a - 2, R, C, r0, c0, seed);
    __syncthreads();
    g_box(Bb[0], Wb[1]);
    g_box(Bb[1], Wb[2]);
    __syncthreads();
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int l = 0; l < 5; ++l) {
        const int st = l <= 2 ? 4 : 2;
        const int nsub = (l == 2 || l == 4) ? 2 : 1;
        for (int q = 0; q < nsub; ++q) {
            int sy, sx;
            if (l == 0) { sy = 0; sx = 0; } else if (l == 1) { sy = 2; sx = 2; } else if (l == 3) { sy = 1; sx = 1; }
            else if (l == 2) { sy = q ? 2 : 0; sx = q ? 0 : 2; } else { sy = q ? 1 : 0; sx = q ? 0 : 1; }
            const int ny = (GTR - sy + st - 1) / st, nx = (GTC - sx + st - 1) / st, tot = ny * nx;
            for (int base = wid * 32; base < tot; base += 256) {
                const int e = base + lane;
                double v[7] = {0, 0, 0, 0, 0, 0, 0};
                if (e < tot) {
                    const int ty = sy + (e / nx) * st, tx = sx + (e % nx) * st;
                    const int r = r0 + ty, c = c0 + tx;
                    if (r < R && c < C) {
                        const int vi = (ty + 3) * GVW + tx + 3, bi = (ty + 2) * GBW + tx + 2;
                        unsigned s = 0, t = 0;
                        if (l > 0) {
                            unsigned ss = 0, sb = 0; int cnt = 0;
                            for (int qq = 0; qq < 4; ++qq) {
                                int dy, dx; offset_of(l, qq, dy, dx);
                                int rr = r + dy, cq = c + dx;
                                if (rr >= 0 && rr < R && cq >= 0 && cq < C) { ss += Wb[0][vi + dy * GVW + dx]; sb += Bb[0][bi + dy * GBW + dx]; ++cnt; }
                            }
                            s = divcnt(ss, cnt); t = divcnt(sb, cnt);
                        }
                        v[0] = s / 4096.0; v[1] = Wb[1][vi] / 4096.0; v[2] = Bb[0][bi] / 4096.0; v[3] = t / 4096.0;
                        v[4] = Bb[1][bi] / 4096.0; v[5] = 1.0; v[6] = Wb[0][vi] / 4096.0;
                    }
                }
                double* gl = acc + 49 * l;
                for (int i = 0; i < 7; ++i)
                    for (int jj = i; jj < 7; ++jj) {
                        double pr = v[i] * v[jj];
                        for (int o = 16; o > 0; o >>= 1) pr += __shfl_xor_sync(FULL, pr, o);
                        if (lane == 0) atomicAdd(&gl[7 * i + jj], pr);
                    }
                double va[3] = {v[0], v[5], v[6]};
                double* ga = acc + 245 + 9 * l;
                for (int i = 0; i < 3; ++i)
                    for (int jj = i; jj < 3; ++jj) {
                        double pr = va[i] * va[jj];
                        for (int o = 16; o > 0; o >>= 1) pr += __shfl_xor_sync(FULL, pr, o);
                        if (lane == 0) atomicAdd(&ga[3 * i + jj], pr);
                    }
            }
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 290; i += blockDim.x) out[(long long)blockIdx.x * 290 + i] = acc[i];
}

// least-squares solve, one thread per system (same systems as cpu/predict.py: _solve)
// part: (ntiles, 290) sums of interp_gram; coef: 60 int32 (Q16, clipped)
extern "C" __global__ void interp_solve(const double* __restrict__ part, int ntiles, int* __restrict__ coef) {
    __shared__ double S[290];
    for (int i = threadIdx.x; i < 290; i += blockDim.x) {
        double s = 0.0;
        for (int t = 0; t < ntiles; ++t) s += part[(long long)t * 290 + i];
        S[i] = s;
    }
    for (int i = threadIdx.x; i < 60; i += blockDim.x) coef[i] = 0;
    __syncthreads();
    const int t = threadIdx.x;
    if (t < 10) {
        const int which = t / 5, l = t % 5;
        int idx[6], col[6], n, tgt;
        if (which == 0) {
            tgt = 6;
            if (l == 0) { n = 4; idx[0] = 1; idx[1] = 2; idx[2] = 4; idx[3] = 5; }
            else { n = 6; for (int a = 0; a < 6; ++a) idx[a] = a; }
            for (int a = 0; a < n; ++a) col[a] = idx[a];
        } else {
            tgt = 2;
            if (l == 0) { n = 1; idx[0] = 1; col[0] = 5; } else { n = 2; idx[0] = 0; idx[1] = 1; col[0] = 0; col[1] = 5; }
        }
        double M[6][7];
        bool ok = true;
        double tr = 0.0;
        for (int a = 0; a < n; ++a) {
            for (int b = 0; b <= n; ++b) {
                const int i = idx[a], j = b < n ? idx[b] : tgt, lo = i < j ? i : j, hi = i < j ? j : i;
                M[a][b] = which == 0 ? S[49 * l + 7 * lo + hi] : S[245 + 9 * l + 3 * lo + hi];
                if (b < n && !isfinite(M[a][b])) ok = false;
            }
            tr += M[a][a];
        }
        if (ok && tr != 0.0) {
            for (int a = 0; a < n; ++a) M[a][a] += 1e-9 * tr;
            for (int c = 0; c < n; ++c) {                     // Gaussian elimination, partial pivoting
                int pv = c;
                for (int a = c + 1; a < n; ++a) if (fabs(M[a][c]) > fabs(M[pv][c])) pv = a;
                if (pv != c) for (int b = 0; b <= n; ++b) { const double tmp = M[c][b]; M[c][b] = M[pv][b]; M[pv][b] = tmp; }
                for (int a = c + 1; a < n; ++a) {
                    const double f = M[a][c] / M[c][c];
                    for (int b = c; b <= n; ++b) M[a][b] -= f * M[c][b];
                }
            }
            double x[6];
            for (int a = n - 1; a >= 0; --a) {
                double v = M[a][n];
                for (int b = a + 1; b < n; ++b) v -= M[a][b] * x[b];
                x[a] = v / M[a][a];
            }
            for (int a = 0; a < n; ++a) {
                double q = rint(x[a] * 65536.0);
                const double lim = col[a] == 5 ? 1073741824.0 : 524288.0;
                if (!(q == q)) q = 0.0;
                q = q < -lim ? -lim : (q > lim ? lim : q);
                coef[which * 30 + 6 * l + col[a]] = (int)q;
            }
        }
    }
}
