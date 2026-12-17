// Strong predictor ("interp"), kernels for any frame shape: thin frames (R < 32) and C % 4 != 0.
// Same stream as interp_tile.cu. Build options: TCOL x (NG * RPT) = tile, MINB = blocks per SM.
#define WONE (1u << 12)
#define ETR (NG * RPT)
#define EVW (TCOL + 6)
#define EVH (ETR + 6)
#define EBW (TCOL + 4)
#define EBH (ETR + 4)
#define DW (TCOL + 14)
#define DHH (ETR + 14)

__device__ __forceinline__ int level_of(int r, int c) {
    int r4 = r & 3, c4 = c & 3;
    if (r4 == 0 && c4 == 0) return 0;
    if (r4 == 2 && c4 == 2) return 1;
    if ((r4 == 0 && c4 == 2) || (r4 == 2 && c4 == 0)) return 2;
    if ((r & 1) && (c & 1)) return 3;
    return 4;
}
__device__ __forceinline__ long long clampnh(long long v) { return v < 0 ? 0 : (v > 4095 ? 4095 : v); }
__device__ __forceinline__ long long dot6(const int* cf, unsigned s, unsigned p, unsigned b, unsigned t, unsigned b2) {
    long long P = (long long)cf[0] * s + (long long)cf[1] * p + (long long)cf[2] * b + (long long)cf[3] * t
                + (long long)cf[4] * b2 + (long long)cf[5] * (long long)WONE;
    return P >> 16;
}

extern "C" __global__ void __launch_bounds__(256, MINB) interp_encode_any(const unsigned short* __restrict__ x, const unsigned* __restrict__ T,
        unsigned short* __restrict__ z, const int* __restrict__ coef_g, long long A, int R, int C, int L, int G, unsigned seed) {
    __shared__ unsigned Wc[EVH * EVW];
    __shared__ unsigned Bs[2][EBH * EBW];
    __shared__ int coef[60];
    if (threadIdx.x < 60) coef[threadIdx.x] = coef_g[threadIdx.x];
    const int tx = threadIdx.x % TCOL, tg = threadIdx.x / TCOL;
    const int r0 = blockIdx.y * ETR, c0 = blockIdx.x * TCOL;
    const long long a0 = (long long)blockIdx.z * L;
    const long long a1 = (a0 + L < A) ? a0 + L : A;
    const long long RC = (long long)R * C;
    const int c = c0 + tx, cc0 = c < C ? c : C - 1;
    unsigned n_r[RPT], U_r[RPT], Wp_r[RPT], B2_r[RPT];
    #pragma unroll
    for (int k = 0; k < RPT; ++k) { Wp_r[k] = 0u; B2_r[k] = 0u; }
    int bc = 0;
    for (long long a = a0 - 2; a < a1; ++a) {
        if (a < 0) continue;
        const long long base = a * RC;
        #pragma unroll
        for (int k = 0; k < RPT; ++k) {
            int ty = tg * RPT + k, r = r0 + ty;
            long long i = base + (long long)(r < R ? r : R - 1) * C + cc0;
            unsigned U = dither20(seed, (unsigned long long)i);
            unsigned n = (__ldg(&T[x[i]]) + U) >> 20;
            n_r[k] = n; U_r[k] = U;
            Wc[(ty + 3) * EVW + tx + 3] = wval(n, U);
        }
        for (int e = threadIdx.x; e < EVH * EVW; e += 256) {
            int yy = e / EVW, xx = e - yy * EVW;
            if (yy >= 3 && yy < 3 + ETR && xx >= 3 && xx < 3 + TCOL) continue;
            int rr = clampi(r0 - 3 + yy, 0, R - 1), cc = clampi(c0 - 3 + xx, 0, C - 1);
            long long i = base + (long long)rr * C + cc;
            unsigned U = dither20(seed, (unsigned long long)i);
            Wc[e] = wval((__ldg(&T[x[i]]) + U) >> 20, U);
        }
        __syncthreads();
        for (int e = threadIdx.x; e < EBH * EBW; e += 256) {
            int by = e / EBW, bx = e - by * EBW;
            const unsigned* w = Wc + (by + 1) * EVW + bx + 1;
            Bs[bc][e] = (w[-EVW - 1] + w[-EVW] + w[-EVW + 1] + w[-1] + w[0] + w[1] + w[EVW - 1] + w[EVW] + w[EVW + 1]) / 9u;
        }
        const unsigned* Bp = Bs[bc ^ 1];
        if (a >= a0 && c < C) {
            const int ro = role_of(a, G);
            const int* cfs = coef + (ro ? 0 : 30);
            #pragma unroll
            for (int k = 0; k < RPT; ++k) {
                int ty = tg * RPT + k, r = r0 + ty;
                if (r >= R) break;
                int l = level_of(r, c);
                int vi = (ty + 3) * EVW + tx + 3, bi = (ty + 2) * EBW + tx + 2;
                unsigned s = 0, t = 0;
                if (l > 0) {
                    unsigned ss = 0, st = 0; int cnt = 0;
                    if (r >= 2 && r < R - 2 && c >= 2 && c < C - 2) {
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) { int dy, dx; offset_of(l, q, dy, dx); ss += Wc[vi + dy * EVW + dx]; st += Bp[bi + dy * EBW + dx]; }
                        cnt = 4;
                    } else {
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            int dy, dx; offset_of(l, q, dy, dx);
                            int rr = r + dy, cq = c + dx;
                            if (rr >= 0 && rr < R && cq >= 0 && cq < C) { ss += Wc[vi + dy * EVW + dx]; st += Bp[bi + dy * EBW + dx]; ++cnt; }
                        }
                    }
                    s = divcnt(ss, cnt); t = divcnt(st, cnt);
                }
                long long P;
                if (ro) { unsigned bb = Bp[bi]; P = dot6(cfs + 6 * l, s, Wp_r[k], bb, t, ro == 2 ? B2_r[k] : bb); }
                else P = dot6(cfs + 6 * l, s, 0u, 0u, 0u, 0u);
                long long nh = clampnh((P * 256 + (long long)U_r[k] - (long long)ONE) >> 20);
                long long rr = (long long)n_r[k] - nh;
                z[base + (long long)r * C + c] = (unsigned short)(rr >= 0 ? 2 * rr : -2 * rr - 1);
            }
        }
        #pragma unroll
        for (int k = 0; k < RPT; ++k) {
            int ty = tg * RPT + k;
            Wp_r[k] = Wc[(ty + 3) * EVW + tx + 3];
            B2_r[k] = Bp[(ty + 2) * EBW + tx + 2];
        }
        __syncthreads();
        bc ^= 1;
    }
}

extern "C" __global__ void __launch_bounds__(256) interp_decode_any(const unsigned short* __restrict__ z, float* __restrict__ xh,
        unsigned* __restrict__ Wring, unsigned* __restrict__ Bring, const int* __restrict__ coef_g,
        long long A, int R, int C, int G, int j, unsigned seed, float g, float p, float r_, float k) {
    __shared__ unsigned Wc[DHH * DW];
    __shared__ int coef[60];
    if (threadIdx.x < 60) coef[threadIdx.x] = coef_g[threadIdx.x];
    const long long gi = blockIdx.z;
    const long long a = (G > 0 ? gi * G : 0) + j;
    if (a >= A) return;
    const int tx = threadIdx.x % TCOL, tg = threadIdx.x / TCOL;
    const int r0 = blockIdx.y * ETR, c0 = blockIdx.x * TCOL;
    const long long RC = (long long)R * C;
    const int ro = role_of(a, G);
    unsigned* Wcur = Wring + (gi * 2 + (j & 1)) * RC;
    const unsigned* Wprev = Wring + (gi * 2 + ((j + 1) & 1)) * RC;
    unsigned* Bcur = Bring + (gi * 3 + (j % 3)) * RC;
    const unsigned* Bprev = Bring + (gi * 3 + ((j + 2) % 3)) * RC;
    const unsigned* Bprev2 = ro == 2 ? Bring + (gi * 3 + ((j + 1) % 3)) * RC : Bprev;
    const float kk48 = __fdiv_rn(__fmul_rn(k, k), 48.0f);
    const float rg = __fdiv_rn(r_, g);
    __syncthreads();
    const int* cfs = coef + (ro ? 0 : 30);
    const long long base = a * RC;
    #pragma unroll 1
    for (int l = 0; l < 5; ++l) {
        const int h = l == 0 ? 7 : (l == 1 ? 5 : (l == 2 ? 3 : (l == 3 ? 2 : 1)));
        const int st = l <= 2 ? 4 : 2;
        const int ya = max(r0 - h, 0), yb = min(r0 + ETR + h, R), xa = max(c0 - h, 0), xb = min(c0 + TCOL + h, C);
        const int nsub = (l == 2 || l == 4) ? 2 : 1;
        const int* cf = cfs + 6 * l;
        #pragma unroll 1
        for (int q = 0; q < nsub; ++q) {
            int sy, sx;
            if (l == 0) { sy = 0; sx = 0; } else if (l == 1) { sy = 2; sx = 2; } else if (l == 3) { sy = 1; sx = 1; }
            else if (l == 2) { sy = q ? 2 : 0; sx = q ? 0 : 2; } else { sy = q ? 1 : 0; sx = q ? 0 : 1; }
            const int y0 = ya + ((sy - ya) % st + st) % st, x0 = xa + ((sx - xa) % st + st) % st;
            for (int r = y0 + tg * st; r < yb; r += NG * st) {
                for (int c = x0 + tx * st; c < xb; c += TCOL * st) {
                    const int si = (r - r0 + 7) * DW + c - c0 + 7;
                    const long long px = (long long)r * C + c;
                    unsigned s = 0, t = 0;
                    if (l > 0) {
                        unsigned ss = 0, sb = 0; int cnt = 0;
                        #pragma unroll
                        for (int qq = 0; qq < 4; ++qq) {
                            int dy, dx; offset_of(l, qq, dy, dx);
                            int rr = r + dy, cq = c + dx;
                            if (rr >= 0 && rr < R && cq >= 0 && cq < C) {
                                ss += Wc[si + dy * DW + dx];
                                if (ro) sb += __ldg(&Bprev[px + (long long)dy * C + dx]);
                                ++cnt;
                            }
                        }
                        s = divcnt(ss, cnt); t = divcnt(sb, cnt);
                    }
                    long long P;
                    if (ro) { unsigned bb = __ldg(&Bprev[px]); P = dot6(cf, s, __ldg(&Wprev[px]), bb, t, __ldg(&Bprev2[px])); }
                    else P = dot6(cf, s, 0u, 0u, 0u, 0u);
                    const long long i = base + px;
                    const unsigned U = dither20(seed, (unsigned long long)i);
                    const long long nh = clampnh((P * 256 + (long long)U - (long long)ONE) >> 20);
                    const unsigned zz = z[i];
                    const long long res = (zz & 1u) ? -(long long)((zz + 1u) >> 1) : (long long)(zz >> 1);
                    const unsigned n = (unsigned)(res + nh);
                    const unsigned W = wval(n, U);
                    Wc[si] = W;
                    if (r >= r0 && r < r0 + ETR && c >= c0 && c < c0 + TCOL) {
                        Wcur[px] = W;
                        float u = __fadd_rn(__fdiv_rn((float)U, 1048576.0f), -0.5f);
                        float y = __fmul_rn(__fadd_rn((float)n, -u), k);
                        float hh = __fmul_rn(y, 0.5f);
                        float qv = __fadd_rn(__fmul_rn(hh, hh), -kk48);
                        xh[i] = __fadd_rn(__fadd_rn(p, __fmul_rn(g, qv)), -rg);
                    }
                }
            }
        }
        __syncthreads();
    }
    const int c = c0 + tx;
    if (c < C) {
        for (int ty = tg; ty < ETR; ty += NG) {
            int r = r0 + ty;
            if (r >= R) break;
            unsigned sum = 0;
            #pragma unroll
            for (int dy = -1; dy <= 1; ++dy)
                #pragma unroll
                for (int dx = -1; dx <= 1; ++dx) {
                    int rr = clampi(r + dy, 0, R - 1), cq = clampi(c + dx, 0, C - 1);
                    sum += Wc[(rr - r0 + 7) * DW + cq - c0 + 7];
                }
            Bcur[(long long)r * C + c] = sum / 9u;
        }
    }
}
