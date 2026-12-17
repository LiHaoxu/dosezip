// Strong predictor ("interp"), 64 x 64 tiles: the fast path for full frames (C % 4 == 0, R >= 32).
//
// Tile rows and columns start at multiples of 4, so inside a 4 x 4 micro-tile the level of every pixel and its
// neighbour offsets are compile-time constants (LV, ODY, ODX): no level branches, no offset tables. Coefficients
// live in constant memory. One thread owns one micro-tile.
// Encoder: every block walks L frames; the two frames before the run are re-quantized for their history.
// Decoder: one launch per position in the group of frames; the five passes run in shared memory over the tile plus the
// halo each pass needs (64 x 64 tile, region [-4, 68]), then W, its 3 x 3 box and the output are written once per pixel.
#define VS 72
#define VH 70
#define BS 72
#define BH 68
#define DS 76
#define DN 73
#define DO 4
__constant__ int c_cf[60];
__constant__ long long c_k1[10];

// clip((P * 256 + U - 2^20) >> 20, 0, 4095) with P = 4096 q + m (floor division), in 32 bits
__device__ __forceinline__ unsigned nhat(int Pq, unsigned U) {
    const int v = (Pq >> 12) - 1 + (int)(((((unsigned)Pq & 4095u) << 8) + U) >> 20);
    return (unsigned)(v < 0 ? 0 : (v > 4095 ? 4095 : v));
}
__device__ __forceinline__ unsigned zzenc(unsigned n, unsigned nh) { const int r = (int)n - (int)nh; return (unsigned)((r << 1) ^ (r >> 31)); }
__device__ __forceinline__ unsigned zzdec(unsigned zz, unsigned nh) { return nh + ((zz >> 1) ^ (0u - (zz & 1u))); }

__host__ __device__ constexpr int LV(int k, int j) {
    return ((k & 3) == 0 && (j & 3) == 0) ? 0 : (((k & 3) == 2 && (j & 3) == 2) ? 1 :
           ((((k & 3) == 0 && (j & 3) == 2) || ((k & 3) == 2 && (j & 3) == 0)) ? 2 : (((k & 1) && (j & 1)) ? 3 : 4)));
}
__host__ __device__ constexpr int ODY(int l, int q) {
    return (l == 1 || l == 3) ? (((q & 2) ? 1 : -1) * (l == 1 ? 2 : 1)) : (q < 2 ? ((q ? 1 : -1) * (l == 2 ? 2 : 1)) : 0);
}
__host__ __device__ constexpr int ODX(int l, int q) {
    return (l == 1 || l == 3) ? (((q & 1) ? 1 : -1) * (l == 1 ? 2 : 1)) : (q < 2 ? 0 : ((q == 3 ? 1 : -1) * (l == 2 ? 2 : 1)));
}
// P (Q12) = (sum c * feature + c1 * 4096) >> 16; SET 0 = inter, SET 1 = intra (s and constant only)
template <int SET, int L>
__device__ __forceinline__ int predq(unsigned s, unsigned p, unsigned b, unsigned t, unsigned b2) {
    long long S = c_k1[SET * 5 + L];
    if (L > 0) S += (long long)c_cf[SET * 30 + 6 * L] * (long long)(int)s;
    if (SET == 0) {
        S += (long long)c_cf[6 * L + 1] * (long long)(int)p;
        S += (long long)c_cf[6 * L + 2] * (long long)(int)b;
        if (L > 0) S += (long long)c_cf[6 * L + 3] * (long long)(int)t;
        S += (long long)c_cf[6 * L + 4] * (long long)(int)b2;
    }
    return (int)(S >> 16);
}

// ---------------- encoder
template <int SET, bool CHK, int K, int J>
__device__ __forceinline__ unsigned enc_px(const unsigned* wq, const unsigned* bq, unsigned nU, unsigned wp, unsigned bb,
                                           unsigned b2, int r, int c, int R, int C) {
    constexpr int L = LV(K, J);
    unsigned s = 0, t = 0;
    if (L > 0) {
        unsigned ss = 0, st = 0; int cnt = 0;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int dy = ODY(L, q), dx = ODX(L, q);
            if (!CHK || ((unsigned)(r + dy) < (unsigned)R && (unsigned)(c + dx) < (unsigned)C)) {
                ss += wq[(K + dy) * VS + J + dx];
                if (SET == 0) st += bq[(K + dy) * BS + J + dx];
                ++cnt;
            }
        }
        if (CHK) { s = divcnt(ss, cnt); t = divcnt(st, cnt); } else { s = ss >> 2; t = st >> 2; }
    }
    return zzenc(nU >> 20, nhat(predq<SET, L>(s, wp, bb, t, b2), nU & 0xFFFFFu));
}
template <int SET, bool CHK>
__device__ __forceinline__ void enc_tile(const unsigned* wq, const unsigned* bq, const unsigned (&nU)[16], const unsigned (&Wp)[16],
        const unsigned (&bo)[16], const unsigned (&B2)[16], bool ro2, int rt, int ct, int R, int C, unsigned short* __restrict__ zp) {
    unsigned zv[16];
#define EPX(K, J) zv[4 * K + J] = enc_px<SET, CHK, K, J>(wq, bq, nU[4 * K + J], Wp[4 * K + J], bo[4 * K + J], \
                                                    ro2 ? B2[4 * K + J] : bo[4 * K + J], rt + K, ct + J, R, C);
    EPX(0, 0) EPX(0, 1) EPX(0, 2) EPX(0, 3) EPX(1, 0) EPX(1, 1) EPX(1, 2) EPX(1, 3)
    EPX(2, 0) EPX(2, 1) EPX(2, 2) EPX(2, 3) EPX(3, 0) EPX(3, 1) EPX(3, 2) EPX(3, 3)
#undef EPX
    if (!CHK) {
        #pragma unroll
        for (int k = 0; k < 4; ++k)
            *reinterpret_cast<uint2*>(zp + (long long)k * C) = make_uint2(zv[4 * k] | (zv[4 * k + 1] << 16), zv[4 * k + 2] | (zv[4 * k + 3] << 16));
    } else {
        #pragma unroll
        for (int q = 0; q < 16; ++q)
            if (rt + (q >> 2) < R && ct + (q & 3) < C) zp[(long long)(q >> 2) * C + (q & 3)] = (unsigned short)zv[q];
    }
}
__device__ __forceinline__ void hrow(const unsigned* w, unsigned (&h)[4]) {
    const uint4 m = *reinterpret_cast<const uint4*>(w);
    const unsigned lf = w[-1], rg = w[4];
    h[0] = lf + m.x + m.y; h[1] = m.x + m.y + m.z; h[2] = m.y + m.z + m.w; h[3] = m.z + m.w + rg;
}

extern "C" __global__ void __launch_bounds__(256, MINB) interp_encode_tile(const unsigned short* __restrict__ x, const unsigned* __restrict__ T,
        unsigned short* __restrict__ z, long long A, int R, int C, int L, int G, unsigned seed) {
    __shared__ __align__(16) unsigned Wc[VH * VS];          // W of the frame, rows r0-3.., cols c0-3.. at column 1
    __shared__ __align__(16) unsigned Bs[BH * BS];          // box of the previous frame, rows r0-2.., cols c0-2.. at column 2
    const int mx = threadIdx.x & 15, my = threadIdx.x >> 4;
    const int r0 = blockIdx.y * 64, c0 = blockIdx.x * 64;
    const int rt = r0 + 4 * my, ct = c0 + 4 * mx;
    const long long a0 = (long long)blockIdx.z * L;
    const long long a1 = (a0 + L < A) ? a0 + L : A;
    const long long RC = (long long)R * C;
    const bool chk = !(rt >= 2 && rt + 4 < R && ct >= 2 && ct + 4 < C);
    unsigned* wq = Wc + (4 * my + 3) * VS + 4 * mx + 4;
    unsigned* bq = Bs + (4 * my + 2) * BS + 4 * mx + 4;
    unsigned Wp[16], B2[16], nU[16], bo[16];
    #pragma unroll
    for (int q = 0; q < 16; ++q) { Wp[q] = 0u; B2[q] = 0u; }
    for (long long a = (a0 >= 2 ? a0 - 2 : 0); a < a1; ++a) {
        const long long base = a * RC;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int rr = rt + k < R ? rt + k : R - 1;
            unsigned w0, w1, w2, w3;
            if (ct < C) {
                const long long i = base + (long long)rr * C + ct;
                const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x + i));
                const unsigned hh = lowbias32((unsigned)(i >> 32) ^ seed), lo = (unsigned)i;
#define LD1(J, XS, WJ) { const unsigned U = lowbias32((lo + J) ^ hh) >> 12; const unsigned n = (__ldg(&T[XS]) + U) >> 20; \
                         nU[4 * k + J] = (n << 20) | U; WJ = wval(n, U); }
                LD1(0, xv.x & 0xFFFFu, w0) LD1(1, xv.x >> 16, w1) LD1(2, xv.y & 0xFFFFu, w2) LD1(3, xv.y >> 16, w3)
#undef LD1
            } else {                                          // columns past the frame: copy of the last column
                const long long i = base + (long long)rr * C + C - 1;
                const unsigned U = dither20(seed, (unsigned long long)i);
                const unsigned n = (__ldg(&T[x[i]]) + U) >> 20;
                w0 = w1 = w2 = w3 = wval(n, U);
                nU[4 * k] = nU[4 * k + 1] = nU[4 * k + 2] = nU[4 * k + 3] = (n << 20) | U;
            }
            *reinterpret_cast<uint4*>(wq + k * VS) = make_uint4(w0, w1, w2, w3);
        }
        for (int e = threadIdx.x; e < 804; e += 256) {        // halo ring of width 3 (clamped coordinates)
            int yy, xx;
            if (e < 210) { yy = e / 70; xx = e - yy * 70 + 1; }
            else if (e < 420) { const int f = e - 210, q = f / 70; yy = 67 + q; xx = f - q * 70 + 1; }
            else if (e < 612) { const int f = e - 420, q = f / 3; yy = 3 + q; xx = 1 + f - 3 * q; }
            else { const int f = e - 612, q = f / 3; yy = 3 + q; xx = 68 + f - 3 * q; }
            const int rr = clampi(r0 - 3 + yy, 0, R - 1), cc = clampi(c0 - 4 + xx, 0, C - 1);
            const long long i = base + (long long)rr * C + cc;
            const unsigned U = dither20(seed, (unsigned long long)i);
            Wc[yy * VS + xx] = wval((__ldg(&T[x[i]]) + U) >> 20, U);
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint4 b4 = *reinterpret_cast<const uint4*>(bq + k * BS);
            bo[4 * k] = b4.x; bo[4 * k + 1] = b4.y; bo[4 * k + 2] = b4.z; bo[4 * k + 3] = b4.w;
        }
        if (a >= a0) {
            const int ro = role_of(a, G);
            unsigned short* zp = z + base + (long long)rt * C + ct;
            if (ro) { if (chk) enc_tile<0, true>(wq, bq, nU, Wp, bo, B2, ro == 2, rt, ct, R, C, zp);
                      else enc_tile<0, false>(wq, bq, nU, Wp, bo, B2, ro == 2, rt, ct, R, C, zp); }
            else    { if (chk) enc_tile<1, true>(wq, bq, nU, Wp, bo, B2, false, rt, ct, R, C, zp);
                      else enc_tile<1, false>(wq, bq, nU, Wp, bo, B2, false, rt, ct, R, C, zp); }
        }
        #pragma unroll
        for (int q = 0; q < 16; ++q) { Wp[q] = wval(nU[q] >> 20, nU[q] & 0xFFFFFu); B2[q] = bo[q]; }
        __syncthreads();
        if (a + 1 < a1) {                                     // box of this frame -> Bs (for the next frame)
            unsigned hA[4], hB[4], hC[4];
            hrow(wq - VS, hA); hrow(wq, hB);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                hrow(wq + (k + 1) * VS, hC);
                *reinterpret_cast<uint4*>(bq + k * BS) = make_uint4((hA[0] + hB[0] + hC[0]) / 9u, (hA[1] + hB[1] + hC[1]) / 9u,
                                                                    (hA[2] + hB[2] + hC[2]) / 9u, (hA[3] + hB[3] + hC[3]) / 9u);
                #pragma unroll
                for (int q = 0; q < 4; ++q) { hA[q] = hB[q]; hB[q] = hC[q]; }
            }
            for (int e = threadIdx.x; e < 528; e += 256) {    // ring of width 2
                int yb, xb;
                if (e < 136) { yb = e / 68; xb = 2 + e - yb * 68; }
                else if (e < 272) { const int f = e - 136, q = f / 68; yb = 66 + q; xb = 2 + f - q * 68; }
                else if (e < 400) { const int f = e - 272; yb = 2 + (f >> 1); xb = 2 + (f & 1); }
                else { const int f = e - 400; yb = 2 + (f >> 1); xb = 68 + (f & 1); }
                const unsigned* w = Wc + (yb + 1) * VS + xb;
                Bs[yb * BS + xb] = (w[-VS - 1] + w[-VS] + w[-VS + 1] + w[-1] + w[0] + w[1] + w[VS - 1] + w[VS] + w[VS + 1]) / 9u;
            }
        }
        __syncthreads();
    }
}

// ---------------- decoder
template <int SET, bool CHK, int L>
__device__ __forceinline__ void dec_pass(unsigned* Wc, const unsigned* Bp, const unsigned* __restrict__ Wprev,
        const unsigned* __restrict__ Bprev2, bool ro2, int r0, int c0, int R, int C, unsigned long long base,
        unsigned hb0, unsigned hh0, unsigned hh1) {
    constexpr int ST = L <= 2 ? 4 : 2;
    constexpr int NSUB = (L == 2 || L == 4) ? 2 : 1;
    constexpr int Y0a = L == 0 ? -4 : (L == 1 ? -2 : (L == 2 ? 0 : (L == 3 ? -1 : 0)));
    constexpr int X0a = L == 0 ? -4 : (L == 1 ? -2 : (L == 2 ? -2 : -1));
    constexpr int NYa = L == 0 ? 19 : (L == 1 ? 18 : (L == 2 ? 17 : (L == 3 ? 34 : 33)));
    constexpr int NXa = L == 0 ? 19 : (L == 1 ? 18 : (L == 2 ? 18 : (L == 3 ? 34 : 33)));
    constexpr int Y0b = L == 2 ? -2 : -1, X0b = 0;
    constexpr int NYb = L == 2 ? 18 : 33, NXb = L == 2 ? 17 : 33;
    constexpr int NA = NYa * NXa, NT = NA + (NSUB == 2 ? NYb * NXb : 0);
    for (int e = threadIdx.x; e < NT; e += 256) {
        int dyr, dxc;
        if (NSUB == 1 || e < NA) { const int iy = e / NXa; dyr = Y0a + ST * iy; dxc = X0a + ST * (e - iy * NXa); }
        else { const int f = e - NA, iy = f / NXb; dyr = Y0b + ST * iy; dxc = X0b + ST * (f - iy * NXb); }
        const int r = r0 + dyr, c = c0 + dxc;
        if (CHK && !((unsigned)r < (unsigned)R && (unsigned)c < (unsigned)C)) continue;
        const int si = (dyr + DO) * DS + dxc + DO;
        unsigned s = 0, t = 0;
        if (L > 0) {
            unsigned ss = 0, st = 0; int cnt = 0;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int dy = ODY(L, q), dx = ODX(L, q);
                if (!CHK || ((unsigned)(r + dy) < (unsigned)R && (unsigned)(c + dx) < (unsigned)C)) {
                    ss += Wc[si + dy * DS + dx];
                    if (SET == 0) st += Bp[si + dy * DS + dx];
                    ++cnt;
                }
            }
            if (CHK) { s = divcnt(ss, cnt); t = divcnt(st, cnt); } else { s = ss >> 2; t = st >> 2; }
        }
        const int px = r * C + c;
        unsigned p = 0, b = 0, b2 = 0;
        if (SET == 0) { p = __ldg(&Wprev[px]); b = Bp[si]; b2 = ro2 ? __ldg(&Bprev2[px]) : b; }
        const int Pq = predq<SET, L>(s, p, b, t, b2);
        const unsigned long long i = base + (unsigned)px;
        const unsigned U = lowbias32((unsigned)i ^ ((unsigned)(i >> 32) == hb0 ? hh0 : hh1)) >> 12;
        const unsigned n = zzdec(Wc[si], nhat(Pq, U));
        Wc[si] = wval(n, U);
    }
}
__device__ __forceinline__ unsigned n_of(unsigned W, unsigned U) { return (W - (((3u << 19) - U) >> 8)) >> 12; }

#define DEC_ALL(S, K) dec_pass<S, K, 0>(Wc, Bp, Wprev, Bprev2, ro2, r0, c0, R, C, base, hb0, hh0, hh1); __syncthreads(); \
                      dec_pass<S, K, 1>(Wc, Bp, Wprev, Bprev2, ro2, r0, c0, R, C, base, hb0, hh0, hh1); __syncthreads(); \
                      dec_pass<S, K, 2>(Wc, Bp, Wprev, Bprev2, ro2, r0, c0, R, C, base, hb0, hh0, hh1); __syncthreads(); \
                      dec_pass<S, K, 3>(Wc, Bp, Wprev, Bprev2, ro2, r0, c0, R, C, base, hb0, hh0, hh1); __syncthreads(); \
                      dec_pass<S, K, 4>(Wc, Bp, Wprev, Bprev2, ro2, r0, c0, R, C, base, hb0, hh0, hh1); __syncthreads();

extern "C" __global__ void __launch_bounds__(256, DMINB) interp_decode_tile(const unsigned short* __restrict__ z, float* __restrict__ xh,
        unsigned* __restrict__ Wring, unsigned* __restrict__ Bring, long long A, int R, int C, int G, int j, unsigned seed,
        float g, float p, float r_, float k) {
    __shared__ __align__(16) unsigned Wc[DN * DS];           // region rows/cols [-4, 68] around the tile: z, then W
    __shared__ __align__(16) unsigned Bp[DN * DS];           // B(prev) on the same region
    const long long gi = blockIdx.z;
    const long long a = (G > 0 ? gi * G : 0) + j;
    if (a >= A) return;
    const int r0 = blockIdx.y * 64, c0 = blockIdx.x * 64;
    const long long RC = (long long)R * C;
    const int ro = role_of(a, G);
    const bool ro2 = ro == 2;
    unsigned* Wcur = Wring + (gi * 2 + (j & 1)) * RC;
    const unsigned* Wprev = Wring + (gi * 2 + ((j + 1) & 1)) * RC;
    unsigned* Bcur = Bring + (gi * 3 + (j % 3)) * RC;
    const unsigned* Bprev = Bring + (gi * 3 + ((j + 2) % 3)) * RC;
    const unsigned* Bprev2 = ro2 ? Bring + (gi * 3 + ((j + 1) % 3)) * RC : Bprev;
    const unsigned long long base = (unsigned long long)(a * RC);
    const unsigned hb0 = (unsigned)(base >> 32);
    const unsigned hh0 = lowbias32(hb0 ^ seed), hh1 = lowbias32((hb0 + 1u) ^ seed);
    for (int e = threadIdx.x; e < DN * DN; e += 256) {
        const int yy = e / DN, xx = e - yy * DN;
        const int px = clampi(r0 - DO + yy, 0, R - 1) * C + clampi(c0 - DO + xx, 0, C - 1);
        Wc[yy * DS + xx] = z[base + px];
        if (ro) Bp[yy * DS + xx] = __ldg(&Bprev[px]);
    }
    __syncthreads();
    const bool inner = r0 >= DO && r0 + 69 <= R && c0 >= DO && c0 + 69 <= C;
    if (ro) { if (inner) { DEC_ALL(0, false) } else { DEC_ALL(0, true) } }
    else    { if (inner) { DEC_ALL(1, false) } else { DEC_ALL(1, true) } }
    // own 4 x 4 micro-tile: W, box, dequantized value
    const int mx = threadIdx.x & 15, my = threadIdx.x >> 4;
    const int rt = r0 + 4 * my, ct = c0 + 4 * mx;
    const float kk48 = __fdiv_rn(__fmul_rn(k, k), 48.0f);
    const float rg = __fdiv_rn(r_, g);
    const unsigned* w = Wc + (4 * my + DO) * DS + 4 * mx + DO;
    if (rt >= 1 && rt + 4 < R && ct >= 1 && ct + 4 < C) {
        unsigned hA[4], hB[4], hC[4];
        hrow(w - DS, hA); hrow(w, hB);
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            hrow(w + (kk + 1) * DS, hC);
            const uint4 wv = *reinterpret_cast<const uint4*>(w + kk * DS);
            const int px = (rt + kk) * C + ct;
            *reinterpret_cast<uint4*>(Wcur + px) = wv;
            *reinterpret_cast<uint4*>(Bcur + px) = make_uint4((hA[0] + hB[0] + hC[0]) / 9u, (hA[1] + hB[1] + hC[1]) / 9u,
                                                              (hA[2] + hB[2] + hC[2]) / 9u, (hA[3] + hB[3] + hC[3]) / 9u);
            const unsigned long long i = base + (unsigned)px;
            const unsigned hh = (unsigned)(i >> 32) == hb0 ? hh0 : hh1, lo = (unsigned)i;
            const unsigned U0 = lowbias32(lo ^ hh) >> 12, U1 = lowbias32((lo + 1u) ^ hh) >> 12;
            const unsigned U2 = lowbias32((lo + 2u) ^ hh) >> 12, U3 = lowbias32((lo + 3u) ^ hh) >> 12;
            *reinterpret_cast<float4*>(xh + i) = make_float4(dq(n_of(wv.x, U0), U0, g, p, k, kk48, rg), dq(n_of(wv.y, U1), U1, g, p, k, kk48, rg),
                                                             dq(n_of(wv.z, U2), U2, g, p, k, kk48, rg), dq(n_of(wv.w, U3), U3, g, p, k, kk48, rg));
            #pragma unroll
            for (int q = 0; q < 4; ++q) { hA[q] = hB[q]; hB[q] = hC[q]; }
        }
    } else {
        for (int q = 0; q < 16; ++q) {
            const int r = rt + (q >> 2), c = ct + (q & 3);
            if (r >= R || c >= C) continue;
            unsigned sum = 0;
            #pragma unroll
            for (int dy = -1; dy <= 1; ++dy)
                #pragma unroll
                for (int dx = -1; dx <= 1; ++dx)
                    sum += Wc[(clampi(r + dy, 0, R - 1) - r0 + DO) * DS + clampi(c + dx, 0, C - 1) - c0 + DO];
            const int px = r * C + c;
            const unsigned W = Wc[(r - r0 + DO) * DS + c - c0 + DO];
            Wcur[px] = W;
            Bcur[px] = sum / 9u;
            const unsigned long long i = base + (unsigned)px;
            const unsigned U = lowbias32((unsigned)i ^ ((unsigned)(i >> 32) == hb0 ? hh0 : hh1)) >> 12;
            xh[i] = dq(n_of(W, U), U, g, p, k, kk48, rg);
        }
    }
}
