// Size estimation for the method selector: histograms of sampled stream windows.
// one thread block per part of 32768 symbols (blockIdx.x = window * subs + sub): histogram of min(z,255) -> H, bitpack
// plane count -> PL. gap (npx > 0): XOR 0xFFFF where the pixel is a gap (counting pipeline, applied on the fly).
extern "C" __global__ void sample_hist(const unsigned short* __restrict__ z, const unsigned char* __restrict__ gap, long long npx,
        const long long* __restrict__ wstarts, int subs, long long n, unsigned* __restrict__ H, unsigned* __restrict__ PL, int med) {
    __shared__ unsigned h[8][257];
    __shared__ unsigned red[8];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    for (int s = threadIdx.x; s < 8 * 257; s += 256) (&h[0][0])[s] = 0u;
    __syncthreads();
    const long long s0 = wstarts[blockIdx.x / subs] + (long long)(blockIdx.x % subs) * 32768;
    unsigned planes = 0;
    for (int gq = threadIdx.x; gq < 2048; gq += 256) {
        const long long g0 = s0 + 16LL * gq;
        unsigned v[16];
        if (g0 + 16 <= n) {
            const uint4 a = *reinterpret_cast<const uint4*>(z + g0), b = *reinterpret_cast<const uint4*>(z + g0 + 8);
            const unsigned u[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            #pragma unroll
            for (int j = 0; j < 8; ++j) { v[2 * j] = u[j] & 0xFFFFu; v[2 * j + 1] = u[j] >> 16; }
        } else {
            #pragma unroll
            for (int j = 0; j < 16; ++j) v[j] = g0 + j < n ? z[g0 + j] : 0u;
        }
        if (npx) {
            long long p = g0 % npx;
            #pragma unroll
            for (int j = 0; j < 16; ++j) { if (g0 + j < n && gap[p]) v[j] ^= 0xFFFFu; if (++p == npx) p = 0; }
        }
        if (med >= 0) {                                        // offset variants: zigzag(int16(v - med))
            #pragma unroll
            for (int j = 0; j < 16; ++j) { const short d = (short)(unsigned short)(v[j] - (unsigned)med); v[j] = (unsigned short)((d << 1) ^ (d >> 15)); }
        }
        unsigned o = 0;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            o |= v[j];
            const unsigned bn = v[j] < 255u ? v[j] : 255u;
            const unsigned peers = __match_any_sync(FULL, bn);
            if (lane == __ffs(peers) - 1) h[w][bn] += __popc(peers);
        }
        const unsigned wd = o ? 32u - __clz(o) : 0u;
        planes += wd >= 15u ? 16u : wd;
    }
    for (int d = 16; d > 0; d >>= 1) planes += __shfl_xor_sync(FULL, planes, d);
    if (lane == 0) red[w] = planes;
    __syncthreads();
    for (int s = threadIdx.x; s < 256; s += 256) {
        unsigned t = 0;
        for (int q = 0; q < 8; ++q) t += h[q][s];
        H[(long long)blockIdx.x * 256 + s] = t;
    }
    if (threadIdx.x == 0) { unsigned t = 0; for (int q = 0; q < 8; ++q) t += red[q]; PL[blockIdx.x] = t; }
}

// all frames of npick pixels P: the sample for the rate-ordered methods
extern "C" __global__ void sample_gather(const unsigned short* __restrict__ x, const long long* __restrict__ P, long long npx,
        int npick, long long A, unsigned short* __restrict__ out) {
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= A * npick) return;
    const long long a = e / npick;
    out[e] = x[a * npx + P[e - a * npick]];
}
