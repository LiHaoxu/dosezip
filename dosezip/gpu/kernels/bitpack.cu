// Bit-plane packing in groups of 16 values (format: docs/format.md).
#define G 16
#define CG 512

__device__ __forceinline__ void load_group(const unsigned short* __restrict__ z, long long n, long long g, unsigned v[8]) {
    long long s = g * G;
    if (s + G <= n) {
        const uint4* q = reinterpret_cast<const uint4*>(z + s);
        uint4 a = q[0], b = q[1];
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    } else {
#pragma unroll
        for (int j = 0; j < 8; j++) {
            unsigned lo = (s + 2 * j < n) ? z[s + 2 * j] : 0u;
            unsigned hi = (s + 2 * j + 1 < n) ? z[s + 2 * j + 1] : 0u;
            v[j] = lo | (hi << 16);
        }
    }
}

__device__ __forceinline__ unsigned planes_of(const unsigned v[8]) {
    unsigned o = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) o |= v[j];
    o = (o & 0xFFFFu) | (o >> 16);
    unsigned w = 32 - __clz(o);
    return w >= 15 ? 16u : w;
}

// exclusive scan of p over the thread block (CG threads); returns the exclusive prefix, *total = sum
__device__ __forceinline__ unsigned block_scan(unsigned p, unsigned* ws, unsigned* total) {
    unsigned lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    unsigned x = p;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { unsigned y = __shfl_up_sync(FULL, x, o); if (lane >= o) x += y; }
    if (lane == 31) ws[wid] = x;
    __syncthreads();
    if (wid == 0) {
        unsigned t = lane < CG / 32 ? ws[lane] : 0u;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { unsigned y = __shfl_up_sync(FULL, t, o); if (lane >= o) t += y; }
        if (lane < CG / 32) ws[lane] = t;
    }
    __syncthreads();
    *total = ws[CG / 32 - 1];
    return x - p + (wid ? ws[wid - 1] : 0u);
}

extern "C" __global__ void __launch_bounds__(CG) bitpack_count(const unsigned short* __restrict__ z, long long n, long long ng,
                                                          unsigned char* __restrict__ nibs, unsigned* __restrict__ cplanes) {
    __shared__ unsigned ws[CG / 32];
    long long g = (long long)blockIdx.x * CG + threadIdx.x;
    unsigned p = 0;
    if (g < ng) { unsigned v[8]; load_group(z, n, g, v); p = planes_of(v); }
    unsigned nb = p >= 15 ? 15u : p;
    unsigned nb1 = __shfl_down_sync(FULL, nb, 1);
    if (g < ng && !(threadIdx.x & 1)) nibs[g >> 1] = (unsigned char)(nb | (nb1 << 4));
    unsigned s = p;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(FULL, s, o);
    if ((threadIdx.x & 31) == 0) ws[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        unsigned t = threadIdx.x < CG / 32 ? ws[threadIdx.x] : 0u;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) t += __shfl_down_sync(FULL, t, o);
        if (threadIdx.x == 0) cplanes[blockIdx.x] = t;
    }
}

extern "C" __global__ void __launch_bounds__(CG) bitpack_pack(const unsigned short* __restrict__ z, long long n, long long ng,
                                                         const unsigned long long* __restrict__ coff, unsigned short* __restrict__ out) {
    __shared__ unsigned ws[CG / 32];
    __shared__ unsigned short sm[CG * G];
    long long g = (long long)blockIdx.x * CG + threadIdx.x;
    unsigned v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    unsigned p = 0;
    if (g < ng) { load_group(z, n, g, v); p = planes_of(v); }
    unsigned total;
    unsigned ex = block_scan(p, ws, &total);
    for (unsigned b = 0; b < p; b++) {
        unsigned w = 0;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            w |= ((v[j] >> b) & 1u) << (2 * j);
            w |= ((v[j] >> (16 + b)) & 1u) << (2 * j + 1);
        }
        sm[ex + b] = (unsigned short)w;
    }
    __syncthreads();
    unsigned short* dst = out + coff[blockIdx.x];
    for (unsigned i = threadIdx.x; i < total; i += CG) dst[i] = sm[i];
}

extern "C" __global__ void __launch_bounds__(CG) bitpack_unpack(const unsigned short* __restrict__ payload, const unsigned long long* __restrict__ coff,
                                                           const unsigned char* __restrict__ nibs, long long n, long long ng,
                                                           unsigned short* __restrict__ z) {
    __shared__ unsigned ws[CG / 32];
    __shared__ unsigned short sm[CG * G];
    long long g = (long long)blockIdx.x * CG + threadIdx.x;
    unsigned p = 0;
    if (g < ng) { unsigned nb = (nibs[g >> 1] >> ((g & 1) * 4)) & 15u; p = nb == 15 ? 16u : nb; }
    unsigned total;
    unsigned ex = block_scan(p, ws, &total);
    const unsigned short* src = payload + coff[blockIdx.x];
    for (unsigned i = threadIdx.x; i < total; i += CG) sm[i] = src[i];
    __syncthreads();
    if (g >= ng) return;
    unsigned v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (unsigned b = 0; b < p; b++) {
        unsigned w = sm[ex + b];
#pragma unroll
        for (int j = 0; j < 8; j++)
            v[j] |= (((w >> (2 * j)) & 1u) << b) | (((w >> (2 * j + 1)) & 1u) << (16 + b));
    }
    long long s = g * G;
    if (s + G <= n) {
        uint4* q = reinterpret_cast<uint4*>(z + s);
        q[0] = make_uint4(v[0], v[1], v[2], v[3]);
        q[1] = make_uint4(v[4], v[5], v[6], v[7]);
    } else {
        for (int j = 0; j < 8; j++) {
            if (s + 2 * j < n) z[s + 2 * j] = (unsigned short)(v[j] & 0xFFFFu);
            if (s + 2 * j + 1 < n) z[s + 2 * j + 1] = (unsigned short)(v[j] >> 16);
        }
    }
}
