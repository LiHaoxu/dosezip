// Interleaved rANS, 32 lanes per block (one warp), 12-bit tables, 16-bit words (format: docs/format.md).
#define LB 32768u

// table choice, one block of 256 threads per stream block: one histogram copy per lane (row stride 257 words, so equal
// symbols of different lanes sit in different banks), then the cost of all tables, 8 warps in parallel.
// z must be 16-byte aligned; sums fit 32 bits (checked on the host: block size * largest cost < 2^32).
extern "C" __global__ void __launch_bounds__(256) rans_select(const unsigned short* __restrict__ z, long long n, int B,
                                       const unsigned int* __restrict__ cost, int nt, unsigned char* __restrict__ tid) {
    __shared__ unsigned int hist[32 * 257];
    __shared__ unsigned int hs[256];
    __shared__ unsigned int tc[64];
    const int tx = threadIdx.x, w = tx >> 5, lane = tx & 31;
    for (int s = tx; s < 32 * 257; s += 256) hist[s] = 0u;
    __syncthreads();
    unsigned int* h = hist + lane * 257;
    const long long base = (long long)blockIdx.x * B;
    for (int j = tx * 8; j < B; j += 256 * 8) {
        const long long i = base + j;
        unsigned int v[4];
        if (i + 8 <= n) {
            const uint4 q = *reinterpret_cast<const uint4*>(z + i);
            v[0] = q.x; v[1] = q.y; v[2] = q.z; v[3] = q.w;
        } else {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                unsigned int lo = (i + 2 * e < n) ? (unsigned int)z[i + 2 * e] : 0u;
                unsigned int hi = (i + 2 * e + 1 < n) ? (unsigned int)z[i + 2 * e + 1] : 0u;
                v[e] = lo | (hi << 16);
            }
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            unsigned int a = v[e] & 0xFFFFu, b = v[e] >> 16;
            atomicAdd(&h[a < 255u ? a : 255u], 1u);
            atomicAdd(&h[b < 255u ? b : 255u], 1u);
        }
    }
    __syncthreads();
    {
        unsigned int a = 0u;
#pragma unroll 8
        for (int c = 0; c < 32; ++c) a += hist[c * 257 + tx];
        hs[tx] = a;
    }
    __syncthreads();
    unsigned int hv[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) hv[q] = hs[lane + 32 * q];
    for (int t = w; t < nt; t += 8) {
        unsigned int c = 0u;
#pragma unroll
        for (int q = 0; q < 8; ++q) c += hv[q] * __ldg(&cost[t * 256 + lane + 32 * q]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) c += __shfl_xor_sync(FULL, c, o);
        if (lane == 0) tc[t] = c;
    }
    __syncthreads();
    if (tx == 0) {
        unsigned long long bc = tc[0];
        int bt = 0;
        for (int q = 1; q < nt; ++q) if (tc[q] < bc) { bc = tc[q]; bt = q; }
        if (bc + 1024ull * 256ull >= (unsigned long long)B * 16ull * 256ull) bt = 255;
        tid[blockIdx.x] = (unsigned char)bt;
    }
}

__device__ __forceinline__ void emit(bool e, unsigned int& x, int& ptr, unsigned short* W, int lane) {
    unsigned int m = __ballot_sync(FULL, e);
    if (m) {
        int rank = __popc(m & ((1u << lane) - 1u));
        ptr -= __popc(m);
        if (e) {
            if (ptr + rank >= 0) W[ptr + rank] = (unsigned short)(x & 0xFFFFu);
            x >>= 16;
        }
    }
}

// one warp per block; fc = freq | cum << 16
extern "C" __global__ void rans_encode(const unsigned short* __restrict__ z, long long n, int S, long long nb,
                                       const unsigned char* __restrict__ tid, const unsigned int* __restrict__ fc,
                                       const unsigned int* __restrict__ rcp, const unsigned char* __restrict__ rsh,
                                       unsigned short* __restrict__ scratch, int cap, unsigned int* __restrict__ nwords,
                                       unsigned int* __restrict__ states, unsigned int* __restrict__ flags) {
    const int lane = threadIdx.x & 31;
    const long long b = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (b >= nb) return;
    const int t = tid[b];
    if (t == 255) {
        states[b * 32 + lane] = 0u;
        if (lane == 0) nwords[b] = (unsigned int)(S * 32);
        return;
    }
    const unsigned int* F = fc + t * 256;
    const unsigned int* R = rcp + t * 256;
    const unsigned char* SH = rsh + t * 256;
    const unsigned int fesc = __ldg(&F[255]);
    unsigned short* W = scratch + b * (long long)cap;
    int ptr = cap;
    unsigned int x = LB;
    long long i = b * (long long)S * 32 + (long long)(S - 1) * 32 + lane;
    unsigned int vn = i < n ? (unsigned int)z[i] : 0u;
    for (int st = S - 1; st >= 0; --st) {
        unsigned int v = vn;
        i -= 32;
        if (st > 0) vn = i < n ? (unsigned int)z[i] : 0u;
        unsigned int s = v < 255u ? v : 255u;
        unsigned int fcs = __ldg(&F[s]);
        const bool esc = (s == 255u) || ((fcs & 0xFFFFu) == 0u);
        if (__any_sync(FULL, esc)) {
            emit(esc && x >= (16u << 19), x, ptr, W, lane);
            if (esc) x = ((x >> 4) << 12) + (x & 15u) + ((v & 255u) << 4);
            emit(esc && x >= (16u << 19), x, ptr, W, lane);
            if (esc) x = ((x >> 4) << 12) + (x & 15u) + ((v >> 8) << 4);
        }
        if (esc) { s = 255u; fcs = fesc; }
        const unsigned int f = fcs & 0xFFFFu, c = fcs >> 16;
        emit(x >= (f << 19), x, ptr, W, lane);
        const unsigned int q = (f == 1u) ? x : (__umulhi(x, __ldg(&R[s])) >> __ldg(&SH[s]));
        x = (q << 12) + (x - q * f) + c;
    }
    states[b * 32 + lane] = x;
    if (lane == 0) {
        nwords[b] = (unsigned int)(cap - ptr);
        if (ptr < 0) atomicAdd(&flags[0], 1u);
    }
}

// compaction: one thread block per stream block
extern "C" __global__ void rans_gather(const unsigned short* __restrict__ scratch, int cap,
                                       const unsigned int* __restrict__ nwords, const unsigned long long* __restrict__ off,
                                       const unsigned char* __restrict__ tid, const unsigned short* __restrict__ z,
                                       long long n, int B, unsigned short* __restrict__ out) {
    const long long b = blockIdx.x;
    const unsigned long long o = off[b];
    if (tid[b] == 255) {
        for (int j = threadIdx.x; j < B; j += blockDim.x) {
            long long i = b * (long long)B + j;
            out[o + j] = i < n ? z[i] : (unsigned short)0;
        }
        return;
    }
    const unsigned int nw = nwords[b];
    const unsigned short* src = scratch + b * (long long)cap + (cap - (int)nw);
    for (unsigned int j = threadIdx.x; j < nw; j += blockDim.x) out[o + j] = src[j];
}

__device__ __forceinline__ void refill(bool e, unsigned int& x, unsigned int& rp, const unsigned short* Wp, int lane) {
    unsigned int m = __ballot_sync(FULL, e);
    if (m) {
        if (e) x = (x << 16) | (unsigned int)Wp[rp + __popc(m & ((1u << lane) - 1u))];
        rp += __popc(m);
    }
}

// one warp per block; per warp 4096 B slot->symbol + 1 KiB freq|cum in shared memory
extern "C" __global__ void rans_decode(const unsigned short* __restrict__ words, const unsigned long long* __restrict__ off,
                                       const unsigned char* __restrict__ tid, const unsigned int* __restrict__ states,
                                       const unsigned char* __restrict__ s2s, const unsigned int* __restrict__ fc,
                                       long long n, int S, long long nb, unsigned short* __restrict__ z) {
    extern __shared__ unsigned int smem[];
    const int lane = threadIdx.x & 31, wl = threadIdx.x >> 5;
    const long long b = (long long)blockIdx.x * (blockDim.x >> 5) + wl;
    if (b >= nb) return;
    const int t = tid[b];
    const long long base = b * (long long)S * 32;
    const unsigned short* Wp = words + off[b];
    if (t == 255) {
        for (int st = 0; st < S; ++st) {
            long long i = base + (long long)st * 32 + lane;
            if (i < n) z[i] = Wp[st * 32 + lane];
        }
        return;
    }
    unsigned int* sym4 = smem + wl * (1024 + 256);
    unsigned int* F = sym4 + 1024;
    const unsigned int* src = (const unsigned int*)(s2s + (long long)t * 4096);
    for (int j = lane; j < 1024; j += 32) sym4[j] = src[j];
    for (int j = lane; j < 256; j += 32) F[j] = fc[t * 256 + j];
    __syncwarp();
    const unsigned char* sym = (const unsigned char*)sym4;
    unsigned int x = states[b * 32 + lane];
    unsigned int rp = 0u;
    for (int st = 0; st < S; ++st) {
        const unsigned int slot = x & 4095u;
        const unsigned int s = sym[slot];
        const unsigned int fcs = F[s];
        x = (fcs & 0xFFFFu) * (x >> 12) + slot - (fcs >> 16);
        refill(x < LB, x, rp, Wp, lane);
        unsigned int v = s;
        const bool esc = (s == 255u);
        if (__any_sync(FULL, esc)) {
            unsigned int sl = x & 4095u, hi = sl >> 4;
            if (esc) x = 16u * (x >> 12) + (sl & 15u);
            refill(esc && x < LB, x, rp, Wp, lane);
            sl = x & 4095u;
            unsigned int lo = sl >> 4;
            if (esc) x = 16u * (x >> 12) + (sl & 15u);
            refill(esc && x < LB, x, rp, Wp, lane);
            if (esc) v = (hi << 8) | lo;
        }
        const long long i = base + (long long)st * 32 + lane;
        if (i < n) z[i] = (unsigned short)v;
    }
}
