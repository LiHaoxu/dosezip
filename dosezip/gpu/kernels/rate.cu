// Rate-sorted order for photon-counting stacks: per-pixel sums, stable counting sort over the rate bins, and the
// permutation (raw stack <-> gap-XORed, rate-ordered stream) in two variants with identical output:
//   a  64 pixels x up to 256 frames per block, warps walk pixel by pixel
//   b  64 .. 2048 pixels per block depending on the number of frames, several gathers in flight per warp
// Neither is faster on every shape, so gpu/counts.py times both once per shape and keeps the faster one.
#define NBIN 122
#define CT 1024
extern "C" __global__ void rate_colsum(const unsigned short* __restrict__ x, long long npx, int A, int fchunk,
                                     unsigned int* __restrict__ sum) {
    const long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= npx) return;
    const int f0 = blockIdx.y * fchunk, f1 = min(A, f0 + fchunk);
    unsigned int s = 0;
#pragma unroll 8
    for (int f = f0; f < f1; ++f) s += __ldg(&x[(long long)f * npx + p]);
    atomicAdd(&sum[p], s);
}
extern "C" __global__ void sort_count(const int* __restrict__ rb, long long npx, int* __restrict__ cnt) {
    __shared__ int h[4][NBIN + 2];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const long long tile = (long long)blockIdx.x * 4 + w, ntiles = (npx + CT - 1) / CT;
    if (tile >= ntiles) return;                                   // uniform per warp
    for (int i = lane; i < NBIN; i += 32) h[w][i] = 0;
    __syncwarp();
    const long long p0 = tile * CT;
    for (int k = lane; k < CT; k += 32) {
        const long long p = p0 + k;
        if (p < npx) atomicAdd(&h[w][__ldg(&rb[p]) + 1], 1);
    }
    __syncwarp();
    for (int i = lane; i < NBIN; i += 32) cnt[tile * NBIN + i] = h[w][i];
}
extern "C" __global__ void sort_rank(const int* __restrict__ rb, long long npx, const int* __restrict__ off,
                                   int* __restrict__ inv) {
    __shared__ int h[4][NBIN + 2];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const long long tile = (long long)blockIdx.x * 4 + w, ntiles = (npx + CT - 1) / CT;
    if (tile >= ntiles) return;
    for (int i = lane; i < NBIN; i += 32) h[w][i] = off[tile * NBIN + i];
    __syncwarp();
    const long long p0 = tile * CT;
    for (int k = 0; k < CT; k += 32) {
        const long long p = p0 + k + lane;
        const bool valid = p < npx;
        const int v = valid ? __ldg(&rb[p]) + 1 : -1;               // -1 never equals a valid bin
        const unsigned peers = __match_any_sync(0xffffffffu, v);
        const int base = h[w][v < 0 ? 0 : v];
        __syncwarp();
        if (valid) {
            inv[p] = base + __popc(peers & ((1u << lane) - 1u));
            if (lane == __ffs(peers) - 1) h[w][v] = base + __popc(peers);
        }
        __syncwarp();
    }
}
extern "C" __global__ void __launch_bounds__(256) permute_a(const unsigned short* __restrict__ x, const int* __restrict__ inv,
        const int* __restrict__ rb, unsigned short* __restrict__ ys, long long npx, int A) {
    __shared__ __align__(16) unsigned short t[256][66];
    const long long p0 = (long long)blockIdx.x * 64;
    const int f_first = blockIdx.y * 256, nb = min(256, A - f_first);
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int np = (int)min(64LL, npx - p0);
    if (np == 64 && (npx & 1) == 0) {
        for (int f = w; f < nb; f += 8)
            *reinterpret_cast<ushort2*>(&t[f][2 * lane]) =
                __ldg(reinterpret_cast<const ushort2*>(x + (long long)(f_first + f) * npx + p0) + lane);
    } else {
        for (int f = w; f < nb; f += 8)
            for (int k = lane; k < np; k += 32) t[f][k] = __ldg(&x[(long long)(f_first + f) * npx + p0 + k]);
    }
    __syncthreads();
    const long long base = (long long)f_first * npx;
    for (int k = w; k < np; k += 8) {
        const long long p = p0 + k;
        const long long dst = base + (long long)__ldg(&inv[p]) * nb;
        const unsigned short xm = __ldg(&rb[p]) < 0 ? 0xFFFF : 0;
        for (int f = lane; f < nb; f += 32) ys[dst + f] = t[f][k] ^ xm;
    }
}
extern "C" __global__ void __launch_bounds__(256) unpermute_a(const unsigned short* __restrict__ ys, const int* __restrict__ inv,
        const int* __restrict__ rb, unsigned short* __restrict__ y, long long npx, int A) {
    __shared__ __align__(16) unsigned short t[256][66];
    const long long p0 = (long long)blockIdx.x * 64;
    const int f_first = blockIdx.y * 256, nb = min(256, A - f_first);
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int np = (int)min(64LL, npx - p0);
    const long long base = (long long)f_first * npx;
    for (int k = w; k < np; k += 8) {
        const long long p = p0 + k;
        const long long src = base + (long long)__ldg(&inv[p]) * nb;
        const unsigned short xm = __ldg(&rb[p]) < 0 ? 0xFFFF : 0;
        for (int f = lane; f < nb; f += 32) t[f][k] = __ldg(&ys[src + f]) ^ xm;
    }
    __syncthreads();
    if (np == 64 && (npx & 1) == 0) {
        for (int f = w; f < nb; f += 8)
            reinterpret_cast<ushort2*>(y + (long long)(f_first + f) * npx + p0)[lane] =
                *reinterpret_cast<const ushort2*>(&t[f][2 * lane]);
    } else {
        for (int f = w; f < nb; f += 8)
            for (int k = lane; k < np; k += 32) y[(long long)(f_first + f) * npx + p0 + k] = t[f][k];
    }
}

#define SETUP \
    extern __shared__ __align__(16) unsigned char smem[]; \
    const int TP = 1 << lgTP, S = TP + 2; \
    unsigned short* t = reinterpret_cast<unsigned short*>(smem); \
    unsigned short* sxm = t + (size_t)nbmax * S; \
    int* sinv = reinterpret_cast<int*>(sxm + TP); \
    const long long p0 = (long long)blockIdx.x << lgTP; \
    const int f_first = blockIdx.y * 256, nb = min(256, A - f_first); \
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31; \
    const int np = (int)min((long long)TP, npx - p0); \
    for (int k = threadIdx.x; k < np; k += 256) { sinv[k] = __ldg(&inv[p0 + k]); sxm[k] = __ldg(&rb[p0 + k]) < 0 ? 0xFFFF : 0; } \
    const long long base = (long long)f_first * npx; \
    const int nfc = (nb + 31) >> 5, npair = np * nfc;

extern "C" __global__ void __launch_bounds__(256) permute_b(const unsigned short* __restrict__ x, const int* __restrict__ inv,
        const int* __restrict__ rb, unsigned short* __restrict__ ys, long long npx, int A, int lgTP, int nbmax) {
    SETUP
    if (np == TP && (npx & 1) == 0) {
        const int lh = lgTP - 1, half = TP >> 1;
#pragma unroll 4
        for (int i = threadIdx.x; i < (nb << lh); i += 256) {
            const int f = i >> lh, l = i & (half - 1);
            reinterpret_cast<ushort2*>(t + f * S)[l] = __ldg(reinterpret_cast<const ushort2*>(x + (long long)(f_first + f) * npx + p0) + l);
        }
    } else {
#pragma unroll 4
        for (int i = threadIdx.x; i < (nb << lgTP); i += 256) {
            const int f = i >> lgTP, k = i & (TP - 1);
            if (k < np) t[f * S + k] = __ldg(&x[(long long)(f_first + f) * npx + p0 + k]);
        }
    }
    __syncthreads();
    for (int q = w; q < npair; q += 8) {
        const int k = q / nfc, f = (q - k * nfc) * 32 + lane;
        if (f < nb) ys[base + (long long)sinv[k] * nb + f] = t[f * S + k] ^ sxm[k];
    }
}
extern "C" __global__ void __launch_bounds__(256) unpermute_b(const unsigned short* __restrict__ ys, const int* __restrict__ inv,
        const int* __restrict__ rb, unsigned short* __restrict__ y, long long npx, int A, int lgTP, int nbmax) {
    SETUP
    __syncthreads();
    for (int q0 = w; q0 < npair; q0 += 32) {
        unsigned short v[4];
        int kk[4], ff[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int q = q0 + 8 * u;
            kk[u] = -1;
            ff[u] = 0;
            v[u] = 0;
            if (q < npair) {
                const int k = q / nfc, f = (q - k * nfc) * 32 + lane;
                if (f < nb) { kk[u] = k; ff[u] = f; v[u] = __ldg(&ys[base + (long long)sinv[k] * nb + f]); }
            }
        }
#pragma unroll
        for (int u = 0; u < 4; ++u)
            if (kk[u] >= 0) t[ff[u] * S + kk[u]] = v[u] ^ sxm[kk[u]];
    }
    __syncthreads();
    if (np == TP && (npx & 1) == 0) {
        const int lh = lgTP - 1, half = TP >> 1;
#pragma unroll 4
        for (int i = threadIdx.x; i < (nb << lh); i += 256) {
            const int f = i >> lh, l = i & (half - 1);
            reinterpret_cast<ushort2*>(y + (long long)(f_first + f) * npx + p0)[l] = reinterpret_cast<const ushort2*>(t + f * S)[l];
        }
    } else {
#pragma unroll 4
        for (int i = threadIdx.x; i < (nb << lgTP); i += 256) {
            const int f = i >> lgTP, k = i & (TP - 1);
            if (k < np) y[(long long)(f_first + f) * npx + p0 + k] = t[f * S + k];
        }
    }
}
