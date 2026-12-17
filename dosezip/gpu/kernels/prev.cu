// Fast predictor ("prev"): quantize with dither, predict from columns c-1, c, c+1 of the previous frame.
// Encoder: one kernel, integer arithmetic only; a block owns 254 columns (one halo column on each side) of one row and
// walks L frames, keeping the previous frame's values in registers and shared memory.
extern "C" __global__ void prev_encode(const unsigned short* __restrict__ x, const unsigned int* __restrict__ T,
                                     unsigned short* __restrict__ z, long long A, long long R, long long C, int L, unsigned int seed, int first) {
    __shared__ unsigned int sv[256];
    const int t = threadIdx.x;
    const long long c = (long long)blockIdx.x * 254 + t - 1;
    const long long row = blockIdx.y;
    const long long a0 = (long long)blockIdx.z * L;
    const long long a1 = (a0 + L < A) ? a0 + L : A;
    const bool valid = (c >= 0 && c < C);
    const bool owned = valid && t >= 1 && t <= 254;
    const long long per = R * C;
    unsigned int vprev = 0u;
    if (valid && a0 > 0) {
        long long ip = (a0 - 1) * per + row * C + c;
        unsigned int U = dither20(seed, (unsigned long long)ip);
        unsigned int n = (__ldg(&T[x[ip]]) + U) >> 20;
        vprev = (n << 20) - U + (1u << 19) + (1u << 20);
    }
    for (long long a = a0; a < a1; ++a) {
        long long i = a * per + row * C + c;
        unsigned int U = 0u, n = 0u, vcur = 0u;
        if (valid) {
            U = dither20(seed, (unsigned long long)i);
            n = (__ldg(&T[x[i]]) + U) >> 20;
            vcur = (n << 20) - U + (1u << 19) + (1u << 20);
        }
        sv[t] = vprev;
        __syncthreads();
        if (owned) {
            int pred;
            if (a == 0) {
                pred = first;
            } else {
                unsigned long long s = (unsigned long long)sv[c > 0 ? t - 1 : t] + sv[t] + sv[c < C - 1 ? t + 1 : t];
                pred = (int)(((s / 3ULL) + U) >> 20) - 1;
            }
            int rr = (int)n - pred;
            z[i] = (unsigned short)(rr >= 0 ? 2 * rr : -2 * rr - 1);          // |rr| <= 2049
        }
        __syncthreads();
        vprev = vcur;
    }
}

// decoder: one block per detector row; the block walks all frames (frame a needs the decoded frame a-1, and the
// dependency spreads by one column per frame, so a row cannot be split between blocks without per-frame exchange)
extern "C" __global__ void prev_decode(const unsigned short* __restrict__ z, float* __restrict__ xh,
                                     long long A, long long R, long long C, unsigned int seed, int first,
                                     float g, float p, float r, float k) {
    extern __shared__ unsigned int sh[];
    unsigned int* prev = sh;
    unsigned int* cur = sh + C;
    const long long row = blockIdx.x;
    const long long per = R * C;
    const float kk48 = __fdiv_rn(__fmul_rn(k, k), 48.0f);
    const float rg = __fdiv_rn(r, g);
    for (long long a = 0; a < A; ++a) {
        for (long long c = threadIdx.x; c < C; c += blockDim.x) {
            long long i = a * per + row * C + c;
            unsigned int U = dither20(seed, (unsigned long long)i);
            int pred;
            if (a == 0) {
                pred = first;
            } else {
                unsigned long long s = (unsigned long long)prev[c > 0 ? c - 1 : c] + prev[c] + prev[c < C - 1 ? c + 1 : c];
                pred = (int)(((s / 3ULL) + U) >> 20) - 1;
            }
            unsigned int zz = z[i];
            int rr = (zz & 1u) ? -(int)((zz + 1u) >> 1) : (int)(zz >> 1);
            unsigned int n = (unsigned int)(rr + pred);
            cur[c] = (n << 20) - U + (1u << 19) + (1u << 20);
            xh[i] = dq(n, U, g, p, k, kk48, rg);
        }
        __syncthreads();
        unsigned int* tmp = prev; prev = cur; cur = tmp;
    }
}
