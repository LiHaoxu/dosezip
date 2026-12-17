// Prepended to every kernel file. The integer definitions are part of the stream format (docs/format.md).
#pragma once
#define ONE (1u << 20)          // one quantization step in the 20-bit fixed-point format
#define FULL 0xffffffffu        // all lanes of a warp

// 32-bit hash (lowbias32) and the 20-bit dither of pixel i of the chunk
__device__ __forceinline__ unsigned lowbias32(unsigned v) {
    v ^= v >> 16; v *= 0x7feb352dU; v ^= v >> 15; v *= 0x846ca68bU; v ^= v >> 16; return v;
}
__device__ __forceinline__ unsigned dither20(unsigned seed, unsigned long long i) {
    return lowbias32((unsigned)i ^ lowbias32((unsigned)(i >> 32) ^ seed)) >> 12;
}

__device__ __forceinline__ int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
// position of frame a in its group: 0 = intra, 1 = one frame of history, 2 = two frames of history (G = 0: one group)
__device__ __forceinline__ int role_of(long long a, int G) {
    long long j = G > 0 ? a % G : a;
    return j == 0 ? 0 : (j == 1 ? 1 : 2);
}
// dither-removed value + 1 in Q12: W = ((n - u) + 1) * 2^12
__device__ __forceinline__ unsigned wval(unsigned n, unsigned U) { return ((n << 20) - U + (1u << 19) + ONE) >> 8; }
// floor(s / cnt) for cnt = 0..4
__device__ __forceinline__ unsigned divcnt(unsigned s, int cnt) {
    return cnt == 4 ? (s >> 2) : (cnt == 2 ? (s >> 1) : (cnt == 3 ? s / 3u : (cnt == 1 ? s : 0u)));
}
// reconstruction x' = p + g ((y/2)^2 - k^2/48) - r/g with y = (n - u) k; plain IEEE float32, never fused
__device__ __forceinline__ float dq(unsigned n, unsigned U, float g, float p, float k, float kk48, float rg) {
    const float u = __fadd_rn(__fmul_rn((float)U, 9.5367431640625e-07f), -0.5f);   // U / 2^20 (exact) - 0.5
    const float y = __fmul_rn(__fadd_rn((float)n, -u), k);
    const float hh = __fmul_rn(y, 0.5f);
    const float qv = __fadd_rn(__fmul_rn(hh, hh), -kk48);
    return __fadd_rn(__fadd_rn(p, __fmul_rn(g, qv)), -rg);
}
// offset of neighbour q = 0..3 of a pixel of level l = 1..4 (levels 1 and 3: diagonal, 2 and 4: axis)
__device__ __forceinline__ void offset_of(int l, int q, int& dy, int& dx) {
    int d = l <= 2 ? 2 : 1;
    if (l == 1 || l == 3) { dy = (q & 2) ? d : -d; dx = (q & 1) ? d : -d; }
    else { if (q < 2) { dy = q ? d : -d; dx = 0; } else { dy = 0; dx = (q == 3) ? d : -d; } }
}
