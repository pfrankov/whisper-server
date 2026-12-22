// Each operation takes exactly the same 16-word record as encoder.wgsl.
// Z batches different sequence lengths. No operation reads across a boundary.
using u32 = unsigned;
struct Params {
    u32 x, y, z, dst, rows, cols, k, src_rows;
    u32 a, b, c, d, e, f, g, h;
};
static_assert(sizeof(Params) == 64, "Batch layout");

#define DEVICE __device__ __forceinline__
#if ASR_FAST
// No CUDA SDK headers are needed at runtime. GEMM uses FP16 operands and
// FP32 accumulators. The remaining kernels convert only on load and store.
struct __align__(2) Real {
    unsigned short bits;
    DEVICE operator float() const {
        float value;
        asm("cvt.f32.f16 %0,%1;" : "=f"(value) : "h"(bits));
        return value;
    }
    DEVICE Real &operator=(float value) {
        asm("cvt.rn.f16.f32 %0,%1;" : "=h"(bits) : "f"(value));
        return *this;
    }
};
#else
using Real = float;
#endif

#define OP(name)                                                                                             \
    extern "C" __global__ void asr_##name(Real *a, const Real *w, const Params *windows, u32 first)
#define FLAT                                                                                                 \
    const Params p = windows[first + blockIdx.z];                                                            \
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;                                                     \
    if (i >= p.rows * p.cols)                                                                                \
        return;                                                                                              \
    const u32 c = i % p.cols, t = i / p.cols
#define ROW                                                                                                  \
    const Params p = windows[first + blockIdx.z];                                                            \
    const u32 t = blockIdx.x, lane = threadIdx.x;                                                            \
    if (t >= p.rows)                                                                                         \
    return

DEVICE float squash(float v) {
    return tanhf(fminf(10.f, fmaxf(-10.f, v)));
}
DEVICE float sigmoid(float v) {
    return 1.f / (1.f + expf(-v));
}
DEVICE float softplus(float v) {
#if ASR_FAST
    return fmaxf(v, 0.f) + __logf(1.f + __expf(-fabsf(v)));
#else
    return fmaxf(v, 0.f) + log1pf(expf(-fabsf(v)));
#endif
}
DEVICE float swoosh(float v, bool left) {
    return softplus(v - (left ? 4.f : 1.f)) - .08f * v - (left ? .035f : .3132617f);
}
DEVICE void finish(Params p, u32 i, float sum, Real *a, const Real *w) {
    float bias = w[p.b + i % p.cols], y = sum + bias;
    switch (p.c) {
    case 1:
        y = swoosh(y, true);
        break;
    case 2:
        y = swoosh(y, false);
        break;
    case 3:
        y += a[p.y + i];
        break;
    case 4:
        y = .25f * softplus(4.f * y - 1.f) - .08f * y - .07831542f;
        break;
    case 5:
        y *= sigmoid(y);
        break;
    case 6:
        y = 3.f * sum + bias;
        break;
    }
    a[p.dst + i] = y;
}

OP(input_conv) {
    FLAT;
    float sum = 0.f;
    const u32 f = t % p.k;
#pragma unroll
    for (u32 j = 0; j < 3; j++) {
        const u32 x = p.x + t + j * p.k, weight = p.a + c + j * 3 * p.cols;
        if (f > 0)
            sum = fmaf(a[x - 1], w[weight], sum);
        sum = fmaf(a[x], w[weight + p.cols], sum);
        if (f + 1 < p.k)
            sum = fmaf(a[x + 1], w[weight + 2 * p.cols], sum);
    }
    finish(p, i, sum, a, w);
}

OP(patches) {
    FLAT;
    const u32 fo = (p.a - 3) / p.d + 1, tap = c / p.b;
    a[p.dst + i] = a[p.x + ((t / fo * p.c + tap / 3) * p.a + t % fo * p.d + tap % 3) * p.b + c % p.b];
}

// cuBLAS has already written the matrix product to the output slot.
OP(linear) {
    FLAT;
    finish(p, i, a[p.dst + i], a, w);
}

OP(convnext) {
    FLAT;
    float sum = w[p.b + c];
    for (u32 j = 0; j < 7; j++) {
        u32 row = t / 19 + j - 3;
        if (row >= p.rows / 19)
            continue;
        for (u32 k = 0; k < 7; k++) {
            u32 f = t % 19 + k - 3;
            if (f < 19)
                sum += a[p.x + (row * 19 + f) * p.cols + c] * w[p.a + (j * 7 + k) * p.cols + c];
        }
    }
    a[p.dst + i] = sum;
}

// All lanes in a block participate in every reduction.
template <bool Max = false> DEVICE float reduce(float v) {
    __shared__ float partial[32];
    const u32 lane = threadIdx.x % 32, warp = threadIdx.x / 32;
#pragma unroll
    for (int i = 16; i > 0; i /= 2) {
        float b = __shfl_down_sync(0xffffffff, v, i);
        v = Max ? fmaxf(v, b) : v + b;
    }
    if (!lane)
        partial[warp] = v;
    __syncthreads();
    if (!warp) {
        v = lane < blockDim.x / 32 ? partial[lane] : (Max ? -1.e30f : 0.f);
#pragma unroll
        for (int i = 16; i > 0; i /= 2) {
            float b = __shfl_down_sync(0xffffffff, v, i);
            v = Max ? fmaxf(v, b) : v + b;
        }
        if (!lane)
            partial[0] = v;
    }
    __syncthreads();
    float result = partial[0];
    __syncthreads();
    return result;
}

OP(norm) {
    ROW;
    float sum = 0.f;
    for (u32 c = lane; c < p.cols; c += blockDim.x) {
        float d = a[p.x + t * p.cols + c] - w[p.a + c];
        sum += d * d;
    }
    float scale = w[p.b] * rsqrtf(reduce(sum) / p.cols);
    for (u32 c = lane; c < p.cols; c += blockDim.x)
        a[p.dst + t * p.cols + c] = a[p.x + t * p.cols + c] * scale + (p.d ? w[p.c + c] : 0.f);
}

OP(resize) {
    FLAT;
    a[p.dst + i] = c < p.k ? a[p.x + t * p.k + c] : 0.f;
}
OP(downsample) {
    FLAT;
    float sum = 0.f;
    for (u32 j = 0; j < p.b; j++)
        sum += a[p.x + min(t * p.b + j, p.src_rows - 1) * p.cols + c] * w[p.a + j];
    a[p.dst + i] = sum;
}
OP(bypass) {
    FLAT;
    float x = a[p.x + i], y = a[p.y + t / p.b * p.cols + c];
    a[p.dst + i] = x + (y - x) * w[p.a + c];
}

// The graph packs widths and weight offsets in multiples of four. Load
// each group together, but accumulate in the original scalar order.
DEVICE float dot4(float acc, const Real *a, const Real *b) {
#if ASR_FAST
    const ushort4 av = *reinterpret_cast<const ushort4 *>(a);
    const ushort4 bv = *reinterpret_cast<const ushort4 *>(b);
    const float4 x = make_float4(Real{av.x}, Real{av.y}, Real{av.z}, Real{av.w});
    const float4 y = make_float4(Real{bv.x}, Real{bv.y}, Real{bv.z}, Real{bv.w});
#else
    const float4 x = *reinterpret_cast<const float4 *>(a);
    const float4 y = *reinterpret_cast<const float4 *>(b);
#endif
    acc += x.x * y.x;
    acc += x.y * y.y;
    acc += x.z * y.z;
    acc += x.w * y.w;
    return acc;
}

OP(attention) {
    ROW;
    __shared__ float scores[ASR_MAX_TIME];
    const u32 h = t / p.src_rows, row = t % p.src_rows;
    const Real *q = a + p.x + row * p.k + h * p.d, *pq = a + p.x + row * p.k + p.b * 2 * p.d + h * 4;
    float high = -1.e30f;
    for (u32 j = lane; j < p.src_rows; j += blockDim.x) {
        const Real *k = a + p.x + j * p.k + (p.b + h) * p.d;
        const Real *rel = w + p.a + ((p.c + j - row) * p.b + h) * 4;
        const float pos = dot4(0.f, pq, rel);
        float s = 0.f;
#pragma unroll
        for (int l = 0; l < 32; l += 4)
            s = dot4(s, q + l, k + l);
        if (p.d == 48) {
#pragma unroll
            for (int l = 32; l < 48; l += 4)
                s = dot4(s, q + l, k + l);
            s *= rsqrtf(48.f);
        }
        scores[j] = s + pos;
        high = fmaxf(high, s + pos);
    }
    high = reduce<true>(high);
    float sum = 0.f;
    for (u32 j = lane; j < p.cols; j += blockDim.x) {
        float v = j < p.src_rows ? expf(scores[j] - high) : 0.f;
        sum += v;
        scores[j] = v;
    }
    float inv = 1.f / reduce(sum);
    for (u32 j = lane; j < p.cols; j += blockDim.x)
        a[p.dst + t * p.cols + j] = scores[j] * inv;
}

OP(mix_values) {
    const Params p = windows[first + blockIdx.z];
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 c = i % p.cols, t = i / p.cols * 4;
    if (t >= p.rows)
        return;
    const u32 base = p.y + (c / (p.cols / p.a) * p.rows + t) * p.b;
    float s[4] = {};
    for (u32 j = 0; j < p.rows; j++) {
        float x = a[p.x + j * p.cols + c];
#pragma unroll
        for (u32 n = 0; n < 4; n++)
            if (t + n < p.rows)
                s[n] += a[base + n * p.b + j] * x;
    }
#pragma unroll
    for (u32 n = 0; n < 4; n++)
        if (t + n < p.rows)
            a[p.dst + (t + n) * p.cols + c] = s[n] * (p.c ? a[p.z + (3 * (t + n) + 2) * p.cols + c] : 1.f);
}

OP(gate) {
    FLAT;
    float u = a[p.x + t * p.k + c], v = a[p.x + t * p.k + c + p.cols];
    a[p.dst + i] = p.a ? squash(u) * v : u * sigmoid(v);
}
OP(depthwise) {
    FLAT;
    float causal = w[p.c + c], centered = w[p.d + c];
    for (u32 j = 0; j < p.f; j++) {
        u32 row = t + j - p.f / 2;
        if (row >= p.rows)
            continue;
        float x = a[p.x + row * p.cols + c];
        if (j <= p.f / 2)
            causal += w[p.a + j * p.cols + c] * x;
        centered += w[p.b + j * p.cols + c] * x;
    }
    float scale = 1.f;
    if (t < p.f)
        scale += w[p.e + t * p.cols + c];
    if (t + p.f >= p.rows)
        scale += w[p.e + (t + 2 * p.f - p.rows) * p.cols + c];
    a[p.dst + i] = swoosh(causal + centered * scale, false);
}
OP(concat) {
    FLAT;
    u32 channel = i % 512, row = i / 512;
    a[p.dst + i] = channel < 256   ? a[p.x + row * 256 + channel]
                   : channel < 384 ? a[p.y + row * 384 + channel]
                                   : a[p.z + i];
}
OP(embed_pad) {
    FLAT;
    a[p.dst + i] = a[p.x + min(t, p.src_rows - 1) * p.cols + c] * .15f + w[p.a + c];
}
OP(scaled) {
    FLAT;
    a[p.dst + i] = a[p.x + i] * w[p.a] + (p.b ? a[p.y + i] : 0.f);
}
OP(rms) {
    ROW;
    float sum = 0.f;
    for (u32 c = lane; c < p.cols; c += blockDim.x) {
        float x = a[p.x + t * p.cols + c];
        sum += x * x;
    }
    float gain = w[p.a] * rsqrtf(reduce(sum) / p.cols + fmaxf(w[p.b] * w[p.b], 1.e-12f));
    for (u32 c = lane; c < p.cols; c += blockDim.x)
        a[p.dst + t * p.cols + c] = a[p.x + t * p.cols + c] * gain;
}

DEVICE float blend(const Params &p, const Real *a, u32 i) {
    float x = a[p.y + i];
    return x + .25f * (a[p.x + i] - x);
}
OP(energy) {
    ROW;
    float sum = 0.f;
    for (u32 j = lane; j < p.k; j += blockDim.x) {
        float x = blend(p, a, t * p.k + j);
        sum += x * x;
    }
    sum = reduce(sum);
    if (!lane) {
        const u32 dst = p.dst + t * 4;
        a[dst] = sum / p.k;
        a[dst + 1] = a[dst + 2] = a[dst + 3] = 0;
    }
}
OP(causal_norm) {
    ROW;
    float sum = 0.f;
    for (u32 j = lane; j <= t; j += blockDim.x)
        sum += a[p.z + j * 4];
    float frames = 100.f * fabsf(w[p.c]), r = w[p.d];
    float total = frames * r * r + reduce(sum);
    float gain = w[p.a] * sqrtf((frames + t + 1) / fmaxf(total, 1.e-12f)) + w[p.b];
    for (u32 j = lane; j < p.cols; j += blockDim.x) {
        u32 i = t * p.cols + j;
        a[p.dst + i] = fmaxf(-5.f, fminf(5.f, blend(p, a, i) * gain));
    }
}
OP(weighted) {
    const Params p = windows[first + blockIdx.z];
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    u32 c = i % p.cols, t = i / p.cols * 8;
    if (t >= p.rows)
        return;
    float sum = 0.f;
    for (u32 j = 0; j < t; j++)
        sum += a[p.x + j * p.k + c];
    for (u32 j = t; j < min(t + 8, p.rows); j++) {
        const u32 x = p.x + j * p.k + c, dst = j * p.cols + c;
        sum += a[x];
        float mean = sum / (j + 1) * w[p.a + c], v = 0.f;
        if (p.c) {
            for (u32 k = 30 - min(j, 30u); k < 31; k++)
                v += a[p.x + (j + k - 30) * p.k + c] * w[p.b + k * p.cols + c];
            v = (v + mean) * sigmoid(a[x + p.cols]);
            v *= sigmoid(v);
        } else
            v = (a[p.y + dst] + mean) * sigmoid(a[p.z + (3 * j + 2) * p.cols + c]);
        a[p.dst + dst] = v;
    }
}
