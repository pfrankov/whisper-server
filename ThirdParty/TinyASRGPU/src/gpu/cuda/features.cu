#if ASR_FAST
// Each block covers one 25 ms analysis window from one original span.
extern "C" __global__ void asr_mel(const float *pcm, unsigned *spans, const float *bank, Real *out) {
    unsigned *record = spans + 7 * blockIdx.y;
    const int size = record[1], frames = record[3], lane = threadIdx.x, frame = blockIdx.x;
    if (frame >= frames)
        return;
    pcm += record[0];
    out += record[2] + frame * 80;
    const int start = ((2 * frame + 1) * size) / (2 * frames) - 200;
    __shared__ float src[400];
    __shared__ float real[512], imag[512], mean;
    float s = 0.f;
#pragma unroll
    for (int t = lane; t < 400; t += 256) {
        int i = t + start;
        float x = pcm[i < 0 ? -i - 1 : (i >= size ? 2 * size - 1 - i : i)];
        src[t] = x;
        s += x;
    }
    s = reduce(s);
    if (!lane)
        mean = s * .0025f;
    __syncthreads();
#pragma unroll
    for (int j = lane; j < 512; j += 256) {
        int k = __brev(j) >> 23;
        real[k] = j < 400 ? ((src[j] - mean) - .97f * (src[j ? j - 1 : 0] - mean)) * bank[j] : 0.f;
        imag[k] = 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int n = 2; n <= 512; n *= 2) {
        int ix = lane % (n / 2), a = lane * 2 - ix, b = a + n / 2;
        int base = 400 + 2 * ix * (512 / n);
        float c = bank[base], d = bank[base + 1];
        float r = real[b] * c - imag[b] * d, i = real[b] * d + imag[b] * c;
        float x = real[a], y = imag[a];
        real[a] = x + r;
        imag[a] = y + i;
        real[b] = x - r;
        imag[b] = y - i;
        __syncthreads();
    }
    float f = real[lane] * real[lane] + imag[lane] * imag[lane];
    __syncthreads();
    real[lane] = f;
    __syncthreads();
    bool audible = false;
    if (lane < 80) {
        unsigned slot = 912 + lane * 3;
        int first = (int)bank[slot], count = (int)bank[slot + 1], base = (int)bank[slot + 2];
        float y = 0.f;
        for (int j = 0; j < count; j++)
            y += bank[base + j] * real[first + j];
        const float floor = 1.1920928955078125e-7f;
        audible = y > floor;
        out[lane] = logf(fmaxf(floor, y));
    }
    // Reproduce the dense frontend's log-floor check before rounding to half.
    if (__syncthreads_or(audible) && lane == 0)
        atomicOr(record + 6, 1u);
}

// An inactive row must stay blank even if the encoder has nonzero biases.
// The search already rejects all-zero projections.
extern "C" __global__ void asr_project32(const Real *src, float *dst, const u32 *spans) {
    const u32 *row = spans + blockIdx.y * 7;
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < row[5]) {
        const u32 at = row[4] + i;
        dst[at] = row[6] ? float(src[at]) : 0.f;
    }
}
#endif
