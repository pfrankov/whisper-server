// One block per utterance. Host bounds are shared with the WGSL decoder.
constexpr u32 ID_MASK = (1u << ASR_ID_BITS) - 1u;
constexpr u32 PATHS = ASR_PATHS;
constexpr u32 CAPACITY = 4 * 6 * PATHS * PATHS;
constexpr u32 NODE_LIMIT = ASR_FRAMES * 6 * PATHS * PATHS;
constexpr u32 INITIAL = 5 * 6 * PATHS;
struct Layout {
    u32 vocab, logits, duration, recurrent;
    u32 projection, decoder, logits_bias, duration_bias;
    u32 projection_bias, decoder_bias, conv, language;
    u32 embedding, ih, ih_bias, kind;
    u32 dw, dw_bias, input_matrix, input_bias;
    u32 output_matrix, output_bias, scale, spoken;
};
struct Prediction {
    float hidden[512], cell[512], y[512];
};
struct Context {
    u32 token[6];
};
struct Sequence {
    u32 position, emitted, repeats, ready;
    Context ctx;
    u32 prefix, unused;
    Prediction pred;
};
struct Path {
    u32 head, hash, prefix, prior;
    float score;
    u32 length, spoken, pending;
};
struct Bucket {
    u32 count;
    Path paths[CAPACITY];
};
struct Node {
    u32 parent, token;
};
struct Beam {
    u32 stage, frame, round, nodes;
    Path live[PATHS];
    u32 count, which;
    Bucket buckets[6];
    Node history[NODE_LIMIT + 1];
    Prediction pred[INITIAL + 1];
};
static_assert(sizeof(Layout) == 96 && sizeof(Sequence) == 6192 && sizeof(Beam) == ASR_BEAM_BYTES, "Decoder layout");

constexpr u32 NO_TOKEN = 0xffffffffu;
constexpr float NEG = -1.e30f;

struct Rank {
    float score[PATHS];
    u32 id[PATHS];
    DEVICE void reset() {
#pragma unroll
        for (int n = 0; n < ASR_PATHS; n++) {
            score[n] = NEG;
            id[n] = NO_TOKEN;
        }
    }
    DEVICE void insert(float s, u32 k) {
#pragma unroll
        for (int n = 0; n < ASR_PATHS; n++) {
            bool keep = s > score[n] || (s == score[n] && k < id[n]);
            float old = score[n];
            u32 i = id[n];
            if (keep) {
                score[n] = s;
                id[n] = k;
                s = old;
                k = i;
            }
        }
    }
};
struct Leaders {
    float best, other;
    u32 first, second;
    DEVICE void insert(float s, u32 k) {
        if (s > best || (s == best && k < first)) {
            other = best;
            second = first;
            best = s;
            first = k;
        } else if (s > other || (s == other && k < second)) {
            other = s;
            second = k;
        }
    }
};
struct __align__(16) Work {
    float input[512], temp[512], durations[5], blank;
    Rank ranks[256];
    Leaders raw[256];
    float sums[256];
    Context ctx;
    u32 frame, slot, source, prefix, pending;
};

DEVICE float unpack(unsigned short bits) {
    float f;
    asm("cvt.f32.f16 %0,%1;" : "=f"(f) : "h"(bits));
    return f;
}
DEVICE float4 load4(const u32 *m, u32 at) {
    ushort4 v = reinterpret_cast<const ushort4 *>(m)[at];
    return make_float4(unpack(v.x), unpack(v.y), unpack(v.z), unpack(v.w));
}
DEVICE float value(const u32 *m, u32 offset) {
    return __uint_as_float(m[offset]);
}

// Matrix columns are stored in sets of four. Consecutive lanes read
// adjacent output rows. Keep the predictor projection at full precision.
template <bool Full = false, int Blocks = 128>
DEVICE float product(const u32 *m, const float *input, u32 offset, u32 row, u32 rows) {
    float4 acc[4] = {};
    const float4 *x = reinterpret_cast<const float4 *>(input);
    const u32 base = (Full ? offset / 4 : offset / 2) + row;
#pragma unroll 4
    for (u32 i = 0; i < Blocks; i += 4) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            u32 at = base + (i + j) * rows;
            const float4 w = Full ? reinterpret_cast<const float4 *>(m)[at] : load4(m, at);
            acc[j].x += x[i + j].x * w.x;
            acc[j].y += x[i + j].y * w.y;
            acc[j].z += x[i + j].z * w.z;
            acc[j].w += x[i + j].w * w.w;
        }
    }
#define COMPONENT(c) ((acc[0].c + acc[1].c) + (acc[2].c + acc[3].c))
    return COMPONENT(x) + COMPONENT(y) + COMPONENT(z) + COMPONENT(w);
#undef COMPONENT
}
extern "C" __global__ void asr_prepare(const u32 *m, const Layout *layout, float *gates) {
    __shared__ __align__(16) float x[512];
    const Layout &p = *layout;
    u32 lane = threadIdx.x, token = blockIdx.y, row = blockIdx.x * 256 + lane;
    x[lane] = value(m, p.embedding + token * 512 + lane);
    x[lane + 256] = value(m, p.embedding + token * 512 + lane + 256);
    __syncthreads();
    gates[token * 2048 + row] = product(m, x, p.ih, row, 2048) + value(m, p.ih_bias + row);
}

DEVICE float conv(const u32 *m, const Layout &p, u32 j, const Context &ctx) {
    u32 at = p.embedding + j / 4 * 4, k = p.conv + j * 8;
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        sum += value(m, at + ctx.token[4] * 512 + i) * value(m, k + 2 * i) +
               value(m, at + ctx.token[5] * 512 + i) * value(m, k + 2 * i + 1);
    }
    return fmaxf(sum, 0.f);
}
DEVICE void reuse(Work &s, u32 lane) {
    __syncthreads();
    s.input[lane] = s.temp[lane];
    s.input[lane + 256] = s.temp[lane + 256];
    __syncthreads();
}
DEVICE void predict(const u32 *m, const Layout &p, Work &s, const float *initial, const Prediction &src,
                    Prediction &dst) {
    u32 lane = threadIdx.x;
    if (p.kind == 1) {
        s.input[lane] = src.hidden[lane];
        s.input[lane + 256] = src.hidden[lane + 256];
        __syncthreads();
        for (u32 j = lane; j < 512; j += 256) {
            float v[4];
#pragma unroll
            for (u32 k = 0; k < 4; k++) {
                u32 r = j + k * 512;
                v[k] = product(m, s.input, p.recurrent, r, 2048) + initial[s.ctx.token[5] * 2048 + r];
            }
            float cell = sigmoid(v[1]) * src.cell[j] + sigmoid(v[0]) * squash(v[2]);
            dst.cell[j] = cell;
            dst.hidden[j] = s.temp[j] = sigmoid(v[3]) * squash(cell);
        }
        reuse(s, lane);
        for (u32 j = lane; j < 512; j += 256) {
            float proj = product<true>(m, s.input, p.projection, j, 512) + value(m, p.projection_bias + j);
            s.temp[j] = conv(m, p, j, s.ctx) + proj + value(m, p.language + j);
        }
    } else if (p.kind == 2) {
        float last[2] = {};
        for (u32 j = lane; j < 512; j += 256) {
            float dw = value(m, p.dw_bias + j);
            for (u32 tap = 0; tap < 4; tap++) {
                float v = 0.f;
                for (u32 c = 0; c < 4; c++)
                    for (u32 k = 0; k < 3; k++) {
                        v += value(m, p.embedding + s.ctx.token[tap + k] * 512 + j / 4 * 4 + c) *
                             value(m, p.conv + (4 * j + c) * 3 + k);
                    }
                last[j / 256] = fmaxf(v, 0.f);
                dw += value(m, p.dw + j * 4 + tap) * last[j / 256];
            }
            s.temp[j] = dw;
        }
        reuse(s, lane);
        float v = product(m, s.input, p.input_matrix, lane, 512) + value(m, p.input_bias + lane);
        float g = product(m, s.input, p.input_matrix, lane + 256, 512) + value(m, p.input_bias + lane + 256);
        s.temp[lane] = v * g * sigmoid(g);
        reuse(s, lane);
        for (u32 j = lane; j < 512; j += 256) {
            float y = product<false, 64>(m, s.input, p.output_matrix, j, 512) + value(m, p.output_bias + j);
            s.temp[j] = last[j / 256] + value(m, p.scale) * y + value(m, p.language + j);
        }
    } else {
        for (u32 j = lane; j < 512; j += 256)
            s.temp[j] = conv(m, p, j, s.ctx) + value(m, p.language + j);
    }
    reuse(s, lane);
    for (u32 j = lane; j < 512; j += 256)
        dst.y[j] = product(m, s.input, p.decoder, j, 512) + value(m, p.decoder_bias + j);
    __syncthreads();
}

struct Edge {
    u32 next;
    float bonus;
};
// The same sparse token trie and potential differences as decoder/context.rs.
DEVICE Edge hint(const u32 *rules, u32 vocab, u32 state, u32 token) {
    if (!rules)
        return {state, 0.f};
    const u32 rule = rules[token];
    if (rule & 0x4000000u)
        return {state, 0.f};
    const bool boundary = (rule & 0x2000000u) != 0;
    u32 id = state & 65535, next = !id || boundary ? rule & 0x1ffffffu : 1;
    if (id > 1) {
        u32 lo = rules[vocab + id], hi = rules[vocab + id + 1];
        while (lo < hi) {
            u32 k = lo + ((hi - lo) / 4) * 2;
            u32 key = rules[k];
            if (key == token) {
                next = rules[k + 1];
                break;
            }
            if (key < token)
                lo = k + 2;
            else
                hi = k;
        }
    }
    u32 old = boundary && (state & 0x1000000u) ? 0 : (state >> 16) & 255;
    return {next, (float((next >> 16) & 255) - float(old)) / 32.f};
}
DEVICE u32 margin(float raw, float runner, float blank) {
    return raw > blank ? u32(fminf(127.f, fmaxf(0.f, (raw - runner) * 8.f + .5f))) : 0;
}

template <bool Refine>
DEVICE void joiner(const u32 *m, const Layout &p, Work &s, const float *features, const Prediction &pred,
                   const u32 *rules) {
    u32 lane = threadIdx.x;
    for (u32 j = lane; j < 512; j += 256)
        s.input[j] = squash(features[j] + pred.y[j]);
    __syncthreads();
    float sum = 0.f;
    Rank rank;
    rank.reset();
    Leaders leaders = {NEG, NEG, NO_TOKEN, NO_TOKEN};
    for (u32 j = lane; j < p.vocab; j += 256) {
        float score = product(m, s.input, p.logits, j, p.vocab) + value(m, p.logits_bias + j);
        if (Refine)
            sum += expf(fminf(80.f, fmaxf(-80.f, score)));
        if (j == 0)
            s.blank = score;
        else if (!Refine || rules)
            leaders.insert(score, j);
        if (Refine || rules)
            rank.insert(score + hint(rules, p.vocab, s.prefix, j).bonus, j);
    }
    if (lane < 5 && p.kind)
        s.durations[lane] = product(m, s.input, p.duration, lane, 5) + value(m, p.duration_bias + lane);
    s.sums[lane] = sum;
    if (!Refine || rules)
        s.raw[lane] = leaders;
    if (Refine || rules)
        s.ranks[lane] = rank;
    __syncthreads();
    for (u32 stride = 128; stride; stride /= 2) {
        if (lane < stride) {
            if (Refine)
                s.sums[lane] += s.sums[lane + stride];
            if (!Refine || rules) {
                const Leaders b = s.raw[lane + stride];
                s.raw[lane].insert(b.best, b.first);
                s.raw[lane].insert(b.other, b.second);
            }
            if (Refine || rules) {
                Rank &a = s.ranks[lane];
                const Rank b = s.ranks[lane + stride];
#pragma unroll
                for (int j = 0; j < ASR_PATHS; j++)
                    a.insert(b.score[j], b.id[j]);
            }
        }
        __syncthreads();
    }
}

DEVICE bool valid(const float *x, u32 n, u32 *empty = nullptr) {
    int flags = 0;
    for (u32 i = threadIdx.x; i < n * 512; i += 256) {
        u32 bits = __float_as_uint(x[i]) & 0x7fffffffu;
        flags |= (bits != 0) | (bits >= 0x7f800000u ? 2 : 0);
    }
    if (__syncthreads_or(flags & 2))
        return false;
    if (__syncthreads_or(flags & 1))
        return true;
    // An all-floor mel row is finished with no tokens. Keep the zero
    // sentinel for nonfinite projections or a genuinely incomplete search.
    if (empty && !threadIdx.x)
        empty[0] = 1;
    return false;
}

extern "C" __global__ void asr_greedy(const u32 *m, const Layout *layout, const float *initial,
                                      const float *features, const u32 *spans, u32 *tokens,
                                      Sequence *states) {
    __shared__ Work s;
    u32 id = blockIdx.x;
    Sequence &state = states[id];
    const Layout &p = *layout;
    u32 n = spans[2 * id + 1] & 65535;
    const u32 *rules = spans[2 * id + 1] > 65535 ? spans + ASR_HINTS : nullptr;
    u32 *output = tokens + id * ASR_GREEDY;
    features += spans[2 * id];
    if (state.position >= n)
        return;
    if (!state.position && !state.emitted && !valid(features, n, ASR_FAST ? output : nullptr))
        return;
    for (int i = 0; i < 96; i++) {
        if (!threadIdx.x) {
            s.ctx = state.ctx;
            s.prefix = state.prefix;
            s.frame = state.position;
            s.pending = !state.ready;
        }
        __syncthreads();
        if (s.frame >= n)
            return;
        if (s.pending)
            predict(m, p, s, initial, state.pred, state.pred);
        joiner<false>(m, p, s, features + s.frame * 512, state.pred, rules);
        if (!threadIdx.x) {
            const Leaders raw = s.raw[0];
            const u32 token = rules ? s.ranks[0].id[0] : (s.blank >= raw.best ? 0 : raw.first);
            u32 jump = token ? 0 : 1;
            if (p.kind)
                for (u32 k = jump + 1; k < 5; k++)
                    if (s.durations[k] > s.durations[jump])
                        jump = k;
            if (token) {
                Edge edge = hint(rules, p.vocab, s.prefix, token);
                state.prefix = edge.next;
                u32 score = token == raw.first ? margin(raw.best, raw.other, s.blank) : 0;
                u32 j = state.emitted++;
                output[j + 1] = (score << 25) | (s.frame << ASR_ID_BITS) | token;
                if (j < ASR_GREEDY / 2)
                    output[ASR_GREEDY - 1 - j] = (token == raw.first && edge.bonus == 0) ? raw.second : 0;
                for (int k = 0; k < 5; k++)
                    state.ctx.token[k] = state.ctx.token[k + 1];
                state.ctx.token[5] = token;
            }
            state.ready = !token;
            state.repeats = jump ? 0 : state.repeats + 1;
            if (state.repeats == (p.kind ? 5 : 3)) {
                jump = 1;
                state.repeats = 0;
            }
            state.position += jump;
            if (state.position >= n)
                output[0] = state.emitted + 1;
        }
        __syncthreads();
    }
}
