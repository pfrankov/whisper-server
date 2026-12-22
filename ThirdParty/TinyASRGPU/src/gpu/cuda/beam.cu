// Beam search with token durations 0..4. Buckets 0..4 form a frame ring.
// Bucket 5 holds the next zero-duration round. The owner thread merges paths.
DEVICE float add_mass(float a, float b) {
    return fmaxf(a, b) + log1pf(expf(-fabsf(a - b)));
}
DEVICE bool equal_text(const Beam &state, const Path &a, const Path &b) {
    if (a.hash != b.hash || a.length != b.length)
        return false;
    u32 left = a.head, right = b.head;
    while (left != right) {
        Node x = state.history[left], y = state.history[right];
        if ((x.token & ID_MASK) != (y.token & ID_MASK))
            return false;
        left = x.parent;
        right = y.parent;
    }
    return true;
}
DEVICE void stage(Beam &state, u32 bucket, const Path &path, bool merge) {
    Bucket &b = state.buckets[bucket];
    if (merge)
        for (u32 i = 0; i < b.count; i++) {
            Path &other = b.paths[i];
            if (equal_text(state, path, other)) {
                float combined = add_mass(other.score, path.score);
                if (path.score > other.score)
                    other = path;
                other.score = combined;
                return;
            }
        }
    if (b.count >= CAPACITY) {
        state.stage = 3;
        return;
    }
    b.paths[b.count++] = path;
}
DEVICE void choose(Beam &state, u32 bucket, bool rnnt) {
    Bucket &b = state.buckets[bucket];
    Rank rank;
    rank.reset();
    // Rank duration paths on the same grid as beam.wgsl. In a tie the
    // most recent entry wins. Path mass and the pruning threshold stay exact.
    for (u32 i = 0; i < b.count; i++) {
        float score = b.paths[i].score;
        rank.insert(rnnt ? score : nearbyintf(score * ASR_SCALE), rnnt ? i : b.count - 1 - i);
    }
    float cutoff = NEG;
    u32 count = 0;
    for (u32 i = 0; i < min(PATHS, b.count); i++) {
        if (rank.id[i] == NO_TOKEN) {
            state.stage = 3;
            return;
        }
        Path p = b.paths[rnnt ? rank.id[i] : b.count - 1 - rank.id[i]];
        if (!rnnt) {
            if (i == 0)
                cutoff = p.score - ASR_GAP;
            else if (p.score < cutoff)
                continue;
        }
        bool merged = false;
        if (rnnt)
            for (u32 j = 0; j < count; j++) {
                Path &other = state.live[j];
                if (equal_text(state, other, p)) {
                    other.score = add_mass(other.score, p.score);
                    merged = true;
                    break;
                }
            }
        if (!merged)
            state.live[count++] = p;
    }
    b.count = 0;
    state.count = count;
    state.which = 0;
}
DEVICE void write_path(const Beam &state, const Path &path, u32 *output) {
    u32 node = path.head;
    for (u32 n = path.length; n > 0; n--) {
        Node entry = state.history[node];
        output[n] = entry.token;
        node = entry.parent;
    }
    output[0] = path.length + 1;
}
DEVICE void publish(Beam &state, u32 n, u32 *output, bool rnnt) {
    if (rnnt)
        choose(state, n % 5, true);
    Bucket &b = state.buckets[n % 5];
    const Path *paths = rnnt ? state.live : b.paths;
    u32 count = rnnt ? state.count : b.count;
    if (!count || state.stage != 1) {
        state.stage = 3;
        return;
    }
    float mass[2] = {NEG, NEG}, high[2] = {NEG, NEG};
    u32 best[2] = {};
    Rank spoken;
    spoken.reset();
    for (u32 k = 0; k < count; k++) {
        const Path &h = paths[k];
        u32 voice = h.spoken;
        mass[voice] = add_mass(mass[voice], h.score);
        if (voice)
            spoken.insert(h.score, k);
        if (h.score > high[voice]) {
            high[voice] = h.score;
            best[voice] = k;
        }
    }
    const Path &winner = paths[best[mass[1] > mass[0]]];
    if (winner.length >= ASR_BEAM) {
        state.stage = 3;
        return;
    }
    write_path(state, winner, output);
    if (winner.spoken) {
        u32 used = winner.length + 1;
        for (u32 i = 1; i < PATHS; i++) {
            if (spoken.id[i] == NO_TOKEN)
                break;
            const Path &p = paths[spoken.id[i]];
            if (used + 2 + p.length > ASR_BEAM)
                break;
            output[used] = __float_as_uint(winner.score - p.score);
            write_path(state, p, output + used + 1);
            used += p.length + 2;
            output[0] = (i << 16) | (winner.length + 1);
        }
    }
    state.stage = 2;
}
// The predictor depends on the emitted tokens, not the acoustic frame or
// accumulated path score. Different durations often revisit the same prefix.
// Keep an index into the existing prediction ring for this block only.
struct PrefixCache {
    u32 recent[64];
    Path owner[INITIAL];
};

DEVICE void next_task(Beam &state, Work &s, PrefixCache &cache, u32 n, u32 *output, bool rnnt) {
    s.frame = NO_TOKEN;
    if (!state.stage) {
        state.stage = 1;
        state.count = 1;
        state.live[0] = {0, 0, 0, INITIAL, 0.f, 0, 0, 1};
    }
    if (state.stage != 1)
        return;
    while (state.which >= state.count) {
        if (state.buckets[5].count) {
            state.round++;
            choose(state, 5, rnnt);
        } else {
            state.frame++;
            state.round = 0;
            if (state.frame >= n) {
                publish(state, n, output, rnnt);
                return;
            }
            choose(state, state.frame % 5, rnnt);
        }
        if (state.stage != 1)
            return;
    }
    const Path &h = state.live[state.which];
    s.slot = ((state.frame % 5) * 6 + state.round) * PATHS + state.which;
    s.frame = state.frame;
    s.pending = h.pending;
    s.source = h.prior;
    s.prefix = h.prefix;
    const u32 key = (h.hash ^ (h.hash >> 16)) & 63u;
    const u32 slot = cache.recent[key];
    // A ring slot can be overwritten by another prefix, and hashes can
    // collide. Always compare the actual token chain before reusing a state.
    if (s.pending && slot < INITIAL && equal_text(state, h, cache.owner[slot])) {
        s.source = slot;
        s.pending = 0;
    }
    cache.recent[key] = s.slot;
    cache.owner[s.slot] = h;
    if (!s.pending)
        return;
    u32 head = h.head;
    for (int i = 5; i >= 0; i--) {
        const Node e = state.history[head];
        s.ctx.token[i] = e.token & ID_MASK;
        head = e.parent;
    }
}
DEVICE void expand(Beam &state, Work &s, const Layout &layout, u32 n, const u32 *m, const u32 *rules) {
    const Path &h = state.live[state.which];
    const float base = h.score - logf(s.sums[0]);
    const Rank &top = s.ranks[0];
    Rank paths;
    paths.reset();
    if (layout.kind) {
        float sum = 0.f;
        for (int j = 0; j < 5; j++)
            sum += expf(fminf(80.f, fmaxf(-80.f, s.durations[j])));
        float normal = logf(sum);
        for (u32 i = 0; i < PATHS; i++)
            for (u32 j = (top.id[i] == 0); j < 5; j++) {
                paths.insert(base + top.score[i] + s.durations[j] - normal, (i << 4) | j);
            }
    } else {
        for (u32 i = 0; i < PATHS; i++) {
            paths.score[i] = top.score[i] + base;
            paths.id[i] = (i << 4) | 1;
        }
    }
    for (u32 z = 0; z < PATHS; z++) {
        const u32 i = paths.id[z] >> 4;
        if (i >= PATHS || top.id[i] >= layout.vocab) {
            state.stage = 3;
            return;
        }
        const u32 id = top.id[i], jump = paths.id[z] & 15;
        Path child = h;
        child.score = paths.score[z];
        child.prior = s.slot;
        child.pending = id != 0;
        if (id) {
            Edge e = hint(rules, layout.vocab, h.prefix, id);
            child.prefix = e.next;
            child.spoken |= m[layout.spoken + id];
            child.hash = h.hash * 16777619u + id;
            child.length++;
            const float second = rules ? s.raw[0].other : top.score[top.id[1] == 0 ? 2 : 1];
            const u32 score = i == 0 ? margin(top.score[0] - e.bonus, second, s.blank) : 0;
            if (state.nodes >= NODE_LIMIT) {
                state.stage = 3;
                return;
            }
            child.head = ++state.nodes;
            state.history[child.head] = {h.head, (score << 25) | (s.frame << ASR_ID_BITS) | id};
        }
        if (!jump && state.round < 5)
            stage(state, 5, child, layout.kind != 0);
        else {
            u32 next = min(n, s.frame + max(1u, jump));
            if (next == n && !(child.prefix & 0x1000000u))
                child.score -= float((child.prefix >> 16) & 255) / 32.f;
            stage(state, next % 5, child, layout.kind != 0);
        }
    }
    state.which++;
}

// Bound register pressure in the fused predictor and joiner.
extern "C" __global__ void __launch_bounds__(256, 3)
    asr_refine(const u32 *m, const Layout *layout, const float *initial, const float *features,
               const u32 *spans, u32 *tokens, Beam *beams) {
    __shared__ Work s;
    __shared__ PrefixCache cache;
    u32 id = blockIdx.x, lane = threadIdx.x;
    if (lane < 64)
        cache.recent[lane] = INITIAL;
    Beam &state = beams[id];
    const Layout &p = *layout;
    u32 n = spans[2 * id + 1] & 65535;
    const u32 *rules = spans[2 * id + 1] > 65535 ? spans + ASR_HINTS : nullptr;
    u32 *output = tokens + id * ASR_BEAM;
    features += spans[2 * id];
    if (!lane)
        s.frame = state.stage;
    __syncthreads();
    if (s.frame > 1)
        return;
    if (!s.frame && !valid(features, n))
        return;
    __syncthreads();
    for (int i = 0; i < 96; i++) {
        if (!lane)
            next_task(state, s, cache, n, output, p.kind == 0);
        __syncthreads();
        if (s.frame == NO_TOKEN)
            return;
        Prediction &src = state.pred[s.source];
        Prediction &dst = state.pred[s.slot];
        if (s.pending)
            predict(m, p, s, initial, src, dst);
        else {
            for (u32 j = lane; j < 512; j += 256) {
                if (p.kind == 1) {
                    dst.hidden[j] = src.hidden[j];
                    dst.cell[j] = src.cell[j];
                }
                dst.y[j] = src.y[j];
            }
        }
        joiner<true>(m, p, s, features + s.frame * 512, dst, rules);
        if (!lane)
            expand(state, s, p, n, m, rules);
        __syncthreads();
    }
}
