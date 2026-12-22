// All addresses count scalar elements. Only aligned vec4 stores are used.
// Weights are pairs of binary16, so shader-f16 is not required.
struct Params {
    x: u32, y: u32, z: u32, dst: u32,
    rows: u32, cols: u32, k: u32, src_rows: u32,
    a: u32, b: u32, c: u32, d: u32,
    e: u32, f: u32, g: u32, h: u32,
}
@group(0) @binding(0) var<storage, read_write> arena: array<vec4f>;
@group(0) @binding(1) var<storage, read> weights: array<vec2u>;
// Z selects an independent recording with its own addresses and exact shapes.
// All lanes in a workgroup see the same bounds, including at barriers.
@group(0) @binding(2) var<uniform> windows: array<Params, 12>;

fn read4(i: u32) -> vec4f { return arena[i / 4]; }
fn scalar(i: u32) -> f32 { return read4(i)[i % 4]; }
fn unpack_weight(packed: vec2u) -> vec4f {
    return vec4f(unpack2x16float(packed.x), unpack2x16float(packed.y));
}
fn weight(i: u32) -> vec4f { return unpack_weight(weights[i / 4]); }
fn coeff(i: u32) -> f32 { return weight(i)[i % 4]; }
fn store(p: Params, i: u32, v: vec4f) { arena[(p.dst + i) / 4] = v; }
fn swoosh(v: vec4f, left: bool) -> vec4f {
    let u = v - select(1., 4., left);
    return max(u, vec4f(0.)) + log(1. + exp(-abs(u))) - 0.08 * v - select(0.3132617, 0.035, left);
}

// The first 3×3 convolution has just nine inputs. Accumulate them in
// training order without storing padded patches or launching empty tiles.
@compute @workgroup_size(64)
fn input_conv(@builtin(global_invocation_id) id: vec3u) {
    let p = windows[id.z];
    let i = id.x * 4;
    if i >= p.rows * p.cols { return; }
    let row = i / p.cols;
    let col = i % p.cols;
    let f = row % p.k;
    var s = vec4f(0.);
    for (var j = 0u; j < 3; j++) {
        let x = p.x + row + j*p.k;
        let w = p.a + col + j*3*p.cols;
        if f > 0 { s = fma(vec4f(scalar(x-1)), weight(w), s); }
        s = fma(vec4f(scalar(x)), weight(w+p.cols), s);
        if f+1 < p.k { s = fma(vec4f(scalar(x+1)), weight(w+2*p.cols), s); }
    }
    finish_linear(p, row, col, s);
}

// Subsequent convolutions have aligned channels and no padding.
@compute @workgroup_size(64)
fn patches(@builtin(global_invocation_id) id: vec3u) {
    let p = windows[id.z];
    let i = id.x * 4;
    if i >= p.rows * p.cols { return; }
    let freq = p.a;
    let cin = p.b;
    let fo = (freq - 3) / p.d + 1;
    let t = (i / p.cols / fo) * p.c;
    let f = (i / p.cols % fo) * p.d;
    let col = i % p.cols;
    let tap = col / cin;
    store(p, i, read4(p.x + ((t + tap/3)*freq + f + tap%3)*cin + col%cin));
}

var<workgroup> packed_w: array<vec2u, 128>;
var<workgroup> tile_x: array<vec4f, 256>;

fn finish_linear(p: Params, row: u32, col: u32, sums: vec4f) {
    if row >= p.rows || col >= p.cols { return; }
    let i = row * p.cols + col;
    var y = sums + weight(p.b + col);
    if p.c == 1 || p.c == 2 { y = swoosh(y, p.c == 1); }
    if p.c == 3 { y += read4(p.y + i); }
    if p.c == 4 {
        let u = 4. * y - 1.;
        y = 0.25 * (max(u, vec4f(0.)) + log(1. + exp(-abs(u)))) - 0.08*y - 0.07831542;
    }
    if p.c == 5 { y /= 1. + exp(-y); }
    if p.c == 6 { y = 3. * sums + weight(p.b + col); }
    store(p, i, y);
}

// Each lane produces four columns in up to four rows, 16 rows apart.
// The caller passes a constant row count so short tiles can omit unused
// loads and accumulators while retaining the same f32 operation order.
fn linear_tile(p: Params, block: vec3u, lid: vec3u, count: u32) {
    let row = block.y*64 + lid.y;
    let col = block.x*32 + lid.x*4;
    let lane = lid.y*8 + lid.x;
    var s0: vec4f;
    var s1: vec4f;
    var s2: vec4f;
    var s3: vec4f;
    for (var base = 0u; base < p.k; base += 16) {
        let first = block.y*64 + lane/4;
        let src = p.x + min(base+(lane%4)*4,p.k-4);
        if lane < count*64 {
            tile_x[lane] = read4(src + min(first,p.rows-1)*p.k);
        }
        if lane+128 < count*64 {
            tile_x[lane+128] = read4(src + min(first+32,p.rows-1)*p.k);
        }
        let wk = base + lid.y;
        var packed = vec2u(0u);
        if wk < p.k && col < p.cols { packed = weights[(p.a + wk*p.cols + col)/4]; }
        packed_w[lane] = packed;
        workgroupBarrier();
        for (var j = 0u; j < 4; j++) {
            let offset = lid.y*4 + j;
            let x0 = tile_x[offset];
            var x1: vec4f;
            if count > 1 { x1 = tile_x[offset+64]; }
            var x2: vec4f;
            if count > 2 { x2 = tile_x[offset+128]; }
            var x3: vec4f;
            if count > 3 { x3 = tile_x[offset+192]; }
            for (var k = 0u; k < 4; k++) {
                let w = unpack_weight(packed_w[(j*4+k)*8 + lid.x]);
                s0 = fma(vec4f(x0[k]), w, s0);
                if count > 1 { s1 = fma(vec4f(x1[k]), w, s1); }
                if count > 2 { s2 = fma(vec4f(x2[k]), w, s2); }
                if count > 3 { s3 = fma(vec4f(x3[k]), w, s3); }
            }
        }
        workgroupBarrier();
    }
    finish_linear(p, row, col, s0);
    if count > 1 { finish_linear(p, row+16, col, s1); }
    if count > 2 { finish_linear(p, row+32, col, s2); }
    if count > 3 { finish_linear(p, row+48, col, s3); }
}

@compute @workgroup_size(8, 16)
fn linear(@builtin(workgroup_id) block: vec3u, @builtin(local_invocation_id) lid: vec3u) {
    let p = windows[block.z];
    if block.y*64 >= p.rows { return; }
    // Keep the branch uniform across the workgroup, outside both barriers.
    let remaining = p.rows - block.y*64;
    if remaining <= 16 { linear_tile(p, block, lid, 1); }
    else if remaining <= 32 { linear_tile(p, block, lid, 2); }
    else if remaining <= 48 { linear_tile(p, block, lid, 3); }
    else { linear_tile(p, block, lid, 4); }
}

@compute @workgroup_size(64)
fn convnext(@builtin(global_invocation_id) id: vec3u) {
    let p = windows[id.z];
    let i = id.x * 4;
    if i >= p.rows * p.cols { return; }
    let c = i % p.cols;
    let row = i / p.cols;
    var sum = weight(p.b + c);
    for (var a = 0u; a < 7; a++) {
        let t = row/19 + a - 3;
        if t >= p.rows/19 { continue; }
        for (var b = 0u; b < 7; b++) {
            let f = row%19 + b - 3;
            if f < 19 {
                sum += read4(p.x + (t*19 + f)*p.cols + c) * weight(p.a + (a*7 + b)*p.cols + c);
            }
        }
    }
    store(p, i, sum);
}

var<workgroup> partial: array<f32, 64>;
fn reduce(lane: u32, v: f32, maximum: bool) -> f32 {
    partial[lane] = v;
    workgroupBarrier();
    for (var stride = 32u; stride > 0; stride /= 2) {
        if lane < stride {
            let a = partial[lane];
            let b = partial[lane+stride];
            partial[lane] = select(a+b, max(a,b), maximum);
        }
        workgroupBarrier();
    }
    return workgroupUniformLoad(&partial[0]);
}

@compute @workgroup_size(64)
fn norm(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let p = windows[group.z];
    if group.x >= p.rows { return; }
    let base = group.x * p.cols;
    var sum = 0.;
    for (var j = lane*4; j < p.cols; j += 256) {
        let delta = read4(p.x + base + j) - weight(p.a + j);
        sum += dot(delta, delta);
    }
    let s = coeff(p.b) * inverseSqrt(reduce(lane, sum, false) / f32(p.cols));
    for (var j = lane*4; j < p.cols; j += 256) {
        var v = read4(p.x + base + j) * s;
        if p.d != 0 { v += weight(p.c + j); }
        store(p, base + j, v);
    }
}

@compute @workgroup_size(64)
fn resize(@builtin(global_invocation_id) id: vec3u) {
    let p = windows[id.z];
    let i = id.x * 4;
    if i >= p.rows * p.cols { return; }
    let c = i % p.cols;
    var v = vec4f(0.);
    if c < p.k { v = read4(p.x + (i/p.cols)*p.k + c); }
    store(p, i, v);
}

@compute @workgroup_size(64)
fn downsample(@builtin(global_invocation_id) id: vec3u) {
    let p = windows[id.z];
    let i = id.x * 4;
    if i >= p.rows * p.cols { return; }
    var sum = vec4f(0.);
    for (var j = 0u; j < p.b; j++) {
        let t = min(i/p.cols*p.b + j, p.src_rows - 1);
        sum += read4(p.x + t*p.cols + i%p.cols) * coeff(p.a + j);
    }
    store(p, i, sum);
}

@compute @workgroup_size(64)
fn bypass(@builtin(global_invocation_id) id: vec3u) {
    let p = windows[id.z];
    let i = id.x * 4;
    if i >= p.rows * p.cols { return; }
    let c = i % p.cols;
    let x = read4(p.x + i);
    let y = read4(p.y + i/p.cols/p.b*p.cols + c);
    store(p, i, x + (y - x)*weight(p.a + c));
}

var<workgroup> scores: array<f32, MAX_TIME>;
// One workgroup per query and head, including the learned positional term.
@compute @workgroup_size(64)
fn attention(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let p = windows[group.z];
    if group.x >= p.rows { return; }
    let h = group.x / p.src_rows;
    let row = group.x % p.src_rows;
    let q = p.x + row*p.k + h*p.d;
    let pq = read4(p.x + row*p.k + p.b*2*p.d + h*4);
    var best = -1e30;
    for (var j = lane; j < p.src_rows; j += 64) {
        let k = p.x + j*p.k + (p.b + h)*p.d;
        let rel = p.a + ((p.c + j - row)*p.b + h)*4;
        var s = dot(pq, weight(rel));
        if p.d == 32 {
            for (var b = 0u; b < 32; b += 4) {
                s += dot(read4(q+b), read4(k+b));
            }
        } else {
            var content = 0.;
            for (var b = 0u; b < 48; b += 4) {
                content += dot(read4(q+b), read4(k+b));
            }
            s += content * inverseSqrt(48.);
        }
        scores[j] = s;
        best = max(best, s);
    }
    let highest = reduce(lane, best, true);
    var sum = 0.;
    for (var j = lane; j < p.cols; j += 64) {
        var s = 0.;
        if j < p.src_rows { s = exp(scores[j] - highest); }
        scores[j] = s;
        sum += s;
    }
    let inv = 1. / reduce(lane, sum, false);
    for (var j = lane*4; j < p.cols; j += 256) {
        store(p, group.x*p.cols + j, vec4f(scores[j], scores[j+1], scores[j+2], scores[j+3])*inv);
    }
}

fn finish_mix(p: Params, t: u32, c: u32, value: vec4f) {
    if t >= p.rows { return; }
    var sum = value;
    if p.c != 0 { sum *= read4(p.z + (3*t+2)*p.cols + c); }
    store(p, t*p.cols+c, sum);
}

// Four successive queries share a block of values. Each attention row is
// padded with zeros to a multiple of four by attention(), so the final
// clamped value loads cannot contribute to any sum.
@compute @workgroup_size(64)
fn mix_values(@builtin(global_invocation_id) id: vec3u) {
    let p = windows[id.z];
    let i = id.x * 4;
    let c = i % p.cols;
    let t = (i / p.cols)*4;
    if t >= p.rows { return; }
    let head = c / (p.cols / p.a);
    let base = p.y + (head*p.rows+t)*p.b;
    let last = p.rows-t-1;
    var sum0 = vec4f(0.);
    var sum1 = vec4f(0.);
    var sum2 = vec4f(0.);
    var sum3 = vec4f(0.);
    for (var j = 0u; j < p.rows; j += 4) {
        let v0 = read4(p.x + j*p.cols + c);
        let v1 = read4(p.x + min(j+1,p.rows-1)*p.cols + c);
        let v2 = read4(p.x + min(j+2,p.rows-1)*p.cols + c);
        let v3 = read4(p.x + min(j+3,p.rows-1)*p.cols + c);
        let a0 = read4(base + j);
        let a1 = read4(base + min(1u,last)*p.b + j);
        let a2 = read4(base + min(2u,last)*p.b + j);
        let a3 = read4(base + min(3u,last)*p.b + j);
        sum0 = sum0 + a0.x*v0 + a0.y*v1 + a0.z*v2 + a0.w*v3;
        sum1 = sum1 + a1.x*v0 + a1.y*v1 + a1.z*v2 + a1.w*v3;
        sum2 = sum2 + a2.x*v0 + a2.y*v1 + a2.z*v2 + a2.w*v3;
        sum3 = sum3 + a3.x*v0 + a3.y*v1 + a3.z*v2 + a3.w*v3;
    }
    finish_mix(p, t, c, sum0);
    finish_mix(p, t+1, c, sum1);
    finish_mix(p, t+2, c, sum2);
    finish_mix(p, t+3, c, sum3);
}

@compute @workgroup_size(64)
fn gate(@builtin(global_invocation_id) id: vec3u) {
    let p = windows[id.z];
    let i = id.x * 4;
    if i >= p.rows * p.cols { return; }
    let base = p.x + (i/p.cols)*p.k + i%p.cols;
    let u = read4(base);
    let v = read4(base + p.cols);
    if p.a != 0 {
        store(p, i, tanh(clamp(u,vec4f(-10.),vec4f(10.))) * v);
    } else {
        store(p, i, u / (1. + exp(-v)));
    }
}

@compute @workgroup_size(64)
fn depthwise(@builtin(global_invocation_id) id: vec3u) {
    let p = windows[id.z];
    let i = id.x * 4;
    if i >= p.rows * p.cols { return; }
    let j = i % p.cols;
    let t = i / p.cols;
    let taps = p.f;
    var causal = weight(p.c + j);
    var centered = weight(p.d + j);
    for (var a = 0u; a < taps; a++) {
        let row = t + a - taps/2;
        if row < p.rows {
            let x = read4(p.x + row*p.cols + j);
            if a <= taps/2 { causal += weight(p.a + a*p.cols + j)*x; }
            centered += weight(p.b + a*p.cols + j)*x;
        }
    }
    var scale = vec4f(1.);
    if t < taps { scale += weight(p.e + t*p.cols + j); }
    if t+taps >= p.rows { scale += weight(p.e + (t+2*taps-p.rows)*p.cols + j); }
    store(p, i, swoosh(causal + centered*scale, false));
}

@compute @workgroup_size(64)
fn concat(@builtin(global_invocation_id) id: vec3u) {
    let p = windows[id.z];
    let i = id.x*4;
    if i >= p.rows * p.cols { return; }
    let c = i % 512;
    let t = i / 512;
    if c < 256 { store(p, i, read4(p.x + t*256 + c)); }
    else if c < 384 { store(p, i, read4(p.y + t*384 + c)); }
    else { store(p, i, read4(p.z + i)); }
}

// Zapformer. The final real frame is repeated to a multiple of four.
@compute @workgroup_size(64)
fn embed_pad(@builtin(global_invocation_id) id: vec3u) {
    let p = windows[id.z];
    let i = id.x * 4;
    if i >= p.rows*p.cols { return; }
    let c = i % p.cols;
    let src = min(i/p.cols, p.src_rows-1)*p.cols + c;
    store(p, i, read4(p.x + src)*0.15 + weight(p.a + c));
}

@compute @workgroup_size(64)
fn scaled(@builtin(global_invocation_id) id: vec3u) {
    let p = windows[id.z];
    let i = id.x * 4;
    if i >= p.rows*p.cols { return; }
    var v = read4(p.x + i) * coeff(p.a);
    if p.b != 0 { v += read4(p.y + i); }
    store(p, i, v);
}

@compute @workgroup_size(64)
fn rms(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let p = windows[group.z];
    if group.x >= p.rows { return; }
    let base = group.x * p.cols;
    var sum = 0.;
    for (var j = lane*4; j < p.cols; j += 256) {
        let x = read4(p.x + base + j);
        sum += dot(x, x);
    }
    let eps = coeff(p.b);
    let gain = coeff(p.a) * inverseSqrt(reduce(lane, sum, false)/f32(p.cols) + max(eps*eps, 1e-12));
    for (var j = lane*4; j < p.cols; j += 256) {
        store(p, base+j, read4(p.x + base + j) * gain);
    }
}

fn blended(p: Params, i: u32) -> vec4f {
    let orig = read4(p.y + i);
    return orig + 0.25*(read4(p.x + i) - orig);
}

// Independent workgroups cannot synchronize across rows. Materialize
// one mean square per frame, then reduce its prefix in the next dispatch.
@compute @workgroup_size(64)
fn energy(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let p = windows[group.z];
    if group.x >= p.rows { return; }
    var sum = 0.;
    for (var j = lane*4; j < p.k; j += 256) {
        let x = blended(p, group.x*p.k + j);
        sum += dot(x, x);
    }
    let avg = reduce(lane, sum, false) / f32(p.k);
    if lane == 0 { store(p, group.x*4, vec4f(avg, 0., 0., 0.)); }
}

@compute @workgroup_size(64)
fn causal_norm(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let p = windows[group.z];
    if group.x >= p.rows { return; }
    var sum = 0.;
    for (var j = lane; j <= group.x; j += 64) {
        sum += scalar(p.z + j*4);
    }
    let frames = 100. * abs(coeff(p.c));
    let r = coeff(p.d);
    let total = frames*r*r + reduce(lane, sum, false);
    let gain = coeff(p.a)*sqrt((frames+f32(group.x+1))/max(total, 1e-12)) + coeff(p.b);
    for (var j = lane*4; j < p.cols; j += 256) {
        let i = group.x*p.cols + j;
        store(p, i, clamp(blended(p, i)*gain, vec4f(-5.), vec4f(5.)));
    }
}

// The attention and convolution branches share a causal weighted mean.
// Amortize the prefix over eight output frames per invocation.
@compute @workgroup_size(64)
fn weighted(@builtin(global_invocation_id) id: vec3u) {
    let p = windows[id.z];
    let first = (id.x*4 / p.cols)*8;
    if first >= p.rows { return; }
    let c = (id.x*4) % p.cols;
    var prefix = vec4f(0.);
    for (var i = 0u; i < first; i++) {
        prefix += read4(p.x + i*p.k + c);
    }
    let mean = weight(p.a+c);
    for (var i = first; i < min(first+8, p.rows); i++) {
        let base = p.x + i*p.k + c;
        prefix += read4(base);
        let wm = prefix * (1./f32(i+1)) * mean;
        let dst = i*p.cols + c;
        var v = vec4f(0.);
        if p.c != 0 {
            for (var tap = 30-min(i,30u); tap < 31; tap++) {
                v += read4(p.x + (i+tap-30)*p.k + c)*weight(p.b + tap*p.cols + c);
            }
            v = (v + wm) / (1. + exp(-read4(base + p.cols)));
            v /= 1. + exp(-v);
        } else {
            v = (read4(p.y + dst) + wm) / (1. + exp(-read4(p.z + (3*i+2)*p.cols + c)));
        }
        store(p, dst, v);
    }
}
