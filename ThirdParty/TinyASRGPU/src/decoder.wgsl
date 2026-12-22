// A workgroup owns one independent recording. Each of the 256 threads
// maintains two of its 512 hidden units. No sequence shares recurrent state.
// Model offsets count 32-bit words. Decode pairs of binary16 weights
// in registers. Biases, embeddings and the scaled projection stay f32.
struct Layout {
    vocab:u32, logits:u32, duration:u32, recurrent:u32,
    projection:u32, decoder:u32, logits_bias:u32, duration_bias:u32,
    projection_bias:u32, decoder_bias:u32, conv:u32, language:u32,
    embedding:u32, ih:u32, ih_bias:u32, kind:u32,
    dw:u32, dw_bias:u32, input_matrix:u32, input_bias:u32,
    output_matrix:u32, output_bias:u32, scale:u32, reserved:u32,
}
// The host supplies ID_BITS, MAX_FRAMES and both output strides. Both
// decoders store the same timed token format, independent of beam width.
const ID_MASK = (1u<<ID_BITS)-1u;
fn timed_token(id:u32, frame:u32, margin:u32)->u32 {
    return (margin<<25u)|(frame<<ID_BITS)|id;
}

// One bounded slice of the search at a time, even on long runs of
// zero-duration tokens. Each dispatch resumes only unfinished sequences.
struct Sequence {
    cursor:vec4u,
    context:array<u32, 6>,
    pad:vec2u,
    hidden:array<f32, 512>,
    cell:array<f32, 512>,
    prediction:array<f32, 512>,
}
@group(0) @binding(0) var<storage, read> model:array<vec2u>;
@group(0) @binding(1) var<storage, read> features:array<f32>;
@group(0) @binding(2) var<storage, read> spans:array<u32>;
@group(0) @binding(3) var<storage, read_write> tokens:array<u32>;
@group(0) @binding(4) var<storage, read_write> initial:array<f32>;
@group(0) @binding(5) var<uniform> params:Layout;
@group(0) @binding(6) var<storage, read_write> sequences:array<Sequence>;

var<workgroup> input:array<vec4f,128>;
var<workgroup> hidden:array<f32,512>;
var<workgroup> tmp:array<f32,512>;
// Both leading raw (logit, ID) pairs may belong to the same lane.
// Keep personal hints separate so they cannot increase a raw margin.
var<workgroup> best:array<vec4f,256>;
var<workgroup> biased:array<vec2f,256>;
var<workgroup> blank:f32;
var<workgroup> durations:array<f32,5>;
var<workgroup> action:vec2u;
var<workgroup> length:u32;
var<workgroup> cursor:vec4u;
var<workgroup> validity:atomic<u32>;

fn value(i:u32)->f32 { return bitcast<vec2f>(model[i/2])[i%2]; }
fn vector(i:u32)->vec4f { return bitcast<vec4f>(vec4u(model[2*i],model[2*i+1])); }
fn weights(i:u32, full:bool)->vec4f {
    if full { return vector(i); }
    let w = model[i];
    return vec4f(unpack2x16float(w.x),unpack2x16float(w.y));
}
fn dot_row(offset:u32, row:u32, rows:u32, blocks:u32, full:bool)->f32 {
    let start = select(offset/2,offset/4,full) + row;
    var a = vec4f(0.);
    var b = vec4f(0.);
    var c = vec4f(0.);
    var d = vec4f(0.);
    for (var k=0u; k<blocks; k+=4) {
        a += weights(start+ k   *rows,full)*input[k];
        b += weights(start+(k+1)*rows,full)*input[k+1];
        c += weights(start+(k+2)*rows,full)*input[k+2];
        d += weights(start+(k+3)*rows,full)*input[k+3];
    }
    let z = (a+b)+(c+d);
    return z.x+z.y+z.z+z.w;
}
fn product(offset:u32, row:u32, rows:u32, blocks:u32)->f32 {
    return dot_row(offset,row,rows,blocks,false);
}
fn sigmoid(x:f32)->f32 { return 1./(1.+exp(-x)); }
fn soft(x:f32)->f32 { return tanh(clamp(x,-10.,10.)); }

// Input-to-gate projection depends on the checkpoint and token only.
@compute @workgroup_size(256)
fn prepare(@builtin(workgroup_id) group:vec3u, @builtin(local_invocation_index) lane:u32) {
    if lane<128u { input[lane] = vector(params.embedding/4+group.y*128+lane); }
    workgroupBarrier();
    let j = group.x*256+lane;
    initial[group.y*2048+j] = product(params.ih, j, 2048u, 128u) + value(params.ih_bias+j);
}

fn lstm(j:u32, token:u32, cell:f32)->vec2f {
    let offset = token*2048+j;
    let i = product(params.recurrent, j, 2048u, 128u) + initial[offset];
    let f = product(params.recurrent, j+512, 2048u, 128u) + initial[offset+512];
    let g = product(params.recurrent, j+1024, 2048u, 128u) + initial[offset+1024];
    let o = product(params.recurrent, j+1536, 2048u, 128u) + initial[offset+1536];
    let c = sigmoid(f)*cell + sigmoid(i)*soft(g);
    return vec2f(c, sigmoid(o)*soft(c));
}

fn conv(j:u32, prev:u32, token:u32)->f32 {
    let w = params.conv+j*8;
    let pos = params.embedding/4+j/4;
    let e0 = vector(pos+prev*128);
    let e1 = vector(pos+token*128);
    var sum = 0.;
    for (var i=0u; i<4; i++) {
        sum += e0[i]*value(w+2*i)+e1[i]*value(w+2*i+1);
    }
    return max(sum,0.);
}

fn recurrent_projection(j:u32, prev:u32, token:u32)->f32 {
    let h = dot_row(params.projection,j,512u,128u,true)+value(params.projection_bias+j);
    return conv(j,prev,token)+h+value(params.language+j);
}

// Zapformer uses four overlapping three-token convolutions, then a
// depthwise filter and a gated projection. Return the residual as well.
fn convolution(j:u32, ctx:array<u32,6>)->vec2f {
    var dw = value(params.dw_bias+j);
    var last = 0.;
    for (var tap=0u; tap<4; tap++) {
        var sum = 0.;
        for (var c=0u; c<4; c++) {
            for (var k=0u; k<3; k++) {
                let x = value(params.embedding+ctx[tap+k]*512+j/4*4+c);
                sum += x*value(params.conv+(j*4+c)*3+k);
            }
        }
        last = max(sum,0.);
        dw += value(params.dw+j*4+tap)*last;
    }
    return vec2f(dw,last);
}
fn conv_out(j:u32, last:f32)->f32 {
    let y = product(params.output_matrix,j,512u,64u)+value(params.output_bias+j);
    return last+value(params.scale)*y+value(params.language+j);
}

// Finish all readers before replacing their shared matrix input.
fn reuse(lane:u32, from_state:bool) {
    workgroupBarrier();
    if lane<128u {
        let i=lane*4u;
        if from_state {
            input[lane]=vec4f(hidden[i],hidden[i+1],hidden[i+2],hidden[i+3]);
        } else {
            input[lane]=vec4f(tmp[i],tmp[i+1],tmp[i+2],tmp[i+3]);
        }
    }
    workgroupBarrier();
}
fn two(a:vec2f,b:vec2f)->vec2f {
    return vec2f(max(a.x,b.x),max(min(a.x,b.x),max(a.y,b.y)));
}
fn leads(b:vec2f,a:vec2f)->bool {
    return b.x>a.x || (b.x==a.x && b.y<a.y);
}
fn winner(a:vec4f,b:vec4f)->vec4f {
    let right=leads(b.xy,a.xy);
    let high=select(a,b,right);
    let low=select(b.xy,a.xy,right);
    return vec4f(high.xy,select(high.zw,low,leads(low,high.zw)));
}
fn word_margin(raw:f32,runner:f32)->u32 {
    return select(0u,u32(clamp((raw-runner)*8.+.5,0.,127.)),raw>blank);
}

// See decoder/context.rs. Active token rules and a compressed list of
// non-default transitions follow the 96 pairs of frame ranges.
fn hint(state:u32, token:u32)->vec2u {
    let rule=spans[192u+token];
    if (rule&0x4000000u)!=0u {return vec2u(state,0u);}
    let boundary=(rule&0x2000000u)!=0u;
    let id=state&65535u;
    var next=select(1u,rule&0x1ffffffu,id==0u || boundary);
    if id>1u {
        let at=192u+params.vocab+id;
        var lo=spans[at];
        var hi=spans[at+1u];
        while lo<hi {
            let k=lo+((hi-lo)/4u)*2u;
            let key=spans[192u+k];
            if key==token {
                next=spans[193u+k];
                break;
            }
            if key<token {lo=k+2u;} else {hi=k;}
        }
    }
    let old=select((state>>16u)&255u,0u,boundary && (state&0x1000000u)!=0u);
    return vec2u(next,bitcast<u32>(f32((next>>16u)&255u)-f32(old)));
}

fn prediction(lane:u32, ctx:array<u32,6>, prior:vec2f)->vec4f {
    let hi=lane+256;
    var cells=prior;
    var y=vec2f(0.);
    if PREDICTOR_KIND==1u {
        reuse(lane,true);
        let a=lstm(lane,ctx[5],cells.x);
        let b=lstm(hi,ctx[5],cells.y);
        cells=vec2f(a.x,b.x);
        hidden[lane]=a.y;
        hidden[hi]=b.y;
        reuse(lane,true);
        tmp[lane]=recurrent_projection(lane,ctx[4],ctx[5]);
        tmp[hi]=recurrent_projection(hi,ctx[4],ctx[5]);
    } else if PREDICTOR_KIND==2u {
        let a=convolution(lane,ctx);
        let b=convolution(hi,ctx);
        tmp[lane]=a.x;
        tmp[hi]=b.x;
        reuse(lane,false);
        let v=product(params.input_matrix,lane,512u,128u)+value(params.input_bias+lane);
        let g=product(params.input_matrix,hi,512u,128u)+value(params.input_bias+hi);
        tmp[lane]=v*(g*sigmoid(g));
        reuse(lane,false);
        tmp[lane]=conv_out(lane,a.y);
        tmp[hi]=conv_out(hi,b.y);
    } else {
        tmp[lane]=conv(lane,ctx[4],ctx[5])+value(params.language+lane);
        tmp[hi]=conv(hi,ctx[4],ctx[5])+value(params.language+hi);
    }
    reuse(lane,false);
    y=vec2f(product(params.decoder,lane,512u,128u)+value(params.decoder_bias+lane),
            product(params.decoder,hi,512u,128u)+value(params.decoder_bias+hi));
    workgroupBarrier();
    return vec4f(cells,y);
}

@compute @workgroup_size(256)
fn search(@builtin(workgroup_id) group:vec3u, @builtin(local_invocation_index) lane:u32) {
    let seq = group.x;
    let chunk = vec2u(spans[2u*seq],spans[2u*seq+1u]);
    let contextual = chunk.y>65535u;
    var prefix=sequences[seq].pad.x;
    let offset = seq*GREEDY_STRIDE;
    if lane==0u {
        length = chunk.y&65535u;
        cursor = sequences[seq].cursor;
    }
    let n = workgroupUniformLoad(&length);
    let saved = workgroupUniformLoad(&cursor);
    if saved.x>=n { return; }
    // Avoid accepting a damaged all-zero or non-finite encoder readout.
    if saved.x==0u && saved.y==0u {
        var flags = 0u;
        for (var j=lane; j<n*512; j+=256) {
            let bits = bitcast<u32>(features[chunk.x+j]) & 0x7fffffffu;
            flags |= select(0u,1u,bits!=0u) | select(0u,2u,bits>=0x7f800000u);
        }
        atomicOr(&validity,flags);
        workgroupBarrier();
        if lane==0u {
            tokens[offset]=0u;
            action=vec2u(atomicLoad(&validity),0u);
        }
        if workgroupUniformLoad(&action).x!=1u { return; }
    }
    let hi=lane+256;
    hidden[lane]=sequences[seq].hidden[lane];
    hidden[hi]=sequences[seq].hidden[hi];
    var y=vec2f(sequences[seq].prediction[lane],sequences[seq].prediction[hi]);
    var cells=vec2f(sequences[seq].cell[lane],sequences[seq].cell[hi]);
    var ctx=sequences[seq].context;
    var position=saved.x;
    var emitted=saved.y;
    var repeats=saved.z;
    var update=saved.w==0u;
    for (var iteration=0u; iteration<96u; iteration++) {
        if position>=n { break; }
        if update {
            let advanced=prediction(lane,ctx,cells);
            cells=advanced.xy;
            y=advanced.zw;
        }
        let col=chunk.x+position*512+lane;
        tmp[lane]=soft(features[col]+y.x);
        tmp[hi]=soft(features[col+256]+y.y);
        reuse(lane,false);
        var v=vec4f(-1e30,0.,-1e30,0.);
        var hinted=v.xy;
        for (var j=lane; j<params.vocab; j+=256) {
            let raw=product(params.logits,j,params.vocab,128u)+value(params.logits_bias+j);
            var score=raw;
            if contextual {score+=bitcast<f32>(hint(prefix,j).y)/32.;}
            if j==0u { blank=score; } else {
                v=winner(v,vec4f(raw,f32(j),-1e30,0.));
                if contextual && score>hinted.x {hinted=vec2f(score,f32(j));}
            }
        }
        if lane<5u && PREDICTOR_KIND!=0u {
            durations[lane]=product(params.duration,lane,5u,128u)+value(params.duration_bias+lane);
        }
        best[lane]=v;
        if contextual {biased[lane]=hinted;}
        workgroupBarrier();
        for (var size=128u; size>0u; size/=2) {
            if lane<size {
                best[lane]=winner(best[lane],best[lane+size]);
                if contextual && leads(biased[lane+size],biased[lane]) {biased[lane]=biased[lane+size];}
            }
            workgroupBarrier();
        }
        if lane==0u {
            var top=best[0].xy;
            if contextual {top=biased[0];}
            let id=select(u32(top.y),0u,blank>=top.x);
            var step=select(0u,1u,id==0u);
            if PREDICTOR_KIND!=0u {
                for (var k=step+1u; k<5u; k++) {
                    if durations[k]>durations[step] { step=k; }
                }
            }
            action=vec2u(id,step);
        }
        let result=workgroupUniformLoad(&action);
        var jump=result.y;
        update=result.x!=0u;
        if update {
            var bonus=0.;
            if contextual {
                let step=hint(prefix,result.x);
                prefix=step.x;
                bonus=bitcast<f32>(step.y)/32.;
            }
            if lane==0u {
                let raw=result.x==u32(best[0].y);
                let margin=select(0u,word_margin(best[0].x,best[0].z),raw);
                tokens[offset+1+emitted]=timed_token(result.x,position,margin);
                // Reuse the unused tail in reverse. Extremely dense windows
                // may overwrite it with primary tokens and use only those.
                if emitted<GREEDY_STRIDE/2u {
                    tokens[offset+GREEDY_STRIDE-1u-emitted]=select(0u,u32(best[0].w),raw && bonus==0.);
                }
            }
            emitted++;
            for (var k=0u; k<5; k++) { ctx[k]=ctx[k+1]; }
            ctx[5]=result.x;
        }
        repeats=select(0u,repeats+1u,jump==0u);
        if repeats==select(5u,3u,PREDICTOR_KIND==0u) { jump=1u; repeats=0u; }
        position+=jump;
    }
    if lane==0u {
        if position>=n { tokens[offset]=emitted+1u; }
        sequences[seq].cursor=vec4u(position,emitted,repeats,select(1u,0u,update));
        sequences[seq].context=ctx;
        sequences[seq].pad.x=prefix;
    }
    if position<n {
        sequences[seq].hidden[lane]=hidden[lane];
        sequences[seq].hidden[hi]=hidden[hi];
        sequences[seq].prediction[lane]=y.x;
        sequences[seq].prediction[hi]=y.y;
        sequences[seq].cell[lane]=cells.x;
        sequences[seq].cell[hi]=cells.y;
    }
}
