
// Beam search uses the same compact vocabulary, predictor and joiner as
// one-best search. One workgroup owns one window. Frame buckets form a
// five-slot ring because no duration crosses more than four frames.
struct PathState {
    head:u32, hash:u32, prefix:u32, prior:u32,
    score:f32, length:u32, spoken:u32, pending:u32,
}
struct Bucket {
    count:u32,
    paths:array<PathState,384>,
}
struct Prediction {
    hidden:array<f32,512>,
    cell:array<f32,512>,
    y:array<f32,512>,
}
struct BeamState {
    stage:u32, frame:u32, round_id:u32, nodes:u32,
    live:array<PathState,4>,
    available:u32, which:u32,
    buckets:array<Bucket,6>,
    // A history node points at its parent and packs a token, frame and
    // review margin. 400 frames × 6 zero-duration rounds × 4 × 4.
    history:array<vec2u,38401>,
    predictors:array<Prediction,121>,
}
@group(0) @binding(7) var<storage,read_write> beams:array<BeamState>;
var<private> win:u32;
var<workgroup> ctx_beam:array<u32,6>;
var<workgroup> best_scores:array<vec4f,256>;
var<workgroup> best_choices:array<vec4u,256>;
var<workgroup> runner:array<f32,256>;

fn add_mass(a:f32,b:f32)->f32 {
    return max(a,b)+log(1.+exp(-abs(a-b)));
}
fn same_text(left:u32,right:u32)->bool {
    var i=left;
    var j=right;
    while i!=j {
        let a=beams[win].history[i];
        let b=beams[win].history[j];
        if (a.y&65535u)!=(b.y&65535u) {return false;}
        i=a.x;
        j=b.x;
    }
    return true;
}
fn stage_path(bucket:u32,path:PathState) {
    let count=beams[win].buckets[bucket].count;
    if params.kind!=0u {
        for(var k=0u;k<count;k++){
            let old=beams[win].buckets[bucket].paths[k];
            if old.hash==path.hash && old.length==path.length && same_text(old.head,path.head) {
                if path.score>old.score {beams[win].buckets[bucket].paths[k]=path;}
                beams[win].buckets[bucket].paths[k].score=add_mass(old.score,path.score);
                return;
            }
        }
    }
    if count>=384u {beams[win].stage=3u;return;}
    beams[win].buckets[bucket].paths[count]=path;
    beams[win].buckets[bucket].count=count+1u;
}
// RNN-T pruning is global, before combining equal histories. Duration
// models already merged equal histories as they entered a frame bucket.
fn choose_live(bucket:u32) {
    let count=beams[win].buckets[bucket].count;
    var order=vec4u(0u);
    var values=vec4f(-1e30);
    for(var i=0u;i<count;i++){
        let p=beams[win].buckets[bucket].paths[i].score;
        if p>values.w {
            var j=3u;
            while j>0u && p>values[j-1] {
                values[j]=values[j-1];
                order[j]=order[j-1];
                j--;
            }
            values[j]=p;
            order[j]=i;
        }
    }
    var size=0u;
    for(var i=0u;i<min(count,4u);i++){
        let path=beams[win].buckets[bucket].paths[order[i]];
        var found=false;
        if params.kind==0u{
            for(var j=0u;j<size;j++){
                let old=beams[win].live[j];
                if old.hash==path.hash && old.length==path.length && same_text(old.head,path.head) {
                    beams[win].live[j].score=add_mass(old.score,path.score);
                    found=true;
                    break;
                }
            }
        }
        if !found {beams[win].live[size]=path;size++;}
    }
    beams[win].buckets[bucket].count=0u;
    beams[win].available=size;
    beams[win].which=0u;
}
fn write_path(path:PathState,offset:u32) {
    var node=path.head;
    for(var word=path.length;word>0u;word--){
        let e=beams[win].history[node];
        tokens[offset+word]=e.y;
        node=e.x;
    }
    tokens[offset]=path.length+1u;
}
fn publish(n:u32) {
    let b=n%5u;
    if params.kind==0u {choose_live(b);}
    let count=select(beams[win].buckets[b].count,beams[win].available,params.kind==0u);
    if count==0u {beams[win].stage=3u;return;}
    var mass=vec2f(-1e30);
    var high=vec2f(-1e30);
    var selected=vec2u(0u);
    var spoken=Ranking(vec4f(-1e30),vec4u(0xffffffffu));
    for(var k=0u;k<count;k++){
        var h=beams[win].buckets[b].paths[k];
        if params.kind==0u {h=beams[win].live[k];}
        let speech=h.spoken;
        mass[speech]=add_mass(mass[speech],h.score);
        if speech!=0u {spoken=insert(spoken,h.score,k);}
        if h.score>high[speech] {high[speech]=h.score;selected[speech]=k;}
    }
    let k=selected[select(0,1,mass.y>mass.x)];
    var winner_path=beams[win].buckets[b].paths[k];
    if params.kind==0u {winner_path=beams[win].live[k];}
    if winner_path.length>2400u {beams[win].stage=3u;return;}
    let offset=win*2401u;
    write_path(winner_path,offset);
    // Use the unused tail of this window's readback. A rival always
    // includes its score gap and complete timed tokens. Never cross into
    // the next window or turn a silence decision into speech.
    if winner_path.spoken!=0u {
        var used=winner_path.length+1u;
        for(var rank=1u;rank<4u;rank++){
            let id=spoken.ids[rank];
            if id==0xffffffffu {break;}
            var p=beams[win].buckets[b].paths[id];
            if params.kind==0u {p=beams[win].live[id];}
            if used+2u+p.length>2401u {break;}
            tokens[offset+used]=bitcast<u32>(winner_path.score-p.score);
            write_path(p,offset+used+1u);
            used+=p.length+2u;
            tokens[offset]=(rank<<16u)|(winner_path.length+1u);
        }
    }
    beams[win].stage=2u;
}
fn next_task(n:u32)->vec4u {
    if beams[win].stage==0u {
        beams[win].stage=1u;
        beams[win].available=1u;
        beams[win].live[0]=PathState(0u,0u,0u,120u,0.,0u,0u,1u);
    }
    if beams[win].stage!=1u{return vec4u(0xffffffffu);}
    while beams[win].which>=beams[win].available{
        if beams[win].buckets[5].count>0u {
            beams[win].round_id++;
            choose_live(5u);
        }else{
            beams[win].frame++;
            beams[win].round_id=0u;
            if beams[win].frame>=n {publish(n);return vec4u(0xffffffffu);}
            choose_live(beams[win].frame%5u);
        }
    }
    let slot=(beams[win].frame%5u)*24u+beams[win].round_id*4u+beams[win].which;
    let h=beams[win].live[beams[win].which];
    var node=h.head;
    for(var j=6u;j>0u;j--){
        let e=beams[win].history[node];
        ctx_beam[j-1u]=e.y&65535u;
        node=e.x;
    }
    return vec4u(2u*beams[win].frame+h.pending,h.prior,slot,h.prefix);
}
struct Ranking {scores:vec4f,ids:vec4u}
fn insert(top:Ranking,s:f32,k:u32)->Ranking{
    var p=top;
    if s>p.scores.w {
        if s>p.scores.x {
            p.scores=vec4f(s,top.scores.xyz);
            p.ids=vec4u(k,top.ids.xyz);
        }else if s>p.scores.y{
            p.scores=vec4f(top.scores.x,s,top.scores.yz);
            p.ids=vec4u(top.ids.x,k,top.ids.yz);
        }else if s>p.scores.z{
            p.scores=vec4f(top.scores.xy,s,top.scores.z);
            p.ids=vec4u(top.ids.xy,k,top.ids.z);
        }else{
            p.scores.w=s;p.ids.w=k;
        }
    }
    return p;
}
// The four maxima from a pair of sorted vectors form a bitonic sequence.
fn combine(a:Ranking,b:Ranking)->Ranking{
    let right=(b.scores.wzyx>a.scores)|((b.scores.wzyx==a.scores)&(b.ids.wzyx<a.ids));
    let x=select(a.scores,b.scores.wzyx,right);
    let y=select(a.ids,b.ids.wzyx,right);
    let half=(x.zw>x.xy)|((x.zw==x.xy)&(y.zw<y.xy));
    let u=select(x,x.zwxy,half.xyxy);
    let v=select(y,y.zwxy,half.xyxy);
    let pair=(u.yw>u.xz)|((u.yw==u.xz)&(v.yw<v.xz));
    return Ranking(select(u,u.yxwz,pair.xxyy),select(v,v.yxwz,pair.xxyy));
}
fn expand(top:Ranking,n:u32,task:vec4u,contextual:bool) {
    let t=task.x/2u;
    let owner=beams[win].which;
    let h=beams[win].live[owner];
    let base=h.score-log(tmp[0]);
    var paths=Ranking(vec4f(-1e30),vec4u(0u));
    if params.kind!=0u {
        var sum=0.;
        for(var j=0u;j<5u;j++) {sum+=exp(clamp(durations[j],-80.,80.));}
        let norm=log(sum);
        for(var i=0u;i<4u;i++){
            for(var j=select(0u,1u,top.ids[i]==0u);j<5u;j++){
                let score=base+top.scores[i]+durations[j]-norm;
                paths=insert(paths,score,(i<<4u)|j);
            }
        }
    }else{
        paths=Ranking(top.scores+vec4f(base),vec4u(1u,17u,33u,49u));
    }
    for(var z=0u;z<4u;z++){
        let i=paths.ids[z]>>4u;
        let id=top.ids[i];
        var jump=paths.ids[z]&15u;
        var child=h;
        child.score=paths.scores[z];
        child.prior=task.z;
        child.pending=select(0u,1u,id!=0u);
        if id!=0u {
            var bonus=0.;
            if contextual {
                let edge=hint(h.prefix,id);
                child.prefix=edge.x;
                bonus=bitcast<f32>(edge.y)/32.;
            }
            let at=params.reserved+id;
            child.spoken|=model[at/2u][at%2u];
            child.hash=h.hash*16777619u+id;
            child.length++;
            let j=select(1u,2u,top.ids[1]==0u);
            var second=top.scores[j];
            if contextual {second=runner[0];}
            let margin=select(0u,word_margin(top.scores.x-bonus,second),i==0u);
            beams[win].nodes++;
            child.head=beams[win].nodes;
            beams[win].history[child.head]=vec2u(h.head,(margin<<25u)|(t<<16u)|id);
        }
        if jump==0u&&beams[win].round_id<5u {
            stage_path(5u,child);
        }else{
            let next=min(n,t+max(1u,jump));
            if next==n&&(child.prefix&0x1000000u)==0u {
                child.score-=f32((child.prefix>>16u)&255u)/32.;
            }
            stage_path(next%5u,child);
        }
    }
    beams[win].which=owner+1u;
}

@compute @workgroup_size(256)
fn refine(@builtin(workgroup_id) group:vec3u, @builtin(local_invocation_index) lane:u32) {
    win=group.x;
    let chunk=vec2u(spans[2u*win],spans[2u*win+1u]);
    let contextual=chunk.y>65535u;
    let n=chunk.y&65535u;
    let hi=lane+256u;
    if lane==0u {length=beams[win].stage;}
    let stage=workgroupUniformLoad(&length);
    if stage>1u {return;}
    if stage==0u {
        var flags=0u;
        for(var j=lane;j<n*512u;j+=256u) {
            let bits=bitcast<u32>(features[chunk.x+j])&0x7fffffffu;
            flags|=select(0u,1u,bits!=0u)|select(0u,2u,bits>=0x7f800000u);
        }
        atomicOr(&validity,flags);
        workgroupBarrier();
        if lane==0u {tokens[win*2401u]=0u;action=vec2u(atomicLoad(&validity),0u);}
        if workgroupUniformLoad(&action).x!=1u {return;}
    }
    for(var iteration=0u;iteration<96u;iteration++){
        if lane==0u {cursor=next_task(n);}
        let task=workgroupUniformLoad(&cursor);
        if task.x==0xffffffffu {return;}
        let src=task.y;
        let slot=task.z;
        var y=vec2f(0.);
        var cells=vec2f(0.);
        if params.kind==1u{
            hidden[lane]=beams[win].predictors[src].hidden[lane];
            hidden[hi]=beams[win].predictors[src].hidden[hi];
            cells=vec2f(beams[win].predictors[src].cell[lane],beams[win].predictors[src].cell[hi]);
        }
        if (task.x&1u)!=0u{
            let a=prediction(lane,ctx_beam,cells);
            cells=a.xy;
            y=a.zw;
        }else{
            y=vec2f(beams[win].predictors[src].y[lane],beams[win].predictors[src].y[hi]);
        }
        if params.kind==1u {
            beams[win].predictors[slot].hidden[lane]=hidden[lane];
            beams[win].predictors[slot].hidden[hi]=hidden[hi];
            beams[win].predictors[slot].cell[lane]=cells.x;
            beams[win].predictors[slot].cell[hi]=cells.y;
        }
        beams[win].predictors[slot].y[lane]=y.x;
        beams[win].predictors[slot].y[hi]=y.y;
        let col=chunk.x+(task.x/2u)*512u+lane;
        tmp[lane]=soft(features[col]+y.x);
        tmp[hi]=soft(features[col+256]+y.y);
        reuse(lane,false);
        var local=Ranking(vec4f(-1e30),vec4u(0xffffffffu));
        var sum=0.;
        var raw=vec2f(-1e30);
        for(var k=lane;k<params.vocab;k+=256u) {
            var score=product(params.logits,k,params.vocab,128u)+value(params.logits_bias+k);
            sum+=exp(clamp(score,-80.,80.));
            if k==0u {blank=score;}
            else if contextual {
                raw=two(raw,vec2f(score,-1e30));
                score+=bitcast<f32>(hint(task.w,k).y)/32.;
            }
            local=insert(local,score,k);
        }
        if lane<5u&&params.kind!=0u {
            durations[lane]=product(params.duration,lane,5u,128u)+value(params.duration_bias+lane);
        }
        tmp[lane]=sum;
        if contextual {
            tmp[hi]=raw.x;
            runner[lane]=raw.y;
        }
        best_scores[lane]=local.scores;
        best_choices[lane]=local.ids;
        workgroupBarrier();
        for(var size=128u;size>0u;size/=2u){
            if lane<size {
                let merged=combine(Ranking(best_scores[lane],best_choices[lane]),
                    Ranking(best_scores[lane+size],best_choices[lane+size]));
                best_scores[lane]=merged.scores;
                best_choices[lane]=merged.ids;
                tmp[lane]+=tmp[lane+size];
                if contextual {
                    let leaders=two(vec2f(tmp[hi],runner[lane]),vec2f(tmp[hi+size],runner[lane+size]));
                    tmp[hi]=leaders.x;
                    runner[lane]=leaders.y;
                }
            }
            workgroupBarrier();
        }
        if lane==0u {expand(Ranking(best_scores[0],best_choices[0]),n,task,contextual);}
        workgroupBarrier();
    }
}
