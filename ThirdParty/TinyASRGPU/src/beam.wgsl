
// Beam search uses the same compact vocabulary, predictor and joiner as
// one-best search. One workgroup owns one window. Frame buckets form a
// five-slot ring because no duration crosses more than four frames.
// PATHS, MAX_FRAMES and PRUNE_GAP are supplied with the host layout.
// Four possible preceding frames, six rounds, PATHS children per path.
const CAPACITY = 4u * 6u * PATHS * PATHS;
const NODE_LIMIT = MAX_FRAMES * 6u * PATHS * PATHS;
// Keep every array dimension below the 65,536-element FXC limit.
// Nested arrays are flattened by FXC, so use two adjacent storage fields.
const HISTORY_SPLIT = NODE_LIMIT / 2u + 1u;
const INITIAL = 5u * 6u * PATHS;
struct PathState {
    head:u32, hash:u32, prefix:u32, prior:u32,
    score:f32, length:u32, spoken:u32, pending:u32,
}
struct Bucket {
    count:u32,
    paths:array<PathState,CAPACITY>,
}
struct Prediction {
    hidden:array<f32,512>,
    cell:array<f32,512>,
    y:array<f32,512>,
}
struct BeamState {
    stage:u32, frame:u32, round_id:u32, nodes:u32,
    live:array<PathState,PATHS>,
    available:u32, which:u32,
    buckets:array<Bucket,6>,
    // A history node points at its parent and packs a token, frame and
    // review margin. Slot zero is the empty history.
    history:array<vec2u,HISTORY_SPLIT>,
    history_tail:array<vec2u,NODE_LIMIT + 1u - HISTORY_SPLIT>,
    predictors:array<Prediction,INITIAL + 1u>,
}
@group(0) @binding(7) var<storage,read_write> beams:array<BeamState>;
var<private> win:u32;
var<workgroup> ctx_beam:array<u32,6>;
// Only the upper half of each reduction stage needs shared storage.
struct Candidate { score:f32, id:u32 }
alias Ranking = array<Candidate, PATHS>;
var<workgroup> gathered:array<Ranking,128>;
var<workgroup> runner:array<f32,256>;

fn add_mass(a:f32,b:f32)->f32 {
    return max(a,b)+log(1.+exp(-abs(a-b)));
}
fn history_node(id:u32)->vec2u {
    if id<HISTORY_SPLIT {return beams[win].history[id];}
    return beams[win].history_tail[id-HISTORY_SPLIT];
}
fn same_text(left:u32,right:u32)->bool {
    var i=left;
    var j=right;
    while i!=j {
        let a=history_node(i);
        let b=history_node(j);
        if (a.y&ID_MASK)!=(b.y&ID_MASK) {return false;}
        i=a.x;
        j=b.x;
    }
    return true;
}
fn stage_path(bucket:u32,path:PathState) {
    let count=beams[win].buckets[bucket].count;
    if PREDICTOR_KIND!=0u {
        for(var k=0u;k<count;k++){
            let old=beams[win].buckets[bucket].paths[k];
            if old.hash==path.hash && old.length==path.length && same_text(old.head,path.head) {
                if path.score>old.score {beams[win].buckets[bucket].paths[k]=path;}
                beams[win].buckets[bucket].paths[k].score=add_mass(old.score,path.score);
                return;
            }
        }
    }
    if count>=CAPACITY {beams[win].stage=3u;return;}
    beams[win].buckets[bucket].paths[count]=path;
    beams[win].buckets[bucket].count=count+1u;
}
// RNN-T pruning is global, before combining equal histories. Duration
// models already merged equal histories as they entered a frame bucket.
fn choose_live(bucket:u32) {
    let count=beams[win].buckets[bucket].count;
    var keep=empty_top();
    for(var i=0u;i<count;i++){
        // Match the host's stable order for tied duration paths. Round
        // only the sorting key, never the scores used by add_mass.
        let at=select(i,count-1u-i,PREDICTOR_KIND!=0u);
        let score=beams[win].buckets[bucket].paths[at].score;
        let key=select(score,round(score*RANK_SCALE),PREDICTOR_KIND!=0u);
        keep=insert(keep,key,at);
    }
    var size=0u;
    for(var i=0u;i<min(count,PATHS);i++){
        // Duration paths at the same frame have already merged. RNN-T
        // combines identical histories only after its global ranking.
        let path=beams[win].buckets[bucket].paths[keep[i].id];
        // A tied rank can straddle the unrounded pruning threshold.
        if PATHS==5u && PREDICTOR_KIND!=0u &&
            path.score < beams[win].buckets[bucket].paths[keep[0].id].score-PRUNE_GAP {continue;}
        var found=false;
        if PREDICTOR_KIND==0u{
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
        let e=history_node(node);
        tokens[offset+word]=e.y;
        node=e.x;
    }
    tokens[offset]=path.length+1u;
}
fn publish(n:u32) {
    let b=n%5u;
    if PREDICTOR_KIND==0u {choose_live(b);}
    let count=select(beams[win].buckets[b].count,beams[win].available,PREDICTOR_KIND==0u);
    if count==0u {beams[win].stage=3u;return;}
    var mass=vec2f(-1e30);
    var high=vec2f(-1e30);
    var selected=vec2u(0u);
    var spoken=empty_top();
    for(var k=0u;k<count;k++){
        var h=beams[win].buckets[b].paths[k];
        if PREDICTOR_KIND==0u {h=beams[win].live[k];}
        // FXC cannot write a vector lane indexed by a run-time value.
        if h.spoken!=0u {
            mass.y=add_mass(mass.y,h.score);
            spoken=insert(spoken,h.score,k);
            if h.score>high.y {high.y=h.score;selected.y=k;}
        }else{
            mass.x=add_mass(mass.x,h.score);
            if h.score>high.x {high.x=h.score;selected.x=k;}
        }
    }
    let k=select(selected.x,selected.y,mass.y>mass.x);
    var winner_path=beams[win].buckets[b].paths[k];
    if PREDICTOR_KIND==0u {winner_path=beams[win].live[k];}
    if winner_path.length>=BEAM_STRIDE {beams[win].stage=3u;return;}
    let offset=win*BEAM_STRIDE;
    write_path(winner_path,offset);
    // Use the unused tail of this window's readback. A rival always
    // includes its score gap and complete timed tokens. Never cross into
    // the next window or turn a silence decision into speech.
    if winner_path.spoken!=0u {
        var used=winner_path.length+1u;
        for(var rank=1u;rank<PATHS;rank++){
            let id=spoken[rank].id;
            if id==0xffffffffu {break;}
            var p=beams[win].buckets[b].paths[id];
            if PREDICTOR_KIND==0u {p=beams[win].live[id];}
            if used+2u+p.length>BEAM_STRIDE {break;}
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
        beams[win].live[0]=PathState(0u,0u,0u,INITIAL,0.,0u,0u,1u);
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
    let slot=((beams[win].frame%5u)*6u+beams[win].round_id)*PATHS+beams[win].which;
    let h=beams[win].live[beams[win].which];
    var node=h.head;
    for(var j=6u;j>0u;j--){
        let e=history_node(node);
        ctx_beam[j-1u]=e.y&ID_MASK;
        node=e.x;
    }
    return vec4u(2u*beams[win].frame+h.pending,h.prior,slot,h.prefix);
}
fn empty_top()->Ranking {
    var top:Ranking;
    for(var i=0u;i<PATHS;i++){top[i]=Candidate(-1e30,0xffffffffu);}
    return top;
}
// Local candidates arrive in increasing token or bucket order. Insert
// after existing ties to match the CPU's stable token selection.
fn insert(top:Ranking,s:f32,k:u32)->Ranking {
    if s<=top[PATHS-1u].score {return top;}
    var p=top;
    var at=PATHS-1u;
    while at>0u && s>p[at-1u].score {
        p[at]=p[at-1u];
        at--;
    }
    p[at]=Candidate(s,k);
    return p;
}
fn combine(a:Ranking,b:Ranking)->Ranking {
    var merged:Ranking;
    var i=0u;
    var j=0u;
    for(var k=0u;k<PATHS;k++){
        let x=a[i];
        let y=b[j];
        if x.score>y.score || (x.score==y.score && x.id<y.id){
            merged[k]=x;
            i++;
        }else{
            merged[k]=y;
            j++;
        }
    }
    return merged;
}
fn expand(top:Ranking,n:u32,task:vec4u,contextual:bool) {
    let t=task.x/2u;
    let owner=beams[win].which;
    let h=beams[win].live[owner];
    let base=h.score-log(tmp[0]);
    var paths=empty_top();
    if PREDICTOR_KIND!=0u {
        var sum=0.;
        for(var j=0u;j<5u;j++) {sum+=exp(clamp(durations[j],-80.,80.));}
        let norm=log(sum);
        for(var i=0u;i<PATHS;i++){
            for(var j=select(0u,1u,top[i].id==0u);j<5u;j++){
                let score=base+top[i].score+durations[j]-norm;
                paths=insert(paths,score,(i<<4u)|j);
            }
        }
    }else{
        for(var i=0u;i<PATHS;i++){
            paths[i]=Candidate(top[i].score+base,(i<<4u)|1u);
        }
    }
    for(var z=0u;z<PATHS;z++){
        let i=paths[z].id>>4u;
        let id=top[i].id;
        var jump=paths[z].id&15u;
        var child=h;
        child.score=paths[z].score;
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
            let j=select(1u,2u,top[1].id==0u);
            var second=top[j].score;
            if contextual {second=runner[0];}
            let margin=select(0u,word_margin(top[0].score-bonus,second),i==0u);
            if beams[win].nodes>=NODE_LIMIT {beams[win].stage=3u;return;}
            beams[win].nodes++;
            child.head=beams[win].nodes;
            let node=vec2u(h.head,timed_token(id,t,margin));
            if child.head<HISTORY_SPLIT {beams[win].history[child.head]=node;}
            else {beams[win].history_tail[child.head-HISTORY_SPLIT]=node;}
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
        if lane==0u {tokens[win*BEAM_STRIDE]=0u;action=vec2u(atomicLoad(&validity),0u);}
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
        if PREDICTOR_KIND==1u{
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
        if PREDICTOR_KIND==1u {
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
        var local=empty_top();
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
        if lane<5u&&PREDICTOR_KIND!=0u {
            durations[lane]=product(params.duration,lane,5u,128u)+value(params.duration_bias+lane);
        }
        tmp[lane]=sum;
        if contextual {
            tmp[hi]=raw.x;
            runner[lane]=raw.y;
        }
        for(var size=128u;size>0u;size/=2u){
            if lane>=size && lane<size*2u {gathered[lane-size]=local;}
            workgroupBarrier();
            if lane<size {
                local=combine(local,gathered[lane]);
                tmp[lane]+=tmp[lane+size];
                if contextual {
                    let leaders=two(vec2f(tmp[hi],runner[lane]),vec2f(tmp[hi+size],runner[lane+size]));
                    tmp[hi]=leaders.x;
                    runner[lane]=leaders.y;
                }
            }
            workgroupBarrier();
        }
        if lane==0u {expand(local,n,task,contextual);}
        workgroupBarrier();
    }
}
