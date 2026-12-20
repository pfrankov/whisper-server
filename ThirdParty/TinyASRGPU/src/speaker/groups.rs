//! File and live voice clustering adapted from TinyASR GPU's speaker-groups.js.
//! Every recording has independent local tracks and centroids.
use super::{
    DIM, FRAMES, SAMPLES,
    analysis::{Engine, HOP, Observations},
};
use pollster::block_on;
use std::{cmp::Reverse, collections::BTreeMap};

const MAX_ANCHORS: usize = 1280;
const MAX_VOICES: usize = 32;
const MAX_STEP: usize = 480;
const MIN_STEP: usize = 160;
type Voice = [f32; DIM];

pub struct Turn {
    pub start: f64,
    pub end: f64,
    pub speaker: usize,
    pub reference: Option<usize>,
}

fn grid(samples: usize) -> (usize, Vec<usize>) {
    let tail = samples.saturating_sub(SAMPLES);
    let step = tail.div_ceil(31 * HOP).clamp(MIN_STEP, MAX_STEP);
    if step > MIN_STEP && step < MAX_STEP {
        let span = tail.div_ceil(MIN_STEP * HOP);
        (step, (0..32).map(|i| (i * span / 31) * MIN_STEP).collect())
    } else {
        (
            step,
            (0..=tail.div_ceil(step * HOP)).map(|i| i * step).collect(),
        )
    }
}

fn dot(a: &Voice, b: &Voice) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum::<f64>() as f32
}

struct Join {
    a: usize,
    b: usize,
    score: f32,
}

fn hierarchy(ids: &[usize], vectors: &[Voice]) -> (Vec<Join>, f32) {
    let n = ids.len();
    let mut scores = vec![0f32; n * n];
    let mut total = vec![1usize; n];
    let mut pairs = Vec::new();
    for (i, &x) in ids.iter().enumerate() {
        for (j, &y) in ids[..i].iter().enumerate() {
            let mut d = dot(&vectors[x], &vectors[y]);
            if x / 3 == y / 3 {
                pairs.push(d);
                d -= 0.3;
            }
            scores[i * n + j] = d;
            scores[j * n + i] = d;
        }
    }
    // Reciprocal nearest-neighbour chains give an average-linkage hierarchy in O(n²).
    let mut chain = Vec::<usize>::new();
    let mut joins = Vec::new();
    while joins.len() + 1 < n {
        if chain.is_empty() {
            chain.push(total.iter().position(|s| *s > 0).unwrap());
        }
        let a = *chain.last().unwrap();
        let prior = chain.iter().rev().nth(1).copied();
        let mut b = prior.unwrap_or(a);
        let mut score = prior.map_or(f32::NEG_INFINITY, |x| scores[a * n + x]);
        for j in 0..n {
            if total[j] > 0 && j != a && scores[a * n + j] > score {
                score = scores[a * n + j];
                b = j;
            }
        }
        if Some(b) != prior {
            chain.push(b);
            continue;
        }
        chain.truncate(chain.len() - 2);
        joins.push(Join { a, b, score });
        total[a] += total[b];
        let ratio = total[b] as f64 / total[a] as f64;
        total[b] = 0;
        for k in 0..n {
            if k == a || total[k] == 0 {
                continue;
            }
            let old = f64::from(scores[a * n + k]);
            let value = (old + (f64::from(scores[b * n + k]) - old) * ratio) as f32;
            scores[a * n + k] = value;
            scores[k * n + a] = value;
        }
    }
    joins.sort_by(|x, y| y.score.total_cmp(&x.score));
    pairs.sort_unstable_by(f32::total_cmp);
    let median = pairs.get(pairs.len() / 2).copied().unwrap_or(0.);
    (joins, median)
}

fn centers(vectors: &[Voice], support: &[u16], duration: f64, dense: bool) -> Vec<Voice> {
    let threshold = (3. * duration).clamp(12., 64.);
    let mut ids: Vec<usize> = support
        .iter()
        .enumerate()
        .filter(|(_, n)| f64::from(**n) >= threshold)
        .map(|(i, _)| i)
        .collect();
    if ids.is_empty() {
        let Some((i, &power)) = support
            .iter()
            .enumerate()
            .max_by_key(|(i, v)| (**v, Reverse(*i)))
        else {
            return vec![];
        };
        if power == 0 {
            return vec![];
        }
        ids.push(i);
    }
    if ids.len() > MAX_ANCHORS {
        ids = (0..MAX_ANCHORS)
            .map(|i| ids[(2 * i + 1) * ids.len() / (2 * MAX_ANCHORS)])
            .collect();
    }
    let n = ids.len();
    let (joins, baseline) = hierarchy(&ids, vectors);
    let threshold = if dense {
        0.42
    } else {
        (0.3 + 0.6 * baseline).clamp(0.38, 0.44)
    };
    let mut parent: Vec<_> = (0..n).collect();
    for (i, join) in joins.iter().enumerate() {
        if n - i <= MAX_VOICES * 4 && join.score < threshold {
            break;
        }
        parent[join.b] = join.a;
    }
    let mut masses = Vec::new();
    let mut slots = vec![None; n];
    for (i, id) in ids.into_iter().enumerate() {
        let mut root = i;
        while parent[root] != root {
            root = parent[root];
        }
        let slot = slots[root].get_or_insert_with(|| {
            masses.push((0usize, [0f32; DIM]));
            masses.len() - 1
        });
        let (mass, mean) = &mut masses[*slot];
        *mass += usize::from(support[id].min(200));
        let weight = f32::from(support[id]).sqrt();
        for (v, s) in mean.iter_mut().zip(&vectors[id]) {
            *v += weight * s;
        }
    }
    masses.sort_by_key(|v| Reverse(v.0));
    for (_, mean) in &mut masses {
        let norm = dot(mean, mean).sqrt().max(1e-9);
        for v in mean {
            *v /= norm;
        }
    }
    let minimum = 75f32.max((n as f32).sqrt() * 24.);
    let mut candidates: Vec<_> = masses
        .iter()
        .enumerate()
        .map(|(i, (mass, mean))| {
            let similarity = masses[..i]
                .iter()
                .map(|(_, other)| dot(mean, other))
                .fold(0., f32::max);
            let distinct = ((1. - similarity) / 0.57).clamp(0., 1.);
            (i, *mass as f32 * distinct.powi(3))
        })
        .collect();
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
    let core = candidates
        .iter()
        .filter(|(_, s)| *s >= minimum)
        .count()
        .max(4);
    let required = minimum.min(100f32.max(n as f32).max(minimum * 4. / core as f32));
    candidates
        .into_iter()
        .take(MAX_VOICES)
        .enumerate()
        .filter(|(i, (_, s))| *i == 0 || *s >= required)
        .map(|(_, (id, _))| masses[id].1)
        .collect()
}

fn assign(vectors: &[Voice], support: &[u16], means: &[Voice]) -> Vec<Option<usize>> {
    let mut ids = vec![None; support.len()];
    if means.is_empty() {
        return ids;
    }
    let mut dominant = Vec::new();
    for (w, group) in support.chunks_exact(3).enumerate() {
        let mut strong = group.iter().enumerate().filter(|(_, s)| **s >= 90);
        let mut id = None;
        if let Some((i, _)) = strong.next()
            && strong.next().is_none()
        {
            let mut best = 0.55;
            for (j, m) in means.iter().enumerate() {
                let v = dot(&vectors[w * 3 + i], m);
                if v > best {
                    best = v;
                    id = Some(j);
                }
            }
        }
        dominant.push(id);
    }
    for (w, &main) in dominant.iter().enumerate() {
        let continuous = w >= 2
            && w + 2 < dominant.len()
            && main.is_some()
            && dominant[w - 2..=w + 2].iter().all(|v| *v == main);
        let mut ranked = [w * 3, w * 3 + 1, w * 3 + 2];
        ranked.sort_by_key(|&i| Reverse(support[i]));
        for i in ranked {
            if support[i] == 0 {
                continue;
            }
            let mut best = f32::NEG_INFINITY;
            for (j, m) in means.iter().enumerate() {
                let mut score = dot(&vectors[i], m);
                if continuous && support[i] < 90 && main == Some(j) {
                    score += 0.38;
                }
                for label in &ids[w * 3..w * 3 + 3] {
                    if *label == Some(j) {
                        score -= 0.3;
                    }
                }
                if score > best {
                    best = score;
                    ids[i] = Some(j);
                }
            }
        }
    }
    ids
}

/// One-to-one matches only. Unmatched speakers keep ordinary letter labels.
fn match_known(means: &[Voice], known: &[Voice]) -> Vec<Option<usize>> {
    let mut scores = Vec::new();
    for (i, m) in means.iter().enumerate() {
        for (j, r) in known.iter().enumerate() {
            let score = dot(m, r);
            if score >= 0.5 {
                scores.push((score, i, j));
            }
        }
    }
    scores.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut out = vec![None; means.len()];
    for (_, i, j) in scores {
        if out[i].is_none() && !out.contains(&Some(j)) {
            out[i] = Some(j);
        }
    }
    out
}

fn timeline(
    activity: &[u8],
    samples: usize,
    starts: &[usize],
    ids: &[Option<usize>],
    names: &[Option<usize>],
) -> Vec<Turn> {
    let seconds = |f: usize| (360 + HOP * f).min(samples) as f64 / 16000.;
    let mut from = 0;
    let mut turns = Vec::new();
    for (i, window) in activity.chunks_exact(FRAMES).enumerate() {
        let step = starts.get(i + 1).map(|n| n - starts[i]);
        let to = step.map_or(FRAMES, |s| (FRAMES + s) / 2);
        for k in 0..3 {
            let Some(speaker) = ids[i * 3 + k] else {
                continue;
            };
            let mut f = from;
            let bit = 1 << k;
            while f < to {
                if window[f] & bit == 0 {
                    f += 1;
                    continue;
                }
                let a = f;
                while f < to && window[f] & bit != 0 {
                    f += 1;
                }
                let start = seconds(starts[i] + a);
                let end = seconds(starts[i] + f);
                if end > start {
                    turns.push(Turn {
                        start,
                        end,
                        speaker,
                        reference: names[speaker],
                    });
                }
            }
        }
        if let Some(hop) = step {
            from = to - hop;
        }
    }
    turns.sort_by(|a, b| a.start.total_cmp(&b.start).then(a.speaker.cmp(&b.speaker)));
    let mut latest = [None::<usize>; MAX_VOICES];
    let mut merged = Vec::<Turn>::new();
    for turn in turns {
        let index = &mut latest[turn.speaker];
        if let Some(i) = *index
            && turn.start - merged[i].end <= 0.08
        {
            merged[i].end = merged[i].end.max(turn.end);
        } else {
            *index = Some(merged.len());
            merged.push(turn);
        }
    }
    merged.retain(|t| t.end - t.start >= 0.085);
    merged
}

pub struct Meeting {
    engine: Engine,
    samples: usize,
    step: usize,
    starts: Vec<usize>,
    observations: Observations,
    references: Vec<Voice>,
}

impl Meeting {
    pub fn new(seg: &[u8], voice: &[u8], backend: &str) -> Result<Self, String> {
        let engine = block_on(Engine::new(
            seg,
            voice,
            backend,
            #[cfg(feature = "gpu")]
            None,
        ))?;
        Ok(Self {
            engine,
            samples: 0,
            step: 0,
            starts: vec![],
            observations: Default::default(),
            references: vec![],
        })
    }
    pub fn begin(&mut self, samples: usize) -> Result<(), String> {
        if !(1..=7200 * 16000).contains(&samples) {
            return Err("Invalid recording duration".into());
        }
        self.samples = samples;
        (self.step, self.starts) = grid(samples);
        self.observations = Observations::default();
        self.references.clear();
        Ok(())
    }
    pub fn enroll(&mut self, voice: &[f32]) -> Result<(), String> {
        if !(32000..=SAMPLES).contains(&voice.len()) || self.references.len() >= 4 {
            return Err("Invalid speaker reference".into());
        }
        let mut audio = vec![0.; SAMPLES];
        audio[..voice.len()].copy_from_slice(voice);
        let observation = block_on(self.engine.analyze(&audio, voice.len()))?;
        let id = (0..3).max_by_key(|&i| observation.support[i]).unwrap();
        if observation.support[id] < 12 {
            return Err("No clear speech in speaker reference".into());
        }
        self.references
            .push(observation.vectors.as_chunks::<DIM>().0[id]);
        Ok(())
    }
    pub fn step(&mut self, pcm: &[f32]) -> Result<bool, String> {
        let done = self.observations.support.len() / 3;
        if pcm.len() != self.samples || done >= self.starts.len() {
            return Err("Invalid speaker timeline".into());
        }
        let stop = self
            .starts
            .len()
            .min(done + self.engine.capacity().clamp(1, 32));
        let mut batch = vec![0.; (stop - done) * SAMPLES];
        let mut valid = 0;
        for (dest, &offset) in batch
            .chunks_exact_mut(SAMPLES)
            .zip(&self.starts[done..stop])
        {
            let at = offset * HOP;
            valid = SAMPLES.min(pcm.len() - at);
            dest[..valid].copy_from_slice(&pcm[at..at + valid]);
        }
        let v = block_on(self.engine.analyze(&batch, valid))?;
        self.observations.support.extend(v.support);
        self.observations.activity.extend(v.activity);
        self.observations.vectors.extend(v.vectors);
        Ok(stop == self.starts.len())
    }
    pub fn finish(&mut self) -> Result<Vec<Turn>, String> {
        let data = std::mem::take(&mut self.observations);
        if data.support.len() != self.starts.len() * 3 {
            return Err("Incomplete speaker observations".into());
        }
        let references = std::mem::take(&mut self.references);
        Ok(group(
            &data,
            self.samples,
            self.step,
            &self.starts,
            &references,
        ))
    }
}

fn group(
    data: &Observations,
    samples: usize,
    step: usize,
    starts: &[usize],
    references: &[Voice],
) -> Vec<Turn> {
    let vectors = data.vectors.as_chunks::<DIM>().0;
    let means = centers(
        vectors,
        &data.support,
        samples as f64 / 16000.,
        step < MAX_STEP,
    );
    let ids = assign(vectors, &data.support, &means);
    let names = match_known(&means, references);
    timeline(&data.activity, samples, starts, &ids, &names)
}

/// The same lattice as voice-batches.js. Only a ten-second overlap and the
/// feature vectors of completed windows survive between microphone packets.
#[derive(Default)]
pub struct Live {
    received: usize,
    first: usize,
    audio: Vec<f32>,
    saved: BTreeMap<usize, Observations>,
}

impl Live {
    fn advance(&mut self) {
        // Above the 32-window limit every third dense window is sufficient.
        let hop = if self.first < 31 * MAX_STEP {
            MIN_STEP
        } else {
            MAX_STEP
        };
        self.first += hop;
        self.audio.drain(..hop * HOP);
    }

    pub fn push(
        &mut self,
        meeting: &mut Meeting,
        pcm: &[f32],
        finish: bool,
    ) -> Result<Option<Vec<Turn>>, String> {
        if pcm.len() > 4096 || self.received + pcm.len() > 600 * 16000 {
            return Err("Invalid live speaker packet".into());
        }
        let old = self.received;
        self.received += pcm.len();
        self.audio.extend_from_slice(pcm);
        let mut until = 0;
        if self.audio.len() >= SAMPLES {
            let data = block_on(meeting.engine.analyze(&self.audio[..SAMPLES], SAMPLES))?;
            until = self.first * HOP + SAMPLES;
            self.saved.insert(self.first, data);
            self.advance();
        }
        if finish || (old < 64000 && self.received >= 64000) {
            until = self.received;
        }
        if until == 0 {
            return Ok(None);
        }

        // A short early preview or the final incomplete window is zero padded.
        // Intermediate previews never cause a full window to be encoded twice.
        let (step, starts) = grid(until);
        let mut data = Observations::default();
        for &start in &starts {
            let last;
            let part = if let Some(saved) = self.saved.get(&start) {
                saved
            } else {
                if start != self.first || self.audio.is_empty() || self.audio.len() >= SAMPLES {
                    return Err("Incomplete live speaker grid".into());
                }
                let mut padded = vec![0.; SAMPLES];
                padded[..self.audio.len()].copy_from_slice(&self.audio);
                last = block_on(meeting.engine.analyze(&padded, self.audio.len()))?;
                &last
            };
            data.activity.extend_from_slice(&part.activity);
            data.support.extend_from_slice(&part.support);
            data.vectors.extend_from_slice(&part.vectors);
        }
        Ok(Some(group(&data, until, step, &starts, &[])))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn person(id: usize) -> Voice {
        let mut v = [0.; DIM];
        v[id] = 1.;
        v
    }

    #[test]
    fn microphone_retains_every_window_needed_by_the_file_grid() {
        let mut live = Live::default();
        for seconds in 1..=600 {
            let samples = seconds * 16000;
            live.audio.resize(samples - live.first * HOP, 0.);
            if live.audio.len() >= SAMPLES {
                live.saved.insert(live.first, Observations::default());
                live.advance();
            }
            assert!(live.audio.len() < SAMPLES);
            for n in [samples - 1, samples] {
                for x in grid(n).1 {
                    assert!(live.saved.contains_key(&x) || x == live.first, "{n}, {x}");
                }
            }
        }
        assert!(live.saved.len() < 150);
    }

    #[test]
    fn grid_spans_short_and_long_audio_without_gaps() {
        for sec in [1, 10, 11, 75, 100, 257, 3600, 7200] {
            let samples = sec * 16_000;
            let (step, starts) = grid(samples);
            assert_eq!(starts[0], 0);
            if step > MIN_STEP && step < MAX_STEP {
                assert_eq!(starts.len(), 32);
            }
            assert!(
                starts
                    .windows(2)
                    .all(|w| w[0] < w[1] && w[1] - w[0] <= MAX_STEP)
            );
            let end = starts.last().unwrap() * HOP;
            assert!(end < samples && end + SAMPLES >= samples);
        }
    }

    #[test]
    fn local_indices_can_switch_without_splitting_a_voice() {
        let v = [
            person(0),
            person(1),
            person(2),
            person(1),
            person(0),
            person(2),
        ];
        let support = [180, 120, 0, 190, 130, 0];
        let means = centers(&v, &support, 18., false);
        assert_eq!(means.len(), 2);
        let labels = assign(&v, &support, &means);
        assert_eq!(labels[0], labels[4]);
        assert_eq!(labels[1], labels[3]);
        assert_ne!(labels[0], labels[1]);
        assert_eq!(labels[2], None);
        let names = match_known(&means, &[person(1), person(2)]);
        assert_eq!(names[labels[1].unwrap()], Some(0));
        assert_eq!(names[labels[0].unwrap()], None);
    }

    #[test]
    fn repeated_single_speaker_is_one_cluster_and_silence_has_none() {
        let mut voices = vec![[0.; DIM]; 60];
        let mut support = vec![0; 60];
        for i in 0..20 {
            let track = 3 * i + i % 3;
            voices[track] = person(0);
            support[track] = 290;
        }
        assert_eq!(centers(&voices, &support, 95., true).len(), 1);
        assert!(centers(&voices, &[0; 60], 95., true).is_empty());
    }

    #[test]
    fn short_gaps_merge_and_turns_stop_at_the_end() {
        let mut activity = vec![1; FRAMES];
        activity[40..43].fill(0);
        let turns = timeline(&activity, 32000, &[0], &[Some(0), None, None], &[None]);
        assert_eq!(turns.len(), 1);
        assert_eq!(turns[0].end, 2.);
    }
}
