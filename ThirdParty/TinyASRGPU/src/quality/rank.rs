//! The on-device ranker from TinyASR GPU's web/rerank.js. Its history is
//! request-local and observes only high-margin acoustic readings.
use super::words::{Casing, units};
use crate::decoder::Decoded;
use std::collections::{HashMap, HashSet, VecDeque};
use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};

#[derive(Clone)]
pub struct Word {
    pub from: usize,
    pub to: usize,
    pub start: f64,
    pub end: f64,
    pub margin: f32,
    pub(super) corrected: bool,
    pub(super) weak: (usize, usize),
    pub(super) key: String,
}

#[derive(Clone, Default)]
pub struct Reading {
    pub text: String,
    pub words: Vec<Word>,
}

// A gap of exactly eight frames is 320 ms regardless of the batch offset.
// Round to the original PCM grid before applying inclusive time thresholds.
fn within(start: f64, end: f64, seconds: f64) -> bool {
    let rate = crate::audio::RATE as f64;
    ((end - start) * rate).round() <= seconds * rate
}

impl Reading {
    #[cfg(test)]
    fn new(decoded: &Decoded, start: f64, end: f64) -> Self {
        Self::timed(decoded, start, end, Casing::default())
    }
    // The direct decoder already applied any explicit vocabulary bias.
    // Only the reviewed profile needs spelling keys and language history.
    pub(super) fn greedy(decoded: &Decoded, start: f64, end: f64, tick: f64) -> Self {
        Self::align(decoded, start, end, None, tick)
    }

    fn timed(decoded: &Decoded, start: f64, end: f64, casing: Casing) -> Self {
        Self::align(decoded, start, end, Some(casing), 0.04)
    }

    fn align(decoded: &Decoded, start: f64, end: f64, casing: Option<Casing>, tick: f64) -> Self {
        let at = |frame: usize| end.min(start + frame.saturating_sub(8) as f64 * tick);
        let text = &decoded.text;
        let mut words = Vec::<Word>::new();
        let mut offset = 0;
        let mut code_unit = 0;
        for (from, s) in units(text) {
            let to = from + s.len();
            code_unit += text[offset..from].encode_utf16().count();
            let limit = code_unit + s.encode_utf16().count();
            let onset =
                at(decoded.frames[code_unit] as usize).max(words.last().map_or(start, |w| w.end));
            let tail = end.min((onset + tick).max(at(decoded.frames[limit - 1] as usize + 1)));
            if let Some(last) = words.last_mut()
                && within(last.end, onset, 0.32)
            {
                last.end = onset;
            }
            let scores = &decoded.margins[code_unit..limit];
            let (weakest, &min) = scores.iter().enumerate().min_by_key(|p| *p.1).unwrap();
            let weak_end = weakest + scores[weakest..].iter().take_while(|&&v| v == min).count();
            let margin = f32::from(min) / 8.;
            words.push(Word {
                from,
                to,
                start: onset,
                end: tail,
                margin,
                corrected: false,
                weak: (weakest, weak_end),
                key: casing.map(|c| c.key(s)).unwrap_or_default(),
            });
            offset = to;
            code_unit = limit;
        }
        for i in 0..words.len() {
            let stop = words.get(i + 1).map_or(end, |w| w.start);
            words[i].end = stop.min(words[i].end.max(words[i].start + 0.18));
        }
        Self {
            text: text.clone(),
            words,
        }
    }

    pub fn refine(self, next: Self) -> Self {
        if self.words.len() < next.words.len() + 2 {
            return next;
        }
        let mut j = 0;
        let mut missing = None;
        for word in &self.words {
            while j < next.words.len() && !within(next.words[j].end, word.start, 0.16) {
                j += 1;
            }
            if word.corrected || j < next.words.len() && within(word.end, next.words[j].start, 0.16)
            {
                missing = None;
                continue;
            }
            if let Some(prev) = missing
                && (prev >= 3. || word.margin >= 3.)
            {
                return self;
            }
            missing = Some(word.margin);
        }
        next
    }
}

pub(super) fn table(lang: &str) -> &'static [u8] {
    let b: &[u8] = match lang {
        "en" => include_bytes!("../../../../.build/tinyasr-rank/en.bin"),
        "ru" => include_bytes!("../../../../.build/tinyasr-rank/ru.bin"),
        "uk" => include_bytes!("../../../../.build/tinyasr-rank/uk.bin"),
        "fr" => include_bytes!("../../../../.build/tinyasr-rank/fr.bin"),
        "de" => include_bytes!("../../../../.build/tinyasr-rank/de.bin"),
        _ => return &[],
    };
    &b[512..]
}

pub(super) fn attested(bits: &[u8], word: &str) -> bool {
    if bits.is_empty() {
        return false;
    }
    let mut h = 2166136261u32;
    for c in word.chars() {
        h = (h ^ c as u32).wrapping_mul(16777619);
    }
    h = (h ^ (h >> 16)).wrapping_mul(0x7feb352d);
    h = (h ^ (h >> 15)).wrapping_mul(0x846ca68b);
    h ^= h >> 16;
    let step = (h >> 16) | 1;
    (0..10).all(|i| {
        let bit = h.wrapping_add(i * step) as usize % (bits.len() * 8);
        bits[bit / 8] & (1 << (bit % 8)) != 0
    })
}

fn letters(word: &str) -> bool {
    (3..=64).contains(&word.chars().count())
        && word
            .chars()
            .all(|c| c.is_alphabetic() || is_combining_mark(c))
}

pub(super) fn distance(a: &str, b: &str) -> usize {
    let b: Vec<_> = b.chars().collect();
    let mut row: Vec<_> = (0..=b.len()).collect();
    for (i, c) in a.chars().enumerate() {
        let mut diagonal = row[0];
        row[0] = i + 1;
        for (j, &d) in b.iter().enumerate() {
            let cost = (row[j].min(row[j + 1]) + 1).min(diagonal + usize::from(c != d));
            diagonal = std::mem::replace(&mut row[j + 1], cost);
        }
    }
    row[b.len()]
}

pub(super) fn comparable(a: &str, b: &str) -> bool {
    let bare = |w: &str| {
        w.nfd()
            .filter(|&ch| !is_combining_mark(ch))
            .collect::<String>()
    };
    if !letters(a) || !letters(b) || bare(a) == bare(b) {
        return false;
    }
    let mut scripts = 0u8;
    for c in a.chars().chain(b.chars()) {
        scripts |= match c as u32 {
            0x41..=0x24f => 1,
            0x370..=0x3ff => 2,
            0x400..=0x52f => 4,
            _ => 0,
        };
    }
    scripts.count_ones() <= 1
}

#[derive(Default)]
struct Memory {
    values: HashMap<String, usize>,
    order: VecDeque<String>,
}
impl Memory {
    fn put(&mut self, key: String, value: usize, limit: usize) {
        if self.values.insert(key.clone(), value).is_some() {
            self.order.retain(|v| *v != key);
        }
        self.order.push_back(key);
        if self.order.len() > limit
            && let Some(old) = self.order.pop_front()
        {
            self.values.remove(&old);
        }
    }
}

#[derive(Default)]
pub struct Ranker {
    pub(super) casing: Casing,
    bits: &'static [u8],
    terms: Memory,
    pairs: Memory,
    pub(super) protected: HashSet<String>,
    prefixes: HashSet<String>,
    index: usize,
}

impl Ranker {
    pub fn new(language: &str, terms: &str) -> Self {
        let casing = Casing::new(language);
        let protected: HashSet<_> = units(terms)
            .into_iter()
            .map(|(_, s)| casing.key(s))
            .collect();
        let prefixes = protected
            .iter()
            .filter(|s| s.chars().count() >= 5)
            .map(|s| s.chars().take(4).collect())
            .collect();
        Self {
            bits: table(language),
            casing,
            protected,
            prefixes,
            ..Self::default()
        }
    }
    pub(super) fn reserved(&self, s: &str) -> bool {
        self.protected.contains(s)
            || (s.chars().count() >= 5
                && !self.prefixes.is_empty()
                && self
                    .prefixes
                    .contains(&s.chars().take(4).collect::<String>()))
    }
    fn support(&self, words: &[Word], i: usize, key: &str) -> bool {
        let seen = |s: &str| {
            self.pairs
                .values
                .get(s)
                .is_some_and(|t| self.index - *t <= 8)
        };
        (i > 0 && seen(&format!("{} {key}", words[i - 1].key)))
            || words
                .get(i + 1)
                .is_some_and(|w| seen(&format!("{key} {}", w.key)))
    }
    fn observe(&mut self, words: &[Word], changed: Option<usize>) {
        let mut previous: Option<&Word> = None;
        for (i, w) in words.iter().enumerate() {
            let key = &w.key;
            if changed == Some(i)
                || w.margin < 3.
                || key.chars().count() > 64
                || !key
                    .chars()
                    .all(|c| c.is_alphabetic() || is_combining_mark(c))
            {
                previous = None;
                continue;
            }
            if w.margin >= 5. && key.chars().count() >= 5 {
                let hits = self.terms.values.get(key).copied().unwrap_or(0);
                self.terms.put(key.clone(), (hits + 1).min(2), 1024);
            }
            if let Some(prev) = previous
                && within(prev.end, w.start, 0.6)
            {
                self.pairs
                    .put(format!("{} {key}", prev.key), self.index, 512);
            }
            previous = Some(w);
        }
    }
    // A candidate can change only one word. Reuse the other spelling keys
    // and build its full alignment only if it actually wins.
    fn score(&self, main: &Reading, alt: &Decoded, gap: f32, local: bool) -> Option<(usize, f32)> {
        if !(0.0..5.0).contains(&gap) {
            return None;
        }
        let parts = units(&alt.text);
        if parts.len() != main.words.len() {
            return None;
        }
        let mut changed = None;
        for (i, (&(_, label), word)) in parts.iter().zip(&main.words).enumerate() {
            let original = &main.text[word.from..word.to];
            if label == original {
                continue;
            }
            let key = self.casing.key(label);
            if key == word.key {
                continue;
            }
            if changed.is_some() {
                return None;
            }
            changed = Some((i, key));
        }
        let (i, key) = changed?;
        let (from, label) = parts[i];
        let original = &main.words[i];
        if local {
            let a = &main.text[original.from..original.to];
            let b = label;
            let (n, m) = (a.chars().count(), b.chars().count());
            let valid = |s: &str| s.chars().skip(1).all(char::is_lowercase);
            if n.min(m) < 4
                || n.max(m) > 64
                || n.abs_diff(m) > 1
                || (a.chars().last() != b.chars().last() && (m < n || gap > 1.))
                || !valid(a)
                || !valid(b)
                || a.starts_with(char::is_uppercase) != b.starts_with(char::is_uppercase)
            {
                return None;
            }
        }
        let a = &original.key;
        let b = &key;
        if self.reserved(a) || self.reserved(b) || !comparable(a, b) {
            return None;
        }
        let near = self.support(&main.words, i, b) as i8 - self.support(&main.words, i, a) as i8;
        let lexical = attested(self.bits, b) as i8 - attested(self.bits, a) as i8;
        let terms = &self.terms.values;
        if terms.contains_key(a) && near <= 0 {
            return None;
        }
        let named = i > 0
            && label.starts_with(char::is_uppercase)
            && !alt.text[parts[i - 1].0 + parts[i - 1].1.len()..from]
                .contains(['.', '!', '?', '…', '。', '！', '？']);
        let known =
            terms.get(b).is_some_and(|&n| n == 2 || named || near > 0) && !terms.contains_key(a);
        if !known && near <= 0 && lexical <= 0 {
            return None;
        }
        let max = if local {
            2.min(a.chars().count() / 3)
        } else {
            2
        };
        if (local || lexical <= 0) && distance(a, b) > max {
            return None;
        }
        let margin = if local {
            0.
        } else {
            let begin = alt.text[..from].encode_utf16().count();
            let n = label.encode_utf16().count();
            (f32::from(*alt.margins.get(begin..begin + n)?.iter().min()?) / 8.).min(6.)
        } - original.margin.min(6.);
        // Four coefficients fitted on the upstream training splits.
        Some((
            i,
            0.0576 - 0.4358 * gap
                + 1.5907 * lexical as f32
                + 0.0759 * margin
                + 0.85 * f32::from(known)
                + 1.1 * near as f32,
        ))
    }

    pub fn select(&mut self, mut decoded: Decoded, start: f64, end: f64) -> Reading {
        self.index += 1;
        let main = Reading::timed(&decoded, start, end, self.casing);
        let mut best = 0.2;
        let mut winner = None;
        let mut changed = None;
        let mut compare = |alt: Decoded, gap: f32, local: bool| {
            if let Some((i, score)) = self.score(&main, &alt, gap, local)
                && score > best
            {
                best = score;
                changed = Some(i);
                winner = Some(alt);
            }
        };
        for (gap, rival) in std::mem::take(&mut decoded.rivals) {
            compare(rival, gap, false);
        }
        let mut edits = decoded.substitutions.as_slice();
        if !edits.is_empty() {
            let chars: Vec<u16> = decoded.text.encode_utf16().collect();
            while let [from, to, count, rest @ ..] = edits {
                let (a, b, n) = (*from as usize, *to as usize, *count as usize);
                if n > rest.len() {
                    break;
                }
                edits = &rest[n..];
                if a >= b || b > chars.len() || decoded.margins[a] >= 40 {
                    continue;
                }
                let replaced = |source: &[u16]| [&source[..a], &rest[..n], &source[b..]].concat();
                let Ok(text) = String::from_utf16(&replaced(&chars)) else {
                    continue;
                };
                let frames = [
                    &decoded.frames[..a],
                    &vec![decoded.frames[a]; n],
                    &decoded.frames[b..],
                ]
                .concat();
                let margins = [&decoded.margins[..a], &vec![0; n], &decoded.margins[b..]].concat();
                let candidate = Decoded {
                    text,
                    frames,
                    margins,
                    ..Decoded::default()
                };
                compare(candidate, decoded.margins[a] as f32 / 8., true);
            }
        }
        self.observe(&main.words, changed);
        winner
            .map(|row| Reading::timed(&row, start, end, self.casing))
            .unwrap_or(main)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn result(s: &str, shift: u16) -> Decoded {
        let frames: Vec<_> = (0..s.encode_utf16().count())
            .map(|i| 8 + shift + i as u16)
            .collect();
        Decoded {
            text: s.into(),
            margins: vec![48; frames.len()],
            frames,
            ..Decoded::default()
        }
    }
    #[test]
    fn a_batch_offset_cannot_change_the_gap_between_words() {
        let mut sample = result("a b", 0);
        for at in [0., 0.2, 600.12, 1800.8] {
            sample.frames = vec![8, 8, 17];
            let text = Reading::new(&sample, at, at + 1.);
            assert_eq!(text.words[0].end, text.words[1].start);
            sample.frames[2] += 1;
            let text = Reading::new(&sample, at, at + 1.);
            assert!(text.words[0].end < text.words[1].start);
        }
    }
    #[test]
    fn correction_needs_evidence_and_respects_a_prompt() {
        let probe = || {
            let mut a = result("Она посетила Гаите.", 0);
            a.rivals.push((0.3, result("Она посетила Гаити.", 0)));
            a
        };
        assert!(attested(table("ru"), "гаити"));
        assert!(!attested(table("ru"), "гаите"));
        assert_eq!(
            Ranker::new("ru", "").select(probe(), 0., 2.).text,
            "Она посетила Гаити."
        );
        assert_eq!(
            Ranker::new("ru", "Гаите").select(probe(), 0., 2.).text,
            "Она посетила Гаите."
        );
    }
    #[test]
    fn previous_words_are_private_to_one_file() {
        let mut rank = Ranker::new("xx", "");
        let probe = || {
            let mut a = result("project bellas", 0);
            a.rivals.push((0.1, result("project bellis", 0)));
            a
        };
        rank.select(result("project bellis", 0), 0., 2.);
        assert_eq!(rank.select(probe(), 2., 4.).text, "project bellis");
        assert_eq!(
            Ranker::default().select(probe(), 2., 4.).text,
            "project bellas"
        );
    }
    #[test]
    fn refinement_keeps_two_uncovered_words_but_allows_a_rephrasing() {
        let first = || Reading::new(&result("one two three four", 0), 0., 2.);
        let shorter = Reading::new(&result("four", 14), 0., 2.);
        assert_eq!(first().refine(shorter).text, "one two three four");
        let next = Reading::new(&result("one two tree four", 0), 0., 2.);
        assert_eq!(first().refine(next).text, "one two tree four");
    }
}
