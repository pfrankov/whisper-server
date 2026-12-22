//! Re-listen only at disputed draft boundaries. Proposals depend on the
//! original readings so a correction cannot become evidence for another one.
use super::{
    Audio, Ranker, Reading, Span, Word,
    align::opening,
    rank::{attested, table},
};
use std::{collections::HashMap, ops::Range};
use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};

fn endpoint(pcm: &[f32], radius: usize, tail: bool) -> usize {
    let n = pcm.len();
    let (lo, hi) = if n > 256000 {
        if tail {
            (n - 128000, n - 102400)
        } else {
            (102400, 128000)
        }
    } else {
        let low = (2 * n).div_ceil(5).max(n.saturating_sub(128000));
        (
            low.next_multiple_of(320),
            (3 * n / 5).min(128000) / 320 * 320,
        )
    };
    let mut best = f64::INFINITY;
    let mut result = lo;
    for at in (lo..=hi).step_by(320) {
        let energy = pcm[at - radius..at + radius]
            .iter()
            .map(|&x| f64::from(x).powi(2))
            .sum::<f64>();
        if energy < best {
            best = energy;
            result = at
        }
    }
    result
}

fn disputed(draft: &[Reading], rows: &[Reading], i: usize) -> bool {
    let mut needs_review = false;
    for side in 0..2 {
        let a = &draft[i + side].words;
        let b = &rows[i + side].words;
        if a.len() < 2 || b.len() < 2 {
            return false;
        }
        let start = |n: usize| if side == 0 { n - 2 } else { 0 };
        for j in 0..2 {
            let (before, after) = (&a[start(a.len()) + j], &b[start(b.len()) + j]);
            if before.corrected || after.corrected {
                return false;
            }
            if after.margin <= 1. || before.key != after.key {
                needs_review = true;
            }
        }
    }
    needs_review
}

pub(super) fn budget(windows: usize) -> usize {
    windows.saturating_sub(1).div_ceil(4).min(96)
}

pub(super) fn clips(
    lang: &str,
    pcm: &Audio<'_>,
    grid: &[Span],
    draft: &[Reading],
    rows: &[Reading],
    commits: Range<usize>,
    limit: usize,
) -> Result<(Vec<usize>, Vec<Span>), String> {
    let radius = if matches!(lang, "ru" | "uk") {
        1600
    } else {
        960
    };
    grid.windows(2)
        .enumerate()
        .take(commits.end)
        .skip(commits.start)
        .filter(|(i, g)| g.iter().all(|s| s.to - s.from >= 32000) && disputed(draft, rows, *i))
        .take(limit)
        .map(|(i, g)| {
            let a = g[0];
            let b = g[1];
            let from = a.from + endpoint(pcm.slice(a)?, radius, true);
            let to = b.from + endpoint(pcm.slice(b)?, radius, false);
            Ok((i, Span { from, to }))
        })
        .collect()
}

struct Edit {
    old: Range<usize>,
    new: Range<usize>,
}

fn different(a: &Word, b: &Word) -> bool {
    a.key
        .nfd()
        .filter(|&c| !is_combining_mark(c))
        .ne(b.key.nfd().filter(|&c| !is_combining_mark(c)))
}

fn safe<'a>(words: impl Iterator<Item = &'a Word>, rank: &Ranker) -> bool {
    let mut scripts = 0u8;
    for w in words {
        if w.corrected || rank.reserved(&w.key) || !w.key.starts_with(char::is_alphabetic) {
            return false;
        }
        for c in w.key.chars() {
            if !(c.is_alphabetic() || is_combining_mark(c)) {
                return false;
            }
            scripts |= match c as u32 {
                0x41..=0x7a | 0xc0..=0x024f | 0x1e00..=0x1eff => 1,
                0x370..=0x3ff | 0x1f00..=0x1fff => 2,
                0x400..=0x52f => 4,
                _ => 0,
            }
        }
    }
    scripts.count_ones() <= 1
}

// Locate the smallest edit using two matching words on each side. Cues may
// shift by thirteen encoder frames. Only the nearest two words can change.
fn proposal(left: &Reading, right: &Reading, clip: &Reading, rank: &Ranker) -> Option<Edit> {
    let cut = left.words.len().min(4);
    let offset = left.words.len() - cut;
    let x: Vec<_> = left.words[offset..]
        .iter()
        .chain(right.words.iter().take(4))
        .collect();
    let y = &clip.words;
    if y.len() < 5 || x.len() < 4 {
        return None;
    }
    let near = |i: usize, j: usize| x[i].key == y[j].key && (x[i].start - y[j].start).abs() <= 0.52;
    let pair = |i: usize, j: usize| near(i, j) && near(i + 1, j + 1);
    let limit = (cut + 2).min(x.len() - 2);
    let mut best = None;
    let mut cost = usize::MAX;
    for i in 2.max(cut.saturating_sub(2))..=limit {
        for p in 2..=y.len() - 2 {
            if !pair(i - 2, p - 2) {
                continue;
            }
            for j in i..=limit {
                for q in p..=(p + 4).min(y.len() - 2) {
                    let n = j - i + q - p;
                    if n >= cost || !pair(j, q) {
                        continue;
                    }
                    if j - i == q - p && x[i..j].iter().zip(&y[p..q]).all(|(a, b)| !different(a, b))
                    {
                        continue;
                    }
                    if !safe(x[i..j].iter().copied().chain(&y[p..q]), rank) {
                        continue;
                    }
                    let mut last = x[i - 1].end;
                    if y[p..q]
                        .iter()
                        .map(|w| w.start)
                        .chain([x[j].start])
                        .any(|t| {
                            let back = t < last - 0.24;
                            last = t;
                            back
                        })
                    {
                        continue;
                    }
                    best = Some(Edit {
                        old: i + offset..j + offset,
                        new: p..q,
                    });
                    cost = n;
                }
            }
        }
    }
    best.filter(|e| !e.new.is_empty())
}

fn sentence(c: char) -> bool {
    matches!(c, '.' | '!' | '?' | '。' | '？' | '！' | '؟' | '।')
}
fn punctuation(s: &str) -> bool {
    !s.trim_end().is_empty()
        && s.trim_end()
            .chars()
            .all(|c| sentence(c) || ",;:…，、；：".contains(c))
}

fn apply(
    left: &Reading,
    right: &Reading,
    clip: &Reading,
    edit: Edit,
    a: Span,
    b: Span,
) -> Option<(Reading, Reading)> {
    let (i, j, p, q) = (edit.old.start, edit.old.end, edit.new.start, edit.new.end);
    let edge = left.words.len();
    let source = format!("{} {}", left.text, right.text);
    let mut words = left.words.clone();
    words.extend(right.words.iter().cloned().map(|mut w| {
        w.from += left.text.len() + 1;
        w.to += left.text.len() + 1;
        w
    }));
    let (from, mut to, start, end) = if i == j {
        (
            words[i - 1].to,
            words[j].from,
            clip.words[p - 1].to,
            clip.words[q].from,
        )
    } else {
        (
            words[i].from,
            words[j - 1].to,
            clip.words[p].from,
            clip.words[q - 1].to,
        )
    };
    let mut replacement = clip.text[start..end].to_owned();
    if i < j
        && source[from..to].starts_with(char::is_uppercase)
        && source[words[i - 1].to..from].contains(sentence)
    {
        uppercase_first(&mut replacement);
    }
    let mut suffix = source[to..].to_string();
    if i < edge && j > edge && !words[j].corrected {
        let old = &source[to..words[j].from];
        let gap = &clip.text[end..clip.words[q].from];
        if (old.trim().is_empty() || punctuation(old)) && punctuation(gap) {
            replacement.push_str(gap);
            to = words[j].from;
            suffix = source[to..].to_owned();
            if gap.contains(sentence)
                && clip.text[clip.words[q].from..].starts_with(char::is_uppercase)
            {
                uppercase_first(&mut suffix);
            }
        }
    }
    let text = format!("{}{}{}", &source[..from], replacement, suffix);
    let mut result = words[..i].to_vec();
    result.extend(clip.words[p..q].iter().cloned().map(|mut w| {
        w.from = from + (w.from - start);
        w.to = from + (w.to - start);
        w
    }));
    result.extend(words[j..].iter().cloned().map(|mut w| {
        w.from = from + replacement.len() + (w.from - to);
        w.to = from + replacement.len() + (w.to - to);
        w
    }));
    let mid = i + q - p;
    let cut = if j < edge {
        edge - (j - i) + (q - p)
    } else if i <= edge {
        i + result[i..mid].iter().filter(|w| w.start < a.end()).count()
    } else {
        edge
    };
    if cut == 0 || cut >= result.len() {
        return None;
    }
    if i == j {
        if result[i - 1].end > result[i].start && result[i].start > result[i - 1].start {
            result[i - 1].end = result[i].start;
        }
        if result[mid].start < result[mid - 1].end && result[mid - 1].end < result[mid].end {
            result[mid].start = result[mid - 1].end;
        }
    }
    for k in i..mid {
        let span = if k < cut { a } else { b };
        result[k].start = result[k].start.max(result[k - 1].end).max(span.start());
        result[k].end = result[k].end.min(result[k + 1].start).min(span.end());
        if result[k].end <= result[k].start {
            return None;
        }
    }
    let lo = result[cut - 1].to;
    let at = lo + text[lo..result[cut].from].trim_end_matches(opening).len();
    let tail = text[at..].trim_start();
    let mut rest = result.split_off(cut);
    for w in &mut rest {
        w.from -= text.len() - tail.len();
        w.to -= text.len() - tail.len();
    }
    Some((
        Reading {
            text: text[..at].trim_end().to_owned(),
            words: result,
        },
        Reading {
            text: tail.to_owned(),
            words: rest,
        },
    ))
}

// Preserve UTF-8 offsets of all other cues.
fn uppercase_first(s: &mut String) {
    if let Some(c) = s.chars().next().filter(|c| c.is_lowercase()) {
        let upper = c.to_uppercase().collect::<String>();
        if upper.len() == c.len_utf8() {
            s.replace_range(..upper.len(), &upper);
        }
    }
}

pub(super) fn repair(
    lang: &str,
    grid: &[Span],
    rows: &mut [Reading],
    indices: &[usize],
    clips: &[Reading],
    terms: &str,
) {
    let rank = Ranker::new(lang, terms);
    let bits = table(lang);
    let mut counts = HashMap::new();
    let mut proposals = Vec::new();
    for (&i, clip) in indices.iter().zip(clips) {
        let Some(edit) = proposal(&rows[i], &rows[i + 1], clip, &rank) else {
            continue;
        };
        for w in &clip.words[edit.new.clone()] {
            if bits.is_empty() || (w.key.chars().count() > 2 && !attested(bits, &w.key)) {
                counts.insert(w.key.as_str(), 0);
            }
        }
        proposals.push((i, clip, edit));
    }
    if !counts.is_empty() {
        for word in rows.iter().flat_map(|r| &r.words) {
            if word.margin >= 4.
                && !word.corrected
                && let Some(n) = counts.get_mut(word.key.as_str())
            {
                *n += 1;
            }
        }
    }
    let mut changed = None;
    for (i, clip, mut edit) in proposals {
        if clip.words[edit.new.clone()]
            .iter()
            .any(|w| counts.get(w.key.as_str()).is_some_and(|n| *n < 2))
        {
            continue;
        }
        if changed == Some(i) {
            let Some(now) = proposal(&rows[i], &rows[i + 1], clip, &rank) else {
                continue;
            };
            if now.new != edit.new {
                continue;
            }
            edit = now;
        }
        if let Some((left, right)) = apply(&rows[i], &rows[i + 1], clip, edit, grid[i], grid[i + 1])
        {
            rows[i] = left;
            rows[i + 1] = right;
            changed = Some(i + 1);
        }
    }
}
