//! Reconcile new acoustic cuts with the draft before checking for missing speech.
//! Every cue is owned by one original window. UTF-8 spans exclude punctuation.
use super::{Reading, Span, Word};

pub(super) fn opening(c: char) -> bool {
    matches!(
        c,
        '(' | '['
            | '{'
            | '"'
            | '\''
            | '«'
            | '„'
            | '“'
            | '‘'
            | '‹'
            | '（'
            | '「'
            | '『'
            | '【'
            | '〈'
            | '《'
    )
}

fn connected(part: &Reading, k: usize) -> bool {
    if k == 0 || k >= part.words.len() {
        return false;
    }
    let (a, b) = (&part.words[k - 1], &part.words[k]);
    matches!(&part.text[a.to..b.from], "/" | ":" | "." | "-")
        && a.key.ends_with(char::is_numeric)
        && b.key.starts_with(char::is_numeric)
}

fn same(a: &[Word], b: &[Word]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.key == y.key)
}

// ASR cues can move several frames. A matching pair is enough to protect
// an edge only when it was not also repeated on the opposite side.
fn anchor(
    part: &Reading,
    first: usize,
    j: usize,
    edge: f64,
    left: &Reading,
    right: &Reading,
) -> usize {
    let words = &part.words;
    let a = &left.words;
    let b = &right.words;
    let pair = |idx: usize| words.get(idx..idx + 2).unwrap_or_default();
    if a.len() >= 2 && j + 2 <= words.len() {
        let end = &a[a.len() - 2..];
        if (words[j + 1].start - edge).abs() <= 0.48
            && same(pair(j), end)
            && !(j >= first + 2 && same(pair(j - 2), end))
            && !(b.len() >= 2 && same(&b[..2], end))
            && end[1].end >= words[j].start - 0.48
        {
            return j + 2;
        }
    }
    if b.len() >= 2 && j >= first + 2 {
        let begin = &b[..2];
        if (words[j - 2].start - edge).abs() <= 0.48
            && same(pair(j - 2), begin)
            && !same(pair(j), begin)
            && !(a.len() >= 2 && same(&a[a.len() - 2..], begin))
            && begin[0].start <= words[j - 1].end + 0.48
        {
            return j - 2;
        }
    }
    // Keep a date or time together even if the tokenizer split its digits.
    if j > first && connected(part, j) {
        let (mut lo, mut hi) = (j - 1, j + 1);
        while lo > first && connected(part, lo) {
            lo -= 1
        }
        while connected(part, hi) {
            hi += 1
        }
        return if b.len() >= hi - lo
            && b[hi - lo - 1].end <= edge + 2.
            && same(&b[..hi - lo], &words[lo..hi])
        {
            lo
        } else {
            hi
        };
    }
    if j > first && !b.is_empty() {
        let w = &words[j - 1];
        if w.end > edge
            && b[0].start - w.start <= 0.32
            && w.key == b[0].key
            && a.last().is_none_or(|v| v.key != w.key)
            && words.get(j).is_none_or(|v| v.key != w.key)
        {
            return j - 1;
        }
    }
    j
}

fn append(join: bool, row: &mut Reading, source: &Reading, first: usize, j: usize, span: Span) {
    let split = |idx: usize| {
        if idx == 0 {
            0
        } else if idx == source.words.len() {
            source.text.len()
        } else {
            let start = source.words[idx - 1].to;
            start
                + source.text[start..source.words[idx].from]
                    .trim_end_matches(opening)
                    .len()
        }
    };
    let from = split(first);
    let to = if source.words.is_empty() {
        source.text.len()
    } else {
        split(j)
    };
    let text = &source.text[from..to];
    if !join
        && !row.text.is_empty()
        && !text.is_empty()
        && !row.text.ends_with(char::is_whitespace)
        && !text.starts_with(char::is_whitespace)
    {
        row.text.push(' ');
    }
    let base = row.text.len();
    row.text.push_str(text);
    for word in &source.words[first..j] {
        let mut w = word.clone();
        w.from = base + (w.from - from);
        w.to = base + (w.to - from);
        w.start = w.start.clamp(span.start(), span.end());
        w.end = w.end.clamp(w.start, span.end());
        row.words.push(w);
    }
}

pub(super) fn align(
    language: &str,
    draft: &[Reading],
    grid: &[Span],
    next: &[Reading],
    cuts: &[Span],
) -> Vec<Reading> {
    let join = super::unspaced(language);
    let mut rows = vec![Reading::default(); grid.len()];
    let mut i = 0;
    for (source, cut) in next.iter().zip(cuts) {
        let mut first = 0;
        while i < grid.len() {
            let span = grid[i];
            let mut j = first;
            while j < source.words.len()
                && (source.words[j].start < span.end() || cut.to <= span.to)
            {
                j += 1
            }
            if cut.to > span.to {
                j = anchor(source, first, j, span.end(), &draft[i], &draft[i + 1]);
            }
            if j > first || source.words.is_empty() && span.from <= cut.from {
                append(join, &mut rows[i], source, first, j, span);
            }
            first = j;
            if cut.to < span.to {
                break;
            }
            let row = &mut rows[i];
            row.text.truncate(row.text.trim_end().len());
            i += 1;
            if cut.to == span.to {
                break;
            }
        }
    }
    rows
}
