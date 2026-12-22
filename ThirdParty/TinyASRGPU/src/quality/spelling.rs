//! Corroborate a weak spelling using independent occurrences in this recording.
//! Match the browser's automatic corrections, without persisting user history.
use super::{
    Ranker, Reading, Word,
    rank::{comparable, distance},
    words::Casing,
};
use std::collections::HashMap;
use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};

#[derive(Default)]
struct Evidence {
    label: String,
    mentions: usize,
    clear: usize,
    count: usize,
    best: f32,
    priority: u8,
    last: Option<f64>,
    name: Option<(String, usize, f32)>,
    contexts: Vec<(usize, usize)>,
}

fn technical(s: &str) -> bool {
    s.chars().skip(1).any(char::is_uppercase) || s.contains(['+', '#', '&'])
}
fn uncased(s: &str) -> bool {
    !s.chars().any(|c| c.is_lowercase() || c.is_uppercase())
}
fn marks(s: &str) -> String {
    s.nfd()
        .flat_map(char::to_lowercase)
        .map(|c| {
            if is_combining_mark(c) || matches!(c, 'ь' | 'ъ') {
                c
            } else {
                ' '
            }
        })
        .collect::<String>()
        .trim_end()
        .into()
}
fn plausible(row: &Reading, w: &Word) -> bool {
    let text = &row.text[w.from..w.to];
    let n = w.key.encode_utf16().count();
    if !(2..=40).contains(&n)
        || (n < 4 && !technical(text) && !(n >= 3 && uncased(text)))
        || !text.chars().all(|c| {
            c.is_alphabetic()
                || is_combining_mark(c)
                || matches!(
                    c,
                    '\'' | '’' | '\u{200c}' | '\u{200d}' | '&' | '#' | '+' | '.'
                )
        })
    {
        return false;
    }
    // Ignore addresses, numbers and identifiers adjacent to the cue.
    let sep = |c: char| c.is_ascii_digit() || "@/\\=_".contains(c);
    let suffix = &row.text[w.to..];
    !row.text[..w.from]
        .chars()
        .rev()
        .take(64)
        .take_while(|c| !c.is_whitespace())
        .any(|c| sep(c) || c == ':')
        && !suffix
            .chars()
            .take(64)
            .take_while(|c| !c.is_whitespace())
            .any(sep)
        && !suffix
            .strip_prefix('.')
            .is_some_and(|s| s.starts_with(char::is_alphanumeric))
}

fn learn(rows: &[Reading], rank: &Ranker) -> (HashMap<String, usize>, Vec<Evidence>) {
    let mut seen = HashMap::new();
    let mut evidence = Vec::<Evidence>::new();
    for (r, row) in rows.iter().enumerate() {
        for (i, w) in row.words.iter().enumerate() {
            if w.corrected
                || w.margin <= 1.
                || !plausible(row, w)
                || rank.protected.contains(&w.key)
            {
                continue;
            }
            if seen.len() >= 8192 && !seen.contains_key(&w.key) {
                continue;
            }
            let slot = *seen.entry(w.key.clone()).or_insert_with(|| {
                evidence.push(Evidence::default());
                evidence.len() - 1
            });
            let item = &mut evidence[slot];
            let label = &row.text[w.from..w.to];
            let name = label.starts_with(char::is_uppercase)
                && i > 0
                && !row.text[row.words[i - 1].to..w.from]
                    .contains(['.', '!', '?', '…', '।', '。', '！', '？']);
            if w.margin >= 3. && item.last.is_none_or(|t| w.start >= t + 1.) {
                item.mentions += 1;
                item.clear += usize::from(w.margin >= 6.);
                item.last = Some(w.start);
                if item.count == 0 && w.margin < 4. && name && label.chars().count() >= 8 {
                    let entry = item.name.get_or_insert_with(|| (label.into(), 0, 0.));
                    if entry.0 == label {
                        entry.1 += 1;
                        entry.2 = entry.2.max(w.margin);
                    }
                }
            }
            if w.margin < 4. {
                continue;
            }
            let priority = if technical(label) {
                3
            } else if name || (row.words.len() == 1 && label.starts_with(char::is_uppercase)) {
                2
            } else {
                0
            };
            if priority > item.priority || priority == item.priority && w.margin > item.best {
                item.label = label.into();
                item.best = w.margin;
                item.priority = priority;
            }
            item.count += 1;
            if priority == 0 && label.chars().count() >= 10 && item.count <= 4 {
                item.contexts.push((r, i));
            }
        }
    }
    for item in &mut evidence {
        if item.count == 0
            && let Some((name, n, score)) = item.name.take()
            && n >= 3
        {
            item.label = name;
            item.count = n;
            item.best = score;
            item.priority = 2;
        }
    }
    (seen, evidence)
}

fn near(a: &str, b: &str, weak: (usize, usize)) -> bool {
    let (x, y) = (
        a.encode_utf16().collect::<Vec<_>>(),
        b.encode_utf16().collect::<Vec<_>>(),
    );
    if x == y || x.len().abs_diff(y.len()) > 1 {
        return false;
    }
    let start = x.iter().zip(&y).take_while(|(a, b)| a == b).count();
    let tail = x[start..]
        .iter()
        .rev()
        .zip(y[start..].iter().rev())
        .take_while(|(a, b)| a == b)
        .count();
    if tail < 2 && !uncased(a) {
        return false;
    }
    let x = &x[start..x.len() - tail];
    let y = &y[start..y.len() - tail];
    if (x.len() > 1 || y.len() > 1)
        && !(x.len() == 2 && y.len() == 2 && x[0] == y[1] && x[1] == y[0])
    {
        return false;
    }
    if x.is_empty() {
        weak.0 <= start && start <= weak.1
    } else {
        start < weak.1 && weak.0 < start + x.len()
    }
}

fn confirmed(item: &Evidence) -> bool {
    item.mentions >= 3 || item.priority != 2 && item.clear >= 2
}
fn neighbours(r: &Reading, i: usize) -> Option<(&str, &str)> {
    Some((&r.words[i.checked_sub(1)?].key, &r.words.get(i + 1)?.key))
}
fn supported(rows: &[Reading], r: &Reading, i: usize, e: &Evidence, candidate: &str) -> bool {
    let w = &r.words[i];
    let a = &w.key;
    let width = w.weak.1 - w.weak.0;
    if !confirmed(e)
        || w.margin > 0.5
        || width > 3
        || width * 2 > a.chars().count()
        || a.chars().next() != candidate.chars().next()
        || marks(a) != marks(candidate)
        || !comparable(a, candidate)
    {
        return false;
    }
    let n = a.chars().count().min(candidate.chars().count());
    if e.priority == 3 {
        return n >= 5;
    }
    if uncased(a) {
        return n >= 5 && a.chars().next_back() == candidate.chars().next_back();
    }
    if e.priority == 2 {
        return n >= 8;
    }
    n >= 9
        && a.chars().take(3).eq(candidate.chars().take(3))
        && a.chars().rev().take(3).eq(candidate.chars().rev().take(3))
        && neighbours(r, i).is_some_and(|pair| {
            e.contexts
                .iter()
                .any(|&(j, k)| neighbours(&rows[j], k) == Some(pair))
        })
}

fn replace(row: &mut Reading, i: usize, value: &str, case: Casing) {
    let w = &mut row.words[i];
    let end = w.to;
    row.text.replace_range(w.from..end, value);
    w.to = w.from + value.len();
    w.corrected = true;
    w.key = case.key(value);
    let new_end = w.to;
    for word in &mut row.words[i + 1..] {
        word.from = new_end + (word.from - end);
        word.to = new_end + (word.to - end);
    }
}

fn spell_like(heard: &str, preferred: &str, case: Casing) -> String {
    if technical(preferred) || uncased(heard) {
        return preferred.to_owned();
    }
    if !heard.chars().any(char::is_lowercase) {
        return case.upper(preferred);
    }
    if !heard.chars().any(char::is_uppercase) {
        return case.lower(preferred);
    }
    let (head, tail) = preferred.split_at(preferred.chars().next().unwrap().len_utf8());
    case.upper(head) + tail
}

#[derive(Eq, Hash, PartialEq)]
enum Group {
    Ending([char; 2]),
    Length(usize),
}
fn group(key: &str) -> Group {
    if uncased(key) {
        Group::Length(key.chars().count())
    } else {
        let mut chars = key.chars().rev();
        Group::Ending([
            chars.next().unwrap_or_default(),
            chars.next().unwrap_or_default(),
        ])
    }
}

/// Learn from the entire decoded prefix. Only uncommitted rows may change.
pub(super) fn correct(rows: &mut [Reading], rank: &Ranker, from: usize) {
    let (seen, items) = learn(rows, rank);
    let mut options: Vec<_> = items
        .iter()
        .filter(|e| {
            e.priority > 0
                || e.count >= 2
                    && (uncased(&e.label) || e.label.chars().count() >= 10 || e.mentions >= 2)
                || e.best >= 6. && e.label.chars().count() >= 8
        })
        .collect();
    options.sort_by(|a, b| {
        b.priority
            .cmp(&a.priority)
            .then(b.mentions.cmp(&a.mentions))
            .then(b.best.total_cmp(&a.best))
    });
    let mut by_end = HashMap::<Group, Vec<(String, &Evidence)>>::new();
    for e in options.into_iter().take(1024) {
        if e.priority == 0
            && !(e.count >= 2 && (uncased(&e.label) || e.label.chars().count() >= 10))
        {
            continue;
        }
        let key = rank.casing.key(&e.label);
        by_end.entry(group(&key)).or_default().push((key, e));
    }
    let mut edits = vec![];
    for (j, row) in rows.iter().enumerate().skip(from) {
        for (i, w) in row.words.iter().enumerate() {
            if w.corrected || w.margin > 1. || rank.protected.contains(&w.key) || !plausible(row, w)
            {
                continue;
            }
            let label = &row.text[w.from..w.to];
            if let Some(&idx) = seen.get(&w.key) {
                let e = &items[idx];
                if e.priority == 3
                    && confirmed(e)
                    && label != e.label
                    && e.label
                        .chars()
                        .zip(e.label.chars().skip(1))
                        .any(|(a, b)| a.is_lowercase() && b.is_uppercase())
                {
                    edits.push((j, i, e.label.clone()));
                }
                continue;
            }
            let groups = match group(&w.key) {
                Group::Length(n) => {
                    vec![Group::Length(n - 1), Group::Length(n), Group::Length(n + 1)]
                }
                other => vec![other],
            };
            let mut choice = None;
            'groups: for candidates in groups.iter().filter_map(|g| by_end.get(g)) {
                if candidates.len() > 64 {
                    choice = None;
                    break;
                }
                for (key, item) in candidates {
                    if near(&w.key, key, w.weak) {
                        if choice.is_some() {
                            choice = None;
                            break 'groups;
                        }
                        choice = Some((key, item));
                    }
                }
            }
            if let Some((key, item)) = choice
                && supported(rows, row, i, item, key)
            {
                edits.push((j, i, spell_like(label, &item.label, rank.casing)));
            }
        }
    }
    for (r, i, value) in edits {
        replace(&mut rows[r], i, &value, rank.casing);
    }
}

// Preserve an independently corroborated name at the same occurrence.
// Both neighbours must still match and the new reading must be uncertain.
pub(super) fn preserve(old: &Reading, row: &mut Reading, rank: &Ranker) {
    let label = |r: &Reading, j: usize| r.text[r.words[j].from..r.words[j].to].to_owned();
    let mut j = 1;
    for i in 1..old.words.len().saturating_sub(1) {
        let before = &old.words[i];
        if !before.corrected {
            continue;
        }
        let name = &old.text[before.from..before.to];
        let n = name.chars().count();
        if !(8..=40).contains(&n)
            || !name.starts_with(char::is_uppercase)
            || !name
                .chars()
                .skip(1)
                .all(|c| c.is_lowercase() || is_combining_mark(c))
        {
            continue;
        }
        while j < row.words.len() && row.words[j].start < before.start - 0.16 {
            j += 1
        }
        for k in j..row.words.len().saturating_sub(1) {
            let w = &row.words[k];
            if w.start > before.start + 0.16 {
                break;
            }
            if w.margin > 0.5
                || w.corrected
                || rank.protected.contains(&w.key)
                || label(old, i - 1) != label(row, k - 1)
                || label(old, i + 1) != label(row, k + 1)
            {
                continue;
            }
            let heard = &row.text[w.from..w.to];
            if heard == name
                || heard.chars().next() != name.chars().next()
                || heard.chars().count() > 40
                || !comparable(heard, name)
                || marks(name) != marks(heard)
                || distance(name, heard) * 5 > 2 * n
            {
                continue;
            }
            replace(row, k, name, rank.casing);
            j = k + 1;
            break;
        }
    }
}
