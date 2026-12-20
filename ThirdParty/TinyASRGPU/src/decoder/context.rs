//! Compile spelling hints once, using only active pieces for this language.
//! The same sparse automaton is read in Rust and WGSL. A potential assigned
//! to a partial word is subtracted on the next step. Only a finished word
//! followed by a boundary (or EOF) keeps the bonus.
use std::collections::BTreeMap;

pub(crate) const MAX_TABLE: usize = 262_144;
const ID: u32 = 0xffff;
const ROOT: u32 = 0;
const DEAD: u32 = 1;
const TERMINAL: u32 = 1 << 24;
const BOUNDARY: u32 = 1 << 25;
const HOLD: u32 = 1 << 26;
const STATE_MASK: u32 = BOUNDARY - 1;

#[derive(Default)]
pub(crate) struct Context {
    pub(crate) data: Vec<u32>,
    vocab: usize,
}

// Do not use !is_alphanumeric as a word separator. Vowels and tone marks
// in many scripts are separate codepoints of the same written syllable.
fn normalize(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars().flat_map(char::to_lowercase) {
        match c {
            '▁' | ',' | '.' | '?' | '!' | ':' | ';' | '…' | '—' | '–' | '-' | '‑' | '/' | '«'
            | '»' | '。' | '，' | '、' | '؟' | '،' | '।' | '！' | '？' => out.push(' '),
            _ if c.is_whitespace() => out.push(' '),
            'ς' => out.push('σ'),
            _ => out.push(c),
        }
    }
    out
}

// These scripts can begin another word without an explicit space token.
fn unspaced(c: char) -> bool {
    // A syllable can start at a letter or leading vowel, never a tone mark.
    matches!(c as u32,
        0x0e01..=0x0e2e|0x0e40..=0x0e44|0x0e81..=0x0eae|0x0ec0..=0x0ec4|
        0x1000..=0x102a|0x1050..=0x1055|0x1780..=0x17b3|
        0x3041..=0x3096|0x30a1..=0x30fa|0x3400..=0x9fff|0xf900..=0xfaff|0x20000..=0x323af)
}

#[derive(Default)]
struct Node {
    terminal: bool,
    phrase: bool,
    distinctive: bool,
    next: BTreeMap<char, usize>,
    edges: BTreeMap<usize, usize>,
    depth: usize,
}
impl Node {
    fn packed(&self, id: usize) -> u32 {
        // Short prefixes also occur in ordinary words. Keep a single
        // spelling weak enough to allow inflections. Phrases and distinctive
        // spellings such as PostgreSQL can use more specific evidence.
        let specific = self.depth >= 3 && (self.phrase || self.distinctive);
        let potential = match (self.terminal, specific) {
            (true, true) => (self.depth * 24).min(128),
            // Short words often also start a different inflection. Give
            // them at most 0.5 logit and keep the full bonus for longer terms.
            (true, false) if self.depth <= 4 => self.depth * 4,
            (true, false) => 48,
            (false, _) if self.depth < 4 => 0,
            (false, true) => ((self.depth - 2) * 16).min(88),
            (false, false) => ((self.depth - 2) * 8).min(42),
        };
        id as u32 | (potential as u32) << 16 | if self.terminal { TERMINAL } else { 0 }
    }
}

/// The transport checks the same normalized limits before opening a response stream.
pub fn accepts_vocabulary(lines: &str) -> bool {
    if lines.len() > 65_536 || lines.lines().count() > 512 || lines.contains('\0') {
        return false;
    }
    let mut total = 0;
    for line in lines.lines() {
        let size = normalize(line).trim().chars().count();
        total += size;
        if size > 128 || total > 16_384 {
            return false;
        }
    }
    true
}

impl Context {
    pub(crate) fn compile(
        pieces: &[String],
        ids: &[usize],
        lines: &str,
        _locale: &str,
    ) -> Result<Self, &'static str> {
        if !accepts_vocabulary(lines) || ids.len() > 65535 {
            return Err("Dictionary too large");
        }
        if lines.trim().is_empty() {
            return Ok(Self::default());
        }
        // Retain the user's casing separately from the matching key. Fold
        // the whole vocabulary with the browser's Unicode rules in one call.
        let spellings = lines.lines();
        #[cfg(target_arch = "wasm32")]
        let (pieces, lines) = {
            let fold = |s: &str| {
                String::from(
                    js_sys::JsString::from(s)
                        .normalize("NFKC")
                        .to_locale_lower_case(Some(_locale)),
                )
            };
            let folded = fold(&pieces.join("\0"));
            let words = folded.split('\0').map(String::from).collect::<Vec<_>>();
            if words.len() != pieces.len() {
                return Err("Invalid token boundaries");
            }
            (words, fold(lines))
        };
        let mut nodes = vec![Node::default(), Node::default()];
        let mut tokens: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        let mut shapes = Vec::with_capacity(ids.len());
        for (index, &id) in ids.iter().enumerate() {
            if id == 0 || id == 12 {
                shapes.push((String::new(), HOLD));
                continue;
            }
            let piece = normalize(&pieces[id]);
            let start = piece.starts_with(' ') || piece.chars().next().is_some_and(unspaced);
            tokens.entry(piece.clone()).or_default().push(index);
            shapes.push((piece, if start { BOUNDARY } else { 0 }));
        }
        // Enumerate only vocabulary substrings of terms, never a dense
        // state × vocabulary product. Prefix states are shared across terms.
        let mut edges = 0;
        for (spelling, line) in spellings.zip(lines.lines()) {
            let line = normalize(line);
            let s = line.trim();
            if s.is_empty() {
                continue;
            }
            let mut path = vec![(0, 0)];
            let mut p = 0;
            for (i, c) in s.char_indices() {
                let prev = p;
                if let Some(&n) = nodes[prev].next.get(&c) {
                    p = n
                } else {
                    p = nodes.len();
                    nodes.push(Node::default());
                    nodes[prev].next.insert(c, p);
                    let end = i + c.len_utf8();
                    for &(offset, state) in &path[1..] {
                        if let Some(group) = tokens.get(&s[offset..end]) {
                            for &t in group {
                                edges += 1;
                                if edges > MAX_TABLE / 2 {
                                    return Err("Dictionary too large");
                                }
                                nodes[state].edges.insert(t, p);
                            }
                        }
                    }
                }
                path.push((i + c.len_utf8(), p));
            }
            nodes[p].terminal = true;
            if spelling
                .chars()
                .skip(1)
                .any(|c| c.is_uppercase() || matches!(c, '+' | '#'))
            {
                // Mark this path only. An unrelated sibling with the same
                // initial must retain its usual dictionary strength.
                for &(_, i) in &path[1..] {
                    nodes[i].distinctive = true;
                }
            }
        }
        if nodes.len() == 2 {
            return Ok(Self::default());
        }
        // Mark terminals before computing depth so a short and a long form
        // can share a prefix in either order, without paying for a space.
        for parent in 0..nodes.len() {
            let (before, after) = nodes.split_at_mut(parent + 1);
            let item = &before[parent];
            for (&c, &child) in &item.next {
                after[child - parent - 1].phrase = item.phrase || c == ' ';
                after[child - parent - 1].depth = if c == ' ' && item.terminal {
                    0
                } else {
                    item.depth + 1
                };
            }
        }
        let vocab = ids.len();
        let bound = vocab + nodes.len() + 1 + 2 * edges;
        if bound > MAX_TABLE {
            return Err("Dictionary too large");
        }
        let packed = |id: usize| nodes[id].packed(id);
        let mut data = Vec::with_capacity(bound);
        for (piece, flags) in shapes {
            let first = piece
                .trim_start()
                .chars()
                .try_fold(0usize, |p, c| nodes[p].next.get(&c).copied());
            data.push(flags | first.map(packed).unwrap_or(DEAD));
        }
        data.resize(vocab + nodes.len() + 1, 0);
        for (i, node) in nodes.iter().enumerate() {
            data[vocab + i] = data.len() as u32;
            for (&token, &dst) in &node.edges {
                data.extend([token as u32, packed(dst)]);
            }
        }
        data[vocab + nodes.len()] = data.len() as u32;
        Ok(Self { data, vocab })
    }

    #[inline]
    pub(crate) fn step(&self, state: u32, token: usize) -> (u32, f32) {
        let rule = self.data[token];
        if rule & HOLD != 0 {
            return (state, 0.);
        }
        let start = rule & BOUNDARY != 0;
        let id = state & ID;
        let mut next = if id == ROOT || start {
            rule & STATE_MASK
        } else {
            DEAD
        };
        if id > DEAD {
            let i = self.vocab + id as usize;
            let edges = &self.data[self.data[i] as usize..self.data[i + 1] as usize];
            let pairs = edges.as_chunks::<2>().0;
            if let Ok(i) = pairs.binary_search_by_key(&(token as u32), |x| x[0]) {
                next = pairs[i][1]
            }
        }
        let credit = |n: u32| ((n >> 16) & 255) as f32;
        let old = if start && state & TERMINAL != 0 {
            0.
        } else {
            credit(state)
        };
        (next, (credit(next) - old) / 32.)
    }

    pub(crate) fn refund(state: u32) -> f32 {
        if state & TERMINAL == 0 {
            ((state >> 16) & 255) as f32 / 32.
        } else {
            0.
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Context, accepts_vocabulary};

    #[test]
    fn checks_terms_after_normalization() {
        assert!(accepts_vocabulary(&"тест\r\n".repeat(512)));
        assert!(!accepts_vocabulary(&"x\n".repeat(513)));
        let row = "я".repeat(128) + "\n";
        assert!(accepts_vocabulary(&row.repeat(128)));
        assert!(!accepts_vocabulary(&(row.repeat(128) + "x")));
        assert!(!accepts_vocabulary(&"a".repeat(129)));
        assert!(!accepts_vocabulary(&" ".repeat(65_537)));
    }

    fn total(terms: &str, tokens: &[&str]) -> f32 {
        // Exercise language filtering too. The original IDs are not contiguous.
        let mut pieces = vec!["<blk>".to_owned(), "▁unrelated".to_owned()];
        pieces.extend(tokens.iter().map(|s| s.to_string()));
        let ids = std::iter::once(0)
            .chain(2..pieces.len())
            .collect::<Vec<_>>();
        let c = Context::compile(&pieces, &ids, terms, "en").unwrap();
        let mut state = 0;
        let mut score = 0.;
        for i in 1..ids.len() {
            let (s, bonus) = c.step(state, i);
            state = s;
            score += bonus;
        }
        score
    }
    #[test]
    fn dictionary_bonuses_distinguish_russian_vowels() {
        assert!(total("Небо", &["▁не", "бо"]) > 0.);
        assert!(total("нёбо", &["▁Нёбо"]) > 0.);
        assert_eq!(total("Небо", &["▁нё", "бо"]), 0.);
        assert_eq!(total("нёбо", &["▁небо"]), 0.);
    }
    #[test]
    fn short_ordinary_words_only_break_close_contests() {
        for (term, piece) in [("Небо", "▁Небо"), ("Rose", "▁Rose"), ("Дом", "▁дом")]
        {
            let bonus = total(term, &[piece]);
            assert!(bonus > 0. && bonus <= 0.5, "{term} received {bonus}");
        }
        assert!(total("PostgreSQL", &["▁PostgreSQL"]) > 1.);
    }
    #[test]
    fn short_accidental_prefixes_are_neutral() {
        let terms = "Telegram\nДаниил Григорьев";
        assert_eq!(total(terms, &["▁The"]), 0.);
        assert_eq!(total(terms, &["▁Tel"]), 0.);
        assert_eq!(total(terms, &["▁Да"]), 0.);
        assert!(total(terms, &["▁Tele"]) > 0.);
        assert!(total("IT", &["▁it"]) < total("Telegram", &["▁Telegram"]));
        assert!(total("Rose", &["▁Rose"]) < total("Angela Rose", &["▁Angela", "▁Rose"]));
        assert_eq!(total("ΟΣ", &["▁ος"]), total("ΟΣ", &["▁οσ"]));
        assert_eq!(total("่าน", &["อ", "่าน"]), 0.);
    }
    #[test]
    fn technical_capitals_help_only_their_own_prefixes() {
        let ordinary = total("Канада", &["▁Канада"]);
        let labels = "Канада\nКТ\nWebGPU\nPostgreSQL";
        assert_eq!(total(labels, &["▁Канада"]), ordinary);
        assert!(total(labels, &["▁web", "gpu"]) > total("Webgpu", &["▁web", "gpu"]));
        assert!(total(labels, &["▁Postgres", "ql"]) > total("Postgresql", &["▁Postgres", "ql"]));
        assert_eq!(total(labels, &["▁we", "b", "s"]), 0.);
    }
    #[test]
    fn exact_names_help_and_abandoned_prefixes_are_refunded() {
        let hints = "Анна Лосева\nWebGPU";
        assert!(total(hints, &["▁ан", "на"]) > 0.);
        assert_eq!(total(hints, &["▁ан", "на", "▁Ло", "се", "ва", "."]), 4.);
        assert_eq!(total(hints, &["▁ан", "на", "▁Ло", "гова", "."]), 0.);
        assert_eq!(total(hints, &["▁внук", "▁Web", "GPU"]), 4.);
        assert_eq!(total(hints, &["▁other", "web", "GPU"]), 0.);
        assert_eq!(total(hints, &["▁Web", "GPU", "s"]), 0.);
        assert_eq!(total(hints, &["Web", "GPU", "▁", "Web", "GPU"]), 8.);
    }
    #[test]
    fn unspaced_names_and_combining_marks_survive_token_boundaries() {
        for (term, tokens) in [
            ("北京", &["我", "在", "北", "京", "上", "班"][..]),
            ("東京", &["今日は", "東京", "です"]),
            ("ไทย", &["ภาษา", "ไ", "ทย", "สวย"]),
            ("हिन्दी", &["▁हि", "न्", "दी", "▁"]),
            ("عَلِيّ", &["▁عَ", "لِ", "يّ", "،"]),
        ] {
            let expected = total(term, &[term]);
            assert!(expected > 0.);
            assert_eq!(total(term, tokens), expected);
        }
        // Completing a three-letter word now contributes 12/32. The
        // three-letter phrase completion still contributes 72/32.
        assert_eq!(total("git\ngit lab", &["▁Git", "▁Lab"]), 2.625);
        assert_eq!(total("git lab\ngit", &["▁Git", "▁Lab"]), 2.625);
    }
    #[test]
    fn longer_phonetic_hints_retain_their_completion_bonus() {
        assert_eq!(total("Redis\nредис", &["▁ре", "дис"]), 1.5);
        assert_eq!(total("Марина", &["▁Ма", "рина"]), 1.5);
    }
}
