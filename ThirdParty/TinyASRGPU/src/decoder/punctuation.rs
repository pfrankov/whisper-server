//! The embedded English model restores punctuation and casing on the CPU for
//! every acoustic backend. Keep the ASR's own UTF-16 evidence on lexical
//! characters; punctuation has no independent acoustic confidence.
use super::{Decoded, Decoder};
use tinyasr::Word;

impl Decoder {
    /// Native GPU batches have independent punctuation contexts. Restore
    /// them concurrently using the same read-only formatter, in place and
    /// in original recording order. No duplicate model weights are needed.
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    pub(crate) fn punctuate_batch(&self, rows: &mut [Decoded]) {
        if self.punctuation.is_none() || rows.is_empty() {
            return;
        }
        let workers = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(4)
            .min(rows.len());
        let chunk = rows.len().div_ceil(workers);
        let format = |batch: &mut [Decoded]| {
            for row in batch {
                *row = self.punctuate(std::mem::take(row));
            }
        };
        if workers == 1 {
            format(rows);
        } else {
            std::thread::scope(|scope| {
                for batch in rows.chunks_mut(chunk) {
                    scope.spawn(|| format(batch));
                }
            });
        }
    }

    pub(super) fn punctuate(&self, mut out: Decoded) -> Decoded {
        let Some(pnc) = &self.punctuation else {
            return out;
        };
        // The live worker may commit an exact cached draft instead of
        // decoding it again. Format every window identically to files,
        // with balanced quotes; a growing draft can revise punctuation.
        let mut words = words(&out.text);
        pnc.apply_words(&mut words);
        out = remap(out, &words);
        for (_, rival) in &mut out.rivals {
            *rival = self.punctuate(std::mem::take(rival));
        }
        out
    }
}

fn words(text: &str) -> Vec<Word> {
    text.split_whitespace()
        .map(|w| Word {
            text: w.into(),
            start: 0.,
            end: 0.,
            join: false,
        })
        .collect()
}

fn equivalent(a: char, b: char) -> bool {
    a == b || a.to_lowercase().eq(b.to_lowercase())
}

// A PnC word preserves its lexical characters; any changed punctuation is
// attached to the nearest lexical frame. Original character evidence and
// substitution ranges are rebased through the same mapping.
fn remap(mut old: Decoded, words: &[Word]) -> Decoded {
    let mut new = Decoded::default();
    let mut offsets = vec![None; old.frames.len()];
    let mut old_pos = 0;
    let mut old_bytes = 0;
    for (source, restored) in old.text.split_whitespace().zip(words) {
        // Decoded emits ordinary spaces. Skip any nonprinting whitespace
        // without assigning a source word a neighbour's frame.
        let byte_start = source.as_ptr() as usize - old.text.as_ptr() as usize;
        let start = old_pos + old.text[old_bytes..byte_start].encode_utf16().count();
        old_bytes = byte_start + source.len();
        old_pos = start + source.encode_utf16().count();
        if restored.text.is_empty() {
            continue;
        }
        let mut src = Vec::new();
        let mut pos = start;
        for c in source.chars() {
            src.push((c, pos));
            pos += c.len_utf16();
        }
        let lexical =
            |c: char| !c.is_whitespace() && !matches!(c, ',' | '.' | '?' | '!' | ':' | '—' | '"');
        let same_words = source
            .chars()
            .filter(|&c| lexical(c))
            .zip(restored.text.chars().filter(|&c| lexical(c)))
            .all(|(a, b)| equivalent(a, b))
            && source.chars().filter(|&c| lexical(c)).count()
                == restored.text.chars().filter(|&c| lexical(c)).count();
        let target = if same_words {
            restored.text.as_str()
        } else {
            source
        };
        if !new.text.is_empty() {
            new.text.push(' ');
            new.frames.push(old.frames[start]);
            new.margins.push(old.margins[start]);
        }
        let mut cursor = 0;
        let mut anchor = start;
        for c in target.chars() {
            // Never skip an original lexical character while matching an
            // inserted quote, comma or period.
            let matching = (cursor..src.len())
                .take_while(|&i| i == cursor || !lexical(src[i - 1].0))
                .find(|&i| equivalent(src[i].0, c));
            let at = new.frames.len();
            new.text.push(c);
            if let Some(i) = matching {
                let (original, p) = src[i];
                anchor = p + original.len_utf16() - 1;
                cursor = i + 1;
                for j in 0..c.len_utf16() {
                    let k = p + j.min(original.len_utf16() - 1);
                    new.frames.push(old.frames[k]);
                    new.margins.push(old.margins[k]);
                    offsets[k] = Some(at + j);
                }
            } else {
                new.frames
                    .extend(std::iter::repeat_n(old.frames[anchor], c.len_utf16()));
                new.margins.extend(std::iter::repeat_n(0, c.len_utf16()));
            }
        }
    }
    let units: Vec<_> = new.text.encode_utf16().collect();
    let mut edits = old.substitutions.as_slice();
    while let [from, to, n, rest @ ..] = edits {
        let (a, b, n) = (*from as usize, *to as usize, *n as usize);
        if rest.len() < n {
            break;
        }
        edits = &rest[n..];
        let Some(mapped) = offsets.get(a..b).filter(|m| !m.is_empty()) else {
            continue;
        };
        let Some(start) = mapped[0] else { continue };
        if !mapped
            .iter()
            .enumerate()
            .all(|(i, m)| *m == Some(start + i))
        {
            continue;
        }
        let end = start + mapped.len();
        let Ok(replacement) = String::from_utf16(&rest[..n]) else {
            continue;
        };
        let original = String::from_utf16_lossy(&units[start..end]);
        let correction = if original.chars().all(char::is_uppercase) {
            replacement.to_uppercase()
        } else if original.starts_with(char::is_uppercase) {
            let mut chars = replacement.chars();
            chars
                .next()
                .into_iter()
                .flat_map(char::to_uppercase)
                .chain(chars)
                .collect()
        } else {
            replacement
        };
        let correction: Vec<_> = correction.encode_utf16().collect();
        if end <= u16::MAX as usize && correction.len() <= u16::MAX as usize {
            new.substitutions
                .extend([start as u16, end as u16, correction.len() as u16]);
            new.substitutions.extend(correction);
        }
    }
    new.rivals = std::mem::take(&mut old.rivals);
    new
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn attached_dash_keeps_both_words_and_their_frames() {
        let source = "hello world";
        let old = Decoded {
            text: source.into(),
            frames: (0..source.len() as u16).collect(),
            margins: vec![30; source.len()],
            ..Default::default()
        };
        let mut formatted = words(source);
        formatted[0].text = "Hello —".into();
        let out = remap(old, &formatted);
        assert_eq!(out.text, "Hello — world");
        assert_eq!(&out.frames[..5], &[0, 1, 2, 3, 4]);
        assert_eq!(&out.frames[8..], &[6, 7, 8, 9, 10]);
        assert_eq!(&out.margins[5..7], &[0, 0]);
        assert!(out.frames.windows(2).all(|w| w[0] <= w[1]));
    }
    #[test]
    fn keeps_lexical_frames_margins_and_local_edit_after_punctuation() {
        let source = "hello world 🌙";
        let len = source.encode_utf16().count();
        let old = Decoded {
            text: source.into(),
            frames: (0..len as u16).collect(),
            margins: vec![30; len],
            substitutions: vec![6, 11, 4, 119, 111, 114, 100],
            ..Default::default()
        };
        let out = remap(old, &words("\"Hello, World\" 🌙!"));
        assert_eq!(out.text, "\"Hello, World\" 🌙!");
        assert_eq!(out.text.encode_utf16().count(), out.frames.len());
        assert_eq!(out.frames.len(), out.margins.len());
        assert!(out.frames.windows(2).all(|w| w[0] <= w[1]));
        assert_eq!(&out.frames[8..13], &[6, 7, 8, 9, 10]);
        assert_eq!(&out.margins[8..13], &[30; 5]);
        assert_eq!(&out.substitutions, &[8, 13, 4, 87, 111, 114, 100]);
    }
}
