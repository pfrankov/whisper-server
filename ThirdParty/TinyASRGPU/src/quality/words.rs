//! The browser uses Intl.Segmenter and locale-aware spelling keys.
//! Keep byte offsets in native text and UTF-16 offsets in decoder maps.
use super::align::opening;
use icu_casemap::CaseMapper;
use icu_locale_core::{LanguageIdentifier, langid};
use icu_segmenter::WordSegmenter;
use unicode_normalization::UnicodeNormalization;

#[derive(Clone, Copy)]
pub(crate) struct Casing(&'static LanguageIdentifier);

impl Default for Casing {
    fn default() -> Self {
        Self::new("und")
    }
}

impl Casing {
    pub(crate) fn new(language: &str) -> Self {
        static TR: LanguageIdentifier = langid!("tr");
        static AZ: LanguageIdentifier = langid!("az");
        static LT: LanguageIdentifier = langid!("lt");
        static UND: LanguageIdentifier = langid!("und");
        Self(match language {
            "tr" => &TR,
            "az" => &AZ,
            "lt" => &LT,
            _ => &UND,
        })
    }
    pub(super) fn upper(self, s: &str) -> String {
        CaseMapper::new()
            .uppercase_to_string(s, self.0)
            .into_owned()
    }
    pub(super) fn lower(self, s: &str) -> String {
        CaseMapper::new()
            .lowercase_to_string(s, self.0)
            .into_owned()
    }
    pub(crate) fn key(self, s: &str) -> String {
        if s.chars()
            .all(|c| matches!(c, 'a'..='z' | 'а'..='я' | 'ё' | 'і' | 'ї' | 'є' | 'ґ'))
        {
            return s.to_owned();
        }
        let text = self.lower(&s.nfkc().collect::<String>());
        if text.contains('ς') {
            text.replace('ς', "σ")
        } else {
            text
        }
    }
}

pub(super) fn units(text: &str) -> Vec<(usize, &str)> {
    let mut previous = 0;
    let words = WordSegmenter::new_dictionary(Default::default());
    let mut spans = words
        .segment_str(text)
        .iter_with_word_type()
        .filter_map(|(end, kind)| {
            let start = std::mem::replace(&mut previous, end);
            kind.is_word_like().then_some((start, end))
        })
        .peekable();
    let mut result = Vec::new();
    while let Some((mut start, mut end)) = spans.next() {
        if start > 0
            && matches!(text.as_bytes()[start - 1], b'.' | b'#' | b'@')
            && text[..start - 1]
                .chars()
                .next_back()
                .is_none_or(|c| c.is_whitespace() || opening(c))
        {
            start -= 1;
        }
        if text[end..].starts_with("++") {
            end += 2
        } else if text[end..].starts_with('#') {
            end += 1
        }
        while text[end..].starts_with('&') && spans.peek().is_some_and(|p| p.0 == end + 1) {
            end = spans.next().unwrap().1;
        }
        result.push((start, &text[start..end]));
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn distinct_terms_and_complex_scripts() {
        let text = "C++ C# .NET AT&T #Friday あい";
        let labels: Vec<_> = units(text).into_iter().map(|(_, s)| s).collect();
        assert_eq!(&labels[..5], &["C++", "C#", ".NET", "AT&T", "#Friday"]);
        let thai = units("ภาษาไทยเป็นภาษาที่สวยงาม");
        assert!(thai.len() >= 4);
        assert_eq!(
            thai.iter().map(|(_, s)| *s).collect::<String>(),
            "ภาษาไทยเป็นภาษาที่สวยงาม"
        );
    }
    #[test]
    fn locale_spelling_is_applied_to_whole_words() {
        for lang in ["tr", "az"] {
            let c = Casing::new(lang);
            assert_eq!(c.key("Iİıi"), "ıiıi");
            assert_eq!(c.upper("ışık izin"), "IŞIK İZİN");
        }
        assert_eq!(Casing::new("lt").key("Ì"), "i\u{307}\u{300}");
        assert_eq!(Casing::new("ru").key("Ёлка"), "ёлка");
        assert_ne!(Casing::new("ru").key("нёбо"), Casing::new("ru").key("небо"));
    }
}
