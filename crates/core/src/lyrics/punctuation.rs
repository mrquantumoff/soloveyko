//! Punctuation written apart from the words, like the dash in `туда-сюда — это` or the quotes in `« Bonjour »`.
//! Nobody sings it, so it belongs to a neighbouring word instead of being one.

use std::sync::OnceLock;

use regex::Regex;

use super::model::Word;

/// Symbols that are read aloud ("you & me", "100 %"), so they stay words.
fn is_spoken_symbol(c: char) -> bool {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"^[&＆@＠#＃%％+＋=＝№\p{Sc}]$").unwrap());
    re.is_match(c.encode_utf8(&mut [0; 4]))
}

pub fn is_unsung(text: &str) -> bool {
    !text.trim().is_empty() && !text.chars().any(|c| c.is_alphanumeric() || is_spoken_symbol(c))
}

/// Brackets, quotes and Spanish marks that open what follows them.
fn opens(text: &str) -> bool {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[\p{Ps}\p{Pi}¿¡⸘]+$").unwrap()).is_match(text.trim())
}

/// Writes `b` after `a` as one word, which keeps the time of `sung`, the one of them that is a word.
fn join(a: Word, b: Word, sung: (Option<f64>, Option<f64>)) -> Word {
    let gap = if a.space_after { " " } else { "" };
    let (begin, end) = if sung == (None, None) { (a.begin.or(b.begin), b.end.or(a.end)) } else { sung };
    Word { text: format!("{}{gap}{}", a.text, b.text), begin, end, space_after: b.space_after }
}

/// Joins words that are only punctuation to the word before them, or to the one after when they open it or
/// come first. The spaces between them stay. Words with nothing sung among them are left alone.
pub fn attach_punctuation(words: Vec<Word>) -> Vec<Word> {
    if words.iter().all(|w| is_unsung(&w.text)) {
        return words;
    }
    let mut out: Vec<Word> = Vec::with_capacity(words.len());
    let mut waiting: Option<Word> = None;
    for word in words {
        if is_unsung(&word.text) {
            if waiting.is_none() && !opens(&word.text) && let Some(prev) = out.pop() {
                let sung = (prev.begin, prev.end);
                out.push(join(prev, word, sung));
            } else {
                waiting = Some(match waiting.take() {
                    Some(before) => join(before, word, (None, None)),
                    None => word,
                });
            }
            continue;
        }
        let sung = (word.begin, word.end);
        out.push(match waiting.take() {
            Some(before) => join(before, word, sung),
            None => word,
        });
    }
    if let Some(rest) = waiting
        && let Some(prev) = out.pop()
    {
        let sung = (prev.begin, prev.end);
        out.push(join(prev, rest, sung));
    }
    out
}
