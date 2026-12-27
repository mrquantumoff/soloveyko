//! Writes down what is sung: which stretches of a song to listen to, in which language, and how the words
//! that come back are cut into lines. [`crate::llama`] runs the models.

use serde::{Deserialize, Serialize};

use crate::aligner::{SAMPLE_RATE, WordTime};

/// How a transcriber is asked, and which languages it knows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Dialect {
    CohereTranscribe,
    Qwen3Asr,
    /// A model the user added.
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Language {
    /// ISO 639-1.
    pub code: &'static str,
    /// In English, as the models know it.
    pub name: &'static str,
}

const fn language(code: &'static str, name: &'static str) -> Language {
    Language { code, name }
}

/// The languages at least one built-in transcriber can write, by name.
pub const LANGUAGES: &[Language] = &[
    language("ar", "Arabic"),
    language("yue", "Cantonese"),
    language("zh", "Chinese"),
    language("cs", "Czech"),
    language("da", "Danish"),
    language("nl", "Dutch"),
    language("en", "English"),
    language("fil", "Filipino"),
    language("fi", "Finnish"),
    language("fr", "French"),
    language("de", "German"),
    language("el", "Greek"),
    language("hi", "Hindi"),
    language("hu", "Hungarian"),
    language("id", "Indonesian"),
    language("it", "Italian"),
    language("ja", "Japanese"),
    language("ko", "Korean"),
    language("mk", "Macedonian"),
    language("ms", "Malay"),
    language("fa", "Persian"),
    language("pl", "Polish"),
    language("pt", "Portuguese"),
    language("ro", "Romanian"),
    language("ru", "Russian"),
    language("es", "Spanish"),
    language("sv", "Swedish"),
    language("th", "Thai"),
    language("tr", "Turkish"),
    language("uk", "Ukrainian"),
    language("vi", "Vietnamese"),
];

const COHERE: &[&str] = &["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"];

impl Language {
    /// The language a tag like `en`, `en-US` or `English` means.
    pub fn find(tag: &str) -> Option<Language> {
        let tag = tag.trim();
        let main = tag.split(['-', '_']).next().unwrap_or_default();
        LANGUAGES.iter().copied().find(|l| l.code.eq_ignore_ascii_case(main) || l.name.eq_ignore_ascii_case(tag))
    }
}

impl Dialect {
    pub fn knows(self, language: Language) -> bool {
        self != Dialect::CohereTranscribe || COHERE.contains(&language.code)
    }
}

/// A stretch of the song and the words heard in it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Clip {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

/// The longest clip the models take, in seconds, less the margin added around it.
const LONGEST: f64 = 28.0;
/// Quieter than this for this long is a pause to cut at.
const PAUSE: f64 = 0.4;
/// Stretches of voice this far apart aren't one clip, so that no model has to listen to silence. They make up words there.
const APART: f64 = 3.0;
const MARGIN: f64 = 0.2;
/// The frames loudness is measured in.
const HOP: usize = SAMPLE_RATE / 20;

/// The stretches of `voice` (16 kHz mono) where somebody sings, cut at pauses.
pub fn clips(voice: &[f32]) -> Vec<(f64, f64)> {
    let secs = HOP as f64 / SAMPLE_RATE as f64;
    let loudness: Vec<f32> = voice.chunks_exact(HOP).map(|c| (c.iter().map(|s| s * s).sum::<f32>() / HOP as f32).sqrt()).collect();
    let mut sorted = loudness.clone();
    sorted.sort_by(f32::total_cmp);
    let Some(&loud) = sorted.get(sorted.len() * 95 / 100) else { return Vec::new() };
    let sung = |i: usize| loudness[i] > (loud * 0.08).max(1e-4);
    let mut spans: Vec<(usize, usize)> = Vec::new();
    for i in (0..loudness.len()).filter(|&i| sung(i)) {
        match spans.last_mut() {
            Some((_, end)) if ((i - *end) as f64) * secs < PAUSE => *end = i + 1,
            _ => spans.push((i, i + 1)),
        }
    }
    spans.retain(|(a, b)| (b - a) as f64 * secs >= 0.15);
    let most = (LONGEST / secs) as usize;
    let mut out: Vec<(usize, usize)> = Vec::new();
    for (mut a, b) in spans {
        // Sung on and on: cut where it is quietest.
        while b - a > most {
            let around = |i: usize| loudness[i - 1] + loudness[i] + loudness[i + 1];
            let cut = (a + most / 2..a + most - 1).min_by(|&i, &j| around(i).total_cmp(&around(j))).unwrap_or(a + most);
            out.push((a, cut));
            a = cut;
        }
        match out.last_mut() {
            Some(last) if b - last.0 <= most && (a - last.1) as f64 * secs < APART => last.1 = b,
            _ => out.push((a, b)),
        }
    }
    let length = voice.len() as f64 / SAMPLE_RATE as f64;
    out.iter().filter(|(a, b)| (b - a) as f64 * secs >= 0.4).map(|&(a, b)| ((a as f64 * secs - MARGIN).max(0.0), (b as f64 * secs + MARGIN).min(length))).collect()
}

/// Models get stuck on held notes and write one phrase over and over. That many repeats become two.
pub fn unstuck(text: &str) -> String {
    const LONGEST_PHRASE: usize = 12;
    const REPEATS: usize = 5;
    let words: Vec<&str> = text.split_whitespace().collect();
    let keys: Vec<String> = words.iter().map(|w| w.chars().filter(|c| c.is_alphanumeric()).flat_map(char::to_lowercase).collect()).collect();
    let mut out: Vec<&str> = Vec::new();
    let mut at = 0;
    while at < words.len() {
        let stuck = (1..=LONGEST_PHRASE).find_map(|n| {
            let phrase = keys.get(at..at + n)?;
            let times = keys[at..].chunks_exact(n).take_while(|c| *c == phrase).count();
            (times >= REPEATS && phrase.iter().any(|k| !k.is_empty())).then_some((n, times))
        });
        match stuck {
            Some((n, times)) => {
                out.extend(&words[at..at + 2 * n]);
                at += n * times;
            }
            None => {
                out.push(words[at]);
                at += 1;
            }
        }
    }
    out.iter().map(|w| squeezed(w)).collect::<Vec<_>>().join(" ")
}

/// "Mmmmmmmmm" with at most three of a letter in a row.
fn squeezed(word: &str) -> String {
    let mut out = String::new();
    let mut run = 0;
    let mut last = None;
    for c in word.chars() {
        run = if last == Some(c) { run + 1 } else { 1 };
        last = Some(c);
        if run <= 3 || c.is_ascii_digit() {
            out.push(c);
        }
    }
    out
}

/// A line of written lyrics and when each of its words is sung.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Written {
    pub text: String,
    #[serde(skip)]
    pub times: Vec<Option<WordTime>>,
}

/// Cuts words into lines the way lyrics are written: where a sentence ends, where the singer pauses, and
/// where a line would grow too long.
pub fn lines(words: &[(String, Option<WordTime>)]) -> Vec<Written> {
    const LONG: usize = 44;
    let mut out = Vec::new();
    let mut from = 0;
    for at in 0..words.len() {
        let last = at + 1 == words.len();
        if last || breaks(words, at) >= 1.0 {
            split(&words[from..=at], LONG, &mut out);
            from = at + 1;
        }
    }
    out
}

/// How much the end of a word looks like the end of a line; 1 or more certainly is one.
fn breaks(words: &[(String, Option<WordTime>)], at: usize) -> f64 {
    let word = words[at].0.trim_end_matches(['"', '\'', '”', '’', ')', '»']);
    let written = if word.ends_with(['.', '!', '?', '…', '。', '！', '？']) {
        1.0
    } else if word.ends_with([',', ';', ':', '，', '、']) {
        0.5
    } else {
        0.0
    };
    let pause = match (words[at].1, words.get(at + 1).and_then(|w| w.1)) {
        (Some(a), Some(b)) => (b.start - a.end).max(0.0),
        _ => 0.0,
    };
    written + pause / 0.8
}

fn split(words: &[(String, Option<WordTime>)], long: usize, out: &mut Vec<Written>) {
    let length = |w: &[(String, Option<WordTime>)]| w.iter().map(|w| w.0.chars().count() + 1).sum::<usize>().saturating_sub(1);
    let whole = length(words);
    if whole > long && words.len() > 3 {
        // The likeliest place, the nearer the middle the better.
        let score = |at: usize| breaks(words, at) - (length(&words[..=at]) as f64 / whole as f64 - 0.5).abs() * 1.5;
        let at = (0..words.len() - 1).max_by(|&a, &b| score(a).total_cmp(&score(b))).unwrap_or(0);
        split(&words[..=at], long, out);
        split(&words[at + 1..], long, out);
        return;
    }
    let text = words.iter().map(|w| w.0.as_str()).collect::<Vec<_>>().join(" ");
    // Lyrics don't end lines with full stops or commas.
    let text = if text.ends_with("...") { &text } else { text.trim_end_matches(['.', ',', ';', '。', '，']) };
    let mut chars = text.chars();
    let text: String = chars.next().map(|c| c.to_uppercase().chain(chars).collect()).unwrap_or_default();
    out.push(Written { text, times: words.iter().map(|w| w.1).collect() });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn voice(parts: &[(f64, f32)]) -> Vec<f32> {
        parts.iter().flat_map(|&(secs, level)| (0..(secs * SAMPLE_RATE as f64) as usize).map(move |i| if i % 2 == 0 { level } else { -level })).collect()
    }

    #[test]
    fn listens_only_where_somebody_sings() {
        assert!(clips(&[]).is_empty());
        assert!(clips(&voice(&[(10.0, 0.0)])).is_empty());
        let found = clips(&voice(&[(5.0, 0.0), (4.0, 0.3), (1.0, 0.0), (3.0, 0.3), (10.0, 0.001), (2.0, 0.3)]));
        let near = |(a, b): (f64, f64), want: (f64, f64)| (a - want.0).abs() < 0.11 && (b - want.1).abs() < 0.11;
        assert_eq!(found.len(), 2, "{found:?}");
        assert!(near(found[0], (4.8, 13.2)) && near(found[1], (22.8, 25.0)), "{found:?}");
    }

    #[test]
    fn cuts_endless_singing_where_it_is_quietest() {
        let found = clips(&voice(&[(20.0, 0.3), (0.2, 0.1), (30.0, 0.3)]));
        assert!(found.iter().all(|(a, b)| b - a <= LONGEST + 2.0 * MARGIN + 0.01), "{found:?}");
        assert!((found[0].1 - 20.3).abs() < 0.2, "{found:?}");
        assert!(found.windows(2).all(|w| w[1].0 <= w[0].1), "nothing is skipped: {found:?}");
    }

    #[test]
    fn a_stuck_model_is_cut_short() {
        assert_eq!(unstuck("Oh, oh, oh oh oh oh. Stay with me"), "Oh, oh, Stay with me");
        assert_eq!(unstuck("I love you I love you I love you"), "I love you I love you I love you");
        assert_eq!(unstuck(&format!("Hey {}", "la la land ".repeat(9))), "Hey la la land la la land");
        assert_eq!(unstuck("Hmmmmmmmm in 1000000"), "Hmmm in 1000000");
        assert_eq!(unstuck(""), "");
    }

    #[test]
    fn finds_languages_by_tag_and_name() {
        assert_eq!(Language::find("en-US").unwrap().name, "English");
        assert_eq!(Language::find("ukrainian").unwrap().code, "uk");
        assert_eq!(Language::find(""), None);
        assert!(!Dialect::CohereTranscribe.knows(Language::find("tr").unwrap()));
        assert!(Dialect::Qwen3Asr.knows(Language::find("tr").unwrap()));
        assert!(COHERE.iter().all(|c| Language::find(c).is_some()));
    }

    #[test]
    fn breaks_lines_at_sentences_pauses_and_commas() {
        let timed = |text: &str, gaps: &[usize]| -> Vec<(String, Option<WordTime>)> {
            let mut at = 0.0;
            text.split_whitespace()
                .enumerate()
                .map(|(i, w)| {
                    at += if gaps.contains(&i) { 1.2 } else { 0.05 };
                    let start = at;
                    at += 0.3;
                    (w.to_string(), Some(WordTime { start, end: at, confidence: 0.0 }))
                })
                .collect()
        };
        let text = |l: Vec<Written>| l.into_iter().map(|l| l.text).collect::<Vec<_>>();
        assert_eq!(text(lines(&timed("Hold me now. don't let go baby stay", &[6]))), ["Hold me now", "Don't let go", "Baby stay"]);
        assert_eq!(text(lines(&timed("I was walking down the empty street, thinking of the things you said to me", &[]))), ["I was walking down the empty street", "Thinking of the things you said to me"]);
        assert!(lines(&[]).is_empty());
        let l = lines(&timed("One two. three", &[]));
        assert_eq!(l.iter().map(|l| l.times.len()).collect::<Vec<_>>(), [2, 1]);
    }
}
