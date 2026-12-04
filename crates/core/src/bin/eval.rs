//! Scores alignment against a line-synced LRC.
//! `eval <aligner-id> <separator-id|none> <word|line> <audio> <lyrics.lrc>` (models from the catalog)

use std::path::PathBuf;
use std::time::Instant;

use std::sync::atomic::AtomicBool;

use anyhow::Result;
use soloveyko_core::aligner::{self, Stars};
use soloveyko_core::sync::{self, LineText};
use soloveyko_core::pipeline::{Pipeline, Request};
use soloveyko_core::refine::{Onsets, Snap};

fn parse_lrc(text: &str) -> Vec<(f64, String)> {
    text.lines()
        .filter_map(|l| {
            let rest = l.strip_prefix('[')?;
            let (ts, words) = rest.split_once(']')?;
            let (m, s) = ts.split_once(':')?;
            let t = m.parse::<f64>().ok()? * 60.0 + s.parse::<f64>().ok()?;
            let words = words.trim();
            (!words.is_empty()).then(|| (t, words.to_string()))
        })
        .collect()
}

/// Lowercase letters and digits with single spaces, so transcripts and lyrics compare on content.
fn normalize(text: &str) -> Vec<char> {
    let cleaned: String = text.to_lowercase().chars().map(|c| if c.is_alphanumeric() { c } else { ' ' }).collect();
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ").chars().collect()
}

/// Character error rate of `hyp` against `reference`.
fn cer(reference: &[char], hyp: &[char]) -> f64 {
    let mut prev: Vec<usize> = (0..=hyp.len()).collect();
    for (i, r) in reference.iter().enumerate() {
        let mut cur = vec![i + 1; hyp.len() + 1];
        for (j, h) in hyp.iter().enumerate() {
            cur[j + 1] = (prev[j] + (r != h) as usize).min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        prev = cur;
    }
    prev[hyp.len()] as f64 / reference.len().max(1) as f64
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [aligner_id, sep, stars, audio_path, lrc] = &args[..] else {
        anyhow::bail!("usage: eval <aligner-id> <separator-id|none> <word|line> <audio> <lyrics.lrc>");
    };
    let stars = if stars == "line" { Stars::Line } else { Stars::Word };
    let mut pipeline = Pipeline::new(soloveyko_core::system::detect())?;
    let req = Request {
        audio: PathBuf::from(audio_path),
        aligner: aligner_id.clone(),
        separator: (sep != "none").then(|| sep.clone()),
    };
    let t = Instant::now();
    let cancel = AtomicBool::new(false);
    let em = pipeline.emissions(&req, &cancel, &mut |_, _| {})?;
    let (frames, dur) = (em.frames, em.duration());
    let secs = t.elapsed().as_secs_f64();
    let lines = parse_lrc(&std::fs::read_to_string(lrc)?);
    for notice in pipeline.take_notices() {
        eprintln!("notice: {notice}");
    }
    let em = pipeline.cached().expect("emissions computed above");
    // `word` scores what the app does (backing vocals split out, gaps filled); `line` is the raw single-pass baseline.
    let times: Vec<Vec<Option<aligner::WordTime>>> = match stars {
        Stars::Word => {
            let texts: Vec<LineText> = lines.iter().map(|(_, l)| LineText::parse(l)).collect();
            sync::sync_lines(em, &|w| pipeline.tokenize(w), &texts, None, &mut |_| {})?
                .into_iter()
                .map(|t| if t.words.is_empty() { t.background } else { t.words })
                .collect()
        }
        Stars::Line => {
            let words: Vec<Vec<Vec<u32>>> = lines.iter().map(|(_, l)| l.split_whitespace().map(|w| pipeline.tokenize(w)).collect()).collect();
            aligner::align(em, &words, 0.0, dur, stars)?
        }
    };
    let transcript = pipeline.transcript().unwrap_or_default();
    if std::env::var("TRANSCRIPT").is_ok() {
        eprintln!("{transcript}");
    }
    // Lyric sites keep ad-libs in parentheses that are often not sung clearly; score the lead text.
    let lyrics: String = lines.iter().map(|(_, l)| LineText::parse(l).words.join(" ")).collect::<Vec<_>>().join(" ");
    let cer = cer(&normalize(&lyrics), &normalize(&transcript));
    if let Ok(path) = std::env::var("WORDS") {
        let rows: Vec<_> = times.iter().map(|l| l.iter().map(|w| w.map(|w| (w.start, w.end, w.confidence))).collect::<Vec<_>>()).collect();
        std::fs::write(path, serde_json::to_string(&rows)?)?;
    }
    let mut result = score(&lines, &times, std::env::var("VERBOSE").is_ok());
    result["cer"] = serde_json::json!((cer * 1000.0).round() / 10.0);
    result["frames"] = serde_json::json!(frames);
    result["secs"] = serde_json::json!(secs);
    // VARIANTS="window:z:lead,..." also scores word starts snapped to vocal onsets with those settings.
    if let (Ok(spec), Some(voice)) = (std::env::var("VARIANTS"), pipeline.voice(&req)) {
        let onsets = Onsets::new(&voice.to_mono(), voice.sample_rate);
        let mut variants = serde_json::Map::new();
        for v in spec.split(',').filter(|v| !v.is_empty()) {
            let p: Vec<f64> = v.split(':').map(|x| x.parse().unwrap()).collect();
            let snap = Snap { window: p[0], min_strength: p[1] as f32, lead: p[2] };
            let mut snapped = times.clone();
            for words in &mut snapped {
                onsets.snap_starts(words, &snap);
            }
            if let Ok(path) = std::env::var("WORDS") {
                let rows: Vec<_> = snapped.iter().map(|l| l.iter().map(|w| w.map(|w| (w.start, w.end, w.confidence))).collect::<Vec<_>>()).collect();
                std::fs::write(format!("{path}.{v}.json"), serde_json::to_string(&rows)?)?;
            }
            variants.insert(v.to_string(), score(&lines, &snapped, false));
        }
        result["variants"] = serde_json::Value::Object(variants);
    }
    println!("{result}");
    Ok(())
}

/// Line-start accuracy of `times` against the LRC's `lines`.
fn score(lines: &[(f64, String)], times: &[Vec<Option<aligner::WordTime>>], verbose: bool) -> serde_json::Value {
    let mut errs = Vec::new();
    let mut conf = Vec::new();
    for ((t_ref, text), wt) in lines.iter().zip(times) {
        let start = wt.iter().flatten().next().map(|w| w.start);
        conf.extend(wt.iter().flatten().map(|w| w.confidence));
        if let Some(s) = start {
            errs.push(s - t_ref);
            if verbose {
                println!("{:7.2} {:7.2} {:+6.2}  {text}", t_ref, s, s - t_ref);
            }
        }
    }
    let mut signed = errs.clone();
    signed.sort_by(f64::total_cmp);
    // LRC files are often stamped consistently early; measure spread around the song's median offset too.
    let offset = signed[signed.len() / 2];
    let pct_of = |v: &[f64], th: f64| 100.0 * v.iter().filter(|e| e.abs() <= th).count() as f64 / v.len() as f64;
    let debiased: Vec<f64> = errs.iter().map(|e| e - offset).collect();
    for e in &mut errs {
        *e = e.abs();
    }
    errs.sort_by(f64::total_cmp);
    serde_json::json!({
        "lines": errs.len(),
        "median_ms": (errs[errs.len() / 2] * 1000.0).round(),
        "within_300ms": pct_of(&errs, 0.3).round(),
        "within_1s": pct_of(&errs, 1.0).round(),
        "offset_ms": (offset * 1000.0).round(),
        "debiased_within_100ms": pct_of(&debiased, 0.1),
        "debiased_within_150ms": pct_of(&debiased, 0.15).round(),
        "debiased_within_300ms": pct_of(&debiased, 0.3).round(),
        "mean_conf": conf.iter().sum::<f32>() / conf.len() as f32,
    })
}
