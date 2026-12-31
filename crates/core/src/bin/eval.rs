//! Scores alignment against a line-synced LRC.
//! `eval <aligner-id,...> <separator-id|none> <word|line> <audio> <lyrics.lrc>` (models from the catalog)

use std::path::PathBuf;
use std::time::Instant;

use std::sync::atomic::AtomicBool;

use anyhow::Result;
use soloveyko_core::aligner::{self, Pull, Stars};
use soloveyko_core::sync::{self, Background, LINE_PULL, LineText, LineTimes};
use soloveyko_core::nudge;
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
        aligners: aligner_id.split(',').map(String::from).collect(),
        separator: (sep != "none").then(|| sep.clone()),
        stems: Default::default(),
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
    // NUDGE="<file>" writes what `nudge` takes for every lead word, after its number and the start it moves, as `f32`s.
    if let Ok(path) = std::env::var("NUDGE") {
        let words: Vec<Vec<Vec<u32>>> = lines.iter().map(|(_, l)| LineText::parse(l).words.iter().map(|w| pipeline.tokenize(w)).collect()).collect();
        let starts = aligner::align(em, &words, 0.0, dur, Stars::Word)?;
        let timed = starts.iter().flatten().enumerate().filter_map(|(n, w)| Some((n as f32, w.as_ref()?.start as f32)));
        let bands = em.bands.as_ref().expect("the pipeline keeps the sound");
        let rows = timed.zip(nudge::all_inputs(em, bands, &words, &starts)).flat_map(|((n, start), inputs)| [n, start].into_iter().chain(inputs));
        std::fs::write(path, rows.flat_map(f32::to_le_bytes).collect::<Vec<u8>>())?;
    }
    // `word` scores what the app does (backing vocals split out, gaps filled); `line` is the raw single-pass baseline.
    let times: Vec<Vec<Option<aligner::WordTime>>> = match stars {
        Stars::Word => {
            let texts: Vec<LineText> = lines.iter().map(|(_, l)| LineText::parse(l)).collect();
            pipeline
                .align(&texts, None, &mut |_| {})?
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
    let lead_cer = cer(&normalize(&lyrics), &normalize(&transcript));
    if let Ok(path) = std::env::var("WORDS") {
        let rows: Vec<_> = times.iter().map(|l| l.iter().map(|w| w.map(|w| (w.start, w.end, w.confidence))).collect::<Vec<_>>()).collect();
        std::fs::write(path, serde_json::to_string(&rows)?)?;
    }
    let mut result = score(&lines, &times, std::env::var("VERBOSE").is_ok());
    result["cer"] = serde_json::json!((lead_cer * 1000.0).round() / 10.0);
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
    // STAR="logp,..." also scores the alignment with the wildcard at those log-probabilities instead of the model's own.
    if let Ok(spec) = std::env::var("STAR") {
        let texts: Vec<LineText> = lines.iter().map(|(_, l)| LineText::parse(l)).collect();
        let mut out = serde_json::Map::new();
        for v in spec.split(',').filter(|v| !v.is_empty()) {
            let mut em = aligner::Emissions { logp: em.logp.clone(), adlibs: em.adlibs.clone(), loudness: em.loudness.clone(), bands: em.bands.clone(), ..*em };
            em.set_star(v.parse()?);
            let synced = sync::sync_lines(&em, None, &|w| pipeline.tokenize(w), &texts, None, &mut |_| {})?;
            let times: Vec<_> = synced.into_iter().map(|t| if t.words.is_empty() { t.background } else { t.words }).collect();
            out.insert(v.to_string(), score(&lines, &times, false));
        }
        result["star"] = serde_json::Value::Object(out);
    }
    // BG="penalty[:c][w][:lead_in],..." scores the backing-vocal pass with that lead penalty, `c` singing each
    // group as one phrase, `w` forgetting where groups sat (as the editor does), `o` listening for them among the lead
    // even if the model writes them apart, and `lead_in` seconds allowed before the line's first word.
    // BG_WORDS="<path>" writes the times of each to `<path>.<settings>.json`.
    if let Ok(spec) = std::env::var("BG") {
        let texts: Vec<LineText> = lines.iter().map(|(_, l)| LineText::parse(l)).collect();
        let mut out = serde_json::Map::new();
        for v in spec.split(',').filter(|v| !v.is_empty()) {
            let mut parts = v.split(':');
            let penalty = parts.next().unwrap_or("0");
            let flags = parts.next().unwrap_or("");
            let lead_in = parts.next().map_or(Ok(1.0), str::parse)?;
            let opts = Background { lead_penalty: penalty.parse()?, contiguous: flags.contains('c'), lead_in };
            let fed: Vec<LineText> = texts.iter().map(|t| if flags.contains('w') { LineText { groups: Vec::new(), ..t.clone() } } else { t.clone() }).collect();
            let one = flags.contains('o').then(|| aligner::Emissions { logp: em.logp.clone(), adlibs: None, loudness: em.loudness.clone(), bands: em.bands.clone(), ..*em });
            let synced = sync::sync_lines_with(one.as_ref().unwrap_or(em), None, &|w| pipeline.tokenize(w), &fed, None, opts, LINE_PULL, &mut |_| {})?;
            if let Ok(path) = std::env::var("BG_WORDS") {
                let rows: Vec<Vec<_>> = synced.iter().map(|l| l.background.iter().map(|w| w.map(|w| (w.start, w.end, w.confidence))).collect()).collect();
                std::fs::write(format!("{path}.{v}.json"), serde_json::to_string(&rows)?)?;
            }
            out.insert(v.to_string(), score_background(&texts, &synced, std::env::var("VERBOSE").is_ok()));
        }
        result["background"] = serde_json::Value::Object(out);
    }
    // LINE_TIMES="slack:per_second:max,..." gives the aligner every other line's LRC time, pulled with those settings, and
    // scores the lines in between, whose times it never saw. `max` 0 is the alignment without line times.
    if let Ok(spec) = std::env::var("LINE_TIMES") {
        let mut out = serde_json::Map::new();
        for v in spec.split(',').filter(|v| !v.is_empty()) {
            let p: Vec<f64> = v.split(':').map(str::parse).collect::<Result<_, _>>()?;
            let pull = Pull { slack: p[0], per_second: p[1], max: p[2] as f32 };
            // Times as the file has them, 7 s late as for another upload, and one in five of them wrong by 4 s.
            let given: [(&str, fn(usize, f64) -> f64); 3] =
                [("as_is", |_, t| t), ("shifted", |_, t| t + 7.0), ("some_wrong", |i, t| if i % 10 == 0 { t + 4.0 } else { t })];
            for (name, given) in given {
                let texts: Vec<LineText> = lines
                    .iter()
                    .enumerate()
                    .map(|(i, (t, l))| {
                        let text = LineText::parse(l);
                        let leads = !text.background_first || text.words.is_empty();
                        LineText { begin: (i % 2 == 0 && leads).then(|| given(i, *t)), ..text }
                    })
                    .collect();
                let synced = sync::sync_lines_with(em, None, &|w| pipeline.tokenize(w), &texts, None, Background::default(), pull, &mut |_| {})?;
                out.insert(format!("{v} {name}"), score_unseen(&lines, &texts, &synced));
            }
        }
        result["lines_given"] = serde_json::Value::Object(out);
    }
    println!("{result}");
    Ok(())
}

/// Counts, over lead lines the aligner got no time for, how many start within 0.3 s and 1 s of the LRC once the
/// song's median offset is taken off.
fn score_unseen(lines: &[(f64, String)], texts: &[LineText], times: &[LineTimes]) -> serde_json::Value {
    let mut errs: Vec<f64> = (lines.iter().zip(texts).zip(times))
        .enumerate()
        .filter(|(i, ((_, text), _))| i % 2 == 1 && !text.background_first)
        .filter_map(|(_, (((t, _), _), times))| Some(times.words.iter().flatten().next()?.start - t))
        .collect();
    errs.sort_by(f64::total_cmp);
    let offset = errs.get(errs.len() / 2).copied().unwrap_or(0.0);
    let within = |secs: f64| errs.iter().filter(|e| (*e - offset).abs() <= secs).count();
    serde_json::json!({ "lines": errs.len(), "within_300ms": within(0.3), "within_1s": within(1.0) })
}

/// Plausibility of the backing-vocal times, judged against where each `(...)` group sat in the text.
///
/// There is no word-level truth for adlibs, so this checks what the text implies: a group starts no
/// earlier than the lead word written before it and no later than shortly after the lead word written
/// after it. It also counts the known failure shapes: an adlib laid over the lead's identical word, an
/// adlib stretched past 1.5 s, and a group torn apart by a gap over 1 s.
fn score_background(texts: &[LineText], times: &[LineTimes], verbose: bool) -> serde_json::Value {
    let norm = |w: &str| w.to_lowercase().chars().filter(|c| c.is_alphanumeric()).collect::<String>();
    let (mut groups, mut placed, mut words, mut timed, mut collide, mut long, mut torn) = (0, 0, 0, 0, 0, 0, 0);
    let mut conf = Vec::new();
    for (text, t) in texts.iter().zip(times) {
        if text.words.is_empty() {
            continue;
        }
        let lead: Vec<_> = t.words.iter().map(|w| w.map(|w| (w.start, w.end))).collect();
        let mut first = 0;
        for g in &text.groups {
            let bg = &t.background[first..first + g.len];
            let names = &text.background[first..first + g.len];
            first += g.len;
            groups += 1;
            words += g.len;
            timed += bg.iter().flatten().count();
            conf.extend(bg.iter().flatten().map(|w| w.confidence));
            for (w, name) in bg.iter().zip(names) {
                let Some(w) = w else { continue };
                if w.end - w.start > 1.5 {
                    long += 1;
                }
                let echo = text.words.iter().zip(&lead).any(|(lw, lt)| {
                    lt.is_some_and(|(s, e)| norm(lw) == norm(name) && (w.end.min(e) - w.start.max(s)) / (w.end.max(e) - w.start.min(s)) > 0.5)
                });
                collide += echo as usize;
            }
            let starts: Vec<f64> = bg.iter().flatten().map(|w| w.start).collect();
            if bg.iter().flatten().zip(bg.iter().flatten().skip(1)).any(|(a, b)| b.start - a.end > 1.0) {
                torn += 1;
            }
            let Some(&start) = starts.first() else { continue };
            let before = g.after.checked_sub(1).and_then(|i| lead.get(i).copied().flatten());
            let after = lead.get(g.after).copied().flatten();
            let last = lead.iter().flatten().last().copied();
            let (lo, hi) = match (before, after) {
                (Some(b), Some(a)) => (b.0 - 0.3, a.0 + 1.5),
                (Some(b), None) => (b.0 - 0.3, last.map_or(f64::MAX, |l| l.1 + 2.0)),
                (None, Some(a)) => (a.0 - 1.5, a.1 + 0.5),
                (None, None) => (f64::MIN, f64::MAX),
            };
            let ok = (lo..=hi).contains(&start);
            placed += ok as usize;
            if verbose && !ok {
                println!("misplaced {start:7.2} not in [{lo:.2}, {hi:.2}]  {} ({})", text.words.join(" "), names.join(" "));
            }
        }
    }
    let pct = |n: usize, d: usize| (1000.0 * n as f64 / d.max(1) as f64).round() / 10.0;
    serde_json::json!({
        "groups": groups,
        "placed": pct(placed, groups),
        "words": words,
        "timed": pct(timed, words),
        "echo_on_lead": pct(collide, timed),
        "over_1_5s": pct(long, timed),
        "torn_groups": pct(torn, groups),
        "mean_conf": conf.iter().sum::<f32>() / conf.len().max(1) as f32,
    })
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
