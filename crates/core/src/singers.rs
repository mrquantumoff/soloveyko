//! Which of two singers sings each line, told from the sound of the voice alone.
//!
//! Every line of the separated vocals becomes a voiceprint, and the voiceprints fall into two groups. A line too
//! short or quiet to tell goes with the lines around it, since singers rarely take turns within a few words.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use anyhow::{Context, Result, ensure};
use ort::session::Session;
use ort::value::TensorRef;
use rustfft::FftPlanner;
use rustfft::num_complex::Complex32;

use crate::lyrics::ops::{SINGERS, all_lines, is_empty_line, line_begin, line_end};
use crate::lyrics::{AgentType, Line, LyricsDoc};
use crate::models::{self, Model, Role};
use crate::pipeline::{Pipeline, Request, Stage};
use crate::system::SystemInfo;

/// The model that hears whose voice it is.
pub const MODEL: &str = "redimnet-m";
pub const SAMPLE_RATE: usize = 16_000;

/// The network without its weights, written by `tools/voices/export.py`. They stay in the file its makers publish,
/// `model.pt` beside it.
const GRAPH: &[u8] = include_bytes!("../assets/redimnet-m.onnx");

/// Puts the graph beside the weights in `dir` and returns its path.
pub fn prepare(dir: &Path) -> Result<PathBuf> {
    let out = dir.join("graph.onnx");
    // Another window may be writing the same file.
    let tmp = dir.join(format!("graph.{}.tmp", std::process::id()));
    std::fs::write(&tmp, GRAPH)?;
    std::fs::rename(&tmp, &out)?;
    Ok(out)
}

/// The separator to hear the voices with: the chosen one, else an installed one, the recommended first. The beat
/// has to go even when words are timed without separation.
pub fn separator(chosen: Option<&str>, system: &SystemInfo) -> Option<&'static Model> {
    if let Some(id) = chosen {
        return models::get(id).filter(|m| m.role == Role::Separator);
    }
    let recommended = system.recommended(Role::Separator).and_then(models::get);
    let others = models::all().into_iter().filter(|m| m.role == Role::Separator);
    recommended.into_iter().chain(others).find(|m| m.installed()).or(recommended)
}

/// Marks who sings each line that has a time, as 0 or 1. Whoever sings first is 0.
pub fn label(pipeline: &mut Pipeline, req: &Request, doc: &LyricsDoc, cancel: &AtomicBool, progress: &mut dyn FnMut(Stage, f32)) -> Result<Vec<(String, usize)>> {
    let lines = spans(doc);
    ensure!(!lines.is_empty(), "the lyrics have no times yet. Sync them first");
    let (ids, times): (Vec<String>, Vec<(f64, f64)>) = lines.into_iter().unzip();
    let voices = pipeline.voices(req, &times, cancel, progress)?;
    let singers = split(&voices).context("too few lines have a clear voice to compare")?;
    Ok(ids.into_iter().zip(singers).collect())
}

/// When each line's lead is sung. Backing vocals count only in lines that have nothing else, as they are often
/// someone else's. Lines of a group are left out: one of the two would be wrong for them.
fn spans(doc: &LyricsDoc) -> Vec<(String, (f64, f64))> {
    let lines: Vec<&Line> = all_lines(doc).into_iter().filter(|l| !is_empty_line(l) && line_begin(l).is_some()).collect();
    let group = |line: &Line| !SINGERS.contains(&line.agent.as_str()) && doc.agents.iter().any(|a| a.id == line.agent && a.kind == AgentType::Group);
    let span = |(i, line): (usize, &&Line)| {
        if group(line) {
            return None;
        }
        let begin = line.words.iter().filter_map(|w| w.begin).reduce(f64::min);
        let end = line.words.iter().filter_map(|w| w.end).reduce(f64::max);
        let (begin, end) = match (begin, end) {
            (Some(begin), Some(end)) => (begin, end),
            _ => {
                let begin = line_begin(line)?;
                // Line-synced lyrics often say only when a line begins.
                let next = lines[i + 1..].iter().filter_map(|l| line_begin(l)).find(|b| *b > begin);
                (begin, line_end(line).filter(|e| *e > begin).or(next).unwrap_or(begin + LONGEST))
            }
        };
        Some((line.id.clone(), (begin, end)))
    };
    lines.iter().enumerate().filter_map(span).collect()
}

/// How a line's voice sounds.
#[derive(Debug, Clone)]
pub struct Voice {
    print: Vec<f32>,
    /// How long it was heard. More is surer.
    secs: f64,
}

/// Seconds of a line that are listened to.
const LONGEST: f64 = 15.0;
/// Shorter lines are repeated up to this many samples.
const SHORTEST: usize = SAMPLE_RATE / 2;
/// The length of the steps in which a line's loudness is looked at.
const STEP: usize = SAMPLE_RATE / 50;
/// Lines with fewer loud steps have no voice to speak of.
const LOUD_STEPS: usize = 5;

/// The voice in `wav` between two times, or None where there is hardly any.
pub fn listen(session: &mut Session, wav: &[f32], (begin, end): (f64, f64)) -> Result<Option<Voice>> {
    let at = |t: f64| ((t.max(0.0) * SAMPLE_RATE as f64) as usize).min(wav.len());
    let (from, to) = (at(begin), at(end.max(begin + 0.2).min(begin + LONGEST)));
    let Some(clip) = clip(&wav[from..to.max(from)]) else { return Ok(None) };
    let (mel, frames) = mel(&clip);
    let outputs = session.run(ort::inputs![TensorRef::from_array_view(([1, MELS, frames], &mel[..]))?])?;
    let (_, print) = outputs[0].try_extract_tensor::<f32>()?;
    ensure!(print.iter().all(|v| v.is_finite()), "the voice model returned numbers that make no sense");
    Ok(Some(Voice { print: print.to_vec(), secs: end - begin }))
}

/// A line as the model takes it, or None when it is too quiet or short.
fn clip(line: &[f32]) -> Option<Vec<f32>> {
    let power: Vec<f32> = line.chunks_exact(STEP).map(|s| s.iter().map(|v| v * v).sum::<f32>()).collect();
    let loudest = power.iter().copied().fold(0.0, f32::max);
    // A quarter of the loudest, as an amplitude.
    if loudest <= 1e-6 || power.iter().filter(|p| **p >= loudest / 16.0).count() < LOUD_STEPS {
        return None;
    }
    let len = line.len().max(SHORTEST);
    Some(line.iter().copied().cycle().take(len).collect())
}

const MELS: usize = 72;
const N_FFT: usize = 512;
const WINDOW: usize = 400;
const HOP: usize = 160;
const PREEMPHASIS: f32 = 0.97;

/// The features the model was trained on: log-mel energies less each band's mean, band by band, and how many frames.
fn mel(wav: &[f32]) -> (Vec<f32>, usize) {
    let n = wav.len();
    let mean = wav.iter().sum::<f32>() / n as f32;
    let spread = (wav.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n as f32).sqrt() + 1e-6;
    let x = |i: usize| (wav[i] - mean) / spread;
    let sharp: Vec<f32> = (0..n).map(|i| x(i) - PREEMPHASIS * x(if i == 0 { 1 } else { i - 1 })).collect();
    // Frames are centred on their time, so the ends are mirrored.
    let mirrored = |i: isize| sharp[(if i < 0 { -i } else if i >= n as isize { 2 * (n as isize - 1) - i } else { i }) as usize];
    let window: Vec<f32> = (0..WINDOW).map(|i| 0.54 - 0.46 * (std::f32::consts::TAU * i as f32 / WINDOW as f32).cos()).collect();
    let filters = filters();
    let fft = FftPlanner::new().plan_fft_forward(N_FFT);
    let frames = 1 + n / HOP;
    let mut out = vec![0f32; MELS * frames];
    let mut buf = vec![Complex32::default(); N_FFT];
    for t in 0..frames {
        buf.fill(Complex32::default());
        for (i, w) in window.iter().enumerate() {
            buf[i].re = w * mirrored((t * HOP + i) as isize - WINDOW as isize / 2);
        }
        fft.process(&mut buf);
        for (band, filter) in filters.iter().enumerate() {
            let energy: f32 = filter.iter().zip(&buf).map(|(f, c)| f * c.norm_sqr()).sum();
            out[band * frames + t] = (energy + 1e-6).ln();
        }
    }
    for band in out.chunks_mut(frames) {
        let mean = band.iter().sum::<f32>() / frames as f32;
        band.iter_mut().for_each(|v| *v -= mean);
    }
    (out, frames)
}

/// Triangles between 20 and 7600 Hz, evenly spaced to the ear.
fn filters() -> Vec<Vec<f32>> {
    let mel = |hz: f64| 2595.0 * (1.0 + hz / 700.0).log10();
    let hz = |mel: f64| 700.0 * (10f64.powf(mel / 2595.0) - 1.0);
    let (low, high) = (mel(20.0), mel(7600.0));
    let edge = |i: usize| hz(low + (high - low) * i as f64 / (MELS + 1) as f64);
    let filter = |band: usize| {
        let (left, centre, right) = (edge(band), edge(band + 1), edge(band + 2));
        let weight = |k: usize| {
            let f = k as f64 * SAMPLE_RATE as f64 / N_FFT as f64;
            ((f - left) / (centre - left)).min((right - f) / (right - centre)).max(0.0) as f32
        };
        (0..=N_FFT / 2).map(weight).collect()
    };
    (0..MELS).map(filter).collect()
}

/// How much closer to the other singer a line has to sound before the singer changes.
const TURN: f32 = 0.2;
/// Beyond this many seconds, a line counts no more.
const SURE: f64 = 4.0;

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn unit(mut v: Vec<f32>) -> Vec<f32> {
    let length = dot(&v, &v).sqrt().max(1e-12);
    v.iter_mut().for_each(|v| *v /= length);
    v
}

/// Splits lines, given in the order they are sung, between two singers. None when there is too little to compare.
pub fn split(voices: &[Option<Voice>]) -> Option<Vec<usize>> {
    let heard: Vec<(Vec<f32>, f32)> = voices.iter().flatten().map(|v| (unit(v.print.clone()), v.secs.clamp(0.0, SURE).sqrt() as f32)).collect();
    if heard.len() < 2 {
        return None;
    }
    // What all lines share says nothing about who sings them.
    let mean: Vec<f32> = (0..heard[0].0.len()).map(|i| heard.iter().map(|(v, _)| v[i]).sum::<f32>() / heard.len() as f32).collect();
    let heard: Vec<(Vec<f32>, f32)> = heard.into_iter().map(|(v, w)| (unit(v.iter().zip(&mean).map(|(v, m)| v - m).collect()), w)).collect();

    let nearest = |centres: &[Vec<f32>; 2]| heard.iter().map(|(v, _)| usize::from(dot(v, &centres[1]) > dot(v, &centres[0]))).collect::<Vec<_>>();
    // Every line gets to start a group, against the line least like it.
    let starts = heard.iter().filter_map(|(first, _)| {
        let last = heard.iter().map(|(v, _)| v).min_by(|a, b| dot(a, first).total_cmp(&dot(b, first)))?;
        let mut groups = nearest(&[first.clone(), last.clone()]);
        for _ in 0..25 {
            let next = nearest(&centres(&heard, &groups)?);
            if next == groups {
                break;
            }
            groups = next;
        }
        let fit = sums(&heard, &groups).iter().map(|s| dot(s, s).sqrt()).sum::<f32>();
        Some((fit, groups))
    });
    let Some((_, mut groups)) = starts.max_by(|a, b| a.0.total_cmp(&b.0)) else {
        // Every line sounds the same.
        return Some(vec![0; voices.len()]);
    };

    // Then neighbours count too.
    let mut turns = vec![0; voices.len()];
    for _ in 0..20 {
        let Some(centres) = centres(&heard, &groups) else { break };
        let mut lines = heard.iter();
        let leaning = voices.iter().map(|v| {
            v.as_ref().and_then(|_| lines.next()).map_or([0.0; 2], |(v, w)| [w * dot(v, &centres[0]), w * dot(v, &centres[1])])
        });
        turns = in_turns(leaning);
        let next: Vec<usize> = turns.iter().zip(voices).filter(|(_, v)| v.is_some()).map(|(t, _)| *t).collect();
        if next == groups {
            break;
        }
        groups = next;
    }
    let first = turns[0];
    Some(turns.into_iter().map(|t| usize::from(t != first)).collect())
}

fn sums(heard: &[(Vec<f32>, f32)], groups: &[usize]) -> [Vec<f32>; 2] {
    let mut sums = [vec![0.0; heard[0].0.len()], vec![0.0; heard[0].0.len()]];
    for ((v, w), group) in heard.iter().zip(groups) {
        sums[*group].iter_mut().zip(v).for_each(|(s, v)| *s += w * v);
    }
    sums
}

/// The middle of each group, or None when one is empty.
fn centres(heard: &[(Vec<f32>, f32)], groups: &[usize]) -> Option<[Vec<f32>; 2]> {
    (groups.contains(&0) && groups.contains(&1)).then(|| sums(heard, groups).map(unit))
}

/// The most likely singers in a row, when each change costs [`TURN`]. `leaning` is how much each line sounds like either.
fn in_turns(leaning: impl Iterator<Item = [f32; 2]>) -> Vec<usize> {
    let mut score = [0f32; 2];
    let mut before = Vec::new();
    for line in leaning {
        // Which singer had the line before, for either singer of this one.
        let from = [0, 1].map(|s| if score[s] + TURN >= score[1 - s] { s } else { 1 - s });
        score = [0, 1].map(|s| line[s] + if from[s] == s { score[s] + TURN } else { score[1 - s] });
        before.push(from);
    }
    let mut singer = usize::from(score[1] > score[0]);
    let mut turns: Vec<usize> = before
        .iter()
        .rev()
        .map(|from| {
            let this = singer;
            singer = from[this];
            this
        })
        .collect();
    turns.reverse();
    turns
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lyrics::parse_lyrics;

    fn voice(angle: f32, secs: f64) -> Option<Voice> {
        // Both singers share a loud part that tells nothing.
        Some(Voice { print: vec![angle.cos(), angle.sin(), 5.0], secs })
    }

    #[test]
    fn lines_go_to_two_singers_and_the_first_one_leads() {
        let (a, b) = (0.2, 2.5);
        let song = [voice(b, 2.0), voice(b + 0.2, 3.0), voice(a, 2.0), voice(a - 0.1, 1.5), voice(a + 0.1, 2.0), voice(b - 0.1, 2.0), voice(b, 2.0)];
        assert_eq!(split(&song).unwrap(), [0, 0, 1, 1, 1, 0, 0]);
        let swapped: Vec<_> = song.iter().rev().cloned().collect();
        assert_eq!(split(&swapped).unwrap(), [0, 0, 1, 1, 1, 0, 0]);
    }

    #[test]
    fn lines_without_a_voice_go_with_those_around_them() {
        let (a, b) = (voice(0.2, 2.0), voice(2.5, 2.0));
        let song = [None, a.clone(), None, a.clone(), b.clone(), None, b.clone(), None];
        assert_eq!(split(&song).unwrap(), [0, 0, 0, 0, 1, 1, 1, 1]);
    }

    #[test]
    fn a_short_unclear_line_doesnt_take_a_turn_of_its_own() {
        let (a, b) = (0.2, 2.5);
        let song = |secs| [voice(a, 3.0), voice(a, 3.0), voice(1.55, secs), voice(a, 3.0), voice(b, 3.0), voice(b, 3.0), voice(b, 3.0)];
        assert_eq!(split(&song(0.1)).unwrap(), [0, 0, 0, 0, 1, 1, 1]);
        assert_eq!(split(&song(4.0)).unwrap(), [0, 0, 1, 0, 1, 1, 1], "a long one does");
    }

    #[test]
    fn too_little_to_compare_is_said() {
        assert!(split(&[]).is_none());
        assert!(split(&[None, voice(1.0, 2.0), None]).is_none());
        assert_eq!(split(&[voice(1.0, 2.0), voice(1.0, 2.0)]).unwrap(), [0, 0], "one voice is one singer");
    }

    #[test]
    fn silence_and_blips_are_no_voice() {
        assert!(clip(&[]).is_none());
        assert!(clip(&vec![0.0; 16_000]).is_none());
        let mut blip = vec![0.0; 16_000];
        blip[4_000..4_600].fill(0.5);
        assert!(clip(&blip).is_none());
        let short = clip(&vec![0.3; 3_200]).unwrap();
        assert_eq!(short.len(), SHORTEST);
    }

    #[test]
    fn a_lines_lead_says_who_sings_it() {
        let lrc = "[00:01.00]<00:01.00>one <00:02.00>two <00:03.00>\n[00:09.00]only a line\n[00:12.00]the last";
        let (doc, _) = parse_lyrics(lrc, "en", Some("song.lrc")).unwrap();
        let times: Vec<_> = spans(&doc).into_iter().map(|(_, t)| t).collect();
        assert_eq!(times, [(1.0, 3.0), (9.0, 12.0), (12.0, 27.0)]);
        let ttml = r#"<tt xmlns="http://www.w3.org/ns/ttml" xmlns:ttm="http://www.w3.org/ns/ttml#metadata"><body><div><p><span begin="5" end="6">lead</span> <span ttm:role="x-bg"><span begin="6" end="9">(back)</span></span></p><p>untimed</p><p><span ttm:role="x-bg"><span begin="10" end="11">(only back)</span></span></p></div></body></tt>"#;
        let (doc, _) = parse_lyrics(ttml, "en", None).unwrap();
        assert_eq!(spans(&doc), [("L1".to_string(), (5.0, 6.0)), ("L3".to_string(), (10.0, 11.0))]);
    }

    #[test]
    fn lines_of_a_group_stay_with_it() {
        let ttml = r#"<tt xmlns="http://www.w3.org/ns/ttml" xmlns:ttm="http://www.w3.org/ns/ttml#metadata"><head><metadata><ttm:agent type="group" xml:id="v1"/><ttm:agent type="group" xml:id="v1000"/><ttm:agent type="person" xml:id="v3"/></metadata></head><body><div><p begin="1" ttm:agent="v1">a band</p><p begin="5" end="6" ttm:agent="v1000">both</p><p begin="7" end="8" ttm:agent="v3">another</p></div></body></tt>"#;
        let (doc, _) = parse_lyrics(ttml, "en", None).unwrap();
        assert_eq!(spans(&doc), [("L1".to_string(), (1.0, 5.0)), ("L3".to_string(), (7.0, 8.0))]);
    }

    /// Made with the features of ReDimNet itself, of the same two tones.
    #[test]
    fn features_match_the_ones_the_model_was_trained_on() {
        let tone = |i: usize| (i as f32 * 0.05).sin() * 0.3 + if i > 6_000 { (i as f32 * 0.9).sin() * 0.1 } else { 0.0 };
        let wav: Vec<f32> = (0..12_000).map(tone).collect();
        let (mel, frames) = mel(&wav);
        assert_eq!((frames, mel.len()), (76, 72 * 76));
        for (band, t, want) in EXPECTED {
            let got = mel[band * frames + t];
            assert!((got - want).abs() < 0.05, "band {band}, frame {t}: {got} instead of {want}");
        }
    }

    /// Band, frame and value.
    const EXPECTED: [(usize, usize, f32); 8] =
        [(0, 0, 3.714), (3, 10, 0.008), (8, 40, 0.490), (20, 37, 2.144), (40, 5, -4.319), (55, 60, 1.440), (71, 75, 5.812), (71, 38, 2.491)];
}
