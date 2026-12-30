//! Finds where held words stop.
//!
//! CTC models mark only a moment of each letter, so a word they hear seems to end at its last letter, however long
//! that is then held. How loud the voice is says when it stops.

use rustfft::FftPlanner;
use rustfft::num_complex::Complex32;

use crate::aligner::HOP;

/// What the aligner listened to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sound {
    /// The voice on its own.
    Voice,
    /// The whole song. The music hides much of the voice, least of all in the middle of the spectrum.
    Mix,
}

/// How much likelier each further frame makes it that a word is still held, in nats. Fitted on 55 JamendoLyrics songs,
/// the ones the README doesn't report on.
struct Odds {
    base: f32,
    /// Per e-fold of the frames since the last letter.
    waited: f32,
    /// Per dB against the loudest moment of the word.
    level: f32,
    /// The same for the quietest of the last [`BACK`] frames.
    dip: f32,
    /// Per dB against the loud parts of the song.
    song: f32,
    /// Per e-fold of the frames from the last letter to the next word.
    room: f32,
    /// For all the way to the next word, and less for less of it.
    way: f32,
}

const VOICE: Odds = Odds { base: 0.5492, waited: -0.0596, level: -0.0229, dip: 0.0294, song: 0.0086, room: -0.0102, way: -0.0789 };
const MIX: Odds = Odds { base: 0.4556, waited: -0.0785, level: -0.0257, dip: 0.0321, song: 0.0046, room: -0.0052, way: -0.0084 };

/// Quieter than this against the loudest moment of the word, or the loud parts of the song, is just silence, in dB.
const SILENT: f32 = -20.0;
const SILENT_SONG: f32 = -30.0;
/// The loud parts of a song are at most this far under its loudest moment, in dB.
const RARE: f32 = 25.0;

/// Words end where this much of the chance that they have ended is reached. A little under half: too long is worse than too short.
const ENDED: f32 = 0.4;
/// Words this close to the next one reach it, in frames.
const TOUCHING: usize = 3;

const BACK: usize = 6;
/// No word is held longer than this after its last letter, in frames.
const LONGEST: usize = 500;

/// How loud the voice is in every frame of a song, in dB.
#[derive(Debug, Clone)]
pub struct Loudness {
    level: Vec<f32>,
    /// The level only a twentieth of the song exceeds, or a little under its loudest moment where hardly anybody sings.
    loud: f32,
    sound: Sound,
}

impl Loudness {
    /// `wav` is what the aligner takes: 16 kHz mono.
    pub fn new(wav: &[f32], sound: Sound) -> Self {
        let power = match sound {
            Sound::Voice => wav.chunks_exact(HOP).map(|f| f.iter().map(|x| x * x).sum::<f32>() / HOP as f32).collect(),
            Sound::Mix => middle_band(wav),
        };
        let at = |i: Option<usize>| i.and_then(|i| power.get(i)).copied().unwrap_or(0.0);
        let level: Vec<f32> = (0..power.len()).map(|i| 10.0 * ((at(i.checked_sub(1)) + at(Some(i)) + at(Some(i + 1))) / 3.0 + 1e-9).log10()).collect();
        let mut sorted = level.clone();
        sorted.sort_by(f32::total_cmp);
        let at = |i: usize| sorted.get(i).copied().unwrap_or_default();
        let loud = at(sorted.len() * 19 / 20).max(at(sorted.len().saturating_sub(1)) - RARE);
        Loudness { level, loud, sound }
    }

    /// The frame a word stops at that starts at `start`, has its last letter just before `end` and gives way to the next word
    /// at `next`.
    pub fn held_until(&self, start: usize, end: usize, next: usize) -> usize {
        let until = self.held(start, end, next);
        if (until..=until + TOUCHING).contains(&next) { next } else { until }
    }

    fn held(&self, start: usize, end: usize, next: usize) -> usize {
        let odds = match self.sound {
            Sound::Voice => VOICE,
            Sound::Mix => MIX,
        };
        let last = next.min(end + LONGEST).min(self.level.len());
        if end >= last || start >= end {
            return end;
        }
        let max = |x: &[f32]| x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let top = max(&self.level[start..(end + 3).min(self.level.len())]);
        let room = (next - end) as f32;
        // How likely the word is to end at `end`, and at each frame after it.
        let mut chance = vec![0.0; last - end + 1];
        for t in end..last {
            let dip = self.level[end.max((t + 1).saturating_sub(BACK))..=t].iter().copied().fold(f32::INFINITY, f32::min);
            let waited = (t - end) as f32;
            chance[t - end + 1] = chance[t - end]
                + odds.base
                + odds.waited * waited.ln_1p()
                + odds.level * (self.level[t] - top).max(SILENT)
                + odds.dip * (dip - top).max(SILENT)
                + odds.song * (self.level[t] - self.loud).max(SILENT_SONG)
                + odds.room * room.ln_1p()
                + odds.way * waited / room;
        }
        let best = max(&chance);
        chance.iter_mut().for_each(|c| *c = (*c - best).exp());
        let mut left = ENDED * chance.iter().sum::<f32>();
        end + chance.iter().take_while(|&&c| { left -= c; left > 0.0 }).count()
    }
}

/// Mean power from 300 to 3,000 Hz, around the middle of each frame.
fn middle_band(wav: &[f32]) -> Vec<f32> {
    const SIZE: usize = 1024;
    const BINS: std::ops::Range<usize> = 20..192;
    let fft = FftPlanner::<f32>::new().plan_fft_forward(SIZE);
    let window: Vec<f32> = (0..SIZE).map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / (SIZE - 1) as f32).cos()).collect();
    let mut buf = vec![Complex32::default(); SIZE];
    let mut scratch = vec![Complex32::default(); fft.get_inplace_scratch_len()];
    (0..wav.len() / HOP)
        .map(|f| {
            for (i, (slot, w)) in buf.iter_mut().zip(&window).enumerate() {
                let x = (f * HOP + HOP / 2 + i).checked_sub(SIZE / 2).and_then(|at| wav.get(at)).copied().unwrap_or(0.0);
                *slot = Complex32::new(x * w, 0.0);
            }
            fft.process_with_scratch(&mut buf, &mut scratch);
            buf[BINS].iter().map(|c| c.norm_sqr()).sum::<f32>() / BINS.len() as f32
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Six seconds with a voice from `from` to `to` and in the last one, over a steady bass note of volume `bass`.
    fn sung(from: f64, to: f64, bass: f32) -> Vec<f32> {
        (0..16_000 * 6)
            .map(|i| {
                let t = i as f64 / 16_000.0;
                let tone = |hz: f64| (std::f64::consts::TAU * hz * t).sin() as f32;
                bass * tone(60.0) + if (from..to).contains(&t) || t >= 5.0 { 0.3 * tone(700.0) } else { 0.001 * tone(900.0) }
            })
            .collect()
    }

    #[test]
    fn a_held_word_lasts_as_long_as_the_voice() {
        // Its last letter is heard at 1.2 s, and the next word at 5 s.
        for (sound, bass) in [(Sound::Voice, 0.0), (Sound::Mix, 0.5)] {
            let end = Loudness::new(&sung(1.0, 3.0, bass), sound).held_until(50, 60, 250);
            assert!((135..=165).contains(&end), "{sound:?} ends at frame {end}");
        }
    }

    #[test]
    fn a_held_word_gives_way_to_the_next() {
        assert_eq!(Loudness::new(&sung(1.0, 3.0, 0.0), Sound::Voice).held_until(50, 60, 70), 70);
    }

    #[test]
    fn a_word_that_stops_is_not_held() {
        let end = Loudness::new(&sung(1.0, 1.2, 0.0), Sound::Voice).held_until(50, 60, 250);
        assert!(end <= 75, "ends at frame {end}");
    }

    #[test]
    fn silence_ends_a_word_in_a_song_with_little_singing() {
        let mut song = sung(1.0, 1.2, 0.0);
        song.resize(16_000 * 240, 0.0);
        let end = Loudness::new(&song, Sound::Voice).held_until(50, 60, 250);
        assert!(end <= 75, "ends at frame {end}");
    }

    #[test]
    fn words_past_the_sound_stay() {
        let short = Loudness::new(&[0.1; HOP * 10], Sound::Voice);
        assert_eq!(short.held_until(20, 25, 40), 25);
        assert_eq!(Loudness::new(&[], Sound::Mix).held_until(0, 5, 9), 5);
    }
}
