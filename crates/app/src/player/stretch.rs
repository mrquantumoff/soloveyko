//! Reads a song at any speed without changing its pitch (WSOLA): short segments of the source are laid
//! end to end, each starting where the waveform best continues the segment before it.

use std::sync::Arc;

pub type Frame = [f32; 2];

/// A decoded song in memory, 16-bit stereo to keep long songs small.
pub struct Pcm {
    pub sample_rate: u32,
    pub frames: Vec<[i16; 2]>,
}

impl Pcm {
    pub fn duration(&self) -> f64 {
        self.frames.len() as f64 / f64::from(self.sample_rate)
    }

    fn at(&self, index: i64) -> Frame {
        let frame = usize::try_from(index).ok().and_then(|i| self.frames.get(i));
        frame.map_or([0.0; 2], |f| f.map(|s| f32::from(s) / 32768.0))
    }

    fn mono(&self, index: i64) -> f32 {
        let [l, r] = self.at(index);
        l + r
    }
}

const SEGMENT_MS: f64 = 60.0;
const OVERLAP_MS: f64 = 12.0;
const SEARCH_MS: f64 = 12.0;

pub struct Reader {
    pcm: Arc<Pcm>,
    /// Where the next segment ideally starts, in source frames.
    next: f64,
    /// The source frame that would continue the last segment without a seam.
    continuation: Option<i64>,
    /// The next segment starts exactly at `next`, however well it fits.
    jumped: bool,
    segment: Vec<Frame>,
    read: usize,
    /// Source position of the segment's first frame, and how far one output frame moves in the source.
    origin: f64,
    step: f64,
}

impl Reader {
    pub fn new(pcm: Arc<Pcm>) -> Self {
        Reader { pcm, next: 0.0, continuation: None, jumped: true, segment: Vec::new(), read: 0, origin: 0.0, step: 1.0 }
    }

    pub fn pcm(&self) -> &Arc<Pcm> {
        &self.pcm
    }

    /// The source time of the next frame, in seconds.
    pub fn time(&self) -> f64 {
        let position = if self.read < self.segment.len() { self.origin + self.read as f64 * self.step } else { self.next };
        position / f64::from(self.pcm.sample_rate)
    }

    pub fn seek(&mut self, time: f64) {
        if self.read < self.segment.len() {
            // The frame about to be read, so the jump fades over from it.
            let left = (self.segment.len() - self.read) as i64;
            self.continuation = self.continuation.map(|c| c - left);
        }
        self.next = (time * f64::from(self.pcm.sample_rate)).round().max(0.0);
        self.jumped = true;
        self.segment.clear();
        self.read = 0;
    }

    /// The next frame at `rate`, or None at the end of the song.
    pub fn next(&mut self, rate: f64) -> Option<Frame> {
        if self.read == self.segment.len() {
            if self.next >= self.pcm.frames.len() as f64 {
                return None;
            }
            self.fill(rate);
        }
        let frame = self.segment[self.read];
        self.read += 1;
        Some(frame)
    }

    fn fill(&mut self, rate: f64) {
        let frames = |ms: f64| (f64::from(self.pcm.sample_rate) * ms / 1000.0) as i64;
        let (len, overlap, search) = (frames(SEGMENT_MS), frames(OVERLAP_MS), frames(SEARCH_MS));
        let ideal = self.next.round() as i64;
        let start = match self.continuation {
            Some(c) if !self.jumped && rate == 1.0 => c,
            Some(c) if !self.jumped => self.best_start(c, ideal, search, overlap),
            _ => ideal,
        };
        self.segment.clear();
        self.segment.reserve(len as usize);
        for i in 0..len {
            let frame = self.pcm.at(start + i);
            self.segment.push(match self.continuation {
                Some(c) if i < overlap && c != start => {
                    let w = (i as f32 + 0.5) / overlap as f32;
                    let from = self.pcm.at(c + i);
                    [0, 1].map(|ch| from[ch] * (1.0 - w) + frame[ch] * w)
                }
                None if i < overlap && start > 0 => frame.map(|s| s * (i as f32 + 0.5) / overlap as f32),
                _ => frame,
            });
        }
        self.read = 0;
        self.jumped = false;
        self.continuation = Some(start + len);
        self.origin = if rate == 1.0 { start as f64 } else { self.next };
        self.step = rate;
        self.next = self.origin + len as f64 * rate;
    }

    /// The start within `search` of `ideal` whose first `overlap` frames look most like those at `continuation`.
    fn best_start(&self, continuation: i64, ideal: i64, search: i64, overlap: i64) -> i64 {
        const COARSE: usize = 4;
        let tail: Vec<f32> = (0..overlap).map(|i| self.pcm.mono(continuation + i)).collect();
        let area: Vec<f32> = (-search..search + overlap).map(|i| self.pcm.mono(ideal + i)).collect();
        let score = |offset: i64, stride: usize| {
            let candidate = &area[(offset + search) as usize..][..overlap as usize];
            let (mut dot, mut energy) = (0.0f32, 1e-6f32);
            for (a, b) in tail.iter().zip(candidate).step_by(stride) {
                dot += a * b;
                energy += b * b;
            }
            dot / energy.sqrt()
        };
        let best = |range: &mut dyn Iterator<Item = i64>, stride| {
            range.map(|o| (o, score(o, stride))).max_by(|a, b| a.1.total_cmp(&b.1)).map_or(0, |(o, _)| o)
        };
        let coarse = best(&mut (-search..=search).step_by(COARSE), COARSE);
        let near = COARSE as i64;
        ideal + best(&mut ((coarse - near).max(-search)..=(coarse + near).min(search)), 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 44_100;

    fn sine(seconds: f64, hz: f64) -> Arc<Pcm> {
        let frame = |i: usize| ((i as f64 * hz * std::f64::consts::TAU / f64::from(RATE)).sin() * 20_000.0) as i16;
        Arc::new(Pcm { sample_rate: RATE, frames: (0..(seconds * f64::from(RATE)) as usize).map(|i| [frame(i); 2]).collect() })
    }

    fn read_all(reader: &mut Reader, rate: f64) -> Vec<f32> {
        std::iter::from_fn(|| reader.next(rate)).map(|[l, _]| l).collect()
    }

    fn pitch(samples: &[f32]) -> f64 {
        let rising = samples.windows(2).filter(|w| w[0] < 0.0 && w[1] >= 0.0).count();
        rising as f64 * f64::from(RATE) / samples.len() as f64
    }

    #[test]
    fn normal_speed_plays_the_song_as_it_is() {
        let pcm = sine(0.5, 440.0);
        let out = read_all(&mut Reader::new(pcm.clone()), 1.0);
        for (i, frame) in pcm.frames.iter().enumerate() {
            assert_eq!(out[i], f32::from(frame[0]) / 32768.0, "frame {i}");
        }
    }

    #[test]
    fn other_speeds_change_the_length_and_keep_the_pitch() {
        for rate in [0.25, 0.5, 0.75, 1.25, 2.0] {
            let out = read_all(&mut Reader::new(sine(2.0, 440.0)), rate);
            let seconds = out.len() as f64 / f64::from(RATE);
            assert!((seconds - 2.0 / rate).abs() < 0.1, "{rate}: {seconds} s");
            // The last few segments reach past the end of the song, into silence.
            let song = &out[..out.len() - RATE as usize / 3];
            assert!((pitch(song) - 440.0).abs() < 2.0, "{rate}: {} Hz", pitch(song));
            let jump = song.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f32::max);
            assert!(jump < 0.06, "{rate}: a click of {jump}");
        }
    }

    #[test]
    fn the_reported_time_follows_the_source() {
        let mut reader = Reader::new(sine(3.0, 220.0));
        reader.seek(1.0);
        assert_eq!(reader.time(), 1.0);
        for _ in 0..RATE {
            reader.next(0.5);
        }
        assert!((reader.time() - 1.5).abs() < 0.001, "{}", reader.time());
        reader.seek(0.25);
        assert_eq!(reader.time(), 0.25);
    }

    #[test]
    fn seeking_mid_song_does_not_click() {
        let mut reader = Reader::new(sine(3.0, 220.0));
        let mut out: Vec<f32> = (0..5000).map(|_| reader.next(1.0).unwrap()[0]).collect();
        reader.seek(2.0013);
        out.extend((0..5000).map(|_| reader.next(1.0).unwrap()[0]));
        let jump = out.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f32::max);
        assert!(jump < 0.04, "a click of {jump}");
    }
}
