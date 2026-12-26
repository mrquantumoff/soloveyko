//! Plays the song. A thread owns the output stream, opened on the first play and closed after a while
//! of silence; the stream's callback reads the song and keeps the clock everything on screen follows.

mod stretch;

use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, bail};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{BufferSize, ErrorKind, FromSample, SampleFormat, SizedSample, StreamConfig, SupportedBufferSize};
use futures::channel::mpsc::{UnboundedReceiver, UnboundedSender, unbounded};
use soloveyko_core::audio::Audio;

pub use stretch::Pcm;
use stretch::Reader;

pub const RATES: [f64; 8] = [0.25, 0.5, 0.75, 0.9, 1.0, 1.25, 1.5, 2.0];

/// The stream closes after this long without playing.
const IDLE: Duration = Duration::from_secs(5);
/// How long play, pause and volume changes take to fade in, in seconds.
const RAMP: f32 = 0.006;

pub fn pcm(audio: &Audio) -> Pcm {
    let sample = |s: f32| (s.clamp(-1.0, 1.0) * 32767.0) as i16;
    let left = &audio.channels[0];
    let right = audio.channels.get(1).unwrap_or(left);
    Pcm { sample_rate: audio.sample_rate, frames: left.iter().zip(right).map(|(&l, &r)| [sample(l), sample(r)]).collect() }
}

pub enum PlayerEvent {
    /// The song played to its end.
    Ended,
    /// Playback stopped because the sound output failed.
    Failed(String),
}

/// Where playback was at a moment of real time.
#[derive(Clone, Copy)]
struct Anchor {
    at: Instant,
    time: f64,
}

struct State {
    song: Option<Reader>,
    playing: bool,
    rate: f64,
    volume: f32,
    gain: f32,
    /// Set by the callback for sound that has reached, or is about to reach, the speakers.
    anchor: Option<Anchor>,
    /// Where playback last started from; the clock never shows an earlier time.
    from: f64,
}

impl State {
    fn duration(&self) -> f64 {
        self.song.as_ref().map_or(0.0, |s| s.pcm().duration())
    }

    fn time_at(&self, now: Instant) -> f64 {
        match self.anchor {
            Some(a) if self.playing => {
                let elapsed = if now >= a.at { (now - a.at).as_secs_f64() } else { -(a.at - now).as_secs_f64() };
                (a.time + elapsed * self.rate).max(self.from).min(self.duration())
            }
            _ => self.from,
        }
    }

    /// Holds the clock at `time` until the stream reports sound from there.
    fn hold(&mut self, time: f64) {
        self.from = time;
        self.anchor = None;
    }
}

enum Command {
    Play,
    StreamLost,
}

pub struct Player {
    state: Arc<Mutex<State>>,
    commands: Sender<Command>,
}

fn lock(state: &Mutex<State>) -> MutexGuard<'_, State> {
    state.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Player {
    pub fn new(volume: f32) -> (Player, UnboundedReceiver<PlayerEvent>) {
        let state = Arc::new(Mutex::new(State { song: None, playing: false, rate: 1.0, volume, gain: 0.0, anchor: None, from: 0.0 }));
        let (commands, receiver) = channel();
        let (events, event_receiver) = unbounded();
        let output = Output { state: state.clone(), commands: commands.clone(), events };
        std::thread::Builder::new().name("audio".into()).spawn(move || output.run(receiver)).expect("can't start the audio thread");
        (Player { state, commands }, event_receiver)
    }

    pub fn load(&self, pcm: Arc<Pcm>) {
        let mut state = lock(&self.state);
        state.playing = false;
        state.song = Some(Reader::new(pcm));
        state.hold(0.0);
    }

    /// Goes on with another version of the song, from the same moment.
    pub fn swap(&self, pcm: Arc<Pcm>) {
        let mut state = lock(&self.state);
        let time = state.time_at(Instant::now());
        let mut song = Reader::new(pcm);
        song.seek(time);
        state.song = Some(song);
        state.hold(time);
        if state.playing {
            // The stream is opened again if it runs at another rate.
            drop(state);
            self.commands.send(Command::Play).ok();
        }
    }

    pub fn time(&self) -> f64 {
        lock(&self.state).time_at(Instant::now())
    }

    pub fn playing(&self) -> bool {
        lock(&self.state).playing
    }

    pub fn play(&self) {
        let mut state = lock(&self.state);
        let duration = state.duration();
        if state.playing || duration == 0.0 {
            return;
        }
        // Playing from the end starts over.
        let from = if state.from >= duration - 0.01 { 0.0 } else { state.from };
        state.hold(from);
        if let Some(song) = &mut state.song {
            song.seek(from);
        }
        state.playing = true;
        drop(state);
        self.commands.send(Command::Play).ok();
    }

    pub fn pause(&self) {
        let mut state = lock(&self.state);
        let time = state.time_at(Instant::now());
        state.playing = false;
        state.hold(time);
    }

    pub fn toggle(&self) {
        if self.playing() { self.pause() } else { self.play() }
    }

    pub fn seek(&self, time: f64) {
        let mut state = lock(&self.state);
        let time = time.clamp(0.0, state.duration());
        if let Some(song) = &mut state.song {
            song.seek(time);
        }
        state.hold(time);
    }

    pub fn rate(&self) -> f64 {
        lock(&self.state).rate
    }

    pub fn set_rate(&self, rate: f64) {
        let mut state = lock(&self.state);
        let time = state.time_at(Instant::now());
        state.rate = rate;
        if state.playing {
            // Sound already on its way out plays at the old speed; starting again from what is heard now keeps the clock right.
            if let Some(song) = &mut state.song {
                song.seek(time);
            }
            state.hold(time);
        }
    }

    pub fn volume(&self) -> f32 {
        lock(&self.state).volume
    }

    pub fn set_volume(&self, volume: f32) {
        lock(&self.state).volume = volume.clamp(0.0, 1.0);
    }
}

struct Output {
    state: Arc<Mutex<State>>,
    commands: Sender<Command>,
    events: UnboundedSender<PlayerEvent>,
}

impl Output {
    fn run(self, commands: Receiver<Command>) {
        let mut stream: Option<(cpal::Stream, u32)> = None;
        let mut opened = Instant::now();
        loop {
            match commands.recv_timeout(IDLE) {
                Ok(Command::Play) => {}
                Ok(Command::StreamLost) => {
                    let short_lived = stream.take().is_some() && opened.elapsed() < Duration::from_secs(1);
                    if short_lived {
                        self.fail("the sound output keeps closing");
                    }
                }
                Err(RecvTimeoutError::Timeout) => {
                    if !lock(&self.state).playing {
                        stream = None;
                    }
                    continue;
                }
                Err(RecvTimeoutError::Disconnected) => return,
            }
            let (playing, rate) = {
                let state = lock(&self.state);
                (state.playing, state.song.as_ref().map_or(0, |s| s.pcm().sample_rate))
            };
            if !playing || stream.as_ref().is_some_and(|(_, open)| *open == rate) {
                continue;
            }
            stream = None;
            opened = Instant::now();
            match self.open() {
                Ok(open) => stream = Some(open),
                Err(e) => self.fail(&format!("{e:#}")),
            }
        }
    }

    fn fail(&self, message: &str) {
        let mut state = lock(&self.state);
        let time = state.time_at(Instant::now());
        state.playing = false;
        state.hold(time);
        drop(state);
        self.events.unbounded_send(PlayerEvent::Failed(message.to_string())).ok();
    }

    /// Opens the default output at the song's own sample rate, or converts the song when the output can't take it.
    fn open(&self) -> Result<(cpal::Stream, u32)> {
        let device = cpal::default_host().default_output_device().context("no sound output found")?;
        let wanted = lock(&self.state).song.as_ref().context("no song")?.pcm().sample_rate;
        let known = |f| matches!(f, SampleFormat::F32 | SampleFormat::I16 | SampleFormat::I32 | SampleFormat::U16);
        let rank = |c: &cpal::SupportedStreamConfigRange| (c.channels() != 2, c.sample_format() != SampleFormat::F32, c.channels());
        let native = device
            .supported_output_configs()
            .into_iter()
            .flatten()
            .filter(|c| (c.min_sample_rate()..=c.max_sample_rate()).contains(&wanted) && known(c.sample_format()))
            .min_by_key(rank)
            .map(|c| c.with_sample_rate(wanted));
        let supported = match native {
            Some(config) => config,
            None => device.default_output_config()?,
        };
        let rate = supported.sample_rate();
        if rate != wanted {
            self.convert_song(rate)?;
        }
        let mut config: StreamConfig = supported.config();
        let frames = rate / 50;
        if matches!(supported.buffer_size(), SupportedBufferSize::Range { min, max } if (*min..=*max).contains(&frames)) {
            config.buffer_size = BufferSize::Fixed(frames);
        }
        let stream = match supported.sample_format() {
            SampleFormat::F32 => self.build::<f32>(&device, config),
            SampleFormat::I16 => self.build::<i16>(&device, config),
            SampleFormat::I32 => self.build::<i32>(&device, config),
            SampleFormat::U16 => self.build::<u16>(&device, config),
            other => bail!("the sound output uses an unsupported format ({other})"),
        }?;
        stream.play()?;
        Ok((stream, rate))
    }

    fn convert_song(&self, rate: u32) -> Result<()> {
        let source = lock(&self.state).song.as_ref().context("no song")?.pcm().clone();
        let channel = |c: usize| source.frames.iter().map(|f| f32::from(f[c]) / 32768.0).collect();
        let audio = Audio { sample_rate: source.sample_rate, channels: vec![channel(0), channel(1)] };
        let converted = Arc::new(pcm(&audio.resampled(rate)?));
        let mut state = lock(&self.state);
        let from = state.from;
        if let Some(song) = state.song.as_mut().filter(|s| Arc::ptr_eq(s.pcm(), &source)) {
            *song = Reader::new(converted);
            song.seek(from);
        }
        Ok(())
    }

    fn build<T: SizedSample + FromSample<f32>>(&self, device: &cpal::Device, config: StreamConfig) -> Result<cpal::Stream> {
        let channels = usize::from(config.channels);
        let rate = config.sample_rate;
        let ramp = 1.0 / (RAMP * rate as f32);
        let (state, events, commands) = (self.state.clone(), self.events.clone(), self.commands.clone());
        let on_error = move |e: cpal::Error| match e.kind() {
            ErrorKind::Xrun | ErrorKind::RealtimeDenied | ErrorKind::DeviceChanged => {}
            _ => {
                commands.send(Command::StreamLost).ok();
            }
        };
        let stream = device.build_output_stream(
            config,
            move |out: &mut [T], info: &cpal::OutputCallbackInfo| {
                let stamp = info.timestamp();
                let latency = stamp.playback.duration_since(stamp.callback);
                let mut state = lock(&state);
                if state.song.as_ref().is_some_and(|s| s.pcm().sample_rate != rate) {
                    // Another song took over; its own stream is about to open.
                    return out.fill(T::from_sample(0.0));
                }
                if fill(&mut state, out, channels, ramp, Instant::now() + latency) {
                    events.unbounded_send(PlayerEvent::Ended).ok();
                }
            },
            on_error,
            None,
        )?;
        Ok(stream)
    }
}

/// Fills one buffer, whose first frame is heard at `heard`. Returns whether the song just ended.
fn fill<T: SizedSample + FromSample<f32>>(state: &mut State, out: &mut [T], channels: usize, ramp: f32, heard: Instant) -> bool {
    let State { song, playing, rate, volume, gain, anchor, .. } = state;
    let mut ended = false;
    if let Some(song) = song.as_ref().filter(|_| *playing) {
        let time = song.time();
        // Callbacks don't arrive evenly, so the clock leans towards each new reading instead of jumping to it.
        let predicted = anchor.map(|a| a.time + (heard.saturating_duration_since(a.at)).as_secs_f64() * *rate);
        let settled = predicted.filter(|p| (p - time).abs() < 0.03).map_or(time, |p| p + (time - p) * 0.1);
        *anchor = Some(Anchor { at: heard, time: settled });
    }
    for frame in out.chunks_mut(channels) {
        let target = if *playing { *volume } else { 0.0 };
        *gain += (target - *gain).clamp(-ramp, ramp);
        let next = if *playing || *gain > 0.0 { song.as_mut().and_then(|s| s.next(*rate)) } else { None };
        ended |= *playing && next.is_none();
        let [left, right] = next.unwrap_or_default().map(|s| s * *gain);
        for (c, sample) in frame.iter_mut().enumerate() {
            *sample = T::from_sample(match c {
                0 if channels == 1 => (left + right) / 2.0,
                0 => left,
                1 => right,
                _ => 0.0,
            });
        }
    }
    if ended {
        *playing = false;
        *gain = 0.0;
        let end = state.duration();
        state.hold(end);
    }
    ended
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(seconds: f64) -> State {
        let pcm = Pcm { sample_rate: 1000, frames: vec![[8000; 2]; (seconds * 1000.0) as usize] };
        State { song: Some(Reader::new(Arc::new(pcm))), playing: true, rate: 1.0, volume: 1.0, gain: 1.0, anchor: None, from: 0.0 }
    }

    #[test]
    fn the_clock_runs_with_what_is_heard() {
        let mut s = state(10.0);
        let start = Instant::now();
        let latency = Duration::from_millis(80);
        let ms = |n: u64| start + Duration::from_millis(n);
        assert_eq!(s.time_at(ms(50)), 0.0);
        for block in 0..20 {
            fill(&mut s, &mut [0.0f32; 40], 2, 1.0, ms(block * 20) + latency);
        }
        assert_eq!(s.time_at(ms(10)), 0.0, "nothing is heard before the first buffer plays");
        assert!((s.time_at(ms(380)) - 0.3).abs() < 0.001, "{}", s.time_at(ms(380)));
    }

    #[test]
    fn a_seek_shows_at_once_and_playback_continues_from_it() {
        let mut s = state(10.0);
        let start = Instant::now();
        fill(&mut s, &mut [0.0f32; 40], 2, 1.0, start);
        s.song.as_mut().unwrap().seek(5.0);
        s.hold(5.0);
        assert_eq!(s.time_at(start), 5.0);
        fill(&mut s, &mut [0.0f32; 40], 2, 1.0, start + Duration::from_millis(100));
        assert_eq!(s.time_at(start + Duration::from_millis(50)), 5.0);
        assert!((s.time_at(start + Duration::from_millis(200)) - 5.1).abs() < 0.001);
    }

    #[test]
    fn swapping_versions_keeps_the_place() {
        let (player, _events) = Player::new(1.0);
        let version = |level| Arc::new(Pcm { sample_rate: 1000, frames: vec![[level; 2]; 5000] });
        player.load(version(1));
        player.seek(3.0);
        player.swap(version(2));
        assert_eq!((player.time(), player.playing()), (3.0, false));
        assert_eq!(lock(&player.state).song.as_ref().unwrap().pcm().frames[0], [2, 2]);
    }

    #[test]
    fn the_song_stops_at_its_end() {
        let mut s = state(0.06);
        let mut out = [1.0f32; 400];
        assert!(fill(&mut s, &mut out, 2, 1.0, Instant::now()));
        assert!(!s.playing);
        assert_eq!(s.time_at(Instant::now()), 0.06);
        assert_eq!(out[399], 0.0);
        assert!(!fill(&mut s, &mut out, 2, 1.0, Instant::now()));
    }

    #[test]
    fn pausing_fades_out_to_silence() {
        let mut s = state(1.0);
        fill(&mut s, &mut [0.0f32; 40], 2, 0.1, Instant::now());
        s.playing = false;
        let mut out = [1.0f32; 80];
        fill(&mut s, &mut out, 2, 0.1, Instant::now());
        assert!(out[0] > 0.0 && out[0] < 0.25);
        assert_eq!(out[79], 0.0);
    }
}
