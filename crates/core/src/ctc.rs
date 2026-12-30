//! CTC Viterbi forced alignment over log-probabilities.

/// CTC blank class (index 0 in Omnilingual's vocabulary).
pub const BLANK: u32 = 0;

/// A target expected to begin near a frame. The path pays for every frame it is early or late by beyond
/// `slack`, up to `max`, so clear audio still wins over a wrong expectation.
#[derive(Debug, Clone, Copy)]
pub struct Pin {
    pub frame: usize,
    pub slack: usize,
    /// Log-probability per frame.
    pub slope: f32,
    pub max: f32,
}

impl Pin {
    fn cost(&self, t: usize) -> f32 {
        (self.slope * t.abs_diff(self.frame).saturating_sub(self.slack) as f32).min(self.max)
    }
}

/// For each frame, the index into `targets` it was assigned to, or `None` for blank.
/// `pins` holds one entry per target, or none at all.
pub fn viterbi(logp: &[f32], vocab: usize, targets: &[u32], pins: &[Option<Pin>]) -> Option<Vec<Option<usize>>> {
    let t_len = logp.len() / vocab;
    let l = targets.len();
    let s_len = 2 * l + 1;
    let repeats = targets.windows(2).filter(|w| w[0] == w[1]).count();
    if l == 0 || t_len < l + repeats {
        return None;
    }
    let label = |s: usize| if s % 2 == 0 { BLANK } else { targets[s / 2] };
    // What starting state `s` at frame `t` costs.
    let begin = |t: usize, s: usize| if s % 2 == 0 { 0.0 } else { pins.get(s / 2).copied().flatten().map_or(0.0, |p| p.cost(t)) };
    let emit = |t: usize, s: usize| logp[t * vocab + label(s) as usize];

    let mut prev = vec![f32::NEG_INFINITY; s_len];
    let mut cur = vec![f32::NEG_INFINITY; s_len];
    // 0 = stay, 1 = from s-1, 2 = from s-2
    let mut back = vec![0u8; t_len * s_len];
    prev[0] = emit(0, 0);
    if s_len > 1 {
        prev[1] = emit(0, 1) - begin(0, 1);
    }
    for t in 1..t_len {
        // States reachable at t and still able to finish by T-1.
        let remaining = t_len - t;
        let lo = s_len.saturating_sub(2 * remaining + 1).saturating_sub(1);
        let hi = (2 * t + 2).min(s_len);
        cur.fill(f32::NEG_INFINITY);
        for s in lo..hi {
            let mut best = prev[s];
            let mut from = 0u8;
            let cost = begin(t, s);
            if s >= 1 && prev[s - 1] - cost > best {
                best = prev[s - 1] - cost;
                from = 1;
            }
            if s >= 2 && s % 2 == 1 && targets[s / 2] != targets[s / 2 - 1] && prev[s - 2] - cost > best {
                best = prev[s - 2] - cost;
                from = 2;
            }
            if best > f32::NEG_INFINITY {
                cur[s] = best + emit(t, s);
                back[t * s_len + s] = from;
            }
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    let mut s = if s_len >= 2 && prev[s_len - 2] > prev[s_len - 1] { s_len - 2 } else { s_len - 1 };
    if prev[s] == f32::NEG_INFINITY {
        return None;
    }
    let mut path = vec![None; t_len];
    for t in (0..t_len).rev() {
        path[t] = (s % 2 == 1).then_some(s / 2);
        if t > 0 {
            s -= back[t * s_len + s] as usize;
        }
    }
    Some(path)
}

/// How far from where the path has it a target may begin and still count as there, in frames.
const NEAR: usize = 5;
/// How far from the path other ways to sing the targets are followed, in states: about 120 words, so a verse
/// that is sung twice and written once is told from one sung once.
const BAND: usize = 1500;

/// How likely each of `asked`, a target and the frame `path` begins it at, begins about there and nowhere else, from 0 to 1.
///
/// `path` is what [`viterbi`] made of the same arguments. It is the best way to fit the targets; this weighs it against
/// all others. The last class, the wildcard, costs at least `wildcard` a frame: free, it fits anywhere. `asked` is in order.
pub fn certainty(logp: &[f32], vocab: usize, targets: &[u32], pins: &[Option<Pin>], path: &[Option<usize>], wildcard: f32, asked: &[(usize, usize)]) -> Vec<f32> {
    let s_len = 2 * targets.len() + 1;
    let label = |s: usize| if s % 2 == 0 { BLANK } else { targets[s / 2] } as usize;
    let begin = |t: usize, s: usize| if s % 2 == 0 { 0.0 } else { f64::from(pins.get(s / 2).copied().flatten().map_or(0.0, |p| p.cost(t))) };
    let emit = |t: usize, s: usize| {
        let logp = logp[t * vocab + label(s)];
        f64::from(if label(s) == vocab - 1 { logp.min(-wildcard) } else { logp })
    };
    // Whether `s` can follow the state two before it, leaving out the blank between them.
    let skips = |s: usize| s >= 2 && s % 2 == 1 && targets[s / 2] != targets[s / 2 - 1];
    let mut at = 0;
    let bands: Vec<std::ops::Range<usize>> = path
        .iter()
        .map(|target| {
            at = target.map_or(at + at % 2, |i| 2 * i + 1);
            at.saturating_sub(BAND)..(at + BAND + 1).min(s_len)
        })
        .collect();
    let get = |row: &[f64], band: &std::ops::Range<usize>, s: usize| if band.contains(&s) { row[s - band.start] } else { f64::NEG_INFINITY };

    // Forwards: how likely the sound up to each frame is, with a target beginning there.
    let mut begun = vec![[f64::NEG_INFINITY; 2 * NEAR + 1]; asked.len()];
    let (mut row, mut entered) = (Vec::new(), Vec::new());
    for (t, band) in bands.iter().enumerate() {
        let before = std::mem::take(&mut row);
        entered.clear();
        for s in band.clone() {
            let (stay, enter) = match t.checked_sub(1).map(|t| &bands[t]) {
                None => (f64::NEG_INFINITY, if s < 2 { 0.0 } else { f64::NEG_INFINITY }),
                Some(b) => {
                    let one = if s > 0 { get(&before, b, s - 1) } else { f64::NEG_INFINITY };
                    (get(&before, b, s), if skips(s) { log_add(one, get(&before, b, s - 2)) } else { one })
                }
            };
            let enter = enter - begin(t, s);
            entered.push(enter + emit(t, s));
            row.push(log_add(stay, enter) + emit(t, s));
        }
        for (begun, _, i, s) in near(asked, &mut begun, t) {
            begun[i] = get(&entered, band, s);
        }
    }
    let Some(last) = bands.last() else { return vec![0.0; asked.len()] };
    let whole = log_add(get(&row, last, s_len - 1), get(&row, last, s_len.wrapping_sub(2)));

    // Backwards: how likely the rest is after it.
    let mut out = vec![0.0; asked.len()];
    let mut row: Vec<f64> = Vec::new();
    for (t, band) in bands.iter().enumerate().rev() {
        let after = std::mem::take(&mut row);
        row.extend(band.clone().map(|s| match bands.get(t + 1) {
            None => if s + 2 >= s_len { 0.0 } else { f64::NEG_INFINITY },
            Some(b) => {
                let go = |to: usize| get(&after, b, to) + if b.contains(&to) { emit(t + 1, to) - begin(t + 1, to) } else { 0.0 };
                let stay = if b.contains(&s) { get(&after, b, s) + emit(t + 1, s) } else { f64::NEG_INFINITY };
                let on = log_add(stay, go(s + 1));
                if s + 2 < s_len && skips(s + 2) { log_add(on, go(s + 2)) } else { on }
            }
        }));
        for (begun, word, i, s) in near(asked, &mut begun, t) {
            out[word] += (begun[i] + get(&row, band, s) - whole).exp();
        }
    }
    out.into_iter().map(|p: f64| p.min(1.0) as f32).collect()
}

/// Those of `asked` that would still be in place if they began at frame `t`: their row of `begun`, their number, the column for
/// `t` and their state.
fn near<'a>(asked: &'a [(usize, usize)], begun: &'a mut [[f64; 2 * NEAR + 1]], t: usize) -> impl Iterator<Item = (&'a mut [f64; 2 * NEAR + 1], usize, usize, usize)> {
    let first = asked.partition_point(|&(_, frame)| frame + NEAR < t);
    asked[first..].iter().zip(&mut begun[first..]).enumerate().take_while(move |(_, ((_, frame), _))| *frame <= t + NEAR).map(move |(n, (&(target, frame), begun))| (begun, first + n, t + NEAR - frame, 2 * target + 1))
}

fn log_add(a: f64, b: f64) -> f64 {
    let (high, low) = if a > b { (a, b) } else { (b, a) };
    if high - low < 30.0 { high + (low - high).exp().ln_1p() } else { high }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn onehot(seq: &[u32], vocab: usize) -> Vec<f32> {
        seq.iter()
            .flat_map(|&k| (0..vocab).map(move |v| if v as u32 == k { -0.01 } else { -8.0 }))
            .collect()
    }

    #[test]
    fn follows_clear_emissions() {
        let frames = [0, 0, 5, 5, 0, 6, 0, 0, 6, 0];
        let path = viterbi(&onehot(&frames, 8), 8, &[5, 6, 6], &[]).unwrap();
        assert_eq!(
            path,
            vec![None, None, Some(0), Some(0), None, Some(1), None, None, Some(2), None]
        );
    }

    #[test]
    fn a_pin_settles_a_tie_but_not_against_clear_audio() {
        let pin = |frame| [Some(Pin { frame, slack: 1, slope: 1.0, max: 4.0 })];
        let start = |frames: &[u32], pin: &[Option<Pin>]| viterbi(&onehot(frames, 8), 8, &[5], pin).unwrap().iter().position(Option::is_some).unwrap();
        // Sung twice; the pin says which one is meant.
        let twice = [0, 5, 0, 0, 0, 0, 0, 0, 5, 0];
        assert_eq!(start(&twice, &pin(1)), 1);
        assert_eq!(start(&twice, &pin(9)), 8);
        assert_eq!(start(&[0, 5, 0, 0, 0, 0, 0, 0, 0, 0], &pin(9)), 1);
    }

    #[test]
    fn a_target_heard_once_is_certain_and_one_heard_twice_is_not() {
        let certain = |frames: &[u32], targets: &[u32], pins: &[Option<Pin>]| {
            let logp = onehot(frames, 8);
            let path = viterbi(&logp, 8, targets, pins).unwrap();
            let asked: Vec<_> = (0..targets.len()).map(|i| (i, path.iter().position(|&p| p == Some(i)).unwrap())).collect();
            certainty(&logp, 8, targets, pins, &path, 0.3, &asked)
        };
        let mut frames = [0; 60];
        (frames[10], frames[50]) = (5, 6);
        assert!(certain(&frames, &[5, 6], &[]).iter().all(|&p| p > 0.99));
        frames[30] = 5;
        let twice = certain(&frames, &[5, 6], &[]);
        assert!((0.4..0.6).contains(&twice[0]) && twice[1] > 0.99, "{twice:?}");
        let pin = Some(Pin { frame: 30, slack: 1, slope: 1.0, max: 8.0 });
        assert!(certain(&frames, &[5, 6], &[pin, None])[0] > 0.99);
        // Not heard at all.
        frames[30] = 0;
        assert!(certain(&frames, &[5, 4, 6], &[])[1] < 0.5);
    }

    #[test]
    fn rejects_too_short_audio() {
        assert!(viterbi(&onehot(&[5, 5], 8), 8, &[5, 5, 5], &[]).is_none());
    }
}
