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
    fn rejects_too_short_audio() {
        assert!(viterbi(&onehot(&[5, 5], 8), 8, &[5, 5, 5], &[]).is_none());
    }
}
