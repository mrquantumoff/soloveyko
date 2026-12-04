//! CTC Viterbi forced alignment over log-probabilities.

/// CTC blank class (index 0 in Omnilingual's vocabulary).
pub const BLANK: u32 = 0;

/// For each frame, the index into `targets` it was assigned to, or `None` for blank.
pub fn viterbi(logp: &[f32], vocab: usize, targets: &[u32]) -> Option<Vec<Option<usize>>> {
    let t_len = logp.len() / vocab;
    let l = targets.len();
    let s_len = 2 * l + 1;
    let repeats = targets.windows(2).filter(|w| w[0] == w[1]).count();
    if l == 0 || t_len < l + repeats {
        return None;
    }
    let label = |s: usize| if s % 2 == 0 { BLANK } else { targets[s / 2] };
    let emit = |t: usize, s: usize| logp[t * vocab + label(s) as usize];

    let mut prev = vec![f32::NEG_INFINITY; s_len];
    let mut cur = vec![f32::NEG_INFINITY; s_len];
    // 0 = stay, 1 = from s-1, 2 = from s-2
    let mut back = vec![0u8; t_len * s_len];
    prev[0] = emit(0, 0);
    if s_len > 1 {
        prev[1] = emit(0, 1);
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
            if s >= 1 && prev[s - 1] > best {
                best = prev[s - 1];
                from = 1;
            }
            if s >= 2 && s % 2 == 1 && targets[s / 2] != targets[s / 2 - 1] && prev[s - 2] > best {
                best = prev[s - 2];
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
        let path = viterbi(&onehot(&frames, 8), 8, &[5, 6, 6]).unwrap();
        assert_eq!(
            path,
            vec![None, None, Some(0), Some(0), None, Some(1), None, None, Some(2), None]
        );
    }

    #[test]
    fn rejects_too_short_audio() {
        assert!(viterbi(&onehot(&[5, 5], 8), 8, &[5, 5, 5]).is_none());
    }
}
