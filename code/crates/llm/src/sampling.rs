//! A from-scratch sampler: temperature, top-k, top-p (nucleus), and repetition
//! penalty. Candle ships `LogitsProcessor`; writing one shows what it does.

pub struct SamplerConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repeat_penalty: f32,
}

/// Returns the sampled token id given raw logits, the recent context, and a
/// uniform random number `u` in [0, 1).
pub fn sample(
    logits: &[f32],
    recent: &[u32],
    cfg: &SamplerConfig,
    u: f32,
) -> u32 {
    let mut logits = logits.to_vec();
    // Repetition penalty: make recently generated tokens less likely.
    for &t in recent {
        let l = &mut logits[t as usize];
        *l = if *l > 0.0 {
            *l / cfg.repeat_penalty
        } else {
            *l * cfg.repeat_penalty
        };
    }
    if cfg.temperature <= 0.0 {
        // Greedy decoding.
        return argmax(&logits);
    }
    // Sort candidate ids by logit, keep the top-k.
    let mut ids: Vec<usize> = (0..logits.len()).collect();
    ids.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    ids.truncate(cfg.top_k.max(1));
    // Softmax with temperature over the survivors (subtract max for stability).
    let max = logits[ids[0]];
    let mut probs: Vec<f32> = ids
        .iter()
        .map(|&i| ((logits[i] - max) / cfg.temperature).exp())
        .collect();
    let sum: f32 = probs.iter().sum();
    probs.iter_mut().for_each(|p| *p /= sum);
    // Top-p: keep the smallest prefix whose mass reaches top_p.
    let mut cum = 0.0;
    let mut cut = probs.len();
    for (i, p) in probs.iter().enumerate() {
        cum += p;
        if cum >= cfg.top_p {
            cut = i + 1;
            break;
        }
    }
    let mass: f32 = probs[..cut].iter().sum();
    let mut acc = 0.0;
    for (i, p) in probs[..cut].iter().enumerate() {
        acc += p / mass;
        if u < acc {
            return ids[i] as u32;
        }
    }
    ids[cut - 1] as u32
}

fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_picks_max() {
        let cfg = SamplerConfig {
            temperature: 0.0,
            top_k: 50,
            top_p: 1.0,
            repeat_penalty: 1.0,
        };
        assert_eq!(sample(&[0.1, 3.0, 2.0], &[], &cfg, 0.5), 1);
    }

    #[test]
    fn top_p_excludes_tail() {
        let cfg = SamplerConfig {
            temperature: 1.0,
            top_k: 3,
            top_p: 0.5,
            repeat_penalty: 1.0,
        };
        // token 0 dominates, so with top_p = 0.5 it is the only candidate
        for u in [0.0, 0.3, 0.99] {
            assert_eq!(sample(&[10.0, 1.0, 0.5], &[], &cfg, u), 0);
        }
    }
}
