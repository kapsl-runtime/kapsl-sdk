//! Sampling parameters of a request, and picking the next token from
//! the logits (greedy, or temperature with top-k and top-p).

use crate::native::inner::BackendInner;
use kapsl_engine_api::RequestMetadata;
use rand::Rng;

// ── Sampling ─────────────────────────────────────────────────────────

pub(super) struct SampleParams {
    temperature: f32,
    top_k: usize,
    top_p: f32,
}

impl SampleParams {
    pub(super) fn from_meta(meta: Option<&RequestMetadata>) -> Self {
        let m = match meta {
            Some(m) => m,
            None => return Self::greedy(),
        };
        Self {
            temperature: m.temperature.unwrap_or(0.0),
            top_k: m.top_k.unwrap_or(0) as usize,
            top_p: m.top_p.unwrap_or(1.0),
        }
    }
    fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
        }
    }
    pub(super) fn is_greedy(&self) -> bool {
        self.temperature < 1e-6
    }
}

impl BackendInner {
    // ── Sampling ─────────────────────────────────────────────────────

    fn greedy(logits: &[f32]) -> u32 {
        logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i as u32)
            .unwrap_or(0)
    }

    pub(super) fn sample(&mut self, logits: &[f32], p: &SampleParams) -> u32 {
        if p.is_greedy() {
            return Self::greedy(logits);
        }

        let inv_t = 1.0 / p.temperature;
        let mut scores: Vec<f32> = logits.iter().map(|&l| l * inv_t).collect();

        if p.top_k > 0 && p.top_k < scores.len() {
            let mut sorted = scores.clone();
            sorted.sort_unstable_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
            let thresh = sorted[p.top_k - 1];
            for s in &mut scores {
                if *s < thresh {
                    *s = f32::NEG_INFINITY;
                }
            }
        }

        let max_s = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
        let sum: f32 = probs.iter().sum();
        if sum <= 0.0 {
            return Self::greedy(logits);
        }
        for p2 in &mut probs {
            *p2 /= sum;
        }

        if p.top_p < 1.0 {
            let mut order: Vec<usize> = (0..probs.len()).collect();
            order.sort_unstable_by(|&a, &b| {
                probs[b]
                    .partial_cmp(&probs[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let mut cum = 0.0f32;
            let mut cutoff = 0.0f32;
            for &i in &order {
                cum += probs[i];
                if cum >= p.top_p {
                    cutoff = probs[i];
                    break;
                }
            }
            for pr in &mut probs {
                if *pr < cutoff {
                    *pr = 0.0;
                }
            }
            let new_sum: f32 = probs.iter().sum();
            if new_sum > 0.0 {
                for pr in &mut probs {
                    *pr /= new_sum;
                }
            }
        }

        let r: f32 = self.rng.gen();
        let mut cum = 0.0f32;
        for (i, &pr) in probs.iter().enumerate() {
            cum += pr;
            if r <= cum {
                return i as u32;
            }
        }
        (probs.len() - 1) as u32
    }
}
