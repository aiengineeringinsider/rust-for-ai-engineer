//! Chapter 12 lab: the core of an LLM inference engine, simulated.
//!
//! * `BlockAllocator` hands out fixed-size KV-cache blocks (PagedAttention style).
//! * `ContinuousBatcher` admits, decodes, finishes and preempts sequences at
//!   every iteration (Orca-style iteration-level scheduling).
//! * `StaticBatcher` is the baseline: a batch runs until its longest member ends.
use std::collections::VecDeque;

pub const BLOCK_TOKENS: usize = 16;

#[derive(Debug, Clone)]
pub struct Request {
    pub id: usize,
    pub arrival_ms: f64,
    pub prompt_tokens: usize,
    pub output_tokens: usize,
}

#[derive(Debug, Clone, Default)]
pub struct Metrics {
    pub ttft_ms: Vec<f64>,
    pub e2e_ms: Vec<f64>,
    pub generated_tokens: usize,
    pub makespan_ms: f64,
    pub preemptions: usize,
}

impl Metrics {
    pub fn pct(v: &[f64], p: f64) -> f64 {
        let mut s = v.to_vec();
        s.sort_by(f64::total_cmp);
        if s.is_empty() {
            return 0.0;
        }
        s[((p / 100.0) * (s.len() - 1) as f64).round() as usize]
    }
    pub fn throughput(&self) -> f64 {
        self.generated_tokens as f64 / (self.makespan_ms / 1000.0)
    }
}

/// Cost model for one forward pass (a real engine measures this; the shape is
/// what matters: a fixed overhead, plus decode cost per sequence, plus prefill
/// cost per prompt token processed in the step).
#[derive(Debug, Clone, Copy)]
pub struct CostModel {
    pub step_overhead_ms: f64,
    pub per_decode_seq_ms: f64,
    pub per_prefill_token_ms: f64,
}

impl CostModel {
    pub fn step_ms(&self, decode_seqs: usize, prefill_tokens: usize) -> f64 {
        self.step_overhead_ms
            + self.per_decode_seq_ms * decode_seqs as f64
            + self.per_prefill_token_ms * prefill_tokens as f64
    }
}

/// Fixed-size block pool. Sequences own lists of block ids, so memory is never
/// reserved for tokens that have not been generated yet.
pub struct BlockAllocator {
    free: Vec<u32>,
}

impl BlockAllocator {
    pub fn new(num_blocks: u32) -> Self {
        Self { free: (0..num_blocks).rev().collect() }
    }
    pub fn available(&self) -> usize {
        self.free.len()
    }
    pub fn allocate(&mut self, n: usize) -> Option<Vec<u32>> {
        if self.free.len() < n {
            return None;
        }
        let at = self.free.len() - n;
        Some(self.free.split_off(at))
    }
    pub fn release(&mut self, blocks: &mut Vec<u32>) {
        self.free.append(blocks);
    }
}

pub fn blocks_for(tokens: usize) -> usize {
    tokens.div_ceil(BLOCK_TOKENS)
}

struct Running {
    req: Request,
    generated: usize,
    blocks: Vec<u32>,
    first_token_ms: Option<f64>,
}

pub struct ContinuousBatcher {
    pub max_batch: usize,
    pub max_prefill_tokens: usize, // per-step prefill budget (chunked admission)
    pub alloc: BlockAllocator,
    pub cost: CostModel,
}

impl ContinuousBatcher {
    pub fn simulate(&mut self, mut incoming: VecDeque<Request>) -> Metrics {
        let mut m = Metrics::default();
        let mut now = 0.0;
        let mut waiting: VecDeque<(Request, Option<f64>)> = VecDeque::new();
        let mut running: Vec<Running> = Vec::new();

        while !incoming.is_empty() || !waiting.is_empty() || !running.is_empty()
        {
            while incoming.front().is_some_and(|r| r.arrival_ms <= now) {
                waiting.push_back((incoming.pop_front().unwrap(), None));
            }
            if running.is_empty() && waiting.is_empty() {
                now = incoming.front().unwrap().arrival_ms; // idle: jump to next arrival
                continue;
            }

            // 1. Admission: FCFS, bounded by batch size, prefill budget, and free blocks.
            let mut prefill_tokens = 0;
            while running.len() < self.max_batch {
                let Some((req, first)) = waiting.front() else {
                    break;
                };
                let need = blocks_for(req.prompt_tokens + 1);
                if prefill_tokens + req.prompt_tokens > self.max_prefill_tokens
                    && prefill_tokens > 0
                {
                    break;
                }
                let Some(blocks) = self.alloc.allocate(need) else {
                    break;
                };
                let (req, first) = (req.clone(), *first);
                waiting.pop_front();
                prefill_tokens += req.prompt_tokens;
                running.push(Running {
                    req,
                    generated: 0,
                    blocks,
                    first_token_ms: first,
                });
            }

            // 2. Grow KV for sequences that crossed a block boundary; preempt
            //    the most recently admitted sequence when memory runs out.
            let mut i = 0;
            while i < running.len() {
                let total =
                    running[i].req.prompt_tokens + running[i].generated + 1;
                if blocks_for(total) > running[i].blocks.len() {
                    if let Some(mut b) = self.alloc.allocate(1) {
                        running[i].blocks.append(&mut b);
                    } else {
                        let mut victim = running.pop().unwrap();
                        self.alloc.release(&mut victim.blocks);
                        // Recompute policy: the victim restarts its prefill later.
                        waiting.push_front((victim.req, victim.first_token_ms));
                        m.preemptions += 1;
                        continue;
                    }
                }
                i += 1;
            }

            // 3. One forward pass: every running sequence emits one token.
            let decode_seqs = running.len();
            now += self.cost.step_ms(decode_seqs, prefill_tokens);
            for r in running.iter_mut() {
                r.generated += 1;
                m.generated_tokens += 1;
                r.first_token_ms.get_or_insert(now);
            }

            // 4. Retire finished sequences immediately; their slots and
            //    blocks are reused in the very next step.
            running.retain_mut(|r| {
                if r.generated >= r.req.output_tokens {
                    m.ttft_ms
                        .push(r.first_token_ms.unwrap() - r.req.arrival_ms);
                    m.e2e_ms.push(now - r.req.arrival_ms);
                    self.alloc.release(&mut r.blocks);
                    false
                } else {
                    true
                }
            });
        }
        m.makespan_ms = now;
        m
    }
}

pub struct StaticBatcher {
    pub max_batch: usize,
    pub cost: CostModel,
}

impl StaticBatcher {
    pub fn simulate(&self, mut incoming: VecDeque<Request>) -> Metrics {
        let mut m = Metrics::default();
        let mut now = 0.0;
        let mut waiting: VecDeque<Request> = VecDeque::new();
        while !incoming.is_empty() || !waiting.is_empty() {
            while incoming.front().is_some_and(|r| r.arrival_ms <= now) {
                waiting.push_back(incoming.pop_front().unwrap());
            }
            if waiting.is_empty() {
                now = incoming.front().unwrap().arrival_ms;
                continue;
            }
            let n = waiting.len().min(self.max_batch);
            let batch: Vec<Request> = waiting.drain(..n).collect();
            let prefill: usize = batch.iter().map(|r| r.prompt_tokens).sum();
            let longest = batch.iter().map(|r| r.output_tokens).max().unwrap();
            // Prefill all, then decode until the LONGEST sequence finishes.
            // Finished sequences keep occupying their slot (padding waste).
            let first_token = now + self.cost.step_ms(n, prefill);
            for step in 0..longest {
                now +=
                    self.cost.step_ms(n, if step == 0 { prefill } else { 0 });
            }
            for r in &batch {
                m.ttft_ms.push(first_token - r.arrival_ms);
                m.e2e_ms.push(now - r.arrival_ms);
                m.generated_tokens += r.output_tokens;
            }
        }
        m.makespan_ms = now;
        m
    }
}

/// Deterministic synthetic workload: chat-like prompts and long-tailed outputs.
pub fn workload(n: usize, mean_gap_ms: f64, seed: u64) -> VecDeque<Request> {
    let mut s = seed;
    let mut rnd = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s % 1_000_000) as f64 / 1_000_000.0
    };
    let mut t = 0.0;
    (0..n)
        .map(|id| {
            t += -mean_gap_ms * (1.0 - rnd()).ln(); // exponential inter-arrival
            let prompt_tokens = 64 + (rnd() * 960.0) as usize;
            let output_tokens = if rnd() < 0.8 {
                16 + (rnd() * 112.0) as usize
            } else {
                256 + (rnd() * 768.0) as usize
            };
            Request { id, arrival_ms: t, prompt_tokens, output_tokens }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocator_never_double_allocates() {
        let mut a = BlockAllocator::new(8);
        let mut x = a.allocate(5).unwrap();
        assert!(a.allocate(4).is_none());
        let y = a.allocate(3).unwrap();
        assert!(x.iter().all(|b| !y.contains(b)));
        a.release(&mut x);
        assert_eq!(a.available(), 5);
    }

    #[test]
    fn every_request_completes() {
        let cost = CostModel {
            step_overhead_ms: 8.0,
            per_decode_seq_ms: 0.15,
            per_prefill_token_ms: 0.02,
        };
        let mut cb = ContinuousBatcher {
            max_batch: 32,
            max_prefill_tokens: 4096,
            alloc: BlockAllocator::new(512),
            cost,
        };
        let m = cb.simulate(workload(200, 20.0, 9));
        assert_eq!(m.e2e_ms.len(), 200);
        assert_eq!(cb.alloc.available(), 512, "all blocks returned");
    }
}
