use scheduler::{
    BlockAllocator, ContinuousBatcher, CostModel, Metrics, StaticBatcher,
    workload,
};

fn report(name: &str, m: &Metrics) {
    println!(
        "{name:<22} throughput {:>7.0} tok/s   TTFT p50 {:>7.0} ms  p99 {:>8.0} ms   e2e p99 {:>8.0} ms   preemptions {}",
        m.throughput(),
        Metrics::pct(&m.ttft_ms, 50.0),
        Metrics::pct(&m.ttft_ms, 99.0),
        Metrics::pct(&m.e2e_ms, 99.0),
        m.preemptions
    );
}

fn main() {
    let cost = CostModel {
        step_overhead_ms: 8.0,
        per_decode_seq_ms: 0.15,
        per_prefill_token_ms: 0.02,
    };
    let reqs = workload(2_000, 100.0, 42);

    let st = StaticBatcher { max_batch: 64, cost }.simulate(reqs.clone());
    report("static batching", &st);

    let mut cb = ContinuousBatcher {
        max_batch: 64,
        max_prefill_tokens: 4096,
        alloc: BlockAllocator::new(4096),
        cost,
    };
    report("continuous, 64K-token KV", &cb.simulate(reqs.clone()));

    // Shrink KV memory to force preemption and watch tail latency move.
    let mut tight = ContinuousBatcher {
        max_batch: 64,
        max_prefill_tokens: 4096,
        alloc: BlockAllocator::new(1024),
        cost,
    };
    report("continuous, 16K-token KV", &tight.simulate(reqs));
}
