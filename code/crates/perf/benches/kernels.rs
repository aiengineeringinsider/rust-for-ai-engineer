use criterion::{Criterion, criterion_group, criterion_main};
use perf::{Cosine, EmbeddingMatrix, dot, dot_naive, score_all, score_all_dyn};
use std::hint::black_box;

fn bench_dot(c: &mut Criterion) {
    let a: Vec<f32> = (0..1024).map(|i| (i as f32).sin()).collect();
    let b: Vec<f32> = (0..1024).map(|i| (i as f32).cos()).collect();
    c.bench_function("dot_naive_1024", |bn| {
        bn.iter(|| dot_naive(black_box(&a), black_box(&b)))
    });
    c.bench_function("dot_chunked_1024", |bn| {
        bn.iter(|| dot(black_box(&a), black_box(&b)))
    });
}

fn bench_dispatch(c: &mut Criterion) {
    let q: Vec<f32> = vec![0.5; 384];
    let docs: Vec<Vec<f32>> =
        (0..2_000).map(|i| vec![i as f32 * 1e-3; 384]).collect();
    c.bench_function("score_static", |bn| {
        bn.iter(|| score_all(&Cosine, black_box(&q), black_box(&docs)))
    });
    c.bench_function("score_dyn", |bn| {
        bn.iter(|| score_all_dyn(&Cosine, black_box(&q), black_box(&docs)))
    });
}

fn bench_topk(c: &mut Criterion) {
    let m = EmbeddingMatrix::from_fn(384, 10_000, |r, col| {
        ((r * 31 + col) % 97) as f32 * 0.01
    });
    let q = vec![0.3f32; 384];
    let mut scratch = Vec::new();
    c.bench_function("top10_of_10k_x384", |bn| {
        bn.iter(|| m.top_k(black_box(&q), 10, &mut scratch))
    });
}

criterion_group!(benches, bench_dot, bench_dispatch, bench_topk);
criterion_main!(benches);
