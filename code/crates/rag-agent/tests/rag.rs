use rag_agent::rag::*;

#[test]
fn rrf_rewards_agreement() {
    let a = vec![(1, 9.0), (2, 5.0), (3, 1.0)];
    let b = vec![(2, 0.9), (1, 0.8), (4, 0.1)];
    let fused = rrf(&[a, b], 60.0, 2);
    let ids: Vec<usize> = fused.iter().map(|x| x.0).collect();
    assert_eq!(ids.len(), 2);
    assert!(ids.contains(&1) && ids.contains(&2));
}

#[test]
fn bm25_finds_exact_terms() {
    let mut id = 0;
    let chunks: Vec<Chunk> =
        [("a", "tokio runtime scheduler"), ("b", "rayon data parallelism")]
            .iter()
            .flat_map(|(d, t)| chunk_document(d, t, 10, 2, &mut id))
            .collect();
    let idx = Bm25::build(&chunks);
    assert_eq!(idx.search("rayon", 1)[0].0, 1);
}
