# Rust for AI Engineers: Companion Code

Companion code for the book **Rust for AI Engineers: Systems Programming, High-Performance AI Infrastructure, Production-Grade AI Engineering, and Interview Prep** by [AI Engineering Insider](https://aiengineeringinsider.com).

**📘 The book is available now: [Get Rust for AI Engineers](https://shop.beacons.ai/aiengineeringinsider/01f9faeb-60a8-430b-8c99-5b8fa54773ea)**

A Cargo workspace of 14 crates, one per lab, covering ownership patterns, performance engineering, async services, Python interop, ML in Rust, LLM inference, RAG and agents, GPU kernels, continuous batching, streaming data, and production operations. Every listing in the book that starts with `code/` is printed from these files.

[![ci](https://github.com/aiengineeringinsider/rust-for-ai-engineer/actions/workflows/ci.yml/badge.svg)](https://github.com/aiengineeringinsider/rust-for-ai-engineer/actions/workflows/ci.yml)

## Requirements

- Rust 1.97.1 (pinned by `code/rust-toolchain.toml`; `rustup` installs it automatically). Minimum supported: Rust 1.95.
- Rust 2024 edition.
- Optional: Python 3.9+ and [maturin](https://www.maturin.rs/) for the `pyext` crate; an NVIDIA driver for the GPU path in `gpu`; a Kafka broker or Qdrant server for the optional features below.

## Quick start

```bash
git clone https://github.com/aiengineeringinsider/rust-for-ai-engineer.git
cd rust-for-ai-engineer/code
cargo test --workspace
```

## Crates

| Crate | Chapter | What it shows | Runs without extra infrastructure? |
|---|---|---|---|
| `ownership` | 3 | Moves, borrows, lifetimes, shared model state, zero-copy batch views | Yes |
| `perf` | 4 | Static vs dynamic dispatch, SIMD-friendly loops, Criterion benchmarks | Yes |
| `concurrency` | 5 | Tokio + Rayon embedding service, bounded async pipeline, backpressure | Yes |
| `inference-api` | 6 | Axum API with validation, auth, rate limiting, SSE and WebSocket streaming | Yes (port 8080) |
| `grpc` | 6 | Internal embedding service with tonic, unary and server streaming, deadlines | Yes (port 50051; `protoc` is vendored) |
| `pyext` | 7 | PyO3 extension: chunking, batch embedding, top-k | Needs Python and maturin |
| `ml` | 8 | Candle MLP with a numerically stable loss, Linfa K-Means | Yes (CPU); `--features cuda` for NVIDIA GPUs |
| `ml-burn` | 8 | Burn 0.22 training loop on the CPU backend | Yes |
| `llm` | 9 | GGUF inference, incremental detokenization, sampling, KV-cache calculator | Needs a GGUF model and `tokenizer.json` (`--kv-report` runs alone) |
| `rag-agent` | 10 | BM25, dense retrieval, Reciprocal Rank Fusion, bounded agent executor | Yes; `--features qdrant` needs a Qdrant server |
| `gpu` | 11 | Fused RMSNorm kernel via cudarc and NVRTC, with CPU fallback | Builds anywhere; GPU path needs NVIDIA driver |
| `scheduler` | 12 | Continuous vs static batching simulation with a paged KV allocator | Yes |
| `streaming` | 13 | At-least-once pipeline to Parquet with idempotent output | Yes (in-memory source); `--features kafka` needs a broker |
| `ops` | 14 | RAII metrics, safetensors validation, SHA-256 checks, property tests | Yes (metrics on port 9000) |

Deployment templates for Chapter 15 are in `code/deploy/` (Dockerfile, Kubernetes manifests).

## Common commands

Run from `code/`:

```bash
cargo test --workspace                                  # unit, integration, and property tests
cargo clippy --workspace --all-targets -- -D warnings   # lint
cargo run --release -p scheduler                        # continuous batching simulation
cargo run --release -p inference-api                    # HTTP API on :8080
cargo run --release -p grpc                             # gRPC embedder on :50051
cargo run --release -p llm -- --kv-report               # KV-cache memory table
cargo run --release -p llm -- --model m.gguf --tokenizer tokenizer.json --prompt "Hello"
cargo bench -p perf --bench kernels                     # Criterion benchmarks
maturin develop --release -m crates/pyext/Cargo.toml    # Python extension (inside a virtualenv)
cargo check -p streaming --features kafka               # Kafka consumer and producer (builds librdkafka)
cargo check -p rag-agent --features qdrant              # Qdrant-backed vector index
cargo audit                                             # dependency advisories (policy in .cargo/audit.toml)
```

## What was tested

- `cargo fmt`, `cargo clippy -D warnings` (including the `qdrant` and `kafka` features), and `cargo test --workspace` (21 tests) pass on Rust 1.97.1 on Linux x86-64.
- `cargo +1.95.0 check --workspace --all-targets` passes, so the declared minimum version holds.
- `cargo audit` passes with a documented, advisory-specific ignore list for crates that appear in `Cargo.lock` but are never compiled.
- **Not run:** the GPU paths on real hardware, the Kafka code against a live broker, the Qdrant code against a live server, and the Docker and Kubernetes files. Test these in your own environment first.

## CI

`.github/workflows/ci.yml` runs formatting, Clippy, tests, and `cargo audit` on Rust 1.97.1, plus a separate MSRV job on Rust 1.95.

## License

MIT. See [LICENSE](LICENSE).

## Issues

Found a bug in the code or an error in the book? Open an issue: <https://github.com/aiengineeringinsider/rust-for-ai-engineer/issues>.

## The book

The book explains every crate in depth, with 75 senior interview questions and full answers, seven system design case studies, and a career guide with real job postings.

- Get the book: <https://shop.beacons.ai/aiengineeringinsider/01f9faeb-60a8-430b-8c99-5b8fa54773ea>
- Website: <https://aiengineeringinsider.com>
- Newsletter: <https://aiengineeringinsider.substack.com/subscribe>
