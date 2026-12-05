# Multi-stage build for the inference API (crates/inference-api).
# Stage 1 caches dependencies with cargo-chef so code edits do not rebuild
# the whole dependency graph; stage 3 ships only the binary.
FROM rust:1.97-slim-bookworm AS chef
RUN cargo install cargo-chef --locked
WORKDIR /app

FROM chef AS planner
COPY . .
RUN cargo chef prepare --recipe-path recipe.json

FROM chef AS builder
COPY --from=planner /app/recipe.json recipe.json
RUN cargo chef cook --release --recipe-path recipe.json -p inference-api
COPY . .
RUN cargo build --release -p inference-api --locked

# distroless/cc has glibc and libgcc but no shell or package manager.
FROM gcr.io/distroless/cc-debian12:nonroot AS runtime
COPY --from=builder /app/target/release/inference-api /usr/local/bin/inference-api
USER nonroot:nonroot
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/inference-api"]
