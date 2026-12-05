use grpc::{EmbedService, pb::embedder_server::EmbedderServer};
use tonic::transport::Server;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let addr = "0.0.0.0:50051".parse()?;
    println!("embedder listening on {addr}");
    Server::builder()
        // Cap concurrent streams per connection so one client cannot hog it.
        .concurrency_limit_per_connection(64)
        .add_service(
            EmbedderServer::new(EmbedService)
                .max_decoding_message_size(4 * 1024 * 1024),
        )
        .serve_with_shutdown(addr, async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}
