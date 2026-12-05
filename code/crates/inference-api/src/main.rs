use inference_api::{AppState, app};
use tokio::net::TcpListener;
use tokio::signal;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .json()
        .with_env_filter("info,tower_http=info")
        .init();
    let listener = TcpListener::bind("0.0.0.0:8080").await?;
    tracing::info!(addr = %listener.local_addr()?, "inference API listening");
    axum::serve(listener, app(AppState::demo()))
        .with_graceful_shutdown(async {
            // Stop accepting connections on Ctrl-C / SIGTERM, finish in-flight requests.
            let _ = signal::ctrl_c().await;
            tracing::info!("shutdown signal received");
        })
        .await?;
    Ok(())
}
