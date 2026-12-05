use std::time::Duration;

use grpc::pb::embedder_client::EmbedderClient;
use grpc::pb::embedder_server::EmbedderServer;
use grpc::{DIM, EmbedService, MAX_TEXTS, pb::EmbedRequest};
use tokio_stream::StreamExt;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::{Code, transport::Server};

async fn start() -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(
        Server::builder()
            .add_service(EmbedderServer::new(EmbedService))
            .serve_with_incoming(TcpListenerStream::new(listener)),
    );
    format!("http://{addr}")
}

fn req(n: usize) -> tonic::Request<EmbedRequest> {
    let mut r = tonic::Request::new(EmbedRequest {
        model: "demo".into(),
        texts: (0..n).map(|i| format!("text {i}")).collect(),
    });
    // Every internal call carries a deadline; the server sees it as grpc-timeout.
    r.set_timeout(Duration::from_secs(2));
    r
}

#[tokio::test]
async fn unary_and_streaming_agree() {
    let mut client = EmbedderClient::connect(start().await).await.unwrap();
    let unary = client.embed(req(5)).await.unwrap().into_inner();
    assert_eq!(unary.embeddings.len(), 5);
    assert!(unary.embeddings.iter().all(|e| e.values.len() == DIM));

    let mut stream = client.embed_stream(req(5)).await.unwrap().into_inner();
    let mut got = Vec::new();
    while let Some(e) = stream.next().await {
        got.push(e.unwrap());
    }
    assert_eq!(got, unary.embeddings);
}

#[tokio::test]
async fn limits_map_to_grpc_codes() {
    let mut client = EmbedderClient::connect(start().await).await.unwrap();
    let empty = client.embed(req(0)).await.unwrap_err();
    assert_eq!(empty.code(), Code::InvalidArgument);
    let big = client.embed(req(MAX_TEXTS + 1)).await.unwrap_err();
    assert_eq!(big.code(), Code::ResourceExhausted);
}
