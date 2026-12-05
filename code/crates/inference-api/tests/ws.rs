use futures::{SinkExt, StreamExt};
use inference_api::{AppState, app};
use tokio_tungstenite::tungstenite::{Message, client::IntoClientRequest};

async fn serve() -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app(AppState::demo())).await.unwrap()
    });
    format!("ws://{addr}/v1/ws")
}

#[tokio::test]
async fn ws_streams_tokens_and_honours_cancel() {
    let mut req = serve().await.into_client_request().unwrap();
    req.headers_mut()
        .insert("authorization", "Bearer dev-key".parse().unwrap());
    let (mut ws, _) = tokio_tungstenite::connect_async(req).await.unwrap();

    // Full generation: 3 tokens then [DONE].
    ws.send(Message::text(r#"{"prompt":"a b c","max_tokens":3}"#))
        .await
        .unwrap();
    let mut got = Vec::new();
    while let Some(Ok(Message::Text(t))) = ws.next().await {
        if t.as_str() == "[DONE]" {
            break;
        }
        got.push(t.to_string());
    }
    assert_eq!(got, ["a ", "b ", "c "]);

    // Cancelled generation: far fewer than 2000 tokens arrive before [DONE].
    ws.send(Message::text(r#"{"prompt":"x","max_tokens":2000}"#))
        .await
        .unwrap();
    let _first = ws.next().await;
    ws.send(Message::text("cancel")).await.unwrap();
    let mut n = 0;
    while let Some(Ok(Message::Text(t))) = ws.next().await {
        if t.as_str() == "[DONE]" {
            break;
        }
        n += 1;
    }
    assert!(n < 100, "generation kept running after cancel: {n} tokens");
}

#[tokio::test]
async fn ws_requires_api_key() {
    let err =
        tokio_tungstenite::connect_async(serve().await).await.unwrap_err();
    assert!(err.to_string().contains("401"), "{err}");
}
