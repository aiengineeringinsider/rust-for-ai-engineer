//! WebSocket endpoint for interactive clients. SSE (routes.rs) covers one
//! request and one token stream; a WebSocket keeps one connection open for a
//! whole chat session and lets the client cancel mid-generation.
//!
//! Protocol: the client sends a CompletionRequest as a JSON text frame; the
//! server answers with one text frame per token and a final "[DONE]". A text
//! frame "cancel" (or closing the socket) stops the current generation.
use axum::extract::State;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::response::Response;
use futures::StreamExt;

use crate::AppState;
use crate::routes::CompletionRequest;

pub async fn ws_handler(
    State(state): State<AppState>,
    ws: WebSocketUpgrade,
) -> Response {
    // Auth already ran as route middleware on the upgrade request.
    ws.max_message_size(64 * 1024)
        .on_upgrade(move |socket| session(socket, state))
}

async fn session(mut socket: WebSocket, state: AppState) {
    while let Some(Ok(msg)) = socket.recv().await {
        let Message::Text(text) = msg else {
            if matches!(msg, Message::Close(_)) {
                return;
            }
            continue; // ignore binary and ping frames (pongs are automatic)
        };
        let req = match serde_json::from_str::<CompletionRequest>(&text)
            .map_err(|e| e.to_string())
            .and_then(|r| r.validate().map(|()| r).map_err(|e| e.to_string()))
        {
            Ok(r) => r,
            Err(e) => {
                let err = format!("{{\"error\":{}}}", serde_json::json!(e));
                if socket.send(Message::Text(err.into())).await.is_err() {
                    return;
                }
                continue;
            }
        };
        let mut tokens =
            state.engine.generate_stream(&req.prompt, req.max_tokens);
        loop {
            tokio::select! {
                // `biased` checks the client first, so a cancel wins a race
                // with the next token.
                biased;
                incoming = socket.recv() => match incoming {
                    Some(Ok(Message::Text(t))) if t.as_str() == "cancel" => break,
                    Some(Ok(Message::Close(_))) | None | Some(Err(_)) => return,
                    _ => {}
                },
                tok = tokens.next() => match tok {
                    Some(t) => {
                        if socket.send(Message::Text(t.into())).await.is_err() {
                            return; // dropping `tokens` stops generation
                        }
                    }
                    None => break,
                },
            }
        }
        if socket.send(Message::Text("[DONE]".into())).await.is_err() {
            return;
        }
    }
}
