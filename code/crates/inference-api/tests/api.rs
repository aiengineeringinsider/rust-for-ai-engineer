use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use inference_api::{AppState, app};
use tower::ServiceExt; // for `oneshot`

fn post(uri: &str, key: Option<&str>, body: &str) -> Request<Body> {
    let mut b = Request::post(uri).header("content-type", "application/json");
    if let Some(k) = key {
        b = b.header("authorization", format!("Bearer {k}"));
    }
    b.body(Body::from(body.to_string())).unwrap()
}

#[tokio::test]
async fn completion_round_trip() {
    let res = app(AppState::demo())
        .oneshot(post(
            "/v1/completions",
            Some("dev-key"),
            r#"{"prompt":"hello rust","max_tokens":4}"#,
        ))
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["text"], "hello rust hello rust ");
}

#[tokio::test]
async fn rejects_missing_key_and_bad_input() {
    let res = app(AppState::demo())
        .oneshot(post("/v1/completions", None, r#"{"prompt":"x"}"#))
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::UNAUTHORIZED);

    let res = app(AppState::demo())
        .oneshot(post(
            "/v1/completions",
            Some("dev-key"),
            r#"{"prompt":"  ","max_tokens":4}"#,
        ))
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn streams_sse_tokens() {
    let res = app(AppState::demo())
        .oneshot(post(
            "/v1/completions/stream",
            Some("dev-key"),
            r#"{"prompt":"a b","max_tokens":3}"#,
        ))
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8(body.to_vec()).unwrap();
    assert!(text.contains("data: a "));
    assert!(text.contains("data: [DONE]"));
}
