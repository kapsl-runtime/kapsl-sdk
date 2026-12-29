//! A chat that fills its context ends by itself and leaves the others alone.
//!
//! The limits come from the environment, so these checks have an executable of
//! their own and set them before the backend reads them.
#![cfg(feature = "gguf")]

use kapsl_engine_api::{
    BinaryTensorPacket, CancellationToken, Engine, EngineError, GenerationFinishReason,
    GenerationOutcome, InferenceRequest, RequestMetadata, TensorDtype,
};
use kapsl_llm::GgufBackend;
use std::path::Path;

const MODEL: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/one-layer.gguf");
const CONTEXT: u64 = 64;

/// Generates `tokens` tokens, whatever the model says, and returns how the
/// generation ended.
fn generate(backend: &GgufBackend, tokens: u32) -> Result<GenerationOutcome, EngineError> {
    // The one letter the model's vocabulary has.
    let prompt = "x";
    let cancellation = CancellationToken::new();
    let mut request = InferenceRequest::new(
        BinaryTensorPacket::new(
            vec![prompt.len() as i64],
            TensorDtype::Utf8,
            prompt.as_bytes().to_vec(),
        )
        .unwrap(),
    )
    .with_metadata(RequestMetadata {
        max_new_tokens: Some(tokens),
        // The end token does not count before this many.
        min_new_tokens: Some(tokens),
        ..RequestMetadata::default()
    });
    request.cancellation = Some(cancellation.clone());
    backend.infer(&request)?;
    Ok(cancellation.generation().expect("a reported generation"))
}

#[tokio::test]
async fn a_chat_that_fills_its_context_ends_with_length_and_the_others_go_on() {
    // This is the only test in this executable, and no backend runs yet.
    std::env::set_var("KAPSL_GGUF_CTX_PER_SEQ", CONTEXT.to_string());
    std::env::set_var("KAPSL_GGUF_MAX_CONCURRENT", "2");
    let mut backend = GgufBackend::new();
    backend.load(Path::new(MODEL)).await.expect("load");

    // The short chats run beside the long one, also when it reaches its limit.
    let (long, short) = std::thread::scope(|scope| {
        let long = scope.spawn(|| generate(&backend, 10 * CONTEXT as u32));
        let short = scope.spawn(|| {
            (0..20)
                .map(|_| generate(&backend, 8))
                .collect::<Result<Vec<_>, _>>()
        });
        (long.join().unwrap(), short.join().unwrap())
    });

    let long = long.expect("the long chat");
    assert_eq!(long.finish_reason, GenerationFinishReason::Length);
    // The last token is not fed back, so it needs no room in the context.
    assert_eq!(long.prompt_tokens + long.completion_tokens, CONTEXT + 1);
    for outcome in short.expect("the chats beside it") {
        assert_eq!(outcome.finish_reason, GenerationFinishReason::Length);
        assert_eq!(outcome.completion_tokens, 8);
    }

    // One token below the limit nothing changes, and the slot is free again.
    let room = (CONTEXT - long.prompt_tokens) as u32;
    let fits = generate(&backend, room).expect("a chat that fits");
    assert_eq!(fits.completion_tokens, u64::from(room));

    // Waits for the scheduler thread. Left running, it can crash the process
    // while llama.cpp is torn down at exit.
    backend.unload();
}
