use super::{GgufEmitResult, GgufResponse, GgufStopFilter};
use std::sync::mpsc;

fn drain_chunks(rx: &mpsc::Receiver<Result<Vec<u8>, super::EngineError>>) -> String {
    rx.try_iter()
        .map(|chunk| String::from_utf8(chunk.expect("chunk")).expect("utf8"))
        .collect::<Vec<_>>()
        .join("")
}

#[test]
fn stop_filter_hides_split_gemma_user_turn_marker() {
    let (tx, rx) = mpsc::channel();
    let response = GgufResponse::Stream(tx);
    let mut output = Vec::new();
    let mut filter = GgufStopFilter::new();

    assert_eq!(
        filter.push_piece(&response, &mut output, b"answer ".to_vec(), true),
        GgufEmitResult::Continue
    );
    assert_eq!(
        filter.push_piece(&response, &mut output, b"<start_of".to_vec(), true),
        GgufEmitResult::Continue
    );
    assert_eq!(
        filter.push_piece(
            &response,
            &mut output,
            b"_turn>user\nignored".to_vec(),
            true
        ),
        GgufEmitResult::Stopped
    );

    assert_eq!(drain_chunks(&rx), "answer ");
}

#[test]
fn stop_filter_flushes_text_without_stop_marker() {
    let (tx, rx) = mpsc::channel();
    let response = GgufResponse::Stream(tx);
    let mut output = Vec::new();
    let mut filter = GgufStopFilter::new();

    assert_eq!(
        filter.push_piece(&response, &mut output, b"hello".to_vec(), true),
        GgufEmitResult::Continue
    );
    assert!(filter.flush(&response, &mut output));

    assert_eq!(drain_chunks(&rx), "hello");
}

#[test]
fn stop_filter_keeps_going_past_marker_below_floor() {
    // Below the min_tokens floor (may_stop = false), a turn-marker must not
    // retire the sequence: surrounding text is emitted, the marker bytes are
    // dropped, and generation continues.
    let (tx, rx) = mpsc::channel();
    let response = GgufResponse::Stream(tx);
    let mut output = Vec::new();
    let mut filter = GgufStopFilter::new();

    assert_eq!(
        filter.push_piece(&response, &mut output, b"answer<|im_end|>".to_vec(), false),
        GgufEmitResult::Continue
    );
    assert_eq!(
        filter.push_piece(&response, &mut output, b"more".to_vec(), false),
        GgufEmitResult::Continue
    );
    assert!(filter.flush(&response, &mut output));

    // The marker text never leaks; the text around it is preserved.
    assert_eq!(drain_chunks(&rx), "answermore");
}

#[test]
fn stop_filter_drops_marker_below_floor_then_stops_at_floor() {
    // First marker (below floor) is dropped; once at the floor the next
    // marker latches the filter as usual.
    let (tx, rx) = mpsc::channel();
    let response = GgufResponse::Stream(tx);
    let mut output = Vec::new();
    let mut filter = GgufStopFilter::new();

    assert_eq!(
        filter.push_piece(&response, &mut output, b"a<|im_end|>b".to_vec(), false),
        GgufEmitResult::Continue
    );
    assert_eq!(
        filter.push_piece(&response, &mut output, b"c<|im_end|>d".to_vec(), true),
        GgufEmitResult::Stopped
    );
    // Subsequent pushes stay stopped.
    assert_eq!(
        filter.push_piece(&response, &mut output, b"e".to_vec(), true),
        GgufEmitResult::Stopped
    );

    assert_eq!(drain_chunks(&rx), "abc");
}
