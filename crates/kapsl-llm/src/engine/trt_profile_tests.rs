use crate::trt_profile::{
    check_request_fits, declared_context_length, derive_profile, profile_for_model_with,
    profile_for_model_with_hints, read_graph_inputs, read_graph_inputs_from_path, Dim, GraphInput,
    ModelHints, ModelProfileSettings, ProfileLimits, ProfileOutcome, TrtProfile,
};
use std::io;
use std::path::Path;

fn varint(mut v: u64, out: &mut Vec<u8>) {
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}
fn field(num: u64, wire: u64, payload: &[u8], out: &mut Vec<u8>) {
    varint((num << 3) | wire, out);
    if wire == 2 {
        varint(payload.len() as u64, out);
    }
    out.extend_from_slice(payload);
}
fn dim(d: &Dim) -> Vec<u8> {
    let mut b = Vec::new();
    match d {
        Dim::Fixed(v) => {
            varint(1 << 3, &mut b);
            varint(*v as u64, &mut b);
        }
        Dim::Dynamic(s) => field(2, 2, s.as_bytes(), &mut b),
    }
    b
}
fn value_info(name: &str, dims: Option<&[Dim]>) -> Vec<u8> {
    let mut shape = Vec::new();
    for d in dims.unwrap_or(&[]) {
        field(1, 2, &dim(d), &mut shape);
    }
    let mut tensor = Vec::new();
    field(1, 0, &[1], &mut tensor); // elem_type = FLOAT
    if dims.is_some() {
        field(2, 2, &shape, &mut tensor);
    }
    let mut type_proto = Vec::new();
    field(1, 2, &tensor, &mut type_proto);
    let mut vi = Vec::new();
    field(1, 2, name.as_bytes(), &mut vi);
    field(2, 2, &type_proto, &mut vi);
    vi
}
/// A ModelProto with a megabyte of fake initializer between the nodes and the inputs (it must be skipped, not read).
fn model(inputs: &[(&str, Option<Vec<Dim>>)]) -> Vec<u8> {
    let mut graph = Vec::new();
    field(1, 2, b"node-bytes", &mut graph);
    field(5, 2, &vec![0u8; 1 << 20], &mut graph);
    for (name, dims) in inputs {
        field(11, 2, &value_info(name, dims.as_deref()), &mut graph);
    }
    field(
        12,
        2,
        &value_info("logits", Some(&[Dim::Dynamic("batch_size".into())])),
        &mut graph,
    ); // an output, not an input
    let mut m = Vec::new();
    field(1, 0, &[8], &mut m); // ir_version
    field(2, 2, b"producer", &mut m);
    field(7, 2, &graph, &mut m);
    field(14, 2, b"trailing metadata_props", &mut m);
    m
}
fn dynamic(s: &str) -> Dim {
    Dim::Dynamic(s.to_string())
}
/// A small GPT-2-style export: 2 layers, 2 heads, head_dim 64 (symbolic dimension names as the common exporters emit them).
fn gpt2_inputs() -> Vec<(&'static str, Option<Vec<Dim>>)> {
    let kv = || {
        Some(vec![
            dynamic("batch_size"),
            Dim::Fixed(2),
            dynamic("past_sequence_length"),
            Dim::Fixed(64),
        ])
    };
    vec![
        (
            "attention_mask",
            Some(vec![
                dynamic("batch_size"),
                dynamic("past_sequence_length + 1"),
            ]),
        ),
        (
            "input_ids",
            Some(vec![dynamic("batch_size"), dynamic("sequence_length")]),
        ),
        ("past_key_values.0.key", kv()),
        ("past_key_values.0.value", kv()),
        ("past_key_values.1.key", kv()),
        ("past_key_values.1.value", kv()),
        (
            "position_ids",
            Some(vec![dynamic("batch_size"), dynamic("sequence_length")]),
        ),
    ]
}

#[test]
fn reads_graph_inputs_and_seeks_over_weights() {
    let bytes = model(&gpt2_inputs());
    let inputs = read_graph_inputs(&mut io::Cursor::new(bytes)).unwrap();
    assert_eq!(inputs.len(), 7, "outputs and initializers are not inputs");
    assert_eq!(inputs[0].name, "attention_mask");
    assert_eq!(
        inputs[0].dims,
        Some(vec![
            dynamic("batch_size"),
            dynamic("past_sequence_length + 1")
        ])
    );
    assert_eq!(
        inputs[2].dims,
        Some(vec![
            dynamic("batch_size"),
            Dim::Fixed(2),
            dynamic("past_sequence_length"),
            Dim::Fixed(64)
        ])
    );
}

#[test]
fn gpt2_style_profile_keeps_mask_equal_to_past_plus_seq() {
    let inputs = read_graph_inputs(&mut io::Cursor::new(model(&gpt2_inputs()))).unwrap();
    let ProfileOutcome::Derived(p) = derive_profile(&inputs, &ProfileLimits::default()) else {
        panic!("not derived")
    };
    assert_eq!(
            p.min,
            "attention_mask:1x1,input_ids:1x1,past_key_values.0.key:1x2x0x64,past_key_values.0.value:1x2x0x64,\
             past_key_values.1.key:1x2x0x64,past_key_values.1.value:1x2x0x64,position_ids:1x1"
        );
    // opt: one decode step with 128 cached tokens: mask 129 = past 128 + seq 1 (the invariant the first-call default violates)
    assert_eq!(
            p.opt,
            "attention_mask:1x129,input_ids:1x1,past_key_values.0.key:1x2x128x64,past_key_values.0.value:1x2x128x64,\
             past_key_values.1.key:1x2x128x64,past_key_values.1.value:1x2x128x64,position_ids:1x1"
        );
    assert_eq!(
            p.max,
            "attention_mask:16x8192,input_ids:16x4096,past_key_values.0.key:16x2x4096x64,past_key_values.0.value:16x2x4096x64,\
             past_key_values.1.key:16x2x4096x64,past_key_values.1.value:16x2x4096x64,position_ids:16x4096"
        );
}

#[test]
fn opt_mask_length_is_always_past_plus_seq() {
    for (opt_seq, opt_past) in [(1, 0), (8, 0), (1, 32), (16, 200)] {
        let limits = ProfileLimits {
            opt_seq,
            opt_past,
            ..ProfileLimits::default()
        };
        let inputs = read_graph_inputs(&mut io::Cursor::new(model(&gpt2_inputs()))).unwrap();
        let ProfileOutcome::Derived(p) = derive_profile(&inputs, &limits) else {
            panic!()
        };
        assert!(
            p.opt
                .contains(&format!("attention_mask:1x{}", opt_past + opt_seq)),
            "{}",
            p.opt
        );
        assert!(
            p.opt.contains(&format!("input_ids:1x{opt_seq}")),
            "{}",
            p.opt
        );
        assert!(
            p.opt
                .contains(&format!("past_key_values.0.key:1x2x{opt_past}x64")),
            "{}",
            p.opt
        );
    }
}

/// TensorRT validates the causal-mask `Where` at kMIN, kOPT and kMAX alike: the mask length must equal
/// past + seq at each of the three points (the kOPT failure was the first one seen on a GPU).
#[test]
fn mask_length_equals_past_plus_seq_at_min_opt_and_max() {
    fn dims_of(profile: &str, name: &str) -> Vec<i64> {
        profile
            .split(',')
            .find_map(|entry| entry.strip_prefix(&format!("{name}:")))
            .unwrap_or_else(|| panic!("{name} missing from {profile}"))
            .split('x')
            .map(|d| d.parse().unwrap())
            .collect()
    }
    let inputs = read_graph_inputs(&mut io::Cursor::new(model(&gpt2_inputs()))).unwrap();
    for max_seq in [1, 64, 512, 4096, 32768] {
        for max_batch in [1, 16] {
            let limits = ProfileLimits {
                max_seq,
                max_batch,
                ..ProfileLimits::default()
            };
            let ProfileOutcome::Derived(p) = derive_profile(&inputs, &limits) else {
                panic!()
            };
            for (point, profile) in [("min", &p.min), ("opt", &p.opt), ("max", &p.max)] {
                let seq = dims_of(profile, "input_ids")[1];
                let past = dims_of(profile, "past_key_values.0.key")[2];
                let mask = dims_of(profile, "attention_mask")[1];
                assert_eq!(mask, past + seq, "{point} (max_seq {max_seq}): {profile}");
                assert_eq!(dims_of(profile, "position_ids")[1], seq, "{point}");
                assert_eq!(
                    dims_of(profile, "past_key_values.1.value")[2],
                    past,
                    "{point}"
                );
            }
        }
    }
}

#[test]
fn static_inputs_are_left_out_and_all_static_needs_no_profile() {
    let inputs = [GraphInput {
        name: "x".into(),
        dims: Some(vec![Dim::Fixed(1), Dim::Fixed(3)]),
    }];
    assert_eq!(
        derive_profile(&inputs, &ProfileLimits::default()),
        ProfileOutcome::NotNeeded
    );
    let mixed = [
        GraphInput {
            name: "input_ids".into(),
            dims: Some(vec![dynamic("b"), dynamic("s")]),
        },
        GraphInput {
            name: "static_side_input".into(),
            dims: Some(vec![Dim::Fixed(1), Dim::Fixed(3)]),
        },
    ];
    let ProfileOutcome::Derived(p) = derive_profile(&mixed, &ProfileLimits::default()) else {
        panic!()
    };
    assert_eq!(p.min, "input_ids:1x1");
    assert!(!p.max.contains("static_side_input"));
}

#[test]
fn an_unclassifiable_dynamic_axis_keeps_the_default() {
    let image = [GraphInput {
        name: "pixel_values".into(),
        dims: Some(vec![
            dynamic("n"),
            Dim::Fixed(3),
            dynamic("h"),
            dynamic("w"),
        ]),
    }];
    match derive_profile(&image, &ProfileLimits::default()) {
        ProfileOutcome::Unsupported(reason) => {
            assert!(reason.contains("pixel_values"), "{reason}")
        }
        other => panic!("expected Unsupported, got {other:?}"),
    }
    let unknown_rank = [GraphInput {
        name: "input_ids".into(),
        dims: None,
    }];
    assert!(matches!(
        derive_profile(&unknown_rank, &ProfileLimits::default()),
        ProfileOutcome::Unsupported(_)
    ));
}

fn write_model(name: &str, bytes: &[u8]) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!(
        "kapsl-trt-profile-{}-{name}.onnx",
        std::process::id()
    ));
    std::fs::write(&path, bytes).unwrap();
    path
}

#[test]
fn environment_switch_override_and_tuning() {
    let path = write_model("env", &model(&gpt2_inputs()));
    let none = |_: &str| None;
    let derived = profile_for_model_with(&path, 16, &none).expect("derived by default");
    assert!(derived.max.contains("input_ids:16x4096"));
    // off switch
    let off = |k: &str| (k == "KAPSL_TRT_PROFILE").then(|| "off".to_string());
    assert!(profile_for_model_with(&path, 16, &off).is_none());
    // explicit override is used verbatim and wins
    let explicit = |k: &str| match k {
        "KAPSL_TRT_PROFILE_MIN_SHAPES" => Some("a:1".to_string()),
        "KAPSL_TRT_PROFILE_OPT_SHAPES" => Some("a:2".to_string()),
        "KAPSL_TRT_PROFILE_MAX_SHAPES" => Some("a:3".to_string()),
        _ => None,
    };
    assert_eq!(
        profile_for_model_with(&path, 16, &explicit),
        Some(TrtProfile {
            min: "a:1".into(),
            opt: "a:2".into(),
            max: "a:3".into(),
            max_seq: None
        })
    );
    // a partial override is ignored (derivation still runs)
    let partial = |k: &str| (k == "KAPSL_TRT_PROFILE_MIN_SHAPES").then(|| "a:1".to_string());
    assert!(profile_for_model_with(&path, 16, &partial)
        .unwrap()
        .min
        .starts_with("attention_mask:"));
    // tuning
    let tuned = |k: &str| (k == "KAPSL_TRT_PROFILE_MAX_SEQ").then(|| "512".to_string());
    assert!(profile_for_model_with(&path, 16, &tuned)
        .unwrap()
        .max
        .contains("input_ids:16x512"));
    // nonsense values fall back to the defaults
    let bad = |k: &str| (k == "KAPSL_TRT_PROFILE_MAX_SEQ").then(|| "-3".to_string());
    assert!(profile_for_model_with(&path, 16, &bad)
        .unwrap()
        .max
        .contains("input_ids:16x4096"));
    std::fs::remove_file(path).ok();
}

/// Real-file check: `KAPSL_TRT_PROFILE_TEST_MODEL=/path/model.onnx cargo test -p kapsl-llm --no-default-features --lib real_model -- --ignored --nocapture`
#[test]
#[ignore = "needs a real ONNX file in KAPSL_TRT_PROFILE_TEST_MODEL"]
fn real_model_profile_is_printed() {
    let path =
        std::env::var("KAPSL_TRT_PROFILE_TEST_MODEL").expect("set KAPSL_TRT_PROFILE_TEST_MODEL");
    let inputs = read_graph_inputs_from_path(Path::new(&path)).unwrap();
    for input in &inputs {
        println!("{} {:?}", input.name, input.dims);
    }
    let outcome = derive_profile(&inputs, &ProfileLimits::default());
    println!("{outcome:#?}");
    assert!(matches!(outcome, ProfileOutcome::Derived(_)), "{outcome:?}");
}

#[test]
fn batch_bound_comes_from_the_scheduler_and_the_environment_overrides_it() {
    let path = write_model("batch", &model(&gpt2_inputs()));
    let none = |_: &str| None;
    // the scheduler's max_num_seqs is the batch bound: batched prefill builds rectangular batches up to it
    let four = profile_for_model_with(&path, 4, &none).unwrap();
    assert!(four.max.contains("input_ids:4x4096"), "{}", four.max);
    assert!(four.min.contains("input_ids:1x1") && four.opt.contains("input_ids:1x1"));
    // the environment wins
    let env = |k: &str| (k == "KAPSL_TRT_PROFILE_MAX_BATCH").then(|| "2".to_string());
    assert!(profile_for_model_with(&path, 4, &env)
        .unwrap()
        .max
        .contains("input_ids:2x4096"));
    // a zero bound is clamped to one, never to an empty range
    assert!(profile_for_model_with(&path, 0, &none)
        .unwrap()
        .max
        .contains("input_ids:1x4096"));
    std::fs::remove_file(path).ok();
}

#[test]
fn unreadable_or_truncated_models_keep_the_default() {
    assert!(profile_for_model_with(Path::new("/nonexistent/model.onnx"), 16, &|_| None).is_none());
    let mut bytes = model(&gpt2_inputs());
    bytes.truncate(bytes.len() / 2); // cuts inside the 1 MiB initializer: the inputs follow it, so none are found
    let path = write_model("trunc", &bytes);
    assert!(profile_for_model_with(&path, 16, &|_| None).is_none());
    std::fs::remove_file(path).ok();
}

fn hints(settings: ModelProfileSettings, declared: Option<i64>) -> ModelHints {
    ModelHints {
        settings,
        declared_context: declared,
    }
}
fn env_of<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
    move |k| {
        pairs
            .iter()
            .find(|(key, _)| *key == k)
            .map(|(_, v)| v.to_string())
    }
}

#[test]
fn max_sequence_precedence_is_model_then_environment_then_declared_then_4096() {
    let path = write_model("prec", &model(&gpt2_inputs()));
    let seq = |settings: ModelProfileSettings, declared, env: &[(&str, &str)]| {
        profile_for_model_with_hints(&path, 16, &hints(settings, declared), &env_of(env))
            .unwrap()
            .max
    };
    let model_cfg = ModelProfileSettings {
        max_sequence_length: Some(256),
        ..Default::default()
    };
    let env = [("KAPSL_TRT_PROFILE_MAX_SEQ", "512")];
    // all four present: the model package wins
    assert!(seq(model_cfg.clone(), Some(2048), &env).contains("input_ids:16x256"));
    // no model setting: the environment wins over the declared context length
    assert!(seq(Default::default(), Some(2048), &env).contains("input_ids:16x512"));
    // no model setting, no environment: the declared context length
    assert!(seq(Default::default(), Some(2048), &[]).contains("input_ids:16x2048"));
    // a declared length above the cap is capped; the environment and the model package may still go higher
    assert!(seq(Default::default(), Some(131072), &[]).contains("input_ids:16x8192"));
    assert!(seq(Default::default(), Some(131072), &env).contains("input_ids:16x512"));
    let big = ModelProfileSettings {
        max_sequence_length: Some(32768),
        ..Default::default()
    };
    assert!(seq(big, Some(131072), &[]).contains("input_ids:16x32768"));
    // nothing declared: 4096
    assert!(seq(Default::default(), None, &[]).contains("input_ids:16x4096"));
    // a nonsense declared length falls through to 4096
    assert!(seq(Default::default(), Some(0), &[]).contains("input_ids:16x4096"));
    std::fs::remove_file(path).ok();
}

#[test]
fn batch_precedence_is_model_then_environment_then_scheduler() {
    let path = write_model("batchprec", &model(&gpt2_inputs()));
    let batch = |settings: ModelProfileSettings, env: &[(&str, &str)]| {
        profile_for_model_with_hints(&path, 8, &hints(settings, None), &env_of(env))
            .unwrap()
            .max
    };
    let model_cfg = ModelProfileSettings {
        max_batch: Some(2),
        ..Default::default()
    };
    let env = [("KAPSL_TRT_PROFILE_MAX_BATCH", "4")];
    assert!(batch(model_cfg, &env).contains("input_ids:2x"));
    assert!(batch(Default::default(), &env).contains("input_ids:4x"));
    assert!(batch(Default::default(), &[]).contains("input_ids:8x"));
    std::fs::remove_file(path).ok();
}

#[test]
fn model_shapes_beat_environment_shapes_and_need_all_three() {
    let path = write_model("shapes", &model(&gpt2_inputs()));
    let full = ModelProfileSettings {
        min_shapes: Some("m:1".into()),
        opt_shapes: Some("m:2".into()),
        max_shapes: Some("m:3".into()),
        ..Default::default()
    };
    let env = [
        ("KAPSL_TRT_PROFILE_MIN_SHAPES", "e:1"),
        ("KAPSL_TRT_PROFILE_OPT_SHAPES", "e:2"),
        ("KAPSL_TRT_PROFILE_MAX_SHAPES", "e:3"),
    ];
    let picked =
        profile_for_model_with_hints(&path, 16, &hints(full, None), &env_of(&env)).unwrap();
    assert_eq!((picked.min.as_str(), picked.max.as_str()), ("m:1", "m:3"));
    // a partial model setting is ignored and the environment is next
    let partial = ModelProfileSettings {
        min_shapes: Some("m:1".into()),
        ..Default::default()
    };
    let picked =
        profile_for_model_with_hints(&path, 16, &hints(partial, None), &env_of(&env)).unwrap();
    assert_eq!(picked.min, "e:1");
    // the off switch still wins over the model package
    let full = ModelProfileSettings {
        min_shapes: Some("m:1".into()),
        opt_shapes: Some("m:2".into()),
        max_shapes: Some("m:3".into()),
        ..Default::default()
    };
    assert!(profile_for_model_with_hints(
        &path,
        16,
        &hints(full, None),
        &env_of(&[("KAPSL_TRT_PROFILE", "off")])
    )
    .is_none());
    std::fs::remove_file(path).ok();
}

#[test]
fn model_settings_parse_from_the_manifest_block() {
    let value = serde_json::json!({
        "max_sequence_length": 8192, "max_batch": 4,
        "min_shapes": "a:1", "opt_shapes": " ", "max_shapes": "a:3", "unknown": 1
    });
    let parsed = ModelProfileSettings::from_json(&value);
    assert_eq!(parsed.max_sequence_length, Some(8192));
    assert_eq!(parsed.max_batch, Some(4));
    assert_eq!(parsed.min_shapes.as_deref(), Some("a:1"));
    assert_eq!(parsed.opt_shapes, None, "blank is unset");
    let bad = ModelProfileSettings::from_json(&serde_json::json!({"max_batch": 0}));
    assert_eq!(bad, ModelProfileSettings::default());
}

#[test]
fn declared_context_length_reads_config_then_genai_config() {
    let dir = std::env::temp_dir().join(format!("trt-ctx-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("onnx-export")).unwrap();
    assert_eq!(declared_context_length(&[dir.as_path()]), None);
    std::fs::write(
        dir.join("genai_config.json"),
        r#"{"model":{"context_length":2048}}"#,
    )
    .unwrap();
    assert_eq!(declared_context_length(&[dir.as_path()]), Some(2048));
    std::fs::write(
        dir.join("config.json"),
        r#"{"max_position_embeddings":1024}"#,
    )
    .unwrap();
    assert_eq!(declared_context_length(&[dir.as_path()]), Some(1024));
    std::fs::write(
        dir.join("onnx-export").join("config.json"),
        r#"{"n_positions":333}"#,
    )
    .unwrap();
    // the directory itself is searched before its onnx-export subfolder
    assert_eq!(declared_context_length(&[dir.as_path()]), Some(1024));
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn requests_past_the_profile_are_refused_with_a_clear_message() {
    // fits: exactly at the bound
    assert!(check_request_fits(1024, 0, 1000, 24).is_ok());
    assert!(check_request_fits(1024, 0, 8, 8).is_ok());
    // the prompt alone is over
    let e = check_request_fits(1024, 0, 1088, 4).unwrap_err();
    assert_eq!(
            e,
            "prompt is 1088 tokens; this model's TensorRT profile allows up to 1024 (set metadata.llm.tensorrt.max_sequence_length or KAPSL_TRT_PROFILE_MAX_SEQ to raise it)"
        );
    // the prompt fits but prompt + new tokens does not
    let e = check_request_fits(1024, 0, 1000, 100).unwrap_err();
    assert!(
        e.contains("prompt is 1000 tokens and up to 100 new tokens"),
        "{e}"
    );
    assert!(
        e.contains("1100 in total") && e.contains("up to 1024"),
        "{e}"
    );
    // a continued session counts what it already holds
    let e = check_request_fits(1024, 900, 100, 50).unwrap_err();
    assert!(e.contains("after 900 tokens already in the session"), "{e}");
    assert!(check_request_fits(1024, 900, 100, 24).is_ok());
    // huge values do not overflow
    assert!(check_request_fits(1024, usize::MAX, usize::MAX, usize::MAX).is_err());
}

#[test]
fn a_derived_profile_reports_its_max_sequence_and_verbatim_shapes_do_not() {
    let path = write_model("maxseq", &model(&gpt2_inputs()));
    let derived = profile_for_model_with(&path, 16, &|_| None).unwrap();
    assert_eq!(derived.max_seq, Some(4096));
    let tuned = profile_for_model_with(&path, 16, &env_of(&[("KAPSL_TRT_PROFILE_MAX_SEQ", "300")]))
        .unwrap();
    assert_eq!(tuned.max_seq, Some(300));
    let verbatim = profile_for_model_with(
        &path,
        16,
        &env_of(&[
            ("KAPSL_TRT_PROFILE_MIN_SHAPES", "a:1"),
            ("KAPSL_TRT_PROFILE_OPT_SHAPES", "a:2"),
            ("KAPSL_TRT_PROFILE_MAX_SHAPES", "a:3"),
        ]),
    )
    .unwrap();
    assert_eq!(
        verbatim.max_seq, None,
        "no bound is known for verbatim shapes"
    );
    std::fs::remove_file(path).ok();
}
