//! TensorRT optimization profiles derived from a causal-LM ONNX graph's declared inputs.
//!
//! The TensorRT execution provider builds one engine per optimization profile. When the session is created
//! with `TensorRT::default()` no profile is set, so ORT derives min/opt/max from the first call's shapes. For
//! KV-cache generation graphs that is not a valid profile: the first call has an empty past and a mask as long as
//! the prompt, so the derived `kOPT` values disagree at the causal-mask `Where` node and the engine build is rejected.
//! An explicit profile whose min/opt/max agree with the generation contract (`mask = past + seq`) builds and runs.
//!
//! This module reads the graph's input names and shapes straight from the `.onnx` file WITHOUT loading weights
//! (a streaming protobuf walk that seeks over every field it does not need), classifies each dynamic axis by the
//! LLM generation contract and renders the three profile strings (`name:1x2x3,...`) for
//! `trt_profile_{min,opt,max}_shapes`. If any dynamic axis cannot be classified (for example a head-dim-first KV
//! layout, or an image input) it returns [`ProfileOutcome::Unsupported`] and the caller keeps the provider default:
//! a wrong profile is worse than none.
//!
//! Settings, highest precedence first (applied per knob, see [`profile_for_model_with_hints`]):
//! 1. the model package: `metadata.json` -> `metadata.llm.tensorrt` ([`ModelProfileSettings`]):
//!    `max_sequence_length`, `max_batch`, and full `min_shapes` / `opt_shapes` / `max_shapes` (all three or none);
//! 2. the environment: `KAPSL_TRT_PROFILE_{MIN,OPT,MAX}_SHAPES` (all three, verbatim), `KAPSL_TRT_PROFILE_MAX_SEQ`,
//!    `KAPSL_TRT_PROFILE_MAX_BATCH`;
//! 3. the model's declared context length, capped at [`DECLARED_CONTEXT_CAP`] (8192) (`metadata.llm.max_sequence_length`,
//!    else `config.json` `max_position_embeddings` / `n_positions`, else `genai_config.json` `model.context_length`);
//! 4. built-in defaults: max sequence 4096, batch bound = the scheduler's `max_num_seqs`.
//!
//! `KAPSL_TRT_PROFILE=off` disables derivation entirely (it wins over everything). `KAPSL_TRT_PROFILE_OPT_SEQ` (1) and
//! `_OPT_PAST` (128) tune the optimum. With an explicit profile, a call outside the range fails with TensorRT's
//! "does not satisfy any optimization profiles" instead of triggering an engine rebuild.

use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

/// One axis of a graph input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Dim {
    Fixed(i64),
    /// A symbolic or unnamed dynamic axis (the symbolic name, possibly empty).
    Dynamic(String),
}

/// A graph input as declared in the ONNX file (initializers are not listed by modern exports).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphInput {
    pub name: String,
    /// `None` when the input is not a tensor or declares no shape (unknown rank).
    pub dims: Option<Vec<Dim>>,
}

impl GraphInput {
    fn has_dynamic_axis(&self) -> bool {
        match &self.dims {
            Some(dims) => dims.iter().any(|d| matches!(d, Dim::Dynamic(_))),
            None => true,
        }
    }
}

/// Bounds used for the dynamic axes. `max_seq` bounds the new-token axis and the past axis; the mask axis is their sum
/// (`2 * max_seq` at the maximum, because TensorRT requires `mask = past + seq` at min, opt and max alike).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProfileLimits {
    pub max_batch: i64,
    pub opt_seq: i64,
    pub opt_past: i64,
    pub max_seq: i64,
}

impl Default for ProfileLimits {
    fn default() -> Self {
        Self {
            max_batch: 16, // the scheduler's default `max_num_seqs`; batched prefill builds rectangular batches up to it
            opt_seq: 1,
            opt_past: 128,
            max_seq: 4096,
        }
    }
}

/// The three `trt_profile_*_shapes` option values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrtProfile {
    pub min: String,
    pub opt: String,
    pub max: String,
    /// The max sequence the profile was derived with; `None` for verbatim shape strings (the bound is not known).
    pub max_seq: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProfileOutcome {
    Derived(TrtProfile),
    /// Every axis is static: TensorRT needs no profile.
    NotNeeded,
    /// A dynamic axis does not fit the LLM generation contract; keep the default (no profile).
    Unsupported(String),
}

// ---- protobuf walk -------------------------------------------------------------------------------------------------------------------------

fn read_varint<R: Read>(r: &mut R) -> io::Result<Option<u64>> {
    let mut value = 0u64;
    let mut shift = 0u32;
    loop {
        let mut byte = [0u8; 1];
        if r.read(&mut byte)? == 0 {
            return if shift == 0 {
                Ok(None)
            } else {
                Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated varint",
                ))
            };
        }
        value |= u64::from(byte[0] & 0x7f) << shift;
        if byte[0] & 0x80 == 0 {
            return Ok(Some(value));
        }
        shift += 7;
        if shift > 63 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "varint too long",
            ));
        }
    }
}

fn skip_field<R: Read + Seek>(r: &mut R, wire: u64) -> io::Result<()> {
    match wire {
        0 => {
            read_varint(r)?
                .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "truncated field"))?;
        }
        1 => {
            r.seek(SeekFrom::Current(8))?;
        }
        2 => {
            let len = read_varint(r)?
                .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "truncated length"))?;
            r.seek(SeekFrom::Current(i64::try_from(len).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, "length overflow")
            })?))?;
        }
        5 => {
            r.seek(SeekFrom::Current(4))?;
        }
        other => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported protobuf wire type {other}"),
            ))
        }
    }
    Ok(())
}

/// Small message bytes (a `ValueInfoProto`) are read whole and parsed in memory.
const MAX_VALUE_INFO_BYTES: u64 = 1 << 20;

fn parse_dimension(bytes: &[u8]) -> io::Result<Dim> {
    let mut cursor = io::Cursor::new(bytes);
    let mut dim = Dim::Dynamic(String::new());
    while let Some(tag) = read_varint(&mut cursor)? {
        match (tag >> 3, tag & 7) {
            (1, 0) => dim = Dim::Fixed(read_varint(&mut cursor)?.unwrap_or(0) as i64),
            (2, 2) => {
                let len = read_varint(&mut cursor)?.unwrap_or(0) as usize;
                let start = cursor.position() as usize;
                let text = bytes.get(start..start + len).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::UnexpectedEof, "short dim_param")
                })?;
                dim = Dim::Dynamic(String::from_utf8_lossy(text).into_owned());
                cursor.set_position((start + len) as u64);
            }
            (_, wire) => skip_field(&mut cursor, wire)?,
        }
    }
    Ok(dim)
}

fn len_delimited<'a>(cursor: &mut io::Cursor<&'a [u8]>, bytes: &'a [u8]) -> io::Result<&'a [u8]> {
    let len = read_varint(cursor)?.unwrap_or(0) as usize;
    let start = cursor.position() as usize;
    let slice = bytes
        .get(start..start + len)
        .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "short field"))?;
    cursor.set_position((start + len) as u64);
    Ok(slice)
}

fn parse_value_info(bytes: &[u8]) -> io::Result<GraphInput> {
    let mut cursor = io::Cursor::new(bytes);
    let (mut name, mut dims) = (String::new(), None);
    while let Some(tag) = read_varint(&mut cursor)? {
        match (tag >> 3, tag & 7) {
            (1, 2) => {
                name = String::from_utf8_lossy(len_delimited(&mut cursor, bytes)?).into_owned()
            }
            (2, 2) => {
                // TypeProto { tensor_type = 1 { elem_type = 1, shape = 2 { dim = 1 (repeated) } } }
                let type_proto = len_delimited(&mut cursor, bytes)?;
                let mut t = io::Cursor::new(type_proto);
                while let Some(ttag) = read_varint(&mut t)? {
                    if (ttag >> 3, ttag & 7) == (1, 2) {
                        let tensor = len_delimited(&mut t, type_proto)?;
                        let mut tc = io::Cursor::new(tensor);
                        while let Some(stag) = read_varint(&mut tc)? {
                            if (stag >> 3, stag & 7) == (2, 2) {
                                let shape = len_delimited(&mut tc, tensor)?;
                                let mut sc = io::Cursor::new(shape);
                                let mut out = Vec::new();
                                while let Some(dtag) = read_varint(&mut sc)? {
                                    if (dtag >> 3, dtag & 7) == (1, 2) {
                                        out.push(parse_dimension(len_delimited(&mut sc, shape)?)?);
                                    } else {
                                        skip_field(&mut sc, dtag & 7)?;
                                    }
                                }
                                dims = Some(out);
                            } else {
                                skip_field(&mut tc, stag & 7)?;
                            }
                        }
                    } else {
                        skip_field(&mut t, ttag & 7)?;
                    }
                }
            }
            (_, wire) => skip_field(&mut cursor, wire)?,
        }
    }
    Ok(GraphInput { name, dims })
}

/// Read the declared graph inputs of an ONNX stream without reading initializers or nodes
/// (`ModelProto.graph = 7`, `GraphProto.input = 11`).
pub fn read_graph_inputs<R: Read + Seek>(r: &mut R) -> io::Result<Vec<GraphInput>> {
    let mut inputs = Vec::new();
    while let Some(tag) = read_varint(r)? {
        if (tag >> 3, tag & 7) != (7, 2) {
            skip_field(r, tag & 7)?;
            continue;
        }
        let graph_len = read_varint(r)?
            .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "truncated graph"))?;
        let end = r.stream_position()? + graph_len;
        while r.stream_position()? < end {
            let Some(gtag) = read_varint(r)? else { break };
            if (gtag >> 3, gtag & 7) == (11, 2) {
                let len = read_varint(r)?.unwrap_or(0);
                if len > MAX_VALUE_INFO_BYTES {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "graph input declaration is implausibly large",
                    ));
                }
                let mut buf = vec![0u8; len as usize];
                r.read_exact(&mut buf)?;
                inputs.push(parse_value_info(&buf)?);
            } else {
                skip_field(r, gtag & 7)?;
            }
        }
        r.seek(SeekFrom::Start(end))?;
    }
    Ok(inputs)
}

pub fn read_graph_inputs_from_path(path: &Path) -> io::Result<Vec<GraphInput>> {
    read_graph_inputs(&mut io::BufReader::new(std::fs::File::open(path)?))
}

// ---- derivation ----------------------------------------------------------------------------------------------------------------------------

fn is_kv_input(name: &str, rank: usize) -> bool {
    rank == 4
        && (name.starts_with("past_key_values")
            || name.starts_with("past.")
            || name.starts_with("past_")
            || name.contains("cache"))
}

fn render(entries: &[(String, Vec<i64>)]) -> String {
    entries
        .iter()
        .map(|(name, dims)| {
            format!(
                "{name}:{}",
                dims.iter()
                    .map(i64::to_string)
                    .collect::<Vec<_>>()
                    .join("x")
            )
        })
        .collect::<Vec<_>>()
        .join(",")
}

/// Derive a profile for an LLM generation graph (`input_ids`, `attention_mask`, `position_ids`, per-layer past K/V).
/// Only inputs with a dynamic axis are listed. The contract kept at every point: `mask = past + seq`.
pub fn derive_profile(inputs: &[GraphInput], limits: &ProfileLimits) -> ProfileOutcome {
    let (mut mins, mut opts, mut maxs) = (Vec::new(), Vec::new(), Vec::new());
    for input in inputs.iter().filter(|i| i.has_dynamic_axis()) {
        let Some(dims) = &input.dims else {
            return ProfileOutcome::Unsupported(format!(
                "input `{}` has no declared shape",
                input.name
            ));
        };
        let rank = dims.len();
        let (mut mn, mut op, mut mx) = (Vec::new(), Vec::new(), Vec::new());
        for (axis, dim) in dims.iter().enumerate() {
            match dim {
                Dim::Fixed(v) => {
                    mn.push(*v);
                    op.push(*v);
                    mx.push(*v);
                }
                Dim::Dynamic(_) if axis == 0 => {
                    mn.push(1);
                    op.push(1);
                    mx.push(limits.max_batch);
                }
                Dim::Dynamic(_) if is_kv_input(&input.name, rank) && axis == 2 => {
                    mn.push(0);
                    op.push(limits.opt_past);
                    mx.push(limits.max_seq);
                }
                Dim::Dynamic(_)
                    if input.name.ends_with("attention_mask") && rank == 2 && axis == 1 =>
                {
                    mn.push(1);
                    op.push(limits.opt_past + limits.opt_seq);
                    // TensorRT checks `mask = past + seq` at every profile point, kMAX included.
                    mx.push(limits.max_seq.saturating_mul(2));
                }
                Dim::Dynamic(_)
                    if rank == 2
                        && axis == 1
                        && matches!(
                            input.name.as_str(),
                            "input_ids" | "position_ids" | "token_type_ids"
                        ) =>
                {
                    mn.push(1);
                    op.push(limits.opt_seq);
                    mx.push(limits.max_seq);
                }
                Dim::Dynamic(symbol) => {
                    return ProfileOutcome::Unsupported(format!(
                        "unclassified dynamic axis {axis} (`{symbol}`) on input `{}`",
                        input.name
                    ));
                }
            }
        }
        mins.push((input.name.clone(), mn));
        opts.push((input.name.clone(), op));
        maxs.push((input.name.clone(), mx));
    }
    if mins.is_empty() {
        return ProfileOutcome::NotNeeded;
    }
    ProfileOutcome::Derived(TrtProfile {
        min: render(&mins),
        opt: render(&opts),
        max: render(&maxs),
        max_seq: Some(limits.max_seq),
    })
}

// ---- environment and entry point -----------------------------------------------------------------------------------------------------------

fn env_i64(get: &dyn Fn(&str) -> Option<String>, key: &str, default: i64) -> i64 {
    get(key)
        .and_then(|v| v.trim().parse::<i64>().ok())
        .filter(|v| *v >= 1)
        .unwrap_or(default)
}

/// The most a declared context length may set the default max sequence to. A larger model context (32k, 128k) would
/// make the profile, and so the engine build, very large; the per-model setting and the environment can go higher.
pub const DECLARED_CONTEXT_CAP: i64 = 8192;

/// Per-model settings carried by the model package (`metadata.json` -> `metadata.llm.tensorrt`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelProfileSettings {
    pub max_sequence_length: Option<i64>,
    pub max_batch: Option<i64>,
    /// Full shapes; used only when all three are present and non-empty.
    pub min_shapes: Option<String>,
    pub opt_shapes: Option<String>,
    pub max_shapes: Option<String>,
}

impl ModelProfileSettings {
    /// Parses the `metadata.llm.tensorrt` object. Unknown keys and values below 1 are ignored.
    pub fn from_json(value: &serde_json::Value) -> Self {
        let int = |k: &str| value.get(k).and_then(|v| v.as_i64()).filter(|v| *v >= 1);
        let text = |k: &str| {
            value
                .get(k)
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|v| !v.is_empty())
                .map(str::to_string)
        };
        Self {
            max_sequence_length: int("max_sequence_length"),
            max_batch: int("max_batch"),
            min_shapes: text("min_shapes"),
            opt_shapes: text("opt_shapes"),
            max_shapes: text("max_shapes"),
        }
    }
}

/// What the model package declares: per-model settings and the declared context length (tier 3).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelHints {
    pub settings: ModelProfileSettings,
    pub declared_context: Option<i64>,
}

/// The model's declared context length from its config files next to the model: `config.json`
/// (`max_position_embeddings`, `n_positions`) or `genai_config.json` (`model.context_length`).
/// `roots` are the directories to look in, nearest first.
pub fn declared_context_length(roots: &[&Path]) -> Option<i64> {
    let read = |dir: &Path, file: &str| -> Option<serde_json::Value> {
        let handle = std::fs::File::open(dir.join(file)).ok()?;
        serde_json::from_reader(handle).ok()
    };
    for dir in roots {
        for sub in [None, Some("onnx-export")] {
            let dir = match sub {
                Some(sub) => dir.join(sub),
                None => dir.to_path_buf(),
            };
            if let Some(cfg) = read(&dir, "config.json") {
                let found = ["max_position_embeddings", "n_positions"]
                    .iter()
                    .find_map(|k| cfg.get(k).and_then(|v| v.as_i64()))
                    .filter(|v| *v >= 1);
                if found.is_some() {
                    return found;
                }
            }
            if let Some(cfg) = read(&dir, "genai_config.json") {
                let found = cfg
                    .get("model")
                    .and_then(|m| m.get("context_length"))
                    .and_then(|v| v.as_i64())
                    .filter(|v| *v >= 1);
                if found.is_some() {
                    return found;
                }
            }
        }
    }
    None
}

/// The profile to give the TensorRT provider for `model_path`, or `None` to keep the provider default.
/// `max_batch` is the scheduler's `max_num_seqs` (batched prefill builds batches up to it). `hints` are the model
/// package's settings and declared context length; `get` is the environment lookup (injectable for tests).
/// Precedence per knob: model package > environment > declared context length (max sequence only) > default.
/// Logs the decision.
pub fn profile_for_model_with_hints(
    model_path: &Path,
    max_batch: usize,
    hints: &ModelHints,
    get: &dyn Fn(&str) -> Option<String>,
) -> Option<TrtProfile> {
    if get("KAPSL_TRT_PROFILE").is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "off" | "0" | "false" | "no"
        )
    }) {
        log::info!("TensorRT shape profile derivation disabled by KAPSL_TRT_PROFILE");
        return None;
    }
    let settings = &hints.settings;
    let model_shapes = [
        settings.min_shapes.clone(),
        settings.opt_shapes.clone(),
        settings.max_shapes.clone(),
    ];
    match model_shapes {
        [Some(min), Some(opt), Some(max)] => {
            log::info!("TensorRT shape profile taken from the model package (metadata.llm.tensorrt)");
            return Some(TrtProfile {
                min,
                opt,
                max,
                max_seq: None,
            });
        }
        [None, None, None] => {}
        _ => log::warn!(
            "metadata.llm.tensorrt min_shapes, opt_shapes and max_shapes must all be set; ignoring the partial setting"
        ),
    }
    let explicit = ["MIN", "OPT", "MAX"]
        .map(|k| get(&format!("KAPSL_TRT_PROFILE_{k}_SHAPES")).filter(|v| !v.trim().is_empty()));
    match explicit {
        [Some(min), Some(opt), Some(max)] => {
            log::info!("TensorRT shape profile taken from KAPSL_TRT_PROFILE_*_SHAPES");
            return Some(TrtProfile {
                min,
                opt,
                max,
                max_seq: None,
            });
        }
        [None, None, None] => {}
        _ => log::warn!("KAPSL_TRT_PROFILE_{{MIN,OPT,MAX}}_SHAPES must all be set; ignoring the partial override"),
    }
    let defaults = ProfileLimits::default();
    let scheduler_batch = i64::try_from(max_batch)
        .unwrap_or(defaults.max_batch)
        .max(1);
    let limits = ProfileLimits {
        max_batch: settings
            .max_batch
            .unwrap_or_else(|| env_i64(get, "KAPSL_TRT_PROFILE_MAX_BATCH", scheduler_batch)),
        opt_seq: env_i64(get, "KAPSL_TRT_PROFILE_OPT_SEQ", defaults.opt_seq),
        opt_past: env_i64(get, "KAPSL_TRT_PROFILE_OPT_PAST", defaults.opt_past),
        max_seq: settings.max_sequence_length.unwrap_or_else(|| {
            env_i64(
                get,
                "KAPSL_TRT_PROFILE_MAX_SEQ",
                hints
                    .declared_context
                    .filter(|v| *v >= 1)
                    .map(|v| v.min(DECLARED_CONTEXT_CAP))
                    .unwrap_or(defaults.max_seq),
            )
        }),
    };
    let inputs = match read_graph_inputs_from_path(model_path) {
        Ok(inputs) => inputs,
        Err(error) => {
            log::warn!("TensorRT shape profile not derived: cannot read the ONNX graph inputs of {}: {error}", model_path.display());
            return None;
        }
    };
    match derive_profile(&inputs, &limits) {
        ProfileOutcome::Derived(profile) => {
            log::info!(
                "TensorRT shape profile derived from {} (max sequence {}, max batch {}): min={} opt={} max={}",
                model_path.display(),
                limits.max_seq,
                limits.max_batch,
                profile.min,
                profile.opt,
                profile.max
            );
            Some(profile)
        }
        ProfileOutcome::NotNeeded => None,
        ProfileOutcome::Unsupported(reason) => {
            log::warn!("TensorRT shape profile not derived ({reason}); the provider will derive one from the first call");
            None
        }
    }
}

/// Whether a request fits the derived profile, checked before it runs. A request past the profile makes TensorRT refuse
/// the call, which also makes the engine drop device-resident KV, so it is refused up front instead.
/// `context_tokens` are the tokens the session already holds (0 for a new session), `prompt_tokens` the new input,
/// `max_new_tokens` the generation budget. The prefill input and the past each stay within `max_seq`, so the new
/// input must fit and the whole sequence (context + prompt + new tokens) must stay within `max_seq` too.
pub fn check_request_fits(
    max_seq: usize,
    context_tokens: usize,
    prompt_tokens: usize,
    max_new_tokens: usize,
) -> Result<(), String> {
    const RAISE: &str =
        "set metadata.llm.tensorrt.max_sequence_length or KAPSL_TRT_PROFILE_MAX_SEQ to raise it";
    if prompt_tokens > max_seq {
        return Err(format!(
            "prompt is {prompt_tokens} tokens; this model's TensorRT profile allows up to {max_seq} ({RAISE})"
        ));
    }
    let total = context_tokens
        .saturating_add(prompt_tokens)
        .saturating_add(max_new_tokens);
    if total > max_seq {
        let held = if context_tokens > 0 {
            format!(" after {context_tokens} tokens already in the session")
        } else {
            String::new()
        };
        return Err(format!(
            "prompt is {prompt_tokens} tokens{held} and up to {max_new_tokens} new tokens were requested ({total} in total); this model's TensorRT profile allows up to {max_seq} ({RAISE})"
        ));
    }
    Ok(())
}

/// [`profile_for_model_with_hints`] without model-package hints.
pub fn profile_for_model_with(
    model_path: &Path,
    max_batch: usize,
    get: &dyn Fn(&str) -> Option<String>,
) -> Option<TrtProfile> {
    profile_for_model_with_hints(model_path, max_batch, &ModelHints::default(), get)
}

/// [`profile_for_model_with_hints`] reading the process environment.
pub fn profile_for_model(
    model_path: &Path,
    max_batch: usize,
    hints: &ModelHints,
) -> Option<TrtProfile> {
    profile_for_model_with_hints(model_path, max_batch, hints, &|key| std::env::var(key).ok())
}

#[cfg(test)]
#[path = "trt_profile_tests.rs"]
mod tests;
