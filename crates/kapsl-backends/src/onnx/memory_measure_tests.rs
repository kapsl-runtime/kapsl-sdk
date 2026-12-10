//! Tests for the measured memory of ONNX Runtime sessions.

use super::*;
use kapsl_engine_api::MemoryAllocationClass as Class;

const MIB: usize = 1024 * 1024;

fn stats(total: usize, in_use: usize) -> AllocatorStats {
    AllocatorStats {
        in_use,
        total_allocated: total,
        max_in_use: in_use,
        ..AllocatorStats::default()
    }
}

fn record(
    rss: Option<usize>,
    cpu: Option<(usize, usize)>,
    device: Option<(usize, usize)>,
) -> SessionRecord {
    SessionRecord {
        ordinal: 0,
        creation_rss_delta: rss,
        cpu_at_load: cpu.map(|(load, _)| stats(load, 0)),
        cpu_now: cpu.map(|(_, now)| stats(now, 0)),
        device_at_load: device.map(|(load, _)| stats(load, 0)),
        device_now: device.map(|(_, now)| stats(now, 0)),
        first_run_rss_delta: None,
        runs: 1,
        last_refresh: Instant::now(),
    }
}

fn meter_with(records: Vec<SessionRecord>) -> MemoryMeter {
    let meter = MemoryMeter::new(MeterConfig {
        device_arena: None,
        use_creation_rss: true,
    });
    let mut map = meter.records.lock().unwrap();
    for (index, record) in records.into_iter().enumerate() {
        map.insert(index, record);
    }
    drop(map);
    meter
}

fn plan_for(id: &str, domain: MemoryDomain, bytes: usize) -> MemoryReport {
    let mut plan = MemoryReport::single(
        format!("{id}:host-session"),
        MemoryDomain::Host,
        Class::ModelSession,
        bytes,
    );
    if domain != MemoryDomain::Host {
        plan.push(row(
            id.to_string(),
            domain.clone(),
            Class::PersistentWeights,
            MemoryAllocationSource::BackendManaged,
            bytes,
        ));
        plan.push(row(
            format!("{id}:workspace"),
            domain,
            Class::TransientWorkspace,
            MemoryAllocationSource::BackendManaged,
            (bytes / 4).max(64 * MIB),
        ));
    }
    plan
}

fn bytes_of(report: &MemoryReport, domain: &MemoryDomain, class: Class) -> Option<usize> {
    report
        .allocations
        .iter()
        .find(|a| &a.domain == domain && a.class == class)
        .map(|a| a.bytes)
}

#[test]
fn totals_sum_sessions_and_take_the_larger_host_figure() {
    let meter = meter_with(vec![
        // rss delta larger than the arena: the delta wins.
        record(Some(30 * MIB), Some((MIB, 16 * MIB)), None),
        // arena larger than a (clean) tiny delta: the arena wins.
        record(Some(MIB), Some((6 * MIB, 20 * MIB)), None),
    ]);
    let totals = meter.totals(MIB, 64 * MIB);
    assert_eq!(totals.sessions, 2);
    assert_eq!(totals.host_at_load, 30 * MIB + 6 * MIB);
    assert_eq!(totals.host_arena_growth, 15 * MIB + 14 * MIB);
    assert_eq!(totals.host_floor_sessions, 0);
    assert_eq!(totals.device_at_load, None);
}

#[test]
fn a_session_without_a_clean_resident_delta_is_floored_at_the_file_size() {
    let meter = meter_with(vec![
        record(None, None, None),
        record(Some(4 * MIB), None, None),
    ]);
    let totals = meter.totals(10 * MIB, 64 * MIB);
    assert_eq!(totals.host_floor_sessions, 1);
    assert_eq!(totals.host_at_load, 10 * MIB + 4 * MIB);
}

#[test]
fn device_arena_totals_are_none_until_a_session_exposes_them() {
    let meter = meter_with(vec![
        record(None, Some((MIB, MIB)), Some((100 * MIB, 130 * MIB))),
        record(None, Some((MIB, MIB)), Some((100 * MIB, 100 * MIB))),
    ]);
    let totals = meter.totals(MIB, 64 * MIB);
    assert_eq!(totals.device_at_load, Some(200 * MIB));
    assert_eq!(totals.device_growth, Some(30 * MIB));
}

#[test]
fn creation_windows_detect_overlap() {
    let tracker = CreationTracker::default();
    let solo = tracker.begin();
    assert!(solo.finish(), "a lone creation is attributable");

    let first = tracker.begin();
    let second = tracker.begin();
    assert!(!second.finish(), "started while another was active");
    assert!(!first.finish(), "another one started during it");

    let after = tracker.begin();
    assert!(
        after.finish(),
        "earlier overlaps do not taint a later window"
    );
}

#[test]
fn a_window_that_ends_before_another_starts_stays_clean() {
    let tracker = CreationTracker::default();
    let first = tracker.begin();
    assert!(first.finish());
    let second = tracker.begin();
    assert!(second.finish());
}

#[test]
fn host_placement_reports_session_and_workspace_rows_with_planned_ids() {
    let meter = meter_with(vec![record(
        Some(54 * MIB),
        Some((6 * MIB, 20 * MIB)),
        None,
    )]);
    let plan = plan_for("onnx-session:0:1", MemoryDomain::Host, 14 * MIB);
    let report = measured_report(
        "onnx-session:0:1",
        &Placement::Host,
        &meter.totals(14 * MIB, 64 * MIB),
        None,
        &plan,
    );
    assert_eq!(
        bytes_of(&report, &MemoryDomain::Host, Class::ModelSession),
        Some(54 * MIB)
    );
    assert_eq!(
        bytes_of(&report, &MemoryDomain::Host, Class::TransientWorkspace),
        Some(14 * MIB)
    );
    let ids: Vec<_> = report
        .allocations
        .iter()
        .map(|a| a.allocation_id.as_str())
        .collect();
    assert_eq!(
        ids,
        [
            "onnx-session:0:1:host-session",
            "onnx-session:0:1:workspace",
            "onnx-session:0:1"
        ]
    );
    assert!(report
        .allocations
        .iter()
        .all(|a| a.domain == MemoryDomain::Host));
}

#[test]
fn a_workspace_row_is_reported_even_when_the_arena_has_not_grown() {
    // The engine can only shrink a fallback workspace claim if the report
    // carries a workspace row, so a zero must still be a row.
    let meter = meter_with(vec![record(Some(MIB), Some((MIB, MIB)), None)]);
    let report = measured_report(
        "a",
        &Placement::Host,
        &meter.totals(MIB, 64 * MIB),
        None,
        &plan_for("a", MemoryDomain::Host, MIB),
    );
    assert_eq!(
        bytes_of(&report, &MemoryDomain::Host, Class::TransientWorkspace),
        Some(0)
    );
}

#[test]
fn sessions_without_a_clean_delta_report_at_least_the_file_size_each() {
    let meter = meter_with(vec![record(None, None, None), record(None, None, None)]);
    let report = measured_report(
        "a",
        &Placement::Host,
        &meter.totals(10 * MIB, 64 * MIB),
        None,
        &plan_for("a", MemoryDomain::Host, 20 * MIB),
    );
    assert_eq!(
        bytes_of(&report, &MemoryDomain::Host, Class::ModelSession),
        Some(20 * MIB)
    );
}

#[test]
fn sessions_without_arena_statistics_are_charged_the_fallback_workspace() {
    // CoreML registers an arena-less CPU provider: activations of the CPU
    // fallback nodes cannot be measured, so each such session keeps the
    // planned workspace instead of reporting a false zero.
    let meter = meter_with(vec![
        record(Some(60 * MIB), None, None),
        record(Some(60 * MIB), Some((MIB, 5 * MIB)), None),
    ]);
    let totals = meter.totals(10 * MIB, 64 * MIB);
    assert_eq!(totals.host_arena_sessions, 1);
    let report = measured_report(
        "a",
        &Placement::Host,
        &totals,
        None,
        &plan_for("a", MemoryDomain::Host, 10 * MIB),
    );
    assert_eq!(
        bytes_of(&report, &MemoryDomain::Host, Class::TransientWorkspace),
        Some(4 * MIB + 64 * MIB),
        "one measured growth plus one fallback"
    );
}

#[test]
fn before_any_run_the_fallback_workspace_is_charged_once_for_the_backend() {
    let mut a = record(Some(10 * MIB), Some((MIB, MIB)), None);
    let mut b = record(Some(10 * MIB), Some((MIB, MIB)), None);
    a.runs = 0;
    b.runs = 0;
    let meter = meter_with(vec![a, b]);
    let totals = meter.totals(MIB, 64 * MIB);
    assert_eq!(totals.sessions, 2);
    assert_eq!(
        totals.host_workspace,
        64 * MIB,
        "once, not once per prewarmed session"
    );
    assert_eq!(totals.host_arena_growth, 0);
}

#[test]
fn once_a_session_has_run_idle_sessions_report_their_measured_growth() {
    let mut idle = record(Some(10 * MIB), Some((MIB, MIB)), None);
    idle.runs = 0;
    let ran = record(Some(10 * MIB), Some((MIB, 15 * MIB)), None);
    let meter = meter_with(vec![idle, ran]);
    assert_eq!(meter.totals(MIB, 64 * MIB).host_workspace, 14 * MIB);
}

#[test]
fn an_arenaless_session_reports_its_clean_first_run_delta_as_workspace() {
    let mut clean = record(Some(60 * MIB), None, None);
    clean.first_run_rss_delta = Some(5 * MIB);
    let meter = meter_with(vec![clean]);
    let totals = meter.totals(10 * MIB, 64 * MIB);
    assert_eq!(totals.host_workspace, 5 * MIB);
}

#[test]
fn no_sessions_means_the_plan_is_all_there_is() {
    let plan = plan_for("a", MemoryDomain::Host, 5 * MIB);
    let report = measured_report("a", &Placement::Host, &MeterTotals::default(), None, &plan);
    assert_eq!(report, plan);
}

#[test]
fn unattributed_placement_never_lands_in_host_or_a_device() {
    let meter = meter_with(vec![record(Some(10 * MIB), Some((MIB, 2 * MIB)), None)]);
    let report = measured_report(
        "a",
        &Placement::Unattributed,
        &meter.totals(MIB, 64 * MIB),
        None,
        &plan_for("a", unattributed_domain(), MIB),
    );
    assert!(report
        .allocations
        .iter()
        .all(|a| a.domain == unattributed_domain()));
    assert_eq!(
        bytes_of(&report, &unattributed_domain(), Class::ModelSession),
        Some(10 * MIB)
    );
}

#[test]
fn cuda_without_the_pool_uses_device_arena_statistics() {
    let device = MemoryDomain::Cuda { device_id: 1 };
    let meter = meter_with(vec![record(
        Some(500 * MIB),
        Some((2 * MIB, 5 * MIB)),
        Some((120 * MIB, 150 * MIB)),
    )]);
    let placement = Placement::Cuda {
        device_id: 1,
        pooled: false,
    };
    let report = measured_report(
        "a",
        &placement,
        &meter.totals(100 * MIB, 64 * MIB),
        None,
        &plan_for("a", device.clone(), 100 * MIB),
    );
    assert_eq!(
        bytes_of(&report, &device, Class::PersistentWeights),
        Some(120 * MIB)
    );
    // Measured growth (30 MiB) is below the 64 MiB plan: floored.
    assert_eq!(
        bytes_of(&report, &device, Class::TransientWorkspace),
        Some(64 * MIB)
    );
    // Host side: the 500 MiB creation delta is CUDA library mapping noise
    // and is not used for CUDA; the CPU arena growth is.
    assert_eq!(
        bytes_of(&report, &MemoryDomain::Host, Class::TransientWorkspace),
        Some(3 * MIB)
    );
    assert!(report
        .allocations
        .iter()
        .filter(|a| a.domain == device)
        .all(|a| a.source == MemoryAllocationSource::BackendManaged));
}

#[test]
fn cuda_with_the_pool_reports_pool_owner_usage_as_runtime_managed() {
    let device = MemoryDomain::Cuda { device_id: 0 };
    let meter = meter_with(vec![record(None, Some((MIB, MIB)), None)]);
    let placement = Placement::Cuda {
        device_id: 0,
        pooled: true,
    };
    let pool = PoolUsage {
        weights: 90 * MIB,
        workspace: 12 * MIB,
    };
    let report = measured_report(
        "a",
        &placement,
        &meter.totals(100 * MIB, 64 * MIB),
        Some(pool),
        &plan_for("a", device.clone(), 100 * MIB),
    );
    // Pool usage below the plan (90 < 100, 12 < 64) is floored at the plan
    // until a GPU run shows the pool owner sees every allocation.
    assert_eq!(
        bytes_of(&report, &device, Class::PersistentWeights),
        Some(100 * MIB)
    );
    assert_eq!(
        bytes_of(&report, &device, Class::TransientWorkspace),
        Some(64 * MIB)
    );
    assert!(report
        .allocations
        .iter()
        .filter(|a| a.domain == device)
        .all(|a| a.source == MemoryAllocationSource::RuntimeManaged));
}

#[test]
fn cuda_measurements_above_the_plan_are_reported_as_measured() {
    let device = MemoryDomain::Cuda { device_id: 0 };
    let meter = meter_with(vec![record(
        None,
        Some((MIB, MIB)),
        Some((120 * MIB, 220 * MIB)),
    )]);
    for (pooled, pool) in [
        (
            true,
            Some(PoolUsage {
                weights: 130 * MIB,
                workspace: 70 * MIB,
            }),
        ),
        (false, None),
    ] {
        let placement = Placement::Cuda {
            device_id: 0,
            pooled,
        };
        let report = measured_report(
            "a",
            &placement,
            &meter.totals(100 * MIB, 64 * MIB),
            pool,
            &plan_for("a", device.clone(), 100 * MIB),
        );
        let (weights, workspace) = if pooled {
            (130 * MIB, 70 * MIB)
        } else {
            (120 * MIB, 100 * MIB)
        };
        assert_eq!(
            bytes_of(&report, &device, Class::PersistentWeights),
            Some(weights),
            "pooled={pooled}"
        );
        assert_eq!(
            bytes_of(&report, &device, Class::TransientWorkspace),
            Some(workspace),
            "pooled={pooled}"
        );
    }
}

#[test]
fn host_placements_report_a_zero_weights_row_so_provider_estimates_migrate() {
    let meter = meter_with(vec![record(Some(10 * MIB), Some((MIB, 2 * MIB)), None)]);
    for (placement, domain) in [
        (Placement::Host, MemoryDomain::Host),
        (Placement::Unattributed, unattributed_domain()),
    ] {
        let report = measured_report(
            "a",
            &placement,
            &meter.totals(MIB, 64 * MIB),
            None,
            &plan_for("a", domain.clone(), MIB),
        );
        assert_eq!(
            bytes_of(&report, &domain, Class::PersistentWeights),
            Some(0),
            "{placement:?}"
        );
    }
}

#[test]
fn cuda_without_any_device_measurement_keeps_the_planned_device_rows() {
    let device = MemoryDomain::Cuda { device_id: 0 };
    let meter = meter_with(vec![record(None, Some((MIB, MIB)), None)]);
    for pooled in [false, true] {
        let placement = Placement::Cuda {
            device_id: 0,
            pooled,
        };
        let plan = plan_for("a", device.clone(), 100 * MIB);
        let report = measured_report(
            "a",
            &placement,
            &meter.totals(100 * MIB, 64 * MIB),
            None,
            &plan,
        );
        assert_eq!(
            bytes_of(&report, &device, Class::PersistentWeights),
            Some(100 * MIB),
            "pooled={pooled}"
        );
        assert_eq!(
            bytes_of(&report, &device, Class::TransientWorkspace),
            Some(64 * MIB),
            "pooled={pooled}"
        );
    }
}

#[test]
fn unmeasurable_providers_keep_planned_device_rows_and_measure_the_host_side() {
    let provider = MemoryDomain::Provider {
        provider: "directml".into(),
        device_id: Some(0),
    };
    let meter = meter_with(vec![record(Some(7 * MIB), Some((MIB, 3 * MIB)), None)]);
    let placement = Placement::Provider {
        name: "directml".into(),
        device_id: 0,
    };
    let plan = plan_for("a", provider.clone(), 40 * MIB);
    let report = measured_report(
        "a",
        &placement,
        &meter.totals(40 * MIB, 64 * MIB),
        None,
        &plan,
    );
    assert_eq!(
        bytes_of(&report, &provider, Class::PersistentWeights),
        Some(40 * MIB)
    );
    assert_eq!(
        bytes_of(&report, &MemoryDomain::Host, Class::ModelSession),
        Some(7 * MIB)
    );
}

fn pairs(items: &[(&str, &str)]) -> Vec<(String, String)> {
    items
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect()
}

#[test]
fn parses_documented_keys() {
    let stats = AllocatorStats::from_pairs(&pairs(&[
        ("Limit", "-1"),
        ("InUse", "1024"),
        ("TotalAllocated", "4096"),
        ("MaxInUse", "2048"),
        ("NumAllocs", "7"),
        ("NumReserves", "3"),
        ("NumArenaExtensions", "2"),
    ]))
    .expect("stats");
    assert_eq!(stats.in_use, 1024);
    assert_eq!(stats.total_allocated, 4096);
    assert_eq!(stats.max_in_use, 2048);
    assert_eq!(stats.num_allocs, 7);
    assert_eq!(stats.num_reserves, 3);
    assert_eq!(stats.num_arena_extensions, 2);
}

#[test]
fn empty_or_unrecognised_stats_are_not_measurements() {
    assert_eq!(AllocatorStats::from_pairs(&[]), None);
    assert_eq!(
        AllocatorStats::from_pairs(&pairs(&[("InUse", "5")])),
        None,
        "without TotalAllocated the set is not an arena report"
    );
}

#[test]
fn negative_and_garbage_values_do_not_wrap() {
    let stats = AllocatorStats::from_pairs(&pairs(&[
        ("TotalAllocated", "100"),
        ("InUse", "-5"),
        ("MaxInUse", "not-a-number"),
    ]))
    .expect("stats");
    assert_eq!(stats.in_use, 0);
    assert_eq!(stats.max_in_use, 0);
}

#[test]
fn allocator_v23_extends_the_ort_sys_prefix_by_one_pointer() {
    assert_eq!(
        std::mem::size_of::<AllocatorV23>(),
        std::mem::size_of::<ort_sys::OrtAllocator>() + std::mem::size_of::<usize>()
    );
}

#[test]
fn resident_size_is_readable_on_supported_hosts() {
    if cfg!(any(target_os = "macos", target_os = "linux")) {
        assert!(process_resident_bytes().expect("rss") > 1024 * 1024);
    }
}

/// Manual probe: `KAPSL_PROBE_MODEL=<onnx> KAPSL_PROBE_SHAPE=1,3,224,224
/// [KAPSL_PROBE_PROVIDER=cpu|coreml] cargo test -p kapsl-backends
/// memory_measure::tests::probe -- --ignored --nocapture`
#[test]
#[ignore]
fn probe() {
    use ort::execution_providers::{CoreMLExecutionProvider, ExecutionProvider as _};
    let model = std::env::var("KAPSL_PROBE_MODEL").expect("KAPSL_PROBE_MODEL");
    let shape: Vec<usize> = std::env::var("KAPSL_PROBE_SHAPE")
        .expect("KAPSL_PROBE_SHAPE")
        .split(',')
        .map(|d| d.parse().unwrap())
        .collect();
    let provider = std::env::var("KAPSL_PROBE_PROVIDER").unwrap_or_else(|_| "cpu".into());
    let rss0 = process_resident_bytes().unwrap();
    let mut builder = Session::builder().unwrap();
    if provider == "coreml" {
        assert!(CoreMLExecutionProvider::default().is_available().unwrap());
        builder = builder
            .with_execution_providers([CoreMLExecutionProvider::default().build()])
            .unwrap();
    }
    let mut session = builder.commit_from_file(&model).unwrap();
    let rss1 = process_resident_bytes().unwrap();
    let show = |label: &str, session: &Session| {
        let cpu = session_allocator_stats(session, AllocationDevice::CPU, 0);
        println!(
            "PROBE {label}: rss={} cpu_arena={cpu:?}",
            process_resident_bytes().unwrap()
        );
    };
    println!(
        "PROBE file={} rss_delta_load={}",
        std::fs::metadata(&model).unwrap().len(),
        rss1 - rss0
    );
    show("after-load", &session);
    let len: usize = shape.iter().product();
    let input = ort::value::Tensor::from_array((shape.clone(), vec![0.5f32; len])).unwrap();
    let name = session.inputs()[0].name().to_string();
    for i in 0..3 {
        let _ = session.run(ort::inputs![name.as_str() => &input]).unwrap();
        show(&format!("after-run-{i}"), &session);
    }
}

#[test]
fn arena_log_line_format_is_stable() {
    let meter = MemoryMeter::new(MeterConfig {
        device_arena: None,
        use_creation_rss: true,
    })
    .with_label(Some((3, 1)), "cuda", 0);
    let stats = AllocatorStats {
        in_use: 10,
        total_allocated: 20,
        max_in_use: 15,
        num_allocs: 4,
        ..AllocatorStats::default()
    };
    assert_eq!(
        format_arena_line(&meter.label, "load", 2, "cpu", Some(&stats)),
        "[onnx-mem] v=1 kind=arena stage=load model=3 replica=1 provider=cuda device=0 \
             session=2 arena=cpu in_use=10 total_allocated=20 max_in_use=15 num_allocs=4"
    );
    assert_eq!(
        format_arena_line(&meter.label, "warmup", 0, "device", None),
        "[onnx-mem] v=1 kind=arena stage=warmup model=3 replica=1 provider=cuda device=0 \
             session=0 arena=device in_use=na total_allocated=na max_in_use=na num_allocs=na"
    );
}

#[test]
fn pool_log_line_format_is_stable_and_unowned_backends_use_dashes() {
    let meter = MemoryMeter::new(MeterConfig {
        device_arena: None,
        use_creation_rss: true,
    })
    .with_label(None, "cpu", 0);
    assert_eq!(
        format_pool_line(
            &meter.label,
            "warmup",
            Some(PoolUsage {
                weights: 7,
                workspace: 9
            })
        ),
        "[onnx-mem] v=1 kind=pool stage=warmup model=- replica=- provider=cpu device=0 \
             weights=7 workspace=9"
    );
    assert!(format_pool_line(&meter.label, "load", None).ends_with("weights=na workspace=na"));
}
