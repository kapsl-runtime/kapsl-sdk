use crate::global_scheduler::{
    EngineHandle, EngineHealth, GlobalKvScheduler, PreemptionRequest, PreemptionResult,
    MAX_PREEMPTIONS_DONATED_PER_ROUND,
};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

fn make_scheduler(total: usize, engines: &[(u32, u32, bool)]) -> GlobalKvScheduler {
    let mut sched = GlobalKvScheduler::new(total);
    for &(id, weight, active) in engines {
        sched.register(EngineHandle {
            engine_id: id,
            share_weight: weight,
            guaranteed_min_tokens: 0,
            max_tokens: None,
        });
        sched.set_active(id, active);
    }
    sched
}

#[test]
fn equal_weights_split_evenly() {
    let sched = make_scheduler(1000, &[(0, 1, true), (1, 1, true)]);
    let budgets = sched.allocate_budgets();
    assert_eq!(budgets.len(), 2);
    let total: usize = budgets.iter().map(|b| b.max_tokens).sum();
    assert_eq!(total, 1000);
    // Each engine should get approximately half.
    for b in &budgets {
        assert!(b.max_tokens >= 490 && b.max_tokens <= 510, "{b:?}");
    }
}

#[test]
fn weighted_distribution() {
    // Engine 0 weight 1, engine 1 weight 3 → 25% / 75%.
    let sched = make_scheduler(1000, &[(0, 1, true), (1, 3, true)]);
    let budgets = sched.allocate_budgets();
    let b0 = budgets
        .iter()
        .find(|b| b.engine_id == 0)
        .unwrap()
        .max_tokens;
    let b1 = budgets
        .iter()
        .find(|b| b.engine_id == 1)
        .unwrap()
        .max_tokens;
    // Allow ±1 for integer rounding.
    assert!((249..=251).contains(&b0), "b0={b0}");
    assert!((749..=751).contains(&b1), "b1={b1}");
    assert_eq!(b0 + b1, 1000);
}

#[test]
fn idle_engine_gets_zero() {
    let sched = make_scheduler(1000, &[(0, 1, true), (1, 1, false)]);
    let budgets = sched.allocate_budgets();
    let b1 = budgets
        .iter()
        .find(|b| b.engine_id == 1)
        .unwrap()
        .max_tokens;
    assert_eq!(b1, 0, "idle engine should get zero budget");
}

#[test]
fn active_engine_absorbs_idle_share() {
    let sched = make_scheduler(1000, &[(0, 1, true), (1, 1, false)]);
    let budgets = sched.allocate_budgets();
    let b0 = budgets
        .iter()
        .find(|b| b.engine_id == 0)
        .unwrap()
        .max_tokens;
    // Active engine should absorb the idle engine's share (all 1000).
    assert_eq!(b0, 1000);
}

#[test]
fn single_engine_cap_respected() {
    let mut sched = GlobalKvScheduler::new(1000).with_max_single_engine_permille(500);
    sched.register(EngineHandle {
        engine_id: 0,
        share_weight: 1,
        guaranteed_min_tokens: 0,
        max_tokens: None,
    });
    sched.set_active(0, true);
    let budgets = sched.allocate_budgets();
    let b0 = budgets[0].max_tokens;
    // Cap is 50% of 1000 = 500.
    assert!(b0 <= 500, "b0={b0} exceeds cap");
}

#[test]
fn deregister_removes_engine() {
    let mut sched = make_scheduler(1000, &[(0, 1, true), (1, 1, true)]);
    sched.deregister(1);
    assert_eq!(sched.engine_count(), 1);
    let budgets = sched.allocate_budgets();
    assert_eq!(budgets.len(), 1);
    assert_eq!(budgets[0].engine_id, 0);
}

#[test]
fn find_preemption_donor_picks_lowest_priority() {
    let mut sched = make_scheduler(1000, &[(0, 1, true), (1, 1, true), (2, 1, true)]);
    let req = PreemptionRequest {
        requesting_engine_id: 0,
        blocks_needed: 10,
        request_priority: 5,
    };
    // Engine 1 runs priority 1, engine 2 runs priority 3; both have enough blocks.
    let priorities: HashMap<u32, u8> = [(1, 1), (2, 3)].into();
    let freeable: HashMap<u32, usize> = [(1, 20), (2, 20)].into();
    let donor = sched.find_preemption_donor(&req, &priorities, &freeable);
    // Engine 1 has lower priority (1 < 3) and both < request_priority (5), so engine 1 wins.
    assert_eq!(donor, Some(1));
}

#[test]
fn no_donor_when_all_higher_priority() {
    let mut sched = make_scheduler(1000, &[(0, 1, true), (1, 1, true)]);
    let req = PreemptionRequest {
        requesting_engine_id: 0,
        blocks_needed: 10,
        request_priority: 1, // lower than what engines are running
    };
    let priorities: HashMap<u32, u8> = [(1, 10)].into(); // engine 1 runs priority 10 > 1
    let freeable: HashMap<u32, usize> = [(1, 20)].into();
    let donor = sched.find_preemption_donor(&req, &priorities, &freeable);
    // Engine 1's priority (10) is NOT < request_priority (1), so no donor.
    assert_eq!(donor, None);
}

#[test]
fn unhealthy_engine_gets_zero_budget_and_share_redistributed() {
    let mut sched = make_scheduler(1000, &[(0, 1, true), (1, 1, true)]);
    sched.set_health(1, EngineHealth::Degraded);
    let budgets = sched.allocate_budgets();
    let b0 = budgets
        .iter()
        .find(|b| b.engine_id == 0)
        .unwrap()
        .max_tokens;
    let b1 = budgets
        .iter()
        .find(|b| b.engine_id == 1)
        .unwrap()
        .max_tokens;
    // Degraded engine gets nothing; healthy engine absorbs its share.
    assert_eq!(b1, 0, "degraded engine should get zero budget");
    assert_eq!(b0, 1000, "healthy engine should absorb the degraded share");
}

#[test]
fn dead_engine_excluded_from_preemption_donor() {
    let mut sched = make_scheduler(1000, &[(0, 1, true), (1, 1, true), (2, 1, true)]);
    sched.set_health(1, EngineHealth::Dead);
    let req = PreemptionRequest {
        requesting_engine_id: 0,
        blocks_needed: 10,
        request_priority: 5,
    };
    // Engine 1 (Dead) has the lowest priority but must be skipped; engine 2 wins.
    let priorities: HashMap<u32, u8> = [(1, 1), (2, 3)].into();
    let freeable: HashMap<u32, usize> = [(1, 20), (2, 20)].into();
    let donor = sched.find_preemption_donor(&req, &priorities, &freeable);
    assert_eq!(donor, Some(2), "dead engine must not be chosen as donor");
}

#[test]
fn reregister_resets_health_to_healthy() {
    let mut sched = make_scheduler(1000, &[(0, 1, true)]);
    sched.set_health(0, EngineHealth::Dead);
    assert_eq!(sched.health_of(0), Some(EngineHealth::Dead));
    sched.register(EngineHandle {
        engine_id: 0,
        share_weight: 1,
        guaranteed_min_tokens: 0,
        max_tokens: None,
    });
    assert_eq!(sched.health_of(0), Some(EngineHealth::Healthy));
}

#[test]
fn health_epoch_bumps_only_on_transition() {
    let mut sched = make_scheduler(1000, &[(0, 1, true)]);
    let e0 = sched.health_epoch();

    // First transition bumps.
    sched.set_health(0, EngineHealth::Degraded);
    let e1 = sched.health_epoch();
    assert_eq!(e1, e0 + 1);

    // Same value again does not bump.
    sched.set_health(0, EngineHealth::Degraded);
    assert_eq!(sched.health_epoch(), e1);

    // A different value bumps.
    sched.set_health(0, EngineHealth::Healthy);
    assert_eq!(sched.health_epoch(), e1 + 1);

    // Unknown engine never bumps.
    sched.set_health(999, EngineHealth::Dead);
    assert_eq!(sched.health_epoch(), e1 + 1);
}

#[test]
fn preemption_cap_limits_donations_per_round() {
    let mut sched = make_scheduler(1000, &[(0, 1, true), (1, 1, true), (2, 1, true)]);
    let req = PreemptionRequest {
        requesting_engine_id: 0,
        blocks_needed: 5,
        request_priority: 10,
    };
    let priorities: HashMap<u32, u8> = [(1, 1), (2, 1)].into();
    let freeable: HashMap<u32, usize> = [(1, 20), (2, 20)].into();

    // Engine 1 should be selected up to MAX_PREEMPTIONS_DONATED_PER_ROUND times.
    for _ in 0..MAX_PREEMPTIONS_DONATED_PER_ROUND {
        let donor = sched.find_preemption_donor(&req, &priorities, &freeable);
        assert!(donor.is_some());
    }
    // After the cap is reached for engine 1, it must not be selected again this round.
    // Engine 2 may be selected instead (also at priority 1), but engine 1 is blocked.
    let donations_1 = sched
        .preemption_donations_this_round
        .get(&1)
        .copied()
        .unwrap_or(0);
    assert_eq!(donations_1, MAX_PREEMPTIONS_DONATED_PER_ROUND);

    // Reset clears the cap for the next round.
    sched.reset_preemption_round();
    assert!(sched.preemption_donations_this_round.is_empty());
}

#[test]
fn routed_preemption_is_executable_deduplicated_and_cap_scoped() {
    let mut sched = make_scheduler(1000, &[(0, 1, true), (1, 1, true)]);
    let requester_cap = Arc::new(AtomicUsize::new(10));
    let donor_cap = Arc::new(AtomicUsize::new(10));
    sched.register_block_cap(0, requester_cap.clone());
    sched.register_block_cap(1, donor_cap.clone());
    assert!(sched.try_reserve_tokens(0, 1));

    sched.report_preemption_state(1, Some(1), 8);
    let request = PreemptionRequest {
        requesting_engine_id: 0,
        blocks_needed: 6,
        request_priority: 9,
    };
    assert_eq!(sched.request_preemption(request.clone()), Some(1));
    // A fast requester loop cannot enqueue the same command repeatedly.
    assert_eq!(sched.request_preemption(request.clone()), Some(1));

    let commands = sched.take_preemption_requests(1);
    assert_eq!(commands.len(), 1);
    assert_eq!(commands[0].blocks_needed, 6);
    assert!(sched.take_preemption_requests(1).is_empty());

    sched.finish_preemption(
        PreemptionResult {
            donor_engine_id: 1,
            blocks_freed: 6,
        },
        0,
    );
    assert_eq!(requester_cap.load(Ordering::Acquire), 16);
    assert_eq!(donor_cap.load(Ordering::Acquire), 4);

    // The loan is returned when the borrower's last admitted request ends.
    sched.complete_tokens(0, 1);
    assert_eq!(requester_cap.load(Ordering::Acquire), 10);
    assert_eq!(donor_cap.load(Ordering::Acquire), 10);
}

#[test]
fn routed_preemption_never_targets_equal_priority_work() {
    let mut sched = make_scheduler(1000, &[(0, 1, true), (1, 1, true)]);
    sched.report_preemption_state(1, Some(5), 20);
    assert_eq!(
        sched.request_preemption(PreemptionRequest {
            requesting_engine_id: 0,
            blocks_needed: 4,
            request_priority: 5,
        }),
        None,
    );
    assert!(sched.take_preemption_requests(1).is_empty());
}

#[test]
fn cancelled_borrower_cannot_leave_a_cap_loan() {
    let mut sched = make_scheduler(1000, &[(0, 1, true), (1, 1, true)]);
    let requester_cap = Arc::new(AtomicUsize::new(10));
    let donor_cap = Arc::new(AtomicUsize::new(10));
    sched.register_block_cap(0, requester_cap.clone());
    sched.register_block_cap(1, donor_cap.clone());
    assert!(sched.try_reserve_tokens(0, 1));
    sched.report_preemption_state(1, Some(1), 8);
    assert_eq!(
        sched.request_preemption(PreemptionRequest {
            requesting_engine_id: 0,
            blocks_needed: 6,
            request_priority: 9,
        }),
        Some(1),
    );
    assert_eq!(sched.take_preemption_requests(1).len(), 1);

    // Cancellation releases the admission guard before the donor reports.
    sched.complete_tokens(0, 1);
    sched.finish_preemption(
        PreemptionResult {
            donor_engine_id: 1,
            blocks_freed: 6,
        },
        0,
    );

    assert_eq!(requester_cap.load(Ordering::Acquire), 10);
    assert_eq!(donor_cap.load(Ordering::Acquire), 10);
    assert!(sched.preemption_loans.is_empty());
}

#[test]
fn cap_loan_is_clamped_to_the_donors_live_cap() {
    let mut sched = make_scheduler(1000, &[(0, 1, true), (1, 1, true)]);
    let requester_cap = Arc::new(AtomicUsize::new(10));
    let donor_cap = Arc::new(AtomicUsize::new(3));
    sched.register_block_cap(0, requester_cap.clone());
    sched.register_block_cap(1, donor_cap.clone());
    assert!(sched.try_reserve_tokens(0, 1));

    sched.finish_preemption(
        PreemptionResult {
            donor_engine_id: 1,
            blocks_freed: 6,
        },
        0,
    );
    assert_eq!(requester_cap.load(Ordering::Acquire), 13);
    assert_eq!(donor_cap.load(Ordering::Acquire), 0);

    sched.complete_tokens(0, 1);
    assert_eq!(requester_cap.load(Ordering::Acquire), 10);
    assert_eq!(donor_cap.load(Ordering::Acquire), 3);
}

#[test]
fn deregistered_requester_is_removed_from_donor_queue() {
    let mut sched = make_scheduler(1000, &[(0, 1, true), (1, 1, true)]);
    sched.report_preemption_state(1, Some(1), 8);
    assert_eq!(
        sched.request_preemption(PreemptionRequest {
            requesting_engine_id: 0,
            blocks_needed: 6,
            request_priority: 9,
        }),
        Some(1),
    );
    sched.deregister(0);
    assert!(sched.take_preemption_requests(1).is_empty());
}
