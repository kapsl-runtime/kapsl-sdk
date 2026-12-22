use super::*;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

const BASE: u64 = 4096;
const GRANULE: usize = 64;

#[derive(Default)]
struct State {
    calls: Vec<&'static str>,
    failures: VecDeque<(&'static str, usize)>,
    /// Imported handles not yet released.
    handles: BTreeSet<u64>,
    /// Mapped ranges: address to length.
    mappings: BTreeMap<u64, usize>,
    /// Mapped ranges this process may read and write.
    accessible: BTreeSet<u64>,
    next_handle: u64,
    reserved: bool,
}

impl State {
    fn step(&mut self, operation: &'static str) -> Result<(), GpuRegionError> {
        self.calls.push(operation);
        if let Some((expected, skip)) = self.failures.front_mut() {
            if *expected == operation {
                if *skip == 0 {
                    self.failures.pop_front();
                    return Err(GpuRegionError::Driver {
                        operation,
                        message: "injected failure".into(),
                    });
                }
                *skip -= 1;
            }
        }
        Ok(())
    }
}

#[derive(Clone, Default)]
struct Driver(Arc<Mutex<State>>);

impl Driver {
    /// Fail `operation` after `skip` successful calls of it.
    fn fail(&self, operation: &'static str, skip: usize) {
        self.0.lock().unwrap().failures.push_back((operation, skip));
    }

    fn mapped(&self) -> Vec<(u64, usize)> {
        let state = self.0.lock().unwrap();
        state
            .mappings
            .iter()
            .map(|(pointer, bytes)| (*pointer - BASE, *bytes))
            .collect()
    }

    fn count(&self, operation: &'static str) -> usize {
        let state = self.0.lock().unwrap();
        state
            .calls
            .iter()
            .filter(|call| **call == operation)
            .count()
    }

    fn open_handles(&self) -> usize {
        self.0.lock().unwrap().handles.len()
    }
}

impl ImportDriver for Driver {
    fn bind(&self) -> Result<(), GpuRegionError> {
        self.0.lock().unwrap().step("bind")
    }
    fn granularity(&self) -> Result<usize, GpuRegionError> {
        Ok(GRANULE)
    }
    fn reserve(&self, _: usize, alignment: usize) -> Result<u64, GpuRegionError> {
        let mut state = self.0.lock().unwrap();
        state.step("reserve")?;
        assert_eq!(alignment, GRANULE);
        assert!(!state.reserved);
        state.reserved = true;
        Ok(BASE)
    }
    fn import(&self, descriptor: RawFd) -> Result<u64, GpuRegionError> {
        let mut state = self.0.lock().unwrap();
        state.step("import")?;
        assert!(descriptor >= 0);
        state.next_handle += 1;
        let handle = state.next_handle;
        state.handles.insert(handle);
        Ok(handle)
    }
    fn map(&self, pointer: u64, bytes: usize, handle: u64) -> Result<(), GpuRegionError> {
        let mut state = self.0.lock().unwrap();
        state.step("map")?;
        assert!(state.handles.contains(&handle));
        assert!(state.mappings.insert(pointer, bytes).is_none());
        Ok(())
    }
    fn allow_access(&self, pointer: u64, bytes: usize) -> Result<(), GpuRegionError> {
        let mut state = self.0.lock().unwrap();
        state.step("allow_access")?;
        assert_eq!(state.mappings.get(&pointer), Some(&bytes));
        state.accessible.insert(pointer);
        Ok(())
    }
    fn synchronize(&self) -> Result<(), GpuRegionError> {
        self.0.lock().unwrap().step("synchronize")
    }
    fn unmap(&self, pointer: u64, bytes: usize) -> Result<(), GpuRegionError> {
        let mut state = self.0.lock().unwrap();
        state.step("unmap")?;
        assert_eq!(
            state.mappings.remove(&pointer),
            Some(bytes),
            "must not unmap twice"
        );
        state.accessible.remove(&pointer);
        Ok(())
    }
    fn release_handle(&self, handle: u64) -> Result<(), GpuRegionError> {
        let mut state = self.0.lock().unwrap();
        state.step("release_handle")?;
        assert!(state.handles.remove(&handle), "must not release twice");
        Ok(())
    }
    fn free_address(&self, pointer: u64, _: usize) -> Result<(), GpuRegionError> {
        let mut state = self.0.lock().unwrap();
        state.step("free_address")?;
        assert_eq!(pointer, BASE);
        assert!(state.mappings.is_empty());
        assert!(state.reserved);
        state.reserved = false;
        Ok(())
    }
    fn retain_context_on_leak(&self) {
        self.0.lock().unwrap().calls.push("retain_context");
    }
}

fn import() -> (VmmImport<Driver>, Driver) {
    let driver = Driver::default();
    (VmmImport::reserve(driver.clone(), 512).unwrap(), driver)
}

/// Any open descriptor stands for an exported segment.
fn exported() -> std::fs::File {
    std::fs::File::open("/dev/null").unwrap()
}

fn map(range: &VmmImport<Driver>, offset: usize, length: usize) -> Result<(), GpuRegionError> {
    range.map_segment(exported().as_raw_fd(), offset, length)
}

fn segments(range: &VmmImport<Driver>) -> Vec<(usize, usize)> {
    let state = range.state.lock().unwrap();
    state
        .segments
        .iter()
        .map(|segment| (segment.offset_bytes, segment.length_bytes))
        .collect()
}

#[test]
fn the_range_needs_whole_granules() {
    for bytes in [0, 100] {
        assert!(matches!(
            VmmImport::reserve(Driver::default(), bytes),
            Err(GpuRegionError::InvalidRequest(_))
        ));
    }
}

#[test]
fn segments_map_in_order_and_their_handles_go_once_mapped() {
    let (range, driver) = import();
    assert_eq!(range.pointer().unwrap(), BASE);
    map(&range, 0, 64).unwrap();
    map(&range, 64, 128).unwrap();
    assert_eq!(segments(&range), [(0, 64), (64, 128)]);
    assert_eq!(driver.mapped(), [(0, 64), (64, 128)]);
    assert_eq!(driver.0.lock().unwrap().accessible.len(), 2);
    // The mappings keep the owner's allocations alive.
    assert_eq!(driver.open_handles(), 0);
}

#[test]
fn a_segment_has_to_extend_the_mapped_prefix_in_whole_granules() {
    let (range, driver) = import();
    map(&range, 0, 64).unwrap();
    let calls = driver.0.lock().unwrap().calls.len();
    // A gap, an overlap, an empty or partial granule, and past the range.
    for (offset, length) in [(128, 64), (0, 64), (64, 0), (64, 100), (64, 512)] {
        assert!(matches!(
            map(&range, offset, length),
            Err(GpuRegionError::InvalidRequest(_))
        ));
    }
    assert_eq!(driver.0.lock().unwrap().calls.len(), calls);
    assert_eq!(segments(&range), [(0, 64)]);
}

#[test]
fn a_segment_that_cannot_be_mapped_leaves_nothing_behind() {
    let (range, driver) = import();
    driver.fail("import", 0);
    assert!(map(&range, 0, 64).is_err());
    driver.fail("map", 0);
    assert!(matches!(
        map(&range, 0, 64),
        Err(GpuRegionError::Driver {
            operation: "map",
            ..
        })
    ));
    assert_eq!(driver.open_handles(), 0);
    assert!(driver.mapped().is_empty());
    assert!(segments(&range).is_empty());
    // The same offset maps afterwards.
    map(&range, 0, 64).unwrap();
}

#[test]
fn a_segment_without_access_is_unmapped_again() {
    let (range, driver) = import();
    driver.fail("allow_access", 0);
    assert!(matches!(
        map(&range, 0, 64),
        Err(GpuRegionError::Driver {
            operation: "allow_access",
            ..
        })
    ));
    assert_eq!(driver.open_handles(), 0);
    assert!(driver.mapped().is_empty());
    assert!(segments(&range).is_empty());
    map(&range, 0, 64).unwrap();
}

#[test]
fn a_mapping_that_cannot_be_undone_blocks_the_range_until_it_is_unmapped() {
    let (range, driver) = import();
    map(&range, 0, 64).unwrap();
    driver.fail("allow_access", 0);
    driver.fail("unmap", 0);
    assert!(matches!(
        map(&range, 64, 64),
        Err(GpuRegionError::Rollback { .. })
    ));
    // The segment is still mapped, so it stays on record.
    assert_eq!(segments(&range), [(0, 64), (64, 64)]);
    assert_eq!(driver.mapped(), [(0, 64), (64, 64)]);
    assert!(matches!(
        map(&range, 128, 64),
        Err(GpuRegionError::NotReady)
    ));
    // Only its own boundary clears it.
    assert!(matches!(
        range.unmap_tail(0),
        Err(GpuRegionError::InvalidRequest(_))
    ));
    range.unmap_tail(64).unwrap();
    assert_eq!(segments(&range), [(0, 64)]);
    map(&range, 64, 64).unwrap();
}

#[test]
fn a_tail_is_unmapped_whole_segments_at_a_time() {
    let (range, driver) = import();
    map(&range, 0, 64).unwrap();
    map(&range, 64, 64).unwrap();
    map(&range, 128, 128).unwrap();
    // Not the end of a segment.
    assert!(matches!(
        range.unmap_tail(192),
        Err(GpuRegionError::InvalidRequest(_))
    ));
    assert_eq!(driver.count("unmap"), 0);
    range.unmap_tail(64).unwrap();
    assert_eq!(driver.mapped(), [(0, 64)]);
    // The device finishes its work before anything is unmapped.
    let calls = driver.0.lock().unwrap().calls.clone();
    let synchronized = calls.iter().position(|call| *call == "synchronize");
    let unmapped = calls.iter().position(|call| *call == "unmap");
    assert!(synchronized.is_some() && synchronized < unmapped);
    // The freed offsets map again.
    map(&range, 64, 64).unwrap();
    assert_eq!(segments(&range), [(0, 64), (64, 64)]);
}

#[test]
fn a_failed_unmap_is_retried_at_its_boundary_without_unmapping_twice() {
    let (range, driver) = import();
    map(&range, 0, 64).unwrap();
    map(&range, 64, 64).unwrap();
    map(&range, 128, 64).unwrap();
    driver.fail("unmap", 1); // unmap the last segment, then fail the next
    assert!(range.unmap_tail(64).is_err());
    assert_eq!(segments(&range), [(0, 64), (64, 64)]);
    assert!(matches!(
        map(&range, 128, 64),
        Err(GpuRegionError::NotReady)
    ));
    assert!(range.unmap_tail(0).is_err()); // retry the same boundary
    range.unmap_tail(64).unwrap();
    assert_eq!(driver.mapped(), [(0, 64)]);
    assert_eq!(driver.count("unmap"), 3);
}

#[test]
fn release_unmaps_everything_and_gives_the_addresses_back() {
    let (range, driver) = import();
    map(&range, 0, 64).unwrap();
    map(&range, 64, 64).unwrap();
    range.release().unwrap();
    assert!(driver.mapped().is_empty());
    assert!(!driver.0.lock().unwrap().reserved);
    // A second release does nothing.
    let calls = driver.0.lock().unwrap().calls.clone();
    range.release().unwrap();
    assert_eq!(driver.0.lock().unwrap().calls, calls);
    assert!(matches!(range.pointer(), Err(GpuRegionError::Released)));
    assert!(matches!(map(&range, 0, 64), Err(GpuRegionError::Released)));
    assert!(matches!(range.unmap_tail(0), Err(GpuRegionError::Released)));
}

#[test]
fn a_failed_release_can_be_finished_later() {
    let (range, driver) = import();
    map(&range, 0, 64).unwrap();
    driver.fail("free_address", 0);
    assert!(range.release().is_err());
    assert!(driver.mapped().is_empty());
    assert!(driver.0.lock().unwrap().reserved);
    // Nothing maps into a range that is on its way out.
    assert!(matches!(map(&range, 0, 64), Err(GpuRegionError::NotReady)));
    range.release().unwrap();
    assert!(!driver.0.lock().unwrap().reserved);
    assert_eq!(driver.count("unmap"), 1);
}

#[test]
fn dropping_the_range_unmaps_it() {
    let (range, driver) = import();
    map(&range, 0, 64).unwrap();
    drop(range);
    let state = driver.0.lock().unwrap();
    assert!(state.mappings.is_empty());
    assert!(!state.reserved);
    assert!(!state.calls.contains(&"retain_context"));
}

#[test]
fn a_range_that_cannot_be_unmapped_keeps_its_context() {
    let (range, driver) = import();
    map(&range, 0, 64).unwrap();
    driver.fail("unmap", 0);
    drop(range);
    let state = driver.0.lock().unwrap();
    assert_eq!(state.mappings.len(), 1);
    assert!(state.reserved);
    assert!(state.calls.contains(&"retain_context"));
}
