//! The label that says which backend a device-pool allocation is made for.
//!
//! The device pool itself needs the `cuda` feature and exports the label as
//! `gpu_arena::PoolBackend`.

use std::fmt;
use std::sync::{PoisonError, RwLock};

/// The names of the labels handed out so far. A label is its index here.
static NAMES: RwLock<Vec<&'static str>> = RwLock::new(Vec::new());

/// The backend a device-pool allocation is made for.
///
/// The pool does not know which backends exist. This is a label: two labels
/// are equal when their names are, and reports show the name. Kapsl uses the
/// id of the backend pack that serves the model.
///
/// A label is a small `Copy` handle to a name that is kept for the life of
/// the process. Use it for a small set of names, such as backend ids, and
/// not for arbitrary strings. [`Self::named`] takes a lock, so keep the label
/// where allocations are made often.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct PoolBackend(u32);

impl PoolBackend {
    /// The label called `name`. The same name always gives the same label.
    pub fn named(name: &str) -> Self {
        let find = |names: &[&'static str]| names.iter().position(|known| *known == name);
        let known = find(&NAMES.read().unwrap_or_else(PoisonError::into_inner));
        let index = known.unwrap_or_else(|| {
            let mut names = NAMES.write().unwrap_or_else(PoisonError::into_inner);
            // Another thread may have added the name between the two locks.
            find(&names).unwrap_or_else(|| {
                names.push(Box::leak(name.to_owned().into_boxed_str()));
                names.len() - 1
            })
        });
        Self(u32::try_from(index).expect("fewer than 2^32 pool backend labels"))
    }

    /// The name the label was made with.
    pub fn name(self) -> &'static str {
        NAMES.read().unwrap_or_else(PoisonError::into_inner)[self.0 as usize]
    }
}

impl fmt::Debug for PoolBackend {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("PoolBackend")
            .field(&self.name())
            .finish()
    }
}

impl fmt::Display for PoolBackend {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::PoolBackend;
    use std::collections::HashSet;

    #[test]
    fn a_name_always_gives_the_same_label() {
        let first = PoolBackend::named("label-test.same");
        assert_eq!(first, PoolBackend::named("label-test.same"));
        assert_eq!(first.name(), "label-test.same");
        // The name is kept as it is written.
        assert_ne!(first, PoolBackend::named("label-test.Same"));
        assert_ne!(first, PoolBackend::named("label-test.same "));
    }

    #[test]
    fn labels_with_different_names_differ_and_can_key_a_set() {
        let names = ["label-test.a", "label-test.b", "label-test.c"];
        let labels: HashSet<PoolBackend> = names
            .iter()
            .chain(&names)
            .map(|name| PoolBackend::named(name))
            .collect();
        assert_eq!(labels.len(), names.len());
        let mut found: Vec<&str> = labels.iter().map(|label| label.name()).collect();
        found.sort_unstable();
        assert_eq!(found, names);
    }

    #[test]
    fn a_label_shows_its_name() {
        let label = PoolBackend::named("label-test.shown");
        assert_eq!(label.to_string(), "label-test.shown");
        assert_eq!(format!("{label:?}"), "PoolBackend(\"label-test.shown\")");
    }

    #[test]
    fn threads_that_ask_for_one_name_get_one_label() {
        let labels: Vec<PoolBackend> = std::thread::scope(|scope| {
            let threads: Vec<_> = (0..8)
                .map(|_| scope.spawn(|| PoolBackend::named("label-test.raced")))
                .collect();
            threads
                .into_iter()
                .map(|thread| thread.join().unwrap())
                .collect()
        });
        assert!(labels.iter().all(|label| *label == labels[0]));
        assert_eq!(labels[0].name(), "label-test.raced");
    }
}
