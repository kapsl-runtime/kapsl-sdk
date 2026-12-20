//! The label that says which backend a device-pool allocation is made for.
//!
//! The device pool itself needs the `cuda` feature and exports the label as
//! `gpu_arena::PoolBackend`.

use std::collections::HashSet;
use std::fmt;
use std::sync::{PoisonError, RwLock};

/// The names [`PoolBackend::named`] was asked for, each kept once for the life
/// of the process.
static KEPT_NAMES: RwLock<Option<HashSet<&'static str>>> = RwLock::new(None);

/// The backend a device-pool allocation is made for.
///
/// The pool does not know which backends exist. This is a label: two labels
/// are equal when their names are, and reports show the name. Kapsl uses the
/// id of the backend pack that serves the model.
///
/// A label is a `Copy` handle to its name. A name that is known when the
/// program is built makes a label with [`Self::from_static`], also in a
/// `const`. A name read at run time, such as an id from a manifest, makes one
/// with [`Self::named`], which keeps the name for the life of the process:
/// use it for a small set of names, not for arbitrary strings.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct PoolBackend(&'static str);

impl PoolBackend {
    /// The label called `name`.
    pub const fn from_static(name: &'static str) -> Self {
        Self(name)
    }

    /// The label called `name`, for a name read at run time. The same name
    /// always gives an equal label, and is kept only once.
    pub fn named(name: &str) -> Self {
        let kept = |names: &Option<HashSet<&'static str>>| {
            names.as_ref().and_then(|names| names.get(name).copied())
        };
        if let Some(name) = kept(&KEPT_NAMES.read().unwrap_or_else(PoisonError::into_inner)) {
            return Self(name);
        }
        let mut names = KEPT_NAMES.write().unwrap_or_else(PoisonError::into_inner);
        // Another thread may have kept the name between the two locks.
        if let Some(name) = kept(&names) {
            return Self(name);
        }
        let name: &'static str = Box::leak(name.to_owned().into_boxed_str());
        names.get_or_insert_with(HashSet::new).insert(name);
        Self(name)
    }

    /// The name of the label.
    pub const fn name(self) -> &'static str {
        self.0
    }
}

/// A label shows itself as its name in quotes, so that an owner in a message
/// reads `backend: "gguf"`.
impl fmt::Debug for PoolBackend {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.0, formatter)
    }
}

impl fmt::Display for PoolBackend {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::PoolBackend;
    use std::collections::HashSet;

    /// A label can be a constant.
    const FIXED: PoolBackend = PoolBackend::from_static("label-test.fixed");

    #[test]
    fn labels_are_equal_when_their_names_are() {
        let first = PoolBackend::named("label-test.same");
        assert_eq!(first, PoolBackend::named("label-test.same"));
        assert_eq!(first.name(), "label-test.same");
        // However the label was made.
        assert_eq!(first, PoolBackend::from_static("label-test.same"));
        assert_eq!(FIXED, PoolBackend::named("label-test.fixed"));
        // The name is taken as it is written.
        assert_ne!(first, PoolBackend::named("label-test.Same"));
        assert_ne!(first, PoolBackend::named("label-test.same "));
    }

    #[test]
    fn a_name_read_at_run_time_is_kept_once() {
        let name = String::from("label-test.kept");
        let first = PoolBackend::named(&name);
        let second = PoolBackend::named(&name);
        assert!(std::ptr::eq(first.name(), second.name()));
    }

    #[test]
    fn labels_with_different_names_differ_and_can_key_a_set() {
        let names = ["label-test.a", "label-test.b", "label-test.c"];
        let labels: HashSet<PoolBackend> = names
            .iter()
            .map(|name| PoolBackend::named(name))
            .chain(names.map(PoolBackend::from_static))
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
        assert_eq!(format!("{label:?}"), "\"label-test.shown\"");
    }

    #[test]
    fn threads_that_ask_for_one_name_get_equal_labels() {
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
        assert!(labels
            .iter()
            .all(|label| std::ptr::eq(label.name(), labels[0].name())));
    }
}
