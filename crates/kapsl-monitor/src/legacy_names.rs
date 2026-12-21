//! The metric names of Kapsl 0.3.2, kept for one more release.
//!
//! Until 0.3.2 some series carried the name of a backend:
//! `kapsl_managed_vllm_*` and `kapsl_onnx_session_pool_*`. They now have
//! names that fit any backend and a `backend` label. Dashboards and alerts
//! were written against the old names, so a [`LegacyNames`] collector exports
//! the same values under them as well. Nothing writes the old series: they are
//! read from the new ones when the registry is gathered.

use prometheus::core::{Collector, Desc};
use prometheus::proto::MetricFamily;
use std::collections::{HashMap, HashSet};

/// The label that names the backend in the new series.
pub(crate) const BACKEND_LABEL: &str = "backend";

/// Exports the series of `sources` again under their 0.3.2 names.
pub(crate) struct LegacyNames {
    sources: Vec<Box<dyn Collector>>,
    /// The start of the new names, which `old_prefix` replaces.
    new_prefix: &'static str,
    old_prefix: &'static str,
    /// The backend whose series the old names stood for. `None` when they
    /// stood for every backend's.
    backend: Option<&'static str>,
    descs: Vec<Desc>,
}

impl LegacyNames {
    /// The old names of `sources`: `old_prefix` in place of `new_prefix`, and
    /// no `backend` label. With `backend`, only that backend's series are
    /// exported.
    ///
    /// # Panics
    /// When a source's name does not start with `new_prefix`. The sources are
    /// fixed at compile time, so that is a mistake in this crate.
    pub(crate) fn new(
        new_prefix: &'static str,
        old_prefix: &'static str,
        backend: Option<&'static str>,
        sources: Vec<Box<dyn Collector>>,
    ) -> Self {
        let descs = sources
            .iter()
            .flat_map(|source| source.desc())
            .map(|desc| {
                let name = old_name(&desc.fq_name, new_prefix, old_prefix)
                    .unwrap_or_else(|| panic!("{} does not start with {new_prefix}", desc.fq_name));
                let labels = desc
                    .variable_labels
                    .iter()
                    .filter(|label| *label != BACKEND_LABEL)
                    .cloned()
                    .collect();
                Desc::new(name, desc.help.clone(), labels, HashMap::new())
                    .unwrap_or_else(|error| panic!("the 0.3.2 name of {}: {error}", desc.fq_name))
            })
            .collect();
        Self {
            sources,
            new_prefix,
            old_prefix,
            backend,
            descs,
        }
    }
}

fn old_name(name: &str, new_prefix: &str, old_prefix: &str) -> Option<String> {
    name.strip_prefix(new_prefix)
        .map(|rest| format!("{old_prefix}{rest}"))
}

impl Collector for LegacyNames {
    fn desc(&self) -> Vec<&Desc> {
        self.descs.iter().collect()
    }

    fn collect(&self) -> Vec<MetricFamily> {
        let mut families = Vec::new();
        for mut family in self.sources.iter().flat_map(|source| source.collect()) {
            let Some(name) = old_name(family.name(), self.new_prefix, self.old_prefix) else {
                continue;
            };
            family.set_name(name);
            // Two backends may have reported the same model. An old series
            // had no label to tell them apart, so the first one stands.
            let mut seen = HashSet::new();
            let mut metrics = Vec::new();
            for mut metric in family.take_metric() {
                let mut labels = metric.take_label();
                let of_backend = labels
                    .iter()
                    .find(|label| label.name() == BACKEND_LABEL)
                    .map(|label| label.value().to_string());
                if self.backend.is_some() && of_backend.as_deref() != self.backend {
                    continue;
                }
                labels.retain(|label| label.name() != BACKEND_LABEL);
                let key: Vec<(String, String)> = labels
                    .iter()
                    .map(|label| (label.name().to_string(), label.value().to_string()))
                    .collect();
                if !seen.insert(key) {
                    continue;
                }
                metric.set_label(labels);
                metrics.push(metric);
            }
            if metrics.is_empty() {
                continue;
            }
            family.set_metric(metrics);
            families.push(family);
        }
        families
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prometheus::{Encoder, IntCounterVec, IntGaugeVec, Opts, Registry, TextEncoder};

    fn text(registry: &Registry) -> String {
        let mut buffer = Vec::new();
        TextEncoder::new()
            .encode(&registry.gather(), &mut buffer)
            .unwrap();
        String::from_utf8(buffer).unwrap()
    }

    fn gauge(registry: &Registry, name: &str, labels: &[&str]) -> IntGaugeVec {
        let gauge = IntGaugeVec::new(Opts::new(name, "a test gauge"), labels).unwrap();
        registry.register(Box::new(gauge.clone())).unwrap();
        gauge
    }

    #[test]
    fn one_backends_series_are_exported_under_the_old_names_too() {
        let registry = Registry::new();
        let bytes = gauge(&registry, "new_kv_bytes", &["backend", "model", "device"]);
        let requests = IntCounterVec::new(
            Opts::new("new_requests_total", "a test counter"),
            &["backend", "model"],
        )
        .unwrap();
        registry.register(Box::new(requests.clone())).unwrap();
        registry
            .register(Box::new(LegacyNames::new(
                "new_",
                "old_",
                Some("alpha"),
                vec![Box::new(bytes.clone()), Box::new(requests.clone())],
            )))
            .unwrap();

        // Nothing to export yet: an old name without a series is left out.
        assert!(!text(&registry).contains("old_"));

        bytes.with_label_values(&["alpha", "m", "0"]).set(4096);
        bytes.with_label_values(&["beta", "m", "0"]).set(7);
        requests.with_label_values(&["alpha", "m"]).inc_by(3);
        let text = text(&registry);
        assert!(text.contains(r#"new_kv_bytes{backend="alpha",device="0",model="m"} 4096"#));
        assert!(text.contains(r#"new_kv_bytes{backend="beta",device="0",model="m"} 7"#));
        // The old series have no `backend` label and hold one backend only.
        assert!(text.contains(r#"old_kv_bytes{device="0",model="m"} 4096"#));
        assert!(text.contains(r#"old_requests_total{model="m"} 3"#));
        assert_eq!(text.matches("old_kv_bytes{").count(), 1, "{text}");
        assert!(text.contains("# TYPE old_requests_total counter"));

        // The old names follow the new series: they hold no value of their own.
        bytes.with_label_values(&["alpha", "m", "0"]).set(1);
        bytes.remove_label_values(&["beta", "m", "0"]).unwrap();
        let later = self::text(&registry);
        assert!(later.contains(r#"old_kv_bytes{device="0",model="m"} 1"#));
    }

    #[test]
    fn every_backends_series_are_exported_once_per_remaining_labels() {
        let registry = Registry::new();
        let pool = gauge(&registry, "new_pool_total", &["backend", "model"]);
        registry
            .register(Box::new(LegacyNames::new(
                "new_",
                "old_",
                None,
                vec![Box::new(pool.clone())],
            )))
            .unwrap();
        pool.with_label_values(&["alpha", "one"]).set(2);
        pool.with_label_values(&["beta", "two"]).set(5);
        // The same model under two backends would be one old series twice.
        pool.with_label_values(&["beta", "one"]).set(9);
        let text = text(&registry);
        assert_eq!(
            text.matches(r#"old_pool_total{model="one"}"#).count(),
            1,
            "{text}"
        );
        assert!(text.contains(r#"old_pool_total{model="two"} 5"#));
    }

    #[test]
    fn an_old_name_cannot_be_registered_twice() {
        let registry = Registry::new();
        let pool = gauge(&registry, "new_pool_total", &["backend", "model"]);
        let names = || LegacyNames::new("new_", "old_", None, vec![Box::new(pool.clone())]);
        registry.register(Box::new(names())).unwrap();
        assert!(registry.register(Box::new(names())).is_err());
        // Nor can another collector take an old name.
        let taken = IntGaugeVec::new(Opts::new("old_pool_total", "a test gauge"), &["model"]);
        assert!(registry.register(Box::new(taken.unwrap())).is_err());
    }
}
