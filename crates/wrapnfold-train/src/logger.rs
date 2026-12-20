use std::{
    fs::File,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use anyhow::{Context, Result};
use burn::train::{
    logger::MetricLogger,
    metric::{
        MetricDefinition, MetricId, NumericEntry,
        store::{EpochSummary, MetricsUpdate, Split},
    },
};
use rustc_hash::FxHashMap;

pub struct TensorboardLogger {
    writer: tboard::EventWriter<File>,
    current_train_step: Arc<AtomicUsize>,
    id_to_definition: FxHashMap<MetricId, MetricDefinition>,
}

impl TensorboardLogger {
    pub fn new(logdir: impl AsRef<Path>) -> Result<Self> {
        // TODO: hook up trainstep with the Module Trainstep
        Ok(Self {
            writer: tboard::EventWriter::create(logdir).context("Failed to create event writer")?,
            current_train_step: Arc::new(AtomicUsize::new(0)),
            id_to_definition: FxHashMap::default(),
        })
    }
}

impl MetricLogger for TensorboardLogger {
    fn log(&mut self, update: MetricsUpdate, epoch: usize, split: &Split) {
        for non_numeric in update.entries {
            let Some(definition) = self.id_to_definition.get(&non_numeric.metric_id) else {
                println!(
                    "Metric definition not found for id: {:?}",
                    non_numeric.metric_id
                );
                continue;
            };
        }

        for numeric in update.entries_numeric {
            let Some(definition) = self.id_to_definition.get(&numeric.entry.metric_id) else {
                println!(
                    "Metric definition not found for id: {:?}",
                    numeric.entry.metric_id
                );
                continue;
            };
            let Some(numeric_entry) = numeric.numeric_entry else {
                println!("Numeric entry not found for metric: {:?}", definition.name);
                continue;
            };

            let val = match numeric_entry {
                NumericEntry::Final(v) => v as f32,
                _ => continue,
            };

            let _ = self.writer.write_scalar(
                self.current_train_step.load(Ordering::Relaxed) as i64,
                format!("{}/{}", split, definition.name).as_str(),
                val,
            );
        }
    }

    fn read_numeric(
        &mut self,
        _name: &str,
        _epoch: usize,
        _split: &Split,
    ) -> Result<Vec<NumericEntry>, String> {
        Ok(vec![])
    }

    fn log_metric_definition(&mut self, definition: MetricDefinition) {
        self.id_to_definition
            .insert(definition.metric_id.clone(), definition);
    }

    fn log_epoch_summary(&mut self, _summary: EpochSummary) {
        let _ = self.writer.flush();
    }
}
