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
        Ok(Self {
            writer: tboard::EventWriter::create(logdir).context("Failed to create event writer")?,
            current_train_step: Arc::new(AtomicUsize::new(0)),
            id_to_definition: FxHashMap::default(),
        })
    }

    pub fn step_counter(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.current_train_step)
    }

    pub fn set_step(&self, step: usize) {
        self.current_train_step.store(step, Ordering::Relaxed);
    }

    pub fn advance_step(&self) -> usize {
        self.current_train_step.fetch_add(1, Ordering::Relaxed) + 1
    }

    pub fn current_step(&self) -> usize {
        self.current_train_step.load(Ordering::Relaxed)
    }

    pub fn log_scalar(&mut self, tag: &str, value: f32) -> Result<()> {
        let step = self.current_step() as i64;
        self.writer
            .write_scalar(step, tag, value)
            .context("Failed to write scalar to TensorBoard")
    }

    pub fn flush(&mut self) -> Result<()> {
        self.writer
            .flush()
            .context("Failed to flush TensorBoard writer")
    }
}

impl MetricLogger for TensorboardLogger {
    fn log(&mut self, update: MetricsUpdate, _epoch: usize, split: &Split) {
        let step = self.current_step() as i64;
        for numeric in update.entries_numeric {
            let Some(definition) = self.id_to_definition.get(&numeric.entry.metric_id) else {
                continue;
            };
            let Some(numeric_entry) = numeric.numeric_entry else {
                continue;
            };
            let val = match numeric_entry {
                NumericEntry::Value(v) => v as f32,
                NumericEntry::Final(v) => v as f32,
                NumericEntry::Aggregated {
                    aggregated_value, ..
                } => aggregated_value as f32,
            };
            let _ = self
                .writer
                .write_scalar(step, &format!("{split}/{}", definition.name), val);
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
