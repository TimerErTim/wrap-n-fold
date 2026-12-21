use std::sync::Arc;

use burn::{
    tensor::{ExecutionError, Tensor, TensorReadError},
    train::{
        ItemLazy,
        metric::{
            Adaptor, Metric, MetricAttributes, MetricMetadata, MetricName, Numeric,
            NumericAttributes, NumericEntry, SerializedEntry, format_float,
        },
    },
};
use wrapnfold_model::metrics::StructureMetrics;

#[derive(Debug, Clone)]
pub struct WrapnfoldStepOutput {
    pub total_loss: Tensor<1>,
    pub geodesic_loss: Tensor<1>,
    pub distogram_loss: Tensor<1>,
    pub clash_loss: Tensor<1>,
    pub structure_metrics: Option<StructureMetrics>,
}

impl ItemLazy for WrapnfoldStepOutput {
    fn sync(self) -> Result<Self, ExecutionError> {
        Ok(self)
    }
}

#[derive(Debug, Clone)]
pub struct ScalarMetricState {
    sum: f64,
    count: usize,
    last: f64,
    name: &'static str,
    unit: Option<&'static str>,
    higher_is_better: bool,
}

impl ScalarMetricState {
    fn new(name: &'static str, unit: Option<&'static str>, higher_is_better: bool) -> Self {
        Self {
            sum: 0.0,
            count: 0,
            last: 0.0,
            name,
            unit,
            higher_is_better,
        }
    }

    fn push(&mut self, val: f64) -> SerializedEntry {
        self.last = val;
        self.sum += val;
        self.count += 1;
        self.format_entry(val)
    }

    fn format_entry(&self, val: f64) -> SerializedEntry {
        let avg = self.avg();
        let unit_suffix = self
            .unit
            .map(|u| format!(" {u}"))
            .unwrap_or_default();
        let formatted = format!(
            "epoch {}{unit_suffix} - batch {}{unit_suffix}",
            format_float(avg, 4),
            format_float(val, 4),
        );
        SerializedEntry::new(formatted, format!("{avg}"))
    }

    fn avg(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.sum / self.count as f64
        }
    }

    fn clear(&mut self) {
        self.sum = 0.0;
        self.count = 0;
        self.last = 0.0;
    }

    fn attributes(&self) -> MetricAttributes {
        MetricAttributes::Numeric(NumericAttributes {
            unit: self.unit.map(str::to_string),
            higher_is_better: self.higher_is_better,
        })
    }
}

macro_rules! define_scalar_metric {
    ($metric:ident, $input:ident, $name:literal, $unit:expr, $higher_is_better:expr, $extract:expr) => {
        pub struct $input(pub f64);

        impl Adaptor<$input> for WrapnfoldStepOutput {
            fn adapt(&self) -> $input {
                let f: fn(&WrapnfoldStepOutput) -> f64 = $extract;
                $input(f(self))
            }
        }

        #[derive(Debug, Clone)]
        pub struct $metric {
            state: ScalarMetricState,
        }

        impl Default for $metric {
            fn default() -> Self {
                Self::new()
            }
        }

        impl $metric {
            pub fn new() -> Self {
                Self {
                    state: ScalarMetricState::new($name, $unit, $higher_is_better),
                }
            }
        }

        impl Metric for $metric {
            type Input = $input;

            fn name(&self) -> MetricName {
                Arc::new(self.state.name.to_string())
            }

            fn attributes(&self) -> MetricAttributes {
                self.state.attributes()
            }

            fn update(
                &mut self,
                item: &Self::Input,
                _metadata: &MetricMetadata,
            ) -> Result<SerializedEntry, TensorReadError> {
                Ok(self.state.push(item.0))
            }

            fn compute(&mut self) -> Result<SerializedEntry, TensorReadError> {
                Ok(self.state.format_entry(self.state.avg()))
            }

            fn clear(&mut self) {
                self.state.clear();
            }
        }

        impl Numeric for $metric {
            fn value(&self) -> Option<NumericEntry> {
                (self.state.count > 0).then_some(NumericEntry::Value(self.state.last))
            }

            fn running_value(&self) -> Option<NumericEntry> {
                (self.state.count > 0).then_some(NumericEntry::Aggregated {
                    aggregated_value: self.state.avg(),
                    count: self.state.count,
                })
            }

            fn final_value(&self) -> NumericEntry {
                NumericEntry::Final(self.state.avg())
            }
        }
    };
}

macro_rules! define_structure_metric {
    ($metric:ident, $input:ident, $name:literal, $unit:expr, $higher_is_better:expr, $extract:expr) => {
        pub struct $input(pub Option<f64>);

        impl Adaptor<$input> for WrapnfoldStepOutput {
            fn adapt(&self) -> $input {
                let f: fn(&StructureMetrics) -> f64 = $extract;
                $input(self.structure_metrics.as_ref().map(f))
            }
        }

        #[derive(Debug, Clone)]
        pub struct $metric {
            state: ScalarMetricState,
        }

        impl Default for $metric {
            fn default() -> Self {
                Self::new()
            }
        }

        impl $metric {
            pub fn new() -> Self {
                Self {
                    state: ScalarMetricState::new($name, $unit, $higher_is_better),
                }
            }
        }

        impl Metric for $metric {
            type Input = $input;

            fn name(&self) -> MetricName {
                Arc::new(self.state.name.to_string())
            }

            fn attributes(&self) -> MetricAttributes {
                self.state.attributes()
            }

            fn update(
                &mut self,
                item: &Self::Input,
                _metadata: &MetricMetadata,
            ) -> Result<SerializedEntry, TensorReadError> {
                match item.0 {
                    Some(v) => Ok(self.state.push(v)),
                    None => Ok(SerializedEntry::not_available(self.state.unit)),
                }
            }

            fn compute(&mut self) -> Result<SerializedEntry, TensorReadError> {
                if self.state.count == 0 {
                    Ok(SerializedEntry::not_available(self.state.unit))
                } else {
                    Ok(self.state.format_entry(self.state.avg()))
                }
            }

            fn clear(&mut self) {
                self.state.clear();
            }
        }

        impl Numeric for $metric {
            fn value(&self) -> Option<NumericEntry> {
                (self.state.count > 0).then_some(NumericEntry::Value(self.state.last))
            }

            fn running_value(&self) -> Option<NumericEntry> {
                (self.state.count > 0).then_some(NumericEntry::Aggregated {
                    aggregated_value: self.state.avg(),
                    count: self.state.count,
                })
            }

            fn final_value(&self) -> NumericEntry {
                NumericEntry::Final(self.state.avg())
            }
        }
    };
}

define_scalar_metric!(
    TotalLossMetric,
    TotalLossInput,
    "total_loss",
    None,
    false,
    |o| o.total_loss.clone().into_scalar::<f32>() as f64
);
define_scalar_metric!(
    GeodesicLossMetric,
    GeodesicLossInput,
    "geodesic_loss",
    None,
    false,
    |o| o.geodesic_loss.clone().into_scalar::<f32>() as f64
);
define_scalar_metric!(
    DistogramLossMetric,
    DistogramLossInput,
    "distogram_loss",
    None,
    false,
    |o| o.distogram_loss.clone().into_scalar::<f32>() as f64
);
define_scalar_metric!(
    ClashLossMetric,
    ClashLossInput,
    "clash_loss",
    None,
    false,
    |o| o.clash_loss.clone().into_scalar::<f32>() as f64
);

define_structure_metric!(CaRmsdMetric, CaRmsdInput, "ca_rmsd", Some("Å"), false, |m| m.ca_rmsd as f64);
define_structure_metric!(
    BackboneRmsdMetric,
    BackboneRmsdInput,
    "backbone_rmsd",
    Some("Å"),
    false,
    |m| m.backbone_rmsd as f64
);
define_structure_metric!(TmScoreMetric, TmScoreInput, "tm_score", None, true, |m| m.tm_score as f64);
define_structure_metric!(LddtMetric, LddtInput, "lddt", None, true, |m| m.lddt as f64);
define_structure_metric!(
    DihedralMaeMetric,
    DihedralMaeInput,
    "dihedral_mae_deg",
    Some("deg"),
    false,
    |m| m.dihedral_mae_deg as f64
);
define_structure_metric!(
    DihedralRmseMetric,
    DihedralRmseInput,
    "dihedral_rmse_deg",
    Some("deg"),
    false,
    |m| m.dihedral_rmse_deg as f64
);
define_structure_metric!(
    ClashRateMetric,
    ClashRateInput,
    "clash_rate",
    None,
    false,
    |m| m.clash_rate as f64
);
define_structure_metric!(
    RamaFavoredMetric,
    RamaFavoredInput,
    "rama_favored_pct",
    Some("%"),
    true,
    |m| m.ramachandran.favored_pct as f64
);
define_structure_metric!(
    RamaAllowedMetric,
    RamaAllowedInput,
    "rama_allowed_pct",
    Some("%"),
    true,
    |m| m.ramachandran.allowed_pct as f64
);
define_structure_metric!(
    RamaOutlierMetric,
    RamaOutlierInput,
    "rama_outlier_pct",
    Some("%"),
    false,
    |m| m.ramachandran.outlier_pct as f64
);
define_structure_metric!(RamaZMetric, RamaZInput, "rama_z", None, true, |m| m.ramachandran.rama_z as f64);
