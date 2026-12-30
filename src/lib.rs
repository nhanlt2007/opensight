#![deny(clippy::unwrap_used, clippy::expect_used)]
mod forest;
mod tracker;
use pyo3::{exceptions::PyValueError, prelude::*};
use tracker::{quantile, Engine, Output, Point, Risk, State, Tube};

/// Snapshot. Only requested columns are converted to Python lists.
#[pyclass(frozen, module = "opensight._core")]
struct Frame(Output);
#[pymethods]
impl Frame {
    /// Observed vehicle IDs with nonnegative deceleration (m/s²), zero for coasting.
    fn rear_conflicts(
        &self,
        brakes: std::collections::HashMap<u64, f64>,
    ) -> PyResult<Vec<tracker::longitudinal::Rear>> {
        if !self.0.metric || brakes.values().any(|b| !(0.0..=10.).contains(b)) {
            return Err(PyValueError::new_err(
                "Require metric tracks and braking in [0,10] m/s²",
            ));
        }
        Ok(tracker::longitudinal::conflicts(&self.0.tracks, &brakes))
    }

    #[getter]
    fn modes(&self) -> &Vec<[f64; 3]> {
        &self.0.modes
    }
    /// TTC-aware metric interactions, separate from the legacy risks array.
    #[getter]
    fn social(&self) -> &Vec<tracker::social_force::Interaction> {
        &self.0.social
    }
    /// Input detection index per output track. None means predicted only.
    #[getter]
    fn matches(&self) -> &Vec<Option<usize>> {
        &self.0.matches
    }
    /// First simultaneous sampled overlap of calibrated tubes including disc radii.
    #[getter]
    fn overlaps(&self) -> &Vec<(u64, u64, f64)> {
        &self.0.overlaps
    }

    #[getter]
    fn tracks(&self) -> &Vec<State> {
        &self.0.tracks
    }
    #[getter]
    fn tubes(&self) -> &Vec<Tube> {
        &self.0.tubes
    }
    #[getter]
    fn risks(&self) -> &Vec<Risk> {
        &self.0.risks
    }
}

/// Constant acceleration tracker with fixed sampling interval in seconds.
#[pyclass(module = "opensight._core")]
struct ConformalTracker(Engine);

#[pymethods]
impl ConformalTracker {
    #[new]
    #[pyo3(signature=(*,dt=1.0/30.0,steps=75,alpha=0.05,gate=30.0,radius=5.0,max_missing=5,velocity_only=false))]
    fn new(
        dt: f64,
        steps: usize,
        alpha: f64,
        gate: f64,
        radius: f64,
        max_missing: usize,
        velocity_only: bool,
    ) -> PyResult<Self> {
        Engine::new(dt, steps, alpha, gate, radius, max_missing)
            .map(|mut e| {
                e.velocity_only = velocity_only;
                Self(e)
            })
            .map_err(PyValueError::new_err)
    }
    /// Metric IMM tracker. Centers, gate and disc radius are in metres.
    #[staticmethod]
    #[pyo3(signature=(*,dt,steps,gate=3.,radius=1.,max_missing=4))]
    fn metric(dt: f64, steps: usize, gate: f64, radius: f64, max_missing: usize) -> PyResult<Self> {
        let mut e = Engine::new(dt, steps, 0.05, gate, radius, max_missing)
            .map_err(PyValueError::new_err)?;
        e.metric = true;
        Ok(Self(e))
    }
    /// Set the optional metric risk field. No effect on the calibration bank.
    #[pyo3(signature=(*,enabled=true,min_closing=1.5,queue_speed=0.8,margin=1.5,threshold=0.48))]
    fn configure_social(
        &mut self,
        enabled: bool,
        min_closing: f64,
        queue_speed: f64,
        margin: f64,
        threshold: f64,
    ) -> PyResult<()> {
        if !self.0.metric {
            return Err(PyValueError::new_err(
                "social risk requires a metric tracker",
            ));
        }
        let config = tracker::social_force::Config {
            enabled,
            min_closing,
            queue_speed,
            margin,
            threshold,
        };
        config.validate().map_err(PyValueError::new_err)?;
        self.0.social = config;
        Ok(())
    }
    /// Pass one list of (x, y) centers per frame, including [] on dropped frames.
    fn update(&mut self, py: Python<'_>, centers: Vec<Point>) -> PyResult<Frame> {
        py.detach(|| self.0.update(centers))
            .map(Frame)
            .map_err(PyValueError::new_err)
    }
    /// Associate normalized per-crop appearance embeddings with gated motion.
    fn update_features(
        &mut self,
        py: Python<'_>,
        centers: Vec<Point>,
        features: Vec<Vec<f32>>,
    ) -> PyResult<Frame> {
        if centers.len() != features.len() {
            return Err(PyValueError::new_err("expected one embedding per center"));
        }
        py.detach(|| self.0.associate(centers, features))
            .map(Frame)
            .map_err(PyValueError::new_err)
    }
    /// Reset identities while retaining the fixed split-conformal calibration.
    fn reset(&mut self) {
        self.0.reset();
    }
    /// Each row contains Euclidean errors at steps 1..H for ONE held-out path.
    #[pyo3(signature=(errors, *, gamma=None,speeds=None))]
    fn calibrate(
        &mut self,
        errors: Vec<Vec<f64>>,
        gamma: Option<f64>,
        speeds: Option<Vec<f64>>,
    ) -> PyResult<f64> {
        if let Some(v) = &speeds {
            if !self.0.metric
                || v.len() != errors.len()
                || v.iter().any(|s| !s.is_finite() || *s < 0.)
            {
                return Err(PyValueError::new_err(
                    "metric calibration expects one finite nonnegative speed per trajectory",
                ));
            }
        }
        let mut scores = Vec::with_capacity(errors.len());
        for (idx, path) in errors.into_iter().enumerate() {
            if path.len() != self.0.steps || path.iter().any(|x| !x.is_finite() || *x < 0.) {
                return Err(PyValueError::new_err(
                    "expected H finite nonnegative errors per trajectory",
                ));
            }
            scores.push(
                path.iter()
                    .enumerate()
                    .map(|(i, e)| {
                        let t = (i + 1) as f64 * self.0.dt;
                        let scale = speeds
                            .as_ref()
                            .map_or(1. + t * t, |v| tracker::metric_scale(v[idx], t));
                        e / scale
                    })
                    .fold(0., f64::max),
            );
        }
        let (q, adaptive) = if let Some(gain) = gamma {
            let a = tracker::Adaptive::new(scores, self.0.alpha, gain)
                .map_err(PyValueError::new_err)?;
            (a.radius(), Some(a))
        } else {
            (
                quantile(scores, self.0.alpha).map_err(PyValueError::new_err)?,
                None,
            )
        };
        self.0.normalized = speeds.is_some();
        self.0.adaptive = adaptive;
        self.0.q = Some(q);
        Ok(q)
    }

    /// Supply exactly one outcome after its full forecast horizon has elapsed.
    fn feedback(&mut self, missed: bool) -> PyResult<f64> {
        let a = self
            .0
            .adaptive
            .as_mut()
            .ok_or_else(|| PyValueError::new_err("enable ACI with gamma at calibration"))?;
        let q = a.observe(missed);
        self.0.q = Some(q);
        Ok(q)
    }
}
#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<forest::Forest>()?;
    m.add_class::<ConformalTracker>()?;
    m.add_class::<Frame>()
}
