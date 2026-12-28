//! Isotropic, independent axes share a single 3x3 covariance.
mod imm;
pub mod longitudinal;
pub mod social_force;
use rayon::prelude::*;
use std::array::from_fn;

type Matrix = [[f64; 3]; 3];
pub type Point = (f64, f64);
pub type State = (u64, f64, f64, f64, f64, f64, f64, usize);
pub type Risk = (u64, u64, f64, f64);
pub type Tube = Vec<(f64, f64, Option<f64>)>;
const MAX_TRACKS: usize = 2048;

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn mul(a: Matrix, b: Matrix) -> Matrix {
    from_fn(|i| from_fn(|j| dot(a[i], [b[0][j], b[1][j], b[2][j]])))
}

#[derive(Clone)]
struct Track {
    id: u64,
    x: [f64; 3],
    y: [f64; 3],
    p: Matrix,
    missed: usize,
    detection: Option<usize>,
    appearance: Vec<f32>,
    bank: Option<Box<imm::Bank>>,
}
impl Track {
    fn new(id: u64, (x, y): Point) -> Self {
        Self {
            id,
            x: [x, 0., 0.],
            y: [y, 0., 0.],
            p: [[1., 0., 0.], [0., 10000., 0.], [0., 0., 100.]],
            missed: 0,
            detection: None,
            appearance: vec![],
            bank: None,
        }
    }
    fn predict(&mut self, dt: f64, velocity_only: bool) {
        if let Some(b) = &mut self.bank {
            b.predict(dt);
            let m = b.mean();
            self.x = [m[0], m[2], m[4]];
            self.y = [m[1], m[3], m[5]];
            self.missed += 1;
            self.detection = None;
            return;
        }
        let f = [[1., dt, dt * dt / 2.], [0., 1., dt], [0., 0., 1.]];
        self.x = f.map(|row| dot(row, self.x));
        self.y = f.map(|row| dot(row, self.y));
        let fp = mul(f, self.p);
        // Discrete independent jerk perturbations.
        let g = if velocity_only {
            [0.5 * dt * dt, dt, 0.]
        } else {
            [dt.powi(3) / 6., dt * dt / 2., dt]
        };
        self.p = from_fn(|i| from_fn(|j| dot(fp[i], f[j]) + 25. * g[i] * g[j]));
        self.missed += 1;
        self.detection = None;
    }
    fn correct(&mut self, (x, y): Point) {
        if let Some(b) = &mut self.bank {
            b.correct((x, y));
            let m = b.mean();
            self.x = [m[0], m[2], m[4]];
            self.y = [m[1], m[3], m[5]];
            self.missed = 0;
            return;
        }
        let (dx, dy) = (x - self.x[0], y - self.y[0]);
        let k = self.p.map(|r| r[0] / (self.p[0][0] + 1.));
        for (i, gain) in k.iter().enumerate() {
            self.x[i] += gain * dx;
            self.y[i] += gain * dy;
        }
        // Joseph covariance update with unit observation variance.
        let a = [[1. - k[0], 0., 0.], [-k[1], 1., 0.], [-k[2], 0., 1.]];
        let ap = mul(a, self.p);
        self.p = from_fn(|i| from_fn(|j| dot(ap[i], a[j]) + k[i] * k[j]));
        self.missed = 0;
    }
    fn at(&self, t: f64) -> Point {
        let row = [1., t, t * t / 2.];
        (dot(row, self.x), dot(row, self.y))
    }
    fn state(&self) -> State {
        (
            self.id,
            self.x[0],
            self.y[0],
            self.x[1],
            self.y[1],
            self.x[2],
            self.y[2],
            self.missed,
        )
    }
}

/// A fixed observation floor plus a speed-dependent linear growth envelope.
/// This same scale is used at calibration and issue time.
pub fn metric_scale(speed: f64, t: f64) -> f64 {
    (0.35 + t) * (1. + speed.min(60.) / 12.)
}

pub fn quantile(mut scores: Vec<f64>, alpha: f64) -> Result<f64, &'static str> {
    if scores.iter().any(|s| !s.is_finite() || *s < 0.) || !(alpha > 0. && alpha < 1.) {
        return Err("expected finite nonnegative scores and 0 < alpha < 1");
    }
    let k = ((scores.len() + 1) as f64 * (1. - alpha)).ceil() as usize;
    if k == 0 || k > scores.len() {
        return Err("too few calibration trajectories for a finite quantile");
    }
    Ok(*scores.select_nth_unstable_by(k - 1, f64::total_cmp).1)
}

pub struct Output {
    pub metric: bool,
    pub tracks: Vec<State>,
    pub matches: Vec<Option<usize>>,
    pub overlaps: Vec<(u64, u64, f64)>,
    pub tubes: Vec<Tube>,
    pub modes: Vec<[f64; 3]>,
    pub risks: Vec<Risk>,
    pub social: Vec<social_force::Interaction>,
}

/// Delayed ACI with a bounded error budget and an immutable calibration bank.
/// A one-sided binomial tolerance rank protects against calibration sampling
/// error under iid sampling. Saturate at the largest finite score for small n.
pub struct Adaptive {
    scores: Vec<f64>,
    level: f64,
    target: f64,
    gamma: f64,
}

impl Adaptive {
    pub fn new(mut scores: Vec<f64>, target: f64, gamma: f64) -> Result<Self, &'static str> {
        if !(0.0 < gamma && gamma <= 1.0) {
            return Err("gamma must be in (0,1]");
        }
        quantile(scores.clone(), target)?;
        scores.sort_unstable_by(f64::total_cmp);
        Ok(Self {
            scores,
            level: target,
            target,
            gamma,
        })
    }

    pub fn radius(&self) -> f64 {
        let n = self.scores.len();
        // For X ~ Binomial(n, 1-level), find the smallest k with P(X>=k)<=.05.
        // Sum the upper tail in log space to avoid underflow on large banks.
        let mut log_mass = n as f64 * (-self.level).ln_1p();
        let mut tail = 0.;
        let mut k = n;
        while k > 1 {
            tail += log_mass.exp();
            if tail > 0.05 {
                break;
            }
            log_mass += (k as f64 / (n - k + 1) as f64 * self.level / (1. - self.level)).ln();
            k -= 1;
        }
        let nominal = ((n + 1) as f64 * (1. - self.level)).ceil() as usize;
        self.scores[(k + 1).max(nominal).min(n) - 1]
    }

    pub fn observe(&mut self, missed: bool) -> f64 {
        let error = if missed { 1. } else { 0. };
        self.level = (self.level + self.gamma * (self.target - error))
            .clamp(self.target * 0.01, self.target);
        self.radius()
    }
}

#[cfg(test)]
mod adaptive_tests {
    use super::*;
    #[test]
    fn tolerance_and_feedback() -> Result<(), &'static str> {
        let mut a = Adaptive::new((1..=200).map(f64::from).collect(), 0.05, 0.02)?;
        assert_eq!(a.radius(), 196.);
        assert!(a.observe(true) > 196.);
        for _ in 0..20 {
            a.observe(false);
        }
        assert_eq!(a.radius(), 196.);
        assert!(Adaptive::new(vec![1.; 20], 0.05, f64::NAN).is_err());
        Ok(())
    }
}

pub struct Engine {
    pub adaptive: Option<Adaptive>,
    pub dt: f64,
    pub steps: usize,
    pub alpha: f64,
    pub q: Option<f64>,
    pub velocity_only: bool,
    pub metric: bool,
    pub normalized: bool,
    pub social: social_force::Config,
    gate: f64,
    radius: f64,
    max_missing: usize,
    tracks: Vec<Track>,
    next_id: u64,
}
impl Engine {
    pub fn new(
        dt: f64,
        steps: usize,
        alpha: f64,
        gate: f64,
        radius: f64,
        max_missing: usize,
    ) -> Result<Self, &'static str> {
        if !(0.0001..=10.).contains(&dt)
            || !(1..=600).contains(&steps)
            || !(alpha > 0. && alpha < 1.)
            || !(1e-9..=1e9).contains(&gate)
            || !(1e-9..=1e9).contains(&radius)
            || max_missing > 10000
        {
            return Err(
                "invalid configuration: check dt, steps, alpha, gate, radius and max_missing",
            );
        }
        Ok(Self {
            dt,
            steps,
            alpha,
            q: None,
            adaptive: None,
            velocity_only: false,
            metric: false,
            normalized: false,
            social: social_force::Config::default(),
            gate,
            radius,
            max_missing,
            tracks: vec![],
            next_id: 1,
        })
    }
    pub fn reset(&mut self) {
        self.tracks.clear();
        self.next_id = 1;
    }
    pub fn update(&mut self, pts: Vec<Point>) -> Result<Output, &'static str> {
        self.associate(pts, vec![])
    }
    pub fn associate(
        &mut self,
        pts: Vec<Point>,
        features: Vec<Vec<f32>>,
    ) -> Result<Output, &'static str> {
        // Short IMM batches lose throughput when three small parallel passes
        // wake a machine-wide pool. Keep a bounded, shared pool for this path
        // only, without changing Rayon's global configuration for other users.
        if self.metric && (self.tracks.len() >= 32 || pts.len() >= 32) {
            static POOL: std::sync::OnceLock<Option<rayon::ThreadPool>> =
                std::sync::OnceLock::new();
            let pool = POOL.get_or_init(|| {
                let n = std::thread::available_parallelism()
                    .map_or(1, usize::from)
                    .min(4);
                rayon::ThreadPoolBuilder::new().num_threads(n).build().ok()
            });
            if let Some(workers) = pool {
                return workers.install(|| self.advance(pts, features));
            }
        }
        self.advance(pts, features)
    }
    fn advance(
        &mut self,
        pts: Vec<Point>,
        mut features: Vec<Vec<f32>>,
    ) -> Result<Output, &'static str> {
        if let Some(first) = features.first() {
            let dim = first.len();
            if features.len() != pts.len()
                || !(1..=2048).contains(&dim)
                || self
                    .tracks
                    .iter()
                    .any(|t| !t.appearance.is_empty() && t.appearance.len() != dim)
            {
                return Err("one consistent 1..2048 dimensional feature per center required");
            }
            for f in &mut features {
                let norm = f.iter().map(|x| x * x).sum::<f32>().sqrt();
                if f.len() != dim || !norm.is_finite() || norm < 1e-8 {
                    return Err("invalid appearance vector");
                }
                for v in f {
                    *v /= norm;
                }
            }
        }

        if pts.len() > MAX_TRACKS {
            return Err("at most 2048 detections per frame");
        }

        // Retain rollback only when the remaining capacity/ID checks can fail.
        let mut tracks = if self.tracks.len() + pts.len() > MAX_TRACKS
            || self.next_id.checked_add(pts.len() as u64).is_none()
        {
            self.tracks.clone()
        } else {
            std::mem::take(&mut self.tracks)
        };
        let parallel = self.metric && tracks.len() >= 64;
        if parallel {
            tracks
                .par_iter_mut()
                .with_min_len(8)
                .for_each(|tr| tr.predict(self.dt, self.velocity_only));
        }
        let mut edges = Vec::new();
        for (i, tr) in tracks.iter_mut().enumerate() {
            if !parallel {
                tr.predict(self.dt, self.velocity_only);
            }
            for (j, &(x, y)) in pts.iter().enumerate() {
                if x.abs() > 1e9 || y.abs() > 1e9 {
                    continue;
                }
                let d = (x - tr.x[0]).powi(2) + (y - tr.y[0]).powi(2);
                if d <= self.gate * self.gate {
                    let mut cost = d;
                    if !tr.appearance.is_empty() && !features.is_empty() {
                        let cosine = tr
                            .appearance
                            .iter()
                            .zip(&features[j])
                            .map(|(a, b)| a * b)
                            .sum::<f32>();
                        cost += self.gate.powi(2) * f64::from((1. - cosine).clamp(0., 2.));
                    }
                    edges.push((cost, i, j));
                }
            }
        }
        // Global gated greedy matching. Break ties deterministically.
        edges.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        let mut used = vec![false; pts.len()];
        for (_, i, j) in edges {
            if tracks[i].missed > 0 && !used[j] {
                tracks[i].correct(pts[j]);
                tracks[i].detection = Some(j);
                if !features.is_empty() {
                    tracks[i].appearance = std::mem::take(&mut features[j]);
                }
                used[j] = true;
            }
        }
        tracks.retain(|t| t.missed <= self.max_missing);
        let mut next = self.next_id;
        for (j, (p, taken)) in pts.into_iter().zip(used).enumerate() {
            if !(p.0.abs() <= 1e9 && p.1.abs() <= 1e9) {
                continue;
            }
            if !taken {
                if tracks.len() == MAX_TRACKS {
                    return Err("too many active tracks; lower max_missing or increase gate");
                }
                let mut tr = Track::new(next, p);
                if self.metric {
                    tr.bank = Some(Box::new(imm::Bank::new(p)));
                }
                if self.velocity_only {
                    tr.p[2][2] = 0.;
                    tr.p[1][1] = 160000.;
                }
                tr.detection = Some(j);
                if !features.is_empty() {
                    tr.appearance = std::mem::take(&mut features[j]);
                }
                tracks.push(tr);
                next = next.checked_add(1).ok_or("ID overflow")?;
            }
        }
        self.tracks = tracks;
        self.next_id = next;
        let forecast = |tr: &Track| {
            if let Some(b) = &tr.bank {
                return b.forecast(
                    &self.tracks,
                    tr.id,
                    self.steps,
                    self.dt,
                    self.q,
                    self.normalized,
                );
            }
            (1..=self.steps)
                .map(|i| {
                    let t = i as f64 * self.dt;
                    let (x, y) = if self.velocity_only {
                        (tr.x[0] + t * tr.x[1], tr.y[0] + t * tr.y[1])
                    } else {
                        tr.at(t)
                    };
                    (x, y, self.q.map(|q| q * (1. + t * t)))
                })
                .collect()
        };
        let (tubes, bounds): (Vec<Tube>, Vec<Bounds>) = if self.metric {
            let project = |tr: &Track| {
                let path = forecast(tr);
                let span = Bounds::new(tr, &path);
                (path, span)
            };
            if self.tracks.len() >= 32 {
                self.tracks.par_iter().with_min_len(4).map(project).unzip()
            } else {
                self.tracks.iter().map(project).unzip()
            }
        } else {
            (self.tracks.iter().map(forecast).collect(), Vec::new())
        };
        let horizon = self.dt * self.steps as f64;
        let field = social_force::Field {
            config: self.social,
            dt: self.dt,
            diameter: 2. * self.radius,
        };
        let row = |i: usize| {
            let mut social = vec![];
            let mut hits = Vec::new();
            let mut overlaps = Vec::new();
            let a = &self.tracks[i];
            for (j, b) in self.tracks.iter().enumerate().skip(i + 1) {
                let mut gap = 0.;
                if self.metric {
                    gap = bounds[i].gap(&bounds[j]);
                    if gap > field.diameter + bounds[i].width + bounds[j].width {
                        continue;
                    }
                }
                // Compare both discs at the SAME future step. A spatial path crossing
                // at different times is not a tube intersection.
                if let Some(q) = self.q {
                    let r = 2. * (self.radius + q * (1. + horizon * horizon));
                    let reachable = |x: [f64; 3], y: [f64; 3]| {
                        (x[0] - y[0]).abs()
                            <= r + horizon * (x[1] - y[1]).abs()
                                + 0.5 * horizon * horizon * (x[2] - y[2]).abs()
                    };
                    if self.metric || (reachable(a.x, b.x) && reachable(a.y, b.y)) {
                        if let Some(step) = tubes[i].iter().zip(&tubes[j]).position(|(u, v)| {
                            let limit = 2. * self.radius
                                + u.2.unwrap_or_default()
                                + v.2.unwrap_or_default();
                            (u.0 - v.0).powi(2) + (u.1 - v.1).powi(2) <= limit * limit
                        }) {
                            overlaps.push((a.id, b.id, (step + 1) as f64 * self.dt));
                        }
                    }
                }
                let hit = if gap <= field.diameter {
                    contact(a, b, &tubes[i], &tubes[j], field.diameter, self.dt)
                } else {
                    None
                };
                if self.metric && self.q.is_some() && gap <= field.diameter + self.social.margin {
                    if let Some(risk) = field.evaluate(a, b, &tubes[i], &tubes[j], hit) {
                        social.push(risk);
                    }
                }
                if let Some(t) = hit {
                    hits.push((a.id, b.id, t, 1. / (1. + t / horizon)));
                }
            }
            (hits, overlaps, social)
        };
        let indices = 0..self.tracks.len();
        let rows: Vec<_> = if indices.len() >= 64 {
            indices.into_par_iter().map(row).collect()
        } else {
            indices.map(row).collect()
        };
        let mut risks = Vec::new();
        let mut overlaps = Vec::new();
        let mut social = Vec::new();
        for (contacts, intersections, pairs) in rows {
            social.extend(pairs);
            risks.extend(contacts);
            overlaps.extend(intersections);
        }
        Ok(Output {
            metric: self.metric,
            modes: if self.metric {
                self.tracks
                    .iter()
                    .filter_map(|t| t.bank.as_ref().map(|b| b.weights))
                    .collect()
            } else {
                vec![]
            },
            matches: self.tracks.iter().map(|tr| tr.detection).collect(),
            overlaps,
            tracks: self.tracks.iter().map(Track::state).collect(),
            tubes,
            risks,
            social,
        })
    }
}

// Conservative bounds include all intermediate knots of each nonlinear path.
struct Bounds {
    lo: [f64; 2],
    hi: [f64; 2],
    width: f64,
}
impl Bounds {
    fn new(t: &Track, path: &Tube) -> Self {
        let p = [t.x[0], t.y[0]];
        let mut b = Self {
            lo: p,
            hi: p,
            width: 0.,
        };
        for &(x, z, w) in path {
            b.lo[0] = b.lo[0].min(x);
            b.lo[1] = b.lo[1].min(z);
            b.hi[0] = b.hi[0].max(x);
            b.hi[1] = b.hi[1].max(z);
            b.width = b.width.max(w.unwrap_or_default());
        }
        b
    }
    fn gap(&self, b: &Self) -> f64 {
        (self.lo[0] - b.hi[0])
            .max(b.lo[0] - self.hi[0])
            .max(self.lo[1] - b.hi[1])
            .max(b.lo[1] - self.hi[1])
    }
}

// Earliest swept-disc contact on piecewise linear segments, including between samples.
fn contact(a: &Track, b: &Track, ta: &Tube, tb: &Tube, r: f64, dt: f64) -> Option<f64> {
    let (mut x, mut y) = (a.x[0] - b.x[0], a.y[0] - b.y[0]);
    let mut c = x * x + y * y - r * r;
    if c <= 0. {
        return Some(0.);
    }
    let h = dt * ta.len() as f64;
    let bound =
        |s: [f64; 3], t: [f64; 3]| r + h * (s[1] - t[1]).abs() + 0.5 * h * h * (s[2] - t[2]).abs();
    if a.bank.is_none() && (x.abs() > bound(a.x, b.x) || y.abs() > bound(a.y, b.y)) {
        return None;
    }
    for (i, (u, v)) in ta.iter().zip(tb).enumerate() {
        let (nx, ny) = (u.0 - v.0, u.1 - v.1);
        let (dx, dy) = (nx - x, ny - y);
        let aa = dx * dx + dy * dy;
        let bb = x * dx + y * dy;
        let disc = bb * bb - aa * c;
        if bb < 0. && disc >= 0. {
            let f = c / (-bb + disc.sqrt());
            if f <= 1. {
                return Some((i as f64 + f) * dt);
            }
        }
        x = nx;
        y = ny;
        c = x * x + y * y - r * r;
        if c <= 0. {
            return Some((i + 1) as f64 * dt);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn finite_sample_rank() {
        assert_eq!(quantile((1..=20).map(f64::from).collect(), 0.05), Ok(20.));
        assert!(quantile(vec![1.; 18], 0.05).is_err());
        assert!(quantile(vec![f64::NAN; 100], 0.05).is_err());
    }
    #[test]
    fn constant_acceleration() {
        let mut t = Track::new(1, (0., 0.));
        for i in 1..=200 {
            let s = i as f64 / 20.;
            t.predict(0.05, false);
            t.correct((s * s, 3. * s));
        }
        assert!((t.at(1.).0 - 121.).abs() < 0.01);
        assert!((t.y[1] - 3.).abs() < 0.01);
    }
    #[test]
    fn between_frames() {
        let mut a = Track::new(1, (0., 0.));
        a.x[1] = 10.;
        let mut b = Track::new(2, (10., 0.));
        b.x[1] = -10.;
        assert_eq!(
            contact(
                &a,
                &b,
                &vec![(10., 0., None)],
                &vec![(0., 0., None)],
                2.,
                1.
            ),
            Some(0.4)
        );
    }
    #[test]
    fn missing_expiry() -> Result<(), &'static str> {
        let mut e = Engine::new(0.1, 30, 0.05, 5., 1., 1)?;
        e.update(vec![(1., 1.)])?;
        assert_eq!(e.update(vec![(0., f64::NAN)])?.tracks[0].7, 1);
        assert!(e.update(vec![])?.tracks.is_empty());
        Ok(())
    }
}
