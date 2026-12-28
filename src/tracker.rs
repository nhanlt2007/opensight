//! Isotropic, independent axes share a single 3x3 covariance.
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
}
impl Track {
    fn new(id: u64, (x, y): Point) -> Self {
        Self {
            id,
            x: [x, 0., 0.],
            y: [y, 0., 0.],
            p: [[1., 0., 0.], [0., 10000., 0.], [0., 0., 100.]],
            missed: 0,
        }
    }
    fn predict(&mut self, dt: f64) {
        let f = [[1., dt, dt * dt / 2.], [0., 1., dt], [0., 0., 1.]];
        self.x = f.map(|row| dot(row, self.x));
        self.y = f.map(|row| dot(row, self.y));
        let fp = mul(f, self.p);
        // Discrete independent jerk perturbations.
        let g = [dt.powi(3) / 6., dt * dt / 2., dt];
        self.p = from_fn(|i| from_fn(|j| dot(fp[i], f[j]) + 25. * g[i] * g[j]));
        self.missed += 1;
    }
    fn correct(&mut self, (x, y): Point) {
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
    pub tracks: Vec<State>,
    pub tubes: Vec<Tube>,
    pub risks: Vec<Risk>,
}

pub struct Engine {
    pub dt: f64,
    pub steps: usize,
    pub alpha: f64,
    pub q: Option<f64>,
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
    pub fn update(&mut self, mut pts: Vec<Point>) -> Result<Output, &'static str> {
        if pts.len() > MAX_TRACKS {
            return Err("at most 2048 detections per frame");
        }
        pts.retain(|&(x, y)| x.abs() <= 1e9 && y.abs() <= 1e9);
        let mut tracks = self.tracks.clone();
        let mut edges = Vec::new();
        for (i, tr) in tracks.iter_mut().enumerate() {
            tr.predict(self.dt);
            for (j, &(x, y)) in pts.iter().enumerate() {
                let d = (x - tr.x[0]).powi(2) + (y - tr.y[0]).powi(2);
                if d <= self.gate * self.gate {
                    edges.push((d, i, j));
                }
            }
        }
        // Global gated greedy matching. Break ties deterministically.
        edges.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        let mut used = vec![false; pts.len()];
        for (_, i, j) in edges {
            if tracks[i].missed > 0 && !used[j] {
                tracks[i].correct(pts[j]);
                used[j] = true;
            }
        }
        tracks.retain(|t| t.missed <= self.max_missing);
        let mut next = self.next_id;
        for (p, taken) in pts.into_iter().zip(used) {
            if !taken {
                if tracks.len() == MAX_TRACKS {
                    return Err("too many active tracks; lower max_missing or increase gate");
                }
                tracks.push(Track::new(next, p));
                next = next.checked_add(1).ok_or("ID overflow")?;
            }
        }
        self.tracks = tracks;
        self.next_id = next;
        let tubes: Vec<Tube> = self
            .tracks
            .iter()
            .map(|tr| {
                (1..=self.steps)
                    .map(|i| {
                        let t = i as f64 * self.dt;
                        let (x, y) = tr.at(t);
                        (x, y, self.q.map(|q| q * (1. + t * t)))
                    })
                    .collect()
            })
            .collect();
        let horizon = self.dt * self.steps as f64;
        let row = |i: usize| {
            let mut hits = Vec::new();
            let a = &self.tracks[i];
            for (j, b) in self.tracks.iter().enumerate().skip(i + 1) {
                if let Some(t) = contact(a, b, &tubes[i], &tubes[j], 2. * self.radius, self.dt) {
                    hits.push((a.id, b.id, t, 1. / (1. + t / horizon)));
                }
            }
            hits
        };
        let indices = 0..self.tracks.len();
        let risks = if indices.len() >= 64 {
            indices
                .into_par_iter()
                .map(row)
                .collect::<Vec<_>>()
                .into_iter()
                .flatten()
                .collect()
        } else {
            indices.flat_map(row).collect()
        };
        Ok(Output {
            tracks: self.tracks.iter().map(Track::state).collect(),
            tubes,
            risks,
        })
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
    if x.abs() > bound(a.x, b.x) || y.abs() > bound(a.y, b.y) {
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
            t.predict(0.05);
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
