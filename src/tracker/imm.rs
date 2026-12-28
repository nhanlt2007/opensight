//! IMM-EKF on a shared Cartesian state [x,y,vx,vy,ax,ay,turn_rate] in SI units.
use super::{Point, Track, Tube};
use std::array::from_fn;
type V = [f64; 7];
type M = [V; 7];
const TRANSITION: [[f64; 3]; 3] = [
    [0.970, 0.016, 0.014],
    [0.045, 0.945, 0.010],
    [0.045, 0.010, 0.945],
];
const R: f64 = 0.04;

#[derive(Clone)]
struct Model {
    state: V,
    cov: M,
}
#[derive(Clone)]
pub(super) struct Bank {
    models: [Model; 3],
    pub weights: [f64; 3],
}

fn diag(d: V) -> M {
    from_fn(|i| from_fn(|j| if i == j { d[i] } else { 0. }))
}

// Fixed-size contiguous row updates allow LLVM to emit packed arithmetic.
fn product(a: &M, b: &M) -> M {
    from_fn(|i| {
        let mut out = [0.; 7];
        for (k, row) in b.iter().enumerate() {
            for (dest, x) in out.iter_mut().zip(row) {
                *dest += a[i][k] * x;
            }
        }
        out
    })
}
fn propagate(x: V, h: f64, mode: usize) -> (V, M) {
    let mut f = diag([1., 1., 1., 1., 0., 0., 0.]);
    let mut y = [x[0] + h * x[2], x[1] + h * x[3], x[2], x[3], 0., 0., 0.];
    f[0][2] = h;
    f[1][3] = h;
    if mode == 1 {
        for i in 0..2 {
            let a = x[4 + i].clamp(-10., 10.);
            y[i] += h * h * a / 2.;
            y[2 + i] += h * a;
            y[4 + i] = a;
            f[i][4 + i] = h * h / 2.;
            f[i + 2][4 + i] = h;
            f[i + 4][4 + i] = 1.;
        }
    } else if mode == 2 {
        // Rotate velocity exactly, trapezoidal integral of the curved position.
        let w = x[6].clamp(-1.5, 1.5);
        let (s, c) = (w * h).sin_cos();
        y[2] = c * x[2] - s * x[3];
        y[3] = s * x[2] + c * x[3];
        y[6] = w;
        f[2][2] = c;
        f[2][3] = -s;
        f[3][2] = s;
        f[3][3] = c;
        f[2][6] = -h * y[3];
        f[3][6] = h * y[2];
        f[6][6] = 1.;
        for i in 0..2 {
            y[i] = x[i] + h * (x[2 + i] + y[2 + i]) / 2.;
            for j in [2, 3, 6] {
                f[i][j] = (f[i][j] + h * f[2 + i][j]) / 2.;
            }
        }
    }
    (y, f)
}

impl Model {
    fn predict(&mut self, dt: f64, mode: usize) {
        let (state, f) = propagate(self.state, dt, mode);
        let ft = from_fn(|i| from_fn(|j| f[j][i]));
        let mut p = product(&product(&f, &self.cov), &ft);
        let q = [0.0003, 0.0003, 0.18, 0.18, 16., 16., 0.35];
        for i in 0..7 {
            p[i][i] += dt * q[i];
        }
        self.state = state;
        self.cov = p;
    }
    fn correct(&mut self, z: Point) -> f64 {
        // Conditional scalar observations are equivalent to a joint 2D
        // update for independent position noise. Accumulate log likelihood.
        let mut logp = 0.;
        for (axis, value) in [z.0, z.1].into_iter().enumerate() {
            let s = self.cov[axis][axis] + R;
            let residual = value - self.state[axis];
            logp -= 0.5 * (s.ln() + residual * residual / s);
            let row = self.cov[axis];
            for i in 0..7 {
                let k = row[i] / s;
                self.state[i] += k * residual;
                for (a, b) in self.cov[i].iter_mut().zip(row) {
                    *a -= k * b;
                }
            }
        }
        logp
    }
}
impl Bank {
    pub fn new(p: Point) -> Self {
        let prior = Model {
            state: [p.0, p.1, 0., 0., 0., 0., 0.],
            cov: diag([R, R, 225., 225., 25., 25., 0.5]),
        };
        Self {
            models: from_fn(|_| prior.clone()),
            weights: [0.7, 0.15, 0.15],
        }
    }
    pub fn mean(&self) -> V {
        from_fn(|j| {
            (0..3)
                .map(|i| self.weights[i] * self.models[i].state[j])
                .sum()
        })
    }
    pub fn predict(&mut self, dt: f64) {
        let prior = from_fn(|j| {
            (0..3)
                .map(|i| self.weights[i] * TRANSITION[i][j])
                .sum::<f64>()
        });
        self.models = from_fn(|j| {
            let mix: [f64; 3] = from_fn(|i| self.weights[i] * TRANSITION[i][j] / prior[j]);
            let state = from_fn(|k| (0..3).map(|i| mix[i] * self.models[i].state[k]).sum());
            let cov = from_fn(|a| {
                from_fn(|b| {
                    (0..3)
                        .map(|i| {
                            let m = &self.models[i];
                            mix[i]
                                * (m.cov[a][b] + (m.state[a] - state[a]) * (m.state[b] - state[b]))
                        })
                        .sum()
                })
            });
            let mut model = Model { state, cov };
            model.predict(dt, j);
            model
        });
        self.weights = prior;
    }
    pub fn correct(&mut self, z: Point) {
        let logs: [f64; 3] = from_fn(|i| self.weights[i].ln() + self.models[i].correct(z));
        let top = logs.into_iter().fold(f64::NEG_INFINITY, f64::max);
        let p = logs.map(|v| (v - top).exp());
        let sum = p.iter().sum::<f64>();
        self.weights = p.map(|v| v / sum);
    }
    pub fn forecast(
        &self,
        tracks: &[Track],
        id: u64,
        steps: usize,
        dt: f64,
        q: Option<f64>,
        normalized: bool,
    ) -> Tube {
        let mut states: [V; 3] = from_fn(|i| self.models[i].state);
        let mean = self.mean();
        let severity = (mean[4].hypot(mean[5]) / 6. + mean[6].abs() * 1.5).min(1.);
        let mut shift = [0.; 2];
        let mut drift = [0.; 2];
        let neighbors: Vec<_> = tracks
            .iter()
            .filter(|b| {
                b.id != id && b.missed == 0 && (mean[0] - b.x[0]).hypot(mean[1] - b.y[0]) < 12.
            })
            .collect();
        (1..=steps)
            .map(|k| {
                let t = k as f64 * dt;
                let mut pos = [0.; 2];
                for (j, x) in states.iter_mut().enumerate() {
                    let last = *x;
                    *x = propagate(last, dt, j).0;
                    if j == 1 && last[2] * x[2] + last[3] * x[3] < 0. {
                        x[2..6].fill(0.);
                    }
                    for i in 0..2 {
                        pos[i] += x[i] * self.weights[j];
                    }
                }
                let mut force = [0.; 2];
                for b in &neighbors {
                    let d = [
                        pos[0] + shift[0] - b.x[0] - t * b.x[1],
                        pos[1] + shift[1] - b.y[0] - t * b.y[1],
                    ];
                    let d2 = d[0] * d[0] + d[1] * d[1];
                    if (0.01..36.).contains(&d2) {
                        let r = d2.sqrt();
                        let k = (-r / 1.4).exp() * 2. / r;
                        for i in 0..2 {
                            force[i] += d[i] * k;
                        }
                    }
                }
                let moving = (mean[2].hypot(mean[3]) / 2.).min(1.);
                for i in 0..2 {
                    drift[i] += dt * force[i].clamp(-1.2, 1.2) * moving;
                    shift[i] += drift[i] * dt;
                    pos[i] += shift[i];
                }
                (
                    pos[0],
                    pos[1],
                    q.map(|v| {
                        if normalized {
                            let scale = super::metric_scale(mean[2].hypot(mean[3]), t);
                            v * scale * (1. + 0.12 * severity * t.min(1.))
                        } else {
                            v * (1. + t * t) * (1. + severity * t.min(1.))
                        }
                    }),
                )
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn follows_arc_and_brakes() {
        let mut turn = Bank::new((0., 0.));
        let mut brake = turn.clone();
        for i in 1..=75 {
            let t = i as f64 * 0.04;
            turn.predict(0.04);
            turn.correct((12. * (0.7 * t).sin(), 12. * (1. - (0.7 * t).cos())));
            brake.predict(0.04);
            brake.correct((21. * t - 3. * t * t, 0.));
        }
        assert!((turn.weights.iter().sum::<f64>() - 1.).abs() < 1e-9);
        assert!(turn.mean()[6] > 0.2);
        assert!(brake.mean()[4] < -1.);
        let path = turn.forecast(&[], 1, 50, 0.04, Some(1.), false);
        assert!(path[49].2 > Some(6.));
        assert!(path[49].0 < path[0].0);
    }
    #[test]
    fn neighbor_deflects_moving_forecast() {
        let mut b = Bank::new((0., 0.));
        for m in &mut b.models {
            m.state[3] = 3.;
        }
        let neighbor = Track::new(2, (1., 3.));
        assert!(b.forecast(&[neighbor], 1, 50, 0.04, None, false)[49].0 < -0.05);
    }
}
