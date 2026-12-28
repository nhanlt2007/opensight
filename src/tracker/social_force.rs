//! Anticipatory repulsion in the road's X,Z plane. The reaction vector describes
//! avoidance demand. Never let simulated avoidance erase a nominal contact.
use super::{Track, Tube};

/// IDs, time of closest sampled approach, severity, repulsion on A (X,Z),
/// signed radial closing speed, heading cosine and optional swept contact TTC.
pub type Interaction = (u64, u64, f64, f64, f64, f64, f64, f64, Option<f64>);

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub enabled: bool,
    pub min_closing: f64,
    pub queue_speed: f64,
    pub margin: f64,
    pub threshold: f64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            enabled: true,
            min_closing: 1.5,
            queue_speed: 0.8,
            margin: 1.5,
            threshold: 0.48,
        }
    }
}

impl Config {
    pub fn validate(&self) -> Result<(), &'static str> {
        if !(0.0..=10.).contains(&self.queue_speed)
            || !(self.min_closing > 0. && self.min_closing <= 100.)
            || !(0.0..=5.).contains(&self.margin)
            || !(0.0..=1.).contains(&self.threshold)
        {
            return Err("require 0 <= queue_speed <= 10, 0 < min_closing <= 100, margin in [0,5], threshold in [0,1]");
        }
        Ok(())
    }
}

pub(super) struct Field {
    pub config: Config,
    pub diameter: f64,
    pub dt: f64,
}

impl Field {
    pub(super) fn evaluate(
        &self,
        a: &Track,
        b: &Track,
        ta: &Tube,
        tb: &Tube,
        contact: Option<f64>,
    ) -> Option<Interaction> {
        let c = self.config;
        if !c.enabled || a.missed != 0 || b.missed != 0 {
            return None;
        }
        let dx = a.x[0] - b.x[0];
        let dz = a.y[0] - b.y[0];
        let ux = a.x[1] - b.x[1];
        let uz = a.y[1] - b.y[1];
        let speed2 = ux * ux + uz * uz;
        let approach = -(dx * ux + dz * uz);
        let d2 = dx * dx + dz * dz;
        // Reject co-moving queues, diverging pairs, coincident points and
        // weak closure before any square roots or future-path scans.
        if speed2 <= c.queue_speed * c.queue_speed
            || d2 < 1e-8
            || approach <= 0.
            || approach * approach < d2 * c.min_closing * c.min_closing
        {
            return None;
        }
        let distance = d2.sqrt();
        let closing = approach / distance;
        let v1 = a.x[1] * a.x[1] + a.y[1] * a.y[1];
        let v2 = b.x[1] * b.x[1] + b.y[1] * b.y[1];
        let cosine = if v1.min(v2) > 0.25 {
            ((a.x[1] * b.x[1] + a.y[1] * b.y[1]) / (v1 * v2).sqrt()).clamp(-1., 1.)
        } else {
            0.
        };
        // Projected motion must also be locally plausible. A very wide ACI
        // tube on its own is insufficient to establish simultaneous occupancy.
        let mut best = f64::INFINITY;
        let mut eta = 0.;
        let mut overlap = false;
        for (k, (p, q)) in ta.iter().zip(tb).enumerate() {
            let t = (k + 1) as f64 * self.dt;
            if t > 1.5 + 1e-10 {
                break;
            }
            let separation = (p.0 - q.0).powi(2) + (p.1 - q.1).powi(2);
            if separation < best {
                best = separation;
                eta = t;
            }
            if t >= 0.5 - 1e-10 && !overlap {
                let width = self.diameter + p.2? + q.2?;
                overlap = separation <= width * width;
            }
        }
        if !overlap || best > (self.diameter + c.margin).powi(2) || best >= d2 || eta <= 0. {
            return None;
        }
        let gap = (best.sqrt() - self.diameter).max(0.);
        let urgency = contact.filter(|&t| t > 0. && t <= 1.5).unwrap_or(eta);
        // Bounded exponential potential at expected clearance. Relative speed
        // increases demand even when the approaching vehicle is directly behind.
        let angular = (1. - cosine) * 0.5;
        let demand = closing / (closing + 3.) * (0.75 + 0.5 * angular) * (-gap / 1.4).exp()
            / (1. + 0.25 * urgency);
        let magnitude = 6. * demand;
        let score = (1. - (-2. * demand).exp()).clamp(0., 1.);
        if score < c.threshold || !score.is_finite() {
            return None;
        }
        Some((
            a.id,
            b.id,
            eta,
            score,
            dx / distance * magnitude,
            dz / distance * magnitude,
            closing,
            cosine,
            contact,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn track(id: u64, x: f64, z: f64, vx: f64, vz: f64) -> Track {
        let mut a = Track::new(id, (x, z));
        a.x[1] = vx;
        a.y[1] = vz;
        a
    }
    fn field() -> Field {
        Field {
            config: Config::default(),
            diameter: 2.,
            dt: 0.1,
        }
    }
    fn path(a: &Track) -> Tube {
        (1..=15)
            .map(|i| {
                let t = i as f64 * 0.1;
                (a.x[0] + t * a.x[1], a.y[0] + t * a.y[1], Some(3.))
            })
            .collect()
    }
    #[test]
    fn convoy_and_idle_do_not_trigger() {
        for speed in [0., 1e-10, 8.] {
            let a = track(1, 0., 18., 0., speed);
            let b = track(2, 0., 21., 0., speed + 1e-10);
            assert!(field()
                .evaluate(&a, &b, &path(&a), &path(&b), None)
                .is_none());
        }
    }
    #[test]
    fn crossing_is_symmetric_and_anticipatory() {
        let a = track(1, -10., 20., 10., 0.);
        let b = track(2, 0., 10., 0., 10.);
        let c = field();
        let ab = c.evaluate(&a, &b, &path(&a), &path(&b), Some(0.86));
        let ba = c.evaluate(&b, &a, &path(&b), &path(&a), Some(0.86));
        assert!(ab.is_some() && ba.is_some());
        if let (Some(u), Some(v)) = (ab, ba) {
            assert_eq!(u.2, 1.);
            assert!(u.3 > 0.7 && u.4 < 0. && u.5 > 0.);
            assert_eq!(u.3, v.3);
            assert_eq!((u.4, u.5), (-v.4, -v.5));
        }
    }
    #[test]
    fn unreliable_geometry_and_off_window_overlap_are_suppressed() {
        let a = track(1, -3., 20., 12., 0.);
        let mut b = track(2, 3., 20., -12., 0.);
        let mut ta = path(&a);
        let tb = path(&b);
        let c = field();
        b.missed = 1;
        assert!(c.evaluate(&a, &b, &ta, &tb, Some(0.16)).is_none());
        b.missed = 0;
        for p in &mut ta {
            p.2 = None;
        }
        assert!(c.evaluate(&a, &b, &ta, &tb, Some(0.16)).is_none());
        for p in &mut ta {
            p.2 = Some(0.);
        }
        // They already passed by t=0.5. No overlap inside the required band.
        assert!(c.evaluate(&a, &b, &ta, &tb, Some(0.16)).is_none());
    }
    #[test]
    fn approach_beats_parallel_and_receding() {
        let a = track(1, 0., 30., 0., -10.);
        let b = track(2, 0., 10., 0., 10.);
        let mut f = field();
        assert!(f
            .evaluate(&a, &b, &path(&a), &path(&b), Some(0.9))
            .is_some());
        f.config.enabled = false;
        assert!(f
            .evaluate(&a, &b, &path(&a), &path(&b), Some(0.9))
            .is_none());
        let receding = track(1, 0., 30., 0., 20.);
        assert!(field()
            .evaluate(&receding, &b, &path(&receding), &path(&b), None)
            .is_none());
    }
}
