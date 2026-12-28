//! Same-lane approximation in the follower's ground-plane coordinate frame.
use super::State;
use std::collections::HashMap;

// follower, leader, contact time, initial clearance, closing speed, contact x/z
pub type Rear = (u64, u64, f64, f64, f64, f64, f64);
const HORIZON: f64 = 1.5;
const LENGTH: f64 = 4.2;

fn travel(v: f64, brake: f64, t: f64) -> f64 {
    let tau = if brake > 0. { t.min(v / brake) } else { t };
    tau * (v - 0.5 * brake * tau)
}

fn contact(gap: f64, v: f64, w: f64, a: f64, b: f64) -> Option<f64> {
    // Relative displacement is monotone between stops and equal-speed instants.
    let remaining = |t: f64| gap + travel(w, b, t) - travel(v, a, t);
    let mut ends = [HORIZON; 4];
    for (slot, time) in ends.iter_mut().zip([v / a, w / b, (v - w) / (a - b)]) {
        if time > 0. && time < HORIZON {
            *slot = time;
        }
    }
    ends.sort_by(f64::total_cmp);
    let mut left = 0.;
    for mut right in ends {
        if remaining(right) <= 0. {
            for _ in 0..28 {
                let mid = (left + right) * 0.5;
                if remaining(mid) > 0. {
                    left = mid;
                } else {
                    right = mid;
                }
            }
            return Some(right);
        }
        left = right;
    }
    None
}

pub fn conflicts(states: &[State], brakes: &HashMap<u64, f64>) -> Vec<Rear> {
    let mut out = Vec::new();
    // Only IDs supplied by the temporal validator are eligible. Zero means coasting.
    let valid = |s: &&State| s.7 == 0 && brakes.get(&s.0).is_some_and(|b| (0.0..=10.).contains(b));
    // Validate the lookup once per observation instead of once per ordered pair.
    let observed: Vec<_> = states.iter().filter(valid).collect();
    for &f in &observed {
        let v = f.3.hypot(f.4);
        if !(4.0..=60.).contains(&v) {
            continue;
        }
        let (x, z) = (f.3 / v, f.4 / v);
        let mut closest = None;
        let mut limit = v * HORIZON;
        for &l in &observed {
            let (dx, dz) = (l.1 - f.1, l.2 - f.2);
            let gap = x * dx + z * dz - LENGTH;
            let offset = x * dz - z * dx;
            if gap <= 0. || gap > limit || offset.abs() > 1.45 {
                continue;
            }
            let w = x * l.3 + z * l.4;
            let speed = l.3.hypot(l.4);
            if speed > 60. || (speed > 1. && w < 0.94 * speed) {
                continue;
            }
            limit = gap;
            closest = Some((l, gap, offset, w.max(0.)));
        }
        let Some((l, gap, offset, w)) = closest else {
            continue;
        };
        let (a, b) = (brakes[&f.0], brakes[&l.0]);
        if v - w < 2. && b < 4. {
            continue;
        }
        if let Some(t) = contact(gap, v, w, a, b) {
            let lateral = offset + (x * l.4 - z * l.3) * t;
            if t > 0.05 && t < HORIZON && lateral.abs() < 1.6 {
                let d = travel(v, a, t) + LENGTH * 0.5;
                out.push((
                    f.0,
                    l.0,
                    t,
                    gap,
                    v - w,
                    f.1 + x * d - z * lateral * 0.5,
                    f.2 + z * d + x * lateral * 0.5,
                ));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    fn car(id: u64, z: f64, v: f64) -> State {
        (id, 0., z, 0., v, 0., 0., 0)
    }
    #[test]
    fn braking_and_stops() {
        let states = [car(1, 10., 15.), car(2, 18.2, 15.)];
        let mut b = HashMap::from([(1, 0.), (2, 0.)]);
        assert!(conflicts(&states, &b).is_empty());
        b.insert(2, 8.);
        let pairs = conflicts(&states, &b);
        assert_eq!(pairs.len(), 1);
        assert!((pairs[0].2 - 1.).abs() < 1e-7);
        b.insert(1, 8.);
        assert!(conflicts(&states, &b).is_empty());
        assert!((travel(2., 8., 1.5) - 0.25).abs() < 1e-8);
        assert!(contact(3., 4., 0., 8., 0.).is_none());
        // Short contact before the follower slows to the leader's speed.
        assert!(contact(1., 12., 7., 10., 0.).is_some());
    }
    #[test]
    fn rear_only_and_observed() {
        let mut cars = [car(1, 10., 16.), car(2, 24.2, 6.)];
        let b = HashMap::from([(1, 0.), (2, 0.)]);
        assert!((conflicts(&cars, &b)[0].2 - 1.).abs() < 1e-7);
        assert!(conflicts(&cars, &HashMap::new()).is_empty());
        cars[1].1 = 3.;
        assert!(conflicts(&cars, &b).is_empty());
        cars[1].1 = 0.;
        cars[1].7 = 1;
        assert!(conflicts(&cars, &b).is_empty());
        cars[1] = car(2, 24.2, -6.);
        assert!(conflicts(&cars, &b).is_empty());
        cars[0] = car(1, 10., 0.1);
        cars[1] = car(2, 15., 0.);
        assert!(conflicts(&cars, &b).is_empty());
    }
}
