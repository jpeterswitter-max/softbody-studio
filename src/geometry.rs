use crate::Vec3;

#[derive(Clone, Copy, Debug)]
enum Shape {
    Plane { normal: Vec3, offset: f64 },
    Sphere { center: Vec3, radius: f64 },
}

/// Analytic obstacle with a Coulomb friction coefficient. Negative distances are inside.
#[derive(Clone, Copy, Debug)]
pub struct Collider {
    shape: Shape,
    friction: f64,
}

impl Collider {
    /// Construct a plane at `unit_normal.dot(position) == offset`.
    pub fn plane(normal: Vec3, offset: f64, friction: f64) -> Result<Self, String> {
        let normal = normal
            .normalized()
            .ok_or("plane normal must be finite and nonzero")?;
        if !offset.is_finite() {
            return Err("plane offset must be finite".into());
        }
        Self::new(Shape::Plane { normal, offset }, friction)
    }

    pub fn sphere(center: Vec3, radius: f64, friction: f64) -> Result<Self, String> {
        if !center.is_finite() || !radius.is_finite() || radius <= 0.0 {
            return Err("sphere center must be finite and its radius positive and finite".into());
        }
        Self::new(Shape::Sphere { center, radius }, friction)
    }

    pub fn signed_distance_and_normal(self, position: Vec3) -> (f64, Vec3) {
        match self.shape {
            Shape::Plane { normal, offset } => (normal.dot(position) - offset, normal),
            Shape::Sphere { center, radius } => {
                let delta = position - center;
                let length = delta.length();
                let normal = if length.is_normal() {
                    delta / length
                } else {
                    Vec3::Z
                };
                (length - radius, normal)
            }
        }
    }

    pub fn friction(self) -> f64 {
        self.friction
    }

    pub(crate) fn sphere_data(self) -> Option<(Vec3, f64)> {
        match self.shape {
            Shape::Sphere { center, radius } => Some((center, radius)),
            Shape::Plane { .. } => None,
        }
    }

    // Detect outside-to-outside vertex tunnelling through a static sphere. Overlapping
    // endpoints are handled by the regular contact projection instead.
    pub(crate) fn sphere_sweep(self, from: Vec3, to: Vec3, margin: f64) -> Option<(Vec3, Vec3)> {
        let Shape::Sphere { center, radius } = self.shape else {
            return None;
        };
        let bound = radius + margin;
        let bound_squared = bound * bound;
        let start = from - center;
        let end = to - center;
        let start_squared = start.length_squared();
        if start_squared < bound_squared || end.length_squared() < bound_squared {
            return None;
        }
        let motion = end - start;
        let motion_squared = motion.length_squared();
        let approach = -start.dot(motion);
        let closest_time = approach / motion_squared;
        if !(0.0..1.0).contains(&closest_time) {
            return None;
        }
        let closest = start + motion * closest_time;
        let inset = bound_squared - closest.length_squared();
        if inset <= 0.0 || !inset.is_finite() {
            return None;
        }
        let entry =
            (start_squared - bound_squared) / (approach + inset.sqrt() * motion_squared.sqrt());
        let normal = (start + motion * entry).normalized()?;
        Some((center + normal * bound, normal))
    }

    fn new(shape: Shape, friction: f64) -> Result<Self, String> {
        if !friction.is_finite() || friction < 0.0 {
            return Err("friction must be finite and nonnegative".into());
        }
        Ok(Self { shape, friction })
    }
}

pub(crate) fn closest_segment_point(a: Vec3, b: Vec3, point: Vec3) -> (Vec3, f64) {
    let edge = b - a;
    let squared = edge.length_squared();
    let t = if squared > 0.0 {
        ((point - a).dot(edge) / squared).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (a + edge * t, t)
}

pub(crate) fn closest_segment_pair(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> (f64, f64) {
    let u = b - a;
    let v = d - c;
    let ab_cross_cd = u.cross(v);
    let determinant = ab_cross_cd.length_squared();
    // An unconstrained minimum inside both segments needs no endpoint comparison.
    if determinant > 0.0 {
        let separation = c - a;
        let s = separation.cross(v).dot(ab_cross_cd) / determinant;
        let t = separation.cross(u).dot(ab_cross_cd) / determinant;
        if (0.0..=1.0).contains(&s) && (0.0..=1.0).contains(&t) {
            return (s, t);
        }
    }
    // A constrained minimum lies on the boundary of the two-parameter square.
    [
        (0.0, closest_segment_point(c, d, a).1),
        (1.0, closest_segment_point(c, d, b).1),
        (closest_segment_point(a, b, c).1, 0.0),
        (closest_segment_point(a, b, d).1, 1.0),
    ]
    .into_iter()
    .map(|(s, t)| {
        let distance = ((a - c) + u * s - v * t).length_squared();
        (distance, s, t)
    })
    .min_by(|left, right| left.0.total_cmp(&right.0))
    .map(|(_, s, t)| (s, t))
    .expect("four boundary candidates")
}

pub(crate) fn closest_triangle_point(a: Vec3, b: Vec3, c: Vec3, point: Vec3) -> (Vec3, [f64; 3]) {
    let u = b - a;
    let v = c - a;
    let normal = u.cross(v);
    let normal_squared = normal.length_squared();
    if normal_squared > 0.0 {
        let offset = point - a;
        let beta = offset.cross(v).dot(normal) / normal_squared;
        let gamma = u.cross(offset).dot(normal) / normal_squared;
        let alpha = 1.0 - beta - gamma;
        if alpha >= 0.0 && beta >= 0.0 && gamma >= 0.0 {
            return (a + u * beta + v * gamma, [alpha, beta, gamma]);
        }
    }
    // The closest boundary point also covers coincident or collinear vertices.
    let (ab, t_ab) = closest_segment_point(a, b, point);
    let (bc, t_bc) = closest_segment_point(b, c, point);
    let (ca, t_ca) = closest_segment_point(c, a, point);
    [
        (ab, [1.0 - t_ab, t_ab, 0.0]),
        (bc, [0.0, 1.0 - t_bc, t_bc]),
        (ca, [t_ca, 0.0, 1.0 - t_ca]),
    ]
    .into_iter()
    .min_by(|left, right| {
        (left.0 - point)
            .length_squared()
            .total_cmp(&(right.0 - point).length_squared())
    })
    .expect("three edge candidates")
}

#[cfg(test)]
mod tests {
    use super::{closest_segment_pair, closest_triangle_point};
    use crate::{Collider, Vec3};

    #[test]
    fn detects_a_crossing_with_separated_endpoints() {
        let sphere = Collider::sphere(Vec3::ZERO, 0.5, 0.0).unwrap();
        let (point, normal) = sphere.sphere_sweep(-Vec3::X, Vec3::X, 0.1).unwrap();
        assert_eq!(normal, -Vec3::X);
        assert_eq!(point, Vec3::new(-0.6, 0.0, 0.0));
        assert!(
            sphere
                .sphere_sweep(Vec3::Y - Vec3::X, Vec3::Y + Vec3::X, 0.1)
                .is_none()
        );
        assert!(sphere.sphere_sweep(-Vec3::X, Vec3::ZERO, 0.1).is_none());
    }

    #[test]
    fn closest_segment_pair_covers_interior_parallel_and_point_features() {
        assert_eq!(
            closest_segment_pair(-Vec3::X, Vec3::X, -Vec3::Y + Vec3::Z, Vec3::Y + Vec3::Z),
            (0.5, 0.5)
        );
        let (s, t) = closest_segment_pair(Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::X + Vec3::Y);
        assert_eq!(s, t);
        let point = (Vec3::X + Vec3::Y) * 0.5;
        assert_eq!(
            closest_segment_pair(point, point, Vec3::ZERO, Vec3::X),
            (0.0, 0.5)
        );
    }

    #[test]
    fn closest_triangle_feature_handles_a_face_edge_and_degenerate_triangle() {
        let above = Vec3::new(0.2, 0.3, 2.0);
        let (point, weights) = closest_triangle_point(Vec3::ZERO, Vec3::X, Vec3::Y, above);
        assert_eq!(point, Vec3::new(0.2, 0.3, 0.0));
        assert_eq!(weights, [0.5, 0.2, 0.3]);
        let (edge, weights) =
            closest_triangle_point(Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::X + Vec3::Y);
        assert_eq!(edge, Vec3::new(0.5, 0.5, 0.0));
        assert_eq!(weights, [0.0, 0.5, 0.5]);
        let (line, _) = closest_triangle_point(Vec3::ZERO, Vec3::ZERO, Vec3::X, above);
        assert!((line.x - 0.2).abs() < 1e-14);
        assert_eq!(line.y, 0.0);
    }
}
