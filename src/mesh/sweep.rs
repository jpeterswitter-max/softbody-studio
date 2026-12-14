use super::{Bounds, Children, Face, MeshCollider, MeshSweepHit, TRIANGLE_EDGES, TriangleMesh};
use crate::{Vec3, geometry::closest_triangle_point};

#[derive(Clone, Copy)]
struct Sweep {
    start: Vec3,
    end: Vec3,
    motion: Vec3,
    radius: f64,
}

impl Sweep {
    fn new(start: Vec3, end: Vec3, radius: f64) -> Option<Self> {
        let motion = end - start;
        (start.is_finite()
            && end.is_finite()
            && motion.is_finite()
            && motion != Vec3::ZERO
            && radius.is_finite()
            && radius >= 0.0)
            .then_some(Self {
                start,
                end,
                motion,
                radius,
            })
    }

    fn center(self, fraction: f64) -> Vec3 {
        // Evaluate from the nearer endpoint, avoiding cancellation at t = 0 or 1.
        let (base, fraction) = if fraction <= 0.5 {
            (self.start, fraction)
        } else {
            (self.end, fraction - 1.0)
        };
        Vec3::new(
            self.motion.x.mul_add(fraction, base.x),
            self.motion.y.mul_add(fraction, base.y),
            self.motion.z.mul_add(fraction, base.z),
        )
    }

    fn bounds_entry(self, bounds: Bounds, limit: f64) -> Option<f64> {
        let axes = [
            (
                self.start.x,
                self.end.x,
                self.motion.x,
                bounds.min.x,
                bounds.max.x,
            ),
            (
                self.start.y,
                self.end.y,
                self.motion.y,
                bounds.min.y,
                bounds.max.y,
            ),
            (
                self.start.z,
                self.end.z,
                self.motion.z,
                bounds.min.z,
                bounds.max.z,
            ),
        ];
        let mut lo = 0.0_f64;
        let mut hi = limit;
        for (start, end, motion, min, max) in axes {
            // Include the initial shell tolerance and roundoff in the slab calculations.
            let scale = max
                .abs()
                .max(min.abs())
                .max(start.abs())
                .max(end.abs())
                .max(self.radius);
            let margin = self.radius + scale * (32.0 * f64::EPSILON);
            let min = min - margin;
            let max = max + margin;
            if motion == 0.0 {
                if !(min..=max).contains(&start) {
                    return None;
                }
                continue;
            }
            let a = (min - start) / motion;
            let b = (max - start) / motion;
            lo = lo.max(a.min(b));
            hi = hi.min(a.max(b));
            if lo > hi {
                return None;
            }
        }
        Some(lo)
    }
}

impl MeshCollider {
    pub(crate) fn has_velocity(&self) -> bool {
        self.linear_velocity != Vec3::ZERO || self.angular_velocity != Vec3::ZERO
    }

    /// Query the sphere's first contact while holding the mesh pose fixed.
    /// A sphere touching or overlapping at the start only hits when entering.
    /// Tangent motion from an existing contact can slide along the surface.
    pub(crate) fn sweep_sphere(&self, start: Vec3, end: Vec3, radius: f64) -> Option<MeshSweepHit> {
        let sweep = Sweep::new(self.to_local(start), self.to_local(end), radius)?;
        let root = self.mesh.nodes.len() - 1;
        let entry = sweep.bounds_entry(self.mesh.nodes[root].bounds, 1.0)?;
        let mut best = None;
        self.mesh.search_sweep(root, entry, sweep, &mut best);
        let mut hit = best?;
        if let Some(rotation) = self.rotation {
            hit.point = rotation.rotate(hit.point);
            hit.normal = rotation.rotate(hit.normal).normalized()?;
        }
        hit.point += self.translation;
        hit.point.is_finite().then_some(hit)
    }
}

impl TriangleMesh {
    fn search_sweep(
        &self,
        node_index: usize,
        entry: f64,
        sweep: Sweep,
        best: &mut Option<MeshSweepHit>,
    ) {
        let limit = best.map_or(1.0, |hit| hit.fraction);
        if entry > limit {
            return;
        }
        match self.nodes[node_index].children {
            Children::Leaf { start, len } => {
                for &index in &self.order[start..start + len] {
                    let face = self.faces[index];
                    let limit = best.map_or(1.0, |hit| hit.fraction);
                    if sweep.bounds_entry(face.bounds, limit).is_none() {
                        continue;
                    }
                    if let Some(candidate) = triangle_sweep(sweep, face, index, limit) {
                        if best.is_none_or(|hit| {
                            candidate.fraction < hit.fraction
                                || (candidate.fraction == hit.fraction
                                    && candidate.triangle < hit.triangle)
                        }) {
                            *best = Some(candidate);
                        }
                    }
                }
            }
            Children::Branch { left, right } => {
                let mut children = [left, right].map(|index| {
                    sweep
                        .bounds_entry(self.nodes[index].bounds, limit)
                        .map(|entry| (index, entry))
                });
                if let [Some((_, left)), Some((_, right))] = children {
                    if right < left {
                        children.swap(0, 1);
                    }
                }
                for (index, entry) in children.into_iter().flatten() {
                    self.search_sweep(index, entry, sweep, best);
                }
            }
        }
    }
}

fn length(v: Vec3) -> f64 {
    let squared = v.length_squared();
    if squared.is_normal() {
        squared.sqrt()
    } else {
        v.x.hypot(v.y).hypot(v.z)
    }
}

fn max_component(v: Vec3) -> f64 {
    v.x.abs().max(v.y.abs()).max(v.z.abs())
}

fn in_face(point: Vec3, vertices: [Vec3; 3], normal: Vec3) -> bool {
    TRIANGLE_EDGES.into_iter().all(|(i, j)| {
        let a = vertices[i];
        (vertices[j] - a).cross(point - a).dot(normal) >= 0.0
    })
}

fn projected_point(point: Vec3, normal: Vec3) -> Vec3 {
    point - normal * point.dot(normal)
}

fn face_hit(
    sweep: Sweep,
    vertices: [Vec3; 3],
    normal: Vec3,
    limit: f64,
) -> Option<(f64, Vec3, Vec3)> {
    let rate = sweep.motion.dot(normal);
    if rate == 0.0 {
        return None;
    }
    let entry_normal = if rate < 0.0 { normal } else { -normal };
    let fraction = (sweep.start.dot(entry_normal) - sweep.radius) / rate.abs();
    if !(0.0..=limit).contains(&fraction) {
        return None;
    }
    if fraction == 0.0 && rate.abs() <= length(sweep.motion) * (16.0 * f64::EPSILON) {
        return None;
    }
    let witness = projected_point(sweep.center(fraction), normal);
    in_face(witness, vertices, normal).then_some((fraction, witness, entry_normal))
}

// A line hits a round feature when its closest approach is within the radius.
// Edge cylinders use this same calculation in the plane perpendicular to the edge.
fn round_entry(offset: Vec3, motion: Vec3, radius: f64, limit: f64) -> Option<f64> {
    let speed = length(motion);
    if speed == 0.0 {
        return None;
    }
    let direction = motion / speed;
    let along = -offset.dot(direction);
    if along <= 0.0 {
        return None;
    }
    let offset_length = length(offset);
    let gap = offset_length - radius;
    let miss = length(offset.cross(direction));
    if gap < 0.0 || miss > radius {
        return None;
    }
    let half_chord = (radius - miss).sqrt() * (radius + miss).sqrt();
    // Rationalize the near root to retain precision close to the starting shell.
    let distance = if half_chord > 0.5 * along {
        gap * ((offset_length + radius) / (along + half_chord))
    } else {
        along - half_chord
    };
    let fraction = distance / speed;
    (0.0..=limit).contains(&fraction).then_some(fraction)
}

fn triangle_sweep(sweep: Sweep, face: Face, triangle: usize, limit: f64) -> Option<MeshSweepHit> {
    let origin = face.vertices[0];
    let relative = [
        sweep.start - origin,
        sweep.end - origin,
        face.vertices[1] - origin,
        face.vertices[2] - origin,
    ];
    if relative.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let extent = relative
        .into_iter()
        .map(max_component)
        .fold(sweep.radius, f64::max);
    let scale = if (1e-60..=1e60).contains(&extent) {
        1.0
    } else {
        extent
    };
    let [start, end, b, c] = relative.map(|value| value / scale);
    let sweep = Sweep::new(start, end, sweep.radius / scale)?;
    let vertices = [Vec3::ZERO, b, c];
    let normal = face.normal;
    let hit = if sweep.radius > 0.0 {
        rounded_triangle_hit(sweep, vertices, normal, limit)
    } else {
        face_hit(sweep, vertices, normal, limit)
    }?;
    let (fraction, witness, normal) = hit;
    let point = origin + witness * scale;
    point.is_finite().then_some(MeshSweepHit {
        fraction,
        point,
        normal,
        triangle,
    })
}

fn rounded_triangle_hit(
    sweep: Sweep,
    vertices: [Vec3; 3],
    normal: Vec3,
    limit: f64,
) -> Option<(f64, Vec3, Vec3)> {
    let [a, b, c] = vertices;
    let projection = projected_point(sweep.start, normal);
    let initial_witness = if in_face(projection, vertices, normal) {
        projection
    } else {
        closest_triangle_point(a, b, c, sweep.start).0
    };
    let offset = sweep.start - initial_witness;
    let distance = length(offset);
    if distance <= sweep.radius * (1.0 + 16.0 * f64::EPSILON) {
        let entry_normal = offset.normalized().unwrap_or_else(|| {
            if sweep.motion.dot(normal) < 0.0 {
                normal
            } else {
                -normal
            }
        });
        let inward = sweep.motion.dot(entry_normal) < -length(sweep.motion) * (16.0 * f64::EPSILON);
        return inward.then_some((0.0, initial_witness, entry_normal));
    }

    // The offset is the union of the face prism, cylinders along its finite edges,
    // and spheres at its vertices. A side entry into the prism or an axial entry
    // into a cylinder already touches its adjacent round feature.
    let mut best = face_hit(sweep, vertices, normal, limit);
    for (i, j) in TRIANGLE_EDGES {
        let start = vertices[i];
        let edge = vertices[j] - start;
        let edge_length = length(edge);
        if edge_length == 0.0 {
            continue;
        }
        let axis = edge / edge_length;
        let bound = best.map_or(limit, |hit| hit.0);
        let Some(fraction) = round_entry(
            axis.cross(sweep.start - start),
            axis.cross(sweep.motion),
            sweep.radius,
            bound,
        ) else {
            continue;
        };
        let center = sweep.center(fraction);
        let along = (center - start).dot(axis);
        if (0.0..=edge_length).contains(&along) {
            let witness = start + axis * along;
            if let Some(radial) = (center - witness).normalized() {
                best = Some((fraction, witness, radial));
            }
        }
    }
    for vertex in vertices {
        let bound = best.map_or(limit, |hit| hit.0);
        if let Some(fraction) = round_entry(sweep.start - vertex, sweep.motion, sweep.radius, bound)
        {
            if let Some(radial) = (sweep.center(fraction) - vertex).normalized() {
                best = Some((fraction, vertex, radial));
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn triangle(indices: [usize; 3]) -> MeshCollider {
        let mesh = TriangleMesh::new(vec![Vec3::ZERO, Vec3::X, Vec3::Y], vec![indices]).unwrap();
        MeshCollider::new(Arc::new(mesh), Vec3::ZERO, 0.0).unwrap()
    }

    fn near(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 2e-14,
            "{actual:?} != {expected:?}"
        );
    }

    fn near_vec(actual: Vec3, expected: Vec3) {
        assert!(
            length(actual - expected) < 2e-14,
            "{actual:?} != {expected:?}"
        );
    }

    #[test]
    fn two_sided_thin_wall_crossing_is_independent_of_winding() {
        let witness = Vec3::new(0.25, 0.25, 0.0);
        for indices in [[0, 1, 2], [0, 2, 1]] {
            let mesh = triangle(indices);
            for normal in [Vec3::Z, -Vec3::Z] {
                for radius in [0.0, 0.125] {
                    let hit = mesh
                        .sweep_sphere(witness + normal, witness - normal, radius)
                        .unwrap();
                    near(hit.fraction, (1.0 - radius) * 0.5);
                    near_vec(hit.point, witness);
                    near_vec(hit.normal, normal);
                    assert_eq!(hit.triangle, 0);
                }
            }
            let edge = Vec3::X * 0.5;
            assert!(
                mesh.sweep_sphere(edge + Vec3::Z, edge - Vec3::Z, 0.0)
                    .is_some()
            );
            assert!(mesh.sweep_sphere(witness, witness + Vec3::X, 0.0).is_none());
            let hit = mesh.sweep_sphere(witness, witness - Vec3::Z, 0.0).unwrap();
            assert_eq!(hit.fraction, 0.0);
            near_vec(hit.normal, Vec3::Z);
        }
    }

    #[test]
    fn radius_only_sweeps_hit_an_edge_bevel_and_a_vertex_cap() {
        let mesh = triangle([0, 1, 2]);
        for (start, end, witness, normal, t) in [
            (
                Vec3::new(0.5, -0.15, 0.8),
                Vec3::new(0.5, -0.15, -0.8),
                Vec3::X * 0.5,
                Vec3::new(0.0, -0.6, 0.8),
                0.375,
            ),
            (
                Vec3::new(-0.12, -0.16, 0.8),
                Vec3::new(-0.12, -0.16, -0.8),
                Vec3::ZERO,
                Vec3::new(-0.48, -0.64, 0.6),
                0.40625,
            ),
            (
                Vec3::new(-1.0, 0.25, 0.25),
                Vec3::new(0.25, 0.25, 0.25),
                Vec3::Y * 0.25,
                Vec3::Z,
                0.8,
            ),
        ] {
            assert!(mesh.sweep_sphere(start, end, 0.0).is_none());
            let hit = mesh.sweep_sphere(start, end, 0.25).unwrap();
            near(hit.fraction, t);
            near_vec(hit.point, witness);
            near_vec(hit.normal, normal);
            near_vec(
                hit.point + hit.normal * 0.25,
                start + (end - start) * hit.fraction,
            );
        }
    }

    #[test]
    fn shell_and_initial_overlap_block_inward_motion_and_allow_sliding() {
        let mesh = triangle([0, 1, 2]);
        for z in [0.25, 0.1, 0.0] {
            let center = Vec3::new(0.25, 0.25, z);
            let hit = mesh.sweep_sphere(center, center - Vec3::Z, 0.25).unwrap();
            assert_eq!(hit.fraction, 0.0);
            near_vec(hit.normal, Vec3::Z);
            near_vec(hit.point, Vec3::new(0.25, 0.25, 0.0));
            assert!(
                mesh.sweep_sphere(center, center + Vec3::X * 0.25, 0.25)
                    .is_none()
            );
            if z > 0.0 {
                assert!(mesh.sweep_sphere(center, center + Vec3::Z, 0.25).is_none());
            }
        }
        let center = Vec3::new(0.5, -0.15, 0.2);
        let hit = mesh.sweep_sphere(center, center - Vec3::Z, 0.25).unwrap();
        assert_eq!(hit.fraction, 0.0);
        near_vec(hit.normal, Vec3::new(0.0, -0.6, 0.8));
        assert!(
            mesh.sweep_sphere(center, center + Vec3::X * 0.25, 0.25)
                .is_none()
        );
    }

    #[test]
    fn fixed_pose_rotates_witness_and_entry_normal() {
        let local = triangle([0, 1, 2]);
        let offset = Vec3::new(0.2, -0.4, 0.8);
        let world = MeshCollider::with_pose(local.mesh, offset, [1.0, 0.0, 1.0, 0.0], 0.0).unwrap();
        let witness = offset + Vec3::new(0.0, 0.2, -0.3);
        let hit = world
            .sweep_sphere(witness + Vec3::X, witness - Vec3::X * 3.0, 0.2)
            .unwrap();
        near(hit.fraction, 0.2);
        near_vec(hit.point, witness);
        near_vec(hit.normal, Vec3::X);
        let center = hit.point + hit.normal * 0.2;
        assert!(
            world
                .sweep_sphere(center, center + Vec3::Y * 0.2, 0.2)
                .is_none()
        );
        assert!(!world.has_velocity());
        assert!(
            world
                .with_velocity(Vec3::ZERO, Vec3::X)
                .unwrap()
                .has_velocity()
        );
    }

    #[test]
    fn traversal_returns_the_earliest_face_and_breaks_ties_by_authored_index() {
        let mut points = Vec::new();
        let mut indices = Vec::new();
        for (i, z) in [-0.4, 0.6, 0.2, -0.2, 0.0, 0.6, 0.1, -0.7, -0.5]
            .into_iter()
            .enumerate()
        {
            points.extend([Vec3::ZERO, Vec3::X, Vec3::Y].map(|v| v + Vec3::Z * z));
            let k = 3 * i;
            indices.push(if i % 2 == 0 {
                [k, k + 1, k + 2]
            } else {
                [k, k + 2, k + 1]
            });
        }
        let mesh = MeshCollider::new(
            Arc::new(TriangleMesh::new(points, indices).unwrap()),
            Vec3::ZERO,
            0.0,
        )
        .unwrap();
        let from = Vec3::new(0.2, 0.2, 1.0);
        let to = Vec3::new(0.2, 0.2, -1.0);
        let hit = mesh.sweep_sphere(from, to, 0.1).unwrap();
        assert_eq!(hit.triangle, 1);
        near(hit.fraction, 0.15);
        near_vec(hit.point, Vec3::new(0.2, 0.2, 0.6));
        assert_eq!(mesh.sweep_sphere(to, from, 0.1).unwrap().triangle, 7);
    }

    #[test]
    fn bvh_sweeps_match_unpruned_hits_and_independent_segment_distance() {
        let mut samples = 3_u64;
        let mut scalar = || {
            samples = samples.wrapping_mul(6364136223846793005).wrapping_add(1);
            (samples >> 11) as f64 / (1_u64 << 53) as f64 * 2.0 - 1.0
        };
        let mut points = Vec::new();
        let mut indices = Vec::new();
        for i in 0..17 {
            let p = Vec3::new(scalar(), scalar(), scalar() * 0.6);
            points.extend([
                p,
                p + Vec3::new(0.7, scalar() * 0.4, scalar() * 0.2),
                p + Vec3::new(scalar() * 0.4, 0.6, scalar() * 0.2),
            ]);
            indices.push([3 * i, 3 * i + 1, 3 * i + 2]);
        }
        let mesh = MeshCollider::new(
            Arc::new(TriangleMesh::new(points, indices).unwrap()),
            Vec3::ZERO,
            0.0,
        )
        .unwrap();
        let mut crossings = 0;
        for _ in 0..256 {
            let start = Vec3::new(scalar() * 3.0, scalar() * 3.0, 1.5);
            let end = Vec3::new(scalar() * 3.0, scalar() * 3.0, -1.5);
            let radius = (scalar() + 1.0) * 0.125;
            let sweep = Sweep::new(start, end, radius).unwrap();
            let actual = mesh.sweep_sphere(start, end, radius);
            let unpruned = mesh
                .mesh
                .faces
                .iter()
                .enumerate()
                .filter_map(|(index, &face)| triangle_sweep(sweep, face, index, 1.0))
                .min_by(|left, right| {
                    left.fraction
                        .total_cmp(&right.fraction)
                        .then(left.triangle.cmp(&right.triangle))
                });
            assert_eq!(actual, unpruned);

            let closest = mesh.nearest_segment([start, end], f64::INFINITY).unwrap();
            assert_eq!(actual.is_some(), closest.distance <= radius);
            if let Some(hit) = actual {
                crossings += 1;
                let center = sweep.center(hit.fraction);
                let [a, b, c] = mesh.mesh.faces[hit.triangle].vertices;
                let expected = closest_triangle_point(a, b, c, center).0;
                near_vec(hit.point, expected);
                near_vec(center, hit.point + hit.normal * radius);
            }
        }
        assert!(crossings > 20 && crossings < 236);
    }

    #[test]
    fn finite_extreme_scales_and_invalid_queries_are_handled() {
        for scale in [1e-100, 1e100] {
            let points = [Vec3::ZERO, Vec3::X, Vec3::Y].map(|v| v * scale);
            let mesh = TriangleMesh::new(points.to_vec(), vec![[0, 1, 2]]).unwrap();
            let mesh = MeshCollider::new(Arc::new(mesh), Vec3::ZERO, 0.0).unwrap();
            let start = Vec3::new(0.25, 0.25, 0.8) * scale;
            let end = Vec3::new(0.25, 0.25, -0.8) * scale;
            let hit = mesh.sweep_sphere(start, end, scale * 0.2).unwrap();
            near(hit.fraction, 0.375);
            near_vec(hit.normal, Vec3::Z);
            near_vec(hit.point / scale, Vec3::new(0.25, 0.25, 0.0));
        }
        let mesh = triangle([0, 1, 2]);
        for radius in [f64::NAN, f64::INFINITY, -0.1] {
            assert!(mesh.sweep_sphere(Vec3::Z, -Vec3::Z, radius).is_none());
        }
        let huge = Vec3::Z * f64::MAX;
        assert!(mesh.sweep_sphere(huge, -huge, 0.1).is_none());
        assert!(
            mesh.sweep_sphere(Vec3::Z * f64::NAN, -Vec3::Z, 0.1)
                .is_none()
        );
        assert!(mesh.sweep_sphere(Vec3::Z, Vec3::Z, 0.1).is_none());
    }
}
