use super::{
    Bounds, Candidate, Children, Face, MeshCollider, MeshSurfaceError, MeshSurfaceHit,
    TriangleMesh, closest_triangles,
};
use crate::Vec3;

mod support;

const ADVANCE_LIMIT: usize = 64;
// Pair-local coordinates are divided by their largest magnitude.
const ROUND_OFF: f64 = 64.0 * f64::EPSILON;
const SHELL_TOLERANCE: f64 = 4.0 * ROUND_OFF;

#[derive(Clone, Copy)]
struct SurfaceSweep {
    start: [Vec3; 3],
    end: [Vec3; 3],
    radius: f64,
}

impl SurfaceSweep {
    fn new(start: [Vec3; 3], end: [Vec3; 3], radius: f64) -> Result<Self, MeshSurfaceError> {
        if !radius.is_finite()
            || radius < 0.0
            || start
                .iter()
                .zip(end)
                .any(|(&a, b)| !a.is_finite() || !b.is_finite() || !(b - a).is_finite())
        {
            return Err(MeshSurfaceError::Numerical);
        }
        Ok(Self { start, end, radius })
    }

    fn sample(self, time: f64) -> [Vec3; 3] {
        let (base, time) = if time <= 0.5 {
            (self.start, time)
        } else {
            (self.end, time - 1.0)
        };
        std::array::from_fn(|i| {
            let motion = self.end[i] - self.start[i];
            Vec3::new(
                motion.x.mul_add(time, base[i].x),
                motion.y.mul_add(time, base[i].y),
                motion.z.mul_add(time, base[i].z),
            )
        })
    }

    fn bounds(self) -> Bounds {
        Bounds::from_points(&self.start).union(Bounds::from_points(&self.end))
    }
}

#[derive(Clone, Copy)]
struct PairFailure {
    time: f64,
    error: MeshSurfaceError,
}

#[derive(Default)]
struct SurfaceSearch {
    best: Option<MeshSurfaceHit>,
    failure: Option<(PairFailure, usize)>,
    allow_support_rescue: bool,
}

fn earlier(time: f64, index: usize, other_time: f64, other_index: usize) -> bool {
    time < other_time || (time == other_time && index < other_index)
}

impl MeshCollider {
    /// Sweep a linearly moving triangle against the mesh at its current pose.
    /// The mesh receives a spherical separation margin on both sides.
    pub(crate) fn sweep_triangle(
        &self,
        start: [Vec3; 3],
        end: [Vec3; 3],
        radius: f64,
    ) -> Result<Option<MeshSurfaceHit>, MeshSurfaceError> {
        self.sweep_triangle_impl(start, end, radius, true)
    }

    /// Use the original fixed-axis sweep for a replay of the baseline solver.
    pub(crate) fn sweep_triangle_legacy(
        &self,
        start: [Vec3; 3],
        end: [Vec3; 3],
        radius: f64,
    ) -> Result<Option<MeshSurfaceHit>, MeshSurfaceError> {
        self.sweep_triangle_impl(start, end, radius, false)
    }

    fn sweep_triangle_impl(
        &self,
        start: [Vec3; 3],
        end: [Vec3; 3],
        radius: f64,
        allow_support_rescue: bool,
    ) -> Result<Option<MeshSurfaceHit>, MeshSurfaceError> {
        let sweep = SurfaceSweep::new(
            start.map(|p| self.to_local(p)),
            end.map(|p| self.to_local(p)),
            radius,
        )?;
        let mut search = SurfaceSearch {
            allow_support_rescue,
            ..SurfaceSearch::default()
        };
        self.mesh.search_surface(
            self.mesh.nodes.len() - 1,
            sweep,
            sweep.bounds(),
            &mut search,
        );
        if let Some((failure, index)) = search.failure {
            if search
                .best
                .is_none_or(|best| earlier(failure.time, index, best.fraction, best.triangle))
            {
                return Err(failure.error);
            }
        }
        let Some(mut hit) = search.best else {
            return Ok(None);
        };
        if let Some(rotation) = self.rotation {
            hit.point = rotation.rotate(hit.point);
            hit.normal = rotation
                .rotate(hit.normal)
                .normalized()
                .ok_or(MeshSurfaceError::Numerical)?;
        }
        hit.point += self.translation;
        if !hit.point.is_finite() {
            return Err(MeshSurfaceError::Numerical);
        }
        Ok(Some(hit))
    }
}

impl TriangleMesh {
    fn search_surface(
        &self,
        index: usize,
        sweep: SurfaceSweep,
        bounds: Bounds,
        search: &mut SurfaceSearch,
    ) {
        let node = self.nodes[index];
        if !swept_bounds_overlap(bounds, node.bounds, sweep.radius) {
            return;
        }
        match node.children {
            Children::Leaf { start, len } => {
                for &index in &self.order[start..start + len] {
                    let face = self.faces[index];
                    let limit = search.best.map_or(1.0, |hit| hit.fraction);
                    if !swept_bounds_overlap(bounds, face.bounds, sweep.radius) {
                        continue;
                    }
                    match sweep_pair(sweep, face, index, limit, search.allow_support_rescue) {
                        Ok(Some(hit))
                            if search.best.is_none_or(|best| {
                                earlier(hit.fraction, index, best.fraction, best.triangle)
                            }) =>
                        {
                            search.best = Some(hit);
                        }
                        Err(failure)
                            if search.failure.is_none_or(|(old, other)| {
                                earlier(failure.time, index, old.time, other)
                            }) =>
                        {
                            search.failure = Some((failure, index));
                        }
                        _ => {}
                    }
                }
            }
            Children::Branch { left, right } => {
                self.search_surface(left, sweep, bounds, search);
                self.search_surface(right, sweep, bounds, search);
            }
        }
    }
}

fn swept_bounds_overlap(moving: Bounds, fixed: Bounds, radius: f64) -> bool {
    [
        (moving.min.x, moving.max.x, fixed.min.x, fixed.max.x),
        (moving.min.y, moving.max.y, fixed.min.y, fixed.max.y),
        (moving.min.z, moving.max.z, fixed.min.z, fixed.max.z),
    ]
    .into_iter()
    .all(|(lo, hi, min, max)| {
        let scale = lo
            .abs()
            .max(hi.abs())
            .max(min.abs())
            .max(max.abs())
            .max(radius);
        let padding = radius + scale * (2.0 * SHELL_TOLERANCE);
        lo <= max + padding && min <= hi + padding
    })
}

fn max_component(v: Vec3) -> f64 {
    v.x.abs().max(v.y.abs()).max(v.z.abs())
}

fn sweep_pair(
    sweep: SurfaceSweep,
    face: Face,
    triangle: usize,
    limit: f64,
    allow_support_rescue: bool,
) -> Result<Option<MeshSurfaceHit>, PairFailure> {
    let origin = face.vertices[0];
    let start = sweep.start.map(|p| p - origin);
    let end = sweep.end.map(|p| p - origin);
    let fixed = face.vertices.map(|p| p - origin);
    let extent = start
        .into_iter()
        .chain(end)
        .chain(fixed)
        .map(max_component)
        .fold(sweep.radius, f64::max);
    if !extent.is_finite() || extent == 0.0 {
        return Err(PairFailure {
            time: 0.0,
            error: MeshSurfaceError::Numerical,
        });
    }
    let sweep = SurfaceSweep::new(
        start.map(|p| p / extent),
        end.map(|p| p / extent),
        sweep.radius / extent,
    )
    .map_err(|error| PairFailure { time: 0.0, error })?;
    let fixed = fixed.map(|p| p / extent);
    let face = Face {
        vertices: fixed,
        normal: face.normal,
        bounds: Bounds::from_points(&fixed),
    };
    let Some((time, witness, normal)) = advance_pair(sweep, face, limit, allow_support_rescue)?
    else {
        return Ok(None);
    };
    let point = origin + witness.mesh_point * extent;
    if !point.is_finite() {
        return Err(PairFailure {
            time,
            error: MeshSurfaceError::Numerical,
        });
    }
    Ok(Some(MeshSurfaceHit {
        fraction: time,
        weights: witness.weights,
        point,
        normal,
        clearance_padding_m: SHELL_TOLERANCE * extent,
        triangle,
    }))
}

fn support_gaps(normal: Vec3, moving: [Vec3; 3], fixed: [Vec3; 3]) -> [f64; 3] {
    let support = fixed
        .into_iter()
        .map(|p| p.dot(normal))
        .fold(f64::NEG_INFINITY, f64::max);
    moving.map(|p| p.dot(normal) - support)
}

fn minimum(values: [f64; 3]) -> f64 {
    values.into_iter().fold(f64::INFINITY, f64::min)
}

type PairHit = (f64, Candidate, Vec3);

fn advance_pair(
    sweep: SurfaceSweep,
    face: Face,
    limit: f64,
    allow_support_rescue: bool,
) -> Result<Option<PairHit>, PairFailure> {
    // Keep the advancement arithmetic independent of BVH visitation order.
    // An earlier hit can truncate the certified search without changing samples.
    let terminal = sweep.end;
    let mut time = 0.0;
    let mut previous_normal = None;
    for _ in 0..ADVANCE_LIMIT {
        let unresolved = PairFailure {
            time,
            error: MeshSurfaceError::Unresolved,
        };
        let moving = sweep.sample(time);
        let witness = closest_triangles(moving, face);
        let delta = witness.primitive_point - witness.mesh_point;
        let distance = delta.x.hypot(delta.y).hypot(delta.z);
        if !distance.is_finite() || witness.weights.iter().any(|weight| !weight.is_finite()) {
            return Err(PairFailure {
                time,
                error: MeshSurfaceError::Numerical,
            });
        }
        let normal = if distance > ROUND_OFF {
            delta / distance
        } else if sweep.radius <= ROUND_OFF {
            // At a zero-radius initial touch, allow a side with a supporting plane
            // through both endpoint triangles. A straddling pose has no such side.
            if time == 0.0
                && [face.normal, -face.normal].into_iter().any(|normal| {
                    minimum(support_gaps(normal, moving, face.vertices)) >= -ROUND_OFF
                        && minimum(support_gaps(normal, terminal, face.vertices)) >= -ROUND_OFF
                })
            {
                return Ok(None);
            }
            previous_normal.ok_or(unresolved)?
        } else {
            return Err(unresolved);
        };

        let current_gap = support_gaps(normal, moving, face.vertices);
        let minimum_gap = minimum(current_gap);
        if minimum_gap < -ROUND_OFF {
            return Err(unresolved);
        }
        let near_shell = distance <= sweep.radius + SHELL_TOLERANCE;
        if distance < sweep.radius - SHELL_TOLERANCE {
            // The triangles still have a certified side, even though the shells overlap.
            return Ok(Some((time, witness, normal)));
        }
        // A valid closest-pair sample is an upper bound on distance. Require the
        // independent support plane to certify the lower bound before advancing.
        if minimum_gap < sweep.radius - SHELL_TOLERANCE {
            return Err(unresolved);
        }
        let end_gap = support_gaps(normal, terminal, face.vertices);
        let clearance = sweep.radius + ROUND_OFF;
        let mut next = f64::INFINITY;
        for i in 0..3 {
            if end_gap[i] >= clearance {
                continue;
            }
            if current_gap[i] <= sweep.radius + SHELL_TOLERANCE {
                let rate = (sweep.end[i] - sweep.start[i]).dot(normal);
                if near_shell && rate < -ROUND_OFF {
                    return Ok(Some((time, witness, normal)));
                }
                // An affine corner gap cannot dip below both endpoint gaps.
                // This certifies a resting, tangential or outward shell contact.
                if current_gap[i] >= sweep.radius - SHELL_TOLERANCE
                    && end_gap[i] >= sweep.radius - SHELL_TOLERANCE
                    && end_gap[i] >= current_gap[i] - ROUND_OFF
                {
                    continue;
                }
                return Err(unresolved);
            }
            // Until the earliest corner reaches this plane, the entire triangle
            // is separated from the fixed triangle by at least the margin.
            let relative = (current_gap[i] - clearance) / (current_gap[i] - end_gap[i]);
            let crossing = (1.0 - time).mul_add(relative, time) - 4.0 * f64::EPSILON;
            next = next.min(crossing);
        }
        if next > limit {
            return Ok(None);
        }
        if next <= time {
            return Err(unresolved);
        }
        previous_normal = Some(normal);
        time = next;
    }
    if allow_support_rescue && support::certifies_clear(sweep, face, limit) {
        return Ok(None);
    }
    Err(PairFailure {
        time,
        error: MeshSurfaceError::Unresolved,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn mesh(points: [Vec3; 3]) -> MeshCollider {
        MeshCollider::new(
            Arc::new(TriangleMesh::new(points.to_vec(), vec![[0, 1, 2]]).unwrap()),
            Vec3::ZERO,
            0.0,
        )
        .unwrap()
    }

    fn tip_obstacle() -> [Vec3; 3] {
        [
            Vec3::ZERO,
            Vec3::new(0.5, 0.0, -0.3),
            Vec3::new(-0.5, 0.3, -0.4),
        ]
    }

    fn horizontal_face(height: f64) -> [Vec3; 3] {
        [
            Vec3::new(-1.0, -0.5, height),
            Vec3::new(1.0, -0.5, height),
            Vec3::new(0.0, 1.0, height),
        ]
    }

    fn check_hit(hit: MeshSurfaceHit, fraction: f64, weights: [f64; 3], point: Vec3, normal: Vec3) {
        assert!((hit.fraction - fraction).abs() < 2e-12, "{hit:?}");
        for (weight, expected) in hit.weights.into_iter().zip(weights) {
            assert!((weight - expected).abs() < 2e-12, "{hit:?}");
        }
        assert!((hit.point - point).length() < 2e-12, "{hit:?}");
        assert!((hit.normal - normal).length() < 2e-12, "{hit:?}");
    }

    #[test]
    fn orthogonal_edge_midpoints_hit_before_any_corner() {
        let obstacle = [
            Vec3::new(-1.0, 0.0, 0.0),
            Vec3::X,
            Vec3::new(0.0, 0.7, -0.5),
        ];
        let start = [
            Vec3::new(0.0, -0.5, 1.0),
            Vec3::new(0.0, 0.5, 1.0),
            Vec3::new(0.3, 0.0, 1.6),
        ];
        let end = start.map(|p| p - Vec3::Z * 2.0);
        for obstacle in [obstacle, [obstacle[0], obstacle[2], obstacle[1]]] {
            let collider = mesh(obstacle);
            let hit = collider.sweep_triangle(start, end, 0.1).unwrap().unwrap();
            check_hit(hit, 0.45, [0.5, 0.5, 0.0], Vec3::ZERO, Vec3::Z);
            for (a, b) in start.into_iter().zip(end) {
                let corner = collider.sweep_sphere(a, b, 0.1);
                assert!(corner.is_none_or(|corner| corner.fraction > hit.fraction + 0.08));
            }
        }
    }

    #[test]
    fn obstacle_tip_hits_face_interior_with_positive_radius() {
        let collider = mesh(tip_obstacle());
        let start = horizontal_face(0.65);
        let end = horizontal_face(-0.65);
        let hit = collider.sweep_triangle(start, end, 0.15).unwrap().unwrap();
        check_hit(hit, 0.5 / 1.3, [1.0 / 3.0; 3], Vec3::ZERO, Vec3::Z);
        for (a, b) in start.into_iter().zip(end) {
            assert!(collider.sweep_sphere(a, b, 0.15).is_none());
        }
    }

    #[test]
    fn tangent_and_outward_shell_motion_are_certified_and_overlap_has_a_side() {
        let collider = mesh(tip_obstacle());
        let start = horizontal_face(0.1);
        let tangent = start.map(|p| p + Vec3::X * 0.2);
        let outward = tangent.map(|p| p + Vec3::Z * 0.4);
        assert_eq!(collider.sweep_triangle(start, tangent, 0.1), Ok(None));
        assert_eq!(collider.sweep_triangle(start, outward, 0.1), Ok(None));
        let embedded_shell = horizontal_face(0.05);
        let hit = collider
            .sweep_triangle(embedded_shell, outward, 0.1)
            .unwrap()
            .unwrap();
        check_hit(hit, 0.0, [1.0 / 3.0; 3], Vec3::ZERO, Vec3::Z);
        assert_eq!(
            collider.sweep_triangle(horizontal_face(-0.1), outward, 0.1),
            Err(MeshSurfaceError::Unresolved)
        );
    }

    #[test]
    fn near_shell_rotation_requires_a_hit_or_a_conservative_unresolved_result() {
        let fixed = [-Vec3::Z, Vec3::Z, Vec3::new(0.5, 0.5, 0.0)];
        let collider = mesh(fixed);
        let radius = 0.1;
        let x = -radius - 1e-11;
        let start = [
            Vec3::new(x, -0.5, 0.0),
            Vec3::new(x, 0.5, 0.0),
            Vec3::new(-1.0, 0.0, 0.5),
        ];
        let mut end = start;
        end[0].x -= 0.03;
        end[1].x += 0.03;
        // The tilted edge is closer than the shell even though the midpoint
        // has no normal velocity. A failed advancement cannot certify it clear.
        assert!(collider.nearest_triangle(end, radius).unwrap().distance < radius);
        assert_ne!(collider.sweep_triangle(start, end, radius), Ok(None));

        // The entire corrected sweep lies behind a common separating plane.
        end[1].x = x;
        assert_eq!(collider.sweep_triangle(start, end, radius), Ok(None));
    }

    #[test]
    fn rotating_support_certifies_a_near_shelf_rim_path() {
        let shelf = [
            Vec3::new(-0.025, -0.04, 0.202),
            Vec3::new(0.025, -0.04, 0.202),
            Vec3::new(0.025, 0.04, 0.202),
            Vec3::new(-0.025, 0.04, 0.202),
        ];
        let mesh = TriangleMesh::new(shelf.to_vec(), vec![[0, 1, 2], [0, 2, 3]]).unwrap();
        let collider = MeshCollider::new(Arc::new(mesh), Vec3::ZERO, 0.0).unwrap();
        let start = [
            Vec3::new(
                0.0007874161031223452,
                -5.2831985349920414e-5,
                0.20374530295029392,
            ),
            Vec3::new(
                0.0023616751397772676,
                0.025070711605677413,
                0.20362995236087614,
            ),
            Vec3::new(0.06156342295557258, 0.0172093520537019, 0.20198363642394546),
        ];
        let end = [
            Vec3::new(
                0.0008418091164748081,
                -5.8050996336476757e-5,
                0.20371900264626946,
            ),
            Vec3::new(
                0.002502453996078758,
                0.02507376495137033,
                0.20366990718716052,
            ),
            Vec3::new(
                0.06160064731165764,
                0.017023860435932896,
                0.2019118182435632,
            ),
        ];
        // One exterior corner moves down below the shelf while the inboard
        // edge stays above it. A single normal is too restrictive over the path.
        assert_eq!(
            collider.sweep_triangle_legacy(start, end, 0.001),
            Err(MeshSurfaceError::Unresolved)
        );
        assert_eq!(collider.sweep_triangle(start, end, 0.001), Ok(None));
    }

    #[test]
    fn transformed_and_collapsed_moving_triangles_have_finite_witnesses() {
        let collider = mesh(tip_obstacle());
        let location = Vec3::new(0.2, -0.4, 0.8);
        let posed =
            MeshCollider::with_pose(collider.mesh, location, [1.0, 0.0, 1.0, 0.0], 0.0).unwrap();
        let to_world = |p: Vec3| location + Vec3::new(p.z, p.y, -p.x);
        let hit = posed
            .sweep_triangle(
                horizontal_face(0.65).map(to_world),
                horizontal_face(-0.65).map(to_world),
                0.15,
            )
            .unwrap()
            .unwrap();
        check_hit(hit, 0.5 / 1.3, [1.0 / 3.0; 3], location, Vec3::X);

        let collapsed = posed
            .sweep_triangle([to_world(Vec3::Z); 3], [to_world(-Vec3::Z); 3], 0.1)
            .unwrap()
            .unwrap();
        assert!((collapsed.fraction - 0.45).abs() < 2e-12);
        assert!((collapsed.point - location).length() < 2e-12);
        assert!((collapsed.normal - Vec3::X).length() < 2e-12);
        assert!((collapsed.weights.into_iter().sum::<f64>() - 1.0).abs() < 2e-12);
    }

    #[test]
    fn point_shell_crosses_and_coplanar_sliding_is_certified_at_zero_radius() {
        let collider = mesh([Vec3::ZERO, Vec3::X, Vec3::Y]);
        let point = Vec3::new(0.25, 0.25, 0.0);
        let mut start = [point + Vec3::Z; 3];
        let hit = collider
            .sweep_triangle(start, [point - Vec3::Z; 3], 0.0)
            .unwrap()
            .unwrap();
        check_hit(hit, 0.5, [1.0, 0.0, 0.0], point, Vec3::Z);
        assert_eq!(
            collider.sweep_triangle([point; 3], [point + Vec3::X * 0.1; 3], 0.0),
            Ok(None)
        );
        start[0].x = f64::NAN;
        assert_eq!(
            collider.sweep_triangle(start, [point; 3], 0.1),
            Err(MeshSurfaceError::Numerical)
        );
        assert_eq!(
            collider.sweep_triangle([point; 3], [point; 3], -0.1),
            Err(MeshSurfaceError::Numerical)
        );
    }

    #[test]
    fn bvh_keeps_earliest_tied_witness_and_prunes_distant_triangles() {
        let mut vertices = Vec::new();
        let mut faces = Vec::new();
        for (index, z) in [-20.0, 0.2, -0.1, -10.0, 0.2, -0.4, 30.0, -13.0, 16.0]
            .into_iter()
            .enumerate()
        {
            vertices.extend(tip_obstacle().map(|v| v + Vec3::Z * z));
            let i = 3 * index;
            faces.push([i, i + 1, i + 2]);
        }
        let collider = MeshCollider::new(
            Arc::new(TriangleMesh::new(vertices, faces).unwrap()),
            Vec3::ZERO,
            0.0,
        )
        .unwrap();
        let start = horizontal_face(0.65);
        let end = horizontal_face(-0.65);
        let hit = collider.sweep_triangle(start, end, 0.15).unwrap().unwrap();
        assert_eq!(hit.triangle, 1);
        check_hit(hit, 0.3 / 1.3, [1.0 / 3.0; 3], Vec3::Z * 0.2, Vec3::Z);
        assert_eq!(
            collider.sweep_triangle(
                start.map(|p| p + Vec3::X * 4.0),
                end.map(|p| p + Vec3::X * 4.0),
                0.15
            ),
            Ok(None)
        );
    }
}
