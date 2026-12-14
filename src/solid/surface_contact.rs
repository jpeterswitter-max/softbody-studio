use crate::mesh::{MeshSurfaceError, MeshSurfaceHit};
use crate::{MeshCollider, Vec3};

use super::FrameFailure;

// A bounded closing pass lets adjacent faces reconcile corrections after the
// last elastic sweep without accepting a trajectory that was not checked.
const FINAL_CORRECTION_PASSES: usize = 6;
const FINAL_SUPPORT_PASSES: usize = 3;
const RECOVERY_PASSES: usize = 7;
const RECOVERY_GAP_SCALE: f64 = 1.4901161193847656e-8; // sqrt(f64::EPSILON)
const MAX_RECOVERY_GAP_FRACTION: f64 = 1.0 / 128.0;

pub(super) struct SurfaceContact<'a> {
    pub previous: &'a [Vec3],
    pub inverse_mass: &'a [f64],
    pub faces: &'a [[usize; 3]],
    pub meshes: &'a [MeshCollider],
    pub radius: f64,
}

#[derive(Default)]
pub(super) struct SurfacePass {
    pending_face: Option<usize>,
    moved: bool,
}

impl SurfaceContact<'_> {
    /// Visit faces in stable topology order. A later correction can move a
    /// shared vertex, so a pass that changes positions needs another check.
    pub(super) fn project(
        &self,
        positions: &mut [Vec3],
        touched: &mut [bool],
    ) -> Result<SurfacePass, FrameFailure> {
        let mut pass = SurfacePass::default();
        for (face, &vertices) in self.faces.iter().enumerate() {
            let (hit, unresolved) = self.find_hit(face, vertices, positions)?;
            if unresolved || hit.is_some() {
                pass.pending_face.get_or_insert(face);
            }
            if let Some(hit) = hit {
                let moved = self.correct(face, vertices, positions, touched, hit)?;
                pass.moved |= moved;
            }
        }
        Ok(pass)
    }

    /// Certify the final straight substep paths from the unchanged initial pose.
    pub(super) fn finish(
        &self,
        pass: SurfacePass,
        positions: &mut [Vec3],
        touched: &mut [bool],
    ) -> Result<(), FrameFailure> {
        match self.finish_legacy(pass, positions, touched) {
            Err(FrameFailure::MeshContactUnresolved(_)) => self.recover(positions, touched),
            result => result,
        }
    }

    fn finish_legacy(
        &self,
        mut pass: SurfacePass,
        positions: &mut [Vec3],
        touched: &mut [bool],
    ) -> Result<(), FrameFailure> {
        for _ in 0..FINAL_CORRECTION_PASSES {
            match (pass.pending_face, pass.moved) {
                (None, _) => return Ok(()),
                (Some(_), false) => break,
                (Some(_), true) => pass = self.project(positions, touched)?,
            }
        }
        for _ in 0..FINAL_SUPPORT_PASSES {
            pass = self.project_supports(positions, touched)?;
            match (pass.pending_face, pass.moved) {
                (None, _) => return Ok(()),
                (Some(face), false) => return Err(FrameFailure::MeshContactUnresolved(face)),
                (Some(_), true) => {}
            }
        }
        for (face, &vertices) in self.faces.iter().enumerate() {
            let (hit, unresolved) = self.find_hit(face, vertices, positions)?;
            if unresolved || hit.is_some() {
                return Err(FrameFailure::MeshContactUnresolved(face));
            }
        }
        Ok(())
    }

    /// The legacy pass may exhaust its certificate when a nearly touching
    /// face moves around a finite rim. Try the stronger interval proof first,
    /// then make increasing, bounded *physical* clearance corrections if needed.
    fn recover(&self, positions: &mut [Vec3], touched: &mut [bool]) -> Result<(), FrameFailure> {
        let mut gain = RECOVERY_GAP_SCALE;
        for _ in 0..RECOVERY_PASSES {
            if self
                .recovery_pass(positions, touched, Some(gain))?
                .is_none()
            {
                return Ok(());
            }
            gain *= 8.0;
        }
        match self.recovery_pass(positions, touched, None)? {
            None => Ok(()),
            Some(face) => Err(FrameFailure::MeshContactUnresolved(face)),
        }
    }

    /// Return the first face needing attention. Any correction invalidates that
    /// pass's verdict because later faces can move shared vertices again.
    fn recovery_pass(
        &self,
        positions: &mut [Vec3],
        touched: &mut [bool],
        gain: Option<f64>,
    ) -> Result<Option<usize>, FrameFailure> {
        let mut pending_face = None;
        for (face, &vertices) in self.faces.iter().enumerate() {
            let start = vertices.map(|index| self.previous[index]);
            for (mesh_index, mesh) in self.meshes.iter().enumerate() {
                let end = vertices.map(|index| positions[index]);
                match mesh.sweep_triangle(start, end, self.radius) {
                    Ok(None) => continue,
                    Err(MeshSurfaceError::Numerical) => return Err(sweep_error(face, mesh_index)),
                    Ok(Some(_)) | Err(MeshSurfaceError::Unresolved) => {
                        pending_face.get_or_insert(face);
                    }
                }
                if let Some(gain) = gain {
                    if let Some(hit) = self.recovery_witness(mesh, start, end, vertices, gain) {
                        self.correct_at(
                            face,
                            vertices,
                            positions,
                            touched,
                            hit,
                            Some(hit.fraction),
                        )?;
                    }
                } else {
                    return Ok(pending_face);
                }
            }
        }
        Ok(pending_face)
    }

    fn recovery_witness(
        &self,
        mesh: &MeshCollider,
        start: [Vec3; 3],
        end: [Vec3; 3],
        vertices: [usize; 3],
        gain: f64,
    ) -> Option<MeshSurfaceHit> {
        let travel = start
            .into_iter()
            .zip(end)
            .map(|(a, b)| max_component(b - a))
            .fold(0.0, f64::max);
        let reserve = (gain * travel.max(self.radius)).min(self.radius * MAX_RECOVERY_GAP_FRACTION);
        let entry = mesh.nearest_triangle(start, self.radius + 2.0 * travel + reserve)?;
        let initial_offset = entry.primitive_point - entry.mesh_point;
        let entry_normal = initial_offset.normalized()?;
        if entry.distance < self.radius {
            return None;
        }
        // Nearby endpoints need not reveal a short intrusion while a face
        // tilts around a fixture edge. Sampling only proposes a correction.
        // Recovery must still certify every full chord with the mesh sweep.
        let mut best = None::<(f64, MeshSurfaceHit)>;
        for fraction in (1..=16).rev().map(|sample| sample as f64 / 16.0).chain([
            1.0 / 32.0,
            1.0 / 64.0,
            1.0 / 128.0,
            1.0 / 256.0,
        ]) {
            let sample = if fraction == 1.0 {
                end
            } else {
                std::array::from_fn(|i| start[i] + (end[i] - start[i]) * fraction)
            };
            let Some(hit) = mesh.nearest_triangle(sample, self.radius + reserve) else {
                continue;
            };
            if !vertices
                .into_iter()
                .zip(hit.primitive_weights)
                .any(|(i, w)| self.inverse_mass[i] > 0.0 && w > 0.0)
            {
                continue;
            }
            let offset = hit.primitive_point - hit.mesh_point;
            let normal = offset
                .normalized()
                .filter(|n| n.dot(entry_normal) > 0.0)
                .unwrap_or(entry_normal);
            let depth = self.radius + reserve - offset.dot(normal);
            let score = depth / fraction;
            if depth > 0.0 && best.is_none_or(|(previous, _)| score > previous) {
                best = Some((
                    score,
                    MeshSurfaceHit {
                        fraction,
                        weights: hit.primitive_weights,
                        point: hit.mesh_point,
                        normal,
                        triangle: hit.triangle,
                        clearance_padding_m: reserve,
                    },
                ));
            }
        }
        best.map(|(_, hit)| hit)
    }

    /// A contact row at one material witness can leave a rotating or shearing
    /// face crossing the near-contact plane elsewhere. As a bounded fallback,
    /// preserve a supporting plane that already separates the entry triangle.
    fn project_supports(
        &self,
        positions: &mut [Vec3],
        touched: &mut [bool],
    ) -> Result<SurfacePass, FrameFailure> {
        let mut pass = SurfacePass::default();
        for (face, &vertices) in self.faces.iter().enumerate() {
            let start = vertices.map(|index| self.previous[index]);
            for (mesh_index, mesh) in self.meshes.iter().enumerate() {
                let end = vertices.map(|index| positions[index]);
                let hit = match mesh.sweep_triangle_legacy(start, end, self.radius) {
                    Ok(None) => continue,
                    Ok(hit) => hit,
                    Err(MeshSurfaceError::Unresolved) => None,
                    Err(MeshSurfaceError::Numerical) => return Err(sweep_error(face, mesh_index)),
                };
                pass.pending_face.get_or_insert(face);
                let coordinates = start.into_iter().chain(end);
                let extent = coordinates.fold(self.radius, |scale, p| scale.max(max_component(p)));
                let coordinate_padding = (256.0 * f64::EPSILON) * extent;
                let hit_plane = hit.map(|hit| (hit.point, hit.normal, hit.clearance_padding_m));
                let supports_entry = |point: Vec3, normal: Vec3, padding: f64| {
                    start
                        .into_iter()
                        .all(|p| (p - point).dot(normal) >= self.radius - padding)
                };
                let plane = hit_plane
                    .filter(|&(point, normal, padding)| {
                        supports_entry(point, normal, padding + coordinate_padding)
                    })
                    .or_else(|| {
                        let travel = start
                            .into_iter()
                            .zip(end)
                            .map(|(a, b)| max_component(b - a))
                            .fold(0.0, f64::max);
                        let nearest = mesh.nearest_triangle(start, self.radius + 2.0 * travel)?;
                        let normal = (nearest.primitive_point - nearest.mesh_point).normalized()?;
                        let padding = coordinate_padding + self.radius * 1e-9;
                        supports_entry(nearest.mesh_point, normal, padding).then_some((
                            nearest.mesh_point,
                            normal,
                            padding,
                        ))
                    });
                if let Some((point, normal, padding)) = plane {
                    let target = self.radius + coordinate_padding + padding;
                    for index in vertices {
                        let depth = target - (positions[index] - point).dot(normal);
                        if !depth.is_finite() {
                            return Err(projection_error(face));
                        }
                        if self.inverse_mass[index] > 0.0 && depth > 0.0 {
                            let next = positions[index] + normal * depth;
                            if !next.is_finite() {
                                return Err(projection_error(face));
                            }
                            if next != positions[index] {
                                positions[index] = next;
                                touched[index] = true;
                                pass.moved = true;
                            }
                        }
                    }
                }
            }
        }
        Ok(pass)
    }

    fn find_hit(
        &self,
        face: usize,
        vertices: [usize; 3],
        positions: &[Vec3],
    ) -> Result<(Option<MeshSurfaceHit>, bool), FrameFailure> {
        let start = vertices.map(|index| self.previous[index]);
        let end = vertices.map(|index| positions[index]);
        let mut best = None::<MeshSurfaceHit>;
        let mut unresolved = false;
        for (mesh_index, mesh) in self.meshes.iter().enumerate() {
            match mesh.sweep_triangle_legacy(start, end, self.radius) {
                Ok(Some(hit)) => {
                    // Earlier mesh index breaks time ties. Each mesh already
                    // resolves its own ties in authored triangle order.
                    if best.as_ref().is_none_or(|old| hit.fraction < old.fraction) {
                        best = Some(hit);
                    }
                }
                Ok(None) => {}
                Err(MeshSurfaceError::Unresolved) => unresolved = true,
                Err(MeshSurfaceError::Numerical) => {
                    return Err(sweep_error(face, mesh_index));
                }
            }
        }
        Ok((best, unresolved))
    }

    fn correct(
        &self,
        face: usize,
        vertices: [usize; 3],
        positions: &mut [Vec3],
        touched: &mut [bool],
        hit: MeshSurfaceHit,
    ) -> Result<bool, FrameFailure> {
        self.correct_at(face, vertices, positions, touched, hit, None)
    }

    fn correct_at(
        &self,
        face: usize,
        vertices: [usize; 3],
        positions: &mut [Vec3],
        touched: &mut [bool],
        hit: MeshSurfaceHit,
        recovery_fraction: Option<f64>,
    ) -> Result<bool, FrameFailure> {
        let fraction = recovery_fraction.unwrap_or(1.0);
        // Use the material point at the sweep witness. Its contact gradient
        // with respect to a vertex is that vertex's barycentric weight times n.
        let mut offset = Vec3::ZERO;
        let mut scale = max_component(hit.point).max(self.radius);
        for (index, weight) in vertices.into_iter().zip(hit.weights) {
            let position = if fraction == 1.0 {
                positions[index]
            } else {
                let old = self.previous[index];
                old + (positions[index] - old) * fraction
            };
            offset += (position - hit.point) * weight;
            scale = scale.max(max_component(position));
        }
        // Leave representable separation for the ensuing geometric check.
        let target = self.radius + hit.clearance_padding_m + (64.0 * f64::EPSILON) * scale;
        let depth = (target - offset.dot(hit.normal)) / fraction;
        if !depth.is_finite() {
            return Err(projection_error(face));
        }
        if depth <= 0.0 {
            return Ok(false);
        }

        // Divide by the maximum active inverse mass before forming the row
        // denominator so finite mass contrasts do not overflow the products.
        let active_inverse_mass = std::array::from_fn::<_, 3, _>(|corner| {
            if hit.weights[corner] > 0.0 {
                self.inverse_mass[vertices[corner]]
            } else {
                0.0
            }
        });
        let max_inverse_mass = active_inverse_mass.into_iter().fold(0.0, f64::max);
        if max_inverse_mass == 0.0 {
            // A pending face with no correction is rejected after the final
            // sweep. Other movable vertices might still carry earlier rows.
            return Ok(false);
        }
        let weighted_mass = std::array::from_fn::<_, 3, _>(|corner| {
            (active_inverse_mass[corner] / max_inverse_mass) * hit.weights[corner]
        });
        let denominator = weighted_mass
            .into_iter()
            .zip(hit.weights)
            .map(|(weighted, weight)| weighted * weight)
            .sum::<f64>();
        if denominator <= 0.0 || !denominator.is_finite() {
            return Err(projection_error(face));
        }
        let mut applied_depth = depth;
        if recovery_fraction.is_some() {
            // A small time fraction or a small movable barycentric weight can
            // amplify an interior correction. Scale this row uniformly so no
            // corner moves farther than its chord length or the shell radius.
            for (index, weighted) in vertices.into_iter().zip(weighted_mass) {
                if weighted > 0.0 {
                    let motion = positions[index] - self.previous[index];
                    let limit = self.radius.max(motion.x.hypot(motion.y).hypot(motion.z));
                    let weight = weighted / denominator;
                    applied_depth = applied_depth.min(limit / weight);
                }
            }
        }
        let mut moved = false;
        for (index, weighted) in vertices.into_iter().zip(weighted_mass) {
            if weighted > 0.0 {
                let next =
                    positions[index] + hit.normal * ((weighted / denominator) * applied_depth);
                if !next.is_finite() {
                    return Err(projection_error(face));
                }
                if next != positions[index] {
                    positions[index] = next;
                    touched[index] = true;
                    moved = true;
                }
            }
        }
        Ok(moved)
    }
}

pub(super) fn penetration(
    positions: &[Vec3],
    faces: &[[usize; 3]],
    meshes: &[MeshCollider],
    radius: f64,
) -> f64 {
    let mut overlap = 0.0_f64;
    for &vertices in faces {
        let triangle = vertices.map(|index| positions[index]);
        for mesh in meshes {
            if let Some(hit) = mesh.nearest_triangle(triangle, radius) {
                overlap = overlap.max(radius - hit.distance);
            }
        }
    }
    overlap
}

fn max_component(point: Vec3) -> f64 {
    point.x.abs().max(point.y.abs()).max(point.z.abs())
}

#[cold]
fn sweep_error(face: usize, mesh: usize) -> FrameFailure {
    FrameFailure::NumericalFailure(format!(
        "solid boundary face {face}, mesh {mesh}: surface sweep is outside the numerical range"
    ))
}

#[cold]
fn projection_error(face: usize) -> FrameFailure {
    FrameFailure::NumericalFailure(format!(
        "solid boundary face {face}: surface contact projection is outside the numerical range"
    ))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::solid::{
        SolidAdaptiveOptions, SolidElasticity, SolidMaterial, SolidMeshContact, SolidModel,
        SolidSolver, SolidVolumeOutcome, SolidVolumeRejection,
    };
    use crate::{StepConfig, TriangleMesh};

    const RADIUS: f64 = 0.002;
    const HEIGHT: f64 = 0.04;
    const DROP: f64 = 0.1;
    const LEADING_FACE: [Vec3; 3] = [
        Vec3::new(-0.05, -0.05, HEIGHT),
        Vec3::new(0.05, -0.05, HEIGHT),
        Vec3::new(0.0, 0.05, HEIGHT),
    ];

    fn mesh(vertices: [Vec3; 3], friction: f64) -> MeshCollider {
        let geometry = TriangleMesh::new(vertices.to_vec(), vec![[0, 1, 2]]).unwrap();
        MeshCollider::new(Arc::new(geometry), Vec3::ZERO, friction).unwrap()
    }

    fn spike(friction: f64) -> MeshCollider {
        mesh(
            [
                Vec3::ZERO,
                Vec3::new(-0.003, 0.004, -0.01),
                Vec3::new(0.003, 0.004, -0.01),
            ],
            friction,
        )
    }

    fn config() -> StepConfig {
        StepConfig {
            dt: 0.004,
            substeps: 1,
            iterations: 8,
            gravity: Vec3::ZERO,
            damping: 0.0,
        }
    }

    #[test]
    fn moving_edge_hits_a_fixture_rim_between_every_vertex_sweep() {
        let previous = [
            Vec3::new(-0.05, 0.0, HEIGHT),
            Vec3::new(0.05, 0.0, HEIGHT),
            Vec3::new(0.0, 0.06, HEIGHT + 0.12),
        ];
        let rim = mesh(
            [
                Vec3::new(0.0, -0.02, 0.0),
                Vec3::new(0.0, 0.02, 0.0),
                Vec3::new(0.0, 0.0, -0.01),
            ],
            0.0,
        );
        let proposed = previous.map(|p| p - Vec3::Z * DROP);
        assert!(
            previous
                .into_iter()
                .zip(proposed)
                .all(|(start, end)| rim.sweep_sphere(start, end, RADIUS).is_none())
        );
        let contact = SurfaceContact {
            previous: &previous,
            inverse_mass: &[1.0; 3],
            faces: &[[0, 1, 2]],
            meshes: std::slice::from_ref(&rim),
            radius: RADIUS,
        };
        let (hit, unresolved) = contact
            .find_hit(0, [0, 1, 2], &proposed)
            .map_err(FrameFailure::message)
            .unwrap();
        assert!(!unresolved);
        let hit = hit.unwrap();
        assert!((hit.fraction - (HEIGHT - RADIUS) / DROP).abs() < 1e-10);
        assert_eq!(hit.weights, [0.5, 0.5, 0.0]);
        let mut corrected = proposed;
        let mut touched = [false; 3];
        let pass = contact
            .project(&mut corrected, &mut touched)
            .map_err(FrameFailure::message)
            .unwrap();
        if let Err(error) = contact.finish(pass, &mut corrected, &mut touched) {
            panic!(
                "{}: {corrected:?}, {:?}",
                error.message(),
                rim.sweep_triangle(previous, corrected, RADIUS)
            );
        }
        assert_eq!(touched, [true, true, false]);
        assert!((corrected[0].z - RADIUS).abs() < 1e-12);
        assert!((corrected[1].z - RADIUS).abs() < 1e-12);
        assert_eq!(corrected[2], proposed[2]);
    }

    #[test]
    fn point_on_face_interior_distributes_normal_correction_by_mass() {
        let fixture = spike(0.0);
        let proposed = LEADING_FACE.map(|p| p - Vec3::Z * DROP);
        let contact = SurfaceContact {
            previous: &LEADING_FACE,
            inverse_mass: &[0.0, 1.0, 2.0],
            faces: &[[0, 1, 2]],
            meshes: std::slice::from_ref(&fixture),
            radius: RADIUS,
        };
        let (hit, unresolved) = contact
            .find_hit(0, [0, 1, 2], &proposed)
            .map_err(FrameFailure::message)
            .unwrap();
        assert!(!unresolved);
        let hit = hit.unwrap();
        assert!((hit.fraction - (HEIGHT - RADIUS) / DROP).abs() < 1e-10);
        for (actual, expected) in hit.weights.into_iter().zip([0.25, 0.25, 0.5]) {
            assert!((actual - expected).abs() < 1e-12);
        }
        let mut corrected = proposed;
        let mut touched = [false; 3];
        assert!(
            contact
                .correct(0, [0, 1, 2], &mut corrected, &mut touched, hit)
                .map_err(FrameFailure::message)
                .unwrap()
        );
        assert_eq!(touched, [false, true, true]);
        assert_eq!(corrected[0], proposed[0]);
        let first = corrected[1].z - proposed[1].z;
        let second = corrected[2].z - proposed[2].z;
        assert!((second / first - 4.0).abs() < 1e-12);
        assert!(
            (0.25 * corrected[0].z + 0.25 * corrected[1].z + 0.5 * corrected[2].z - RADIUS).abs()
                < 1e-12
        );
    }

    #[test]
    fn finite_rim_motion_recovers_clearance_without_moving_exterior_pin() {
        // A shelf action moves the exterior corner beneath the shelf plane
        // while the closest point travels along the finite rim.
        let previous = [
            Vec3::new(
                0.0005180718239237076,
                -0.024422074933359225,
                0.2039825291237606,
            ),
            Vec3::new(
                -0.0010384889389900734,
                0.00031996529283857155,
                0.20406127994420223,
            ),
            Vec3::new(
                0.06036083724349737,
                0.008991717875003814,
                0.20183010610938074,
            ),
        ];
        let proposed = [
            Vec3::new(
                0.000707484640884411,
                -0.024162439768345447,
                0.20416839106629658,
            ),
            Vec3::new(
                -0.0013672140253560572,
                0.00044235882435582667,
                0.20426614584513159,
            ),
            Vec3::new(
                0.06042097678408026,
                0.010490337520837783,
                0.2013017904609442,
            ),
        ];
        let fixture = mesh(
            [
                Vec3::new(-0.025, -0.04, 0.202),
                Vec3::new(0.025, -0.04, 0.202),
                Vec3::new(0.025, 0.04, 0.202),
            ],
            0.0,
        );
        let radius = 0.001;
        assert_eq!(
            fixture.sweep_triangle_legacy(previous, proposed, radius),
            Err(MeshSurfaceError::Unresolved)
        );
        let support = SurfaceContact {
            previous: &previous,
            inverse_mass: &[80.0, 53.33333333333336, 0.0],
            faces: &[[0, 1, 2]],
            meshes: std::slice::from_ref(&fixture),
            radius,
        };
        let mut positions = proposed;
        let mut touched = [false; 3];
        let pass = support
            .project(&mut positions, &mut touched)
            .map_err(FrameFailure::message)
            .unwrap();
        support
            .finish(pass, &mut positions, &mut touched)
            .map_err(FrameFailure::message)
            .unwrap();
        assert_eq!(positions[2], proposed[2]);
        assert!(touched[0] || touched[1]);
        assert_eq!(
            fixture.sweep_triangle(previous, positions, radius),
            Ok(None)
        );
        let distance = fixture
            .nearest_triangle(positions, f64::INFINITY)
            .unwrap()
            .distance;
        assert!(distance > radius);
        assert!(distance < radius * (1.0 + MAX_RECOVERY_GAP_FRACTION));
    }

    #[test]
    fn moving_rim_face_repairs_an_interior_violation_between_clear_endpoints() {
        let start = [
            Vec3::new(
                -0.06364314671605824,
                -0.02510802157595754,
                0.1940235987305641,
            ),
            Vec3::new(
                -0.00026362328517290346,
                -0.023657612670330112,
                0.20879251409017413,
            ),
            Vec3::new(
                1.1939231974132817e-5,
                -0.023560700724713453,
                0.22881414618834334,
            ),
        ];
        let end = [
            Vec3::new(
                -0.06411396763846278,
                -0.02403923475928605,
                0.19089790657162664,
            ),
            Vec3::new(
                -0.001380911925595553,
                -0.024177980016544098,
                0.2103966954985508,
            ),
            Vec3::new(
                -0.0014615893031601046,
                -0.02390519695725117,
                0.22958947066349567,
            ),
        ];
        let vertices = vec![
            Vec3::new(-0.025, -0.04, 0.202),
            Vec3::new(0.025, -0.04, 0.202),
            Vec3::new(0.025, 0.04, 0.202),
            Vec3::new(-0.025, 0.04, 0.202),
        ];
        let fixture = MeshCollider::new(
            Arc::new(TriangleMesh::new(vertices, vec![[0, 1, 2], [0, 2, 3]]).unwrap()),
            Vec3::ZERO,
            0.0,
        )
        .unwrap();
        let radius = 0.001;
        let interpolate = |target: [Vec3; 3], fraction: f64| {
            std::array::from_fn(|i| start[i] + (target[i] - start[i]) * fraction)
        };
        let gap = |p| fixture.nearest_triangle(p, f64::INFINITY).unwrap().distance - radius;
        assert!(gap(start) > 1e-6 && gap(end) > 7e-6);
        assert!(gap(interpolate(end, 7.0 / 16.0)) < -10e-6);
        assert_eq!(
            fixture.sweep_triangle(start, end, radius),
            Err(MeshSurfaceError::Unresolved)
        );

        let support = SurfaceContact {
            previous: &start,
            inverse_mass: &[0.0, 80.0, 53.33333333333336],
            faces: &[[0, 1, 2]],
            meshes: std::slice::from_ref(&fixture),
            radius,
        };
        let mut corrected = end;
        let mut touched = [false; 3];
        support
            .recover(&mut corrected, &mut touched)
            .map_err(FrameFailure::message)
            .unwrap();
        assert_eq!(corrected[0], end[0]);
        assert!(touched[1] || touched[2]);
        assert!(gap(interpolate(corrected, 7.0 / 16.0)) > 0.0);
        assert_eq!(fixture.sweep_triangle(start, corrected, radius), Ok(None));
    }

    #[test]
    fn early_witness_with_small_free_weight_has_a_bounded_endpoint_update() {
        let start = [Vec3::ZERO, Vec3::X, Vec3::Y];
        let contact = SurfaceContact {
            previous: &start,
            inverse_mass: &[1.0, 0.0, 0.0],
            faces: &[[0, 1, 2]],
            meshes: &[],
            radius: RADIUS,
        };
        let fraction = 1.0 / 256.0;
        let hit = MeshSurfaceHit {
            fraction,
            weights: [0.001, 0.999, 0.0],
            point: Vec3::ZERO,
            normal: Vec3::Z,
            triangle: 0,
            clearance_padding_m: 0.0,
        };
        let mut end = start;
        let mut touched = [false; 3];
        let moved = contact
            .correct_at(0, [0, 1, 2], &mut end, &mut touched, hit, Some(fraction))
            .map_err(FrameFailure::message)
            .unwrap();
        assert!(moved);
        assert_eq!(touched, [true, false, false]);
        assert_eq!(end[1..], start[1..]);
        assert!((end[0].z - RADIUS).abs() < 1e-15);
    }

    #[test]
    fn prescribed_face_crossover_rejects_and_rolls_back_without_a_valid_comparison() {
        let positions = [
            LEADING_FACE[0],
            LEADING_FACE[1],
            LEADING_FACE[2],
            Vec3::new(0.02, 0.01, 0.08),
        ];
        let model = SolidModel::new(
            positions.to_vec(),
            vec![[0, 1, 2, 3]],
            &[0, 1, 2, 3],
            SolidMaterial {
                radius_m: RADIUS,
                ..SolidMaterial::default()
            },
        )
        .unwrap();
        let fixture = spike(0.0);
        let meshes = std::slice::from_ref(&fixture);
        let targets: Vec<_> = positions
            .into_iter()
            .enumerate()
            .map(|(i, p)| (i, p - Vec3::Z * DROP))
            .collect();
        let mut legacy = model.instantiate();
        let mut solid = model
            .with_mesh_contact(SolidMeshContact::Surface)
            .unwrap()
            .instantiate();
        let entry = solid.clone();
        let control = legacy
            .step_with_targets_and_meshes(config(), &[], &targets, meshes)
            .unwrap();
        assert_eq!(control.active_contacts, 0);
        assert!((1.0 - control.min_volume_ratio).abs() < 1e-12);
        let outcome = solid
            .step_adaptive_with_meshes(
                config(),
                &[],
                &targets,
                meshes,
                SolidAdaptiveOptions {
                    max_halvings: 2,
                    position_tolerance_m: Some(1e-6),
                    minimum_volume_ratio: Some(0.5),
                },
            )
            .unwrap();
        assert!(matches!(outcome, SolidVolumeOutcome::Rejected {
            reason: SolidVolumeRejection::MeshContactUnresolved, stats, ..
        } if stats.attempts == 3 && stats.substeps == 4 && stats.comparisons == 0));
        assert_eq!(solid.positions(), entry.positions());
        assert_eq!(solid.velocities(), entry.velocities());
        assert_eq!(solid.anchors, entry.anchors);
        assert_eq!(solid.diagnostics(), entry.diagnostics());
    }

    #[test]
    fn fine_substeps_continue_through_edge_and_face_shell_contact() {
        let fixtures = [
            (
                [
                    Vec3::new(-0.006, -0.020, 0.0),
                    Vec3::new(-0.006, 0.020, 0.0),
                    Vec3::new(-0.044, -0.012, 0.018),
                    Vec3::new(-0.044, 0.011, 0.038),
                ],
                [
                    Vec3::new(0.0, 0.0, -0.009),
                    Vec3::new(0.0, 0.0, 0.009),
                    Vec3::new(0.006, 0.005, -0.005),
                ],
            ),
            (
                [
                    Vec3::new(-0.006, -0.018, -0.015),
                    Vec3::new(-0.006, 0.018, -0.015),
                    Vec3::new(-0.006, 0.0, 0.022),
                    Vec3::new(-0.044, 0.002, 0.004),
                ],
                [
                    Vec3::ZERO,
                    Vec3::new(0.005, 0.003, -0.001),
                    Vec3::new(0.006, -0.001, 0.004),
                ],
            ),
        ];
        let material = SolidMaterial {
            density_kg_m3: 950.0,
            young_modulus_pa: 80_000.0,
            poisson_ratio: 0.25,
            radius_m: RADIUS,
        };
        let frame = 0.002;
        for (vertices, obstacle) in fixtures {
            let [a, b, c, d] = vertices;
            let nodal_mass =
                ((b - a).dot((c - a).cross(d - a))).abs() * material.density_kg_m3 / 24.0;
            let force = Vec3::X * (nodal_mass * 0.012 / (frame * frame));
            let mesh = mesh(obstacle, 0.0);
            let model = SolidModel::new(vertices.to_vec(), vec![[0, 1, 2, 3]], &[], material)
                .unwrap()
                .with_elasticity(SolidElasticity::StableNeoHookean)
                .unwrap()
                .with_solver(SolidSolver::VertexBlockDescent)
                .unwrap()
                .with_mesh_contact(SolidMeshContact::Surface)
                .unwrap();
            for substeps in [4, 8, 16] {
                let mut body = model.instantiate();
                body.set_vertex_forces(&[force; 4]).unwrap();
                let diagnostics = body
                    .step_with_meshes(
                        StepConfig {
                            dt: frame,
                            substeps,
                            iterations: 12,
                            ..config()
                        },
                        &[],
                        std::slice::from_ref(&mesh),
                    )
                    .unwrap();
                assert!(diagnostics.min_volume_ratio > 0.8);
                assert!(diagnostics.active_contacts >= 2);
                assert!(diagnostics.max_penetration_m < 1e-12);
            }
        }
    }

    #[test]
    fn surface_mode_survives_material_reset_and_replays_empty_scene() {
        let positions = [
            LEADING_FACE[0],
            LEADING_FACE[1],
            LEADING_FACE[2],
            Vec3::new(0.02, 0.01, 0.08),
        ];
        let model = SolidModel::new(
            positions.to_vec(),
            vec![[0, 1, 2, 3]],
            &[0, 1],
            SolidMaterial {
                radius_m: RADIUS,
                ..SolidMaterial::default()
            },
        )
        .unwrap();
        let mut legacy = model.instantiate();
        let mut surface = model
            .with_mesh_contact(SolidMeshContact::Surface)
            .unwrap()
            .instantiate();
        let material = SolidMaterial {
            density_kg_m3: 650.0,
            ..model.material()
        };
        legacy
            .reset_with_model(&legacy.model().with_material(material).unwrap())
            .unwrap();
        surface
            .reset_with_model(&surface.model().with_material(material).unwrap())
            .unwrap();
        assert_eq!(surface.mesh_contact(), SolidMeshContact::Surface);
        assert!(
            surface
                .model()
                .with_material(SolidMaterial {
                    radius_m: 0.0,
                    ..material
                })
                .is_err()
        );
        let frictional = spike(0.1);
        assert!(
            surface
                .step_with_meshes(config(), &[], &[frictional])
                .is_err()
        );
        assert_eq!(surface.positions(), positions);
        let gravity = StepConfig {
            gravity: -Vec3::Z,
            ..config()
        };
        assert_eq!(surface.step(gravity, &[]), legacy.step(gravity, &[]));
        assert_eq!(surface.positions(), legacy.positions());
        assert_eq!(surface.velocities(), legacy.velocities());
        surface.reset();
        assert_eq!(surface.mesh_contact(), SolidMeshContact::Surface);
    }
}
