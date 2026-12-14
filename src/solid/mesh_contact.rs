use crate::{MeshCollider, Vec3};

const MAX_SWEEP_DEFLECTIONS: usize = 4;
const RANGE_ERROR: &str = "solid mesh contact is outside the numerical range";

pub(super) fn project(
    positions: &mut [Vec3],
    previous: &[Vec3],
    inverse_mass: &[f64],
    boundary: &[usize],
    touched: &mut [bool],
    radius: f64,
    meshes: &[MeshCollider],
) -> Result<(), String> {
    for &vertex in boundary {
        if inverse_mass[vertex] == 0.0 {
            continue;
        }
        let start = previous[vertex];
        let mut point = positions[vertex];
        if !(point - start).is_finite() {
            return Err(RANGE_ERROR.into());
        }
        touched[vertex] |= sweep_motion(start, &mut point, radius, meshes)?;

        // The sweep protects initially separated paths. A shallow overlap can
        // remain when the substep already started touching multiple features.
        for mesh in meshes {
            let Some(hit) = mesh.nearest_point(point, radius) else {
                continue;
            };
            let overlap = radius - hit.distance;
            if overlap <= 0.0 {
                continue;
            }
            let normal = (point - hit.mesh_point).normalized().unwrap_or_else(|| {
                let entry_side = (start - hit.mesh_point).dot(hit.normal);
                if entry_side < 0.0 {
                    -hit.normal
                } else {
                    hit.normal
                }
            });
            point += normal * overlap;
            point -= friction_offset(point - start, normal, overlap, mesh.friction())?;
            touched[vertex] = true;
        }
        if !point.is_finite() {
            return Err(RANGE_ERROR.into());
        }
        positions[vertex] = point;
    }
    Ok(())
}

fn sweep_motion(
    mut start: Vec3,
    end: &mut Vec3,
    radius: f64,
    meshes: &[MeshCollider],
) -> Result<bool, String> {
    let mut touched = false;
    for _ in 0..MAX_SWEEP_DEFLECTIONS {
        if start == *end {
            return Ok(touched);
        }
        let earliest = meshes
            .iter()
            .enumerate()
            .filter_map(|(index, mesh)| {
                mesh.sweep_sphere(start, *end, radius)
                    .map(|hit| (index, mesh.friction(), hit))
            })
            .min_by(|(a, _, first), (b, _, second)| {
                first
                    .fraction
                    .total_cmp(&second.fraction)
                    .then(a.cmp(b))
                    .then(first.triangle.cmp(&second.triangle))
            });
        let Some((_, friction, hit)) = earliest else {
            return Ok(touched);
        };
        touched = true;

        // Preserve tangential travel after the hit, then sweep that changed
        // segment again because it can encounter a different wall or feature.
        let separation = if radius == 0.0 {
            // Keep a zero-width contact on its entry side in floating point.
            // Otherwise a subsequent sweep starts exactly on a two-sided face
            // and cannot distinguish withdrawal from another crossing.
            let coordinates = [start, *end, hit.point];
            let scale = coordinates.iter().fold(f64::MIN_POSITIVE, |scale, p| {
                scale.max(p.x.abs()).max(p.y.abs()).max(p.z.abs())
            });
            (16.0 * f64::EPSILON) * scale
        } else {
            radius
        };
        start = hit.point + hit.normal * separation;
        let remainder = *end - start;
        let normal_correction = (-remainder.dot(hit.normal)).max(0.0);
        let remainder = remainder + hit.normal * normal_correction;
        *end = start + remainder
            - friction_offset(remainder, hit.normal, normal_correction, friction)?;
        if !start.is_finite() || !end.is_finite() {
            return Err(RANGE_ERROR.into());
        }
    }
    // At a corner with repeated blockers, keep the last verified hit rather
    // than committing an untested segment after the deflection budget.
    *end = start;
    Ok(touched)
}

fn friction_offset(
    displacement: Vec3,
    normal: Vec3,
    normal_correction: f64,
    friction: f64,
) -> Result<Vec3, String> {
    if friction == 0.0 || normal_correction == 0.0 {
        return Ok(Vec3::ZERO);
    }
    let tangent = displacement - normal * displacement.dot(normal);
    let slip = tangent.x.hypot(tangent.y).hypot(tangent.z);
    if !slip.is_finite() {
        return Err(RANGE_ERROR.into());
    }
    if slip == 0.0 {
        return Ok(Vec3::ZERO);
    }
    Ok(tangent * ((friction * normal_correction).min(slip) / slip))
}

pub(super) fn penetration(
    point: Vec3,
    radius: f64,
    meshes: &[MeshCollider],
) -> Result<f64, String> {
    let mut maximum = 0.0_f64;
    for mesh in meshes {
        if !(point - mesh.translation()).is_finite() {
            return Err(RANGE_ERROR.into());
        }
        if let Some(hit) = mesh.nearest_point(point, radius) {
            maximum = maximum.max(radius - hit.distance);
        }
    }
    Ok(maximum)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::solid::{
        Solid, SolidAdaptiveOptions, SolidElasticity, SolidMaterial, SolidModel, SolidSolver,
        SolidVolumeOutcome, SolidVolumeRejection,
    };
    use crate::{Collider, StepConfig, TriangleMesh};

    const BASE: f64 = 0.1;
    const RADIUS: f64 = 0.002;

    fn panel() -> Arc<TriangleMesh> {
        Arc::new(
            TriangleMesh::new(
                vec![
                    Vec3::new(0.0, -0.15, 0.06),
                    Vec3::new(0.0, 0.15, 0.06),
                    Vec3::new(0.0, 0.15, 0.16),
                    Vec3::new(0.0, -0.15, 0.16),
                ],
                vec![[0, 1, 2], [0, 2, 3]],
            )
            .unwrap(),
        )
    }

    fn body(solver: SolidSolver, radius_m: f64) -> Solid {
        let rest = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z].map(|p| p * BASE);
        SolidModel::new(
            rest.to_vec(),
            vec![[0, 1, 2, 3]],
            &[0, 1, 2],
            SolidMaterial {
                radius_m,
                ..SolidMaterial::default()
            },
        )
        .unwrap()
        .with_elasticity(SolidElasticity::StableNeoHookean)
        .unwrap()
        .with_solver(solver)
        .unwrap()
        .instantiate()
    }

    fn config() -> StepConfig {
        StepConfig {
            dt: 0.002,
            substeps: 1,
            iterations: 6,
            gravity: Vec3::ZERO,
            damping: 0.0,
        }
    }

    #[test]
    fn fast_tetrahedron_apex_hits_the_earliest_wall_for_both_solvers() {
        let geometry = panel();
        let far = MeshCollider::new(Arc::clone(&geometry), Vec3::X * 0.055, 0.0).unwrap();
        let near = MeshCollider::new(geometry, Vec3::X * 0.03, 0.0).unwrap();
        for solver in [SolidSolver::Xpbd, SolidSolver::VertexBlockDescent] {
            for radius in [0.0, RADIUS] {
                let mut unprotected = body(solver, radius);
                unprotected
                    .set_vertex_forces(&[Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, Vec3::X * 1_500.0])
                    .unwrap();
                let mut protected = unprotected.clone();
                let original = unprotected.step(config(), &[]).unwrap();
                assert!(unprotected.positions()[3].x > 0.055 + radius);
                assert!(original.min_volume_ratio > 0.0);
                let diagnostics = protected
                    .step_with_meshes(config(), &[], &[far.clone(), near.clone()])
                    .unwrap();
                assert!((protected.positions()[3].x - (0.03 - radius)).abs() < 1e-12);
                assert_eq!(diagnostics.active_contacts, 1);
                assert!(diagnostics.max_penetration_m < 1e-12);
                assert!(diagnostics.min_volume_ratio > 0.0);
                assert_eq!(&protected.positions()[..3], &unprotected.positions()[..3]);
            }
        }
    }

    #[test]
    fn oblique_impact_preserves_free_slide_spends_friction_and_allows_withdrawal() {
        let geometry = panel();
        let frictionless = MeshCollider::new(Arc::clone(&geometry), Vec3::ZERO, 0.0).unwrap();
        let rough = MeshCollider::new(geometry, Vec3::ZERO, 2.0).unwrap();
        let start = Vec3::new(-0.02, 0.0, 0.10);
        let proposed = Vec3::new(0.02, 0.04, 0.10);
        for radius in [0.0, RADIUS] {
            let mut end = proposed;
            let smooth = std::slice::from_ref(&frictionless);
            assert!(sweep_motion(start, &mut end, radius, smooth).unwrap());
            assert!(end.x < 0.0);
            assert!((end.x + radius).abs() < 1e-12);
            assert!((end.y - proposed.y).abs() < 1e-12);
            let mut retreat = end - Vec3::X * 0.05;
            assert!(!sweep_motion(end, &mut retreat, radius, smooth).unwrap());

            let mut end = proposed;
            assert!(sweep_motion(start, &mut end, radius, std::slice::from_ref(&rough)).unwrap());
            assert!((end.x + radius).abs() < 1e-12);
            assert!((end.y - (0.02 - radius)).abs() < 1e-12);
        }
    }

    #[test]
    fn analytic_and_triangle_obstacles_share_contact_diagnostics() {
        let mut body = body(SolidSolver::VertexBlockDescent, RADIUS);
        body.set_vertex_forces(&[
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::new(1_500.0, -1_500.0, 0.0),
        ])
        .unwrap();
        let floor = Collider::plane(Vec3::Y, -0.015, 0.0).unwrap();
        let wall = MeshCollider::new(panel(), Vec3::X * 0.03, 0.0).unwrap();
        let result = body.step_with_meshes(config(), &[floor], &[wall]).unwrap();
        assert!((body.positions()[3].x - (0.03 - RADIUS)).abs() < 1e-12);
        assert!((body.positions()[3].y - (-0.015 + RADIUS)).abs() < 1e-12);
        assert_eq!(result.active_contacts, 1);
        assert!(result.max_penetration_m < 1e-12);
    }

    #[test]
    fn redirected_tangent_sweep_stops_at_a_second_wall() {
        let geometry = panel();
        let wall_x = MeshCollider::new(Arc::clone(&geometry), Vec3::ZERO, 0.0).unwrap();
        let wall_y =
            MeshCollider::with_pose(geometry, Vec3::Y * 0.035, [1.0, 0.0, 0.0, 1.0], 0.0).unwrap();
        let mut end = Vec3::new(0.02, 0.05, 0.10);
        assert!(
            sweep_motion(
                Vec3::new(-0.02, 0.0, 0.10),
                &mut end,
                RADIUS,
                &[wall_y, wall_x],
            )
            .unwrap()
        );
        assert!((end.x + RADIUS).abs() < 1e-12);
        assert!((end.y - (0.035 - RADIUS)).abs() < 1e-12);
        assert_eq!(end.z, 0.10);
    }

    #[test]
    fn mesh_accuracy_replays_direct_finer_frame_from_the_same_scene() {
        let wall = MeshCollider::new(panel(), Vec3::X * 0.03, 0.0).unwrap();
        let meshes = std::slice::from_ref(&wall);
        let mut adaptive = body(SolidSolver::VertexBlockDescent, RADIUS);
        adaptive
            .set_vertex_forces(&[Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, Vec3::X * 1_500.0])
            .unwrap();
        let mut direct = adaptive.clone();
        let finer = direct
            .step_with_meshes(
                StepConfig {
                    substeps: 2,
                    ..config()
                },
                &[],
                meshes,
            )
            .unwrap();
        let result = adaptive
            .step_adaptive_with_meshes(
                config(),
                &[],
                &[],
                meshes,
                SolidAdaptiveOptions {
                    max_halvings: 1,
                    position_tolerance_m: Some(1.0),
                    minimum_volume_ratio: Some(0.2),
                },
            )
            .unwrap();
        assert!(
            matches!(result, SolidVolumeOutcome::Advanced { diagnostics, stats }
            if diagnostics == finer && stats.attempts == 2 && stats.comparisons == 1
                && stats.volume_projections == 0 && stats.minimum_substep_volume_ratio.unwrap() > 0.2)
        );
        assert_eq!(adaptive.positions(), direct.positions());
        assert_eq!(adaptive.velocities(), direct.velocities());
        assert_eq!(adaptive.diagnostics().active_contacts, 1);
    }

    #[test]
    fn incompatible_mesh_and_volume_floor_roll_back_and_invalid_meshes_preflight() {
        let geometry = Arc::new(
            TriangleMesh::new(
                vec![
                    Vec3::new(-1.0, -1.0, 0.085),
                    Vec3::new(1.0, -1.0, 0.085),
                    Vec3::new(0.0, 1.0, 0.085),
                ],
                vec![[0, 1, 2]],
            )
            .unwrap(),
        );
        let ceiling = MeshCollider::new(geometry, Vec3::ZERO, 0.0).unwrap();
        let mut body = body(SolidSolver::VertexBlockDescent, RADIUS);
        body.positions[3].z = 0.08;
        body.set_vertex_forces(&[Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, Vec3::Z])
            .unwrap();
        let before = body.clone();
        let targets = [(1, Vec3::new(BASE, 0.005, 0.0))];
        let options = SolidAdaptiveOptions {
            max_halvings: 1,
            position_tolerance_m: None,
            minimum_volume_ratio: Some(0.95),
        };
        let result = body
            .step_adaptive_with_meshes(
                config(),
                &[],
                &targets,
                std::slice::from_ref(&ceiling),
                options,
            )
            .unwrap();
        assert!(matches!(result, SolidVolumeOutcome::Rejected {
            reason: SolidVolumeRejection::VolumeFloorUnsatisfied, stats, ..
        } if stats.attempts == 2 && stats.volume_projections > 0 && stats.minimum_substep_volume_ratio.unwrap() < 0.95));
        let compliant = ceiling.clone().with_normal_compliance(1e-5).unwrap();
        let moving = ceiling.with_velocity(Vec3::ZERO, Vec3::Z).unwrap();
        assert!(
            body.step_with_targets_and_meshes(config(), &[], &targets, &[compliant])
                .is_err()
        );
        assert!(
            body.step_adaptive_with_meshes(config(), &[], &targets, &[moving], options)
                .is_err()
        );
        assert_eq!(body.positions(), before.positions());
        assert_eq!(body.velocities(), before.velocities());
        assert_eq!(body.anchors, before.anchors);
        assert_eq!(body.diagnostics(), before.diagnostics());
        assert_eq!(body.vertex_forces(), before.vertex_forces());
    }
}
