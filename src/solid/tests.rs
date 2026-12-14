use super::*;
use crate::batch::{Batch, BatchExecutor};
use std::sync::Arc;

const UNIT_TET: [Vec3; 4] = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z];

#[test]
fn interface_rejects_immovable_overlap_and_invalid_correspondence() {
    let mut a = Solid::new(
        UNIT_TET.to_vec(),
        vec![[0, 1, 2, 3]],
        &[0],
        SolidMaterial::default(),
    )
    .unwrap();
    let mut b = a.clone();
    let pair = InterfacePoint {
        vertex: 0,
        face: [1, 2, 0],
        weights: [0., 0., 1.],
    };
    let cfg = StepConfig {
        gravity: Vec3::ZERO,
        ..Default::default()
    };
    let patch = SolidInterface {
        normal: Vec3::Z,
        friction: 0.,
        max_offset_m: 0.01,
        tolerance_m: 1e-8,
    };
    assert!(
        a.step_interface(&mut b, cfg, patch, &[pair])
            .unwrap_err()
            .contains("gap")
    );
    assert_eq!(a.positions(), UNIT_TET);
    assert_eq!(b.positions(), UNIT_TET);
    for bad in [
        InterfacePoint {
            face: [1, 1, 0],
            ..pair
        },
        InterfacePoint {
            weights: [-0.1, 0.1, 1.],
            ..pair
        },
        InterfacePoint {
            weights: [0., 0., f64::NAN],
            ..pair
        },
    ] {
        assert!(
            a.step_interface(&mut b, cfg, patch, &[bad])
                .unwrap_err()
                .contains("boundary")
        );
    }
    assert!(
        a.step_interface(&mut b, cfg, patch, &[pair, pair])
            .unwrap_err()
            .contains("duplicate")
    );
}

#[test]
fn interface_distributes_impulse_and_clamps_friction_without_tension() {
    let material = SolidMaterial {
        density_kg_m3: 24.,
        radius_m: 0.,
        ..Default::default()
    };
    let mut a = Solid::new(
        UNIT_TET.map(|v| v + Vec3::new(0.25, 0.25, 0.)).to_vec(),
        vec![[0, 1, 2, 3]],
        &[],
        material,
    )
    .unwrap();
    let mut b = Solid::new(
        vec![Vec3::ZERO, Vec3::X, Vec3::Y, -Vec3::Z],
        vec![[0, 2, 1, 3]],
        &[],
        material,
    )
    .unwrap();
    let point = InterfacePoint {
        vertex: 0,
        face: [0, 1, 2],
        weights: [0.5, 0.25, 0.25],
    };
    let contact = SolidInterface {
        normal: -Vec3::Z,
        friction: 0.3,
        max_offset_m: 0.01,
        tolerance_m: 1e-10,
    };
    let cfg = StepConfig {
        dt: 0.001,
        substeps: 1,
        iterations: 1,
        gravity: Vec3::ZERO,
        damping: 0.,
    };
    a.set_vertex_forces(&[Vec3::new(2., 0., -1.); 4]).unwrap();
    let p = a.step_interface(&mut b, cfg, contact, &[point]).unwrap()[0];
    let expected = Vec3::new(0.3, 0., -1.) / 1.375;
    assert!((p.force_on_second_n - expected).length() < 1e-8);
    assert!(p.gap_m.abs() < 1e-12);
    for (i, w) in point.weights.into_iter().enumerate() {
        assert!((b.velocities()[i] - expected * (w * cfg.dt)).length() < 1e-10);
    }
    let momentum = a
        .velocities()
        .iter()
        .chain(b.velocities())
        .fold(Vec3::ZERO, |s, &v| s + v);
    assert!((momentum - Vec3::new(0.008, 0., -0.004)).length() < 1e-10);
    a.reset();
    b.reset();
    a.set_vertex_forces(&[Vec3::Z; 4]).unwrap();
    let p = a.step_interface(&mut b, cfg, contact, &[point]).unwrap()[0];
    assert_eq!(p.force_on_second_n, Vec3::ZERO);
    assert!(p.gap_m > 0.);
}

#[test]
fn xpbd_plane_reactions_balance_frame_momentum_and_restore_on_failure() {
    let mut body = Solid::new(
        UNIT_TET.to_vec(),
        vec![[0, 1, 2, 3]],
        &[],
        SolidMaterial {
            density_kg_m3: 24.,
            radius_m: 0.,
            ..Default::default()
        },
    )
    .unwrap();
    let floor = Collider::plane(Vec3::Z, 0., 0.25).unwrap();
    let far = Collider::plane(Vec3::X, -10., 0.).unwrap();
    let cfg = StepConfig {
        dt: 0.004,
        substeps: 4,
        iterations: 5,
        gravity: Vec3::new(4., 0., -10.),
        damping: 0.,
    };
    body.step(cfg, &[floor, far]).unwrap();
    let rows = body.plane_reactions().unwrap().to_vec();
    let points = body.plane_contacts().unwrap().collect::<Vec<_>>();
    assert_eq!(points.len(), 3);
    let mut sum = PlaneReaction::default();
    for (index, p) in points.iter().enumerate() {
        assert_eq!((p.plane, p.vertex), (0, index));
        sum.force_n += p.force_n;
        sum.torque_nm += p.torque_nm;
        assert!(p.force_n.x <= -0.25 * p.force_n.z + 1e-8);
    }
    assert!((sum.force_n - rows[0].force_n).length() < 1e-9);
    assert!((sum.torque_nm - rows[0].torque_nm).length() < 1e-9);
    assert_eq!(rows[1], PlaneReaction::default());
    let load = rows[0].force_n;
    assert!(load.z < 0. && load.x > 0. && load.x <= -0.25 * load.z + 1e-8);
    // Unit mass per vertex. Internal XPBD updates conserve total momentum.
    let mut impulse = (cfg.gravity * 4. - load) * cfg.dt;
    for &v in body.velocities() {
        impulse -= v;
    }
    assert!(impulse.length() < 1e-10);
    let crush = Collider::plane(Vec3::Z, 2., 0.).unwrap();
    assert!(body.step(cfg, &[crush]).is_err());
    assert_eq!(body.plane_reactions().unwrap(), rows);
    assert_eq!(body.plane_contacts().unwrap().collect::<Vec<_>>(), points);
    body.reset();
    assert!(body.plane_reactions().unwrap().is_empty());
    assert_eq!(body.plane_contacts().unwrap().len(), 0);
}

#[test]
fn elastic_response_is_the_negative_energy_gradient_on_shared_vertices() {
    let mut rest = UNIT_TET.to_vec();
    rest.push(Vec3::new(0.2, 0.1, -0.7));
    let mut solid = Solid::new(
        rest,
        vec![[0, 1, 2, 3], [0, 1, 2, 4]],
        &[],
        SolidMaterial::default(),
    )
    .unwrap();
    solid.positions[1] = Vec3::new(0.94, 0.11, -0.03);
    solid.positions[2] = Vec3::new(0.21, 1.05, 0.08);
    solid.positions[4] += Vec3::new(-0.01, 0.07, 0.02);
    for law in [
        SolidElasticity::StVenantKirchhoff,
        SolidElasticity::StableNeoHookean,
    ] {
        solid.set_elasticity(law).unwrap();
        let response = solid.elastic_response().unwrap();
        let mut force = Vec3::ZERO;
        let mut torque = Vec3::ZERO;
        for (i, &f) in response.elastic_forces_n.iter().enumerate() {
            force += f;
            torque += solid.positions[i].cross(f);
            let energy = |delta| {
                let mut trial = solid.clone();
                trial.positions[i] += delta;
                trial
                    .elastic_response()
                    .unwrap()
                    .elements
                    .iter()
                    .map(|e| e.strain_energy_j)
                    .sum::<f64>()
            };
            for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
                let offset = axis * 1e-6;
                let restoring = (energy(-offset) - energy(offset)) / 2e-6;
                assert!((restoring - f.dot(axis)).abs() < 2e-5);
            }
        }
        assert!(force.length() < 1e-10);
        assert!(torque.length() < 1e-10);
    }
}

#[test]
fn elastic_response_rotates_stress_and_resolves_small_neo_hookean_strain() {
    let mut solid = Solid::new(
        UNIT_TET.to_vec(),
        vec![[0, 2, 1, 3]],
        &[0, 1, 2, 3],
        SolidMaterial {
            young_modulus_pa: 1200.0,
            poisson_ratio: 0.0,
            ..SolidMaterial::default()
        },
    )
    .unwrap();
    let r = std::f64::consts::FRAC_1_SQRT_2;
    let targets: Vec<_> = UNIT_TET
        .map(|p| Vec3::new(r * (1.5 * p.x - p.y), r * (1.5 * p.x + p.y), p.z))
        .into_iter()
        .enumerate()
        .collect();
    solid.step_with_targets(config(), &[], &targets).unwrap();
    // Uniaxial Cauchy stress 1125 Pa rotated 45 degrees around z.
    let response = solid.elastic_response().unwrap();
    for (actual, expected) in response.elements[0]
        .cauchy_pa
        .into_iter()
        .zip([562.5, 562.5, 0.0, 562.5, 0.0, 0.0])
    {
        assert!((actual - expected).abs() < 1e-10);
    }
    solid.reset();
    solid
        .set_elasticity(SolidElasticity::StableNeoHookean)
        .unwrap();
    solid.positions[1].x += 1e-9;
    let energy = solid.elastic_response().unwrap().elements[0].strain_energy_j;
    assert!((energy - 1e-16).abs() < 1e-22);
}

fn config() -> StepConfig {
    StepConfig {
        dt: 0.004,
        substeps: 2,
        iterations: 12,
        gravity: Vec3::ZERO,
        damping: 0.0,
    }
}

fn two_volume_rest() -> Vec<Vec3> {
    UNIT_TET
        .into_iter()
        .chain(UNIT_TET.map(|p| p * 0.5 + Vec3::X * 2.0))
        .collect()
}

fn assert_same_dynamics(actual: &Solid, expected: &Solid) {
    let bits = |point: &Vec3| [point.x.to_bits(), point.y.to_bits(), point.z.to_bits()];
    assert!(
        actual
            .positions()
            .iter()
            .map(bits)
            .eq(expected.positions().iter().map(bits))
    );
    assert!(
        actual
            .velocities()
            .iter()
            .map(bits)
            .eq(expected.velocities().iter().map(bits))
    );
    assert_eq!(actual.anchors, expected.anchors);
    assert_eq!(actual.vertex_forces(), expected.vertex_forces());
    assert_eq!(actual.diagnostics(), expected.diagnostics());
}

#[test]
fn solid_model_shares_topology_across_clones_and_interleaved_worlds() {
    let rest = two_volume_rest();
    let elements = vec![[0, 1, 2, 3], [4, 6, 5, 7]];
    let pins = [4, 0, 4];
    let material = SolidMaterial::default();
    let model = SolidModel::new(rest.clone(), elements.clone(), &pins, material).unwrap();
    assert_eq!(model.vertex_count(), rest.len());
    assert_eq!(model.pinned_vertices(), &pins);
    let mut seed = model.clone().instantiate();
    seed.set_vertex_forces(&[Vec3::X; 8]).unwrap();
    let mut parallel = Batch::replicated(seed, 2).unwrap();
    let mut serial = std::array::from_fn::<_, 2, _>(|_| {
        let mut solid = Solid::new(rest.clone(), elements.clone(), &pins, material).unwrap();
        solid.set_vertex_forces(&[Vec3::X; 8]).unwrap();
        solid
    });
    let [first, second] = parallel.worlds() else {
        panic!("fixture needs two worlds");
    };
    assert!(Arc::ptr_eq(&first.topology, &model.topology));
    assert!(Arc::ptr_eq(&first.topology, &second.topology));
    assert!(!Arc::ptr_eq(&first.topology, &serial[0].topology));
    assert_ne!(first.tetrahedra.as_ptr(), second.tetrahedra.as_ptr());
    assert_ne!(first.positions().as_ptr(), second.positions().as_ptr());
    assert_ne!(first.anchors.as_ptr(), second.anchors.as_ptr());
    parallel.worlds_mut()[0]
        .set_vertex_forces(&[Vec3::Z; 8])
        .unwrap();
    serial[0].set_vertex_forces(&[Vec3::Z; 8]).unwrap();
    assert_eq!(
        parallel.worlds()[1].vertex_forces(),
        Some([Vec3::X; 8].as_slice())
    );

    let mut workers = BatchExecutor::new(2).unwrap();
    let advance = |tick: usize,
                   parallel: &mut Batch<Solid>,
                   serial: &mut [Solid; 2],
                   workers: &mut BatchExecutor| {
        let step = |world: usize, solid: &mut Solid| {
            let cfg = StepConfig {
                dt: [0.004, 0.002, 0.003, 0.005][(tick + 2 * world) % 4],
                substeps: world + 1,
                ..config()
            };
            let offset = (tick + 1) as f64 * (world + 1) as f64 * 0.001;
            solid.step_with_targets(
                cfg,
                &[],
                &[(4, Vec3::X * 2.0 + Vec3::Y * offset), (0, Vec3::Z * offset)],
            )
        };
        let actual = parallel.run_with_executor(workers, step).unwrap();
        for (world, expected) in serial.iter_mut().enumerate() {
            assert_eq!(actual[world], step(world, expected));
            assert!(actual[world].is_ok());
            assert_same_dynamics(&parallel.worlds()[world], expected);
            assert!(Arc::ptr_eq(
                &parallel.worlds()[world].topology,
                &model.topology
            ));
        }
    };
    for tick in 0..3 {
        advance(tick, &mut parallel, &mut serial, &mut workers);
    }
    let checkpoint = parallel.clone();
    let serial_checkpoint = serial.clone();
    for tick in 3..6 {
        advance(tick, &mut parallel, &mut serial, &mut workers);
    }

    let neighbor = parallel.worlds()[1].clone();
    parallel.worlds_mut()[0] = checkpoint.worlds()[0].clone();
    serial[0] = serial_checkpoint[0].clone();
    assert_same_dynamics(&parallel.worlds()[1], &neighbor);
    assert_same_dynamics(&parallel.worlds()[0], &serial[0]);
    assert_ne!(
        parallel.worlds()[0].tetrahedra.as_ptr(),
        checkpoint.worlds()[0].tetrahedra.as_ptr()
    );
    assert!(Arc::ptr_eq(
        &parallel.worlds()[0].topology,
        &checkpoint.worlds()[0].topology
    ));
    advance(6, &mut parallel, &mut serial, &mut workers);

    parallel.worlds_mut()[1].reset();
    serial[1].reset();
    assert_eq!(parallel.worlds()[1].positions(), rest);
    assert!(parallel.worlds()[1].vertex_forces().is_none());
    assert_same_dynamics(&parallel.worlds()[0], &serial[0]);
    assert_same_dynamics(&parallel.worlds()[1], &serial[1]);
    for tick in 7..10 {
        advance(tick, &mut parallel, &mut serial, &mut workers);
    }
}

#[test]
fn shared_topology_isolates_failed_prepare_from_a_concurrent_world() {
    let rest = two_volume_rest();
    let elements = vec![[0, 1, 2, 3], [4, 5, 6, 7]];
    let material = SolidMaterial {
        young_modulus_pa: 0.1,
        poisson_ratio: 0.0,
        ..SolidMaterial::default()
    };
    let model = SolidModel::new(rest.clone(), elements.clone(), &[0, 4], material).unwrap();
    let mut parallel = Batch::replicated(model.instantiate(), 2).unwrap();
    let mut serial = std::array::from_fn::<_, 2, _>(|_| {
        Solid::new(rest.clone(), elements.clone(), &[0, 4], material).unwrap()
    });
    let usual = config();
    let alternate = StepConfig {
        dt: 0.003,
        substeps: 1,
        ..usual
    };
    for (world, cfg) in [usual, alternate].into_iter().enumerate() {
        parallel.worlds_mut()[world]
            .set_vertex_forces(&[Vec3::Y; 8])
            .unwrap();
        serial[world].set_vertex_forces(&[Vec3::Y; 8]).unwrap();
        parallel.worlds_mut()[world].step(cfg, &[]).unwrap();
        serial[world].step(cfg, &[]).unwrap();
    }
    let before = parallel.clone();
    let tiny = StepConfig {
        dt: 1e-153,
        substeps: 1,
        ..usual
    };
    // At this h only the first tetrahedron can represent all scaled compliances.
    tiny.validate().unwrap();
    let targets = [(0, Vec3::Y * 0.005), (4, Vec3::X * 2.0 + Vec3::Y * 0.002)];
    let results = parallel
        .run(2, |index, solid| {
            let cfg = if index == 0 { tiny } else { alternate };
            solid.step_with_targets(cfg, &[], &targets)
        })
        .unwrap();
    assert!(
        results[0]
            .as_ref()
            .unwrap_err()
            .contains("squared substep duration")
    );
    assert_eq!(
        results[1],
        serial[1].step_with_targets(alternate, &[], &targets)
    );
    assert_same_dynamics(&parallel.worlds()[0], &before.worlds()[0]);
    assert_same_dynamics(&parallel.worlds()[1], &serial[1]);

    let repaired = parallel
        .run(2, |index, solid| {
            let cfg = [usual, alternate][index];
            solid.step_with_targets(cfg, &[], &targets)
        })
        .unwrap();
    for (index, cfg) in [usual, alternate].into_iter().enumerate() {
        assert_eq!(
            repaired[index],
            serial[index].step_with_targets(cfg, &[], &targets)
        );
        assert_same_dynamics(&parallel.worlds()[index], &serial[index]);
        assert!(Arc::ptr_eq(
            &parallel.worlds()[index].topology,
            &model.topology
        ));
    }
}

#[test]
fn rigid_motion_and_rotated_affine_stretch_have_correct_diagnostics() {
    let modes = [[0, 1, 2, 3], [2, 3, 1, 0]];
    for mode in modes {
        let mut solid = Solid::new(
            UNIT_TET.to_vec(),
            vec![mode],
            &[0, 1, 2, 3],
            SolidMaterial::default(),
        )
        .unwrap();
        let offset = Vec3::new(0.2, -0.1, 0.3);
        let rigid = UNIT_TET.map(|p| Vec3::new(-p.y, p.x, p.z) + offset);
        let targets: Vec<_> = rigid.into_iter().enumerate().collect();
        let diag = solid.step_with_targets(config(), &[], &targets).unwrap();
        assert_eq!(solid.positions(), &rigid);
        assert!(diag.max_abs_green_strain < 1e-14);
        assert!(diag.max_abs_volume_change < 1e-14);
        assert!(diag.max_abs_stretch < 1e-14);

        solid.reset();
        let r = std::f64::consts::FRAC_1_SQRT_2;
        // Apply the principal stretches to XY axes rotated by 45 degrees.
        let stretch =
            UNIT_TET.map(|p| Vec3::new(1.2 * r * (p.x - p.y), 0.9 * r * (p.x + p.y), 1.1 * p.z));
        let targets: Vec<_> = stretch.into_iter().enumerate().collect();
        let diag = solid.step_with_targets(config(), &[], &targets).unwrap();
        assert!((diag.max_abs_stretch - 0.2).abs() < 1e-14);
        assert!((diag.max_abs_green_strain - 0.22).abs() < 1e-14);
        assert!((diag.min_volume_ratio - 1.188).abs() < 1e-14);
        assert!((diag.max_abs_volume_change - 0.188).abs() < 1e-14);
    }
}

#[test]
fn positive_and_negative_traction_match_the_green_strain_root() {
    let length = 0.2;
    let material = SolidMaterial {
        young_modulus_pa: 120_000.0,
        poisson_ratio: 0.0,
        ..SolidMaterial::default()
    };
    let mut solid = Solid::new(
        UNIT_TET.map(|p| p * length).to_vec(),
        vec![[0, 1, 2, 3]],
        &[0, 2, 3],
        material,
    )
    .unwrap();
    let cfg = StepConfig {
        dt: 0.00025,
        substeps: 1,
        iterations: 16,
        damping: 24.0,
        ..config()
    };
    for force in [20.0, -20.0] {
        let mut loads = [Vec3::ZERO; 4];
        loads[1] = Vec3::X * force;
        solid.set_vertex_forces(&loads).unwrap();
        for _ in 0..4000 {
            solid.step(cfg, &[]).unwrap();
        }
        let target = force / (material.young_modulus_pa * length * length / 6.0);
        let (mut low, mut high) = (0.8, 1.2);
        for _ in 0..54 {
            let stretch = (low + high) * 0.5;
            if 0.5 * stretch * (stretch * stretch - 1.0) < target {
                low = stretch;
            } else {
                high = stretch;
            }
        }
        let expected = length * (low + high) * 0.5;
        assert!((solid.positions()[1].x - expected).abs() < 1e-5);
        assert!(solid.velocities()[1].length() < 1e-5);
    }
}

#[test]
fn lumped_mass_and_held_forces_give_uniform_translation() {
    let material = SolidMaterial {
        density_kg_m3: 12.0,
        ..SolidMaterial::default()
    };
    let rest = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z, -Vec3::Z * 2.0];
    let mut solid = Solid::new(
        rest.to_vec(),
        vec![[0, 1, 2, 3], [0, 1, 2, 4]],
        &[],
        material,
    )
    .unwrap();
    let masses = [1.5, 1.5, 1.5, 0.5, 1.0];
    let acceleration = Vec3::new(0.7, 6.0, -2.5);
    solid
        .set_vertex_forces(&masses.map(|mass| acceleration * mass))
        .unwrap();
    let config = StepConfig {
        gravity: Vec3::new(1.0, 0.0, -0.1),
        damping: 1.3,
        ..config()
    };
    let h = config.dt / config.substeps as f64;
    let mut displacement = Vec3::ZERO;
    let mut speed = Vec3::ZERO;
    for _ in 0..6 {
        for _ in 0..config.substeps {
            speed = speed * (-config.damping * h).exp() + (config.gravity + acceleration) * h;
            displacement += speed * h;
        }
        let diag = solid.step(config, &[]).unwrap();
        assert!(diag.max_abs_green_strain < 1e-12);
        for (point, initial) in solid.positions().iter().zip(rest) {
            assert!((*point - initial - displacement).length() < 1e-12);
        }
        for velocity in solid.velocities() {
            assert!((*velocity - speed).length() < 1e-11);
        }
    }
    solid.reset();
    assert!(solid.vertex_forces().is_none());
    assert_eq!(solid.diagnostics(), SolidDiagnostics::default());
}

#[test]
fn inversion_after_a_partial_frame_rolls_back_targets_kinematics_and_diagnostics() {
    let mut solid = Solid::new(
        UNIT_TET.to_vec(),
        vec![[0, 1, 2, 3]],
        &[0, 1, 2, 3],
        SolidMaterial::default(),
    )
    .unwrap();
    let config = StepConfig {
        substeps: 4,
        ..config()
    };
    solid
        .step_with_targets(config, &[], &[(3, Vec3::Z * 1.2)])
        .unwrap();
    let saved = solid.clone();
    let rejection = solid
        .step_with_targets(config, &[], &[(1, Vec3::X * 1.1), (3, -Vec3::Z)])
        .unwrap_err();
    assert!(rejection.contains("inverted"));
    assert_eq!(solid.positions(), saved.positions());
    assert_eq!(solid.velocities(), saved.velocities());
    assert_eq!(solid.anchors, saved.anchors);
    assert_eq!(solid.diagnostics(), saved.diagnostics());
    solid.step(config, &[]).unwrap();
    assert_eq!(solid.positions(), saved.positions());
}

#[test]
fn partially_failed_substep_preparation_keeps_the_previous_timestep_reusable() {
    let rest = UNIT_TET
        .into_iter()
        .chain(UNIT_TET.map(|p| p * 0.5 + Vec3::X * 2.0))
        .collect();
    let mut solid = Solid::new(
        rest,
        vec![[0, 1, 2, 3], [4, 5, 6, 7]],
        &[0, 4],
        SolidMaterial {
            young_modulus_pa: 0.1,
            poisson_ratio: 0.0,
            ..SolidMaterial::default()
        },
    )
    .unwrap();
    let usual = config();
    solid.step(usual, &[]).unwrap();
    let mut control = solid.clone();
    let tiny_substep = StepConfig {
        dt: 1e-153,
        substeps: 1,
        ..usual
    };
    // The larger tetrahedron's compliance still fits, while the next overflows.
    tiny_substep.validate().unwrap();
    let targets = [(0, Vec3::Y * 0.005), (4, Vec3::X * 2.0 + Vec3::Y * 0.002)];
    let error = solid
        .step_with_targets(tiny_substep, &[], &targets)
        .unwrap_err();
    assert!(error.contains("compliance divided by the squared substep duration"));
    assert_eq!(solid.positions(), control.positions());
    assert_eq!(solid.diagnostics(), control.diagnostics());
    assert_eq!(solid.anchors, control.anchors);
    let repaired = solid.step_with_targets(usual, &[], &targets).unwrap();
    let expected = control.step_with_targets(usual, &[], &targets).unwrap();
    assert_eq!(repaired, expected);
    assert_eq!(solid.positions(), control.positions());
    assert_eq!(solid.velocities(), control.velocities());
}

#[test]
fn contact_uses_boundary_vertices_and_coulomb_friction() {
    let material = SolidMaterial {
        radius_m: 0.002,
        ..SolidMaterial::default()
    };
    let interior = Vec3::new(0.2, 0.2, 0.2);
    let mut points = UNIT_TET.to_vec();
    points.push(interior);
    let mut subdivided = Solid::new(
        points,
        vec![[0, 1, 2, 4], [0, 1, 3, 4], [0, 2, 3, 4], [1, 2, 3, 4]],
        &[],
        material,
    )
    .unwrap();
    assert_eq!(subdivided.topology.boundary.as_ref(), &[0, 1, 2, 3]);
    let inner_sphere = Collider::sphere(interior, 0.04, 0.0).unwrap();
    let diag = subdivided.step(config(), &[inner_sphere]).unwrap();
    assert_eq!(diag.active_contacts, 0);
    assert_eq!(diag.max_penetration_m, 0.0);
    assert_eq!(subdivided.positions()[4], interior);

    let points = UNIT_TET.map(|p| p * 0.1 + Vec3::Z * material.radius_m);
    let mut sliding = Solid::new(points.to_vec(), vec![[0, 1, 2, 3]], &[], material).unwrap();
    let mut friction = sliding.clone();
    let fall = StepConfig {
        gravity: Vec3::new(3.0, 0.0, -9.81),
        ..config()
    };
    let smooth = Collider::plane(Vec3::Z, 0.0, 0.0).unwrap();
    let rough = Collider::plane(Vec3::Z, 0.0, 0.8).unwrap();
    for _ in 0..5 {
        let report = friction.step(fall, &[rough]).unwrap();
        assert!(report.active_contacts >= 1);
        assert_eq!(report.max_penetration_m, 0.0);
        sliding.step(fall, &[smooth]).unwrap();
    }
    assert!(friction.positions()[0].x < sliding.positions()[0].x);
    let contact_free = friction.step(fall, &[]).unwrap();
    assert_eq!(contact_free.active_contacts, 0);
    assert_eq!(contact_free.max_penetration_m, 0.0);

    let mut sphere_test = Solid::new(points.to_vec(), vec![[0, 1, 2, 3]], &[], material).unwrap();
    let boundary_sphere = Collider::sphere(points[0] - Vec3::Z * 0.001, 0.001, 0.0).unwrap();
    let report = sphere_test
        .step(
            StepConfig {
                substeps: 1,
                ..config()
            },
            &[boundary_sphere],
        )
        .unwrap();
    assert!(report.active_contacts > 0);
    assert!(sphere_test.positions()[0].z >= points[0].z + 0.0019);
}

#[test]
fn malformed_elements_masses_and_materials_are_rejected() {
    let material = SolidMaterial::default();
    for faces in [
        vec![],
        vec![[0, 0, 1, 2]],
        vec![[0, 1, 2, 4]],
        vec![[0, 1, 2, 3], [3, 2, 1, 0]],
    ] {
        assert!(Solid::new(UNIT_TET.to_vec(), faces, &[], material).is_err());
    }
    for poisson_ratio in [-1.0, 0.5, f64::NAN] {
        assert!(
            Solid::new(
                UNIT_TET.to_vec(),
                vec![[0, 1, 2, 3]],
                &[],
                SolidMaterial {
                    poisson_ratio,
                    ..material
                }
            )
            .is_err()
        );
    }
    let unused = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z, Vec3::X * 2.0];
    assert!(Solid::new(unused.to_vec(), vec![[0, 1, 2, 3]], &[], material).is_err());
    let flat = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::X + Vec3::Y];
    assert!(Solid::new(flat.to_vec(), vec![[0, 1, 2, 3]], &[], material).is_err());
    let extra = [
        Vec3::ZERO,
        Vec3::X,
        Vec3::Y,
        Vec3::Z,
        -Vec3::Z,
        Vec3::Z * 2.0,
    ];
    assert!(
        Solid::new(
            extra.to_vec(),
            vec![[0, 1, 2, 3], [0, 1, 2, 4], [0, 1, 2, 5]],
            &[],
            material
        )
        .is_err()
    );
}
