use softbody_sim::coupling::prismatic::{
    MeshSlider, RodSliderScene, SliderCouplingOptions, SliderOutcome, SliderParameters,
    SliderState, step_rod_sliders,
};
use softbody_sim::rod::{Rod, RodMaterial};
use softbody_sim::{MeshCollider, StepConfig, TriangleMesh, Vec3};
use std::sync::Arc;

fn parameters() -> SliderParameters {
    SliderParameters {
        mass_kg: 0.03,
        stiffness_n_m: 0.0,
        damping_n_s_m: 0.0,
        target_m: 0.0,
        lower_m: -0.01,
        upper_m: 0.01,
    }
}

#[test]
fn free_slider_obeys_backward_euler_and_stops_at_the_limit() {
    let start = SliderState {
        position_m: -0.002,
        speed_m_s: 0.01,
    };
    let motor = SliderParameters {
        stiffness_n_m: 24.0,
        damping_n_s_m: 0.3,
        target_m: 0.004,
        ..parameters()
    };
    let dt = 0.003;
    let drive = 0.4;
    let next = motor.advance(start, dt, drive).unwrap();
    let inertial_force = motor.mass_kg * (next.speed_m_s - start.speed_m_s) / dt;
    let total_force = drive + motor.stiffness_n_m * (motor.target_m - next.position_m)
        - motor.damping_n_s_m * next.speed_m_s;
    assert!((inertial_force - total_force).abs() < 1e-14);
    assert!((next.position_m - start.position_m - dt * next.speed_m_s).abs() < 1e-16);

    let stop = motor.advance(start, dt, 1e4).unwrap();
    assert_eq!(
        stop,
        SliderState {
            position_m: motor.upper_m,
            speed_m_s: 0.0
        }
    );
    assert!(motor.advance(stop, dt, -1.0).unwrap().speed_m_s < 0.0);
}

#[test]
fn coupled_contact_conserves_normal_momentum_and_rolls_back_failed_trials() {
    let floor = Arc::new(
        TriangleMesh::new(
            vec![
                Vec3::new(-1.0, -1.0, 0.0),
                Vec3::new(1.0, -1.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ],
            vec![[0, 1, 2]],
        )
        .unwrap(),
    );
    let meshes = [MeshCollider::new(floor, Vec3::ZERO, 0.0).unwrap()];
    let sliders = [MeshSlider {
        mesh_index: 0,
        axis: Vec3::Z,
        reference_position_m: 0.0,
        parameters: parameters(),
    }];
    let scene = RodSliderScene {
        colliders: &[],
        meshes: &meshes,
        sliders: &sliders,
        external_forces_n: &[0.0],
    };
    let config = StepConfig {
        dt: 0.001,
        substeps: 1,
        iterations: 8,
        gravity: Vec3::ZERO,
        damping: 0.0,
    };
    let mut rod = Rod::new(
        vec![Vec3::new(-0.01, 0.0, 0.003), Vec3::new(0.01, 0.0, 0.003)],
        vec![0.01; 2],
        RodMaterial {
            axial_stiffness_n: 100.0,
            bending_stiffness_nm2: 0.0,
            radius_m: 0.003,
        },
    )
    .unwrap();
    for node in 0..2 {
        rod.set_velocity(node, Vec3::Z * -0.1).unwrap();
    }
    let before = rod.clone();
    let mut states = [SliderState::default()];
    let options = SliderCouplingOptions {
        max_trials: 24,
        tolerance_m: 1e-10,
        ..SliderCouplingOptions::default()
    };
    let attempt = step_rod_sliders(
        &mut rod,
        &mut states,
        config,
        scene,
        SliderCouplingOptions {
            max_trials: 1,
            ..options
        },
    )
    .unwrap();
    assert!(matches!(attempt, SliderOutcome::Rejected(_)));
    assert_eq!(rod.positions(), before.positions());
    assert_eq!(rod.velocities(), before.velocities());
    assert_eq!(rod.mesh_reactions(), before.mesh_reactions());
    assert_eq!(states, [SliderState::default()]);

    let mut independent = before;
    let mut replay_states = states;
    let result = step_rod_sliders(&mut rod, &mut states, config, scene, options).unwrap();
    let replay =
        step_rod_sliders(&mut independent, &mut replay_states, config, scene, options).unwrap();
    assert_eq!(replay, result);
    assert_eq!(replay_states, states);
    assert_eq!(rod.positions(), independent.positions());
    let SliderOutcome::Advanced(report) = result else {
        panic!("{result:?}")
    };
    assert!(report.contact_forces_n[0] < 0.0);
    assert!(states[0].speed_m_s < 0.0);
    assert!(report.residual_m <= options.tolerance_m);
    let rod_momentum = 0.01 * (rod.velocities()[0].z + rod.velocities()[1].z);
    let slider_momentum = parameters().mass_kg * states[0].speed_m_s;
    assert!((rod_momentum + slider_momentum + 0.002).abs() < 1e-12);
}

const DT: f64 = 0.0005;
const ROD_RADIUS: f64 = 0.003;
const LIFT_M: f64 = 0.020;
const PADS_OPEN_M: f64 = 0.0045;

struct GraspMeasurements {
    held_height_m: f64,
    released_height_m: f64,
    min_clamping_force_n: f64,
    released_force_n: f64,
    peak_vertical_reaction_n: f64,
    max_lag_while_clamped_m: f64,
}

fn run_grasp(friction: f64) -> GraspMeasurements {
    let pad = Arc::new(
        TriangleMesh::new(
            vec![
                Vec3::new(0.0, -0.025, -0.012),
                Vec3::new(0.0, 0.025, -0.012),
                Vec3::new(0.0, 0.025, 0.012),
                Vec3::new(0.0, -0.025, 0.012),
            ],
            vec![[0, 1, 2], [0, 2, 3]],
        )
        .unwrap(),
    );
    let area = std::f64::consts::PI * ROD_RADIUS * ROD_RADIUS;
    let mut rod = Rod::straight(
        Vec3::Y * -0.06,
        Vec3::Y * 0.06,
        13,
        1140.0 * area,
        RodMaterial {
            axial_stiffness_n: 30e6 * area,
            bending_stiffness_nm2: 30e6 * area * ROD_RADIUS.powi(2) / 4.0,
            radius_m: ROD_RADIUS,
        },
    )
    .unwrap();
    rod.set_mesh_position_friction(true);
    let mut states = [SliderState::default(); 2];
    let config = StepConfig {
        dt: DT,
        substeps: 1,
        iterations: 8,
        damping: 4.0,
        ..StepConfig::default()
    };
    let mut min_lift_load = f64::INFINITY;
    let mut height_at_hold = 0.0;
    let mut release_load = 0.0;
    let mut peak_vertical_reaction: f64 = 0.0;
    let mut max_lag_while_clamped: f64 = 0.0;
    for frame in 0..620 {
        let progress = ((frame as f64 + 1.0 - 160.0) / 240.0).clamp(0.0, 1.0);
        let lift = LIFT_M * progress * progress * (3.0 - 2.0 * progress);
        let speed = LIFT_M * 6.0 * progress * (1.0 - progress) / (240.0 * DT);
        let make_mesh = |side: f64| {
            MeshCollider::new(
                Arc::clone(&pad),
                Vec3::new(side * PADS_OPEN_M, 0.0, lift),
                friction,
            )
            .unwrap()
            .with_normal_compliance(1e-4)
            .unwrap()
            .with_velocity(Vec3::Z * speed, Vec3::ZERO)
            .unwrap()
        };
        let meshes = [make_mesh(-1.0), make_mesh(1.0)];
        let target_m = if frame < 460 { 0.0028 } else { 0.0 };
        let drive = SliderParameters {
            stiffness_n_m: 1000.0,
            damping_n_s_m: 10.0,
            target_m,
            lower_m: 0.0,
            upper_m: 0.0033,
            ..parameters()
        };
        let sliders = [
            MeshSlider {
                mesh_index: 0,
                axis: Vec3::X,
                reference_position_m: 0.0,
                parameters: drive,
            },
            MeshSlider {
                mesh_index: 1,
                axis: -Vec3::X,
                reference_position_m: 0.0,
                parameters: drive,
            },
        ];
        let scene = RodSliderScene {
            colliders: &[],
            meshes: &meshes,
            sliders: &sliders,
            external_forces_n: &[0.0; 2],
        };
        let config = if frame < 120 {
            StepConfig {
                gravity: Vec3::ZERO,
                ..config
            }
        } else {
            config
        };
        let outcome = step_rod_sliders(
            &mut rod,
            &mut states,
            config,
            scene,
            SliderCouplingOptions::default(),
        )
        .unwrap();
        let SliderOutcome::Advanced(report) = outcome else {
            panic!("frame {frame}: {outcome:?}")
        };
        if (160..400).contains(&frame) {
            min_lift_load = min_lift_load.min(-report.contact_forces_n[0]);
            peak_vertical_reaction =
                peak_vertical_reaction.max(rod.mesh_reactions()[0].force_n.z.abs());
        }
        if (120..460).contains(&frame) && report.contact_forces_n.iter().all(|&force| force < -0.1)
        {
            max_lag_while_clamped = max_lag_while_clamped.max(lift - rod.positions()[6].z);
        }
        if frame == 459 {
            height_at_hold = rod.positions()[6].z;
        }
        if frame == 619 {
            release_load = report.contact_forces_n[0].abs() + report.contact_forces_n[1].abs();
        }
    }
    GraspMeasurements {
        held_height_m: height_at_hold,
        released_height_m: rod.positions()[6].z,
        min_clamping_force_n: min_lift_load,
        released_force_n: release_load,
        peak_vertical_reaction_n: peak_vertical_reaction,
        max_lag_while_clamped_m: max_lag_while_clamped,
    }
}

#[test]
fn two_force_driven_jaws_hold_and_release_a_cable_with_a_frictionless_control() {
    let held = run_grasp(0.6);
    let slipping = run_grasp(0.005);
    let unheld = run_grasp(0.0);
    println!(
        "hold {:.6} m, release {:.6} m, no friction {:.6} m, minimum normal {:.6} N, peak vertical reaction {:.6} N, release {:.6} N",
        held.held_height_m,
        held.released_height_m,
        unheld.held_height_m,
        held.min_clamping_force_n,
        held.peak_vertical_reaction_n,
        held.released_force_n,
    );
    println!(
        "maximum vertical lag while both jaws apply force: high friction {:.6} m, low friction {:.6} m",
        held.max_lag_while_clamped_m, slipping.max_lag_while_clamped_m,
    );
    assert!((held.held_height_m - LIFT_M).abs() < 0.003);
    assert!(held.min_clamping_force_n > 0.1);
    assert!(held.peak_vertical_reaction_n > 0.001);
    assert!(held.max_lag_while_clamped_m < 0.003);
    assert!(slipping.max_lag_while_clamped_m > 0.003);
    assert!(unheld.held_height_m < LIFT_M - 0.010);
    assert!(held.released_force_n < 1e-10);
    assert!(held.released_height_m < held.held_height_m - 0.010);
}
