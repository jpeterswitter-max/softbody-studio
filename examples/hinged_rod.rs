use std::sync::Arc;
use std::time::Instant;

use softbody_sim::coupling::{CouplingOptions, MeshHinge, RodHingeScene, step_rod_hinges};
use softbody_sim::hinge::{HingeParameters, HingeState};
use softbody_sim::rod::{Rod, RodMaterial};
use softbody_sim::{MeshCollider, StepConfig, TriangleMesh, Vec3};

const NODES: usize = 5;
const MASS_KG: f64 = 0.060;
const GRAVITY: f64 = 9.81;
const LEVER_M: f64 = 0.080;
const RADIUS_M: f64 = 0.003;
const NORMAL_COMPLIANCE: f64 = 0.00005;
const PRESS_START_S: f64 = 0.40;
const PRESS_END_S: f64 = 0.75;
const PRESS_TORQUE_NM: f64 = 0.090;
const TAIL_S: f64 = 0.20;
const HINGE: HingeParameters = HingeParameters {
    inertia_kg_m2: 0.0001,
    stiffness_nm_per_rad: 0.55,
    damping_nm_s_per_rad: 0.010,
    rest_angle_rad: 0.0,
    lower_rad: 0.0,
    upper_rad: 0.15,
};
const USAGE: &str = "hinged_rod [--dt SECONDS] [--steps N] [--iterations N]
  [--max-trials N] [--tolerance RAD] [--trust-radius RAD]";

struct Options {
    steps: usize,
    config: StepConfig,
    coupling: CouplingOptions,
}

impl Options {
    fn parse(args: &[String]) -> Result<Self, String> {
        let mut result = Self {
            steps: 3000,
            config: StepConfig {
                dt: 0.0005,
                substeps: 1,
                iterations: 8,
                gravity: -Vec3::Z * GRAVITY,
                damping: 4.0,
            },
            coupling: CouplingOptions {
                max_trials: 12,
                tolerance_rad: 1e-6,
                trust_radius_rad: 0.05,
                require_convergence: false,
            },
        };
        let mut pairs = args.chunks_exact(2);
        for pair in &mut pairs {
            let (flag, value) = (&pair[0], &pair[1]);
            let error = || format!("invalid value for {flag}: {value}");
            match flag.as_str() {
                "--dt" => result.config.dt = value.parse().map_err(|_| error())?,
                "--steps" => result.steps = value.parse().map_err(|_| error())?,
                "--iterations" => result.config.iterations = value.parse().map_err(|_| error())?,
                "--max-trials" => {
                    result.coupling.max_trials = value.parse().map_err(|_| error())?
                }
                "--tolerance" => {
                    result.coupling.tolerance_rad = value.parse().map_err(|_| error())?
                }
                "--trust-radius" => {
                    result.coupling.trust_radius_rad = value.parse().map_err(|_| error())?
                }
                _ => return Err(format!("unknown option {flag}")),
            }
        }
        if let [flag] = pairs.remainder() {
            return Err(format!("missing value for {flag}"));
        }
        result.config.validate()?;
        if result.steps == 0 || !(result.steps as f64 * result.config.dt).is_finite() {
            return Err("step count and duration must be positive and finite".into());
        }
        if result.coupling.max_trials < 2
            || !result.coupling.tolerance_rad.is_finite()
            || result.coupling.tolerance_rad <= 0.0
            || !result.coupling.trust_radius_rad.is_finite()
            || result.coupling.trust_radius_rad <= 0.0
        {
            return Err(
                "iterated mode needs at least two trials and finite positive angular scales".into(),
            );
        }
        Ok(result)
    }
}

fn specimen() -> Result<(Rod, MeshCollider), String> {
    let mesh = TriangleMesh::new(
        vec![
            Vec3::new(0.0, -0.05, 0.0),
            Vec3::new(0.14, -0.05, 0.0),
            Vec3::new(0.14, 0.05, 0.0),
            Vec3::new(0.0, 0.05, 0.0),
        ],
        vec![[0, 1, 2], [0, 2, 3]],
    )?;
    let flap = MeshCollider::new(Arc::new(mesh), Vec3::ZERO, 0.6)?
        .with_normal_compliance(NORMAL_COMPLIANCE)?;
    let mut rod = Rod::straight(
        Vec3::new(LEVER_M, -0.02, RADIUS_M),
        Vec3::new(LEVER_M, 0.02, RADIUS_M),
        NODES,
        MASS_KG / 0.04,
        RodMaterial {
            axial_stiffness_n: 850.0,
            bending_stiffness_nm2: 0.0019,
            radius_m: RADIUS_M,
        },
    )?;
    rod.set_mesh_position_friction(true);
    Ok((rod, flap))
}

#[derive(Default)]
struct Report {
    residual_peak: f64,
    residual_sum: f64,
    trials: usize,
    unconverged: usize,
    loaded_steps: usize,
    lower_stop_steps: usize,
    upper_stop_steps: usize,
    first_upper_stop: Option<f64>,
    first_release_from_upper_stop: Option<f64>,
    peak_angular_speed: f64,
    peak_angle: f64,
    peak_overlap: f64,
    peak_torque: f64,
    tail_samples: usize,
    tail_vertical_force: f64,
    tail_contact_torque: f64,
    tail_angle: f64,
    final_hinge: HingeState,
    final_rod_midpoint: Vec3,
    elapsed: f64,
}

fn experiment(options: &Options, coupling: CouplingOptions) -> Result<Report, String> {
    let (mut rod, flap) = specimen()?;
    let meshes = [flap];
    let hinges = [MeshHinge {
        mesh_index: 0,
        pivot: Vec3::ZERO,
        axis: Vec3::Y,
        reference_angle_rad: 0.0,
        parameters: HINGE,
    }];
    let mut states = [HingeState::default()];
    let mut report = Report::default();
    let clock = Instant::now();
    let tail_steps = (TAIL_S / options.config.dt)
        .ceil()
        .min(options.steps as f64) as usize;
    for step in 0..options.steps {
        let start = step as f64 * options.config.dt;
        let end = (step + 1) as f64 * options.config.dt;
        let external_torque = if (PRESS_START_S..PRESS_END_S).contains(&start) {
            PRESS_TORQUE_NM
        } else {
            0.0
        };
        let previous = states[0];
        let result = step_rod_hinges(
            &mut rod,
            &mut states,
            options.config,
            RodHingeScene {
                colliders: &[],
                meshes: &meshes,
                hinges: &hinges,
                external_torques_nm: &[external_torque],
            },
            coupling,
        )
        .map_err(|error| format!("step {step}: {error}"))?;
        let hinge = states[0];
        let torque = result.contact_torques_nm[0];
        let reaction = rod.mesh_reactions()[0];
        report.residual_peak = report.residual_peak.max(result.residual_rad);
        report.residual_sum += result.residual_rad;
        report.trials += result.trials;
        report.unconverged += usize::from(!result.converged);
        report.loaded_steps += usize::from(reaction.force_n.length() > 1e-8);
        report.lower_stop_steps += usize::from(hinge.angle_rad == HINGE.lower_rad);
        if hinge.angle_rad == HINGE.upper_rad {
            report.upper_stop_steps += 1;
            report.first_upper_stop.get_or_insert(end);
        } else if start >= PRESS_END_S && previous.angle_rad == HINGE.upper_rad {
            report.first_release_from_upper_stop.get_or_insert(end);
        }
        report.peak_angle = report.peak_angle.max(hinge.angle_rad);
        report.peak_angular_speed = report.peak_angular_speed.max(hinge.velocity_rad_s.abs());
        report.peak_overlap = report.peak_overlap.max(result.rod.max_penetration_m);
        report.peak_torque = report.peak_torque.max(torque.abs());
        if step >= options.steps - tail_steps {
            report.tail_samples += 1;
            report.tail_vertical_force -= reaction.force_n.z;
            report.tail_contact_torque += torque;
            report.tail_angle += hinge.angle_rad;
        }
    }
    report.final_hinge = states[0];
    report.final_rod_midpoint = rod.positions()[NODES / 2];
    report.elapsed = clock.elapsed().as_secs_f64();
    Ok(report)
}

fn seconds_json(seconds: Option<f64>) -> String {
    seconds.map_or_else(|| "null".to_owned(), |value| value.to_string())
}

fn report_json(report: &Report, steps: usize) -> String {
    let tail = report.tail_samples as f64;
    format!(
        concat!(
            "{{\"elapsed_s\":{},\"mean_trials\":{},\"unconverged_steps\":{},",
            "\"peak_residual_rad\":{},\"mean_residual_rad\":{},\"loaded_steps\":{},",
            "\"lower_stop_steps\":{},\"upper_stop_steps\":{},\"first_upper_stop_s\":{},",
            "\"first_release_from_upper_stop_s\":{},\"peak_angle_rad\":{},",
            "\"peak_angular_speed_rad_s\":{},\"peak_contact_torque_nm\":{},",
            "\"peak_overlap_m\":{},\"final_angle_rad\":{},\"final_speed_rad_s\":{},",
            "\"final_rod_midpoint_m\":{:?},\"tail_samples\":{},\"tail_mean_angle_rad\":{},",
            "\"tail_mean_contact_torque_nm\":{},\"tail_mean_vertical_load_n\":{}}}"
        ),
        report.elapsed,
        report.trials as f64 / steps as f64,
        report.unconverged,
        report.residual_peak,
        report.residual_sum / steps as f64,
        report.loaded_steps,
        report.lower_stop_steps,
        report.upper_stop_steps,
        seconds_json(report.first_upper_stop),
        seconds_json(report.first_release_from_upper_stop),
        report.peak_angle,
        report.peak_angular_speed,
        report.peak_torque,
        report.peak_overlap,
        report.final_hinge.angle_rad,
        report.final_hinge.velocity_rad_s,
        [
            report.final_rod_midpoint.x,
            report.final_rod_midpoint.y,
            report.final_rod_midpoint.z
        ],
        report.tail_samples,
        report.tail_angle / tail,
        report.tail_contact_torque / tail,
        report.tail_vertical_force / tail,
    )
}

fn run(options: Options) -> Result<(), String> {
    let Options {
        config,
        steps,
        coupling,
    } = options;
    let explicit = experiment(
        &options,
        CouplingOptions {
            max_trials: 1,
            ..coupling
        },
    )?;
    let iterated = experiment(&options, coupling)?;
    let weight = MASS_KG * GRAVITY;
    println!(
        concat!(
            "{{\"steps\":{},\"dt_s\":{},\"rod_iterations\":{},",
            "\"iterated_trial_budget\":{},\"tolerance_rad\":{},\"trust_radius_rad\":{},",
            "\"rod_weight_n\":{},\"small_angle_initial_lever_equilibrium_rad\":{},",
            "\"external_press_start_s\":{},\"external_press_end_s\":{},\"external_press_torque_nm\":{},",
            "\"tail_seconds\":{},\"one_pass\":{},\"iterated\":{}}}"
        ),
        steps,
        config.dt,
        config.iterations,
        coupling.max_trials,
        coupling.tolerance_rad,
        coupling.trust_radius_rad,
        weight,
        weight * LEVER_M / HINGE.stiffness_nm_per_rad,
        PRESS_START_S,
        PRESS_END_S,
        PRESS_TORQUE_NM,
        TAIL_S,
        report_json(&explicit, steps),
        report_json(&iterated, steps),
    );
    Ok(())
}

fn main() -> std::process::ExitCode {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        println!("{USAGE}");
        return std::process::ExitCode::SUCCESS;
    }
    match Options::parse(&args).and_then(run) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}\n{USAGE}");
            std::process::ExitCode::FAILURE
        }
    }
}
