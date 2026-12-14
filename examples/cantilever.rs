use std::f64::consts::PI;
use std::time::Instant;

use softbody_sim::batch::Batch;
use softbody_sim::rod::{Rod, RodMaterial, RodSolver};
use softbody_sim::{StepConfig, Vec3};

const NODES: usize = 12;
const SPACING: f64 = 0.01;
const RADIUS: f64 = 0.003;
const YOUNG: f64 = 30e6;
const DENSITY: f64 = 1140.0;
const GRAVITY: f64 = 9.81;
const USAGE: &str = "cantilever [--worlds N] [--threads N] [--steps N] [--dt SECONDS] 
  [--substeps N] [--iterations N] [--damping INVERSE_SECONDS] [--solver banded|local]";

struct Options {
    world_count: usize,
    threads: usize,
    steps: usize,
    config: StepConfig,
    solver: RodSolver,
}

impl Options {
    fn parse(args: &[String]) -> Result<Self, String> {
        let mut options = Self {
            world_count: 1,
            threads: 1,
            steps: 10_000,
            solver: RodSolver::Banded,
            config: StepConfig {
                dt: 0.0005,
                substeps: 1,
                iterations: 12,
                gravity: Vec3::new(0.0, 0.0, -GRAVITY),
                damping: 8.0,
            },
        };
        let mut pairs = args.chunks_exact(2);
        for pair in &mut pairs {
            let (flag, value) = (&pair[0], &pair[1]);
            let error = || format!("invalid value for {flag}: {value}");
            match flag.as_str() {
                "--worlds" => options.world_count = value.parse().map_err(|_| error())?,
                "--threads" => options.threads = value.parse().map_err(|_| error())?,
                "--steps" => options.steps = value.parse().map_err(|_| error())?,
                "--dt" => options.config.dt = value.parse().map_err(|_| error())?,
                "--substeps" => options.config.substeps = value.parse().map_err(|_| error())?,
                "--iterations" => options.config.iterations = value.parse().map_err(|_| error())?,
                "--damping" => options.config.damping = value.parse().map_err(|_| error())?,
                "--solver" => {
                    options.solver = match value.as_str() {
                        "banded" => RodSolver::Banded,
                        "local" => RodSolver::Local,
                        _ => return Err(error()),
                    };
                }
                _ => return Err(format!("unknown option {flag}")),
            }
        }
        if let [flag] = pairs.remainder() {
            return Err(format!("missing value for {flag}"));
        }
        options.config.validate()?;
        if options.world_count == 0 || options.threads == 0 || options.steps == 0 {
            return Err("world, thread and step counts must be positive".into());
        }
        Ok(options)
    }
}

fn run(options: Options) -> Result<(), String> {
    let area = PI * RADIUS * RADIUS;
    let bending = YOUNG * area * RADIUS * RADIUS / 4.0;
    let mass = DENSITY * area * SPACING;
    let rest: Vec<_> = (0..NODES).map(|i| Vec3::X * (i as f64 * SPACING)).collect();
    let material = RodMaterial {
        axial_stiffness_n: YOUNG * area,
        bending_stiffness_nm2: bending,
        radius_m: RADIUS,
    };
    let mut rod = Rod::new(rest.clone(), vec![mass; NODES], material)?;
    rod.set_solver(options.solver);
    for (index, &point) in rest.iter().take(2).enumerate() {
        rod.set_anchor(index, Some(point))?;
    }
    let mut batch = Batch::replicated(rod, options.world_count)?;
    let start = Instant::now();
    let results = batch.run(options.threads, |_, rod| {
        let mut fallbacks = 0;
        for _ in 0..options.steps {
            fallbacks += rod.step(options.config, &[])?.banded_fallbacks;
        }
        Ok::<_, String>((
            -rod.positions()[NODES - 1].z,
            rod.velocities()[NODES - 1].length(),
            fallbacks,
        ))
    })?;
    let elapsed = start.elapsed().as_secs_f64();
    let observations: Vec<_> = results.into_iter().collect::<Result<_, _>>()?;
    let sag = observations[0].0;
    let max_speed = observations
        .iter()
        .map(|result| result.1)
        .fold(0.0, f64::max);
    let spread = observations
        .iter()
        .map(|result| (result.0 - sag).abs())
        .fold(0.0, f64::max);
    let fallbacks = observations.iter().map(|result| result.2).sum::<usize>();
    let solver = match options.solver {
        RodSolver::Banded => "banded",
        RodSolver::Local => "local",
    };

    // Small-angle theory for the same discrete hinges and nodal gravity loads.
    let expected = (1..NODES - 1)
        .map(|hinge| {
            let moment: f64 = (hinge + 1..NODES)
                .map(|load| mass * GRAVITY * ((load - hinge) as f64 * SPACING))
                .sum();
            let angle = moment * SPACING / bending;
            angle * ((NODES - 1 - hinge) as f64 * SPACING)
        })
        .sum::<f64>();

    println!(
        concat!(
            "{{\"worlds\":{},\"threads\":{},\"steps\":{},\"dt_s\":{},\"substeps\":{},",
            "\"iterations\":{},\"damping_per_s\":{},\"elapsed_s\":{},\"world_steps_per_s\":{},",
            "\"max_tip_speed_m_s\":{},\"tip_sag_m\":{},\"expected_small_angle_sag_m\":{},",
            "\"max_world_sag_delta_m\":{},\"solver\":\"{}\",\"banded_fallbacks\":{}}}"
        ),
        options.world_count,
        options.threads.min(options.world_count),
        options.steps,
        options.config.dt,
        options.config.substeps,
        options.config.iterations,
        options.config.damping,
        elapsed,
        options.world_count as f64 * options.steps as f64 / elapsed,
        max_speed,
        sag,
        expected,
        spread,
        solver,
        fallbacks,
    );
    Ok(())
}

fn main() -> std::process::ExitCode {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args == ["--help"] {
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
