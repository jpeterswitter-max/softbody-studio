use std::time::Instant;

use softbody_sim::batch::Batch;
use softbody_sim::cloth::{Cloth, ClothMaterial};
use softbody_sim::{StepConfig, Vec3};

const NX: usize = 5;
const NY: usize = 3;
const LENGTH: f64 = 0.20;
const WIDTH: f64 = 0.10;
const STRETCH_COMPLIANCE: f64 = 0.0005;
const EDGE_FORCES: [f64; NY] = [0.25, 0.50, 0.25];
const USAGE: &str = "cloth_strip [--worlds N] [--threads N] [--steps N] [--dt SECONDS]
  [--iterations N] [--damping INVERSE_SECONDS]";

struct Options {
    worlds: usize,
    threads: usize,
    steps: usize,
    config: StepConfig,
}

impl Options {
    fn parse(args: &[String]) -> Result<Self, String> {
        let mut options = Self {
            worlds: 1,
            threads: 1,
            steps: 2000,
            config: StepConfig {
                dt: 0.0005,
                substeps: 1,
                iterations: 12,
                gravity: Vec3::ZERO,
                damping: 8.0,
            },
        };
        let mut pairs = args.chunks_exact(2);
        for pair in &mut pairs {
            let (flag, value) = (&pair[0], &pair[1]);
            let error = || format!("invalid value for {flag}: {value}");
            match flag.as_str() {
                "--worlds" => options.worlds = value.parse().map_err(|_| error())?,
                "--threads" => options.threads = value.parse().map_err(|_| error())?,
                "--steps" => options.steps = value.parse().map_err(|_| error())?,
                "--dt" => options.config.dt = value.parse().map_err(|_| error())?,
                "--iterations" => options.config.iterations = value.parse().map_err(|_| error())?,
                "--damping" => options.config.damping = value.parse().map_err(|_| error())?,
                _ => return Err(format!("unknown option {flag}")),
            }
        }
        if let [flag] = pairs.remainder() {
            return Err(format!("missing value for {flag}"));
        }
        options.config.validate()?;
        if options.worlds == 0 || options.threads == 0 || options.steps == 0 {
            return Err("world, thread and step counts must be positive".into());
        }
        Ok(options)
    }
}

fn vertex(i: usize, j: usize) -> usize {
    i * NY + j
}

fn specimen() -> Result<Cloth, String> {
    let positions = (0..NX)
        .flat_map(|i| {
            (0..NY).map(move |j| {
                Vec3::new(
                    LENGTH * i as f64 / (NX - 1) as f64,
                    WIDTH * j as f64 / (NY - 1) as f64,
                    0.0,
                )
            })
        })
        .collect();
    let mut triangles = Vec::with_capacity(2 * (NX - 1) * (NY - 1));
    for i in 0..NX - 1 {
        for j in 0..NY - 1 {
            let a = vertex(i, j);
            let b = vertex(i + 1, j);
            let c = vertex(i, j + 1);
            let d = vertex(i + 1, j + 1);
            triangles.extend([[a, b, d], [a, d, c]]);
        }
    }
    let pins = std::array::from_fn::<_, NY, _>(|j| vertex(0, j));
    Cloth::new(
        positions,
        triangles,
        &pins,
        ClothMaterial {
            area_density: 0.3,
            stretch_compliance: STRETCH_COMPLIANCE,
            shear_compliance: 0.001,
            ..ClothMaterial::default()
        },
    )
}

fn finite_strain_reference(strain: f64) -> f64 {
    // Uniaxial Green strain gives nominal stress λ(λ² − 1)/(2c).
    let mut stretch = 1.0 + strain;
    for _ in 0..5 {
        let squared = stretch * stretch;
        let residual = 0.5 * stretch * (squared - 1.0) - strain;
        stretch -= residual / (1.5 * squared - 0.5);
    }
    LENGTH * (stretch - 1.0)
}

fn run(options: Options) -> Result<(), String> {
    let mut batch = Batch::replicated(specimen()?, options.worlds)?;
    let right_edge = vertex(NX - 1, 0);
    // This fixture uses one substep. The solver damps velocity after the input
    // impulse, so undo that decay on the input to apply exactly F·dt afterward.
    let impulse_seconds = options.config.dt * (options.config.damping * options.config.dt).exp();
    let start = Instant::now();
    let observations = batch.run(options.threads, |_, cloth| {
        for _ in 0..options.steps {
            for (j, force) in EDGE_FORCES.into_iter().enumerate() {
                cloth.apply_impulse(right_edge + j, Vec3::X * (force * impulse_seconds))?;
            }
            cloth.step(options.config, &[])?;
        }
        let extensions =
            std::array::from_fn::<_, NY, _>(|j| cloth.positions()[right_edge + j].x - LENGTH);
        let max_speed = cloth.velocities()[right_edge..]
            .iter()
            .map(|velocity| velocity.length())
            .fold(0.0, f64::max);
        if !max_speed.is_finite() {
            return Err("cloth strip tip speed overflowed".into());
        }
        Ok::<_, String>((extensions, max_speed))
    })?;
    let elapsed = start.elapsed().as_secs_f64();
    let observations = observations.into_iter().collect::<Result<Vec<_>, _>>()?;
    let extensions = observations[0].0;
    let speed = observations
        .iter()
        .map(|result| result.1)
        .fold(0.0, f64::max);
    let spread = observations
        .iter()
        .flat_map(|(values, _)| values.iter().zip(extensions).map(|(a, b)| (a - b).abs()))
        .fold(0.0, f64::max);
    let strain = EDGE_FORCES.iter().sum::<f64>() * STRETCH_COMPLIANCE / WIDTH;

    println!(
        concat!(
            "{{\"worlds\":{},\"threads\":{},\"steps\":{},\"dt_s\":{},\"iterations\":{},",
            "\"damping_per_s\":{},\"elapsed_s\":{},\"world_steps_per_s\":{},",
            "\"extensions_m\":{:?},\"max_world_extension_delta_m\":{},\"max_tip_speed_m_s\":{},",
            "\"linear_reference_extension_m\":{},\"finite_strain_reference_extension_m\":{}}}"
        ),
        options.worlds,
        options.threads.min(options.worlds),
        options.steps,
        options.config.dt,
        options.config.iterations,
        options.config.damping,
        elapsed,
        options.worlds as f64 * options.steps as f64 / elapsed,
        extensions,
        spread,
        speed,
        LENGTH * strain,
        finite_strain_reference(strain)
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
