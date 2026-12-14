use std::io::{self, BufWriter, Write};

use softbody_sim::cloth::{Cloth, ClothMaterial};
use softbody_sim::rod::{Rod, RodMaterial};
use softbody_sim::{Collider, StepConfig, Vec3};

const SKIN: f64 = 0.002;
const RADIUS: f64 = 0.05;

enum Deformable {
    Rod(Box<Rod>),
    Cloth(Box<Cloth>),
}

impl Deformable {
    fn new(fixture: &str) -> Result<Self, String> {
        let z = 0.09;
        match fixture {
            "rod" => Rod::new(
                vec![Vec3::new(-0.06, 0.0, z), Vec3::new(0.06, 0.0, z)],
                vec![0.001; 2],
                RodMaterial {
                    axial_stiffness_n: 848.0,
                    bending_stiffness_nm2: 0.0,
                    radius_m: SKIN,
                },
            )
            .map(Box::new)
            .map(Self::Rod),
            "cloth" => {
                let y = 3.0_f64.sqrt() * 0.06;
                Cloth::new(
                    vec![
                        Vec3::new(0.12, 0.0, z),
                        Vec3::new(-0.06, y, z),
                        Vec3::new(-0.06, -y, z),
                    ],
                    vec![[0, 1, 2]],
                    &[],
                    ClothMaterial {
                        collision_radius: SKIN,
                        ..ClothMaterial::default()
                    },
                )
                .map(Box::new)
                .map(Self::Cloth)
            }
            _ => Err(format!(
                "unknown contact fixture {fixture:?}; choose rod or cloth"
            )),
        }
    }

    fn positions(&self) -> &[Vec3] {
        match self {
            Self::Rod(rod) => rod.positions(),
            Self::Cloth(cloth) => cloth.positions(),
        }
    }

    fn advance(&mut self, settings: StepConfig, collider: Collider) -> Result<(), String> {
        match self {
            Self::Rod(rod) => rod.step(settings, &[collider]).map(|_| ()),
            Self::Cloth(cloth) => cloth.step(settings, &[collider]).map(|_| ()),
        }
    }
}

fn write_sample(out: &mut impl Write, positions: &[Vec3]) -> io::Result<()> {
    write!(out, "[")?;
    for (i, p) in positions.iter().enumerate() {
        if i > 0 {
            write!(out, ",")?;
        }
        write!(out, "[{},{},{}]", p.x, p.y, p.z)?;
    }
    write!(out, "]")
}

fn run(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut fixture = "rod";
    let mut settings = StepConfig {
        dt: 0.0005,
        substeps: 1,
        iterations: 8,
        gravity: Vec3::new(0.0, 0.0, -9.81),
        damping: 0.0,
    };
    let mut steps = 1_200;
    let mut pairs = args.chunks_exact(2);
    for pair in &mut pairs {
        match pair[0].as_str() {
            "--fixture" => fixture = &pair[1],
            "--dt" => settings.dt = pair[1].parse()?,
            "--steps" => steps = pair[1].parse()?,
            "--iterations" => settings.iterations = pair[1].parse()?,
            flag => return Err(format!("unknown argument {flag}").into()),
        }
    }
    if let [flag] = pairs.remainder() {
        return Err(format!("missing value for {flag}").into());
    }
    settings.validate()?;
    let obstacle = Collider::sphere(Vec3::ZERO, RADIUS, 0.0)?;
    let mut body = Deformable::new(fixture)?;
    let mut out = BufWriter::new(io::stdout().lock());
    write!(
        out,
        "{{\"fixture\":\"{fixture}\",\"dt_s\":{},\"steps\":{steps},\"iterations\":{},\"skin_m\":{SKIN},\"sphere_radius_m\":{RADIUS},\"samples\":[",
        settings.dt, settings.iterations
    )?;
    write_sample(&mut out, body.positions())?;
    for _ in 0..steps {
        body.advance(settings, obstacle)?;
        writeln!(out, ",")?;
        write_sample(&mut out, body.positions())?;
    }
    writeln!(out, "]}}")?;
    out.flush()?;
    Ok(())
}

fn main() -> std::process::ExitCode {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args == ["--help"] {
        println!(
            "contact_fixture [--fixture rod|cloth] [--dt SECONDS] [--steps N] [--iterations N]"
        );
        return std::process::ExitCode::SUCCESS;
    }
    match run(&args) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            std::process::ExitCode::FAILURE
        }
    }
}
