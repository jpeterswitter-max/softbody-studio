//! Browser adapter for the projected contact lab. All buffers belong to the worker.
use crate::solid::{Solid, SolidElasticity, SolidInterface, SolidMaterial};
use crate::{StepConfig, Vec3};
use std::cell::RefCell;

#[derive(Default)]
struct Buffers {
    input: Vec<f64>,
    output: Vec<f64>,
    error: Vec<u8>,
    lab: Option<Lab>,
}

thread_local! {static STATE:RefCell<Buffers>=RefCell::new(Buffers::default());}

struct Lab {
    top: Solid,
    base: Solid,
    anchors: Vec<(usize, Vec3)>,
    probes: Vec<usize>,
    faces: Vec<[usize; 3]>,
    initial: Vec<[usize; 3]>,
    config: StepConfig,
    patch: SolidInterface,
    press: f64,
    travel: f64,
    tick: usize,
}

fn integer(v: f64, limit: usize) -> Result<usize, String> {
    if v.is_finite() && v >= 0. && v.fract() == 0. && v <= limit as f64 {
        Ok(v as usize)
    } else {
        Err("invalid mesh count or index".into())
    }
}

// Each body is encoded as [node count, element count, xyz in mm, node indices].
fn read_body(input: &mut &[f64], e: f64, upper: bool) -> Result<Solid, String> {
    let n = integer(*input.first().ok_or("missing node count")?, 1000)?;
    let m = integer(*input.get(1).ok_or("missing cell count")?, 3000)?;
    let len = 2 + n * 3 + m * 4;
    if n < 4 || m == 0 || input.len() < len {
        return Err("incomplete tetrahedral mesh".into());
    }
    let x: Vec<_> = input[2..2 + 3 * n]
        .chunks_exact(3)
        .map(|p| Vec3::new(p[0], p[1], p[2]) / 1000.)
        .collect();
    let mut cells = Vec::with_capacity(m);
    for t in input[2 + 3 * n..len].chunks_exact(4) {
        cells.push([
            integer(t[0], n - 1)?,
            integer(t[1], n - 1)?,
            integer(t[2], n - 1)?,
            integer(t[3], n - 1)?,
        ]);
    }
    *input = &input[len..];
    let z = x
        .iter()
        .map(|v| v.z)
        .reduce(if upper { f64::max } else { f64::min })
        .unwrap();
    let pins: Vec<_> = (0..n).filter(|&i| x[i].z == z).collect();
    let mut body = Solid::new(
        x,
        cells,
        &pins,
        SolidMaterial {
            young_modulus_pa: e * 1000.,
            poisson_ratio: 0.25,
            radius_m: 0.,
            ..Default::default()
        },
    )?;
    body.set_elasticity(SolidElasticity::StableNeoHookean)?;
    Ok(body)
}

impl Lab {
    fn new(
        mut src: &[f64],
        upper: f64,
        lower: f64,
        mu: f64,
        press: f64,
        travel: f64,
        steps: usize,
    ) -> Result<Self, String> {
        if ![upper, lower].iter().all(|v| (30.0..=200.0).contains(v))
            || !(0.0..=0.6).contains(&mu)
            || !(0.0..=12.0).contains(&press)
            || !(0.0..=60.0).contains(&travel)
            || !matches!(steps, 4 | 8)
        {
            return Err("settings outside supported range".into());
        }
        let top = read_body(&mut src, upper, true)?;
        let base = read_body(&mut src, lower, false)?;
        if !src.is_empty() {
            return Err("unexpected mesh data".into());
        }
        let anchors = top
            .model()
            .pinned_vertices()
            .iter()
            .map(|&i| (i, top.positions()[i]))
            .collect();
        let bottom = top
            .positions()
            .iter()
            .map(|v| v.z)
            .reduce(f64::min)
            .unwrap();
        let probes: Vec<_> = top
            .positions()
            .iter()
            .enumerate()
            .filter_map(|(i, v)| (v.z == bottom).then_some(i))
            .collect();
        if !(3..=100).contains(&probes.len()) {
            return Err("expected 3 to 100 planar probes".into());
        }
        let faces = base.horizontal_top_faces();
        if faces.is_empty() {
            return Err("no receiving surface".into());
        }
        Ok(Self {
            top,
            base,
            anchors,
            probes,
            faces,
            initial: vec![],
            tick: 0,
            config: StepConfig {
                dt: 0.002,
                substeps: steps,
                iterations: 8,
                gravity: Vec3::ZERO,
                damping: 35.,
            },
            patch: SolidInterface {
                normal: -Vec3::Z,
                friction: mu,
                max_offset_m: 0.0005,
                tolerance_m: 0.00005,
            },
            press: press / 1000.,
            travel: travel / 1000.,
        })
    }

    fn advance(&mut self, n: usize, out: &mut Vec<f64>) -> Result<(), String> {
        if n == 0 || n > 5 || self.tick + n > 801 {
            return Err("invalid frame interval".into());
        }
        let smooth = |v: f64| {
            let t = v.clamp(0., 1.);
            t * t * (3. - 2. * t)
        };
        out.clear();
        for j in 0..n {
            let t = self.tick as f64 * self.config.dt;
            let motion = Vec3::new(
                self.travel * smooth((t - 0.4) / 0.6),
                0.,
                -self.press * (smooth(t / 0.2) - smooth((t - 1.2) / 0.2)),
            );
            for &(i, x) in &self.anchors {
                self.top.set_anchor(i, x + motion)?;
            }
            let readings = self.top.step_projected_interface(
                &mut self.base,
                self.config,
                self.patch,
                &self.probes,
                &self.faces,
            )?;
            if self.tick == 0 {
                self.initial = readings.iter().map(|r| r.point.face).collect();
            }
            let mut total = Vec3::ZERO;
            let mut gap = f64::INFINITY;
            let mut active = 0;
            let mut changed = 0;
            for (r, &old) in readings.iter().zip(&self.initial) {
                let f = r.reading.force_on_second_n;
                if f.z > 1e-9 || f.x.hypot(f.y) > -self.patch.friction * f.z + 1e-8 {
                    return Err("contact force violates Coulomb bounds".into());
                }
                total += f;
                active += i32::from(f.z < -1e-7);
                changed += i32::from(old != r.point.face);
                gap = gap.min(r.reading.gap_m);
            }
            out.extend([
                -total.z,
                total.x,
                gap * 1000.,
                active as f64,
                changed as f64,
                motion.x * 1000.,
                -motion.z * 1000.,
            ]);
            if j + 1 == n {
                for body in [&self.top, &self.base] {
                    for p in body.positions() {
                        out.extend([p.x * 1000., p.y * 1000., p.z * 1000.]);
                    }
                    for cell in body.elastic_response()?.elements {
                        let [a, b, c, d, e, f] = cell.cauchy_pa;
                        let vm = (0.5 * ((a - b).powi(2) + (b - c).powi(2) + (c - a).powi(2))
                            + 3. * (d * d + e * e + f * f))
                            .sqrt();
                        out.push(vm / 1000.);
                    }
                }
                for r in readings {
                    let f = r.reading.force_on_second_n;
                    out.extend([f.x, f.y, f.z]);
                }
            }
            self.tick += 1;
        }
        if out.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite result".into());
        }
        Ok(())
    }
}

fn fail(s: &mut Buffers, error: String) {
    s.lab = None;
    s.error = error.into_bytes();
    s.error.push(0);
}

// Worker copies values immediately. Addresses are borrowed only until the next call.
#[unsafe(no_mangle)]
pub extern "C" fn studio_input(count: usize) -> usize {
    STATE.with_borrow_mut(|s| {
        if count == 0 || count > 30004 {
            return 0;
        }
        s.input.resize(count, 0.);
        s.input.as_mut_ptr() as usize
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn studio_start(
    upper: f64,
    lower: f64,
    mu: f64,
    press: f64,
    travel: f64,
    steps: usize,
) -> i32 {
    STATE.with_borrow_mut(
        |s| match Lab::new(&s.input, upper, lower, mu, press, travel, steps) {
            Ok(lab) => {
                s.lab = Some(lab);
                s.error.clear();
                0
            }
            Err(error) => {
                fail(s, error);
                -1
            }
        },
    )
}

#[unsafe(no_mangle)]
pub extern "C" fn studio_error() -> usize {
    STATE.with_borrow(|s| {
        if s.error.is_empty() {
            0
        } else {
            s.error.as_ptr() as usize
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn studio_step(count: usize) -> usize {
    STATE.with_borrow_mut(|s| {
        let Some(lab) = s.lab.as_mut() else { return 0 };
        match lab.advance(count, &mut s.output) {
            Ok(()) => s.output.as_ptr() as usize,
            Err(e) => {
                fail(s, e);
                0
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn studio_rejects_bad_input_and_restarts() {
        assert_eq!(studio_input(usize::MAX), 0);
        assert_eq!(studio_start(120., 60., 0.35, 10., 60., 4), -1);
        assert_ne!(studio_error(), 0);
        assert_eq!(studio_step(5), 0);
        let mut mesh = vec![
            4., 1., 0., 0., 4., 10., 0., 4., 0., 10., 4., 0., 0., 36., 0., 1., 2., 3.,
        ];
        mesh.extend([
            4., 1., -20., -20., 0., 40., -20., 0., -20., 40., 0., -20., -20., -28., 0., 2., 1., 3.,
        ]);
        studio_input(mesh.len());
        STATE.with_borrow_mut(|s| s.input.copy_from_slice(&mesh));
        assert_eq!(studio_start(120., 60., 0., 4., 0., 4), 0);
        assert_ne!(studio_step(5), 0);
        STATE.with_borrow(|s| assert_eq!(s.output.len(), 5 * 7 + 2 * (4 * 3 + 1) + 3 * 3));
    }
}
