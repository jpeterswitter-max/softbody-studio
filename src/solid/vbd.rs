//! Contact-free Stable Neo-Hookean energy blocks for vertex block descent.

use crate::Vec3;

use super::tetra::Tetrahedron;

#[derive(Clone, Copy, Debug)]
struct Incidence {
    tetrahedron: usize,
    corner: usize,
}

#[derive(Debug)]
pub(super) struct VertexBlocks {
    offsets: Box<[usize]>,
    incidences: Box<[Incidence]>,
    shear_geometry: Box<[f64]>,
}

impl VertexBlocks {
    pub(super) fn new(vertices: usize, tetrahedra: &[Tetrahedron]) -> Self {
        let mut offsets = vec![0; vertices + 1];
        let mut shear_geometry = vec![0.0; vertices];
        for tetrahedron in tetrahedra {
            for (corner, vertex) in tetrahedron.vertices.into_iter().enumerate() {
                offsets[vertex + 1] += 1;
                shear_geometry[vertex] += tetrahedron.vbd_shape_weight(corner);
            }
        }
        for index in 1..offsets.len() {
            offsets[index] += offsets[index - 1];
        }
        let mut incidences = vec![
            Incidence {
                tetrahedron: 0,
                corner: 0,
            };
            offsets[vertices]
        ];
        let mut next = offsets[..vertices].to_vec();
        for (index, tetrahedron) in tetrahedra.iter().enumerate() {
            for (corner, vertex) in tetrahedron.vertices.into_iter().enumerate() {
                incidences[next[vertex]] = Incidence {
                    tetrahedron: index,
                    corner,
                };
                next[vertex] += 1;
            }
        }
        Self {
            offsets: offsets.into_boxed_slice(),
            incidences: incidences.into_boxed_slice(),
            shear_geometry: shear_geometry.into_boxed_slice(),
        }
    }

    /// Visit movable vertices in order, applying each update before the next visit.
    pub(super) fn sweep(
        &self,
        positions: &mut [Vec3],
        predicted: &[Vec3],
        tetrahedra: &[Tetrahedron],
        inverse_mass: &[f64],
        h_squared: f64,
        moduli: [f64; 2],
    ) -> Result<(), String> {
        let [shear, hydrostatic] = moduli;
        for (vertex, &inverse) in inverse_mass.iter().enumerate() {
            if inverse == 0.0 {
                continue;
            }
            let inertia = inverse.recip() / h_squared;
            let isotropic = inertia + shear * self.shear_geometry[vertex];
            let inertial_gradient = (positions[vertex] - predicted[vertex]) * inertia;
            let mut gradient = inertial_gradient;
            let mut hessian = SymmetricBlock::new(isotropic);
            let incidences = &self.incidences[self.offsets[vertex]..self.offsets[vertex + 1]];
            let derivatives = |incidence: &Incidence| {
                tetrahedra[incidence.tetrahedron].vbd_derivatives(
                    incidence.corner,
                    positions,
                    shear,
                    hydrostatic,
                )
            };
            for incidence in incidences {
                let derivative = derivatives(incidence);
                gradient += derivative.gradient;
                hessian.add_row(derivative.volume_row);
            }
            if !gradient.is_finite() || !isotropic.is_finite() || isotropic <= 0.0 {
                return Err(block_error(vertex));
            }
            if gradient == Vec3::ZERO {
                continue;
            }
            let update = hessian
                .solve(-gradient)
                .or_else(|| {
                    let rows = incidences.iter().map(derivatives);
                    let shear_gradient = rows
                        .clone()
                        .fold(inertial_gradient, |sum, entry| sum + entry.shear_gradient);
                    solve_square_root(isotropic, -shear_gradient, rows)
                })
                .ok_or_else(|| block_error(vertex))?;
            let next = positions[vertex] + update;
            if !next.is_finite() {
                return Err(block_error(vertex));
            }
            positions[vertex] = next;
        }
        Ok(())
    }
}

#[cold]
fn block_error(vertex: usize) -> String {
    format!("solid vertex {vertex}: vertex block descent is outside the numerical range")
}

/// A packed symmetric 3×3 Hessian. Each incident tetrahedron contributes a
/// constant isotropic part and a rank-one outer product. Holding its other
/// vertices fixed makes its signed determinant affine in this vertex.
struct SymmetricBlock {
    xx: f64,
    xy: f64,
    xz: f64,
    yy: f64,
    yz: f64,
    zz: f64,
}

impl SymmetricBlock {
    fn new(diagonal: f64) -> Self {
        Self {
            xx: diagonal,
            xy: 0.0,
            xz: 0.0,
            yy: diagonal,
            yz: 0.0,
            zz: diagonal,
        }
    }

    fn add_row(&mut self, Vec3 { x, y, z }: Vec3) {
        self.xx += x * x;
        self.xy += x * y;
        self.xz += x * z;
        self.yy += y * y;
        self.yz += y * z;
        self.zz += z * z;
    }

    fn solve(&self, rhs: Vec3) -> Option<Vec3> {
        // Scale the equations before factorization. For small Cholesky pivots,
        // factor the individual Hessian rows directly to avoid Gram cancellation.
        const MIN_PIVOT: f64 = 1.4901161193847656e-8; // sqrt(f64::EPSILON)
        let scale = self.xx.max(self.yy).max(self.zz);
        if !scale.is_finite() || scale <= 0.0 {
            return None;
        }
        let xx = self.xx / scale;
        if xx <= MIN_PIVOT {
            return None;
        }
        let first = xx.sqrt();
        let xy = (self.xy / scale) / first;
        let xz = (self.xz / scale) / first;
        let yy = self.yy / scale - xy * xy;
        if yy <= MIN_PIVOT {
            return None;
        }
        let second = yy.sqrt();
        let yz = (self.yz / scale - xy * xz) / second;
        let zz = (self.zz / scale - xz * xz) - yz * yz;
        if zz <= MIN_PIVOT {
            return None;
        }
        solve_triangular(
            [[first, xy, xz], [0.0, second, yz], [0.0, 0.0, zz.sqrt()]],
            rhs / scale,
        )
    }
}

/// Solve the normal equations through the upper factor of an orthogonal QR
/// update. Starting with sqrt(isotropic) times I preserves small shear/inertia
/// pivots even when the volume rows nearly span only one or two directions.
fn solve_square_root(
    isotropic: f64,
    isotropic_rhs: Vec3,
    rows: impl Iterator<Item = super::tetra::VbdDerivatives> + Clone,
) -> Option<Vec3> {
    let root = isotropic.sqrt();
    let scale = rows.clone().fold(root, |scale, derivative| {
        let Vec3 { x, y, z } = derivative.volume_row;
        scale.max(x.abs()).max(y.abs()).max(z.abs())
    });
    if !scale.is_finite() {
        return None;
    }
    let diagonal = root / scale;
    let mut upper = [
        [diagonal, 0.0, 0.0],
        [0.0, diagonal, 0.0],
        [0.0, 0.0, diagonal],
    ];
    let base_rhs = (isotropic_rhs / scale) / root;
    let mut rhs = [base_rhs.x, base_rhs.y, base_rhs.z];
    for derivative in rows {
        let scaled = derivative.volume_row / scale;
        let mut row = [scaled.x, scaled.y, scaled.z];
        let mut row_rhs = -derivative.volume_error / scale;
        for axis in 0..3 {
            let before = upper[axis][axis];
            let after = before.hypot(row[axis]);
            let cos = before / after;
            let sin = row[axis] / after;
            upper[axis][axis] = after;
            for (u, r) in upper[axis][axis + 1..].iter_mut().zip(&mut row[axis + 1..]) {
                let prior = *u;
                *u = cos * prior + sin * *r;
                *r = cos * *r - sin * prior;
            }
            let prior = rhs[axis];
            rhs[axis] = cos * prior + sin * row_rhs;
            row_rhs = cos * row_rhs - sin * prior;
        }
    }
    back_substitute(upper, Vec3::new(rhs[0], rhs[1], rhs[2]))
}

fn solve_triangular(upper: [[f64; 3]; 3], rhs: Vec3) -> Option<Vec3> {
    let [[xx, xy, xz], [_, yy, yz], [_, _, zz]] = upper;
    let a = rhs.x / xx;
    let b = (rhs.y - xy * a) / yy;
    let c = ((rhs.z - xz * a) - yz * b) / zz;
    back_substitute(upper, Vec3::new(a, b, c))
}

fn back_substitute(upper: [[f64; 3]; 3], rhs: Vec3) -> Option<Vec3> {
    let [[xx, xy, xz], [_, yy, yz], [_, _, zz]] = upper;
    let z = rhs.z / zz;
    let y = (rhs.y - yz * z) / yy;
    let x = ((rhs.x - xy * y) - xz * z) / xx;
    let solution = Vec3::new(x, y, z);
    solution.is_finite().then_some(solution)
}

#[cfg(test)]
mod tests {
    use crate::solid::{
        SolidAccuracyOutcome, SolidAdaptiveOutcome, SolidAdaptiveRejection, SolidElasticity,
        SolidMaterial, SolidModel, SolidSolver, SolidVolumeOutcome, SolidVolumeRejection,
    };
    use crate::{Collider, StepConfig, Vec3};

    const REST: [Vec3; 4] = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z];
    const VBD: SolidSolver = SolidSolver::VertexBlockDescent;
    const SNH: SolidElasticity = SolidElasticity::StableNeoHookean;

    fn model(pins: &[usize], material: SolidMaterial) -> SolidModel {
        SolidModel::new(REST.to_vec(), vec![[0, 1, 2, 3]], pins, material).unwrap()
    }

    fn step_config() -> StepConfig {
        StepConfig {
            dt: 0.05,
            substeps: 1,
            iterations: 1,
            damping: 0.0,
            gravity: Vec3::ZERO,
        }
    }

    #[test]
    fn one_free_vertex_matches_exact_implicit_update_at_extreme_poisson_ratios() {
        let settings = StepConfig {
            gravity: Vec3::new(-0.5, 0.7, -1.5),
            damping: 0.2,
            ..step_config()
        };
        let x = Vec3::new(1.2, 0.10, 0.25);
        let y = Vec3::new(0.03, 0.91, -0.12);
        let cofactor = x.cross(y);
        let normal = cofactor / cofactor.length();
        let force = Vec3::new(45.0, -25.0, 15.0);
        let entry_velocity = Vec3::new(0.25, -0.15, 0.3);
        for poisson_ratio in [-0.35, 0.25, f64::from_bits(0.5_f64.to_bits() - 1)] {
            let material = SolidMaterial {
                poisson_ratio,
                ..SolidMaterial::default()
            };
            let mut body = model(&[0, 1, 2], material)
                .with_elasticity(SNH)
                .unwrap()
                .with_solver(VBD)
                .unwrap()
                .instantiate();
            body.velocities[3] = entry_velocity;
            body.set_vertex_forces(&[Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, force])
                .unwrap();
            let volume = 1.0 / 6.0;
            let mass = volume * material.density_kg_m3 / 4.0;
            let dt = settings.dt;
            let predicted = Vec3::Z
                + (entry_velocity * (-settings.damping * dt).exp()
                    + (settings.gravity + force / mass) * dt)
                    * dt;
            let inertia = mass / (dt * dt);
            let shear = volume * material.young_modulus_pa / (2.0 * (1.0 + poisson_ratio));
            let hydrostatic = shear / (1.0 - 2.0 * poisson_ratio);
            let isotropic = inertia + shear;
            let normal_prediction = predicted.dot(normal);
            let normal_target = (inertia * normal_prediction
                + (hydrostatic + shear) * cofactor.length())
                / (isotropic + hydrostatic * cofactor.length_squared());
            let expected = (predicted - normal * normal_prediction) * (inertia / isotropic)
                + normal * normal_target;
            let diagnostics = body
                .step_with_targets(settings, &[], &[(1, x), (2, y)])
                .unwrap();
            let error = (body.positions()[3] - expected).length();
            assert!(error < 2e-9, "ν={poisson_ratio}, error={error}");
            assert_eq!(&body.positions()[..3], &[Vec3::ZERO, x, y]);
            assert!((diagnostics.min_volume_ratio - expected.dot(cofactor)).abs() < 2e-9);
        }
    }

    #[test]
    fn solver_switch_and_material_variants_preserve_the_right_state() {
        let mut xpbd = model(&[0, 1, 2], SolidMaterial::default()).instantiate();
        assert_eq!(xpbd.solver(), SolidSolver::Xpbd);
        assert!(xpbd.set_solver(VBD).is_err());
        xpbd.set_elasticity(SNH).unwrap();
        let mut switched = xpbd.clone();
        switched.set_solver(VBD).unwrap();
        assert!(
            switched
                .set_elasticity(SolidElasticity::StVenantKirchhoff)
                .is_err()
        );
        assert!(
            switched
                .model()
                .with_elasticity(SolidElasticity::StVenantKirchhoff)
                .is_err()
        );
        let changed = switched
            .model()
            .with_material(SolidMaterial {
                density_kg_m3: 450.0,
                ..switched.material()
            })
            .unwrap();
        switched.reset_with_model(&changed).unwrap();
        assert_eq!(switched.solver(), VBD);
        assert_eq!(switched.elasticity(), SNH);
        assert_eq!(switched.model().solver(), VBD);
        assert!(std::sync::Arc::ptr_eq(&xpbd.topology, &switched.topology));
        for _ in 0..4 {
            switched.step(step_config(), &[]).unwrap();
            assert_eq!(switched.positions(), REST);
            assert_eq!(switched.velocities(), &[Vec3::ZERO; 4]);
        }
        let mut returned = xpbd.clone();
        returned.set_solver(VBD).unwrap();
        returned.set_solver(SolidSolver::Xpbd).unwrap();
        let settings = StepConfig {
            gravity: -Vec3::Z,
            ..step_config()
        };
        assert_eq!(returned.step(settings, &[]), xpbd.step(settings, &[]));
        assert_eq!(returned.positions(), xpbd.positions());
        assert_eq!(returned.velocities(), xpbd.velocities());
    }

    #[test]
    fn adaptive_accuracy_and_contact_floor_use_the_same_vbd_transactions() {
        let mut body = model(&[0, 1, 2], SolidMaterial::default())
            .with_elasticity(SNH)
            .unwrap()
            .with_solver(VBD)
            .unwrap()
            .instantiate();
        let settings = StepConfig {
            gravity: Vec3::new(0.0, 1.0, -2.0),
            ..step_config()
        };
        let targets = [(1, Vec3::new(1.01, 0.01, 0.0))];
        let mut direct = body.clone();
        let expected = direct
            .step_with_targets(
                StepConfig {
                    substeps: 2,
                    ..settings
                },
                &[],
                &targets,
            )
            .unwrap();
        let outcome = body
            .step_adaptive_with_accuracy(settings, &[], &targets, 1, 1.0)
            .unwrap();
        assert!(
            matches!(outcome, SolidAccuracyOutcome::Advanced { diagnostics, stats }
            if diagnostics == expected && stats.attempts == 2 && stats.comparisons == 1)
        );
        assert_eq!(body.positions(), direct.positions());
        assert_eq!(body.velocities(), direct.velocities());

        body.set_vertex_forces(&[Vec3::X; 4]).unwrap();
        let before = body.clone();
        let ceiling = Collider::plane(-Vec3::Z, -0.5, 0.0).unwrap();
        let different_targets = [(1, Vec3::new(1.02, 0.01, 0.0))];
        let outcome = body
            .step_adaptive_with_volume_floor(settings, &[ceiling], &different_targets, 1, 0.6, None)
            .unwrap();
        assert!(matches!(outcome, SolidVolumeOutcome::Rejected {
            reason: SolidVolumeRejection::VolumeFloorUnsatisfied, stats, ..
        } if stats.attempts == 2 && stats.minimum_substep_volume_ratio.unwrap() < 0.6));
        assert_eq!(body.positions(), before.positions());
        assert_eq!(body.velocities(), before.velocities());
        assert_eq!(body.anchors, before.anchors);
        assert_eq!(body.vertex_forces(), before.vertex_forces());
        assert_eq!(body.diagnostics(), before.diagnostics());
        assert_eq!(body.solver(), VBD);

        body.set_vertex_forces(&[Vec3::new(f64::MAX, 0.0, 0.0); 4])
            .unwrap();
        let outcome = body
            .step_adaptive(settings, &[], &different_targets, 2)
            .unwrap();
        assert!(matches!(outcome, SolidAdaptiveOutcome::Rejected {
            reason: SolidAdaptiveRejection::NumericalFailure, stats, ..
        } if stats.attempts == 1));
        assert_eq!(body.positions(), before.positions());
        assert_eq!(body.velocities(), before.velocities());
        assert_eq!(body.anchors, before.anchors);
        assert_eq!(body.diagnostics(), before.diagnostics());
    }
}
