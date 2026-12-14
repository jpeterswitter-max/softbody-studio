use crate::Vec3;

use super::{Tetrahedron, TetrahedronState};

pub(in crate::solid) struct VbdDerivatives {
    pub gradient: Vec3,
    pub shear_gradient: Vec3,
    pub volume_row: Vec3,
    pub volume_error: f64,
}

impl Tetrahedron {
    pub(in crate::solid) fn vbd_shape_weight(&self, corner: usize) -> f64 {
        self.volume * self.gradients[corner].length_squared()
    }

    /// Vertex-block energy gradient and square-root row for the volume Hessian.
    /// The isotropic shear part of the Hessian is constant and cached separately.
    pub(in crate::solid) fn vbd_derivatives(
        &self,
        corner: usize,
        positions: &[Vec3],
        shear: f64,
        hydrostatic: f64,
    ) -> VbdDerivatives {
        let [x, y, z] = self.deformation(self.vertices.map(|index| positions[index]));
        let [cx, cy, cz] = [y.cross(z), z.cross(x), x.cross(y)];
        let ratio = x.dot(cx);
        let shape = self.gradients[corner];
        let volume_gradient = cx * shape.x + cy * shape.y + cz * shape.z;
        let volume_stiffness = self.volume * hydrostatic;
        let root = volume_stiffness.sqrt();
        let volume_row = volume_gradient * root;
        if (ratio - 1.0).abs() <= 32.0 * f64::EPSILON
            && is_rotation(
                [x.length_squared(), y.length_squared(), z.length_squared()],
                [x.dot(y), x.dot(z), y.dot(z)],
                ratio,
            )
        {
            return VbdDerivatives {
                gradient: Vec3::ZERO,
                shear_gradient: Vec3::ZERO,
                volume_row,
                volume_error: 0.0,
            };
        }
        // At a proper rotation F b equals cof(F) b. Group the cancelling shear
        // stresses before multiplying by modulus to retain accuracy near rest.
        let distortion_gradient = x * shape.x + y * shape.y + z * shape.z;
        let shear_gradient = (distortion_gradient - volume_gradient) * (self.volume * shear);
        let ratio_error = ratio - 1.0;
        VbdDerivatives {
            gradient: shear_gradient + volume_gradient * (volume_stiffness * ratio_error),
            shear_gradient,
            volume_row,
            volume_error: root * ratio_error,
        }
    }

    pub(in crate::solid) fn project_stable_neo_hookean(
        &self,
        state: &mut TetrahedronState,
        positions: &mut [Vec3],
        inverse_mass: &[f64],
        rest: &[Vec3],
        rest_hydrostatic_offset: f64,
    ) -> Result<(), String> {
        let root_masses = self.vertices.map(|index| inverse_mass[index].sqrt());
        if root_masses == [0.0; 4] {
            return Ok(());
        }
        let mut points = self.vertices.map(|index| positions[index]);
        let unused_multipliers = state.multipliers[0] == 0.0 && state.multipliers[1] == 0.0;
        if unused_multipliers && points == self.vertices.map(|index| rest[index]) {
            return Ok(());
        }

        let [x, y, z] = self.deformation(points);
        let cofactors = [y.cross(z), z.cross(x), x.cross(y)];
        let ratio = x.dot(cofactors[0]);
        let squared_lengths = [x.length_squared(), y.length_squared(), z.length_squared()];
        if unused_multipliers && is_rotation(squared_lengths, [x.dot(y), x.dot(z), y.dot(z)], ratio)
        {
            // Rigid poses are already equilibrated for the coupled energy.
            // Canceling the two individual constraint impulses would only add roundoff.
            return Ok(());
        }
        // Squaring this constraint adds only a constant to the distortion energy.
        // The offset also keeps its gradient defined at zero deformation.
        let distortion =
            (1.0 + squared_lengths[0] + squared_lengths[1] + squared_lengths[2]).sqrt();
        let hydrostatic = (ratio - 1.0) - rest_hydrostatic_offset;
        if !distortion.is_finite() || !hydrostatic.is_finite() {
            return Err(projection_error());
        }
        let normalized_columns = [x, y, z].map(|column| column / distortion);
        let distortion_gradients =
            weighted_gradients(self.gradients, normalized_columns, root_masses);
        let hydrostatic_gradients = weighted_gradients(self.gradients, cofactors, root_masses);
        let [distortion_alpha, hydrostatic_alpha, _] = state.alpha;
        let dist = ScaledGradient::new(distortion_gradients, distortion_alpha)
            .ok_or_else(projection_error)?;
        let hydro = ScaledGradient::new(hydrostatic_gradients, hydrostatic_alpha)
            .ok_or_else(projection_error)?;

        // Solve the coupled XPBD block by LDLᵀ after independently scaling its
        // two columns. Evaluate the Schur complement as a squared residual to
        // avoid subtracting nearly equal Gram products near a rigid pose.
        let first_pivot =
            mass_inner_product(dist.gradients, dist.gradients) + dist.alpha_root.powi(2);
        let lower = mass_inner_product(dist.gradients, hydro.gradients) / first_pivot;
        let residual: [Vec3; 4] =
            std::array::from_fn(|i| hydro.gradients[i] - dist.gradients[i] * lower);
        let second_pivot = mass_inner_product(residual, residual)
            + (lower * dist.alpha_root).powi(2)
            + hydro.alpha_root.powi(2);
        if !first_pivot.is_finite()
            || first_pivot <= 0.0
            || !second_pivot.is_finite()
            || second_pivot <= 0.0
        {
            return Err(projection_error());
        }
        let first_rhs = (-distortion - distortion_alpha * state.multipliers[0]) / dist.scale;
        let second_rhs = (-hydrostatic - hydrostatic_alpha * state.multipliers[1]) / hydro.scale;
        let first = first_rhs / first_pivot;
        let second = (second_rhs - lower * first_rhs) / second_pivot;
        let next_dist = state.multipliers[0] + (first - lower * second) / dist.scale;
        let next_hydro = state.multipliers[1] + second / hydro.scale;
        if !next_dist.is_finite() || !next_hydro.is_finite() {
            return Err(projection_error());
        }

        for i in 0..4 {
            if root_masses[i] != 0.0 {
                let update = (dist.gradients[i] * first + residual[i] * second) * root_masses[i];
                points[i] += update;
                if !points[i].is_finite() {
                    return Err(projection_error());
                }
            }
        }
        state.multipliers[0] = next_dist;
        state.multipliers[1] = next_hydro;
        for (index, point) in self.vertices.into_iter().zip(points) {
            positions[index] = point;
        }
        Ok(())
    }
}

pub(super) fn is_rotation(diagonal: [f64; 3], off_diagonal: [f64; 3], ratio: f64) -> bool {
    let roundoff = 32.0 * f64::EPSILON;
    (ratio - 1.0).abs() <= roundoff
        && diagonal
            .iter()
            .all(|&entry| (entry - 1.0).abs() <= roundoff)
        && off_diagonal.iter().all(|&entry| entry.abs() <= roundoff)
}

fn weighted_gradients(shape: [Vec3; 4], columns: [Vec3; 3], root_masses: [f64; 4]) -> [Vec3; 4] {
    let [x, y, z] = columns;
    std::array::from_fn(|i| {
        let g = shape[i];
        let mass = root_masses[i];
        if mass == 0.0 {
            Vec3::ZERO
        } else {
            (x * g.x + y * g.y + z * g.z) * mass
        }
    })
}

struct ScaledGradient {
    gradients: [Vec3; 4],
    alpha_root: f64,
    scale: f64,
}

impl ScaledGradient {
    fn new(gradients: [Vec3; 4], alpha: f64) -> Option<Self> {
        if gradients.iter().any(|gradient| !gradient.is_finite()) {
            return None;
        }
        let root = alpha.sqrt();
        let scale = gradients.iter().fold(root, |maximum, gradient| {
            maximum
                .max(gradient.x.abs())
                .max(gradient.y.abs())
                .max(gradient.z.abs())
        });
        Some(Self {
            gradients: gradients.map(|gradient| gradient / scale),
            alpha_root: root / scale,
            scale,
        })
    }
}

fn mass_inner_product(left: [Vec3; 4], right: [Vec3; 4]) -> f64 {
    left.into_iter().zip(right).map(|(a, b)| a.dot(b)).sum()
}

#[cold]
fn projection_error() -> String {
    "solid Stable Neo-Hookean projection is outside the numerical range".into()
}
