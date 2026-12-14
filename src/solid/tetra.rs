use crate::Vec3;

use super::SolidDiagnostics;

mod neo_hookean;
mod response;
pub(super) use neo_hookean::VbdDerivatives;
pub(super) use response::ResponseLaw;

const TRACE: [f64; 3] = [0.5773502691896258; 3];
const DEVIATOR_01: [f64; 3] = [
    std::f64::consts::FRAC_1_SQRT_2,
    -std::f64::consts::FRAC_1_SQRT_2,
    0.0,
];
const DEVIATOR_2: [f64; 3] = [0.4082482904638631, 0.4082482904638631, -0.8164965809277261];
const NORMAL_MODES: [[f64; 3]; 3] = [TRACE, DEVIATOR_01, DEVIATOR_2];
const REST_RANGE_ERROR: &str =
    "rest volume, shape gradient or elastic stiffness is outside the numerical range";
pub(super) const VOLUME_ERROR: &str = "collapsed, inverted or nonfinite tetrahedron";
const VOLUME_PROJECTION_ERROR: &str = "solid volume projection is outside the numerical range";

pub(super) enum MeasureFailure {
    InvertedOrCollapsed,
    NonfiniteVolume,
    NonfiniteStretch,
    BelowVolumeFloor(f64),
}

impl MeasureFailure {
    pub(super) fn message(self) -> &'static str {
        match self {
            Self::InvertedOrCollapsed | Self::NonfiniteVolume => VOLUME_ERROR,
            Self::NonfiniteStretch => "nonfinite solid principal stretch",
            Self::BelowVolumeFloor(_) => "solid tetrahedron is below the volume floor",
        }
    }
}

#[derive(Debug)]
pub(super) struct Tetrahedron {
    pub(super) vertices: [usize; 4],
    pub(super) volume: f64,
    gradients: [Vec3; 4],
    // Rest shape gradients weighted by each normal strain mode.
    normal_gradients: [[Vec3; 4]; 3],
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct TetrahedronState {
    alpha: [f64; 3],
    multipliers: [f64; 6],
}

impl TetrahedronState {
    pub(super) fn prepare(&mut self, compliance: [f64; 3], h_squared: f64) -> Result<(), String> {
        self.alpha = compliance.map(|value| value / h_squared);
        if self
            .alpha
            .iter()
            .any(|&value| !value.is_finite() || value <= 0.0)
        {
            return Err("solid compliance divided by the squared substep duration is outside the numerical range".into());
        }
        Ok(())
    }

    pub(super) fn begin_substep(&mut self) {
        self.multipliers.fill(0.0);
    }
}

impl Tetrahedron {
    pub(super) fn new(vertices: [usize; 4], rest: &[Vec3]) -> Result<Self, String> {
        let [a, b, c, d] = vertices.map(|index| rest[index]);
        let edges = [b - a, c - a, d - a];
        if edges.iter().any(|edge| !edge.is_finite()) {
            return Err("nonfinite rest edge".into());
        }
        let scale = edges
            .iter()
            .flat_map(|edge| [edge.x.abs(), edge.y.abs(), edge.z.abs()])
            .fold(0.0, f64::max);
        if scale == 0.0 {
            return Err("degenerate rest tetrahedron".into());
        }
        let [x, y, z] = edges.map(|edge| edge / scale);
        let cofactors = [y.cross(z), z.cross(x), x.cross(y)];
        let determinant = x.dot(cofactors[0]);
        if determinant.abs() <= 64.0 * f64::EPSILON {
            return Err("degenerate or ill-conditioned rest tetrahedron".into());
        }
        // Keep the signed inverse so reversed connectivity has the same
        // material coordinates and positive volume ratio in its rest pose.
        let [b, c, d] = cofactors.map(|cofactor| (cofactor / determinant) / scale);
        let gradients = [-(b + c + d), b, c, d];
        let volume = (determinant.abs() / 6.0) * scale * scale * scale;
        if !volume.is_finite()
            || volume <= 0.0
            || gradients.iter().any(|gradient| !gradient.is_finite())
        {
            return Err(REST_RANGE_ERROR.into());
        }
        Ok(Self {
            vertices,
            volume,
            gradients,
            normal_gradients: NORMAL_MODES
                .map(|[cx, cy, cz]| gradients.map(|g| Vec3::new(cx * g.x, cy * g.y, cz * g.z))),
        })
    }

    pub(super) fn compliance(&self, moduli: [f64; 3]) -> Result<[f64; 3], &'static str> {
        let compliance = moduli.map(|modulus| (self.volume * modulus).recip());
        if compliance
            .iter()
            .any(|&value| !value.is_finite() || value <= 0.0)
        {
            return Err(REST_RANGE_ERROR);
        }
        Ok(compliance)
    }

    fn deformation(&self, [a, b, c, d]: [Vec3; 4]) -> [Vec3; 3] {
        let edges = [b - a, c - a, d - a];
        let [_, gb, gc, gd] = self.gradients;
        [
            edges[0] * gb.x + edges[1] * gc.x + edges[2] * gd.x,
            edges[0] * gb.y + edges[1] * gc.y + edges[2] * gd.y,
            edges[0] * gb.z + edges[1] * gc.z + edges[2] * gd.z,
        ]
    }

    pub(super) fn project(
        &self,
        state: &mut TetrahedronState,
        positions: &mut [Vec3],
        inverse_mass: &[f64],
    ) -> Result<(), String> {
        let masses = self.vertices.map(|index| inverse_mass[index]);
        if masses == [0.0; 4] {
            return Ok(());
        }
        let mut points = self.vertices.map(|index| positions[index]);
        for (mode, [cx, cy, cz]) in NORMAL_MODES.into_iter().enumerate() {
            let [x, y, z] = self.deformation(points);
            let [ex, ey, ez] = [x, y, z].map(|column| 0.5 * (column.length_squared() - 1.0));
            let value = cx * ex + cy * ey + cz * ez;
            let gradients = self.normal_gradients[mode].map(|g| x * g.x + y * g.y + z * g.z);
            if !project_mode(
                &mut points,
                masses,
                gradients,
                value,
                state.alpha[usize::from(mode != 0)],
                &mut state.multipliers[mode],
            ) {
                return Err(projection_error());
            }
        }
        let shape = self.gradients.map(|g| [g.x, g.y, g.z]);
        let shear_alpha = state.alpha[2];
        if !project_shear::<0, 1>(
            &mut points,
            masses,
            &shape,
            shear_alpha,
            &mut state.multipliers[3],
        ) || !project_shear::<0, 2>(
            &mut points,
            masses,
            &shape,
            shear_alpha,
            &mut state.multipliers[4],
        ) || !project_shear::<1, 2>(
            &mut points,
            masses,
            &shape,
            shear_alpha,
            &mut state.multipliers[5],
        ) {
            return Err(projection_error());
        }
        for (index, point) in self.vertices.into_iter().zip(points) {
            positions[index] = point;
        }
        Ok(())
    }

    pub(super) fn project_volume_floor(
        &self,
        positions: &mut [Vec3],
        inverse_mass: &[f64],
        floor: f64,
    ) -> Result<bool, &'static str> {
        let points = self.vertices.map(|index| positions[index]);
        let [x, y, z] = self.deformation(points);
        let first_cofactor = y.cross(z);
        let ratio = x.dot(first_cofactor);
        if !ratio.is_finite() {
            return Err(VOLUME_ERROR);
        }
        if ratio >= floor {
            return Ok(false);
        }

        let masses = self.vertices.map(|index| inverse_mass[index]);
        let mass_scale = masses.into_iter().fold(0.0_f64, f64::max);
        if mass_scale == 0.0 {
            return Ok(false);
        }

        let second_cofactor = z.cross(x);
        let third_cofactor = x.cross(y);
        let mut gradients = [Vec3::ZERO; 4];
        let mut gradient_scale = 0.0_f64;
        for (index, gradient) in gradients.iter_mut().enumerate() {
            if masses[index] == 0.0 {
                continue;
            }
            let shape = self.gradients[index];
            *gradient =
                first_cofactor * shape.x + second_cofactor * shape.y + third_cofactor * shape.z;
            if !gradient.is_finite() {
                return Err(VOLUME_PROJECTION_ERROR);
            }
            gradient_scale = gradient_scale
                .max(gradient.x.abs())
                .max(gradient.y.abs())
                .max(gradient.z.abs());
        }
        if gradient_scale == 0.0 {
            return Ok(false);
        }

        // This scaling cancels out in the mass-weighted position correction.
        // It avoids squaring large dimensional gradients or inverse masses.
        let scaled_gradients = gradients.map(|gradient| gradient / gradient_scale);
        let scaled_masses = masses.map(|mass| mass / mass_scale);
        let weighted_norm = scaled_gradients
            .iter()
            .zip(scaled_masses)
            .map(|(gradient, mass)| mass * gradient.length_squared())
            .sum::<f64>();
        if weighted_norm == 0.0 {
            return Ok(false);
        }
        // Aim slightly inside the feasible side to absorb determinant roundoff.
        // The post-sweep acceptance still checks the exact requested floor.
        let target = (floor + 64.0 * f64::EPSILON).min(1.0);
        let increment = ((target - ratio) / gradient_scale) / weighted_norm;
        if !increment.is_finite() {
            return Err(VOLUME_PROJECTION_ERROR);
        }
        let corrections: [Vec3; 4] =
            std::array::from_fn(|i| scaled_gradients[i] * (scaled_masses[i] * increment));
        let mut scale = 1.0;
        let mut finite_trial = false;
        for _ in 0..16 {
            let mut trial = points;
            for i in 0..4 {
                if masses[i] != 0.0 {
                    trial[i] += corrections[i] * scale;
                }
            }
            if trial.iter().all(|point| point.is_finite()) {
                let [x, y, z] = self.deformation(trial);
                let trial_ratio = x.dot(y.cross(z));
                if trial_ratio.is_finite() {
                    finite_trial = true;
                    if trial_ratio > ratio {
                        for (i, index) in self.vertices.into_iter().enumerate() {
                            if masses[i] != 0.0 {
                                positions[index] = trial[i];
                            }
                        }
                        return Ok(true);
                    }
                }
            }
            scale *= 0.5;
        }
        if finite_trial {
            Ok(false)
        } else {
            Err(VOLUME_PROJECTION_ERROR)
        }
    }

    pub(super) fn measure(
        &self,
        positions: &[Vec3],
        report: Option<&mut SolidDiagnostics>,
        volume_floor: Option<f64>,
    ) -> Result<f64, MeasureFailure> {
        let [x, y, z] = self.deformation(self.vertices.map(|index| positions[index]));
        let volume_ratio = x.dot(y.cross(z));
        if !volume_ratio.is_finite() {
            return Err(MeasureFailure::NonfiniteVolume);
        }
        if volume_floor.is_some_and(|floor| volume_ratio < floor) {
            return Err(MeasureFailure::BelowVolumeFloor(volume_ratio));
        }
        if volume_ratio <= 0.0 {
            return Err(MeasureFailure::InvertedOrCollapsed);
        }
        if let Some(report) = report {
            let [min, max] =
                principal_square_stretches([x, y, z]).ok_or(MeasureFailure::NonfiniteStretch)?;
            for stretch_squared in [min, max] {
                report.max_abs_stretch = report
                    .max_abs_stretch
                    .max((stretch_squared.sqrt() - 1.0).abs());
                report.max_abs_green_strain = report
                    .max_abs_green_strain
                    .max((0.5 * (stretch_squared - 1.0)).abs());
            }
            report.max_abs_volume_change =
                report.max_abs_volume_change.max((volume_ratio - 1.0).abs());
            report.min_volume_ratio = report.min_volume_ratio.min(volume_ratio);
        }
        Ok(volume_ratio)
    }
}

#[inline]
fn project_shear<const FIRST: usize, const SECOND: usize>(
    points: &mut [Vec3; 4],
    masses: [f64; 4],
    shape: &[[f64; 3]; 4],
    alpha: f64,
    multiplier: &mut f64,
) -> bool {
    let [a, b, c, d] = *points;
    let edges = [b - a, c - a, d - a];
    let column = |axis: usize| {
        edges[0] * shape[1][axis] + edges[1] * shape[2][axis] + edges[2] * shape[3][axis]
    };
    let (x, y) = (column(FIRST), column(SECOND));
    let gradients = shape.map(|g| y * g[FIRST] + x * g[SECOND]);
    project_mode(points, masses, gradients, x.dot(y), alpha, multiplier)
}

#[cold]
fn projection_error() -> String {
    "solid strain projection is outside the numerical range".into()
}

#[inline]
fn project_mode(
    points: &mut [Vec3; 4],
    inverse_mass: [f64; 4],
    gradients: [Vec3; 4],
    value: f64,
    alpha: f64,
    multiplier: &mut f64,
) -> bool {
    let weighted_norm = gradients
        .into_iter()
        .zip(inverse_mass)
        .map(|(gradient, mass)| mass * gradient.length_squared())
        .sum::<f64>();
    let denominator = weighted_norm + alpha;
    let increment = (-value - alpha * *multiplier) / denominator;
    let next_multiplier = *multiplier + increment;
    if !denominator.is_finite() || !next_multiplier.is_finite() {
        return false;
    }
    *multiplier = next_multiplier;
    for ((point, gradient), mass) in points.iter_mut().zip(gradients).zip(inverse_mass) {
        if mass != 0.0 {
            *point += gradient * (mass * increment);
        }
    }
    true
}

fn principal_square_stretches([x, y, z]: [Vec3; 3]) -> Option<[f64; 2]> {
    let diagonal = [x.length_squared(), y.length_squared(), z.length_squared()];
    let off_diagonal = [x.dot(y), x.dot(z), y.dot(z)];
    if diagonal
        .iter()
        .chain(&off_diagonal)
        .any(|value| !value.is_finite())
    {
        return None;
    }
    if off_diagonal == [0.0; 3] {
        return Some([
            diagonal.into_iter().fold(f64::INFINITY, f64::min),
            diagonal.into_iter().fold(0.0, f64::max),
        ]);
    }
    // Closed form for the extreme eigenvalues of the symmetric metric F^T F.
    // Scale its entries first to keep the spectral calculation in a bounded range.
    let scale = diagonal.into_iter().fold(0.0, f64::max);
    let [a, b, c] = diagonal.map(|value| value / scale);
    let [d, e, f] = off_diagonal.map(|value| value / scale);
    let mean = (a + b + c) / 3.0;
    let spread = (((a - mean).powi(2)
        + (b - mean).powi(2)
        + (c - mean).powi(2)
        + 2.0 * (d * d + e * e + f * f))
        / 6.0)
        .sqrt();
    if spread == 0.0 {
        return Some([mean * scale; 2]);
    }
    let [a, b, c] = [a, b, c].map(|value| (value - mean) / spread);
    let [d, e, f] = [d, e, f].map(|value| value / spread);
    let determinant = a * (b * c - f * f) - d * (d * c - f * e) + e * (d * f - b * e);
    let angle = (0.5 * determinant).clamp(-1.0, 1.0).acos() / 3.0;
    let minimum = (mean + 2.0 * spread * (angle + std::f64::consts::TAU / 3.0).cos()).max(0.0);
    let maximum = mean + 2.0 * spread * angle.cos();
    let bounds = [minimum * scale, maximum * scale];
    bounds
        .iter()
        .all(|value| value.is_finite())
        .then_some(bounds)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floor_projection_uses_the_mass_weighted_signed_determinant_gradient() {
        let rest = [Vec3::ZERO, Vec3::X * 0.1, Vec3::Y * 0.08, Vec3::Z * 0.12];
        let initial = [
            rest[0],
            rest[1] + Vec3::Y * 0.02,
            rest[2],
            Vec3::new(0.01, -0.02, 0.07),
        ];
        let masses = [0.0, 1.7, 0.0, 0.8];
        for vertices in [[0, 1, 2, 3], [0, 2, 1, 3]] {
            let tetrahedron = Tetrahedron::new(vertices, &rest).unwrap();
            let ratio = |points: [Vec3; 4]| {
                let [x, y, z] = tetrahedron.deformation(vertices.map(|index| points[index]));
                x.dot(y.cross(z))
            };
            let starting_ratio = ratio(initial);
            let floor = starting_ratio + 1e-5;
            let epsilon = 1e-6;
            let gradient: [Vec3; 4] = std::array::from_fn(|i| {
                let [x, y, z] = [Vec3::X, Vec3::Y, Vec3::Z].map(|axis| {
                    let mut minus = initial;
                    let mut plus = initial;
                    minus[i] -= axis * epsilon;
                    plus[i] += axis * epsilon;
                    (ratio(plus) - ratio(minus)) / (2.0 * epsilon)
                });
                Vec3::new(x, y, z)
            });
            let weighted_norm: f64 = gradient
                .iter()
                .zip(masses)
                .map(|(g, mass)| mass * g.length_squared())
                .sum();
            let mut projected = initial;
            assert!(
                tetrahedron
                    .project_volume_floor(&mut projected, &masses, floor)
                    .unwrap()
            );
            assert!(ratio(projected) > starting_ratio);
            for i in 0..4 {
                if masses[i] == 0.0 {
                    assert_eq!(projected[i], initial[i]);
                } else {
                    let expected = initial[i] + gradient[i] * (masses[i] * 1e-5 / weighted_norm);
                    assert!((projected[i] - expected).length() < 2e-12);
                }
            }
        }
    }

    #[test]
    fn floor_projection_clears_the_raw_check_near_a_translated_boundary() {
        let origin = Vec3::Z * 0.155;
        let rest = [
            origin,
            origin + Vec3::X * 0.0625,
            origin + Vec3::Y * 0.0625,
            origin + Vec3::Z * 0.08,
        ];
        let tetrahedron = Tetrahedron::new([0, 1, 2, 3], &rest).unwrap();
        let mut points = rest;
        points[3].z = 0.156599999999999;
        let ratio = |points| {
            let [x, y, z] = tetrahedron.deformation(points);
            x.dot(y.cross(z))
        };
        let initial = points;
        let floor = 0.02;
        assert!(ratio(initial) < floor);
        assert!(
            tetrahedron
                .project_volume_floor(&mut points, &[0.0, 0.0, 0.0, 1.0], floor)
                .unwrap()
        );
        assert!(ratio(points) >= floor);
        assert_eq!(&points[..3], &initial[..3]);
        assert!((points[3] - initial[3]).length() < 1e-12);
    }

    fn original_projection(
        tetrahedron: &Tetrahedron,
        state: &mut TetrahedronState,
        points: &mut [Vec3; 4],
        masses: [f64; 4],
    ) -> Result<(), String> {
        let mut local = *points;
        for (mode, [cx, cy, cz]) in NORMAL_MODES.into_iter().enumerate() {
            let [x, y, z] = tetrahedron.deformation(local);
            let [ex, ey, ez] = [x, y, z].map(|column| 0.5 * (column.length_squared() - 1.0));
            let value = cx * ex + cy * ey + cz * ez;
            let gradients = tetrahedron
                .gradients
                .map(|g| x * (cx * g.x) + y * (cy * g.y) + z * (cz * g.z));
            if !project_mode(
                &mut local,
                masses,
                gradients,
                value,
                state.alpha[usize::from(mode != 0)],
                &mut state.multipliers[mode],
            ) {
                return Err(projection_error());
            }
        }
        let shape = tetrahedron.gradients.map(|g| [g.x, g.y, g.z]);
        for (mode, (first, second)) in [(0, 1), (0, 2), (1, 2)].into_iter().enumerate() {
            let columns = tetrahedron.deformation(local);
            let (x, y) = (columns[first], columns[second]);
            let gradients = shape.map(|g| y * g[first] + x * g[second]);
            if !project_mode(
                &mut local,
                masses,
                gradients,
                x.dot(y),
                state.alpha[2],
                &mut state.multipliers[mode + 3],
            ) {
                return Err(projection_error());
            }
        }
        *points = local;
        Ok(())
    }

    #[test]
    fn hoisted_modes_match_original_projection_bits_at_each_sweep() {
        let rest = [
            Vec3::new(-0.0, 0.01, -0.0),
            Vec3::new(0.31, 0.04, -0.03),
            Vec3::new(-0.06, 0.29, 0.02),
            Vec3::new(0.03, -0.01, 0.24),
        ];
        let tetrahedron = Tetrahedron::new([0, 1, 2, 3], &rest).unwrap();
        let compliance = tetrahedron.compliance([3500.0, 2300.0, 1150.0]).unwrap();
        let mut prototype = TetrahedronState::default();
        prototype.prepare(compliance, 1e-5).unwrap();
        let mut asymmetric = rest;
        asymmetric[0].x = -0.05;
        asymmetric[2] += Vec3::new(0.021, 0.018, -0.09);
        asymmetric[3] += Vec3::new(-0.09, 0.031, -0.05);
        let mut overflow = rest;
        overflow[2].z = 1e308;
        let bits =
            |points: [Vec3; 4]| points.map(|p| [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()]);

        for shape in [rest, asymmetric, overflow] {
            for masses in [[0.7, 1.05, 1.8, 0.4], [0.0, 0.65, 0.0, 1.5]] {
                let mut current = prototype;
                let mut legacy = prototype;
                let mut points = shape;
                let mut legacy_points = shape;
                for _ in 0..8 {
                    let candidate = tetrahedron.project(&mut current, &mut points, &masses);
                    let baseline =
                        original_projection(&tetrahedron, &mut legacy, &mut legacy_points, masses);
                    assert_eq!(candidate, baseline);
                    assert_eq!(bits(points), bits(legacy_points));
                    assert_eq!(
                        current.multipliers.map(f64::to_bits),
                        legacy.multipliers.map(f64::to_bits)
                    );
                    if candidate.is_err() {
                        break;
                    }
                }
            }
        }
    }
}
