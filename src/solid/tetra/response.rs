use super::{Tetrahedron, VOLUME_ERROR, neo_hookean::is_rotation};
use crate::Vec3;
use crate::solid::{SolidElasticity, SolidElementResponse, SolidMaterial};

const RANGE_ERROR: &str = "elastic response is outside the numerical range";

pub(in crate::solid) enum ResponseLaw {
    Stvk { shear: f64, lame: f64 },
    StableNeoHookean { shear: f64, hydrostatic: f64 },
}

impl ResponseLaw {
    pub(in crate::solid) fn new(
        material: SolidMaterial,
        elasticity: SolidElasticity,
    ) -> Result<Self, String> {
        let [dilatation, _, shear] = material.moduli()?;
        Ok(match elasticity {
            SolidElasticity::StVenantKirchhoff => Self::Stvk {
                shear,
                lame: dilatation * material.poisson_ratio / (1.0 + material.poisson_ratio),
            },
            SolidElasticity::StableNeoHookean => Self::StableNeoHookean {
                shear,
                hydrostatic: material.neo_hookean_hydrostatic_modulus()?,
            },
        })
    }

    // Return strain energy per rest volume and the columns of P = dW/dF.
    fn energy_and_piola(&self, f: [Vec3; 3], j: f64) -> (f64, [Vec3; 3]) {
        let [x, y, z] = f;
        let diagonal = f.map(Vec3::length_squared);
        let off_diagonal = [x.dot(y), x.dot(z), y.dot(z)];
        if is_rotation(diagonal, off_diagonal, j) {
            return (0.0, [Vec3::ZERO; 3]);
        }
        // Components of A = F^T F - I, twice the Green strain.
        let [a, b, c] = diagonal.map(|d| d - 1.0);
        let [xy, xz, yz] = off_diagonal;
        let trace = a + b + c;
        let shear_squares = xy * xy + xz * xz + yz * yz;
        match *self {
            Self::Stvk { shear, lame } => {
                let normal = 0.5 * lame * trace;
                let squared = a * a + b * b + c * c + 2.0 * shear_squares;
                let energy = 0.25 * (shear * squared + normal * trace);
                let piola = [
                    x * (shear * a + normal) + (y * xy + z * xz) * shear,
                    y * (shear * b + normal) + (x * xy + z * yz) * shear,
                    z * (shear * c + normal) + (x * xz + y * yz) * shear,
                ];
                (energy, piola)
            }
            Self::StableNeoHookean { shear, hydrostatic } => {
                let dj = j - 1.0;
                // Near rest, tr(A) - 2*dj loses the entire quadratic energy.
                // Expand det(I + A) = J² to cancel its linear terms analytically.
                let distortion = if trace.abs() < 0.5 && dj.abs() < 0.25 {
                    let second = a * b + a * c + b * c - shear_squares;
                    let det =
                        a * b * c + 2.0 * xy * xz * yz - a * yz * yz - b * xz * xz - c * xy * xy;
                    dj * dj - second - det
                } else {
                    trace - 2.0 * dj
                };
                let energy = 0.5 * (shear * distortion + hydrostatic * dj * dj);
                let cofactor = [y.cross(z), z.cross(x), x.cross(y)];
                let piola = std::array::from_fn(|i| {
                    (f[i] - cofactor[i]) * shear + cofactor[i] * (hydrostatic * dj)
                });
                (energy, piola)
            }
        }
    }
}

impl Tetrahedron {
    pub(in crate::solid) fn elastic_response(
        &self,
        positions: &[Vec3],
        law: &ResponseLaw,
        forces: &mut [Vec3],
    ) -> Result<SolidElementResponse, &'static str> {
        let f = self.deformation(self.vertices.map(|i| positions[i]));
        let [x, y, z] = f;
        let j = x.dot(y.cross(z));
        if !j.is_finite() || j <= 0.0 {
            return Err(VOLUME_ERROR);
        }
        let (density, [px, py, pz]) = law.energy_and_piola(f, j);
        let strain_energy_j = density * self.volume;
        // sigma = P F^T / J. P and F are stored by column.
        let sx = (px * x.x + py * y.x + pz * z.x) / j;
        let sy = (px * x.y + py * y.y + pz * z.y) / j;
        let sz = (px * x.z + py * y.z + pz * z.z) / j;
        if !strain_energy_j.is_finite() || !sx.is_finite() || !sy.is_finite() || !sz.is_finite() {
            return Err(RANGE_ERROR);
        }
        for (vertex, g) in self.vertices.into_iter().zip(self.gradients) {
            forces[vertex] -= (px * g.x + py * g.y + pz * g.z) * self.volume;
            if !forces[vertex].is_finite() {
                return Err(RANGE_ERROR);
            }
        }
        Ok(SolidElementResponse {
            cauchy_pa: [sx.x, sy.y, sz.z, sx.y, sx.z, sy.z],
            strain_energy_j,
            volume_ratio: j,
        })
    }
}
