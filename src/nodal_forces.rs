use std::sync::Arc;

use crate::Vec3;

#[derive(Clone, Debug, Default)]
pub(crate) struct VertexForces(Option<Arc<[Vec3]>>);

impl VertexForces {
    pub(crate) fn values(&self) -> Option<&[Vec3]> {
        self.0.as_deref()
    }

    pub(crate) fn set(&mut self, forces: &[Vec3], vertices: usize) -> Result<(), String> {
        if !forces.is_empty() && forces.len() != vertices {
            return Err("external forces require one XYZ vector per vertex".into());
        }
        if forces.iter().any(|force| !force.is_finite()) {
            return Err("external vertex forces must be finite".into());
        }
        self.set_validated(forces);
        Ok(())
    }

    /// Accept an already validated row with one force per vertex, or an empty row to clear.
    pub(crate) fn set_validated(&mut self, forces: &[Vec3]) {
        if forces.iter().all(|&force| force == Vec3::ZERO) {
            self.0 = None;
        } else if let Some(stored) = &mut self.0 {
            Arc::make_mut(stored).copy_from_slice(forces);
        } else {
            self.0 = Some(forces.into());
        }
    }

    pub(crate) fn clear(&mut self) {
        self.0 = None;
    }
}

pub(crate) struct NodalMotion<'a> {
    pub(crate) positions: &'a mut [Vec3],
    pub(crate) velocities: &'a mut [Vec3],
    pub(crate) anchors: &'a [Option<Vec3>],
    pub(crate) inverse_mass: &'a [f64],
}

impl NodalMotion<'_> {
    /// Predict positions before elastic and contact projections. Held forces
    /// contribute a full impulse after damping on each physics substep.
    pub(crate) fn predict(
        self,
        forces: &VertexForces,
        gravity_step: Vec3,
        damping: f64,
        h: f64,
        remaining: usize,
    ) {
        let inverse_mass = self.inverse_mass;
        if let Some(forces) = forces.values() {
            self.drift(h, remaining, |index, velocity| {
                let mut velocity = velocity * damping + gravity_step;
                let force = forces[index];
                if force != Vec3::ZERO {
                    let inverse = inverse_mass[index];
                    let scale = h * inverse;
                    // Reorder only if the combined factor is outside its normal range.
                    let impulse = if scale.is_normal() {
                        force * scale
                    } else {
                        (force * h) * inverse
                    };
                    velocity += impulse;
                }
                velocity
            });
        } else {
            self.drift(h, remaining, |_, velocity| {
                velocity * damping + gravity_step
            });
        }
    }

    fn drift(self, h: f64, remaining: usize, advance_velocity: impl Fn(usize, Vec3) -> Vec3) {
        for (index, ((position, velocity), target)) in self
            .positions
            .iter_mut()
            .zip(self.velocities)
            .zip(self.anchors)
            .enumerate()
        {
            if let Some(target) = target {
                if remaining == 1 {
                    *position = *target;
                } else {
                    *position += (*target - *position) / remaining as f64;
                }
            } else {
                *velocity = advance_velocity(index, *velocity);
                *position += *velocity * h;
            }
        }
    }
}
