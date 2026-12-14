use super::{Contact, ContactVelocity, Rod, contact_response, perpendicular};
use crate::{Collider, Vec3};
use std::sync::Arc;

/// Unwrapped rotation about an edge, positive along its start-to-end direction.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct RodAxialRollingState {
    pub angle_rad: f64,
    pub velocity_rad_s: f64,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct SpinTerm {
    pub(super) edge: usize,
    pub(super) axis: Vec3,
    /// Tangential surface displacement per radian of rotation of this edge.
    pub(super) gradient: Vec3,
}

pub(super) type SpinJacobian = [Option<SpinTerm>; 2];

#[derive(Clone, Debug)]
pub(super) struct AxialRolling {
    pub(super) inertia_factor: f64,
    pub(super) states: Vec<RodAxialRollingState>,
    pub(super) inverse_inertia: Vec<f64>,
    pub(super) displacements: Vec<f64>,
    pub(super) saved_states: Vec<RodAxialRollingState>,
    pub(super) mesh_jacobians: Vec<SpinJacobian>,
    torques_nm: Arc<[f64]>,
    has_torques: bool,
    torque_kicks_rad_s: Vec<f64>,
}

impl AxialRolling {
    pub(super) fn clear_torques(&mut self) {
        if self.has_torques || self.torques_nm.iter().any(|value| value.to_bits() != 0) {
            Arc::make_mut(&mut self.torques_nm).fill(0.0);
        }
        self.has_torques = false;
        self.torque_kicks_rad_s.clear();
    }

    pub(super) fn prepare_torque_kicks(&mut self, duration: f64) -> Result<(), String> {
        if !self.has_torques {
            return Ok(());
        }
        self.torque_kicks_rad_s.resize(self.torques_nm.len(), 0.0);
        for ((kick, &torque), &inverse_inertia) in self
            .torque_kicks_rad_s
            .iter_mut()
            .zip(self.torques_nm.iter())
            .zip(&self.inverse_inertia)
        {
            let impulse = torque * duration;
            // Apply inertia before torque when it brings an intermediate
            // overflow or underflow back into the represented rate range.
            *kick = if impulse.is_infinite()
                || (torque != 0.0 && impulse.abs() < f64::MIN_POSITIVE && inverse_inertia > 1.0)
            {
                torque * (duration * inverse_inertia)
            } else {
                impulse * inverse_inertia
            };
            if !kick.is_finite() {
                return Err(
                    "rod axial torque and substep produce a nonfinite angular rate increment"
                        .into(),
                );
            }
        }
        Ok(())
    }

    pub(super) fn begin_substep(&mut self, h: f64, damping: f64) {
        if self.has_torques {
            for ((displacement, state), &kick) in self
                .displacements
                .iter_mut()
                .zip(&mut self.states)
                .zip(&self.torque_kicks_rad_s)
            {
                state.velocity_rad_s *= damping;
                if kick != 0.0 {
                    state.velocity_rad_s += kick;
                }
                *displacement = state.velocity_rad_s * h;
            }
        } else {
            for (displacement, state) in self.displacements.iter_mut().zip(&mut self.states) {
                state.velocity_rad_s *= damping;
                *displacement = state.velocity_rad_s * h;
            }
        }
        self.mesh_jacobians.fill([None; 2]);
    }

    pub(super) fn finish_positions(&mut self, h: f64) {
        for (state, &displacement) in self.states.iter_mut().zip(&self.displacements) {
            state.angle_rad += displacement;
            if displacement != state.velocity_rad_s * h {
                state.velocity_rad_s = displacement / h;
            }
        }
    }

    pub(super) fn finish_midpoint_torque_kick(&mut self) {
        if self.has_torques {
            for (state, &kick) in self.states.iter_mut().zip(&self.torque_kicks_rad_s) {
                if kick != 0.0 {
                    state.velocity_rad_s += kick;
                }
            }
        }
    }

    pub(super) fn finite_states(&self) -> bool {
        self.states.iter().all(finite_state)
    }

    /// Apply the difference between two stored position-level corrections and
    /// return their world-frame axial couple about the centerline.
    pub(super) fn apply_mesh_spin(
        &mut self,
        old: SpinJacobian,
        old_lambda: Vec3,
        new: SpinJacobian,
        new_lambda: Vec3,
    ) -> Vec3 {
        let mut couple = Vec3::ZERO;
        // Each contact slot retains its incident edge indices as witnesses move.
        for (previous, next) in old.into_iter().zip(new) {
            let Some(term) = next.or(previous) else {
                continue;
            };
            let old_impulse = previous.map_or(0.0, |term| term.gradient.dot(old_lambda));
            let new_impulse = next.map_or(0.0, |term| term.gradient.dot(new_lambda));
            self.displacements[term.edge] +=
                (new_impulse - old_impulse) * self.inverse_inertia[term.edge];
            couple += next.map_or(Vec3::ZERO, |term| term.axis * new_impulse)
                - previous.map_or(Vec3::ZERO, |term| term.axis * old_impulse);
        }
        couple
    }
}

fn finite_state(state: &RodAxialRollingState) -> bool {
    state.angle_rad.is_finite() && state.velocity_rad_s.is_finite()
}

impl Rod {
    /// Enable inertial axial rotation with polar inertia `factor * mass * radius²`.
    /// Use `0.5` for a solid circular cross section. Re-enabling preserves the
    /// edge states and updates their inertia. Centerline pins allow axial spin.
    /// Frictional mesh contacts use position-level projection with this mode.
    pub fn enable_axial_rolling(&mut self, inertia_factor: f64) -> Result<(), String> {
        if !inertia_factor.is_finite() || inertia_factor <= 0.0 || self.material.radius_m == 0.0 {
            return Err("axial rolling needs a finite positive inertia factor and radius".into());
        }
        let inverse_inertia = (0..self.stretch.len())
            .map(|edge| {
                let left = self.inv_mass[edge].recip() * (1.0 - self.left_edge_share(edge));
                let right = self.inv_mass[edge + 1].recip() * self.left_edge_share(edge + 1);
                let inertia = (left + right)
                    * inertia_factor
                    * self.material.radius_m
                    * self.material.radius_m;
                let inverse = inertia.recip();
                if !inverse.is_finite() || inverse <= 0.0 {
                    return Err("rod axial inertia is outside the represented range".to_owned());
                }
                Ok(inverse)
            })
            .collect::<Result<Vec<_>, _>>()?;
        if let Some(rolling) = &mut self.axial_rolling {
            rolling.inertia_factor = inertia_factor;
            rolling.inverse_inertia = inverse_inertia;
        } else {
            let count = inverse_inertia.len();
            self.axial_rolling = Some(Box::new(AxialRolling {
                inertia_factor,
                states: vec![RodAxialRollingState::default(); count],
                inverse_inertia,
                displacements: vec![0.0; count],
                saved_states: vec![RodAxialRollingState::default(); count],
                mesh_jacobians: Vec::new(),
                torques_nm: vec![0.0; count].into(),
                has_torques: false,
                torque_kicks_rad_s: Vec::new(),
            }));
        }
        Ok(())
    }

    /// Axial rotation states in segment order, when enabled.
    pub fn axial_rolling(&self) -> Option<&[RodAxialRollingState]> {
        self.axial_rolling
            .as_ref()
            .map(|rolling| rolling.states.as_slice())
    }

    /// Set held external torques in N·m, positive along each start-to-end segment.
    /// Axial rolling must be enabled. An empty slice clears the row. Torques
    /// persist between steps and reset clears them.
    pub fn set_axial_torques_nm(&mut self, torques_nm: &[f64]) -> Result<(), String> {
        let rolling = self
            .axial_rolling
            .as_mut()
            .ok_or("rod axial rolling is disabled")?;
        if torques_nm.is_empty() {
            rolling.clear_torques();
        } else {
            if torques_nm.len() != rolling.torques_nm.len()
                || torques_nm.iter().any(|torque| !torque.is_finite())
            {
                return Err("rod axial torque needs one finite value per segment".into());
            }
            Arc::make_mut(&mut rolling.torques_nm).copy_from_slice(torques_nm);
            rolling.has_torques = torques_nm.iter().any(|&torque| torque != 0.0);
            if !rolling.has_torques {
                rolling.torque_kicks_rad_s.clear();
            }
        }
        Ok(())
    }

    /// The held external torques in segment order, when axial rolling is enabled.
    pub fn axial_torques_nm(&self) -> Option<&[f64]> {
        self.axial_rolling
            .as_ref()
            .map(|rolling| rolling.torques_nm.as_ref())
    }

    /// Replace every segment's axial state together.
    pub fn set_axial_rolling_states(
        &mut self,
        states: &[RodAxialRollingState],
    ) -> Result<(), String> {
        let rolling = self
            .axial_rolling
            .as_mut()
            .ok_or("rod axial rolling is disabled")?;
        if states.len() != rolling.states.len() || states.iter().any(|state| !finite_state(state)) {
            return Err("axial rolling needs one finite angle and angular rate per segment".into());
        }
        if let Some(torsion) = &mut self.elastic_torsion {
            torsion.observe_angles(states)?;
        }
        rolling.states.copy_from_slice(states);
        Ok(())
    }

    fn left_edge_share(&self, node: usize) -> f64 {
        if node == 0 {
            0.0
        } else if node == self.stretch.len() {
            1.0
        } else {
            let left = self.stretch[node - 1].length;
            let right = self.stretch[node].length;
            let scale = left.max(right);
            (left / scale) / (left / scale + right / scale)
        }
    }

    pub(super) fn spin_jacobian<const N: usize>(&self, contact: Contact<N>) -> SpinJacobian {
        let first = contact.vertices[0];
        let arm = -contact.normal * self.material.radius_m;
        let term = |edge: usize, share: f64| {
            let axis = (self.positions[edge + 1] - self.positions[edge])
                .normalized()
                .unwrap_or(self.stretch[edge].rest_direction);
            SpinTerm {
                edge,
                axis,
                gradient: axis.cross(arm) * share,
            }
        };
        if N == 2 {
            return [Some(term(first, 1.0)), None];
        }
        let left_share = self.left_edge_share(first);
        [
            (first > 0).then(|| term(first - 1, left_share)),
            (first < self.stretch.len()).then(|| term(first, 1.0 - left_share)),
        ]
    }

    pub(super) fn update_rolling_analytic_contacts(
        &mut self,
        colliders: &[Collider],
        h: f64,
        inv_h2: f64,
    ) -> usize {
        for (i, velocity) in self.velocities.iter_mut().enumerate() {
            *velocity = (self.positions[i] - self.previous[i]) / h;
        }
        if let Some(torsion) = &self.elastic_torsion {
            // Position reconstruction includes half of the midpoint impulse.
            // Add the rest before terminal contact velocity impulses.
            torsion.finish_centerline_velocities(&mut self.velocities, h);
        }
        self.pending_forces.fill(Vec3::ZERO);
        let resolve_touch = self.uses_torsion_midpoint();
        let mut active = 0;
        for vertex in 0..self.positions.len() {
            if self.weight(vertex) == 0.0 {
                continue;
            }
            for (index, collider) in colliders.iter().enumerate() {
                let slot = vertex * colliders.len() + index;
                let swept = self.swept_contacts[slot];
                let point_contact = |normal, gap| Contact {
                    vertices: [vertex],
                    weights: [1.0],
                    normal,
                    gap,
                };
                let mut touched = false;
                if swept.lambda > 0.0 {
                    touched |= self.rolling_analytic_response(
                        point_contact(swept.normal, 0.0),
                        swept.lambda,
                        h,
                        inv_h2,
                        collider.friction(),
                    );
                }
                let lambda = self.contact_lambdas[slot];
                if lambda > 0.0 || resolve_touch {
                    let (distance, normal) =
                        collider.signed_distance_and_normal(self.positions[vertex]);
                    touched |= self.rolling_analytic_response(
                        point_contact(normal, distance - self.material.radius_m),
                        lambda,
                        h,
                        inv_h2,
                        collider.friction(),
                    );
                }
                active += usize::from(touched);
            }
        }
        active
    }

    pub(super) fn rolling_analytic_response<const N: usize>(
        &mut self,
        contact: Contact<N>,
        lambda: f64,
        h: f64,
        inv_h2: f64,
        friction: f64,
    ) -> bool {
        if contact.gap > 1e-9 || (lambda <= 0.0 && !self.uses_torsion_midpoint()) {
            return false;
        }
        let centerline_weight = self.contact_weight(contact);
        if centerline_weight == 0.0 {
            return false;
        }
        let jacobian = self.spin_jacobian(contact);
        let centerline_velocity = contact
            .vertices
            .into_iter()
            .zip(contact.weights)
            .fold(Vec3::ZERO, |sum, (i, share)| {
                sum + self.velocities[i] * share
            });
        if lambda <= 0.0 && centerline_velocity.dot(contact.normal) >= 0.0 {
            return false;
        }
        let mut after_normal = centerline_velocity;
        let normal_force = contact_response(
            &mut after_normal,
            contact.normal,
            lambda,
            centerline_weight,
            h,
            inv_h2,
            ContactVelocity::hard(0.0),
        );
        let normal_delta = after_normal - centerline_velocity;
        let rolling = self
            .axial_rolling
            .as_mut()
            .expect("axial rolling is enabled");
        let relative_velocity = jacobian
            .into_iter()
            .flatten()
            .fold(after_normal, |sum, term| {
                sum + term.gradient * rolling.states[term.edge].velocity_rad_s
            });
        let friction_impulse = rolling_lambda(
            contact.normal,
            centerline_weight,
            rolling,
            jacobian,
            Vec3::ZERO,
            relative_velocity,
            friction * (normal_force.dot(contact.normal) * h),
        );
        for term in jacobian.into_iter().flatten() {
            rolling.states[term.edge].velocity_rad_s +=
                term.gradient.dot(friction_impulse) * rolling.inverse_inertia[term.edge];
        }
        let force = normal_force + friction_impulse / h;
        for (i, share) in contact.vertices.into_iter().zip(contact.weights) {
            let weight = self.weight(i) * share;
            self.velocities[i] +=
                normal_delta * (weight / centerline_weight) + friction_impulse * weight;
            self.pending_forces[i] += force * share;
        }
        true
    }
}

pub(super) fn spin_projection(jacobian: SpinJacobian, edge: usize, lambda: Vec3) -> f64 {
    jacobian
        .into_iter()
        .flatten()
        .find(|term| term.edge == edge)
        .map_or(0.0, |term| term.gradient.dot(lambda))
}

/// Solve the two-dimensional friction disk in the effective-mass metric.
pub(super) fn rolling_lambda(
    normal: Vec3,
    centerline_weight: f64,
    rolling: &AxialRolling,
    jacobian: SpinJacobian,
    carried: Vec3,
    slip: Vec3,
    cap: f64,
) -> Vec3 {
    if cap <= 0.0 {
        return Vec3::ZERO;
    }
    let x = perpendicular(normal);
    let y = normal.cross(x);
    let mut gradients = [[0.0; 2]; 2];
    for (destination, term) in gradients.iter_mut().zip(jacobian) {
        if let Some(term) = term {
            let gradient = term.gradient * rolling.inverse_inertia[term.edge].sqrt();
            *destination = [x.dot(gradient), y.dot(gradient)];
        }
    }
    let [a, b] = gradients;
    let xx = a[0] * a[0] + b[0] * b[0];
    let yy = a[1] * a[1] + b[1] * b[1];
    let xy = a[0] * a[1] + b[0] * b[1];
    let (sin, cos) = (0.5 * (2.0 * xy).atan2(xx - yy)).sin_cos();
    let u = x * cos + y * sin;
    let v = y * cos - x * sin;
    let weight_u =
        centerline_weight + (a[0] * cos + a[1] * sin).powi(2) + (b[0] * cos + b[1] * sin).powi(2);
    let weight_v =
        centerline_weight + (a[1] * cos - a[0] * sin).powi(2) + (b[1] * cos - b[0] * sin).powi(2);
    let scale = weight_u.max(weight_v);
    let diagonal = [weight_u / scale, weight_v / scale];
    let rhs = [
        diagonal[0] * u.dot(carried) - u.dot(slip) / scale,
        diagonal[1] * v.dot(carried) - v.dot(slip) / scale,
    ];
    let [lambda_u, lambda_v] = project_disk(diagonal, rhs, cap);
    u * lambda_u + v * lambda_v
}

fn project_disk(diagonal: [f64; 2], rhs: [f64; 2], cap: f64) -> [f64; 2] {
    let [a, b] = diagonal;
    let [x, y] = rhs;
    let unconstrained = [x / a, y / b];
    if unconstrained[0].hypot(unconstrained[1]) <= cap {
        return unconstrained;
    }
    if y == 0.0 {
        return [cap.copysign(x), 0.0];
    }
    if x == 0.0 {
        return [0.0, cap.copysign(y)];
    }
    // In the sliding case, solve for the disk's Lagrange multiplier. The
    // candidate norm is bounded above by the demand norm divided by that multiplier.
    let mut high = x.hypot(y) / cap;
    if !high.is_finite() {
        let direction = Vec3::new(x, y, 0.0)
            .normalized()
            .unwrap_or(Vec3::new(x, y, 0.0));
        return [direction.x * cap, direction.y * cap];
    }
    let mut low = 0.0;
    for _ in 0..40 {
        let mid = 0.5 * low + 0.5 * high;
        if (x / (a + mid)).hypot(y / (b + mid)) > cap {
            low = mid;
        } else {
            high = mid;
        }
    }
    [x / (a + high), y / (b + high)]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coupling::{
        CouplingOptions, CouplingOutcome, MeshHinge, RodHingeScene,
        step_rod_hinges_with_prediction, step_rod_hinges_with_status,
    };
    use crate::hinge::{HingeParameters, HingeState};
    use crate::rod::RodMaterial;
    use crate::{MeshCollider, StepConfig, TriangleMesh};
    use std::sync::Arc;

    const RADIUS: f64 = 0.01;

    fn config() -> StepConfig {
        StepConfig {
            dt: 0.0005,
            substeps: 1,
            iterations: 16,
            gravity: Vec3::new(0.0, 0.0, -9.81),
            damping: 0.0,
        }
    }

    fn specimen(nodes: usize) -> Rod {
        Rod::straight(
            Vec3::new(0.20, -0.10, RADIUS),
            Vec3::new(0.20, 0.10, RADIUS),
            nodes,
            10.0,
            RodMaterial {
                axial_stiffness_n: 850.0,
                bending_stiffness_nm2: 0.0019,
                radius_m: RADIUS,
            },
        )
        .unwrap()
    }

    fn plate(half_width: f64, friction: f64) -> MeshCollider {
        let vertices = vec![
            Vec3::new(-1.0, -half_width, 0.0),
            Vec3::new(1.0, -half_width, 0.0),
            Vec3::new(1.0, half_width, 0.0),
            Vec3::new(-1.0, half_width, 0.0),
        ];
        let geometry = TriangleMesh::new(vertices, vec![[0, 1, 2], [0, 2, 3]]).unwrap();
        MeshCollider::new(Arc::new(geometry), Vec3::ZERO, friction).unwrap()
    }

    #[test]
    fn axial_state_is_independent_unwrapped_and_transactional() {
        let mut rod = specimen(3);
        assert!(rod.axial_rolling().is_none());
        rod.enable_axial_rolling(0.5).unwrap();
        let incoming = [
            RodAxialRollingState {
                angle_rad: 9.0,
                velocity_rad_s: 0.7,
            },
            RodAxialRollingState {
                angle_rad: -8.0,
                velocity_rad_s: -3.0,
            },
        ];
        rod.set_axial_rolling_states(&incoming).unwrap();
        assert!(rod.enable_axial_rolling(f64::INFINITY).is_err());
        assert!(rod.set_axial_rolling_states(&incoming[..1]).is_err());
        rod.enable_axial_rolling(0.7).unwrap();
        assert_eq!(rod.axial_rolling().unwrap(), &incoming);
        let free = StepConfig {
            gravity: Vec3::ZERO,
            substeps: 2,
            ..config()
        };
        rod.step(free, &[]).unwrap();
        let observed = rod.axial_rolling().unwrap();
        for (result, old) in observed.iter().zip(incoming) {
            assert!(
                (result.angle_rad - (old.angle_rad + old.velocity_rad_s * free.dt)).abs() < 1e-14
            );
            assert_eq!(result.velocity_rad_s, old.velocity_rad_s);
        }
        let excessive = [
            RodAxialRollingState {
                velocity_rad_s: f64::MAX,
                ..incoming[0]
            },
            incoming[1],
        ];
        rod.set_axial_rolling_states(&excessive).unwrap();
        let positions = rod.positions().to_vec();
        assert!(rod.step(StepConfig { dt: 3.0, ..free }, &[]).is_err());
        assert_eq!(rod.axial_rolling().unwrap(), &excessive);
        assert_eq!(rod.positions(), &positions);
        let mut restored = rod.clone();
        restored.reset();
        assert_eq!(
            restored.axial_rolling().unwrap(),
            &[RodAxialRollingState::default(); 2]
        );
        assert_eq!(rod.axial_rolling().unwrap(), &excessive);
    }

    #[test]
    fn held_axial_torques_are_atomic_and_follow_the_undamped_and_damped_spin_maps() {
        let mut rod = specimen(3);
        assert_eq!(rod.axial_torques_nm(), None);
        assert!(rod.set_axial_torques_nm(&[]).is_err());
        rod.enable_axial_rolling(0.5).unwrap();
        assert_eq!(rod.axial_torques_nm(), Some(&[0.0, 0.0][..]));
        let torques = [0.011, -0.007];
        rod.set_axial_torques_nm(&torques).unwrap();
        assert!(rod.set_axial_torques_nm(&[0.0]).is_err());
        assert!(rod.set_axial_torques_nm(&[5.0, f64::NAN]).is_err());
        rod.enable_axial_rolling(0.7).unwrap();
        assert_eq!(rod.axial_torques_nm(), Some(&torques[..]));
        let initial = [
            RodAxialRollingState {
                angle_rad: -0.4,
                velocity_rad_s: 0.2,
            },
            RodAxialRollingState {
                angle_rad: 0.1,
                velocity_rad_s: -0.4,
            },
        ];
        rod.set_axial_rolling_states(&initial).unwrap();
        let inertia = &rod.axial_rolling.as_ref().unwrap().inverse_inertia;
        for damping in [0.0, 3.0] {
            let mut actual = rod.clone();
            let mut expected = initial;
            let cfg = StepConfig {
                dt: 0.012,
                substeps: 4,
                gravity: Vec3::ZERO,
                damping,
                ..config()
            };
            let h = cfg.dt / cfg.substeps as f64;
            for _ in 0..20 {
                for _ in 0..cfg.substeps {
                    for (i, spin) in expected.iter_mut().enumerate() {
                        spin.velocity_rad_s = spin.velocity_rad_s * (-damping * h).exp()
                            + h * torques[i] * inertia[i];
                        spin.angle_rad += h * spin.velocity_rad_s;
                    }
                }
                actual.step(cfg, &[]).unwrap();
                assert_eq!(actual.axial_rolling().unwrap(), &expected);
            }
            assert_eq!(actual.axial_torques_nm(), Some(&torques[..]));
            actual.reset();
            assert_eq!(actual.axial_torques_nm(), Some(&[0.0, 0.0][..]));
        }
        rod.set_axial_torques_nm(&[]).unwrap();
        assert_eq!(rod.axial_torques_nm(), Some(&[0.0, 0.0][..]));
    }

    #[test]
    fn zero_torques_replay_the_unactuated_path_with_either_torsion_integrator() {
        let cfg = StepConfig {
            gravity: Vec3::ZERO,
            ..config()
        };
        for midpoint in [false, true] {
            let mut baseline = specimen(3);
            baseline.enable_axial_rolling(0.5).unwrap();
            baseline.enable_elastic_torsion(0.02).unwrap();
            baseline.set_elastic_torsion_midpoint(midpoint).unwrap();
            let spins = [
                RodAxialRollingState {
                    angle_rad: -0.0,
                    velocity_rad_s: -0.0,
                },
                RodAxialRollingState {
                    angle_rad: 0.5,
                    velocity_rad_s: -0.0,
                },
            ];
            baseline.set_axial_rolling_states(&spins).unwrap();
            let mut driven = baseline.clone();
            driven.set_axial_torques_nm(&[0.01, -0.02]).unwrap();
            driven.set_axial_torques_nm(&[-0.0, 0.0]).unwrap();
            for _ in 0..10 {
                assert_eq!(baseline.step(cfg, &[]), driven.step(cfg, &[]));
                assert_eq!(baseline.positions(), driven.positions());
                assert_eq!(baseline.velocities(), driven.velocities());
                for (expected, actual) in baseline
                    .axial_rolling()
                    .unwrap()
                    .iter()
                    .zip(driven.axial_rolling().unwrap())
                {
                    assert_eq!(expected.angle_rad.to_bits(), actual.angle_rad.to_bits());
                    assert_eq!(
                        expected.velocity_rad_s.to_bits(),
                        actual.velocity_rad_s.to_bits()
                    );
                }
            }
        }
    }

    #[test]
    fn forced_midpoint_tracks_exact_twist_and_external_work() {
        let mut rod = specimen(3);
        rod.enable_axial_rolling(0.5).unwrap();
        let rigidity = 0.018;
        rod.enable_elastic_torsion(rigidity).unwrap();
        rod.set_elastic_torsion_midpoint(true).unwrap();
        for i in 0..rod.positions().len() {
            rod.set_anchor(i, Some(rod.positions()[i])).unwrap();
        }
        let mut expected = [
            RodAxialRollingState {
                angle_rad: -0.4,
                velocity_rad_s: 0.2,
            },
            RodAxialRollingState {
                angle_rad: 0.1,
                velocity_rad_s: -0.4,
            },
        ];
        rod.set_axial_rolling_states(&expected).unwrap();
        let inv = rod.axial_rolling.as_ref().unwrap().inverse_inertia.clone();
        let stiffness = rigidity / 0.1;
        let cfg = StepConfig {
            gravity: Vec3::ZERO,
            ..config()
        };
        let h = cfg.dt;
        let c = 0.25 * h * h * stiffness * (inv[0] + inv[1]);
        let energy = |spins: &[RodAxialRollingState]| {
            0.5 * stiffness * (spins[1].angle_rad - spins[0].angle_rad).powi(2)
                + 0.5 * spins[0].velocity_rad_s.powi(2) / inv[0]
                + 0.5 * spins[1].velocity_rad_s.powi(2) / inv[1]
        };
        let initial_energy = energy(&expected);
        let mut previous = expected;
        let mut work = 0.0;
        let mut positive_work = false;
        let mut negative_work = false;
        let mut momentum =
            previous[0].velocity_rad_s / inv[0] + previous[1].velocity_rad_s / inv[1];
        for torques in [[0.022, -0.015], [-0.031, 0.015], [0.0, 0.0]] {
            rod.set_axial_torques_nm(&torques).unwrap();
            for _ in 0..160 {
                let start = expected[1].angle_rad - expected[0].angle_rad;
                let v_start = expected[1].velocity_rad_s - expected[0].velocity_rad_s;
                let forcing = torques[1] * inv[1] - torques[0] * inv[0];
                let end = ((1.0 - c) * start + h * (v_start + 0.5 * h * forcing)) / (1.0 + c);
                let spring_torque = 0.5 * stiffness * (start + end);
                for (i, state) in expected.iter_mut().enumerate() {
                    let elastic = if i == 0 {
                        spring_torque
                    } else {
                        -spring_torque
                    };
                    let dw = h * (torques[i] + elastic) * inv[i];
                    state.angle_rad += h * (state.velocity_rad_s + 0.5 * dw);
                    state.velocity_rad_s += dw;
                }
                rod.step(cfg, &[]).unwrap();
                let spins = rod.axial_rolling().unwrap();
                let prior_work = work;
                for (i, (&actual, target)) in spins.iter().zip(expected).enumerate() {
                    assert!((actual.angle_rad - target.angle_rad).abs() < 2e-13);
                    assert!((actual.velocity_rad_s - target.velocity_rad_s).abs() < 2e-11);
                    work += torques[i] * (actual.angle_rad - previous[i].angle_rad);
                    previous[i] = actual;
                }
                momentum += h * (torques[0] + torques[1]);
                let actual_momentum =
                    spins[0].velocity_rad_s / inv[0] + spins[1].velocity_rad_s / inv[1];
                assert!((actual_momentum - momentum).abs() < 2e-16);
                assert!((energy(spins) - initial_energy - work).abs() < 2e-14);
                positive_work |= work - prior_work > 1e-7;
                negative_work |= work - prior_work < -1e-7;
            }
        }
        assert!(positive_work && negative_work);
    }

    #[test]
    fn torque_overflow_keeps_commands_spins_and_observed_reactions() {
        let mut rod = specimen(2);
        rod.enable_axial_rolling(0.5).unwrap();
        let mesh = plate(1.0, 0.0);
        rod.step_with_meshes(config(), &[], &[mesh]).unwrap();
        let reactions = rod.mesh_reactions().to_vec();
        let poses = rod.positions().to_vec();
        let spins = rod.axial_rolling().unwrap().to_vec();
        let inv = rod.axial_rolling.as_ref().unwrap().inverse_inertia[0];
        let cfg = StepConfig {
            dt: 0.375,
            substeps: 3,
            gravity: Vec3::ZERO,
            ..config()
        };
        let h = cfg.dt / cfg.substeps as f64;
        // The finite rate kick fits twice, but the third substep addition overflows.
        let command = (0.45 * f64::MAX / inv) / h;
        for (torque, error) in [
            (f64::MAX, "nonfinite angular rate increment"),
            (command, "nonfinite rod axial rolling state"),
        ] {
            rod.set_axial_torques_nm(&[torque]).unwrap();
            assert!(rod.step(cfg, &[]).unwrap_err().contains(error));
            assert_eq!(rod.axial_torques_nm(), Some(&[torque][..]));
            assert_eq!(rod.axial_rolling().unwrap(), &spins);
            assert_eq!(rod.positions(), &poses);
            assert_eq!(rod.mesh_reactions(), &reactions);
        }
    }

    #[test]
    fn large_torque_and_inertia_advance_when_the_angular_rate_remains_representable() {
        let mut rod = specimen(2);
        rod.enable_axial_rolling(1e8).unwrap();
        let torque = 0.75 * f64::MAX;
        rod.set_axial_torques_nm(&[torque]).unwrap();
        let cfg = StepConfig {
            dt: 2.0,
            gravity: Vec3::ZERO,
            ..config()
        };
        assert!((cfg.dt * torque).is_infinite());
        let inv = rod.axial_rolling.as_ref().unwrap().inverse_inertia[0];
        let expected_rate = torque * (cfg.dt * inv);
        rod.step(cfg, &[]).unwrap();
        let spin = rod.axial_rolling().unwrap()[0];
        assert_eq!(spin.velocity_rad_s, expected_rate);
        assert_eq!(spin.angle_rad, expected_rate * cfg.dt);
    }

    #[test]
    fn driven_spin_rolls_both_ways_and_transmits_measurable_mesh_reaction() {
        let mut rod = specimen(2);
        rod.enable_axial_rolling(0.5).unwrap();
        let inertia = 0.5 * 2.0 * RADIUS * RADIUS;
        let mesh = plate(1.0, 0.8);
        let cfg = config();
        for torque in [0.02, -0.02] {
            rod.reset();
            rod.set_axial_torques_nm(&[torque]).unwrap();
            let expected_acceleration = torque * RADIUS / (inertia + 2.0 * RADIUS * RADIUS);
            for frame in 1..=100 {
                let before = rod.axial_rolling().unwrap()[0].velocity_rad_s;
                rod.step_with_meshes(cfg, &[], std::slice::from_ref(&mesh))
                    .unwrap();
                let omega = rod.axial_rolling().unwrap()[0].velocity_rad_s;
                let speed = (rod.velocities()[0].x + rod.velocities()[1].x) * 0.5;
                let reaction = rod.mesh_reactions()[0];
                assert!((speed - expected_acceleration * cfg.dt * f64::from(frame)).abs() < 1e-8);
                assert!((speed - omega * RADIUS).abs() < 1e-8);
                assert!((reaction.force_n.x + 2.0 * expected_acceleration).abs() < 1e-8);
                let reported_spin_torque = torque + RADIUS * reaction.force_n.x;
                assert!((inertia * (omega - before) / cfg.dt - reported_spin_torque).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn held_actuator_replays_through_strict_cold_and_predicted_hinge_trials() {
        let mut source = specimen(2);
        source.enable_axial_rolling(0.5).unwrap();
        let command = [0.01];
        source.set_axial_torques_nm(&command).unwrap();
        let mesh = [plate(1.0, 0.0)];
        let hinges = [MeshHinge {
            mesh_index: 0,
            pivot: Vec3::ZERO,
            axis: Vec3::Y,
            reference_angle_rad: 0.0,
            parameters: HingeParameters {
                inertia_kg_m2: 0.4,
                stiffness_nm_per_rad: 0.5,
                damping_nm_s_per_rad: 0.05,
                rest_angle_rad: 0.0,
                lower_rad: -0.3,
                upper_rad: 0.3,
            },
        }];
        let scene = RodHingeScene {
            colliders: &[],
            meshes: &mesh,
            hinges: &hinges,
            external_torques_nm: &[0.0],
        };
        let strict = CouplingOptions {
            tolerance_rad: 1e-9,
            ..CouplingOptions::default()
        };
        let config = config();
        let mut cold = source.clone();
        let home = [HingeState::default()];
        let mut cold_state = home;
        let rejected = step_rod_hinges_with_status(
            &mut cold,
            &mut cold_state,
            config,
            scene,
            CouplingOptions {
                max_trials: 1,
                ..strict
            },
        )
        .unwrap();
        assert!(matches!(rejected, CouplingOutcome::Rejected(_)));
        assert_eq!(cold.axial_rolling(), source.axial_rolling());
        assert_eq!(cold.axial_torques_nm(), Some(&command[..]));
        assert_eq!(cold_state, home);

        let result =
            step_rod_hinges_with_status(&mut cold, &mut cold_state, config, scene, strict).unwrap();
        let CouplingOutcome::Advanced(report) = result else {
            panic!("cold solve did not converge: {result:?}");
        };
        assert!(report.trials > 1);
        let mut predicted = source;
        let mut predicted_state = home;
        let warm = step_rod_hinges_with_prediction(
            &mut predicted,
            &mut predicted_state,
            config,
            scene,
            strict,
            &report.contact_torques_nm,
        )
        .unwrap();
        assert!(warm.prediction_attempted);
        assert!(warm.prediction_accepted);
        assert!(matches!(warm.outcome, CouplingOutcome::Advanced(_)));
        let expected = command[0] * config.dt / (RADIUS * RADIUS);
        for rod in [&cold, &predicted] {
            assert_eq!(rod.axial_torques_nm(), Some(&command[..]));
            let spin = rod.axial_rolling().unwrap()[0];
            assert!((spin.velocity_rad_s - expected).abs() < 1e-12);
            assert!((spin.angle_rad - expected * config.dt).abs() < 1e-15);
        }
    }

    #[test]
    fn both_plane_paths_roll_and_mesh_reports_the_surface_moment() {
        let mut config = config();
        config.gravity.x = 2.0;
        let sine = config.gravity.x;
        let expected_acceleration = sine / 1.5;
        let steps = 400;
        let expected_speed = expected_acceleration * config.dt * f64::from(steps);
        let analytic = Collider::plane(Vec3::Z, 0.0, 0.8).unwrap();
        let mesh = plate(1.0, 0.8);
        for mesh_contact in [false, true] {
            let mut rod = specimen(2);
            rod.enable_axial_rolling(0.5).unwrap();
            let (colliders, meshes) = if mesh_contact {
                (&[][..], std::slice::from_ref(&mesh))
            } else {
                (std::slice::from_ref(&analytic), &[][..])
            };
            let mut rate_before = 0.0;
            for _ in 0..steps {
                rate_before = rod.axial_rolling().unwrap()[0].velocity_rad_s;
                rod.step_with_meshes(config, colliders, meshes).unwrap();
            }
            let spin = rod.axial_rolling().unwrap()[0].velocity_rad_s;
            let speed = (rod.velocities()[0].x + rod.velocities()[1].x) * 0.5;
            assert!(
                (speed - expected_speed).abs() < 0.002,
                "{mesh_contact}: {speed}"
            );
            assert!(
                (speed - RADIUS * spin).abs() < 0.002,
                "{mesh_contact}: {speed}, {spin}"
            );
            if mesh_contact {
                let reaction = rod.mesh_reactions()[0];
                let mass = 2.0;
                let inertia = 0.5 * mass * RADIUS * RADIUS;
                let from_spin = inertia * (spin - rate_before) / config.dt;
                assert!(
                    (from_spin - RADIUS * reaction.force_n.x).abs() < 1e-8,
                    "{reaction:?}"
                );
                // The axial couple moves the tangential force from the centerline down to z=0.
                let midpoint_x = (rod.positions()[0].x + rod.positions()[1].x) * 0.5;
                assert!(
                    (reaction.torque_nm.y + midpoint_x * reaction.force_n.z).abs() < 1e-5,
                    "{reaction:?}"
                );
            }
        }
    }

    #[test]
    fn moving_mesh_friction_uses_the_surface_witness() {
        let mut rod = specimen(2);
        rod.enable_axial_rolling(0.5).unwrap();
        let surface_speed = 0.12;
        let mesh = plate(1.0, 0.8)
            .with_velocity(Vec3::X * surface_speed, Vec3::ZERO)
            .unwrap();
        for _ in 0..240 {
            rod.step_with_meshes(config(), &[], std::slice::from_ref(&mesh))
                .unwrap();
        }
        let motion = rod.velocities()[0].x;
        let spin = rod.axial_rolling().unwrap()[0].velocity_rad_s;
        assert!((motion - surface_speed / 3.0).abs() < 2e-5, "{motion}");
        assert!(
            (motion - RADIUS * spin - surface_speed).abs() < 2e-5,
            "{motion}, {spin}"
        );

        rod.reset();
        let rotating = plate(1.0, 0.8)
            .with_velocity(Vec3::ZERO, Vec3::Y * 0.6)
            .unwrap();
        rod.step_with_meshes(config(), &[], &[rotating]).unwrap();
        // At z=0 the prescribed rotation has no X velocity. The rod center z=RADIUS does.
        assert!(
            rod.velocities()
                .iter()
                .all(|velocity| velocity.x.abs() < 1e-9)
        );
        assert!(rod.axial_rolling().unwrap()[0].velocity_rad_s.abs() < 1e-9);
    }

    #[test]
    fn an_interior_mesh_witness_rolls_and_retires_its_correction() {
        let mut rod = specimen(2);
        rod.enable_axial_rolling(0.5).unwrap();
        let mut config = config();
        config.gravity.x = 2.0;
        config.iterations = 1;
        let stats = rod
            .step_with_meshes(config, &[], &[plate(0.012, 0.6)])
            .unwrap();
        assert_eq!(stats.active_contacts, 1);
        assert!(rod.axial_rolling().unwrap()[0].velocity_rad_s > 0.0);

        let term = SpinTerm {
            edge: 0,
            axis: Vec3::Y,
            gradient: -Vec3::X * RADIUS,
        };
        let jacobian = [Some(term), None];
        let released = [None; 2];
        let rolling = rod.axial_rolling.as_mut().unwrap();
        rolling.begin_substep(config.dt, 1.0);
        let old = rolling.displacements[0];
        let tangent = -Vec3::X * 1e-4;
        let advanced = rolling.apply_mesh_spin(released, Vec3::ZERO, jacobian, tangent);
        assert!(rolling.displacements[0] > old);
        let undo = rolling.apply_mesh_spin(jacobian, tangent, released, Vec3::ZERO);
        assert_eq!(advanced, -undo);
        assert!((rolling.displacements[0] - old).abs() < 1e-16);
    }

    #[test]
    fn sphere_can_roll_the_interior_of_a_segment() {
        let mut rod = Rod::straight(
            Vec3::new(0.0, -0.10, 0.20 + RADIUS),
            Vec3::new(0.0, 0.10, 0.20 + RADIUS),
            2,
            10.0,
            specimen(2).material,
        )
        .unwrap();
        rod.enable_axial_rolling(0.5).unwrap();
        let mut config = config();
        config.gravity.x = 2.0;
        let sphere = Collider::sphere(Vec3::ZERO, 0.2, 0.8).unwrap();
        let stats = rod.step(config, &[sphere]).unwrap();
        assert_eq!(stats.active_contacts, 1);
        let spin = rod.axial_rolling().unwrap()[0].velocity_rad_s;
        let speed = (rod.velocities()[0].x + rod.velocities()[1].x) * 0.5;
        assert!(spin > 0.0);
        assert!((speed - RADIUS * spin).abs() < 1e-8, "{speed}, {spin}");
    }

    #[test]
    fn sliding_multiplier_satisfies_the_anisotropic_coulomb_optimum() {
        let diagonal = [1.0, 0.3];
        let rhs = [3.0, 2.0];
        let radius = 0.4;
        let [x, y] = project_disk(diagonal, rhs, radius);
        assert!((x.hypot(y) - radius).abs() < 1e-11);
        // On the disk the remaining impulse demand is parallel to the multiplier.
        assert!((x * (rhs[1] - diagonal[1] * y) - y * (rhs[0] - diagonal[0] * x)).abs() < 1e-12);
    }
}
