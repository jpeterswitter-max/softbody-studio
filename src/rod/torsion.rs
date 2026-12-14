//! Discrete elastic torsion with time-parallel-transported edge frames.

use super::rolling::AxialRolling;
use super::{Rod, RodAxialRollingState, perpendicular};
use crate::Vec3;
use std::f64::consts::{PI, TAU};

const HALF_BAND: usize = 2;
const MIN_TRANSPORT_DENOMINATOR: f64 = 1e-10;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Frame {
    tangent: Vec3,
    director: Vec3,
}

impl Frame {
    fn transport(self, tangent: Vec3) -> Result<Self, String> {
        if tangent == self.tangent {
            return Ok(self);
        }
        let denominator = transport_denominator(self.tangent, tangent)?;
        let axis = self.tangent.cross(tangent);
        let first = axis.cross(self.director);
        let transported = self.director + first + axis.cross(first) / denominator;
        let director = (transported - tangent * tangent.dot(transported))
            .normalized()
            .ok_or("nonfinite rod torsion reference director")?;
        Ok(Self { tangent, director })
    }
}

fn transport_denominator(left: Vec3, right: Vec3) -> Result<f64, String> {
    let value = 1.0 + left.dot(right);
    if value > MIN_TRANSPORT_DENOMINATOR {
        Ok(value)
    } else {
        Err("rod torsion transport requires directions away from antiparallel".into())
    }
}

fn edge_tangent(vertices: &[Vec3]) -> Result<Vec3, String> {
    (vertices[1] - vertices[0])
        .normalized()
        .ok_or_else(|| "rod torsion requires finite nonzero current edge lengths".to_owned())
}

fn bishop_frames(points: &[Vec3]) -> Result<Vec<Frame>, String> {
    let mut edges = points.windows(2);
    let first = edge_tangent(edges.next().expect("rod has an edge"))?;
    let mut frames = Vec::with_capacity(points.len() - 1);
    let mut frame = Frame {
        tangent: first,
        director: perpendicular(first),
    };
    frames.push(frame);
    for edge in edges {
        frame = frame.transport(edge_tangent(edge)?)?;
        frames.push(frame);
    }
    Ok(frames)
}

fn reference_twist(left: Frame, right: Frame) -> Result<f64, String> {
    let u = left.transport(right.tangent)?.director;
    Ok(right
        .tangent
        .dot(u.cross(right.director))
        .atan2(u.dot(right.director)))
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct ReferenceTwist {
    angle: f64,
    unwrapped: f64,
}

impl ReferenceTwist {
    fn update(&mut self, angle: f64) {
        let mut delta = angle - self.angle;
        if delta > PI {
            delta -= TAU;
        } else if delta < -PI {
            delta += TAU;
        }
        self.unwrapped += delta;
        self.angle = angle;
    }
}

#[derive(Clone, Debug, PartialEq)]
struct FrameHistory {
    frames: Vec<Frame>,
    reference_twists: Vec<ReferenceTwist>,
    strains: Vec<f64>,
}

impl FrameHistory {
    fn at_rest(frames: &[Frame]) -> Self {
        let joints = frames.len() - 1;
        Self {
            frames: frames.to_vec(),
            reference_twists: vec![ReferenceTwist::default(); joints],
            strains: vec![0.0; joints],
        }
    }

    fn restore(&mut self, source: &Self) {
        self.frames.copy_from_slice(&source.frames);
        self.reference_twists
            .copy_from_slice(&source.reference_twists);
        self.strains.copy_from_slice(&source.strains);
    }

    fn reset(&mut self, rest_frames: &[Frame]) {
        self.frames.copy_from_slice(rest_frames);
        self.reference_twists.fill(ReferenceTwist::default());
        self.strains.fill(0.0);
    }

    fn transport(&mut self, positions: &[Vec3]) -> Result<(), String> {
        if self.reference_twists.is_empty() {
            return Ok(());
        }
        for (frame, points) in self.frames.iter_mut().zip(positions.windows(2)) {
            *frame = frame.transport(edge_tangent(points)?)?;
        }
        for (twist, frames) in self.reference_twists.iter_mut().zip(self.frames.windows(2)) {
            twist.update(reference_twist(frames[0], frames[1])?);
        }
        Ok(())
    }

    fn observe(&mut self, states: &[RodAxialRollingState]) -> Result<(), String> {
        let strains = self
            .reference_twists
            .iter()
            .zip(states.windows(2))
            .map(|(twist, pair)| (pair[1].angle_rad - pair[0].angle_rad) + twist.unwrapped);
        if strains.clone().any(|value| !value.is_finite()) {
            return Err("nonfinite elastic rod torsion angle".into());
        }
        for (stored, angle) in self.strains.iter_mut().zip(strains) {
            *stored = angle;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct TorsionRow {
    gradients: [Vec3; 3],
    lambda: f64,
    alpha: f64,
    rhs: f64,
    factor: [f64; HALF_BAND + 1],
    increment: f64,
}

fn twist_gradient(points: &[Vec3], left: Frame, right: Frame) -> Result<[Vec3; 3], String> {
    let denominator = transport_denominator(left.tangent, right.tangent)?;
    let binormal = left.tangent.cross(right.tangent) / denominator;
    let first = -binormal / (points[1] - points[0]).length();
    let last = binormal / (points[2] - points[1]).length();
    let gradients = [first, -first - last, last];
    if gradients.iter().any(|value| !value.is_finite()) {
        return Err("nonfinite rod torsion geometric gradient".into());
    }
    Ok(gradients)
}

#[derive(Clone, Debug)]
pub(super) struct ElasticTorsion {
    pub(super) rigidity_nm2: f64,
    compliance: Vec<f64>,
    rest_frames: Vec<Frame>,
    history: FrameHistory,
    saved_history: FrameHistory,
    rows: Vec<TorsionRow>,
    midpoint: Option<MidpointTorsion>,
}

#[derive(Clone, Debug)]
struct MidpointTorsion {
    start_strains: Vec<f64>,
    position_corrections: Vec<Vec3>,
    spin_corrections: Vec<f64>,
}

impl Rod {
    /// Enable elastic twist on an axially rolling rod with finite positive `GJ` in N·m².
    /// A zero value disables torsion. First activation uses a stress-free rest
    /// Bishop frame and preserves the current edge angles and angular rates.
    pub fn enable_elastic_torsion(&mut self, torsional_rigidity_nm2: f64) -> Result<(), String> {
        if torsional_rigidity_nm2 == 0.0 {
            self.elastic_torsion = None;
            return Ok(());
        }
        if !torsional_rigidity_nm2.is_finite() || torsional_rigidity_nm2 < 0.0 {
            return Err("rod torsional rigidity must be finite and nonnegative".into());
        }
        let rolling = self
            .axial_rolling
            .as_ref()
            .ok_or("elastic rod torsion requires axial rolling")?;
        let compliance = self
            .stretch
            .windows(2)
            .map(|edges| {
                let dual = 0.5 * edges[0].length + 0.5 * edges[1].length;
                let value = dual / torsional_rigidity_nm2;
                if !value.is_finite() {
                    return Err(
                        "rod torsion compliance is outside the represented range".to_owned()
                    );
                }
                Ok(value)
            })
            .collect::<Result<Vec<_>, _>>()?;
        if let Some(torsion) = &mut self.elastic_torsion {
            torsion.rigidity_nm2 = torsional_rigidity_nm2;
            torsion.compliance = compliance;
        } else {
            let rest_frames = bishop_frames(&self.rest_positions)?;
            let mut history = FrameHistory::at_rest(&rest_frames);
            history.transport(&self.positions)?;
            history.observe(&rolling.states)?;
            self.elastic_torsion = Some(Box::new(ElasticTorsion {
                rigidity_nm2: torsional_rigidity_nm2,
                rows: vec![TorsionRow::default(); compliance.len()],
                compliance,
                rest_frames,
                saved_history: history.clone(),
                history,
                midpoint: None,
            }));
        }
        Ok(())
    }

    /// The unwrapped elastic twist angles in radians, in interior vertex order.
    pub fn elastic_torsion_strains(&self) -> Option<&[f64]> {
        self.elastic_torsion
            .as_ref()
            .map(|torsion| torsion.history.strains.as_slice())
    }

    /// Select endpoint-averaged elastic torsion on a torsion-enabled rod.
    /// The default is backward Euler. The new scheme is implicit midpoint for
    /// straight fixed centerlines. For curved rods, the twist gradient is
    /// evaluated at the projected endpoint, so nonlinear energy need not be
    /// conserved. The selection survives reset and changes to positive rigidity.
    pub fn set_elastic_torsion_midpoint(&mut self, enabled: bool) -> Result<(), String> {
        let torsion = self
            .elastic_torsion
            .as_mut()
            .ok_or("elastic rod torsion is disabled")?;
        if enabled && torsion.midpoint.is_none() {
            torsion.midpoint = Some(MidpointTorsion {
                start_strains: vec![0.0; torsion.rows.len()],
                position_corrections: vec![Vec3::ZERO; self.positions.len()],
                spin_corrections: vec![0.0; self.stretch.len()],
            });
        } else if !enabled {
            torsion.midpoint = None;
        }
        Ok(())
    }

    pub(super) fn uses_torsion_midpoint(&self) -> bool {
        self.elastic_torsion
            .as_ref()
            .is_some_and(|torsion| torsion.midpoint.is_some())
    }

    pub(super) fn project_elastic_torsion(&mut self, inv_h2: f64) -> Result<(), String> {
        if let Some(torsion) = &mut self.elastic_torsion {
            let rolling = self
                .axial_rolling
                .as_mut()
                .expect("elastic rod torsion requires axial rolling");
            let (anchors, inv_mass) = (&self.anchors, &self.inv_mass);
            torsion.project(&mut self.positions, rolling, inv_h2, |vertex| {
                if anchors[vertex].is_some() {
                    0.0
                } else {
                    inv_mass[vertex]
                }
            })?;
        }
        Ok(())
    }
}

impl ElasticTorsion {
    pub(super) fn observe_angles(&mut self, states: &[RodAxialRollingState]) -> Result<(), String> {
        self.history.observe(states)
    }

    pub(super) fn restart_trial(&mut self, source: &Self) {
        self.history.restore(&source.history);
    }

    pub(super) fn save_step(&mut self, inv_h2: f64) -> Result<(), String> {
        let scale = self.compliance_scale();
        if self
            .compliance
            .iter()
            .any(|value| !(value * inv_h2 * scale).is_finite())
        {
            return Err("rod torsion compliance is too large for the substep".into());
        }
        self.saved_history.restore(&self.history);
        Ok(())
    }

    pub(super) fn restore_step(&mut self) {
        self.history.restore(&self.saved_history);
    }

    pub(super) fn reset(&mut self, positions: &[Vec3], states: &[RodAxialRollingState]) {
        self.history.reset(&self.rest_frames);
        if self.finish_substep(positions, states).is_err() {
            // Reset is infallible. Some anchor targets can temporarily make the
            // current centerline ill-defined. The next step validates it again.
            self.history.reset(&self.rest_frames);
        }
    }

    pub(super) fn begin_substep(&mut self) {
        for row in &mut self.rows {
            row.lambda = 0.0;
        }
        if let Some(midpoint) = &mut self.midpoint {
            midpoint
                .start_strains
                .copy_from_slice(&self.history.strains);
            midpoint.position_corrections.fill(Vec3::ZERO);
            midpoint.spin_corrections.fill(0.0);
        }
    }

    fn compliance_scale(&self) -> f64 {
        if self.midpoint.is_some() { 4.0 } else { 1.0 }
    }

    pub(super) fn finish_spin_velocities(&self, rolling: &mut AxialRolling, h: f64) {
        if let Some(midpoint) = &self.midpoint {
            for (state, &correction) in rolling.states.iter_mut().zip(&midpoint.spin_corrections) {
                state.velocity_rad_s += correction / h;
            }
        }
    }

    pub(super) fn finish_centerline_velocities(&self, velocities: &mut [Vec3], h: f64) {
        if let Some(midpoint) = &self.midpoint {
            for (velocity, &correction) in velocities.iter_mut().zip(&midpoint.position_corrections)
            {
                *velocity += correction / h;
            }
        }
    }

    pub(super) fn finish_substep(
        &mut self,
        positions: &[Vec3],
        states: &[RodAxialRollingState],
    ) -> Result<(), String> {
        self.history.transport(positions)?;
        self.history.observe(states)
    }

    fn project(
        &mut self,
        positions: &mut [Vec3],
        rolling: &mut AxialRolling,
        inv_h2: f64,
        weight: impl Fn(usize) -> f64,
    ) -> Result<(), String> {
        self.history.transport(positions)?;
        let compliance_scale = self.compliance_scale();
        for (i, row) in self.rows.iter_mut().enumerate() {
            row.gradients = twist_gradient(
                &positions[i..i + 3],
                self.history.frames[i],
                self.history.frames[i + 1],
            )?;
            let mut angle = (rolling.states[i + 1].angle_rad - rolling.states[i].angle_rad)
                + (rolling.displacements[i + 1] - rolling.displacements[i])
                + self.history.reference_twists[i].unwrapped;
            // Midpoint strain is half the endpoint sum. With midpoint
            // kinematics this gives d_q = h² M⁻¹ Jᵀ F_mid / 2.
            if let Some(midpoint) = &self.midpoint {
                angle += midpoint.start_strains[i];
            }
            row.alpha = self.compliance[i] * inv_h2 * compliance_scale;
            row.rhs = -(angle + row.alpha * row.lambda);
        }

        // The rest-dual torsion constraints give a fixed-band XPBD system:
        // each row touches only three vertices and two edge spin coordinates.
        let count = self.rows.len();
        for i in 0..count {
            let first = i.saturating_sub(HALF_BAND);
            for j in first..=i {
                let mut value = 0.0;
                for vertex in i..j + 3 {
                    let inverse_mass = weight(vertex);
                    if inverse_mass > 0.0 {
                        let a = self.rows[i].gradients[vertex - i];
                        let b = self.rows[j].gradients[vertex - j];
                        value += inverse_mass * a.dot(b);
                    }
                }
                let lag = i - j;
                if lag == 0 {
                    value += rolling.inverse_inertia[i] + rolling.inverse_inertia[i + 1];
                } else if lag == 1 {
                    value -= rolling.inverse_inertia[i];
                }
                for k in first..j {
                    value -= self.rows[i].factor[i - k] * self.rows[j].factor[j - k];
                }
                self.rows[i].factor[lag] = if lag == 0 {
                    value += self.rows[i].alpha;
                    if !value.is_finite() || value <= 0.0 {
                        return Err(
                            "rod torsion factorization is outside the numerical range".into()
                        );
                    }
                    value.sqrt()
                } else {
                    value / self.rows[j].factor[0]
                };
            }
        }
        for i in 0..count {
            let mut value = self.rows[i].rhs;
            for j in i.saturating_sub(HALF_BAND)..i {
                value -= self.rows[i].factor[i - j] * self.rows[j].increment;
            }
            self.rows[i].increment = value / self.rows[i].factor[0];
        }
        for i in (0..count).rev() {
            let mut value = self.rows[i].increment;
            for j in (i + 1)..(i + HALF_BAND + 1).min(count) {
                value -= self.rows[j].factor[j - i] * self.rows[j].increment;
            }
            let change = value / self.rows[i].factor[0];
            if !change.is_finite() {
                return Err("nonfinite rod torsion constraint update".into());
            }
            self.rows[i].increment = change;
        }
        for (i, row) in self.rows.iter_mut().enumerate() {
            let change = row.increment;
            row.lambda += change;
            let left = rolling.inverse_inertia[i] * change;
            let right = rolling.inverse_inertia[i + 1] * change;
            rolling.displacements[i] -= left;
            rolling.displacements[i + 1] += right;
            if let Some(midpoint) = &mut self.midpoint {
                midpoint.spin_corrections[i] -= left;
                midpoint.spin_corrections[i + 1] += right;
            }
            for (j, gradient) in row.gradients.into_iter().enumerate() {
                let inverse_mass = weight(i + j);
                if inverse_mass > 0.0 {
                    let correction = gradient * (inverse_mass * change);
                    positions[i + j] += correction;
                    if let Some(midpoint) = &mut self.midpoint {
                        midpoint.position_corrections[i + j] += correction;
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rod::RodMaterial;
    use crate::{Collider, MeshCollider, StepConfig, TriangleMesh};
    use std::sync::Arc;

    const INITIAL: [RodAxialRollingState; 3] = [
        RodAxialRollingState {
            angle_rad: 0.2,
            velocity_rad_s: 0.0,
        },
        RodAxialRollingState {
            angle_rad: -0.8,
            velocity_rad_s: 0.1,
        },
        RodAxialRollingState {
            angle_rad: 1.1,
            velocity_rad_s: 0.2,
        },
    ];
    const SPATIAL: [Vec3; 4] = [
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.6, 0.1, 0.2),
        Vec3::new(1.0, 0.7, -0.2),
        Vec3::new(1.3, 0.5, 0.6),
    ];

    fn spinning(points: &[Vec3]) -> Rod {
        let mut rod = Rod::new(
            points.to_vec(),
            vec![0.15; points.len()],
            RodMaterial {
                axial_stiffness_n: 20.0,
                bending_stiffness_nm2: 0.036,
                radius_m: 0.01,
            },
        )
        .unwrap();
        rod.enable_axial_rolling(0.5).unwrap();
        rod
    }

    fn settings() -> StepConfig {
        StepConfig {
            dt: 0.003,
            substeps: 1,
            iterations: 8,
            gravity: Vec3::ZERO,
            damping: 0.0,
        }
    }

    fn close(value: f64, target: f64, tolerance: f64) {
        assert!(
            (value - target).abs() < tolerance,
            "{value:.16e} vs {target:.16e}"
        );
    }

    fn rotated(v: Vec3, axis: Vec3, angle: f64) -> Vec3 {
        let (sine, cosine) = angle.sin_cos();
        v * cosine + axis.cross(v) * sine + axis * (axis.dot(v) * (1.0 - cosine))
    }

    #[test]
    fn straight_two_edge_twist_matches_backward_euler_and_conserves_spin_momentum() {
        let points = [Vec3::ZERO, Vec3::X * 0.35, Vec3::X * 0.90];
        let mut rod = spinning(&points);
        rod.enable_elastic_torsion(0.036).unwrap();
        for (i, point) in points.into_iter().enumerate() {
            rod.set_anchor(i, Some(point)).unwrap();
        }
        let initial = [
            RodAxialRollingState {
                angle_rad: 0.2,
                velocity_rad_s: 0.7,
            },
            RodAxialRollingState {
                angle_rad: 1.1,
                velocity_rad_s: -0.2,
            },
        ];
        rod.set_axial_rolling_states(&initial).unwrap();
        let inv = rod.axial_rolling.as_ref().unwrap().inverse_inertia.clone();
        let cfg = settings();
        let stiffness = 0.036 / 0.45;
        let momentum = initial[0].velocity_rad_s / inv[0] + initial[1].velocity_rad_s / inv[1];
        let mut expected = initial;
        for _ in 0..20 {
            let angle = ((expected[1].angle_rad - expected[0].angle_rad)
                + cfg.dt * (expected[1].velocity_rad_s - expected[0].velocity_rad_s))
                / (1.0 + cfg.dt * cfg.dt * stiffness * (inv[0] + inv[1]));
            expected[0].velocity_rad_s += cfg.dt * stiffness * angle * inv[0];
            expected[1].velocity_rad_s -= cfg.dt * stiffness * angle * inv[1];
            for state in &mut expected {
                state.angle_rad += cfg.dt * state.velocity_rad_s;
            }
            rod.step(cfg, &[]).unwrap();
            let state = rod.axial_rolling().unwrap();
            for (state, expected) in state.iter().zip(expected) {
                close(state.angle_rad, expected.angle_rad, 1e-12);
                close(state.velocity_rad_s, expected.velocity_rad_s, 2e-10);
            }
            close(
                state[0].velocity_rad_s / inv[0] + state[1].velocity_rad_s / inv[1],
                momentum,
                1e-16,
            );
            close(rod.elastic_torsion_strains().unwrap()[0], angle, 1e-12);
        }
    }

    #[test]
    fn straight_midpoint_matches_linear_dynamics_and_preserves_energy_and_momentum() {
        let points = [Vec3::ZERO, Vec3::X * 0.35, Vec3::X * 0.90];
        let mut rod = spinning(&points);
        let rigidity = 0.036;
        rod.enable_elastic_torsion(rigidity).unwrap();
        rod.set_elastic_torsion_midpoint(true).unwrap();
        for (i, point) in points.into_iter().enumerate() {
            rod.set_anchor(i, Some(point)).unwrap();
        }
        let initial = [INITIAL[0], INITIAL[2]];
        rod.set_axial_rolling_states(&initial).unwrap();
        let inv = rod.axial_rolling.as_ref().unwrap().inverse_inertia.clone();
        let stiffness = rigidity / 0.45;
        let energy = |state: &[RodAxialRollingState]| {
            (0.5 * stiffness * (state[1].angle_rad - state[0].angle_rad).powi(2))
                + 0.5 * state[0].velocity_rad_s.powi(2) / inv[0]
                + 0.5 * state[1].velocity_rad_s.powi(2) / inv[1]
        };
        let momentum = |state: &[RodAxialRollingState]| {
            state[0].velocity_rad_s / inv[0] + state[1].velocity_rad_s / inv[1]
        };
        let dt = 0.0005;
        let coefficient = 0.25 * dt * dt * stiffness * (inv[0] + inv[1]);
        let mut expected = initial;
        for _ in 0..480 {
            let start = expected[1].angle_rad - expected[0].angle_rad;
            let start_rate = expected[1].velocity_rad_s - expected[0].velocity_rad_s;
            let end = ((1.0 - coefficient) * start + dt * start_rate) / (1.0 + coefficient);
            let impulse = 0.5 * dt * stiffness * (start + end);
            for (i, state) in expected.iter_mut().enumerate() {
                let change = if i == 0 { impulse } else { -impulse } * inv[i];
                state.angle_rad += dt * (state.velocity_rad_s + 0.5 * change);
                state.velocity_rad_s += change;
            }
            rod.step(StepConfig { dt, ..settings() }, &[]).unwrap();
            let observed = rod.axial_rolling().unwrap();
            for (state, target) in observed.iter().zip(expected) {
                close(state.angle_rad, target.angle_rad, 2e-12);
                close(state.velocity_rad_s, target.velocity_rad_s, 2e-10);
            }
            close(rod.elastic_torsion_strains().unwrap()[0], end, 2e-12);
            close(momentum(observed), momentum(&initial), 2e-16);
            close(energy(observed) / energy(&initial), 1.0, 1e-12);
        }
    }

    #[test]
    fn geometric_twist_gradient_matches_time_transport_finite_difference() {
        let frames = bishop_frames(&SPATIAL).unwrap();
        let epsilon = 1e-6;
        for i in 0..2 {
            let points = &SPATIAL[i..i + 3];
            let left = frames[i];
            let right = frames[i + 1];
            let gradient = twist_gradient(points, left, right).unwrap();
            for node in 0..3 {
                for dir in [Vec3::X, Vec3::Y, Vec3::Z] {
                    let ref_at = |offset: f64| {
                        let mut shape: [Vec3; 3] = points.try_into().unwrap();
                        shape[node] += dir * offset;
                        let a = left.transport(edge_tangent(&shape[..2]).unwrap()).unwrap();
                        let b = right.transport(edge_tangent(&shape[1..]).unwrap()).unwrap();
                        reference_twist(a, b).unwrap()
                    };
                    close(
                        (ref_at(epsilon) - ref_at(-epsilon)) / (2.0 * epsilon),
                        gradient[node].dot(dir),
                        2e-9,
                    );
                }
            }
            let angular = Vec3::new(0.4, -0.2, 0.7);
            let rigid_geometry = points
                .iter()
                .zip(gradient)
                .map(|(&x, g)| g.dot(angular.cross(x)))
                .sum::<f64>();
            let rigid_spin = angular.dot(right.tangent - left.tangent);
            close(rigid_geometry + rigid_spin, 0.0, 1e-14);
        }
    }

    #[test]
    fn curved_torsion_feedback_is_rigid_and_gauge_covariant() {
        for midpoint in [false, true] {
            assert_curved_torsion_covariance(midpoint);
        }
    }

    fn assert_curved_torsion_covariance(midpoint: bool) {
        let mut rod = spinning(&SPATIAL);
        rod.enable_elastic_torsion(0.04).unwrap();
        rod.set_elastic_torsion_midpoint(midpoint).unwrap();
        rod.set_axial_rolling_states(&INITIAL).unwrap();
        let mut rephased = rod.clone();
        let gauge = [0.31, -0.42, 0.66];
        let mut states = INITIAL;
        {
            let history = &mut rephased.elastic_torsion.as_mut().unwrap().history;
            for ((frame, state), phase) in history.frames.iter_mut().zip(&mut states).zip(gauge) {
                frame.director = rotated(frame.director, frame.tangent, phase);
                state.angle_rad -= phase;
            }
            history.transport(&SPATIAL).unwrap();
        }
        rephased.set_axial_rolling_states(&states).unwrap();
        for (&value, &expected) in rephased
            .elastic_torsion_strains()
            .unwrap()
            .iter()
            .zip(rod.elastic_torsion_strains().unwrap())
        {
            close(value, expected, 1e-14);
        }

        let axis = Vec3::new(0.3, 0.5, -0.7).normalized().unwrap();
        let rotate = |v: Vec3| rotated(v, axis, 1.1);
        let translation = Vec3::new(2.0, -1.0, 0.3);
        let mut transformed = spinning(&SPATIAL.map(|point| rotate(point) + translation));
        transformed.enable_elastic_torsion(0.04).unwrap();
        transformed.set_elastic_torsion_midpoint(midpoint).unwrap();
        transformed.set_axial_rolling_states(&INITIAL).unwrap();

        for trial in [&mut rod, &mut rephased, &mut transformed] {
            trial.step(settings(), &[]).unwrap();
        }
        for i in 0..SPATIAL.len() {
            close(
                (transformed.positions()[i] - (rotate(rod.positions()[i]) + translation)).length(),
                0.0,
                1e-11,
            );
            close(
                (transformed.velocities()[i] - rotate(rod.velocities()[i])).length(),
                0.0,
                2e-9,
            );
            close(
                (rephased.positions()[i] - rod.positions()[i]).length(),
                0.0,
                1e-11,
            );
        }
        for i in 0..2 {
            let strain = rod.elastic_torsion_strains().unwrap()[i];
            close(
                transformed.elastic_torsion_strains().unwrap()[i],
                strain,
                1e-11,
            );
            close(
                rephased.elastic_torsion_strains().unwrap()[i],
                strain,
                1e-11,
            );
        }
        assert!(
            rod.positions()
                .iter()
                .zip(SPATIAL)
                .any(|(&actual, initial)| (actual - initial).length() > 1e-9)
        );
    }

    #[test]
    fn reference_and_spin_windings_survive_reconfiguration() {
        let mut twist = ReferenceTwist::default();
        for angle in [2.9, 3.0, 3.17 - TAU, 3.23 - TAU, 3.30 - TAU] {
            twist.update(angle);
        }
        close(twist.unwrapped, 3.30, 1e-14);
        let mut rod = spinning(&[Vec3::ZERO, Vec3::X, Vec3::X * 2.0]);
        let incoming = [
            RodAxialRollingState::default(),
            RodAxialRollingState {
                angle_rad: 3.0 * TAU,
                velocity_rad_s: 0.0,
            },
        ];
        rod.set_axial_rolling_states(&incoming).unwrap();
        rod.enable_elastic_torsion(0.02).unwrap();
        assert_eq!(rod.elastic_torsion_strains().unwrap(), &[3.0 * TAU]);
        rod.enable_elastic_torsion(0.03).unwrap();
        assert_eq!(rod.axial_rolling().unwrap(), &incoming);
        assert_eq!(rod.elastic_torsion_strains().unwrap(), &[3.0 * TAU]);
        rod.step(settings(), &[]).unwrap();
        assert!(rod.elastic_torsion_strains().unwrap()[0] > 2.0 * TAU);
        rod.reset();
        assert_eq!(rod.elastic_torsion_strains().unwrap(), &[0.0]);
        assert_eq!(
            rod.axial_rolling().unwrap(),
            &[RodAxialRollingState::default(); 2]
        );
        rod.enable_elastic_torsion(0.0).unwrap();
        assert!(rod.elastic_torsion_strains().is_none());
        assert!(rod.axial_rolling().is_some());
        let mut single = spinning(&[Vec3::ZERO, Vec3::X]);
        single.enable_elastic_torsion(1.0).unwrap();
        assert_eq!(single.elastic_torsion_strains(), Some(&[][..]));
    }

    #[test]
    fn failure_in_later_substep_restores_frames_and_trial_restart_replays() {
        for midpoint in [false, true] {
            assert_trial_restart(midpoint);
        }
    }

    fn assert_trial_restart(midpoint: bool) {
        let mut rod = spinning(&SPATIAL);
        rod.enable_elastic_torsion(0.04).unwrap();
        rod.set_elastic_torsion_midpoint(midpoint).unwrap();
        rod.set_axial_rolling_states(&INITIAL).unwrap();
        for (i, point) in SPATIAL.into_iter().enumerate() {
            let target = if i == 1 { SPATIAL[0] } else { point };
            rod.set_anchor(i, Some(target)).unwrap();
        }
        let history = rod.elastic_torsion.as_ref().unwrap().history.clone();
        let cfg = StepConfig {
            substeps: 2,
            ..settings()
        };
        assert!(
            rod.step(cfg, &[])
                .unwrap_err()
                .contains("nonzero current edge")
        );
        assert_eq!(rod.positions(), &SPATIAL);
        assert_eq!(rod.axial_rolling().unwrap(), &INITIAL);
        assert_eq!(rod.elastic_torsion.as_ref().unwrap().history, history);

        for i in 0..SPATIAL.len() {
            rod.set_anchor(i, None).unwrap();
        }
        let mut reference = rod.clone();
        let mut candidate = rod.clone();
        candidate
            .step(
                StepConfig {
                    dt: 0.008,
                    ..settings()
                },
                &[],
            )
            .unwrap();
        candidate.restart_coupling_trial(&rod);
        candidate.step(settings(), &[]).unwrap();
        reference.step(settings(), &[]).unwrap();
        assert_eq!(candidate.positions(), reference.positions());
        assert_eq!(candidate.velocities(), reference.velocities());
        assert_eq!(candidate.axial_rolling(), reference.axial_rolling());
        assert_eq!(
            candidate.elastic_torsion.as_ref().unwrap().history,
            reference.elastic_torsion.as_ref().unwrap().history
        );
    }

    #[test]
    fn midpoint_selection_preserves_state_through_toggle_rigidity_change_and_reset() {
        let mut rod = spinning(&SPATIAL);
        assert!(rod.set_elastic_torsion_midpoint(true).is_err());
        assert!(rod.set_elastic_torsion_midpoint(false).is_err());
        rod.enable_elastic_torsion(0.04).unwrap();
        rod.set_axial_rolling_states(&INITIAL).unwrap();
        let mut default = rod.clone();
        let strains = rod.elastic_torsion_strains().unwrap().to_vec();
        rod.set_elastic_torsion_midpoint(true).unwrap();
        assert_eq!(rod.axial_rolling(), Some(&INITIAL[..]));
        assert_eq!(rod.elastic_torsion_strains(), Some(strains.as_slice()));
        rod.enable_elastic_torsion(0.05).unwrap();
        rod.reset();
        assert!(rod.elastic_torsion.as_ref().unwrap().midpoint.is_some());
        assert_eq!(
            rod.axial_rolling().unwrap(),
            &[RodAxialRollingState::default(); 3]
        );
        rod.enable_elastic_torsion(0.04).unwrap();
        rod.set_axial_rolling_states(&INITIAL).unwrap();
        rod.set_elastic_torsion_midpoint(false).unwrap();
        assert_eq!(rod.step(settings(), &[]), default.step(settings(), &[]));
        assert_eq!(rod.axial_rolling(), default.axial_rolling());
        assert_eq!(rod.positions(), default.positions());
        assert_eq!(rod.velocities(), default.velocities());
        rod.set_elastic_torsion_midpoint(true).unwrap();
        rod.enable_elastic_torsion(0.0).unwrap();
        rod.enable_elastic_torsion(0.04).unwrap();
        assert!(rod.elastic_torsion.as_ref().unwrap().midpoint.is_none());
    }

    #[test]
    fn curved_midpoint_kick_resolves_hard_contact_before_reporting_reaction() {
        let radius = 0.01;
        let points = [
            Vec3::new(0.0, 0.0, radius),
            Vec3::new(0.35, 0.0, radius),
            Vec3::new(0.65, 0.35, radius),
        ];
        let curled = |points: [Vec3; 3]| {
            let mut rod = spinning(&points);
            rod.enable_elastic_torsion(0.04).unwrap();
            rod.set_elastic_torsion_midpoint(true).unwrap();
            rod.set_axial_rolling_states(&[INITIAL[0], INITIAL[2]])
                .unwrap();
            rod
        };

        let cfg = settings();
        let mut free = curled(points);
        free.step(cfg, &[]).unwrap();
        assert!(free.velocities()[2].z < -1e-4);
        let plane = Collider::plane(Vec3::Z, 0.0, 0.0).unwrap();
        let plate = TriangleMesh::new(
            vec![
                Vec3::new(-1.0, -1.0, 0.0),
                Vec3::new(2.0, -1.0, 0.0),
                Vec3::new(-1.0, 2.0, 0.0),
            ],
            vec![[0, 1, 2]],
        )
        .unwrap();
        let mesh = MeshCollider::new(Arc::new(plate), Vec3::ZERO, 0.0).unwrap();
        // Leave a tiny positive gap at the terminal witness so that positional
        // contact contributes no impulse before the velocity projection.
        let rise = radius - free.positions()[2].z + 0.5e-9;
        for use_mesh in [false, true] {
            for (height, gap) in [(0.0, 0.0), (rise, 0.5e-9)] {
                let mut rod = curled(points.map(|point| point + Vec3::Z * height));
                let diag = if use_mesh {
                    rod.step_with_meshes(cfg, &[], std::slice::from_ref(&mesh))
                        .unwrap()
                } else {
                    rod.step(cfg, &[plane]).unwrap()
                };
                assert!(diag.active_contacts > 0);
                assert!(diag.max_penetration_m < 1e-11);
                close(rod.positions()[2].z - radius, gap, 1e-11);
                assert!(rod.velocities()[2].z >= -1e-12);
                if use_mesh {
                    let total_motion_force =
                        rod.velocities().iter().map(|v| v.z).sum::<f64>() * 0.15 / cfg.dt;
                    assert!(total_motion_force > 0.0);
                    close(
                        rod.mesh_reactions()[0].force_n.z,
                        -total_motion_force,
                        1e-10,
                    );
                }
            }
        }
    }

    #[test]
    fn coupled_band_two_factorization_satisfies_the_full_constraint_system() {
        let points = [
            SPATIAL[0],
            SPATIAL[1],
            SPATIAL[2],
            SPATIAL[3],
            Vec3::new(1.6, 1.0, 0.8),
            Vec3::new(2.0, 1.1, 0.9),
        ];
        let mut rod = spinning(&points);
        let states = [0.1, -0.2, 0.4, 0.2, 0.8].map(|angle_rad| RodAxialRollingState {
            angle_rad,
            velocity_rad_s: 0.0,
        });
        rod.set_axial_rolling_states(&states).unwrap();
        rod.enable_elastic_torsion(10.0).unwrap();
        rod.project_elastic_torsion(1.0 / 0.01f64.powi(2)).unwrap();
        let torsion = rod.elastic_torsion.as_ref().unwrap();
        let rolling = rod.axial_rolling.as_ref().unwrap();
        assert!(torsion.rows[2].factor[2].abs() > 1e-5);
        let sign = |first, edge| if first == edge { -1.0 } else { 1.0 };
        for (i, row) in torsion.rows.iter().enumerate() {
            let mut residual = -row.rhs;
            for (j, other) in torsion.rows.iter().enumerate() {
                let translational = (i.max(j)..(i + 3).min(j + 3))
                    .map(|node| {
                        rod.inv_mass[node] * row.gradients[node - i].dot(other.gradients[node - j])
                    })
                    .sum::<f64>();
                let rotational = (i.max(j)..(i + 2).min(j + 2))
                    .map(|edge| sign(i, edge) * sign(j, edge) * rolling.inverse_inertia[edge])
                    .sum::<f64>();
                let coefficient = translational + rotational + if i == j { row.alpha } else { 0.0 };
                residual += coefficient * other.increment;
            }
            close(residual, 0.0, 1e-12);
        }
    }
}
