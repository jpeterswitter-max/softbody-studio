//! Reaction-driven contact between rods and meshes with one-axis joints.

use crate::hinge::{HingeParameters, HingeState};
use crate::rod::{Rod, RodDiagnostics};
use crate::{Collider, MeshCollider, StepConfig, Vec3};

pub mod prismatic;

/// One mesh attached to a hinge with a pivot and signed axis in world coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshHinge {
    pub mesh_index: usize,
    pub pivot: Vec3,
    pub axis: Vec3,
    /// Hinge angle at which the supplied mesh pose was authored.
    pub reference_angle_rad: f64,
    pub parameters: HingeParameters,
}

/// Inputs for one coupled physics substep. Meshes maintain their input order.
#[derive(Clone, Copy, Debug)]
pub struct RodHingeScene<'a> {
    pub colliders: &'a [Collider],
    pub meshes: &'a [MeshCollider],
    pub hinges: &'a [MeshHinge],
    /// Non-contact torques in N·m, in hinge order. Include gravity here if applicable.
    pub external_torques_nm: &'a [f64],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CouplingOptions {
    /// Number of rod solves for the cold search, including the unloaded pose.
    pub max_trials: usize,
    pub tolerance_rad: f64,
    pub trust_radius_rad: f64,
    /// Reject the whole substep if the angular residual exceeds the tolerance.
    pub require_convergence: bool,
}

impl Default for CouplingOptions {
    fn default() -> Self {
        Self {
            max_trials: 12,
            tolerance_rad: 1e-6,
            trust_radius_rad: 0.1,
            require_convergence: true,
        }
    }
}

impl CouplingOptions {
    pub(crate) fn validate_step(self, config: StepConfig) -> Result<(), String> {
        config.validate()?;
        if config.substeps != 1 {
            return Err("hinge coupling requires one physics substep per call".into());
        }
        if self.max_trials == 0
            || !self.tolerance_rad.is_finite()
            || self.tolerance_rad <= 0.0
            || !self.trust_radius_rad.is_finite()
            || self.trust_radius_rad <= 0.0
        {
            return Err(
                "hinge coupling requires positive trial budget, tolerance and trust radius".into(),
            );
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CoupledStep {
    pub rod: RodDiagnostics,
    pub contact_torques_nm: Vec<f64>,
    /// Largest difference between the tested pose and the load-driven response.
    pub residual_rad: f64,
    pub trials: usize,
    pub converged: bool,
}

/// Result of one transactional coupling attempt.
#[derive(Clone, Debug, PartialEq)]
pub enum CouplingOutcome {
    /// The rod and hinge states were advanced together.
    Advanced(CoupledStep),
    /// Strict tolerance rejected the step and preserved both input states.
    /// The report describes the best search candidate.
    Rejected(CoupledStep),
}

/// Transactional step outcome and work information for a prior-torque predictor.
#[derive(Clone, Debug, PartialEq)]
pub struct PredictedCouplingOutcome {
    pub outcome: CouplingOutcome,
    /// A distinct predicted pose entered the contact solver.
    pub prediction_attempted: bool,
    /// The predicted pose passed the strict residual tolerance and committed.
    pub prediction_accepted: bool,
}

struct Trial<State> {
    pose: Vec<f64>,
    states: Vec<State>,
    reactions: Vec<f64>,
    residual: Vec<f64>,
    error: f64,
    rod: Rod,
    diagnostics: RodDiagnostics,
}

impl<State> Trial<State> {
    fn new(rod: Rod, pose: Vec<f64>) -> Self {
        let count = pose.len();
        Self {
            pose,
            states: Vec::with_capacity(count),
            reactions: Vec::with_capacity(count),
            residual: Vec::with_capacity(count),
            error: 0.0,
            rod,
            diagnostics: RodDiagnostics::default(),
        }
    }
}

#[derive(Default)]
struct NewtonWorkspace {
    matrix: Vec<f64>,
    direction: Vec<f64>,
}

trait ContactJoint {
    type State: Copy;

    fn mesh_index(&self) -> usize;
    fn bounds(&self) -> (f64, f64);
    fn coordinate(state: Self::State) -> f64;
    fn advance(&self, state: Self::State, dt: f64, load: f64) -> Result<Self::State, String>;
    fn place_mesh(
        &self,
        mesh: &MeshCollider,
        axis: Vec3,
        coordinate: f64,
        speed: f64,
    ) -> Result<MeshCollider, String>;
    fn project_reaction(
        &self,
        mesh: &MeshCollider,
        reaction: crate::rod::MeshReaction,
        axis: Vec3,
    ) -> f64;
}

impl ContactJoint for MeshHinge {
    type State = HingeState;

    fn mesh_index(&self) -> usize {
        self.mesh_index
    }

    fn bounds(&self) -> (f64, f64) {
        (self.parameters.lower_rad, self.parameters.upper_rad)
    }

    fn coordinate(state: HingeState) -> f64 {
        state.angle_rad
    }

    fn advance(&self, state: HingeState, dt: f64, torque: f64) -> Result<HingeState, String> {
        self.parameters.advance(state, dt, torque)
    }

    fn place_mesh(
        &self,
        mesh: &MeshCollider,
        axis: Vec3,
        angle: f64,
        speed: f64,
    ) -> Result<MeshCollider, String> {
        mesh.rotated_about_hinge(self.pivot, axis, angle - self.reference_angle_rad, speed)
    }

    fn project_reaction(
        &self,
        mesh: &MeshCollider,
        reaction: crate::rod::MeshReaction,
        axis: Vec3,
    ) -> f64 {
        let moment = reaction.torque_nm + (mesh.translation() - self.pivot).cross(reaction.force_n);
        axis.dot(moment)
    }
}

struct Exchange<'a, Joint: ContactJoint> {
    colliders: &'a [Collider],
    base_meshes: &'a [MeshCollider],
    joints: &'a [Joint],
    loads: &'a [f64],
    config: StepConfig,
    initial_rod: &'a Rod,
    initial_states: &'a [Joint::State],
    axes: Vec<Vec3>,
    meshes: Vec<MeshCollider>,
    trials: usize,
}

impl<Joint: ContactJoint> Exchange<'_, Joint> {
    fn predict_pose(
        &self,
        cold_pose: &[f64],
        hints: &[f64],
        trust_radius: f64,
    ) -> Result<Vec<f64>, String> {
        self.joints
            .iter()
            .enumerate()
            .map(|(i, joint)| {
                let predicted = Joint::coordinate(joint.advance(
                    self.initial_states[i],
                    self.config.dt,
                    self.loads[i] + hints[i],
                )?);
                let (lower, upper) = joint.bounds();
                let lower = (cold_pose[i] - trust_radius).max(lower);
                let upper = (cold_pose[i] + trust_radius).min(upper);
                Ok(predicted.clamp(lower, upper))
            })
            .collect()
    }

    fn evaluate(&mut self, trial: &mut Trial<Joint::State>) -> Result<(), String> {
        self.trials += 1;
        for (i, joint) in self.joints.iter().enumerate() {
            let index = joint.mesh_index();
            let speed =
                (trial.pose[i] - Joint::coordinate(self.initial_states[i])) / self.config.dt;
            self.meshes[index] =
                joint.place_mesh(&self.base_meshes[index], self.axes[i], trial.pose[i], speed)?;
        }
        trial.rod.restart_coupling_trial(self.initial_rod);
        trial.diagnostics =
            trial
                .rod
                .step_with_meshes(self.config, self.colliders, &self.meshes)?;
        trial.states.clear();
        trial.reactions.clear();
        trial.residual.clear();
        for (i, joint) in self.joints.iter().enumerate() {
            let index = joint.mesh_index();
            let reaction = joint.project_reaction(
                &self.meshes[index],
                trial.rod.mesh_reactions()[index],
                self.axes[i],
            );
            let state = joint.advance(
                self.initial_states[i],
                self.config.dt,
                self.loads[i] + reaction,
            )?;
            trial.states.push(state);
            trial.reactions.push(reaction);
            trial
                .residual
                .push(Joint::coordinate(state) - trial.pose[i]);
        }
        trial.error = max_abs(&trial.residual);
        if !trial.error.is_finite() {
            return Err("rod contact coupling residual is outside the numerical range".into());
        }
        Ok(())
    }

    fn improve(
        &mut self,
        best: &Trial<Joint::State>,
        candidate: &mut Trial<Joint::State>,
        direction: &[f64],
        max_trials: usize,
        trust_radius: f64,
    ) -> Result<bool, String> {
        let scale = trust_radius / max_abs(direction).max(trust_radius);
        for fraction in [1.0, 0.5, 0.25, 0.125] {
            if self.trials >= max_trials {
                break;
            }
            let step_scale = fraction * scale;
            for (i, &delta) in direction.iter().enumerate() {
                let (lower, upper) = self.joints[i].bounds();
                candidate.pose[i] = (best.pose[i] + step_scale * delta).clamp(lower, upper);
            }
            if candidate.pose == best.pose {
                continue;
            }
            self.evaluate(candidate)?;
            if candidate.error < best.error {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn linearized_direction(
        &mut self,
        best: &Trial<Joint::State>,
        sample: &mut Trial<Joint::State>,
        newton: &mut NewtonWorkspace,
        difference_step: f64,
    ) -> Result<(), String> {
        let count = best.pose.len();
        let slots = count
            .checked_mul(count)
            .ok_or("rod contact coupling Newton workspace size overflow")?;
        newton.matrix.resize(slots, 0.0);
        newton.matrix.fill(0.0);
        for axis in 0..count {
            let (lower, upper) = self.joints[axis].bounds();
            let q = best.pose[axis];
            let plus = (q + difference_step).min(upper);
            let minus = (q - difference_step).max(lower);
            let perturbed = if plus - q >= q - minus { plus } else { minus };
            if perturbed == q {
                newton.matrix[axis * count + axis] = -1.0;
                continue;
            }
            sample.pose.copy_from_slice(&best.pose);
            sample.pose[axis] = perturbed;
            self.evaluate(sample)?;
            for (i, row) in newton.matrix.chunks_exact_mut(count).enumerate() {
                row[axis] = (sample.residual[i] - best.residual[i]) / (perturbed - q);
            }
        }
        newton.direction.clear();
        newton
            .direction
            .extend(best.residual.iter().map(|value| -value));
        if !solve_linear(&mut newton.matrix, &mut newton.direction) {
            newton.direction.copy_from_slice(&best.residual);
        }
        Ok(())
    }

    fn search(
        &mut self,
        pose: Vec<f64>,
        max_trials: usize,
        tolerance: f64,
        trust_radius: f64,
        difference_step: f64,
    ) -> Result<Trial<Joint::State>, String> {
        let mut best = Trial::new(self.initial_rod.clone(), pose);
        self.evaluate(&mut best)?;
        if best.error > tolerance && self.trials < max_trials {
            let mut scratch = Trial::new(self.initial_rod.clone(), vec![0.0; best.pose.len()]);
            if self.improve(
                &best,
                &mut scratch,
                &best.residual,
                max_trials,
                trust_radius,
            )? {
                std::mem::swap(&mut best, &mut scratch);
            }
            let mut newton = NewtonWorkspace::default();
            let movable = self
                .joints
                .iter()
                .filter(|joint| {
                    let (lower, upper) = joint.bounds();
                    lower < upper
                })
                .count();
            // Each movable joint may need a finite-difference sample before the update trial.
            while best.error > tolerance && max_trials - self.trials > movable {
                self.linearized_direction(&best, &mut scratch, &mut newton, difference_step)?;
                if !self.improve(
                    &best,
                    &mut scratch,
                    &newton.direction,
                    max_trials,
                    trust_radius,
                )? {
                    break;
                }
                std::mem::swap(&mut best, &mut scratch);
            }
        }
        Ok(best)
    }
}

/// Advance one rod physics substep with fixed-world hinges using end-pose contact feedback.
/// A strict tolerance rejection is returned as an error. Use
/// [`step_rod_hinges_with_status`] for a typed outcome with candidate diagnostics.
pub fn step_rod_hinges(
    rod: &mut Rod,
    states: &mut [HingeState],
    config: StepConfig,
    scene: RodHingeScene<'_>,
    options: CouplingOptions,
) -> Result<CoupledStep, String> {
    match step_rod_hinges_with_status(rod, states, config, scene, options)? {
        CouplingOutcome::Advanced(report) => Ok(report),
        CouplingOutcome::Rejected(report) => Err(format!(
            "hinge coupling did not converge after {} trials (residual {:.6e} rad)",
            report.trials, report.residual_rad
        )),
    }
}

/// Try one coupled substep and report whether it committed.
///
/// Trials use the original rod and hinge snapshots. The best candidate supplies
/// the diagnostics for either outcome. A strict rejection or an input or numeric
/// error preserves the original states. Each contact solve holds its mesh at the
/// trial pose and uses the corresponding substep angular velocity.
pub fn step_rod_hinges_with_status(
    rod: &mut Rod,
    states: &mut [HingeState],
    config: StepConfig,
    scene: RodHingeScene<'_>,
    options: CouplingOptions,
) -> Result<CouplingOutcome, String> {
    step_rod_hinges_with_prediction(rod, states, config, scene, options, &[])
        .map(|report| report.outcome)
}

/// Try a speculative pose using prior contact torques, then run the cold search if needed.
///
/// Supply one finite hint per hinge in scene order, or an empty slice for a cold step.
/// The predicted pose is clamped to the hinge limits and the trust region around
/// the unloaded pose. A valid distinct prediction commits only when its angular
/// residual satisfies the strict tolerance. An equal or unrepresentable prediction
/// goes straight to the cold search. Failed evaluations also fall back to the cold
/// search, which keeps its full budget. The reported work includes an evaluated
/// prediction, so `trials` may reach `max_trials + 1` with hints. Input errors and
/// errors from the cold solve preserve both original states.
pub fn step_rod_hinges_with_prediction(
    rod: &mut Rod,
    states: &mut [HingeState],
    config: StepConfig,
    scene: RodHingeScene<'_>,
    options: CouplingOptions,
    previous_contact_torques_nm: &[f64],
) -> Result<PredictedCouplingOutcome, String> {
    options.validate_step(config)?;
    if states.len() != scene.hinges.len() || states.len() != scene.external_torques_nm.len() {
        return Err(
            "hinge attachments, states and external torques must have equal lengths".into(),
        );
    }
    if !previous_contact_torques_nm.is_empty()
        && (previous_contact_torques_nm.len() != states.len()
            || previous_contact_torques_nm
                .iter()
                .any(|hint| !hint.is_finite()))
    {
        return Err(
            "previous contact torque hints must contain one finite torque per hinge".into(),
        );
    }
    let mut used = vec![false; scene.meshes.len()];
    let mut axes = Vec::with_capacity(states.len());
    let mut pose = Vec::with_capacity(states.len());
    for (i, hinge) in scene.hinges.iter().enumerate() {
        let slot = used
            .get_mut(hinge.mesh_index)
            .ok_or("hinge mesh index is out of range")?;
        if std::mem::replace(slot, true) {
            return Err("each hinged mesh needs its own mesh index".into());
        }
        if !hinge.pivot.is_finite() || !hinge.reference_angle_rad.is_finite() {
            return Err("hinge pivot and reference angle must be finite".into());
        }
        axes.push(
            hinge
                .axis
                .normalized()
                .ok_or("hinge axis must be finite and nonzero")?,
        );
        pose.push(
            hinge
                .parameters
                .advance(states[i], config.dt, scene.external_torques_nm[i])?
                .angle_rad,
        );
    }
    let mut exchange = Exchange {
        colliders: scene.colliders,
        base_meshes: scene.meshes,
        joints: scene.hinges,
        loads: scene.external_torques_nm,
        config,
        initial_rod: rod,
        initial_states: states,
        axes,
        meshes: scene.meshes.to_vec(),
        trials: 0,
    };
    let prediction = if previous_contact_torques_nm.iter().all(|&hint| hint == 0.0) {
        None
    } else {
        exchange
            .predict_pose(&pose, previous_contact_torques_nm, options.trust_radius_rad)
            .ok()
            .filter(|predicted| *predicted != pose)
    };
    let prediction_attempted = prediction.is_some();
    if let Some(predicted) = prediction {
        let mut candidate = Trial::new(rod.clone(), predicted);
        if exchange.evaluate(&mut candidate).is_ok() && candidate.error <= options.tolerance_rad {
            return Ok(PredictedCouplingOutcome {
                outcome: finish_trial(rod, states, candidate, 1, options),
                prediction_attempted: true,
                prediction_accepted: true,
            });
        }
        exchange.trials = 0;
    }
    let best = exchange.search(
        pose,
        options.max_trials,
        options.tolerance_rad,
        options.trust_radius_rad,
        2e-5,
    )?;
    let trials = exchange
        .trials
        .checked_add(usize::from(prediction_attempted))
        .ok_or("hinge coupling trial count overflow")?;
    Ok(PredictedCouplingOutcome {
        outcome: finish_trial(rod, states, best, trials, options),
        prediction_attempted,
        prediction_accepted: false,
    })
}

fn finish_trial(
    rod: &mut Rod,
    states: &mut [HingeState],
    best: Trial<HingeState>,
    trials: usize,
    options: CouplingOptions,
) -> CouplingOutcome {
    let converged = best.error <= options.tolerance_rad;
    let report = CoupledStep {
        rod: best.diagnostics,
        contact_torques_nm: best.reactions,
        residual_rad: best.error,
        trials,
        converged,
    };
    if !converged && options.require_convergence {
        return CouplingOutcome::Rejected(report);
    }
    states.copy_from_slice(&best.states);
    *rod = best.rod;
    CouplingOutcome::Advanced(report)
}

fn max_abs(values: &[f64]) -> f64 {
    values.iter().map(|x| x.abs()).fold(0.0, f64::max)
}

fn solve_linear(matrix: &mut [f64], rhs: &mut [f64]) -> bool {
    let count = rhs.len();
    for column in 0..count {
        let pivot = (column..count)
            .max_by(|&a, &b| {
                matrix[a * count + column]
                    .abs()
                    .total_cmp(&matrix[b * count + column].abs())
            })
            .expect("at least the diagonal row");
        let diagonal = matrix[pivot * count + column];
        if !diagonal.is_finite() || diagonal.abs() < 1e-12 {
            return false;
        }
        if column != pivot {
            for index in 0..count {
                matrix.swap(column * count + index, pivot * count + index);
            }
        }
        rhs.swap(column, pivot);
        for row in column + 1..count {
            let factor = matrix[row * count + column] / diagonal;
            for index in column + 1..count {
                matrix[row * count + index] -= factor * matrix[column * count + index];
            }
            rhs[row] -= factor * rhs[column];
        }
    }
    for row in (0..count).rev() {
        let start = row * count;
        let known: f64 = matrix[start + row + 1..start + count]
            .iter()
            .zip(&rhs[row + 1..])
            .map(|(a, b)| a * b)
            .sum();
        rhs[row] = (rhs[row] - known) / matrix[start + row];
    }
    rhs.iter().all(|value| value.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TriangleMesh;
    use crate::rod::{RodAxialRollingState, RodMaterial};
    use std::sync::Arc;

    fn fixture() -> (Rod, [MeshCollider; 1], [MeshHinge; 1], StepConfig) {
        let mesh = TriangleMesh::new(
            vec![
                Vec3::new(-0.5, -0.5, 0.0),
                Vec3::new(0.5, -0.5, 0.0),
                Vec3::new(0.0, 0.5, 0.0),
            ],
            vec![[0, 1, 2]],
        )
        .unwrap();
        let meshes = [MeshCollider::new(Arc::new(mesh), Vec3::X * 0.15, 0.0).unwrap()];
        let rod = Rod::new(
            vec![
                Vec3::new(0.10, 0.0, 0.003),
                Vec3::new(0.15, 0.0, 0.003),
                Vec3::new(0.20, 0.0, 0.003),
            ],
            vec![0.03; 3],
            RodMaterial {
                axial_stiffness_n: 200.0,
                bending_stiffness_nm2: 0.001,
                radius_m: 0.003,
            },
        )
        .unwrap();
        let hinges = [MeshHinge {
            mesh_index: 0,
            pivot: Vec3::ZERO,
            axis: Vec3::Y,
            reference_angle_rad: 0.0,
            parameters: HingeParameters {
                inertia_kg_m2: 0.015,
                stiffness_nm_per_rad: 0.5,
                damping_nm_s_per_rad: 0.05,
                rest_angle_rad: 0.0,
                lower_rad: -0.3,
                upper_rad: 0.3,
            },
        }];
        let config = StepConfig {
            dt: 0.003,
            substeps: 1,
            iterations: 8,
            ..StepConfig::default()
        };
        (rod, meshes, hinges, config)
    }

    #[test]
    fn coupling_trials_replay_held_vertex_forces_with_the_same_impulse() {
        let (mut loaded, meshes, hinges, config) = fixture();
        let mut equivalent = loaded.clone();
        let forces = [Vec3::new(0.0, 0.0, -0.12); 3];
        loaded.set_vertex_forces(&forces).unwrap();
        let scene = RodHingeScene {
            colliders: &[],
            meshes: &meshes,
            hinges: &hinges,
            external_torques_nm: &[0.0],
        };
        let initial = [HingeState::default()];
        let mut states = initial;
        let original = loaded.positions().to_vec();
        let options = CouplingOptions::default();
        let outcome = step_rod_hinges_with_status(
            &mut loaded,
            &mut states,
            config,
            scene,
            CouplingOptions {
                max_trials: 1,
                ..options
            },
        )
        .unwrap();
        assert!(matches!(outcome, CouplingOutcome::Rejected(_)));
        assert_eq!(loaded.positions(), &original);
        assert_eq!(loaded.vertex_forces(), Some(forces.as_slice()));
        assert_eq!(states, initial);

        let loaded_report =
            step_rod_hinges(&mut loaded, &mut states, config, scene, options).unwrap();
        let mut reference_states = initial;
        let reference_config = StepConfig {
            gravity: config.gravity + Vec3::new(0.0, 0.0, -4.0),
            ..config
        };
        let reference = step_rod_hinges(
            &mut equivalent,
            &mut reference_states,
            reference_config,
            scene,
            options,
        )
        .unwrap();
        assert!(loaded_report.converged && loaded_report.trials > 1);
        assert!(
            (loaded_report.contact_torques_nm[0] - reference.contact_torques_nm[0]).abs() < 1e-11
        );
        assert!((states[0].angle_rad - reference_states[0].angle_rad).abs() < 1e-13);
        for (&left, &right) in loaded.positions().iter().zip(equivalent.positions()) {
            assert!((left - right).length() < 1e-13);
        }
        for (&left, &right) in loaded.velocities().iter().zip(equivalent.velocities()) {
            assert!((left - right).length() < 1e-11);
        }
        assert_eq!(loaded.vertex_forces(), Some(forces.as_slice()));
    }

    #[test]
    fn iterated_step_reduces_angular_residual_and_accounts_for_the_pivot_arm() {
        let (rod, meshes, hinges, config) = fixture();
        let scene = RodHingeScene {
            colliders: &[],
            meshes: &meshes,
            hinges: &hinges,
            external_torques_nm: &[0.0],
        };
        let mut one_pass = rod.clone();
        let mut one_pass_state = [HingeState::default()];
        let explicit = step_rod_hinges(
            &mut one_pass,
            &mut one_pass_state,
            config,
            scene,
            CouplingOptions {
                max_trials: 1,
                require_convergence: false,
                ..CouplingOptions::default()
            },
        )
        .unwrap();
        assert!(explicit.contact_torques_nm[0] > 0.1);
        assert_eq!(explicit.trials, 1);
        assert!(!explicit.converged);

        let mut coupled = rod;
        let mut coupled_state = [HingeState::default()];
        let outcome = step_rod_hinges_with_status(
            &mut coupled,
            &mut coupled_state,
            config,
            scene,
            CouplingOptions::default(),
        )
        .unwrap();
        let CouplingOutcome::Advanced(report) = outcome else {
            panic!("the converged step must commit");
        };
        assert!(report.converged);
        assert!(report.residual_rad < explicit.residual_rad / 10.0);
        assert!(coupled_state[0].angle_rad > 0.0);
        let predicted = hinges[0]
            .parameters
            .advance(
                HingeState::default(),
                config.dt,
                report.contact_torques_nm[0],
            )
            .unwrap();
        assert_eq!(coupled_state, [predicted]);
    }

    #[test]
    fn rejecting_a_coupled_step_leaves_both_states_untouched() {
        let (mut rod, meshes, hinges, config) = fixture();
        rod.enable_axial_rolling(0.5).unwrap();
        rod.set_axial_rolling_states(&[
            RodAxialRollingState {
                angle_rad: 2.0,
                velocity_rad_s: 3.0,
            },
            RodAxialRollingState {
                angle_rad: 1.0,
                velocity_rad_s: -1.0,
            },
        ])
        .unwrap();
        rod.step_with_meshes(config, &[], &meshes).unwrap();
        let scene = RodHingeScene {
            colliders: &[],
            meshes: &meshes,
            hinges: &hinges,
            external_torques_nm: &[0.0],
        };
        let positions = rod.positions().to_vec();
        let velocities = rod.velocities().to_vec();
        let axial_forces = rod.axial_forces().to_vec();
        let contact_forces = rod.contact_forces().to_vec();
        let reactions = rod.mesh_reactions().to_vec();
        let axial_rolling = rod.axial_rolling().unwrap().to_vec();
        assert!(reactions[0].force_n.z < 0.0);
        let initial = [HingeState::default()];
        let mut states = initial;
        let options = CouplingOptions {
            max_trials: 1,
            ..CouplingOptions::default()
        };
        let outcome =
            step_rod_hinges_with_status(&mut rod, &mut states, config, scene, options).unwrap();
        let CouplingOutcome::Rejected(report) = outcome else {
            panic!("the strict one-trial step must be rejected");
        };
        assert!(!report.converged);
        assert_eq!(report.trials, 1);
        assert!(report.residual_rad > options.tolerance_rad);
        assert!(report.rod.active_contacts > 0);
        assert!(report.contact_torques_nm[0] > 0.0);

        let mut permissive_rod = rod.clone();
        let mut permissive_states = initial;
        let permissive = step_rod_hinges_with_status(
            &mut permissive_rod,
            &mut permissive_states,
            config,
            scene,
            CouplingOptions {
                require_convergence: false,
                ..options
            },
        )
        .unwrap();
        assert_eq!(permissive, CouplingOutcome::Advanced(report.clone()));
        assert_ne!(permissive_states, initial);
        assert_ne!(permissive_rod.axial_rolling().unwrap(), axial_rolling);

        let error = step_rod_hinges(&mut rod, &mut states, config, scene, options).unwrap_err();
        assert_eq!(
            error,
            format!(
                "hinge coupling did not converge after 1 trials (residual {:.6e} rad)",
                report.residual_rad
            )
        );
        assert_eq!(rod.positions(), positions);
        assert_eq!(rod.velocities(), velocities);
        assert_eq!(rod.axial_forces(), axial_forces);
        assert_eq!(rod.axial_rolling().unwrap(), axial_rolling);
        assert_eq!(rod.contact_forces(), contact_forces);
        assert_eq!(rod.mesh_reactions(), reactions);
        assert_eq!(states, initial);
    }

    #[test]
    fn invalid_config_and_numeric_trial_errors_are_distinct_from_rejection() {
        let (mut rod, meshes, hinges, config) = fixture();
        let scene = RodHingeScene {
            colliders: &[],
            meshes: &meshes,
            hinges: &hinges,
            external_torques_nm: &[0.0],
        };
        let positions = rod.positions().to_vec();
        let velocities = rod.velocities().to_vec();
        let mut states = [HingeState::default()];
        let options = CouplingOptions::default();
        let invalid = step_rod_hinges_with_status(
            &mut rod,
            &mut states,
            StepConfig { dt: 0.0, ..config },
            scene,
            options,
        )
        .unwrap_err();
        assert!(invalid.contains("duration"));

        let large_compliance = [meshes[0].clone().with_normal_compliance(f64::MAX).unwrap()];
        let numeric = step_rod_hinges_with_status(
            &mut rod,
            &mut states,
            config,
            RodHingeScene {
                meshes: &large_compliance,
                ..scene
            },
            options,
        )
        .unwrap_err();
        assert!(numeric.contains("compliance is too large"));
        assert_eq!(rod.positions(), positions);
        assert_eq!(rod.velocities(), velocities);
        assert!(rod.mesh_reactions().is_empty());
        assert_eq!(states, [HingeState::default()]);
    }

    #[test]
    fn locked_hinge_does_not_consume_a_newton_probe_slot() {
        let (rod, meshes, hinges, config) = fixture();
        let options = CouplingOptions {
            max_trials: 4,
            tolerance_rad: 1e-8,
            ..CouplingOptions::default()
        };
        let mut free_rod = rod.clone();
        let mut free_states = [HingeState::default()];
        let free = step_rod_hinges_with_status(
            &mut free_rod,
            &mut free_states,
            config,
            RodHingeScene {
                colliders: &[],
                meshes: &meshes,
                hinges: &hinges,
                external_torques_nm: &[0.0],
            },
            options,
        )
        .unwrap();
        let CouplingOutcome::Advanced(free) = free else {
            panic!("the single movable hinge must converge in four trials");
        };
        assert_eq!(free.trials, 4);

        let far = Vec3::X * 3.0;
        let locked_pose = HingeParameters {
            lower_rad: 0.0,
            upper_rad: 0.0,
            ..hinges[0].parameters
        };
        let with_locked = [
            hinges[0],
            MeshHinge {
                mesh_index: 1,
                pivot: far,
                parameters: locked_pose,
                ..hinges[0]
            },
        ];
        let both_meshes = [meshes[0].clone(), meshes[0].translated(far).unwrap()];
        let mut locked_rod = rod;
        let mut locked_states = [HingeState::default(); 2];
        let both = step_rod_hinges_with_status(
            &mut locked_rod,
            &mut locked_states,
            config,
            RodHingeScene {
                colliders: &[],
                meshes: &both_meshes,
                hinges: &with_locked,
                external_torques_nm: &[0.0; 2],
            },
            options,
        )
        .unwrap();
        let CouplingOutcome::Advanced(both) = both else {
            panic!(
                "a locked hinge outside the contact area must retain the Newton budget: {both:?}"
            );
        };
        assert_eq!(both.trials, free.trials);
        assert_eq!(both.residual_rad, free.residual_rad);
        assert_eq!(locked_states, [free_states[0], HingeState::default()]);
        assert_eq!(locked_rod.positions(), free_rod.positions());
    }

    fn expect_same_rod_state(left: &Rod, right: &Rod) {
        assert_eq!(left.positions(), right.positions());
        assert_eq!(left.velocities(), right.velocities());
        assert_eq!(left.axial_forces(), right.axial_forces());
        assert_eq!(left.contact_forces(), right.contact_forces());
        assert_eq!(left.mesh_reactions(), right.mesh_reactions());
        assert_eq!(left.axial_rolling(), right.axial_rolling());
    }

    #[test]
    fn known_contact_load_accepts_one_prediction_in_hinge_order() {
        let (rod, meshes, hinges, config) = fixture();
        let remote = Vec3::X * 4.0;
        let meshes = [meshes[0].clone(), meshes[0].translated(remote).unwrap()];
        let hinges = [
            MeshHinge {
                mesh_index: 1,
                pivot: remote,
                ..hinges[0]
            },
            hinges[0],
        ];
        let scene = RodHingeScene {
            colliders: &[],
            meshes: &meshes,
            hinges: &hinges,
            external_torques_nm: &[0.0; 2],
        };
        let initial = [HingeState::default(); 2];
        let mut reference = rod.clone();
        let mut reference_states = initial;
        let cold = step_rod_hinges(
            &mut reference,
            &mut reference_states,
            config,
            scene,
            CouplingOptions {
                tolerance_rad: 1e-10,
                ..CouplingOptions::default()
            },
        )
        .unwrap();
        assert_eq!(cold.contact_torques_nm[0], 0.0);
        assert!(cold.contact_torques_nm[1] > 0.1);
        assert!(cold.trials > 1);

        let mut warmed = rod;
        let mut warmed_states = initial;
        let result = step_rod_hinges_with_prediction(
            &mut warmed,
            &mut warmed_states,
            config,
            scene,
            CouplingOptions::default(),
            &cold.contact_torques_nm,
        )
        .unwrap();
        assert!(result.prediction_attempted && result.prediction_accepted);
        let CouplingOutcome::Advanced(report) = result.outcome else {
            panic!("prediction must commit")
        };
        assert_eq!(report.trials, 1);
        assert!(report.residual_rad <= CouplingOptions::default().tolerance_rad);
        assert_eq!(report.contact_torques_nm[0], 0.0);
        assert_eq!(warmed_states[0], initial[0]);
        assert!((warmed_states[1].angle_rad - reference_states[1].angle_rad).abs() < 1e-9);
    }

    #[test]
    fn bad_candidate_keeps_the_full_cold_policy_and_rollback() {
        let (mut starting_rod, meshes, hinges, config) = fixture();
        starting_rod.enable_axial_rolling(0.5).unwrap();
        starting_rod.step_with_meshes(config, &[], &meshes).unwrap();
        let initial = [HingeState::default()];
        let scene = RodHingeScene {
            colliders: &[],
            meshes: &meshes,
            hinges: &hinges,
            external_torques_nm: &[0.0],
        };
        for max_trials in [1, 12] {
            for require_convergence in [true, false] {
                let options = CouplingOptions {
                    max_trials,
                    require_convergence,
                    ..CouplingOptions::default()
                };
                let mut cold = starting_rod.clone();
                let mut warmed = starting_rod.clone();
                let mut cold_states = initial;
                let mut warmed_states = initial;
                let mut expected = step_rod_hinges_with_status(
                    &mut cold,
                    &mut cold_states,
                    config,
                    scene,
                    options,
                )
                .unwrap();
                match &mut expected {
                    CouplingOutcome::Advanced(report) | CouplingOutcome::Rejected(report) => {
                        report.trials += 1
                    }
                }
                let result = step_rod_hinges_with_prediction(
                    &mut warmed,
                    &mut warmed_states,
                    config,
                    scene,
                    options,
                    &[-2.0],
                )
                .unwrap();
                assert!(result.prediction_attempted && !result.prediction_accepted);
                assert_eq!(result.outcome, expected);
                assert_eq!(warmed_states, cold_states);
                expect_same_rod_state(&warmed, &cold);
                if require_convergence && max_trials == 1 {
                    assert_eq!(warmed_states, initial);
                    expect_same_rod_state(&warmed, &starting_rod);
                }
            }
        }
    }

    #[test]
    fn invalid_hints_are_atomic_and_equal_predictions_use_the_legacy_result() {
        let (starting_rod, meshes, hinges, config) = fixture();
        let scene = RodHingeScene {
            colliders: &[],
            meshes: &meshes,
            hinges: &hinges,
            external_torques_nm: &[0.0],
        };
        let options = CouplingOptions::default();
        let initial = [HingeState::default()];
        let mut rod = starting_rod.clone();
        let mut states = initial;
        for invalid in [&[1.0, 2.0][..], &[f64::NAN], &[f64::INFINITY]] {
            let error = step_rod_hinges_with_prediction(
                &mut rod,
                &mut states,
                config,
                scene,
                options,
                invalid,
            )
            .unwrap_err();
            assert!(error.contains("contact torque hints"));
            assert_eq!(states, initial);
            expect_same_rod_state(&rod, &starting_rod);
        }
        let mut reference = starting_rod.clone();
        let mut reference_states = initial;
        let cold = step_rod_hinges_with_status(
            &mut reference,
            &mut reference_states,
            config,
            scene,
            options,
        )
        .unwrap();
        for equal in [&[][..], &[0.0]] {
            let mut rod = starting_rod.clone();
            let mut states = initial;
            let result = step_rod_hinges_with_prediction(
                &mut rod,
                &mut states,
                config,
                scene,
                options,
                equal,
            )
            .unwrap();
            assert!(!result.prediction_attempted && !result.prediction_accepted);
            assert_eq!(result.outcome, cold);
            assert_eq!(states, reference_states);
            expect_same_rod_state(&rod, &reference);
        }
    }

    #[test]
    fn finite_extremes_skip_unrepresentable_hints_or_fall_back_after_a_failed_trial() {
        let (starting_rod, meshes, hinges, config) = fixture();
        let distant = [meshes[0].translated(Vec3::X * 1e307).unwrap()];
        let options = CouplingOptions {
            max_trials: usize::MAX,
            ..CouplingOptions::default()
        };
        for (meshes, external, torque, attempted) in [
            (&meshes, f64::MAX, f64::MAX, false),
            (&distant, 0.0, 1000.0, true),
        ] {
            let scene = RodHingeScene {
                colliders: &[],
                meshes,
                hinges: &hinges,
                external_torques_nm: &[external],
            };
            let mut reference = starting_rod.clone();
            let mut cold_states = [HingeState::default()];
            let mut expected = step_rod_hinges_with_status(
                &mut reference,
                &mut cold_states,
                config,
                scene,
                options,
            )
            .unwrap();
            let CouplingOutcome::Advanced(cold) = &mut expected else {
                panic!("the cold solve converges")
            };
            assert_eq!(cold.trials, 1);
            cold.trials += usize::from(attempted);

            let mut warmed = starting_rod.clone();
            let mut warmed_states = [HingeState::default()];
            let result = step_rod_hinges_with_prediction(
                &mut warmed,
                &mut warmed_states,
                config,
                scene,
                options,
                &[torque],
            )
            .unwrap();
            assert_eq!(result.prediction_attempted, attempted);
            assert!(!result.prediction_accepted);
            assert_eq!(result.outcome, expected);
            assert_eq!(warmed_states, cold_states);
            expect_same_rod_state(&warmed, &reference);
        }
    }

    #[test]
    fn actual_cold_numeric_errors_still_preserve_both_inputs() {
        let (starting_rod, meshes, hinges, config) = fixture();
        let bad = [meshes[0].clone().with_normal_compliance(f64::MAX).unwrap()];
        let scene = RodHingeScene {
            colliders: &[],
            meshes: &bad,
            hinges: &hinges,
            external_torques_nm: &[0.0],
        };
        let mut rod = starting_rod.clone();
        let initial = [HingeState::default()];
        let mut states = initial;
        let error = step_rod_hinges_with_prediction(
            &mut rod,
            &mut states,
            config,
            scene,
            CouplingOptions::default(),
            &[12.0],
        )
        .unwrap_err();
        assert!(error.contains("compliance is too large"));
        assert_eq!(states, initial);
        expect_same_rod_state(&rod, &starting_rod);
    }

    #[test]
    fn speculative_angles_clamp_to_trust_radius_before_contact() {
        let (rod, meshes, hinges, config) = fixture();
        let initial = [HingeState::default()];
        let exchange = Exchange {
            colliders: &[],
            base_meshes: &meshes,
            joints: &hinges,
            loads: &[0.0],
            config,
            initial_rod: &rod,
            initial_states: &initial,
            axes: vec![Vec3::Y],
            meshes: meshes.to_vec(),
            trials: 0,
        };
        let pose = exchange.predict_pose(&[0.0], &[1000.0], 0.02).unwrap();
        assert_eq!(pose, [0.02]);
        let pose = exchange.predict_pose(&[0.0], &[-1000.0], f64::MAX).unwrap();
        assert_eq!(pose, [hinges[0].parameters.lower_rad]);
    }
}
