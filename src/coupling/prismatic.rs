//! Two-way contact between a rod and finite-mass sliders, such as parallel gripper jaws.

use super::{ContactJoint, Exchange};
use crate::rod::{MeshReaction, Rod, RodDiagnostics};
use crate::{Collider, MeshCollider, StepConfig, Vec3};

/// Translational position and speed relative to the prescribed carrier, along the joint axis.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct SliderState {
    pub position_m: f64,
    pub speed_m_s: f64,
}

/// A spring and damper driving a mass on a straight axis, with inelastic end stops.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct SliderParameters {
    pub mass_kg: f64,
    pub stiffness_n_m: f64,
    pub damping_n_s_m: f64,
    /// The commanded spring equilibrium may lie outside the travel limits to apply preload.
    pub target_m: f64,
    pub lower_m: f64,
    pub upper_m: f64,
}

impl SliderParameters {
    fn validate_input(self, state: SliderState, dt: f64, force_n: f64) -> Result<(), String> {
        if !self.mass_kg.is_finite() || self.mass_kg <= 0.0 {
            return Err("slider mass must be finite and positive".into());
        }
        if !self.stiffness_n_m.is_finite()
            || self.stiffness_n_m < 0.0
            || !self.damping_n_s_m.is_finite()
            || self.damping_n_s_m < 0.0
        {
            return Err("slider stiffness and damping must be finite and nonnegative".into());
        }
        if !self.target_m.is_finite()
            || !self.lower_m.is_finite()
            || !self.upper_m.is_finite()
            || self.lower_m > self.upper_m
        {
            return Err("slider target and ordered travel limits must be finite".into());
        }
        if !(self.lower_m..=self.upper_m).contains(&state.position_m)
            || !state.speed_m_s.is_finite()
        {
            return Err("slider state must be finite and within the travel limits".into());
        }
        if !dt.is_finite() || dt <= 0.0 || !force_n.is_finite() {
            return Err("slider needs a finite positive step and finite applied force".into());
        }
        Ok(())
    }

    /// Backward Euler for an elastic drive, damping and a held axial force.
    pub fn advance(self, state: SliderState, dt: f64, force_n: f64) -> Result<SliderState, String> {
        self.validate_input(state, dt, force_n)?;
        if self.lower_m == self.upper_m {
            return Ok(SliderState {
                position_m: self.lower_m,
                speed_m_s: 0.0,
            });
        }

        let mut speed = state.speed_m_s;
        if state.position_m == self.lower_m {
            speed = speed.max(0.0);
        } else if state.position_m == self.upper_m {
            speed = speed.min(0.0);
        }
        let effective_mass =
            (self.stiffness_n_m * dt).mul_add(dt, self.mass_kg + self.damping_n_s_m * dt);
        let net_force = if self.stiffness_n_m == 0.0 {
            force_n
        } else {
            self.stiffness_n_m
                .mul_add(self.target_m - state.position_m, force_n)
        };
        let impulse = net_force * dt;
        if !effective_mass.is_finite() || !impulse.is_finite() {
            return Err("slider step produced an unrepresentable impulse or effective mass".into());
        }
        let mut speed_m_s = speed.mul_add(self.mass_kg / effective_mass, impulse / effective_mass);
        let free_position = speed_m_s.mul_add(dt, state.position_m);
        if !free_position.is_finite() || !speed_m_s.is_finite() {
            return Err("slider step produced an unrepresentable state".into());
        }
        let position_m = free_position.clamp(self.lower_m, self.upper_m);
        if position_m == self.lower_m {
            speed_m_s = speed_m_s.max(0.0);
        } else if position_m == self.upper_m {
            speed_m_s = speed_m_s.min(0.0);
        }
        Ok(SliderState {
            position_m,
            speed_m_s,
        })
    }
}

/// A mesh at a reference position on a slider. The signed axis is fixed in world space for the substep.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshSlider {
    pub mesh_index: usize,
    pub axis: Vec3,
    pub reference_position_m: f64,
    pub parameters: SliderParameters,
}

impl ContactJoint for MeshSlider {
    type State = SliderState;

    fn mesh_index(&self) -> usize {
        self.mesh_index
    }

    fn bounds(&self) -> (f64, f64) {
        (self.parameters.lower_m, self.parameters.upper_m)
    }

    fn coordinate(state: SliderState) -> f64 {
        state.position_m
    }

    fn advance(&self, state: SliderState, dt: f64, force: f64) -> Result<SliderState, String> {
        self.parameters.advance(state, dt, force)
    }

    fn place_mesh(
        &self,
        mesh: &MeshCollider,
        axis: Vec3,
        position: f64,
        speed: f64,
    ) -> Result<MeshCollider, String> {
        mesh.slid_along(axis, position - self.reference_position_m, speed)
    }

    fn project_reaction(&self, _: &MeshCollider, reaction: MeshReaction, axis: Vec3) -> f64 {
        axis.dot(reaction.force_n)
    }
}

/// Meshes supply the end-of-substep carrier poses and prescribed carrier velocities.
/// Static obstacles can share the mesh slice without an attached slider.
#[derive(Clone, Copy, Debug)]
pub struct RodSliderScene<'a> {
    pub colliders: &'a [Collider],
    pub meshes: &'a [MeshCollider],
    pub sliders: &'a [MeshSlider],
    /// Additional axial loads in newtons, in slider order.
    pub external_forces_n: &'a [f64],
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct SliderCouplingOptions {
    pub max_trials: usize,
    /// Maximum difference between the contact pose and the pose predicted by the contact load.
    pub tolerance_m: f64,
    pub trust_radius_m: f64,
}

impl Default for SliderCouplingOptions {
    fn default() -> Self {
        Self {
            max_trials: 24,
            tolerance_m: 1e-6,
            trust_radius_m: 0.002,
        }
    }
}

impl SliderCouplingOptions {
    pub(crate) fn validate_step(self, config: StepConfig) -> Result<(), String> {
        config.validate()?;
        if config.substeps != 1 {
            return Err("slider coupling requires one physics substep per call".into());
        }
        if self.max_trials == 0
            || !self.tolerance_m.is_finite()
            || self.tolerance_m <= 0.0
            || !self.trust_radius_m.is_finite()
            || self.trust_radius_m <= 0.0
        {
            return Err(
                "slider coupling requires positive trial budget, tolerance and trust radius".into(),
            );
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SliderStep {
    pub rod: RodDiagnostics,
    /// Contact forces acting on the meshes, projected onto the signed axes, in newtons.
    pub contact_forces_n: Vec<f64>,
    pub residual_m: f64,
    pub trials: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SliderOutcome {
    Advanced(SliderStep),
    /// The report describes the best attempt. The rod and slider states remain unchanged.
    Rejected(SliderStep),
}

/// Solve one substep with end-pose contact and the matching axial reaction on each joint.
/// Errors and budget exhaustion leave the rod and every slider at their entry states.
pub fn step_rod_sliders(
    rod: &mut Rod,
    states: &mut [SliderState],
    config: StepConfig,
    scene: RodSliderScene<'_>,
    options: SliderCouplingOptions,
) -> Result<SliderOutcome, String> {
    options.validate_step(config)?;
    let prepared = prepare_rod_sliders(states, config, scene)?;
    step_prepared_rod_sliders(rod, states, config, scene, options, prepared)
}

pub(crate) fn prepare_rod_sliders(
    states: &[SliderState],
    config: StepConfig,
    scene: RodSliderScene<'_>,
) -> Result<Vec<Vec3>, String> {
    if states.len() != scene.sliders.len() || states.len() != scene.external_forces_n.len() {
        return Err(
            "slider attachments, states and external forces must have equal lengths".into(),
        );
    }
    let mut used = vec![false; scene.meshes.len()];
    let mut axes = Vec::with_capacity(states.len());
    for (index, slider) in scene.sliders.iter().enumerate() {
        let slot = used
            .get_mut(slider.mesh_index)
            .ok_or("slider mesh index is out of range")?;
        if std::mem::replace(slot, true) {
            return Err("each slider needs its own mesh index".into());
        }
        if !slider.reference_position_m.is_finite() {
            return Err("slider reference position must be finite".into());
        }
        axes.push(
            slider
                .axis
                .normalized()
                .ok_or("slider axis must be finite and nonzero")?,
        );
        slider.parameters.validate_input(
            states[index],
            config.dt,
            scene.external_forces_n[index],
        )?;
    }
    Ok(axes)
}

pub(crate) fn step_prepared_rod_sliders(
    rod: &mut Rod,
    states: &mut [SliderState],
    config: StepConfig,
    scene: RodSliderScene<'_>,
    options: SliderCouplingOptions,
    axes: Vec<Vec3>,
) -> Result<SliderOutcome, String> {
    let pose = scene
        .sliders
        .iter()
        .zip(states.iter())
        .zip(scene.external_forces_n)
        .map(|((slider, &state), &force)| {
            slider
                .advance(state, config.dt, force)
                .map(|updated| updated.position_m)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut exchange = Exchange {
        colliders: scene.colliders,
        base_meshes: scene.meshes,
        joints: scene.sliders,
        loads: scene.external_forces_n,
        config,
        initial_rod: rod,
        initial_states: states,
        axes,
        meshes: scene.meshes.to_vec(),
        trials: 0,
    };
    let best = exchange.search(
        pose,
        options.max_trials,
        options.tolerance_m,
        options.trust_radius_m,
        1e-6,
    )?;
    let report = SliderStep {
        rod: best.diagnostics,
        contact_forces_n: best.reactions,
        residual_m: best.error,
        trials: exchange.trials,
    };
    if best.error > options.tolerance_m {
        return Ok(SliderOutcome::Rejected(report));
    }
    states.copy_from_slice(&best.states);
    *rod = best.rod;
    Ok(SliderOutcome::Advanced(report))
}
