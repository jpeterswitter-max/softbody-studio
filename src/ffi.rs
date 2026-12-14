use crate::batch::{Batch, BatchExecutor};
use crate::cloth::{Cloth, ClothMaterial};
use crate::coupling::{
    CouplingOptions, CouplingOutcome, MeshHinge, RodHingeScene, step_rod_hinges_with_prediction,
    step_rod_hinges_with_status,
};
use crate::hinge::{HingeParameters, HingeState};
use crate::rod::{
    MeshReaction, Rod, RodAxialRollingState, RodDiagnostics, RodMaterial, RodSelfContact,
};
use crate::solid::{
    InterfacePoint, InterfaceReading, PlaneContact, PlaneReaction, ProjectedReading, Solid,
    SolidAccuracyOutcome, SolidAccuracyRejection, SolidAccuracyStats, SolidAdaptiveOptions,
    SolidAdaptiveOutcome, SolidAdaptiveRejection, SolidAdaptiveStats, SolidDiagnostics,
    SolidElasticity, SolidElementResponse, SolidInterface, SolidMaterial, SolidMeshContact,
    SolidModel, SolidSolver, SolidVolumeOutcome, SolidVolumeRejection, SolidVolumeStats,
    validate_solid_accuracy_config, validate_solid_adaptive_config,
    validate_solid_mesh_adaptive_config, validate_solid_volume_config,
};
use crate::{Collider, MeshCollider, StepConfig, TriangleMesh, Vec3};
use std::cell::RefCell;
use std::ffi::{CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr::{copy_nonoverlapping, null, null_mut};
use std::slice;
use std::sync::Arc;

mod sliders;

#[derive(Clone)]
enum World {
    Rod(Box<Rod>),
    Cloth(Box<Cloth>),
    Solid(Box<Solid>),
}

#[derive(Clone, Copy)]
#[repr(C)]
struct RodOptions {
    axial_stiffness_n: f64,
    bending_stiffness_nm2: f64,
    radius_m: f64,
}

impl From<RodOptions> for RodMaterial {
    fn from(options: RodOptions) -> Self {
        Self {
            axial_stiffness_n: options.axial_stiffness_n,
            bending_stiffness_nm2: options.bending_stiffness_nm2,
            radius_m: options.radius_m,
        }
    }
}

impl From<RodMaterial> for RodOptions {
    fn from(material: RodMaterial) -> Self {
        Self {
            axial_stiffness_n: material.axial_stiffness_n,
            bending_stiffness_nm2: material.bending_stiffness_nm2,
            radius_m: material.radius_m,
        }
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
struct ClothOptions {
    area_density: f64,
    stretch_compliance: f64,
    shear_compliance: f64,
    bend_compliance: f64,
    collision_radius: f64,
}

impl From<ClothOptions> for ClothMaterial {
    fn from(options: ClothOptions) -> Self {
        Self {
            area_density: options.area_density,
            stretch_compliance: options.stretch_compliance,
            shear_compliance: options.shear_compliance,
            bend_compliance: options.bend_compliance,
            collision_radius: options.collision_radius,
        }
    }
}

impl From<ClothMaterial> for ClothOptions {
    fn from(material: ClothMaterial) -> Self {
        Self {
            area_density: material.area_density,
            stretch_compliance: material.stretch_compliance,
            shear_compliance: material.shear_compliance,
            bend_compliance: material.bend_compliance,
            collision_radius: material.collision_radius,
        }
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
struct SolidOptions {
    density_kg_m3: f64,
    young_modulus_pa: f64,
    poisson_ratio: f64,
    radius_m: f64,
}

impl From<SolidOptions> for SolidMaterial {
    fn from(options: SolidOptions) -> Self {
        Self {
            density_kg_m3: options.density_kg_m3,
            young_modulus_pa: options.young_modulus_pa,
            poisson_ratio: options.poisson_ratio,
            radius_m: options.radius_m,
        }
    }
}

impl From<SolidMaterial> for SolidOptions {
    fn from(material: SolidMaterial) -> Self {
        Self {
            density_kg_m3: material.density_kg_m3,
            young_modulus_pa: material.young_modulus_pa,
            poisson_ratio: material.poisson_ratio,
            radius_m: material.radius_m,
        }
    }
}

#[repr(C)]
struct Shape {
    tag: u32,
    vector: Vec3,
    parameter: f64,
    friction: f64,
}

type MeshHandle = Arc<TriangleMesh>;

#[repr(C)]
struct MeshInstance {
    mesh: *const MeshHandle,
    translation: Vec3,
    rotation_wxyz: [f64; 4],
    friction: f64,
    normal_compliance: f64,
}

#[repr(C)]
struct MovingMeshInstance {
    pose: MeshInstance,
    linear_velocity: Vec3,
    angular_velocity: Vec3,
}

#[repr(C)]
struct CoupledHinge {
    mesh_index: usize,
    pivot: Vec3,
    axis: Vec3,
    reference_angle_rad: f64,
    parameters: HingeParameters,
    state: HingeState,
    external_torque_nm: f64,
}

impl CoupledHinge {
    fn attachment(&self) -> MeshHinge {
        MeshHinge {
            mesh_index: self.mesh_index,
            pivot: self.pivot,
            axis: self.axis,
            reference_angle_rad: self.reference_angle_rad,
            parameters: self.parameters,
        }
    }
}

#[repr(C)]
struct CoupledHingeResult {
    state: HingeState,
    contact_torque_nm: f64,
}

#[repr(C)]
struct CoupledInput {
    targets: *const Vec3,
    target_count: usize,
    colliders: *const Shape,
    collider_count: usize,
    meshes: *const MovingMeshInstance,
    mesh_count: usize,
    mesh_offsets: *const usize,
    hinges: *const CoupledHinge,
    hinge_count: usize,
    hinge_offsets: *const usize,
    offset_count: usize,
}

#[repr(C)]
struct CoupledOptions {
    max_trials: usize,
    tolerance_rad: f64,
    trust_radius_rad: f64,
    require_convergence: i32,
}

#[derive(Default)]
#[repr(C)]
struct CoupledWorldResult {
    residual_rad: f64,
    trials: usize,
    accepted: i32,
    converged: i32,
}

#[repr(C)]
struct CoupledHingeBlockHingeResult {
    last_result: CoupledHingeResult,
    mean_contact_torque_nm: f64,
}

#[derive(Default)]
#[repr(C)]
struct CoupledHingeBlockWorldResult {
    last_result: CoupledWorldResult,
    steps_completed: usize,
    total_trials: usize,
}

#[derive(Default)]
#[repr(C)]
struct PredictedCoupledHingeBlockWorldResult {
    block: CoupledHingeBlockWorldResult,
    predictions_attempted: usize,
    predictions_accepted: usize,
    max_accepted_residual_rad: f64,
}

enum CoupledOutput {
    Single(*mut CoupledHingeResult, *mut CoupledWorldResult),
    Block(
        *mut CoupledHingeBlockHingeResult,
        *mut CoupledHingeBlockWorldResult,
    ),
    Predicted(
        *mut CoupledHingeBlockHingeResult,
        *mut PredictedCoupledHingeBlockWorldResult,
    ),
}

impl CoupledOutput {
    fn validate(&self, hinge_count: usize, world_count: usize) -> Result<(), String> {
        match *self {
            Self::Single(hinges, worlds) => {
                validate_buffer(hinges, hinge_count)?;
                validate_buffer(worlds, world_count)
            }
            Self::Block(hinges, worlds) => {
                validate_buffer(hinges, hinge_count)?;
                validate_buffer(worlds, world_count)
            }
            Self::Predicted(hinges, worlds) => {
                validate_buffer(hinges, hinge_count)?;
                validate_buffer(worlds, world_count)
            }
        }
    }

    unsafe fn write_world(&self, index: usize, row: PredictedCoupledHingeBlockWorldResult) {
        match *self {
            Self::Single(_, worlds) => unsafe { worlds.add(index).write(row.block.last_result) },
            Self::Block(_, worlds) => unsafe { worlds.add(index).write(row.block) },
            Self::Predicted(_, worlds) => unsafe { worlds.add(index).write(row) },
        }
    }

    unsafe fn write_hinge(&self, index: usize, row: CoupledHingeBlockHingeResult) {
        match *self {
            Self::Single(hinges, _) => unsafe { hinges.add(index).write(row.last_result) },
            Self::Block(hinges, _) | Self::Predicted(hinges, _) => unsafe {
                hinges.add(index).write(row)
            },
        }
    }
}

struct CoupledRun {
    world_result: PredictedCoupledHingeBlockWorldResult,
    states: Vec<HingeState>,
    candidate_torques: Vec<f64>,
    mean_torques: Vec<f64>,
    last_diagnostics: Option<Diagnostics>,
}

struct CoupledBlockSelection {
    steps: usize,
    active_worlds: *const u8,
    active_count: usize,
    previous_contact_torques: Option<(*const f64, usize)>,
}

struct CoupledBlockPlan<'a> {
    config: StepConfig,
    steps: usize,
    options: CouplingOptions,
    colliders: &'a [Collider],
}

enum MeshLayout<'a> {
    Shared(&'a [MeshCollider]),
    PerWorld(&'a [MeshCollider], &'a [usize]),
}

impl<'a> MeshLayout<'a> {
    fn for_world(&self, world: usize) -> &'a [MeshCollider] {
        match self {
            Self::Shared(meshes) => meshes,
            Self::PerWorld(meshes, offsets) => &meshes[offsets[world]..offsets[world + 1]],
        }
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
struct Diagnostics {
    max_abs_stretch: f64,
    max_bend_error_rad: f64,
    max_penetration_m: f64,
    active_contacts: usize,
    peak_tension_n: f64,
    peak_contact_force_n: f64,
}

impl Diagnostics {
    fn empty(world: &World) -> Self {
        let (tension, contact) = match world {
            World::Rod(_) => (0.0, 0.0),
            World::Cloth(_) => (f64::NAN, f64::NAN),
            World::Solid(solid) => return solid.diagnostics().into(),
        };
        Self {
            max_abs_stretch: 0.0,
            max_bend_error_rad: 0.0,
            max_penetration_m: 0.0,
            active_contacts: 0,
            peak_tension_n: tension,
            peak_contact_force_n: contact,
        }
    }
}

impl From<RodDiagnostics> for Diagnostics {
    fn from(values: RodDiagnostics) -> Self {
        Self {
            max_abs_stretch: values.max_abs_stretch_strain,
            max_bend_error_rad: values.max_bend_error_rad,
            max_penetration_m: values.max_penetration_m,
            active_contacts: values.active_contacts,
            peak_tension_n: values.peak_tension_n,
            peak_contact_force_n: values.peak_contact_force_n,
        }
    }
}

impl From<SolidDiagnostics> for Diagnostics {
    fn from(values: SolidDiagnostics) -> Self {
        Self {
            max_abs_stretch: values.max_abs_stretch,
            max_bend_error_rad: 0.0,
            max_penetration_m: values.max_penetration_m,
            active_contacts: values.active_contacts,
            peak_tension_n: f64::NAN,
            peak_contact_force_n: f64::NAN,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
struct SolidReport {
    max_abs_stretch: f64,
    max_abs_green_strain: f64,
    max_abs_volume_change: f64,
    min_volume_ratio: f64,
    max_penetration_m: f64,
    active_contacts: usize,
}

impl From<SolidDiagnostics> for SolidReport {
    fn from(values: SolidDiagnostics) -> Self {
        Self {
            max_abs_stretch: values.max_abs_stretch,
            max_abs_green_strain: values.max_abs_green_strain,
            max_abs_volume_change: values.max_abs_volume_change,
            min_volume_ratio: values.min_volume_ratio,
            max_penetration_m: values.max_penetration_m,
            active_contacts: values.active_contacts,
        }
    }
}

#[derive(Clone, Copy, Default)]
#[repr(u32)]
enum SolidAdaptiveStatus {
    #[default]
    Skipped = 0,
    Advanced = 1,
    InvertedOrCollapsed = 2,
    NumericalFailure = 3,
    AccuracyTolerance = 4,
    NoValidComparison = 5,
    VolumeFloor = 6,
    MeshContactUnresolved = 7,
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct SolidAdaptiveReport {
    status: SolidAdaptiveStatus,
    attempts: usize,
    substeps: usize,
}

impl SolidAdaptiveReport {
    fn new(status: SolidAdaptiveStatus, stats: SolidAdaptiveStats) -> Self {
        Self {
            status,
            attempts: stats.attempts,
            substeps: stats.substeps,
        }
    }
}

#[repr(C)]
struct SolidAccuracyReport {
    status: SolidAdaptiveStatus,
    attempts: usize,
    substeps: usize,
    comparisons: usize,
    estimated_position_error_m: f64,
}

impl SolidAccuracyReport {
    fn new(status: SolidAdaptiveStatus, stats: SolidAccuracyStats) -> Self {
        Self {
            status,
            attempts: stats.attempts,
            substeps: stats.substeps,
            comparisons: stats.comparisons,
            estimated_position_error_m: stats.estimated_position_error_m.unwrap_or(f64::NAN),
        }
    }
}

impl Default for SolidAccuracyReport {
    fn default() -> Self {
        Self {
            status: SolidAdaptiveStatus::Skipped,
            attempts: 0,
            substeps: 0,
            comparisons: 0,
            estimated_position_error_m: f64::NAN,
        }
    }
}

#[repr(C)]
struct SolidVolumeReport {
    adaptive: SolidAccuracyReport,
    volume_projections: usize,
    minimum_substep_volume_ratio: f64,
}

impl SolidVolumeReport {
    fn new(status: SolidAdaptiveStatus, stats: SolidVolumeStats) -> Self {
        Self {
            adaptive: SolidAccuracyReport {
                status,
                attempts: stats.attempts,
                substeps: stats.substeps,
                comparisons: stats.comparisons,
                estimated_position_error_m: stats.estimated_position_error_m.unwrap_or(f64::NAN),
            },
            volume_projections: stats.volume_projections,
            minimum_substep_volume_ratio: stats.minimum_substep_volume_ratio.unwrap_or(f64::NAN),
        }
    }

    fn from_attempt(
        attempt: Result<SolidVolumeOutcome, String>,
    ) -> (Self, Option<SolidDiagnostics>) {
        match attempt {
            Ok(SolidVolumeOutcome::Advanced { diagnostics, stats }) => (
                Self::new(SolidAdaptiveStatus::Advanced, stats),
                Some(diagnostics),
            ),
            Ok(SolidVolumeOutcome::Rejected { reason, stats, .. }) => {
                let status = match reason {
                    SolidVolumeRejection::VolumeFloorUnsatisfied => {
                        SolidAdaptiveStatus::VolumeFloor
                    }
                    SolidVolumeRejection::InvertedOrCollapsed => {
                        SolidAdaptiveStatus::InvertedOrCollapsed
                    }
                    SolidVolumeRejection::NumericalFailure => SolidAdaptiveStatus::NumericalFailure,
                    SolidVolumeRejection::AccuracyToleranceExhausted => {
                        SolidAdaptiveStatus::AccuracyTolerance
                    }
                    SolidVolumeRejection::NoValidComparison => {
                        SolidAdaptiveStatus::NoValidComparison
                    }
                    SolidVolumeRejection::MeshContactUnresolved => {
                        SolidAdaptiveStatus::MeshContactUnresolved
                    }
                };
                (Self::new(status, stats), None)
            }
            Err(_) => (
                Self {
                    adaptive: SolidAccuracyReport {
                        status: SolidAdaptiveStatus::NumericalFailure,
                        ..Default::default()
                    },
                    ..Default::default()
                },
                None,
            ),
        }
    }
}

impl Default for SolidVolumeReport {
    fn default() -> Self {
        Self {
            adaptive: SolidAccuracyReport::default(),
            volume_projections: 0,
            minimum_substep_volume_ratio: f64::NAN,
        }
    }
}

struct Handle {
    identity: Arc<()>,
    worlds: Batch<World>,
    diagnostics: Vec<Diagnostics>,
    anchors: Vec<usize>,
    initial_targets: Vec<Vec3>,
    vertices: usize,
    threads: usize,
    executor: Option<BatchExecutor>,
}

struct Checkpoint {
    identity: Arc<()>,
    worlds: Batch<World>,
    diagnostics: Vec<Diagnostics>,
}

fn rolling_state(world: &World) -> Result<&[RodAxialRollingState], String> {
    let World::Rod(rod) = world else {
        return Err("axial rolling is available for rod batches".into());
    };
    rod.axial_rolling()
        .ok_or_else(|| "axial rolling must be enabled in every world".into())
}

fn torsion_strains(world: &World) -> Result<&[f64], String> {
    let World::Rod(rod) = world else {
        return Err("elastic torsion is available for rod batches".into());
    };
    rod.elastic_torsion_strains()
        .ok_or_else(|| "elastic torsion must be enabled in every world".into())
}

fn run_batch<W: Send, T: Send>(
    batch: &mut Batch<W>,
    threads: usize,
    executor: Option<&mut BatchExecutor>,
    operation: impl Fn(usize, &mut W) -> T + Sync,
) -> Result<Vec<T>, String> {
    if let Some(executor) = executor {
        batch.run_with_executor(executor, operation)
    } else {
        batch.run(threads, operation)
    }
}

fn validate_pins(pins: &[usize], vertices: usize) -> Result<(), String> {
    let mut sorted_pins = pins.to_vec();
    sorted_pins.sort_unstable();
    if sorted_pins.last().is_some_and(|&pin| pin >= vertices)
        || sorted_pins.windows(2).any(|pair| pair[0] == pair[1])
    {
        return Err("pins must be distinct vertex indices".into());
    }
    Ok(())
}

impl Handle {
    fn new(
        pins: &[usize],
        vertices: usize,
        world_count: usize,
        threads: usize,
        create_worlds: impl FnOnce() -> Result<Batch<World>, String>,
    ) -> Result<Self, String> {
        if world_count == 0 || threads == 0 {
            return Err("world and thread counts must be positive".into());
        }
        if world_count.checked_mul(vertices).is_none()
            || world_count.checked_mul(pins.len()).is_none()
        {
            return Err("batch dimensions exceed the supported size".into());
        }
        validate_pins(pins, vertices)?;
        let worlds = create_worlds()?;
        let first = &worlds.worlds()[0];
        let diagnostics = vec![Diagnostics::empty(first); world_count];
        let positions = match first {
            World::Rod(rod) => rod.positions(),
            World::Cloth(cloth) => cloth.positions(),
            World::Solid(solid) => solid.positions(),
        };
        let initial_targets = pins.iter().map(|&pin| positions[pin]).collect();
        Ok(Self {
            identity: Arc::new(()),
            worlds,
            diagnostics,
            anchors: pins.to_vec(),
            initial_targets,
            vertices,
            threads,
            executor: None,
        })
    }

    fn reset(&mut self, world: usize) -> Result<(), String> {
        if world == usize::MAX {
            return self.reset_selected(&[]);
        }
        let body = self
            .worlds
            .worlds_mut()
            .get_mut(world)
            .ok_or("world index out of range")?;
        Self::reset_world(
            body,
            &mut self.diagnostics[world],
            &self.anchors,
            &self.initial_targets,
        )
    }

    fn reset_selected(&mut self, active_worlds: &[u8]) -> Result<(), String> {
        for (index, (body, diagnostics)) in self
            .worlds
            .worlds_mut()
            .iter_mut()
            .zip(&mut self.diagnostics)
            .enumerate()
        {
            if active_worlds.is_empty() || active_worlds[index] == 1 {
                Self::reset_world(body, diagnostics, &self.anchors, &self.initial_targets)?;
            }
        }
        Ok(())
    }

    fn reset_world(
        body: &mut World,
        diagnostics: &mut Diagnostics,
        anchors: &[usize],
        initial_targets: &[Vec3],
    ) -> Result<(), String> {
        match body {
            World::Rod(rod) => {
                for (&pin, &target) in anchors.iter().zip(initial_targets) {
                    rod.set_anchor(pin, Some(target))?;
                }
                rod.reset();
            }
            World::Cloth(cloth) => cloth.reset(),
            World::Solid(solid) => solid.reset(),
        }
        *diagnostics = Diagnostics::empty(body);
        Ok(())
    }

    fn stage_materials<T: Copy + Send, S: Send>(
        &mut self,
        materials: &[T],
        active_worlds: &[u8],
        kind: &str,
        rebuild: impl Fn(&World, T) -> Result<S, String> + Sync,
    ) -> Result<Vec<(usize, S)>, String> {
        let worlds = self.worlds.worlds();
        let selected =
            worlds
                .iter()
                .zip(materials)
                .enumerate()
                .filter_map(|(index, (world, &material))| {
                    (active_worlds.is_empty() || active_worlds[index] == 1)
                        .then_some((index, world, material))
                });
        let stage = |(index, world, material): (usize, &World, T)| {
            rebuild(world, material)
                .map(|replacement| (index, replacement))
                .map_err(|error| format!("world {index} {kind} material: {error}"))
        };
        if let Some(executor) = self.executor.as_mut().filter(|_| {
            self.threads > 1
                && if active_worlds.is_empty() {
                    worlds.len() > 1
                } else {
                    active_worlds
                        .iter()
                        .filter(|&&active| active == 1)
                        .nth(1)
                        .is_some()
                }
        }) {
            let mut tasks = Batch::new(selected.collect())?;
            // Drain the workers and check results in original index order before
            // committing any world. This also keeps the first reported error stable.
            tasks
                .run_with_executor(executor, |_, task| stage(*task))?
                .into_iter()
                .collect()
        } else {
            selected.map(stage).collect()
        }
    }

    fn reset_materials<T: Copy + Send>(
        &mut self,
        materials: &[T],
        active_worlds: &[u8],
        kind: &str,
        rebuild: impl Fn(&World, T) -> Result<World, String> + Sync,
    ) -> Result<(), String> {
        for (index, world) in self.stage_materials(materials, active_worlds, kind, rebuild)? {
            self.diagnostics[index] = Diagnostics::empty(&world);
            self.worlds.worlds_mut()[index] = world;
        }
        Ok(())
    }

    fn validate_rolling_layout(&self, count: usize) -> Result<usize, String> {
        let worlds = self.worlds.worlds();
        let edge_count = rolling_state(&worlds[0])?.len();
        if count != edge_count * worlds.len() {
            return Err("axial rolling buffers need one sample per world and rod edge".into());
        }
        for world in &worlds[1..] {
            if rolling_state(world)?.len() != edge_count {
                return Err(
                    "axial rolling requires identical rod topology across the batch".into(),
                );
            }
        }
        Ok(edge_count)
    }

    fn step(
        &mut self,
        config: StepConfig,
        targets: &[Vec3],
        colliders: &[Collider],
        mesh_layout: MeshLayout<'_>,
    ) -> Result<(), String> {
        config.validate()?;
        let meshes = match &mesh_layout {
            MeshLayout::Shared(meshes) | MeshLayout::PerWorld(meshes, _) => *meshes,
        };
        if matches!(self.worlds.worlds()[0], World::Solid(_)) {
            Solid::validate_meshes(meshes)?;
            if !meshes.is_empty() {
                for (index, world) in self.worlds.worlds().iter().enumerate() {
                    let World::Solid(solid) = world else {
                        unreachable!("solid batches share a body type");
                    };
                    solid
                        .validate_mesh_contact_meshes(mesh_layout.for_world(index))
                        .map_err(|error| format!("world {index}: {error}"))?;
                }
            }
        } else {
            let h = config.dt / config.substeps as f64;
            let inverse_h_squared = (h * h).recip();
            if meshes
                .iter()
                .any(|mesh| !(mesh.normal_compliance() * inverse_h_squared).is_finite())
            {
                return Err("mesh compliance is too large for the physics substep".into());
            }
        }
        let anchors = &self.anchors;
        self.validate_targets(targets)?;
        let results = run_batch(
            &mut self.worlds,
            self.threads,
            self.executor.as_mut(),
            |world, body| {
                let start = world * anchors.len();
                let world_targets = if targets.is_empty() {
                    &[]
                } else {
                    &targets[start..start + anchors.len()]
                };
                let meshes = mesh_layout.for_world(world);
                match body {
                    World::Rod(rod) => {
                        for (&anchor, &target) in anchors.iter().zip(world_targets) {
                            rod.set_anchor(anchor, Some(target))?;
                        }
                        rod.step_with_meshes(config, colliders, meshes)
                            .map(Diagnostics::from)
                    }
                    World::Cloth(cloth) => {
                        for (&anchor, &target) in anchors.iter().zip(world_targets) {
                            cloth.set_anchor(anchor, target)?;
                        }
                        let values = cloth.step_with_meshes(config, colliders, meshes)?;
                        Ok(Diagnostics {
                            max_abs_stretch: values.max_stretch_error,
                            max_bend_error_rad: values.max_bend_error_radians,
                            max_penetration_m: values.max_penetration,
                            active_contacts: values.contact_vertices,
                            peak_tension_n: f64::NAN,
                            peak_contact_force_n: f64::NAN,
                        })
                    }
                    World::Solid(solid) => {
                        let targets = anchors
                            .iter()
                            .copied()
                            .zip(world_targets.iter().copied())
                            .collect::<Vec<_>>();
                        solid
                            .step_with_targets_and_meshes(config, colliders, &targets, meshes)
                            .map(Diagnostics::from)
                    }
                }
            },
        )?;
        let mut failure = None;
        for (world, result) in results.into_iter().enumerate() {
            match result {
                Ok(values) => self.diagnostics[world] = values,
                Err(error) => {
                    failure.get_or_insert_with(|| format!("world {world}: {error}"));
                }
            }
        }
        failure.map_or(Ok(()), Err)
    }

    fn validate_targets(&self, targets: &[Vec3]) -> Result<(), String> {
        if !targets.is_empty()
            && (targets.len() != self.worlds.worlds().len() * self.anchors.len()
                || targets.iter().any(|point| !point.is_finite()))
        {
            return Err("targets must contain one finite position per anchor and world".into());
        }
        Ok(())
    }

    fn select_solid_option<T: Copy>(
        &mut self,
        active_worlds: &[u8],
        option: T,
        wrong_body: &str,
        validate: impl Fn(&Solid, T) -> Result<(), String>,
        commit: impl Fn(&mut Solid, T),
    ) -> Result<(), String> {
        for (index, body) in self.worlds.worlds().iter().enumerate() {
            let World::Solid(solid) = body else {
                return Err(wrong_body.into());
            };
            if active_worlds.get(index) != Some(&0) {
                validate(solid, option).map_err(|error| format!("world {index}: {error}"))?;
            }
        }
        for (index, body) in self.worlds.worlds_mut().iter_mut().enumerate() {
            if active_worlds.get(index) != Some(&0) {
                let World::Solid(solid) = body else {
                    unreachable!("preflight checked the batch body types");
                };
                commit(solid, option);
            }
        }
        Ok(())
    }

    fn run_solid_adaptive<T: Default + Send>(
        &mut self,
        targets: &[Vec3],
        colliders: &[Collider],
        mesh_layout: MeshLayout<'_>,
        active_worlds: &[u8],
        operation: impl Fn(
            &mut Solid,
            &[(usize, Vec3)],
            &[MeshCollider],
        ) -> (T, Option<SolidDiagnostics>)
        + Sync,
        mut publish: impl FnMut(usize, T),
    ) -> Result<(), String> {
        for (world, body) in self.worlds.worlds().iter().enumerate() {
            let World::Solid(solid) = body else {
                return Err("solid adaptive stepping requires a solid batch".into());
            };
            if active_worlds.get(world) != Some(&0) {
                solid
                    .validate_colliders(colliders)
                    .map_err(|error| format!("world {world}: {error}"))?;
                solid
                    .validate_mesh_contact_meshes(mesh_layout.for_world(world))
                    .map_err(|error| format!("world {world}: {error}"))?;
            }
        }
        let anchors = &self.anchors;
        let results = run_batch(
            &mut self.worlds,
            self.threads,
            self.executor.as_mut(),
            |world, body| {
                if active_worlds.get(world) == Some(&0) {
                    return (T::default(), None);
                }
                let World::Solid(solid) = body else {
                    unreachable!("preflight checked the batch body types");
                };
                let start = world * anchors.len();
                let row = if targets.is_empty() {
                    &[]
                } else {
                    &targets[start..start + anchors.len()]
                };
                let targets: Vec<_> = anchors.iter().copied().zip(row.iter().copied()).collect();
                operation(solid, &targets, mesh_layout.for_world(world))
            },
        )?;
        for (world, (report, diagnostics)) in results.into_iter().enumerate() {
            if let Some(diagnostics) = diagnostics {
                self.diagnostics[world] = diagnostics.into();
            }
            publish(world, report);
        }
        Ok(())
    }

    fn vertex_force_length(&self) -> Result<usize, String> {
        // The handle validates worlds * vertices at construction.
        (self.worlds.worlds().len() * self.vertices)
            .checked_mul(3)
            .ok_or_else(|| "external vertex force buffer length overflow".into())
    }

    fn mesh_reaction_count(&self) -> Result<usize, String> {
        let mut reactions = self.mesh_reaction_rows();
        let count = reactions.next().expect("batch is nonempty")?.len();
        for row in reactions {
            if row?.len() != count {
                return Err(
                    "worlds have different mesh reaction counts, use the count array".into(),
                );
            }
        }
        Ok(count)
    }

    fn mesh_reaction_rows(&self) -> impl Iterator<Item = Result<&[MeshReaction], String>> {
        self.worlds.worlds().iter().map(|world| match world {
            World::Rod(rod) => Ok(rod.mesh_reactions()),
            _ => Err("mesh reactions are available for rod batches".into()),
        })
    }
}

fn decode_shapes(shapes: &[Shape]) -> Result<Vec<Collider>, String> {
    shapes
        .iter()
        .map(|shape| match shape.tag {
            1 => Collider::plane(shape.vector, shape.parameter, shape.friction),
            2 => Collider::sphere(shape.vector, shape.parameter, shape.friction),
            _ => Err("unknown collider type".into()),
        })
        .collect()
}

// The caller keeps embedded mesh handles live until the step returns.
unsafe fn decode_mesh(instance: &MeshInstance) -> Result<MeshCollider, String> {
    let mesh = unsafe { instance.mesh.as_ref() }.ok_or("mesh collider has no geometry")?;
    MeshCollider::with_pose(
        Arc::clone(mesh),
        instance.translation,
        instance.rotation_wxyz,
        instance.friction,
    )?
    .with_normal_compliance(instance.normal_compliance)
}

unsafe fn decode_moving_meshes(
    instances: &[MovingMeshInstance],
) -> Result<Vec<MeshCollider>, String> {
    instances
        .iter()
        .map(|instance| {
            unsafe { decode_mesh(&instance.pose) }?
                .with_velocity(instance.linear_velocity, instance.angular_velocity)
        })
        .collect()
}

fn validate_offsets(
    offsets: &[usize],
    worlds: usize,
    count: usize,
    name: &str,
) -> Result<(), String> {
    if offsets.len() != worlds + 1
        || offsets.first() != Some(&0)
        || offsets.last() != Some(&count)
        || offsets.windows(2).any(|pair| pair[0] > pair[1])
    {
        return Err(format!(
            "{name} offsets must give the start and end of every world's {name} list"
        ));
    }
    Ok(())
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn native_call<T>(failure: T, operation: impl FnOnce() -> Result<T, String>) -> T {
    let error = match catch_unwind(AssertUnwindSafe(operation)) {
        Ok(Ok(result)) => return result,
        Ok(Err(detail)) => detail,
        Err(_) => "unexpected panic in the Rust simulator".into(),
    };
    LAST_ERROR.with(|message| {
        *message.borrow_mut() = CString::new(error.replace('\0', "\\0")).unwrap();
    });
    failure
}

fn validate_buffer<T>(pointer: *const T, count: usize) -> Result<(), String> {
    if count > isize::MAX as usize / size_of::<T>()
        || (count != 0 && (pointer.is_null() || !pointer.is_aligned()))
    {
        return Err("invalid simulation buffer".into());
    }
    Ok(())
}

// Nonempty buffers and handles must remain valid for the duration of an ABI call.
unsafe fn input<'a, T>(pointer: *const T, count: usize) -> Result<&'a [T], String> {
    validate_buffer(pointer, count)?;
    if count == 0 {
        return Ok(&[]);
    }
    Ok(unsafe { slice::from_raw_parts(pointer, count) })
}

unsafe fn input_active_worlds<'a>(
    active_worlds: *const u8,
    active_world_count: usize,
    world_count: usize,
) -> Result<&'a [u8], String> {
    if active_world_count != 0 && active_world_count != world_count {
        return Err("active worlds must be one 0/1 flag per world".into());
    }
    let active_worlds = unsafe { input(active_worlds, active_world_count)? };
    if active_worlds.iter().any(|&active| active > 1) {
        return Err("active worlds must be one 0/1 flag per world".into());
    }
    Ok(active_worlds)
}

unsafe fn input_material_reset<'a, T>(
    materials: *const T,
    material_count: usize,
    active_worlds: *const u8,
    active_world_count: usize,
    world_count: usize,
    kind: &str,
) -> Result<(&'a [T], &'a [u8]), String> {
    if material_count != world_count {
        return Err(format!("{kind} materials must have one row per world"));
    }
    let active_worlds =
        unsafe { input_active_worlds(active_worlds, active_world_count, world_count)? };
    Ok((unsafe { input(materials, material_count)? }, active_worlds))
}

#[unsafe(no_mangle)]
extern "C" fn sbs_abi_version() -> u32 {
    1
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_advance_hinges(
    dt: f64,
    parameters: *const HingeParameters,
    states: *const HingeState,
    torques: *const f64,
    output: *mut HingeState,
    count: usize,
) -> i32 {
    native_call(-1, || {
        if !dt.is_finite() || dt <= 0.0 {
            return Err("hinge timestep must be positive and finite".into());
        }
        if count == 0 {
            return Ok(0);
        }
        validate_buffer(output, count)?;
        let parameters = unsafe { input(parameters, count)? };
        let states = unsafe { input(states, count)? };
        let torques = unsafe { input(torques, count)? };
        let advanced = parameters
            .iter()
            .zip(states)
            .zip(torques)
            .enumerate()
            .map(|(index, ((parameter, &state), &torque))| {
                parameter
                    .advance(state, dt, torque)
                    .map_err(|error| format!("hinge {index}: {error}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        unsafe { copy_nonoverlapping(advanced.as_ptr(), output, count) };
        Ok(0)
    })
}

#[unsafe(no_mangle)]
extern "C" fn sbs_last_error() -> *const c_char {
    LAST_ERROR.with(|message| message.borrow().as_ptr())
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_mesh_create(
    vertices: *const Vec3,
    vertex_count: usize,
    triangles: *const [usize; 3],
    triangle_count: usize,
) -> *mut MeshHandle {
    native_call(null_mut(), || {
        let vertices = unsafe { input(vertices, vertex_count)? };
        let triangles = unsafe { input(triangles, triangle_count)? };
        let mesh = TriangleMesh::new(vertices.to_vec(), triangles.to_vec())?;
        Ok(Box::into_raw(Box::new(Arc::new(mesh))))
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_mesh_destroy(mesh: *mut MeshHandle) {
    if !mesh.is_null() {
        drop(unsafe { Box::from_raw(mesh) });
    }
}

fn create_rod_world(
    rest: &[Vec3],
    mass: &[f64],
    pins: &[usize],
    material: RodOptions,
) -> Result<World, String> {
    let mut rod = Rod::new(rest.to_vec(), mass.to_vec(), material.into())?;
    for &pin in pins {
        rod.set_anchor(pin, Some(*rest.get(pin).ok_or("pin index out of range")?))?;
    }
    Ok(World::Rod(Box::new(rod)))
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_rod_create(
    rest: *const Vec3,
    mass: *const f64,
    vertices: usize,
    pins: *const usize,
    pin_count: usize,
    options: RodOptions,
    worlds: usize,
    threads: usize,
) -> *mut Handle {
    native_call(null_mut(), || {
        let rest = unsafe { input(rest, vertices)? };
        let mass = unsafe { input(mass, vertices)? };
        let pins = unsafe { input(pins, pin_count)? };
        let world = create_rod_world(rest, mass, pins, options)?;
        Handle::new(pins, vertices, worlds, threads, || {
            Batch::replicated(world, worlds)
        })
        .map(Box::new)
        .map(Box::into_raw)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_rod_create_materials(
    rest: *const Vec3,
    mass: *const f64,
    vertices: usize,
    pins: *const usize,
    pin_count: usize,
    materials: *const RodOptions,
    material_count: usize,
    worlds: usize,
    threads: usize,
) -> *mut Handle {
    native_call(null_mut(), || {
        if material_count != worlds {
            return Err("rod materials must have one row per world".into());
        }
        let rest = unsafe { input(rest, vertices)? };
        let mass = unsafe { input(mass, vertices)? };
        let pins = unsafe { input(pins, pin_count)? };
        let materials = unsafe { input(materials, material_count)? };
        Handle::new(pins, vertices, worlds, threads, || {
            let bodies = materials
                .iter()
                .enumerate()
                .map(|(index, &material)| {
                    create_rod_world(rest, mass, pins, material)
                        .map_err(|error| format!("world {index} rod material: {error}"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            Batch::new(bodies)
        })
        .map(Box::new)
        .map(Box::into_raw)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_cloth_create(
    rest: *const Vec3,
    vertices: usize,
    triangles: *const [usize; 3],
    triangle_count: usize,
    pins: *const usize,
    pin_count: usize,
    options: ClothOptions,
    worlds: usize,
    threads: usize,
) -> *mut Handle {
    native_call(null_mut(), || {
        let rest = unsafe { input(rest, vertices)? };
        let triangles = unsafe { input(triangles, triangle_count)? };
        let pins = unsafe { input(pins, pin_count)? };
        let cloth = Cloth::new(rest.to_vec(), triangles.to_vec(), pins, options.into())?;
        Handle::new(pins, vertices, worlds, threads, || {
            Batch::replicated(World::Cloth(Box::new(cloth)), worlds)
        })
        .map(Box::new)
        .map(Box::into_raw)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_cloth_create_materials(
    rest: *const Vec3,
    vertices: usize,
    triangles: *const [usize; 3],
    triangle_count: usize,
    pins: *const usize,
    pin_count: usize,
    materials: *const ClothOptions,
    material_count: usize,
    worlds: usize,
    threads: usize,
) -> *mut Handle {
    native_call(null_mut(), || {
        if material_count != worlds {
            return Err("cloth materials must have one row per world".into());
        }
        let rest = unsafe { input(rest, vertices)? };
        let triangles = unsafe { input(triangles, triangle_count)? };
        let pins = unsafe { input(pins, pin_count)? };
        let materials = unsafe { input(materials, material_count)? };
        Handle::new(pins, vertices, worlds, threads, || {
            let bodies = materials
                .iter()
                .enumerate()
                .map(|(index, &material)| {
                    Cloth::new(rest.to_vec(), triangles.to_vec(), pins, material.into())
                        .map(|cloth| World::Cloth(Box::new(cloth)))
                        .map_err(|error| format!("world {index} cloth material: {error}"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            Batch::new(bodies)
        })
        .map(Box::new)
        .map(Box::into_raw)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_solid_create(
    rest: *const Vec3,
    vertices: usize,
    tetrahedra: *const [usize; 4],
    tet_count: usize,
    pins: *const usize,
    pin_count: usize,
    material: SolidOptions,
    worlds: usize,
    threads: usize,
) -> *mut Handle {
    native_call(null_mut(), || {
        let rest = unsafe { input(rest, vertices)? };
        let tetrahedra = unsafe { input(tetrahedra, tet_count)? };
        let pins = unsafe { input(pins, pin_count)? };
        Handle::new(pins, vertices, worlds, threads, || {
            let solid = Solid::new(rest.to_vec(), tetrahedra.to_vec(), pins, material.into())?;
            Batch::replicated(World::Solid(Box::new(solid)), worlds)
        })
        .map(Box::new)
        .map(Box::into_raw)
    })
}

fn solid_material_worlds(
    model: &SolidModel,
    materials: &[SolidOptions],
) -> Result<Batch<World>, String> {
    let bodies = materials
        .iter()
        .enumerate()
        .map(|(index, &material)| {
            model
                .with_material(material.into())
                .map(|model| World::Solid(Box::new(model.instantiate())))
                .map_err(|error| format!("world {index} solid material: {error}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Batch::new(bodies)
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_solid_create_materials(
    rest: *const Vec3,
    vertices: usize,
    tetrahedra: *const [usize; 4],
    tet_count: usize,
    pins: *const usize,
    pin_count: usize,
    materials: *const SolidOptions,
    material_count: usize,
    worlds: usize,
    threads: usize,
) -> *mut Handle {
    native_call(null_mut(), || {
        if material_count != worlds {
            return Err("solid materials must have one row per world".into());
        }
        let rest = unsafe { input(rest, vertices)? };
        let tetrahedra = unsafe { input(tetrahedra, tet_count)? };
        let pins = unsafe { input(pins, pin_count)? };
        let materials = unsafe { input(materials, material_count)? };
        Handle::new(pins, vertices, worlds, threads, || {
            let model = SolidModel::new(
                rest.to_vec(),
                tetrahedra.to_vec(),
                pins,
                materials[0].into(),
            )
            .map_err(|error| format!("world 0 solid material: {error}"))?;
            solid_material_worlds(&model, materials)
        })
        .map(Box::new)
        .map(Box::into_raw)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_solid_model_create(
    rest: *const Vec3,
    vertices: usize,
    tetrahedra: *const [usize; 4],
    tet_count: usize,
    pins: *const usize,
    pin_count: usize,
    material: SolidOptions,
) -> *mut SolidModel {
    native_call(null_mut(), || {
        let rest = unsafe { input(rest, vertices)? };
        let tetrahedra = unsafe { input(tetrahedra, tet_count)? };
        let pins = unsafe { input(pins, pin_count)? };
        validate_pins(pins, vertices)?;
        SolidModel::new(rest.to_vec(), tetrahedra.to_vec(), pins, material.into())
            .map(Box::new)
            .map(Box::into_raw)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_solid_model_batch(
    model: *const SolidModel,
    worlds: usize,
    threads: usize,
) -> *mut Handle {
    native_call(null_mut(), || {
        let model = unsafe { model.as_ref() }.ok_or("solid model has been closed")?;
        Handle::new(
            model.pinned_vertices(),
            model.vertex_count(),
            worlds,
            threads,
            || Batch::replicated(World::Solid(Box::new(model.instantiate())), worlds),
        )
        .map(Box::new)
        .map(Box::into_raw)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_solid_model_batch_materials(
    model: *const SolidModel,
    materials: *const SolidOptions,
    material_count: usize,
    worlds: usize,
    threads: usize,
) -> *mut Handle {
    native_call(null_mut(), || {
        let model = unsafe { model.as_ref() }.ok_or("solid model has been closed")?;
        if material_count != worlds {
            return Err("solid materials must have one row per world".into());
        }
        let materials = unsafe { input(materials, material_count)? };
        Handle::new(
            model.pinned_vertices(),
            model.vertex_count(),
            worlds,
            threads,
            || solid_material_worlds(model, materials),
        )
        .map(Box::new)
        .map(Box::into_raw)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_solid_model_destroy(model: *mut SolidModel) {
    if !model.is_null() {
        drop(unsafe { Box::from_raw(model) });
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_destroy(handle: *mut Handle) {
    if !handle.is_null() {
        drop(unsafe { Box::from_raw(handle) });
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_reset(handle: *mut Handle, world: usize) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_mut() }.ok_or("simulation has been closed")?;
        handle.reset(world).map(|()| 0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_reset_selected(
    handle: *mut Handle,
    active_worlds: *const u8,
    active_world_count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_mut() }.ok_or("simulation has been closed")?;
        let active_worlds = unsafe {
            input_active_worlds(
                active_worlds,
                active_world_count,
                handle.worlds.worlds().len(),
            )?
        };
        handle.reset_selected(active_worlds)?;
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_rod_reset_materials(
    handle: *mut Handle,
    materials: *const RodOptions,
    material_count: usize,
    active_worlds: *const u8,
    active_world_count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_mut() }.ok_or("simulation has been closed")?;
        let worlds = handle.worlds.worlds();
        if !matches!(worlds[0], World::Rod(_)) {
            return Err("rod material reset is only available for a rod batch".into());
        }
        let (materials, active_worlds) = unsafe {
            input_material_reset(
                materials,
                material_count,
                active_worlds,
                active_world_count,
                worlds.len(),
                "rod",
            )?
        };
        handle.reset_materials(materials, active_worlds, "rod", |world, material| {
            let World::Rod(rod) = world else {
                return Err("expected a homogeneous rod batch".into());
            };
            let replacement = rod.rebuild_with_material(material.into())?;
            Ok(World::Rod(Box::new(replacement)))
        })?;
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_rod_materials(
    handle: *const Handle,
    materials: *mut RodOptions,
    material_count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_ref() }.ok_or("simulation has been closed")?;
        let worlds = handle.worlds.worlds();
        if material_count != worlds.len() {
            return Err("rod materials must have one row per world".into());
        }
        validate_buffer(materials, material_count)?;
        let values = worlds
            .iter()
            .map(|world| match world {
                World::Rod(rod) => Ok(RodOptions::from(rod.material())),
                _ => Err("rod materials are only available for a rod batch".into()),
            })
            .collect::<Result<Vec<RodOptions>, String>>()?;
        unsafe { copy_nonoverlapping(values.as_ptr(), materials, material_count) };
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_cloth_reset_materials(
    handle: *mut Handle,
    materials: *const ClothOptions,
    material_count: usize,
    active_worlds: *const u8,
    active_world_count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_mut() }.ok_or("simulation has been closed")?;
        let worlds = handle.worlds.worlds();
        if !matches!(worlds[0], World::Cloth(_)) {
            return Err("cloth material reset is only available for a cloth batch".into());
        }
        let (materials, active_worlds) = unsafe {
            input_material_reset(
                materials,
                material_count,
                active_worlds,
                active_world_count,
                worlds.len(),
                "cloth",
            )?
        };
        handle.reset_materials(materials, active_worlds, "cloth", |world, material| {
            let World::Cloth(cloth) = world else {
                return Err("expected a homogeneous cloth batch".into());
            };
            let replacement = cloth.rebuild_with_material(material.into())?;
            Ok(World::Cloth(Box::new(replacement)))
        })?;
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_cloth_materials(
    handle: *const Handle,
    materials: *mut ClothOptions,
    material_count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_ref() }.ok_or("simulation has been closed")?;
        let worlds = handle.worlds.worlds();
        if material_count != worlds.len() {
            return Err("cloth materials must have one row per world".into());
        }
        validate_buffer(materials, material_count)?;
        let values = worlds
            .iter()
            .map(|world| match world {
                World::Cloth(cloth) => Ok(ClothOptions::from(cloth.material())),
                _ => Err("cloth materials are only available for a cloth batch".into()),
            })
            .collect::<Result<Vec<ClothOptions>, String>>()?;
        unsafe { copy_nonoverlapping(values.as_ptr(), materials, material_count) };
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_solid_reset_materials(
    handle: *mut Handle,
    materials: *const SolidOptions,
    material_count: usize,
    active_worlds: *const u8,
    active_world_count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_mut() }.ok_or("simulation has been closed")?;
        let worlds = handle.worlds.worlds();
        if !matches!(worlds[0], World::Solid(_)) {
            return Err("solid material reset is only available for a solid batch".into());
        }
        let (materials, active_worlds) = unsafe {
            input_material_reset(
                materials,
                material_count,
                active_worlds,
                active_world_count,
                worlds.len(),
                "solid",
            )?
        };
        let staged =
            handle.stage_materials(materials, active_worlds, "solid", |world, material| {
                let World::Solid(solid) = world else {
                    return Err("expected a homogeneous solid batch".into());
                };
                solid.model().with_material(material.into())
            })?;
        for (index, model) in staged {
            let world = &mut handle.worlds.worlds_mut()[index];
            let World::Solid(solid) = world else {
                unreachable!("staging verified every selected world");
            };
            // Each staged model was derived from this world's own immutable geometry.
            solid.reset_with_model(&model)?;
            handle.diagnostics[index] = Diagnostics::empty(world);
        }
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_solid_materials(
    handle: *const Handle,
    materials: *mut SolidOptions,
    material_count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_ref() }.ok_or("simulation has been closed")?;
        let worlds = handle.worlds.worlds();
        if material_count != worlds.len() {
            return Err("solid materials must have one row per world".into());
        }
        validate_buffer(materials, material_count)?;
        let values = worlds
            .iter()
            .map(|world| match world {
                World::Solid(solid) => Ok(SolidOptions::from(solid.material())),
                _ => Err("solid materials are only available for a solid batch".into()),
            })
            .collect::<Result<Vec<SolidOptions>, String>>()?;
        unsafe { copy_nonoverlapping(values.as_ptr(), materials, material_count) };
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_solid_set_elasticity(
    handle: *mut Handle,
    elasticity: u32,
    active_worlds: *const u8,
    active_world_count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_mut() }.ok_or("simulation has been closed")?;
        let elasticity = match elasticity {
            0 => SolidElasticity::StVenantKirchhoff,
            1 => SolidElasticity::StableNeoHookean,
            _ => return Err("unknown solid elasticity".into()),
        };
        let worlds = handle.worlds.worlds().len();
        let active_worlds =
            unsafe { input_active_worlds(active_worlds, active_world_count, worlds)? };
        handle.select_solid_option(
            active_worlds,
            elasticity,
            "elasticity selection requires a solid batch",
            Solid::validate_elasticity,
            Solid::commit_elasticity,
        )?;
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_solid_get_elasticity(
    handle: *const Handle,
    elasticity: *mut u32,
    world_count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_ref() }.ok_or("simulation has been closed")?;
        let worlds = handle.worlds.worlds();
        if world_count != worlds.len() {
            return Err("solid elasticity needs one value per world".into());
        }
        validate_buffer(elasticity, world_count)?;
        let values = worlds
            .iter()
            .map(|body| {
                let World::Solid(solid) = body else {
                    return Err("elasticity selection requires a solid batch".into());
                };
                Ok(match solid.elasticity() {
                    SolidElasticity::StVenantKirchhoff => 0,
                    SolidElasticity::StableNeoHookean => 1,
                })
            })
            .collect::<Result<Vec<u32>, String>>()?;
        unsafe { copy_nonoverlapping(values.as_ptr(), elasticity, world_count) };
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_solid_set_solver(
    handle: *mut Handle,
    solver: u32,
    active_worlds: *const u8,
    active_world_count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_mut() }.ok_or("simulation has been closed")?;
        let solver = match solver {
            0 => SolidSolver::Xpbd,
            1 => SolidSolver::VertexBlockDescent,
            _ => return Err("unknown solid solver".into()),
        };
        let worlds = handle.worlds.worlds().len();
        let active_worlds =
            unsafe { input_active_worlds(active_worlds, active_world_count, worlds)? };
        handle.select_solid_option(
            active_worlds,
            solver,
            "solver selection requires a solid batch",
            Solid::validate_solver,
            Solid::commit_solver,
        )?;
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_solid_get_solver(
    handle: *const Handle,
    solver: *mut u32,
    world_count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_ref() }.ok_or("simulation has been closed")?;
        let worlds = handle.worlds.worlds();
        if world_count != worlds.len() {
            return Err("solid solver needs one value per world".into());
        }
        validate_buffer(solver, world_count)?;
        let values = worlds
            .iter()
            .map(|body| {
                let World::Solid(solid) = body else {
                    return Err("solver selection requires a solid batch".into());
                };
                Ok(match solid.solver() {
                    SolidSolver::Xpbd => 0,
                    SolidSolver::VertexBlockDescent => 1,
                })
            })
            .collect::<Result<Vec<u32>, String>>()?;
        unsafe { copy_nonoverlapping(values.as_ptr(), solver, world_count) };
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_solid_set_mesh_contact(
    handle: *mut Handle,
    contact: u32,
    active_worlds: *const u8,
    active_world_count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_mut() }.ok_or("simulation has been closed")?;
        let contact = match contact {
            0 => SolidMeshContact::Vertex,
            1 => SolidMeshContact::Surface,
            _ => return Err("unknown solid mesh contact mode".into()),
        };
        let worlds = handle.worlds.worlds().len();
        let active_worlds =
            unsafe { input_active_worlds(active_worlds, active_world_count, worlds)? };
        handle.select_solid_option(
            active_worlds,
            contact,
            "mesh contact selection requires a solid batch",
            Solid::validate_mesh_contact,
            Solid::commit_mesh_contact,
        )?;
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_solid_get_mesh_contact(
    handle: *const Handle,
    contact: *mut u32,
    world_count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_ref() }.ok_or("simulation has been closed")?;
        let worlds = handle.worlds.worlds();
        if world_count != worlds.len() {
            return Err("solid mesh contact needs one value per world".into());
        }
        validate_buffer(contact, world_count)?;
        let values = worlds
            .iter()
            .map(|body| {
                let World::Solid(solid) = body else {
                    return Err("mesh contact selection requires a solid batch".into());
                };
                Ok(match solid.mesh_contact() {
                    SolidMeshContact::Vertex => 0,
                    SolidMeshContact::Surface => 1,
                })
            })
            .collect::<Result<Vec<u32>, String>>()?;
        unsafe { copy_nonoverlapping(values.as_ptr(), contact, world_count) };
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_checkpoint_create(handle: *const Handle) -> *mut Checkpoint {
    native_call(null_mut(), || {
        let handle = unsafe { handle.as_ref() }.ok_or("simulation has been closed")?;
        Ok(Box::into_raw(Box::new(Checkpoint {
            identity: Arc::clone(&handle.identity),
            worlds: handle.worlds.clone(),
            diagnostics: handle.diagnostics.clone(),
        })))
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_checkpoint_restore(
    handle: *mut Handle,
    checkpoint: *const Checkpoint,
) -> i32 {
    unsafe { sbs_checkpoint_restore_selected(handle, checkpoint, null(), 0) }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_checkpoint_restore_selected(
    handle: *mut Handle,
    checkpoint: *const Checkpoint,
    active_worlds: *const u8,
    active_count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_mut() }.ok_or("simulation has been closed")?;
        let checkpoint = unsafe { checkpoint.as_ref() }.ok_or("checkpoint has been closed")?;
        if !Arc::ptr_eq(&handle.identity, &checkpoint.identity) {
            return Err("checkpoint belongs to a different batch".into());
        }
        if active_count == 0 {
            let worlds = checkpoint.worlds.clone();
            let diagnostics = checkpoint.diagnostics.clone();
            handle.worlds = worlds;
            handle.diagnostics = diagnostics;
            return Ok(0);
        }
        if active_count != handle.worlds.worlds().len() {
            return Err("checkpoint restore mask must have one entry per world".into());
        }
        let active_worlds = unsafe { input(active_worlds, active_count)? };
        if active_worlds.iter().any(|&active| active > 1) {
            return Err("checkpoint restore mask entries must be 0 or 1".into());
        }
        let mut restored = Vec::new();
        for (index, &active) in active_worlds.iter().enumerate() {
            if active == 1 {
                restored.push((
                    index,
                    checkpoint.worlds.worlds()[index].clone(),
                    checkpoint.diagnostics[index],
                ));
            }
        }
        for (index, world, diagnostics) in restored {
            handle.worlds.worlds_mut()[index] = world;
            handle.diagnostics[index] = diagnostics;
        }
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_checkpoint_destroy(checkpoint: *mut Checkpoint) {
    if !checkpoint.is_null() {
        drop(unsafe { Box::from_raw(checkpoint) });
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_set_persistent_workers(handle: *mut Handle, enabled: i32) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_mut() }.ok_or("simulation has been closed")?;
        match enabled {
            0 => handle.executor = None,
            1 => {
                if handle.executor.is_none() {
                    let threads = handle.threads.min(handle.worlds.worlds().len());
                    handle.executor = Some(BatchExecutor::new(threads)?);
                }
            }
            _ => return Err("persistent workers flag must be 0 or 1".into()),
        }
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_set_rod_self_contact(
    handle: *mut Handle,
    enabled: i32,
    friction: f64,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_mut() }.ok_or("simulation has been closed")?;
        if !(0..=1).contains(&enabled) || enabled == 1 && (!friction.is_finite() || friction < 0.0)
        {
            return Err(
                "rod self-contact needs a 0/1 flag and, when enabled, finite nonnegative friction"
                    .into(),
            );
        }
        for world in handle.worlds.worlds_mut() {
            let World::Rod(rod) = world else {
                return Err("self-contact is available for rod batches".into());
            };
            rod.set_self_contact((enabled == 1).then_some(RodSelfContact { friction }))?;
        }
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_set_rod_mesh_position_friction(handle: *mut Handle, enabled: i32) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_mut() }.ok_or("simulation has been closed")?;
        if !(0..=1).contains(&enabled) {
            return Err("rod mesh friction needs a 0/1 flag".into());
        }
        for world in handle.worlds.worlds_mut() {
            let World::Rod(rod) = world else {
                return Err("position-level mesh friction is available for rod batches".into());
            };
            rod.set_mesh_position_friction(enabled == 1);
        }
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_rod_batch_enable_axial_rolling(
    handle: *mut Handle,
    inertia_factor: f64,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_mut() }.ok_or("simulation has been closed")?;
        if !matches!(handle.worlds.worlds()[0], World::Rod(_)) {
            return Err("axial rolling is available for rod batches".into());
        }
        let mut candidate = handle.worlds.clone();
        for world in candidate.worlds_mut() {
            let World::Rod(rod) = world else {
                return Err("axial rolling is available for rod batches".into());
            };
            rod.enable_axial_rolling(inertia_factor)?;
        }
        handle.worlds = candidate;
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_rod_batch_axial_rolling(
    handle: *const Handle,
    angles: *mut f64,
    rates: *mut f64,
    count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_ref() }.ok_or("simulation has been closed")?;
        let edge_count = handle.validate_rolling_layout(count)?;
        validate_buffer(angles, count)?;
        validate_buffer(rates, count)?;
        if angles.addr().abs_diff(rates.addr()) < count * size_of::<f64>() {
            return Err("axial rolling output buffers must not overlap".into());
        }
        for (world, body) in handle.worlds.worlds().iter().enumerate() {
            for (edge, state) in rolling_state(body)?.iter().enumerate() {
                let index = world * edge_count + edge;
                unsafe {
                    angles.add(index).write(state.angle_rad);
                    rates.add(index).write(state.velocity_rad_s);
                }
            }
        }
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_rod_batch_set_axial_rolling(
    handle: *mut Handle,
    angles: *const f64,
    rates: *const f64,
    count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_mut() }.ok_or("simulation has been closed")?;
        let edge_count = handle.validate_rolling_layout(count)?;
        let angles = unsafe { input(angles, count)? };
        let rates = unsafe { input(rates, count)? };
        if angles.iter().chain(rates).any(|value| !value.is_finite()) {
            return Err("axial rolling states must be finite".into());
        }
        let write_states = |worlds: &mut [World]| -> Result<(), String> {
            let mut row = vec![RodAxialRollingState::default(); edge_count];
            for (world, body) in worlds.iter_mut().enumerate() {
                let World::Rod(rod) = body else {
                    unreachable!("validated rod batch")
                };
                let start = world * edge_count;
                for (edge, state) in row.iter_mut().enumerate() {
                    *state = RodAxialRollingState {
                        angle_rad: angles[start + edge],
                        velocity_rad_s: rates[start + edge],
                    };
                }
                rod.set_axial_rolling_states(&row)?;
            }
            Ok(())
        };
        let has_torsion =
            handle.worlds.worlds().iter().any(
                |body| matches!(body, World::Rod(rod) if rod.elastic_torsion_strains().is_some()),
            );
        if has_torsion {
            // Angle differences can overflow even when the input angles are finite.
            let mut candidate = handle.worlds.clone();
            write_states(candidate.worlds_mut())?;
            handle.worlds = candidate;
        } else {
            write_states(handle.worlds.worlds_mut())?;
        }
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_rod_batch_set_axial_torques_nm(
    handle: *mut Handle,
    torques: *const f64,
    count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_mut() }.ok_or("simulation has been closed")?;
        let expected = (handle.vertices - 1) * handle.worlds.worlds().len();
        let edge_count =
            handle.validate_rolling_layout(if count == 0 { expected } else { count })?;
        let torques = unsafe { input(torques, count)? };
        if torques.iter().any(|value| !value.is_finite()) {
            return Err("axial torques must be finite".into());
        }
        for (world, body) in handle.worlds.worlds_mut().iter_mut().enumerate() {
            let World::Rod(rod) = body else {
                unreachable!("validated rod batch")
            };
            let row = if torques.is_empty() {
                torques
            } else {
                let start = world * edge_count;
                &torques[start..start + edge_count]
            };
            rod.set_axial_torques_nm(row)?;
        }
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_rod_batch_axial_torques_nm(
    handle: *const Handle,
    output: *mut f64,
    count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_ref() }.ok_or("simulation has been closed")?;
        let edge_count = handle.validate_rolling_layout(count)?;
        validate_buffer(output, count)?;
        for (world, body) in handle.worlds.worlds().iter().enumerate() {
            let World::Rod(rod) = body else {
                unreachable!("validated rod batch")
            };
            let row = rod.axial_torques_nm().expect("validated rolling state");
            unsafe {
                copy_nonoverlapping(row.as_ptr(), output.add(world * edge_count), edge_count)
            };
        }
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_rod_batch_enable_elastic_torsion(
    handle: *mut Handle,
    torsional_rigidity_nm2: f64,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_mut() }.ok_or("simulation has been closed")?;
        if !matches!(handle.worlds.worlds()[0], World::Rod(_)) {
            return Err("elastic torsion is available for rod batches".into());
        }
        let mut candidate = handle.worlds.clone();
        for world in candidate.worlds_mut() {
            let World::Rod(rod) = world else {
                unreachable!("validated rod batch")
            };
            rod.enable_elastic_torsion(torsional_rigidity_nm2)?;
        }
        handle.worlds = candidate;
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_rod_batch_set_elastic_torsion_midpoint(
    handle: *mut Handle,
    enabled: i32,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_mut() }.ok_or("simulation has been closed")?;
        if !(0..=1).contains(&enabled) {
            return Err("elastic torsion midpoint flag must be 0 or 1".into());
        }
        if !matches!(handle.worlds.worlds()[0], World::Rod(_)) {
            return Err("elastic torsion is available for rod batches".into());
        }
        let mut candidate = handle.worlds.clone();
        for world in candidate.worlds_mut() {
            let World::Rod(rod) = world else {
                unreachable!("validated rod batch")
            };
            rod.set_elastic_torsion_midpoint(enabled == 1)?;
        }
        handle.worlds = candidate;
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_rod_batch_elastic_torsion_strains(
    handle: *const Handle,
    output: *mut f64,
    count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_ref() }.ok_or("simulation has been closed")?;
        let worlds = handle.worlds.worlds();
        let row_width = torsion_strains(&worlds[0])?.len();
        if count != row_width * worlds.len() {
            return Err(
                "elastic torsion buffer needs one angle per world and interior vertex".into(),
            );
        }
        validate_buffer(output, count)?;
        for world in &worlds[1..] {
            if torsion_strains(world)?.len() != row_width {
                return Err(
                    "elastic torsion requires identical rod topology across the batch".into(),
                );
            }
        }
        if row_width > 0 {
            for (world, body) in worlds.iter().enumerate() {
                let row = torsion_strains(body)?;
                unsafe {
                    copy_nonoverlapping(row.as_ptr(), output.add(world * row_width), row_width)
                };
            }
        }
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_set_cloth_self_contact(handle: *mut Handle, enabled: i32) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_mut() }.ok_or("simulation has been closed")?;
        if !(0..=1).contains(&enabled) {
            return Err("cloth self-contact needs a 0/1 flag".into());
        }
        for world in handle.worlds.worlds_mut() {
            let World::Cloth(cloth) = world else {
                return Err("cloth self-contact is available for cloth batches".into());
            };
            cloth.set_self_contact(enabled == 1);
        }
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_set_cloth_self_contact_friction(
    handle: *mut Handle,
    friction: f64,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_mut() }.ok_or("simulation has been closed")?;
        for (index, world) in handle.worlds.worlds().iter().enumerate() {
            let World::Cloth(cloth) = world else {
                return Err("cloth self-contact is available for cloth batches".into());
            };
            cloth
                .validate_self_contact_friction(friction)
                .map_err(|error| format!("world {index}: {error}"))?;
        }
        // The setter uses the same validation as preflight. Each cloth is
        // independent and no material changes between the two passes.
        for world in handle.worlds.worlds_mut() {
            let World::Cloth(cloth) = world else {
                unreachable!("cloth batch was checked before updating self-contact");
            };
            cloth.set_self_contact_friction(friction)?;
        }
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_set_cloth_weave(
    handle: *mut Handle,
    uv: *const f64,
    uv_len: usize,
    weft_compliance_ratio: f64,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_mut() }.ok_or("simulation has been closed")?;
        let worlds = handle.worlds.worlds_mut();
        if !worlds.iter().all(|world| matches!(world, World::Cloth(_))) {
            return Err("cloth weave is available for cloth batches".into());
        }
        if uv.is_null() && uv_len == 0 {
            for world in worlds {
                let World::Cloth(cloth) = world else {
                    unreachable!("batch kind was checked before clearing weave");
                };
                cloth.clear_weave();
            }
            return Ok(0);
        }
        let expected = handle
            .vertices
            .checked_mul(2)
            .ok_or("cloth weave dimensions exceed the supported size")?;
        if uv_len != expected {
            return Err("cloth weave needs one (u, v) pair per vertex".into());
        }
        let uv = unsafe { input(uv, uv_len)? };
        let uv: Arc<[[f64; 2]]> = uv.chunks_exact(2).map(|pair| [pair[0], pair[1]]).collect();
        let prepared = worlds
            .iter()
            .enumerate()
            .map(|(index, world)| {
                let World::Cloth(cloth) = world else {
                    unreachable!("batch kind was checked before preparing weave");
                };
                cloth
                    .prepare_weave(Arc::clone(&uv), weft_compliance_ratio)
                    .map_err(|error| format!("world {index}: {error}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        for (world, prepared) in worlds.iter_mut().zip(prepared) {
            let World::Cloth(cloth) = world else {
                unreachable!("batch kind was checked before committing weave");
            };
            cloth.commit_weave(prepared);
        }
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_set_cloth_membrane_scales(
    handle: *mut Handle,
    scales: *const f64,
    scale_count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_mut() }.ok_or("simulation has been closed")?;
        let worlds = handle.worlds.worlds_mut();
        let Some(World::Cloth(first)) = worlds.first() else {
            return Err("cloth membrane scales are available for cloth batches".into());
        };
        let scales: Option<Arc<[[f64; 2]]>> = if scales.is_null() && scale_count == 0 {
            None
        } else {
            let expected = first
                .triangles()
                .len()
                .checked_mul(2)
                .ok_or("cloth membrane scale dimensions exceed the supported size")?;
            if scale_count != expected {
                return Err(
                    "cloth membrane scales need one (stretch, shear) pair per authored triangle"
                        .into(),
                );
            }
            let scales = unsafe { input(scales, scale_count)? };
            Some(
                scales
                    .chunks_exact(2)
                    .map(|pair| [pair[0], pair[1]])
                    .collect(),
            )
        };
        let prepared = worlds
            .iter()
            .enumerate()
            .map(|(index, world)| {
                let World::Cloth(cloth) = world else {
                    return Err("cloth membrane scales are available for cloth batches".into());
                };
                let update = match &scales {
                    Some(scales) => cloth.prepare_membrane_scales(Arc::clone(scales)),
                    None => cloth.prepare_clear_membrane_scales(),
                };
                update.map_err(|error| format!("world {index}: {error}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        for (world, prepared) in worlds.iter_mut().zip(prepared) {
            let World::Cloth(cloth) = world else {
                unreachable!("batch kind was checked while preparing membrane scales");
            };
            cloth.commit_membrane_scales(prepared);
        }
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_step(
    handle: *mut Handle,
    config: StepConfig,
    targets: *const Vec3,
    target_count: usize,
    shapes: *const Shape,
    shape_count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_mut() }.ok_or("simulation has been closed")?;
        let targets = unsafe { input(targets, target_count)? };
        let shapes = unsafe { input(shapes, shape_count)? };
        let colliders = decode_shapes(shapes)?;
        handle
            .step(config, targets, &colliders, MeshLayout::Shared(&[]))
            .map(|()| 0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_step_solid_interface(
    first: *mut Handle,
    second: *mut Handle,
    config: StepConfig,
    patch: SolidInterface,
    points: *const InterfacePoint,
    point_count: usize,
    left_targets: *const Vec3,
    left_count: usize,
    right_targets: *const Vec3,
    right_count: usize,
    output: *mut InterfaceReading,
    count: usize,
) -> i32 {
    native_call(-1, || {
        let points = unsafe { input(points, point_count)? };
        unsafe {
            step_pair(
                first,
                second,
                point_count,
                input(left_targets, left_count)?,
                input(right_targets, right_count)?,
                output,
                count,
                |a, b| a.step_interface(b, config, patch, points),
            )
        }
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_step_projected_interface(
    first: *mut Handle,
    second: *mut Handle,
    config: StepConfig,
    patch: SolidInterface,
    vertices: *const usize,
    vertex_count: usize,
    faces: *const [usize; 3],
    face_count: usize,
    left_targets: *const Vec3,
    left_count: usize,
    right_targets: *const Vec3,
    right_count: usize,
    output: *mut ProjectedReading,
    count: usize,
) -> i32 {
    native_call(-1, || {
        let vertices = unsafe { input(vertices, vertex_count)? };
        let faces = unsafe { input(faces, face_count)? };
        unsafe {
            step_pair(
                first,
                second,
                vertex_count,
                input(left_targets, left_count)?,
                input(right_targets, right_count)?,
                output,
                count,
                |a, b| a.step_projected_interface(b, config, patch, vertices, faces),
            )
        }
    })
}

#[allow(clippy::too_many_arguments)]
unsafe fn step_pair<T: Copy>(
    first: *mut Handle,
    second: *mut Handle,
    point_count: usize,
    left: &[Vec3],
    right: &[Vec3],
    output: *mut T,
    count: usize,
    advance: impl Fn(&mut Solid, &mut Solid) -> Result<Vec<T>, String>,
) -> Result<i32, String> {
    if first == second {
        return Err("interface requires two distinct solid batches".into());
    }
    let first = unsafe { first.as_mut() }.ok_or("first simulation closed")?;
    let second = unsafe { second.as_mut() }.ok_or("second simulation closed")?;
    let worlds = first.worlds.worlds().len();
    if worlds != second.worlds.worlds().len()
        || worlds.checked_mul(point_count) != Some(count)
        || count == 0
    {
        return Err(
            "interface needs equal world counts and one reading per point and world".into(),
        );
    }
    validate_buffer(output, count)?;
    first.validate_targets(left)?;
    second.validate_targets(right)?;
    // Stage both batches. An invalid late world must not leave the others
    // advanced or overwrite either batch's prescribed targets.
    let mut a = first.worlds.clone();
    let mut b = second.worlds.clone();
    let mut rows = Vec::with_capacity(count);
    for (i, (wa, wb)) in a.worlds_mut().iter_mut().zip(b.worlds_mut()).enumerate() {
        let (World::Solid(sa), World::Solid(sb)) = (wa, wb) else {
            return Err("interface requires solid batches".into());
        };
        for (body, handle, targets) in [(&mut **sa, &*first, left), (&mut **sb, &*second, right)] {
            if !targets.is_empty() {
                let start = i * handle.anchors.len();
                for (&vertex, &target) in handle.anchors.iter().zip(&targets[start..]) {
                    body.set_anchor(vertex, target)?;
                }
            }
        }
        let row = advance(sa, sb).map_err(|e| format!("world {i}: {e}"))?;
        if row.len() != point_count {
            return Err("unexpected interface reading count".into());
        }
        rows.extend(row);
    }
    for (handle, candidate) in [(first, a), (second, b)] {
        handle.worlds = candidate;
        for (d, w) in handle.diagnostics.iter_mut().zip(handle.worlds.worlds()) {
            if let World::Solid(body) = w {
                *d = body.diagnostics().into();
            }
        }
    }
    unsafe { copy_nonoverlapping(rows.as_ptr(), output, count) };
    Ok(0)
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_step_solid_adaptive(
    handle: *mut Handle,
    config: StepConfig,
    targets: *const Vec3,
    target_count: usize,
    shapes: *const Shape,
    shape_count: usize,
    active_worlds: *const u8,
    active_world_count: usize,
    max_halvings: usize,
    reports: *mut SolidAdaptiveReport,
    report_count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_mut() }.ok_or("simulation has been closed")?;
        let worlds = handle.worlds.worlds();
        if report_count != worlds.len() {
            return Err("solid adaptive reports need one row per world".into());
        }
        validate_buffer(reports, report_count)?;
        validate_solid_adaptive_config(config, max_halvings)?;
        let active_worlds =
            unsafe { input_active_worlds(active_worlds, active_world_count, worlds.len())? };
        let targets = unsafe { input(targets, target_count)? };
        handle.validate_targets(targets)?;
        let colliders = decode_shapes(unsafe { input(shapes, shape_count)? })?;
        handle.run_solid_adaptive(
            targets,
            &colliders,
            MeshLayout::Shared(&[]),
            active_worlds,
            |solid, targets, _| match solid.step_adaptive(config, &colliders, targets, max_halvings)
            {
                Ok(SolidAdaptiveOutcome::Advanced { diagnostics, stats }) => (
                    SolidAdaptiveReport::new(SolidAdaptiveStatus::Advanced, stats),
                    Some(diagnostics),
                ),
                Ok(SolidAdaptiveOutcome::Rejected { reason, stats, .. }) => {
                    let status = match reason {
                        SolidAdaptiveRejection::InvertedOrCollapsed => {
                            SolidAdaptiveStatus::InvertedOrCollapsed
                        }
                        SolidAdaptiveRejection::NumericalFailure => {
                            SolidAdaptiveStatus::NumericalFailure
                        }
                        SolidAdaptiveRejection::MeshContactUnresolved => {
                            SolidAdaptiveStatus::MeshContactUnresolved
                        }
                    };
                    (SolidAdaptiveReport::new(status, stats), None)
                }
                Err(_) => (
                    SolidAdaptiveReport {
                        status: SolidAdaptiveStatus::NumericalFailure,
                        ..Default::default()
                    },
                    None,
                ),
            },
            |world, report| unsafe { reports.add(world).write(report) },
        )?;
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_step_solid_adaptive_with_accuracy(
    handle: *mut Handle,
    config: StepConfig,
    targets: *const Vec3,
    target_count: usize,
    shapes: *const Shape,
    shape_count: usize,
    active_worlds: *const u8,
    active_world_count: usize,
    max_halvings: usize,
    position_tolerance_m: f64,
    reports: *mut SolidAccuracyReport,
    report_count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_mut() }.ok_or("simulation has been closed")?;
        let worlds = handle.worlds.worlds().len();
        if report_count != worlds {
            return Err("solid adaptive reports need one row per world".into());
        }
        validate_buffer(reports, report_count)?;
        validate_solid_accuracy_config(config, max_halvings, position_tolerance_m)?;
        let active_worlds =
            unsafe { input_active_worlds(active_worlds, active_world_count, worlds)? };
        let targets = unsafe { input(targets, target_count)? };
        handle.validate_targets(targets)?;
        let colliders = decode_shapes(unsafe { input(shapes, shape_count)? })?;
        handle.run_solid_adaptive(
            targets,
            &colliders,
            MeshLayout::Shared(&[]),
            active_worlds,
            |solid, targets, _| match solid.step_adaptive_with_accuracy(
                config,
                &colliders,
                targets,
                max_halvings,
                position_tolerance_m,
            ) {
                Ok(SolidAccuracyOutcome::Advanced { diagnostics, stats }) => (
                    SolidAccuracyReport::new(SolidAdaptiveStatus::Advanced, stats),
                    Some(diagnostics),
                ),
                Ok(SolidAccuracyOutcome::Rejected { reason, stats, .. }) => {
                    let status = match reason {
                        SolidAccuracyRejection::InvertedOrCollapsed => {
                            SolidAdaptiveStatus::InvertedOrCollapsed
                        }
                        SolidAccuracyRejection::NumericalFailure => {
                            SolidAdaptiveStatus::NumericalFailure
                        }
                        SolidAccuracyRejection::AccuracyToleranceExhausted => {
                            SolidAdaptiveStatus::AccuracyTolerance
                        }
                        SolidAccuracyRejection::NoValidComparison => {
                            SolidAdaptiveStatus::NoValidComparison
                        }
                        SolidAccuracyRejection::MeshContactUnresolved => {
                            SolidAdaptiveStatus::MeshContactUnresolved
                        }
                    };
                    (SolidAccuracyReport::new(status, stats), None)
                }
                Err(_) => (
                    SolidAccuracyReport {
                        status: SolidAdaptiveStatus::NumericalFailure,
                        ..Default::default()
                    },
                    None,
                ),
            },
            |world, report| unsafe { reports.add(world).write(report) },
        )?;
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_step_solid_adaptive_with_volume_floor(
    handle: *mut Handle,
    config: StepConfig,
    targets: *const Vec3,
    target_count: usize,
    shapes: *const Shape,
    shape_count: usize,
    active_worlds: *const u8,
    active_world_count: usize,
    max_halvings: usize,
    minimum_volume_ratio: f64,
    position_tolerance_m: f64,
    reports: *mut SolidVolumeReport,
    report_count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_mut() }.ok_or("simulation has been closed")?;
        let worlds = handle.worlds.worlds().len();
        if report_count != worlds {
            return Err("solid adaptive reports need one row per world".into());
        }
        validate_buffer(reports, report_count)?;
        let position_tolerance_m = (position_tolerance_m != 0.0).then_some(position_tolerance_m);
        validate_solid_volume_config(
            config,
            max_halvings,
            minimum_volume_ratio,
            position_tolerance_m,
        )?;
        let active_worlds =
            unsafe { input_active_worlds(active_worlds, active_world_count, worlds)? };
        let targets = unsafe { input(targets, target_count)? };
        handle.validate_targets(targets)?;
        let colliders = decode_shapes(unsafe { input(shapes, shape_count)? })?;
        handle.run_solid_adaptive(
            targets,
            &colliders,
            MeshLayout::Shared(&[]),
            active_worlds,
            |solid, targets, _| {
                SolidVolumeReport::from_attempt(solid.step_adaptive_with_volume_floor(
                    config,
                    &colliders,
                    targets,
                    max_halvings,
                    minimum_volume_ratio,
                    position_tolerance_m,
                ))
            },
            |world, report| unsafe { reports.add(world).write(report) },
        )?;
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_step_solid_adaptive_with_meshes(
    handle: *mut Handle,
    config: StepConfig,
    targets: *const Vec3,
    target_count: usize,
    shapes: *const Shape,
    shape_count: usize,
    meshes: *const MovingMeshInstance,
    mesh_count: usize,
    mesh_offsets: *const usize,
    offset_count: usize,
    active_worlds: *const u8,
    active_world_count: usize,
    max_halvings: usize,
    minimum_volume_ratio: f64,
    position_tolerance_m: f64,
    reports: *mut SolidVolumeReport,
    report_count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_mut() }.ok_or("simulation has been closed")?;
        let worlds = handle.worlds.worlds().len();
        if report_count != worlds {
            return Err("solid adaptive reports need one row per world".into());
        }
        validate_buffer(reports, report_count)?;
        let options = SolidAdaptiveOptions {
            max_halvings,
            minimum_volume_ratio: (minimum_volume_ratio != 0.0).then_some(minimum_volume_ratio),
            position_tolerance_m: (position_tolerance_m != 0.0).then_some(position_tolerance_m),
        };
        validate_solid_mesh_adaptive_config(config, options)?;
        let active_worlds =
            unsafe { input_active_worlds(active_worlds, active_world_count, worlds)? };
        let targets = unsafe { input(targets, target_count)? };
        handle.validate_targets(targets)?;
        let colliders = decode_shapes(unsafe { input(shapes, shape_count)? })?;
        let meshes = unsafe { decode_moving_meshes(input(meshes, mesh_count)?)? };
        Solid::validate_meshes(&meshes)?;
        let offsets = unsafe { input(mesh_offsets, offset_count)? };
        let layout = if offsets.is_empty() {
            MeshLayout::Shared(&meshes)
        } else {
            validate_offsets(offsets, worlds, mesh_count, "mesh")?;
            MeshLayout::PerWorld(&meshes, offsets)
        };
        handle.run_solid_adaptive(
            targets,
            &colliders,
            layout,
            active_worlds,
            |solid, targets, meshes| {
                SolidVolumeReport::from_attempt(
                    solid.step_adaptive_with_meshes(config, &colliders, targets, meshes, options),
                )
            },
            |world, report| unsafe { reports.add(world).write(report) },
        )?;
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_step_with_meshes(
    handle: *mut Handle,
    config: StepConfig,
    targets: *const Vec3,
    target_count: usize,
    shapes: *const Shape,
    shape_count: usize,
    meshes: *const MeshInstance,
    mesh_count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_mut() }.ok_or("simulation has been closed")?;
        let targets = unsafe { input(targets, target_count)? };
        let shapes = unsafe { input(shapes, shape_count)? };
        let meshes = unsafe { input(meshes, mesh_count)? };
        let colliders = decode_shapes(shapes)?;
        let meshes = meshes
            .iter()
            .map(|instance| unsafe { decode_mesh(instance) })
            .collect::<Result<Vec<_>, _>>()?;
        handle
            .step(config, targets, &colliders, MeshLayout::Shared(&meshes))
            .map(|()| 0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_step_with_moving_meshes(
    handle: *mut Handle,
    config: StepConfig,
    targets: *const Vec3,
    target_count: usize,
    shapes: *const Shape,
    shape_count: usize,
    meshes: *const MovingMeshInstance,
    mesh_count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_mut() }.ok_or("simulation has been closed")?;
        let targets = unsafe { input(targets, target_count)? };
        let shapes = unsafe { input(shapes, shape_count)? };
        let instances = unsafe { input(meshes, mesh_count)? };
        let colliders = decode_shapes(shapes)?;
        let meshes = unsafe { decode_moving_meshes(instances)? };
        handle
            .step(config, targets, &colliders, MeshLayout::Shared(&meshes))
            .map(|()| 0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_step_with_world_meshes(
    handle: *mut Handle,
    config: StepConfig,
    targets: *const Vec3,
    target_count: usize,
    shapes: *const Shape,
    shape_count: usize,
    meshes: *const MovingMeshInstance,
    mesh_count: usize,
    offsets: *const usize,
    offset_count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_mut() }.ok_or("simulation has been closed")?;
        let offsets = unsafe { input(offsets, offset_count)? };
        validate_offsets(offsets, handle.worlds.worlds().len(), mesh_count, "mesh")?;
        let targets = unsafe { input(targets, target_count)? };
        let shapes = unsafe { input(shapes, shape_count)? };
        let instances = unsafe { input(meshes, mesh_count)? };
        let colliders = decode_shapes(shapes)?;
        let meshes = unsafe { decode_moving_meshes(instances)? };
        handle
            .step(
                config,
                targets,
                &colliders,
                MeshLayout::PerWorld(&meshes, offsets),
            )
            .map(|()| 0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_step_coupled_hinges(
    handle: *mut Handle,
    config: StepConfig,
    scene: *const CoupledInput,
    options: CoupledOptions,
    hinge_results: *mut CoupledHingeResult,
    hinge_result_count: usize,
    world_results: *mut CoupledWorldResult,
    world_result_count: usize,
) -> i32 {
    unsafe {
        sbs_step_selected_coupled_hinges(
            handle,
            config,
            scene,
            options,
            std::ptr::null(),
            0,
            hinge_results,
            hinge_result_count,
            world_results,
            world_result_count,
        )
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_step_selected_coupled_hinges(
    handle: *mut Handle,
    config: StepConfig,
    scene: *const CoupledInput,
    options: CoupledOptions,
    active_worlds: *const u8,
    active_count: usize,
    hinge_results: *mut CoupledHingeResult,
    hinge_result_count: usize,
    world_results: *mut CoupledWorldResult,
    world_result_count: usize,
) -> i32 {
    unsafe {
        run_coupled_hinge_block(
            handle,
            config,
            scene,
            options,
            CoupledBlockSelection {
                steps: 1,
                active_worlds,
                active_count,
                previous_contact_torques: None,
            },
            CoupledOutput::Single(hinge_results, world_results),
            (hinge_result_count, world_result_count),
        )
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_step_coupled_hinge_block(
    handle: *mut Handle,
    config: StepConfig,
    scene: *const CoupledInput,
    options: CoupledOptions,
    steps: usize,
    active_worlds: *const u8,
    active_count: usize,
    hinge_results: *mut CoupledHingeBlockHingeResult,
    hinge_result_count: usize,
    world_results: *mut CoupledHingeBlockWorldResult,
    world_result_count: usize,
) -> i32 {
    unsafe {
        run_coupled_hinge_block(
            handle,
            config,
            scene,
            options,
            CoupledBlockSelection {
                steps,
                active_worlds,
                active_count,
                previous_contact_torques: None,
            },
            CoupledOutput::Block(hinge_results, world_results),
            (hinge_result_count, world_result_count),
        )
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_step_coupled_hinge_block_with_prediction(
    handle: *mut Handle,
    config: StepConfig,
    scene: *const CoupledInput,
    options: CoupledOptions,
    steps: usize,
    active_worlds: *const u8,
    active_count: usize,
    previous_contact_torques_nm: *const f64,
    previous_torque_count: usize,
    hinge_results: *mut CoupledHingeBlockHingeResult,
    hinge_result_count: usize,
    world_results: *mut PredictedCoupledHingeBlockWorldResult,
    world_result_count: usize,
) -> i32 {
    unsafe {
        run_coupled_hinge_block(
            handle,
            config,
            scene,
            options,
            CoupledBlockSelection {
                steps,
                active_worlds,
                active_count,
                previous_contact_torques: Some((
                    previous_contact_torques_nm,
                    previous_torque_count,
                )),
            },
            CoupledOutput::Predicted(hinge_results, world_results),
            (hinge_result_count, world_result_count),
        )
    }
}

unsafe fn run_coupled_hinge_block(
    handle: *mut Handle,
    config: StepConfig,
    scene: *const CoupledInput,
    options: CoupledOptions,
    selection: CoupledBlockSelection,
    output: CoupledOutput,
    output_counts: (usize, usize),
) -> i32 {
    native_call(-1, || {
        let CoupledBlockSelection {
            steps,
            active_worlds,
            active_count,
            previous_contact_torques,
        } = selection;
        if steps == 0 {
            return Err("coupled block requires a positive step count".into());
        }
        let handle = unsafe { handle.as_mut() }.ok_or("simulation has been closed")?;
        let scene = &unsafe { input(scene, 1)? }[0];
        let worlds = handle.worlds.worlds().len();
        let active_worlds = unsafe { input(active_worlds, active_count)? };
        if !active_worlds.is_empty()
            && (active_worlds.len() != worlds || active_worlds.iter().any(|&flag| flag > 1))
        {
            return Err("active worlds must be one 0/1 flag per world".into());
        }
        if !matches!(handle.worlds.worlds()[0], World::Rod(_)) {
            return Err("hinge coupling is available for rod batches".into());
        }
        if output_counts != (scene.hinge_count, worlds) {
            return Err(
                "coupled output requires one result per hinge and one result per world".into(),
            );
        }
        output.validate(scene.hinge_count, worlds)?;
        if !(0..=1).contains(&options.require_convergence) {
            return Err("require_convergence needs a 0/1 flag".into());
        }
        let options = CouplingOptions {
            max_trials: options.max_trials,
            tolerance_rad: options.tolerance_rad,
            trust_radius_rad: options.trust_radius_rad,
            require_convergence: options.require_convergence == 1,
        };
        options.validate_step(config)?;
        let targets = unsafe { input(scene.targets, scene.target_count)? };
        handle.validate_targets(targets)?;
        let mesh_offsets = unsafe { input(scene.mesh_offsets, scene.offset_count)? };
        let hinge_offsets = unsafe { input(scene.hinge_offsets, scene.offset_count)? };
        validate_offsets(mesh_offsets, worlds, scene.mesh_count, "mesh")?;
        validate_offsets(hinge_offsets, worlds, scene.hinge_count, "hinge")?;
        let colliders = decode_shapes(unsafe { input(scene.colliders, scene.collider_count)? })?;
        let meshes = unsafe { decode_moving_meshes(input(scene.meshes, scene.mesh_count)?)? };
        let hinges = unsafe { input(scene.hinges, scene.hinge_count)? };
        let previous_contact_torques = if let Some((ptr, count)) = previous_contact_torques {
            if count != 0 && count != scene.hinge_count {
                return Err(
                    "previous contact torques must match the world-major hinge count".into(),
                );
            }
            let torques = unsafe { input(ptr, count)? };
            if torques.iter().any(|torque| !torque.is_finite()) {
                return Err("previous contact torques must be finite".into());
            }
            Some(torques)
        } else {
            None
        };
        let plan = CoupledBlockPlan {
            config,
            steps,
            options,
            colliders: &colliders,
        };
        let anchors = &handle.anchors;

        // A numeric error discards all staged worlds; a strict rejection is world-local.
        let originals = handle.worlds.worlds();
        let trials = run_batch(
            &mut Batch::replicated((), worlds)?,
            handle.threads,
            handle.executor.as_mut(),
            |world, _| {
                if active_worlds.get(world) == Some(&0) {
                    return Ok(None);
                }
                let mut body = originals[world].clone();
                let World::Rod(rod) = &mut body else {
                    unreachable!("validated rod batch")
                };
                if !targets.is_empty() {
                    let start = world * anchors.len();
                    for (&pin, &target) in
                        anchors.iter().zip(&targets[start..start + anchors.len()])
                    {
                        rod.set_anchor(pin, Some(target))?;
                    }
                }
                let hinge_range = hinge_offsets[world]..hinge_offsets[world + 1];
                let seed = previous_contact_torques.map(|torques| {
                    if torques.is_empty() {
                        torques
                    } else {
                        &torques[hinge_range.clone()]
                    }
                });
                run_coupled_world(
                    rod,
                    &plan,
                    &meshes[mesh_offsets[world]..mesh_offsets[world + 1]],
                    &hinges[hinge_range],
                    seed,
                )
                .map(|result| Some((body, result)))
            },
        )?;
        let trials = trials
            .into_iter()
            .enumerate()
            .map(|(world, result)| result.map_err(|error| format!("world {world}: {error}")))
            .collect::<Result<Vec<_>, _>>()?;

        for (world, result) in trials.into_iter().enumerate() {
            let start = hinge_offsets[world];
            let Some((body, result)) = result else {
                unsafe {
                    output.write_world(world, PredictedCoupledHingeBlockWorldResult::default());
                }
                for (index, hinge) in hinges[start..hinge_offsets[world + 1]].iter().enumerate() {
                    unsafe {
                        output.write_hinge(
                            start + index,
                            CoupledHingeBlockHingeResult {
                                last_result: CoupledHingeResult {
                                    state: hinge.state,
                                    contact_torque_nm: 0.0,
                                },
                                mean_contact_torque_nm: 0.0,
                            },
                        )
                    };
                }
                continue;
            };
            if let Some(diagnostics) = result.last_diagnostics {
                handle.worlds.worlds_mut()[world] = body;
                handle.diagnostics[world] = diagnostics;
            }
            let completed = result.world_result.block.steps_completed;
            unsafe { output.write_world(world, result.world_result) };
            for (index, (state, torque)) in result
                .states
                .into_iter()
                .zip(result.candidate_torques)
                .enumerate()
            {
                let mean_contact_torque_nm = if completed == 0 {
                    0.0
                } else {
                    result.mean_torques.get(index).copied().unwrap_or(torque)
                };
                unsafe {
                    output.write_hinge(
                        start + index,
                        CoupledHingeBlockHingeResult {
                            last_result: CoupledHingeResult {
                                state,
                                contact_torque_nm: torque,
                            },
                            mean_contact_torque_nm,
                        },
                    );
                }
            }
        }
        Ok(0)
    })
}

fn run_coupled_world(
    rod: &mut Rod,
    plan: &CoupledBlockPlan<'_>,
    meshes: &[MeshCollider],
    row: &[CoupledHinge],
    previous_contact_torques: Option<&[f64]>,
) -> Result<CoupledRun, String> {
    let CoupledBlockPlan {
        config,
        steps,
        options,
        colliders,
    } = *plan;
    let attachments: Vec<_> = row.iter().map(CoupledHinge::attachment).collect();
    let torques: Vec<_> = row.iter().map(|item| item.external_torque_nm).collect();
    let mut states: Vec<_> = row.iter().map(|item| item.state).collect();
    let scene = RodHingeScene {
        colliders,
        meshes,
        hinges: &attachments,
        external_torques_nm: &torques,
    };
    let mut mean_torques = if steps > 1 {
        vec![0.0; row.len()]
    } else {
        Vec::new()
    };
    let mut completed = 0;
    let mut total_trials = 0usize;
    let mut last_diagnostics = None;
    let mut seed = previous_contact_torques.map(<[f64]>::to_vec);
    let mut predictions_attempted = 0usize;
    let mut predictions_accepted = 0usize;
    let mut max_accepted_residual_rad = 0.0_f64;
    let (accepted, last) = loop {
        let outcome = if let Some(seed) = &seed {
            let result =
                step_rod_hinges_with_prediction(rod, &mut states, config, scene, options, seed)?;
            predictions_attempted += usize::from(result.prediction_attempted);
            predictions_accepted += usize::from(result.prediction_accepted);
            result.outcome
        } else {
            step_rod_hinges_with_status(rod, &mut states, config, scene, options)?
        };
        let (accepted, report) = match outcome {
            CouplingOutcome::Advanced(report) => (true, report),
            CouplingOutcome::Rejected(report) => (false, report),
        };
        total_trials = total_trials
            .checked_add(report.trials)
            .ok_or("coupled block trial count overflow")?;
        if accepted {
            completed += 1;
            last_diagnostics = Some(report.rod.into());
            max_accepted_residual_rad = max_accepted_residual_rad.max(report.residual_rad);
            for (sum, &torque) in mean_torques.iter_mut().zip(&report.contact_torques_nm) {
                *sum += torque;
            }
        }
        if !accepted || completed == steps {
            break (accepted, report);
        }
        if let Some(seed) = &mut seed {
            *seed = report.contact_torques_nm;
        }
    };
    if completed > 0 {
        for mean in &mut mean_torques {
            *mean /= completed as f64;
            if !mean.is_finite() {
                return Err("coupled block mean torque is outside the represented range".into());
            }
        }
    }
    Ok(CoupledRun {
        world_result: PredictedCoupledHingeBlockWorldResult {
            block: CoupledHingeBlockWorldResult {
                last_result: CoupledWorldResult {
                    residual_rad: last.residual_rad,
                    trials: last.trials,
                    accepted: i32::from(accepted),
                    converged: i32::from(last.converged),
                },
                steps_completed: completed,
                total_trials,
            },
            predictions_attempted,
            predictions_accepted,
            max_accepted_residual_rad,
        },
        states,
        candidate_torques: last.contact_torques_nm,
        mean_torques,
        last_diagnostics,
    })
}

// Vec3 is repr(C) with exactly three f64 fields. The ABI exposes these rows
// as a flat double array for callers that use a world-major tensor.
const _: () = assert!(
    size_of::<Vec3>() == 3 * size_of::<f64>()
        && std::mem::align_of::<Vec3>() == std::mem::align_of::<f64>()
);

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_set_vertex_forces(
    handle: *mut Handle,
    forces_xyz: *const f64,
    forces_len: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_mut() }.ok_or("simulation has been closed")?;
        if forces_len != 0 && forces_len != handle.vertex_force_length()? {
            return Err("external forces require three doubles per vertex and world".into());
        }
        let vectors = unsafe { input(forces_xyz.cast::<Vec3>(), forces_len / 3)? };
        if vectors.iter().any(|force| !force.is_finite()) {
            return Err("external vertex forces must be finite".into());
        }
        let vertices = handle.vertices;
        for (index, world) in handle.worlds.worlds_mut().iter_mut().enumerate() {
            let row = if vectors.is_empty() {
                &[]
            } else {
                &vectors[index * vertices..(index + 1) * vertices]
            };
            match world {
                World::Rod(rod) => rod.held_forces.set_validated(row),
                World::Cloth(cloth) => cloth.held_forces.set_validated(row),
                World::Solid(solid) => solid.held_forces.set_validated(row),
            }
        }
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_get_vertex_forces(
    handle: *const Handle,
    forces_xyz: *mut f64,
    forces_len: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_ref() }.ok_or("simulation has been closed")?;
        if forces_len != handle.vertex_force_length()? {
            return Err("external forces require three doubles per vertex and world".into());
        }
        let output = forces_xyz.cast::<Vec3>();
        validate_buffer(output, forces_len / 3)?;
        for (index, world) in handle.worlds.worlds().iter().enumerate() {
            let forces = match world {
                World::Rod(rod) => rod.vertex_forces(),
                World::Cloth(cloth) => cloth.vertex_forces(),
                World::Solid(solid) => solid.vertex_forces(),
            };
            let row = unsafe { output.add(index * handle.vertices) };
            if let Some(forces) = forces {
                unsafe { copy_nonoverlapping(forces.as_ptr(), row, handle.vertices) };
            } else {
                unsafe { row.write_bytes(0, handle.vertices) };
            }
        }
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_observe(
    handle: *const Handle,
    positions: *mut Vec3,
    velocities: *mut Vec3,
    vertex_count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_ref() }.ok_or("simulation has been closed")?;
        if vertex_count != handle.vertices * handle.worlds.worlds().len() {
            return Err("observation buffer size must be vertex count times world count".into());
        }
        validate_buffer(positions, vertex_count)?;
        validate_buffer(velocities, vertex_count)?;
        for (index, world) in handle.worlds.worlds().iter().enumerate() {
            let (xyz, v) = match world {
                World::Rod(rod) => (rod.positions(), rod.velocities()),
                World::Cloth(cloth) => (cloth.positions(), cloth.velocities()),
                World::Solid(solid) => (solid.positions(), solid.velocities()),
            };
            let offset = index * handle.vertices;
            unsafe {
                copy_nonoverlapping(xyz.as_ptr(), positions.add(offset), handle.vertices);
                copy_nonoverlapping(v.as_ptr(), velocities.add(offset), handle.vertices);
            }
        }
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_diagnostics(
    handle: *const Handle,
    rows: *mut Diagnostics,
    count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_ref() }.ok_or("simulation has been closed")?;
        if count != handle.diagnostics.len() {
            return Err("diagnostics buffer size must equal the world count".into());
        }
        validate_buffer(rows, count)?;
        unsafe { copy_nonoverlapping(handle.diagnostics.as_ptr(), rows, count) };
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_solid_diagnostics(
    handle: *const Handle,
    rows: *mut SolidReport,
    world_count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_ref() }.ok_or("simulation has been closed")?;
        let worlds = handle.worlds.worlds();
        if world_count != worlds.len() {
            return Err("solid diagnostics need one row per world".into());
        }
        if !worlds.iter().all(|world| matches!(world, World::Solid(_))) {
            return Err("solid diagnostics are available for solid batches".into());
        }
        validate_buffer(rows, world_count)?;
        for (index, world) in worlds.iter().enumerate() {
            let World::Solid(solid) = world else {
                unreachable!("batch kind was checked before writing solid diagnostics");
            };
            unsafe { rows.add(index).write(solid.diagnostics().into()) };
        }
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_solid_plane_contacts(
    handle: *const Handle,
    counts: *mut usize,
    world_count: usize,
    output: *mut PlaneContact,
    count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_ref() }.ok_or("simulation has been closed")?;
        let worlds = handle.worlds.worlds();
        if world_count != worlds.len() {
            return Err("plane contacts require one count per world".into());
        }
        validate_buffer(counts, world_count)?;
        let mut total = 0usize;
        let mut rows = Vec::with_capacity(world_count);
        for (i, world) in worlds.iter().enumerate() {
            let World::Solid(body) = world else {
                return Err("plane contacts require a solid batch".into());
            };
            let points = body
                .plane_contacts()
                .map_err(|e| format!("world {i}: {e}"))?;
            total = total
                .checked_add(points.len())
                .ok_or("plane contact count overflow")?;
            rows.push(points);
        }
        let query = output.is_null() && count == 0;
        if !query {
            if count != total {
                return Err("plane contacts require the sum of per-world counts".into());
            }
            validate_buffer(output, count)?;
        }
        let mut offset = 0;
        for (i, row) in rows.into_iter().enumerate() {
            unsafe { counts.add(i).write(row.len()) };
            if !query {
                for point in row {
                    unsafe { output.add(offset).write(point) };
                    offset += 1;
                }
            }
        }
        Ok(0)
    })
}

fn plane_rows(handle: &Handle) -> Result<Vec<&[PlaneReaction]>, String> {
    handle
        .worlds
        .worlds()
        .iter()
        .enumerate()
        .map(|(i, world)| {
            let World::Solid(body) = world else {
                return Err("plane reactions require a solid batch".into());
            };
            body.plane_reactions()
                .map_err(|e| format!("world {i}: {e}"))
        })
        .collect()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_solid_plane_reaction_counts(
    handle: *const Handle,
    counts: *mut usize,
    world_count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_ref() }.ok_or("simulation has been closed")?;
        let rows = plane_rows(handle)?;
        if world_count != rows.len() {
            return Err("plane reaction counts require one entry per world".into());
        }
        validate_buffer(counts, world_count)?;
        for (i, row) in rows.iter().enumerate() {
            unsafe { counts.add(i).write(row.len()) };
        }
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_solid_plane_reactions(
    handle: *const Handle,
    output: *mut PlaneReaction,
    count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_ref() }.ok_or("simulation has been closed")?;
        let rows = plane_rows(handle)?;
        let total = rows
            .iter()
            .try_fold(0usize, |n, row| n.checked_add(row.len()))
            .ok_or("plane reaction count overflow")?;
        if total != count {
            return Err("plane reaction buffer must match the sum of per-world counts".into());
        }
        if count > 0 {
            validate_buffer(output, count)?;
            let mut offset = 0;
            for row in rows {
                unsafe { copy_nonoverlapping(row.as_ptr(), output.add(offset), row.len()) };
                offset += row.len();
            }
        }
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_solid_element_count(handle: *const Handle, per_world: *mut usize) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_ref() }.ok_or("simulation has been closed")?;
        validate_buffer(per_world, 1)?;
        let World::Solid(solid) = &handle.worlds.worlds()[0] else {
            return Err("element count requires a solid batch".into());
        };
        unsafe { per_world.write(solid.element_count()) };
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_solid_elastic_response(
    handle: *const Handle,
    elements: *mut SolidElementResponse,
    element_count: usize,
    forces: *mut Vec3,
    vertex_count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_ref() }.ok_or("simulation has been closed")?;
        let worlds = handle.worlds.worlds();
        let World::Solid(first) = &worlds[0] else {
            return Err("elastic response requires a solid batch".into());
        };
        let cells = first.element_count();
        if cells.checked_mul(worlds.len()) != Some(element_count)
            || handle.vertices.checked_mul(worlds.len()) != Some(vertex_count)
        {
            return Err("elastic response buffers must match the solid batch dimensions".into());
        }
        validate_buffer(elements, element_count)?;
        validate_buffer(forces, vertex_count)?;
        // Stage all worlds so a numerical error cannot expose a partial batch.
        let mut responses = Vec::with_capacity(worlds.len());
        for (index, world) in worlds.iter().enumerate() {
            let World::Solid(solid) = world else {
                return Err("expected a homogeneous solid batch".into());
            };
            let response = solid
                .elastic_response()
                .map_err(|e| format!("world {index}: {e}"))?;
            if response.elements.len() != cells
                || response.elastic_forces_n.len() != handle.vertices
            {
                return Err("inconsistent solid batch dimensions".into());
            }
            responses.push(response);
        }
        for (index, response) in responses.iter().enumerate() {
            unsafe {
                copy_nonoverlapping(
                    response.elements.as_ptr(),
                    elements.add(index * cells),
                    cells,
                );
                copy_nonoverlapping(
                    response.elastic_forces_n.as_ptr(),
                    forces.add(index * handle.vertices),
                    handle.vertices,
                );
            }
        }
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_rod_mesh_reaction_count(
    handle: *const Handle,
    per_world: *mut usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_ref() }.ok_or("simulation has been closed")?;
        validate_buffer(per_world, 1)?;
        let count = handle.mesh_reaction_count()?;
        unsafe { per_world.write(count) };
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_rod_mesh_reaction_counts(
    handle: *const Handle,
    counts: *mut usize,
    world_count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_ref() }.ok_or("simulation has been closed")?;
        if world_count != handle.worlds.worlds().len() {
            return Err("mesh reaction counts buffer must have one entry per world".into());
        }
        validate_buffer(counts, world_count)?;
        for (index, row) in handle.mesh_reaction_rows().enumerate() {
            unsafe { counts.add(index).write(row?.len()) };
        }
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_rod_mesh_reactions(
    handle: *const Handle,
    output: *mut MeshReaction,
    count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_ref() }.ok_or("simulation has been closed")?;
        let total = handle.mesh_reaction_rows().try_fold(0usize, |total, row| {
            total
                .checked_add(row?.len())
                .ok_or_else(|| "mesh reaction count overflow".to_owned())
        })?;
        if total != count {
            return Err(
                "mesh reaction buffer size must equal the sum of each world's reaction count"
                    .into(),
            );
        }
        if count == 0 {
            return Ok(0);
        }
        validate_buffer(output, count)?;
        let mut offset = 0;
        for row in handle.mesh_reaction_rows() {
            let row = row?;
            unsafe {
                copy_nonoverlapping(row.as_ptr(), output.add(offset), row.len());
            }
            offset += row.len();
        }
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_rod_forces(
    handle: *const Handle,
    axial: *mut f64,
    edge_count: usize,
    contact: *mut Vec3,
    vertex_count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_ref() }.ok_or("simulation has been closed")?;
        let worlds = handle.worlds.worlds();
        if !matches!(worlds[0], World::Rod(_)) {
            return Err("rod forces are only available for a rod batch".into());
        }
        let per_rod_edges = handle.vertices - 1;
        if edge_count != per_rod_edges * worlds.len()
            || vertex_count != handle.vertices * worlds.len()
        {
            return Err("rod force buffer sizes must match the batch dimensions".into());
        }
        validate_buffer(axial, edge_count)?;
        validate_buffer(contact, vertex_count)?;
        for (index, world) in worlds.iter().enumerate() {
            let World::Rod(rod) = world else {
                return Err("expected a homogeneous rod batch".into());
            };
            unsafe {
                copy_nonoverlapping(
                    rod.axial_forces().as_ptr(),
                    axial.add(index * per_rod_edges),
                    per_rod_edges,
                );
                copy_nonoverlapping(
                    rod.contact_forces().as_ptr(),
                    contact.add(index * handle.vertices),
                    handle.vertices,
                );
            }
        }
        Ok(0)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;

    const REST: [Vec3; 4] = [
        Vec3::new(0.0, 0.0, 0.008),
        Vec3::new(0.04, 0.0, 0.008),
        Vec3::new(0.0, 0.04, 0.008),
        Vec3::new(0.04, 0.04, 0.011),
    ];
    const TRIANGLES: [[usize; 3]; 2] = [[0, 1, 2], [1, 3, 2]];
    const CLOTH_UV: [[f64; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
    const MEMBRANE_SCALES: [[f64; 2]; 2] = [[0.5, 4.0], [2.0, 0.25]];
    const PIN: usize = 0;
    const CONFIG: StepConfig = StepConfig {
        dt: 0.004,
        substeps: 2,
        iterations: 8,
        gravity: Vec3::new(0.0, 0.0, -9.81),
        damping: 0.3,
    };
    const FLOOR: Shape = Shape {
        tag: 1,
        vector: Vec3::Z,
        parameter: 0.0,
        friction: 0.3,
    };

    struct TestCloth(*mut Handle);
    type WeaveView<'a> = Option<(&'a [[f64; 2]], f64)>;

    impl TestCloth {
        fn create(materials: &[ClothMaterial]) -> Self {
            let rows = materials
                .iter()
                .copied()
                .map(ClothOptions::from)
                .collect::<Vec<_>>();
            let pointer = unsafe {
                sbs_cloth_create_materials(
                    REST.as_ptr(),
                    REST.len(),
                    TRIANGLES.as_ptr(),
                    TRIANGLES.len(),
                    &PIN,
                    1,
                    rows.as_ptr(),
                    rows.len(),
                    rows.len(),
                    2,
                )
            };
            assert!(!pointer.is_null(), "{}", last_error());
            Self(pointer)
        }

        fn singleton(material: ClothMaterial) -> Self {
            let pointer = unsafe {
                sbs_cloth_create(
                    REST.as_ptr(),
                    REST.len(),
                    TRIANGLES.as_ptr(),
                    TRIANGLES.len(),
                    &PIN,
                    1,
                    material.into(),
                    1,
                    1,
                )
            };
            assert!(!pointer.is_null(), "{}", last_error());
            Self(pointer)
        }

        fn step(&self, targets: &[Vec3]) {
            let result =
                unsafe { sbs_step(self.0, CONFIG, targets.as_ptr(), targets.len(), &FLOOR, 1) };
            assert_eq!(result, 0, "{}", last_error());
        }

        fn reset_materials(&self, materials: &[ClothMaterial], mask: &[u8]) -> i32 {
            let rows = materials
                .iter()
                .copied()
                .map(ClothOptions::from)
                .collect::<Vec<_>>();
            let mask_ptr = if mask.is_empty() {
                null()
            } else {
                mask.as_ptr()
            };
            unsafe {
                sbs_cloth_reset_materials(self.0, rows.as_ptr(), rows.len(), mask_ptr, mask.len())
            }
        }

        fn snapshot(&self) -> Vec<ClothSnapshot> {
            let handle = unsafe { &*self.0 };
            handle
                .worlds
                .worlds()
                .iter()
                .zip(&handle.diagnostics)
                .map(|(world, report)| {
                    let World::Cloth(cloth) = world else {
                        unreachable!()
                    };
                    ClothSnapshot {
                        positions: cloth.positions().to_vec(),
                        velocities: cloth.velocities().to_vec(),
                        material: cloth.material(),
                        measurements: [
                            report.max_abs_stretch,
                            report.max_bend_error_rad,
                            report.max_penetration_m,
                            report.peak_tension_n,
                            report.peak_contact_force_n,
                        ]
                        .map(f64::to_bits),
                        contacts: report.active_contacts,
                    }
                })
                .collect()
        }

        fn self_contact_friction(&self) -> Vec<Option<f64>> {
            let handle = unsafe { &*self.0 };
            handle
                .worlds
                .worlds()
                .iter()
                .map(|world| {
                    let World::Cloth(cloth) = world else {
                        unreachable!()
                    };
                    cloth.self_contact_friction()
                })
                .collect()
        }

        fn set_weave(&self, uv: &[[f64; 2]], ratio: f64) -> i32 {
            let coordinates = uv.as_flattened();
            unsafe { sbs_set_cloth_weave(self.0, coordinates.as_ptr(), coordinates.len(), ratio) }
        }

        fn weaves(&self) -> Vec<WeaveView<'_>> {
            let handle = unsafe { &*self.0 };
            handle
                .worlds
                .worlds()
                .iter()
                .map(|world| {
                    let World::Cloth(cloth) = world else {
                        unreachable!()
                    };
                    cloth.weave()
                })
                .collect()
        }

        fn set_membrane_scales(&self, scales: Option<&[[f64; 2]]>) -> i32 {
            let (data, count) = scales.map_or((null(), 0), |scales| {
                let scales = scales.as_flattened();
                (scales.as_ptr(), scales.len())
            });
            unsafe { sbs_set_cloth_membrane_scales(self.0, data, count) }
        }

        fn membrane_scales(&self) -> Vec<Option<&[[f64; 2]]>> {
            let handle = unsafe { &*self.0 };
            handle
                .worlds
                .worlds()
                .iter()
                .map(|world| {
                    let World::Cloth(cloth) = world else {
                        unreachable!()
                    };
                    cloth.membrane_scales()
                })
                .collect()
        }
    }

    impl Drop for TestCloth {
        fn drop(&mut self) {
            unsafe { sbs_destroy(self.0) };
        }
    }

    #[derive(Debug, PartialEq)]
    struct ClothSnapshot {
        positions: Vec<Vec3>,
        velocities: Vec<Vec3>,
        material: ClothMaterial,
        measurements: [u64; 5],
        contacts: usize,
    }

    fn last_error() -> String {
        unsafe { CStr::from_ptr(sbs_last_error()) }
            .to_string_lossy()
            .into_owned()
    }

    const SOLID_REST: [Vec3; 4] = [
        Vec3::new(0.0, 0.0, 0.04),
        Vec3::new(0.04, 0.0, 0.04),
        Vec3::new(0.0, 0.04, 0.04),
        Vec3::new(0.0, 0.0, 0.08),
    ];
    const SOLID_TET: [usize; 4] = [0, 1, 2, 3];
    const SOLID_MATERIAL: SolidOptions = SolidOptions {
        density_kg_m3: 1000.0,
        young_modulus_pa: 200_000.0,
        poisson_ratio: 0.3,
        radius_m: 0.001,
    };
    const SOLID_EMPTY_REPORT: SolidReport = SolidReport {
        max_abs_stretch: 0.0,
        max_abs_green_strain: 0.0,
        max_abs_volume_change: 0.0,
        min_volume_ratio: 1.0,
        max_penetration_m: 0.0,
        active_contacts: 0,
    };

    struct TestSolid(*mut Handle, usize);

    impl TestSolid {
        fn create(worlds: usize) -> Self {
            let pointer = unsafe {
                sbs_solid_create(
                    SOLID_REST.as_ptr(),
                    SOLID_REST.len(),
                    &SOLID_TET,
                    1,
                    &PIN,
                    1,
                    SOLID_MATERIAL,
                    worlds,
                    2,
                )
            };
            assert!(!pointer.is_null(), "{}", last_error());
            Self(pointer, worlds)
        }

        fn step(&self, targets: &[Vec3], colliders: &[Shape]) -> i32 {
            unsafe {
                sbs_step(
                    self.0,
                    CONFIG,
                    targets.as_ptr(),
                    targets.len(),
                    colliders.as_ptr(),
                    colliders.len(),
                )
            }
        }

        fn snapshot(&self) -> Vec<SolidSnapshot> {
            let vertices = SOLID_REST.len();
            let mut positions = vec![[Vec3::ZERO; SOLID_REST.len()]; self.1];
            let mut velocities = positions.clone();
            let mut forces = vec![[0.0; 3 * SOLID_REST.len()]; self.1];
            let mut reports = vec![SOLID_EMPTY_REPORT; self.1];
            assert_eq!(
                unsafe {
                    sbs_observe(
                        self.0,
                        positions.as_mut_ptr().cast(),
                        velocities.as_mut_ptr().cast(),
                        self.1 * vertices,
                    )
                },
                0
            );
            assert_eq!(
                unsafe {
                    sbs_get_vertex_forces(self.0, forces.as_mut_ptr().cast(), self.1 * vertices * 3)
                },
                0
            );
            assert_eq!(
                unsafe { sbs_solid_diagnostics(self.0, reports.as_mut_ptr(), self.1) },
                0
            );
            positions
                .into_iter()
                .zip(velocities)
                .zip(forces)
                .zip(reports)
                .map(
                    |(((positions, velocities), forces), report)| SolidSnapshot {
                        positions,
                        velocities,
                        forces,
                        report,
                    },
                )
                .collect()
        }
    }

    impl Drop for TestSolid {
        fn drop(&mut self) {
            unsafe { sbs_destroy(self.0) };
        }
    }

    #[derive(Debug, PartialEq)]
    struct SolidSnapshot {
        positions: [Vec3; SOLID_REST.len()],
        velocities: [Vec3; SOLID_REST.len()],
        forces: [f64; 3 * SOLID_REST.len()],
        report: SolidReport,
    }

    #[test]
    fn solid_batch_observes_analytic_contact_and_replays_forced_states() {
        let batch = TestSolid::create(2);
        let rest = batch.snapshot();
        assert_eq!(rest[0].positions, SOLID_REST);
        assert_eq!(rest[1].report, SOLID_EMPTY_REPORT);
        assert_eq!(unsafe { sbs_set_persistent_workers(batch.0, 1) }, 0);

        let mut forces = [[0.0; 3 * SOLID_REST.len()]; 2];
        forces[0][3] = 0.25;
        forces[1][4] = -0.3;
        let flat_forces = forces.as_flattened();
        assert_eq!(
            unsafe { sbs_set_vertex_forces(batch.0, flat_forces.as_ptr(), flat_forces.len()) },
            0
        );
        let floor = Shape {
            parameter: 0.0398,
            ..FLOOR
        };
        let targets = [
            SOLID_REST[0] + Vec3::X * 0.001,
            SOLID_REST[0] + Vec3::Y * 0.002,
        ];
        // Observe the solver's contact counts in the same substep as the impact.
        let config = StepConfig {
            substeps: 1,
            ..CONFIG
        };
        assert_eq!(
            unsafe { sbs_step(batch.0, config, targets.as_ptr(), targets.len(), &floor, 1) },
            0,
            "{}",
            last_error()
        );
        let advanced = batch.snapshot();
        let mut common = [Diagnostics::from(SolidDiagnostics::default()); 2];
        assert_eq!(
            unsafe { sbs_diagnostics(batch.0, common.as_mut_ptr(), 2) },
            0
        );
        for (index, state) in advanced.iter().enumerate() {
            assert_eq!(state.positions[0], targets[index]);
            assert_eq!(state.forces, forces[index]);
            assert!(state.report.max_abs_stretch > 0.0);
            assert!(state.report.max_abs_green_strain > 0.0);
            assert!(state.report.max_abs_volume_change > 0.0);
            assert!(state.report.min_volume_ratio > 0.0);
            assert!(state.report.active_contacts > 0);
            assert_eq!(state.report.max_abs_stretch, common[index].max_abs_stretch);
            assert_eq!(
                state.report.max_penetration_m,
                common[index].max_penetration_m
            );
            assert_eq!(state.report.active_contacts, common[index].active_contacts);
            assert!(common[index].peak_contact_force_n.is_nan());
        }

        let checkpoint = unsafe { sbs_checkpoint_create(batch.0) };
        assert!(!checkpoint.is_null());
        assert_eq!(
            unsafe { sbs_reset_selected(batch.0, [1, 0].as_ptr(), 2) },
            0
        );
        let reset = batch.snapshot();
        assert_eq!(reset[0], rest[0]);
        assert_eq!(reset[1], advanced[1]);
        assert_eq!(
            unsafe { sbs_checkpoint_restore_selected(batch.0, checkpoint, [1, 0].as_ptr(), 2) },
            0
        );
        unsafe { sbs_checkpoint_destroy(checkpoint) };
        assert_eq!(batch.snapshot(), advanced);
    }

    #[test]
    fn solid_failed_step_restores_diagnostics_and_held_anchor_target() {
        let batch = TestSolid::create(1);
        let control = TestSolid::create(1);
        let initial_target = SOLID_REST[0] + Vec3::Y * 0.001;
        assert_eq!(batch.step(&[initial_target], &[]), 0);
        assert_eq!(control.step(&[initial_target], &[]), 0);
        let before_failure = batch.snapshot();
        assert_eq!(batch.step(&[Vec3::new(f64::MAX, 0.0, 0.04)], &[]), -1);
        assert!(last_error().contains("world 0"));
        assert_eq!(batch.snapshot(), before_failure);
        assert_eq!(batch.step(&[], &[]), 0, "{}", last_error());
        assert_eq!(control.step(&[], &[]), 0);
        assert_eq!(batch.snapshot(), control.snapshot());
    }

    #[test]
    fn solid_batch_rejects_compliant_or_moving_meshes_before_any_world_advances() {
        let batch = TestSolid::create(2);
        let before = batch.snapshot();
        let vertices = [Vec3::ZERO, Vec3::X, Vec3::Y];
        let triangle = [0, 1, 2];
        let mesh = unsafe { sbs_mesh_create(vertices.as_ptr(), vertices.len(), &triangle, 1) };
        assert!(!mesh.is_null(), "{}", last_error());
        let moving = MovingMeshInstance {
            pose: MeshInstance {
                mesh,
                translation: Vec3::ZERO,
                rotation_wxyz: [1.0, 0.0, 0.0, 0.0],
                friction: 0.3,
                normal_compliance: 1e-4,
            },
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
        };
        let targets = [
            SOLID_REST[0] + Vec3::X * 0.01,
            SOLID_REST[0] + Vec3::Y * 0.01,
        ];
        let shared = unsafe {
            sbs_step_with_meshes(
                batch.0,
                CONFIG,
                targets.as_ptr(),
                2,
                null(),
                0,
                &moving.pose,
                1,
            )
        };
        assert_eq!(shared, -1);
        assert!(last_error().contains("compliance"));
        assert_eq!(batch.snapshot(), before);
        let moving_surface = MovingMeshInstance {
            pose: MeshInstance {
                normal_compliance: 0.0,
                ..moving.pose
            },
            linear_velocity: Vec3::X,
            angular_velocity: Vec3::ZERO,
        };
        assert_eq!(
            unsafe {
                sbs_step_with_moving_meshes(
                    batch.0,
                    CONFIG,
                    targets.as_ptr(),
                    2,
                    null(),
                    0,
                    &moving_surface,
                    1,
                )
            },
            -1
        );
        assert!(last_error().contains("static"));
        let offsets = [0, 0, 1];
        let per_world = unsafe {
            sbs_step_with_world_meshes(
                batch.0,
                CONFIG,
                targets.as_ptr(),
                2,
                null(),
                0,
                &moving,
                1,
                offsets.as_ptr(),
                offsets.len(),
            )
        };
        unsafe { sbs_mesh_destroy(mesh) };
        assert_eq!(per_world, -1);
        assert!(last_error().contains("compliance"));
        assert_eq!(batch.snapshot(), before);

        let offsets = [0, 0, 0];
        let empty = unsafe {
            sbs_step_with_world_meshes(
                batch.0,
                CONFIG,
                targets.as_ptr(),
                2,
                null(),
                0,
                null(),
                0,
                offsets.as_ptr(),
                offsets.len(),
            )
        };
        assert_eq!(empty, 0, "{}", last_error());
        assert_eq!(batch.snapshot()[0].positions[0], targets[0]);
    }

    #[test]
    fn elastic_response_validates_both_output_buffers_before_writing() {
        let batch = TestSolid::create(2);
        let mut count = 0;
        assert_eq!(unsafe { sbs_solid_element_count(batch.0, &mut count) }, 0);
        assert_eq!(count, 1);
        let sentinel = SolidElementResponse {
            volume_ratio: -1.0,
            ..Default::default()
        };
        let mut elements = [sentinel; 2];
        let mut forces = [Vec3::X; 8];
        for (ne, nv) in [(1, 8), (2, 4), (usize::MAX, 8)] {
            assert_eq!(
                unsafe {
                    sbs_solid_elastic_response(
                        batch.0,
                        elements.as_mut_ptr(),
                        ne,
                        forces.as_mut_ptr(),
                        nv,
                    )
                },
                -1
            );
        }
        assert_eq!(
            unsafe { sbs_solid_elastic_response(batch.0, elements.as_mut_ptr(), 2, null_mut(), 8) },
            -1
        );
        assert_eq!(elements, [sentinel; 2]);
        assert_eq!(forces, [Vec3::X; 8]);
    }

    #[test]
    fn solid_constructor_and_diagnostics_check_topology_kind_and_rows() {
        let invalid_tet = [0, 1, 2, 4];
        assert!(
            unsafe {
                sbs_solid_create(
                    SOLID_REST.as_ptr(),
                    SOLID_REST.len(),
                    &invalid_tet,
                    1,
                    null(),
                    0,
                    SOLID_MATERIAL,
                    1,
                    1,
                )
            }
            .is_null()
        );
        let batch = TestSolid::create(2);
        let cloth = TestCloth::singleton(ClothMaterial::default());
        let sentinel = SolidReport {
            active_contacts: usize::MAX,
            ..SOLID_EMPTY_REPORT
        };
        let mut output = [sentinel; 2];
        assert_eq!(
            unsafe { sbs_solid_diagnostics(batch.0, output.as_mut_ptr(), 1) },
            -1
        );
        assert_eq!(
            unsafe { sbs_solid_diagnostics(cloth.0, output.as_mut_ptr(), 1) },
            -1
        );
        assert!(last_error().contains("solid batches"));
        assert_eq!(unsafe { sbs_solid_diagnostics(batch.0, null_mut(), 2) }, -1);
        assert_eq!(output, [sentinel; 2]);
        assert_eq!(
            unsafe { sbs_solid_diagnostics(batch.0, output.as_mut_ptr(), 2) },
            0
        );
        assert_eq!(output, [SOLID_EMPTY_REPORT; 2]);
    }

    #[test]
    fn cloth_self_contact_friction_prevalidates_the_whole_material_batch() {
        let material = ClothMaterial::default();
        let invalid_gap = ClothMaterial {
            collision_radius: f64::MAX,
            ..material
        };
        let cloth = TestCloth::create(&[material, invalid_gap]);
        let initial = cloth.snapshot();
        assert_eq!(
            unsafe { sbs_set_cloth_self_contact_friction(cloth.0, 0.4) },
            -1
        );
        assert!(last_error().contains("world 1"));
        assert!(last_error().contains("self-contact distance"));
        assert_eq!(cloth.self_contact_friction(), [None, None]);
        assert_eq!(cloth.snapshot(), initial);

        assert_eq!(
            cloth.reset_materials(&[invalid_gap, invalid_gap], &[1, 0]),
            0
        );
        assert_eq!(cloth.reset_materials(&[material, material], &[]), 0);
        assert_eq!(
            unsafe { sbs_set_cloth_self_contact_friction(cloth.0, 0.4) },
            0
        );
        assert_eq!(cloth.self_contact_friction(), [Some(0.4), Some(0.4)]);
        for invalid in [-0.1, f64::INFINITY, f64::NAN] {
            assert_eq!(
                unsafe { sbs_set_cloth_self_contact_friction(cloth.0, invalid) },
                -1
            );
            assert_eq!(cloth.self_contact_friction(), [Some(0.4), Some(0.4)]);
        }
        let wrong_kind = TestRod::singleton(RodMaterial {
            axial_stiffness_n: 80.0,
            bending_stiffness_nm2: 0.002,
            radius_m: 0.004,
        });
        assert_eq!(
            unsafe { sbs_set_cloth_self_contact_friction(wrong_kind.0, 0.4) },
            -1
        );
        assert!(last_error().contains("cloth batches"));
    }

    #[test]
    fn cloth_self_contact_friction_survives_resets_and_checkpoint_selects_modes() {
        let first = ClothMaterial::default();
        let second = ClothMaterial {
            collision_radius: 0.003,
            ..first
        };
        let batch = TestCloth::create(&[first, second]);
        assert_eq!(
            unsafe { sbs_set_cloth_self_contact_friction(batch.0, 0.55) },
            0
        );
        assert_eq!(batch.self_contact_friction(), [Some(0.55), Some(0.55)]);
        let checkpoint = unsafe { sbs_checkpoint_create(batch.0) };
        assert!(!checkpoint.is_null());
        batch.step(&[REST[0] + Vec3::Z * 0.002, REST[0] + Vec3::X * 0.003]);
        assert_eq!(
            unsafe { sbs_reset_selected(batch.0, [1, 0].as_ptr(), 2) },
            0
        );
        assert_eq!(batch.self_contact_friction(), [Some(0.55), Some(0.55)]);
        assert_eq!(batch.reset_materials(&[second, first], &[0, 1]), 0);
        assert_eq!(batch.self_contact_friction(), [Some(0.55), Some(0.55)]);

        assert_eq!(unsafe { sbs_set_cloth_self_contact(batch.0, 1) }, 0);
        assert_eq!(batch.self_contact_friction(), [Some(0.0), Some(0.0)]);
        assert_eq!(
            unsafe { sbs_checkpoint_restore_selected(batch.0, checkpoint, [1, 0].as_ptr(), 2) },
            0
        );
        assert_eq!(batch.self_contact_friction(), [Some(0.55), Some(0.0)]);
        assert_eq!(
            unsafe { sbs_set_cloth_self_contact_friction(batch.0, 0.0) },
            0
        );
        assert_eq!(batch.self_contact_friction(), [Some(0.0), Some(0.0)]);
        assert_eq!(unsafe { sbs_set_cloth_self_contact(batch.0, 0) }, 0);
        assert_eq!(batch.self_contact_friction(), [None, None]);
        assert_eq!(unsafe { sbs_checkpoint_restore(batch.0, checkpoint) }, 0);
        unsafe { sbs_checkpoint_destroy(checkpoint) };
        assert_eq!(batch.self_contact_friction(), [Some(0.55), Some(0.55)]);
    }

    #[test]
    fn cloth_weave_preparation_is_atomic_across_materials() {
        let standard = ClothMaterial::default();
        let compliant = ClothMaterial {
            stretch_compliance: 1e100,
            ..standard
        };
        let batch = TestCloth::create(&[standard, compliant]);
        let mut input_uv = CLOTH_UV;
        assert_eq!(batch.set_weave(&input_uv, 3.0), 0, "{}", last_error());
        input_uv[1] = [0.0, 1.0];
        input_uv[2] = [-1.0, 0.0];
        input_uv[3] = [-1.0, 1.0];
        {
            let weaves = batch.weaves();
            assert_eq!(weaves, [Some((&CLOTH_UV[..], 3.0)); 2]);
            assert_eq!(weaves[0].unwrap().0.as_ptr(), weaves[1].unwrap().0.as_ptr());
        }
        let original = batch.snapshot();
        assert_eq!(batch.set_weave(&input_uv, 1e250), -1);
        assert!(last_error().contains("world 1"), "{}", last_error());
        assert_eq!(batch.weaves(), [Some((&CLOTH_UV[..], 3.0)); 2]);
        assert_eq!(batch.snapshot(), original);

        for bad_ratio in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(batch.set_weave(&CLOTH_UV, bad_ratio), -1);
        }
        let mut nonfinite = CLOTH_UV;
        nonfinite[1][0] = f64::NAN;
        assert_eq!(batch.set_weave(&nonfinite, 1.0), -1);
        assert_eq!(batch.set_weave(&[[0.0; 2]; 4], 1.0), -1);
        assert_eq!(batch.set_weave(&CLOTH_UV[..3], 1.0), -1);
        assert_eq!(batch.set_weave(&[], 1.0), -1);
        assert_eq!(unsafe { sbs_set_cloth_weave(batch.0, null(), 8, 1.0) }, -1);
        assert_eq!(batch.weaves(), [Some((&CLOTH_UV[..], 3.0)); 2]);
        assert_eq!(batch.snapshot(), original);

        let rod = TestRod::singleton(RodMaterial {
            axial_stiffness_n: 80.0,
            bending_stiffness_nm2: 0.002,
            radius_m: 0.004,
        });
        assert_eq!(unsafe { sbs_set_cloth_weave(rod.0, null(), 0, 1.0) }, -1);
        assert!(last_error().contains("cloth batches"));
    }

    #[test]
    fn cloth_weave_preserves_live_state_and_survives_resets_and_checkpoints() {
        let standard = ClothMaterial::default();
        let dense = ClothMaterial {
            area_density: 0.5,
            ..standard
        };
        let batch = TestCloth::create(&[standard, dense]);
        let mut forces = [0.0; 24];
        forces[5] = 0.02;
        forces[16] = -0.03;
        assert_eq!(
            unsafe { sbs_set_vertex_forces(batch.0, forces.as_ptr(), forces.len()) },
            0
        );
        assert_eq!(
            unsafe { sbs_set_cloth_self_contact_friction(batch.0, 0.4) },
            0
        );
        batch.step(&[REST[0] + Vec3::Z * 0.002, REST[0] + Vec3::X * 0.003]);
        let advanced = batch.snapshot();
        assert_ne!(advanced[0].positions, REST);
        assert_eq!(batch.set_weave(&CLOTH_UV, 3.0), 0, "{}", last_error());
        assert_eq!(batch.snapshot(), advanced);
        assert_eq!(batch.self_contact_friction(), [Some(0.4), Some(0.4)]);
        let mut actual_forces = [0.0; 24];
        assert_eq!(
            unsafe {
                sbs_get_vertex_forces(batch.0, actual_forces.as_mut_ptr(), actual_forces.len())
            },
            0
        );
        assert_eq!(actual_forces, forces);

        let checkpoint = unsafe { sbs_checkpoint_create(batch.0) };
        assert!(!checkpoint.is_null());
        assert_eq!(
            unsafe { sbs_reset_selected(batch.0, [1, 0].as_ptr(), 2) },
            0
        );
        let reset = batch.snapshot();
        assert_eq!(reset[0].positions, REST);
        assert_eq!(reset[1], advanced[1]);
        assert_eq!(batch.weaves(), [Some((&CLOTH_UV[..], 3.0)); 2]);
        assert_eq!(batch.reset_materials(&[standard, standard], &[0, 1]), 0);
        assert_eq!(batch.weaves(), [Some((&CLOTH_UV[..], 3.0)); 2]);

        let reset = batch.snapshot();
        assert_eq!(
            unsafe { sbs_set_cloth_weave(batch.0, null(), 0, f64::NAN) },
            0
        );
        assert_eq!(batch.weaves(), [None, None]);
        assert_eq!(batch.snapshot(), reset);
        assert_eq!(
            unsafe { sbs_checkpoint_restore_selected(batch.0, checkpoint, [0, 1].as_ptr(), 2) },
            0
        );
        assert_eq!(batch.weaves(), [None, Some((&CLOTH_UV[..], 3.0))]);
        assert_eq!(batch.snapshot()[1], advanced[1]);
        assert_eq!(unsafe { sbs_checkpoint_restore(batch.0, checkpoint) }, 0);
        unsafe { sbs_checkpoint_destroy(checkpoint) };
        assert_eq!(batch.snapshot(), advanced);
        assert_eq!(batch.weaves(), [Some((&CLOTH_UV[..], 3.0)); 2]);
    }

    #[test]
    fn cloth_membrane_scale_preparation_checks_every_material_and_weave() {
        let standard = ClothMaterial::default();
        let compliant = ClothMaterial {
            stretch_compliance: 1e100,
            ..standard
        };
        let batch = TestCloth::create(&[standard, compliant]);
        let control = TestCloth::create(&[standard, compliant]);
        let mut input_scales = MEMBRANE_SCALES;
        for cloth in [&batch, &control] {
            assert_eq!(cloth.set_membrane_scales(Some(&input_scales)), 0);
            assert_eq!(cloth.set_weave(&CLOTH_UV, 1e50), 0);
        }
        input_scales[0][0] = 1e170;
        assert_eq!(batch.set_membrane_scales(Some(&input_scales)), -1);
        assert!(last_error().contains("world 1"), "{}", last_error());
        assert_eq!(batch.membrane_scales(), [Some(&MEMBRANE_SCALES[..]); 2]);
        assert_eq!(batch.weaves(), [Some((&CLOTH_UV[..], 1e50)); 2]);
        {
            let scales = batch.membrane_scales();
            assert_eq!(scales[0].unwrap().as_ptr(), scales[1].unwrap().as_ptr());
        }

        for invalid in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(batch.set_membrane_scales(Some(&[[1.0, invalid]; 2])), -1);
        }
        assert_eq!(batch.set_membrane_scales(Some(&MEMBRANE_SCALES[..1])), -1);
        assert_eq!(batch.set_membrane_scales(Some(&[])), -1);
        assert_eq!(
            unsafe { sbs_set_cloth_membrane_scales(batch.0, null(), 4) },
            -1
        );
        assert_eq!(batch.membrane_scales(), [Some(&MEMBRANE_SCALES[..]); 2]);

        let targets = [REST[0] + Vec3::X * 0.005, REST[0] + Vec3::Y * 0.004];
        batch.step(&targets);
        control.step(&targets);
        assert_eq!(batch.snapshot(), control.snapshot());
        assert_ne!(batch.snapshot()[0].positions, REST);

        let rod = TestRod::singleton(RodMaterial {
            axial_stiffness_n: 80.0,
            bending_stiffness_nm2: 0.002,
            radius_m: 0.004,
        });
        assert_eq!(
            unsafe { sbs_set_cloth_membrane_scales(rod.0, null(), 0) },
            -1
        );
        assert!(last_error().contains("cloth batches"));
    }

    #[test]
    fn clearing_cloth_membrane_scales_can_fail_atomically_with_active_weave() {
        let standard = ClothMaterial::default();
        let compliant = ClothMaterial {
            stretch_compliance: 1e100,
            ..standard
        };
        let batch = TestCloth::create(&[standard, compliant]);
        let scales = [[1e-100, 1.0]; 2];
        assert_eq!(batch.set_membrane_scales(Some(&scales)), 0);
        assert_eq!(batch.set_weave(&CLOTH_UV, 1e250), 0, "{}", last_error());
        let initial = batch.snapshot();
        assert_eq!(batch.set_membrane_scales(None), -1);
        assert!(last_error().contains("world 1"), "{}", last_error());
        assert_eq!(batch.membrane_scales(), [Some(&scales[..]); 2]);
        assert_eq!(batch.weaves(), [Some((&CLOTH_UV[..], 1e250)); 2]);
        assert_eq!(batch.snapshot(), initial);

        assert_eq!(unsafe { sbs_set_cloth_weave(batch.0, null(), 0, 0.0) }, 0);
        assert_eq!(batch.set_membrane_scales(None), 0);
        assert_eq!(batch.membrane_scales(), [None, None]);
        assert_eq!(batch.snapshot(), initial);
    }

    #[test]
    fn cloth_membrane_scales_preserve_dynamic_state_and_survive_resets_and_checkpoints() {
        let standard = ClothMaterial::default();
        let dense = ClothMaterial {
            area_density: 0.5,
            stretch_compliance: 4e-4,
            ..standard
        };
        let batch = TestCloth::create(&[standard, dense]);
        assert_eq!(batch.set_weave(&CLOTH_UV, 3.0), 0);
        batch.step(&[REST[0] + Vec3::Z * 0.002, REST[0] + Vec3::X * 0.003]);
        let advanced = batch.snapshot();
        assert_ne!(advanced[0].positions, REST);
        assert_eq!(batch.set_membrane_scales(Some(&MEMBRANE_SCALES)), 0);
        assert_eq!(batch.snapshot(), advanced);
        assert_eq!(batch.weaves(), [Some((&CLOTH_UV[..], 3.0)); 2]);
        let checkpoint = unsafe { sbs_checkpoint_create(batch.0) };
        assert!(!checkpoint.is_null());

        assert_eq!(
            unsafe { sbs_reset_selected(batch.0, [1, 0].as_ptr(), 2) },
            0
        );
        assert_eq!(batch.snapshot()[0].positions, REST);
        assert_eq!(batch.snapshot()[1], advanced[1]);
        assert_eq!(batch.membrane_scales(), [Some(&MEMBRANE_SCALES[..]); 2]);

        assert_eq!(batch.reset_materials(&[standard, standard], &[0, 1]), 0);
        let reset = batch.snapshot();
        assert_eq!(reset[1].material, standard);
        assert_eq!(batch.membrane_scales(), [Some(&MEMBRANE_SCALES[..]); 2]);
        assert_eq!(batch.weaves(), [Some((&CLOTH_UV[..], 3.0)); 2]);
        assert_eq!(batch.set_membrane_scales(None), 0);
        assert_eq!(batch.membrane_scales(), [None, None]);
        assert_eq!(batch.weaves(), [Some((&CLOTH_UV[..], 3.0)); 2]);
        assert_eq!(batch.snapshot(), reset);

        assert_eq!(
            unsafe { sbs_checkpoint_restore_selected(batch.0, checkpoint, [0, 1].as_ptr(), 2) },
            0
        );
        assert_eq!(batch.membrane_scales(), [None, Some(&MEMBRANE_SCALES[..])]);
        assert_eq!(batch.snapshot()[1], advanced[1]);
        assert_eq!(unsafe { sbs_checkpoint_restore(batch.0, checkpoint) }, 0);
        unsafe { sbs_checkpoint_destroy(checkpoint) };
        assert_eq!(batch.membrane_scales(), [Some(&MEMBRANE_SCALES[..]); 2]);
        assert_eq!(batch.snapshot(), advanced);
    }

    #[test]
    fn ordinary_selected_cloth_reset_matches_single_and_all_resets() {
        let material = ClothMaterial::default();
        let next = ClothMaterial {
            area_density: 0.52,
            ..material
        };
        let batch = TestCloth::create(&[material, next]);
        let targets = [REST[0] + Vec3::X * 0.005, REST[0] + Vec3::Y * 0.004];
        batch.step(&targets);
        let started = batch.snapshot();
        let checkpoint = unsafe { sbs_checkpoint_create(batch.0) };
        assert!(!checkpoint.is_null());
        assert_eq!(
            unsafe { sbs_reset_selected(batch.0, [1, 2].as_ptr(), 2) },
            -1
        );
        assert_eq!(unsafe { sbs_reset_selected(batch.0, [1].as_ptr(), 1) }, -1);
        assert_eq!(unsafe { sbs_reset_selected(batch.0, null(), 2) }, -1);
        assert_eq!(
            unsafe { sbs_reset_selected(batch.0, [0, 0].as_ptr(), 2) },
            0
        );
        assert_eq!(batch.snapshot(), started);

        assert_eq!(
            unsafe { sbs_reset_selected(batch.0, [0, 1].as_ptr(), 2) },
            0
        );
        let selected = batch.snapshot();
        assert_eq!(selected[0], started[0]);
        assert_eq!(selected[1].positions, REST);
        assert_eq!(selected[1].material, next);
        assert_eq!(unsafe { sbs_checkpoint_restore(batch.0, checkpoint) }, 0);
        assert_eq!(unsafe { sbs_reset(batch.0, 1) }, 0);
        assert_eq!(batch.snapshot(), selected);

        assert_eq!(unsafe { sbs_reset_selected(batch.0, null(), 0) }, 0);
        let reset_all = batch.snapshot();
        assert_eq!(unsafe { sbs_checkpoint_restore(batch.0, checkpoint) }, 0);
        unsafe { sbs_checkpoint_destroy(checkpoint) };
        assert_eq!(unsafe { sbs_reset(batch.0, usize::MAX) }, 0);
        assert_eq!(batch.snapshot(), reset_all);
        assert_eq!(reset_all[0].material, material);
        assert_eq!(reset_all[1].material, next);
    }

    #[test]
    fn material_staging_uses_opted_in_workers_and_reports_first_original_error() {
        use std::sync::{Mutex, mpsc};
        use std::thread;
        use std::time::Duration;

        let batch = TestCloth::create(&[ClothMaterial::default(); 6]);
        let original = batch.snapshot();
        let mask = [0, 1, 0, 0, 1, 0];
        let materials = [0, 1, 2, 3, 4, 5];
        let caller = thread::current().id();
        let serial_threads = Mutex::new(Vec::new());
        let handle = unsafe { &mut *batch.0 };
        let serial = handle.reset_materials(&materials, &mask, "cloth", |_, index| {
            serial_threads
                .lock()
                .unwrap()
                .push((index, thread::current().id()));
            Err("fixture failure".into())
        });
        assert_eq!(
            serial.unwrap_err(),
            "world 1 cloth material: fixture failure"
        );
        assert_eq!(*serial_threads.lock().unwrap(), [(1, caller)]);

        assert_eq!(unsafe { sbs_set_persistent_workers(batch.0, 1) }, 0);
        let (later_done, later_started) = mpsc::sync_channel(1);
        let later_started = Mutex::new(later_started);
        let workers = Mutex::new(Vec::new());
        let handle = unsafe { &mut *batch.0 };
        let parallel = handle.reset_materials(&materials, &mask, "cloth", |_, index| {
            if index == 1 {
                later_started
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(2))
                    .map_err(|err| err.to_string())?;
            }
            workers
                .lock()
                .unwrap()
                .push((index, thread::current().id()));
            if index == 4 {
                later_done.send(()).unwrap();
            }
            Err("fixture failure".into())
        });
        assert_eq!(
            parallel.unwrap_err(),
            "world 1 cloth material: fixture failure"
        );
        let completed = workers.into_inner().unwrap();
        assert_eq!(completed.len(), 2);
        assert_eq!(completed[0].0, 4);
        assert_ne!(completed[0].1, caller);
        assert_eq!(completed[1], (1, caller));
        assert_eq!(batch.snapshot(), original);
    }

    struct TestRod(*mut Handle);

    impl TestRod {
        const MASS: [f64; 4] = [0.017, 0.021, 0.038, 0.014476436600086844];

        fn create(materials: &[RodMaterial]) -> Self {
            let rows = materials
                .iter()
                .copied()
                .map(RodOptions::from)
                .collect::<Vec<_>>();
            let handle = unsafe {
                sbs_rod_create_materials(
                    REST.as_ptr(),
                    Self::MASS.as_ptr(),
                    REST.len(),
                    &PIN,
                    1,
                    rows.as_ptr(),
                    rows.len(),
                    rows.len(),
                    2,
                )
            };
            assert!(!handle.is_null(), "{}", last_error());
            Self(handle)
        }

        fn singleton(material: RodMaterial) -> Self {
            let handle = unsafe {
                sbs_rod_create(
                    REST.as_ptr(),
                    Self::MASS.as_ptr(),
                    REST.len(),
                    &PIN,
                    1,
                    material.into(),
                    1,
                    1,
                )
            };
            assert!(!handle.is_null(), "{}", last_error());
            Self(handle)
        }

        fn step(&self, targets: &[Vec3]) {
            let result =
                unsafe { sbs_step(self.0, CONFIG, targets.as_ptr(), targets.len(), &FLOOR, 1) };
            assert_eq!(result, 0, "{}", last_error());
        }

        fn reset_materials(&self, materials: &[RodMaterial], mask: &[u8]) -> i32 {
            let rows = materials
                .iter()
                .copied()
                .map(RodOptions::from)
                .collect::<Vec<_>>();
            let mask_ptr = if mask.is_empty() {
                null()
            } else {
                mask.as_ptr()
            };
            unsafe {
                sbs_rod_reset_materials(self.0, rows.as_ptr(), rows.len(), mask_ptr, mask.len())
            }
        }

        fn snapshot(&self) -> Vec<RodSnapshot> {
            let handle = unsafe { &*self.0 };
            handle
                .worlds
                .worlds()
                .iter()
                .zip(&handle.diagnostics)
                .map(|(world, report)| {
                    let World::Rod(rod) = world else {
                        unreachable!()
                    };
                    RodSnapshot {
                        positions: rod.positions().to_vec(),
                        velocities: rod.velocities().to_vec(),
                        material: rod.material(),
                        spins: rod.axial_rolling().map(<[_]>::to_vec),
                        torques: rod.axial_torques_nm().map(<[_]>::to_vec),
                        measurements: [
                            report.max_abs_stretch,
                            report.max_bend_error_rad,
                            report.max_penetration_m,
                            report.peak_tension_n,
                            report.peak_contact_force_n,
                        ],
                        contacts: report.active_contacts,
                    }
                })
                .collect()
        }
    }

    impl Drop for TestRod {
        fn drop(&mut self) {
            unsafe { sbs_destroy(self.0) };
        }
    }

    #[derive(Debug, PartialEq)]
    struct RodSnapshot {
        positions: Vec<Vec3>,
        velocities: Vec<Vec3>,
        material: RodMaterial,
        spins: Option<Vec<RodAxialRollingState>>,
        torques: Option<Vec<f64>>,
        measurements: [f64; 5],
        contacts: usize,
    }

    #[test]
    fn external_vertex_forces_are_atomic_and_checkpointed_for_both_body_types() {
        let rod_material = RodMaterial {
            axial_stiffness_n: 120.0,
            bending_stiffness_nm2: 0.002,
            radius_m: 0.003,
        };
        let rods = TestRod::create(&[rod_material; 2]);
        let cloth_material = ClothMaterial::default();
        let cloth = TestCloth::create(&[cloth_material; 2]);
        for handle in [rods.0, cloth.0] {
            const ROW: usize = REST.len() * 3;
            const COUNT: usize = 2 * ROW;
            let read = || {
                let mut out = [f64::NAN; COUNT];
                assert_eq!(
                    unsafe { sbs_get_vertex_forces(handle, out.as_mut_ptr(), COUNT) },
                    0
                );
                out
            };
            assert_eq!(read(), [0.0; COUNT]);
            let input = std::array::from_fn::<f64, COUNT, _>(|i| (i as f64 + 1.0) * -0.0001);
            let alternate = input.map(|value| value * -3.0);
            assert_eq!(
                unsafe { sbs_set_vertex_forces(handle, input.as_ptr(), COUNT) },
                0
            );
            assert_eq!(read(), input);
            let mut invalid = alternate;
            invalid[COUNT - 1] = f64::NAN;
            assert_eq!(
                unsafe { sbs_set_vertex_forces(handle, invalid.as_ptr(), COUNT) },
                -1
            );
            assert_eq!(
                unsafe { sbs_set_vertex_forces(handle, alternate.as_ptr(), COUNT - 1) },
                -1
            );
            assert_eq!(unsafe { sbs_set_vertex_forces(handle, null(), COUNT) }, -1);
            assert_eq!(read(), input);
            let mut sentinel = [9.0; COUNT];
            assert_eq!(
                unsafe { sbs_get_vertex_forces(handle, sentinel.as_mut_ptr(), COUNT - 1) },
                -1
            );
            assert_eq!(sentinel, [9.0; COUNT]);

            let checkpoint = unsafe { sbs_checkpoint_create(handle) };
            assert!(!checkpoint.is_null());
            assert_eq!(
                unsafe { sbs_set_vertex_forces(handle, alternate.as_ptr(), COUNT) },
                0
            );
            let select_first = [1_u8, 0];
            assert_eq!(
                unsafe {
                    sbs_checkpoint_restore_selected(handle, checkpoint, select_first.as_ptr(), 2)
                },
                0
            );
            let selected = read();
            assert_eq!(selected[..ROW], input[..ROW]);
            assert_eq!(selected[ROW..], alternate[ROW..]);
            assert_eq!(
                unsafe { sbs_reset_selected(handle, select_first.as_ptr(), 2) },
                0
            );
            let reset = read();
            assert_eq!(reset[..ROW], [0.0; ROW]);
            assert_eq!(reset[ROW..], alternate[ROW..]);

            assert_eq!(unsafe { sbs_checkpoint_restore(handle, checkpoint) }, 0);
            unsafe { sbs_checkpoint_destroy(checkpoint) };
            assert_eq!(read(), input);
            let select_second = [0_u8, 1];
            let material_reset = if handle == rods.0 {
                rods.reset_materials(
                    &[
                        rod_material,
                        RodMaterial {
                            radius_m: 0.005,
                            ..rod_material
                        },
                    ],
                    &select_second,
                )
            } else {
                cloth.reset_materials(
                    &[
                        cloth_material,
                        ClothMaterial {
                            area_density: 0.42,
                            ..cloth_material
                        },
                    ],
                    &select_second,
                )
            };
            assert_eq!(material_reset, 0);
            let reset = read();
            assert_eq!(reset[..ROW], input[..ROW]);
            assert_eq!(reset[ROW..], [0.0; ROW]);
            assert_eq!(unsafe { sbs_set_vertex_forces(handle, null(), 0) }, 0);
            assert_eq!(read(), [0.0; COUNT]);
        }
    }

    #[test]
    fn ordinary_selected_rod_reset_preserves_material_and_clears_selected_actuators() {
        let a = RodMaterial {
            axial_stiffness_n: 120.0,
            bending_stiffness_nm2: 0.001,
            radius_m: 0.002,
        };
        let b = RodMaterial {
            axial_stiffness_n: 162.0,
            bending_stiffness_nm2: 0.002,
            radius_m: 0.003,
        };
        let c = RodMaterial {
            axial_stiffness_n: 190.0,
            bending_stiffness_nm2: 0.003,
            radius_m: 0.004,
        };
        let batch = TestRod::create(&[a, b, c]);
        let targets = [
            REST[0] + Vec3::X * 0.003,
            REST[0] + Vec3::Y * 0.005,
            REST[0] + Vec3::Z * 0.004,
        ];
        assert_eq!(unsafe { sbs_set_persistent_workers(batch.0, 1) }, 0);
        assert_eq!(
            unsafe { sbs_rod_batch_enable_axial_rolling(batch.0, 0.73) },
            0
        );
        let torques = [0.00012; 9];
        assert_eq!(
            unsafe { sbs_rod_batch_set_axial_torques_nm(batch.0, torques.as_ptr(), torques.len()) },
            0
        );
        batch.step(&targets);
        let original = batch.snapshot();
        let checkpoint = unsafe { sbs_checkpoint_create(batch.0) };
        assert!(!checkpoint.is_null());

        assert_eq!(
            unsafe { sbs_reset_selected(batch.0, [1, 0, 1].as_ptr(), 3) },
            0
        );
        let selected = batch.snapshot();
        assert_eq!(selected[1], original[1]);
        for (state, material) in [(&selected[0], a), (&selected[2], c)] {
            assert_eq!(state.material, material);
            assert_eq!(state.positions, REST);
            assert_eq!(state.velocities, [Vec3::ZERO; 4]);
            assert_eq!(
                state.spins.as_deref(),
                Some(&[RodAxialRollingState::default(); 3][..])
            );
            assert_eq!(state.torques.as_deref(), Some(&[0.0; 3][..]));
            assert_eq!(state.measurements, [0.0; 5]);
            assert_eq!(state.contacts, 0);
        }
        assert_eq!(unsafe { sbs_checkpoint_restore(batch.0, checkpoint) }, 0);
        unsafe { sbs_checkpoint_destroy(checkpoint) };
        assert_eq!(unsafe { sbs_reset(batch.0, 0) }, 0);
        assert_eq!(unsafe { sbs_reset(batch.0, 2) }, 0);
        assert_eq!(batch.snapshot(), selected);

        batch.step(&[]);
        let advanced = batch.snapshot();
        assert_eq!(advanced[0].positions[0], REST[0]);
        assert_eq!(advanced[1].positions[0], targets[1]);
        assert_eq!(advanced[2].positions[0], REST[0]);
        assert!(unsafe { (&*batch.0).executor.is_some() });
    }

    #[test]
    fn rod_material_batch_matches_singletons_and_resets_atomically() {
        let first = RodMaterial {
            axial_stiffness_n: 122.5,
            bending_stiffness_nm2: 0.002,
            radius_m: 0.002,
        };
        let second = RodMaterial {
            axial_stiffness_n: 328.0,
            bending_stiffness_nm2: 0.0,
            radius_m: 0.004,
        };
        let replacement = RodMaterial {
            axial_stiffness_n: 57.5,
            bending_stiffness_nm2: 0.0,
            radius_m: 0.003,
        };
        let batch = TestRod::create(&[first, second]);
        let one = TestRod::singleton(first);
        let two = TestRod::singleton(second);
        let targets = [REST[0] + Vec3::X * 0.003, REST[0] + Vec3::Z * 0.002];
        assert_eq!(unsafe { sbs_set_persistent_workers(batch.0, 1) }, 0);
        for _ in 0..10 {
            batch.step(&targets);
            one.step(&targets[..1]);
            two.step(&targets[1..]);
            assert_eq!(
                batch.snapshot(),
                [one.snapshot().pop().unwrap(), two.snapshot().pop().unwrap()]
            );
        }

        let mut rows = [RodOptions::from(first); 2];
        assert_eq!(
            unsafe { sbs_rod_materials(batch.0, rows.as_mut_ptr(), 2) },
            0
        );
        assert_eq!(rows.map(RodMaterial::from), [first, second]);
        assert_eq!(
            unsafe { sbs_rod_materials(batch.0, rows.as_mut_ptr(), 1) },
            -1
        );
        assert_eq!(rows.map(RodMaterial::from), [first, second]);
        assert_eq!(
            unsafe { sbs_rod_batch_enable_axial_rolling(batch.0, 0.73) },
            0
        );
        let torques = [0.0001; 6];
        assert_eq!(
            unsafe { sbs_rod_batch_set_axial_torques_nm(batch.0, torques.as_ptr(), torques.len()) },
            0
        );
        batch.step(&targets);
        let origin = batch.snapshot();
        let checkpoint = unsafe { sbs_checkpoint_create(batch.0) };
        assert!(!checkpoint.is_null());

        let invalid = RodMaterial {
            radius_m: f64::MIN_POSITIVE,
            ..second
        };
        assert_eq!(batch.reset_materials(&[replacement, invalid], &[]), -1);
        assert!(last_error().contains("world 1 rod material"));
        assert_eq!(batch.snapshot(), origin);
        assert_eq!(batch.reset_materials(&[replacement, second], &[1, 2]), -1);
        assert_eq!(batch.reset_materials(&[replacement, second], &[1]), -1);
        assert_eq!(batch.reset_materials(&[invalid, invalid], &[0, 0]), 0);
        assert_eq!(batch.snapshot(), origin);

        assert_eq!(batch.reset_materials(&[replacement, invalid], &[1, 0]), 0);
        let reset = batch.snapshot();
        assert_eq!(reset[0].material, replacement);
        assert_eq!(reset[0].positions, REST);
        assert_eq!(reset[0].velocities, [Vec3::ZERO; 4]);
        assert_eq!(
            reset[0].spins,
            Some(vec![RodAxialRollingState::default(); 3])
        );
        assert_eq!(reset[0].torques, Some(vec![0.0; 3]));
        assert_eq!(reset[0].measurements, [0.0; 5]);
        assert_eq!(reset[0].contacts, 0);
        assert_eq!(reset[1], origin[1]);

        batch.step(&[]);
        let moved = batch.snapshot();
        assert_eq!(moved[0].positions[0], REST[0]);
        assert_eq!(moved[1].positions[0], targets[1]);
        assert_eq!(
            unsafe { sbs_checkpoint_restore_selected(batch.0, checkpoint, [1, 0].as_ptr(), 2) },
            0
        );
        let selected_restore = batch.snapshot();
        assert_eq!(selected_restore[0], origin[0]);
        assert_eq!(selected_restore[1], moved[1]);
        assert_eq!(unsafe { sbs_checkpoint_restore(batch.0, checkpoint) }, 0);
        unsafe { sbs_checkpoint_destroy(checkpoint) };
        assert_eq!(batch.snapshot(), origin);
        assert!(unsafe { (&*batch.0).executor.is_some() });

        assert_eq!(batch.reset_materials(&[replacement, first], &[]), 0);
        assert_eq!(unsafe { sbs_reset(batch.0, usize::MAX) }, 0);
        let rows = batch.snapshot();
        assert_eq!(rows[0].material, replacement);
        assert_eq!(rows[1].material, first);
    }

    #[test]
    fn cloth_material_batch_matches_existing_independent_constructor() {
        let first = ClothMaterial::default();
        let second = ClothMaterial {
            area_density: 0.47,
            stretch_compliance: 2.0e-4,
            shear_compliance: 3.0e-4,
            bend_compliance: 30.0,
            collision_radius: 0.002,
        };
        let batch = TestCloth::create(&[first, second]);
        let first_world = TestCloth::singleton(first);
        let second_world = TestCloth::singleton(second);
        assert_eq!(unsafe { sbs_set_persistent_workers(batch.0, 1) }, 0);

        let mut rows = [ClothOptions::from(ClothMaterial::default()); 2];
        assert_eq!(
            unsafe { sbs_cloth_materials(batch.0, rows.as_mut_ptr(), 2) },
            0
        );
        assert_eq!(rows.map(ClothMaterial::from), [first, second]);
        assert_eq!(
            unsafe { sbs_cloth_materials(batch.0, rows.as_mut_ptr(), 1) },
            -1
        );
        assert_eq!(rows.map(ClothMaterial::from), [first, second]);
        assert_eq!(unsafe { sbs_cloth_materials(batch.0, null_mut(), 2) }, -1);
        let invalid = ClothOptions::from(ClothMaterial {
            area_density: 0.0,
            ..first
        });
        assert!(
            unsafe {
                sbs_cloth_create_materials(
                    REST.as_ptr(),
                    REST.len(),
                    TRIANGLES.as_ptr(),
                    TRIANGLES.len(),
                    &PIN,
                    1,
                    [first.into(), invalid].as_ptr(),
                    2,
                    2,
                    2,
                )
            }
            .is_null()
        );
        assert!(last_error().contains("world 1 cloth material"));

        let targets = [REST[0] + Vec3::Z * 0.003, REST[0] + Vec3::X * 0.008];
        for _ in 0..12 {
            batch.step(&targets);
            first_world.step(&targets[..1]);
            second_world.step(&targets[1..]);
            assert_eq!(
                batch.snapshot(),
                [
                    first_world.snapshot().pop().unwrap(),
                    second_world.snapshot().pop().unwrap()
                ]
            );
        }
    }

    #[test]
    fn cloth_masked_material_reset_and_checkpoint_are_transactional() {
        let first = ClothMaterial::default();
        let second = ClothMaterial {
            area_density: 0.51,
            ..first
        };
        let replacement = ClothMaterial {
            collision_radius: 0.003,
            stretch_compliance: 0.002,
            ..first
        };
        let invalid = ClothMaterial {
            area_density: f64::MIN_POSITIVE,
            ..first
        };
        let batch = TestCloth::create(&[first, second]);
        assert_eq!(unsafe { sbs_set_persistent_workers(batch.0, 1) }, 0);
        assert_eq!(unsafe { sbs_set_cloth_self_contact(batch.0, 1) }, 0);
        let targets = [REST[0] + Vec3::Z * 0.004, REST[0] + Vec3::Y * 0.005];
        batch.step(&targets);
        let original = batch.snapshot();
        let checkpoint = unsafe { sbs_checkpoint_create(batch.0) };
        assert!(!checkpoint.is_null());

        assert_eq!(batch.reset_materials(&[replacement, invalid], &[]), -1);
        assert!(last_error().contains("world 1 cloth material"));
        assert_eq!(batch.snapshot(), original);
        assert_eq!(batch.reset_materials(&[replacement, second], &[1, 2]), -1);
        assert_eq!(batch.reset_materials(&[replacement, second], &[1]), -1);
        assert_eq!(batch.reset_materials(&[replacement], &[1, 0]), -1);
        assert_eq!(batch.reset_materials(&[invalid, invalid], &[0, 0]), 0);
        assert_eq!(batch.snapshot(), original);

        assert_eq!(batch.reset_materials(&[replacement, invalid], &[1, 0]), 0);
        let reset = batch.snapshot();
        assert_eq!(reset[0].material, replacement);
        assert_eq!(reset[0].positions, REST);
        assert_eq!(reset[0].velocities, [Vec3::ZERO; 4]);
        assert_eq!(reset[0].measurements[..3], [0; 3]);
        assert_eq!(reset[0].contacts, 0);
        assert_eq!(reset[1], original[1]);
        let reach_overflow = ClothMaterial {
            collision_radius: f64::MAX,
            ..replacement
        };
        assert_eq!(
            batch.reset_materials(&[reach_overflow, invalid], &[1, 0]),
            -1
        );
        assert!(last_error().contains("self-contact distance"));
        assert_eq!(batch.snapshot(), reset);

        batch.step(&[]);
        let moved = batch.snapshot();
        assert_eq!(moved[0].positions[0], REST[0]);
        assert_eq!(moved[1].positions[0], targets[1]);
        assert_eq!(
            unsafe { sbs_checkpoint_restore_selected(batch.0, checkpoint, [1, 0].as_ptr(), 2) },
            0
        );
        let restored = batch.snapshot();
        assert_eq!(restored[0], original[0]);
        assert_eq!(restored[1], moved[1]);
        assert_eq!(unsafe { sbs_checkpoint_restore(batch.0, checkpoint) }, 0);
        unsafe { sbs_checkpoint_destroy(checkpoint) };
        assert_eq!(batch.snapshot(), original);
        assert!(unsafe { (&*batch.0).executor.is_some() });

        assert_eq!(batch.reset_materials(&[replacement, first], &[]), 0);
        assert_eq!(unsafe { sbs_reset(batch.0, usize::MAX) }, 0);
        let rows = batch.snapshot();
        assert_eq!(rows[0].material, replacement);
        assert_eq!(rows[1].material, first);
    }
}
