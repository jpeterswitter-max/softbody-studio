//! Tetrahedral solids with selectable isotropic elasticity and integration solvers.
//!
//! Each linear tetrahedron uses the Green strain energy documented for
//! [MuJoCo 4.0.1 flex elasticity](https://mujoco.readthedocs.io/en/4.0.1/XMLreference.html#flex-elasticity).
//! The default solver projects St Venant–Kirchhoff volumetric, deviatoric and
//! shear strain modes. The Stable Neo-Hookean option uses the rest-stable energy
//! in [Pixar's course notes](https://research.pixar.com/docs/2022.SiggraphCourses.KE.pdf)
//! and a coupled constraint solve based on
//! [Macklin and Müller](https://matthias-research.github.io/pages/publications/neohookean.pdf).
//! Contact uses boundary vertices against static analytic and triangle-mesh obstacles.
//! Static mesh contact can additionally check and correct swept boundary triangles.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, OnceLock};

use crate::nodal_forces::{NodalMotion, VertexForces};
use crate::{Collider, MeshCollider, StepConfig, Vec3};

mod interface;
pub use interface::{InterfacePoint, InterfaceReading, ProjectedReading, SolidInterface};
mod mesh_contact;
mod surface_contact;
mod tetra;
mod vbd;

use tetra::{MeasureFailure, Tetrahedron, TetrahedronState, VOLUME_ERROR};

/// Isotropic elastic material in SI units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolidMaterial {
    pub density_kg_m3: f64,
    pub young_modulus_pa: f64,
    /// A finite value strictly between -1 and 0.5.
    pub poisson_ratio: f64,
    /// Nonnegative contact distance around each boundary vertex, in metres.
    pub radius_m: f64,
}

impl Default for SolidMaterial {
    fn default() -> Self {
        Self {
            density_kg_m3: 1000.0,
            young_modulus_pa: 200_000.0,
            poisson_ratio: 0.3,
            radius_m: 0.001,
        }
    }
}

impl SolidMaterial {
    fn bits(self) -> [u64; 4] {
        [
            self.density_kg_m3,
            self.young_modulus_pa,
            self.poisson_ratio,
            self.radius_m,
        ]
        .map(f64::to_bits)
    }

    fn moduli(self) -> Result<[f64; 3], String> {
        if !self.density_kg_m3.is_finite()
            || self.density_kg_m3 <= 0.0
            || !self.young_modulus_pa.is_finite()
            || self.young_modulus_pa <= 0.0
        {
            return Err("solid density and Young modulus must be finite and positive".into());
        }
        let poisson = self.poisson_ratio;
        if !poisson.is_finite() || poisson <= -1.0 || poisson >= 0.5 {
            return Err("solid Poisson ratio must be strictly between -1 and 0.5".into());
        }
        if !self.radius_m.is_finite() || self.radius_m < 0.0 {
            return Err("solid contact radius must be finite and nonnegative".into());
        }
        let dilatation = self.young_modulus_pa / (1.0 - 2.0 * poisson);
        let deviator = self.young_modulus_pa / (1.0 + poisson);
        let moduli = [dilatation, deviator, deviator * 0.5];
        if moduli
            .iter()
            .any(|&modulus| !modulus.is_finite() || modulus <= 0.0)
        {
            return Err("solid elastic moduli are outside the numerical range".into());
        }
        Ok(moduli)
    }

    fn neo_hookean_hydrostatic_modulus(self) -> Result<f64, String> {
        let shear = self.moduli()?[2];
        let modulus = shear / (1.0 - 2.0 * self.poisson_ratio);
        if !modulus.is_finite() || modulus <= 0.0 {
            return Err(
                "solid Stable Neo-Hookean hydrostatic modulus is outside the numerical range"
                    .into(),
            );
        }
        Ok(modulus)
    }
}

/// Isotropic elastic energy used by a solid's tetrahedra.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SolidElasticity {
    #[default]
    StVenantKirchhoff,
    /// Rest-stable, barrier-free Neo-Hookean energy.
    /// Uses the barrier-free energy and the existing discrete volume checks.
    StableNeoHookean,
}

/// Numerical method for advancing tetrahedral elasticity.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SolidSolver {
    /// Extended position-based dynamics, the default.
    #[default]
    Xpbd,
    /// Implicit Euler solved with successive three-coordinate vertex blocks.
    /// Requires Stable Neo-Hookean elasticity.
    VertexBlockDescent,
}

impl SolidSolver {
    fn validate(self, elasticity: SolidElasticity) -> Result<(), String> {
        if self == Self::VertexBlockDescent && elasticity != SolidElasticity::StableNeoHookean {
            return Err("solid vertex block descent requires Stable Neo-Hookean elasticity".into());
        }
        Ok(())
    }
}

/// Which part of a solid represents its surface for static mesh contact.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SolidMeshContact {
    /// Sweep the boundary vertices independently, including fixture friction.
    #[default]
    Vertex,
    /// Also sweep the boundary triangles with normal contact. This mode requires
    /// a positive contact radius and frictionless mesh instances.
    Surface,
}

impl SolidMeshContact {
    fn validate(self, material: SolidMaterial) -> Result<(), String> {
        if self == Self::Surface && material.radius_m <= 0.0 {
            return Err("solid surface mesh contact requires a positive contact radius".into());
        }
        Ok(())
    }
}

/// Frame-averaged XPBD reaction on a plane, in world axes about the world origin.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PlaneReaction {
    pub force_n: Vec3,
    pub torque_nm: Vec3,
}

/// One boundary vertex's contribution to the frame-average plane reaction.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlaneContact {
    pub plane: usize,
    pub vertex: usize,
    pub force_n: Vec3,
    pub torque_nm: Vec3,
}

#[derive(Clone, Debug, Default)]
struct PlaneLoads {
    totals: Vec<PlaneReaction>,
    contacts: BTreeMap<(usize, usize), PlaneReaction>,
}

/// Elastic fields of one linear tetrahedron in its current configuration.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SolidElementResponse {
    /// World-space Cauchy stress in Pa, ordered xx, yy, zz, xy, xz, yz. Tension is positive.
    pub cauchy_pa: [f64; 6],
    /// Stored energy integrated over this element's rest volume, relative to rest.
    pub strain_energy_j: f64,
    /// Signed current volume divided by signed rest volume.
    pub volume_ratio: f64,
}

/// Instantaneous material response, in authored element and vertex order.
#[derive(Clone, Debug, PartialEq)]
pub struct SolidElasticResponse {
    pub elements: Vec<SolidElementResponse>,
    /// Negative energy gradient at every vertex, including prescribed anchors.
    /// Excludes gravity, imposed loads, inertia, damping and contact impulses.
    pub elastic_forces_n: Vec<Vec3>,
}

/// Extremes over tetrahedra and boundary contacts in the last committed step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolidDiagnostics {
    /// Maximum deviation of a principal stretch from one.
    pub max_abs_stretch: f64,
    /// Maximum absolute principal Green strain.
    pub max_abs_green_strain: f64,
    /// Maximum deviation of current/rest volume from one.
    pub max_abs_volume_change: f64,
    /// Minimum signed current/rest volume among tetrahedra.
    pub min_volume_ratio: f64,
    /// Largest remaining analytic obstacle penetration, in metres.
    pub max_penetration_m: f64,
    /// Number of boundary vertices corrected in the last physics substep.
    pub active_contacts: usize,
}

impl Default for SolidDiagnostics {
    fn default() -> Self {
        Self {
            max_abs_stretch: 0.0,
            max_abs_green_strain: 0.0,
            max_abs_volume_change: 0.0,
            min_volume_ratio: 1.0,
            max_penetration_m: 0.0,
            active_contacts: 0,
        }
    }
}

/// Largest permitted number of substep halvings after the initial attempt.
pub const MAX_SOLID_ADAPTIVE_HALVINGS: usize = 8;

/// Optional accuracy and orientation gates for adaptive solid stepping.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolidAdaptiveOptions {
    pub max_halvings: usize,
    pub position_tolerance_m: Option<f64>,
    pub minimum_volume_ratio: Option<f64>,
}

/// Work recorded for one adaptive control frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SolidAdaptiveStats {
    /// Number of attempts that began, including preparation failures.
    pub attempts: usize,
    /// Planned substep count of the last attempted frame.
    pub substeps: usize,
}

/// Why an adaptive frame could not be committed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolidAdaptiveRejection {
    InvertedOrCollapsed,
    NumericalFailure,
    MeshContactUnresolved,
}

/// Result of a valid adaptive frame request.
#[derive(Clone, Debug, PartialEq)]
pub enum SolidAdaptiveOutcome {
    Advanced {
        diagnostics: SolidDiagnostics,
        stats: SolidAdaptiveStats,
    },
    Rejected {
        reason: SolidAdaptiveRejection,
        error: String,
        stats: SolidAdaptiveStats,
    },
}

/// Work and the final adjacent-pair estimate for an accuracy-gated frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolidAccuracyStats {
    /// Number of attempts that began, including preparation failures.
    pub attempts: usize,
    /// Planned substep count of the last attempted frame.
    pub substeps: usize,
    /// Number of finite position comparisons completed in this frame.
    pub comparisons: usize,
    /// Maximum nodal position difference for the final attempted pair, if available.
    pub estimated_position_error_m: Option<f64>,
}

/// Why a frame did not pass the accuracy gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolidAccuracyRejection {
    InvertedOrCollapsed,
    NumericalFailure,
    AccuracyToleranceExhausted,
    NoValidComparison,
    MeshContactUnresolved,
}

/// Result of a valid accuracy-gated frame request.
#[derive(Clone, Debug, PartialEq)]
pub enum SolidAccuracyOutcome {
    Advanced {
        diagnostics: SolidDiagnostics,
        stats: SolidAccuracyStats,
    },
    Rejected {
        reason: SolidAccuracyRejection,
        error: String,
        stats: SolidAccuracyStats,
    },
}

/// Work and observed volume checks for a guarded frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolidVolumeStats {
    pub attempts: usize,
    pub substeps: usize,
    pub comparisons: usize,
    pub estimated_position_error_m: Option<f64>,
    /// Corrections applied in the last attempt, including a rejected attempt.
    pub volume_projections: usize,
    /// Smallest finite ratio observed by the last attempt's post-sweep guards.
    /// An attempt that aborts before checking a volume reports `None`.
    pub minimum_substep_volume_ratio: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolidVolumeRejection {
    InvertedOrCollapsed,
    NumericalFailure,
    AccuracyToleranceExhausted,
    NoValidComparison,
    VolumeFloorUnsatisfied,
    MeshContactUnresolved,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SolidVolumeOutcome {
    Advanced {
        diagnostics: SolidDiagnostics,
        stats: SolidVolumeStats,
    },
    Rejected {
        reason: SolidVolumeRejection,
        error: String,
        stats: SolidVolumeStats,
    },
}

impl SolidVolumeOutcome {
    fn into_adaptive(self) -> SolidAdaptiveOutcome {
        let stats = |report: SolidVolumeStats| SolidAdaptiveStats {
            attempts: report.attempts,
            substeps: report.substeps,
        };
        match self {
            Self::Advanced {
                diagnostics,
                stats: report,
            } => SolidAdaptiveOutcome::Advanced {
                diagnostics,
                stats: stats(report),
            },
            Self::Rejected {
                reason,
                error,
                stats: report,
            } => {
                let reason = match reason {
                    SolidVolumeRejection::InvertedOrCollapsed => {
                        SolidAdaptiveRejection::InvertedOrCollapsed
                    }
                    SolidVolumeRejection::NumericalFailure => {
                        SolidAdaptiveRejection::NumericalFailure
                    }
                    SolidVolumeRejection::MeshContactUnresolved => {
                        SolidAdaptiveRejection::MeshContactUnresolved
                    }
                    _ => unreachable!(
                        "unguarded adaptive step cannot reject due to accuracy or a volume floor"
                    ),
                };
                SolidAdaptiveOutcome::Rejected {
                    reason,
                    error,
                    stats: stats(report),
                }
            }
        }
    }

    fn into_accuracy(self) -> SolidAccuracyOutcome {
        let stats = |report: SolidVolumeStats| SolidAccuracyStats {
            attempts: report.attempts,
            substeps: report.substeps,
            comparisons: report.comparisons,
            estimated_position_error_m: report.estimated_position_error_m,
        };
        match self {
            Self::Advanced {
                diagnostics,
                stats: report,
            } => SolidAccuracyOutcome::Advanced {
                diagnostics,
                stats: stats(report),
            },
            Self::Rejected {
                reason,
                error,
                stats: report,
            } => {
                let reason = match reason {
                    SolidVolumeRejection::InvertedOrCollapsed => {
                        SolidAccuracyRejection::InvertedOrCollapsed
                    }
                    SolidVolumeRejection::NumericalFailure => {
                        SolidAccuracyRejection::NumericalFailure
                    }
                    SolidVolumeRejection::MeshContactUnresolved => {
                        SolidAccuracyRejection::MeshContactUnresolved
                    }
                    SolidVolumeRejection::AccuracyToleranceExhausted => {
                        SolidAccuracyRejection::AccuracyToleranceExhausted
                    }
                    SolidVolumeRejection::NoValidComparison => {
                        SolidAccuracyRejection::NoValidComparison
                    }
                    SolidVolumeRejection::VolumeFloorUnsatisfied => {
                        unreachable!("unguarded accuracy step cannot reject due to a volume floor")
                    }
                };
                SolidAccuracyOutcome::Rejected {
                    reason,
                    error,
                    stats: stats(report),
                }
            }
        }
    }
}

pub(crate) fn validate_solid_adaptive_config(
    config: StepConfig,
    max_halvings: usize,
) -> Result<(), String> {
    config.validate()?;
    if max_halvings > MAX_SOLID_ADAPTIVE_HALVINGS {
        return Err(format!(
            "solid adaptive halvings must not exceed {MAX_SOLID_ADAPTIVE_HALVINGS}"
        ));
    }
    config
        .substeps
        .checked_mul(1usize << max_halvings)
        .ok_or("solid adaptive substep count overflows")?;
    Ok(())
}

pub(crate) fn validate_solid_accuracy_config(
    config: StepConfig,
    max_halvings: usize,
    position_tolerance_m: f64,
) -> Result<(), String> {
    validate_solid_adaptive_config(config, max_halvings)?;
    if max_halvings == 0 {
        return Err("solid accuracy requires at least one halving".into());
    }
    if !position_tolerance_m.is_finite() || position_tolerance_m <= 0.0 {
        return Err("solid position tolerance must be finite and positive".into());
    }
    Ok(())
}

pub(crate) fn validate_solid_volume_config(
    config: StepConfig,
    max_halvings: usize,
    minimum_volume_ratio: f64,
    position_tolerance_m: Option<f64>,
) -> Result<(), String> {
    if let Some(tolerance) = position_tolerance_m {
        validate_solid_accuracy_config(config, max_halvings, tolerance)?;
    } else {
        validate_solid_adaptive_config(config, max_halvings)?;
    }
    if !(0.0 < minimum_volume_ratio && minimum_volume_ratio < 1.0) {
        return Err(
            "solid minimum volume ratio must be finite and strictly between zero and one".into(),
        );
    }
    Ok(())
}

pub(crate) fn validate_solid_mesh_adaptive_config(
    config: StepConfig,
    options: SolidAdaptiveOptions,
) -> Result<(), String> {
    if let Some(floor) = options.minimum_volume_ratio {
        validate_solid_volume_config(
            config,
            options.max_halvings,
            floor,
            options.position_tolerance_m,
        )
    } else if let Some(tolerance) = options.position_tolerance_m {
        validate_solid_accuracy_config(config, options.max_halvings, tolerance)
    } else {
        validate_solid_adaptive_config(config, options.max_halvings)
    }
}

#[derive(Clone, Copy)]
struct SolidObstacles<'a> {
    analytic: &'a [Collider],
    meshes: &'a [MeshCollider],
}

struct VolumeGuard {
    floor: f64,
    projections: usize,
    minimum: Option<f64>,
}

impl VolumeGuard {
    fn observe(&mut self, ratio: f64) {
        self.minimum = Some(self.minimum.map_or(ratio, |previous| previous.min(ratio)));
    }
}

enum FrameFailure {
    InvertedOrCollapsed(usize),
    NumericalFailure(String),
    MeshContactUnresolved(usize),
    VolumeFloorUnsatisfied {
        index: usize,
        ratio: f64,
        floor: f64,
    },
}

impl FrameFailure {
    fn message(self) -> String {
        match self {
            Self::InvertedOrCollapsed(index) => {
                format!("solid tetrahedron {index}: {VOLUME_ERROR}")
            }
            Self::NumericalFailure(error) => error,
            Self::MeshContactUnresolved(face) => {
                format!("solid boundary face {face}: mesh contact could not be resolved")
            }
            Self::VolumeFloorUnsatisfied {
                index,
                ratio,
                floor,
            } => {
                format!(
                    "solid tetrahedron {index}: volume ratio {ratio:e} is below the volume floor {floor:e}"
                )
            }
        }
    }

    fn reject(self, stats: SolidVolumeStats) -> SolidVolumeOutcome {
        let reason = match self {
            Self::InvertedOrCollapsed(_) => SolidVolumeRejection::InvertedOrCollapsed,
            Self::NumericalFailure(_) => SolidVolumeRejection::NumericalFailure,
            Self::MeshContactUnresolved(_) => SolidVolumeRejection::MeshContactUnresolved,
            Self::VolumeFloorUnsatisfied { .. } => SolidVolumeRejection::VolumeFloorUnsatisfied,
        };
        SolidVolumeOutcome::Rejected {
            reason,
            error: self.message(),
            stats,
        }
    }
}

/// A deformable tetrahedral mesh with prescribed vertex anchors.
#[derive(Clone, Debug)]
pub struct Solid {
    topology: Arc<SolidTopology>,
    properties: Arc<CompiledSolidMaterial>,
    elasticity: SolidElasticity,
    solver: SolidSolver,
    mesh_contact: SolidMeshContact,
    positions: Vec<Vec3>,
    velocities: Vec<Vec3>,
    anchors: Vec<Option<Vec3>>,
    tetrahedra: Vec<TetrahedronState>,
    previous: Vec<Vec3>,
    start_positions: Vec<Vec3>,
    start_velocities: Vec<Vec3>,
    accuracy_positions: Vec<Vec3>,
    predicted_positions: Vec<Vec3>,
    previous_targets: Vec<Vec3>,
    prepared_h_squared: Option<f64>,
    touched: Vec<bool>,
    last_diagnostics: SolidDiagnostics,
    plane_loads: Option<PlaneLoads>,
    trial_loads: Option<PlaneLoads>,
    pub(crate) held_forces: VertexForces,
}

/// Validated rest geometry and material shared by independently simulated solids.
#[derive(Clone, Debug)]
pub struct SolidModel {
    topology: Arc<SolidTopology>,
    properties: Arc<CompiledSolidMaterial>,
    elasticity: SolidElasticity,
    solver: SolidSolver,
    mesh_contact: SolidMeshContact,
}

#[derive(Debug)]
struct SolidTopology {
    rest: Box<[Vec3]>,
    pinned: Box<[usize]>,
    tetrahedra: Box<[Tetrahedron]>,
    boundary: Box<[usize]>,
    boundary_faces: Box<[[usize; 3]]>,
    vertex_blocks: OnceLock<vbd::VertexBlocks>,
}

impl SolidTopology {
    fn validate_elasticity(
        &self,
        material: SolidMaterial,
        elasticity: SolidElasticity,
    ) -> Result<(), String> {
        if elasticity == SolidElasticity::StableNeoHookean {
            let modulus = material.neo_hookean_hydrostatic_modulus()?;
            for (index, tetrahedron) in self.tetrahedra.iter().enumerate() {
                neo_hookean_hydrostatic_compliance(tetrahedron.volume, modulus)
                    .map_err(|error| format!("solid tetrahedron {index}: {error}"))?;
            }
        }
        Ok(())
    }
}

fn neo_hookean_hydrostatic_compliance(volume: f64, modulus: f64) -> Result<f64, &'static str> {
    let compliance = (volume * modulus).recip();
    if !compliance.is_finite() || compliance <= 0.0 {
        return Err("Stable Neo-Hookean hydrostatic compliance is outside the numerical range");
    }
    Ok(compliance)
}

#[derive(Debug)]
struct CompiledSolidMaterial {
    material: SolidMaterial,
    inverse_mass: Box<[f64]>,
    compliance: Box<[[f64; 3]]>,
}

impl CompiledSolidMaterial {
    fn add_element(
        index: usize,
        tetrahedron: &Tetrahedron,
        moduli: [f64; 3],
        density: f64,
        masses: &mut [f64],
    ) -> Result<[f64; 3], String> {
        let compliance = tetrahedron
            .compliance(moduli)
            .map_err(|error| format!("solid tetrahedron {index}: {error}"))?;
        let mass = (0.25 * tetrahedron.volume) * density;
        if !mass.is_finite() || mass <= 0.0 {
            return Err(format!(
                "solid tetrahedron {index} nodal mass is outside the numerical range"
            ));
        }
        for vertex in tetrahedron.vertices {
            masses[vertex] += mass;
        }
        Ok(compliance)
    }

    fn new(
        material: SolidMaterial,
        masses: Vec<f64>,
        compliance: Vec<[f64; 3]>,
        pinned: &[usize],
    ) -> Result<Self, String> {
        let mut inverse_mass: Vec<_> = masses.into_iter().map(f64::recip).collect();
        if inverse_mass
            .iter()
            .any(|inverse| !inverse.is_finite() || *inverse <= 0.0)
        {
            return Err("every solid vertex needs a positive finite mass and inverse mass".into());
        }
        for &index in pinned {
            let inverse = inverse_mass
                .get_mut(index)
                .ok_or_else(|| format!("invalid solid anchor {index}"))?;
            *inverse = 0.0;
        }
        Ok(Self {
            material,
            inverse_mass: inverse_mass.into_boxed_slice(),
            compliance: compliance.into_boxed_slice(),
        })
    }
}

impl SolidModel {
    /// Build a solid with one quarter of each tetrahedron's mass at each vertex.
    /// Either winding order is accepted. Faces incident to exactly one tetrahedron
    /// identify the boundary vertices used by analytic obstacle contact.
    pub fn new(
        positions: Vec<Vec3>,
        tetrahedra: Vec<[usize; 4]>,
        pinned: &[usize],
        material: SolidMaterial,
    ) -> Result<Self, String> {
        let moduli = material.moduli()?;
        if tetrahedra.is_empty() || positions.iter().any(|p| !p.is_finite()) {
            return Err("solid needs tetrahedra and finite rest vertices".into());
        }
        let vertex_count = positions.len();
        let mut masses = vec![0.0; vertex_count];
        let mut elements = Vec::with_capacity(tetrahedra.len());
        let mut compliance = Vec::with_capacity(tetrahedra.len());
        let mut visited = BTreeSet::new();
        let mut faces = BTreeMap::<[usize; 3], u8>::new();
        for (index, vertices) in tetrahedra.into_iter().enumerate() {
            let mut sorted = vertices;
            sorted.sort_unstable();
            if sorted[3] >= vertex_count || sorted.windows(2).any(|pair| pair[0] == pair[1]) {
                return Err(format!(
                    "solid tetrahedron {index} has invalid vertex indices"
                ));
            }
            if !visited.insert(sorted) {
                return Err(format!("duplicate solid tetrahedron {index}"));
            }
            let element = Tetrahedron::new(vertices, &positions)
                .map_err(|error| format!("solid tetrahedron {index}: {error}"))?;
            compliance.push(CompiledSolidMaterial::add_element(
                index,
                &element,
                moduli,
                material.density_kg_m3,
                &mut masses,
            )?);
            elements.push(element);
            let [a, b, c, d] = sorted;
            for face in [[a, b, c], [a, b, d], [a, c, d], [b, c, d]] {
                let count = faces.entry(face).or_default();
                *count += 1;
                if *count > 2 {
                    return Err(format!("nonmanifold solid face {face:?}"));
                }
            }
        }

        let properties = CompiledSolidMaterial::new(material, masses, compliance, pinned)?;
        let boundary_faces: Box<[_]> = faces
            .into_iter()
            .filter(|&(_, count)| count == 1)
            .map(|(face, _)| face)
            .collect();
        let boundary = boundary_faces
            .iter()
            .copied()
            .flatten()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        Ok(Self {
            topology: Arc::new(SolidTopology {
                rest: positions.into_boxed_slice(),
                pinned: pinned.into(),
                tetrahedra: elements.into_boxed_slice(),
                boundary,
                boundary_faces,
                vertex_blocks: OnceLock::new(),
            }),
            properties: Arc::new(properties),
            elasticity: SolidElasticity::default(),
            solver: SolidSolver::default(),
            mesh_contact: SolidMeshContact::default(),
        })
    }

    /// Validate a new material on this rest topology and share its geometry.
    pub fn with_material(&self, material: SolidMaterial) -> Result<Self, String> {
        if self.material().bits() == material.bits() {
            return Ok(self.clone());
        }
        let moduli = material.moduli()?;
        self.mesh_contact.validate(material)?;
        let mut masses = vec![0.0; self.vertex_count()];
        let compliance = self
            .topology
            .tetrahedra
            .iter()
            .enumerate()
            .map(|(index, tetrahedron)| {
                CompiledSolidMaterial::add_element(
                    index,
                    tetrahedron,
                    moduli,
                    material.density_kg_m3,
                    &mut masses,
                )
            })
            .collect::<Result<_, _>>()?;
        let properties =
            CompiledSolidMaterial::new(material, masses, compliance, self.pinned_vertices())?;
        self.topology
            .validate_elasticity(material, self.elasticity)?;
        Ok(Self {
            topology: Arc::clone(&self.topology),
            properties: Arc::new(properties),
            elasticity: self.elasticity,
            solver: self.solver,
            mesh_contact: self.mesh_contact,
        })
    }

    /// Share the model's geometry and material with a different elastic energy.
    pub fn with_elasticity(&self, elasticity: SolidElasticity) -> Result<Self, String> {
        self.solver.validate(elasticity)?;
        if self.elasticity != elasticity {
            self.topology
                .validate_elasticity(self.material(), elasticity)?;
        }
        Ok(Self {
            elasticity,
            ..self.clone()
        })
    }

    pub fn elasticity(&self) -> SolidElasticity {
        self.elasticity
    }

    /// Share the geometry and material using the requested integration solver.
    pub fn with_solver(&self, solver: SolidSolver) -> Result<Self, String> {
        solver.validate(self.elasticity)?;
        Ok(Self {
            solver,
            ..self.clone()
        })
    }

    pub fn solver(&self) -> SolidSolver {
        self.solver
    }

    pub fn mesh_contact(&self) -> SolidMeshContact {
        self.mesh_contact
    }

    /// Share geometry and material while selecting the mesh contact representation.
    pub fn with_mesh_contact(&self, mode: SolidMeshContact) -> Result<Self, String> {
        mode.validate(self.material())?;
        Ok(Self {
            mesh_contact: mode,
            ..self.clone()
        })
    }

    pub fn material(&self) -> SolidMaterial {
        self.properties.material
    }

    /// Create a new world at rest with its own solver state and no held forces.
    pub fn instantiate(&self) -> Solid {
        let topology = Arc::clone(&self.topology);
        let vertex_count = topology.rest.len();
        let mut anchors = vec![None; vertex_count];
        for &index in topology.pinned.iter() {
            anchors[index] = Some(topology.rest[index]);
        }
        Solid {
            positions: topology.rest.to_vec(),
            tetrahedra: vec![TetrahedronState::default(); topology.tetrahedra.len()],
            topology,
            properties: Arc::clone(&self.properties),
            elasticity: self.elasticity,
            solver: self.solver,
            mesh_contact: self.mesh_contact,
            velocities: vec![Vec3::ZERO; vertex_count],
            anchors,
            previous: vec![Vec3::ZERO; vertex_count],
            start_positions: vec![Vec3::ZERO; vertex_count],
            start_velocities: vec![Vec3::ZERO; vertex_count],
            accuracy_positions: Vec::new(),
            predicted_positions: Vec::new(),
            previous_targets: Vec::new(),
            prepared_h_squared: None,
            touched: vec![false; vertex_count],
            last_diagnostics: SolidDiagnostics::default(),
            plane_loads: Some(PlaneLoads::default()),
            trial_loads: Some(PlaneLoads::default()),
            held_forces: VertexForces::default(),
        }
    }

    pub fn vertex_count(&self) -> usize {
        self.topology.rest.len()
    }

    /// Return pinned vertex indices in their supplied order.
    pub fn pinned_vertices(&self) -> &[usize] {
        &self.topology.pinned
    }
}

impl Solid {
    /// Build a tetrahedral solid with the supplied rest geometry, material and anchors.
    pub fn new(
        positions: Vec<Vec3>,
        tetrahedra: Vec<[usize; 4]>,
        pinned: &[usize],
        material: SolidMaterial,
    ) -> Result<Self, String> {
        Ok(SolidModel::new(positions, tetrahedra, pinned, material)?.instantiate())
    }

    pub fn material(&self) -> SolidMaterial {
        self.properties.material
    }

    /// Return the reusable model associated with the current material and topology.
    pub fn model(&self) -> SolidModel {
        SolidModel {
            topology: Arc::clone(&self.topology),
            properties: Arc::clone(&self.properties),
            elasticity: self.elasticity,
            solver: self.solver,
            mesh_contact: self.mesh_contact,
        }
    }

    pub fn elasticity(&self) -> SolidElasticity {
        self.elasticity
    }

    /// Select another elastic energy for subsequent frames and preserve the current state.
    pub fn set_elasticity(&mut self, elasticity: SolidElasticity) -> Result<(), String> {
        self.validate_elasticity(elasticity)?;
        self.commit_elasticity(elasticity);
        Ok(())
    }

    pub(crate) fn validate_elasticity(&self, elasticity: SolidElasticity) -> Result<(), String> {
        self.solver.validate(elasticity)?;
        if self.elasticity == elasticity {
            return Ok(());
        }
        self.topology
            .validate_elasticity(self.material(), elasticity)
    }

    pub(crate) fn commit_elasticity(&mut self, elasticity: SolidElasticity) {
        if self.elasticity != elasticity {
            self.elasticity = elasticity;
            self.prepared_h_squared = None;
        }
    }

    pub fn solver(&self) -> SolidSolver {
        self.solver
    }

    /// Select a solver for later frames and preserve positions, velocities and loads.
    pub fn set_solver(&mut self, solver: SolidSolver) -> Result<(), String> {
        self.validate_solver(solver)?;
        self.commit_solver(solver);
        Ok(())
    }

    pub(crate) fn validate_solver(&self, solver: SolidSolver) -> Result<(), String> {
        solver.validate(self.elasticity)
    }

    pub(crate) fn commit_solver(&mut self, solver: SolidSolver) {
        if self.solver != solver {
            self.solver = solver;
            self.prepared_h_squared = None;
            self.predicted_positions.clear();
        }
    }

    pub fn mesh_contact(&self) -> SolidMeshContact {
        self.mesh_contact
    }

    /// Select the mesh contact representation for later frames without resetting state.
    pub fn set_mesh_contact(&mut self, mode: SolidMeshContact) -> Result<(), String> {
        self.validate_mesh_contact(mode)?;
        self.commit_mesh_contact(mode);
        Ok(())
    }

    pub(crate) fn validate_mesh_contact(&self, mode: SolidMeshContact) -> Result<(), String> {
        mode.validate(self.material())
    }

    pub(crate) fn commit_mesh_contact(&mut self, mode: SolidMeshContact) {
        self.mesh_contact = mode;
    }

    pub fn positions(&self) -> &[Vec3] {
        &self.positions
    }

    #[cfg(any(test, all(target_arch = "wasm32", target_os = "unknown")))]
    pub(crate) fn horizontal_top_faces(&self) -> Vec<[usize; 3]> {
        let z = self.positions.iter().map(|v| v.z).reduce(f64::max).unwrap();
        self.topology
            .boundary_faces
            .iter()
            .copied()
            .filter(|f| f.iter().all(|&j| self.positions[j].z == z))
            .collect()
    }

    pub fn velocities(&self) -> &[Vec3] {
        &self.velocities
    }

    pub fn diagnostics(&self) -> SolidDiagnostics {
        self.last_diagnostics
    }

    /// One row per collider in the last accepted frame. Includes friction.
    /// VBD recomputes a block solution each sweep, so adding its corrections
    /// would count the same impulse repeatedly. Sphere sweeps are also excluded.
    pub fn plane_reactions(&self) -> Result<&[PlaneReaction], String> {
        let rows = &self
            .plane_loads
            .as_ref()
            .ok_or("plane reactions require an XPBD frame with only plane colliders and no meshes")?
            .totals;
        if rows
            .iter()
            .any(|r| !r.force_n.is_finite() || !r.torque_nm.is_finite())
        {
            return Err("plane reactions outside numerical range".into());
        }
        Ok(rows)
    }

    /// Sparse contributions sorted by plane then vertex. Moments use the actual
    /// lever arm at each projection, which can change during a frame.
    pub fn plane_contacts(
        &self,
    ) -> Result<impl ExactSizeIterator<Item = PlaneContact> + '_, String> {
        let rows = &self
            .plane_loads
            .as_ref()
            .ok_or("plane contacts require an XPBD frame with only plane colliders and no meshes")?
            .contacts;
        if rows
            .values()
            .any(|r| !r.force_n.is_finite() || !r.torque_nm.is_finite())
        {
            return Err("plane contacts outside numerical range".into());
        }
        Ok(rows.iter().map(|(&(plane, vertex), r)| PlaneContact {
            plane,
            vertex,
            force_n: r.force_n,
            torque_nm: r.torque_nm,
        }))
    }

    fn commit_frame(&mut self, diagnostics: SolidDiagnostics) {
        self.last_diagnostics = diagnostics;
        std::mem::swap(&mut self.plane_loads, &mut self.trial_loads);
    }

    pub fn element_count(&self) -> usize {
        self.topology.tetrahedra.len()
    }

    /// Evaluate the current pose and material on demand, independently of the step solver.
    pub fn elastic_response(&self) -> Result<SolidElasticResponse, String> {
        let law = tetra::ResponseLaw::new(self.material(), self.elasticity)?;
        let mut elements = Vec::with_capacity(self.element_count());
        let mut elastic_forces_n = vec![Vec3::ZERO; self.positions.len()];
        for (index, cell) in self.topology.tetrahedra.iter().enumerate() {
            let element = cell
                .elastic_response(&self.positions, &law, &mut elastic_forces_n)
                .map_err(|message| format!("solid tetrahedron {index}: {message}"))?;
            elements.push(element);
        }
        Ok(SolidElasticResponse {
            elements,
            elastic_forces_n,
        })
    }

    /// Hold one force in newtons per vertex, in world axes. Empty clears loads.
    pub fn set_vertex_forces(&mut self, forces: &[Vec3]) -> Result<(), String> {
        self.held_forces.set(forces, self.positions.len())
    }

    pub fn vertex_forces(&self) -> Option<&[Vec3]> {
        self.held_forces.values()
    }

    fn anchor_target(&self, index: usize, target: Vec3) -> Result<Vec3, String> {
        if !target.is_finite() {
            return Err("solid anchor target must be finite".into());
        }
        self.anchors
            .get(index)
            .copied()
            .flatten()
            .ok_or_else(|| format!("vertex {index} is not a solid anchor"))
    }

    /// Prescribe the final anchor position of the next control frame.
    pub fn set_anchor(&mut self, index: usize, target: Vec3) -> Result<(), String> {
        self.anchor_target(index, target)?;
        self.anchors[index] = Some(target);
        Ok(())
    }

    /// Restore the rest pose and original anchor targets, and clear forces.
    pub fn reset(&mut self) {
        self.positions.copy_from_slice(&self.topology.rest);
        self.velocities.fill(Vec3::ZERO);
        self.touched.fill(false);
        self.last_diagnostics = SolidDiagnostics::default();
        self.plane_loads = Some(PlaneLoads::default());
        self.held_forces.clear();
        for &index in self.topology.pinned.iter() {
            self.anchors[index] = Some(self.topology.rest[index]);
        }
    }

    /// Reset at an episode boundary using a model derived from this rest topology.
    pub fn reset_with_model(&mut self, model: &SolidModel) -> Result<(), String> {
        if !Arc::ptr_eq(&self.topology, &model.topology) {
            return Err("solid material model must use the world's rest geometry".into());
        }
        self.properties = Arc::clone(&model.properties);
        self.elasticity = model.elasticity;
        self.commit_solver(model.solver);
        self.commit_mesh_contact(model.mesh_contact);
        self.prepared_h_squared = None;
        self.reset();
        Ok(())
    }

    pub fn step(
        &mut self,
        config: StepConfig,
        colliders: &[Collider],
    ) -> Result<SolidDiagnostics, String> {
        self.step_with_targets(config, colliders, &[])
    }

    /// Advance a frame with optional per-anchor target updates.
    /// If the solve fails or a tetrahedron ends a substep inverted or collapsed,
    /// restore the entry positions, velocities, anchor targets and diagnostics.
    pub fn step_with_targets(
        &mut self,
        config: StepConfig,
        colliders: &[Collider],
        targets: &[(usize, Vec3)],
    ) -> Result<SolidDiagnostics, String> {
        self.step_with_targets_and_meshes(config, colliders, targets, &[])
    }

    /// Advance with static triangle meshes at the supplied poses for the whole frame.
    pub fn step_with_meshes(
        &mut self,
        config: StepConfig,
        colliders: &[Collider],
        meshes: &[MeshCollider],
    ) -> Result<SolidDiagnostics, String> {
        self.step_with_targets_and_meshes(config, colliders, &[], meshes)
    }

    /// Advance with prescribed anchor targets and fixed, two-sided triangle surfaces.
    /// Meshes contact boundary vertices using their contact radius. Surface mode
    /// also checks linearly swept boundary triangles with bounded corrections.
    /// Pinned vertices remain prescribed.
    pub fn step_with_targets_and_meshes(
        &mut self,
        config: StepConfig,
        colliders: &[Collider],
        targets: &[(usize, Vec3)],
        meshes: &[MeshCollider],
    ) -> Result<SolidDiagnostics, String> {
        config.validate()?;
        self.validate_colliders(colliders)?;
        self.validate_mesh_contact_meshes(meshes)?;
        self.stage_targets(targets)?;
        let h = config.dt / config.substeps as f64;
        self.prepare_substep(h)?;
        self.record_frame_start();
        let obstacles = SolidObstacles {
            analytic: colliders,
            meshes,
        };
        let diagnostics = self
            .attempt_frame(config, obstacles, targets, h, None)
            .map_err(FrameFailure::message)?;
        self.commit_frame(diagnostics);
        Ok(diagnostics)
    }

    /// Advance the full frame, doubling substeps after a finite collapsed or inverted volume.
    /// Every attempt uses the entry state, the same targets and colliders, and the full
    /// `config.dt`. A rejected frame preserves the entry state and last diagnostics.
    /// Invalid requests return `Err`. Solver failures return a rejection and work statistics.
    pub fn step_adaptive(
        &mut self,
        config: StepConfig,
        colliders: &[Collider],
        targets: &[(usize, Vec3)],
        max_halvings: usize,
    ) -> Result<SolidAdaptiveOutcome, String> {
        self.step_adaptive_with_meshes(
            config,
            colliders,
            targets,
            &[],
            SolidAdaptiveOptions {
                max_halvings,
                position_tolerance_m: None,
                minimum_volume_ratio: None,
            },
        )
        .map(SolidVolumeOutcome::into_adaptive)
    }

    /// Compare consecutive valid full-frame solves with doubled substeps.
    /// The finer solve commits when the maximum final nodal position difference is
    /// within `position_tolerance_m`. This difference estimates local discretization
    /// sensitivity and does not bound the error to an exact solution.
    /// Invalid requests return `Err`. A rejected frame preserves the entry state.
    pub fn step_adaptive_with_accuracy(
        &mut self,
        config: StepConfig,
        colliders: &[Collider],
        targets: &[(usize, Vec3)],
        max_halvings: usize,
        position_tolerance_m: f64,
    ) -> Result<SolidAccuracyOutcome, String> {
        self.step_adaptive_with_meshes(
            config,
            colliders,
            targets,
            &[],
            SolidAdaptiveOptions {
                max_halvings,
                position_tolerance_m: Some(position_tolerance_m),
                minimum_volume_ratio: None,
            },
        )
        .map(SolidVolumeOutcome::into_accuracy)
    }

    /// Project an optional frame-local lower bound on signed tetrahedron volume.
    /// The volume ratio is checked after the complete projection sweeps of each
    /// substep, including obstacle contact. A rejected frame preserves the entry state.
    /// With a position tolerance, two consecutive guarded attempts must pass the
    /// same position comparison as `step_adaptive_with_accuracy`.
    pub fn step_adaptive_with_volume_floor(
        &mut self,
        config: StepConfig,
        colliders: &[Collider],
        targets: &[(usize, Vec3)],
        max_halvings: usize,
        minimum_volume_ratio: f64,
        position_tolerance_m: Option<f64>,
    ) -> Result<SolidVolumeOutcome, String> {
        self.step_adaptive_with_meshes(
            config,
            colliders,
            targets,
            &[],
            SolidAdaptiveOptions {
                max_halvings,
                position_tolerance_m,
                minimum_volume_ratio: Some(minimum_volume_ratio),
            },
        )
    }

    /// Retry full frames with fixed obstacle geometry and optional accuracy and volume gates.
    /// Each attempt uses the same entry state, targets, analytic shapes and mesh instances.
    pub fn step_adaptive_with_meshes(
        &mut self,
        config: StepConfig,
        colliders: &[Collider],
        targets: &[(usize, Vec3)],
        meshes: &[MeshCollider],
        options: SolidAdaptiveOptions,
    ) -> Result<SolidVolumeOutcome, String> {
        validate_solid_mesh_adaptive_config(config, options)?;
        self.validate_colliders(colliders)?;
        self.validate_mesh_contact_meshes(meshes)?;
        self.stage_targets(targets)?;
        self.record_frame_start();
        let outcome = self.try_adaptive_frames(
            config,
            SolidObstacles {
                analytic: colliders,
                meshes,
            },
            targets,
            options,
        );
        // The reusable allocation stays local to this world. Cloning a checkpoint
        // sees an empty scratch vector.
        self.accuracy_positions.clear();
        Ok(outcome)
    }

    fn try_adaptive_frames(
        &mut self,
        mut config: StepConfig,
        obstacles: SolidObstacles<'_>,
        targets: &[(usize, Vec3)],
        options: SolidAdaptiveOptions,
    ) -> SolidVolumeOutcome {
        let mut stats = SolidVolumeStats {
            attempts: 0,
            substeps: config.substeps,
            comparisons: 0,
            estimated_position_error_m: None,
            volume_projections: 0,
            minimum_substep_volume_ratio: None,
        };
        loop {
            stats.attempts += 1;
            stats.substeps = config.substeps;
            stats.estimated_position_error_m = None;
            let can_refine = stats.attempts <= options.max_halvings;
            let mut guard = options.minimum_volume_ratio.map(|floor| VolumeGuard {
                floor,
                projections: 0,
                minimum: None,
            });
            let result = self.try_adaptive_frame(config, obstacles, targets, guard.as_mut());
            if let Some(guard) = guard {
                stats.volume_projections = guard.projections;
                stats.minimum_substep_volume_ratio = guard.minimum;
            }
            match (result, options.position_tolerance_m) {
                (Ok(diagnostics), None) => {
                    self.commit_frame(diagnostics);
                    return SolidVolumeOutcome::Advanced { diagnostics, stats };
                }
                (Ok(diagnostics), Some(tolerance)) => {
                    if !self.accuracy_positions.is_empty() {
                        let estimate = self.positions.iter().zip(&self.accuracy_positions).fold(
                            0.0_f64,
                            |maximum, (&fine, &coarse)| {
                                let delta = fine - coarse;
                                maximum.max(delta.x.hypot(delta.y).hypot(delta.z))
                            },
                        );
                        if !estimate.is_finite() {
                            self.restore_frame_start(targets);
                            return FrameFailure::NumericalFailure(
                                "solid position estimate is outside the numerical range".into(),
                            )
                            .reject(stats);
                        }
                        stats.comparisons += 1;
                        stats.estimated_position_error_m = Some(estimate);
                        if estimate <= tolerance {
                            self.commit_frame(diagnostics);
                            return SolidVolumeOutcome::Advanced { diagnostics, stats };
                        }
                    }
                    if can_refine {
                        self.accuracy_positions.clone_from(&self.positions);
                    }
                    self.restore_frame_start(targets);
                    if !can_refine {
                        let (reason, error) = match stats.estimated_position_error_m {
                            Some(estimate) => (
                                SolidVolumeRejection::AccuracyToleranceExhausted,
                                format!(
                                    "solid position estimate {estimate:e} m exceeds tolerance {tolerance:e} m"
                                ),
                            ),
                            None => (
                                SolidVolumeRejection::NoValidComparison,
                                "solid accuracy needs consecutive valid substep budgets".into(),
                            ),
                        };
                        return SolidVolumeOutcome::Rejected {
                            reason,
                            error,
                            stats,
                        };
                    }
                }
                (
                    Err(
                        FrameFailure::InvertedOrCollapsed(_)
                        | FrameFailure::VolumeFloorUnsatisfied { .. }
                        | FrameFailure::MeshContactUnresolved(_),
                    ),
                    _,
                ) if can_refine => {
                    self.accuracy_positions.clear();
                }
                (Err(error), _) => return error.reject(stats),
            }
            config.substeps *= 2;
            if let Err(error) = config.validate() {
                return FrameFailure::NumericalFailure(error).reject(stats);
            }
        }
    }

    fn try_adaptive_frame(
        &mut self,
        config: StepConfig,
        obstacles: SolidObstacles<'_>,
        targets: &[(usize, Vec3)],
        guard: Option<&mut VolumeGuard>,
    ) -> Result<SolidDiagnostics, FrameFailure> {
        let h = config.dt / config.substeps as f64;
        self.prepare_substep(h)
            .map_err(FrameFailure::NumericalFailure)?;
        self.attempt_frame(config, obstacles, targets, h, guard)
    }

    pub(crate) fn validate_colliders(&self, colliders: &[Collider]) -> Result<(), String> {
        if colliders
            .iter()
            .filter_map(|collider| collider.sphere_data())
            .any(|(_, radius)| !(radius + self.properties.material.radius_m).is_finite())
        {
            return Err("solid sphere radius plus contact margin must be finite".into());
        }
        Ok(())
    }

    pub(crate) fn validate_meshes(meshes: &[MeshCollider]) -> Result<(), String> {
        if let Some(index) = meshes
            .iter()
            .position(|mesh| mesh.normal_compliance() != 0.0 || mesh.has_velocity())
        {
            return Err(format!(
                "solid mesh {index} must be static with zero normal compliance and surface velocity"
            ));
        }
        Ok(())
    }

    pub(crate) fn validate_mesh_contact_meshes(
        &self,
        meshes: &[MeshCollider],
    ) -> Result<(), String> {
        Self::validate_meshes(meshes)?;
        if self.mesh_contact == SolidMeshContact::Surface
            && meshes.iter().any(|mesh| mesh.friction() != 0.0)
        {
            return Err("solid surface mesh contact requires frictionless static meshes".into());
        }
        Ok(())
    }

    fn stage_targets(&mut self, targets: &[(usize, Vec3)]) -> Result<(), String> {
        self.previous_targets.clear();
        for &(index, target) in targets {
            self.previous_targets
                .push(self.anchor_target(index, target)?);
        }
        Ok(())
    }

    fn prepare_substep(&mut self, h: f64) -> Result<(), String> {
        let h_squared = h * h;
        if self.solver == SolidSolver::VertexBlockDescent {
            return if h_squared.is_finite() && h_squared > 0.0 {
                Ok(())
            } else {
                Err(
                    "solid vertex block squared substep duration is outside the numerical range"
                        .into(),
                )
            };
        }
        if self.prepared_h_squared != Some(h_squared) {
            // An overflow can leave only a prefix of the elements prepared.
            self.prepared_h_squared = None;
            match self.elasticity {
                SolidElasticity::StVenantKirchhoff => {
                    for (&compliance, state) in
                        self.properties.compliance.iter().zip(&mut self.tetrahedra)
                    {
                        state.prepare(compliance, h_squared)?;
                    }
                }
                SolidElasticity::StableNeoHookean => {
                    let modulus = self.material().neo_hookean_hydrostatic_modulus()?;
                    for ((tetrahedron, compliance), state) in self
                        .topology
                        .tetrahedra
                        .iter()
                        .zip(self.properties.compliance.iter())
                        .zip(&mut self.tetrahedra)
                    {
                        let distortion = compliance[2];
                        let hydrostatic =
                            neo_hookean_hydrostatic_compliance(tetrahedron.volume, modulus)?;
                        state.prepare([distortion, hydrostatic, distortion], h_squared)?;
                    }
                }
            }
            self.prepared_h_squared = Some(h_squared);
        }
        Ok(())
    }

    fn record_frame_start(&mut self) {
        self.start_positions.copy_from_slice(&self.positions);
        self.start_velocities.copy_from_slice(&self.velocities);
    }

    fn restore_frame_start(&mut self, targets: &[(usize, Vec3)]) {
        self.positions.copy_from_slice(&self.start_positions);
        self.velocities.copy_from_slice(&self.start_velocities);
        self.touched.fill(false);
        for (&(index, _), &target) in targets.iter().zip(&self.previous_targets) {
            self.anchors[index] = Some(target);
        }
    }

    fn attempt_frame(
        &mut self,
        config: StepConfig,
        obstacles: SolidObstacles<'_>,
        targets: &[(usize, Vec3)],
        h: f64,
        guard: Option<&mut VolumeGuard>,
    ) -> Result<SolidDiagnostics, FrameFailure> {
        for &(index, target) in targets {
            self.anchors[index] = Some(target);
        }
        let result = self.advance(config, obstacles, h, guard);
        if result.is_err() {
            self.restore_frame_start(targets);
        }
        result
    }

    fn advance(
        &mut self,
        config: StepConfig,
        obstacles: SolidObstacles<'_>,
        h: f64,
        mut guard: Option<&mut VolumeGuard>,
    ) -> Result<SolidDiagnostics, FrameFailure> {
        let damping = (-config.damping * h).exp();
        let gravity_step = config.gravity * h;
        let has_colliders = !obstacles.analytic.is_empty();
        let has_meshes = !obstacles.meshes.is_empty();
        if self.solver == SolidSolver::Xpbd
            && !has_meshes
            && obstacles.analytic.iter().all(|c| c.sphere_data().is_none())
        {
            let rows = self.trial_loads.get_or_insert_with(PlaneLoads::default);
            rows.contacts.clear();
            rows.totals.clear();
            rows.totals
                .resize(obstacles.analytic.len(), PlaneReaction::default());
        } else {
            self.trial_loads = None;
        }
        let uses_surface_contact = has_meshes && self.mesh_contact == SolidMeshContact::Surface;
        let topology = self.topology.as_ref();
        let properties = self.properties.as_ref();
        let vertex_blocks = if self.solver == SolidSolver::VertexBlockDescent {
            let material = properties.material;
            let shear = material.moduli().map_err(FrameFailure::NumericalFailure)?[2];
            let hydrostatic = material
                .neo_hookean_hydrostatic_modulus()
                .map_err(FrameFailure::NumericalFailure)?;
            let blocks = topology
                .vertex_blocks
                .get_or_init(|| vbd::VertexBlocks::new(topology.rest.len(), &topology.tetrahedra));
            Some((blocks, [shear, hydrostatic]))
        } else {
            None
        };
        let neo_hookean_offset = match self.elasticity {
            SolidElasticity::StVenantKirchhoff => None,
            SolidElasticity::StableNeoHookean => {
                Some(1.0 - 2.0 * properties.material.poisson_ratio)
            }
        };
        let floor = guard.as_ref().map(|guard| guard.floor);
        let mut report = SolidDiagnostics {
            min_volume_ratio: f64::INFINITY,
            ..SolidDiagnostics::default()
        };
        for remaining in (1..=config.substeps).rev() {
            let previous = if remaining == config.substeps {
                &self.start_positions
            } else {
                self.previous.copy_from_slice(&self.positions);
                &self.previous
            };
            NodalMotion {
                positions: &mut self.positions,
                velocities: &mut self.velocities,
                anchors: &self.anchors,
                inverse_mass: &properties.inverse_mass,
            }
            .predict(&self.held_forces, gravity_step, damping, h, remaining);
            if has_colliders || has_meshes {
                self.touched.fill(false);
            }
            if vertex_blocks.is_some() {
                self.predicted_positions.clone_from(&self.positions);
            } else {
                for state in &mut self.tetrahedra {
                    state.begin_substep();
                }
            }
            let surface = uses_surface_contact.then_some(surface_contact::SurfaceContact {
                previous,
                inverse_mass: &properties.inverse_mass,
                faces: &topology.boundary_faces,
                meshes: obstacles.meshes,
                radius: properties.material.radius_m,
            });
            let mut surface_pass = surface_contact::SurfacePass::default();
            for _ in 0..config.iterations {
                if let Some((blocks, moduli)) = vertex_blocks {
                    blocks
                        .sweep(
                            &mut self.positions,
                            &self.predicted_positions,
                            &topology.tetrahedra,
                            &properties.inverse_mass,
                            h * h,
                            moduli,
                        )
                        .map_err(FrameFailure::NumericalFailure)?;
                } else {
                    xpbd_sweep(
                        topology,
                        &mut self.tetrahedra,
                        &mut self.positions,
                        &properties.inverse_mass,
                        neo_hookean_offset,
                    )
                    .map_err(FrameFailure::NumericalFailure)?;
                }
                if let Some(guard) = guard.as_deref_mut() {
                    for (index, tetrahedron) in topology.tetrahedra.iter().enumerate() {
                        let projected = tetrahedron
                            .project_volume_floor(
                                &mut self.positions,
                                &properties.inverse_mass,
                                guard.floor,
                            )
                            .map_err(|error| {
                                FrameFailure::NumericalFailure(format!(
                                    "solid tetrahedron {index}: {error}"
                                ))
                            })?;
                        if projected {
                            guard.projections = guard.projections.saturating_add(1);
                        }
                    }
                }
                if has_colliders {
                    Self::project_contact(
                        &mut self.positions,
                        previous,
                        &properties.inverse_mass,
                        &topology.boundary,
                        &mut self.touched,
                        properties.material.radius_m,
                        obstacles.analytic,
                        self.trial_loads.as_mut(),
                    )
                    .map_err(FrameFailure::NumericalFailure)?;
                }
                if has_meshes {
                    mesh_contact::project(
                        &mut self.positions,
                        previous,
                        &properties.inverse_mass,
                        &topology.boundary,
                        &mut self.touched,
                        properties.material.radius_m,
                        obstacles.meshes,
                    )
                    .map_err(FrameFailure::NumericalFailure)?;
                }
                if let Some(surface) = &surface {
                    surface_pass = surface.project(&mut self.positions, &mut self.touched)?;
                }
            }
            if let Some(surface) = surface {
                surface.finish(surface_pass, &mut self.positions, &mut self.touched)?;
            }
            for ((velocity, &position), &old) in self
                .velocities
                .iter_mut()
                .zip(&self.positions)
                .zip(previous)
            {
                // With a finite positive h, a nonfinite position also yields a nonfinite velocity.
                *velocity = (position - old) / h;
                if !velocity.is_finite() {
                    return Err(FrameFailure::NumericalFailure(
                        "solid integration produced a nonfinite state".into(),
                    ));
                }
            }
            for (index, tetrahedron) in topology.tetrahedra.iter().enumerate() {
                match tetrahedron.measure(
                    &self.positions,
                    (remaining == 1).then_some(&mut report),
                    floor,
                ) {
                    Ok(ratio) => {
                        if let Some(guard) = guard.as_deref_mut() {
                            guard.observe(ratio);
                        }
                    }
                    Err(MeasureFailure::BelowVolumeFloor(ratio)) => {
                        let guard = guard
                            .as_deref_mut()
                            .expect("volume floor requires active guard");
                        guard.observe(ratio);
                        return Err(FrameFailure::VolumeFloorUnsatisfied {
                            index,
                            ratio,
                            floor: guard.floor,
                        });
                    }
                    Err(MeasureFailure::InvertedOrCollapsed) => {
                        return Err(FrameFailure::InvertedOrCollapsed(index));
                    }
                    Err(other) => {
                        return Err(FrameFailure::NumericalFailure(format!(
                            "solid tetrahedron {index}: {}",
                            other.message()
                        )));
                    }
                }
            }
        }
        if has_colliders || has_meshes {
            report.active_contacts = self.touched.iter().filter(|&&hit| hit).count();
            for &index in topology.boundary.iter() {
                for &collider in obstacles.analytic {
                    let (distance, _) = collider.signed_distance_and_normal(self.positions[index]);
                    report.max_penetration_m = report.max_penetration_m.max(
                        contact_overlap(properties.material.radius_m, distance)
                            .map_err(FrameFailure::NumericalFailure)?,
                    );
                }
                if has_meshes {
                    let overlap = mesh_contact::penetration(
                        self.positions[index],
                        properties.material.radius_m,
                        obstacles.meshes,
                    )
                    .map_err(FrameFailure::NumericalFailure)?;
                    report.max_penetration_m = report.max_penetration_m.max(overlap);
                }
            }
        }
        if uses_surface_contact {
            report.max_penetration_m = report.max_penetration_m.max(surface_contact::penetration(
                &self.positions,
                &topology.boundary_faces,
                obstacles.meshes,
                properties.material.radius_m,
            ));
        }
        if let Some(rows) = &mut self.trial_loads {
            // Each projection changes velocity by dx/h. Average all impulses
            // over the accepted frame, including substeps without contact.
            for row in rows.totals.iter_mut().chain(rows.contacts.values_mut()) {
                row.force_n = row.force_n / h / config.dt;
                row.torque_nm = row.torque_nm / h / config.dt;
            }
        }
        Ok(report)
    }

    #[allow(clippy::too_many_arguments)]
    fn project_contact(
        positions: &mut [Vec3],
        previous: &[Vec3],
        inverse_mass: &[f64],
        boundary: &[usize],
        touched: &mut [bool],
        radius: f64,
        colliders: &[Collider],
        mut reactions: Option<&mut PlaneLoads>,
    ) -> Result<(), String> {
        for &index in boundary {
            if inverse_mass[index] == 0.0 {
                continue;
            }
            let previous = previous[index];
            let point = &mut positions[index];
            for (i, &collider) in colliders.iter().enumerate() {
                if let Some((hit, _)) = collider.sphere_sweep(previous, *point, radius) {
                    *point = hit;
                    touched[index] = true;
                }
                let (distance, normal) = collider.signed_distance_and_normal(*point);
                let overlap = contact_overlap(radius, distance)?;
                if overlap > 0.0 {
                    let before = *point;
                    *point += normal * overlap;
                    touched[index] = true;
                    if collider.friction() > 0.0 {
                        let displacement = *point - previous;
                        let tangent = displacement - normal * displacement.dot(normal);
                        let slip = tangent.x.hypot(tangent.y).hypot(tangent.z);
                        if slip > 0.0 && slip.is_finite() {
                            let correction = (collider.friction() * overlap).min(slip);
                            *point -= tangent * (correction / slip);
                        }
                    }
                    if let Some(rows) = &mut reactions {
                        let opposite = (before - *point) / inverse_mass[index];
                        let contact = *point - normal * radius;
                        let moment = contact.cross(opposite);
                        let local = rows.contacts.entry((i, index)).or_default();
                        for row in [&mut rows.totals[i], local] {
                            row.force_n += opposite;
                            row.torque_nm += moment;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

fn xpbd_sweep(
    topology: &SolidTopology,
    states: &mut [TetrahedronState],
    positions: &mut [Vec3],
    inverse_mass: &[f64],
    neo_hookean_offset: Option<f64>,
) -> Result<(), String> {
    for (index, (tetrahedron, state)) in topology.tetrahedra.iter().zip(states).enumerate() {
        let projected = if let Some(offset) = neo_hookean_offset {
            tetrahedron.project_stable_neo_hookean(
                state,
                positions,
                inverse_mass,
                &topology.rest,
                offset,
            )
        } else {
            tetrahedron.project(state, positions, inverse_mass)
        };
        projected.map_err(|error| format!("solid tetrahedron {index}: {error}"))?;
    }
    Ok(())
}

fn contact_overlap(radius: f64, distance: f64) -> Result<f64, String> {
    let overlap = radius - distance;
    if overlap.is_nan() || overlap == f64::INFINITY {
        return Err("solid contact distance is outside the numerical range".into());
    }
    Ok(overlap.max(0.0))
}

#[cfg(test)]
mod adaptive_tests {
    use super::*;

    const REST: [Vec3; 4] = [
        Vec3::ZERO,
        Vec3::new(0.1, 0.0, 0.0),
        Vec3::new(0.0, 0.1, 0.0),
        Vec3::new(0.0, 0.0, 0.1),
    ];

    fn solid(pinned: &[usize], material: SolidMaterial) -> Solid {
        Solid::new(REST.to_vec(), vec![[0, 1, 2, 3]], pinned, material).unwrap()
    }

    fn config() -> StepConfig {
        StepConfig {
            dt: 0.2,
            substeps: 1,
            iterations: 16,
            gravity: Vec3::ZERO,
            damping: 0.0,
        }
    }

    fn assert_same_state(actual: &Solid, expected: &Solid) {
        fn bits(vectors: &[Vec3]) -> impl Iterator<Item = [u64; 3]> + '_ {
            vectors
                .iter()
                .map(|p| [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()])
        }
        assert!(bits(actual.positions()).eq(bits(expected.positions())));
        assert!(bits(actual.velocities()).eq(bits(expected.velocities())));
        assert_eq!(actual.anchors, expected.anchors);
        assert_eq!(actual.vertex_forces(), expected.vertex_forces());
        assert_eq!(actual.material(), expected.material());
        assert_eq!(actual.diagnostics(), expected.diagnostics());
    }

    #[test]
    fn adaptive_retry_commits_the_same_full_duration_as_a_direct_finer_frame() {
        let mut body = solid(&[0, 1, 2], SolidMaterial::default());
        body.set_vertex_forces(&[Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, -Vec3::Z * 0.3])
            .unwrap();
        let coarse = config();
        let finer = StepConfig {
            substeps: 2,
            ..coarse
        };
        let targets = [(1, Vec3::new(0.1005, 0.0002, 0.0))];
        let mut original = body.clone();
        let mut direct = body.clone();
        let mut adaptive_already_fine = body.clone();
        assert_eq!(
            original
                .step_with_targets(coarse, &[], &targets)
                .unwrap_err(),
            format!("solid tetrahedron 0: {VOLUME_ERROR}")
        );
        let expected = direct.step_with_targets(finer, &[], &targets).unwrap();
        assert_eq!(
            body.step_adaptive(coarse, &[], &targets, 1).unwrap(),
            SolidAdaptiveOutcome::Advanced {
                diagnostics: expected,
                stats: SolidAdaptiveStats {
                    attempts: 2,
                    substeps: 2
                },
            }
        );
        assert_eq!(
            adaptive_already_fine
                .step_adaptive(finer, &[], &targets, 8)
                .unwrap(),
            SolidAdaptiveOutcome::Advanced {
                diagnostics: expected,
                stats: SolidAdaptiveStats {
                    attempts: 1,
                    substeps: 2
                },
            }
        );
        assert_same_state(&body, &direct);
        assert_same_state(&adaptive_already_fine, &direct);
    }

    #[test]
    fn exhausted_retries_keep_entry_anchors_forces_and_last_diagnostics() {
        let mut body = solid(&[0, 1, 2, 3], SolidMaterial::default());
        let settings = StepConfig {
            substeps: 2,
            ..config()
        };
        body.step_with_targets(settings, &[], &[(3, REST[3] * 1.2)])
            .unwrap();
        body.set_anchor(1, REST[1] * 0.95).unwrap();
        body.set_vertex_forces(&[Vec3::Y; REST.len()]).unwrap();
        let mut entry = body.clone();
        let targets = [(3, -REST[3]), (0, REST[3] * 0.05)];
        for max_halvings in [0, 2] {
            let rejected = body
                .step_adaptive(settings, &[], &targets, max_halvings)
                .unwrap();
            assert_eq!(
                rejected,
                SolidAdaptiveOutcome::Rejected {
                    reason: SolidAdaptiveRejection::InvertedOrCollapsed,
                    error: format!("solid tetrahedron 0: {VOLUME_ERROR}"),
                    stats: SolidAdaptiveStats {
                        attempts: max_halvings + 1,
                        substeps: 2 << max_halvings
                    },
                }
            );
            assert_same_state(&body, &entry);
        }
        body.step(settings, &[]).unwrap();
        entry.step(settings, &[]).unwrap();
        assert_same_state(&body, &entry);
    }

    #[test]
    fn adaptive_numeric_failures_and_invalid_requests_stay_distinct() {
        let mut body = solid(&[0, 1, 2, 3], SolidMaterial::default());
        let entry = body.clone();
        let oversized = MAX_SOLID_ADAPTIVE_HALVINGS + 1;
        assert!(body.step_adaptive(config(), &[], &[], oversized).is_err());
        let overflow = StepConfig {
            substeps: usize::MAX / 2 + 1,
            ..config()
        };
        assert!(
            body.step_adaptive(overflow, &[], &[], 1)
                .unwrap_err()
                .contains("count overflows")
        );
        assert!(
            body.step_adaptive(config(), &[], &[(4, Vec3::ZERO)], 2)
                .is_err()
        );
        assert_same_state(&body, &entry);

        let huge = [
            (1, Vec3::X * 1e150),
            (2, Vec3::Y * 1e150),
            (3, Vec3::Z * 1e150),
        ];
        assert_eq!(
            body.step_adaptive(config(), &[], &huge, 3).unwrap(),
            SolidAdaptiveOutcome::Rejected {
                reason: SolidAdaptiveRejection::NumericalFailure,
                error: format!("solid tetrahedron 0: {VOLUME_ERROR}"),
                stats: SolidAdaptiveStats {
                    attempts: 1,
                    substeps: 1
                },
            }
        );
        assert_same_state(&body, &entry);

        let mut soft = solid(
            &[0],
            SolidMaterial {
                young_modulus_pa: 0.1,
                ..SolidMaterial::default()
            },
        );
        let entry = soft.clone();
        let tiny = StepConfig {
            dt: 1e-153,
            ..config()
        };
        let rejection = soft.step_adaptive(tiny, &[], &[], 2).unwrap();
        assert!(matches!(rejection, SolidAdaptiveOutcome::Rejected {
            reason: SolidAdaptiveRejection::NumericalFailure,
            error,
            stats: SolidAdaptiveStats { attempts: 1, substeps: 1 },
        } if error.contains("compliance divided by the squared substep duration")));
        assert_same_state(&soft, &entry);
    }

    #[test]
    fn unusable_refinement_reports_only_the_frame_that_started() {
        let mut body = solid(&[0, 1, 2, 3], SolidMaterial::default());
        let entry = body.clone();
        let settings = StepConfig {
            dt: 1.6e-154,
            ..config()
        };
        let rejection = body
            .step_adaptive(settings, &[], &[(3, -REST[3])], 1)
            .unwrap();
        assert_eq!(
            rejection,
            SolidAdaptiveOutcome::Rejected {
                reason: SolidAdaptiveRejection::NumericalFailure,
                error: "substep duration is outside the supported numerical range".into(),
                stats: SolidAdaptiveStats {
                    attempts: 1,
                    substeps: 1
                },
            }
        );
        assert_same_state(&body, &entry);
    }

    fn position_difference(a: &Solid, b: &Solid) -> f64 {
        a.positions()
            .iter()
            .zip(b.positions())
            .map(|(left, right)| {
                (left.x - right.x)
                    .hypot(left.y - right.y)
                    .hypot(left.z - right.z)
            })
            .fold(0.0, f64::max)
    }

    #[test]
    fn accuracy_gate_commits_only_the_finer_direct_frame() {
        let mut body = solid(&[0, 1, 2], SolidMaterial::default());
        let settings = StepConfig {
            dt: 0.02,
            ..config()
        };
        body.step_with_targets(settings, &[], &[(1, REST[1] * 1.001)])
            .unwrap();
        body.set_vertex_forces(&[
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::new(0.5, 0.3, -0.3),
        ])
        .unwrap();
        let entry = body.clone();
        let targets = [(1, Vec3::new(0.1005, 0.0002, 0.0))];
        let mut coarse = entry.clone();
        let mut fine = entry.clone();
        coarse.step_with_targets(settings, &[], &targets).unwrap();
        let expected = fine
            .step_with_targets(
                StepConfig {
                    substeps: 2,
                    ..settings
                },
                &[],
                &targets,
            )
            .unwrap();
        let estimate = position_difference(&fine, &coarse);
        assert!(estimate > 0.0);

        let rejected = body
            .step_adaptive_with_accuracy(settings, &[], &targets, 1, estimate * 0.5)
            .unwrap();
        assert!(matches!(rejected, SolidAccuracyOutcome::Rejected {
            reason: SolidAccuracyRejection::AccuracyToleranceExhausted,
            stats: SolidAccuracyStats { attempts: 2, substeps: 2, comparisons: 1, estimated_position_error_m: Some(error) },
            ..
        } if error == estimate));
        assert_same_state(&body, &entry);
        assert!(body.accuracy_positions.is_empty());

        let committed = body
            .step_adaptive_with_accuracy(settings, &[], &targets, 3, estimate)
            .unwrap();
        assert_eq!(
            committed,
            SolidAccuracyOutcome::Advanced {
                diagnostics: expected,
                stats: SolidAccuracyStats {
                    attempts: 2,
                    substeps: 2,
                    comparisons: 1,
                    estimated_position_error_m: Some(estimate)
                },
            }
        );
        assert_same_state(&body, &fine);
        assert!(body.accuracy_positions.is_empty());
    }

    #[test]
    fn inversion_discards_a_valid_predecessor_until_two_adjacent_budgets_succeed() {
        let mut body = solid(&[0, 1, 2], SolidMaterial::default());
        body.velocities[3] = -Vec3::Z * 1.95;
        body.set_vertex_forces(&[Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, Vec3::Z * 0.35])
            .unwrap();
        let entry = body.clone();
        let settings = config();
        let targets = [(1, Vec3::new(0.1005, 0.0002, 0.0))];

        entry
            .clone()
            .step_with_targets(settings, &[], &targets)
            .unwrap();
        let intermediate = entry.clone().step_with_targets(
            StepConfig {
                substeps: 2,
                ..settings
            },
            &[],
            &targets,
        );
        assert_eq!(
            intermediate.unwrap_err(),
            format!("solid tetrahedron 0: {VOLUME_ERROR}")
        );
        let mut four = entry.clone();
        four.step_with_targets(
            StepConfig {
                substeps: 4,
                ..settings
            },
            &[],
            &targets,
        )
        .unwrap();
        let mut eight = entry.clone();
        let expected = eight
            .step_with_targets(
                StepConfig {
                    substeps: 8,
                    ..settings
                },
                &[],
                &targets,
            )
            .unwrap();
        let estimate = position_difference(&eight, &four);

        let rejected = body
            .step_adaptive_with_accuracy(settings, &[], &targets, 2, 1.0)
            .unwrap();
        assert!(matches!(
            rejected,
            SolidAccuracyOutcome::Rejected {
                reason: SolidAccuracyRejection::NoValidComparison,
                stats: SolidAccuracyStats {
                    attempts: 3,
                    substeps: 4,
                    comparisons: 0,
                    estimated_position_error_m: None
                },
                ..
            }
        ));
        assert_same_state(&body, &entry);
        let committed = body
            .step_adaptive_with_accuracy(settings, &[], &targets, 3, 1.0)
            .unwrap();
        assert_eq!(
            committed,
            SolidAccuracyOutcome::Advanced {
                diagnostics: expected,
                stats: SolidAccuracyStats {
                    attempts: 4,
                    substeps: 8,
                    comparisons: 1,
                    estimated_position_error_m: Some(estimate)
                },
            }
        );
        assert_same_state(&body, &eight);
    }

    #[test]
    fn accuracy_rejects_invalid_requests_and_distinguishes_solver_failures() {
        let mut body = solid(&[0, 1, 2, 3], SolidMaterial::default());
        let entry = body.clone();
        let settings = config();
        assert!(
            body.step_adaptive_with_accuracy(settings, &[], &[], 0, 1.0)
                .is_err()
        );
        for invalid in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(
                body.step_adaptive_with_accuracy(settings, &[], &[], 1, invalid)
                    .is_err()
            );
        }
        assert_same_state(&body, &entry);

        let inversion = body
            .step_adaptive_with_accuracy(settings, &[], &[(3, -REST[3])], 1, 1.0)
            .unwrap();
        assert!(matches!(
            inversion,
            SolidAccuracyOutcome::Rejected {
                reason: SolidAccuracyRejection::InvertedOrCollapsed,
                stats: SolidAccuracyStats {
                    attempts: 2,
                    substeps: 2,
                    comparisons: 0,
                    estimated_position_error_m: None
                },
                ..
            }
        ));
        assert_same_state(&body, &entry);

        let huge = [
            (1, Vec3::X * 1e150),
            (2, Vec3::Y * 1e150),
            (3, Vec3::Z * 1e150),
        ];
        let numeric = body
            .step_adaptive_with_accuracy(settings, &[], &huge, 3, 1.0)
            .unwrap();
        assert!(matches!(
            numeric,
            SolidAccuracyOutcome::Rejected {
                reason: SolidAccuracyRejection::NumericalFailure,
                stats: SolidAccuracyStats {
                    attempts: 1,
                    substeps: 1,
                    comparisons: 0,
                    estimated_position_error_m: None
                },
                ..
            }
        ));
        assert_same_state(&body, &entry);
    }

    #[test]
    fn signed_volume_floor_recovers_an_inverted_coarse_attempt() {
        let mut body = solid(&[0, 1, 2], SolidMaterial::default());
        body.set_vertex_forces(&[Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, -Vec3::Z * 0.3])
            .unwrap();
        let targets = [(1, Vec3::new(0.1005, 0.0002, 0.0))];
        let original = body.clone();
        assert_eq!(
            original
                .clone()
                .step_with_targets(config(), &[], &targets)
                .unwrap_err(),
            format!("solid tetrahedron 0: {VOLUME_ERROR}")
        );
        let outcome = body
            .step_adaptive_with_volume_floor(config(), &[], &targets, 0, 0.2, None)
            .unwrap();
        let SolidVolumeOutcome::Advanced { diagnostics, stats } = outcome else {
            panic!("{outcome:?}");
        };
        assert_eq!(
            (stats.attempts, stats.substeps, stats.comparisons),
            (1, 1, 0)
        );
        assert!(stats.volume_projections > 0);
        assert!(diagnostics.min_volume_ratio >= 0.2);
        assert_eq!(
            stats.minimum_substep_volume_ratio,
            Some(diagnostics.min_volume_ratio)
        );
        assert_eq!(body.positions()[0], REST[0]);
        assert_eq!(body.positions()[1], targets[0].1);
        assert_eq!(body.positions()[2], REST[2]);
        assert_eq!(body.vertex_forces(), original.vertex_forces());
    }

    #[test]
    fn volume_floor_conflicts_with_pinned_targets_and_contact_roll_back() {
        let settings = StepConfig {
            dt: 0.02,
            ..config()
        };
        let mut pinned = solid(&[0, 1, 2, 3], SolidMaterial::default());
        let pinned_entry = pinned.clone();
        let targets = [(3, -REST[3] * 0.5)];
        let outcome = pinned
            .step_adaptive_with_volume_floor(settings, &[], &targets, 1, 0.6, None)
            .unwrap();
        let SolidVolumeOutcome::Rejected { reason, stats, .. } = outcome else {
            panic!("{outcome:?}");
        };
        assert_eq!(reason, SolidVolumeRejection::VolumeFloorUnsatisfied);
        assert_eq!(
            (stats.attempts, stats.substeps, stats.volume_projections),
            (2, 2, 0)
        );
        assert!(stats.minimum_substep_volume_ratio.unwrap() < 0.6);
        assert_same_state(&pinned, &pinned_entry);

        let mut free = solid(
            &[0, 1, 2],
            SolidMaterial {
                young_modulus_pa: 0.1,
                ..SolidMaterial::default()
            },
        );
        let free_entry = free.clone();
        // The ceiling constrains the only free vertex to a height less than the
        // requested volume floor permits. Contact runs after volume projection.
        let ceiling = Collider::plane(-Vec3::Z, -0.05, 0.0).unwrap();
        let outcome = free
            .step_adaptive_with_volume_floor(settings, &[ceiling], &[], 0, 0.6, None)
            .unwrap();
        let SolidVolumeOutcome::Rejected { reason, stats, .. } = outcome else {
            panic!("{outcome:?}");
        };
        assert_eq!(reason, SolidVolumeRejection::VolumeFloorUnsatisfied);
        assert!(stats.volume_projections > 0);
        assert!((stats.minimum_substep_volume_ratio.unwrap() - 0.49).abs() < 1e-12);
        assert_same_state(&free, &free_entry);
    }

    #[test]
    fn inactive_volume_floor_replays_ordinary_and_accuracy_frames_exactly() {
        let mut baseline = solid(&[0, 1, 2], SolidMaterial::default());
        baseline
            .set_vertex_forces(&[
                Vec3::ZERO,
                Vec3::ZERO,
                Vec3::ZERO,
                Vec3::new(0.05, 0.03, -0.03),
            ])
            .unwrap();
        let targets = [(1, Vec3::new(0.1005, 0.0002, 0.0))];
        let settings = StepConfig {
            dt: 0.02,
            substeps: 2,
            ..config()
        };
        let mut guarded = baseline.clone();
        let ordinary = baseline.step_with_targets(settings, &[], &targets).unwrap();
        let result = guarded
            .step_adaptive_with_volume_floor(settings, &[], &targets, 0, 0.01, None)
            .unwrap();
        assert!(
            matches!(result, SolidVolumeOutcome::Advanced { diagnostics, stats: SolidVolumeStats { attempts: 1, substeps: 2, volume_projections: 0, .. } } if diagnostics == ordinary)
        );
        assert_same_state(&guarded, &baseline);

        let SolidAccuracyOutcome::Advanced {
            diagnostics: ordinary,
            stats: ordinary_stats,
        } = baseline
            .step_adaptive_with_accuracy(settings, &[], &targets, 1, 1.0)
            .unwrap()
        else {
            panic!("ordinary accuracy gate rejected")
        };
        let result = guarded
            .step_adaptive_with_volume_floor(settings, &[], &targets, 1, 0.01, Some(1.0))
            .unwrap();
        let SolidVolumeOutcome::Advanced {
            diagnostics: guarded_diagnostics,
            stats,
        } = result
        else {
            panic!("{result:?}");
        };
        assert_eq!(guarded_diagnostics, ordinary);
        assert_eq!(stats.volume_projections, 0);
        assert_eq!(stats.attempts, ordinary_stats.attempts);
        assert_eq!(stats.substeps, ordinary_stats.substeps);
        assert_eq!(stats.comparisons, ordinary_stats.comparisons);
        assert_eq!(
            stats.estimated_position_error_m,
            ordinary_stats.estimated_position_error_m
        );
        assert_same_state(&guarded, &baseline);

        let before = guarded.clone();
        for floor in [0.0, 1.0, f64::NAN, f64::INFINITY] {
            assert!(
                guarded
                    .step_adaptive_with_volume_floor(settings, &[], &targets, 0, floor, None)
                    .is_err()
            );
        }
        assert_same_state(&guarded, &before);
    }
}

#[cfg(test)]
mod neo_hookean_tests {
    use super::*;

    const SIDE: f64 = 0.12;
    const LAW: SolidElasticity = SolidElasticity::StableNeoHookean;

    fn model(material: SolidMaterial, pinned: &[usize]) -> SolidModel {
        let rest = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z].map(|point| point * SIDE);
        SolidModel::new(rest.to_vec(), vec![[0, 1, 2, 3]], pinned, material).unwrap()
    }

    fn config() -> StepConfig {
        StepConfig {
            dt: 0.002,
            substeps: 1,
            iterations: 1,
            gravity: Vec3::ZERO,
            damping: 0.0,
        }
    }

    #[test]
    fn stable_neo_hookean_stays_at_rest_and_in_a_rigid_pose_with_one_iteration() {
        let almost_negative_one = f64::from_bits((-1.0_f64).to_bits() - 1);
        let almost_half = f64::from_bits(0.5_f64.to_bits() - 1);
        for poisson_ratio in [almost_negative_one, -0.35, 0.25, almost_half] {
            let material = SolidMaterial {
                poisson_ratio,
                ..SolidMaterial::default()
            };
            let mut body = model(material, &[])
                .with_elasticity(LAW)
                .unwrap()
                .instantiate();
            let rest = body.positions.clone();
            let (sine, cosine) = 0.37_f64.sin_cos();
            let translation = Vec3::new(0.231, -0.119, 0.381);
            let rotated = rest
                .iter()
                .map(|p| {
                    Vec3::new(cosine * p.x - sine * p.y, sine * p.x + cosine * p.y, p.z)
                        + translation
                })
                .collect::<Vec<_>>();
            for expected in [rest, rotated] {
                body.positions.clone_from(&expected);
                for _ in 0..16 {
                    let diagnostics = body.step(config(), &[]).unwrap();
                    assert_eq!(body.positions(), expected);
                    assert_eq!(body.velocities(), &[Vec3::ZERO; 4]);
                    assert!((diagnostics.min_volume_ratio - 1.0).abs() < 2e-14);
                }
            }
        }
    }

    #[test]
    fn stable_neo_hookean_matches_manufactured_finite_strain_nodal_tractions() {
        let columns = [
            Vec3::new(1.16, 0.04, -0.025),
            Vec3::Y,
            Vec3::new(0.09, -0.03, 1.12),
        ];
        let [x, y, z] = columns;
        let cofactors = [y.cross(z), z.cross(x), x.cross(y)];
        let signed_ratio = x.dot(cofactors[0]);
        let rest_volume = SIDE.powi(3) / 6.0;
        let expected = [Vec3::ZERO, x * SIDE, y * SIDE, z * SIDE];
        let settings = StepConfig {
            dt: 0.00035,
            iterations: 16,
            damping: 35.0,
            ..config()
        };
        for poisson_ratio in [-0.35, 0.25] {
            let material = SolidMaterial {
                young_modulus_pa: 60_000.0,
                poisson_ratio,
                ..SolidMaterial::default()
            };
            let mu = material.young_modulus_pa / (2.0 * (1.0 + poisson_ratio));
            let hydrostatic = mu / (1.0 - 2.0 * poisson_ratio);
            let signed_pressure = hydrostatic * (signed_ratio - 1.0) - mu;
            let force = |axis| {
                let stress = columns[axis] * mu + cofactors[axis] * signed_pressure;
                stress * (rest_volume / SIDE)
            };
            let forces = [Vec3::ZERO, force(0), Vec3::ZERO, force(2)];
            let mut body = model(material, &[0, 2])
                .with_elasticity(LAW)
                .unwrap()
                .instantiate();
            let [coarse_error, fine_error] =
                [(3600, 0.00035), (14_400, 0.0000875)].map(|(steps, dt)| {
                    body.reset();
                    body.set_vertex_forces(&forces).unwrap();
                    for _ in 0..steps {
                        body.step(StepConfig { dt, ..settings }, &[]).unwrap();
                    }
                    assert!(
                        body.velocities()
                            .iter()
                            .all(|velocity| velocity.length() < 1e-6)
                    );
                    body.positions()
                        .iter()
                        .zip(expected)
                        .map(|(&position, target)| (position - target).length())
                        .fold(0.0_f64, f64::max)
                });
            assert!(
                fine_error < 2e-6,
                "Poisson {poisson_ratio}: equilibrium error {fine_error:e} m"
            );
            assert!(fine_error < coarse_error / 12.0);
            assert!((body.diagnostics().min_volume_ratio - signed_ratio).abs() < 2e-5);
        }
    }

    #[test]
    fn elasticity_survives_model_material_changes_and_validates_before_commit() {
        let default = model(SolidMaterial::default(), &[0, 2]);
        let mut body = default.instantiate();
        body.set_vertex_forces(&[Vec3::ZERO, Vec3::X * 0.02, Vec3::ZERO, Vec3::Z * 0.04])
            .unwrap();
        body.step(config(), &[]).unwrap();
        let checkpoint = body.clone();
        body.set_elasticity(LAW).unwrap();
        assert_eq!(body.positions(), checkpoint.positions());
        assert_eq!(body.velocities(), checkpoint.velocities());
        assert_eq!(body.vertex_forces(), checkpoint.vertex_forces());
        assert_eq!(body.diagnostics(), checkpoint.diagnostics());
        assert_eq!(checkpoint.elasticity(), SolidElasticity::StVenantKirchhoff);
        assert!(body.prepared_h_squared.is_none());
        assert_eq!(body.model().elasticity(), LAW);
        let changed = body
            .model()
            .with_material(SolidMaterial {
                young_modulus_pa: 51_000.0,
                density_kg_m3: 930.0,
                ..body.material()
            })
            .unwrap();
        assert_eq!(changed.instantiate().elasticity(), LAW);
        body.reset_with_model(&changed).unwrap();
        assert_eq!(body.elasticity(), LAW);

        let tiny = SolidMaterial {
            young_modulus_pa: 6.3e-308,
            poisson_ratio: -0.25,
            ..SolidMaterial::default()
        };
        let points = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z];
        let tiny_model = SolidModel::new(points.to_vec(), vec![[0, 1, 2, 3]], &[0], tiny).unwrap();
        let mut tiny_body = tiny_model.instantiate();
        let error = tiny_body.set_elasticity(LAW).unwrap_err();
        assert!(error.contains("hydrostatic compliance"));
        assert_eq!(tiny_body.elasticity(), SolidElasticity::StVenantKirchhoff);
        assert_eq!(tiny_body.positions(), points);
        let other = SolidModel::new(
            points.to_vec(),
            vec![[0, 1, 2, 3]],
            &[0],
            SolidMaterial::default(),
        )
        .unwrap()
        .with_elasticity(LAW)
        .unwrap();
        assert_eq!(other.with_material(tiny).unwrap_err(), error);
    }
}

#[cfg(test)]
mod material_tests {
    use super::*;

    fn mesh(scale: f64) -> (Vec<Vec3>, Vec<[usize; 4]>) {
        (
            [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z, -Vec3::Z]
                .map(|point| point * scale)
                .to_vec(),
            vec![[0, 1, 2, 3], [2, 1, 0, 4]],
        )
    }

    #[test]
    fn material_variants_share_geometry_and_keep_exact_material_values() {
        let (rest, tetrahedra) = mesh(0.1);
        let pinned = [2, 0];
        let original = SolidMaterial {
            poisson_ratio: 0.0,
            radius_m: 0.0,
            ..SolidMaterial::default()
        };
        let model = SolidModel::new(rest.clone(), tetrahedra.clone(), &pinned, original).unwrap();
        let unchanged = model.with_material(original).unwrap();
        assert!(Arc::ptr_eq(&model.topology, &unchanged.topology));
        assert!(Arc::ptr_eq(&model.properties, &unchanged.properties));

        let signed_zero = SolidMaterial {
            poisson_ratio: -0.0,
            radius_m: -0.0,
            ..original
        };
        let variant = model.with_material(signed_zero).unwrap();
        assert!(Arc::ptr_eq(&model.topology, &variant.topology));
        assert_eq!(variant.material().bits(), signed_zero.bits());

        let changed = SolidMaterial {
            density_kg_m3: 740.0,
            young_modulus_pa: 13_500.0,
            poisson_ratio: -0.23,
            radius_m: 0.007,
        };
        let variant = model.with_material(changed).unwrap();
        let fresh = SolidModel::new(rest, tetrahedra, &pinned, changed).unwrap();
        assert!(Arc::ptr_eq(&model.topology, &variant.topology));
        assert!(!Arc::ptr_eq(&model.properties, &variant.properties));
        assert_eq!(variant.pinned_vertices(), pinned);
        assert_eq!(
            variant.properties.inverse_mass,
            fresh.properties.inverse_mass
        );
        assert_eq!(variant.properties.compliance, fresh.properties.compliance);
        assert_eq!(variant.material().bits(), changed.bits());
        assert_eq!(model.material().bits(), original.bits());
    }

    #[test]
    fn material_reset_preserves_geometry_and_restarts_against_new_compilation() {
        let (rest, tetrahedra) = mesh(0.1);
        let pinned = [0, 2, 1];
        let base = SolidModel::new(
            rest.clone(),
            tetrahedra.clone(),
            &pinned,
            SolidMaterial::default(),
        )
        .unwrap();
        let replacement = SolidMaterial {
            density_kg_m3: 730.0,
            young_modulus_pa: 16_000.0,
            poisson_ratio: 0.18,
            radius_m: 0.004,
        };
        let variant = base.with_material(replacement).unwrap();
        let fresh = SolidModel::new(rest.clone(), tetrahedra, &pinned, replacement).unwrap();
        let mut solid = base.instantiate();
        let forces = [Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, Vec3::Z, Vec3::Y * 0.01];
        let targets = [(0, Vec3::Y * 0.002)];
        let cfg = StepConfig {
            dt: 0.002,
            substeps: 2,
            iterations: 8,
            gravity: Vec3::ZERO,
            damping: 1.0,
        };
        solid.set_vertex_forces(&forces).unwrap();
        solid.step_with_targets(cfg, &[], &targets).unwrap();
        assert!(solid.prepared_h_squared.is_some());
        let original = solid.clone();
        assert!(solid.reset_with_model(&fresh).is_err());
        assert_eq!(solid.positions(), original.positions());
        assert_eq!(solid.velocities(), original.velocities());
        assert_eq!(solid.diagnostics(), original.diagnostics());
        assert_eq!(solid.anchors, original.anchors);
        assert_eq!(solid.vertex_forces(), original.vertex_forces());
        assert!(Arc::ptr_eq(&solid.properties, &original.properties));

        solid.reset_with_model(&variant).unwrap();
        let mut expected = fresh.instantiate();
        assert!(Arc::ptr_eq(&solid.topology, &original.topology));
        assert!(Arc::ptr_eq(&solid.model().properties, &variant.properties));
        assert!(solid.prepared_h_squared.is_none());
        assert_eq!(solid.positions(), rest);
        assert_eq!(solid.velocities(), expected.velocities());
        assert_eq!(solid.anchors, expected.anchors);
        assert_eq!(solid.diagnostics(), SolidDiagnostics::default());
        assert!(solid.vertex_forces().is_none());

        for world in [&mut solid, &mut expected] {
            world.set_vertex_forces(&forces).unwrap();
            world.step_with_targets(cfg, &[], &targets).unwrap();
        }
        assert_eq!(solid.positions(), expected.positions());
        assert_eq!(solid.velocities(), expected.velocities());
        assert_eq!(solid.diagnostics(), expected.diagnostics());
        solid.reset();
        assert_eq!(solid.material(), replacement);
        solid.reset_with_model(&base).unwrap();
        assert!(Arc::ptr_eq(&solid.properties, &original.properties));
        assert_eq!(original.material(), base.material());
        assert_eq!(original.anchors[0], Some(targets[0].1));
    }

    #[test]
    fn material_variants_report_the_same_extreme_failures_as_fresh_models() {
        let (rest, tetrahedra) = mesh(2.75);
        let base = SolidMaterial::default();
        let model = SolidModel::new(rest.clone(), tetrahedra.clone(), &[0], base).unwrap();
        let cases = [
            (
                SolidMaterial {
                    density_kg_m3: f64::MAX,
                    ..base
                },
                "every solid vertex needs a positive finite mass and inverse mass",
            ),
            (
                SolidMaterial {
                    young_modulus_pa: f64::MAX * 0.25,
                    ..base
                },
                "rest volume, shape gradient or elastic stiffness",
            ),
            (
                SolidMaterial {
                    poisson_ratio: 0.5,
                    ..base
                },
                "solid Poisson ratio must be strictly between",
            ),
        ];
        for (material, reason) in cases {
            let variant_error = model.with_material(material).unwrap_err();
            let fresh_error =
                SolidModel::new(rest.clone(), tetrahedra.clone(), &[0], material).unwrap_err();
            assert_eq!(variant_error, fresh_error);
            assert!(variant_error.contains(reason), "{variant_error}");
        }
        assert_eq!(model.material(), base);

        let (rest, tetrahedra) = mesh(0.1);
        let model = SolidModel::new(rest.clone(), tetrahedra.clone(), &[0], base).unwrap();
        let tiny_density = SolidMaterial {
            density_kg_m3: f64::from_bits(1),
            ..base
        };
        let variant_error = model.with_material(tiny_density).unwrap_err();
        let fresh_error = SolidModel::new(rest, tetrahedra, &[0], tiny_density).unwrap_err();
        assert_eq!(variant_error, fresh_error);
        assert!(variant_error.contains("nodal mass is outside the numerical range"));
    }
}

#[cfg(test)]
mod tests;
