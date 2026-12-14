//! Extensible, isotropic centerline rods with XPBD stretch and bend constraints.

use crate::geometry::{closest_segment_pair, closest_segment_point};
use crate::mesh::{MeshCollider, MeshHit};
use crate::nodal_forces::{NodalMotion, VertexForces};
use crate::{Collider, StepConfig, Vec3};

mod rolling;
pub use rolling::RodAxialRollingState;
use rolling::{AxialRolling, SpinJacobian, rolling_lambda, spin_projection};
mod torsion;
use torsion::ElasticTorsion;

/// SI material parameters for a rod with circular collision cross section.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RodMaterial {
    /// Axial rigidity `EA`, in newtons.
    pub axial_stiffness_n: f64,
    /// Flexural rigidity `EI`, in N·m². Zero disables bending.
    pub bending_stiffness_nm2: f64,
    pub radius_m: f64,
}

impl RodMaterial {
    fn validate(self) -> Result<(), String> {
        if !self.axial_stiffness_n.is_finite()
            || self.axial_stiffness_n <= 0.0
            || !self.bending_stiffness_nm2.is_finite()
            || self.bending_stiffness_nm2 < 0.0
            || !self.radius_m.is_finite()
            || self.radius_m < 0.0
        {
            return Err("rod requires positive EA and finite, nonnegative EI and radius".into());
        }
        Ok(())
    }
}

/// Strategy used to solve the same axial and bending constraints.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RodSolver {
    /// Sequential XPBD projections in alternating order.
    Local,
    /// Simultaneous elastic projection with a banded Schur solve.
    #[default]
    Banded,
}

/// Optional discrete self-contact settings for a rod's circular segments.
#[derive(Clone, Copy, Debug, Default)]
pub struct RodSelfContact {
    /// Coulomb friction coefficient for contacts within this rod.
    pub friction: f64,
}

/// Per-frame measurements. Force estimates describe the final physics substep.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RodDiagnostics {
    pub max_abs_stretch_strain: f64,
    pub max_bend_error_rad: f64,
    /// Largest overlap in the final configuration, including fully fixed pairs.
    pub max_penetration_m: f64,
    pub peak_tension_n: f64,
    pub peak_contact_force_n: f64,
    /// Number of active vertex/obstacle, segment/obstacle and self-contact pairs.
    pub active_contacts: usize,
    /// Elastic iterations that fell back to sequential projection.
    pub banded_fallbacks: usize,
}

/// Reaction estimate on a mesh in world coordinates, about its translation origin.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct MeshReaction {
    pub force_n: Vec3,
    pub torque_nm: Vec3,
}

#[derive(Clone, Debug)]
struct Stretch {
    length: f64,
    rest_direction: Vec3,
    compliance: f64,
    lambda: f64,
}

#[derive(Clone, Debug)]
struct Bend {
    angle: f64,
    axis: Vec3,
    compliance: f64,
    lambda: f64,
}

const STRAIGHT_ANGLE: f64 = 1e-12;

#[derive(Clone, Copy, Debug, Default)]
struct ElasticRow {
    first: usize,
    count: usize,
    gradients: [Vec3; 3],
    alpha: f64,
    rhs: f64,
}

// Interleave edge i and bend i. Their Jacobians cover at most 3 consecutive vertices,
// so rows more than 4 apart never overlap. Store the lower triangular band by lag.
const HALF_BAND: usize = 4;
type BandRow = [f64; HALF_BAND + 1];

#[derive(Clone, Copy, Debug, Default)]
struct SweptContact {
    normal: Vec3,
    lambda: f64,
}

#[derive(Clone, Copy, Debug)]
struct StaticSphere {
    center: Vec3,
    contact_radius: f64,
    friction: f64,
}

#[derive(Clone, Copy, Debug)]
struct Contact<const N: usize> {
    vertices: [usize; N],
    weights: [f64; N],
    normal: Vec3,
    gap: f64,
}

#[derive(Clone, Copy)]
struct ContactVelocity {
    friction: f64,
    stop_inward: bool,
    surface: Vec3,
}

impl ContactVelocity {
    fn hard(friction: f64) -> Self {
        Self {
            friction,
            stop_inward: true,
            surface: Vec3::ZERO,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct MeshContactState {
    triangle: usize,
    mesh_point: Vec3,
    normal: Vec3,
    lambda: f64,
}

impl MeshContactState {
    fn continues(self, hit: &MeshHit, normal: Vec3, radius: f64) -> bool {
        // A flat seam can switch the nearest triangle without ending contact.
        let nearby = (self.mesh_point - hit.mesh_point).length() <= 2.0 * radius;
        self.normal.dot(normal) > 0.95 && (self.triangle == hit.triangle || nearby)
    }

    fn continuing_lambda(self, hit: &MeshHit, normal: Vec3, radius: f64) -> f64 {
        if self.continues(hit, normal, radius) {
            self.lambda
        } else {
            0.0
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct MeshTangentState {
    first_vertex: usize,
    weights: [f64; 2],
    lambda: Vec3,
}

#[derive(Clone, Copy, Debug)]
struct SegmentBounds {
    segment: usize,
    min: Vec3,
    max: Vec3,
}

#[derive(Clone, Debug)]
struct SelfContactWorkspace {
    settings: RodSelfContact,
    rest_arclength: Vec<f64>,
    bounds: Vec<SegmentBounds>,
    pairs: Vec<[usize; 2]>,
    lambdas: Vec<([usize; 2], f64)>,
    next_lambdas: Vec<([usize; 2], f64)>,
}

impl SelfContactWorkspace {
    fn candidates(&mut self, positions: &[Vec3], radius: f64) {
        let margin = Vec3::new(radius, radius, radius);
        self.bounds.clear();
        self.bounds
            .extend(positions.windows(2).enumerate().map(|(segment, points)| {
                let a = points[0];
                let b = points[1];
                SegmentBounds {
                    segment,
                    min: Vec3::new(a.x.min(b.x), a.y.min(b.y), a.z.min(b.z)) - margin,
                    max: Vec3::new(a.x.max(b.x), a.y.max(b.y), a.z.max(b.z)) + margin,
                }
            }));
        // Use the largest world axis as the sweep axis to avoid a quadratic scan for
        // common straight rods parallel to Y or Z. Pair order stays topological.
        let extents = [self.extent(0), self.extent(1), self.extent(2)];
        let axis = (0..3)
            .max_by(|&a, &b| extents[a].total_cmp(&extents[b]))
            .unwrap();
        self.bounds
            .sort_unstable_by(|a, b| coordinate(a.min, axis).total_cmp(&coordinate(b.min, axis)));
        self.pairs.clear();
        for (index, a) in self.bounds.iter().enumerate() {
            for b in &self.bounds[index + 1..] {
                if coordinate(b.min, axis) > coordinate(a.max, axis) {
                    break;
                }
                let i = a.segment.min(b.segment);
                let j = a.segment.max(b.segment);
                if j - i <= 1 || self.rest_arclength[j] - self.rest_arclength[i + 1] < 2.0 * radius
                {
                    continue;
                }
                if overlaps(a.min, a.max, b.min, b.max) {
                    self.pairs.push([i, j]);
                }
            }
        }
        // A previously active constraint must be allowed to release its multiplier.
        self.pairs
            .extend(self.lambdas.iter().map(|&(pair, _)| pair));
        self.pairs.sort_unstable();
        self.pairs.dedup();
    }

    fn extent(&self, axis: usize) -> f64 {
        let max = self
            .bounds
            .iter()
            .map(|bounds| coordinate(bounds.max, axis))
            .fold(f64::NEG_INFINITY, f64::max);
        let min = self
            .bounds
            .iter()
            .map(|bounds| coordinate(bounds.min, axis))
            .fold(f64::INFINITY, f64::min);
        max - min
    }
}

/// An isotropic centerline rod with optional inertial axial rotation and self-contact.
///
/// Sphere sweeps guard exterior-to-exterior vertex crossings. Segment interiors,
/// triangle meshes and self-contact use discrete end-of-substep geometry.
#[derive(Clone, Debug)]
pub struct Rod {
    material: RodMaterial,
    solver: RodSolver,
    rest_positions: Vec<Vec3>,
    inv_mass: Vec<f64>,
    stretch: Vec<Stretch>,
    bend: Vec<Bend>,
    max_compliance: f64,
    anchors: Vec<Option<Vec3>>,
    positions: Vec<Vec3>,
    velocities: Vec<Vec3>,
    pub(crate) held_forces: VertexForces,
    previous: Vec<Vec3>,
    backup_positions: Vec<Vec3>,
    backup_velocities: Vec<Vec3>,
    contact_lambdas: Vec<f64>,
    swept_contacts: Vec<SweptContact>,
    static_spheres: Vec<StaticSphere>,
    segment_lambdas: Vec<f64>,
    mesh_lambdas: Vec<MeshContactState>,
    mesh_position_friction: bool,
    mesh_tangents: Vec<MeshTangentState>,
    axial_rolling: Option<Box<AxialRolling>>,
    elastic_torsion: Option<Box<ElasticTorsion>>,
    mesh_contacts_seen: Vec<bool>,
    mesh_reactions: Vec<MeshReaction>,
    pending_mesh_reactions: Vec<MeshReaction>,
    pending_mesh_vertex_forces: Vec<Vec3>,
    self_contact: Option<Box<SelfContactWorkspace>>,
    contact_forces: Vec<Vec3>,
    pending_forces: Vec<Vec3>,
    axial_forces: Vec<f64>,
    elastic_rows: Vec<ElasticRow>,
    band_factor: Vec<BandRow>,
    increments: Vec<f64>,
}

impl Rod {
    /// Construct an initially unanchored rod from nodal positions (m) and masses (kg).
    pub fn new(
        rest_positions: Vec<Vec3>,
        masses_kg: Vec<f64>,
        material: RodMaterial,
    ) -> Result<Self, String> {
        let count = rest_positions.len();
        if count < 2 || masses_kg.len() != count {
            return Err("a rod requires at least two positions and one mass per position".into());
        }
        material.validate()?;
        if rest_positions.iter().any(|p| !p.is_finite()) {
            return Err("rod rest positions must be finite".into());
        }
        if masses_kg
            .iter()
            .any(|m| !m.is_finite() || *m <= 0.0 || !m.recip().is_finite())
        {
            return Err("rod masses and their reciprocals must be finite and positive".into());
        }
        let inv_mass = masses_kg.into_iter().map(f64::recip).collect();
        Self::from_validated_rest(rest_positions, inv_mass, material)
    }

    fn from_validated_rest(
        rest_positions: Vec<Vec3>,
        inv_mass: Vec<f64>,
        material: RodMaterial,
    ) -> Result<Self, String> {
        let count = rest_positions.len();
        let mut stretch = Vec::with_capacity(count - 1);
        for edge in rest_positions.windows(2) {
            let delta = edge[1] - edge[0];
            let length = delta.length();
            if !length.is_finite() || length <= 0.0 {
                return Err("rod rest edges must have finite positive lengths".into());
            }
            stretch.push(Stretch {
                length,
                rest_direction: delta / length,
                compliance: length / material.axial_stiffness_n,
                lambda: 0.0,
            });
        }
        let bend: Vec<_> = if material.bending_stiffness_nm2 == 0.0 {
            Vec::new()
        } else {
            stretch
                .windows(2)
                .map(|edges| {
                    let a = &edges[0];
                    let b = &edges[1];
                    let angle = turn_angle(a.rest_direction, b.rest_direction);
                    Bend {
                        angle: if angle > STRAIGHT_ANGLE { angle } else { 0.0 },
                        axis: perpendicular(a.rest_direction),
                        compliance: (0.5 * a.length + 0.5 * b.length)
                            / material.bending_stiffness_nm2,
                        lambda: 0.0,
                    }
                })
                .collect()
        };
        let max_compliance = stretch
            .iter()
            .map(|c| c.compliance)
            .chain(bend.iter().map(|c| c.compliance))
            .fold(0.0, f64::max);
        if !max_compliance.is_finite() {
            return Err("rod compliance is not representable at the given scale".into());
        }
        let constraint_count = stretch.len() + bend.len();
        Ok(Self {
            material,
            solver: RodSolver::default(),
            positions: rest_positions.clone(),
            rest_positions,
            inv_mass,
            stretch,
            bend,
            max_compliance,
            anchors: vec![None; count],
            velocities: vec![Vec3::ZERO; count],
            held_forces: VertexForces::default(),
            previous: vec![Vec3::ZERO; count],
            backup_positions: vec![Vec3::ZERO; count],
            backup_velocities: vec![Vec3::ZERO; count],
            contact_lambdas: Vec::new(),
            swept_contacts: Vec::new(),
            static_spheres: Vec::new(),
            segment_lambdas: Vec::new(),
            mesh_lambdas: Vec::new(),
            mesh_position_friction: false,
            mesh_tangents: Vec::new(),
            axial_rolling: None,
            elastic_torsion: None,
            mesh_contacts_seen: Vec::new(),
            mesh_reactions: Vec::new(),
            pending_mesh_reactions: Vec::new(),
            pending_mesh_vertex_forces: Vec::new(),
            self_contact: None,
            contact_forces: vec![Vec3::ZERO; count],
            pending_forces: vec![Vec3::ZERO; count],
            axial_forces: vec![0.0; count - 1],
            elastic_rows: vec![ElasticRow::default(); constraint_count],
            band_factor: vec![[0.0; HALF_BAND + 1]; constraint_count],
            increments: vec![0.0; constraint_count],
        })
    }

    /// Sample a straight rod. Boundary nodes carry half a segment's mass.
    pub fn straight(
        start: Vec3,
        end: Vec3,
        nodes: usize,
        linear_density_kg_per_m: f64,
        material: RodMaterial,
    ) -> Result<Self, String> {
        if nodes < 2 || !linear_density_kg_per_m.is_finite() || linear_density_kg_per_m <= 0.0 {
            return Err(
                "a straight rod requires at least two nodes and positive linear density".into(),
            );
        }
        let delta = end - start;
        let segments = (nodes - 1) as f64;
        let node_mass = delta.length() / segments * linear_density_kg_per_m;
        if !node_mass.is_finite() || node_mass <= 0.0 {
            return Err("rod endpoints and density must yield finite positive segment mass".into());
        }
        let mut positions: Vec<_> = (0..nodes)
            .map(|i| start + delta * (i as f64 / segments))
            .collect();
        positions[nodes - 1] = end;
        let mut masses = vec![node_mass; nodes];
        masses[0] *= 0.5;
        masses[nodes - 1] *= 0.5;
        Self::new(positions, masses, material)
    }

    pub fn positions(&self) -> &[Vec3] {
        &self.positions
    }

    pub fn velocities(&self) -> &[Vec3] {
        &self.velocities
    }

    /// Set held external forces in newtons, in vertex order and world XYZ axes.
    /// An empty slice clears the forces. Anchored vertices keep their targets.
    pub fn set_vertex_forces(&mut self, forces: &[Vec3]) -> Result<(), String> {
        self.held_forces.set(forces, self.positions.len())
    }

    /// Current held external forces, or `None` when every force is zero.
    pub fn vertex_forces(&self) -> Option<&[Vec3]> {
        self.held_forces.values()
    }

    pub fn material(&self) -> RodMaterial {
        self.material
    }

    pub fn set_solver(&mut self, solver: RodSolver) {
        self.solver = solver;
    }

    /// Solve triangle mesh friction during positional projection. Off by default.
    /// The Coulomb bound uses the discrete normal multiplier from the same
    /// substep. Analytic obstacle and self-contact friction are unaffected.
    pub fn set_mesh_position_friction(&mut self, enabled: bool) {
        self.mesh_position_friction = enabled;
    }

    /// Enable discrete self-contact, or disable it with `None`.
    /// Shared vertices and segment pairs closer than one diameter along the rest
    /// centerline are excluded from self-contact.
    pub fn set_self_contact(&mut self, settings: Option<RodSelfContact>) -> Result<(), String> {
        let Some(settings) = settings else {
            self.self_contact = None;
            return Ok(());
        };
        if !settings.friction.is_finite() || settings.friction < 0.0 {
            return Err("self-contact friction must be finite and nonnegative".into());
        }
        if !(2.0 * self.material.radius_m).is_finite() {
            return Err("rod diameter is too large for self-contact".into());
        }
        if let Some(workspace) = &mut self.self_contact {
            workspace.settings = settings;
            return Ok(());
        }
        let mut rest_arclength = Vec::with_capacity(self.positions.len());
        let mut distance = 0.0;
        rest_arclength.push(distance);
        for edge in &self.stretch {
            distance += edge.length;
            if !distance.is_finite() {
                return Err("rod rest arclength is too large for self-contact".into());
            }
            rest_arclength.push(distance);
        }
        self.self_contact = Some(Box::new(SelfContactWorkspace {
            settings,
            rest_arclength,
            bounds: Vec::new(),
            pairs: Vec::new(),
            lambdas: Vec::new(),
            next_lambdas: Vec::new(),
        }));
        Ok(())
    }

    /// Signed axial-force estimate per edge, positive in tension, in N.
    pub fn axial_forces(&self) -> &[f64] {
        &self.axial_forces
    }

    /// Normal and friction force estimates accumulated per vertex, in N.
    /// Internal self-contact contributes equal and opposite forces where enabled.
    pub fn contact_forces(&self) -> &[Vec3] {
        &self.contact_forces
    }

    /// Per-mesh obstacle reactions from the final substep, in last successful mesh order.
    /// Dynamic-vertex contributions use measured corrections and velocity impulses;
    /// anchored-vertex contributions are estimated from the constraint weights.
    pub fn mesh_reactions(&self) -> &[MeshReaction] {
        &self.mesh_reactions
    }

    /// Move an anchored vertex to `target` over the next `step`, or release it with `None`.
    pub fn set_anchor(&mut self, node: usize, target: Option<Vec3>) -> Result<(), String> {
        if target.is_some_and(|position| !position.is_finite()) {
            return Err("anchor target must be finite".into());
        }
        *self
            .anchors
            .get_mut(node)
            .ok_or("rod anchor index out of range")? = target;
        Ok(())
    }

    /// Update the velocity of a free vertex, for controlled initial states or impulses.
    pub fn set_velocity(&mut self, node: usize, velocity: Vec3) -> Result<(), String> {
        if !velocity.is_finite() {
            return Err("rod velocity must be finite".into());
        }
        let anchor = self
            .anchors
            .get(node)
            .ok_or("rod velocity index out of range")?;
        if anchor.is_some() {
            return Err("anchored vertices are controlled by their targets".into());
        }
        self.velocities[node] = velocity;
        Ok(())
    }

    /// Restore the rest shape and clear velocities and held loads, keeping anchor targets.
    pub fn reset(&mut self) {
        self.positions.copy_from_slice(&self.rest_positions);
        for (p, target) in self.positions.iter_mut().zip(&self.anchors) {
            if let Some(target) = target {
                *p = *target;
            }
        }
        self.velocities.fill(Vec3::ZERO);
        self.held_forces.clear();
        if let Some(rolling) = &mut self.axial_rolling {
            rolling.states.fill(RodAxialRollingState::default());
            rolling.clear_torques();
            if let Some(torsion) = &mut self.elastic_torsion {
                torsion.reset(&self.positions, &rolling.states);
            }
        }
        self.contact_forces.fill(Vec3::ZERO);
        self.axial_forces.fill(0.0);
        self.mesh_reactions.fill(MeshReaction::default());
    }

    /// Replace the material and restore the rest shape, including the targets
    /// of currently anchored nodes. Preserve nodal masses and solver settings.
    /// A material incompatible with the geometry or settings leaves the rod unchanged.
    pub fn reset_with_material(&mut self, material: RodMaterial) -> Result<(), String> {
        *self = self.rebuild_with_material(material)?;
        Ok(())
    }

    pub(crate) fn rebuild_with_material(&self, material: RodMaterial) -> Result<Self, String> {
        material.validate()?;
        // The inverse masses are already validated. Reusing their exact bits
        // matches a fresh rod without reconstructing and inverting the masses.
        let mut rod = Self::from_validated_rest(
            self.rest_positions.clone(),
            self.inv_mass.clone(),
            material,
        )?;
        rod.solver = self.solver;
        rod.mesh_position_friction = self.mesh_position_friction;
        for ((target, original), &rest) in rod
            .anchors
            .iter_mut()
            .zip(&self.anchors)
            .zip(&self.rest_positions)
        {
            *target = original.map(|_| rest);
        }
        if let Some(workspace) = &self.self_contact {
            rod.set_self_contact(Some(workspace.settings))?;
        }
        if let Some(rolling) = &self.axial_rolling {
            rod.enable_axial_rolling(rolling.inertia_factor)?;
        }
        if let Some(torsion) = &self.elastic_torsion {
            rod.enable_elastic_torsion(torsion.rigidity_nm2)?;
            rod.set_elastic_torsion_midpoint(self.uses_torsion_midpoint())?;
        }
        rod.mesh_reactions
            .resize(self.mesh_reactions.len(), MeshReaction::default());
        Ok(rod)
    }

    /// Rewind an internal trial clone to the same source rod before solving again.
    /// `step_with_meshes` rebuilds contact and elastic work arrays. Bend axes
    /// carry history across steps and need to follow the restored positions.
    pub(crate) fn restart_coupling_trial(&mut self, source: &Self) {
        self.positions.copy_from_slice(&source.positions);
        self.velocities.copy_from_slice(&source.velocities);
        self.bend.clone_from_slice(&source.bend);
        if let (Some(rolling), Some(initial)) = (&mut self.axial_rolling, &source.axial_rolling) {
            rolling.states.copy_from_slice(&initial.states);
        }
        if let (Some(torsion), Some(initial)) = (&mut self.elastic_torsion, &source.elastic_torsion)
        {
            torsion.restart_trial(initial);
        }
    }

    /// Advance a frame. On numerical error, positions, velocities and observations are retained.
    pub fn step(
        &mut self,
        config: StepConfig,
        colliders: &[Collider],
    ) -> Result<RodDiagnostics, String> {
        self.step_with_meshes(config, colliders, &[])
    }

    /// Advance a frame with two-sided triangle surfaces in addition to analytic colliders.
    /// Mesh poses stay fixed during a step. Prescribed mesh velocity is used at the
    /// contact witness in the configured friction response and in hard normal velocity
    /// response. Mesh queries do not determine containment.
    pub fn step_with_meshes(
        &mut self,
        config: StepConfig,
        colliders: &[Collider],
        meshes: &[MeshCollider],
    ) -> Result<RodDiagnostics, String> {
        config.validate()?;
        let h = config.dt / config.substeps as f64;
        let inv_h2 = (h * h).recip();
        if !inv_h2.is_finite() || inv_h2 <= 0.0 || !(self.max_compliance * inv_h2).is_finite() {
            return Err("rod substep and compliance produce an unrepresentable scaling".into());
        }
        if meshes
            .iter()
            .any(|mesh| !(mesh.normal_compliance() * inv_h2).is_finite())
        {
            return Err("rod mesh normal compliance is too large for the given substep".into());
        }
        // The midpoint drift uses half of the external angular impulse. Its
        // other half is added before the terminal velocity contact pass.
        let torque_duration = if self.uses_torsion_midpoint() {
            h * 0.5
        } else {
            h
        };
        if let Some(rolling) = &mut self.axial_rolling {
            rolling.prepare_torque_kicks(torque_duration)?;
        }
        if let Some(torsion) = &mut self.elastic_torsion {
            torsion.save_step(inv_h2)?;
        }
        let contact_slots = self
            .positions
            .len()
            .checked_mul(colliders.len())
            .ok_or("rod contact workspace size overflow")?;
        self.static_spheres.clear();
        for collider in colliders {
            if let Some((center, radius)) = collider.sphere_data() {
                let contact_radius = radius + self.material.radius_m;
                if !contact_radius.is_finite() {
                    return Err("rod and sphere combined radius is not finite".into());
                }
                self.static_spheres.push(StaticSphere {
                    center,
                    contact_radius,
                    friction: collider.friction(),
                });
            }
        }
        let segment_contact_slots = self
            .stretch
            .len()
            .checked_mul(self.static_spheres.len())
            .ok_or("rod segment contact workspace size overflow")?;
        let mesh_contact_slots = self
            .positions
            .len()
            .checked_add(self.stretch.len())
            .and_then(|primitives| primitives.checked_mul(meshes.len()))
            .ok_or("rod mesh contact workspace size overflow")?;
        self.contact_lambdas.resize(contact_slots, 0.0);
        self.swept_contacts
            .resize(contact_slots, SweptContact::default());
        self.segment_lambdas.resize(segment_contact_slots, 0.0);
        self.mesh_lambdas
            .resize(mesh_contact_slots, MeshContactState::default());
        let tangential_slots = if self.mesh_position_friction || self.axial_rolling.is_some() {
            mesh_contact_slots
        } else {
            0
        };
        self.mesh_tangents
            .resize(tangential_slots, MeshTangentState::default());
        if let Some(rolling) = &mut self.axial_rolling {
            rolling.mesh_jacobians.resize(tangential_slots, [None; 2]);
            rolling.saved_states.copy_from_slice(&rolling.states);
        }
        self.mesh_contacts_seen.resize(mesh_contact_slots, false);
        self.pending_mesh_reactions
            .resize(meshes.len(), MeshReaction::default());
        self.pending_mesh_vertex_forces
            .resize(meshes.len() * self.positions.len(), Vec3::ZERO);
        self.backup_positions.copy_from_slice(&self.positions);
        self.backup_velocities.copy_from_slice(&self.velocities);
        match self.advance(config, colliders, meshes, h, inv_h2) {
            Ok(stats) => {
                std::mem::swap(&mut self.contact_forces, &mut self.pending_forces);
                std::mem::swap(&mut self.mesh_reactions, &mut self.pending_mesh_reactions);
                for (force, edge) in self.axial_forces.iter_mut().zip(&self.stretch) {
                    *force = -edge.lambda * inv_h2;
                }
                Ok(stats)
            }
            Err(err) => {
                self.positions.copy_from_slice(&self.backup_positions);
                self.velocities.copy_from_slice(&self.backup_velocities);
                if let Some(rolling) = &mut self.axial_rolling {
                    rolling.states.copy_from_slice(&rolling.saved_states);
                }
                if let Some(torsion) = &mut self.elastic_torsion {
                    torsion.restore_step();
                }
                Err(err)
            }
        }
    }

    fn advance(
        &mut self,
        config: StepConfig,
        colliders: &[Collider],
        meshes: &[MeshCollider],
        h: f64,
        inv_h2: f64,
    ) -> Result<RodDiagnostics, String> {
        let damping = (-config.damping * h).exp();
        let gravity_step = config.gravity * h;
        let torsion_midpoint = self.uses_torsion_midpoint();
        let mut active_contacts = 0;
        let mut banded_fallbacks = 0;
        for substep in 0..config.substeps {
            self.previous.copy_from_slice(&self.positions);
            if let Some(rolling) = &mut self.axial_rolling {
                rolling.begin_substep(h, damping);
            }
            if let Some(torsion) = &mut self.elastic_torsion {
                torsion.begin_substep();
            }
            NodalMotion {
                positions: &mut self.positions,
                velocities: &mut self.velocities,
                anchors: &self.anchors,
                inverse_mass: &self.inv_mass,
            }
            .predict(
                &self.held_forces,
                gravity_step,
                damping,
                h,
                config.substeps - substep,
            );
            for c in &mut self.stretch {
                c.lambda = 0.0;
            }
            self.prepare_bends(config.gravity);
            self.contact_lambdas.fill(0.0);
            self.swept_contacts.fill(SweptContact::default());
            self.segment_lambdas.fill(0.0);
            self.mesh_lambdas.fill(MeshContactState::default());
            self.mesh_tangents.fill(MeshTangentState::default());
            self.mesh_contacts_seen.fill(false);
            self.pending_mesh_reactions.fill(MeshReaction::default());
            self.pending_mesh_vertex_forces.fill(Vec3::ZERO);
            if let Some(workspace) = &mut self.self_contact {
                workspace.lambdas.clear();
                workspace.pairs.clear();
            }
            for iteration in 0..config.iterations {
                match self.solver {
                    RodSolver::Local => {
                        self.solve_local(inv_h2, config.gravity, iteration % 2 == 1)
                    }
                    RodSolver::Banded => {
                        if !self.solve_banded(inv_h2, config.gravity) {
                            banded_fallbacks += 1;
                            self.solve_local(inv_h2, config.gravity, iteration % 2 == 1);
                        }
                    }
                }
                self.project_elastic_torsion(inv_h2)?;
                self.project_contacts(colliders);
                self.project_segment_spheres();
                self.project_self_contact();
                self.project_meshes(meshes, h, inv_h2);
            }
            if let Some(rolling) = &mut self.axial_rolling {
                rolling.finish_positions(h);
                if let Some(torsion) = &mut self.elastic_torsion {
                    torsion.finish_substep(&self.positions, &rolling.states)?;
                    torsion.finish_spin_velocities(rolling, h);
                }
                if torsion_midpoint {
                    rolling.finish_midpoint_torque_kick();
                }
            }
            active_contacts = self.update_velocity_and_contact_forces(colliders, h, inv_h2);
            active_contacts += self.update_segment_contact_forces(h, inv_h2);
            active_contacts += self.update_self_contact_forces(h, inv_h2);
            active_contacts += self.update_mesh_contact_forces(meshes, h, inv_h2);
            if self
                .positions
                .iter()
                .chain(&self.velocities)
                .chain(&self.pending_forces)
                .any(|v| !v.is_finite())
            {
                return Err("nonfinite rod state during step".into());
            }
            if self
                .axial_rolling
                .as_ref()
                .is_some_and(|rolling| !rolling.finite_states())
            {
                return Err("nonfinite rod axial rolling state during step".into());
            }
            if self
                .pending_mesh_reactions
                .iter()
                .any(|reaction| !reaction.force_n.is_finite() || !reaction.torque_nm.is_finite())
            {
                return Err("nonfinite rod mesh reaction during step".into());
            }
        }
        self.diagnostics(colliders, meshes, inv_h2, active_contacts, banded_fallbacks)
    }

    fn weight(&self, node: usize) -> f64 {
        if self.anchors[node].is_some() {
            0.0
        } else {
            self.inv_mass[node]
        }
    }

    fn prepare_bends(&mut self, gravity: Vec3) {
        for (i, bend) in self.bend.iter_mut().enumerate() {
            bend.lambda = 0.0;
            if bend.angle > 0.0 {
                continue;
            }
            let left = self.positions[i + 1] - self.positions[i];
            let right = self.positions[i + 2] - self.positions[i + 1];
            let (Some(a), Some(b)) = (left.normalized(), right.normalized()) else {
                bend.axis = Vec3::Z;
                continue;
            };
            let axis = a.cross(b);
            bend.axis = if axis.length_squared() > STRAIGHT_ANGLE * STRAIGHT_ANGLE {
                axis / axis.length()
            } else {
                a.cross(gravity)
                    .normalized()
                    .unwrap_or_else(|| perpendicular(a))
            };
        }
    }

    fn stretch_row(&self, i: usize, inv_h2: f64) -> ElasticRow {
        let delta = self.positions[i + 1] - self.positions[i];
        let length = delta.length();
        let edge = &self.stretch[i];
        let direction = if length > 0.0 {
            delta / length
        } else {
            edge.rest_direction
        };
        let alpha = edge.compliance * inv_h2;
        ElasticRow {
            first: i,
            count: 2,
            gradients: [-direction, direction, Vec3::ZERO],
            alpha,
            rhs: edge.length - length - alpha * edge.lambda,
        }
    }

    fn bend_row(&self, i: usize, inv_h2: f64, gravity: Vec3) -> ElasticRow {
        let left = self.positions[i + 1] - self.positions[i];
        let right = self.positions[i + 2] - self.positions[i + 1];
        let (l0, l1) = (left.length(), right.length());
        let bend = &self.bend[i];
        let alpha = bend.compliance * inv_h2;
        if l0 <= 0.0 || l1 <= 0.0 {
            return ElasticRow {
                first: i,
                alpha,
                rhs: -alpha * bend.lambda,
                ..ElasticRow::default()
            };
        }
        let (a, b) = (left / l0, right / l1);
        let cross = a.cross(b);
        let sine = cross.length();
        let angle = sine.atan2(a.dot(b));
        // At collinearity prefer a bend axis in the gravity-loaded plane. In zero gravity
        // a deterministic transverse axis is sufficient to select a limiting derivative.
        let axis = if sine > STRAIGHT_ANGLE {
            cross / sine
        } else if bend.angle == 0.0 {
            (bend.axis - a * bend.axis.dot(a))
                .normalized()
                .unwrap_or_else(|| perpendicular(a))
        } else {
            a.cross(gravity)
                .normalized()
                .unwrap_or_else(|| perpendicular(a))
        };
        // For zero rest angle the squared energy permits either sign. Keep a shared sign
        // convention through the substep so coupled Newton iterations can cross straight
        // without introducing an artificial cusp into the linearized constraint.
        let sign = if bend.angle == 0.0 && axis.dot(bend.axis) < 0.0 {
            -1.0
        } else {
            1.0
        };
        let axis = axis * sign;
        let gradient_left = a.cross(axis) / l0;
        let gradient_right = axis.cross(b) / l1;
        ElasticRow {
            first: i,
            count: 3,
            gradients: [
                -gradient_left,
                gradient_left - gradient_right,
                gradient_right,
            ],
            alpha,
            rhs: bend.angle - angle * sign - alpha * bend.lambda,
        }
    }

    fn apply_elastic_change(&mut self, row: ElasticRow, change: f64, bend: bool) {
        if bend {
            self.bend[row.first].lambda += change;
        } else {
            self.stretch[row.first].lambda += change;
        }
        for offset in 0..row.count {
            let vertex = row.first + offset;
            let weight = self.weight(vertex);
            if weight > 0.0 {
                self.positions[vertex] += row.gradients[offset] * (weight * change);
            }
        }
    }

    fn row_inner(&self, a: ElasticRow, b: ElasticRow) -> f64 {
        let first = a.first.max(b.first);
        let end = (a.first + a.count).min(b.first + b.count);
        let mut dot = 0.0;
        for vertex in first..end {
            let weight = self.weight(vertex);
            if weight > 0.0 {
                dot += weight * a.gradients[vertex - a.first].dot(b.gradients[vertex - b.first]);
            }
        }
        dot
    }

    fn solve_local(&mut self, inv_h2: f64, gravity: Vec3, reverse: bool) {
        for bend in [false, true] {
            let count = if bend {
                self.bend.len()
            } else {
                self.stretch.len()
            };
            for index in 0..count {
                let i = if reverse { count - 1 - index } else { index };
                let row = if bend {
                    self.bend_row(i, inv_h2, gravity)
                } else {
                    self.stretch_row(i, inv_h2)
                };
                let diagonal = self.row_inner(row, row) + row.alpha;
                if diagonal > 0.0 {
                    self.apply_elastic_change(row, row.rhs / diagonal, bend);
                }
            }
        }
    }

    fn solve_banded(&mut self, inv_h2: f64, gravity: Vec3) -> bool {
        let interleaved = !self.bend.is_empty();
        let count = self.elastic_rows.len();
        for i in 0..count {
            self.elastic_rows[i] = if !interleaved {
                self.stretch_row(i, inv_h2)
            } else if i % 2 == 0 {
                self.stretch_row(i / 2, inv_h2)
            } else {
                self.bend_row(i / 2, inv_h2, gravity)
            };
        }

        // Solve (J M^-1 J^T + diag(α / h²)) Δλ = -(C + diag(α / h²) λ).
        // Cholesky fill stays within the fixed band, giving linear time and memory.
        for i in 0..count {
            let first = i.saturating_sub(HALF_BAND);
            let row = self.elastic_rows[i];
            for j in first..=i {
                let mut value = self.row_inner(row, self.elastic_rows[j]);
                for k in first..j {
                    value -= self.band_factor[i][i - k] * self.band_factor[j][j - k];
                }
                self.band_factor[i][i - j] = if i == j {
                    value += row.alpha;
                    if !value.is_finite() || value <= 0.0 {
                        return false;
                    }
                    value.sqrt()
                } else {
                    value / self.band_factor[j][0]
                };
            }
        }
        for i in 0..count {
            let mut value = self.elastic_rows[i].rhs;
            for j in i.saturating_sub(HALF_BAND)..i {
                value -= self.band_factor[i][i - j] * self.increments[j];
            }
            self.increments[i] = value / self.band_factor[i][0];
        }
        for i in (0..count).rev() {
            let mut value = self.increments[i];
            for j in (i + 1)..(i + HALF_BAND + 1).min(count) {
                value -= self.band_factor[j][j - i] * self.increments[j];
            }
            self.increments[i] = value / self.band_factor[i][0];
            if !self.increments[i].is_finite() {
                return false;
            }
        }
        for i in 0..count {
            self.apply_elastic_change(
                self.elastic_rows[i],
                self.increments[i],
                interleaved && i % 2 == 1,
            );
        }
        true
    }

    fn project_contacts(&mut self, colliders: &[Collider]) {
        if colliders.is_empty() {
            return;
        }
        for i in 0..self.positions.len() {
            let mass_weight = self.weight(i);
            if mass_weight == 0.0 {
                continue;
            }
            for (j, collider) in colliders.iter().enumerate() {
                let slot = i * colliders.len() + j;
                if let Some((hit, normal)) = collider.sphere_sweep(
                    self.previous[i],
                    self.positions[i],
                    self.material.radius_m,
                ) {
                    // Slide remaining motion along the tangent plane at the entry point.
                    let correction = (hit - self.positions[i]).dot(normal).max(0.0);
                    self.positions[i] += normal * correction;
                    let lambda = correction / mass_weight;
                    if lambda > self.swept_contacts[slot].lambda {
                        // Rechecking solver corrections must not count the same crossing twice.
                        self.swept_contacts[slot] = SweptContact { normal, lambda };
                    }
                }
                let (distance, normal) = collider.signed_distance_and_normal(self.positions[i]);
                let gap = distance - self.material.radius_m;
                let lambda = &mut self.contact_lambdas[slot];
                let next = (*lambda - gap / mass_weight).max(0.0);
                self.positions[i] += normal * (mass_weight * (next - *lambda));
                *lambda = next;
            }
        }
    }

    fn sphere_constraint(&self, segment: usize, sphere: StaticSphere) -> Option<Contact<2>> {
        let vertices = [segment, segment + 1];
        let [a, b] = vertices.map(|node| self.positions[node]);
        let (closest, t) = closest_segment_point(a, b, sphere.center);
        if t <= 1e-12 || t >= 1.0 - 1e-12 {
            // Vertex projections already cover the two spherical end caps.
            return None;
        }
        let separation = closest - sphere.center;
        let distance = separation.length();
        let normal = if distance > 1e-12 * sphere.contact_radius {
            separation / distance
        } else {
            let tangent = (b - a)
                .normalized()
                .unwrap_or(self.stretch[segment].rest_direction);
            let previous = interpolate(self.previous[segment], self.previous[segment + 1], t);
            transverse_normal(tangent, previous - sphere.center)
        };
        Some(Contact {
            vertices,
            weights: [1.0 - t, t],
            normal,
            gap: distance - sphere.contact_radius,
        })
    }

    fn self_constraint(&self, [a, b]: [usize; 2]) -> Contact<4> {
        let vertices = [a, a + 1, b, b + 1];
        let [a0, a1, b0, b1] = vertices.map(|node| self.positions[node]);
        let (s, t) = closest_segment_pair(a0, a1, b0, b1);
        let separation = interpolate(a0, a1, s) - interpolate(b0, b1, t);
        let distance = separation.length();
        let diameter = 2.0 * self.material.radius_m;
        let normal = if distance > 1e-12 * diameter {
            separation / distance
        } else {
            let u = (a1 - a0)
                .normalized()
                .unwrap_or(self.stretch[a].rest_direction);
            let v = (b1 - b0)
                .normalized()
                .unwrap_or(self.stretch[b].rest_direction);
            let previous = interpolate(self.previous[a], self.previous[a + 1], s)
                - interpolate(self.previous[b], self.previous[b + 1], t);
            let cross = u.cross(v);
            if cross.length_squared() > 1e-24 {
                let unit = cross / cross.length();
                if unit.dot(previous) < 0.0 {
                    -unit
                } else {
                    unit
                }
            } else {
                transverse_normal(u, previous)
            }
        };
        Contact {
            vertices,
            weights: [1.0 - s, s, -(1.0 - t), -t],
            normal,
            gap: distance - diameter,
        }
    }

    fn contact_weight<const N: usize>(&self, contact: Contact<N>) -> f64 {
        contact
            .vertices
            .into_iter()
            .zip(contact.weights)
            .map(|(vertex, barycentric)| self.weight(vertex) * barycentric * barycentric)
            .sum()
    }

    fn project_weighted_contact<const N: usize>(
        &mut self,
        contact: Contact<N>,
        lambda: f64,
        alpha: f64,
    ) -> f64 {
        let weight = self.contact_weight(contact);
        if weight == 0.0 {
            return 0.0;
        }
        let increment = if alpha == 0.0 {
            -contact.gap / weight
        } else {
            -(contact.gap + alpha * lambda) / (weight + alpha)
        };
        let next = (lambda + increment).max(0.0);
        let change = next - lambda;
        if change == 0.0 {
            return next;
        }
        for (vertex, barycentric) in contact.vertices.into_iter().zip(contact.weights) {
            let scale = self.weight(vertex) * barycentric * change;
            self.positions[vertex] += contact.normal * scale;
        }
        next
    }

    fn project_segment_spheres(&mut self) {
        for s in 0..self.static_spheres.len() {
            let sphere = self.static_spheres[s];
            for segment in 0..self.stretch.len() {
                let slot = s * self.stretch.len() + segment;
                self.segment_lambdas[slot] =
                    if let Some(contact) = self.sphere_constraint(segment, sphere) {
                        self.project_weighted_contact(contact, self.segment_lambdas[slot], 0.0)
                    } else {
                        0.0
                    };
            }
        }
    }

    fn project_self_contact(&mut self) {
        if self.material.radius_m == 0.0 {
            return;
        }
        let Some(mut workspace) = self.self_contact.take() else {
            return;
        };
        workspace.candidates(&self.positions, self.material.radius_m);
        workspace.next_lambdas.clear();
        for &pair in &workspace.pairs {
            let contact = self.self_constraint(pair);
            let lambda = workspace
                .lambdas
                .binary_search_by_key(&pair, |item| item.0)
                .map(|index| workspace.lambdas[index].1)
                .unwrap_or(0.0);
            let next = self.project_weighted_contact(contact, lambda, 0.0);
            if next > 0.0 {
                workspace.next_lambdas.push((pair, next));
            }
        }
        std::mem::swap(&mut workspace.lambdas, &mut workspace.next_lambdas);
        self.self_contact = Some(workspace);
    }

    fn mesh_vertex_constraint(
        &self,
        mesh: &MeshCollider,
        vertex: usize,
    ) -> Option<(MeshHit, Contact<1>)> {
        let hit = mesh.nearest_point(self.positions[vertex], self.material.radius_m + 1e-9)?;
        let (normal, gap) = mesh_gap_normal(&hit, self.previous[vertex], self.material.radius_m);
        Some((
            hit,
            Contact {
                vertices: [vertex],
                weights: [1.0],
                normal,
                gap,
            },
        ))
    }

    fn mesh_segment_constraint(
        &self,
        mesh: &MeshCollider,
        segment: usize,
    ) -> Option<(MeshHit, Contact<2>)> {
        let vertices = [segment, segment + 1];
        let hit = mesh.nearest_segment(
            vertices.map(|vertex| self.positions[vertex]),
            self.material.radius_m + 1e-9,
        )?;
        let [a, b, _] = hit.primitive_weights;
        if a <= 1e-12 || b <= 1e-12 {
            // The two point queries handle contact at the end caps directly.
            return None;
        }
        let previous_point = self.previous[segment] * a + self.previous[segment + 1] * b;
        let (normal, gap) = mesh_gap_normal(&hit, previous_point, self.material.radius_m);
        Some((
            hit,
            Contact {
                vertices,
                weights: [a, b],
                normal,
                gap,
            },
        ))
    }

    fn project_mesh_contact<const N: usize>(
        &mut self,
        mesh_index: usize,
        mesh: &MeshCollider,
        slot: usize,
        constraint: Option<(MeshHit, Contact<N>)>,
        h: f64,
        inv_h2: f64,
    ) {
        let position_friction =
            mesh.friction() > 0.0 && (self.mesh_position_friction || self.axial_rolling.is_some());
        let Some((hit, contact)) = constraint else {
            self.mesh_lambdas[slot] = MeshContactState::default();
            if position_friction {
                self.set_mesh_tangent::<N>(
                    mesh_index,
                    mesh.translation(),
                    slot,
                    (MeshTangentState::default(), [None; 2]),
                    inv_h2,
                );
            }
            return;
        };
        let current =
            self.mesh_lambdas[slot].continuing_lambda(&hit, contact.normal, self.material.radius_m);
        let before = contact.vertices.map(|vertex| self.positions[vertex]);
        let lambda =
            self.project_weighted_contact(contact, current, mesh.normal_compliance() * inv_h2);
        if lambda != current && self.contact_weight(contact) > 0.0 {
            // A later iteration can select a different witness. These corrections still
            // contribute to the substep impulse, even if this multiplier is retired.
            self.mesh_contacts_seen[slot] = true;
            let force = contact.normal * ((lambda - current) * inv_h2);
            for ((vertex, weight), old_position) in contact
                .vertices
                .into_iter()
                .zip(contact.weights)
                .zip(before)
            {
                let inverse_mass = self.weight(vertex);
                let force_on_rod = if inverse_mass > 0.0 {
                    (self.positions[vertex] - old_position) * (inv_h2 / inverse_mass)
                } else {
                    force * weight
                };
                self.record_mesh_vertex_force(mesh_index, mesh.translation(), vertex, force_on_rod);
            }
        }
        if position_friction {
            self.project_mesh_tangent(mesh_index, mesh, slot, (hit, contact), lambda, h);
        }
        self.mesh_lambdas[slot] = MeshContactState {
            triangle: hit.triangle,
            mesh_point: hit.mesh_point,
            normal: contact.normal,
            lambda,
        };
    }

    fn project_mesh_tangent<const N: usize>(
        &mut self,
        mesh_index: usize,
        mesh: &MeshCollider,
        slot: usize,
        witness: (MeshHit, Contact<N>),
        normal_lambda: f64,
        h: f64,
    ) {
        let (hit, contact) = witness;
        let cap = mesh.friction() * normal_lambda;
        let mut next = MeshTangentState::default();
        let mut next_spin = [None; 2];
        if cap > 0.0 {
            let old = self.mesh_tangents[slot];
            let tangent = |value: Vec3| value - contact.normal * value.dot(contact.normal);
            let carried = if self.mesh_lambdas[slot].continues(
                &hit,
                contact.normal,
                self.material.radius_m,
            ) {
                tangent(old.lambda)
            } else {
                Vec3::ZERO
            };
            let mut displacement = -mesh.velocity_at(hit.mesh_point) * h;
            for (i, (&vertex, &weight)) in contact.vertices.iter().zip(&contact.weights).enumerate()
            {
                // Evaluate slip after transporting the old correction to this witness.
                // This also retires its nodal impulse when the old contact is replaced.
                let transport =
                    (carried * weight - old.lambda * old.weights[i]) * self.weight(vertex);
                displacement +=
                    ((self.positions[vertex] - self.previous[vertex]) + transport) * weight;
            }
            let centerline_weight = self.contact_weight(contact);
            let lambda = if let Some(rolling) = &self.axial_rolling {
                next_spin = self.spin_jacobian(contact);
                for term in next_spin.into_iter().flatten() {
                    let old_impulse =
                        spin_projection(rolling.mesh_jacobians[slot], term.edge, old.lambda);
                    let transport = (term.gradient.dot(carried) - old_impulse)
                        * rolling.inverse_inertia[term.edge];
                    displacement += term.gradient * (rolling.displacements[term.edge] + transport);
                }
                rolling_lambda(
                    contact.normal,
                    centerline_weight,
                    rolling,
                    next_spin,
                    carried,
                    displacement,
                    cap,
                )
            } else {
                let candidate = carried - tangent(displacement) / centerline_weight;
                let magnitude = candidate.x.hypot(candidate.y).hypot(candidate.z);
                if magnitude > cap {
                    candidate.normalized().unwrap_or(candidate) * cap
                } else {
                    candidate
                }
            };
            next = MeshTangentState {
                first_vertex: contact.vertices[0],
                weights: [hit.primitive_weights[0], hit.primitive_weights[1]],
                lambda,
            };
        }
        self.set_mesh_tangent::<N>(
            mesh_index,
            mesh.translation(),
            slot,
            (next, next_spin),
            (h * h).recip(),
        );
    }

    fn set_mesh_tangent<const N: usize>(
        &mut self,
        mesh_index: usize,
        origin: Vec3,
        slot: usize,
        next: (MeshTangentState, SpinJacobian),
        inv_h2: f64,
    ) {
        let (next, next_spin) = next;
        let old = self.mesh_tangents[slot];
        self.mesh_tangents[slot] = next;
        if let Some(rolling) = &mut self.axial_rolling {
            let old_spin = std::mem::replace(&mut rolling.mesh_jacobians[slot], next_spin);
            let couple = rolling.apply_mesh_spin(old_spin, old.lambda, next_spin, next.lambda);
            self.pending_mesh_reactions[mesh_index].torque_nm -= couple * inv_h2;
        }
        if old.lambda == Vec3::ZERO && next.lambda == Vec3::ZERO {
            return;
        }
        let first_vertex = if next.lambda == Vec3::ZERO {
            old.first_vertex
        } else {
            next.first_vertex
        };
        for i in 0..N {
            let delta = next.lambda * next.weights[i] - old.lambda * old.weights[i];
            if delta == Vec3::ZERO {
                continue;
            }
            let vertex = first_vertex + i;
            let inverse_mass = self.weight(vertex);
            let force_on_rod = if inverse_mass > 0.0 {
                let before = self.positions[vertex];
                self.positions[vertex] += delta * inverse_mass;
                (self.positions[vertex] - before) * (inv_h2 / inverse_mass)
            } else {
                delta * inv_h2
            };
            self.record_mesh_vertex_force(mesh_index, origin, vertex, force_on_rod);
        }
    }

    fn project_meshes(&mut self, meshes: &[MeshCollider], h: f64, inv_h2: f64) {
        let vertices = self.positions.len();
        let segments = self.stretch.len();
        for (mesh_index, mesh) in meshes.iter().enumerate() {
            let offset = mesh_index * (vertices + segments);
            for vertex in 0..vertices {
                self.project_mesh_contact(
                    mesh_index,
                    mesh,
                    offset + vertex,
                    self.mesh_vertex_constraint(mesh, vertex),
                    h,
                    inv_h2,
                );
            }
            for segment in 0..segments {
                self.project_mesh_contact(
                    mesh_index,
                    mesh,
                    offset + vertices + segment,
                    self.mesh_segment_constraint(mesh, segment),
                    h,
                    inv_h2,
                );
            }
        }
    }

    fn weighted_contact_response<const N: usize>(
        &mut self,
        contact: Contact<N>,
        lambda: f64,
        h: f64,
        inv_h2: f64,
        contact_velocity: ContactVelocity,
        observe_terminal_force: bool,
    ) -> Option<(Vec3, f64)> {
        if contact.gap > 1e-9
            || (lambda <= 0.0 && !(contact_velocity.stop_inward && self.uses_torsion_midpoint()))
        {
            return None;
        }
        let effective_weight = self.contact_weight(contact);
        if effective_weight == 0.0 {
            return None;
        }
        let relative_velocity = contact
            .vertices
            .into_iter()
            .zip(contact.weights)
            .fold(Vec3::ZERO, |total, (vertex, barycentric)| {
                total + self.velocities[vertex] * barycentric
            })
            - contact_velocity.surface;
        // The second midpoint kick can create an impact even when the
        // endpoint position projection applied no normal impulse.
        if lambda <= 0.0 && relative_velocity.dot(contact.normal) >= 0.0 {
            return None;
        }
        let mut resolved_velocity = relative_velocity;
        let force = contact_response(
            &mut resolved_velocity,
            contact.normal,
            lambda,
            effective_weight,
            h,
            inv_h2,
            contact_velocity,
        );
        let velocity_change = resolved_velocity - relative_velocity;
        for (vertex, barycentric) in contact.vertices.into_iter().zip(contact.weights) {
            let share = barycentric * self.weight(vertex) / effective_weight;
            self.velocities[vertex] += velocity_change * share;
            if observe_terminal_force {
                self.pending_forces[vertex] += force * barycentric;
            }
        }
        Some((velocity_change, effective_weight))
    }

    fn update_segment_contact_forces(&mut self, h: f64, inv_h2: f64) -> usize {
        let mut active = 0;
        let resolve_touch = self.uses_torsion_midpoint();
        for s in 0..self.static_spheres.len() {
            let sphere = self.static_spheres[s];
            for segment in 0..self.stretch.len() {
                let lambda = self.segment_lambdas[s * self.stretch.len() + segment];
                if lambda <= 0.0 && !resolve_touch {
                    continue;
                }
                if let Some(contact) = self.sphere_constraint(segment, sphere) {
                    if self.axial_rolling.is_some() && sphere.friction > 0.0 {
                        active += usize::from(self.rolling_analytic_response(
                            contact,
                            lambda,
                            h,
                            inv_h2,
                            sphere.friction,
                        ));
                        continue;
                    }
                    active += usize::from(
                        self.weighted_contact_response(
                            contact,
                            lambda,
                            h,
                            inv_h2,
                            ContactVelocity::hard(sphere.friction),
                            true,
                        )
                        .is_some(),
                    );
                }
            }
        }
        active
    }

    fn update_self_contact_forces(&mut self, h: f64, inv_h2: f64) -> usize {
        if self.material.radius_m == 0.0 {
            return 0;
        }
        let Some(mut workspace) = self.self_contact.take() else {
            return 0;
        };
        workspace.candidates(&self.positions, self.material.radius_m);
        let mut active = 0;
        for &(pair, lambda) in &workspace.lambdas {
            let contact = self.self_constraint(pair);
            active += usize::from(
                self.weighted_contact_response(
                    contact,
                    lambda,
                    h,
                    inv_h2,
                    ContactVelocity::hard(workspace.settings.friction),
                    true,
                )
                .is_some(),
            );
        }
        self.self_contact = Some(workspace);
        active
    }

    fn record_mesh_vertex_force(
        &mut self,
        mesh_index: usize,
        mesh_origin: Vec3,
        vertex: usize,
        force_on_rod: Vec3,
    ) {
        self.pending_mesh_vertex_forces[mesh_index * self.positions.len() + vertex] += force_on_rod;
        let force_on_mesh = -force_on_rod;
        let reaction = &mut self.pending_mesh_reactions[mesh_index];
        reaction.force_n += force_on_mesh;
        reaction.torque_nm += (self.positions[vertex] - mesh_origin).cross(force_on_mesh);
    }

    fn accumulate_mesh_velocity_force<const N: usize>(
        &mut self,
        mesh_index: usize,
        mesh: &MeshCollider,
        witness: (MeshHit, Contact<N>),
        lambda: f64,
        h: f64,
        inv_h2: f64,
    ) -> bool {
        let (hit, contact) = witness;
        let before = contact.vertices.map(|vertex| self.velocities[vertex]);
        let contact_velocity = ContactVelocity {
            friction: if self.mesh_position_friction || self.axial_rolling.is_some() {
                0.0
            } else {
                mesh.friction()
            },
            stop_inward: mesh.normal_compliance() == 0.0,
            surface: mesh.velocity_at(hit.mesh_point),
        };
        let Some((delta_velocity, effective_weight)) =
            self.weighted_contact_response(contact, lambda, h, inv_h2, contact_velocity, false)
        else {
            return false;
        };
        // Only the velocity change is new here. Positional impulses were already
        // recorded in project_mesh_contact, including projections from past witnesses.
        for ((vertex, weight), old_velocity) in contact
            .vertices
            .into_iter()
            .zip(contact.weights)
            .zip(before)
        {
            let inverse_mass = self.weight(vertex);
            let force_on_rod = if inverse_mass > 0.0 {
                (self.velocities[vertex] - old_velocity) / (h * inverse_mass)
            } else {
                delta_velocity * (weight / (h * effective_weight))
            };
            self.record_mesh_vertex_force(mesh_index, mesh.translation(), vertex, force_on_rod);
        }
        true
    }

    fn update_mesh_contact_forces(
        &mut self,
        meshes: &[MeshCollider],
        h: f64,
        inv_h2: f64,
    ) -> usize {
        let vertices = self.positions.len();
        let segments = self.stretch.len();
        for (mesh_index, mesh) in meshes.iter().enumerate() {
            let resolve_touch = mesh.normal_compliance() == 0.0 && self.uses_torsion_midpoint();
            let offset = mesh_index * (vertices + segments);
            for vertex in 0..vertices {
                let slot = offset + vertex;
                let state = self.mesh_lambdas[slot];
                if state.lambda <= 0.0 && !resolve_touch {
                    continue;
                }
                if let Some((hit, contact)) = self.mesh_vertex_constraint(mesh, vertex) {
                    let lambda =
                        state.continuing_lambda(&hit, contact.normal, self.material.radius_m);
                    self.mesh_contacts_seen[slot] |= self.accumulate_mesh_velocity_force(
                        mesh_index,
                        mesh,
                        (hit, contact),
                        lambda,
                        h,
                        inv_h2,
                    );
                }
            }
            for segment in 0..segments {
                let slot = offset + vertices + segment;
                let state = self.mesh_lambdas[slot];
                if state.lambda <= 0.0 && !resolve_touch {
                    continue;
                }
                if let Some((hit, contact)) = self.mesh_segment_constraint(mesh, segment) {
                    let lambda =
                        state.continuing_lambda(&hit, contact.normal, self.material.radius_m);
                    self.mesh_contacts_seen[slot] |= self.accumulate_mesh_velocity_force(
                        mesh_index,
                        mesh,
                        (hit, contact),
                        lambda,
                        h,
                        inv_h2,
                    );
                }
            }
        }
        for mesh_forces in self.pending_mesh_vertex_forces.chunks_exact(vertices) {
            for (total, force) in self.pending_forces.iter_mut().zip(mesh_forces) {
                *total += *force;
            }
        }
        self.mesh_contacts_seen.iter().filter(|&&seen| seen).count()
    }

    fn update_velocity_and_contact_forces(
        &mut self,
        colliders: &[Collider],
        h: f64,
        inv_h2: f64,
    ) -> usize {
        if self.axial_rolling.is_some() {
            return self.update_rolling_analytic_contacts(colliders, h, inv_h2);
        }
        let mut active = 0;
        for i in 0..self.positions.len() {
            let mut velocity = (self.positions[i] - self.previous[i]) / h;
            let w = self.weight(i);
            let mut force = Vec3::ZERO;
            if w > 0.0 {
                for (j, collider) in colliders.iter().enumerate() {
                    let slot = i * colliders.len() + j;
                    let swept = self.swept_contacts[slot];
                    let mut is_active = swept.lambda > 0.0;
                    if is_active {
                        force += contact_response(
                            &mut velocity,
                            swept.normal,
                            swept.lambda,
                            w,
                            h,
                            inv_h2,
                            ContactVelocity::hard(collider.friction()),
                        );
                    }
                    let lambda = self.contact_lambdas[slot];
                    if lambda > 0.0 {
                        let (distance, normal) =
                            collider.signed_distance_and_normal(self.positions[i]);
                        if distance - self.material.radius_m <= 1e-9 {
                            is_active = true;
                            force += contact_response(
                                &mut velocity,
                                normal,
                                lambda,
                                w,
                                h,
                                inv_h2,
                                ContactVelocity::hard(collider.friction()),
                            );
                        }
                    }
                    active += usize::from(is_active);
                }
            }
            self.velocities[i] = velocity;
            self.pending_forces[i] = force;
        }
        active
    }

    fn diagnostics(
        &self,
        colliders: &[Collider],
        meshes: &[MeshCollider],
        inv_h2: f64,
        active_contacts: usize,
        banded_fallbacks: usize,
    ) -> Result<RodDiagnostics, String> {
        let mut d = RodDiagnostics {
            active_contacts,
            banded_fallbacks,
            ..RodDiagnostics::default()
        };
        for (edge, pair) in self.stretch.iter().zip(self.positions.windows(2)) {
            let strain = ((pair[1] - pair[0]).length() - edge.length).abs() / edge.length;
            let force = -edge.lambda * inv_h2;
            if !strain.is_finite() || !force.is_finite() {
                return Err("nonfinite rod strain or axial force".into());
            }
            d.max_abs_stretch_strain = d.max_abs_stretch_strain.max(strain);
            d.peak_tension_n = d.peak_tension_n.max(force);
        }
        for (bend, triangle) in self.bend.iter().zip(self.positions.windows(3)) {
            let a = triangle[1] - triangle[0];
            let b = triangle[2] - triangle[1];
            if a.length_squared() > 0.0 && b.length_squared() > 0.0 {
                let error = (turn_angle(a / a.length(), b / b.length()) - bend.angle).abs();
                d.max_bend_error_rad = d.max_bend_error_rad.max(error);
            }
        }
        for (&p, f) in self.positions.iter().zip(&self.pending_forces) {
            let force = f.length();
            if !force.is_finite() {
                return Err("nonfinite rod contact force".into());
            }
            d.peak_contact_force_n = d.peak_contact_force_n.max(force);
            for collider in colliders {
                let (distance, _) = collider.signed_distance_and_normal(p);
                d.max_penetration_m = d.max_penetration_m.max(self.material.radius_m - distance);
            }
        }
        for &sphere in &self.static_spheres {
            for segment in 0..self.stretch.len() {
                if let Some(contact) = self.sphere_constraint(segment, sphere) {
                    d.max_penetration_m = d.max_penetration_m.max(-contact.gap);
                }
            }
        }
        if let Some(workspace) = &self.self_contact {
            for &pair in &workspace.pairs {
                d.max_penetration_m = d.max_penetration_m.max(-self.self_constraint(pair).gap);
            }
        }
        for mesh in meshes {
            for vertex in 0..self.positions.len() {
                if let Some((_, contact)) = self.mesh_vertex_constraint(mesh, vertex) {
                    d.max_penetration_m = d.max_penetration_m.max(-contact.gap);
                }
            }
            for segment in 0..self.stretch.len() {
                if let Some((_, contact)) = self.mesh_segment_constraint(mesh, segment) {
                    d.max_penetration_m = d.max_penetration_m.max(-contact.gap);
                }
            }
        }
        Ok(d)
    }
}

fn mesh_gap_normal(hit: &MeshHit, previous_point: Vec3, radius: f64) -> (Vec3, f64) {
    let difference = hit.primitive_point - hit.mesh_point;
    let side = difference.dot(hit.normal);
    let previous_side = (previous_point - hit.mesh_point).dot(hit.normal);
    let ambiguous = hit.distance <= (radius * 1e-9).max(1e-12);
    let crossed_face = side.abs() >= 0.99 * hit.distance && side * previous_side < 0.0;
    if !ambiguous && !crossed_face {
        if let Some(normal) = difference.normalized() {
            return (normal, hit.distance - radius);
        }
    }
    // At the boundary the closest-point vector may have no direction. The sign of
    // the previous point at these barycentric weights selects the surface side.
    let normal = if previous_side < 0.0 {
        -hit.normal
    } else {
        hit.normal
    };
    (normal, difference.dot(normal) - radius)
}

fn coordinate(value: Vec3, axis: usize) -> f64 {
    match axis {
        0 => value.x,
        1 => value.y,
        _ => value.z,
    }
}

fn overlaps(a_min: Vec3, a_max: Vec3, b_min: Vec3, b_max: Vec3) -> bool {
    a_min.x <= b_max.x
        && b_min.x <= a_max.x
        && a_min.y <= b_max.y
        && b_min.y <= a_max.y
        && a_min.z <= b_max.z
        && b_min.z <= a_max.z
}

fn interpolate(a: Vec3, b: Vec3, t: f64) -> Vec3 {
    a + (b - a) * t
}

fn transverse_normal(tangent: Vec3, preferred: Vec3) -> Vec3 {
    (preferred - tangent * preferred.dot(tangent))
        .normalized()
        .unwrap_or_else(|| perpendicular(tangent))
}

fn contact_response(
    velocity: &mut Vec3,
    normal: Vec3,
    lambda: f64,
    inverse_mass: f64,
    h: f64,
    inv_h2: f64,
    response: ContactVelocity,
) -> Vec3 {
    // Hard contact removes any inward velocity left after the position projection.
    // Compliant contact leaves that motion to its normal spring and only limits slip here.
    let normal_speed = velocity.dot(normal);
    let inward_speed = if response.stop_inward {
        (-normal_speed).max(0.0)
    } else {
        0.0
    };
    *velocity += normal * inward_speed;
    let normal_force = lambda * inv_h2 + inward_speed / (inverse_mass * h);
    let mut force = normal * normal_force;
    let tangent_normal = if response.stop_inward {
        normal_speed.max(0.0)
    } else {
        normal_speed
    };
    let tangent = *velocity - normal * tangent_normal;
    let speed = tangent.length();
    if speed > 0.0 {
        let friction_speed = (response.friction * normal_force * inverse_mass * h).min(speed);
        let change = tangent * (friction_speed / speed);
        *velocity -= change;
        force -= change / (inverse_mass * h);
    }
    force
}

fn turn_angle(a: Vec3, b: Vec3) -> f64 {
    a.cross(b).length().atan2(a.dot(b))
}

fn perpendicular(a: Vec3) -> Vec3 {
    let candidate = if a.x.abs() < 0.8 { Vec3::X } else { Vec3::Y };
    let normal = a.cross(candidate);
    normal / normal.length()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::TriangleMesh;
    use std::sync::Arc;

    fn mesh_plate(half_width: f64, friction: f64) -> MeshCollider {
        let vertices = vec![
            Vec3::new(-half_width, -half_width, 0.0),
            Vec3::new(half_width, -half_width, 0.0),
            Vec3::new(half_width, half_width, 0.0),
            Vec3::new(-half_width, half_width, 0.0),
        ];
        // Both triangles face down, so choosing the previous side matters.
        let mesh = TriangleMesh::new(vertices, vec![[0, 2, 1], [0, 3, 2]]).unwrap();
        MeshCollider::new(Arc::new(mesh), Vec3::ZERO, friction).unwrap()
    }

    fn step_config() -> StepConfig {
        StepConfig {
            dt: 0.005,
            substeps: 2,
            iterations: 12,
            gravity: Vec3::new(0.0, 0.0, -9.81),
            damping: 10.0,
        }
    }

    fn material() -> RodMaterial {
        RodMaterial {
            axial_stiffness_n: 100.0,
            bending_stiffness_nm2: 0.002,
            radius_m: 0.01,
        }
    }

    #[test]
    fn held_vertex_forces_scale_by_mass_at_each_damped_substep() {
        let rest = vec![Vec3::ZERO, Vec3::X * 0.4];
        let masses = [2.0, 7.0];
        let acceleration = Vec3::new(1.5, -0.8, 2.25);
        let forces = masses.map(|mass| acceleration * mass);
        let mut rod = Rod::new(rest.clone(), masses.to_vec(), material()).unwrap();
        rod.set_vertex_forces(&forces).unwrap();
        assert_eq!(rod.vertex_forces(), Some(forces.as_slice()));
        let cfg = StepConfig {
            dt: 0.008,
            substeps: 4,
            gravity: Vec3::new(-0.4, 0.5, -0.3),
            damping: 0.6,
            ..step_config()
        };
        let h = cfg.dt / cfg.substeps as f64;
        let decay = (-cfg.damping * h).exp();
        let mut displacement = Vec3::ZERO;
        let mut velocity = Vec3::ZERO;
        for _ in 0..20 {
            for _ in 0..cfg.substeps {
                velocity = velocity * decay + (cfg.gravity + acceleration) * h;
                displacement += velocity * h;
            }
            rod.step(cfg, &[]).unwrap();
            for (index, &initial) in rest.iter().enumerate() {
                assert!((rod.positions()[index] - initial - displacement).length() < 1e-12);
                assert!((rod.velocities()[index] - velocity).length() < 2e-11);
            }
        }
        assert_eq!(rod.vertex_forces(), Some(forces.as_slice()));
        let positions = rod.positions().to_vec();
        let velocities = rod.velocities().to_vec();
        let overflow = [Vec3::X * f64::MAX, Vec3::ZERO];
        rod.set_vertex_forces(&overflow).unwrap();
        assert!(
            rod.step(
                StepConfig {
                    dt: 3.0,
                    substeps: 1,
                    ..cfg
                },
                &[]
            )
            .is_err()
        );
        assert_eq!(rod.positions(), positions);
        assert_eq!(rod.velocities(), velocities);
        assert_eq!(rod.vertex_forces(), Some(overflow.as_slice()));
    }

    #[test]
    fn material_reset_rebuilds_rod_and_preserves_configured_physics() {
        let rest = vec![
            Vec3::new(-0.08, -0.02, 0.01),
            Vec3::new(-0.035, 0.0, 0.010),
            Vec3::new(0.014, 0.02, 0.012),
            Vec3::new(0.071, 0.027, 0.011),
        ];
        let masses = vec![0.014476436600086844, 0.0173, 0.0321, 0.0148];
        let initial = material();
        let replacement = RodMaterial {
            axial_stiffness_n: 270.0,
            bending_stiffness_nm2: 0.0047,
            radius_m: 0.013,
        };
        let mut rod = Rod::new(rest.clone(), masses.clone(), initial).unwrap();
        rod.set_solver(RodSolver::Local);
        rod.set_mesh_position_friction(true);
        let self_contact = RodSelfContact { friction: 0.23 };
        rod.set_self_contact(Some(self_contact)).unwrap();
        rod.enable_axial_rolling(0.5).unwrap();
        rod.enable_elastic_torsion(0.02).unwrap();
        rod.set_elastic_torsion_midpoint(true).unwrap();
        rod.enable_axial_rolling(0.79).unwrap();
        rod.enable_elastic_torsion(0.035).unwrap();
        rod.set_anchor(0, Some(rest[0] + Vec3::X * 0.006)).unwrap();
        rod.set_anchor(3, Some(rest[3] + Vec3::Y * 0.003)).unwrap();
        rod.set_anchor(3, None).unwrap();
        let spins = [0.2, -0.1, 0.17].map(|angle_rad| RodAxialRollingState {
            angle_rad,
            velocity_rad_s: 0.04,
        });
        let torques = [0.00002, 0.0, -0.00001];
        rod.set_axial_rolling_states(&spins).unwrap();
        rod.set_axial_torques_nm(&torques).unwrap();
        let plate = mesh_plate(1.0, 0.4);
        let mesh = std::slice::from_ref(&plate);
        let config = step_config();
        rod.step_with_meshes(config, &[], mesh).unwrap();
        let old = rod.clone();
        for invalid in [
            RodMaterial {
                axial_stiffness_n: f64::from_bits(1),
                ..replacement
            },
            RodMaterial {
                bending_stiffness_nm2: f64::from_bits(1),
                ..replacement
            },
            RodMaterial {
                radius_m: 0.0,
                ..replacement
            },
            RodMaterial {
                radius_m: f64::MIN_POSITIVE,
                ..replacement
            },
            RodMaterial {
                radius_m: f64::MAX,
                ..replacement
            },
        ] {
            assert!(rod.reset_with_material(invalid).is_err());
            assert_eq!(rod.material(), initial);
            assert_eq!(rod.anchors, old.anchors);
            assert_eq!(rod.positions(), old.positions());
            assert_eq!(rod.velocities(), old.velocities());
            assert_eq!(rod.axial_rolling(), old.axial_rolling());
            assert_eq!(rod.axial_torques_nm(), old.axial_torques_nm());
            assert_eq!(rod.mesh_reactions(), old.mesh_reactions());
        }
        rod.reset_with_material(replacement).unwrap();
        assert_eq!(rod.material(), replacement);
        assert_eq!(rod.positions(), &rest);
        assert_eq!(rod.velocities(), &[Vec3::ZERO; 4]);
        assert_eq!(rod.anchors, vec![Some(rest[0]), None, None, None]);
        assert_eq!(rod.solver, RodSolver::Local);
        assert!(rod.mesh_position_friction);
        assert_eq!(
            rod.self_contact.as_ref().unwrap().settings.friction,
            self_contact.friction
        );
        assert_eq!(
            rod.axial_rolling(),
            Some(&[RodAxialRollingState::default(); 3][..])
        );
        assert_eq!(rod.axial_torques_nm(), Some(&[0.0; 3][..]));
        assert_eq!(rod.elastic_torsion_strains(), Some(&[0.0; 2][..]));
        assert!(rod.uses_torsion_midpoint());
        assert_eq!(rod.elastic_torsion.as_ref().unwrap().rigidity_nm2, 0.035);
        assert_eq!(rod.mesh_reactions(), &[MeshReaction::default()]);
        assert_eq!(rod.contact_forces(), &[Vec3::ZERO; 4]);
        assert_eq!(rod.axial_forces(), &[0.0; 3]);

        let mut fresh = Rod::new(rest.clone(), masses, replacement).unwrap();
        fresh.set_anchor(0, Some(rest[0])).unwrap();
        fresh.set_solver(RodSolver::Local);
        fresh.set_mesh_position_friction(true);
        fresh.set_self_contact(Some(self_contact)).unwrap();
        fresh.enable_axial_rolling(0.79).unwrap();
        fresh.enable_elastic_torsion(0.035).unwrap();
        fresh.set_elastic_torsion_midpoint(true).unwrap();
        assert_eq!(rod.inv_mass, fresh.inv_mass);
        assert_eq!(
            rod.axial_rolling.as_ref().unwrap().inverse_inertia,
            fresh.axial_rolling.as_ref().unwrap().inverse_inertia
        );
        for model in [&mut rod, &mut fresh] {
            model.set_axial_rolling_states(&spins).unwrap();
            model.set_axial_torques_nm(&torques).unwrap();
        }
        for _ in 0..20 {
            assert_eq!(
                rod.step_with_meshes(config, &[], mesh),
                fresh.step_with_meshes(config, &[], mesh)
            );
            assert_eq!(rod.positions(), fresh.positions());
            assert_eq!(rod.velocities(), fresh.velocities());
            assert_eq!(rod.axial_rolling(), fresh.axial_rolling());
            assert_eq!(
                rod.elastic_torsion_strains(),
                fresh.elastic_torsion_strains()
            );
            assert_eq!(rod.mesh_reactions(), fresh.mesh_reactions());
        }
    }

    #[test]
    fn axial_load_matches_static_extension() {
        let mut rod = Rod::new(vec![Vec3::ZERO, -Vec3::Z], vec![1.0, 1.0], material()).unwrap();
        rod.set_anchor(0, Some(Vec3::ZERO)).unwrap();
        for _ in 0..1600 {
            rod.step(step_config(), &[]).unwrap();
        }
        let extension = -rod.positions()[1].z - 1.0;
        assert!(
            (extension - 9.81 / material().axial_stiffness_n).abs() < 1e-5,
            "{extension}"
        );
        assert!((rod.axial_forces()[0] - 9.81).abs() < 1e-3);
    }

    #[test]
    fn clamped_cantilever_matches_discrete_small_angle_static_deflection() {
        let nodes = 9;
        let length = 0.1;
        let density = 0.032;
        let material = RodMaterial {
            axial_stiffness_n: 848.0,
            ..material()
        };
        let mut rod =
            Rod::straight(Vec3::ZERO, Vec3::X * length, nodes, density, material).unwrap();
        rod.set_anchor(0, Some(rod.positions()[0])).unwrap();
        rod.set_anchor(1, Some(rod.positions()[1])).unwrap();
        let config = StepConfig {
            iterations: 40,
            damping: 15.0,
            ..step_config()
        };
        for _ in 0..1000 {
            rod.step(config, &[]).unwrap();
        }
        // At bend i, the downstream nodal masses give moment μg ℓ² m² / 2,
        // where m segments remain to the end. Sum its rotation over lever arm mℓ.
        let ds = length / (nodes - 1) as f64;
        let moment_sum: f64 = (1..nodes - 1).map(|m| (m as f64).powi(3)).sum();
        let expected =
            density * 9.81 * ds.powi(4) * moment_sum / (2.0 * material.bending_stiffness_nm2);
        let sag = -rod.positions()[nodes - 1].z;
        assert!(
            (sag / expected - 1.0).abs() < 0.05,
            "sag={sag}, expected={expected}"
        );
    }

    #[test]
    fn resting_plane_contact_enforces_radius_and_reduces_slip() {
        let config = StepConfig {
            dt: 0.025,
            substeps: 1,
            damping: 0.0,
            ..step_config()
        };
        let material = material();
        let height = Vec3::Z * material.radius_m;
        let mut rod = Rod::new(vec![height, Vec3::X + height], vec![1.0, 1.0], material).unwrap();
        rod.set_velocity(0, Vec3::X).unwrap();
        rod.set_velocity(1, Vec3::X).unwrap();
        let plane = Collider::plane(Vec3::Z, 0.0, 0.5).unwrap();
        let stats = rod.step(config, &[plane]).unwrap();
        assert_eq!(stats.active_contacts, 2);
        assert!(stats.max_penetration_m < 1e-12);
        assert!((rod.velocities()[0].x - (1.0 - 0.5 * 9.81 * config.dt)).abs() < 1e-12);
        let force = rod.contact_forces()[0];
        assert!((force.z - 9.81).abs() < 1e-12);
        assert!((force.x + 0.5 * 9.81).abs() < 1e-12);
    }

    #[test]
    fn fast_vertices_cannot_cross_a_sphere_between_exterior_positions() {
        let sphere = Collider::sphere(Vec3::ZERO, 0.25, 0.2).unwrap();
        let config = StepConfig {
            dt: 0.1,
            substeps: 1,
            gravity: Vec3::ZERO,
            damping: 0.0,
            ..step_config()
        };
        let material = material();
        for solver in [RodSolver::Local, RodSolver::Banded] {
            let mut rod = Rod::new(
                vec![Vec3::new(-1.0, -0.01, 0.0), Vec3::new(-1.0, 0.01, 0.0)],
                vec![1.0, 1.0],
                material,
            )
            .unwrap();
            rod.set_solver(solver);
            rod.set_velocity(0, Vec3::X * 20.0).unwrap();
            rod.set_velocity(1, Vec3::X * 20.0).unwrap();
            let stats = rod.step(config, &[sphere]).unwrap();
            for &p in rod.positions() {
                assert!(
                    p.x < 0.0 && p.length() >= 0.25 + material.radius_m - 1e-12,
                    "{p:?}"
                );
            }
            // Each swept endpoint touches the sphere and the resulting secant can
            // require one additional interior correction.
            assert!(stats.active_contacts >= 2);
            assert!(stats.peak_contact_force_n > 0.0);
            assert!(stats.max_penetration_m < 1e-12);
        }
    }

    #[test]
    fn sphere_pushes_a_rod_interior_with_endpoints_already_outside() {
        let sphere = Collider::sphere(Vec3::ZERO, 0.25, 0.0).unwrap();
        let config = StepConfig {
            substeps: 1,
            gravity: Vec3::ZERO,
            damping: 0.0,
            ..step_config()
        };
        for solver in [RodSolver::Local, RodSolver::Banded] {
            for y in [0.1, 0.0] {
                let rest = vec![Vec3::new(-0.6, y, 0.0), Vec3::new(0.6, y, 0.0)];
                assert!(rest.iter().all(|point| point.length() > 0.26));
                let mut rod = Rod::new(rest, vec![1.0, 1.0], material()).unwrap();
                rod.set_solver(solver);
                let stats = rod.step(config, &[sphere]).unwrap();
                let [a, b] = [rod.positions()[0], rod.positions()[1]];
                let (center, _) = closest_segment_point(a, b, Vec3::ZERO);
                assert!(center.length() >= 0.26 - 1e-12);
                assert_eq!(stats.active_contacts, 1);
                assert!(stats.max_penetration_m < 1e-12);
                assert!(rod.contact_forces()[0].length() > 0.0);
                assert_eq!(rod.contact_forces()[0], rod.contact_forces()[1]);
            }
        }
    }

    #[test]
    fn sphere_projection_distributes_correction_by_endpoint_inverse_mass() {
        let y = 0.1;
        let mut rod = Rod::new(
            vec![Vec3::new(-0.6, y, 0.0), Vec3::new(0.6, y, 0.0)],
            vec![1.0, 3.0],
            material(),
        )
        .unwrap();
        let sphere = StaticSphere {
            center: Vec3::ZERO,
            contact_radius: 0.26,
            friction: 0.0,
        };
        let contact = rod.sphere_constraint(0, sphere).unwrap();
        let lambda = rod.project_weighted_contact(contact, 0.0, 0.0);
        assert!((lambda - 0.48).abs() < 1e-12);
        assert!((rod.positions()[0].y - 0.34).abs() < 1e-12);
        assert!((rod.positions()[1].y - 0.18).abs() < 1e-12);
    }

    #[test]
    fn fixed_segment_reports_interior_penetration_without_moving_anchors() {
        let sphere = Collider::sphere(Vec3::ZERO, 0.25, 0.0).unwrap();
        let rest = vec![Vec3::new(-0.6, 0.1, 0.0), Vec3::new(0.6, 0.1, 0.0)];
        let mut rod = Rod::new(rest.clone(), vec![1.0, 1.0], material()).unwrap();
        for (i, &point) in rest.iter().enumerate() {
            rod.set_anchor(i, Some(point)).unwrap();
        }
        let stats = rod.step(step_config(), &[sphere]).unwrap();
        assert_eq!(rod.positions(), rest);
        assert_eq!(stats.active_contacts, 0);
        assert!((stats.max_penetration_m - 0.16).abs() < 1e-12);
    }

    #[test]
    fn mesh_blocks_rod_interior_on_previous_side_with_endpoints_outside() {
        let mesh = mesh_plate(0.30, 0.0);
        let rest = vec![Vec3::new(-0.8, 0.0, 0.02), Vec3::new(0.8, 0.0, 0.02)];
        assert!(
            rest.iter()
                .all(|&point| mesh.nearest_point(point, 0.01).is_none())
        );
        let config = StepConfig {
            substeps: 1,
            iterations: 50,
            gravity: Vec3::ZERO,
            damping: 0.0,
            ..step_config()
        };
        for speed in [4.0, 4.1] {
            let mut rod = Rod::new(rest.clone(), vec![1.0, 1.0], material()).unwrap();
            for node in 0..rest.len() {
                rod.set_velocity(node, -Vec3::Z * speed).unwrap();
            }
            let stats = rod
                .step_with_meshes(config, &[], std::slice::from_ref(&mesh))
                .unwrap();
            assert!(rod.positions().iter().all(|position| position.z > 0.0));
            assert!(stats.max_penetration_m < 1e-9, "{stats:?}");
            assert!(
                stats.active_contacts > 0 && stats.peak_contact_force_n > 0.0,
                "{stats:?}"
            );
            assert!(rod.contact_forces().iter().all(|force| force.z > 0.0));
        }
    }

    #[test]
    fn fixed_rod_reports_interior_mesh_overlap() {
        let mesh = mesh_plate(0.30, 0.0);
        let rest = vec![Vec3::new(-0.8, 0.0, 0.003), Vec3::new(0.8, 0.0, 0.003)];
        let mut rod = Rod::new(rest.clone(), vec![1.0, 1.0], material()).unwrap();
        for (index, &point) in rest.iter().enumerate() {
            rod.set_anchor(index, Some(point)).unwrap();
        }
        let stats = rod.step_with_meshes(step_config(), &[], &[mesh]).unwrap();
        assert_eq!(rod.positions(), rest);
        assert_eq!(stats.active_contacts, 0);
        assert!((stats.max_penetration_m - 0.007).abs() < 1e-12);
    }

    #[test]
    fn rod_mesh_reactions_balance_weight_and_reduce_slip() {
        let origin = Vec3::new(0.2, -0.15, 0.0);
        let mesh = mesh_plate(1.0, 0.4).translated(origin).unwrap();
        let mut rod = Rod::new(
            vec![Vec3::new(-0.5, 0.0, 0.01), Vec3::new(0.5, 0.0, 0.01)],
            vec![1.0, 3.0],
            material(),
        )
        .unwrap();
        rod.set_velocity(0, Vec3::X).unwrap();
        rod.set_velocity(1, Vec3::X).unwrap();
        let config = StepConfig {
            substeps: 1,
            damping: 0.0,
            ..step_config()
        };
        let stats = rod.step_with_meshes(config, &[], &[mesh]).unwrap();
        let reactions = rod.contact_forces();
        assert!(stats.max_penetration_m < 1e-12);
        assert!((reactions[0].z - 9.81).abs() < 1e-7, "{reactions:?}");
        assert!((reactions[1].z - 3.0 * 9.81).abs() < 1e-7, "{reactions:?}");
        for (reaction, velocity) in reactions.iter().zip(rod.velocities()) {
            assert!((reaction.x + 0.4 * reaction.z).abs() < 1e-7);
            assert!((velocity.x - (1.0 - 0.4 * 9.81 * config.dt)).abs() < 1e-7);
        }
        let wrench = rod.mesh_reactions()[0];
        let moment = rod
            .positions()
            .iter()
            .zip(reactions)
            .fold(Vec3::ZERO, |sum, (point, force)| {
                sum + (*point - origin).cross(-*force)
            });
        assert!((wrench.force_n + reactions[0] + reactions[1]).length() < 1e-7);
        assert!((wrench.torque_nm - moment).length() < 1e-7);
    }

    #[test]
    fn mesh_position_friction_holds_on_incline_and_reports_the_support_wrench() {
        let origin = Vec3::new(0.2, -0.15, 0.1);
        let downhill = Vec3::new(1.0, 0.0, -0.3).normalized().unwrap();
        let normal = downhill.cross(Vec3::Y);
        let geometry = Arc::new(
            TriangleMesh::new(
                vec![
                    -downhill - Vec3::Y,
                    downhill - Vec3::Y,
                    downhill + Vec3::Y,
                    -downhill + Vec3::Y,
                ],
                vec![[0, 1, 2], [0, 2, 3]],
            )
            .unwrap(),
        );
        let rest = vec![
            origin + downhill * 0.25 - Vec3::Y * 0.4 + normal * 0.01,
            origin + downhill * 0.25 + Vec3::Y * 0.4 + normal * 0.01,
        ];
        let masses = vec![1.0, 3.0];
        for dt in [0.005, 0.0025] {
            let config = StepConfig {
                dt,
                substeps: 1,
                damping: 0.0,
                ..step_config()
            };
            for friction in [0.5, 0.15, 0.0] {
                let mesh = MeshCollider::new(geometry.clone(), origin, friction).unwrap();
                let mut rod = Rod::new(rest.clone(), masses.clone(), material()).unwrap();
                rod.set_mesh_position_friction(true);
                let steps = (0.2 / dt) as usize;
                for _ in 0..steps {
                    rod.step_with_meshes(config, &[], std::slice::from_ref(&mesh))
                        .unwrap();
                }
                let acceleration =
                    (config.gravity.dot(downhill) + friction * config.gravity.dot(normal)).max(0.0);
                let expected_travel = 0.5 * acceleration * dt * dt * (steps * (steps + 1)) as f64;
                for (vertex, start) in rest.iter().enumerate() {
                    let travel = rod.positions()[vertex] - *start;
                    assert!(
                        (travel - downhill * expected_travel).length() < 1e-9,
                        "{dt} {friction} {travel:?} {expected_travel}"
                    );
                    let speed = rod.velocities()[vertex];
                    assert!(
                        (speed - downhill * (acceleration * steps as f64 * dt)).length() < 1e-8
                    );
                }
                let obstacle_acceleration = config.gravity - downhill * acceleration;
                let wrench = rod.mesh_reactions()[0];
                assert!((wrench.force_n - obstacle_acceleration * 4.0).length() < 1e-7);
                let moment = rod.positions().iter().zip(&masses).fold(
                    Vec3::ZERO,
                    |sum, (position, mass)| {
                        sum + (*position - origin).cross(obstacle_acceleration * *mass)
                    },
                );
                // Reaction moments are evaluated at each projection, during the step.
                assert!((wrench.torque_nm - moment).length() < 0.02);
            }
        }
    }

    #[test]
    fn mesh_segment_friction_reweights_and_retires_its_projection_impulse() {
        let mut rod = Rod::new(vec![Vec3::ZERO, Vec3::X], vec![1.0; 2], material()).unwrap();
        rod.previous.copy_from_slice(&rod.positions);
        for point in &mut rod.positions {
            *point += Vec3::Y * 0.1;
        }
        rod.mesh_position_friction = true;
        rod.mesh_tangents.resize(1, MeshTangentState::default());
        rod.mesh_lambdas.resize(1, MeshContactState::default());
        rod.mesh_contacts_seen.resize(1, false);
        rod.pending_mesh_vertex_forces.resize(2, Vec3::ZERO);
        rod.pending_mesh_reactions
            .resize(1, MeshReaction::default());
        let mesh = mesh_plate(1.0, 0.5);
        let h: f64 = 0.01;
        let inv_h2 = (h * h).recip();
        let lambda = 0.01;
        let cap = 0.5 * lambda;
        // A segment witness slides along its own material coordinate. The final
        // nodal impulses must follow the new weights with a single Coulomb bound.
        for weights in [[0.75, 0.25], [0.25, 0.75]] {
            let hit = MeshHit {
                triangle: 0,
                primitive_point: Vec3::X * weights[1],
                mesh_point: Vec3::X * weights[1],
                primitive_weights: [weights[0], weights[1], 0.0],
                normal: Vec3::Z,
                distance: 0.0,
            };
            let contact = Contact {
                vertices: [0, 1],
                weights,
                normal: Vec3::Z,
                gap: 0.0,
            };
            rod.project_mesh_tangent(0, &mesh, 0, (hit, contact), lambda, h);
            rod.mesh_lambdas[0] = MeshContactState {
                triangle: hit.triangle,
                mesh_point: hit.mesh_point,
                normal: hit.normal,
                lambda,
            };
            for (force, weight) in rod.pending_mesh_vertex_forces.iter().zip(weights) {
                assert!((*force + Vec3::Y * (cap * weight * inv_h2)).length() < 1e-10);
            }
            let reaction = rod.pending_mesh_reactions[0];
            assert!((reaction.force_n - Vec3::Y * (cap * inv_h2)).length() < 1e-10);
            assert!((reaction.torque_nm - Vec3::Z * (cap * weights[1] * inv_h2)).length() < 1e-10);
        }
        rod.project_mesh_contact::<2>(0, &mesh, 0, None, h, inv_h2);
        for force in rod.pending_mesh_vertex_forces {
            assert!(force.length() < 1e-10);
        }
        assert!(rod.pending_mesh_reactions[0].force_n.length() < 1e-10);
        assert!(rod.pending_mesh_reactions[0].torque_nm.length() < 1e-10);
    }

    #[test]
    fn compliant_mesh_has_same_weight_deflection_at_two_substeps_and_no_attraction() {
        let compliance = 0.0004;
        let mesh = mesh_plate(1.0, 0.0)
            .with_normal_compliance(compliance)
            .unwrap();
        for dt in [0.005, 0.0025] {
            let mut rod = Rod::new(
                vec![Vec3::new(-0.5, 0.0, 0.01), Vec3::new(0.5, 0.0, 0.01)],
                vec![1.0, 1.0],
                material(),
            )
            .unwrap();
            let config = StepConfig {
                dt,
                substeps: 1,
                damping: 20.0,
                ..step_config()
            };
            for _ in 0..(2.0 / dt) as usize {
                rod.step_with_meshes(config, &[], std::slice::from_ref(&mesh))
                    .unwrap();
            }
            let depth = compliance * 9.81;
            for (point, force) in rod.positions().iter().zip(rod.contact_forces()) {
                assert!((0.01 - point.z - depth).abs() < 1e-8, "{dt} {point:?}");
                assert!((force.z - 9.81).abs() < 1e-6, "{dt} {force:?}");
            }
            for node in 0..2 {
                rod.set_velocity(node, Vec3::Z * 2.0).unwrap();
            }
            let stats = rod
                .step_with_meshes(config, &[], std::slice::from_ref(&mesh))
                .unwrap();
            assert_eq!(stats.active_contacts, 0);
            assert_eq!(rod.mesh_reactions(), [MeshReaction::default()]);
            assert!(rod.positions().iter().all(|position| position.z > 0.01));
        }
    }

    #[test]
    fn compliant_mesh_uses_spring_impulse_for_friction_without_normal_velocity_clamp() {
        let compliance = 0.001;
        let friction = 0.4;
        let mesh = mesh_plate(1.0, friction)
            .with_normal_compliance(compliance)
            .unwrap();
        let mut rod = Rod::new(
            vec![Vec3::new(-0.5, 0.0, 0.01), Vec3::new(0.5, 0.0, 0.01)],
            vec![1.0, 1.0],
            material(),
        )
        .unwrap();
        let initial_velocity = Vec3::new(1.0, 0.0, -0.1);
        for node in 0..2 {
            rod.set_velocity(node, initial_velocity).unwrap();
        }
        let config = StepConfig {
            substeps: 1,
            gravity: Vec3::ZERO,
            damping: 0.0,
            ..step_config()
        };
        rod.step_with_meshes(config, &[], &[mesh]).unwrap();
        let h = config.dt;
        let inward = -initial_velocity.z;
        let lambda = inward * h / (1.0 + compliance / (h * h));
        let expected_velocity = initial_velocity + Vec3::new(-friction, 0.0, 1.0) * (lambda / h);
        assert!(expected_velocity.z < 0.0);
        for (velocity, force) in rod.velocities().iter().zip(rod.contact_forces()) {
            assert!(
                (*velocity - expected_velocity).length() < 1e-9,
                "{velocity:?}"
            );
            let expected_force = (expected_velocity - initial_velocity) / h;
            assert!((*force - expected_force).length() < 1e-7, "{force:?}");
        }
    }

    #[test]
    fn translating_mesh_carries_a_loaded_rod_only_with_friction() {
        let rest = vec![Vec3::new(-0.5, 0.0, 0.01), Vec3::new(0.5, 0.0, 0.01)];
        let config = StepConfig {
            substeps: 1,
            damping: 0.0,
            ..step_config()
        };
        let surface_speed = 0.3;
        for (compliance, position_friction) in
            [(0.0, false), (0.0, true), (0.0002, false), (0.0002, true)]
        {
            for friction in [0.0, 0.4] {
                let mesh = mesh_plate(2.0, friction)
                    .with_normal_compliance(compliance)
                    .unwrap()
                    .with_velocity(Vec3::X * surface_speed, Vec3::ZERO)
                    .unwrap();
                let mut rod = Rod::new(rest.clone(), vec![1.0, 1.0], material()).unwrap();
                rod.set_mesh_position_friction(position_friction);
                for step in 0..200 {
                    let old_speed: f64 = rod.velocities().iter().map(|speed| speed.x).sum();
                    rod.step_with_meshes(config, &[], std::slice::from_ref(&mesh))
                        .unwrap();
                    let new_speed: f64 = rod.velocities().iter().map(|speed| speed.x).sum();
                    let reaction = rod.mesh_reactions()[0].force_n.x;
                    // There is no other external force in X, and the rod is entirely free.
                    assert!((reaction + (new_speed - old_speed) / config.dt).abs() < 1e-8);
                    if step == 0 {
                        let spring_scale = 1.0 + compliance / (config.dt * config.dt);
                        let expected = friction * 9.81 * config.dt / spring_scale;
                        assert!((new_speed / 2.0 - expected).abs() < 1e-8);
                    }
                }
                let expected = if friction == 0.0 { 0.0 } else { surface_speed };
                assert!(
                    rod.velocities()
                        .iter()
                        .all(|speed| (speed.x - expected).abs() < 1e-9)
                );
                let displacement = rod.positions()[0].x - rest[0].x;
                if friction == 0.0 {
                    assert!(displacement.abs() < 1e-9);
                } else {
                    assert!(displacement > 0.2);
                }
            }
        }
    }

    #[test]
    fn rotating_mesh_samples_velocity_at_the_surface_not_at_the_rod_center() {
        let mesh = mesh_plate(1.0, 0.5)
            .with_velocity(Vec3::ZERO, Vec3::Y * 0.5)
            .unwrap();
        let mut rod = Rod::new(
            vec![Vec3::new(-0.5, 0.0, 0.01), Vec3::new(0.5, 0.0, 0.01)],
            vec![1.0, 1.0],
            material(),
        )
        .unwrap();
        let config = StepConfig {
            substeps: 1,
            ..step_config()
        };
        rod.step_with_meshes(config, &[], &[mesh]).unwrap();
        let velocities = rod.velocities();
        // The surface at z=0 has only normal velocity for this rotation. A sample
        // at the rod center would falsely add an X velocity of 0.5 * radius.
        assert!(velocities.iter().all(|velocity| velocity.x.abs() < 1e-9));
        assert!((velocities[0].z - 0.25).abs() < 1e-9);
        assert!(velocities[1].z.abs() < 1e-9);
        assert!(rod.mesh_reactions()[0].force_n.x.abs() < 1e-9);
    }

    #[test]
    fn separate_meshes_report_their_load_and_moment_about_translation() {
        let plate = mesh_plate(0.2, 0.0);
        let left = plate.translated(Vec3::new(-0.6, -0.05, 0.0)).unwrap();
        let right = plate.translated(Vec3::new(0.4, 0.10, 0.0)).unwrap();
        let mut rod = Rod::new(
            vec![Vec3::new(-0.5, 0.0, 0.01), Vec3::new(0.5, 0.0, 0.01)],
            vec![1.0, 3.0],
            material(),
        )
        .unwrap();
        assert!(rod.mesh_reactions().is_empty());

        let config = StepConfig {
            substeps: 1,
            damping: 0.0,
            ..step_config()
        };
        rod.step_with_meshes(config, &[], &[left, right]).unwrap();
        let wrenches = rod.mesh_reactions().to_vec();
        assert_eq!(wrenches.len(), 2);
        assert!(
            wrenches[0].force_n.z < -5.0 && wrenches[1].force_n.z < -20.0,
            "{wrenches:?}"
        );
        assert!((wrenches[0].torque_nm.x - 0.05 * wrenches[0].force_n.z).abs() < 1e-7);
        assert!((wrenches[1].torque_nm.x + 0.10 * wrenches[1].force_n.z).abs() < 1e-7);
        let rod_force = rod.contact_forces()[0] + rod.contact_forces()[1];
        let momentum_force =
            (rod.velocities()[0] + rod.velocities()[1] * 3.0) / config.dt - config.gravity * 4.0;
        assert!(
            (rod_force - momentum_force).length() < 1e-7,
            "{rod_force:?} vs {momentum_force:?}"
        );
        assert!((wrenches[0].force_n + wrenches[1].force_n + momentum_force).length() < 1e-7);

        // A failed frame that supplies no meshes must retain the last valid wrench slots.
        rod.set_anchor(0, Some(rod.positions()[0])).unwrap();
        let overflow = StepConfig {
            gravity: Vec3::new(0.0, 0.0, f64::MAX),
            ..step_config()
        };
        assert!(rod.step(overflow, &[]).is_err());
        assert_eq!(rod.mesh_reactions(), wrenches);
        rod.reset();
        assert_eq!(rod.mesh_reactions(), [MeshReaction::default(); 2]);
        rod.step(step_config(), &[]).unwrap();
        assert!(rod.mesh_reactions().is_empty());
    }

    #[test]
    fn enabled_self_contact_separates_crossing_nonincident_segments() {
        let rest = vec![
            -Vec3::X,
            Vec3::X,
            Vec3::new(2.0, 2.0, 0.0),
            Vec3::Y,
            -Vec3::Y,
        ];
        let material = RodMaterial {
            bending_stiffness_nm2: 0.0,
            ..material()
        };
        let config = StepConfig {
            substeps: 1,
            gravity: Vec3::ZERO,
            damping: 0.0,
            ..step_config()
        };
        let mut rod = Rod::new(rest.clone(), vec![1.0; rest.len()], material).unwrap();
        assert_eq!(rod.step(config, &[]).unwrap().active_contacts, 0);
        assert_eq!(rod.positions(), rest);
        rod.set_self_contact(Some(RodSelfContact { friction: 0.3 }))
            .unwrap();
        let stats = rod.step(config, &[]).unwrap();
        let p = rod.positions();
        let (s, t) = closest_segment_pair(p[0], p[1], p[3], p[4]);
        let distance = (interpolate(p[0], p[1], s) - interpolate(p[3], p[4], t)).length();
        assert!(distance >= 2.0 * material.radius_m - 1e-12, "{distance}");
        assert_eq!(stats.active_contacts, 1);
        assert!(stats.max_penetration_m < 1e-12);
        assert!(stats.peak_contact_force_n > 0.0);
        let resultant = rod
            .contact_forces()
            .iter()
            .copied()
            .fold(Vec3::ZERO, |sum, force| sum + force);
        assert!(resultant.length() < 1e-10, "{resultant:?}");
    }

    #[test]
    fn self_contact_ignores_rest_arc_neighbors_even_when_geometrically_close() {
        let material = RodMaterial {
            radius_m: 0.008,
            ..material()
        };
        let config = StepConfig {
            substeps: 1,
            gravity: Vec3::ZERO,
            ..step_config()
        };
        let mut rod = Rod::straight(Vec3::ZERO, Vec3::X * 0.05, 6, 1.0, material).unwrap();
        let rest = rod.positions().to_vec();
        rod.set_self_contact(Some(RodSelfContact::default()))
            .unwrap();
        let stats = rod.step(config, &[]).unwrap();
        assert_eq!(stats.active_contacts, 0);
        assert_eq!(stats.max_penetration_m, 0.0);
        assert_eq!(rod.positions(), rest);
    }

    #[test]
    fn anchors_reach_target_and_can_be_released() {
        let mut rod = Rod::straight(Vec3::ZERO, Vec3::X, 3, 1.0, material()).unwrap();
        rod.set_anchor(0, Some(Vec3::Z)).unwrap();
        rod.step(step_config(), &[]).unwrap();
        assert_eq!(rod.positions()[0], Vec3::Z);
        rod.set_anchor(0, None).unwrap();
        rod.set_velocity(0, Vec3::ZERO).unwrap();
        rod.step(step_config(), &[]).unwrap();
        assert_ne!(rod.positions()[0], Vec3::Z);
        rod.reset();
        assert_eq!(rod.positions()[0], Vec3::ZERO);
    }

    #[test]
    fn failed_steps_preserve_observable_state() {
        let mut rod = Rod::straight(Vec3::ZERO, Vec3::X, 2, 1.0, material()).unwrap();
        rod.set_anchor(0, Some(Vec3::ZERO)).unwrap();
        let initial = rod.clone();
        let config = StepConfig {
            gravity: Vec3::new(0.0, 0.0, f64::MAX),
            ..step_config()
        };
        assert!(rod.step(config, &[]).is_err());
        assert_eq!(rod.positions(), initial.positions());
        assert_eq!(rod.velocities(), initial.velocities());
        assert_eq!(rod.axial_forces(), initial.axial_forces());
        assert_eq!(rod.contact_forces(), initial.contact_forces());
    }
}
