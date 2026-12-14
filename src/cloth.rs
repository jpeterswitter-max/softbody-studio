//! Triangle strain and discrete hinge bending solved with XPBD.
//!
//! The membrane uses the rest triangle metric as in Müller et al., *Strain Based
//! Dynamics* (2014), the hinges follow Grinspun et al., *Discrete Shells* (2003),
//! and the compliance update follows Macklin et al., *XPBD* (2016).

use std::collections::{BTreeMap, BTreeSet, btree_map::Entry};
use std::sync::Arc;

use crate::geometry::{closest_segment_pair, closest_triangle_point};
use crate::nodal_forces::{NodalMotion, VertexForces};
use crate::{Collider, MeshCollider, StepConfig, Vec3};

mod broad_phase;
mod membrane_scales;
mod weave;

use broad_phase::ClothContactCandidates;
use membrane_scales::MembraneScales;
pub(crate) use membrane_scales::PreparedMembraneScales;
pub(crate) use weave::PreparedWeave;
use weave::{MembraneWeights, Weave};

/// Surface density and inverse elastic stiffnesses of a thin sheet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClothMaterial {
    /// Mass per rest area, in kg/m².
    pub area_density: f64,
    /// Inverse stretch modulus, in m/N. Zero is a hard constraint.
    pub stretch_compliance: f64,
    /// Inverse shear modulus, in m/N. Zero is a hard constraint.
    pub shear_compliance: f64,
    /// Inverse bending rigidity, in 1/(N·m). Zero is a hard constraint.
    pub bend_compliance: f64,
    /// Distance from midsurface vertices to obstacles, in metres.
    pub collision_radius: f64,
}

impl Default for ClothMaterial {
    fn default() -> Self {
        Self {
            area_density: 0.3,
            stretch_compliance: 5e-5,
            shear_compliance: 2e-4,
            bend_compliance: 20.0,
            collision_radius: 0.001,
        }
    }
}

impl ClothMaterial {
    fn validate(self) -> Result<(), String> {
        if !self.area_density.is_finite() || self.area_density <= 0.0 {
            return Err("cloth area density must be finite and positive".into());
        }
        if [
            self.stretch_compliance,
            self.shear_compliance,
            self.bend_compliance,
            self.collision_radius,
        ]
        .iter()
        .any(|value| !value.is_finite() || *value < 0.0)
        {
            return Err(
                "cloth compliances and collision radius must be finite and nonnegative".into(),
            );
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ClothDiagnostics {
    /// Maximum absolute change from unit principal stretch.
    pub max_stretch_error: f64,
    /// Maximum absolute off-diagonal Green metric component in a rest tangent frame.
    pub max_shear_error: f64,
    /// Maximum wrapped difference from a rest hinge angle, in radians.
    pub max_bend_error_radians: f64,
    /// Largest remaining obstacle or enabled self-contact overlap, in metres.
    pub max_penetration: f64,
    /// Number of dynamic vertices affected by obstacle or self-contact corrections in the final substep.
    pub contact_vertices: usize,
}

#[derive(Clone, Debug)]
struct Membrane {
    vertices: [usize; 3],
    /// Weights taking three vertex positions to the two columns of F = Ds Dm⁻¹.
    weights: MembraneWeights,
    compliance: [f64; 2],
    alpha: [f64; 3],
    lambda: [f64; 3],
}

impl Membrane {
    fn new(
        vertices: [usize; 3],
        positions: &[Vec3],
        material: ClothMaterial,
    ) -> Result<(Self, f64), String> {
        let [a, b, c] = vertices.map(|index| positions[index]);
        let ab = b - a;
        let ac = c - a;
        let length = ab.length();
        let double_area = ab.cross(ac).length();
        let edge_scale = ab
            .length_squared()
            .max(ac.length_squared())
            .max((c - b).length_squared());
        if !double_area.is_finite() || double_area <= 16.0 * f64::EPSILON * edge_scale {
            return Err(format!("degenerate rest triangle {vertices:?}"));
        }
        let width = ab.dot(ac) / length;
        let height = double_area / length;
        let x1 = 1.0 / length;
        let y1 = -width / double_area;
        let y2 = 1.0 / height;
        let area = 0.5 * double_area;
        let stretch = material.stretch_compliance / area;
        let shear = material.shear_compliance / area;
        let weights = [[-x1, x1, 0.0], [-y1 - y2, y1, y2]];
        if !weights
            .iter()
            .flatten()
            .chain([&stretch, &shear])
            .all(|v| v.is_finite())
        {
            return Err(format!("invalid rest triangle scale {vertices:?}"));
        }
        Ok((
            Self {
                vertices,
                weights,
                compliance: [stretch, shear],
                alpha: [0.0; 3],
                lambda: [0.0; 3],
            },
            area,
        ))
    }

    fn deformation(&self, positions: &[Vec3]) -> [Vec3; 2] {
        let [a, b, c] = self.vertices.map(|index| positions[index]);
        let ab = b - a;
        let ac = c - a;
        self.weights.map(|[_, wb, wc]| ab * wb + ac * wc)
    }

    fn prepare(&mut self, h: f64, weft_compliance_ratio: Option<f64>) {
        self.prepare_with_compliance(h, weft_compliance_ratio, self.compliance);
    }

    fn prepare_with_compliance(
        &mut self,
        h: f64,
        weft_compliance_ratio: Option<f64>,
        compliance: [f64; 2],
    ) {
        let [warp, shear] = compliance.map(|coefficient| coefficient / h / h);
        let weft = weft_compliance_ratio.map_or(warp, |ratio| (compliance[0] * ratio) / h / h);
        self.alpha = [warp, weft, shear];
    }

    fn project(&mut self, positions: &mut [Vec3], inverse_mass: &[f64]) {
        let mut points = self.vertices.map(|index| positions[index]);
        let masses = self.vertices.map(|index| inverse_mass[index]);
        for (component, [_, wb, wc]) in self.weights.into_iter().enumerate() {
            let [a, b, c] = points;
            let column = (b - a) * wb + (c - a) * wc;
            project_equality(
                &mut points,
                masses,
                self.weights[component].map(|weight| column * weight),
                0.5 * (column.length_squared() - 1.0),
                self.alpha[component],
                &mut self.lambda[component],
            );
        }
        let [a, b, c] = points;
        let ab = b - a;
        let ac = c - a;
        let [x, y] = self.weights.map(|[_, wb, wc]| ab * wb + ac * wc);
        project_equality(
            &mut points,
            masses,
            std::array::from_fn(|i| y * self.weights[0][i] + x * self.weights[1][i]),
            x.dot(y),
            self.alpha[2],
            &mut self.lambda[2],
        );
        for (index, point) in self.vertices.into_iter().zip(points) {
            positions[index] = point;
        }
    }
}

#[derive(Clone, Debug)]
struct Hinge {
    vertices: [usize; 4],
    rest_angle: f64,
    compliance: f64,
    alpha: f64,
    lambda: f64,
}

impl Hinge {
    fn geometry([a, b, c, d]: [Vec3; 4]) -> Option<(f64, [Vec3; 4])> {
        let edge = b - a;
        let left = c - a;
        let right = d - a;
        let edge_length = edge.length();
        let left_normal = edge.cross(left);
        let right_normal = right.cross(edge);
        let left_area = left_normal.length();
        let right_area = right_normal.length();
        if edge_length == 0.0 || left_area == 0.0 || right_area == 0.0 {
            return None;
        }
        let axis = edge / edge_length;
        let n_left = left_normal / left_area;
        let n_right = right_normal / right_area;
        let sine = axis.dot(n_left.cross(n_right));
        let cosine = n_left.dot(n_right);
        let angle = if sine == 0.0 && cosine > 0.0 {
            sine
        } else {
            sine.atan2(cosine)
        };
        let dc = n_left * (-edge_length / left_area);
        let dd = n_right * (-edge_length / right_area);
        let db = dc * (-left.dot(axis) / edge_length) + dd * (-right.dot(axis) / edge_length);
        let da = -(db + dc + dd);
        Some((angle, [da, db, dc, dd]))
    }

    fn angle_error(angle: f64, rest_angle: f64) -> f64 {
        let difference = angle - rest_angle;
        if difference == 0.0 {
            difference
        } else {
            difference.sin().atan2(difference.cos())
        }
    }

    fn prepare(&mut self, h: f64) {
        self.alpha = self.compliance / h / h;
    }

    fn unchanged_xy_hinge(points: [Vec3; 4]) -> bool {
        let [a, b, c, d] = points;
        if !a.z.is_finite() || b.z != a.z || c.z != a.z || d.z != a.z {
            return false;
        }
        let edge = b - a;
        let left = c - a;
        let right = d - a;
        let left_area = edge.x * left.y - edge.y * left.x;
        let right_area = right.x * edge.y - right.y * edge.x;
        if left_area.is_sign_positive() != right_area.is_sign_positive()
            || !(edge.x * edge.x + edge.y * edge.y).is_normal()
            || !(left_area * left_area).is_normal()
            || !(right_area * right_area).is_normal()
        {
            return false;
        }
        // Matching oriented normals give an exact zero angle. A zero increment
        // can still alter a negative zero coordinate, which uses the full path.
        let negative_zero = (-0.0_f64).to_bits();
        points.into_iter().all(|p| {
            p.x.to_bits() != negative_zero
                && p.y.to_bits() != negative_zero
                && p.z.to_bits() != negative_zero
        })
    }

    fn project(&mut self, positions: &mut [Vec3], inverse_mass: &[f64]) {
        let mut points = self.vertices.map(|index| positions[index]);
        if self.rest_angle == 0.0 && self.lambda.to_bits() == 0 && Self::unchanged_xy_hinge(points)
        {
            return;
        }
        if let Some((angle, gradients)) = Self::geometry(points) {
            project_equality(
                &mut points,
                self.vertices.map(|index| inverse_mass[index]),
                gradients,
                Self::angle_error(angle, self.rest_angle),
                self.alpha,
                &mut self.lambda,
            );
            for (index, point) in self.vertices.into_iter().zip(points) {
                positions[index] = point;
            }
        }
    }
}

fn project_equality<const N: usize>(
    positions: &mut [Vec3; N],
    inverse_mass: [f64; N],
    gradients: [Vec3; N],
    value: f64,
    alpha: f64,
    lambda: &mut f64,
) {
    let weighted_norm = inverse_mass
        .into_iter()
        .zip(gradients)
        .map(|(mass, gradient)| mass * gradient.length_squared())
        .sum::<f64>();
    if weighted_norm <= 0.0 || !(weighted_norm + alpha).is_finite() {
        return;
    }
    let delta = (-value - alpha * *lambda) / (weighted_norm + alpha);
    *lambda += delta;
    for ((point, mass), gradient) in positions.iter_mut().zip(inverse_mass).zip(gradients) {
        *point += gradient * (mass * delta);
    }
}

fn triangle_sphere_overlap(
    [a, b, c]: [Vec3; 3],
    center: Vec3,
    radius: f64,
) -> Option<(Vec3, [f64; 3], f64)> {
    let axes = [
        (a.x, b.x, c.x, center.x),
        (a.y, b.y, c.y, center.y),
        (a.z, b.z, c.z, center.z),
    ];
    if axes
        .into_iter()
        .any(|(a, b, c, p)| p < a.min(b).min(c) - radius || p > a.max(b).max(c) + radius)
    {
        return None;
    }
    let (point, barycentric) = closest_triangle_point(a, b, c, center);
    let overlap = radius - (point - center).length();
    (overlap > 0.0).then_some((point, barycentric, overlap))
}

fn triangle_separation_normal([a, b, c]: [Vec3; 3], previous_offset: Vec3) -> Vec3 {
    if let Some(normal) = (b - a).cross(c - a).normalized() {
        return if normal.dot(previous_offset) < 0.0 {
            -normal
        } else {
            normal
        };
    }
    // A collapsed triangle still represents an edge or a point. Project an edge
    // perpendicular to itself even when the old contact lies along that edge.
    let longest = [b - a, c - b, a - c]
        .into_iter()
        .max_by(|a, b| a.length_squared().total_cmp(&b.length_squared()))
        .unwrap();
    perpendicular_to_edge(longest, previous_offset)
}

fn perpendicular_to_edge(edge: Vec3, previous_offset: Vec3) -> Vec3 {
    if let Some(tangent) = edge.normalized() {
        let side = previous_offset - tangent * previous_offset.dot(tangent);
        let axis = if tangent.x.abs() < 0.8 {
            Vec3::X
        } else {
            Vec3::Y
        };
        side.normalized()
            .or_else(|| tangent.cross(axis).normalized())
            .unwrap_or(Vec3::Z)
    } else {
        previous_offset.normalized().unwrap_or(Vec3::Z)
    }
}

fn tangential_part(displacement: Vec3, normal: Vec3) -> Vec3 {
    displacement - normal * displacement.dot(normal)
}

fn weighted_point(points: [Vec3; 3], weights: [f64; 3]) -> Vec3 {
    points
        .into_iter()
        .zip(weights)
        .fold(Vec3::ZERO, |p, (vertex, weight)| p + vertex * weight)
}

fn intersection_side(normal: Vec3, previous_offset: Vec3, current_offset: Vec3) -> Vec3 {
    let previous_side = previous_offset.dot(normal);
    if previous_side < 0.0 || (previous_side == 0.0 && current_offset.dot(normal) < 0.0) {
        -normal
    } else {
        normal
    }
}

struct FaceContact {
    weights: [f64; 3],
    normal: Vec3,
    overlap: f64,
    shift_limit: f64,
    friction: f64,
    displacement: Vec3,
}

type MeshNormalMultipliers = BTreeMap<(usize, usize, usize), f64>;

#[derive(Clone, Debug)]
struct ClothSelfContact {
    edges: Vec<[usize; 2]>,
    candidates: ClothContactCandidates,
    friction: f64,
}

impl ClothSelfContact {
    fn new(triangles: &[[usize; 3]]) -> Self {
        let edges: BTreeSet<_> = triangles
            .iter()
            .flat_map(|&[a, b, c]| [(a, b), (b, c), (c, a)].map(|(a, b)| [a.min(b), a.max(b)]))
            .collect();
        let edges: Vec<_> = edges.into_iter().collect();
        let candidates = ClothContactCandidates::default();
        Self {
            edges,
            candidates,
            friction: 0.0,
        }
    }
}

struct SelfContactWitness {
    vertices: [usize; 4],
    weights: [f64; 4],
    normal: Vec3,
    overlap: f64,
}

impl SelfContactWitness {
    fn vertex_face(
        vertex: usize,
        face: [usize; 3],
        positions: &[Vec3],
        previous: &[Vec3],
        gap: f64,
    ) -> Option<Self> {
        let points = face.map(|index| positions[index]);
        let (surface, barycentric) =
            closest_triangle_point(points[0], points[1], points[2], positions[vertex]);
        let offset = positions[vertex] - surface;
        if offset.length() >= gap || !offset.is_finite() {
            return None;
        }
        let old_surface = weighted_point(face.map(|index| previous[index]), barycentric);
        let old_offset = previous[vertex] - old_surface;
        let normal = offset
            .normalized()
            .unwrap_or_else(|| triangle_separation_normal(points, old_offset));
        let normal = intersection_side(normal, old_offset, offset);
        Some(Self {
            vertices: [vertex, face[0], face[1], face[2]],
            weights: [1.0, -barycentric[0], -barycentric[1], -barycentric[2]],
            normal,
            overlap: gap - offset.dot(normal),
        })
    }

    fn edge_edge(
        first: [usize; 2],
        second: [usize; 2],
        positions: &[Vec3],
        previous: &[Vec3],
        gap: f64,
    ) -> Option<Self> {
        let [a, b] = first.map(|index| positions[index]);
        let [c, d] = second.map(|index| positions[index]);
        let (s, t) = closest_segment_pair(a, b, c, d);
        // Endpoint pairs are covered by vertex-face tests against incident faces.
        if !(0.0 < s && s < 1.0 && 0.0 < t && t < 1.0) {
            return None;
        }
        let offset = (a + (b - a) * s) - (c + (d - c) * t);
        if offset.length() >= gap || !offset.is_finite() {
            return None;
        }
        let [old_a, old_b] = first.map(|index| previous[index]);
        let [old_c, old_d] = second.map(|index| previous[index]);
        let old_offset = (old_a + (old_b - old_a) * s) - (old_c + (old_d - old_c) * t);
        let normal = offset.normalized().unwrap_or_else(|| {
            (b - a)
                .cross(d - c)
                .normalized()
                .unwrap_or_else(|| perpendicular_to_edge(b - a, old_offset))
        });
        let normal = intersection_side(normal, old_offset, offset);
        Some(Self {
            vertices: [first[0], first[1], second[0], second[1]],
            weights: [1.0 - s, s, t - 1.0, -t],
            normal,
            overlap: gap - offset.dot(normal),
        })
    }

    fn tangential_multiplier(
        &self,
        positions: &[Vec3],
        previous: &[Vec3],
        friction: f64,
        inverse_effective_mass: f64,
        normal_multiplier: f64,
    ) -> Option<Vec3> {
        let displacement = self
            .vertices
            .into_iter()
            .zip(self.weights)
            .filter(|&(_, weight)| weight != 0.0)
            .fold(Vec3::ZERO, |relative, (vertex, weight)| {
                relative + (positions[vertex] - previous[vertex]) * weight
            });
        let tangent = tangential_part(displacement, self.normal);
        let slip = tangent.x.hypot(tangent.y).hypot(tangent.z);
        if slip == 0.0 || !slip.is_finite() {
            return None;
        }
        // Limit this increment by the normal multiplier actually applied
        // on this visit, including the near-pin motion cap.
        let magnitude = (slip / inverse_effective_mass).min(friction * normal_multiplier);
        (magnitude > 0.0 && magnitude.is_finite()).then(|| -tangent / slip * magnitude)
    }

    fn project(
        self,
        positions: &mut [Vec3],
        previous: &[Vec3],
        inverse_mass: &[f64],
        touched: &mut [bool],
        gap: f64,
        friction: f64,
    ) {
        let coefficients =
            std::array::from_fn::<_, 4, _>(|i| inverse_mass[self.vertices[i]] * self.weights[i]);
        let inverse_effective_mass = coefficients
            .iter()
            .zip(self.weights)
            .map(|(coefficient, weight)| coefficient * weight)
            .sum::<f64>();
        if inverse_effective_mass <= 0.0 || !inverse_effective_mass.is_finite() {
            return;
        }
        let largest_coefficient = coefficients.iter().map(|a| a.abs()).fold(0.0, f64::max);
        // Retain the mass ratios when a nearly pinned contact raises the effective mass.
        let multiplier =
            (self.overlap / inverse_effective_mass).min(2.0 * gap / largest_coefficient);
        if multiplier <= 0.0 || !multiplier.is_finite() {
            return;
        }
        let tangent = if friction > 0.0 {
            self.tangential_multiplier(
                positions,
                previous,
                friction,
                inverse_effective_mass,
                multiplier,
            )
        } else {
            None
        };
        for (vertex, coefficient) in self.vertices.into_iter().zip(coefficients) {
            if coefficient != 0.0 {
                positions[vertex] += self.normal * (multiplier * coefficient);
                if let Some(tangent) = tangent {
                    positions[vertex] += tangent * coefficient;
                }
                touched[vertex] = true;
            }
        }
    }
}

/// A deformable triangle sheet with prescribed vertex anchors and static obstacle contact.
#[derive(Clone, Debug)]
pub struct Cloth {
    rest: Vec<Vec3>,
    triangles: Vec<[usize; 3]>,
    positions: Vec<Vec3>,
    velocities: Vec<Vec3>,
    pub(crate) held_forces: VertexForces,
    inverse_mass: Vec<f64>,
    anchors: Vec<Option<Vec3>>,
    membrane: Vec<Membrane>,
    hinges: Vec<Hinge>,
    previous: Vec<Vec3>,
    start_positions: Vec<Vec3>,
    start_velocities: Vec<Vec3>,
    touched: Vec<bool>,
    material: ClothMaterial,
    self_contact: Option<ClothSelfContact>,
    weave: Option<Weave>,
    membrane_scales: Option<MembraneScales>,
}

impl Cloth {
    pub fn new(
        positions: Vec<Vec3>,
        triangles: Vec<[usize; 3]>,
        pinned: &[usize],
        material: ClothMaterial,
    ) -> Result<Self, String> {
        material.validate()?;
        if triangles.is_empty() || positions.iter().any(|p| !p.is_finite()) {
            return Err("cloth needs triangles and finite rest vertices".into());
        }
        let vertex_count = positions.len();
        let mut mass = vec![0.0; vertex_count];
        let mut membrane = Vec::with_capacity(triangles.len());
        let mut hinges = Vec::new();
        let mut edges = BTreeMap::new();
        let mut faces = BTreeSet::new();
        for &[a, b, c] in &triangles {
            if [a, b, c].iter().any(|&i| i >= vertex_count) || a == b || b == c || c == a {
                return Err(format!("invalid cloth triangle [{a}, {b}, {c}]"));
            }
            let mut face = [a, b, c];
            face.sort_unstable();
            if !faces.insert(face) {
                return Err(format!("duplicate cloth triangle {face:?}"));
            }
            let (triangle, area) = Membrane::new([a, b, c], &positions, material)?;
            membrane.push(triangle);
            for i in [a, b, c] {
                mass[i] += material.area_density * (area / 3.0);
            }
            for (i, j, opposite) in [(a, b, c), (b, c, a), (c, a, b)] {
                let i0 = i.min(j);
                let i1 = i.max(j);
                match edges.entry((i0, i1)) {
                    Entry::Vacant(entry) => {
                        entry.insert(Some((opposite, area)));
                    }
                    Entry::Occupied(mut entry) => {
                        let (other, other_area) = entry
                            .get_mut()
                            .take()
                            .ok_or_else(|| format!("nonmanifold cloth edge [{i0}, {i1}]"))?;
                        let vertices = [i0, i1, other, opposite];
                        let (rest_angle, _) = Hinge::geometry(vertices.map(|v| positions[v]))
                            .ok_or_else(|| format!("degenerate rest hinge {vertices:?}"))?;
                        let edge_length_squared = (positions[i1] - positions[i0]).length_squared();
                        let compliance = material.bend_compliance
                            * ((area + other_area) / edge_length_squared)
                            / 3.0;
                        if !compliance.is_finite() || !rest_angle.is_finite() {
                            return Err(format!("invalid rest hinge scale {vertices:?}"));
                        }
                        hinges.push(Hinge {
                            vertices,
                            rest_angle,
                            compliance,
                            alpha: 0.0,
                            lambda: 0.0,
                        });
                    }
                }
            }
        }

        let mut inverse_mass: Vec<f64> = mass.into_iter().map(f64::recip).collect();
        if inverse_mass
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
        {
            return Err("every cloth vertex needs positive finite mass from a triangle".into());
        }
        let mut anchors = vec![None; vertex_count];
        for &index in pinned {
            let rest = *positions
                .get(index)
                .ok_or_else(|| format!("invalid cloth anchor {index}"))?;
            inverse_mass[index] = 0.0;
            anchors[index] = Some(rest);
        }
        Ok(Self {
            rest: positions.clone(),
            triangles,
            positions,
            velocities: vec![Vec3::ZERO; vertex_count],
            held_forces: VertexForces::default(),
            inverse_mass,
            anchors,
            membrane,
            hinges,
            previous: vec![Vec3::ZERO; vertex_count],
            start_positions: vec![Vec3::ZERO; vertex_count],
            start_velocities: vec![Vec3::ZERO; vertex_count],
            touched: vec![false; vertex_count],
            material,
            self_contact: None,
            weave: None,
            membrane_scales: None,
        })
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
    pub fn triangles(&self) -> &[[usize; 3]] {
        &self.triangles
    }

    pub fn material(&self) -> ClothMaterial {
        self.material
    }

    /// Set one rest UV pair per vertex and the positive weft compliance ratio.
    /// Warp follows increasing U at fixed V, and weft is perpendicular in the
    /// rest tangent plane. Both axes use the rest geometry as their strain reference.
    pub fn set_weave(
        &mut self,
        uv: Arc<[[f64; 2]]>,
        weft_compliance_ratio: f64,
    ) -> Result<(), String> {
        let prepared = self.prepare_weave(uv, weft_compliance_ratio)?;
        self.commit_weave(prepared);
        Ok(())
    }

    /// Return the current rest UV pairs and weft-to-warp compliance ratio.
    pub fn weave(&self) -> Option<(&[[f64; 2]], f64)> {
        self.weave
            .as_ref()
            .map(|weave| (weave.uv.as_ref(), weave.weft_compliance_ratio))
    }

    /// Restore the default membrane while preserving positions, velocities, and loads.
    pub fn clear_weave(&mut self) {
        if let Some(weave) = self.weave.take() {
            for (triangle, &legacy) in self.membrane.iter_mut().zip(weave.legacy_weights.iter()) {
                triangle.weights = legacy;
            }
        }
    }

    pub(crate) fn prepare_weave(
        &self,
        uv: Arc<[[f64; 2]]>,
        weft_compliance_ratio: f64,
    ) -> Result<PreparedWeave, String> {
        PreparedWeave::new(self, uv, weft_compliance_ratio)
    }

    pub(crate) fn commit_weave(&mut self, prepared: PreparedWeave) {
        debug_assert_eq!(self.membrane.len(), prepared.weights.len());
        for (triangle, weights) in self.membrane.iter_mut().zip(prepared.weights) {
            triangle.weights = weights;
        }
        self.weave = Some(prepared.settings);
    }

    /// Set positive stretch and shear compliance multipliers in triangle order.
    /// Stretch scales both axes of the active weave. Live state is preserved.
    pub fn set_membrane_scales(&mut self, scales: Arc<[[f64; 2]]>) -> Result<(), String> {
        let prepared = self.prepare_membrane_scales(scales)?;
        self.commit_membrane_scales(prepared);
        Ok(())
    }

    /// Return the authored stretch and shear compliance multipliers, if set.
    pub fn membrane_scales(&self) -> Option<&[[f64; 2]]> {
        self.membrane_scales
            .as_ref()
            .map(|scales| scales.authored.as_ref())
    }

    /// Restore base membrane compliances while preserving live state and weave.
    /// The active weave must have a representable weft compliance without the map.
    pub fn clear_membrane_scales(&mut self) -> Result<(), String> {
        let prepared = self.prepare_clear_membrane_scales()?;
        self.commit_membrane_scales(prepared);
        Ok(())
    }

    pub(crate) fn prepare_membrane_scales(
        &self,
        scales: Arc<[[f64; 2]]>,
    ) -> Result<PreparedMembraneScales, String> {
        PreparedMembraneScales::new(self, scales)
    }

    pub(crate) fn prepare_clear_membrane_scales(&self) -> Result<PreparedMembraneScales, String> {
        PreparedMembraneScales::clear(self)
    }

    pub(crate) fn commit_membrane_scales(&mut self, prepared: PreparedMembraneScales) {
        self.membrane_scales = prepared.scales;
    }

    /// Enable discrete frictionless vertex–face and edge–edge self-contact.
    /// The gap is twice the material's collision radius. Faces containing the
    /// tested vertex and edges sharing an endpoint are excluded.
    /// This narrow-band method detects separation at the sampled geometry.
    pub fn set_self_contact(&mut self, enabled: bool) {
        if enabled {
            self.self_contact
                .get_or_insert_with(|| ClothSelfContact::new(&self.triangles))
                .friction = 0.0;
        } else {
            self.self_contact = None;
        }
    }

    /// Enable cloth self-contact with a finite nonnegative Coulomb coefficient.
    /// Each tangential correction is bounded by the accompanying normal
    /// correction and uses relative motion since the start of the substep.
    pub fn set_self_contact_friction(&mut self, friction: f64) -> Result<(), String> {
        self.validate_self_contact_friction(friction)?;
        self.self_contact
            .get_or_insert_with(|| ClothSelfContact::new(&self.triangles))
            .friction = friction;
        Ok(())
    }

    pub(crate) fn validate_self_contact_friction(&self, friction: f64) -> Result<(), String> {
        if !friction.is_finite() || friction < 0.0 {
            return Err("cloth self-contact friction must be finite and nonnegative".into());
        }
        self.validate_self_contact_gap()
    }

    #[cfg(test)]
    pub(crate) fn self_contact_friction(&self) -> Option<f64> {
        self.self_contact
            .as_ref()
            .map(|workspace| workspace.friction)
    }

    /// Set the target of a prescribed vertex for the end of the next step.
    pub fn set_anchor(&mut self, vertex: usize, target: Vec3) -> Result<(), String> {
        if !target.is_finite() {
            return Err("cloth anchor target must be finite".into());
        }
        let anchor = self
            .anchors
            .get_mut(vertex)
            .and_then(Option::as_mut)
            .ok_or_else(|| format!("vertex {vertex} is not a cloth anchor"))?;
        *anchor = target;
        Ok(())
    }

    /// Apply an impulse in N·s to a dynamic vertex.
    pub fn apply_impulse(&mut self, vertex: usize, impulse: Vec3) -> Result<(), String> {
        let inverse_mass = *self
            .inverse_mass
            .get(vertex)
            .ok_or_else(|| format!("invalid cloth vertex {vertex}"))?;
        if inverse_mass == 0.0 {
            return Err("cannot apply an impulse to a pinned cloth vertex".into());
        }
        let next = self.velocities[vertex] + impulse * inverse_mass;
        if !next.is_finite() {
            return Err("cloth impulse produced a nonfinite velocity".into());
        }
        self.velocities[vertex] = next;
        Ok(())
    }

    /// Restore rest geometry and original anchor targets, and clear held forces.
    pub fn reset(&mut self) {
        self.positions.copy_from_slice(&self.rest);
        self.velocities.fill(Vec3::ZERO);
        self.held_forces.clear();
        self.touched.fill(false);
        for (anchor, &point) in self.anchors.iter_mut().zip(&self.rest) {
            if let Some(target) = anchor {
                *target = point;
            }
        }
    }

    /// Restore the rest geometry and anchors with a new material. An invalid
    /// material or derived mass leaves the entire cloth state unchanged.
    pub fn reset_with_material(&mut self, material: ClothMaterial) -> Result<(), String> {
        *self = self.rebuild_with_material(material)?;
        Ok(())
    }

    pub(crate) fn rebuild_with_material(&self, material: ClothMaterial) -> Result<Self, String> {
        let pins: Vec<_> = self
            .anchors
            .iter()
            .enumerate()
            .filter_map(|(index, anchor)| anchor.is_some().then_some(index))
            .collect();
        let mut cloth = Self::new(self.rest.clone(), self.triangles.clone(), &pins, material)?;
        if let Some(scales) = &self.membrane_scales {
            cloth.set_membrane_scales(Arc::clone(&scales.authored))?;
        }
        if let Some(weave) = &self.weave {
            cloth.set_weave(Arc::clone(&weave.uv), weave.weft_compliance_ratio)?;
        }
        if let Some(workspace) = &self.self_contact {
            cloth.validate_self_contact_gap()?;
            cloth.self_contact = Some(ClothSelfContact {
                edges: workspace.edges.clone(),
                candidates: ClothContactCandidates::default(),
                friction: workspace.friction,
            });
        }
        Ok(cloth)
    }

    fn validate_self_contact_gap(&self) -> Result<(), String> {
        if !(4.0 * self.material.collision_radius).is_finite() {
            return Err(
                "cloth self-contact distance is outside the supported numerical range".into(),
            );
        }
        Ok(())
    }

    pub fn step(
        &mut self,
        config: StepConfig,
        colliders: &[Collider],
    ) -> Result<ClothDiagnostics, String> {
        self.step_with_meshes(config, colliders, &[])
    }

    /// Advance against analytic obstacles and mesh surfaces at the supplied pose.
    /// Mesh contact is discrete and two-sided, with a separation band equal to the
    /// material's collision radius. Normal compliance allows compression of this band.
    /// The normal multiplier is carried across solver sweeps within each substep.
    /// Mesh velocity contributes to tangential slip while the pose is held fixed.
    pub fn step_with_meshes(
        &mut self,
        config: StepConfig,
        colliders: &[Collider],
        meshes: &[MeshCollider],
    ) -> Result<ClothDiagnostics, String> {
        config.validate()?;
        if colliders
            .iter()
            .filter_map(|collider| collider.sphere_data())
            .any(|(_, radius)| !(radius + self.material.collision_radius).is_finite())
        {
            return Err("cloth sphere radius plus contact margin must be finite".into());
        }
        if self.self_contact.is_some() {
            self.validate_self_contact_gap()?;
        }
        let h = config.dt / config.substeps as f64;
        let inverse_h_squared = (h * h).recip();
        if meshes
            .iter()
            .any(|mesh| !(mesh.normal_compliance() * inverse_h_squared).is_finite())
        {
            return Err(
                "cloth mesh compliance divided by substep duration squared must be finite".into(),
            );
        }
        let decay = (-config.damping * h).exp();
        let gravity_step = config.gravity * h;
        let mut mesh_multipliers = MeshNormalMultipliers::new();
        self.start_positions.copy_from_slice(&self.positions);
        self.start_velocities.copy_from_slice(&self.velocities);
        let weft_compliance_ratio = self.weave.as_ref().map(|weave| weave.weft_compliance_ratio);
        if let Some(scales) = &self.membrane_scales {
            for (triangle, &compliance) in self.membrane.iter_mut().zip(scales.resolved.iter()) {
                triangle.prepare_with_compliance(h, weft_compliance_ratio, compliance);
            }
        } else {
            for triangle in &mut self.membrane {
                triangle.prepare(h, weft_compliance_ratio);
            }
        }
        for hinge in &mut self.hinges {
            hinge.prepare(h);
        }

        for remaining in (1..=config.substeps).rev() {
            self.previous.copy_from_slice(&self.positions);
            NodalMotion {
                positions: &mut self.positions,
                velocities: &mut self.velocities,
                anchors: &self.anchors,
                inverse_mass: &self.inverse_mass,
            }
            .predict(&self.held_forces, gravity_step, decay, h, remaining);
            for triangle in &mut self.membrane {
                triangle.lambda.fill(0.0);
            }
            for hinge in &mut self.hinges {
                hinge.lambda = 0.0;
            }
            self.touched.fill(false);
            mesh_multipliers.clear();

            for _ in 0..config.iterations {
                for triangle in &mut self.membrane {
                    triangle.project(&mut self.positions, &self.inverse_mass);
                }
                for hinge in &mut self.hinges {
                    hinge.project(&mut self.positions, &self.inverse_mass);
                }
                self.project_contact(colliders);
                self.project_sphere_faces(colliders);
                if let Err(error) =
                    self.project_mesh_faces(meshes, h, inverse_h_squared, &mut mesh_multipliers)
                {
                    self.restore_step();
                    return Err(error);
                }
                self.project_self_contacts();
            }
            for index in 0..self.positions.len() {
                self.velocities[index] = (self.positions[index] - self.previous[index]) / h;
            }
            if self
                .positions
                .iter()
                .chain(&self.velocities)
                .any(|p| !p.is_finite())
            {
                self.restore_step();
                return Err("cloth integration produced a nonfinite state".into());
            }
        }
        let mut report = self.diagnostics_without_self_contact(colliders, meshes);
        if let Some(workspace) = &mut self.self_contact {
            report.max_penetration = report.max_penetration.max(Self::self_contact_overlap(
                &self.positions,
                &self.triangles,
                &workspace.edges,
                2.0 * self.material.collision_radius,
                &mut workspace.candidates,
            ));
        }
        Ok(report)
    }

    fn restore_step(&mut self) {
        self.positions.copy_from_slice(&self.start_positions);
        self.velocities.copy_from_slice(&self.start_velocities);
        self.touched.fill(false);
    }

    fn project_contact(&mut self, colliders: &[Collider]) {
        if colliders.is_empty() {
            return;
        }
        for (index, point) in self.positions.iter_mut().enumerate() {
            if self.inverse_mass[index] == 0.0 {
                continue;
            }
            for collider in colliders {
                if let Some((hit, _)) = collider.sphere_sweep(
                    self.previous[index],
                    *point,
                    self.material.collision_radius,
                ) {
                    *point = hit;
                    self.touched[index] = true;
                }
                let (distance, normal) = collider.signed_distance_and_normal(*point);
                let correction = self.material.collision_radius - distance;
                if correction > 0.0 {
                    *point += normal * correction;
                    self.touched[index] = true;
                    let displacement = *point - self.previous[index];
                    let tangential = tangential_part(displacement, normal);
                    let slip = tangential.length();
                    if slip > 0.0 {
                        let friction = (collider.friction() * correction).min(slip);
                        *point -= tangential * (friction / slip);
                    }
                }
            }
        }
    }

    fn project_sphere_faces(&mut self, colliders: &[Collider]) {
        for collider in colliders {
            let Some((center, radius)) = collider.sphere_data() else {
                continue;
            };
            let radius = radius + self.material.collision_radius;
            for triangle in 0..self.triangles.len() {
                let vertices = self.triangles[triangle];
                let points = vertices.map(|index| self.positions[index]);
                let Some((point, weights, overlap)) =
                    triangle_sphere_overlap(points, center, radius)
                else {
                    continue;
                };

                let previous_point =
                    weighted_point(vertices.map(|index| self.previous[index]), weights);
                let normal = (point - center)
                    .normalized()
                    .unwrap_or_else(|| triangle_separation_normal(points, previous_point - center));
                self.project_face_contact(
                    vertices,
                    FaceContact {
                        weights,
                        normal,
                        overlap,
                        shift_limit: radius,
                        friction: collider.friction(),
                        displacement: point - previous_point,
                    },
                    0.0,
                    0.0,
                );
            }
        }
    }

    fn project_mesh_faces(
        &mut self,
        meshes: &[MeshCollider],
        h: f64,
        inverse_h_squared: f64,
        multipliers: &mut MeshNormalMultipliers,
    ) -> Result<(), String> {
        for (mesh_index, mesh) in meshes.iter().enumerate() {
            let scaled_compliance = mesh.normal_compliance() * inverse_h_squared;
            let friction = mesh.friction();
            for triangle in 0..self.triangles.len() {
                let vertices = self.triangles[triangle];
                let points = vertices.map(|index| self.positions[index]);
                let Some(hit) = mesh
                    .nearest_triangle(points, self.material.collision_radius)
                    .or_else(|| {
                        // A contact still carrying normal load can unload after another
                        // constraint has moved it outside the separation band.
                        (scaled_compliance > 0.0
                            && multipliers
                                .range(
                                    (mesh_index, triangle, 0)..=(mesh_index, triangle, usize::MAX),
                                )
                                .next()
                                .is_some())
                        .then(|| mesh.nearest_triangle(points, f64::INFINITY))
                        .flatten()
                    })
                else {
                    continue;
                };
                let key = (mesh_index, triangle, hit.triangle);
                let previous = if scaled_compliance > 0.0 {
                    multipliers.get(&key).copied().unwrap_or(0.0)
                } else {
                    0.0
                };
                let overlap = self.material.collision_radius - hit.distance;
                if overlap <= 0.0 && previous == 0.0 {
                    continue;
                }
                let weights = hit.primitive_weights;
                let previous_point =
                    weighted_point(vertices.map(|index| self.previous[index]), weights);
                let normal = (hit.primitive_point - hit.mesh_point)
                    .normalized()
                    .unwrap_or_else(|| {
                        let centroid = (points[0] + points[1] + points[2]) / 3.0;
                        intersection_side(
                            hit.normal,
                            previous_point - hit.mesh_point,
                            centroid - hit.mesh_point,
                        )
                    });
                let mut displacement = hit.primitive_point - previous_point;
                if friction > 0.0 {
                    displacement -= mesh.velocity_at(hit.mesh_point) * h;
                    if !displacement.is_finite() {
                        return Err(
                            "cloth mesh relative contact displacement became nonfinite".into()
                        );
                    }
                }
                let updated = self.project_face_contact(
                    vertices,
                    FaceContact {
                        weights,
                        normal,
                        overlap,
                        shift_limit: self.material.collision_radius,
                        friction,
                        displacement,
                    },
                    scaled_compliance,
                    previous,
                );
                if scaled_compliance > 0.0 {
                    if updated > 0.0 {
                        multipliers.insert(key, updated);
                    } else {
                        multipliers.remove(&key);
                    }
                }
            }
        }
        Ok(())
    }

    fn project_face_contact(
        &mut self,
        vertices: [usize; 3],
        contact: FaceContact,
        scaled_compliance: f64,
        previous: f64,
    ) -> f64 {
        // Holding the minimizing barycentric coordinates fixed gives the
        // distance gradient w_i * normal for each vertex.
        let shares =
            std::array::from_fn::<_, 3, _>(|i| self.inverse_mass[vertices[i]] * contact.weights[i]);
        let inverse_effective_mass = shares
            .iter()
            .zip(contact.weights)
            .map(|(share, weight)| share * weight)
            .sum::<f64>();
        if inverse_effective_mass <= 0.0 || !inverse_effective_mass.is_finite() {
            return previous;
        }
        let max_share = shares.into_iter().fold(0.0, f64::max);
        // Near an immovable vertex the effective mass can be arbitrarily large.
        // Limit one normal correction to the local obstacle or contact-band scale.
        let limit = contact.shift_limit / max_share;
        // XPBD with C = distance - radius >= 0. Clamp the total multiplier to
        // nonnegative so the contact can unload without pulling on the cloth.
        let update = (contact.overlap - scaled_compliance * previous)
            / (inverse_effective_mass + scaled_compliance);
        let multiplier = update.max(-previous).clamp(-limit, limit);
        let normal_shift = multiplier * inverse_effective_mass;
        if normal_shift == 0.0 || !normal_shift.is_finite() {
            return previous;
        }
        let tangent = tangential_part(contact.displacement, contact.normal);
        let slip = tangent.length();
        let direction = if normal_shift > 0.0 && slip > 0.0 && slip.is_finite() {
            contact.normal - (tangent / slip) * (slip / normal_shift).min(contact.friction)
        } else {
            contact.normal
        };
        for (index, share) in vertices.into_iter().zip(shares) {
            if share > 0.0 {
                self.positions[index] += direction * (multiplier * share);
                self.touched[index] = true;
            }
        }
        (previous + multiplier).max(0.0)
    }

    fn project_self_contacts(&mut self) {
        let Some(workspace) = &mut self.self_contact else {
            return;
        };
        let gap = 2.0 * self.material.collision_radius;
        if gap == 0.0 {
            return;
        }
        workspace
            .candidates
            .update(&self.positions, &self.triangles, &workspace.edges, gap);
        for &[vertex, face] in &workspace.candidates.vertex_faces {
            if let Some(contact) = SelfContactWitness::vertex_face(
                vertex,
                self.triangles[face],
                &self.positions,
                &self.previous,
                gap,
            ) {
                contact.project(
                    &mut self.positions,
                    &self.previous,
                    &self.inverse_mass,
                    &mut self.touched,
                    gap,
                    workspace.friction,
                );
            }
        }
        for &[first, second] in &workspace.candidates.edge_pairs {
            if let Some(contact) = SelfContactWitness::edge_edge(
                workspace.edges[first],
                workspace.edges[second],
                &self.positions,
                &self.previous,
                gap,
            ) {
                contact.project(
                    &mut self.positions,
                    &self.previous,
                    &self.inverse_mass,
                    &mut self.touched,
                    gap,
                    workspace.friction,
                );
            }
        }
    }

    fn self_contact_overlap(
        positions: &[Vec3],
        triangles: &[[usize; 3]],
        edges: &[[usize; 2]],
        gap: f64,
        candidates: &mut ClothContactCandidates,
    ) -> f64 {
        if gap == 0.0 || !gap.is_finite() {
            return 0.0;
        }
        candidates.update(positions, triangles, edges, gap);
        let vertex_face = candidates
            .vertex_faces
            .iter()
            .filter_map(|&[vertex, face]| {
                SelfContactWitness::vertex_face(vertex, triangles[face], positions, positions, gap)
            });
        let edge_edge = candidates.edge_pairs.iter().filter_map(|&[first, second]| {
            SelfContactWitness::edge_edge(edges[first], edges[second], positions, positions, gap)
        });
        vertex_face
            .chain(edge_edge)
            .fold(0.0, |overlap, witness| overlap.max(witness.overlap))
    }

    pub fn diagnostics(&self, colliders: &[Collider]) -> ClothDiagnostics {
        self.diagnostics_with_meshes(colliders, &[])
    }

    /// Measure the current cloth shape and residual analytic and mesh contacts.
    pub fn diagnostics_with_meshes(
        &self,
        colliders: &[Collider],
        meshes: &[MeshCollider],
    ) -> ClothDiagnostics {
        let mut report = self.diagnostics_without_self_contact(colliders, meshes);
        if let Some(workspace) = &self.self_contact {
            report.max_penetration = report.max_penetration.max(Self::self_contact_overlap(
                &self.positions,
                &self.triangles,
                &workspace.edges,
                2.0 * self.material.collision_radius,
                &mut ClothContactCandidates::default(),
            ));
        }
        report
    }

    fn diagnostics_without_self_contact(
        &self,
        colliders: &[Collider],
        meshes: &[MeshCollider],
    ) -> ClothDiagnostics {
        let mut report = ClothDiagnostics {
            contact_vertices: self.touched.iter().filter(|&&hit| hit).count(),
            ..ClothDiagnostics::default()
        };
        for triangle in &self.membrane {
            let [x, y] = triangle.deformation(&self.positions);
            let (m00, m11, m01) = (x.length_squared(), y.length_squared(), x.dot(y));
            let mean = (m00 + m11) * 0.5;
            let difference = ((m00 - m11) * 0.5).hypot(m01);
            let principal = [mean + difference, mean - difference];
            for stretch_squared in principal {
                let stretch = stretch_squared.max(0.0).sqrt();
                report.max_stretch_error = report.max_stretch_error.max((stretch - 1.0).abs());
            }
            report.max_shear_error = report.max_shear_error.max(m01.abs());
        }
        for hinge in &self.hinges {
            if let Some((angle, _)) = Hinge::geometry(hinge.vertices.map(|i| self.positions[i])) {
                let error = Hinge::angle_error(angle, hinge.rest_angle).abs();
                report.max_bend_error_radians = report.max_bend_error_radians.max(error);
            }
        }
        for point in &self.positions {
            for collider in colliders {
                let (distance, _) = collider.signed_distance_and_normal(*point);
                report.max_penetration = report
                    .max_penetration
                    .max(self.material.collision_radius - distance);
            }
        }
        for collider in colliders {
            let Some((center, radius)) = collider.sphere_data() else {
                continue;
            };
            let radius = radius + self.material.collision_radius;
            for &vertices in &self.triangles {
                let points = vertices.map(|index| self.positions[index]);
                if let Some((_, _, overlap)) = triangle_sphere_overlap(points, center, radius) {
                    report.max_penetration = report.max_penetration.max(overlap);
                }
            }
        }
        for mesh in meshes {
            for &vertices in &self.triangles {
                let points = vertices.map(|index| self.positions[index]);
                if let Some(hit) = mesh.nearest_triangle(points, self.material.collision_radius) {
                    report.max_penetration = report
                        .max_penetration
                        .max(self.material.collision_radius - hit.distance);
                }
            }
        }
        report
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TriangleMesh;
    use std::sync::Arc;

    fn patch(z: f64, pinned: &[usize]) -> Cloth {
        let points = vec![
            Vec3::new(0.0, 0.0, z),
            Vec3::new(0.2, 0.0, z),
            Vec3::new(0.0, 0.2, z),
            Vec3::new(0.2, 0.2, z),
        ];
        Cloth::new(
            points,
            vec![[0, 1, 2], [1, 3, 2]],
            pinned,
            ClothMaterial::default(),
        )
        .unwrap()
    }

    #[test]
    fn cloth_held_forces_use_lumped_mass_and_pins_keep_their_targets() {
        let mut cloth = patch(0.12, &[]);
        let rest = cloth.positions().to_vec();
        // The two 0.02 m² triangles share vertices one and two.
        let nodal_mass = 0.02 * ClothMaterial::default().area_density / 3.0;
        let acceleration = Vec3::new(1.25, -0.75, 3.0);
        let forces = [1.0, 2.0, 2.0, 1.0].map(|shares| acceleration * (nodal_mass * shares));
        cloth.set_vertex_forces(&forces).unwrap();
        let cfg = StepConfig {
            dt: 0.008,
            substeps: 4,
            gravity: Vec3::new(0.3, 0.5, -1.0),
            damping: 0.7,
            ..self_contact_config()
        };
        let h = cfg.dt / cfg.substeps as f64;
        let decay = (-cfg.damping * h).exp();
        let mut displacement = Vec3::ZERO;
        let mut velocity = Vec3::ZERO;
        for _ in 0..10 {
            for _ in 0..cfg.substeps {
                velocity = velocity * decay + (cfg.gravity + acceleration) * h;
                displacement += velocity * h;
            }
            cloth.step(cfg, &[]).unwrap();
            for (index, &initial) in rest.iter().enumerate() {
                assert!((cloth.positions()[index] - initial - displacement).length() < 1e-12);
                assert!((cloth.velocities()[index] - velocity).length() < 1e-11);
            }
        }

        let mut unloaded = patch(0.12, &[0]);
        let mut anchored = unloaded.clone();
        let pinned_only = [Vec3::Z * f64::MAX, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO];
        anchored.set_vertex_forces(&pinned_only).unwrap();
        let target = rest[0] + Vec3::Y * 0.004;
        unloaded.set_anchor(0, target).unwrap();
        anchored.set_anchor(0, target).unwrap();
        assert_eq!(unloaded.step(cfg, &[]), anchored.step(cfg, &[]));
        assert_eq!(anchored.positions(), unloaded.positions());
        assert_eq!(anchored.velocities(), unloaded.velocities());
        assert_eq!(anchored.vertex_forces(), Some(pinned_only.as_slice()));
        anchored.reset();
        assert_eq!(anchored.vertex_forces(), None);
    }

    #[test]
    fn material_reset_matches_fresh_cloth_and_preserves_self_contact_setting() {
        let mut cloth = patch(0.012, &[0]);
        cloth.set_self_contact(true);
        cloth.set_anchor(0, Vec3::new(0.01, 0.0, 0.02)).unwrap();
        cloth.apply_impulse(3, Vec3::X * 0.003).unwrap();
        let config = self_contact_config();
        cloth.step(config, &[]).unwrap();
        let old_positions = cloth.positions().to_vec();
        let old_velocities = cloth.velocities().to_vec();
        let old_anchors = cloth.anchors.clone();
        let collision_overflow = ClothMaterial {
            collision_radius: f64::MAX,
            ..cloth.material()
        };
        assert!(cloth.reset_with_material(collision_overflow).is_err());
        assert_eq!(cloth.positions(), &old_positions);
        assert_eq!(cloth.velocities(), &old_velocities);
        assert_eq!(cloth.anchors, old_anchors);
        assert_eq!(cloth.material(), ClothMaterial::default());

        let replacement = ClothMaterial {
            area_density: 0.51,
            stretch_compliance: 3.0e-5,
            shear_compliance: 4.0e-4,
            bend_compliance: 5.0,
            collision_radius: 0.003,
        };
        let mut fresh = Cloth::new(
            cloth.rest.clone(),
            cloth.triangles.clone(),
            &[0],
            replacement,
        )
        .unwrap();
        fresh.set_self_contact(true);
        cloth.reset_with_material(replacement).unwrap();
        assert_eq!(cloth.material(), replacement);
        assert_eq!(cloth.positions(), fresh.positions());
        assert_eq!(cloth.velocities(), fresh.velocities());
        assert_eq!(cloth.anchors, fresh.anchors);
        assert_eq!(cloth.inverse_mass, fresh.inverse_mass);
        assert_eq!(
            cloth.self_contact.as_ref().unwrap().edges,
            fresh.self_contact.as_ref().unwrap().edges
        );
        let ground = Collider::plane(Vec3::Z, 0.0, 0.2).unwrap();
        for _ in 0..15 {
            for model in [&mut cloth, &mut fresh] {
                model
                    .apply_impulse(3, Vec3::new(0.0, 0.0, -0.0008))
                    .unwrap();
            }
            assert_eq!(cloth.step(config, &[ground]), fresh.step(config, &[ground]));
            assert_eq!(cloth.positions(), fresh.positions());
            assert_eq!(cloth.velocities(), fresh.velocities());
        }
    }

    fn mesh_triangle(points: [Vec3; 3]) -> MeshCollider {
        let mesh = TriangleMesh::new(points.to_vec(), vec![[0, 1, 2]]).unwrap();
        MeshCollider::new(Arc::new(mesh), Vec3::ZERO, 0.0).unwrap()
    }

    fn self_contact_config() -> StepConfig {
        StepConfig {
            dt: 0.01,
            substeps: 1,
            iterations: 24,
            gravity: Vec3::ZERO,
            damping: 1.0,
        }
    }

    #[test]
    fn vertex_face_and_edge_edge_friction_stick_and_slide_against_moving_pins() {
        let gap = 0.1;
        for edge_edge in [false, true] {
            let (points, moving) = if edge_edge {
                (
                    [
                        Vec3::new(-1.0, 0.0, 0.05),
                        Vec3::new(1.0, 0.0, 0.05),
                        Vec3::new(0.0, -1.0, 0.0),
                        Vec3::new(0.0, 1.0, 0.0),
                    ],
                    2,
                )
            } else {
                (
                    [
                        Vec3::new(0.0, 0.0, 0.05),
                        Vec3::new(-1.0, -1.0, 0.0),
                        Vec3::new(1.0, -1.0, 0.0),
                        Vec3::new(0.0, 1.0, 0.0),
                    ],
                    1,
                )
            };
            let previous: [Vec3; 4] = std::array::from_fn(|index| {
                if index < moving {
                    points[index] - Vec3::X * 0.07 + Vec3::Z * 0.05
                } else {
                    points[index] - Vec3::X * 0.03
                }
            });
            let contact = || {
                if edge_edge {
                    SelfContactWitness::edge_edge([0, 1], [2, 3], &points, &previous, gap)
                } else {
                    SelfContactWitness::vertex_face(0, [1, 2, 3], &points, &previous, gap)
                }
                .unwrap()
            };
            for pinned_support in [false, true] {
                let mut inverse_mass = [0.5, 2.0, 1.25, 4.0];
                if pinned_support {
                    inverse_mass[moving..].fill(0.0);
                }
                for friction in [0.0, 0.25, 1.0] {
                    let witness = contact();
                    let weights = witness.weights;
                    let mut projected = points;
                    let mut touched = [false; 4];
                    witness.project(
                        &mut projected,
                        &previous,
                        &inverse_mass,
                        &mut touched,
                        gap,
                        friction,
                    );
                    let relative = (0..4).fold(Vec3::ZERO, |total, index| {
                        total + (projected[index] - previous[index]) * weights[index]
                    });
                    let expected_slip = (0.04_f64 - 0.05 * friction).max(0.0);
                    assert!((relative.x - expected_slip).abs() < 1e-14);
                    assert!(relative.y.abs() < 1e-14);
                    assert!(relative.z.abs() < 1e-14);
                    if pinned_support {
                        assert_eq!(&projected[moving..], &points[moving..]);
                        assert!(touched[moving..].iter().all(|&hit| !hit));
                    } else {
                        let impulse = (0..4).fold(Vec3::ZERO, |total, index| {
                            total + (projected[index] - points[index]) / inverse_mass[index]
                        });
                        assert!(impulse.length() < 1e-14, "{impulse:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn tangential_budget_uses_capped_unilateral_normal_increment() {
        let previous = [Vec3::ZERO; 4];
        let points = [Vec3::X * 0.01, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO];
        let mass = [0.0, 1.0, 0.0, 0.0];
        for overlap in [0.05, 0.0] {
            let witness = SelfContactWitness {
                vertices: [0, 1, 2, 3],
                weights: [1.0, -0.001, -0.999, 0.0],
                normal: Vec3::Z,
                overlap,
            };
            let mut projected = points;
            witness.project(&mut projected, &previous, &mass, &mut [false; 4], 0.1, 0.5);
            if overlap == 0.0 {
                assert_eq!(projected, points);
            } else {
                // The inverse effective mass is 1e-6. The normal motion cap
                // limits the only free vertex's shift to 0.2 m.
                assert!((projected[1].z + 0.2).abs() < 1e-14);
                assert!((projected[1].x - 0.1).abs() < 1e-14);
                assert_eq!(projected[0], points[0]);
            }
        }
    }

    #[test]
    fn free_layers_exchange_tangential_momentum_without_external_impulse() {
        let points = vec![
            Vec3::new(-0.2, -0.2, 0.0),
            Vec3::new(0.2, -0.2, 0.0),
            Vec3::new(0.0, 0.2, 0.0),
            Vec3::new(-0.04, -0.04, 0.004),
            Vec3::new(0.04, -0.04, 0.004),
            Vec3::new(0.0, 0.04, 0.004),
        ];
        let material = ClothMaterial {
            collision_radius: 0.003,
            ..ClothMaterial::default()
        };
        let mut sliding = Cloth::new(points, vec![[0, 1, 2], [3, 4, 5]], &[], material).unwrap();
        sliding.set_self_contact(true);
        for index in 0..6 {
            let velocity = if index < 3 {
                Vec3::new(-0.15, 0.0, 0.0)
            } else {
                Vec3::new(0.25, 0.0, -0.06)
            };
            sliding
                .apply_impulse(index, velocity / sliding.inverse_mass[index])
                .unwrap();
        }
        let momentum = |cloth: &Cloth| {
            cloth
                .velocities
                .iter()
                .zip(&cloth.inverse_mass)
                .fold(Vec3::ZERO, |total, (&velocity, &inverse_mass)| {
                    total + velocity / inverse_mass
                })
        };
        let initial_momentum = momentum(&sliding);
        let config = StepConfig {
            damping: 0.0,
            ..self_contact_config()
        };
        let mut friction = sliding.clone();
        friction.set_self_contact_friction(0.8).unwrap();
        assert!(friction.step(config, &[]).unwrap().contact_vertices > 0);
        assert!(sliding.step(config, &[]).unwrap().contact_vertices > 0);
        assert!((momentum(&friction) - initial_momentum).length() < 1e-12);
        let mean_x = |cloth: &Cloth, group: std::ops::Range<usize>| {
            group.map(|i| cloth.velocities()[i].x).sum::<f64>() / 3.0
        };
        assert!(mean_x(&friction, 0..3) > mean_x(&sliding, 0..3));
        assert!(mean_x(&friction, 3..6) < mean_x(&sliding, 3..6));
    }

    #[test]
    fn self_contact_friction_survives_resets_and_zero_matches_legacy() {
        let mut cloth = patch(0.012, &[0]);
        for bad in [f64::NAN, f64::INFINITY, -0.25] {
            assert!(cloth.set_self_contact_friction(bad).is_err());
            assert_eq!(cloth.self_contact_friction(), None);
        }
        cloth.set_self_contact_friction(0.45).unwrap();
        let checkpoint = cloth.clone();
        assert!(cloth.set_self_contact_friction(f64::NAN).is_err());
        cloth.reset();
        assert_eq!(cloth.self_contact_friction(), Some(0.45));
        let material = ClothMaterial {
            area_density: 0.4,
            ..cloth.material()
        };
        cloth.reset_with_material(material).unwrap();
        assert_eq!(cloth.self_contact_friction(), Some(0.45));
        let invalid_gap = ClothMaterial {
            collision_radius: f64::MAX,
            ..material
        };
        assert!(cloth.reset_with_material(invalid_gap).is_err());
        assert_eq!(cloth.self_contact_friction(), Some(0.45));
        cloth.set_self_contact(true);
        assert_eq!(cloth.self_contact_friction(), Some(0.0));
        cloth.set_self_contact(false);
        assert_eq!(cloth.self_contact_friction(), None);
        assert_eq!(checkpoint.self_contact_friction(), Some(0.45));

        let points = vec![
            Vec3::new(-0.2, -0.2, 0.0),
            Vec3::new(0.2, -0.2, 0.0),
            Vec3::new(0.0, 0.2, 0.0),
            Vec3::new(-0.03, -0.03, 0.001),
            Vec3::new(0.03, -0.03, 0.001),
            Vec3::new(0.0, 0.03, 0.001),
        ];
        let mut legacy =
            Cloth::new(points, vec![[0, 1, 2], [3, 4, 5]], &[0, 1, 2], material).unwrap();
        let mut typed_zero = legacy.clone();
        legacy.set_self_contact(true);
        typed_zero.set_self_contact_friction(0.0).unwrap();
        for index in 3..6 {
            for model in [&mut legacy, &mut typed_zero] {
                model.apply_impulse(index, Vec3::X * 1e-5).unwrap();
            }
        }
        for _ in 0..8 {
            assert_eq!(
                legacy.step(self_contact_config(), &[]),
                typed_zero.step(self_contact_config(), &[])
            );
            let bits = |p: &Vec3| [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()];
            assert!(
                legacy
                    .positions()
                    .iter()
                    .map(bits)
                    .eq(typed_zero.positions().iter().map(bits))
            );
            assert!(
                legacy
                    .velocities()
                    .iter()
                    .map(bits)
                    .eq(typed_zero.velocities().iter().map(bits))
            );
        }
    }

    #[test]
    fn opt_in_vertex_face_contact_separates_layers_and_respects_pins() {
        let points = vec![
            Vec3::new(-0.2, -0.2, 0.0),
            Vec3::new(0.2, -0.2, 0.0),
            Vec3::new(0.0, 0.2, 0.0),
            Vec3::new(-0.03, -0.03, 0.001),
            Vec3::new(0.03, -0.03, 0.001),
            Vec3::new(0.0, 0.03, 0.001),
        ];
        let material = ClothMaterial {
            collision_radius: 0.003,
            ..ClothMaterial::default()
        };
        let mut cloth = Cloth::new(
            points.clone(),
            vec![[0, 1, 2], [3, 4, 5]],
            &[0, 1, 2],
            material,
        )
        .unwrap();
        let mut disabled = cloth.clone();
        assert_eq!(
            disabled
                .step(self_contact_config(), &[])
                .unwrap()
                .contact_vertices,
            0
        );
        assert_eq!(disabled.positions(), points);

        cloth.set_self_contact(true);
        assert!((cloth.diagnostics(&[]).max_penetration - 0.005).abs() < 1e-12);
        let report = cloth.step(self_contact_config(), &[]).unwrap();
        assert_eq!(&cloth.positions()[..3], &points[..3]);
        assert_eq!(report.contact_vertices, 3);
        assert!(report.max_penetration < 1e-12);
        assert!(
            cloth.positions()[3..]
                .iter()
                .all(|point| (point.z - 0.006).abs() < 1e-12)
        );
        cloth.reset();
        cloth.set_self_contact(false);
        assert_eq!(
            cloth
                .step(self_contact_config(), &[])
                .unwrap()
                .contact_vertices,
            0
        );
        assert_eq!(cloth.positions(), disabled.positions());
    }

    #[test]
    fn opt_in_edge_edge_contact_separates_crossed_interior_edges() {
        let points = vec![
            Vec3::new(-1.0, -0.02, 0.0),
            Vec3::new(1.0, -0.02, 0.0),
            Vec3::new(0.85, 0.02, 0.0),
            Vec3::new(-0.02, -1.0, 0.001),
            Vec3::new(-0.02, 1.0, 0.001),
            Vec3::new(0.02, 0.85, 0.001),
        ];
        let material = ClothMaterial {
            collision_radius: 0.003,
            ..ClothMaterial::default()
        };
        let mut cloth = Cloth::new(
            points.clone(),
            vec![[0, 1, 2], [3, 4, 5]],
            &[0, 1, 2],
            material,
        )
        .unwrap();
        for (vertices, outside) in [([0, 1, 2], [3, 4, 5]), ([3, 4, 5], [0, 1, 2])] {
            for vertex in outside {
                assert!(
                    SelfContactWitness::vertex_face(vertex, vertices, &points, &points, 0.006)
                        .is_none()
                );
            }
        }
        assert!(SelfContactWitness::edge_edge([0, 1], [3, 4], &points, &points, 0.006).is_some());
        let mut disabled = cloth.clone();
        disabled.step(self_contact_config(), &[]).unwrap();
        assert_eq!(disabled.positions(), points);

        cloth.set_self_contact(true);
        assert!((cloth.diagnostics(&[]).max_penetration - 0.005).abs() < 1e-12);
        let report = cloth.step(self_contact_config(), &[]).unwrap();
        assert_eq!(&cloth.positions()[..3], &points[..3]);
        assert!(report.contact_vertices >= 2);
        assert!(report.max_penetration < 1e-7, "{:?}", report);
    }

    #[test]
    fn self_contact_projects_a_sampled_crossing_back_to_its_previous_side() {
        let points = vec![
            Vec3::new(-0.2, -0.2, 0.0),
            Vec3::new(0.2, -0.2, 0.0),
            Vec3::new(0.0, 0.2, 0.0),
            Vec3::new(-0.03, -0.03, 0.008),
            Vec3::new(0.03, -0.03, 0.008),
            Vec3::new(0.0, 0.03, 0.008),
        ];
        let material = ClothMaterial {
            collision_radius: 0.003,
            ..ClothMaterial::default()
        };
        let mut cloth =
            Cloth::new(points, vec![[0, 1, 2], [3, 4, 5]], &[0, 1, 2], material).unwrap();
        for index in 3..6 {
            cloth
                .apply_impulse(index, -Vec3::Z * (0.9 / cloth.inverse_mass[index]))
                .unwrap();
        }
        let config = StepConfig {
            damping: 0.0,
            ..self_contact_config()
        };
        let mut disabled = cloth.clone();
        disabled.step(config, &[]).unwrap();
        assert!(disabled.positions()[3..].iter().all(|p| p.z < 0.0));

        cloth.set_self_contact(true);
        let report = cloth.step(config, &[]).unwrap();
        assert_eq!(report.contact_vertices, 3);
        assert!(report.max_penetration < 1e-12);
        assert!(
            cloth.positions()[3..]
                .iter()
                .all(|p| (p.z - 0.006).abs() < 1e-12)
        );
    }

    #[test]
    fn connected_folded_strip_reduces_self_overlap() {
        let profile = [
            (-0.12, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.13, 0.0, 0.0),
            (0.15, 0.015, 0.01),
            (0.13, 0.0007, 0.02),
            (0.025, 0.0007, 0.02),
            (-0.10, 0.0007, 0.02),
        ];
        let points: Vec<_> = profile
            .into_iter()
            .flat_map(|(x, z, y)| [Vec3::new(x, y, z), Vec3::new(x, y + 0.10, z)])
            .collect();
        let triangles = (0..profile.len() - 1)
            .flat_map(|i| {
                let a = 2 * i;
                [[a, a + 2, a + 3], [a, a + 3, a + 1]]
            })
            .collect();
        let material = ClothMaterial {
            collision_radius: 0.003,
            ..ClothMaterial::default()
        };
        let mut cloth =
            Cloth::new(points.clone(), triangles, &[0, 1, 2, 3, 4, 5], material).unwrap();
        let mut disabled = cloth.clone();
        let config = StepConfig {
            damping: 10.0,
            ..self_contact_config()
        };
        cloth.set_self_contact(true);
        let initial = cloth.diagnostics(&[]).max_penetration;
        assert!(initial >= 0.0053 - 1e-12);
        let mut corrected = false;
        for _ in 0..20 {
            corrected |= cloth.step(config, &[]).unwrap().contact_vertices > 0;
            disabled.step(config, &[]).unwrap();
        }
        assert!(corrected);
        assert_eq!(&cloth.positions()[..6], &points[..6]);
        assert!(
            disabled
                .positions()
                .iter()
                .zip(points)
                .all(|(&actual, rest)| (actual - rest).length() < 1e-13)
        );
        let report = cloth.diagnostics(&[]);
        assert!(report.max_penetration < initial * 0.1, "{:?}", report);
    }

    #[test]
    fn self_contact_sweep_prunes_distant_features_and_excludes_incident_topology() {
        let n = 16;
        let points: Vec<_> = (0..n * n)
            .map(|i| Vec3::new(0.02 * (i % n) as f64, 0.02 * (i / n) as f64, 0.0))
            .collect();
        let triangles: Vec<_> = (0..n - 1)
            .flat_map(|j| {
                (0..n - 1).flat_map(move |i| {
                    let a = j * n + i;
                    [[a, a + 1, a + n + 1], [a, a + n + 1, a + n]]
                })
            })
            .collect();
        let mut workspace = ClothSelfContact::new(&triangles);
        workspace
            .candidates
            .update(&points, &triangles, &workspace.edges, 0.002);
        let candidates = &workspace.candidates;
        assert!(candidates.vertex_faces.len() < points.len() * triangles.len() / 50);
        assert!(
            candidates.edge_pairs.len() < workspace.edges.len() * (workspace.edges.len() - 1) / 100
        );
        assert!(
            candidates
                .vertex_faces
                .iter()
                .all(|&[vertex, face]| !triangles[face].contains(&vertex))
        );
        assert!(candidates.edge_pairs.iter().all(|&[a, b]| {
            !workspace.edges[a]
                .iter()
                .any(|vertex| workspace.edges[b].contains(vertex))
        }));
        let mut cloth = Cloth::new(points, triangles, &[], ClothMaterial::default()).unwrap();
        cloth.set_self_contact(true);
        let report = cloth
            .step(
                StepConfig {
                    iterations: 2,
                    ..self_contact_config()
                },
                &[],
            )
            .unwrap();
        assert_eq!(report.contact_vertices, 0);
        assert_eq!(report.max_penetration, 0.0);
    }

    #[test]
    fn self_contact_replays_after_reset_checkpoint_and_failed_step() {
        let side = 7;
        let mut points = vec![
            Vec3::new(-0.18, -0.18, 0.0),
            Vec3::new(0.18, -0.18, 0.0),
            Vec3::new(-0.18, 0.18, 0.0),
            Vec3::new(0.18, 0.18, 0.0),
        ];
        let mut triangles = vec![[0, 1, 2], [2, 1, 3]];
        for y in 0..side {
            for x in 0..side {
                points.push(Vec3::new(
                    0.02 * x as f64 - 0.07,
                    0.02 * y as f64 - 0.055,
                    0.05,
                ));
                if x + 1 < side && y + 1 < side {
                    let a = 4 + y * side + x;
                    let b = a + side;
                    triangles.extend([[a, a + 1, b], [b, a + 1, b + 1]]);
                }
            }
        }
        let material = ClothMaterial {
            collision_radius: 0.002,
            ..ClothMaterial::default()
        };
        let config = StepConfig {
            dt: 0.002,
            substeps: 1,
            iterations: 8,
            gravity: Vec3::new(0.0, 0.0, -9.81),
            damping: 0.0,
        };
        let mut cloth = Cloth::new(points, triangles, &[0, 1, 2, 3], material).unwrap();
        cloth.set_self_contact(true);

        let advance = |cloth: &mut Cloth, ticks| {
            let mut hits = 0;
            for _ in 0..ticks {
                let report = cloth.step(config, &[]).unwrap();
                let measured = cloth.diagnostics(&[]);
                assert_eq!(
                    report.max_penetration.to_bits(),
                    measured.max_penetration.to_bits()
                );
                assert_eq!(report.contact_vertices, measured.contact_vertices);
                hits += report.contact_vertices;
            }
            hits
        };
        assert!(advance(&mut cloth, 65) > 0);
        let checkpoint = cloth.clone();

        let pinned_rest = cloth.positions()[0];
        cloth.set_anchor(0, Vec3::new(1e308, 0.0, 0.0)).unwrap();
        assert!(cloth.step(config, &[]).is_err());
        assert_eq!(cloth.positions(), checkpoint.positions());
        assert_eq!(cloth.velocities(), checkpoint.velocities());
        cloth.set_anchor(0, pinned_rest).unwrap();

        let mut replay = checkpoint.clone();
        assert_eq!(advance(&mut cloth, 8), advance(&mut replay, 8));
        assert_eq!(cloth.positions(), replay.positions());
        assert_eq!(cloth.velocities(), replay.velocities());

        cloth.reset();
        replay.reset();
        replay.set_self_contact(false);
        replay.set_self_contact(true);
        assert_eq!(advance(&mut cloth, 65), advance(&mut replay, 65));
        assert_eq!(cloth.positions(), replay.positions());
        assert_eq!(cloth.velocities(), replay.velocities());
    }

    #[test]
    fn mesh_contact_separates_face_interior_on_both_sides() {
        let obstacle = mesh_triangle([
            Vec3::new(-0.045, -0.025, 0.0),
            Vec3::new(0.045, -0.025, 0.0),
            Vec3::new(0.0, 0.075, 0.0),
        ]);
        let config = StepConfig {
            substeps: 1,
            iterations: 40,
            gravity: Vec3::ZERO,
            ..StepConfig::default()
        };
        for side in [-1.0, 1.0] {
            let z = side * 0.00025;
            let points = vec![
                Vec3::new(-0.25, -0.2, z),
                Vec3::new(0.25, -0.2, z),
                Vec3::new(0.0, 0.3, z),
            ];
            let material = ClothMaterial::default();
            assert!(points.iter().all(|&p| {
                obstacle
                    .nearest_point(p, material.collision_radius)
                    .is_none()
            }));
            let mut cloth = Cloth::new(points, vec![[0, 1, 2]], &[], material).unwrap();
            let before = cloth.diagnostics_with_meshes(&[], std::slice::from_ref(&obstacle));
            assert!((before.max_penetration - 0.00075).abs() < 1e-12);
            let after = cloth
                .step_with_meshes(config, &[], std::slice::from_ref(&obstacle))
                .unwrap();
            assert_eq!(after.contact_vertices, 3);
            assert!(after.max_penetration < 1e-8, "{}", after.max_penetration);
            assert!(cloth.positions().iter().all(|p| p.z * side > 0.0));
        }
    }

    #[test]
    fn translating_mesh_transfers_tangential_velocity_only_with_friction() {
        let geometry = Arc::new(
            TriangleMesh::new(
                vec![
                    Vec3::new(-2.0, -2.0, 0.0),
                    Vec3::new(2.0, -2.0, 0.0),
                    Vec3::new(0.0, 2.0, 0.0),
                ],
                vec![[0, 1, 2]],
            )
            .unwrap(),
        );
        let config = StepConfig {
            dt: 0.01,
            substeps: 4,
            iterations: 12,
            damping: 0.15,
            ..StepConfig::default()
        };
        let run = |friction, velocity| {
            let support = MeshCollider::new(Arc::clone(&geometry), Vec3::ZERO, friction)
                .unwrap()
                .with_velocity(velocity, Vec3::ZERO)
                .unwrap();
            let mut cloth = patch(0.001, &[]);
            let start = cloth.positions().iter().map(|p| p.x).sum::<f64>() / 4.0;
            for _ in 0..80 {
                cloth
                    .step_with_meshes(config, &[], std::slice::from_ref(&support))
                    .unwrap();
            }
            let motion = cloth.positions().iter().map(|p| p.x).sum::<f64>() / 4.0 - start;
            let speed = cloth.velocities().iter().map(|p| p.x).sum::<f64>() / 4.0;
            (motion, speed)
        };
        let still = run(0.8, Vec3::ZERO);
        let slick = run(0.0, Vec3::X * 0.25);
        let moving = run(0.8, Vec3::X * 0.25);
        assert!(
            still.0.abs() < 1e-6 && slick.0.abs() < 1e-6,
            "static {still:?}, slick {slick:?}"
        );
        assert!(
            moving.0 > 0.15 && (moving.1 - 0.25).abs() < 0.025,
            "moving {moving:?}"
        );
    }

    #[test]
    fn mesh_velocity_overflow_leaves_cloth_positions_and_velocities_unchanged() {
        let geometry = Arc::new(
            TriangleMesh::new(
                vec![
                    Vec3::new(1.5, -0.5, 0.0),
                    Vec3::new(2.5, -0.5, 0.0),
                    Vec3::new(2.0, 0.5, 0.0),
                ],
                vec![[0, 1, 2]],
            )
            .unwrap(),
        );
        let support = MeshCollider::new(geometry, Vec3::ZERO, 0.5)
            .unwrap()
            .with_velocity(Vec3::ZERO, Vec3::Z * f64::MAX)
            .unwrap();
        let points = vec![
            Vec3::new(1.9, -0.1, 0.001),
            Vec3::new(2.1, -0.1, 0.001),
            Vec3::new(2.0, 0.1, 0.001),
        ];
        let mut cloth = Cloth::new(
            points.clone(),
            vec![[0, 1, 2]],
            &[],
            ClothMaterial::default(),
        )
        .unwrap();
        let error = cloth
            .step_with_meshes(StepConfig::default(), &[], &[support])
            .unwrap_err();
        assert!(error.contains("nonfinite"));
        assert_eq!(cloth.positions(), points);
        assert_eq!(cloth.velocities(), [Vec3::ZERO; 3]);
    }

    #[test]
    fn compliant_mesh_contact_matches_single_vertex_xpbd_under_gravity() {
        let compliance = 0.05;
        let obstacle = mesh_triangle([
            Vec3::new(-1.0, -1.0, 0.0),
            Vec3::new(1.0, -1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ])
        .with_normal_compliance(compliance)
        .unwrap();
        let material = ClothMaterial {
            stretch_compliance: 1e12,
            shear_compliance: 1e12,
            collision_radius: 0.01,
            ..ClothMaterial::default()
        };
        let vertices = vec![
            Vec3::new(0.0, 0.0, 0.01),
            Vec3::new(-0.1, 0.0, 0.21),
            Vec3::new(0.1, 0.0, 0.21),
        ];
        // Each vertex carries a third of the triangle's rest mass. The lowest
        // vertex begins at the contact band, so the free overlap is g*h^2.
        let inverse_vertex_mass = 3.0 / (0.5 * 0.2 * 0.2 * material.area_density);
        for h in [0.01, 0.005] {
            for iterations in [1, 16] {
                let mut cloth =
                    Cloth::new(vertices.clone(), vec![[0, 1, 2]], &[], material).unwrap();
                let config = StepConfig {
                    dt: h,
                    substeps: 1,
                    iterations,
                    damping: 0.0,
                    ..StepConfig::default()
                };
                let alpha = compliance / (h * h);
                let expected = -config.gravity.z * h * h * alpha / (inverse_vertex_mass + alpha);
                let after = cloth
                    .step_with_meshes(config, &[], std::slice::from_ref(&obstacle))
                    .unwrap();
                assert_eq!(after.contact_vertices, 1);
                assert!(
                    (after.max_penetration - expected).abs() < 1e-12,
                    "h={h}, iterations={iterations}: actual {}, expected {expected}",
                    after.max_penetration
                );

                let first_positions = cloth.positions().to_vec();
                cloth.reset();
                cloth
                    .step_with_meshes(config, &[], std::slice::from_ref(&obstacle))
                    .unwrap();
                assert_eq!(cloth.positions(), first_positions);
            }
        }
    }

    #[test]
    fn compliant_contact_unloads_without_a_tensile_multiplier() {
        let mut cloth = patch(0.2, &[]);
        let inverse_vertex_mass = cloth.inverse_mass[0];
        let previous = 0.001 / inverse_vertex_mass;
        let before = cloth.positions()[0];
        let updated = cloth.project_face_contact(
            [0, 1, 2],
            FaceContact {
                weights: [1.0, 0.0, 0.0],
                normal: Vec3::Z,
                overlap: -0.002,
                shift_limit: 0.01,
                friction: 0.5,
                displacement: Vec3::X,
            },
            inverse_vertex_mass,
            previous,
        );
        assert_eq!(updated, 0.0);
        assert!((cloth.positions()[0] - (before - Vec3::Z * 0.001)).length() < 1e-14);
    }

    #[test]
    fn mesh_boundary_contacts_a_cloth_edge_between_vertices() {
        let obstacle = mesh_triangle([
            Vec3::new(0.0, -0.1, 0.0),
            Vec3::new(0.0, 0.1, 0.0),
            Vec3::new(-0.3, 0.0, 0.0),
        ]);
        let pinned = Vec3::new(0.3, 0.0, 0.00025);
        let points = vec![
            Vec3::new(0.00025, -0.15, 0.00025),
            Vec3::new(0.00025, 0.15, 0.00025),
            pinned,
        ];
        let material = ClothMaterial::default();
        assert!(points.iter().all(|&p| {
            obstacle
                .nearest_point(p, material.collision_radius)
                .is_none()
        }));
        let mut cloth = Cloth::new(points, vec![[0, 1, 2]], &[2], material).unwrap();
        let config = StepConfig {
            substeps: 1,
            iterations: 40,
            gravity: Vec3::ZERO,
            ..StepConfig::default()
        };
        let before = cloth.diagnostics_with_meshes(&[], std::slice::from_ref(&obstacle));
        assert!(before.max_penetration > 0.0006);
        let after = cloth
            .step_with_meshes(config, &[], std::slice::from_ref(&obstacle))
            .unwrap();
        assert_eq!(cloth.positions()[2], pinned);
        assert_eq!(after.contact_vertices, 2);
        assert!(after.max_penetration < 1e-6, "{}", after.max_penetration);
    }

    #[test]
    fn intersecting_mesh_face_uses_previous_side_without_changing_pins() {
        let obstacle = mesh_triangle([
            Vec3::new(-0.045, -0.025, 0.0),
            Vec3::new(0.045, -0.025, 0.0),
            Vec3::new(0.0, 0.085, 0.0),
        ]);
        let points = vec![
            Vec3::new(-0.22, -0.13, -0.002),
            Vec3::new(0.22, -0.13, -0.002),
            Vec3::new(0.0, 0.24, -0.002),
        ];
        let material = ClothMaterial::default();
        let mut cloth = Cloth::new(points.clone(), vec![[0, 1, 2]], &[0, 1], material).unwrap();
        let config = StepConfig {
            dt: 0.01,
            substeps: 1,
            iterations: 30,
            gravity: Vec3::ZERO,
            damping: 0.0,
        };
        cloth
            .apply_impulse(2, Vec3::Z * (0.4 / cloth.inverse_mass[2]))
            .unwrap();
        let mut unobstructed = cloth.clone();
        unobstructed.step(config, &[]).unwrap();
        let world_points = [0, 1, 2].map(|i| unobstructed.positions()[i]);
        let hit = obstacle
            .nearest_triangle(world_points, material.collision_radius)
            .unwrap();
        assert!(hit.distance < 1e-12);
        assert_eq!(hit.normal, Vec3::Z);

        let after = cloth
            .step_with_meshes(config, &[], std::slice::from_ref(&obstacle))
            .unwrap();
        assert_eq!(&cloth.positions()[..2], &points[..2]);
        assert_eq!(after.contact_vertices, 1);
        assert!(cloth.positions()[2].z < unobstructed.positions()[2].z - 0.001);
        assert!(after.max_penetration < 1e-6, "{}", after.max_penetration);
    }

    #[test]
    fn signed_hinge_gradient_agrees_with_centered_difference() {
        let points = [
            Vec3::new(-0.25, 0.1, 0.15),
            Vec3::new(1.0, 0.3, -0.1),
            Vec3::new(0.4, 0.9, 0.6),
            Vec3::new(-0.1, -0.8, 0.4),
        ];
        let (_, gradients) = Hinge::geometry(points).unwrap();
        let epsilon = 1e-6;
        for index in 0..points.len() {
            for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
                let mut above = points;
                let mut below = points;
                above[index] += axis * epsilon;
                below[index] -= axis * epsilon;
                let (high, _) = Hinge::geometry(above).unwrap();
                let (low, _) = Hinge::geometry(below).unwrap();
                let finite_difference = Hinge::angle_error(high, low) / (2.0 * epsilon);
                assert!((finite_difference - gradients[index].dot(axis)).abs() < 1e-8);
            }
        }
    }

    #[test]
    fn flat_hinge_shortcut_matches_full_projection_at_numerical_boundaries() {
        let flat = [
            Vec3::ZERO,
            Vec3::new(0.11, 0.02, 0.0),
            Vec3::new(0.03, 0.07, 0.0),
            Vec3::new(0.08, -0.06, 0.0),
        ];
        let mut negative_zero = flat;
        negative_zero[0].x = -0.0;
        let mut folded = flat;
        folded[3].y = 0.08;
        let masses = [0.0, 0.3, 0.7, 1.1];
        let position_bits =
            |points: [Vec3; 4]| points.map(|p| [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()]);
        for (points, skips) in [
            (flat, true),
            (flat.map(|p| p + Vec3::Z), true),
            (negative_zero, false),
            (folded, false),
            (flat.map(|p| p * 1e-80), false),
            (flat.map(|p| p * 1e80), false),
        ] {
            assert_eq!(Hinge::unchanged_xy_hinge(points), skips);
            for (alpha, lambda, rest_angle) in [
                (0.0, 0.0, 0.0),
                (0.02, 0.0, -0.0),
                (f64::INFINITY, 0.0, 0.0),
                (0.02, 0.01, 0.0),
                (0.02, 0.0, 0.1),
            ] {
                let mut expected = points;
                let mut expected_lambda = lambda;
                if let Some((angle, gradients)) = Hinge::geometry(points) {
                    let error = angle - rest_angle;
                    project_equality(
                        &mut expected,
                        masses,
                        gradients,
                        error.sin().atan2(error.cos()),
                        alpha,
                        &mut expected_lambda,
                    );
                }
                let mut actual = points;
                let mut hinge = Hinge {
                    vertices: [0, 1, 2, 3],
                    rest_angle,
                    compliance: 0.0,
                    alpha,
                    lambda,
                };
                hinge.project(&mut actual, &masses);
                assert_eq!(position_bits(actual), position_bits(expected));
                assert_eq!(hinge.lambda.to_bits(), expected_lambda.to_bits());
            }
        }
    }

    #[test]
    fn rest_metric_and_hinges_survive_a_rigid_motion() {
        let mut cloth = patch(0.0, &[0, 1, 2, 3]);
        for (index, point) in cloth.positions().to_vec().into_iter().enumerate() {
            cloth
                .set_anchor(
                    index,
                    Vec3::new(1.0 - point.y, 2.0 + point.x, 3.0 + point.z),
                )
                .unwrap();
        }
        let result = cloth.step(StepConfig::default(), &[]).unwrap();
        assert!(result.max_stretch_error < 1e-13);
        assert!(result.max_shear_error < 1e-13);
        assert!(result.max_bend_error_radians < 1e-13);
        cloth.reset();
        assert_eq!(cloth.positions(), patch(0.0, &[]).positions());
        assert!(
            cloth
                .velocities()
                .iter()
                .all(|&velocity| velocity == Vec3::ZERO)
        );
    }

    #[test]
    fn membrane_compliance_changes_extension_under_load() {
        fn settle(compliance: f64) -> f64 {
            let mut cloth = Cloth::new(
                vec![Vec3::Z, Vec3::new(0.2, 0.0, 1.0), Vec3::new(0.0, 0.0, 0.8)],
                vec![[0, 1, 2]],
                &[0, 1],
                ClothMaterial {
                    area_density: 5.0,
                    stretch_compliance: compliance,
                    ..ClothMaterial::default()
                },
            )
            .unwrap();
            let config = StepConfig {
                damping: 10.0,
                ..StepConfig::default()
            };
            for _ in 0..120 {
                cloth.step(config, &[]).unwrap();
            }
            0.8 - cloth.positions()[2].z
        }
        let stiff = settle(1e-5);
        let soft = settle(0.02);
        assert!(
            stiff > 0.0 && soft > 50.0 * stiff,
            "stiff {stiff}, soft {soft}"
        );
    }

    #[test]
    fn contact_projection_and_plane_friction_are_deterministic() {
        let floor = Collider::plane(Vec3::Z, 0.0, 0.8).unwrap();
        let slick_floor = Collider::plane(Vec3::Z, 0.0, 0.0).unwrap();
        let mut cloth = patch(0.2, &[]);
        for index in 0..cloth.positions().len() {
            cloth
                .apply_impulse(index, Vec3::X / cloth.inverse_mass[index])
                .unwrap();
        }
        let mut slick = cloth.clone();
        let mut rough_repeat = cloth.clone();
        let config = StepConfig {
            damping: 0.0,
            ..StepConfig::default()
        };
        let mut report = ClothDiagnostics::default();
        for _ in 0..60 {
            report = cloth.step(config, &[floor]).unwrap();
            assert_eq!(report, rough_repeat.step(config, &[floor]).unwrap());
            slick.step(config, &[slick_floor]).unwrap();
        }
        assert_eq!(cloth.positions(), rough_repeat.positions());
        assert_eq!(report.contact_vertices, 4);
        assert!(report.max_penetration < 1e-12);
        assert!(slick.positions()[0].x > cloth.positions()[0].x + 0.5);
    }

    #[test]
    fn sphere_keeps_vertices_outside_its_surface() {
        let obstacle = Collider::sphere(Vec3::new(0.1, 0.1, 0.0), 0.19, 0.3).unwrap();
        let mut cloth = patch(0.3, &[]);
        let mut contacted = false;
        for _ in 0..60 {
            let report = cloth.step(StepConfig::default(), &[obstacle]).unwrap();
            contacted |= report.contact_vertices > 0;
            assert!(
                cloth
                    .positions()
                    .iter()
                    .all(|&point| { obstacle.signed_distance_and_normal(point).0 >= -1e-12 })
            );
        }
        assert!(contacted);
    }

    #[test]
    fn sphere_projects_the_face_even_when_all_vertices_are_outside() {
        let z = 0.15;
        let y = 0.1 * 3.0_f64.sqrt();
        let points = vec![
            Vec3::new(0.2, 0.0, z),
            Vec3::new(-0.1, y, z),
            Vec3::new(-0.1, -y, z),
        ];
        let sphere = Collider::sphere(Vec3::ZERO, 0.1, 0.0).unwrap();
        let config = StepConfig {
            dt: 0.025,
            substeps: 1,
            iterations: 4,
            gravity: Vec3::ZERO,
            damping: 0.0,
        };
        let material = ClothMaterial::default();
        let mut cloth = Cloth::new(points, vec![[0, 1, 2]], &[], material).unwrap();
        assert_eq!(cloth.diagnostics(&[sphere]).max_penetration, 0.0);
        for index in 0..3 {
            cloth
                .apply_impulse(index, -Vec3::Z * (4.0 / cloth.inverse_mass[index]))
                .unwrap();
        }
        let mut unobstructed = cloth.clone();
        unobstructed.step(config, &[]).unwrap();
        assert!(
            unobstructed
                .positions()
                .iter()
                .all(|&p| sphere.signed_distance_and_normal(p).0 > 0.1)
        );
        let before = unobstructed.diagnostics(&[sphere]);
        assert!((before.max_penetration - (0.1 + material.collision_radius - 0.05)).abs() < 1e-12);

        let after = cloth.step(config, &[sphere]).unwrap();
        assert!(after.max_penetration < 1e-12);
        assert_eq!(after.contact_vertices, 3);
        assert!(cloth.positions().iter().all(|p| p.z >= 0.1));

        let points = unobstructed.positions().to_vec();
        let mut pinned = Cloth::new(points.clone(), vec![[0, 1, 2]], &[0, 1, 2], material).unwrap();
        let immovable = pinned.step(config, &[sphere]).unwrap();
        assert_eq!(pinned.positions(), points);
        assert_eq!(immovable.contact_vertices, 0);
        assert_eq!(immovable.max_penetration, before.max_penetration);
    }

    #[test]
    fn sphere_projects_the_triangle_edge_without_changing_a_pinned_vertex() {
        let points = vec![
            Vec3::new(0.065, -0.2, 0.0),
            Vec3::new(0.065, 0.2, 0.0),
            Vec3::new(0.3, 0.0, 0.0),
        ];
        let sphere = Collider::sphere(Vec3::ZERO, 0.1, 0.0).unwrap();
        assert!(
            points
                .iter()
                .all(|&point| sphere.signed_distance_and_normal(point).0 > 0.1)
        );
        let pinned = points[2];
        let mut cloth =
            Cloth::new(points, vec![[0, 1, 2]], &[2], ClothMaterial::default()).unwrap();
        let config = StepConfig {
            substeps: 1,
            iterations: 4,
            gravity: Vec3::ZERO,
            ..StepConfig::default()
        };
        assert!(cloth.diagnostics(&[sphere]).max_penetration > 0.03);
        let report = cloth.step(config, &[sphere]).unwrap();
        assert!(report.max_penetration < 1e-12);
        assert_eq!(report.contact_vertices, 2);
        assert_eq!(cloth.positions()[2], pinned);
    }

    #[test]
    fn sphere_center_fallback_preserves_previous_side_and_supports_degenerate_edges() {
        let prior_side = -Vec3::Z;
        assert_eq!(
            triangle_separation_normal([Vec3::ZERO, Vec3::X, Vec3::Y], prior_side),
            prior_side
        );
        let edge_normal = triangle_separation_normal([-Vec3::X, Vec3::ZERO, Vec3::X], Vec3::X);
        assert!(edge_normal.is_finite());
        assert_eq!(edge_normal.length(), 1.0);
        assert_eq!(edge_normal.dot(Vec3::X), 0.0);
        assert_eq!(
            triangle_separation_normal([Vec3::ZERO; 3], prior_side),
            prior_side
        );
    }

    #[test]
    fn fast_vertices_cannot_cross_from_one_side_of_a_sphere_to_the_other() {
        let mut cloth = Cloth::new(
            vec![
                Vec3::new(-0.5, 0.0, 0.0),
                Vec3::new(-0.5, 0.02, 0.0),
                Vec3::new(-0.5, 0.0, 0.02),
            ],
            vec![[0, 1, 2]],
            &[],
            ClothMaterial::default(),
        )
        .unwrap();
        for index in 0..3 {
            cloth
                .apply_impulse(index, Vec3::X * (20.0 / cloth.inverse_mass[index]))
                .unwrap();
        }
        let config = StepConfig {
            dt: 0.05,
            substeps: 1,
            iterations: 4,
            gravity: Vec3::ZERO,
            damping: 0.0,
        };
        let sphere = Collider::sphere(Vec3::ZERO, 0.1, 0.0).unwrap();
        let mut unobstructed = cloth.clone();
        unobstructed.step(config, &[]).unwrap();
        assert!(unobstructed.positions().iter().all(|p| p.x > 0.49));

        let contact = cloth.step(config, &[sphere]).unwrap();
        assert_eq!(contact.contact_vertices, 3);
        assert!(contact.max_penetration < 1e-12);
        assert!(cloth.positions().iter().all(|p| p.x < -0.09));
    }

    #[test]
    fn invalid_topology_and_failed_step_leave_usable_state() {
        let points = vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z, -Vec3::Y];
        assert!(
            Cloth::new(
                points,
                vec![[0, 1, 2], [0, 1, 3], [0, 1, 4]],
                &[],
                ClothMaterial::default()
            )
            .is_err()
        );
        let mut cloth = patch(0.0, &[0]);
        let before = cloth.positions().to_vec();
        assert!(cloth.set_anchor(1, Vec3::X).is_err());
        cloth.set_anchor(0, Vec3::new(1e308, 0.0, 0.0)).unwrap();
        assert!(cloth.step(StepConfig::default(), &[]).is_err());
        assert_eq!(cloth.positions(), before);
        assert!(cloth.velocities().iter().all(|&v| v == Vec3::ZERO));
        cloth.reset();
        cloth.step(StepConfig::default(), &[]).unwrap();
    }
}
