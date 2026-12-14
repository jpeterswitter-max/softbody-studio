//! Indexed triangle meshes and closest-point queries for deformable primitives.

use std::sync::Arc;

use crate::Vec3;
use crate::geometry::{closest_segment_pair, closest_triangle_point};

mod surface_sweep;
mod sweep;

const LEAF_SIZE: usize = 4;
const TRIANGLE_EDGES: [(usize, usize); 3] = [(0, 1), (1, 2), (2, 0)];
const POINT_WEIGHTS: [f64; 3] = [1.0, 0.0, 0.0];

#[derive(Clone, Copy, Debug)]
struct Bounds {
    min: Vec3,
    max: Vec3,
}

impl Bounds {
    fn from_points(points: &[Vec3]) -> Self {
        let first = points[0];
        points.iter().skip(1).fold(
            Self {
                min: first,
                max: first,
            },
            |bounds, &point| {
                bounds.union(Self {
                    min: point,
                    max: point,
                })
            },
        )
    }

    fn union(self, other: Self) -> Self {
        Self {
            min: Vec3::new(
                self.min.x.min(other.min.x),
                self.min.y.min(other.min.y),
                self.min.z.min(other.min.z),
            ),
            max: Vec3::new(
                self.max.x.max(other.max.x),
                self.max.y.max(other.max.y),
                self.max.z.max(other.max.z),
            ),
        }
    }

    fn center(self) -> Vec3 {
        self.min * 0.5 + self.max * 0.5
    }

    fn longest_axis(self) -> usize {
        let size = self.max - self.min;
        if size.x >= size.y && size.x >= size.z {
            0
        } else if size.y >= size.z {
            1
        } else {
            2
        }
    }

    fn distance_squared(self, other: Self) -> f64 {
        let before = self.min - other.max;
        let after = other.min - self.max;
        Vec3::new(
            before.x.max(after.x).max(0.0),
            before.y.max(after.y).max(0.0),
            before.z.max(after.z).max(0.0),
        )
        .length_squared()
    }
}

#[derive(Clone, Copy, Debug)]
struct Face {
    vertices: [Vec3; 3],
    normal: Vec3,
    bounds: Bounds,
}

#[derive(Clone, Copy, Debug)]
enum Children {
    Leaf { start: usize, len: usize },
    Branch { left: usize, right: usize },
}

#[derive(Clone, Copy, Debug)]
struct Node {
    bounds: Bounds,
    children: Children,
}

/// An immutable triangle surface stored in mesh-local coordinates.
#[derive(Debug)]
pub struct TriangleMesh {
    faces: Vec<Face>,
    order: Vec<usize>,
    nodes: Vec<Node>,
}

impl TriangleMesh {
    /// Build a spatial index. Faces need finite coordinates and a defined planar normal.
    /// Triangle indices in query results are the original indices supplied here.
    pub fn new(vertices: Vec<Vec3>, triangles: Vec<[usize; 3]>) -> Result<Self, String> {
        if triangles.is_empty() {
            return Err("mesh must have at least one triangle".into());
        }
        if vertices.iter().any(|vertex| !vertex.is_finite()) {
            return Err("mesh vertices must be finite".into());
        }
        let mut faces = Vec::with_capacity(triangles.len());
        for (index, triangle) in triangles.into_iter().enumerate() {
            if triangle.iter().any(|&vertex| vertex >= vertices.len()) {
                return Err(format!("mesh triangle {index} indexes a missing vertex"));
            }
            let points = triangle.map(|vertex| vertices[vertex]);
            let normal = triangle_normal(points)
                .ok_or_else(|| format!("mesh triangle {index} is degenerate"))?;
            faces.push(Face {
                vertices: points,
                normal,
                bounds: Bounds::from_points(&points),
            });
        }
        let mut order: Vec<_> = (0..faces.len()).collect();
        let mut nodes = Vec::new();
        Self::build_node(&faces, &mut order, 0, &mut nodes);
        Ok(Self {
            faces,
            order,
            nodes,
        })
    }

    fn build_node(
        faces: &[Face],
        order: &mut [usize],
        start: usize,
        nodes: &mut Vec<Node>,
    ) -> usize {
        let first = faces[order[0]].bounds;
        let bounds = order
            .iter()
            .skip(1)
            .fold(first, |bounds, &index| bounds.union(faces[index].bounds));
        let children = if order.len() <= LEAF_SIZE {
            Children::Leaf {
                start,
                len: order.len(),
            }
        } else {
            let axis = bounds.longest_axis();
            let middle = order.len() / 2;
            order.select_nth_unstable_by(middle, |&a, &b| {
                let center_a = faces[a].bounds.center();
                let center_b = faces[b].bounds.center();
                [center_a.x, center_a.y, center_a.z][axis]
                    .total_cmp(&[center_b.x, center_b.y, center_b.z][axis])
                    .then(a.cmp(&b))
            });
            let (lower, upper) = order.split_at_mut(middle);
            Children::Branch {
                left: Self::build_node(faces, lower, start, nodes),
                right: Self::build_node(faces, upper, start + middle, nodes),
            }
        };
        let index = nodes.len();
        nodes.push(Node { bounds, children });
        index
    }

    fn search(&self, node_index: usize, query: &mut Query) {
        let node = self.nodes[node_index];
        if node.bounds.distance_squared(query.bounds) > query.limit_squared() {
            return;
        }
        match node.children {
            Children::Leaf { start, len } => {
                for &index in &self.order[start..start + len] {
                    let face = self.faces[index];
                    if face.bounds.distance_squared(query.bounds) <= query.limit_squared() {
                        query.consider_face(index, face);
                    }
                }
            }
            Children::Branch { left, right } => {
                let left_distance = self.nodes[left].bounds.distance_squared(query.bounds);
                let right_distance = self.nodes[right].bounds.distance_squared(query.bounds);
                let (near, far) = if left_distance <= right_distance {
                    (left, right)
                } else {
                    (right, left)
                };
                self.search(near, query);
                self.search(far, query);
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Rotation {
    axes: [Vec3; 3],
}

impl Rotation {
    fn from_quaternion(wxyz: [f64; 4]) -> Result<Option<Self>, String> {
        if wxyz.iter().any(|component| !component.is_finite()) {
            return Err("mesh rotation quaternion must be finite and nonzero".into());
        }
        let biggest = wxyz
            .iter()
            .map(|component| component.abs())
            .fold(0.0, f64::max);
        if biggest == 0.0 {
            return Err("mesh rotation quaternion must be finite and nonzero".into());
        }
        // Rescale before squaring so large and subnormal representations remain valid.
        let [w, x, y, z] = wxyz.map(|component| component / biggest);
        if x == 0.0 && y == 0.0 && z == 0.0 {
            return Ok(None);
        }
        let scale = 2.0 / (w * w + x * x + y * y + z * z);
        Ok(Some(Self {
            axes: [
                Vec3::new(
                    1.0 - scale * (y * y + z * z),
                    scale * (x * y + w * z),
                    scale * (x * z - w * y),
                ),
                Vec3::new(
                    scale * (x * y - w * z),
                    1.0 - scale * (x * x + z * z),
                    scale * (y * z + w * x),
                ),
                Vec3::new(
                    scale * (x * z + w * y),
                    scale * (y * z - w * x),
                    1.0 - scale * (x * x + y * y),
                ),
            ],
        }))
    }

    fn rotate(self, local: Vec3) -> Vec3 {
        let [x, y, z] = self.axes;
        x * local.x + y * local.y + z * local.z
    }

    fn inverse_rotate(self, world: Vec3) -> Vec3 {
        let [x, y, z] = self.axes;
        Vec3::new(x.dot(world), y.dot(world), z.dot(world))
    }
}

/// A shared local-space mesh at an absolute rigid pose in world coordinates.
#[derive(Clone, Debug)]
pub struct MeshCollider {
    mesh: Arc<TriangleMesh>,
    translation: Vec3,
    rotation: Option<Rotation>,
    friction: f64,
    normal_compliance: f64,
    linear_velocity: Vec3,
    angular_velocity: Vec3,
}

/// The nearest feature pair at the supplied pose, with points in world coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshHit {
    pub triangle: usize,
    pub primitive_point: Vec3,
    pub mesh_point: Vec3,
    pub primitive_weights: [f64; 3],
    /// World-space unit normal from the authored triangle winding.
    pub normal: Vec3,
    /// Unsigned separation. Intersecting primitives have distance zero.
    pub distance: f64,
}

/// First contact of a translational sphere sweep against the mesh at its supplied pose.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MeshSweepHit {
    pub(crate) fraction: f64,
    /// World-space witness on the authored triangle surface.
    pub(crate) point: Vec3,
    /// World-space unit normal towards the side from which the sphere entered.
    pub(crate) normal: Vec3,
    pub(crate) triangle: usize,
}

/// Contact of a linearly moving triangle with a fixed mesh surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MeshSurfaceHit {
    /// The sampled fraction, within the surface tolerance of entry.
    pub(crate) fraction: f64,
    /// Barycentric coordinates on the moving triangle at `fraction`.
    pub(crate) weights: [f64; 3],
    /// World-space witness on the authored obstacle triangle.
    pub(crate) point: Vec3,
    /// Unit normal towards the moving triangle's entry side.
    pub(crate) normal: Vec3,
    /// Pair-local numerical allowance in metres for the next clearance query.
    pub(crate) clearance_padding_m: f64,
    pub(crate) triangle: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MeshSurfaceError {
    /// The remaining interval or the initial separation side could not be certified.
    Unresolved,
    /// Input geometry or intermediate arithmetic is outside the numerical range.
    Numerical,
}

impl MeshCollider {
    pub fn new(mesh: Arc<TriangleMesh>, translation: Vec3, friction: f64) -> Result<Self, String> {
        Self::from_parts(mesh, translation, None, friction)
    }

    /// Place a shared mesh using a `w, x, y, z` quaternion and world translation.
    /// Finite nonzero quaternions are normalized internally.
    pub fn with_pose(
        mesh: Arc<TriangleMesh>,
        translation: Vec3,
        rotation_wxyz: [f64; 4],
        friction: f64,
    ) -> Result<Self, String> {
        let rotation = Rotation::from_quaternion(rotation_wxyz)?;
        Self::from_parts(mesh, translation, rotation, friction)
    }

    fn from_parts(
        mesh: Arc<TriangleMesh>,
        translation: Vec3,
        rotation: Option<Rotation>,
        friction: f64,
    ) -> Result<Self, String> {
        if !translation.is_finite() || !friction.is_finite() || friction < 0.0 {
            return Err(
                "mesh translation must be finite and friction finite and nonnegative".into(),
            );
        }
        Ok(Self {
            mesh,
            translation,
            rotation,
            friction,
            normal_compliance: 0.0,
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
        })
    }

    pub fn friction(&self) -> f64 {
        self.friction
    }

    /// Set normal compliance in metres per newton. Zero is rigid projection.
    pub fn with_normal_compliance(mut self, compliance: f64) -> Result<Self, String> {
        if !compliance.is_finite() || compliance < 0.0 {
            return Err("mesh normal compliance must be finite and nonnegative".into());
        }
        self.normal_compliance = compliance;
        Ok(self)
    }

    pub fn normal_compliance(&self) -> f64 {
        self.normal_compliance
    }

    pub fn translation(&self) -> Vec3 {
        self.translation
    }

    /// Set the prescribed velocity of the pose origin in m/s and angular velocity in rad/s.
    /// Both use world axes. Contact response can use this motion while the geometry
    /// stays at its supplied pose for the frame.
    pub fn with_velocity(mut self, linear: Vec3, angular: Vec3) -> Result<Self, String> {
        if !linear.is_finite() || !angular.is_finite() {
            return Err("mesh linear and angular velocities must be finite".into());
        }
        self.linear_velocity = linear;
        self.angular_velocity = angular;
        Ok(self)
    }

    /// Evaluate the prescribed rigid velocity at a point in world coordinates.
    pub fn velocity_at(&self, world_point: Vec3) -> Vec3 {
        if self.angular_velocity == Vec3::ZERO {
            return self.linear_velocity;
        }
        self.linear_velocity + self.angular_velocity.cross(world_point - self.translation)
    }

    /// Reuse the indexed mesh and orientation at a different absolute translation.
    pub fn translated(&self, translation: Vec3) -> Result<Self, String> {
        if !translation.is_finite() {
            return Err("mesh translation must be finite".into());
        }
        let mut translated = self.clone();
        translated.translation = translation;
        Ok(translated)
    }

    pub(crate) fn slid_along(
        &self,
        axis: Vec3,
        displacement: f64,
        speed: f64,
    ) -> Result<Self, String> {
        let translation = self.translation + axis * displacement;
        self.translated(translation)?.with_velocity(
            self.velocity_at(translation) + axis * speed,
            self.angular_velocity,
        )
    }

    pub(crate) fn rotated_about_hinge(
        &self,
        pivot: Vec3,
        axis: Vec3,
        angle: f64,
        angular_speed: f64,
    ) -> Result<Self, String> {
        let mut result = self.clone();
        if angle != 0.0 {
            let (sine, cosine) = angle.sin_cos();
            let rotate =
                |v: Vec3| v * cosine + axis.cross(v) * sine + axis * (axis.dot(v) * (1.0 - cosine));
            result.translation = pivot + rotate(self.translation - pivot);
            let axes = self
                .rotation
                .map_or([Vec3::X, Vec3::Y, Vec3::Z], |rotation| rotation.axes);
            result.rotation = Some(Rotation {
                axes: axes.map(rotate),
            });
        }
        if !result.translation.is_finite() || !angle.is_finite() {
            return Err("hinge mesh pose is outside the numerical range".into());
        }
        let angular = axis * angular_speed;
        let linear = angular.cross(result.translation - pivot);
        result.with_velocity(linear, angular)
    }

    /// Find a hit at or within `max_distance`. Infinity requests the unbounded nearest hit.
    pub fn nearest_point(&self, point: Vec3, max_distance: f64) -> Option<MeshHit> {
        self.nearest(Primitive::Point(self.to_local(point)), max_distance)
    }

    pub fn nearest_segment(&self, segment: [Vec3; 2], max_distance: f64) -> Option<MeshHit> {
        self.nearest(
            Primitive::Segment(segment.map(|p| self.to_local(p))),
            max_distance,
        )
    }

    pub fn nearest_triangle(&self, triangle: [Vec3; 3], max_distance: f64) -> Option<MeshHit> {
        self.nearest(
            Primitive::Triangle(triangle.map(|p| self.to_local(p))),
            max_distance,
        )
    }

    fn to_local(&self, point: Vec3) -> Vec3 {
        let delta = point - self.translation;
        if let Some(rotation) = self.rotation {
            rotation.inverse_rotate(delta)
        } else {
            delta
        }
    }

    fn nearest(&self, primitive: Primitive, max_distance: f64) -> Option<MeshHit> {
        let mut query = Query::new(primitive, max_distance)?;
        self.mesh.search(self.mesh.nodes.len() - 1, &mut query);
        let mut hit = query.best?;
        if let Some(rotation) = self.rotation {
            hit.primitive_point = rotation.rotate(hit.primitive_point);
            hit.mesh_point = rotation.rotate(hit.mesh_point);
            hit.normal = rotation.rotate(hit.normal);
        }
        hit.primitive_point += self.translation;
        hit.mesh_point += self.translation;
        (hit.primitive_point.is_finite() && hit.mesh_point.is_finite()).then_some(hit)
    }
}

#[derive(Clone, Copy)]
enum Primitive {
    Point(Vec3),
    Segment([Vec3; 2]),
    Triangle([Vec3; 3]),
}

impl Primitive {
    fn points(&self) -> &[Vec3] {
        match self {
            Self::Point(point) => std::slice::from_ref(point),
            Self::Segment(points) => points,
            Self::Triangle(points) => points,
        }
    }

    fn closest(self, face: Face) -> Candidate {
        let [a, b, c] = face.vertices;
        match self {
            Self::Point(point) => Candidate::new(
                point,
                closest_triangle_point(a, b, c, point).0,
                POINT_WEIGHTS,
            ),
            Self::Segment(segment) => closest_segment_triangle(segment, face),
            Self::Triangle(triangle) => closest_triangles(triangle, face),
        }
    }
}

struct Query {
    primitive: Primitive,
    bounds: Bounds,
    max_distance: f64,
    best: Option<MeshHit>,
    best_squared: f64,
}

impl Query {
    fn new(primitive: Primitive, max_distance: f64) -> Option<Self> {
        if max_distance.is_nan()
            || max_distance < 0.0
            || primitive.points().iter().any(|p| !p.is_finite())
        {
            return None;
        }
        let bounds = Bounds::from_points(primitive.points());
        Some(Self {
            primitive,
            bounds,
            max_distance,
            best: None,
            best_squared: max_distance * max_distance,
        })
    }

    fn limit_squared(&self) -> f64 {
        self.best_squared
    }

    fn consider_face(&mut self, index: usize, face: Face) {
        let candidate = self.primitive.closest(face);
        let distance = candidate.distance_squared.sqrt();
        if distance.is_finite()
            && distance <= self.max_distance
            && self.best.is_none_or(|hit| {
                candidate.distance_squared < self.best_squared
                    || (candidate.distance_squared == self.best_squared && index < hit.triangle)
            })
        {
            self.best = Some(MeshHit {
                triangle: index,
                primitive_point: candidate.primitive_point,
                mesh_point: candidate.mesh_point,
                primitive_weights: candidate.weights,
                normal: face.normal,
                distance,
            });
            self.best_squared = candidate.distance_squared;
        }
    }
}

#[derive(Clone, Copy)]
struct Candidate {
    primitive_point: Vec3,
    mesh_point: Vec3,
    weights: [f64; 3],
    distance_squared: f64,
}

impl Candidate {
    fn new(primitive_point: Vec3, mesh_point: Vec3, weights: [f64; 3]) -> Self {
        let distance_squared = (primitive_point - mesh_point).length_squared();
        Self {
            primitive_point,
            mesh_point,
            weights,
            distance_squared,
        }
    }

    fn keep_closer(&mut self, other: Self) {
        if other.distance_squared.is_finite()
            && (!self.distance_squared.is_finite()
                || other.distance_squared < self.distance_squared)
        {
            *self = other;
        }
    }
}

fn triangle_normal([a, b, c]: [Vec3; 3]) -> Option<Vec3> {
    (b - a)
        .normalized()?
        .cross((c - a).normalized()?)
        .normalized()
}

fn edge_weights(a: usize, b: usize, t: f64) -> [f64; 3] {
    let mut weights = [0.0; 3];
    weights[a] = 1.0 - t;
    weights[b] = t;
    weights
}

fn triangle_intersection(
    [p0, p1]: [Vec3; 2],
    [a, b, c]: [Vec3; 3],
    normal: Vec3,
) -> Option<(Vec3, f64, [f64; 3])> {
    let side0 = (p0 - a).dot(normal);
    let side1 = (p1 - a).dot(normal);
    if (side0 > 0.0 && side1 > 0.0) || (side0 < 0.0 && side1 < 0.0) || side0 == side1 {
        return None;
    }
    let t = side0 / (side0 - side1);
    let point = p0 + (p1 - p0) * t;
    let u = b - a;
    let v = c - a;
    let offset = point - a;
    let twice_area = u.cross(v).dot(normal);
    let beta = offset.cross(v).dot(normal) / twice_area;
    let gamma = u.cross(offset).dot(normal) / twice_area;
    let alpha = 1.0 - beta - gamma;
    (alpha >= 0.0 && beta >= 0.0 && gamma >= 0.0).then_some((point, t, [alpha, beta, gamma]))
}

fn closest_segment_triangle([p0, p1]: [Vec3; 2], face: Face) -> Candidate {
    let points = face.vertices;
    if let Some((point, t, _)) = triangle_intersection([p0, p1], points, face.normal) {
        return Candidate::new(point, point, edge_weights(0, 1, t));
    }
    let [a, b, c] = points;
    let mut best = Candidate::new(p0, closest_triangle_point(a, b, c, p0).0, POINT_WEIGHTS);
    best.keep_closer(Candidate::new(
        p1,
        closest_triangle_point(a, b, c, p1).0,
        [0.0, 1.0, 0.0],
    ));
    for (i, j) in TRIANGLE_EDGES {
        let p = points[i];
        let q = points[j];
        let (s, t) = closest_segment_pair(p0, p1, p, q);
        best.keep_closer(Candidate::new(
            p0 + (p1 - p0) * s,
            p + (q - p) * t,
            edge_weights(0, 1, s),
        ));
    }
    best
}

fn closest_triangles(primitive: [Vec3; 3], face: Face) -> Candidate {
    let points = face.vertices;
    for (i, j) in TRIANGLE_EDGES {
        if let Some((point, t, _)) =
            triangle_intersection([primitive[i], primitive[j]], points, face.normal)
        {
            return Candidate::new(point, point, edge_weights(i, j, t));
        }
    }
    if let Some(normal) = triangle_normal(primitive) {
        for (i, j) in TRIANGLE_EDGES {
            if let Some((point, _, weights)) =
                triangle_intersection([points[i], points[j]], primitive, normal)
            {
                return Candidate::new(point, point, weights);
            }
        }
    }

    let [a, b, c] = points;
    let [p, q, r] = primitive;
    let mut best = Candidate::new(p, closest_triangle_point(a, b, c, p).0, POINT_WEIGHTS);
    for (index, point) in primitive.into_iter().enumerate().skip(1) {
        let mut weights = [0.0; 3];
        weights[index] = 1.0;
        best.keep_closer(Candidate::new(
            point,
            closest_triangle_point(a, b, c, point).0,
            weights,
        ));
    }
    for point in points {
        let (closest, weights) = closest_triangle_point(p, q, r, point);
        best.keep_closer(Candidate::new(closest, point, weights));
    }
    for (i, j) in TRIANGLE_EDGES {
        let start = primitive[i];
        let end = primitive[j];
        for (k, l) in TRIANGLE_EDGES {
            let a = points[k];
            let b = points[l];
            let (s, t) = closest_segment_pair(start, end, a, b);
            best.keep_closer(Candidate::new(
                start + (end - start) * s,
                a + (b - a) * t,
                edge_weights(i, j, s),
            ));
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collider(points: [Vec3; 3]) -> MeshCollider {
        let mesh = TriangleMesh::new(points.to_vec(), vec![[0, 1, 2]]).unwrap();
        MeshCollider::new(Arc::new(mesh), Vec3::ZERO, 0.3).unwrap()
    }

    fn close(left: Vec3, right: Vec3) {
        assert!(
            (left - right).length() < 1e-14,
            "{left:?} differs from {right:?}"
        );
    }

    fn close_hit(actual: MeshHit, expected: MeshHit) {
        assert_eq!(actual.triangle, expected.triangle);
        close(actual.primitive_point, expected.primitive_point);
        close(actual.mesh_point, expected.mesh_point);
        close(actual.normal, expected.normal);
        assert!((actual.distance - expected.distance).abs() < 1e-14);
        for (a, b) in actual
            .primitive_weights
            .into_iter()
            .zip(expected.primitive_weights)
        {
            assert!((a - b).abs() < 1e-14);
        }
    }

    #[test]
    fn rotated_pose_matches_explicit_geometry_for_all_primitives() {
        let local = [Vec3::ZERO, Vec3::X, Vec3::Y];
        let translation = Vec3::new(2.0, -1.0, 3.0);
        let world = |local: Vec3| translation + Vec3::new(local.z, local.y, -local.x);
        let geometry = Arc::new(TriangleMesh::new(local.to_vec(), vec![[0, 1, 2]]).unwrap());
        let posed = MeshCollider::with_pose(
            Arc::clone(&geometry),
            translation,
            [2.0, 0.0, 2.0, 0.0],
            0.3,
        )
        .unwrap();
        let explicit = collider(local.map(world));

        let point = world(Vec3::new(0.2, 0.3, 0.25));
        assert!(posed.nearest_point(point, 0.24).is_none());
        let hit = posed.nearest_point(point, 0.26).unwrap();
        close(hit.normal, Vec3::X);
        close(hit.mesh_point, world(Vec3::new(0.2, 0.3, 0.0)));
        close_hit(hit, explicit.nearest_point(point, 0.26).unwrap());

        let segment = [Vec3::new(0.2, 0.3, -0.4), Vec3::new(0.2, 0.3, 0.6)].map(world);
        let expected = explicit.nearest_segment(segment, 0.0).unwrap();
        close_hit(posed.nearest_segment(segment, 0.0).unwrap(), expected);

        let query = [
            Vec3::new(0.2, 0.3, 0.25),
            Vec3::new(0.15, 0.2, 0.4),
            Vec3::new(0.4, 0.5, 0.32),
        ]
        .map(world);
        let expected = explicit.nearest_triangle(query, 0.26).unwrap();
        close_hit(posed.nearest_triangle(query, 0.26).unwrap(), expected);

        let offset = Vec3::new(-0.75, 3.0, 1.0);
        let moved = posed.translated(translation + offset).unwrap();
        assert!(Arc::ptr_eq(&geometry, &moved.mesh));
        let hit = moved.nearest_point(point + offset, 0.26).unwrap();
        close(hit.normal, Vec3::X);
        close(hit.mesh_point, world(Vec3::new(0.2, 0.3, 0.0)) + offset);
    }

    #[test]
    fn hinge_rotation_composes_the_original_pose_and_moves_witnesses_about_the_pivot() {
        let local = [Vec3::ZERO, Vec3::X, Vec3::Y];
        let translation = Vec3::new(2.0, -1.0, 3.0);
        let pivot = Vec3::new(1.0, 0.5, 2.0);
        let rotate = |v: Vec3| Vec3::new(-v.y, v.x, v.z);
        let world = |v: Vec3| pivot + rotate(translation + Vec3::new(v.z, v.y, -v.x) - pivot);
        let geometry = Arc::new(TriangleMesh::new(local.to_vec(), vec![[0, 1, 2]]).unwrap());
        let hinge = MeshCollider::with_pose(
            Arc::clone(&geometry),
            translation,
            [1.0, 0.0, 1.0, 0.0],
            0.4,
        )
        .unwrap()
        .rotated_about_hinge(pivot, Vec3::Z, std::f64::consts::FRAC_PI_2, 2.5)
        .unwrap();
        assert!(Arc::ptr_eq(&geometry, &hinge.mesh));
        let point = world(Vec3::new(0.2, 0.3, 0.25));
        let hit = hinge.nearest_point(point, 0.26).unwrap();
        close_hit(
            hit,
            collider(local.map(world))
                .nearest_point(point, 0.26)
                .unwrap(),
        );
        close(
            hinge.velocity_at(hit.mesh_point),
            (Vec3::Z * 2.5).cross(hit.mesh_point - pivot),
        );
    }

    #[test]
    fn quaternion_validation_and_scale_preserve_identity_and_rotation() {
        let identity = collider([Vec3::ZERO, Vec3::X, Vec3::Y]);
        let mesh = Arc::clone(&identity.mesh);
        for invalid in [
            [0.0; 4],
            [f64::INFINITY, 0.0, 0.0, 0.0],
            [1.0, 0.0, f64::NAN, 0.0],
        ] {
            assert!(MeshCollider::with_pose(Arc::clone(&mesh), Vec3::ZERO, invalid, 0.3).is_err());
        }
        let tiny = f64::from_bits(1);
        let point = Vec3::new(0.2, 0.3, 0.25);
        let identity_pose =
            MeshCollider::with_pose(Arc::clone(&mesh), Vec3::ZERO, [-tiny, 0.0, 0.0, 0.0], 0.3)
                .unwrap();
        assert_eq!(
            identity.nearest_point(point, 0.26),
            identity_pose.nearest_point(point, 0.26)
        );
        let point = Vec3::new(0.25, 0.3, -0.2);
        for scaled in [tiny, -1e308] {
            let posed = MeshCollider::with_pose(
                Arc::clone(&mesh),
                Vec3::ZERO,
                [scaled, 0.0, scaled, 0.0],
                0.3,
            )
            .unwrap();
            let hit = posed.nearest_point(point, 0.26).unwrap();
            close(hit.normal, Vec3::X);
            close(hit.mesh_point, Vec3::new(0.0, 0.3, -0.2));
            assert_eq!(hit.distance, 0.25);
        }
    }

    #[test]
    fn translated_point_query_has_winding_normal_and_enforces_cutoff() {
        let mesh = collider([Vec3::ZERO, Vec3::X, Vec3::Y])
            .translated(2.0 * Vec3::Z)
            .unwrap();
        let point = Vec3::new(0.2, 0.3, 2.25);
        assert!(mesh.nearest_point(point, 0.249).is_none());
        assert!(mesh.nearest_point(point, f64::NAN).is_none());
        let hit = mesh.nearest_point(point, 0.25).unwrap();
        assert_eq!(hit.primitive_point, point);
        assert_eq!(hit.primitive_weights, POINT_WEIGHTS);
        assert_eq!(hit.normal, Vec3::Z);
        assert_eq!(hit.distance, 0.25);
        close(hit.mesh_point, Vec3::new(0.2, 0.3, 2.0));
    }

    #[test]
    fn crossing_segment_finds_interior_feature_with_positive_endpoint_distances() {
        let mesh = collider([Vec3::ZERO, Vec3::X, Vec3::Y]);
        let middle = Vec3::new(0.25, 0.25, 0.0);
        let segment = [middle - Vec3::Z, middle + Vec3::Z];
        assert!(
            segment
                .into_iter()
                .all(|p| mesh.nearest_point(p, 0.5).is_none())
        );
        let hit = mesh.nearest_segment(segment, 0.0).unwrap();
        assert_eq!(hit.primitive_weights, [0.5, 0.5, 0.0]);
        assert_eq!(hit.primitive_point, middle);
        assert_eq!(hit.mesh_point, middle);
        assert_eq!(hit.distance, 0.0);
    }

    #[test]
    fn crossing_mesh_edge_finds_primitive_face_interior() {
        let mesh = collider([Vec3::Z, -Vec3::Z, Vec3::X + Vec3::Z]);
        let primitive = [
            Vec3::new(-2.0, -2.0, 0.0),
            Vec3::new(2.0, -2.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
        ];
        let hit = mesh.nearest_triangle(primitive, 0.0).unwrap();
        assert_eq!(hit.distance, 0.0);
        assert!(hit.primitive_weights.iter().all(|&weight| weight > 0.0));
        close(hit.primitive_point, Vec3::ZERO);
        close(
            hit.primitive_point,
            primitive
                .into_iter()
                .zip(hit.primitive_weights)
                .fold(Vec3::ZERO, |point, (vertex, weight)| {
                    point + vertex * weight
                }),
        );
    }

    #[test]
    fn coplanar_and_degenerate_query_primitives_use_boundary_features() {
        let mesh = collider([Vec3::ZERO, Vec3::X, Vec3::Y]);
        let a = Vec3::new(-0.25, 0.25, 0.0);
        let b = Vec3::new(1.5, 0.25, 0.0);
        assert_eq!(mesh.nearest_segment([a, b], 0.0).unwrap().distance, 0.0);
        assert_eq!(mesh.nearest_triangle([a, a, b], 0.0).unwrap().distance, 0.0);
        let near_face = [a + Vec3::Z, a + Vec3::Z, b + Vec3::Z];
        assert_eq!(mesh.nearest_triangle(near_face, 1.0).unwrap().distance, 1.0);
        assert!(TriangleMesh::new(vec![a, b], vec![[0, 1, 1]]).is_err());
    }

    #[test]
    fn bvh_matches_brute_force_with_stable_triangle_ties() {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        for index in 0..30 {
            let base = Vec3::new(
                (index % 5) as f64,
                (index / 5) as f64,
                (index % 3) as f64 / 8.0,
            );
            let first = vertices.len();
            vertices.extend([base, base + Vec3::X, base + Vec3::Y]);
            indices.push([first, first + 1, first + 2]);
        }
        indices.push(indices[0]);
        let mesh = TriangleMesh::new(vertices, indices).unwrap();
        let check = |primitive, limit| {
            let mut expected = Query::new(primitive, limit).unwrap();
            for (index, &face) in mesh.faces.iter().enumerate() {
                expected.consider_face(index, face);
            }
            let mut spatial = Query::new(primitive, limit).unwrap();
            mesh.search(mesh.nodes.len() - 1, &mut spatial);
            assert_eq!(spatial.best, expected.best);
            spatial.best
        };
        let tie = check(Primitive::Point(Vec3::new(0.25, 0.25, 0.0)), 1.0).unwrap();
        assert_eq!(tie.triangle, 0);
        for i in 0..13 {
            let p = Vec3::new(i as f64 * 0.41 - 0.5, i as f64 * 0.47, 0.31);
            check(Primitive::Point(p), 0.75);
            check(Primitive::Segment([p, p + Vec3::X - Vec3::Z]), 0.31);
            check(
                Primitive::Triangle([p, p + Vec3::X, p + Vec3::Y - Vec3::Z]),
                f64::INFINITY,
            );
        }
    }
}
