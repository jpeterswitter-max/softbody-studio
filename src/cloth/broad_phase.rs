use crate::Vec3;

#[derive(Clone, Copy, Debug)]
struct ContactBounds {
    index: usize,
    min: [f64; 3],
    max: [f64; 3],
}

impl ContactBounds {
    fn new(index: usize, points: &[Vec3]) -> Self {
        let initial = coordinates(points[0]);
        let mut bounds = Self {
            index,
            min: initial,
            max: initial,
        };
        for &point in &points[1..] {
            for (axis, coordinate) in coordinates(point).into_iter().enumerate() {
                bounds.min[axis] = bounds.min[axis].min(coordinate);
                bounds.max[axis] = bounds.max[axis].max(coordinate);
            }
        }
        bounds
    }

    #[cfg(test)]
    fn contains_with_gap(self, point: [f64; 3], gap: f64) -> bool {
        (0..3).all(|i| self.min[i] - gap <= point[i] && point[i] <= self.max[i] + gap)
    }

    #[cfg(test)]
    fn overlaps_with_gap(self, other: Self, gap: f64) -> bool {
        (0..3).all(|i| self.min[i] - gap <= other.max[i] && other.min[i] <= self.max[i] + gap)
    }

    fn longest_axis(self) -> usize {
        (0..3)
            .max_by(|&i, &j| (self.max[i] - self.min[i]).total_cmp(&(self.max[j] - self.min[j])))
            .unwrap()
    }
}

fn coordinates(point: Vec3) -> [f64; 3] {
    [point.x, point.y, point.z]
}

// Reference implementation from before bounds and ordering were reused.
#[cfg(test)]
#[derive(Default)]
struct SweepCandidates {
    vertex_order: Vec<usize>,
    faces: Vec<ContactBounds>,
    edges: Vec<ContactBounds>,
    active_faces: Vec<usize>,
    vertex_faces: Vec<[usize; 2]>,
    edge_pairs: Vec<[usize; 2]>,
}

#[cfg(test)]
impl SweepCandidates {
    fn update(
        &mut self,
        positions: &[Vec3],
        triangles: &[[usize; 3]],
        edges: &[[usize; 2]],
        gap: f64,
    ) {
        let extent = ContactBounds::new(0, positions);
        let axis = (0..3)
            .max_by(|&i, &j| {
                (extent.max[i] - extent.min[i]).total_cmp(&(extent.max[j] - extent.min[j]))
            })
            .unwrap();
        let order_bounds = |a: &ContactBounds, b: &ContactBounds| {
            a.min[axis]
                .total_cmp(&b.min[axis])
                .then(a.index.cmp(&b.index))
        };
        self.faces.clear();
        self.faces.extend(
            triangles
                .iter()
                .enumerate()
                .map(|(i, triangle)| ContactBounds::new(i, &triangle.map(|v| positions[v]))),
        );
        self.faces.sort_unstable_by(order_bounds);
        self.edges.clear();
        self.edges.extend(
            edges
                .iter()
                .enumerate()
                .map(|(i, edge)| ContactBounds::new(i, &edge.map(|v| positions[v]))),
        );
        self.edges.sort_unstable_by(order_bounds);
        self.vertex_order.clear();
        self.vertex_order.extend(0..positions.len());
        self.vertex_order.sort_unstable_by(|&a, &b| {
            coordinates(positions[a])[axis]
                .total_cmp(&coordinates(positions[b])[axis])
                .then(a.cmp(&b))
        });

        self.vertex_faces.clear();
        self.active_faces.clear();
        let mut next_face = 0;
        for &vertex in &self.vertex_order {
            let point = coordinates(positions[vertex]);
            while next_face < self.faces.len()
                && self.faces[next_face].min[axis] - gap <= point[axis]
            {
                self.active_faces.push(next_face);
                next_face += 1;
            }
            self.active_faces
                .retain(|&i| self.faces[i].max[axis] + gap >= point[axis]);
            for &i in &self.active_faces {
                let face = self.faces[i];
                if !triangles[face.index].contains(&vertex) && face.contains_with_gap(point, gap) {
                    self.vertex_faces.push([vertex, face.index]);
                }
            }
        }
        // Keep the projection order independent of which world axis is longest.
        self.vertex_faces.sort_unstable();

        self.edge_pairs.clear();
        for (start, &first) in self.edges.iter().enumerate() {
            for &second in &self.edges[start + 1..] {
                if second.min[axis] > first.max[axis] + gap {
                    break;
                }
                let first_edge = edges[first.index];
                let second_edge = edges[second.index];
                if !first_edge.iter().any(|v| second_edge.contains(v))
                    && first.overlaps_with_gap(second, gap)
                {
                    self.edge_pairs
                        .push([first.index.min(second.index), first.index.max(second.index)]);
                }
            }
        }
        self.edge_pairs.sort_unstable();
    }
}

#[derive(Clone, Debug, Default)]
pub(super) struct ClothContactCandidates {
    vertex_order: Vec<usize>,
    faces: Vec<ContactBounds>,
    edges: Vec<ContactBounds>,
    active_faces: Vec<usize>,
    pub(super) vertex_faces: Vec<[usize; 2]>,
    pub(super) edge_pairs: Vec<[usize; 2]>,
}

impl ClothContactCandidates {
    fn update_bounds<const N: usize>(
        output: &mut Vec<ContactBounds>,
        positions: &[Vec3],
        primitives: &[[usize; N]],
    ) {
        let bounds = |index: usize| {
            ContactBounds::new(index, &primitives[index].map(|vertex| positions[vertex]))
        };
        if output.is_empty() {
            output.extend((0..primitives.len()).map(bounds));
        } else {
            // Keep the previous sweep order as the starting point for sorting.
            for previous in output {
                *previous = bounds(previous.index);
            }
        }
    }

    pub(super) fn update(
        &mut self,
        positions: &[Vec3],
        triangles: &[[usize; 3]],
        edges: &[[usize; 2]],
        gap: f64,
    ) {
        let extent = ContactBounds::new(0, positions);
        let axis = extent.longest_axis();
        let (first_other, second_other) = ((axis + 1) % 3, (axis + 2) % 3);
        let first_width = extent.max[first_other] - extent.min[first_other];
        let second_width = extent.max[second_other] - extent.min[second_other];
        let (u, v) = if first_width >= second_width {
            (first_other, second_other)
        } else {
            (second_other, first_other)
        };
        let order_bounds = |a: &ContactBounds, b: &ContactBounds| {
            a.min[axis]
                .total_cmp(&b.min[axis])
                .then(a.index.cmp(&b.index))
        };
        Self::update_bounds(&mut self.faces, positions, triangles);
        self.faces.sort_unstable_by(order_bounds);
        Self::update_bounds(&mut self.edges, positions, edges);
        self.edges.sort_unstable_by(order_bounds);
        if self.vertex_order.is_empty() {
            self.vertex_order.extend(0..positions.len());
        }
        self.vertex_order.sort_unstable_by(|&a, &b| {
            coordinates(positions[a])[axis]
                .total_cmp(&coordinates(positions[b])[axis])
                .then(a.cmp(&b))
        });

        for face in &mut self.faces {
            face.min = face.min.map(|value| value - gap);
            face.max = face.max.map(|value| value + gap);
        }
        self.vertex_faces.clear();
        self.active_faces.clear();
        let mut next_face = 0;
        for &vertex in &self.vertex_order {
            let point = coordinates(positions[vertex]);
            while next_face < self.faces.len() && self.faces[next_face].min[axis] <= point[axis] {
                self.active_faces.push(next_face);
                next_face += 1;
            }
            self.active_faces
                .retain(|&i| self.faces[i].max[axis] >= point[axis]);
            for &i in &self.active_faces {
                let face = self.faces[i];
                // Insertion and retention already test both inequalities on axis.
                if face.min[u] <= point[u]
                    && point[u] <= face.max[u]
                    && face.min[v] <= point[v]
                    && point[v] <= face.max[v]
                    && !triangles[face.index].contains(&vertex)
                {
                    self.vertex_faces.push([vertex, face.index]);
                }
            }
        }
        self.vertex_faces.sort_unstable();

        self.edge_pairs.clear();
        for (start, &first) in self.edges.iter().enumerate() {
            let low = first.min.map(|value| value - gap);
            let high = first.max.map(|value| value + gap);
            for second in &self.edges[start + 1..] {
                if second.min[axis] > high[axis] {
                    break;
                }
                // Expand only the earlier edge: swapping the expansion at a
                // binary64 boundary can change the inclusion result.
                if low[u] <= second.max[u]
                    && second.min[u] <= high[u]
                    && low[v] <= second.max[v]
                    && second.min[v] <= high[v]
                    && low[axis] <= second.max[axis]
                    && second.min[axis] <= high[axis]
                    && !edges[first.index]
                        .iter()
                        .any(|v| edges[second.index].contains(v))
                {
                    self.edge_pairs
                        .push([first.index.min(second.index), first.index.max(second.index)]);
                }
            }
        }
        self.edge_pairs.sort_unstable();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn compare(
        coherent: &mut ClothContactCandidates,
        positions: &[Vec3],
        triangles: &[[usize; 3]],
        edges: &[[usize; 2]],
        gap: f64,
    ) {
        let mut sweep = SweepCandidates::default();
        sweep.update(positions, triangles, edges, gap);
        coherent.update(positions, triangles, edges, gap);
        assert_eq!(coherent.vertex_faces, sweep.vertex_faces);
        assert_eq!(coherent.edge_pairs, sweep.edge_pairs);
    }

    #[test]
    fn reused_order_matches_the_reference_on_flat_folded_and_reordered_meshes() {
        let side = 16;
        let rest: Vec<_> = (0..side * side)
            .map(|i| Vec3::new((i % side) as f64, (i / side) as f64, 0.0))
            .collect();
        let triangles: Vec<_> = (0..side - 1)
            .flat_map(|y| {
                (0..side - 1).flat_map(move |x| {
                    let i = y * side + x;
                    [[i, i + 1, i + side + 1], [i, i + side + 1, i + side]]
                })
            })
            .collect();
        let edges: Vec<_> = triangles
            .iter()
            .flat_map(|&[a, b, c]| [(a, b), (b, c), (c, a)].map(|(a, b)| [a.min(b), a.max(b)]))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let gap = 1.0 / 512.0;
        let mut coherent = ClothContactCandidates::default();
        compare(&mut coherent, &rest, &triangles, &edges, gap);
        let flat_face_candidates = coherent.vertex_faces.len();

        let folded: Vec<_> = rest
            .iter()
            .map(|p| {
                let fold = p.x < 8.0;
                let x = if fold { p.x } else { 15.0 - p.x + 0.25 };
                let z = if fold { -0.0 } else { gap / 2.0 };
                Vec3::new(x, p.y, z)
            })
            .collect();
        compare(&mut coherent, &folded, &triangles, &edges, gap);
        assert!(coherent.vertex_faces.len() > flat_face_candidates);
        assert!(!coherent.edge_pairs.is_empty());

        // Replace many adjacent entries in the prior frame's spatial order.
        let reordered: Vec<_> = (0..rest.len())
            .map(|i| {
                let point = rest[(i * 223 + 31) % rest.len()];
                Vec3::new(-0.0, point.y, point.x)
            })
            .collect();
        compare(&mut coherent, &reordered, &triangles, &edges, gap);
        compare(&mut coherent, &rest, &triangles, &edges, gap);

        let mut invalid = folded;
        invalid[3].x = f64::INFINITY;
        invalid[157].z = f64::NAN;
        compare(&mut coherent, &invalid, &triangles, &edges, gap);
        compare(&mut coherent, &rest, &triangles, &edges, gap);
    }

    #[test]
    fn axis_ties_and_binary64_gap_boundaries_match_the_sweep() {
        let gap = 0.002;
        let a: f64 = -0.0037103294531840685;
        let b: f64 = -0.0017103294531840682;
        assert!(b > a + gap && b - gap <= a);
        let mut points = vec![
            Vec3::new(a - 0.001, -0.0, 0.0),
            Vec3::new(a, 1.0, 1.0),
            Vec3::new(b, 0.0, 0.0),
            Vec3::new(b + 0.001, 1.0, 1.0),
        ];
        let mut edges = vec![[0, 1], [2, 3]];
        for x in 1..=8 {
            let start = points.len();
            let x = x as f64 * 0.05;
            points.push(Vec3::new(x, 0.25, 0.25));
            points.push(Vec3::new(x, 0.75, 0.75));
            edges.push([start, start + 1]);
        }
        let mut coherent = ClothContactCandidates::default();
        compare(&mut coherent, &points, &[], &edges, gap);
        assert!(!coherent.edge_pairs.contains(&[0, 1]));
        // The tied longest axis is z. Signed zero now makes B first.
        points[0].z = 0.0;
        points[2].z = -0.0;
        compare(&mut coherent, &points, &[], &edges, gap);
        assert!(coherent.edge_pairs.contains(&[0, 1]));

        let top = 0.375_f64;
        let points = [
            Vec3::new(-0.25, -0.25, 0.0),
            Vec3::new(0.25, -0.25, 0.0),
            Vec3::new(0.0, 0.25, 0.0),
            Vec3::new(0.0, top, 0.0),
            Vec3::new(0.0, f64::from_bits(top.to_bits() + 1), 0.0),
            Vec3::new(0.0, f64::from_bits(top.to_bits() - 1), 0.0),
        ];
        let triangles = [[0, 1, 2]];
        let mut coherent = ClothContactCandidates::default();
        compare(&mut coherent, &points, &triangles, &[], 0.125);
        assert_eq!(coherent.vertex_faces, [[3, 0], [5, 0]]);
    }
}
