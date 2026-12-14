//! Fixed-normal XPBD contact with fixed or reprojected material points.
use super::*;

/// A boundary node of the first body and a material point on the second.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct InterfacePoint {
    pub vertex: usize,
    pub face: [usize; 3],
    pub weights: [f64; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SolidInterface {
    /// Fixed world direction from the first body into the second.
    pub normal: Vec3,
    pub friction: f64,
    /// Reject a substep if the paired material points drift farther apart tangentially.
    pub max_offset_m: f64,
    /// Maximum acceptable residual penetration after the last sweep.
    pub tolerance_m: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct InterfaceReading {
    /// Frame-averaged force on the second body. The first gets its negative.
    pub force_on_second_n: Vec3,
    /// Final signed clearance after subtracting both contact radii.
    pub gap_m: f64,
    pub offset_m: f64,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct ProjectedReading {
    /// Correspondence at the end of the last substep.
    pub point: InterfacePoint,
    /// Force averaged over all mappings, final reprojected gap and local substep drift.
    pub reading: InterfaceReading,
}

// Intersect an infinite line parallel to n with a single-valued surface.
// Adjacent triangles can both contain the point on their common edge.
fn locate(
    vertex: usize,
    x: Vec3,
    y: &[Vec3],
    faces: &[[usize; 3]],
    n: Vec3,
) -> Result<InterfacePoint, String> {
    let mut hit: Option<(InterfacePoint, f64)> = None;
    for &face in faces {
        let [o, p, q] = face.map(|j| y[j]);
        let u = p - o;
        let v = q - o;
        let d = x - o;
        let det = u.cross(v).dot(n);
        if !det.is_finite() || det.abs() <= 1e-12 * u.length() * v.length() {
            return Err("degenerate projected interface triangle".into());
        }
        let s = d.cross(v).dot(n) / det;
        let t = u.cross(d).dot(n) / det;
        let w = [1. - s - t, s, t];
        if w.iter().any(|z| !z.is_finite()) {
            return Err("invalid projected coordinates".into());
        }
        if w.iter().any(|&z| z < -1e-10) {
            continue;
        }
        let depth = (u * s + v * t - d).dot(n);
        if let Some((_, prior)) = hit {
            if (prior - depth).abs() > 1e-10 {
                return Err(format!("ambiguous projected surface at vertex {vertex}"));
            }
            continue;
        }
        let weights = w.map(|z| z.max(0.));
        let total = weights.iter().sum::<f64>();
        hit = Some((
            InterfacePoint {
                vertex,
                face,
                weights: weights.map(|z| z / total),
            },
            depth,
        ));
    }
    hit.map(|(p, _)| p)
        .ok_or_else(|| format!("vertex {vertex} outside projected surface"))
}

struct Constraint {
    point: InterfacePoint,
    mobility: f64,
    lambda: Vec3,
    reading: InterfaceReading,
}

impl InterfacePoint {
    fn relative(&self, a: &[Vec3], b: &[Vec3]) -> Vec3 {
        let [u, v, w] = self.face;
        let [i, j, k] = self.weights;
        (b[u] - a[self.vertex]) * i + (b[v] - a[self.vertex]) * j + (b[w] - a[self.vertex]) * k
    }
}

impl Constraint {
    fn new(mut p: InterfacePoint, a: &Solid, b: &Solid) -> Result<Self, String> {
        let mut face = p.face;
        face.sort_unstable();
        let sum = p.weights.iter().sum::<f64>();
        if a.topology.boundary.binary_search(&p.vertex).is_err()
            || b.topology.boundary_faces.binary_search(&face).is_err()
            || p.weights.iter().any(|w| !w.is_finite() || *w < 0.)
            || (sum - 1.).abs() > 1e-10
        {
            return Err("interface needs boundary vertices, boundary triangles and nonnegative barycentric weights summing to one".into());
        }
        p.weights = p.weights.map(|v| v / sum);
        let mobility = a.properties.inverse_mass[p.vertex]
            + p.face
                .into_iter()
                .zip(p.weights)
                .map(|(j, w)| b.properties.inverse_mass[j] * w * w)
                .sum::<f64>();
        if !mobility.is_finite() {
            return Err("invalid interface mobility".into());
        }
        Ok(Self {
            point: p,
            mobility,
            lambda: Vec3::ZERO,
            reading: InterfaceReading::default(),
        })
    }

    fn project(&mut self, a: &mut Solid, b: &mut Solid, cfg: SolidInterface, clearance: f64) {
        if self.mobility == 0. {
            return;
        }
        let p = self.point;
        let n = cfg.normal;
        let relative = p.relative(&a.positions, &b.positions);
        let gap = relative.dot(n) - clearance;
        let old_normal = self.lambda.dot(n);
        let normal = (old_normal - gap / self.mobility).max(0.);
        // Project the accumulated tangential multiplier, not each correction
        // independently. Releasing a contact also releases its static friction.
        let travel = relative - p.relative(&a.previous, &b.previous);
        let mut tangent =
            self.lambda - n * old_normal - (travel - n * travel.dot(n)) / self.mobility;
        let limit = cfg.friction * normal;
        let length = tangent.length();
        if length > limit {
            tangent *= limit / length;
        }
        let next = n * normal + tangent;
        let delta = next - self.lambda;
        self.lambda = next;
        a.positions[p.vertex] -= delta * a.properties.inverse_mass[p.vertex];
        for (j, w) in p.face.into_iter().zip(p.weights) {
            b.positions[j] += delta * (w * b.properties.inverse_mass[j]);
        }
    }
}

impl Solid {
    /// Solve both XPBD solids in the same iteration loop. No other obstacles
    /// participate. On failure both solids retain their entry state.
    pub fn step_interface(
        &mut self,
        other: &mut Self,
        config: StepConfig,
        patch: SolidInterface,
        points: &[InterfacePoint],
    ) -> Result<Vec<InterfaceReading>, String> {
        let constraints = self.solve_patch(other, config, patch, points, None)?;
        Ok(constraints.into_iter().map(|c| c.reading).collect())
    }

    /// Refresh material-point correspondence at each substep on a single-valued
    /// surface. The supplied normal is fixed, and each probe must stay in bounds.
    pub fn step_projected_interface(
        &mut self,
        other: &mut Self,
        config: StepConfig,
        patch: SolidInterface,
        vertices: &[usize],
        faces: &[[usize; 3]],
    ) -> Result<Vec<ProjectedReading>, String> {
        let n = patch
            .normal
            .normalized()
            .ok_or("invalid interface normal")?;
        for &face in faces {
            let mut key = face;
            key.sort_unstable();
            if other.topology.boundary_faces.binary_search(&key).is_err() {
                return Err("projected interface requires boundary triangles".into());
            }
        }
        let points = vertices
            .iter()
            .map(|&i| {
                let &x = self.positions.get(i).ok_or("invalid interface vertex")?;
                locate(i, x, &other.positions, faces, n)
            })
            .collect::<Result<Vec<_>, String>>()?;
        let constraints = self.solve_patch(other, config, patch, &points, Some(faces))?;
        Ok(constraints
            .into_iter()
            .map(|c| ProjectedReading {
                point: c.point,
                reading: c.reading,
            })
            .collect())
    }

    fn solve_patch(
        &mut self,
        other: &mut Self,
        config: StepConfig,
        mut patch: SolidInterface,
        points: &[InterfacePoint],
        faces: Option<&[[usize; 3]]>,
    ) -> Result<Vec<Constraint>, String> {
        config.validate()?;
        patch.normal = patch
            .normal
            .normalized()
            .ok_or("invalid interface normal")?;
        if points.is_empty()
            || [patch.friction, patch.max_offset_m, patch.tolerance_m]
                .iter()
                .any(|v| !v.is_finite() || *v < 0.)
        {
            return Err(
                "interface requires points and finite nonnegative friction and limits".into(),
            );
        }
        let clearance = self.material().radius_m + other.material().radius_m;
        let h = config.dt / config.substeps as f64;
        let mut seen = BTreeSet::new();
        let mut constraints = Vec::with_capacity(points.len());
        for &p in points {
            if !seen.insert(p.vertex) {
                return Err("duplicate interface vertex".into());
            }
            constraints.push(Constraint::new(p, self, other)?);
        }
        for body in [&mut *self, &mut *other] {
            if body.solver != SolidSolver::Xpbd {
                return Err("solid interface requires XPBD".into());
            }
            body.prepare_substep(h)?;
            body.record_frame_start();
        }
        match solve(
            self,
            other,
            config,
            patch,
            &mut constraints,
            clearance,
            faces,
        ) {
            Ok(reports) => {
                for (body, report) in [self, other].into_iter().zip(reports) {
                    body.trial_loads = Some(PlaneLoads::default());
                    body.commit_frame(report);
                }
                Ok(constraints)
            }
            Err(e) => {
                self.restore_frame_start(&[]);
                other.restore_frame_start(&[]);
                Err(e)
            }
        }
    }
}

fn solve(
    a: &mut Solid,
    b: &mut Solid,
    config: StepConfig,
    patch: SolidInterface,
    constraints: &mut [Constraint],
    clearance: f64,
    faces: Option<&[[usize; 3]]>,
) -> Result<[SolidDiagnostics; 2], String> {
    let h = config.dt / config.substeps as f64;
    let mut reports = [SolidDiagnostics {
        min_volume_ratio: f64::INFINITY,
        ..Default::default()
    }; 2];
    for remaining in (1..=config.substeps).rev() {
        for body in [&mut *a, &mut *b] {
            body.previous.copy_from_slice(&body.positions);
            NodalMotion {
                positions: &mut body.positions,
                velocities: &mut body.velocities,
                anchors: &body.anchors,
                inverse_mass: &body.properties.inverse_mass,
            }
            .predict(
                &body.held_forces,
                config.gravity * h,
                (-config.damping * h).exp(),
                h,
                remaining,
            );
            for state in &mut body.tetrahedra {
                state.begin_substep();
            }
        }
        for c in &mut *constraints {
            c.lambda = Vec3::ZERO;
        }
        for _ in 0..config.iterations {
            for body in [&mut *a, &mut *b] {
                let offset = (body.elasticity == SolidElasticity::StableNeoHookean)
                    .then_some(1. - 2. * body.material().poisson_ratio);
                xpbd_sweep(
                    &body.topology,
                    &mut body.tetrahedra,
                    &mut body.positions,
                    &body.properties.inverse_mass,
                    offset,
                )?;
            }
            for c in &mut *constraints {
                c.project(a, b, patch, clearance);
            }
        }
        for (i, c) in constraints.iter_mut().enumerate() {
            let r = c.point.relative(&a.positions, &b.positions);
            let d = r.dot(patch.normal);
            let gap = if let Some(faces) = faces {
                let j = c.point.vertex;
                let point = locate(j, a.positions[j], &b.positions, faces, patch.normal)?;
                let updated = Constraint::new(point, a, b)?;
                c.point = updated.point;
                c.mobility = updated.mobility;
                c.point
                    .relative(&a.positions, &b.positions)
                    .dot(patch.normal)
                    - clearance
            } else {
                d - clearance
            };
            let row = &mut c.reading;
            row.gap_m = gap;
            row.offset_m = (r - patch.normal * d).length();
            row.force_on_second_n += c.lambda / h / config.dt;
            if !row.force_on_second_n.is_finite()
                || !row.gap_m.is_finite()
                || !row.offset_m.is_finite()
                || row.gap_m < -patch.tolerance_m
                || d - clearance < -patch.tolerance_m
                || row.offset_m > patch.max_offset_m
            {
                return Err(format!(
                    "interface point {i} outside limits: gap {} m, offset {} m",
                    row.gap_m, row.offset_m
                ));
            }
            if remaining == 1 {
                for report in &mut reports {
                    report.active_contacts += usize::from(c.lambda.dot(patch.normal) > 0.);
                    report.max_penetration_m = report.max_penetration_m.max(-row.gap_m);
                }
            }
        }
        for (body, report) in [&mut *a, &mut *b].into_iter().zip(&mut reports) {
            for ((v, &x), &old) in body
                .velocities
                .iter_mut()
                .zip(&body.positions)
                .zip(&body.previous)
            {
                *v = (x - old) / h;
                if !v.is_finite() {
                    return Err("nonfinite interface velocity".into());
                }
            }
            for tet in &body.topology.tetrahedra {
                tet.measure(
                    &body.positions,
                    (remaining == 1).then_some(&mut *report),
                    None,
                )
                .map_err(|e| e.message().to_owned())?;
            }
        }
    }
    Ok(reports)
}

#[cfg(test)]
mod projection_tests {
    use super::*;

    #[test]
    fn oblique_surface_interpolates_and_rejects_overlapping_depths() {
        let vertices = [
            Vec3::ZERO,
            Vec3::X,
            Vec3::Y + Vec3::Z,
            Vec3::Z,
            Vec3::X + Vec3::Z,
            Vec3::Y + Vec3::Z * 2.,
        ];
        let p = Vec3::new(0.25, 0.5, 2.);
        let hit = locate(7, p, &vertices, &[[0, 1, 2]], -Vec3::Z).unwrap();
        assert_eq!(hit.weights, [0.25, 0.25, 0.5]);
        assert!(
            locate(7, p, &vertices, &[[0, 1, 2], [3, 4, 5]], -Vec3::Z)
                .unwrap_err()
                .contains("ambiguous")
        );
        assert!(
            locate(7, p, &vertices, &[[0, 1, 2]], Vec3::X)
                .unwrap_err()
                .contains("degenerate")
        );
    }
}
