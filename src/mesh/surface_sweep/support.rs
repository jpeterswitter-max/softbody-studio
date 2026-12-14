use super::{
    Face, ROUND_OFF, SHELL_TOLERANCE, SurfaceSweep, closest_triangles, minimum, support_gaps,
};
use crate::Vec3;

const INTERVAL_LIMIT: usize = 64;

pub(super) fn certifies_clear(sweep: SurfaceSweep, face: Face, limit: f64) -> bool {
    let terminal = closest_triangles(sweep.sample(limit), face);
    let clearance = sweep.radius + ROUND_OFF;
    // This explicit witness cheaply rules out a clearance proof when the
    // endpoint is already within the shell.
    if terminal.distance_squared <= clearance * clearance {
        return false;
    }
    let mut budget = INTERVAL_LIMIT;
    certify_interval(sweep, face, 0.0, limit, &mut budget)
}

fn certify_interval(
    sweep: SurfaceSweep,
    face: Face,
    start: f64,
    end: f64,
    budget: &mut usize,
) -> bool {
    if *budget == 0 {
        return false;
    }
    *budget -= 1;
    let a = sweep.sample(start);
    let b = sweep.sample(end);
    let witness = closest_triangles(a, face);
    let clearance = sweep.radius + ROUND_OFF;
    if witness.distance_squared <= clearance * clearance {
        return false;
    }
    let Some(side) = (witness.primitive_point - witness.mesh_point).normalized() else {
        return false;
    };
    let initial_gap = minimum(support_gaps(side, a, face.vertices));
    let terminal_gap = minimum(support_gaps(side, b, face.vertices));
    if initial_gap.min(terminal_gap) >= clearance
        || rotating_axis_clears(a, b, face.vertices, sweep.radius, side)
    {
        return true;
    }
    let midpoint = start + (end - start) * 0.5;
    midpoint > start
        && midpoint < end
        && certify_interval(sweep, face, start, midpoint, budget)
        && certify_interval(sweep, face, midpoint, end, budget)
}

fn rotating_axis_clears(
    start: [Vec3; 3],
    end: [Vec3; 3],
    fixed: [Vec3; 3],
    radius: f64,
    side: Vec3,
) -> bool {
    // The moving face normal has degree two. Its Bernstein controls follow
    // from the cross product of its two linearly moving edge vectors.
    let u0 = start[1] - start[0];
    let v0 = start[2] - start[0];
    let u1 = end[1] - end[0];
    let v1 = end[2] - end[0];
    let face_axis = [
        u0.cross(v0),
        (u0.cross(v1) + u1.cross(v0)) * 0.5,
        u1.cross(v1),
    ];
    if bernstein_clearance(start, end, fixed, radius, face_axis, side) {
        return true;
    }
    for i in 0..3 {
        let a = start[(i + 1) % 3] - start[i];
        let b = end[(i + 1) % 3] - end[i];
        for j in 0..3 {
            // A moving edge crossed with a fixed edge gives a linear axis.
            // Elevate its degree to use the same quadratic representation.
            let edge = fixed[(j + 1) % 3] - fixed[j];
            let first = a.cross(edge);
            let last = b.cross(edge);
            if bernstein_clearance(
                start,
                end,
                fixed,
                radius,
                [first, (first + last) * 0.5, last],
                side,
            ) {
                return true;
            }
        }
    }
    false
}

fn bernstein_clearance(
    start: [Vec3; 3],
    end: [Vec3; 3],
    fixed: [Vec3; 3],
    radius: f64,
    axis: [Vec3; 3],
    side: Vec3,
) -> bool {
    let scale = axis[0].length();
    if !scale.is_finite() || scale <= 1e-9 {
        return false;
    }
    let orientation = if axis[0].dot(side) >= 0.0 {
        scale
    } else {
        -scale
    };
    let axis = axis.map(|p| p / orientation);
    let reference = axis[0];
    if reference.dot(side) < 0.95
        || axis[1].length_squared() > 4.0
        || axis[2].length_squared() > 4.0
    {
        return false;
    }
    let parallel = axis.map(|p| p.dot(reference));
    let minimum_parallel = minimum(parallel);
    if minimum_parallel < 0.5 {
        return false;
    }
    // For axis N = a * reference + b, |N| <= a + |b|²/(2a), with a > 0.
    // Bound a and b by their Bernstein controls on the whole interval. This
    // keeps the first-order variation of the axis length in the same polynomial
    // as the support gap, rather than replacing it with an unrelated maximum.
    let tangent_bound_squared = axis
        .into_iter()
        .zip(parallel)
        .map(|(p, dot)| (p - reference * dot).length_squared())
        .fold(0.0, f64::max);
    let bound = radius * tangent_bound_squared / (2.0 * minimum_parallel) + SHELL_TOLERANCE;
    let offset = reference * radius;
    for (first, last) in start.into_iter().zip(end) {
        for point in fixed {
            let first = first - point - offset;
            let last = last - point - offset;
            // Cubic Bernstein controls of N(t) · (moving(t) - fixed - offset).
            // All nine vertex pairs must prove separation of their convex hulls.
            let gap = [
                axis[0].dot(first),
                (axis[0].dot(last) + 2.0 * axis[1].dot(first)) / 3.0,
                (2.0 * axis[1].dot(last) + axis[2].dot(first)) / 3.0,
                axis[2].dot(last),
            ];
            if !gap.into_iter().all(|value| value > bound) {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clear_endpoints_do_not_certify_an_interior_shell_crossing() {
        let fixed = [Vec3::Z, -Vec3::Z, Vec3::new(0.5, 0.0, 0.0)];
        let face = Face {
            vertices: fixed,
            normal: -Vec3::Y,
            bounds: crate::mesh::Bounds::from_points(&fixed),
        };
        let start = [Vec3::new(-0.09, -0.5, 0.0); 3];
        let end = [Vec3::new(-0.09, 0.5, 0.0); 3];
        let sweep = SurfaceSweep::new(start, end, 0.1).unwrap();
        assert!(closest_triangles(start, face).distance_squared > 0.01);
        assert!(closest_triangles(end, face).distance_squared > 0.01);
        assert!(closest_triangles(sweep.sample(0.5), face).distance_squared < 0.01);
        assert!(!certifies_clear(sweep, face, 1.0));
    }
}
