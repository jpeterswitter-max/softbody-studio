use std::sync::Arc;

use crate::Vec3;

use super::Cloth;

pub(super) type MembraneWeights = [[f64; 3]; 2];

#[derive(Clone, Debug)]
pub(super) struct Weave {
    pub(super) uv: Arc<[[f64; 2]]>,
    pub(super) weft_compliance_ratio: f64,
    pub(super) legacy_weights: Arc<[MembraneWeights]>,
}

pub(crate) struct PreparedWeave {
    pub(super) settings: Weave,
    pub(super) weights: Vec<MembraneWeights>,
}

impl PreparedWeave {
    pub(super) fn new(
        cloth: &Cloth,
        uv: Arc<[[f64; 2]]>,
        weft_compliance_ratio: f64,
    ) -> Result<Self, String> {
        if uv.len() != cloth.rest.len() || uv.iter().flatten().any(|value| !value.is_finite()) {
            return Err("cloth weave needs one finite UV pair per rest vertex".into());
        }
        if !weft_compliance_ratio.is_finite() || weft_compliance_ratio <= 0.0 {
            return Err("cloth weft compliance ratio must be finite and positive".into());
        }
        let legacy_weights = match &cloth.weave {
            Some(weave) => Arc::clone(&weave.legacy_weights),
            None => cloth
                .membrane
                .iter()
                .map(|triangle| triangle.weights)
                .collect(),
        };
        let weights = cloth
            .membrane
            .iter()
            .zip(legacy_weights.iter())
            .enumerate()
            .map(|(index, (triangle, &legacy))| {
                let warp = cloth
                    .membrane_scales
                    .as_ref()
                    .map_or(triangle.compliance[0], |scales| scales.resolved[index][0]);
                validate_weft_compliance(warp, weft_compliance_ratio, index)?;
                rotate_weights(
                    triangle.vertices.map(|vertex| cloth.rest[vertex]),
                    triangle.vertices.map(|vertex| uv[vertex]),
                    legacy,
                )
                .ok_or_else(|| {
                    format!("cloth triangle {index} has degenerate UVs or an invalid weave frame")
                })
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            settings: Weave {
                uv,
                weft_compliance_ratio,
                legacy_weights,
            },
            weights,
        })
    }
}

pub(super) fn validate_weft_compliance(warp: f64, ratio: f64, index: usize) -> Result<(), String> {
    let weft = warp * ratio;
    if !weft.is_finite() || (warp > 0.0 && weft == 0.0) {
        return Err(format!(
            "cloth triangle {index} weft compliance is outside the numerical range"
        ));
    }
    Ok(())
}

fn normalized_uv_edges([a, b, c]: [f64; 3]) -> Option<[f64; 2]> {
    let mut edges = [b - a, c - a];
    if edges.iter().any(|edge| !edge.is_finite()) {
        let coordinate_scale = a.abs().max(b.abs()).max(c.abs());
        let origin = a / coordinate_scale;
        edges = [b / coordinate_scale - origin, c / coordinate_scale - origin];
    }
    let scale = edges[0].abs().max(edges[1].abs());
    (scale > 0.0 && scale.is_finite()).then(|| edges.map(|edge| edge / scale))
}

fn rotate_weights(
    [a, b, c]: [Vec3; 3],
    uv: [[f64; 2]; 3],
    [x, y]: MembraneWeights,
) -> Option<MembraneWeights> {
    let [du_ab, du_ac] = normalized_uv_edges(uv.map(|[u, _]| u))?;
    let [dv_ab, dv_ac] = normalized_uv_edges(uv.map(|[_, v]| v))?;
    let determinant = du_ab * dv_ac - du_ac * dv_ab;
    if determinant.abs() <= 16.0 * f64::EPSILON {
        return None;
    }

    let ab = b - a;
    let ac = c - a;
    let length = ab.length();
    let width = ab.dot(ac) / length;
    let height = ab.cross(ac).length() / length;
    // The derivative at fixed V is proportional to ab*dV_ac - ac*dV_ab.
    // Express it in the legacy orthonormal frame and orient toward +U.
    let warp_x = length * dv_ac - width * dv_ab;
    let warp_y = -height * dv_ab;
    let norm = warp_x.hypot(warp_y);
    if norm == 0.0 || !norm.is_finite() {
        return None;
    }
    let cosine = (warp_x / norm) * determinant.signum();
    let sine = (warp_y / norm) * determinant.signum();
    let weights_for = |along_x: f64, along_y: f64| {
        let wb = x[1] * along_x + y[1] * along_y;
        let wc = x[2] * along_x + y[2] * along_y;
        [-wb - wc, wb, wc]
    };
    let weights = [weights_for(cosine, sine), weights_for(-sine, cosine)];
    weights
        .iter()
        .flatten()
        .all(|value| value.is_finite())
        .then_some(weights)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::StepConfig;
    use crate::cloth::ClothMaterial;

    const UV: [[f64; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];

    #[test]
    fn skewed_uvs_define_an_orthogonal_rest_frame_on_a_tilted_triangle() {
        let rest = [
            Vec3::new(0.2, -0.1, 0.35),
            Vec3::new(0.32, 0.07, 0.43),
            Vec3::new(0.18, 0.02, 0.51),
        ];
        let uv = [[0.2, 0.4], [0.9, 0.7], [0.6, 1.8]];
        let ab = rest[1] - rest[0];
        let ac = rest[2] - rest[0];
        let warp = (ab * (uv[2][1] - uv[0][1]) - ac * (uv[1][1] - uv[0][1]))
            .normalized()
            .unwrap();
        let weft = ab.cross(ac).normalized().unwrap().cross(warp);
        let rotate = |p: Vec3| Vec3::new(p.z, p.x, p.y);

        let variants = [
            (rest, uv, [0, 1, 2], warp, weft),
            (rest, uv.map(|[u, v]| [-u, v]), [0, 1, 2], -warp, -weft),
            (rest, uv.map(|[u, v]| [u, -v]), [0, 1, 2], warp, weft),
            (
                rest,
                uv.map(|[u, v]| [u * 1e120 + 2e119, v * 1e-110 - 3e-110]),
                [0, 1, 2],
                warp,
                weft,
            ),
            (rest, uv, [0, 2, 1], warp, -weft),
            (
                rest.map(|p| rotate(p) + Vec3::new(1.0, -2.0, 4.0)),
                uv,
                [0, 1, 2],
                rotate(warp),
                rotate(weft),
            ),
        ];
        for (points, chart, face, expected_warp, expected_weft) in variants {
            let mut cloth =
                Cloth::new(points.to_vec(), vec![face], &[], ClothMaterial::default()).unwrap();
            cloth.set_weave(Arc::from(chart), 3.0).unwrap();
            let [w, t] = cloth.membrane[0].deformation(&points);
            assert!((w - expected_warp).length() < 1e-13, "{w:?}");
            assert!((t - expected_weft).length() < 1e-13, "{t:?}");
            let report = cloth.diagnostics(&[]);
            assert!(report.max_stretch_error < 1e-13);
            assert!(report.max_shear_error < 1e-13);
        }
    }

    #[test]
    fn extreme_uv_units_and_mirrored_winding_keep_warp_direction() {
        let rest = [Vec3::ZERO, Vec3::X, Vec3::Y];
        let tiny = f64::from_bits(1);
        for (coordinates, face) in [
            (
                [
                    [-f64::MAX, -f64::MAX],
                    [f64::MAX, -f64::MAX],
                    [-f64::MAX, f64::MAX],
                ],
                [0, 2, 1],
            ),
            ([[0.0, 0.0], [tiny, 0.0], [0.0, tiny]], [0, 1, 2]),
        ] {
            let mut cloth =
                Cloth::new(rest.to_vec(), vec![face], &[], ClothMaterial::default()).unwrap();
            cloth.set_weave(Arc::from(coordinates), 2.0).unwrap();
            let [warp, weft] = cloth.membrane[0].deformation(&rest);
            assert_eq!(warp, Vec3::X);
            assert_eq!(weft.y.abs(), 1.0);
        }
    }

    #[test]
    fn warp_and_weft_traction_follow_their_green_strain_compliance() {
        let length = 0.12;
        let force = 0.8;
        let ratio = 3.0;
        let stretch_compliance = 0.002;
        let area = length * length / 2.0;
        let material = ClothMaterial {
            stretch_compliance,
            shear_compliance: 0.004,
            ..ClothMaterial::default()
        };
        let config = StepConfig {
            dt: 0.000125,
            substeps: 1,
            iterations: 12,
            gravity: Vec3::ZERO,
            damping: 18.0,
        };
        for (axis, free_vertex, pinned_vertex, compliance_ratio) in
            [(Vec3::X, 1, 2, 1.0), (Vec3::Y, 2, 1, ratio)]
        {
            let rest = [Vec3::ZERO, Vec3::X * length, Vec3::Y * length];
            let mut cloth = Cloth::new(
                rest.to_vec(),
                vec![[0, 1, 2]],
                &[0, pinned_vertex],
                material,
            )
            .unwrap();
            cloth.set_weave(Arc::from(&UV[..3]), ratio).unwrap();
            let mut loads = [Vec3::ZERO; 3];
            loads[free_vertex] = axis * force;
            cloth.set_vertex_forces(&loads).unwrap();
            for _ in 0..8000 {
                cloth.step(config, &[]).unwrap();
            }
            let dimensionless_load = force * length * stretch_compliance * compliance_ratio / area;
            let (mut low, mut high) = (1.0, 2.0);
            for _ in 0..54 {
                let stretch = (low + high) * 0.5;
                if stretch * (stretch * stretch - 1.0) * 0.5 < dimensionless_load {
                    low = stretch;
                } else {
                    high = stretch;
                }
            }
            let exact = length * (low + high) * 0.5;
            let measured = cloth.positions()[free_vertex].dot(axis);
            assert!((measured - exact).abs() < 3e-6, "{measured} versus {exact}");
            assert!(cloth.velocities()[free_vertex].length() < 1e-7);
            assert!(cloth.diagnostics(&[]).max_shear_error < 1e-12);
        }
    }

    #[test]
    fn staged_updates_clear_and_material_reset_preserve_the_correct_state() {
        let points = vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::X + Vec3::Y];
        let triangles = vec![[0, 1, 2], [1, 3, 2]];
        let mut cloth = Cloth::new(points, triangles, &[0], ClothMaterial::default()).unwrap();
        let config = StepConfig {
            dt: 0.001,
            ..StepConfig::default()
        };
        cloth.set_self_contact_friction(0.35).unwrap();
        cloth
            .set_vertex_forces(&[Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z])
            .unwrap();
        cloth.set_anchor(0, Vec3::new(0.003, 0.002, 0.006)).unwrap();
        cloth.step(config, &[]).unwrap();

        let mut legacy = cloth.clone();
        let uv: Arc<[[f64; 2]]> = Arc::from(UV);
        let prepared = cloth.prepare_weave(Arc::clone(&uv), 3.0).unwrap();
        assert!(cloth.weave().is_none());
        cloth.commit_weave(prepared);
        assert_eq!(cloth.positions(), legacy.positions());
        assert_eq!(cloth.velocities(), legacy.velocities());
        assert_eq!(cloth.vertex_forces(), legacy.vertex_forces());
        assert_eq!(cloth.anchors, legacy.anchors);
        let checkpoint = cloth.clone();

        let bad_charts = [
            Arc::from(&UV[..3]),
            Arc::from(UV.map(|[u, v]| [u, v * f64::NAN])),
            Arc::from([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 0.5]]),
        ];
        for bad in bad_charts {
            assert!(cloth.set_weave(bad, 2.0).is_err());
            assert_eq!(cloth.weave(), checkpoint.weave());
        }
        for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            assert!(cloth.set_weave(Arc::clone(&uv), bad).is_err());
            assert_eq!(cloth.weave(), checkpoint.weave());
        }

        let alternate = Arc::from(UV.map(|[u, v]| [v, u]));
        let mut direct = legacy.clone();
        direct.set_weave(Arc::clone(&alternate), 2.0).unwrap();
        cloth.set_weave(alternate, 2.0).unwrap();
        for (direct, staged) in direct.membrane.iter().zip(&cloth.membrane) {
            assert_eq!(direct.weights, staged.weights);
        }
        cloth.clear_weave();
        assert!(cloth.weave().is_none());
        for _ in 0..8 {
            assert_eq!(cloth.step(config, &[]), legacy.step(config, &[]));
            let bits = |p: &Vec3| [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()];
            assert!(
                cloth
                    .positions()
                    .iter()
                    .map(bits)
                    .eq(legacy.positions().iter().map(bits))
            );
            assert!(
                cloth
                    .velocities()
                    .iter()
                    .map(bits)
                    .eq(legacy.velocities().iter().map(bits))
            );
        }

        cloth = checkpoint;
        cloth.reset();
        assert_eq!(cloth.weave(), Some((uv.as_ref(), 3.0)));
        let material = ClothMaterial {
            stretch_compliance: 0.02,
            ..cloth.material()
        };
        cloth.reset_with_material(material).unwrap();
        assert!(Arc::ptr_eq(&cloth.weave.as_ref().unwrap().uv, &uv));
        assert_eq!(cloth.self_contact_friction(), Some(0.35));
        let h = 0.01;
        let triangle = &mut cloth.membrane[0];
        triangle.prepare(h, Some(3.0));
        assert_eq!(triangle.alpha[0], (0.02 / 0.5) / h / h);
        assert_eq!(triangle.alpha[1], (0.02 / 0.5 * 3.0) / h / h);

        cloth.set_weave(Arc::clone(&uv), 1e15).unwrap();
        let overflow = ClothMaterial {
            stretch_compliance: 1e299,
            ..material
        };
        assert!(cloth.reset_with_material(overflow).is_err());
        assert_eq!(cloth.material(), material);
        assert_eq!(cloth.weave(), Some((uv.as_ref(), 1e15)));
    }
}
