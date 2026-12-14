use std::sync::Arc;

use super::Cloth;
use super::weave::validate_weft_compliance;

#[derive(Clone, Debug)]
pub(super) struct MembraneScales {
    pub(super) authored: Arc<[[f64; 2]]>,
    pub(super) resolved: Arc<[[f64; 2]]>,
}

pub(crate) struct PreparedMembraneScales {
    pub(super) scales: Option<MembraneScales>,
}

impl PreparedMembraneScales {
    pub(super) fn new(cloth: &Cloth, authored: Arc<[[f64; 2]]>) -> Result<Self, String> {
        if authored.len() != cloth.membrane.len()
            || authored
                .iter()
                .flatten()
                .any(|value| !value.is_finite() || *value <= 0.0)
        {
            return Err("cloth membrane scales need one finite positive stretch and shear pair per triangle".into());
        }
        let weft_ratio = cloth
            .weave
            .as_ref()
            .map(|weave| weave.weft_compliance_ratio);
        let resolved = cloth
            .membrane
            .iter()
            .zip(authored.iter())
            .enumerate()
            .map(|(index, (triangle, &[stretch_scale, shear_scale]))| {
                let [stretch, shear] = triangle.compliance;
                let warp = scaled_compliance(stretch, stretch_scale, index, "stretch")?;
                let shear = scaled_compliance(shear, shear_scale, index, "shear")?;
                if let Some(ratio) = weft_ratio {
                    validate_weft_compliance(warp, ratio, index)?;
                }
                Ok([warp, shear])
            })
            .collect::<Result<_, String>>()?;
        Ok(Self {
            scales: Some(MembraneScales { authored, resolved }),
        })
    }

    pub(super) fn clear(cloth: &Cloth) -> Result<Self, String> {
        if let (Some(weave), Some(_)) = (&cloth.weave, &cloth.membrane_scales) {
            for (index, triangle) in cloth.membrane.iter().enumerate() {
                validate_weft_compliance(
                    triangle.compliance[0],
                    weave.weft_compliance_ratio,
                    index,
                )?;
            }
        }
        Ok(Self { scales: None })
    }
}

fn scaled_compliance(base: f64, scale: f64, index: usize, component: &str) -> Result<f64, String> {
    let value = base * scale;
    if !value.is_finite() || (base > 0.0 && value == 0.0) {
        return Err(format!(
            "cloth triangle {index} scaled {component} compliance is outside the numerical range"
        ));
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{StepConfig, Vec3, cloth::ClothMaterial};

    fn triangle(material: ClothMaterial) -> Cloth {
        Cloth::new(
            vec![Vec3::ZERO, Vec3::X, Vec3::Y],
            vec![[0, 1, 2]],
            &[0],
            material,
        )
        .unwrap()
    }

    #[test]
    fn loaded_two_zone_strip_follows_the_compliance_map_with_and_without_weave() {
        let length = 0.09;
        let width = 0.1;
        let force = 0.45;
        let stretch = 1.0 / 240.0;
        let material = ClothMaterial {
            stretch_compliance: stretch,
            shear_compliance: 2.0 * stretch,
            ..ClothMaterial::default()
        };
        let rest: Vec<_> = (0..3)
            .flat_map(|i| {
                [
                    Vec3::new(i as f64 * length, 0.0, 0.0),
                    Vec3::new(i as f64 * length, width, 0.0),
                ]
            })
            .collect();
        // Both faces in each panel use an X-aligned legacy first edge.
        let triangles = vec![[0, 2, 1], [3, 1, 2], [2, 4, 3], [5, 3, 4]];
        let uv: Arc<[[f64; 2]]> = rest.iter().map(|p| [p.y / width, p.x / length]).collect();
        let map: Arc<[[f64; 2]]> = Arc::from([[1.0, 1.0], [1.0, 1.0], [3.0, 1.0], [3.0, 1.0]]);
        let config = StepConfig {
            dt: 0.000125,
            substeps: 1,
            iterations: 16,
            gravity: Vec3::ZERO,
            damping: 24.0,
        };
        for ratio in [None, Some(2.0)] {
            let mut cloth = Cloth::new(rest.clone(), triangles.clone(), &[0, 1], material).unwrap();
            cloth.set_membrane_scales(Arc::clone(&map)).unwrap();
            if let Some(ratio) = ratio {
                cloth.set_weave(Arc::clone(&uv), ratio).unwrap();
            }
            let mut loads = [Vec3::ZERO; 6];
            loads[4..].fill(Vec3::X * (0.5 * force));
            cloth.set_vertex_forces(&loads).unwrap();
            for _ in 0..16000 {
                cloth.step(config, &[]).unwrap();
            }
            let mut station = 0.0;
            for (zone, scale) in [1.0, 3.0].into_iter().enumerate() {
                // The full strip force equals width times the Green-strain Piola stress.
                let target = force * stretch * scale * ratio.unwrap_or(1.0) / width;
                let (mut low, mut high) = (1.0, 2.0);
                for _ in 0..54 {
                    let lambda = (low + high) * 0.5;
                    if 0.5 * lambda * (lambda * lambda - 1.0) < target {
                        low = lambda;
                    } else {
                        high = lambda;
                    }
                }
                station += length * (low + high) * 0.5;
                for index in [2 * (zone + 1), 2 * (zone + 1) + 1] {
                    let measured = cloth.positions()[index].x;
                    assert!(
                        (measured - station).abs() < 1e-5,
                        "{measured} versus {station}"
                    );
                    let speed = cloth.velocities()[index].length();
                    assert!(speed < 1e-6, "zone {zone} ratio {ratio:?}: {speed} m/s");
                }
            }
        }
    }

    #[test]
    fn identity_map_and_clear_replay_exactly_with_and_without_weave() {
        let config = StepConfig {
            dt: 0.002,
            ..StepConfig::default()
        };
        for woven in [false, true] {
            let mut reference = triangle(ClothMaterial::default());
            if woven {
                reference
                    .set_weave(Arc::from([[0.0, 0.0], [1.0, 0.25], [0.0, 1.0]]), 2.5)
                    .unwrap();
            }
            reference
                .set_anchor(0, Vec3::new(0.01, -0.03, 0.07))
                .unwrap();
            reference
                .set_vertex_forces(&[Vec3::ZERO, Vec3::X, Vec3::Y])
                .unwrap();
            reference.step(config, &[]).unwrap();
            let mut mapped = reference.clone();
            let map = Arc::from([[1.0, 1.0]]);
            let staged = mapped.prepare_membrane_scales(map).unwrap();
            assert!(mapped.membrane_scales().is_none());
            mapped.commit_membrane_scales(staged);
            assert_eq!(mapped.positions(), reference.positions());
            assert_eq!(mapped.velocities(), reference.velocities());
            assert_eq!(mapped.vertex_forces(), reference.vertex_forces());
            assert_eq!(mapped.anchors, reference.anchors);
            let bits = |p: &Vec3| [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()];
            for tick in 0..10 {
                if tick == 4 {
                    mapped.clear_membrane_scales().unwrap();
                    assert_eq!(mapped.weave(), reference.weave());
                }
                assert_eq!(mapped.step(config, &[]), reference.step(config, &[]));
                assert!(
                    mapped
                        .positions()
                        .iter()
                        .map(bits)
                        .eq(reference.positions().iter().map(bits))
                );
                assert!(
                    mapped
                        .velocities()
                        .iter()
                        .map(bits)
                        .eq(reference.velocities().iter().map(bits))
                );
            }
        }
    }

    #[test]
    fn authored_map_and_weave_compose_in_both_set_orders_and_after_material_reset() {
        let uv: Arc<[[f64; 2]]> = Arc::from([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]]);
        let map: Arc<[[f64; 2]]> = Arc::from([[3.0, 0.25]]);
        let mut a = triangle(ClothMaterial::default());
        let mut b = a.clone();
        a.set_membrane_scales(Arc::clone(&map)).unwrap();
        a.set_weave(Arc::clone(&uv), 2.0).unwrap();
        b.set_weave(uv, 2.0).unwrap();
        b.set_membrane_scales(Arc::clone(&map)).unwrap();
        let after_reset = ClothMaterial {
            area_density: 0.6,
            stretch_compliance: 0.002,
            shear_compliance: 0.012,
            ..ClothMaterial::default()
        };
        for cloth in [&mut a, &mut b] {
            let checkpoint = cloth.clone();
            cloth.reset();
            assert_eq!(cloth.membrane_scales(), checkpoint.membrane_scales());
            cloth.reset_with_material(after_reset).unwrap();
            let scales = cloth.membrane_scales.as_ref().unwrap();
            assert!(Arc::ptr_eq(&map, &scales.authored));
            let h = 0.01;
            let compliance = scales.resolved[0];
            cloth.membrane[0].prepare_with_compliance(h, Some(2.0), compliance);
            assert_eq!(
                cloth.membrane[0].alpha,
                [
                    (0.002 / 0.5 * 3.0) / h / h,
                    (0.002 / 0.5 * 3.0 * 2.0) / h / h,
                    (0.012 / 0.5 * 0.25) / h / h,
                ]
            );
            cloth
                .set_vertex_forces(&[Vec3::ZERO, Vec3::X, Vec3::Y])
                .unwrap();
        }
        for _ in 0..8 {
            assert_eq!(
                a.step(StepConfig::default(), &[]),
                b.step(StepConfig::default(), &[])
            );
            assert_eq!(a.positions(), b.positions());
            assert_eq!(a.velocities(), b.velocities());
        }
    }

    #[test]
    fn invalid_scales_and_unrepresentable_combinations_leave_active_settings_unchanged() {
        let uv: Arc<[[f64; 2]]> = Arc::from([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]);
        let material = ClothMaterial {
            stretch_compliance: 1e100,
            shear_compliance: f64::MIN_POSITIVE,
            ..ClothMaterial::default()
        };
        let mut cloth = triangle(material);
        for pair in [
            [0.0, 1.0],
            [-1.0, 1.0],
            [1.0, f64::NAN],
            [f64::INFINITY, 1.0],
            [1e250, 1.0],
            [1.0, f64::MIN_POSITIVE],
        ] {
            assert!(cloth.set_membrane_scales(Arc::from([pair])).is_err());
            assert!(cloth.membrane_scales().is_none());
        }
        assert!(
            cloth
                .set_membrane_scales(Arc::from([[1.0, 1.0]; 2]))
                .is_err()
        );
        let increased = Arc::from([[1e20, 1.0]]);
        cloth.set_weave(Arc::clone(&uv), 1e200).unwrap();
        assert!(cloth.set_membrane_scales(Arc::clone(&increased)).is_err());
        assert!(cloth.membrane_scales().is_none());
        cloth.clear_weave();
        cloth.set_membrane_scales(increased).unwrap();
        assert!(cloth.set_weave(Arc::clone(&uv), 1e200).is_err());
        assert!(cloth.weave().is_none());

        let rescued: Arc<[[f64; 2]]> = Arc::from([[1e-100, 1.0]]);
        cloth.set_membrane_scales(Arc::clone(&rescued)).unwrap();
        cloth.set_weave(Arc::clone(&uv), 1e250).unwrap();
        assert!(cloth.clear_membrane_scales().is_err());
        let invalid_material = ClothMaterial {
            stretch_compliance: 1e200,
            ..material
        };
        assert!(cloth.reset_with_material(invalid_material).is_err());
        assert_eq!(cloth.material(), material);
        assert_eq!(cloth.weave(), Some((uv.as_ref(), 1e250)));
        assert_eq!(cloth.membrane_scales(), Some(rescued.as_ref()));
        let replacement = ClothMaterial {
            stretch_compliance: 1e99,
            ..material
        };
        cloth.reset_with_material(replacement).unwrap();
        assert_eq!(cloth.weave(), Some((uv.as_ref(), 1e250)));
        assert_eq!(cloth.membrane_scales(), Some(rescued.as_ref()));
        cloth.clear_weave();
        cloth.clear_membrane_scales().unwrap();
        assert!(cloth.membrane_scales().is_none());
    }
}
