use super::{
    Batch, Handle, MovingMeshInstance, Shape, Vec3, World, decode_moving_meshes, decode_shapes,
    input, native_call, run_batch, validate_buffer, validate_offsets,
};
use crate::StepConfig;
use crate::coupling::prismatic::{
    MeshSlider, RodSliderScene, SliderCouplingOptions, SliderOutcome, SliderParameters,
    SliderState, SliderStep, prepare_rod_sliders, step_prepared_rod_sliders,
};

#[repr(C)]
struct SliderInput {
    mesh_index: usize,
    axis: Vec3,
    reference_position_m: f64,
    parameters: SliderParameters,
    state: SliderState,
    external_force_n: f64,
}

#[repr(C)]
struct BatchInput {
    targets: *const Vec3,
    target_count: usize,
    colliders: *const Shape,
    collider_count: usize,
    meshes: *const MovingMeshInstance,
    mesh_count: usize,
    mesh_offsets: *const usize,
    sliders: *const SliderInput,
    slider_count: usize,
    slider_offsets: *const usize,
    offset_count: usize,
}

#[repr(C)]
struct SliderResult {
    state: SliderState,
    contact_force_n: f64,
}

#[repr(C)]
#[derive(Default)]
struct WorldResult {
    residual_m: f64,
    trials: usize,
    status: u32,
}

enum Attempt {
    Skipped,
    Advanced(World, Vec<SliderState>, SliderStep),
    Residual(SliderStep),
    Numerical,
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sbs_step_coupled_sliders(
    handle: *mut Handle,
    config: StepConfig,
    scene: *const BatchInput,
    options: SliderCouplingOptions,
    active_worlds: *const u8,
    active_count: usize,
    slider_results: *mut SliderResult,
    slider_result_count: usize,
    world_results: *mut WorldResult,
    world_result_count: usize,
) -> i32 {
    native_call(-1, || {
        let handle = unsafe { handle.as_mut() }.ok_or("simulation has been closed")?;
        let scene = &unsafe { input(scene, 1)? }[0];
        let originals = handle.worlds.worlds();
        let worlds = originals.len();
        if !matches!(originals[0], World::Rod(_)) {
            return Err("slider coupling is available for rod batches".into());
        }
        let active = unsafe { input(active_worlds, active_count)? };
        if !active.is_empty() && (active.len() != worlds || active.iter().any(|&flag| flag > 1)) {
            return Err("active worlds must be one 0/1 flag per world".into());
        }
        if (slider_result_count, world_result_count) != (scene.slider_count, worlds) {
            return Err("slider output requires one result per slider and one per world".into());
        }
        validate_buffer(slider_results, slider_result_count)?;
        validate_buffer(world_results, world_result_count)?;
        options.validate_step(config)?;

        let targets = unsafe { input(scene.targets, scene.target_count)? };
        handle.validate_targets(targets)?;
        let colliders = decode_shapes(unsafe { input(scene.colliders, scene.collider_count)? })?;
        let meshes = unsafe { decode_moving_meshes(input(scene.meshes, scene.mesh_count)?)? };
        let sliders = unsafe { input(scene.sliders, scene.slider_count)? };
        let mesh_offsets = unsafe { input(scene.mesh_offsets, scene.offset_count)? };
        let slider_offsets = unsafe { input(scene.slider_offsets, scene.offset_count)? };
        validate_offsets(mesh_offsets, worlds, meshes.len(), "mesh")?;
        validate_offsets(slider_offsets, worlds, sliders.len(), "slider")?;

        let anchors = &handle.anchors;
        let attempts = run_batch(
            &mut Batch::replicated((), worlds)?,
            handle.threads,
            handle.executor.as_mut(),
            |world, _| {
                if active.get(world) == Some(&0) {
                    return Ok(Attempt::Skipped);
                }
                let row = &sliders[slider_offsets[world]..slider_offsets[world + 1]];
                let joints: Vec<_> = row
                    .iter()
                    .map(|item| MeshSlider {
                        mesh_index: item.mesh_index,
                        axis: item.axis,
                        reference_position_m: item.reference_position_m,
                        parameters: item.parameters,
                    })
                    .collect();
                let forces: Vec<_> = row.iter().map(|item| item.external_force_n).collect();
                let mut states: Vec<_> = row.iter().map(|item| item.state).collect();
                let scene = RodSliderScene {
                    colliders: &colliders,
                    meshes: &meshes[mesh_offsets[world]..mesh_offsets[world + 1]],
                    sliders: &joints,
                    external_forces_n: &forces,
                };
                let prepared = prepare_rod_sliders(&states, config, scene)?;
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
                Ok(
                    match step_prepared_rod_sliders(
                        rod,
                        &mut states,
                        config,
                        scene,
                        options,
                        prepared,
                    ) {
                        Ok(SliderOutcome::Advanced(report)) => {
                            Attempt::Advanced(body, states, report)
                        }
                        Ok(SliderOutcome::Rejected(report)) => Attempt::Residual(report),
                        Err(_) => Attempt::Numerical,
                    },
                )
            },
        )?;
        // Decode and validate every active world before publishing any results or state.
        let attempts = attempts
            .into_iter()
            .enumerate()
            .map(|(world, attempt): (_, Result<_, String>)| {
                attempt.map_err(|error| format!("world {world}: {error}"))
            })
            .collect::<Result<Vec<_>, _>>()?;

        for (world, attempt) in attempts.into_iter().enumerate() {
            let (status, states, report) = match attempt {
                Attempt::Skipped => (0, None, None),
                Attempt::Advanced(body, states, report) => {
                    handle.worlds.worlds_mut()[world] = body;
                    handle.diagnostics[world] = report.rod.into();
                    (1, Some(states), Some(report))
                }
                Attempt::Residual(report) => (2, None, Some(report)),
                Attempt::Numerical => (3, None, None),
            };
            let start = slider_offsets[world];
            for (index, item) in sliders[start..slider_offsets[world + 1]].iter().enumerate() {
                let output = SliderResult {
                    state: states.as_ref().map_or(item.state, |row| row[index]),
                    contact_force_n: report
                        .as_ref()
                        .map_or(0.0, |result| result.contact_forces_n[index]),
                };
                unsafe { slider_results.add(start + index).write(output) };
            }
            let output = match report {
                Some(report) => WorldResult {
                    residual_m: report.residual_m,
                    trials: report.trials,
                    status,
                },
                None => WorldResult {
                    status,
                    ..WorldResult::default()
                },
            };
            unsafe { world_results.add(world).write(output) };
        }
        Ok(0)
    })
}
