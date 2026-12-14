from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import copy
import ctypes as ct
from dataclasses import replace
import math
from threading import Barrier, Lock
from time import sleep
import unittest
from unittest.mock import patch

from softbody_sim import (
    AxialRollingState, ClothMaterial, Collider, CoupledHingeBlockResult, CoupledSubstepInput, CouplingOptions,
    HingeParameters, HingeState, MeshHinge, MeshSlider, RodMaterial, SimulationError, Simulator,
    SliderCouplingOptions, SliderParameters, SliderState, SolidMaterial, StepConfig,
)


class SimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.simulator = Simulator()

    def rod(self):
        return self.simulator.rod(
            [(0.0, 0.0, 0.3), (0.1, 0.0, 0.3), (0.2, 0.0, 0.3)],
            [0.001] * 3, [0], RodMaterial(848.23, 0.0019, 0.003), worlds=2, threads=2,
        )

    def test_coupled_sliders_isolate_rejections_and_replay_across_worlds(self):
        if not hasattr(self.simulator._library, "sbs_step_coupled_sliders"):
            self.skipTest("loaded an older native library without slider coupling")
        mesh = self.simulator.triangle_mesh(((-1, -1, 0), (1, -1, 0), (0, 1, 0)), ((0, 1, 2),))
        floor = mesh.collider()
        bad_floor = mesh.collider(normal_compliance=1e308)
        slider = MeshSlider(0, (0, 0, 1), 0.0, SliderParameters(0.03, 0.0, 0.0, 0.0, -0.01, 0.01))
        initial = SliderState()
        config = StepConfig(dt=0.001, substeps=1, iterations=8, gravity=(0, 0, -9.81), damping=0)
        with self.simulator.rod(((-0.01, 0, 0.003), (0.01, 0, 0.003)), (0.01, 0.01), (),
                                RodMaterial(100.0, 0.0, 0.003), worlds=4, threads=4) as batch:
            batch.set_persistent_workers()
            scene = dict(config=config, world_meshes=((floor,), (), (bad_floor,), (floor,)),
                         world_sliders=((slider,), (), (slider,), (slider,)),
                         states=((initial,), (), (initial,), (initial,)), forces=((0.0,), (), (0.0,), (0.0,)),
                         active_worlds=(True, True, True, False))

            def snapshot():
                observed = batch.observe()
                return observed.positions, observed.velocities, batch.rod_mesh_reactions()

            before = snapshot()
            with batch.checkpoint() as entry:
                strict = SliderCouplingOptions(max_trials=1, tolerance_m=1e-10)
                result = batch.step_coupled_sliders(**scene, options=strict)
                self.assertEqual([row.status for row in result],
                                 ["residual_tolerance", "advanced", "numerical_failure", "skipped"])
                self.assertEqual(result[0].states, (initial,))
                self.assertLess(result[0].contact_forces_n[0], 0.0)
                self.assertIsNone(result[2].contact_forces_n)
                self.assertIsNone(result[3].residual_m)
                after = snapshot()
                self.assertLess(after[0][1][0][2], before[0][1][0][2])
                for current, original in zip(after, before):
                    self.assertEqual(tuple(current[i] for i in (0, 2, 3)),
                                     tuple(original[i] for i in (0, 2, 3)))
                batch.restore(entry)
                self.assertEqual(batch.step_coupled_sliders(**scene, options=strict), result)
                self.assertEqual(snapshot(), after)

                batch.restore(entry)
                largest = float.fromhex("0x1.fffffffffffffp1023")
                overflow = replace(slider, parameters=replace(slider.parameters, mass_kg=largest, damping_n_s_m=largest))
                bad_drive = {**scene, "world_meshes": ((floor,), (), (floor,), (floor,)),
                             "world_sliders": ((slider,), (), (overflow,), (slider,))}
                self.assertEqual(batch.step_coupled_sliders(**bad_drive, options=strict), result)
                self.assertEqual(snapshot(), after)

                invalid = {**scene, "states": ((SliderState(1.0),), (), (initial,), (initial,))}
                with self.assertRaisesRegex(SimulationError, "world 0: slider state"):
                    batch.step_coupled_sliders(**invalid)
                self.assertEqual(snapshot(), after)

                batch.restore(entry)
                accepted = batch.step_coupled_sliders(**scene, options=SliderCouplingOptions(tolerance_m=1e-10))
                self.assertTrue(accepted[0].accepted)
                self.assertLess(accepted[0].states[0].speed_m_s, 0.0)
                self.assertEqual(snapshot()[0][1], after[0][1])

    def test_projected_interface_tracks_faces_and_rejects_exit_atomically(self):
        m = SolidMaterial(density_kg_m3=24, radius_m=0)
        a = [(.2,.2,0), (1.2,.2,0), (.2,1.2,0), (.2,.2,1)]
        b = [(0,0,0), (1,0,0), (0,1,0), (1,1,0), (0,0,-1)]
        cfg = StepConfig(dt=.01, gravity=(0,0,0), substeps=10, iterations=2)
        options = dict(vertices=[0], faces=[(0,1,2),(1,3,2)], normal=(0,0,-1),
                       max_offset_m=.1, config=cfg)
        with self.simulator.solid(a, [(0,1,2,3)], range(4), m, worlds=2) as top, \
                self.simulator.solid(b, [(0,2,1,4),(1,2,3,4)], range(5), m, worlds=2) as base:
            def move(dx):
                return [(x+dx,y+dx,z) for x,y,z in a]
            rows = top.step_projected_interface(base, anchors=[move(.6),a], **options)
            self.assertEqual(rows[0][0].point.face, (1,3,2))
            self.assertEqual(rows[1][0].point.face, (0,1,2))
            self.assertAlmostEqual(rows[0][0].point.weights[1], .6)
            self.assertAlmostEqual(rows[0][0].gap_m, 0)
            self.assertAlmostEqual(rows[0][0].offset_m, .06 * 2**.5)
            before = top.observe().positions
            with self.assertRaisesRegex(SimulationError, "world 1.*outside"):
                top.step_projected_interface(base, anchors=[a,move(.9)], max_offset_m=.2,
                    **{k:v for k,v in options.items() if k != "max_offset_m"})
            self.assertEqual(before, top.observe().positions)
            with self.assertRaisesRegex(SimulationError, "boundary"):
                top.step_projected_interface(base, **{**options, "faces":[(0,1,3)]})

    def test_interface_failure_rolls_back_both_batches_and_targets(self):
        from softbody_sim import InterfacePoint
        m = SolidMaterial(density_kg_m3=24, radius_m=0)
        cfg = StepConfig(dt=.001, gravity=(0, 0, 0), substeps=2, iterations=4)
        a = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
        b = [*a[:3], (0, 0, -1)]
        opts = dict(config=cfg, normal=(0, 0, -1), max_offset_m=.001,
                    points=[InterfacePoint(0, (0, 1, 2), (1, 0, 0))])
        with self.simulator.solid(a, [(0, 1, 2, 3)], [0], m, worlds=2) as top, \
                self.simulator.solid(b, [(0, 2, 1, 3)], [], m, worlds=2) as bottom:
            before = [w.observe().positions for w in (top, bottom)]
            with self.assertRaisesRegex(SimulationError, "world 1"):
                top.step_solid_interface(bottom, anchors=[[(0, 0, -.0001)], [(.01, 0, 0)]], **opts)
            self.assertEqual([w.observe().positions for w in (top, bottom)], before)
            rows = top.step_solid_interface(bottom, **opts)
            self.assertAlmostEqual(rows[0][0].gap_m, 0.)
            self.assertEqual(rows[1][0].force_on_second_n, (0, 0, 0))
            self.assertEqual(top.observe().positions, before[0])
            with self.assertRaises(ValueError):
                top.step_solid_interface(top, **opts)

    def test_solid_plane_wrench_moment_reset_and_checkpoint(self):
        rest = [(2, 3, 0), (3, 3, 0), (2, 4, 0), (2, 3, 1)]
        material = SolidMaterial(density_kg_m3=24, radius_m=0)
        floor = Collider.plane((0, 0, 1))
        cfg = StepConfig(dt=.001, substeps=1, iterations=1, gravity=(0, 0, -10), damping=0)
        with self.simulator.solid(rest, [(0, 1, 2, 3)], (), material, worlds=2,
                                  elasticity="stable_neo_hookean") as batch:
            batch.step(config=cfg, colliders=[floor])
            rows = batch.solid_plane_reactions()
            self.assertEqual(rows[0], rows[1])
            load, = rows[0]
            self.assertAlmostEqual(load.force_n[2], -30)
            self.assertAlmostEqual(load.torque_nm[0], -100)
            self.assertAlmostEqual(load.torque_nm[1], 70)
            contacts = batch.solid_plane_contacts()
            self.assertEqual(contacts[0], contacts[1])
            self.assertEqual([(p.plane, p.vertex) for p in contacts[0]], [(0, 0), (0, 1), (0, 2)])
            for p in contacts[0]:
                self.assertAlmostEqual(p.force_n[2], -10)
                self.assertAlmostEqual(p.torque_nm[0], -10 * rest[p.vertex][1])
            with batch.checkpoint() as saved:
                batch.reset(world=0)
                self.assertEqual(batch.solid_plane_reactions(), ((), rows[1]))
                self.assertEqual(batch.solid_plane_contacts(), ((), contacts[1]))
                batch.restore(saved)
                self.assertEqual(batch.solid_plane_contacts(), contacts)
                self.assertEqual(batch.solid_plane_reactions(), rows)
            batch.set_solid_solver("vbd")
            batch.step(config=cfg, colliders=[floor])
            with self.assertRaisesRegex(SimulationError, "XPBD"):
                batch.solid_plane_reactions()
            with self.assertRaisesRegex(SimulationError, "XPBD"):
                batch.solid_plane_contacts()

    def test_solid_elastic_response_tracks_current_law_material_and_checkpoint(self):
        rest = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1))
        material = SolidMaterial(young_modulus_pa=1200, poisson_ratio=0)
        stretched = (rest[0], (1.5, 0, 0), *rest[2:])
        with self.simulator.solid_model(rest, [(0, 1, 2, 3)], range(4), material) as model, \
                model.batch(worlds=2, materials=(material, replace(material, young_modulus_pa=2400))) as batch:
            batch.step(anchors=(stretched, stretched))
            before = batch.solid_elastic_response()
            self.assertAlmostEqual(before[0].elements[0].strain_energy_j, 39.0625)
            self.assertAlmostEqual(before[1].elastic_forces_n[1][0], -375.0)
            with batch.checkpoint() as checkpoint:
                batch.set_solid_elasticity("stable_neo_hookean", active_worlds=(True, False))
                first, second = batch.solid_elastic_response()
                self.assertEqual(second, before[1])
                self.assertAlmostEqual(first.elements[0].volume_ratio, 1.5)
                self.assertAlmostEqual(first.elements[0].strain_energy_j, 25.0)
                self.assertAlmostEqual(first.elements[0].cauchy_pa[0], 600.0)
                self.assertAlmostEqual(first.elastic_forces_n[1][0], -100.0)
                batch.restore(checkpoint)
                self.assertEqual(batch.solid_elastic_response(), before)
            batch.reset()
            self.assertEqual(batch.solid_elastic_response()[0].elastic_forces_n, ((0, 0, 0),) * 4)
        with self.rod() as batch, self.assertRaisesRegex(SimulationError, "solid batch"):
            batch.solid_elastic_response()

    def test_solid_response_preserves_shear_component_and_element_order(self):
        rest = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, -1))
        sheared = (*rest[:3], (0.25, 0, 1), (0, -0.5, -1))
        material = SolidMaterial(young_modulus_pa=1200, poisson_ratio=0)
        with self.simulator.solid(rest, [(0, 1, 2, 3), (0, 1, 2, 4)], range(5), material,
                                  elasticity="stable_neo_hookean", solver="vbd") as batch:
            batch.step(anchors=[sheared])
            response, = batch.solid_elastic_response()
            # Simple shear has sigma_iz = mu*gamma and sigma_ii = mu*gamma^2.
            self.assertEqual(response.elements[0].cauchy_pa, (37.5, 0, 0, 0, 150, 0))
            self.assertEqual(response.elements[1].cauchy_pa, (0, 150, 0, 0, 0, 300))
            self.assertAlmostEqual(response.strain_energy_j, 15.625)
            self.assertEqual(response.elastic_forces_n[3:], ((-25, 0, 0), (0, 50, 0)))
            with self.assertRaises(SimulationError):
                batch.step(anchors=[(*sheared[:3], (0, 0, -1), sheared[4])])
            self.assertEqual(response, batch.solid_elastic_response()[0])

    def test_solid_adaptive_mixed_outcomes_are_isolated_and_replayable(self):
        rest = ((0, 0, 0), (0.1, 0, 0), (0, 0.1, 0), (0, 0, 0.1))
        cells, pins = ((0, 1, 2, 3),), (0, 1, 2, 3)
        config = StepConfig(dt=0.02, substeps=2, iterations=2, gravity=(0, 0, 0))
        with self.simulator.solid(rest, cells, pins=pins, worlds=3, threads=3) as batch:
            if not hasattr(self.simulator._library, "sbs_step_solid_adaptive"):
                with self.assertRaisesRegex(SimulationError, "0.33"):
                    batch.step_solid_adaptive(config=config)
                return
            batch.set_persistent_workers()
            moved = ((0, 0, 0), (0.102, 0, 0), (0, 0.1, 0), (0, 0, 0.1))
            bad = (rest[0], rest[2], rest[1], rest[3])
            translated = tuple((x + 0.004, y, z) for x, y, z in rest)
            batch.step(config=config, anchors=(moved, rest, rest))

            def state():
                obs = batch.observe()
                return obs.positions, obs.velocities, batch.solid_diagnostics()

            entry = state()
            with batch.checkpoint() as saved, self.simulator.solid(rest, cells, pins=pins) as ordinary:
                rows = batch.step_solid_adaptive(config=config, anchors=(bad, translated, bad),
                                                 active_worlds=(True, True, False), max_halvings=2)
                self.assertEqual([(r.attempted, r.accepted, r.attempts, r.substeps, r.reason) for r in rows],
                                 [(True, False, 3, 8, "inverted_or_collapsed"), (True, True, 1, 2, None),
                                  (False, False, 0, 0, None)])
                ordinary.step(config=config, anchors=(translated,))
                reference = ordinary.observe()
                final = state()
                for values, initial, expected in zip(final, entry, (reference.positions[0], reference.velocities[0],
                                                                   ordinary.solid_diagnostics()[0]), strict=True):
                    self.assertEqual(values, (initial[0], expected, initial[2]))
                held = batch.step_solid_adaptive(config=config, active_worlds=(True, False, False), max_halvings=0)
                self.assertTrue(held[0].accepted)
                self.assertEqual(batch.observe().positions[0], moved)
                batch.restore(saved)
                replay = batch.step_solid_adaptive(config=config, anchors=(bad, translated, bad),
                                                   active_worlds=(True, True, False), max_halvings=2)
                self.assertEqual(replay, rows)
                self.assertEqual(state(), final)

    def test_solid_volume_floor_rejects_incompatible_pins_and_preserves_inactive_paths(self):
        rest = ((0, 0, 0), (0.1, 0, 0), (0, 0.1, 0), (0, 0, 0.1))
        cells, pins = ((0, 1, 2, 3),), (0, 1, 2, 3)
        config = StepConfig(dt=0.02, substeps=2, iterations=3, gravity=(0, 0, 0))
        with self.simulator.solid(rest, cells, pins=pins, worlds=3, threads=3) as batch:
            if not hasattr(self.simulator._library, "sbs_step_solid_adaptive_with_volume_floor"):
                with self.assertRaisesRegex(SimulationError, "0.35"):
                    batch.step_solid_adaptive(config=config, minimum_volume_ratio=0.9)
                return
            batch.set_persistent_workers()
            compressed = (*rest[:3], (0, 0, 0.08))
            moved = tuple((x + 0.004, y, z) for x, y, z in rest)
            targets = (compressed, moved, compressed)
            entry = batch.observe()
            before = batch.solid_diagnostics()
            with batch.checkpoint() as checkpoint:
                for invalid in (0, 1, math.nan, math.inf):
                    with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "strictly between"):
                        batch.step_solid_adaptive(config=config, anchors=targets, minimum_volume_ratio=invalid)
                self.assertEqual(batch.observe().positions, entry.positions)
                rejected, accepted, skipped = batch.step_solid_adaptive(
                    config=config, anchors=targets, active_worlds=(True, True, False), max_halvings=1,
                    minimum_volume_ratio=0.9,
                )
                self.assertEqual((rejected.reason, rejected.attempts, rejected.substeps, rejected.volume_projections),
                                 ("volume_floor", 2, 4, 0))
                self.assertLess(rejected.minimum_substep_volume_ratio, 0.9)
                self.assertEqual((accepted.accepted, accepted.volume_projections, accepted.comparisons), (True, 0, 0))
                self.assertAlmostEqual(accepted.minimum_substep_volume_ratio, 1.0, delta=1e-14)
                self.assertFalse(skipped.attempted)
                self.assertIsNone(skipped.minimum_substep_volume_ratio)
                outcome = batch.observe()
                self.assertEqual(outcome.positions, (rest, moved, rest))
                self.assertEqual((outcome.velocities[0], outcome.velocities[2]),
                                 (entry.velocities[0], entry.velocities[2]))
                self.assertEqual((batch.solid_diagnostics()[0], batch.solid_diagnostics()[2]), (before[0], before[2]))
                batch.restore(checkpoint)
                ordinary = batch.step_solid_adaptive(config=config, anchors=targets, max_halvings=1,
                                                     position_tolerance_m=1e-5)
                oracle = batch.observe()
                oracle_diagnostics = batch.solid_diagnostics()
                batch.restore(checkpoint)
                guarded = batch.step_solid_adaptive(config=config, anchors=targets, max_halvings=1,
                                                    position_tolerance_m=1e-5, minimum_volume_ratio=0.7)
                self.assertTrue(all(row.accepted and row.comparisons == 1 for row in ordinary))
                self.assertTrue(all(row.accepted and row.comparisons == 1 and row.volume_projections == 0
                                    for row in guarded))
                self.assertEqual([row.estimated_position_error_m for row in guarded],
                                 [row.estimated_position_error_m for row in ordinary])
                final = batch.observe()
                self.assertEqual((final.positions, final.velocities, batch.solid_diagnostics()),
                                 (oracle.positions, oracle.velocities, oracle_diagnostics))

    def test_solid_accuracy_gate_commits_finer_and_isolates_rejected_world(self):
        rest = ((0, 0, 0), (0.1, 0, 0), (0, 0.1, 0), (0, 0, 0.1))
        cells, pins = ((0, 1, 2, 3),), (0, 1, 2)
        config = StepConfig(dt=0.08, substeps=1, iterations=6, gravity=(0, 0, 0), damping=0)
        zero = ((0, 0, 0),) * 4
        loaded = (*zero[:3], (0, 0, -0.03))
        with self.simulator.solid(rest, cells, pins=pins, worlds=3, threads=3) as batch:
            if not hasattr(self.simulator._library, "sbs_step_solid_adaptive_with_accuracy"):
                with self.assertRaisesRegex(SimulationError, "0.34"):
                    batch.step_solid_adaptive(config=config, position_tolerance_m=1e-4)
                return
            with self.simulator.solid(rest, cells, pins=pins) as control:
                control.set_vertex_forces((loaded,))
                control.step(config=config)
                coarse = control.observe().positions[0]
                control.reset()
                control.set_vertex_forces((loaded,))
                control.step(config=replace(config, substeps=2))
                fine = control.observe()
                diagnostics = control.solid_diagnostics()[0]
            expected = max(math.dist(x, y) for x, y in zip(coarse, fine.positions[0], strict=True))
            self.assertGreater(expected, 0)
            batch.set_persistent_workers()
            batch.set_vertex_forces((loaded, zero, loaded))
            initial = batch.observe()
            starting_diagnostics = batch.solid_diagnostics()
            with batch.checkpoint() as saved:
                reports = batch.step_solid_adaptive(config=config, active_worlds=(True, True, False),
                                                    position_tolerance_m=expected / 2, max_halvings=1)
                failed, accepted, skipped = reports
                self.assertEqual(failed.reason, "accuracy_tolerance")
                self.assertEqual((failed.accepted, failed.attempts, failed.substeps, failed.comparisons), (False, 2, 2, 1))
                self.assertAlmostEqual(failed.estimated_position_error_m, expected, delta=1e-13)
                self.assertEqual((accepted.accepted, accepted.comparisons, accepted.estimated_position_error_m),
                                 (True, 1, 0.0))
                self.assertEqual((skipped.attempted, skipped.attempts, skipped.estimated_position_error_m),
                                 (False, 0, None))
                rejected_state = batch.observe()
                self.assertEqual(rejected_state.positions, initial.positions)
                self.assertEqual(rejected_state.velocities, initial.velocities)
                self.assertEqual(batch.solid_diagnostics()[0], starting_diagnostics[0])
                self.assertEqual(batch.vertex_forces()[0], loaded)
                batch.restore(saved)
                accepted = batch.step_solid_adaptive(config=config, active_worlds=(True, False, False),
                                                     position_tolerance_m=expected * 2, max_halvings=1)[0]
                self.assertTrue(accepted.accepted)
                self.assertAlmostEqual(accepted.estimated_position_error_m, expected, delta=1e-13)
                result = batch.observe()
                self.assertEqual((result.positions[0], result.velocities[0], batch.solid_diagnostics()[0]),
                                 (fine.positions[0], fine.velocities[0], diagnostics))

    def test_solid_accuracy_gate_rejects_recovery_without_a_valid_pair(self):
        if not hasattr(self.simulator._library, "sbs_step_solid_adaptive_with_accuracy"):
            self.skipTest("native runtime predates solid accuracy gates")
        rest = ((0, 0, 0), (0.1, 0, 0), (0, 0.1, 0), (0, 0, 0.1))
        config = StepConfig(dt=0.2, substeps=1, iterations=16, gravity=(0, 0, 0), damping=0)
        targets = ((rest[0], (0.1005, 0.0002, 0), rest[2]),)
        with self.simulator.solid(rest, ((0, 1, 2, 3),), pins=(0, 1, 2)) as batch:
            batch.set_vertex_forces((((0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, -0.3)),))
            entry = batch.observe()
            with self.assertRaisesRegex(ValueError, "at least one halving"):
                batch.step_solid_adaptive(config=config, position_tolerance_m=0.1, max_halvings=0)
            with self.assertRaisesRegex(ValueError, "positive and finite"):
                batch.step_solid_adaptive(config=config, position_tolerance_m=math.inf)
            report, = batch.step_solid_adaptive(config=config, anchors=targets, position_tolerance_m=0.1,
                                                max_halvings=1)
            self.assertEqual((report.reason, report.attempts, report.substeps, report.comparisons),
                             ("no_valid_comparison", 2, 2, 0))
            self.assertIsNone(report.estimated_position_error_m)
            restored = batch.observe()
            self.assertEqual((restored.positions, restored.velocities), (entry.positions, entry.velocities))
            ordinary, = batch.step_solid_adaptive(config=config, anchors=targets, max_halvings=1)
            self.assertEqual((ordinary.accepted, ordinary.attempts, ordinary.substeps), (True, 2, 2))

    def test_near_cap_comparison_preserves_neighbors_and_rolls_back_on_failure(self):
        if not hasattr(self.simulator._library, "sbs_step_solid_adaptive_with_meshes"):
            self.skipTest("native runtime predates solid mesh adaptive stepping")
        rest = ((0, 0, 0), (0.1, 0, 0), (0, 0.1, 0), (0, 0, 0.1))
        settings = dict(substeps=1, iterations=16, gravity=(0, 0, 0), damping=0)
        zero = ((0, 0, 0),) * 4
        force = (*zero[:3], (0, 0, -0.3))
        with self.simulator.solid(rest, ((0, 1, 2, 3),), pins=(0, 1, 2), worlds=3) as batch:
            batch.set_vertex_forces((force, zero, force))

            def state():
                observation = batch.observe()
                return tuple(zip(observation.positions, observation.velocities, batch.solid_diagnostics(), strict=True))

            entry_state = state()
            with batch.checkpoint() as entry:
                for dt, tolerance, expected_reason, extra in (
                        (0.25, 1.0, None, 2), (0.25, 1e-12, "accuracy_tolerance", 2),
                        (0.36, 1.0, "no_valid_comparison", 1)):
                    with self.subTest(dt=dt, tolerance=tolerance):
                        config = StepConfig(dt=dt, **settings)
                        options = dict(config=config, max_halvings=2, position_tolerance_m=tolerance,
                                       active_worlds=(True, True, False))
                        batch.restore(entry)
                        original = batch.step_solid_adaptive(**options)
                        self.assertEqual(original[0].reason, "no_valid_comparison")
                        neighbor = state()[1]
                        batch.restore(entry)
                        result = batch.step_solid_adaptive(**options, near_cap_comparison=True)
                        self.assertEqual(result[0].reason, expected_reason)
                        self.assertEqual(result[0].attempts, original[0].attempts + extra)
                        self.assertEqual(result[0].near_cap_attempts, extra)
                        self.assertEqual(result[1:], original[1:])
                        current = state()
                        self.assertEqual(current[1:], (neighbor, entry_state[2]))
                        if expected_reason is None:
                            self.assertTrue(result[0].accepted)
                            batch.restore(entry)
                            batch.step_solid_adaptive(config=replace(config, substeps=4), max_halvings=0)
                            self.assertEqual(current[0], state()[0])
                        else:
                            self.assertFalse(result[0].accepted)
                            self.assertEqual(current[0], entry_state[0])

    def test_solid_adaptive_rejects_invalid_batch_arguments_before_advancing(self):
        if not hasattr(self.simulator._library, "sbs_step_solid_adaptive"):
            self.skipTest("native runtime predates adaptive solid stepping")
        rest = ((0, 0, 0), (0.1, 0, 0), (0, 0.1, 0), (0, 0, 0.1))
        cells = ((0, 1, 2, 3),)
        sizes = 2 ** (8 * ct.sizeof(ct.c_size_t)) - 1
        with self.simulator.solid(rest, cells, pins=(0,), worlds=2, threads=2) as batch:
            initial = batch.observe()
            valid_targets = (((0.01, 0, 0),), ((0, 0, 0),))
            for kwargs, error in (
                ({"max_halvings": 9}, ValueError),
                ({"active_worlds": (True,)}, ValueError),
                ({"config": StepConfig(substeps=sizes), "max_halvings": 1}, SimulationError),
            ):
                with self.subTest(kwargs=kwargs), self.assertRaises(error):
                    batch.step_solid_adaptive(anchors=valid_targets, **kwargs)
            with self.assertRaisesRegex(SimulationError, "finite position"):
                batch.step_solid_adaptive(anchors=(valid_targets[0], ((math.nan, 0, 0),)))
            obs = batch.observe()
            self.assertEqual((obs.positions, obs.velocities), (initial.positions, initial.velocities))
        with self.rod() as rod, self.assertRaisesRegex(SimulationError, "requires a solid batch"):
            rod.step_solid_adaptive()

    def test_solid_lumped_force_and_checkpoint_replay(self):
        rest = ((0.0, 0.0, 0.2), (0.1, 0.0, 0.2), (0.0, 0.1, 0.2), (0.0, 0.0, 0.3))
        cell = ((0, 1, 2, 3),)
        material = SolidMaterial(density_kg_m3=1200.0, young_modulus_pa=50_000.0, poisson_ratio=0.23)
        if not hasattr(self.simulator._library, "sbs_solid_create"):
            with self.assertRaisesRegex(SimulationError, "0.28"):
                self.simulator.solid(rest, cell, material=material)
            return
        gravity_free = StepConfig(dt=0.004, substeps=4, iterations=6, gravity=(0.0, 0.0, 0.0), damping=0.0)
        nodal_mass = material.density_kg_m3 * 0.1**3 / 24
        loads = tuple(((nodal_mass * a, 0.0, 0.0),) * 4 for a in (1.5, -2.0))
        with self.simulator.solid(rest, cell, material=material, worlds=2, threads=2) as batch:
            batch.set_persistent_workers()
            batch.set_vertex_forces(loads)

            def advance():
                for _ in range(10):
                    batch.step(config=gravity_free)
                observed = batch.observe()
                return observed.positions, observed.velocities, batch.solid_diagnostics()

            with batch.checkpoint() as checkpoint:
                populated = advance()
                for expected, speeds, row in zip((0.06, -0.08), populated[1], populated[2], strict=True):
                    for vx, vy, vz in speeds:
                        self.assertAlmostEqual(vx, expected, delta=1e-10)
                        self.assertAlmostEqual(vy, 0.0, delta=1e-10)
                        self.assertAlmostEqual(vz, 0.0, delta=1e-10)
                    self.assertAlmostEqual(row.min_volume_ratio, 1.0, delta=1e-11)
                    self.assertLess(row.max_abs_green_strain, 1e-11)
                batch.reset(world=1)
                self.assertEqual(batch.observe().positions[1], rest)
                self.assertEqual(batch.solid_diagnostics()[1].min_volume_ratio, 1.0)
                batch.restore(checkpoint)
                self.assertEqual(batch.vertex_forces(), loads)
                self.assertEqual(advance(), populated)

    def test_solid_invalid_cells_and_mesh_input(self):
        if not hasattr(self.simulator._library, "sbs_solid_create"):
            self.skipTest("native runtime predates tetrahedral solids")
        rest = ((0, 0, 0), (0.1, 0, 0), (0, 0.1, 0), (0, 0, 0.1))
        with self.assertRaisesRegex(ValueError, "four vertex indices"):
            self.simulator.solid(rest, ((0, 1, 2),))
        for cell in ((0, 1, 2, 2), (0, 1, 2, 5)):
            with self.subTest(cell=cell), self.assertRaises(SimulationError):
                self.simulator.solid(rest, (cell,))
        with self.rod() as batch, self.assertRaisesRegex(SimulationError, "solid"):
            batch.solid_diagnostics()
        mesh = self.simulator.triangle_mesh(rest[:3], ((0, 1, 2),))
        with self.simulator.solid(rest, ((0, 1, 2, 3),), pins=(0,)) as batch:
            with self.assertRaisesRegex(SimulationError, "mesh"):
                batch.step(anchors=(((0.001, 0.0, 0.0),),), meshes=(mesh.collider(normal_compliance=1e-4),))
            self.assertEqual(batch.observe().positions[0], rest)
            batch.step(config=StepConfig(gravity=(0, 0, 0)))
            self.assertEqual(batch.observe().positions[0][0], rest[0])

    def test_solid_mesh_contact_matches_adaptive_and_isolates_worlds(self):
        rest = ((-0.05, -0.05, 0), (0.05, -0.05, 0), (-0.05, 0.05, 0), (0, 0, 0.1))
        cells = ((0, 1, 2, 3),)
        material = SolidMaterial(1000, 20, 0.25, 0.003)
        wall = self.simulator.triangle_mesh(
            ((0.026, -0.03, 0.07), (0.026, 0.03, 0.07), (0.026, 0.03, 0.14), (0.026, -0.03, 0.14)),
            ((0, 1, 2), (0, 2, 3)),
        ).collider()
        config = StepConfig(dt=0.02, substeps=1, iterations=4, gravity=(0, 0, 0), damping=0)
        loads = ((0, 0, 0),) * 3 + ((8, 0, 0),)
        with self.simulator.solid(rest, cells, pins=(0, 1, 2), material=material, worlds=2, threads=2) as batch:
            if not hasattr(self.simulator._library, "sbs_step_solid_adaptive_with_meshes"):
                with self.assertRaisesRegex(SimulationError, "0.38 or newer"):
                    batch.step_solid_adaptive(config=config, meshes=(wall,))
                return
            batch.set_persistent_workers()
            batch.set_vertex_forces((loads, loads))
            with batch.checkpoint() as checkpoint:
                batch.step(config=config, world_meshes=((wall,), ()))
                position = batch.observe().positions
                contact = batch.solid_diagnostics()
                self.assertAlmostEqual(position[0][3][0], 0.023, places=9)
                self.assertGreater(position[1][3][0], 0.029)
                self.assertEqual((contact[0].active_contacts, contact[1].active_contacts), (1, 0))
                self.assertGreater(min(row.min_volume_ratio for row in contact), 0)
                batch.restore(checkpoint)
                adaptive = batch.step_solid_adaptive(config=config, world_meshes=((wall,), ()), max_halvings=0)
                self.assertTrue(all(row.accepted for row in adaptive))
                self.assertEqual(batch.observe().positions, position)
                batch.restore(checkpoint)
                guarded = batch.step_solid_adaptive(
                    config=config, meshes=(wall,), active_worlds=(True, False), max_halvings=1,
                    minimum_volume_ratio=0.5, position_tolerance_m=0.01,
                )
                self.assertTrue(guarded[0].accepted)
                self.assertEqual(guarded[0].attempts, 2)
                self.assertEqual(batch.observe().positions[1], rest)

    def test_surface_mesh_mode_selection_and_material_reset_are_atomic(self):
        rest = ((0, 0, 0), (0.1, 0, 0), (0, 0.1, 0), (0, 0, 0.1))
        cells = ((0, 1, 2, 3),)
        regular = SolidMaterial(radius_m=0.002)
        zero = replace(regular, radius_m=0.0)
        with self.assertRaisesRegex(ValueError, "solid mesh contact"):
            self.simulator.solid(rest, cells, mesh_contact="unknown")
        with self.simulator.solid(rest, cells, material=(regular, zero), worlds=2) as batch:
            if not hasattr(self.simulator._library, "sbs_solid_set_mesh_contact"):
                with self.assertRaisesRegex(SimulationError, "0.39 or newer"):
                    batch.set_solid_mesh_contact("surface")
                return
            with self.assertRaisesRegex(SimulationError, "world 1: .*radius"):
                batch.set_solid_mesh_contact("surface")
            self.assertEqual(batch.solid_mesh_contact(), ("vertex", "vertex"))
            batch.set_solid_mesh_contact("surface", active_worlds=(True, False))
            with batch.checkpoint() as checkpoint:
                with self.assertRaisesRegex(SimulationError, "radius"):
                    batch.reset_solid_materials(zero)
                self.assertEqual(batch.solid_materials(), (regular, zero))
                batch.reset_solid_materials(regular)
                self.assertEqual(batch.solid_mesh_contact(), ("surface", "vertex"))
                batch.set_solid_mesh_contact("vertex")
                batch.restore(checkpoint)
                self.assertEqual(batch.solid_mesh_contact(), ("surface", "vertex"))
        with self.simulator.solid_model(rest, cells, material=regular) as model:
            with model.batch(mesh_contact="surface") as batch:
                self.assertEqual(batch.solid_mesh_contact(), ("surface",))

    def test_surface_mesh_adaptive_retries_roll_back_a_blocked_face(self):
        if not hasattr(self.simulator._library, "sbs_solid_set_mesh_contact"):
            return
        rest = ((-0.006, -0.01, -0.01), (-0.006, 0.01, -0.01), (-0.006, 0, 0.01), (-0.012, 0, 0))
        target = tuple((x + 0.012, y, z) for x, y, z in rest)
        fixture = self.simulator.triangle_mesh(((0, 0, 0), (0.004, 0.003, -0.003), (0.004, 0, 0.003)),
                                               ((0, 1, 2),))
        config = StepConfig(dt=0.002, substeps=1, iterations=4, gravity=(0, 0, 0))
        with self.simulator.solid(rest, ((0, 1, 2, 3),), pins=(0, 1, 2, 3),
                                  material=SolidMaterial(radius_m=0.002), worlds=2) as batch:
            batch.set_solid_mesh_contact("surface", active_worlds=(False, True))
            before = batch.solid_diagnostics()
            with self.assertRaisesRegex(SimulationError, "world 1: .*friction"):
                batch.step(config=config, anchors=(target, target), meshes=(fixture.collider(friction=0.3),))
            self.assertEqual(batch.observe().positions, (rest, rest))
            results = batch.step_solid_adaptive(config=config, anchors=(target, target),
                                                meshes=(fixture.collider(),), max_halvings=2)
            self.assertTrue(results[0].accepted)
            self.assertFalse(results[1].accepted)
            self.assertEqual(results[1].reason, "mesh_contact_unresolved")
            self.assertEqual(results[1].attempts, 3)
            self.assertEqual(results[1].substeps, 4)
            self.assertEqual(batch.observe().positions, (target, rest))
            self.assertEqual(batch.solid_diagnostics()[1], before[1])

    def test_solid_model_lifetime_ordered_anchors_and_independent_batches(self):
        rest = ((0, 0, 0), (0.1, 0, 0), (0, 0.1, 0), (0, 0, 0.1))
        cells = ((0, 1, 2, 3),)
        if not hasattr(self.simulator._library, "sbs_solid_model_create"):
            with self.assertRaisesRegex(SimulationError, "0.30"):
                self.simulator.solid_model(rest, cells)
            return
        with self.assertRaisesRegex(SimulationError, "pins must be distinct"):
            self.simulator.solid_model(rest, cells, pins=(2, 2))
        with (self.simulator.solid_model(iter(rest), iter(cells), pins=(2, 0)) as model,
              model.batch(worlds=2, threads=2) as first,
              model.batch() as second):
            with self.assertRaises(TypeError):
                copy(model)
            with self.assertRaisesRegex(ValueError, "positive"):
                model.batch(worlds=0)
            model.close()
            model.close()
            with self.assertRaisesRegex(RuntimeError, "solid model is closed"):
                model.batch()

            self.assertEqual((first.worlds, first.vertices, first.pins), (2, 4, 2))
            targets = (((0.001, 0.1, 0), (0.001, 0, 0)),
                       ((-0.002, 0.1, 0), (-0.002, 0, 0)))
            config = StepConfig(dt=0.002, gravity=(0, 0, 0))
            first.set_persistent_workers()
            first.step(config=config, anchors=targets)
            moved = first.observe().positions
            self.assertEqual(tuple((row[2], row[0]) for row in moved), targets)
            self.assertEqual(second.observe().positions, (rest,))
            second.step(config=config, anchors=targets[1:])
            self.assertEqual(second.observe().positions, moved[1:])
            with first.checkpoint() as snapshot:
                first.reset(world=1)
                self.assertEqual(first.observe().positions, (moved[0], rest))
                first.restore(snapshot, active_worlds=(False, True))
                self.assertEqual(first.observe().positions, moved)
                with self.assertRaisesRegex(SimulationError, "different batch"):
                    second.restore(snapshot)

    def test_solid_material_batch_and_shared_model_match_independent_worlds(self):
        rest = ((0, 0, 0.2), (0.1, 0, 0.2), (0, 0.1, 0.2), (0, 0, 0.3))
        cells = ((0, 1, 2, 3),)
        materials = (SolidMaterial(800, 30_000, -0.2, 0.002), SolidMaterial(1300, 65_000, 0.31, 0.0))
        if not hasattr(self.simulator._library, "sbs_solid_create_materials"):
            with self.assertRaisesRegex(SimulationError, "0.31"):
                self.simulator.solid(rest, cells, material=materials, worlds=2)
            return
        with ExitStack() as stack:
            model = stack.enter_context(self.simulator.solid_model(rest, cells, pins=(0,)))
            shared = stack.enter_context(model.batch(worlds=2, threads=2, materials=iter(materials)))
            model.close()
            ordinary = stack.enter_context(self.simulator.solid(rest, cells, pins=(0,), material=materials,
                                                               worlds=2, threads=2))
            singletons = [stack.enter_context(self.simulator.solid(rest, cells, pins=(0,), material=material))
                          for material in materials]
            loads = tuple(((0, 0, 0), (0.12, 0, 0), (0, 0.06, 0), (0, 0, -0.03)) for _ in materials)
            shared.set_persistent_workers()
            for batch in (ordinary, shared):
                self.assertEqual(batch.solid_materials(), materials)
                batch.set_vertex_forces(loads)
            for batch, row in zip(singletons, loads, strict=True):
                batch.set_vertex_forces((row,))
            for dt in (0.004, 0.002, 0.004):
                config = StepConfig(dt=dt, substeps=4, iterations=6, gravity=(0, 0, 0))
                for batch in (ordinary, shared, *singletons):
                    batch.step(config=config)
                reference = [batch.observe() for batch in singletons]
                for batch in (ordinary, shared):
                    snapshot = batch.observe()
                    self.assertEqual(snapshot.positions, tuple(row.positions[0] for row in reference))
                    self.assertEqual(snapshot.velocities, tuple(row.velocities[0] for row in reference))
                    self.assertEqual(batch.solid_diagnostics(), tuple(s.solid_diagnostics()[0] for s in singletons))
            velocity = shared.observe().velocities
            self.assertNotEqual(velocity[0], velocity[1])

    def test_solid_material_reset_validates_all_selected_and_restores_checkpoints(self):
        if not hasattr(self.simulator._library, "sbs_solid_reset_materials"):
            self.skipTest("native runtime predates per-world solid materials")
        rest = ((0, 0, 0), (0.1, 0, 0), (0, 0.1, 0), (0, 0, 0.1))
        cells = ((0, 1, 2, 3),)
        original = SolidMaterial()
        changed = SolidMaterial(850, 45_000, -0.25, 0.002)
        invalid = replace(original, density_kg_m3=math.ulp(0.0))
        zero = ((0.0, 0.0, 0.0),) * len(rest)
        load = ((0.1, 0.0, 0.0),) * len(rest)
        config = StepConfig(dt=0.002, substeps=4, gravity=(0, 0, 0))
        with self.simulator.solid(rest, cells, pins=(0,), worlds=2, threads=2) as batch:
            batch.set_persistent_workers()
            batch.set_vertex_forces((load, load))
            batch.step(config=config, anchors=(((0.001, 0, 0),), ((-0.002, 0, 0),)))

            def state():
                observed = batch.observe()
                return observed.positions, observed.velocities, batch.solid_diagnostics(), batch.vertex_forces()

            entry = state()
            with batch.checkpoint() as checkpoint:
                with self.assertRaisesRegex(SimulationError, "world 1 solid material"):
                    batch.reset_solid_materials((changed, invalid))
                self.assertEqual(batch.solid_materials(), (original, original))
                self.assertEqual(state(), entry)
                batch.reset_solid_materials((changed, invalid), active_worlds=(True, False))
                self.assertEqual(batch.solid_materials(), (changed, original))
                actual = state()
                self.assertEqual(actual[0], (rest, entry[0][1]))
                self.assertEqual(actual[1], (zero, entry[1][1]))
                self.assertEqual(actual[2][0].min_volume_ratio, 1.0)
                self.assertEqual(actual[2][1], entry[2][1])
                self.assertEqual(actual[3], (zero, load))
                batch.reset(world=0)
                self.assertEqual(batch.solid_materials(), (changed, original))
                batch.restore(checkpoint, active_worlds=(True, False))
                self.assertEqual(batch.solid_materials(), (original, original))
                self.assertEqual(state(), entry)

    def test_solid_elasticity_selection_preserves_state_and_checkpoint_law(self):
        rest = ((0, 0, 0), (0.1, 0, 0), (0, 0.1, 0), (0, 0, 0.1))
        cells = ((0, 1, 2, 3),)
        stvk, stable = "stvk", "stable_neo_hookean"
        with self.assertRaisesRegex(ValueError, "solid elasticity"):
            self.simulator.solid(rest, cells, elasticity="unknown")
        with self.simulator.solid(rest, cells, pins=(0,), worlds=2, threads=2, elasticity=stvk) as batch:
            if not hasattr(self.simulator._library, "sbs_solid_get_elasticity"):
                with self.assertRaisesRegex(SimulationError, "0.36 or newer"):
                    self.simulator.solid(rest, cells, elasticity=stable)
                return
            self.assertEqual(batch.solid_elasticity(), (stvk, stvk))
            load = ((0.05, 0, 0),) * len(rest)
            batch.set_vertex_forces((load, load))
            batch.step(config=StepConfig(dt=0.002, gravity=(0, 0, 0)),
                       anchors=(((0.001, 0, 0),), ((0, 0, 0),)))

            def state():
                observation = batch.observe()
                return observation.positions, observation.velocities, batch.solid_diagnostics(), batch.vertex_forces()

            entry = state()
            with self.assertRaisesRegex(ValueError, "one flag per world"):
                batch.set_solid_elasticity(stable, active_worlds=(True,))
            batch.set_solid_elasticity(stable, active_worlds=(True, False))
            self.assertEqual(batch.solid_elasticity(), (stable, stvk))
            self.assertEqual(state(), entry)
            with batch.checkpoint() as checkpoint:
                batch.set_solid_elasticity(stvk)
                batch.set_solid_elasticity(stable, active_worlds=(False, True))
                batch.restore(checkpoint, active_worlds=(True, False))
                self.assertEqual(batch.solid_elasticity(), (stable, stable))
                batch.reset_solid_materials(SolidMaterial(850, 45_000, -0.25, 0.002))
                self.assertEqual(batch.solid_elasticity(), (stable, stable))
                batch.restore(checkpoint)
                self.assertEqual(batch.solid_elasticity(), (stable, stvk))
                self.assertEqual(state(), entry)

        with self.simulator.solid_model(rest, cells) as model:
            with model.batch(worlds=2, elasticity=stable) as batch:
                self.assertEqual(batch.solid_elasticity(), (stable, stable))
        unit_tetrahedron = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1))
        regular = SolidMaterial()
        tiny = replace(regular, young_modulus_pa=6.3e-308, poisson_ratio=-0.25)
        with self.simulator.solid(unit_tetrahedron, cells, material=(regular, tiny), worlds=2) as batch:
            with self.assertRaisesRegex(SimulationError, "world 1: .*hydrostatic compliance"):
                batch.set_solid_elasticity(stable)
            self.assertEqual(batch.solid_elasticity(), (stvk, stvk))
            batch.set_solid_elasticity(stable, active_worlds=(True, False))
            self.assertEqual(batch.solid_elasticity(), (stable, stvk))
        with self.rod() as rod:
            with self.assertRaises(SimulationError):
                rod.set_solid_elasticity(stable)
            with self.assertRaises(SimulationError):
                rod.solid_elasticity()

    def test_solid_solver_switch_is_atomic_and_preserves_world_state(self):
        rest = ((0, 0, 0), (0.1, 0, 0), (0, 0.1, 0), (0, 0, 0.1))
        cells = ((0, 1, 2, 3),)
        stvk, stable = "stvk", "stable_neo_hookean"
        with self.assertRaisesRegex(ValueError, "requires elasticity"):
            self.simulator.solid(rest, cells, solver="vbd")
        with self.assertRaisesRegex(ValueError, "solid solver"):
            self.simulator.solid(rest, cells, solver="unknown")
        with self.simulator.solid(rest, cells, worlds=2, threads=2, pins=(0,), solver="xpbd") as batch:
            if not hasattr(self.simulator._library, "sbs_solid_get_solver"):
                with self.assertRaisesRegex(SimulationError, "0.37 or newer"):
                    batch.solid_solver()
                return
            self.assertEqual(batch.solid_solver(), ("xpbd", "xpbd"))
            batch.set_solid_elasticity(stable, active_worlds=(True, False))
            load = ((0.05, 0, 0),) * len(rest)
            batch.set_vertex_forces((load, load))
            batch.step(config=StepConfig(dt=0.002, gravity=(0, 0, 0)),
                       anchors=(((0.001, 0, 0),), ((0, 0, 0),)))

            def state():
                observation = batch.observe()
                return observation.positions, observation.velocities, batch.solid_diagnostics(), batch.vertex_forces()

            entry = state()
            with self.assertRaisesRegex(SimulationError, "world 1: .*Neo.Hookean"):
                batch.set_solid_solver("vbd")
            self.assertEqual(batch.solid_solver(), ("xpbd", "xpbd"))
            batch.set_solid_solver("vbd", active_worlds=(True, False))
            with self.assertRaises(SimulationError):
                batch.set_solid_elasticity(stvk)
            self.assertEqual(batch.solid_solver(), ("vbd", "xpbd"))
            self.assertEqual(batch.solid_elasticity(), (stable, stvk))
            self.assertEqual(state(), entry)

            with batch.checkpoint() as checkpoint:
                batch.reset_solid_materials(SolidMaterial(850, 45_000, -0.25, 0.002))
                self.assertEqual(batch.solid_solver(), ("vbd", "xpbd"))
                batch.set_solid_solver("xpbd")
                batch.set_solid_elasticity(stvk)
                batch.restore(checkpoint, active_worlds=(True, False))
                self.assertEqual(batch.solid_solver(), ("vbd", "xpbd"))
                self.assertEqual(batch.solid_elasticity(), (stable, stvk))
                self.assertEqual(state()[0][0], entry[0][0])
                batch.restore(checkpoint)
                self.assertEqual(state(), entry)

        with self.simulator.solid_model(rest, cells) as model:
            with model.batch(worlds=2, elasticity=stable, solver="vbd") as batch:
                self.assertEqual(batch.solid_solver(), ("vbd", "vbd"))
                batch.step(config=StepConfig(dt=0.002, gravity=(0, 0, 0)))
                self.assertEqual(batch.observe().positions, (rest, rest))
        with self.rod() as rod:
            with self.assertRaisesRegex(SimulationError, "solid batch"):
                rod.set_solid_solver("vbd")
            with self.assertRaisesRegex(SimulationError, "solid batch"):
                rod.solid_solver()

    @staticmethod
    def torsion_oscillator_step(angle, rate, dt, midpoint):
        # The three-node fixture splits its 3 g mass evenly across two 3 mm-radius edges.
        edge_inertia = 0.5 * 0.0015 * 0.003**2
        stiffness = 0.0001 / 0.1
        frequency_squared = 2 * stiffness / edge_inertia
        if midpoint:
            factor = 0.25 * dt**2 * frequency_squared
            next_angle = ((1 - factor) * angle + dt * rate) / (1 + factor)
            next_rate = rate - 0.5 * dt * frequency_squared * (angle + next_angle)
        else:
            next_angle = (angle + dt * rate) / (1 + dt**2 * frequency_squared)
            next_rate = (next_angle - angle) / dt
        return next_angle, next_rate

    def test_persistent_workers_replay_torque_controlled_rods_across_toggles(self):
        config = StepConfig(dt=0.002, substeps=2, iterations=5, gravity=(0, 0, 0), damping=0.2)
        with self.rod() as batch:
            batch.enable_axial_rolling()
            batch.enable_elastic_torsion(0.0001)
            batch.set_elastic_torsion_midpoint()
            batch.set_axial_rolling(((0.0, 0.05), (0.0, -0.04)), ((0.2, 0.0), (-0.1, 0.1)))
            batch.set_axial_torques_nm(((-1e-6, 2e-6), (3e-6, -4e-6)))

            def snapshot():
                observed = batch.observe()
                return (observed.positions, observed.velocities, batch.diagnostics(), batch.rod_forces(),
                        batch.axial_rolling(), batch.axial_torques_nm(), batch.elastic_torsion_strains())

            def rollout(toggles):
                trace = []
                for frame in range(6):
                    if frame in toggles:
                        preceding = snapshot()
                        batch.set_persistent_workers(toggles[frame])
                        batch.set_persistent_workers(toggles[frame])
                        self.assertEqual(snapshot(), preceding)
                    if frame == 3:
                        batch.reset(world=1)
                    offset = 0.0003 * (frame + 1)
                    batch.step(config=config, anchors=[[(0, offset, 0.3)], [(0, -offset, 0.3)]])
                    trace.append(snapshot())
                return trace

            with batch.checkpoint() as initial:
                before = snapshot()
                reference = rollout({})
                batch.set_persistent_workers()
                batch.restore(initial)
                self.assertEqual(snapshot(), before)
                self.assertEqual(rollout({1: False, 2: True, 5: False}), reference)
                self.assertNotEqual(reference[-1][0][0], reference[-1][0][1])

    def test_persistent_workers_match_ordinary_cloth_steps_and_single_thread(self):
        rest = [(0, 0, 0.025), (0.08, 0, 0.025), (0, 0.08, 0.025), (0.08, 0.08, 0.025)]
        triangles = [(0, 1, 2), (1, 3, 2)]
        config = StepConfig(dt=0.01, substeps=2, iterations=6)
        floor = Collider.plane((0, 0, 1), friction=0.25)

        def rollout(batch):
            trace = []
            for frame in range(12):
                offset = 0.0003 * frame
                diagnostics = batch.step(config=config, colliders=[floor], anchors=[
                    [(0, -offset, 0.025)], [(0, 0, 0.025)], [(0, offset, 0.025)],
                ])
                observed = batch.observe()
                trace.append((observed.positions, observed.velocities, diagnostics))
            return trace

        with self.simulator.cloth(rest, triangles, [0], worlds=3, threads=2) as batch, batch.checkpoint() as initial:
            reference = rollout(batch)
            batch.set_persistent_workers()
            batch.restore(initial)
            self.assertEqual(rollout(batch), reference)
        self.assertTrue(any(row.active_contacts for _, _, diagnostics in reference for row in diagnostics))
        with self.simulator.cloth(rest, triangles, [0], worlds=3, threads=1) as batch:
            batch.set_persistent_workers()
            self.assertEqual(rollout(batch), reference)
            batch.set_persistent_workers(False)

    def test_persistent_workers_coupled_block_preserves_rejected_prefix_and_recovers(self):
        mesh = self.simulator.triangle_mesh([(-0.5, -0.5, 0), (0.5, -0.5, 0), (0, 0.5, 0)], [(0, 1, 2)])
        surface = mesh.collider((0.15, 0, 0))
        hinge = MeshHinge(0, (0, 0, 0), (0, 1, 0), 0.0, HingeParameters(0.015, 0.5, 0.05, 0.0, -0.3, 0.3))
        rest = [(0.10, 0, 0.00315), (0.15, 0, 0.00315), (0.20, 0, 0.00315)]
        scene = dict(config=StepConfig(dt=0.003, substeps=1, iterations=8), world_meshes=((surface,), ()),
                     world_hinges=((hinge,), ()), torques=((0.0,), ()), states=((HingeState(0.0),), ()),
                     options=CouplingOptions(max_trials=1, tolerance_rad=1e-8))
        with self.simulator.rod(rest, [0.03] * 3, [], RodMaterial(200.0, 0.001, 0.003),
                                worlds=2, threads=2) as batch, batch.checkpoint() as initial:
            reference = batch.step_coupled_hinge_block(**scene, steps=4)
            self.assertEqual(tuple(row.steps_completed for row in reference), (1, 4))
            expected = batch.observe()
            expected_diagnostics = batch.diagnostics()
            expected_reactions = batch.rod_mesh_reactions()

            batch.set_persistent_workers()
            batch.restore(initial)
            before = batch.observe()
            diagnostics = batch.diagnostics()
            bad = {**scene, "world_hinges": ((hinge,), (hinge,)), "torques": ((0.0,), (0.0,)),
                   "states": ((HingeState(0.0),), (HingeState(0.0),))}
            with self.assertRaisesRegex(SimulationError, "world 1"):
                batch.step_coupled_hinge_block(**bad, steps=4)
            self.assertEqual(batch.observe().positions, before.positions)
            self.assertEqual(batch.observe().velocities, before.velocities)
            self.assertEqual(batch.diagnostics(), diagnostics)
            self.assertEqual(batch.step_coupled_hinge_block(**scene, steps=4), reference)
            self.assertEqual(batch.observe().positions, expected.positions)
            self.assertEqual(batch.observe().velocities, expected.velocities)
            self.assertEqual(batch.diagnostics(), expected_diagnostics)
            self.assertEqual(batch.rod_mesh_reactions(), expected_reactions)

    def test_axial_rolling_round_trip_free_spin_and_input_rollback(self):
        zeros = ((0.0, 0.0), (0.0, 0.0))
        angles = ((7.25, -7.5), (0.75, -0.5))
        rates = ((1.25, -2.5), (3.75, -4.5))
        with self.rod() as batch:
            with self.assertRaises(SimulationError):
                batch.axial_rolling()
            with self.assertRaises(SimulationError):
                batch.set_axial_rolling(angles, rates)
            batch.enable_axial_rolling()
            resting = batch.axial_rolling()
            self.assertEqual(resting, AxialRollingState(zeros, zeros))
            batch.set_axial_rolling(iter(angles), iter(rates))
            before = batch.axial_rolling()
            self.assertEqual(before, AxialRollingState(angles, rates))
            self.assertEqual(resting, AxialRollingState(zeros, zeros))
            batch.enable_axial_rolling(0.75)
            self.assertEqual(batch.axial_rolling(), before)

            for factor in (0.0, -1.0, math.inf, math.nan):
                with self.subTest(factor=factor), self.assertRaises(SimulationError):
                    batch.enable_axial_rolling(factor)
            for invalid_angles, invalid_rates in ((zeros[:1], zeros), (zeros, ((0.0,), zeros[1]))):
                with self.assertRaises(ValueError):
                    batch.set_axial_rolling(invalid_angles, invalid_rates)
            with self.assertRaises(SimulationError):
                batch.set_axial_rolling((zeros[0], (0.0, math.nan)), zeros)
            with self.assertRaises(SimulationError):
                batch.set_axial_rolling(zeros, (zeros[0], (math.inf, 0.0)))
            self.assertEqual(batch.axial_rolling(), before)

            config = StepConfig(dt=0.125, substeps=1, gravity=(0.0, 0.0, 0.0), damping=0.0)
            batch.step(config=config)
            reached = tuple(tuple(angle + config.dt * rate for angle, rate in zip(q, v)) for q, v in zip(angles, rates))
            self.assertEqual(batch.axial_rolling(), AxialRollingState(reached, rates))

    def test_axial_rolling_selective_restore_and_reset_preserve_neighbor_spin(self):
        zeros = (0.0, 0.0)
        before = AxialRollingState(((1.0, 2.0), (3.0, 4.0)), ((5.0, 6.0), (7.0, 8.0)))
        changed = AxialRollingState(((-1.0, -2.0), (-3.0, -4.0)), ((-5.0, -6.0), (-7.0, -8.0)))
        with self.rod() as batch, batch.checkpoint() as disabled:
            batch.enable_axial_rolling()
            batch.set_axial_rolling(before.angles_rad, before.angular_velocities_rad_s)
            with batch.checkpoint() as saved:
                batch.set_axial_rolling(changed.angles_rad, changed.angular_velocities_rad_s)
                batch.restore(saved, active_worlds=[True, False])
            self.assertEqual(batch.axial_rolling(), AxialRollingState(
                (before.angles_rad[0], changed.angles_rad[1]),
                (before.angular_velocities_rad_s[0], changed.angular_velocities_rad_s[1]),
            ))
            batch.restore(disabled, active_worlds=[False, True])
            with self.assertRaises(SimulationError):
                batch.axial_rolling()
            with self.assertRaises(SimulationError):
                batch.set_axial_rolling(changed.angles_rad, changed.angular_velocities_rad_s)
            batch.enable_axial_rolling()
            self.assertEqual(batch.axial_rolling(), AxialRollingState(
                (before.angles_rad[0], zeros), (before.angular_velocities_rad_s[0], zeros),
            ))
            batch.reset(world=1)
            self.assertEqual(batch.axial_rolling().angular_velocities_rad_s, (before.angular_velocities_rad_s[0], zeros))
            batch.reset(world=0)
            self.assertEqual(batch.axial_rolling(), AxialRollingState((zeros, zeros), (zeros, zeros)))

    def test_axial_rolling_rejects_cloth_batches(self):
        shape = ((0.0, 0.0),)
        with self.simulator.cloth([(0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (0.0, 1.0, 1.0)], [(0, 1, 2)]) as batch:
            with self.assertRaises(SimulationError):
                batch.enable_axial_rolling()
            with self.assertRaises(SimulationError):
                batch.axial_rolling()
            with self.assertRaises(SimulationError):
                batch.set_axial_rolling(shape, shape)

    def test_axial_rolling_step_error_restores_the_failed_world(self):
        angles = ((1.0, 2.0), (3.0, 4.0))
        rates = ((1e308, 0.0), (0.5, -0.5))
        with self.rod() as batch:
            batch.enable_axial_rolling()
            batch.set_axial_rolling(angles, rates)
            before = batch.observe()
            with self.assertRaises(SimulationError):
                batch.step(config=StepConfig(dt=2.0, substeps=1, gravity=(0.0, 0.0, 0.0), damping=0.0))
            after = batch.observe()
            self.assertEqual(after.positions[0], before.positions[0])
            self.assertEqual(after.velocities[0], before.velocities[0])
            self.assertEqual(batch.axial_rolling(), AxialRollingState((angles[0], (4.0, 3.0)), rates))

    def test_axial_torques_validate_commands_atomically(self):
        commands = ((1e-6, 2e-6), (-3e-6, -4e-6))
        with self.rod() as batch, batch.checkpoint() as no_rolling:
            with self.assertRaises(SimulationError):
                batch.axial_torques_nm()
            with self.assertRaises(SimulationError):
                batch.set_axial_torques_nm(commands)
            with self.assertRaises(SimulationError):
                batch.set_axial_torques_nm()
            batch.enable_axial_rolling()
            self.assertEqual(batch.axial_torques_nm(), ((0.0, 0.0), (0.0, 0.0)))
            batch.set_axial_torques_nm(iter(row) for row in commands)
            self.assertEqual(batch.axial_torques_nm(), commands)
            for invalid in ((), commands[:1], ((1e-6,), commands[1])):
                with self.subTest(torques=invalid), self.assertRaisesRegex(ValueError, "torques"):
                    batch.set_axial_torques_nm(invalid)
            for invalid in (math.nan, math.inf, -math.inf):
                with self.subTest(torque=invalid), self.assertRaises(SimulationError):
                    batch.set_axial_torques_nm(((5e-6, 6e-6), (0.0, invalid)))
                self.assertEqual(batch.axial_torques_nm(), commands)
            with batch.checkpoint() as with_rolling:
                batch.restore(no_rolling, active_worlds=[False, True])
                with self.assertRaises(SimulationError):
                    batch.set_axial_torques_nm(((5e-6, 6e-6), (0.0, 0.0)))
                with self.assertRaises(SimulationError):
                    batch.set_axial_torques_nm()
                with self.assertRaises(SimulationError):
                    batch.axial_torques_nm()
                batch.restore(with_rolling, active_worlds=[False, True])
                self.assertEqual(batch.axial_torques_nm(), commands)
        with self.simulator.cloth([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)]) as cloth:
            with self.assertRaises(SimulationError):
                cloth.set_axial_torques_nm(((0.0, 0.0),))
            with self.assertRaises(SimulationError):
                cloth.set_axial_torques_nm()
            with self.assertRaises(SimulationError):
                cloth.axial_torques_nm()

    def test_axial_torques_hold_across_steps_and_spin_a_single_edge(self):
        rest = [(0, 0, 0), (0.1, 0, 0)]
        commands = ((0.0002,), (-0.0003,))
        inertia = 0.5 * 0.02 * 0.01**2
        dt = 0.02
        config = StepConfig(dt=dt, substeps=1, gravity=(0, 0, 0), damping=0.0)
        with self.simulator.rod(rest, [0.01, 0.01], [], RodMaterial(850, 0.002, 0.01), worlds=2) as batch:
            batch.enable_axial_rolling()
            batch.set_axial_torques_nm(commands)
            for steps in (1, 2):
                batch.step(config=config)
                spin = batch.axial_rolling()
                for world, (torque,) in enumerate(commands):
                    acceleration = torque / inertia
                    self.assertAlmostEqual(spin.angular_velocities_rad_s[world][0], steps * dt * acceleration, places=12)
                    self.assertAlmostEqual(spin.angles_rad[world][0], 0.5 * steps * (steps + 1) * dt**2 * acceleration,
                                           places=12)
                self.assertEqual(batch.axial_torques_nm(), commands)
            batch.set_axial_torques_nm()
            self.assertEqual(batch.axial_torques_nm(), ((0.0,), (0.0,)))
            batch.step(config=config)
            self.assertEqual(batch.axial_rolling().angular_velocities_rad_s, spin.angular_velocities_rad_s)

    def test_axial_torques_selective_reset_and_restore_keep_independent_commands(self):
        commands = ((1e-6, 2e-6), (-3e-6, -4e-6))
        changed = ((5e-6, 6e-6), (-7e-6, -8e-6))
        with self.rod() as batch:
            batch.enable_axial_rolling()
            batch.set_axial_torques_nm(commands)
            batch.enable_axial_rolling(inertia_factor=0.75)
            self.assertEqual(batch.axial_torques_nm(), commands)
            with batch.checkpoint() as saved:
                batch.set_axial_torques_nm(changed)
                batch.reset(world=0)
                self.assertEqual(batch.axial_torques_nm(), ((0.0, 0.0), changed[1]))
                batch.restore(saved, active_worlds=[True, False])
                self.assertEqual(batch.axial_torques_nm(), (commands[0], changed[1]))
                batch.set_axial_torques_nm()
                self.assertEqual(batch.axial_torques_nm(), ((0.0, 0.0), (0.0, 0.0)))
                batch.restore(saved)
                self.assertEqual(batch.axial_torques_nm(), commands)
            batch.reset()
            self.assertEqual(batch.axial_torques_nm(), ((0.0, 0.0), (0.0, 0.0)))

    def test_axial_torques_force_a_balanced_elastic_midpoint_pair(self):
        torque = 1e-5
        rigidity, dt = 0.0001, 0.004
        config = StepConfig(dt=dt, substeps=1, gravity=(0, 0, 0), damping=0.0)
        equilibrium = torque / (rigidity / 0.1)
        commands = ((-torque, torque), (0.0, 0.0))
        with self.rod() as batch:
            batch.enable_axial_rolling()
            batch.enable_elastic_torsion(rigidity)
            batch.set_elastic_torsion_midpoint()
            batch.set_axial_torques_nm(commands)
            relative_angle, relative_rate = -equilibrium, 0.0
            for _ in range(3):
                relative_angle, relative_rate = self.torsion_oscillator_step(relative_angle, relative_rate, dt, True)
                batch.step(config=config)
                spin = batch.axial_rolling()
                self.assertAlmostEqual(batch.elastic_torsion_strains()[0][0], equilibrium + relative_angle, places=12)
                left, right = spin.angular_velocities_rad_s[0]
                self.assertAlmostEqual(right - left, relative_rate, places=10)
                self.assertAlmostEqual(left + right, 0.0, places=10)
                self.assertEqual(spin.angles_rad[1], (0.0, 0.0))
                self.assertEqual(spin.angular_velocities_rad_s[1], (0.0, 0.0))
                self.assertEqual(batch.axial_torques_nm(), commands)

    def test_axial_torques_unrepresentable_step_preserves_failed_world_and_commands(self):
        commands = ((1e308, 0.0), (2e-7, -1e-7))
        dt = 0.002
        with self.rod() as batch:
            batch.enable_axial_rolling()
            batch.set_axial_torques_nm(commands)
            before, spin = batch.observe(), batch.axial_rolling()
            with self.assertRaises(SimulationError):
                batch.step(config=StepConfig(dt=dt, substeps=1, gravity=(0, 0, 0), damping=0.0))
            self.assertEqual(batch.axial_torques_nm(), commands)
            after = batch.axial_rolling()
            self.assertEqual(after.angles_rad[0], spin.angles_rad[0])
            self.assertEqual(after.angular_velocities_rad_s[0], spin.angular_velocities_rad_s[0])
            self.assertEqual(batch.observe().positions[0], before.positions[0])
            self.assertEqual(batch.observe().velocities[0], before.velocities[0])
            inertia = 0.5 * 0.0015 * 0.003**2
            for rate, torque in zip(after.angular_velocities_rad_s[1], commands[1]):
                self.assertAlmostEqual(rate, dt * torque / inertia, places=12)

    def test_vertex_forces_hold_and_accelerate_rods_and_cloth_each_substep(self):
        rod_rest = [(0, 0, 0.3), (0.1, 0, 0.3)]
        rod_masses = (0.001, 0.002)
        cloth_rest = [(0, 0, 0.3), (0.2, 0, 0.3), (0, 0.15, 0.3)]
        cloth_material = ClothMaterial(area_density=0.6)
        # One triangle contributes one third of its mass to each vertex.
        cloth_masses = (0.6 * 0.2 * 0.15 / 6,) * 3
        accelerations = ((1.25, -0.5, 0.3), (-0.2, 0.9, -0.8))
        cfg = StepConfig(dt=0.04, substeps=4, iterations=6, gravity=(0.1, -0.2, -0.3), damping=1.1)
        h = cfg.dt / cfg.substeps
        decay = math.exp(-cfg.damping * h)

        with ExitStack() as owned:
            rod = owned.enter_context(self.simulator.rod(
                rod_rest, rod_masses, [], RodMaterial(400, 0.002, 0.003), worlds=2, threads=2))
            cloth = owned.enter_context(self.simulator.cloth(
                cloth_rest, [(0, 1, 2)], material=cloth_material, worlds=2, threads=2))
            for batch, rest, masses in ((rod, rod_rest, rod_masses), (cloth, cloth_rest, cloth_masses)):
                commands = tuple(tuple(tuple(mass * a for a in row) for mass in masses) for row in accelerations)
                batch.set_vertex_forces((iter(vector) for vector in row) for row in commands)
                velocity = [[0.0] * 3 for _ in accelerations]
                translation = [[0.0] * 3 for _ in accelerations]
                for _ in range(4):
                    for _ in range(cfg.substeps):
                        for world, acceleration in enumerate(accelerations):
                            for axis, loaded in enumerate(acceleration):
                                velocity[world][axis] = velocity[world][axis] * decay + (
                                    cfg.gravity[axis] + loaded) * h
                                translation[world][axis] += velocity[world][axis] * h
                    batch.step(config=cfg)
                    observed = batch.observe()
                    self.assertEqual(batch.vertex_forces(), commands)
                    for world in range(batch.worlds):
                        for vertex, start in enumerate(rest):
                            for axis, coordinate in enumerate(start):
                                self.assertAlmostEqual(observed.positions[world][vertex][axis],
                                                       coordinate + translation[world][axis], places=12)
                                self.assertAlmostEqual(observed.velocities[world][vertex][axis],
                                                       velocity[world][axis], places=11)

    def test_vertex_force_checkpoints_and_resets_keep_neighbor_loads_and_pins(self):
        rest = [(0, 0, 0.3), (0.1, 0, 0.3), (0, 0.1, 0.3)]
        rod_material = RodMaterial(400, 0.002, 0.003)
        cloth_material = ClothMaterial()
        zero = ((0.0, 0.0, 0.0),) * 3
        free = ((0.001, 0.002, -0.0001), (-0.001, 0.001, 0.003))
        commands = (((3, -4, 1), *free), ((-7, 2, 9), *free))
        changed = (commands[1], commands[0])
        config = StepConfig(dt=0.005, substeps=2, gravity=(0, 0, 0))
        with ExitStack() as owned:
            rod = owned.enter_context(self.simulator.rod(rest, [0.001] * 3, [0], rod_material, worlds=2))
            cloth = owned.enter_context(self.simulator.cloth(rest, [(0, 1, 2)], [0], cloth_material, worlds=2))
            for batch, reset_materials, replacement in (
                (rod, rod.reset_rod_materials, replace(rod_material, radius=0.004)),
                (cloth, cloth.reset_cloth_materials, replace(cloth_material, area_density=0.4)),
            ):
                self.assertEqual(batch.vertex_forces(), (zero, zero))
                batch.set_vertex_forces(commands)
                with batch.checkpoint() as saved:
                    batch.step(config=config)
                    observed = batch.observe()
                    self.assertEqual(observed.positions[0], observed.positions[1])
                    self.assertEqual(observed.velocities[0], observed.velocities[1])
                    self.assertEqual(observed.positions[0][0], rest[0])
                    self.assertNotEqual(observed.positions[0], tuple(rest))
                    self.assertEqual(batch.vertex_forces(), commands)

                    batch.set_vertex_forces(changed)
                    batch.restore(saved)
                    batch.step(config=config)
                    replay = batch.observe()
                    self.assertEqual(replay.positions, observed.positions)
                    self.assertEqual(replay.velocities, observed.velocities)

                    batch.set_vertex_forces(changed)
                    batch.reset(world=0)
                    self.assertEqual(batch.vertex_forces(), (zero, changed[1]))
                    batch.restore(saved, active_worlds=[True, False])
                    self.assertEqual(batch.vertex_forces(), (commands[0], changed[1]))
                    batch.reset_selected([False, True])
                    self.assertEqual(batch.vertex_forces(), (commands[0], zero))
                    batch.restore(saved)
                    reset_materials(replacement, active_worlds=[True, False])
                    self.assertEqual(batch.vertex_forces(), (zero, commands[1]))
                    batch.set_vertex_forces()
                    self.assertEqual(batch.vertex_forces(), (zero, zero))
                    batch.restore(saved)
                    batch.reset()
                    self.assertEqual(batch.vertex_forces(), (zero, zero))

    def test_vertex_force_rejects_bad_rows_and_rolls_back_failed_world(self):
        controls = (((0, 0, 0), (0, 0.001, 0), (0, 0.001, 0)),) * 2
        with self.rod() as batch:
            batch.set_vertex_forces(controls)
            for bad in ((), controls[:1], (controls[0], controls[1][:2]), ((0, 0, 0),) * 2):
                with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "shape"):
                    batch.set_vertex_forces(bad)
            for bad in (math.nan, math.inf, -math.inf):
                with self.subTest(bad=bad), self.assertRaises(SimulationError):
                    batch.set_vertex_forces((((1, 0, 0), *controls[0][1:]),
                                             ((0, 0, 0), (0, 0, 0), (bad, 0, 0))))
                self.assertEqual(batch.vertex_forces(), controls)

            overflowing = (((0, 0, 0), (1e308, 0, 0), (0, 0, 0)), controls[1])
            batch.set_vertex_forces(overflowing)
            before = batch.observe()
            with self.assertRaises(SimulationError):
                batch.step(config=StepConfig(dt=0.01, substeps=1, gravity=(0, 0, 0)))
            after = batch.observe()
            self.assertEqual(after.positions[0], before.positions[0])
            self.assertEqual(after.velocities[0], before.velocities[0])
            self.assertNotEqual(after.positions[1], before.positions[1])
            self.assertEqual(batch.vertex_forces(), overflowing)

    def test_vertex_force_numpy_buffers_take_a_private_snapshot(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy is optional")
        with self.rod() as batch:
            for dtype, flip in ((np.float64, False), (np.float64, True), (np.float32, False)):
                array = np.arange(18, dtype=dtype).reshape(2, 3, 3)
                if flip:
                    array = array[..., ::-1]
                expected = tuple(tuple(tuple(vector) for vector in row) for row in array.tolist())
                batch.set_vertex_forces(array)
                array.fill(0)
                self.assertEqual(batch.vertex_forces(), expected)
            with self.assertRaisesRegex(ValueError, "shape"):
                batch.set_vertex_forces(np.zeros((2, 9), dtype=np.float64))
            bad = np.zeros((2, 3, 3), dtype=np.float64)
            bad[-1, -1, -1] = np.nan
            with self.assertRaises(SimulationError):
                batch.set_vertex_forces(bad)
            self.assertEqual(batch.vertex_forces(), expected)

    def test_elastic_torsion_transfers_axial_momentum_between_edges(self):
        angles = ((-0.05, 0.05), (0.15, 0.15))
        rates = ((0.2, -0.1), (0.1, 0.1))
        rigidity, dt = 0.0001, 0.001
        with self.rod() as batch:
            batch.enable_elastic_torsion(0.0)
            with self.assertRaises(SimulationError):
                batch.elastic_torsion_strains()
            with self.assertRaises(SimulationError):
                batch.enable_elastic_torsion(rigidity)
            batch.enable_axial_rolling()
            batch.set_axial_rolling(angles, rates)
            batch.enable_elastic_torsion(rigidity)
            self.assertEqual(batch.axial_rolling(), AxialRollingState(angles, rates))
            first, second = batch.elastic_torsion_strains()
            self.assertAlmostEqual(first[0], 0.1)
            self.assertEqual(second, (0.0,))

            batch.step(config=StepConfig(dt=dt, substeps=1, gravity=(0, 0, 0), damping=0))
            spin = batch.axial_rolling()
            first, second = batch.elastic_torsion_strains()
            inertia = 0.5 * 0.0015 * 0.003**2
            stiffness = rigidity / 0.1
            expected = (0.1 + dt * (rates[0][1] - rates[0][0])) / (1 + dt**2 * 2 * stiffness / inertia)
            self.assertAlmostEqual(first[0], expected, places=12)
            self.assertAlmostEqual(spin.angles_rad[0][1] - spin.angles_rad[0][0], expected, places=12)
            self.assertGreater(spin.angular_velocities_rad_s[0][0], rates[0][0])
            self.assertLess(spin.angular_velocities_rad_s[0][1], rates[0][1])
            self.assertAlmostEqual(sum(spin.angular_velocities_rad_s[0]), sum(rates[0]), places=11)
            self.assertEqual(second, (0.0,))
            self.assertEqual(spin.angular_velocities_rad_s[1], rates[1])
            batch.enable_elastic_torsion(0.0)
            with self.assertRaises(SimulationError):
                batch.elastic_torsion_strains()
            self.assertEqual(batch.axial_rolling(), spin)

    def test_elastic_torsion_selected_restore_and_reset_preserve_neighbor(self):
        with self.rod() as batch:
            batch.enable_axial_rolling()
            batch.set_axial_rolling(((0.0, 0.125), (0.0, 0.25)), ((0.5, 0.5), (1.0, 1.0)))
            with batch.checkpoint() as disabled:
                batch.enable_elastic_torsion(0.001)
                initial_spin = batch.axial_rolling()
                with batch.checkpoint() as enabled:
                    batch.set_axial_rolling(((0.0, -0.125), (0.0, -0.25)), ((-0.5, -0.5), (-1.0, -1.0)))
                    changed_spin = batch.axial_rolling()
                    self.assertEqual(batch.elastic_torsion_strains(), ((-0.125,), (-0.25,)))
                    batch.restore(enabled, active_worlds=[True, False])
                self.assertEqual(batch.elastic_torsion_strains(), ((0.125,), (-0.25,)))
                batch.restore(disabled, active_worlds=[True, False])
                with self.assertRaises(SimulationError):
                    batch.elastic_torsion_strains()
                batch.enable_elastic_torsion(0.002)
                self.assertEqual(batch.elastic_torsion_strains(), ((0.125,), (-0.25,)))
                self.assertEqual(batch.axial_rolling(), AxialRollingState(
                    (initial_spin.angles_rad[0], changed_spin.angles_rad[1]),
                    (initial_spin.angular_velocities_rad_s[0], changed_spin.angular_velocities_rad_s[1]),
                ))
                batch.reset(world=0)
                self.assertEqual(batch.elastic_torsion_strains(), ((0.0,), (-0.25,)))
                self.assertEqual(batch.axial_rolling().angles_rad[1], changed_spin.angles_rad[1])
                batch.reset()
                self.assertEqual(batch.elastic_torsion_strains(), ((0.0,), (0.0,)))

    def test_elastic_torsion_rejects_invalid_rigidity_and_mixed_rolling_atomically(self):
        with self.rod() as batch, batch.checkpoint() as no_rolling:
            batch.enable_axial_rolling()
            batch.set_axial_rolling(((0.0, 0.125), (0.0, 0.25)), ((0.5, 0.5), (1.0, 1.0)))
            with batch.checkpoint() as no_torsion:
                batch.enable_elastic_torsion(0.001)
                strain, spin = batch.elastic_torsion_strains(), batch.axial_rolling()
                for invalid in (-0.1, math.nan, math.inf):
                    with self.subTest(rigidity=invalid), self.assertRaises(SimulationError):
                        batch.enable_elastic_torsion(invalid)
                with self.assertRaises(SimulationError):
                    batch.set_axial_rolling(((1.0, 2.0), (-1e308, 1e308)), ((0.0, 0.0), (0.0, 0.0)))
                self.assertEqual(batch.elastic_torsion_strains(), strain)
                self.assertEqual(batch.axial_rolling(), spin)
                with batch.checkpoint() as enabled:
                    batch.restore(no_torsion, active_worlds=[True, False])
                    batch.restore(no_rolling, active_worlds=[False, True])
                    with self.assertRaises(SimulationError):
                        batch.enable_elastic_torsion(0.001)
                    # Restore only the neighbor. The failed call must not have enabled world 0.
                    batch.restore(enabled, active_worlds=[False, True])
                    with self.assertRaises(SimulationError):
                        batch.elastic_torsion_strains()
                    self.assertEqual(batch.axial_rolling(), spin)

    def test_elastic_torsion_world_major_layout_empty_rows_and_cloth_rejection(self):
        with self.simulator.rod([(0.1 * node, 0, 0) for node in range(5)], [0.001] * 5, [],
                                RodMaterial(850, 0.002, 0.003), worlds=2) as batch:
            batch.enable_axial_rolling()
            batch.enable_elastic_torsion(0.001)
            batch.set_axial_rolling(((0.0, 0.25, -0.25, 0.50), (-0.25, 0.0, 1.0, 0.50)), ((0.0,) * 4,) * 2)
            self.assertEqual(batch.elastic_torsion_strains(), ((0.25, -0.50, 0.75), (0.25, 1.0, -0.50)))
        with self.simulator.rod([(0, 0, 0), (0.1, 0, 0)], [0.001, 0.001], [], RodMaterial(850, 0.002, 0.003),
                                worlds=2) as batch:
            batch.enable_axial_rolling()
            batch.enable_elastic_torsion(0.001)
            self.assertEqual(batch.elastic_torsion_strains(), ((), ()))
        with self.simulator.cloth([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)]) as batch:
            with self.assertRaises(SimulationError):
                batch.enable_elastic_torsion(0.001)
            with self.assertRaises(SimulationError):
                batch.elastic_torsion_strains()

    def test_elastic_torsion_midpoint_matches_straight_solution_and_preserves_energy(self):
        angles = ((-0.05, 0.05), (-0.05, 0.05))
        rates = ((0.2, -0.1), (0.2, -0.1))
        dt = 0.004
        config = StepConfig(dt=dt, substeps=1, gravity=(0, 0, 0), damping=0.0)
        edge_inertia = 0.5 * 0.0015 * 0.003**2
        stiffness = 0.0001 / 0.1

        def energy(angle, relative_rate):
            return 0.5 * stiffness * angle**2 + 0.25 * edge_inertia * relative_rate**2

        initial_angle = angles[0][1] - angles[0][0]
        initial_rate = rates[0][1] - rates[0][0]
        initial_energy = energy(initial_angle, initial_rate)
        with self.rod() as batch:
            batch.enable_axial_rolling()
            batch.enable_elastic_torsion(0.0001)
            batch.set_axial_rolling(angles, rates)
            with batch.checkpoint() as before:
                for midpoint in (False, True):
                    with self.subTest(midpoint=midpoint):
                        batch.restore(before)
                        if midpoint:
                            batch.set_elastic_torsion_midpoint()
                        expected = self.torsion_oscillator_step(initial_angle, initial_rate, dt, midpoint)
                        for iteration in range(12):
                            batch.step(config=config)
                            angle = batch.elastic_torsion_strains()[0][0]
                            left, right = batch.axial_rolling().angular_velocities_rad_s[0]
                            rate = right - left
                            if iteration == 0:
                                self.assertAlmostEqual(angle, expected[0], places=12)
                                self.assertAlmostEqual(rate, expected[1], places=10)
                            self.assertAlmostEqual(left + right, sum(rates[0]), places=10)
                            if midpoint:
                                self.assertAlmostEqual(energy(angle, rate) / initial_energy, 1.0, places=10)
                        if not midpoint:
                            self.assertLess(energy(angle, rate), initial_energy * 0.1)

    def test_elastic_torsion_midpoint_selected_restore_and_reset_keep_each_world_mode(self):
        dt = 0.004
        with self.rod() as batch:
            batch.enable_axial_rolling()
            batch.enable_elastic_torsion(0.0001)
            batch.set_elastic_torsion_midpoint()
            with batch.checkpoint() as midpoint:
                batch.set_elastic_torsion_midpoint(False)
                batch.restore(midpoint, active_worlds=[True, False])
            batch.reset()
            self.assertEqual(batch.elastic_torsion_strains(), ((0.0,), (0.0,)))
            batch.set_axial_rolling(((-0.05, 0.05), (-0.05, 0.05)), ((0, 0), (0, 0)))
            batch.step(config=StepConfig(dt=dt, substeps=1, gravity=(0, 0, 0), damping=0.0))
            for index, midpoint in enumerate((True, False)):
                expected_angle, expected_rate = self.torsion_oscillator_step(0.1, 0.0, dt, midpoint)
                left, right = batch.axial_rolling().angular_velocities_rad_s[index]
                self.assertAlmostEqual(batch.elastic_torsion_strains()[index][0], expected_angle, places=12)
                self.assertAlmostEqual(right - left, expected_rate, places=10)

    def test_elastic_torsion_midpoint_rejects_unsupported_worlds_atomically(self):
        with self.simulator.cloth([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)]) as cloth:
            with self.assertRaises(SimulationError):
                cloth.set_elastic_torsion_midpoint()
        dt = 0.004
        with self.rod() as batch:
            for enabled in (True, False):
                with self.assertRaises(SimulationError):
                    batch.set_elastic_torsion_midpoint(enabled)
            batch.enable_axial_rolling()
            with batch.checkpoint() as no_torsion:
                batch.enable_elastic_torsion(0.0001)
                with batch.checkpoint() as live:
                    batch.restore(no_torsion, active_worlds=[False, True])
                    with self.assertRaises(SimulationError):
                        batch.set_elastic_torsion_midpoint()
                    # An unsuccessful toggle must leave world 0 on backward Euler.
                    batch.restore(live, active_worlds=[False, True])
            batch.set_axial_rolling(((-0.05, 0.05), (-0.05, 0.05)), ((0, 0), (0, 0)))
            batch.step(config=StepConfig(dt=dt, substeps=1, gravity=(0, 0, 0), damping=0.0))
            expected_angle, _ = self.torsion_oscillator_step(0.1, 0.0, dt, False)
            for row in batch.elastic_torsion_strains():
                self.assertAlmostEqual(row[0], expected_angle, places=12)

    def test_elastic_torsion_midpoint_step_error_restores_only_the_failed_world(self):
        with self.rod() as batch:
            batch.enable_axial_rolling()
            batch.enable_elastic_torsion(0.0001)
            batch.set_elastic_torsion_midpoint()
            batch.set_axial_rolling(((0.0, 0.0), (0.1, 0.1)), ((1e308, 1e308), (0.25, 0.25)))
            spin = batch.axial_rolling()
            before = batch.observe()
            diagnostics = batch.diagnostics()
            with self.assertRaises(SimulationError):
                batch.step(config=StepConfig(dt=2.0, substeps=1, gravity=(0, 0, 0), damping=0.0))
            self.assertEqual(batch.axial_rolling(), AxialRollingState((spin.angles_rad[0], (0.6, 0.6)),
                                                                      spin.angular_velocities_rad_s))
            self.assertEqual(batch.elastic_torsion_strains(), ((0.0,), (0.0,)))
            self.assertEqual(batch.observe().positions[0], before.positions[0])
            self.assertEqual(batch.observe().velocities[0], before.velocities[0])
            self.assertEqual(batch.diagnostics()[0], diagnostics[0])

    def test_passive_hinge_batch_preserves_independent_states(self):
        free = HingeParameters(2.0, 0.0, 0.0, 0.0, -10.0, 10.0)
        limited = HingeParameters(1.0, 0.0, 0.0, 0.0, 0.0, 0.125)
        states = (HingeState(0.0, 1.0), HingeState(0.0, 1.0))
        updated = self.simulator.advance_hinges([free, limited], states, [4.0, 0.0], 0.25)
        self.assertEqual(updated, (HingeState(0.375, 1.5), HingeState(0.125, 0.0)))
        self.assertEqual(states, (HingeState(0.0, 1.0), HingeState(0.0, 1.0)))
        self.assertEqual(self.simulator.advance_hinges([], [], [], 0.25), ())
        with self.assertRaises(ValueError):
            self.simulator.advance_hinges([free, limited], states, [4.0], 0.25)
        with self.assertRaisesRegex(SimulationError, "hinge 1"):
            self.simulator.advance_hinges([free, limited], states, [4.0, math.inf], 0.25)

    def test_coupled_batch_rejection_and_input_errors_preserve_committed_state(self):
        plate = self.simulator.triangle_mesh([(-0.5, -0.5, 0), (0.5, -0.5, 0), (0, 0.5, 0)], [(0, 1, 2)])
        surface = plate.collider((0.15, 0, 0))
        parameters = HingeParameters(0.015, 0.5, 0.05, 0.0, -0.3, 0.3)
        hinge = MeshHinge(0, (0, 0, 0), (0, 1, 0), 0.0, parameters)
        rest = [(0.10, 0, 0.003), (0.15, 0, 0.003), (0.20, 0, 0.003)]
        config = StepConfig(dt=0.003, substeps=1, iterations=8)
        angles = (HingeState(0.0),)
        with self.simulator.rod(rest, [0.03] * 3, [0], RodMaterial(200.0, 0.001, 0.003),
                                worlds=2, threads=2) as batch:
            batch.step(config=config, world_meshes=[[surface], []])
            before = batch.observe()
            old_diagnostics = batch.diagnostics()
            old_reactions = batch.rod_mesh_reactions()
            self.assertLess(old_reactions[0][0].force_n[2], 0.0)

            first, second = batch.step_coupled_hinges(
                config=config, anchors=[[(0.10, 0, 0.002)], [rest[0]]],
                world_meshes=[[surface], []], world_hinges=[[hinge], []], states=[angles, []],
                torques=[[0.0], []], options=CouplingOptions(max_trials=1, tolerance_rad=1e-8),
            )
            self.assertFalse(first.accepted)
            self.assertFalse(first.converged)
            self.assertGreater(first.residual_rad, 1e-8)
            self.assertEqual(first.states, angles)
            self.assertNotEqual(first.contact_torques_nm, (0.0,))
            self.assertTrue(second.accepted and second.converged)
            self.assertEqual(second.states, ())
            self.assertEqual(second.residual_rad, 0)
            staged = batch.observe()
            self.assertEqual(staged.positions[0], before.positions[0])
            self.assertEqual(staged.velocities[0], before.velocities[0])
            self.assertLess(staged.positions[1][2][2], before.positions[1][2][2])
            self.assertEqual(batch.diagnostics()[0], old_diagnostics[0])
            self.assertEqual(batch.rod_mesh_reactions()[0], old_reactions[0])

            with self.assertRaisesRegex(SimulationError, "world 1"):
                batch.step_coupled_hinges(
                    config=config, anchors=[[(0.10, 0.01, 0.003)], [rest[0]]],
                    world_meshes=[[surface], [surface]], world_hinges=[[], [hinge]], states=[[], angles],
                    torques=[[], [math.inf]],
                )
            self.assertEqual(batch.observe().positions, staged.positions)
            self.assertEqual(batch.observe().velocities, staged.velocities)
            active, skipped = batch.step_coupled_hinges(
                config=config, anchors=[[rest[0]], [(0.10, 0.01, 0.003)]], world_meshes=[[surface], []],
                world_hinges=[[hinge], []], states=[angles, []], torques=[[0.0], []],
                options=CouplingOptions(max_trials=12, tolerance_rad=1e-4), active_worlds=[True, False],
            )
            self.assertTrue(active.accepted and active.converged and active.attempted)
            self.assertFalse(skipped.accepted or skipped.converged or skipped.attempted)
            self.assertEqual(skipped.states, ())
            self.assertEqual(batch.observe().positions[1], staged.positions[1])
            self.assertEqual(batch.observe().velocities[1], staged.velocities[1])
            batch.step(config=config, world_meshes=[[surface], []])
            self.assertEqual(batch.observe().positions[0][0], rest[0])

    def test_selective_checkpoint_keeps_neighbor_world_and_restores_pin_targets(self):
        with self.rod() as batch, batch.checkpoint() as checkpoint:
            original = batch.observe()
            before_diagnostics = batch.diagnostics()
            batch.step(anchors=[[(0.04, 0, 0.30)], [(-0.04, 0, 0.30)]])
            moved = batch.observe()
            moved_diagnostics = batch.diagnostics()
            batch.restore(checkpoint, active_worlds=[True, False])
            self.assertEqual(batch.observe().positions, (original.positions[0], moved.positions[1]))
            self.assertEqual(batch.observe().velocities, (original.velocities[0], moved.velocities[1]))
            self.assertEqual(batch.diagnostics(), (before_diagnostics[0], moved_diagnostics[1]))
            batch.step()
            self.assertEqual(tuple(row[0][0] for row in batch.observe().positions), (0.0, -0.04))

    def test_coupled_block_matches_single_steps_and_checkpoint_replay(self):
        mesh = self.simulator.triangle_mesh([(-0.5, -0.5, 0), (0.5, -0.5, 0), (0, 0.5, 0)], [(0, 1, 2)])
        surface, distant = mesh.collider((0.15, 0, 0), friction=0.3), mesh.collider((2.0, 0, 0))
        parameters = HingeParameters(0.015, 0.5, 0.05, 0.0, -0.3, 0.3)
        attachments = (MeshHinge(0, (0, 0, 0), (0, 1, 0), 0.0, parameters),
                       MeshHinge(1, (2, 0, 0), (0, 1, 0), 0.0, parameters))
        rest = [(0.10, 0, 0.003), (0.15, 0, 0.003), (0.20, 0, 0.003)]
        initial = ((HingeState(0.0), HingeState(0.04, -0.03)), ())
        inputs = dict(config=StepConfig(dt=0.003, substeps=1, iterations=8),
                      world_meshes=((surface, distant), ()), world_hinges=(attachments, ()),
                      torques=((0.01, -0.012), ()), anchors=(((0.10, 0.001, 0.003),), (rest[0],)),
                      colliders=(Collider.plane((0, 0, 1), offset=-1.0),),
                      options=CouplingOptions(max_trials=24, tolerance_rad=1e-6))
        steps = 8
        with self.simulator.rod(rest, [0.03] * 3, [0], RodMaterial(200.0, 0.001, 0.003),
                                worlds=2, threads=2) as batch:
            batch.enable_axial_rolling()
            batch.set_axial_rolling(((0.0, 0.0), (0.0, 0.0)), ((0.1, 0.1), (-0.2, -0.2)))
            with batch.checkpoint() as before:
                first, second = block = batch.step_coupled_hinge_block(**inputs, states=initial, steps=steps)
                expected = batch.observe()
                expected_diagnostics = batch.diagnostics()
                expected_reactions = batch.rod_mesh_reactions()
                expected_spin = batch.axial_rolling()
                batch.restore(before)
                self.assertEqual(batch.step_coupled_hinge_block(**inputs, states=initial, steps=steps), block)
                self.assertEqual(batch.axial_rolling(), expected_spin)
                batch.restore(before)
                states = initial
                samples = []
                for _ in range(steps):
                    results = batch.step_coupled_hinges(**inputs, states=states)
                    self.assertTrue(all(row.accepted for row in results))
                    samples.append(results)
                    states = tuple(row.states for row in results)
                self.assertIsInstance(first, CoupledHingeBlockResult)
                self.assertEqual((first.steps_completed, second.steps_completed), (steps, steps))
                self.assertEqual((first.last_result, second.last_result), results)
                expected_trials = tuple(sum(sample[world].trials for sample in samples) for world in range(batch.worlds))
                self.assertEqual((first.total_trials, second.total_trials), expected_trials)
                for index, torque in enumerate(first.mean_contact_torques_nm):
                    self.assertAlmostEqual(torque, sum(row[0].contact_torques_nm[index] for row in samples) / steps,
                                           places=13)
                self.assertGreater(abs(first.mean_contact_torques_nm[0]), 0.0)
                self.assertEqual(second.mean_contact_torques_nm, ())
                self.assertEqual(batch.observe().positions, expected.positions)
                self.assertEqual(batch.observe().velocities, expected.velocities)
                self.assertEqual(batch.diagnostics(), expected_diagnostics)
                self.assertEqual(batch.rod_mesh_reactions(), expected_reactions)
                self.assertEqual(batch.axial_rolling(), expected_spin)

    def test_coupled_block_preserves_committed_prefix_after_rejection_and_can_skip(self):
        mesh = self.simulator.triangle_mesh([(-0.5, -0.5, 0), (0.5, -0.5, 0), (0, 0.5, 0)], [(0, 1, 2)])
        surface = mesh.collider((0.15, 0, 0))
        hinge = MeshHinge(0, (0, 0, 0), (0, 1, 0), 0.0, HingeParameters(0.015, 0.5, 0.05, 0.0, -0.3, 0.3))
        rest = [(0.10, 0, 0.00315), (0.15, 0, 0.00315), (0.20, 0, 0.00315)]
        states = ((HingeState(0.0),), ())
        inputs = dict(config=StepConfig(dt=0.003, substeps=1, iterations=8), world_meshes=((surface,), ()),
                      world_hinges=((hinge,), ()), torques=((0.0,), ()),
                      options=CouplingOptions(max_trials=1, tolerance_rad=1e-8))
        with self.simulator.rod(rest, [0.03] * 3, [], RodMaterial(200.0, 0.001, 0.003),
                                worlds=2, threads=2) as batch, batch.checkpoint() as before:
            prefix, neighbor = batch.step_coupled_hinge_block(**inputs, states=states, steps=4)
            self.assertEqual((prefix.steps_completed, neighbor.steps_completed), (1, 4))
            self.assertEqual((prefix.total_trials, neighbor.total_trials), (2, 4))
            self.assertFalse(prefix.last_result.accepted)
            self.assertGreater(prefix.last_result.residual_rad, 1e-8)
            self.assertGreater(abs(prefix.last_result.contact_torques_nm[0]), 0.0)
            self.assertEqual(prefix.mean_contact_torques_nm, (0.0,))
            expected = batch.observe()
            diagnostics = batch.diagnostics()
            reactions = batch.rod_mesh_reactions()
            self.assertLess(expected.positions[0][0][2], rest[0][2])
            self.assertLess(expected.positions[1][0][2], expected.positions[0][0][2])

            batch.restore(before)
            first = batch.step_coupled_hinges(**inputs, states=states)
            self.assertTrue(first[0].accepted)
            next_states = tuple(row.states for row in first)
            second = batch.step_coupled_hinges(**inputs, states=next_states)
            self.assertEqual(second[0], prefix.last_result)
            self.assertEqual(second[0].states, first[0].states)
            for _ in range(2):
                batch.step_coupled_hinges(**inputs, states=next_states, active_worlds=[False, True])
            self.assertEqual(batch.observe().positions, expected.positions)
            self.assertEqual(batch.observe().velocities, expected.velocities)
            self.assertEqual(batch.diagnostics(), diagnostics)
            self.assertEqual(batch.rod_mesh_reactions(), reactions)

            skipped, advancing = batch.step_coupled_hinge_block(**inputs, states=next_states, steps=2,
                                                                active_worlds=[False, True])
            self.assertFalse(skipped.last_result.attempted)
            self.assertEqual((skipped.steps_completed, skipped.total_trials), (0, 0))
            self.assertIsNone(skipped.mean_contact_torques_nm)
            self.assertEqual(skipped.last_result.states, next_states[0])
            self.assertEqual(advancing.steps_completed, 2)
            self.assertEqual(batch.observe().positions[0], expected.positions[0])
            self.assertEqual(batch.diagnostics()[0], diagnostics[0])

            rejected, _ = batch.step_coupled_hinge_block(**inputs, states=next_states, steps=2,
                                                         active_worlds=[True, False])
            self.assertTrue(rejected.last_result.attempted)
            self.assertFalse(rejected.last_result.accepted)
            self.assertEqual((rejected.steps_completed, rejected.total_trials), (0, 1))
            self.assertIsNone(rejected.mean_contact_torques_nm)
            self.assertEqual(batch.observe().positions[0], expected.positions[0])

    def test_coupled_block_invalid_input_and_late_solver_error_roll_back_batch(self):
        inputs = dict(config=StepConfig(dt=1.0, substeps=1, gravity=(0, 0, 0), damping=0.0),
                      world_meshes=((), ()), world_hinges=((), ()), states=((), ()), torques=((), ()))
        with self.rod() as batch:
            batch.enable_axial_rolling()
            initial_angles = ((0.0, 0.0), (0.01, 0.02))
            rates = ((4e307, 0.0), (0.5, -0.5))
            batch.set_axial_rolling(initial_angles, rates)
            spin = batch.axial_rolling()
            old_state = batch.observe()
            old_diagnostics = batch.diagnostics()
            with self.assertRaises(ValueError):
                batch.step_coupled_hinge_block(**inputs, steps=0)
            with self.assertRaises(ValueError):
                batch.step_coupled_hinge_block(**inputs, steps=1, active_worlds=[True])
            with self.assertRaises(ValueError):
                batch.step_coupled_hinge_block(**{**inputs, "torques": ((0.1,), ())}, steps=2)
            with self.assertRaises(SimulationError):
                batch.step_coupled_hinge_block(**{**inputs, "config": StepConfig(substeps=2)}, steps=2)

            anchors = [[(0.0, 0.01, 0.30)], [(0.0, -0.01, 0.30)]]
            with batch.checkpoint() as before:
                self.assertEqual(tuple(row.steps_completed for row in
                                       batch.step_coupled_hinge_block(**inputs, steps=4, anchors=anchors)), (4, 4))
                batch.restore(before)
            with self.assertRaisesRegex(SimulationError, "world 0"):
                batch.step_coupled_hinge_block(**inputs, steps=6, anchors=anchors)
            self.assertEqual(batch.axial_rolling(), spin)
            self.assertEqual(batch.observe().positions, old_state.positions)
            self.assertEqual(batch.observe().velocities, old_state.velocities)
            self.assertEqual(batch.diagnostics(), old_diagnostics)

    def _hinge_prediction_fixture(self):
        mesh = self.simulator.triangle_mesh([(-0.5, -0.5, 0), (0.5, -0.5, 0), (0, 0.5, 0)], [(0, 1, 2)])
        surface = mesh.collider((0.15, 0, 0), friction=0.3)
        hinge = MeshHinge(0, (0, 0, 0), (0, 1, 0), 0.0, HingeParameters(0.015, 0.5, 0.05, 0.0, -0.3, 0.3))
        rest = [(0.10, 0, 0.003), (0.15, 0, 0.003), (0.20, 0, 0.003)]
        batch = self.simulator.rod(rest, [0.03] * 3, [], RodMaterial(200.0, 0.001, 0.003), worlds=2, threads=2)
        scene = dict(config=StepConfig(dt=0.003, substeps=1, iterations=8), world_meshes=((surface,), ()),
                     world_hinges=((hinge,), ()), states=((HingeState(0.0),), ()), torques=((0.0,), ()),
                     options=CouplingOptions(max_trials=24, tolerance_rad=5e-6))
        return batch, scene

    def test_coupled_prediction_cold_first_step_and_failed_forecast_fallback(self):
        batch, scene = self._hinge_prediction_fixture()
        with batch, batch.checkpoint() as before:
            cold = batch.step_coupled_hinge_block(**scene, steps=1)
            cold_state = batch.observe()
            cold_diagnostics = batch.diagnostics()
            cold_reactions = batch.rod_mesh_reactions()
            self.assertTrue(cold[0].last_result.accepted)
            for seed in (None, ()):
                batch.restore(before)
                warm = batch.step_coupled_hinge_block(**scene, steps=1, predict_contact=True,
                                                     previous_contact_torques_nm=seed)
                self.assertEqual(warm, tuple(replace(row, max_accepted_residual_rad=row.last_result.residual_rad)
                                             for row in cold))
                self.assertEqual(batch.observe().positions, cold_state.positions)
                self.assertEqual(batch.observe().velocities, cold_state.velocities)

            batch.restore(before)
            warm, free = batch.step_coupled_hinge_block(**scene, steps=1, predict_contact=True,
                                                       previous_contact_torques_nm=((3.0,), ()))
            self.assertEqual((warm.predictions_attempted, warm.predictions_accepted), (1, 0))
            self.assertEqual(warm.last_result, replace(cold[0].last_result, trials=cold[0].last_result.trials + 1))
            self.assertEqual(warm.total_trials, cold[0].total_trials + 1)
            self.assertEqual(warm.mean_contact_torques_nm, cold[0].mean_contact_torques_nm)
            self.assertEqual(free, replace(cold[1], max_accepted_residual_rad=0.0))
            self.assertEqual(batch.observe().positions, cold_state.positions)
            self.assertEqual(batch.observe().velocities, cold_state.velocities)
            self.assertEqual(batch.diagnostics(), cold_diagnostics)
            self.assertEqual(batch.rod_mesh_reactions(), cold_reactions)

            # A prediction still needs to meet the tolerance when the cold solve is permissive.
            batch.restore(before)
            permissive = {**scene, "options": CouplingOptions(max_trials=1, tolerance_rad=1e-12,
                                                               require_convergence=False)}
            warm, _ = batch.step_coupled_hinge_block(**permissive, steps=1, predict_contact=True,
                                                   previous_contact_torques_nm=((3.0,), ()))
            self.assertTrue(warm.last_result.accepted)
            self.assertFalse(warm.last_result.converged)
            self.assertEqual((warm.total_trials, warm.predictions_attempted, warm.predictions_accepted), (2, 1, 0))

            batch.restore(before)
            strict = {**permissive, "options": replace(permissive["options"], require_convergence=True)}
            failed, free = batch.step_coupled_hinge_block(**strict, steps=4, predict_contact=True,
                                                         previous_contact_torques_nm=((3.0,), ()))
            self.assertFalse(failed.last_result.accepted)
            self.assertEqual((failed.steps_completed, failed.total_trials, failed.predictions_attempted), (0, 2, 1))
            self.assertIsNone(failed.max_accepted_residual_rad)
            self.assertIsNone(failed.mean_contact_torques_nm)
            self.assertEqual(free.steps_completed, 4)

    def test_coupled_prediction_seed_replay_and_trajectory_tolerance(self):
        batch, scene = self._hinge_prediction_fixture()
        with batch, batch.checkpoint() as initial:
            cold = batch.step_coupled_hinge_block(**scene, steps=32)
            cold_positions = batch.observe().positions
            self.assertEqual(cold[0].steps_completed, 32)
            batch.restore(initial)
            warm = batch.step_coupled_hinge_block(**scene, steps=32, predict_contact=True)
            warm_state = batch.observe()
            world = warm[0]
            self.assertEqual(world.steps_completed, 32)
            self.assertGreater(world.predictions_accepted, 0)
            self.assertLessEqual(world.predictions_attempted, world.steps_completed - 1)
            self.assertLessEqual(world.max_accepted_residual_rad, scene["options"].tolerance_rad)
            self.assertLessEqual(world.total_trials, world.steps_completed * (scene["options"].max_trials + 1))
            self.assertAlmostEqual(world.last_result.states[0].angle_rad, cold[0].last_result.states[0].angle_rad,
                                   delta=0.0003)
            self.assertLess(max(math.dist(a, b) for a, b in zip(warm_state.positions[0], cold_positions[0])), 0.001)

            batch.restore(initial)
            prefix = batch.step_coupled_hinge_block(**scene, steps=9, predict_contact=True)
            self.assertTrue(all(row.last_result.accepted for row in prefix))
            seeded_scene = {**scene, "states": tuple(row.last_result.states for row in prefix),
                            "previous_contact_torques_nm": tuple(row.last_result.contact_torques_nm for row in prefix)}
            with batch.checkpoint() as midpoint:
                suffix = batch.step_coupled_hinge_block(**seeded_scene, steps=23, predict_contact=True)
                self.assertEqual(suffix[0].steps_completed, 23)
                self.assertEqual(suffix[0].last_result, world.last_result)
                self.assertEqual(prefix[0].total_trials + suffix[0].total_trials, world.total_trials)
                self.assertEqual(prefix[0].predictions_attempted + suffix[0].predictions_attempted,
                                 world.predictions_attempted)
                self.assertEqual(batch.observe().positions, warm_state.positions)
                self.assertEqual(batch.observe().velocities, warm_state.velocities)
                batch.restore(midpoint)
                self.assertEqual(batch.step_coupled_hinge_block(**seeded_scene, steps=23, predict_contact=True), suffix)

    def test_coupled_prediction_validates_seeds_and_keeps_inactive_world(self):
        batch, scene = self._hinge_prediction_fixture()
        with batch:
            before = batch.observe()
            diagnostics = batch.diagnostics()
            bad_rows = [((0.1,),), ((0.1, 0.2), ()), ((0.1,), (0.2,))]
            for seed in bad_rows:
                with self.subTest(seed=seed), self.assertRaisesRegex(ValueError, "previous_contact_torques_nm"):
                    batch.step_coupled_hinge_block(**scene, steps=3, predict_contact=True,
                                                  previous_contact_torques_nm=seed, active_worlds=[False, True])
            with self.assertRaisesRegex(ValueError, "predict_contact=True"):
                batch.step_coupled_hinge_block(**scene, steps=3, previous_contact_torques_nm=((0.1,), ()))
            with self.assertRaises(SimulationError):
                batch.step_coupled_hinge_block(**scene, steps=3, predict_contact=True,
                                              previous_contact_torques_nm=((math.nan,), ()), active_worlds=[False, True])
            self.assertEqual(batch.observe().positions, before.positions)
            self.assertEqual(batch.observe().velocities, before.velocities)
            self.assertEqual(batch.diagnostics(), diagnostics)

            skipped, free = batch.step_coupled_hinge_block(**scene, steps=3, predict_contact=True,
                                                         previous_contact_torques_nm=((0.1,), ()),
                                                         active_worlds=[False, True])
            self.assertEqual(skipped.last_result.states, scene["states"][0])
            self.assertFalse(skipped.last_result.attempted)
            self.assertEqual((skipped.predictions_attempted, skipped.predictions_accepted), (0, 0))
            self.assertIsNone(skipped.max_accepted_residual_rad)
            self.assertEqual(free.steps_completed, 3)
            self.assertEqual(batch.observe().positions[0], before.positions[0])
            self.assertEqual(batch.diagnostics()[0], diagnostics[0])

    def test_coupled_prediction_late_numeric_error_rolls_back_batch(self):
        config = StepConfig(dt=1.0, substeps=1, gravity=(0, 0, 0), damping=0.0)
        empty = ((), ())
        with self.rod() as batch:
            batch.enable_axial_rolling()
            batch.set_axial_rolling(((0.0, 0.0), (0.01, 0.02)), ((4e307, 0.0), (0.5, -0.5)))
            spin = batch.axial_rolling()
            observed = batch.observe()
            diagnostics = batch.diagnostics()
            with self.assertRaisesRegex(SimulationError, "world 0"):
                batch.step_coupled_hinge_block(config, empty, empty, empty, empty, steps=6,
                                               anchors=[[(0.0, 0.01, 0.30)], [(0.0, -0.01, 0.30)]],
                                               predict_contact=True)
            self.assertEqual(batch.axial_rolling(), spin)
            self.assertEqual(batch.observe().positions, observed.positions)
            self.assertEqual(batch.observe().velocities, observed.velocities)
            self.assertEqual(batch.diagnostics(), diagnostics)

    def test_adaptive_interval_discards_partial_steps_without_rewinding_neighbors(self):
        plate = self.simulator.triangle_mesh([(-0.5, -0.5, 0), (0.5, -0.5, 0), (0, 0.5, 0)], [(0, 1, 2)])
        surface = plate.collider((0.15, 0, 0))
        distant = plate.collider((2.0, 0, 0))
        hinge = MeshHinge(0, (0, 0, 0), (0, 1, 0), 0.0, HingeParameters(0.015, 0.5, 0.05, 0.0, -0.3, 0.3))
        config = StepConfig(dt=0.003, substeps=1, iterations=8)
        rest = [(0.10, 0, 0.003), (0.15, 0, 0.003), (0.20, 0, 0.003)]
        states = ((HingeState(0.0),), ())
        calls = []

        def prepare(world, start, end, hinge_states):
            calls.append((world, round(start, 5), round(end, 5)))
            if world == 1:
                return CoupledSubstepInput()
            mesh = distant if end < 2.002 else surface
            return CoupledSubstepInput(meshes=(mesh,), hinges=(hinge,), torques=(0.0,))

        with self.simulator.rod(rest, [0.03] * 3, [], RodMaterial(200.0, 0.001, 0.003),
                                worlds=2, threads=2) as batch:
            batch.step(config=config, world_meshes=[[surface], []])
            before = batch.observe()
            previous_diagnostics = batch.diagnostics()
            previous_reactions = batch.rod_mesh_reactions()
            first, second = batch.advance_coupled_interval(
                config=config, states=states, prepare=prepare, start_times_s=[2.0, 5.0],
                options=CouplingOptions(max_trials=1, tolerance_rad=1e-10), max_halvings=1,
            )
            self.assertEqual(calls, [(0, 2.0, 2.003), (1, 5.0, 5.003), (0, 2.0, 2.0015), (0, 2.0015, 2.003)])
            self.assertFalse(first.accepted)
            self.assertEqual(first.states, states[0])
            self.assertEqual((first.accepted_substeps, first.discarded_substeps, first.rejected_attempts), (0, 1, 2))
            self.assertTrue(second.accepted)
            self.assertEqual(second.accepted_substeps, 1)
            after = batch.observe()
            self.assertEqual(after.positions[0], before.positions[0])
            self.assertEqual(after.velocities[0], before.velocities[0])
            self.assertEqual(batch.diagnostics()[0], previous_diagnostics[0])
            self.assertEqual(batch.rod_mesh_reactions()[0], previous_reactions[0])
            self.assertLess(after.positions[1][0][2], before.positions[1][0][2])

            def fail_during_split(world, start, end, hinge_states):
                if world == 0 and end < 2.002:
                    raise ValueError("prescribed trajectory unavailable")
                return prepare(world, start, end, hinge_states)

            with self.assertRaisesRegex(ValueError, "trajectory unavailable"):
                batch.advance_coupled_interval(
                    config=config, states=states, prepare=fail_during_split, start_times_s=[2.0, 5.0],
                    options=CouplingOptions(max_trials=1, tolerance_rad=1e-10), max_halvings=1,
                )
            self.assertEqual(batch.observe().positions, after.positions)
            self.assertEqual(batch.observe().velocities, after.velocities)

    def test_independent_actions_and_resets(self):
        with self.rod() as batch:
            initial = batch.observe().positions
            reusable = batch.observe()
            self.assertEqual(reusable.shape, (2, 3, 3))
            self.assertEqual(batch.observe(reusable).velocities[0][0], (0.0, 0.0, 0.0))
            targets = [[(0.02, 0.0, 0.3)], [(-0.02, 0.0, 0.3)]]
            results = batch.step(anchors=targets)
            self.assertEqual(results, batch.diagnostics())
            self.assertEqual(len(results), 2)
            after = batch.observe(reusable).positions
            self.assertAlmostEqual(after[0][0][0], 0.02)
            self.assertAlmostEqual(after[1][0][0], -0.02)
            batch.reset(world=0)
            self.assertEqual(batch.observe(reusable).positions, (initial[0], after[1]))
            batch.reset()
            self.assertEqual(batch.observe(reusable).positions, initial)

    def test_reset_selected_matches_single_rod_resets(self):
        rest = [(0, 0, 0.3), (0.1, 0, 0.3), (0.2, 0, 0.3)]
        material = RodMaterial(848.23, 0.0019, 0.003)
        materials = (material, replace(material, axial_stiffness=600), replace(material, radius=0.004))
        config = StepConfig(dt=0.004, substeps=1, iterations=6, gravity=(0, 0, 0), damping=0)
        targets = [[(0.01, 0, 0.3)], [(-0.01, 0, 0.3)], [(0, 0.01, 0.3)]]

        class OneShotMask:
            used = False

            def __iter__(self):
                if self.used:
                    raise AssertionError("consumed reset mask more than once")
                self.used = True
                return iter((True, False, True))

        with self.simulator.rod(rest, [0.001] * 3, [0], materials, worlds=3, threads=2) as batch:
            batch.set_persistent_workers()
            batch.enable_axial_rolling(0.8)
            batch.enable_elastic_torsion(0.0001)
            batch.set_elastic_torsion_midpoint()
            batch.set_axial_rolling(((-0.05, 0.05),) * 3, ((0.2, -0.1),) * 3)
            batch.set_axial_torques_nm(((-1e-6, 2e-6),) * 3)
            batch.step(config=config, anchors=targets)

            def state():
                observed = batch.observe()
                return (batch.rod_materials(), observed.positions, observed.velocities,
                        batch.diagnostics(), batch.axial_rolling(), batch.axial_torques_nm(),
                        batch.elastic_torsion_strains(), batch.rod_forces())

            before = state()
            with batch.checkpoint() as checkpoint:
                batch.reset(world=0)
                batch.reset(world=2)
                expected = state()
                batch.step(config=config)
                expected_next = state()

                batch.restore(checkpoint)
                with self.assertRaisesRegex(ValueError, "one flag per world"):
                    batch.reset_selected(iter((True, False)))
                batch.reset_selected((False, False, False))
                self.assertEqual(state(), before)

                native = getattr(batch._library, "sbs_reset_selected", None)
                if native is None:
                    batch.reset_selected(OneShotMask())
                else:
                    with patch.object(batch._library, "sbs_reset_selected", wraps=native) as selected:
                        batch.reset_selected(OneShotMask())
                        selected.assert_called_once()
                        _, mask, count = selected.call_args.args
                        self.assertEqual((tuple(mask), count), ((1, 0, 1), 3))
                self.assertEqual(state(), expected)
                batch.step(config=config)
                self.assertEqual(state(), expected_next)
                batch.reset()
                reset_all = state()
                batch.restore(checkpoint)
                batch.reset_selected()
                self.assertEqual(state(), reset_all)

    def test_reset_selected_legacy_calls_and_preserves_cloth_contact(self):
        vertices = [(-0.2, -0.2, 0), (0.2, -0.2, 0), (0, 0.2, 0),
                    (-0.04, -0.04, 0.001), (0.04, -0.04, 0.001), (0, 0.04, 0.001)]
        triangles = [(0, 1, 2), (3, 4, 5)]
        material = ClothMaterial(collision_radius=0.002)
        materials = (material, replace(material, area_density=0.6), replace(material, collision_radius=0.003))
        config = StepConfig(dt=0.002, substeps=1, iterations=8, gravity=(0, 0, 0))
        with self.simulator.cloth(vertices, triangles, range(3), materials, worlds=3) as batch:
            batch.set_cloth_self_contact()
            self.assertTrue(all(row.active_contacts for row in batch.step(config=config)))
            before = batch.observe()
            previous_diagnostics = batch.diagnostics()

            library = batch._library
            calls = []

            class LegacyReset:
                def __getattr__(self, name):
                    if name == "sbs_reset_selected":
                        raise AttributeError(name)
                    return getattr(library, name)

                def sbs_reset(self, handle, world):
                    calls.append(world)
                    return library.sbs_reset(handle, world)

            with patch.object(batch, "_library", LegacyReset()):
                batch.reset_selected((False, False, False))
                self.assertEqual(calls, [])
                batch.reset_selected(iter((True, False, True)))
                self.assertEqual(calls, [0, 2])
                observed = batch.observe()
                self.assertEqual(observed.positions, (tuple(vertices), before.positions[1], tuple(vertices)))
                self.assertEqual(observed.velocities[1], before.velocities[1])
                self.assertEqual(batch.diagnostics()[1], previous_diagnostics[1])
                self.assertEqual(batch.cloth_materials(), materials)

                diagnostics = batch.step(config=config)
                self.assertGreater(diagnostics[0].active_contacts, 0)
                self.assertGreater(diagnostics[2].active_contacts, 0)
                batch.reset_selected(None)
                self.assertEqual(len(calls), 3)
                self.assertGreater(calls[-1], batch.worlds)
                self.assertEqual(batch.observe().positions, (tuple(vertices),) * 3)

    def test_cloth_plane_and_contact_diagnostics(self):
        vertices = [(-0.1, -0.1, 0.15), (0.1, -0.1, 0.15), (-0.1, 0.1, 0.15), (0.1, 0.1, 0.15)]
        floor = Collider.plane((0.0, 0.0, 1.0), friction=0.9)
        with self.simulator.cloth(vertices, [(0, 1, 2), (1, 3, 2)]) as batch:
            for _ in range(30):
                (result,) = batch.step(config=StepConfig(dt=0.01), colliders=[floor])
            self.assertGreater(result.active_contacts, 0)
            self.assertLess(result.max_penetration_m, 1e-12)
            self.assertIsNone(result.peak_tension_n)
            self.assertTrue(all(math.isfinite(z) and z >= 0.0 for _, _, z in batch.observe().positions[0]))

    def test_cloth_material_rows_match_independent_worlds(self):
        rest = [(0, 0, 0.025), (0.08, 0, 0.025), (0, 0.08, 0.025), (0.08, 0.08, 0.025)]
        triangles = [(0, 1, 2), (1, 3, 2)]
        nominal = ClothMaterial()
        materials = (
            nominal,
            replace(nominal, area_density=1.4, stretch_compliance=0.004, bend_compliance=30.0),
            replace(nominal, shear_compliance=0.006, collision_radius=0.007),
        )
        config = StepConfig(dt=0.01, substeps=2, iterations=6)
        floor = Collider.plane((0, 0, 1), friction=0.25)
        with ExitStack() as owned:
            batch = owned.enter_context(self.simulator.cloth(
                rest, triangles, [0], iter(materials), worlds=3, threads=2))
            singles = [
                owned.enter_context(self.simulator.cloth(rest, triangles, [0], material))
                for material in materials
            ]
            self.assertEqual(batch.cloth_materials(), materials)
            for step in range(12):
                target = [(0, 0.0003 * step, 0.025)]
                diagnostics = batch.step(config=config, colliders=[floor], anchors=[target] * 3)
                observed = batch.observe()
                for i, single in enumerate(singles):
                    (expected,) = single.step(config=config, colliders=[floor], anchors=[target])
                    self.assertEqual(diagnostics[i], expected)
                    self.assertEqual(observed.positions[i], single.observe().positions[0])
                    self.assertEqual(observed.velocities[i], single.observe().velocities[0])
            self.assertNotEqual(observed.positions[0], observed.positions[1])
            self.assertNotEqual(observed.positions[0], observed.positions[2])

    def test_cloth_material_reset_is_atomic_and_checkpointed(self):
        rest = [(0, 0, 0.025), (0.08, 0, 0.025), (0, 0.08, 0.025), (0.08, 0.08, 0.025)]
        triangles = [(0, 1, 2), (1, 3, 2)]
        original = ClothMaterial()
        second = replace(original, area_density=0.6, collision_radius=0.002)
        replacement = replace(original, area_density=0.9, stretch_compliance=0.001)
        # Positive and finite as a material field, but its area-lumped mass
        # underflows when reconstructing the selected cloth.
        unusable_mass = replace(original, area_density=math.nextafter(0.0, 1.0))
        invalid = replace(original, bend_compliance=math.nan)
        config = StepConfig(dt=0.02, substeps=2, iterations=6)
        targets = [[(0.01, 0.0, 0.035)], [(-0.01, 0.0, 0.035)]]

        def state(batch):
            observed = batch.observe()
            return tuple(zip(batch.cloth_materials(), observed.positions,
                             observed.velocities, batch.diagnostics()))

        with self.simulator.cloth(rest, triangles, [0], (original, second), worlds=2, threads=2) as batch:
            batch.set_persistent_workers()
            batch.step(config=config, anchors=targets)
            saved = state(batch)
            self.assertNotEqual(saved[0][1], tuple(rest))
            with batch.checkpoint() as checkpoint:
                for bad in (invalid, unusable_mass):
                    with self.assertRaises(SimulationError):
                        batch.reset_cloth_materials((replacement, bad))
                    self.assertEqual(state(batch), saved)

                batch.reset_cloth_materials((invalid, invalid), active_worlds=[False, False])
                self.assertEqual(state(batch), saved)
                batch.reset_cloth_materials((replacement, invalid), active_worlds=[True, False])
                with self.simulator.cloth(rest, triangles, [0], (replacement,)) as fresh:
                    self.assertEqual(state(batch), (state(fresh)[0], saved[1]))
                    fresh.step(config=config)
                    batch.step(config=config)
                    self.assertEqual(state(batch)[0], state(fresh)[0])

                neighbor = state(batch)[1]
                batch.restore(checkpoint, active_worlds=[True, False])
                self.assertEqual(state(batch), (saved[0], neighbor))
                batch.reset_cloth_materials(replacement)
                self.assertEqual(batch.cloth_materials(), (replacement, replacement))
                batch.reset(world=0)
                self.assertEqual(batch.cloth_materials(), (replacement, replacement))
                batch.restore(checkpoint)
                self.assertEqual(state(batch), saved)

    def test_cloth_material_layout_validation_and_legacy_symbol_fallback(self):
        points = [(0, 0, 0.025), (0.08, 0, 0.025), (0, 0.08, 0.025)]
        triangles = [(0, 1, 2)]
        material = ClothMaterial()
        with self.assertRaisesRegex(ValueError, "one row per world"):
            self.simulator.cloth(points, triangles, material=(material,), worlds=2)
        with self.assertRaisesRegex(TypeError, "ClothMaterial"):
            self.simulator.cloth(points, triangles, material=(material, None), worlds=2)
        with self.simulator.cloth(points, triangles, material=material, worlds=2) as batch:
            with self.assertRaisesRegex(ValueError, "one flag per world"):
                batch.reset_cloth_materials(material, active_worlds=[True])
            with self.assertRaisesRegex(ValueError, "one row per world"):
                batch.reset_cloth_materials((material,))
            self.assertEqual(batch.cloth_materials(), (material, material))
        with self.rod() as rod:
            with self.assertRaisesRegex(SimulationError, "cloth"):
                rod.cloth_materials()
            with self.assertRaisesRegex(SimulationError, "cloth"):
                rod.reset_cloth_materials(material)

        simulator = Simulator(self.simulator.library_path)
        library = simulator._library

        class LegacySymbols:
            def __getattr__(self, name):
                if name in ("sbs_cloth_create_materials", "sbs_cloth_reset_materials", "sbs_cloth_materials"):
                    raise AttributeError(name)
                return getattr(library, name)

        with patch.object(simulator, "_library", LegacySymbols()):
            with self.assertRaisesRegex(SimulationError, "per-world cloth materials"):
                simulator.cloth(points, triangles, material=(material,))
            with simulator.cloth(points, triangles, material=material) as batch:
                batch.step()
                batch.reset()
                with self.assertRaisesRegex(SimulationError, "cloth material resets"):
                    batch.reset_cloth_materials(material)
                with self.assertRaisesRegex(SimulationError, "querying cloth materials"):
                    batch.cloth_materials()

    def test_rod_material_rows_match_independent_worlds(self):
        rest = [(0, 0, 0.006), (0.08, 0, 0.006), (0.16, 0, 0.006)]
        masses = [0.001, 0.002, 0.001]
        materials = (RodMaterial(300, 0.001, 0.003), RodMaterial(900, 0.004, 0.002),
                     RodMaterial(100, 0.0007, 0.004))
        config = StepConfig(dt=0.01, substeps=2, iterations=6, gravity=(2, 0, -9.81))
        floor = Collider.plane((0, 0, 1), friction=0.25)
        with ExitStack() as owned:
            batch = owned.enter_context(self.simulator.rod(
                rest, masses, [0], iter(materials), worlds=3, threads=2))
            singles = [owned.enter_context(self.simulator.rod(rest, masses, [0], material))
                       for material in materials]
            self.assertEqual(batch.rod_materials(), materials)
            for step in range(12):
                target = [(0, 0.0003 * step, 0.006)]
                diagnostics = batch.step(config=config, colliders=[floor], anchors=[target] * 3)
                observed = batch.observe()
                tension, forces = batch.rod_forces()
                for index, single in enumerate(singles):
                    (expected,) = single.step(config=config, colliders=[floor], anchors=[target])
                    expected_observation = single.observe()
                    expected_tension, expected_forces = single.rod_forces()
                    self.assertEqual(diagnostics[index], expected)
                    self.assertEqual(observed.positions[index], expected_observation.positions[0])
                    self.assertEqual(observed.velocities[index], expected_observation.velocities[0])
                    self.assertEqual(tension[index], expected_tension[0])
                    self.assertEqual(forces[index], expected_forces[0])
            self.assertNotEqual(observed.positions[0], observed.positions[1])
            self.assertNotEqual(observed.positions[0], observed.positions[2])

    def test_rod_material_reset_preserves_solver_modes_and_world_state(self):
        rest = [(0, 0, 0.3), (0.1, 0, 0.3), (0.2, 0, 0.3)]
        masses = [0.001] * 3
        original = RodMaterial(848.23, 0.0019, 0.003)
        neighbor = replace(original, bending_stiffness=0.003)
        replacement = replace(original, axial_stiffness=610, radius=0.004)
        invalid = replace(original, bending_stiffness=math.nan)
        # This positive radius cannot produce representable angular inertia.
        unusable_inertia = replace(original, radius=math.nextafter(0.0, 1.0))
        config = StepConfig(dt=0.004, substeps=1, iterations=6, gravity=(0, 0, 0), damping=0.0)
        angles, rates, torques = (-0.05, 0.05), (0.2, -0.1), (-1e-6, 2e-6)

        def configure(batch):
            batch.enable_axial_rolling(0.8)
            batch.enable_elastic_torsion(0.0001)
            batch.set_elastic_torsion_midpoint()

        def command_spin(batch):
            batch.set_axial_rolling((angles,) * batch.worlds, (rates,) * batch.worlds)
            batch.set_axial_torques_nm((torques,) * batch.worlds)

        def state(batch):
            observed = batch.observe()
            rolling = batch.axial_rolling()
            tension, forces = batch.rod_forces()
            return tuple(zip(batch.rod_materials(), observed.positions, observed.velocities,
                             batch.diagnostics(), rolling.angles_rad, rolling.angular_velocities_rad_s,
                             batch.axial_torques_nm(), batch.elastic_torsion_strains(), tension, forces))

        with self.simulator.rod(rest, masses, [0], (original, neighbor), worlds=2, threads=2) as batch:
            batch.set_persistent_workers()
            configure(batch)
            command_spin(batch)
            batch.step(config=config, anchors=[[(0.01, 0, 0.3)], [(-0.01, 0, 0.3)]])
            before = state(batch)
            with batch.checkpoint() as checkpoint:
                for bad in (invalid, unusable_inertia):
                    with self.assertRaises(SimulationError):
                        batch.reset_rod_materials((replacement, bad), active_worlds=[True, True])
                    self.assertEqual(state(batch), before)
                batch.reset_rod_materials(invalid, active_worlds=[False, False])
                self.assertEqual(state(batch), before)

                batch.reset_rod_materials((replacement, invalid), active_worlds=[True, False])
                with self.simulator.rod(rest, masses, [0], (replacement,)) as fresh:
                    configure(fresh)
                    self.assertEqual(state(batch), (state(fresh)[0], before[1]))
                    command_spin(fresh)
                    command_spin(batch)
                    for _ in range(4):
                        batch.step(config=config)
                        fresh.step(config=config)
                        self.assertEqual(state(batch)[0], state(fresh)[0])
                    self.assertNotEqual(batch.elastic_torsion_strains()[0], (0.0,))

                new_neighbor = state(batch)[1]
                batch.restore(checkpoint, active_worlds=[True, False])
                self.assertEqual(state(batch), (before[0], new_neighbor))
                batch.reset_rod_materials(replacement)
                batch.reset(world=1)
                self.assertEqual(batch.rod_materials(), (replacement, replacement))
                batch.restore(checkpoint)
                self.assertEqual(state(batch), before)

    def test_rod_material_reset_preserves_position_level_mesh_friction(self):
        mesh = self.simulator.triangle_mesh([(-1, -1, 0), (1, -1, 0), (0, 1, 0)], [(0, 1, 2)])
        surface = mesh.collider(friction=0.5)
        rest = [(0, 0, 0.003), (0.1, 0, 0.003), (0.2, 0, 0.003)]
        material = RodMaterial(848.23, 0.0019, 0.003)
        config = StepConfig(dt=0.02, substeps=2, iterations=8, gravity=(3, 0, -9.81), damping=0.0)
        with self.simulator.rod(rest, [0.001] * 3, [], material, worlds=2) as batch:
            batch.set_rod_mesh_position_friction()
            batch.step(config=config, meshes=[surface])
            reactions = batch.rod_mesh_reactions()
            self.assertNotEqual(reactions[0][0].force_n, (0.0, 0.0, 0.0))
            batch.reset_rod_materials(replace(material, axial_stiffness=600), active_worlds=[True, False])
            reset_reactions = batch.rod_mesh_reactions()
            self.assertEqual(reset_reactions[0][0].force_n, (0.0, 0.0, 0.0))
            self.assertEqual(reset_reactions[0][0].torque_nm, (0.0, 0.0, 0.0))
            self.assertEqual(reset_reactions[1], reactions[1])
            for _ in range(40):
                batch.step(config=config, meshes=[surface])
            self.assertAlmostEqual(batch.observe().positions[0][0][0], 0.0, delta=1e-7)
            batch.reset()
            batch.set_rod_mesh_position_friction(False)
            for _ in range(40):
                batch.step(config=config, meshes=[surface])
            self.assertGreater(batch.observe().positions[0][0][0], 0.01)

    def test_rod_material_layout_validation_and_legacy_symbol_fallback(self):
        rest = [(0, 0, 0.025), (0.08, 0, 0.025), (0.16, 0, 0.025)]
        masses = [0.001] * 3
        material = RodMaterial(400, 0.002, 0.003)
        with self.assertRaisesRegex(ValueError, "one row per world"):
            self.simulator.rod(rest, masses, [], (material,), worlds=2)
        with self.assertRaisesRegex(TypeError, "RodMaterial"):
            self.simulator.rod(rest, masses, [], (material, None), worlds=2)
        with self.simulator.rod(rest, masses, [], material, worlds=2) as batch:
            with self.assertRaisesRegex(ValueError, "one flag per world"):
                batch.reset_rod_materials(material, active_worlds=[True])
            with self.assertRaisesRegex(ValueError, "one row per world"):
                batch.reset_rod_materials((material,))
            self.assertEqual(batch.rod_materials(), (material, material))
        with self.simulator.cloth([rest[0], rest[1], (0, 0.1, 0.025)], [(0, 1, 2)]) as cloth:
            with self.assertRaisesRegex(SimulationError, "rod"):
                cloth.rod_materials()
            with self.assertRaisesRegex(SimulationError, "rod"):
                cloth.reset_rod_materials(material)

        simulator = Simulator(self.simulator.library_path)
        library = simulator._library

        class LegacySymbols:
            def __getattr__(self, name):
                if name in ("sbs_rod_create_materials", "sbs_rod_reset_materials", "sbs_rod_materials"):
                    raise AttributeError(name)
                return getattr(library, name)

        with patch.object(simulator, "_library", LegacySymbols()):
            with self.assertRaisesRegex(SimulationError, "per-world rod materials"):
                simulator.rod(rest, masses, [], (material,))
            with simulator.rod(rest, masses, [], material) as batch:
                batch.step()
                batch.reset()
                with self.assertRaisesRegex(SimulationError, "rod material resets"):
                    batch.reset_rod_materials(material)
                with self.assertRaisesRegex(SimulationError, "querying rod materials"):
                    batch.rod_materials()

    def test_invalid_actions_and_closed_handle(self):
        batch = self.rod()
        with batch:
            with self.assertRaisesRegex(ValueError, "shape"):
                batch.step(anchors=[[(0.0, 0.0, 0.3)]])
            with self.assertRaises(SimulationError):
                batch.step(config=StepConfig(dt=-1))
            with self.assertRaises(IndexError):
                batch.reset(world=2)
            with self.assertRaises(TypeError):
                copy(batch)
            self.assertEqual(batch.observe().positions[0], batch.observe().positions[1])
        batch.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            batch.observe()

    def test_checkpoint_replays_branch_and_restores_contact_observations(self):
        mesh = self.simulator.triangle_mesh([(-1, -1, 0), (1, -1, 0), (0, 1, 0)], [(0, 1, 2)])
        config = StepConfig(dt=0.005, substeps=2, iterations=8)
        targets = [[(0.01, 0.0, 0.003)], [(-0.01, 0.0, 0.003)]]
        with self.simulator.rod(
            [(0, 0, 0.003), (0.1, 0, 0.003), (0.2, 0, 0.003)], [0.001] * 3,
            [0], RodMaterial(848.23, 0.0019, 0.003), worlds=2, threads=2,
        ) as batch:
            def state():
                observation = batch.observe()
                return (observation.positions, observation.velocities, batch.diagnostics(),
                        batch.rod_forces(), batch.rod_mesh_reactions())

            def rollout():
                for _ in range(3):
                    batch.step(config=config, meshes=[mesh.collider(friction=0.2)])
                return state()

            batch.step(config=config, anchors=targets, meshes=[mesh.collider(friction=0.2)])
            initial = state()
            self.assertGreater(initial[2][0].active_contacts, 0)
            with batch.checkpoint() as checkpoint:
                with self.assertRaises(TypeError):
                    copy(checkpoint)
                expected = rollout()
                batch.reset(world=1)
                batch.step(config=config, anchors=[[(0, 0, 0.3)], [(0, 0, 0.3)]])
                for _ in range(2):
                    batch.restore(checkpoint)
                    self.assertEqual(state(), initial)
                    self.assertEqual(rollout(), expected)
            checkpoint.close()
            with self.assertRaisesRegex(RuntimeError, "checkpoint is closed"):
                batch.restore(checkpoint)

    def test_checkpoint_cannot_restore_to_another_batch(self):
        with self.rod() as original, self.rod() as other:
            with original.checkpoint() as checkpoint:
                original.close()
                before = other.observe().positions
                with self.assertRaisesRegex(SimulationError, "different batch"):
                    other.restore(checkpoint)
                self.assertEqual(other.observe().positions, before)

    def test_optional_numpy_views_follow_reused_observation(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy is optional")
        with self.rod() as batch:
            observation = batch.observe()
            positions, velocities = observation.numpy()
            self.assertEqual(positions.shape, (2, 3, 3))
            self.assertEqual(positions.dtype, np.float64)
            self.assertTrue(np.all(velocities == 0))
            batch.step(anchors=[[(0.02, 0.0, 0.3)], [(-0.02, 0.0, 0.3)]])
            batch.observe(observation)
            np.testing.assert_allclose(positions[:, 0, 0], [0.02, -0.02])
        np.testing.assert_allclose(positions[:, 0, 0], [0.02, -0.02])

    def test_two_batches_serialize_writes_to_a_shared_observation(self):
        counter_lock = Lock()
        start = Barrier(2)
        active = 0
        max_active = 0
        library = self.simulator._library
        native_observe = library.sbs_observe

        def track_writers(*arguments):
            nonlocal active, max_active
            with counter_lock:
                active += 1
                max_active = max(max_active, active)
            try:
                sleep(0.002)
                return native_observe(*arguments)
            finally:
                with counter_lock:
                    active -= 1

        with self.rod() as first, self.rod() as second:
            snapshot = first.observe()

            def refresh(batch):
                start.wait(timeout=5)
                for _ in range(5):
                    batch.observe(snapshot)

            with patch.object(library, "sbs_observe", side_effect=track_writers):
                with ThreadPoolExecutor(max_workers=2) as pool:
                    futures = [pool.submit(refresh, batch) for batch in (first, second)]
                    for future in futures:
                        future.result(timeout=5)
            self.assertEqual(max_active, 1)

    def test_rod_force_field_layout_and_units(self):
        floor = Collider.plane((0, 0, 1), friction=0.4)
        vertices = [(0.0, 0.0, 0.03), (0.1, 0.0, 0.03), (0.2, 0.0, 0.03)]
        material = RodMaterial(848.23, 0.0019, 0.003)
        with self.simulator.rod(vertices, [0.005] * 3, [], material, worlds=2) as batch:
            for _ in range(20):
                batch.step(config=StepConfig(dt=0.01), colliders=[floor])
            tension, contact = batch.rod_forces()
            self.assertEqual(tension[0], tension[1])
            self.assertEqual(contact[0], contact[1])
            self.assertEqual(len(tension[0]), 2)
            self.assertEqual(len(contact[0]), 3)
            for fx, fy, fz in contact[0]:
                self.assertAlmostEqual(fx, 0.0)
                self.assertAlmostEqual(fy, 0.0)
                self.assertAlmostEqual(fz, 0.005 * 9.81, delta=1e-4)
            batch.reset(world=0)
            self.assertEqual(batch.rod_forces()[1][0], ((0.0, 0.0, 0.0),) * 3)

        with self.simulator.cloth(vertices[:2] + [(0, 0.1, 0.03)], [(0, 1, 2)]) as batch:
            with self.assertRaises(SimulationError):
                batch.rod_forces()

    def test_rod_self_contact_is_optional_and_persists_across_resets(self):
        positions = [(-0.06, 0, 0.1), (0.06, 0, 0.1), (0, -0.06, 0.1), (0, 0.06, 0.1)]
        material = RodMaterial(848.23, 0.0, 0.003)
        config = StepConfig(dt=0.001, substeps=1, iterations=12, gravity=(0, 0, 0), damping=0.0)
        with self.simulator.rod(positions, [0.001] * 4, [], material, worlds=2) as batch:
            self.assertEqual(batch.step(config=config)[0].active_contacts, 0)
            with self.assertRaisesRegex(SimulationError, "friction"):
                batch.set_rod_self_contact(-0.1)
            batch.set_rod_self_contact()
            batch.reset()
            diagnostics = batch.step(config=config)
            self.assertGreater(diagnostics[0].active_contacts, 0)
            self.assertEqual(diagnostics[0], diagnostics[1])
            self.assertEqual(batch.observe().positions[0], batch.observe().positions[1])
            batch.set_rod_self_contact(None)
            batch.reset()
            self.assertEqual(batch.step(config=config)[0].active_contacts, 0)

        with self.simulator.cloth(positions[:3], [(0, 1, 2)]) as batch:
            with self.assertRaisesRegex(SimulationError, "rod batches"):
                batch.set_rod_self_contact()

    def test_cloth_self_contact_can_be_restored_with_a_checkpoint(self):
        vertices = [(-0.2, -0.2, 0), (0.2, -0.2, 0), (0, 0.2, 0),
                    (-0.04, -0.04, 0.04), (0.04, -0.04, 0.04), (0, 0.04, 0.04)]
        config = StepConfig(dt=0.002, substeps=1, iterations=8, damping=0.0)
        material = ClothMaterial(collision_radius=0.002)
        with self.simulator.cloth(vertices, [(0, 1, 2), (3, 4, 5)], [0, 1, 2], material, worlds=2) as batch:
            def fall():
                for _ in range(80):
                    diag = batch.step(config=config)
                return batch.observe().positions, diag

            batch.set_cloth_self_contact()
            with batch.checkpoint() as checkpoint:
                batch.set_cloth_self_contact(False)
                without_contact, without_diag = fall()
                self.assertLess(max(point[2] for point in without_contact[0][3:]), 0.0)
                self.assertEqual(without_diag[0].active_contacts, 0)
                batch.restore(checkpoint)
                with_contact, with_diag = fall()
                self.assertEqual(with_contact[0], with_contact[1])
                self.assertEqual(with_diag[0], with_diag[1])
                self.assertGreaterEqual(min(point[2] for point in with_contact[0][3:]), 0.004 - 1e-8)
        with self.rod() as batch:
            with self.assertRaisesRegex(SimulationError, "cloth batches"):
                batch.set_cloth_self_contact()

    def test_cloth_self_friction_sticks_slides_and_replays(self):
        gap = 0.004
        vertices = [(-0.2, -0.2, 0), (0.2, -0.2, 0), (0, 0.2, 0),
                    (-0.02, -0.02, gap), (0.02, -0.02, gap), (0, 0.02, gap)]
        config = StepConfig(dt=0.002, substeps=1, iterations=4, damping=0.0)
        material = ClothMaterial(collision_radius=gap / 2)
        mass = 0.04 * 0.04 * 0.5 * material.area_density / 3
        accelerations = (2.0, 6.0)
        commands = [((0.0, 0.0, 0.0),) * 3 + ((mass * a, 0.0, 0.0),) * 3 for a in accelerations]
        with self.simulator.cloth(vertices, [(0, 1, 2), (3, 4, 5)], (0, 1, 2), material, worlds=2) as batch:
            for invalid in (-0.1, math.nan, math.inf):
                with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "finite and nonnegative"):
                    batch.set_cloth_self_contact(friction=invalid)
            if not hasattr(self.simulator._library, "sbs_set_cloth_self_contact_friction"):
                with self.assertRaisesRegex(SimulationError, "0.25"):
                    batch.set_cloth_self_contact(friction=0.4)
                batch.set_cloth_self_contact(friction=0.0)
                return

            def pull():
                batch.set_vertex_forces(commands)
                for _ in range(40):
                    report = batch.step(config=config)
                state = batch.observe()
                for points, diagnostics in zip(state.positions, report, strict=True):
                    self.assertEqual(points[:3], tuple(vertices[:3]))
                    self.assertGreater(diagnostics.active_contacts, 0)
                    self.assertGreaterEqual(min(p[2] for p in points[3:]), gap - 1e-10)
                return state.positions, state.velocities, report

            batch.set_cloth_self_contact(friction=0.4)
            with batch.checkpoint() as initial:
                solid = pull()
                for world, acceleration in enumerate(accelerations):
                    average_v = sum(v[0] for v in solid[1][world][3:]) / 3
                    self.assertAlmostEqual(average_v, 0.08 * max(0.0, acceleration - 0.4 * 9.81), delta=2e-7)
                batch.reset()
                batch.set_cloth_self_contact(friction=0.0)
                frictionless = pull()
                self.assertAlmostEqual(frictionless[1][0][3][0], 0.08 * accelerations[0], delta=2e-7)
                batch.restore(initial)
                self.assertEqual(pull(), solid)
                batch.reset_cloth_materials(material)
                self.assertEqual(pull(), solid)

        with self.rod() as batch:
            with self.assertRaisesRegex(SimulationError, "cloth batches"):
                batch.set_cloth_self_contact(friction=0.4)

    def test_contacting_cloth_patch_replays_after_selected_checkpoint_restore(self):
        side = 19
        vertices = [(-0.18, -0.18, 0.0), (0.18, -0.18, 0.0), (-0.18, 0.18, 0.0), (0.18, 0.18, 0.0)]
        vertices.extend((0.006 * (x - 9), 0.006 * (y - 9), 0.008) for y in range(side) for x in range(side))
        triangles = [(0, 1, 2), (2, 1, 3)]
        for y in range(side - 1):
            for x in range(side - 1):
                a = 4 + y * side + x
                b = a + side
                triangles.extend(((a, a + 1, b), (b, a + 1, b + 1)))
        material = ClothMaterial(collision_radius=0.002)
        config = StepConfig(dt=0.002, substeps=1, iterations=3, damping=0.0)
        with self.simulator.cloth(vertices, triangles, range(4), material, worlds=2, threads=2) as batch:
            batch.set_cloth_self_contact()

            def fall():
                for _ in range(18):
                    report = batch.step(config=config)
                state = batch.observe()
                return state.positions, state.velocities, report

            with batch.checkpoint() as initial:
                positions, velocities, report = fall()
                self.assertGreater(report[0].active_contacts, 0)
                self.assertGreaterEqual(min(point[2] for point in positions[0][4:]), 0.004 - 1e-8)
                batch.restore(initial, active_worlds=(True, False))
                restored = batch.observe()
                self.assertEqual(restored.positions[0], tuple(vertices))
                self.assertEqual(restored.positions[1], positions[1])
                self.assertEqual(restored.velocities[1], velocities[1])
                self.assertEqual(batch.diagnostics()[1], report[1])

                replay_positions, replay_velocities, replay_report = fall()
                self.assertEqual(replay_positions[0], positions[0])
                self.assertEqual(replay_velocities[0], velocities[0])
                self.assertEqual(replay_report[0], report[0])

    def test_cloth_weave_controls_direction_and_survives_state_replay(self):
        points = ((0, 0, 0), (0.1, 0, 0), (0, 0.05, 0), (0.1, 0.05, 0))
        along_x = tuple((x, y) for x, y, _ in points)
        along_y = tuple((y, x) for x, y, _ in points)
        material = ClothMaterial(stretch_compliance=1 / 240, shear_compliance=2 / 240)
        config = StepConfig(dt=0.001, substeps=4, iterations=8, gravity=(0, 0, 0), damping=30.0)
        zero, force = (0.0, 0.0, 0.0), (0.2, 0.0, 0.0)
        with self.simulator.cloth(points, ((0, 1, 3), (0, 3, 2)), (0, 2), material) as batch:
            if not hasattr(self.simulator._library, "sbs_set_cloth_weave"):
                with self.assertRaisesRegex(SimulationError, "0.26"):
                    batch.set_cloth_weave(along_x, weft_compliance_ratio=3.0)
                return
            for invalid in (along_x[:3], ((0.0,),) * 4, ((math.nan, 0.0),) * 4):
                with self.subTest(uv=invalid), self.assertRaisesRegex(ValueError, "one finite"):
                    batch.set_cloth_weave(invalid)
            for ratio in (0.0, -1.0, math.inf):
                with self.subTest(ratio=ratio), self.assertRaisesRegex(ValueError, "finite and positive"):
                    batch.set_cloth_weave(along_x, weft_compliance_ratio=ratio)

            def pull():
                batch.set_vertex_forces(((zero, force, zero, force),))
                for _ in range(1000):
                    batch.step(config=config)
                result = batch.observe()
                self.assertLess(max(math.hypot(*v) for v in result.velocities[0]), 1e-5)
                return result.positions, result.velocities

            with batch.checkpoint() as bare:
                original = pull()
                batch.restore(bare)
                batch.set_cloth_weave(along_x, weft_compliance_ratio=3.0)
                with batch.checkpoint() as warp:
                    axial = pull()
                    batch.set_cloth_weave(along_y, weft_compliance_ratio=3.0)
                    state = batch.observe()
                    self.assertEqual((state.positions, state.velocities), axial)
                    batch.reset()
                    cross = pull()
                    self.assertGreater(cross[0][0][3][0] - 0.1, 2.4 * (axial[0][0][3][0] - 0.1))
                    batch.reset_cloth_materials(material)
                    self.assertEqual(pull(), cross)
                    batch.restore(warp)
                    self.assertEqual(pull(), axial)
                batch.set_cloth_weave()
                batch.reset()
                self.assertEqual(pull(), original)

    def test_cloth_membrane_scales_compose_with_weave_and_replay(self):
        points = tuple((i * 0.1, y, 0.0) for i in range(3) for y in (0.0, 0.10))
        faces = ((0, 2, 3), (0, 3, 1), (2, 4, 5), (2, 5, 3))
        material = ClothMaterial(stretch_compliance=1 / 240, shear_compliance=2 / 240)
        config = StepConfig(dt=0.001, substeps=4, iterations=8, gravity=(0, 0, 0), damping=30.0)
        with self.simulator.cloth(points, faces, (0, 1), material) as batch:
            if not hasattr(self.simulator._library, "sbs_set_cloth_membrane_scales"):
                with self.assertRaisesRegex(SimulationError, "0.27"):
                    batch.set_cloth_membrane_scales(((1.0, 1.0),) * len(faces))
                return
            for invalid in ((), ((0.0, 1.0),), ((1.0,),), ((1.0, math.nan),), ((math.inf, 1),)):
                with self.subTest(scales=invalid), self.assertRaisesRegex(ValueError, "finite positive"):
                    batch.set_cloth_membrane_scales(invalid)
            with self.assertRaisesRegex(SimulationError, "triangle|face"):
                batch.set_cloth_membrane_scales(((1.0, 1.0),))
            batch.set_cloth_weave([(y, x) for x, y, _ in points], weft_compliance_ratio=2)

            def pull():
                forces = ((0.0, 0.0, 0.0),) * 4 + ((0.25, 0.0, 0.0),) * 2
                batch.set_vertex_forces((forces,))
                for _ in range(1000):
                    batch.step(config=config)
                result = batch.observe()
                self.assertLess(max(math.hypot(*v) for v in result.velocities[0]), 1e-5)
                return result.positions, result.velocities

            with batch.checkpoint() as uniform_start:
                uniform = pull()
                batch.restore(uniform_start)
                batch.set_cloth_membrane_scales(((1.0, 1.0),) * 2 + ((3.0, 2.0),) * 2)
                with batch.checkpoint() as material_start:
                    layered = pull()
                    self.assertGreater(layered[0][0][-1][0], uniform[0][0][-1][0] + 0.004)
                    self.assertAlmostEqual(layered[0][0][2][0], uniform[0][0][2][0], delta=1e-4)
                    batch.reset_cloth_materials(material)
                    self.assertEqual(pull(), layered)
                    batch.set_cloth_membrane_scales()
                    still_loaded = batch.observe()
                    self.assertEqual((still_loaded.positions, still_loaded.velocities), layered)
                    batch.reset()
                    self.assertEqual(pull(), uniform)
                    batch.restore(material_start)
                    self.assertEqual(pull(), layered)

    def test_mesh_contact_is_reusable_at_different_translations(self):
        vertices = [(-0.8, -0.8, 0.0), (0.8, -0.8, 0.0), (0.8, 0.8, 0.0), (-0.8, 0.8, 0.0)]
        mesh = self.simulator.triangle_mesh(vertices, [(0, 1, 2), (0, 2, 3)])
        self.assertIs(copy(mesh), mesh)
        config = StepConfig(dt=0.005, substeps=4, iterations=6, damping=6.0)
        positions = [(0.05, 0, 0.08), (0.15, 0, 0.08), (0.25, 0, 0.08)]
        with self.simulator.rod(positions, [0.001] * 3, [], RodMaterial(848.23, 0.0019, 0.003), worlds=2) as batch:
            for height in (0.02, 0.0):
                batch.reset()
                rotation = (math.sqrt(0.5), 0, 0, math.sqrt(0.5))
                obstacle = mesh.collider(translation=(0, 0, height), friction=0.1, rotation_wxyz=rotation)
                for _ in range(100):
                    diagnostics = batch.step(config=config, meshes=[obstacle])
                self.assertEqual(diagnostics[0], diagnostics[1])
                self.assertGreater(diagnostics[0].active_contacts, 0)
                self.assertLess(diagnostics[0].max_penetration_m, 1e-6)
                z = batch.observe().positions[0][-1][2]
                self.assertAlmostEqual(z, height + 0.003, delta=1e-6)
                first, second = batch.rod_mesh_reactions()
                self.assertEqual(first, second)
                self.assertEqual(len(first), 1)
                self.assertAlmostEqual(first[0].force_n[2], -0.003 * 9.81, delta=1e-5)
                self.assertAlmostEqual(first[0].torque_nm[1], 0.15 * 0.003 * 9.81, delta=1e-5)
            before = batch.observe().positions
            with self.assertRaisesRegex(SimulationError, "quaternion"):
                batch.step(config=config, meshes=[mesh.collider(rotation_wxyz=(0, 0, 0, 0))])
            self.assertEqual(batch.observe().positions, before)
            with self.assertRaisesRegex(SimulationError, "normal compliance"):
                batch.step(config=config, meshes=[mesh.collider(normal_compliance=-1.0)])
            self.assertEqual(batch.observe().positions, before)

        with self.assertRaises(SimulationError):
            self.simulator.triangle_mesh(vertices, [(0, 1, 1)])

    def test_moving_mesh_surface_carries_the_rod_and_preserves_reaction_order(self):
        mesh = self.simulator.triangle_mesh([(-1, -1, 0), (1, -1, 0), (0, 1, 0)], [(0, 1, 2)])
        config = StepConfig(dt=0.005, substeps=2, iterations=6, damping=0.0)
        vertices = [(0, 0, 0.003), (0.1, 0, 0.003), (0.2, 0, 0.003)]
        distant = mesh.collider(translation=(10, 0, 0))
        material = RodMaterial(848.23, 0.0019, 0.003)
        with self.simulator.rod(vertices, [0.001] * 3, [], material) as batch:
            for friction in (0.0, 0.4):
                batch.reset()
                belt = mesh.collider(friction=friction, linear_velocity=(0.3, 0, 0))
                for _ in range(60):
                    batch.step(config=config, meshes=[distant, belt])
                (inactive, carrying), = batch.rod_mesh_reactions()
                self.assertEqual(inactive.force_n, (0.0, 0.0, 0.0))
                self.assertLess(carrying.force_n[2], -0.02)
                result = batch.observe()
                if friction:
                    self.assertGreater(result.positions[0][0][0], 0.06)
                    self.assertAlmostEqual(result.velocities[0][0][0], 0.3, delta=1e-6)
                else:
                    self.assertAlmostEqual(result.positions[0][0][0], 0.0, delta=1e-9)
            bad = mesh.collider(angular_velocity=(0, float("nan"), 0))
            before = batch.observe().positions
            with self.assertRaisesRegex(SimulationError, "velocities must be finite"):
                batch.step(config=config, meshes=[distant, bad])
            self.assertEqual(batch.observe().positions, before)

    def test_world_meshes_keep_distinct_motion_and_reaction_rows(self):
        mesh = self.simulator.triangle_mesh([(-1, -1, 0), (1, -1, 0), (0, 1, 0)], [(0, 1, 2)])
        config = StepConfig(dt=0.01, substeps=2, iterations=6, damping=0.0)
        rest = [(0, 0, 0.08), (0.1, 0, 0.08), (0.2, 0, 0.08)]
        material = RodMaterial(848.23, 0.0019, 0.003)
        fixed = mesh.collider((0, 0, 0.025), friction=0.4)
        belt = mesh.collider((0, 0, 0.035), friction=0.4, linear_velocity=(0.2, 0, 0))
        distant = mesh.collider((10, 0, 0))
        with self.simulator.rod(rest, [0.001] * 3, [], material, worlds=3, threads=2) as batch:
            with self.assertRaisesRegex(ValueError, "one mesh list"):
                batch.step(config=config, world_meshes=[[], []])
            with self.assertRaisesRegex(ValueError, "either shared meshes or world_meshes"):
                batch.step(config=config, meshes=[fixed], world_meshes=[[], [], []])
            with self.assertRaisesRegex(SimulationError, "velocities must be finite"):
                batch.step(config=config, world_meshes=[[], [], [mesh.collider(linear_velocity=(float("inf"), 0, 0))]])
            with self.assertRaisesRegex(SimulationError, "compliance is too large"):
                batch.step(config=config, world_meshes=[[], [], [mesh.collider(normal_compliance=1e308)]])
            self.assertEqual(batch.observe().positions, (tuple(rest),) * 3)

            for _ in range(50):
                batch.step(config=config, world_meshes=[[fixed], [], [distant, belt]])
            held, free, carried = (row[0] for row in batch.observe().positions)
            self.assertAlmostEqual(held[2], 0.028, delta=1e-8)
            self.assertLess(free[2], -0.1)
            self.assertAlmostEqual(carried[2], 0.038, delta=1e-8)
            self.assertGreater(carried[0] - held[0], 0.04)
            reaction = batch.rod_mesh_reactions()
            self.assertEqual(tuple(map(len, reaction)), (1, 0, 2))
            self.assertEqual(reaction[2][0].force_n, (0.0, 0.0, 0.0))
            self.assertLess(reaction[2][1].force_n[2], -0.02)
            with batch.checkpoint() as checkpoint:
                batch.step(config=config, world_meshes=[[], [], []])
                self.assertEqual(batch.rod_mesh_reactions(), ((), (), ()))
                batch.restore(checkpoint)
                self.assertEqual(batch.rod_mesh_reactions(), reaction)

    def test_position_level_mesh_friction_sticks_and_is_restored(self):
        mesh = self.simulator.triangle_mesh([(-1, -1, 0), (1, -1, 0), (0, 1, 0)], [(0, 1, 2)])
        board = mesh.collider(friction=0.5)
        config = StepConfig(dt=0.02, substeps=2, iterations=8, gravity=(3.0, 0, -9.81), damping=0.0)
        rest = [(0, 0, 0.003), (0.1, 0, 0.003), (0.2, 0, 0.003)]
        material = RodMaterial(848.23, 0.0019, 0.003)
        with self.simulator.rod(rest, [0.001] * 3, [], material) as batch:
            def push():
                for _ in range(40):
                    batch.step(config=config, meshes=[board])
                return batch.observe().positions[0][0][0]

            batch.set_rod_mesh_position_friction()
            with batch.checkpoint() as checkpoint:
                self.assertAlmostEqual(push(), 0.0, delta=1e-7)
                batch.reset()
                batch.set_rod_mesh_position_friction(False)
                self.assertGreater(push(), 0.01)
                batch.restore(checkpoint)
                self.assertAlmostEqual(push(), 0.0, delta=1e-7)


if __name__ == "__main__":
    unittest.main()
