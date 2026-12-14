"""Run batched rod or cloth tracking episodes without a renderer or dependencies."""

import argparse
import json
import math

from softbody_sim import Collider, RodMaterial, Simulator, StepConfig


def rod(simulator, worlds, threads):
    points = [(-0.2 + i * 0.02, 0.0, 0.22) for i in range(21)]
    batch = simulator.rod(
        points, [0.001] * len(points), (0, len(points) - 1),
        RodMaterial(848.23, 0.0019085, 0.003), worlds=worlds, threads=threads,
    )
    return batch, (points[0], points[-1]), len(points) // 2


def cloth(simulator, worlds, threads):
    n = 7
    spacing = 0.05
    points = [(spacing * (i - 3), spacing * (j - 3), 0.24) for j in range(n) for i in range(n)]
    triangles = []
    for j in range(n - 1):
        for i in range(n - 1):
            a = j * n + i
            triangles.extend(((a, a + 1, a + n), (a + 1, a + n + 1, a + n)))
    batch = simulator.cloth(points, triangles, (0, n - 1), worlds=worlds, threads=threads)
    return batch, (points[0], points[n - 1]), len(points) // 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", help="path to the built Rust shared library")
    parser.add_argument("--body", choices=("rod", "cloth"), default="rod")
    parser.add_argument("--worlds", type=int, default=8)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--steps", type=int, default=120)
    args = parser.parse_args()
    if args.steps <= 0 or args.worlds <= 0:
        parser.error("--steps and --worlds must be positive")

    simulator = Simulator(args.library)
    make_body = rod if args.body == "rod" else cloth
    batch, anchors, tracked = make_body(simulator, args.worlds, args.threads)
    floor = Collider.plane((0.0, 0.0, 1.0), friction=0.5)
    sphere = Collider.sphere((0.0, 0.0, 0.05), radius=0.10, friction=0.4)
    config = StepConfig(dt=0.01, substeps=8, iterations=4, damping=1.0)
    target = (0.0, 0.0, 0.15)
    reward = [0.0] * args.worlds

    with batch:
        batch.reset()
        state = batch.observe()
        for tick in range(args.steps):
            # Replace these prescribed actions with policy outputs during training.
            actions = [
                [(x, y, z + 0.045 * math.sin(tick * config.dt * 3.0 + world * 0.5))
                 for x, y, z in anchors]
                for world in range(args.worlds)
            ]
            diagnostics = batch.step(config=config, anchors=actions, colliders=(floor, sphere))
            for world, vertices in enumerate(batch.observe(state).positions):
                reward[world] -= math.dist(vertices[tracked], target)

        summary = {
            "body": args.body,
            "worlds": batch.worlds,
            "vertices_per_world": batch.vertices,
            "control_steps": args.steps,
            "simulation_seconds": args.steps * config.dt,
            "mean_tracking_error_m": [-value / args.steps for value in reward],
            "peak_contact_force_last_step_n": [row.peak_contact_force_n for row in diagnostics],
            "active_contacts_last_step": [row.active_contacts for row in diagnostics],
        }
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
