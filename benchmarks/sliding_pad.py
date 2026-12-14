"""Projected contact across a deforming pad. Export real solver fields for replay."""
import argparse
import csv
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path

import numpy as np

from softbody_sim import Simulator, SolidMaterial, StepConfig


def block(cells, size, origin):
    grid = list(product(*(range(n+1) for n in cells)))
    ids = {k: i for i, k in enumerate(grid)}
    x = (np.asarray(grid) * (np.asarray(size) / cells) + origin) * .001
    tets, surface = [], {}
    for cell in product(*(range(n) for n in cells)):
        for order in permutations(range(3)):
            pos = list(cell)
            t = [ids[cell]]
            for axis in order:
                pos[axis] += 1
                t.append(ids[tuple(pos)])
            if np.linalg.det(x[t[1:]] - x[t[0]]) < 0:
                t[1], t[2] = t[2], t[1]
            for i in range(4):
                face = t[:i]+t[i+1:]
                key = tuple(sorted(face))
                if key in surface:
                    del surface[key]
                    continue
                a, b, c = x[face]
                if np.cross(b-a, c-a) @ (x[t[i]]-a) > 0:
                    face.reverse()
                surface[key] = [*face, len(tets)]
            tets.append(t)
    return x, tets, list(surface.values())


def meshes():
    return (block((3, 3, 2), (42, 40, 32), (-51, -20, 4)),
            block((10, 5, 2), (140, 74, 28), (-70, -37, -28)))


def equivalent(stress):
    xx, yy, zz, xy, xz, yz = np.asarray(stress).T
    return np.sqrt(((xx-yy)**2 + (yy-zz)**2 + (zz-xx)**2)/2 + 3*(xy*xy+xz*xz+yz*yz))


def smooth(t):
    t = min(1., max(0., t))
    return t*t*(3-2*t)


def drive(t):
    return np.array([.060*smooth((t-.4)/.6), 0., -.010*(smooth(t/.2)-smooth((t-1.2)/.2))])


def run(sim, geometry, mu, substeps, record=True):
    (x, tx, _), (y, ty, faces) = geometry
    pins = np.flatnonzero(x[:, 2] == x[:, 2].max())
    probes = np.flatnonzero(x[:, 2] == x[:, 2].min())
    base = np.flatnonzero(y[:, 2] == y[:, 2].min())
    triangles = [f[:3] for f in faces if np.all(y[f[:3], 2] == y[:, 2].max())]
    cfg = StepConfig(dt=.002, substeps=substeps, iterations=8, damping=35, gravity=(0, 0, 0))
    def material(e):
        return SolidMaterial(young_modulus_pa=e, poisson_ratio=.25, radius_m=0.)
    history, frames = [], []
    visited = [set() for _ in probes]
    initial = None
    with sim.solid(x, tx, pins, material(120000), elasticity="stable_neo_hookean") as a, \
            sim.solid(y, ty, base, material(60000), elasticity="stable_neo_hookean") as b:
        for tick in range(801):
            t = tick * cfg.dt
            rows, = a.step_projected_interface(
                b, vertices=probes, faces=triangles, normal=(0,0,-1), friction=mu,
                config=cfg, max_offset_m=.0005, tolerance_m=.00005, anchors=[x[pins]+drive(t)])
            forces = np.array([p.force_on_second_n for p in rows])
            normal = -forces[:, 2]
            if normal.min() < -1e-9 or (np.linalg.norm(forces[:, :2], axis=1)-mu*normal).max() > 1e-8:
                raise RuntimeError(f"contact bound violated at {t}")
            for j, p in enumerate(rows):
                if normal[j] > 1e-7:
                    visited[j].add(p.point.face)
            if initial is None:
                initial = [p.point.face for p in rows]
            gap = min(p.gap_m for p in rows)
            history.append(dict(mu=mu, step_ms=2/substeps, time_s=t,
                                travel_mm=drive(t)[0]*1000, press_mm=-drive(t)[2]*1000,
                                normal_n=normal.sum(), shear_n=forces[:, 0].sum(),
                                active=int(sum(normal>1e-7)), gap_mm=gap*1000,
                                remapped=sum(r.point.face != f for r,f in zip(rows, initial, strict=True))))
            if not record or tick % 5:
                continue
            parts = []
            for body in (a, b):
                response, = body.solid_elastic_response()
                pos, = body.observe().positions
                vm = equivalent([e.cauchy_pa for e in response.elements]) / 1000
                parts.append(dict(x=(np.array(pos)*1000).round(5).tolist(), vm=vm.round(5).tolist()))
            frames.append(dict(**history[-1], parts=parts, f=forces.round(7).tolist(),
                               faces=[r.point.face for r in rows]))
    summary = dict(mu=mu, step_ms=2/substeps, peak_n=max(s["normal_n"] for s in history),
                   max_penetration_mm=max(0.,-min(s["gap_mm"] for s in history)),
                   min_loaded_faces_per_probe=min(map(len,visited)), release_n=history[-1]["normal_n"],
                   slide_shear_n=np.mean([s["shear_n"] for s in history[300:401]]))
    print(summary, flush=True)
    return summary, history, dict(mu=mu, probes=probes.tolist(), frames=frames)


def validate(results):
    """Fixture-specific regression bounds, independent of the replay decimation."""
    for row in results:
        if (not np.isfinite(list(row.values())).all() or row["peak_n"] <= 0
                or row["min_loaded_faces_per_probe"] < 2 or row["release_n"] > 1e-8
                or row["max_penetration_mm"] > .05
                or (row["mu"] == 0 and abs(row["slide_shear_n"]) > 1e-8)
                or (row["mu"] > 0 and row["slide_shear_n"] <= 0)):
            raise RuntimeError(f"sliding pad validation failed: {row}")
    for coarse, fine in zip(results[::2], results[1::2], strict=True):
        if (coarse["mu"] != fine["mu"] or abs(coarse["peak_n"]/fine["peak_n"]-1) > .05
                or abs(coarse["slide_shear_n"]-fine["slide_shear_n"]) > .5):
            raise RuntimeError(f"inconsistent step resolutions: {coarse}, {fine}")


def render(folder):
    template = Path(__file__).with_name("sliding_view.html").read_text(encoding="utf8")
    template = template.replace("__DRAW__", Path(__file__).with_name("pad_renderer.js").read_text(encoding="utf8"))
    data = (folder / "fields.json").read_text(encoding="utf8").replace("<", r"\u003c")
    (folder / "index.html").write_text(template.replace("__FIELDS__", data), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sim = Simulator()
    geometry = meshes()
    args.output.mkdir(exist_ok=True, parents=True)
    results, logs, replay = [], [], []
    for mu in (0., .35):
        for steps in (4, 8):
            summary, trace, scene = run(sim, geometry, mu, steps, steps == 8)
            results.append(summary)
            logs.extend(trace)
            if scene["frames"]:
                replay.append(scene)
    validate(results)
    with (args.output / "trace.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=logs[0])
        writer.writeheader()
        writer.writerows(logs)
    payload = dict(results=results, scenes=replay, boundary=[g[2] for g in geometry],
                   tets=[g[1] for g in geometry], library=sha256(Path(sim.library_path).read_bytes()).hexdigest())
    (args.output / "fields.json").write_text(json.dumps(payload, allow_nan=False, separators=(",",":")), encoding="utf8")
    render(args.output)
