"""Bundle the release Wasm, rendering code and two rest meshes in a serverless HTML file."""
import argparse
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path

from sliding_pad import meshes


HERE = Path(__file__).resolve().parent
WASM = HERE.parent / "target/wasm32-unknown-unknown/release/softbody_sim.wasm"


def inputs():
    return [dict(nodes_mm=(x * 1000).round(10).tolist(), tetrahedra=tets)
            for x, tets, _ in meshes()]


def build(out):
    out.mkdir(exist_ok=True, parents=True)
    bodies = inputs()
    blob = WASM.read_bytes()
    page = (HERE / "studio.html").read_text(encoding="utf8")
    for name, text in {
        "DRAW": (HERE / "pad_renderer.js").read_text(encoding="utf8"),
        "WORKER": (HERE / "studio_engine.js").read_text(encoding="utf8"),
        "APP": (HERE / "studio_app.js").read_text(encoding="utf8"),
        "HASH": sha256(blob).hexdigest(),
        "MESH": json.dumps(bodies, separators=(",", ":")),
        "WASM": b64encode(blob).decode("ascii"),
    }.items():
        key = f"__{name}__"
        if page.count(key) != 1:
            raise ValueError(key)
        page = page.replace(key, text)
    (out / "Softbody-Studio.html").write_text(page, encoding="utf8")
    # A different upper pad to try with the mesh importer.
    sample = bodies[0]
    for p in sample["nodes_mm"]:
        p[0] = (p[0]+30)*.75-30
        p[1] *= .75
    (out / "small-pad.json").write_text(json.dumps(sample, indent=2), encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    build(cli.parse_args().output)
