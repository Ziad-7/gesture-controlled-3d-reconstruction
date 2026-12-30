"""Build the viewer and slide 37 from the final, vertex-colored team GLBs."""
import base64
import json
from pathlib import Path

import numpy as np
import trimesh

SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parent
ASSETS = ROOT / 'DUST_Presentation' / 'assets' / 'figures'
BUSTS = ROOT / 'app' / 'assets' / 'team' / 'busts'
TEAM = ('Essmat', 'Ziad', 'Hesham', 'Fathallah', 'Wageeh')


def export(index, name):
    scene = trimesh.load(SOURCE / (name + '.glb'), force='scene', process=False)
    parts = []
    for node in scene.graph.nodes_geometry:
        transform, key = scene.graph[node]
        part = scene.geometry[key].copy()
        part.apply_transform(transform)
        if part.visual.kind == 'vertex':
            linear = part.visual.vertex_colors[:, :3] / 255.0
        else:
            # The frame is a separate GLB node with a metallic material.
            linear = np.broadcast_to(np.array([92, 76, 61]) / 255.0, part.vertices.shape)
        part.visual = trimesh.visual.ColorVisuals(
            mesh=part, vertex_colors=np.rint(255 * linear ** (1 / 2.2)).astype('u1')
        )
        parts.append(part)
    mesh = trimesh.util.concatenate(parts)
    xyz = mesh.vertices.copy()
    rgb = mesh.visual.vertex_colors[:, :3].copy()
    # Orbit uses Z up with the base resting on the turntable.
    mesh.vertices = xyz[:, [0, 2, 1]] * [1.9, -1.9, 1.9]
    mesh.vertices[:, 2] -= mesh.vertices[:, 2].min()
    mesh.export(BUSTS / (name.lower() + '.ply'), vertex_normal=False)
    lo, hi = np.percentile(xyz, [.05, 99.95], axis=0)
    xyz = (xyz - (lo + hi) / 2) / max(hi - lo)
    arrays = [np.rint(xyz * 30000).astype('<i2'), rgb, mesh.faces.astype('<u4')]
    payload = ['lite', index, *(base64.b64encode(a.tobytes()).decode() for a in arrays)]
    (ASSETS / f'lite-{index}.js').write_text('registerFigure(' + json.dumps(payload) + ');')
    print(name, len(xyz), len(mesh.faces))


if __name__ == '__main__':
    for i, member in enumerate(TEAM):
        export(i, member)
