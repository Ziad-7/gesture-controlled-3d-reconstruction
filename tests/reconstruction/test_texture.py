"""Photo texture: pixels must land where the cameras saw them."""

import cv2
import numpy as np
import pytest
import trimesh

from reconstruction.surface.render import orbit_cameras
from reconstruction.surface.texture import save_textured, texture_mesh


@pytest.fixture
def scene(tmp_path):
    """A sphere with a fine colour pattern, photographed from one side by ray casting."""

    def paint(p):
        return np.stack([128 + 100 * np.sin(14 * p[..., k]) for k in range(3)], axis=-1)

    mesh = trimesh.creation.icosphere(subdivisions=4)
    cams = orbit_cameras((0, 0, 0), 4.0, 8, elevation_deg=15, width=500, height=400, fov_deg=40)[:4]
    gx, gy = np.meshgrid(np.arange(500), np.arange(400))
    for i, cam in enumerate(cams):
        rays = np.stack([gx, gy, np.ones_like(gx)], -1) @ np.linalg.inv(cam.K).T @ cam.R
        rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
        b = rays @ cam.center
        disc = b**2 - (cam.center @ cam.center - 1)
        hit = cam.center + (-b - np.sqrt(np.maximum(disc, 0)))[..., None] * rays
        rgb = np.where((disc > 0)[..., None], paint(hit), 0) * (0.8 if i == 1 else 1.0)
        cam.image_path = tmp_path / f"{i}.png"
        cv2.imwrite(str(cam.image_path), rgb[..., ::-1].astype(np.uint8))
    return mesh, cams, paint


def lookup(textured):
    image = np.asarray(textured.visual.material.baseColorTexture.convert("RGB")).astype(float)
    uv = np.asarray(textured.visual.uv)[textured.faces].mean(axis=1)
    x = (uv[:, 0] * image.shape[1]).astype(int)
    y = ((1 - uv[:, 1]) * image.shape[0]).astype(int)
    return image[y, x]


def test_texture_matches_the_photographed_surface(scene):
    mesh, cams, paint = scene
    textured, report = texture_mesh(mesh, cams, atlas_size=1024)
    centers = textured.triangles_center
    views = np.stack([(c.center - centers) @ np.eye(3) for c in cams])
    views /= np.linalg.norm(views, axis=2, keepdims=True)
    facing = np.einsum("vfk,fk->vf", views, mesh.face_normals).max(axis=0) > 0.5
    error = np.abs(lookup(textured) - paint(centers / np.linalg.norm(centers, axis=1, keepdims=True)))
    assert np.median(error[facing]) < 15
    assert 0.4 < report["textured_area_fraction"] < 0.95
    assert len(textured.faces) == len(mesh.faces)


def test_unseen_faces_keep_the_vertex_colour(scene):
    mesh, cams, _ = scene
    mesh.visual.vertex_colors = np.tile([255, 0, 0, 255], (len(mesh.vertices), 1))
    textured, _ = texture_mesh(mesh, cams[:1], atlas_size=1024)
    behind = mesh.triangles_center @ cams[0].center < -2
    assert np.abs(lookup(textured)[behind] - [255, 0, 0]).max() < 12


def test_textured_glb_reopens(scene, tmp_path):
    mesh, cams, _ = scene
    textured, _ = texture_mesh(mesh, cams, atlas_size=512)
    save_textured(textured, tmp_path / "t.glb")
    loaded = trimesh.load(tmp_path / "t.glb", force="mesh", process=False)
    assert len(loaded.faces) == len(mesh.faces)
    assert loaded.visual.material.baseColorTexture.size[0] == 512
    np.testing.assert_allclose(loaded.visual.uv, textured.visual.uv, atol=1e-5)
