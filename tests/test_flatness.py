"""Geometry regressions for RBX107, independent of the import format."""

import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from rbx_asset_lint.model import Mesh, Scene
from rbx_asset_lint.readers import read
from rbx_asset_lint.rules import Settings, check

from . import builders as b


def codes(positions, faces):
    mesh = Mesh("Sheet", positions, faces, [], 1, [])
    return [finding.rule for finding in check(Scene(meshes=[mesh]), Settings())]


def tilted(x, y, z=0):
    # Rotate about two axes: no plane axis is aligned with world coordinates.
    a, b = math.pi / 5, math.pi / 7
    px = x * math.cos(a) - z * math.sin(a)
    pz = x * math.sin(a) + z * math.cos(a)
    return (px, y * math.cos(b) - pz * math.sin(b), y * math.sin(b) + pz * math.cos(b))


class FlatnessTests(unittest.TestCase):
    def test_rotated_sheet_has_only_flatness_warning(self):
        points = [tilted(x, y) for x, y in [(0, 0), (1, 0), (1, 1), (0, 1)]]
        self.assertEqual(codes(points, [(0, 1, 2, 3)]), ["RBX107"])
        self.assertEqual(codes(list(reversed(points)), [(0, 1, 2, 3)]), ["RBX107"])

    def test_thin_closed_mesh_is_not_flat(self):
        for transform in (lambda x, y, z: (x, y, z), tilted):
            with self.subTest(transform=transform):
                points = [transform(x, y, z)
                          for z in (0, 1e-8) for x, y in [(0, 0), (1, 0), (1, 1), (0, 1)]]
                faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
                         (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
                self.assertNotIn("RBX107", codes(points, faces))

    def test_collinear_and_coincident_vertices_are_flat(self):
        self.assertEqual(codes([(0, 0, 0), (1, 2, 3), (2, 4, 6)], [(0, 1, 2)]), ["RBX107"])
        self.assertEqual(codes([(1, 2, 3)] * 3, [(0, 1, 2)]), ["RBX107"])

    def test_no_faces_has_no_flatness_warning(self):
        self.assertEqual(codes([tilted(0, 0), tilted(1, 1)], []), [])

    def test_readers_preserve_slanted_sheet_warning(self):
        # Small integer coordinates stay exactly coplanar in both FBX and GLB.
        asset = b.cube(positions=[(0, 0, 0), (1, 0, 1), (1, 1, 2), (0, 1, 1)],
                       faces=[(0, 1, 2, 3)], uv_sets=[b.QUAD_UVS], face_materials=[0])
        with TemporaryDirectory() as folder:
            for suffix, writer in (("fbx", b.fbx), ("glb", b.glb)):
                with self.subTest(suffix=suffix):
                    path = Path(folder) / ("sheet." + suffix)
                    path.write_bytes(writer([asset]))
                    self.assertEqual([f.rule for f in check(read(path), Settings())], ["RBX107"])

    def test_scale_does_not_change_flatness(self):
        for scale in (1e-150, 1e150):
            with self.subTest(scale=scale):
                points = [(scale * x, scale * y, scale * (x + y))
                          for x, y in [(0, 0), (1, 0), (1, 1), (0, 1)]]
                self.assertEqual(codes(points, [(0, 1, 2, 3)]), ["RBX107"])

    def test_finite_huge_coordinates_do_not_overflow_flatness(self):
        points = [(1e308 * x, 1e308 * y, 1e308 * ((x - y) / 2))
                  for x, y in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
        self.assertEqual(codes(points, [(0, 1, 2, 3)]), ["RBX107"])

    def test_rotated_large_sheet(self):
        width = 101
        points = [tilted(x, y) for y in range(width) for x in range(width)]
        faces = []
        for y in range(width - 1):
            for x in range(width - 1):
                i = y * width + x
                faces.extend([(i, i + 1, i + width), (i + 1, i + width + 1, i + width)])
        self.assertEqual(len(faces), 20_000)
        self.assertEqual(codes(points, faces), ["RBX107"])
