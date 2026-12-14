import unittest

import numpy as np

from sliding_pad import drive, equivalent, meshes, validate


class SlidingPadTests(unittest.TestCase):
    def test_mesh_and_surface_owner(self):
        for (x, cells, faces), count in zip(meshes(), (108, 600), strict=True):
            self.assertEqual(len(cells), count)
            for i, j, k, index in faces:
                self.assertTrue({i, j, k} <= set(cells[index]))
                other, = set(cells[index]) - {i, j, k}
                self.assertLess(np.cross(x[j]-x[i], x[k]-x[i]) @ (x[other]-x[i]), 0)

    def test_von_mises_and_drive(self):
        np.testing.assert_allclose(equivalent([[4,4,4,0,0,0], [-7,0,0,0,0,0], [0,0,0,0,2,0]]),
                                   [0, 7, 2*np.sqrt(3)])
        np.testing.assert_allclose(drive(.7), [.03, 0, -.01])
        np.testing.assert_allclose(drive(1.6), [.06, 0, 0])

    def test_quality_gate_rejects_missed_crossings(self):
        bad = dict(peak_n=20., min_loaded_faces_per_probe=1, release_n=0., max_penetration_mm=0.,
                   slide_shear_n=0., mu=0.)
        with self.assertRaises(RuntimeError):
            validate([bad, bad])
