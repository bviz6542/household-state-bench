"""CPU-only geometry/time boundary checks; no native execution evidence."""
import copy
import math
import unittest

from household_state_bench.family_livingroom_motion import (
    interpolate_rigid_transform, slerp_xyzw, smoothstep01,
)


def transform_y(degrees=0, position=(0, 0, 0)):
    angle = math.radians(degrees)
    c, s = math.cos(angle), math.sin(angle)
    return [[c, 0.0, s, position[0]], [0.0, 1.0, 0.0, position[1]],
            [-s, 0.0, c, position[2]], [0.0, 0.0, 0.0, 1.0]]


class LivingroomMotionTests(unittest.TestCase):
    def test_exact_clamped_endpoints_are_fresh_without_input_mutation(self):
        a, b = transform_y(23, (1, 2, 3)), transform_y(-57, (4, -2, 9))
        originals = copy.deepcopy((a, b))
        for elapsed, expected in [(-1, a), (0, a), (.6, b), (2, b)]:
            result = interpolate_rigid_transform(a, b, elapsed, .6)
            self.assertEqual(result, expected)
            result[0][3] = 999
        self.assertEqual((a, b), originals)

    def test_translation_is_bounded_monotone_and_rotation_stays_proper(self):
        a, b = transform_y(0, (1, 3, -2)), transform_y(90, (5, -1, 4))
        path = [interpolate_rigid_transform(a, b, i*.01, .6) for i in range(61)]
        for axis, sign in [(0, 1), (1, -1), (2, 1)]:
            values = [m[axis][3] for m in path]
            self.assertTrue(all(sign*(y-x) >= -1e-12 for x, y in zip(values, values[1:])))
            self.assertTrue(all(min(a[axis][3], b[axis][3]) <= x <= max(a[axis][3], b[axis][3]) for x in values))
        for m in path:
            for i in range(3):
                for j in range(3):
                    self.assertAlmostEqual(sum(m[k][i]*m[k][j] for k in range(3)), float(i == j), places=12)
        mid = path[30]
        self.assertAlmostEqual(mid[0][0], math.sqrt(.5), places=12)
        self.assertEqual([mid[i][3] for i in range(3)], [3, 1, 1])

    def test_shortest_rotation_avoids_the_long_270_degree_arc(self):
        q = [0, math.sin(math.radians(135)), 0, math.cos(math.radians(135))]
        half = slerp_xyzw([0, 0, 0, 1], q, .5)
        self.assertAlmostEqual(2*math.atan2(half[1], half[3]), math.radians(-45), places=12)
        matrix = interpolate_rigid_transform(transform_y(), transform_y(270), .3, .6)
        self.assertAlmostEqual(math.atan2(matrix[0][2], matrix[0][0]), math.radians(-45), places=12)

    def test_antipodes_and_nearly_equal_quaternions_do_not_spin_or_nan(self):
        q = [0, math.sin(.3), 0, math.cos(.3)]
        for t in [0, .001, .5, .999, 1]:
            out = slerp_xyzw(q, [-x for x in q], t)
            self.assertAlmostEqual(abs(sum(x*y for x, y in zip(q, out))), 1, places=12)
            self.assertAlmostEqual(math.hypot(*out), 1, places=12)
        near = slerp_xyzw([0, 0, 0, 1], [0, math.sin(1e-9), 0, math.cos(1e-9)], .5)
        self.assertTrue(all(math.isfinite(x) for x in near))

    def test_half_turns_around_each_axis_are_valid_without_singular_conversion(self):
        for axis in range(3):
            end = transform_y()
            for i in range(3):
                end[i][i] = 1.0 if i == axis else -1.0
            mid = interpolate_rigid_transform(transform_y(), end, .3, .6)
            self.assertAlmostEqual(sum(mid[i][i] for i in range(3)), 1.0, places=12)
            self.assertEqual(interpolate_rigid_transform(transform_y(), end, .6, .6), end)

    def test_invalid_geometry_is_rejected_even_at_an_unused_endpoint(self):
        invalid = []
        for i, j, value in [(0, 0, 1.1), (0, 1, .1), (0, 0, -1), (3, 0, 1e-9), (2, 3, float('nan'))]:
            m = transform_y()
            m[i][j] = value
            invalid.append(m)
        invalid.extend([[[1]], transform_y()[:3]])
        for m in invalid:
            with self.subTest(matrix=m):
                with self.assertRaises(ValueError):
                    interpolate_rigid_transform(transform_y(), m, 0, .6)

    def test_invalid_times_and_nonunit_quaternions_are_rejected(self):
        for duration in [0, -1, float('inf'), float('nan'), True, '0.6']:
            with self.subTest(duration=duration), self.assertRaises(ValueError):
                interpolate_rigid_transform(transform_y(), transform_y(), 0, duration)
        for elapsed in [float('nan'), float('inf'), False]:
            with self.subTest(elapsed=elapsed), self.assertRaises(ValueError):
                interpolate_rigid_transform(transform_y(), transform_y(), elapsed, .6)
        for q in [[0, 0, 0, 0], [0, 0, 0, 2], [0, 0, float('inf'), 1], [0, 0, 1]]:
            with self.subTest(quaternion=q), self.assertRaises(ValueError):
                slerp_xyzw([0, 0, 0, 1], q, .5)

    def test_easing_clamps_and_has_zero_endpoint_slope(self):
        self.assertEqual(smoothstep01(-1), 0)
        self.assertEqual(smoothstep01(2), 1)
        self.assertEqual(smoothstep01(.5), .5)
        self.assertLess(smoothstep01(1e-6)/1e-6, 1e-5)
        self.assertLess((1-smoothstep01(1-1e-6))/1e-6, 1e-5)
        with self.assertRaises(ValueError):
            smoothstep01(float('nan'))


if __name__ == '__main__':
    unittest.main()
