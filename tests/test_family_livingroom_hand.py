"""Pure finger-copy/readback contracts; no SDK/native/physical grasp proof."""
import copy
import math
import unittest

from household_state_bench.family_livingroom_hand import (
    LEFT_FINGER_NAMES, audit_left_slight_curl, left_finger_spec, with_left_slight_curl,
)


def fixture():
    # Deliberately noncanonical/shuffled name-to-offset mapping catches a
    # mistaken link-ID or contiguous-array assumption.
    names = ['neck', 'right_index1', 'left_wrist']+list(reversed(LEFT_FINGER_NAMES))+['left_hip']
    groups = [dict(name=name, start=i*4, count=4, link_id=100+i) for i, name in enumerate(names)]
    joints = [v for name in names for v in [0., 0., 0., 1.]]
    return joints, groups


class SlightCurlTests(unittest.TestCase):
    def test_name_mapped_absolute_override_is_fresh_idempotent_and_nonfinger_unchanged(self):
        joints, groups = fixture()
        before = copy.deepcopy((joints, groups))
        out = with_left_slight_curl(joints, groups)
        self.assertEqual((joints, groups), before)
        self.assertEqual(out, with_left_slight_curl(out, groups))
        self.assertIsNot(out, joints)
        for group in groups:
            start = group['start']
            if group['name'] not in LEFT_FINGER_NAMES:
                self.assertEqual(out[start:start+4], joints[start:start+4])
        audit = audit_left_slight_curl(out, groups, joints)
        self.assertTrue(audit['accepted'])
        self.assertEqual(len(audit['fingers']), 15)
        self.assertFalse(audit['physical_grasp_contact_validated'])
        self.assertFalse(audit['root_or_EE_measured'])

    def test_fixed_mild_angles_and_segment_cupping_direction(self):
        rows = left_finger_spec()
        for row in rows:
            q = row['quaternion_xyzw']
            self.assertAlmostEqual(math.hypot(*q), 1., places=14)
            self.assertLessEqual(row['curl_degrees'], 20.)
            self.assertGreater(row['curl_degrees'], 0.)
            # Independent axis-angle rotation of the URDF visual long axis:
            # non-thumb1 +X and thumb1 +Z must bend toward declared local -Y.
            x, y, z, w = q
            rotated_y = 2*(x*y+z*w) if row['name'] != 'left_thumb1' else 2*(y*z-x*w)
            self.assertLess(rotated_y, 0.)
        index = {r['name']:r for r in rows}
        self.assertEqual([index['left_index'+str(i)]['curl_degrees'] for i in (1, 2, 3)], [15, 20, 10])
        self.assertEqual([index['left_thumb'+str(i)]['curl_degrees'] for i in (1, 2, 3)], [10, 12, 8])
        rows[0]['axis_local'][0] = 99
        self.assertNotEqual(left_finger_spec()[0]['axis_local'][0], 99)

    def test_antipodal_readback_is_equivalent_and_open_hand_is_not_a_curl(self):
        joints, groups = fixture()
        out = with_left_slight_curl(joints, groups)
        for group in groups:
            start = group['start']
            out[start:start+4] = [-v for v in out[start:start+4]]
        audit = audit_left_slight_curl(out, groups, joints)
        self.assertTrue(audit['accepted'])
        self.assertTrue(audit['nonfinger_unchanged'])
        for row in audit['fingers']:
            self.assertAlmostEqual(row['actual_projected_curl_degrees'], row['curl_degrees'], places=12)
        opened = audit_left_slight_curl(joints, groups, joints)
        self.assertFalse(opened['accepted'])
        self.assertFalse(opened['all_finger_curls_match'])

    def test_unallowed_neck_rotation_is_not_hidden_by_correct_fingers(self):
        joints, groups = fixture()
        out = with_left_slight_curl(joints, groups)
        out[:4] = [math.sin(.005), 0., 0., math.cos(.005)]
        audit = audit_left_slight_curl(out, groups, joints)
        self.assertTrue(audit['all_finger_curls_match'])
        self.assertFalse(audit['nonfinger_unchanged'])
        self.assertFalse(audit['accepted'])

    def test_incomplete_duplicate_wrong_or_overlapping_metadata_rejects_before_mutation(self):
        joints, groups = fixture()
        variants = [groups[:-2], groups+[dict(groups[3])]]
        for field, value in [('count', 3), ('start', 0), ('start', -1), ('start', len(joints)), ('start', True)]:
            altered = copy.deepcopy(groups)
            altered[3][field] = value
            variants.append(altered)
        for rows in variants:
            with self.subTest(metadata=rows), self.assertRaises(ValueError):
                with_left_slight_curl(joints, rows)
        self.assertEqual(joints, fixture()[0])

    def test_nonfinite_nonunit_and_relaxed_audit_tolerance_are_rejected(self):
        joints, groups = fixture()
        for value in [float('nan'), float('inf'), True]:
            bad = list(joints)
            bad[12] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                with_left_slight_curl(bad, groups)
        bad = list(joints)
        bad[12:16] = [0., 0., 0., 0.]
        with self.assertRaises(ValueError):
            with_left_slight_curl(bad, groups)
        for tol in [0, .1, float('nan'), True]:
            with self.subTest(tolerance=tol), self.assertRaises(ValueError):
                audit_left_slight_curl(joints, groups, joints, tolerance=tol)
        with self.assertRaises(ValueError):
            audit_left_slight_curl(joints[:-1], groups, joints)


if __name__ == '__main__':
    unittest.main()
