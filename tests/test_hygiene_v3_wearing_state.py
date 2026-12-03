"""New H3 semantic boundaries; all readbacks below are explicit CPU doubles."""
import copy
import types
import unittest

from household_state_bench.hygiene_v2_garment_evidence import PARTS
from household_state_bench.hygiene_v2_workflow import ITEMS, MAP, WORKS
from household_state_bench.hygiene_v3_wearing_state import (
    assess_current_wearing, collect_current_native, h3_terminal, activation_baseline)


def identity():
    return [[1.,0.,0.,0.], [0.,1.,0.,0.], [0.,0.,1.,0.], [0.,0.,0.,1.]]


def translated(x):
    value = identity(); value[0][3] = x; return value


def fixture():
    state = dict(tick=20, native_time_seconds=2., human_native_id=317,
                 human_world=identity(), human_joints=[0.,0.,0.,1.])
    parts = {}
    for i, part in enumerate(PARTS):
        native = 400 + i
        visual = dict(owner_id=native, drawable_id=1000+i, attached_to_owner=True,
                      same_active_scene=True, world=identity(), local=identity(),
                      scaling=[1.,1.,1.], object_from_visual=identity())
        parts[part] = dict(native_id=native, bone=part+'_bone', bone_native_id=600+i,
            mesh_sha256=str(i)*64, handle=part+'_instance', render_asset_handle=part+'.glb',
            bound_alive=True, registry_alive=True, registry_matches=True, current_scene_attachment=True,
            bone_world=identity(), bone_from_visual=identity(), actual_world=identity(), visual_nodes=[visual])
    snapshot = dict(requested_tick=20, requested_time=2., state=state, parts=parts, readback_errors=[],
                    h2_current_bindings=dict(state=copy.deepcopy(state), parts=copy.deepcopy(parts)))
    activation = dict(h2_activation_verified=True, state=copy.deepcopy(state), parts=copy.deepcopy(parts))
    return activation, snapshot


class CurrentWearingBoundaryTests(unittest.TestCase):
    def test_current_attachment_can_pass_with_visibility_unknown(self):
        a, s = fixture(); result = assess_current_wearing(a, s)
        self.assertEqual(result['status'], 'PASS')
        self.assertEqual(result['current_observability']['status'], 'UNKNOWN_NOT_A_WEARING_STATE_PREDICATE')
        self.assertEqual(result['fit_status'], 'UNSUPPORTED')

    def test_graph_PASS_does_not_claim_drawable_enabled_or_visual_integrity(self):
        a, s = fixture(); result = assess_current_wearing(a, s)
        self.assertEqual(result['status'], 'PASS')
        self.assertTrue(result['scope'].startswith('MODELED_WEARING_GRAPH_BOUND'))
        self.assertEqual(result['actual_drawable_group_enabled_renderability']['status'], 'UNVERIFIED')

    def test_normal_sleep_pose_change_is_not_frozen_to_activation_pose(self):
        a, s = fixture(); s['requested_tick'] = s['state']['tick'] = 60
        s['requested_time'] = s['state']['native_time_seconds'] = 6.
        s['state']['human_world'] = translated(2.); s['state']['human_joints'] = [.2,.3,.4,.5]
        for row in s['parts'].values():
            row['bone_world'] = translated(2.); row['actual_world'] = translated(2.)
            row['visual_nodes'][0]['world'] = translated(2.)
        self.assertEqual(assess_current_wearing(a, s)['status'], 'PASS')

    def test_missing_activation_is_unverified_not_history_flag_success(self):
        unused, s = fixture()
        self.assertEqual(assess_current_wearing(None, s)['status'], 'UNVERIFIED')
        self.assertEqual(assess_current_wearing({'h2_activation_verified': False}, s)['status'], 'UNVERIFIED')

    def test_stale_tick_and_wrong_actor_fail(self):
        for key, value in [('tick', 19), ('human_native_id', 318)]:
            with self.subTest(key=key):
                a, s = fixture(); s['state'][key] = value
                self.assertEqual(assess_current_wearing(a, s)['status'], 'FAIL')

    def test_same_native_ID_count_without_real_dressing_or_activation_is_insufficient(self):
        from household_state_bench.hygiene_v2_garment_evidence import GarmentEvidence, _digest
        a, s = fixture()
        rows = {r['native_id']: dict(part=p, bone=r['bone'], bone_native_id=r['bone_native_id'],
                    mesh_sha256=r['mesh_sha256'], visible=True, hit_native_id=r['native_id'],
                    views=[dict(visible_pixel_count=4, changed_visible_pixel_count=4)])
                for p, r in s['parts'].items()}
        receipt = dict(kind='GARMENT_ACTIVATION_RENDER_EVIDENCE', minimum_visible_pixels=4,
                       after_state=s['state'], binding_sha256=_digest(s['h2_current_bindings']), rows=list(rows.values()))
        receipt['sha256'] = _digest(receipt)
        pixels = GarmentEvidence(s['state'], rows, receipt)
        cloth = {k:True for k in ('dressing_motion_verified','same_native_id_released','native_grasp_verified',
            'visual_before_captured','visual_after_captured','whole_garment_visible','bundle_representation_worn')}
        cloth.update(before_image_sha256='a'*64, after_image_sha256='b'*64, native_id=900,
                     native_id_before=900, native_id_after=900, visible_garment_parts=PARTS)
        args = dict(clothing_evidence=cloth, activation_pixels=pixels,
                    meshes={p:r['mesh_sha256'] for p,r in s['parts'].items()})
        with self.assertRaises(ValueError):
            activation_baseline(s, completed_works=set(), **args)  # A paused seven-part probe is not work completion.
        self.assertTrue(activation_baseline(s, completed_works={'ChangeClothes'}, **args)['h2_activation_verified'])
        missing_projection=copy.deepcopy(s);missing_projection.pop('h2_current_bindings')
        with self.assertRaises(ValueError):
            activation_baseline(missing_projection, completed_works={'ChangeClothes'}, **args)
        rows[400]['part'], rows[401]['part'] = rows[401]['part'], rows[400]['part']
        receipt['rows'] = list(rows.values());receipt['sha256'] = _digest({k:v for k,v in receipt.items() if k != 'sha256'})
        with self.assertRaises(ValueError):
            activation_baseline(s, completed_works={'ChangeClothes'}, **args)
        rows[400]['part'], rows[401]['part'] = rows[401]['part'], rows[400]['part']
        rows[400]['views'][0]['changed_visible_pixel_count'] = 3
        receipt['rows'] = list(rows.values());receipt['sha256'] = _digest({k:v for k,v in receipt.items() if k != 'sha256'})
        with self.assertRaises(ValueError):
            activation_baseline(s, completed_works={'ChangeClothes'}, **args)

    def test_removed_or_replaced_instance_fails(self):
        for key, value in [('bound_alive', False), ('registry_alive', False),
                           ('registry_matches', False), ('handle', 'replacement')]:
            with self.subTest(key=key):
                a, s = fixture(); s['parts']['torso'][key] = value
                self.assertEqual(assess_current_wearing(a, s)['status'], 'FAIL')

    def test_changed_source_and_offbone_transform_fail(self):
        for key, value in [('mesh_sha256', 'f'*64), ('actual_world', translated(.1))]:
            with self.subTest(key=key):
                a, s = fixture(); s['parts']['left_upper_arm'][key] = value
                self.assertEqual(assess_current_wearing(a, s)['status'], 'FAIL')

    def test_zero_scale_detached_wrong_owner_and_foreign_scene_fail(self):
        for key, value in [('scaling', [0.,1.,1.]), ('attached_to_owner', False),
                           ('owner_id', 999), ('same_active_scene', False)]:
            with self.subTest(key=key):
                a, s = fixture(); s['parts']['right_upper_arm']['visual_nodes'][0][key] = value
                self.assertEqual(assess_current_wearing(a, s)['status'], 'FAIL')

    def test_missing_membership_or_getter_evidence_is_unverified(self):
        for mutate in [lambda s:s['parts']['torso'].pop('visual_nodes'),
                       lambda s:s['parts']['torso'].__setitem__('current_scene_attachment', None),
                       lambda s:s['parts']['torso']['visual_nodes'][0].__setitem__('attached_to_owner', None),
                       lambda s:s['readback_errors'].append('parent getter unavailable')]:
            a, s = fixture(); mutate(s)
            self.assertEqual(assess_current_wearing(a, s)['status'], 'UNVERIFIED')

    def test_current_visual_node_transform_must_not_be_changed_independently(self):
        a, s = fixture(); s['parts']['torso']['visual_nodes'][0]['world'] = translated(20.)
        self.assertEqual(assess_current_wearing(a, s)['status'], 'FAIL')

    def test_original_terminal_ANDs_are_not_removed(self):
        flow = types.SimpleNamespace(completed=set(WORKS), active_work=None, claims={}, transports={},
            hands={'human':None,'robot':None}, support={i:MAP[i][2] for i in ITEMS},
            worn_representation_verified=True, resting_in_bed_verified=True)
        supports = {i:True for i in ITEMS if i != 'night_clothes_bundle'}
        args = dict(spatial_idle=True, all_native_grippers_empty=True, current_support_checks=supports,
                    activation_verified=True, current_modeled_wearing={'status':'PASS'}, current_bed_rest_verified=True)
        self.assertTrue(h3_terminal(flow, **args))
        for mutate in [lambda f,a:f.completed.remove('Sleep'), lambda f,a:f.claims.update(face_towel='human'),
                       lambda f,a:f.hands.update(robot='face_towel'),
                       lambda f,a:a['current_support_checks'].update(face_towel=False),
                       lambda f,a:a.update(spatial_idle=False), lambda f,a:a.update(current_bed_rest_verified=False),
                       lambda f,a:a.update(activation_verified=False),
                       lambda f,a:a.update(current_modeled_wearing={'status':'UNVERIFIED'})]:
            f, a = copy.deepcopy(flow), copy.deepcopy(args); mutate(f,a)
            self.assertFalse(h3_terminal(f, **a))


class NativeReadbackDoubleTests(unittest.TestCase):
    def make_capture(self):
        a, s = fixture(); scene = object(); objects = {}
        for p, row in s['parts'].items():
            root = types.SimpleNamespace(scene=scene)
            node = types.SimpleNamespace(parent=root, scene=scene, object_semantic_id=row['native_id'],
                drawable_semantic_id=row['visual_nodes'][0]['drawable_id'],
                absolute_transformation=identity(), transformation=identity(), scaling=[1.,1.,1.])
            objects[row['native_id']] = types.SimpleNamespace(object_id=row['native_id'], is_alive=True,
                handle=row['handle'], creation_attributes=types.SimpleNamespace(render_asset_handle=row['render_asset_handle']),
                transformation=identity(), root_scene_node=root, visual_scene_nodes=[node])
        sim = types.SimpleNamespace(get_world_time=lambda:2.,
            get_active_scene_graph=lambda:types.SimpleNamespace(get_root_node=lambda:types.SimpleNamespace(scene=scene)),
            get_rigid_object_manager=lambda:types.SimpleNamespace(get_object_by_id=lambda key:objects.get(key)))
        world = types.SimpleNamespace(tick=20, sim=sim)
        capture = types.SimpleNamespace(w=world, current_state=lambda:copy.deepcopy(s['state']),
            current_bindings=lambda:dict(state=copy.deepcopy(s['state']), parts=copy.deepcopy(s['parts'])),
            bindings={p:{'native_object':objects[r['native_id']]} for p,r in s['parts'].items()})
        return a, capture, objects

    def test_actual_collector_path_reads_getters_without_setting_or_stepping(self):
        a, capture, objects = self.make_capture(); before=copy.deepcopy(capture.current_state())
        result = collect_current_native(capture)
        self.assertEqual(assess_current_wearing(a, result)['status'], 'PASS')
        self.assertEqual(capture.current_state(), before)

    def test_actual_collector_missing_parent_is_unknown_but_detached_is_false(self):
        for missing in (True, False):
            with self.subTest(missing=missing):
                a, c, objects = self.make_capture(); node=objects[400].visual_scene_nodes[0]
                if missing:del node.parent
                else:node.parent=None
                result=assess_current_wearing(a,collect_current_native(c))
                self.assertEqual(result['status'], 'UNVERIFIED' if missing else 'FAIL')

    def test_actual_collector_removed_registry_object_fails(self):
        a, c, objects = self.make_capture(); objects.pop(400)
        self.assertEqual(assess_current_wearing(a, collect_current_native(c))['status'], 'FAIL')

    def test_actual_collector_cannot_reuse_old_pose_binding_rows(self):
        a, c, objects = self.make_capture(); getter=c.current_bindings
        def stale():
            row=getter();row['state']['tick']-=1;return row
        c.current_bindings=stale
        self.assertEqual(assess_current_wearing(a, collect_current_native(c))['status'], 'UNVERIFIED')

    def test_reference_and_Qwen_share_H3_gate_but_keep_H2_model_scheduler(self):
        from household_state_bench.hygiene_v3_native_driver import EveningCareH3NativeDriver, EveningCareH3QwenDriver
        from household_state_bench.hygiene_v2_qwen_driver import EveningCareQwenDriver
        self.assertIs(EveningCareH3QwenDriver.human_work, EveningCareH3NativeDriver.human_work)
        self.assertIs(EveningCareH3QwenDriver.schedule_robot, EveningCareQwenDriver.schedule_robot)
        self.assertLess(EveningCareH3QwenDriver.__mro__.index(EveningCareH3NativeDriver),
                        len(EveningCareH3QwenDriver.__mro__)-1)


if __name__ == '__main__':
    unittest.main()
