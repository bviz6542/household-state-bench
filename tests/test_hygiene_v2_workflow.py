"""Pure contract boundaries only; all supplied motion attestations are CPU doubles."""
import unittest
from dataclasses import replace
from household_state_bench.hygiene_v2_workflow import (
    EveningCareWorkflow, WorkEvidence, ContractError, ITEMS, WORKS, NEEDS, PHASES, STATION,
)


def fresh():
    return EveningCareWorkflow({item: 100+i for i,item in enumerate(ITEMS)})


def supply(flow, item, actor='robot', action='SUPPLY_ITEM'):
    target=flow.begin_transport(actor,action,item); n=flow.native_ids[item]
    flow.acknowledge_grasp(actor,item,n,actual_grasp_id=n,grip_motion_verified=True)
    flow.acknowledge_release(actor,item,n,target,empty_native_hand=True,
                             current_support_verified=True,actual_carry_release_verified=True)


def evidence(flow, work):
    return WorkEvidence(work,STATION[work],{i:flow.native_ids[i] for i in NEEDS[work]},
                        PHASES[work],1.0,True,True,True,True,True,True,True,True,True)


def complete(flow,work):
    flow.begin_work(work,STATION[work]);flow.complete_work(evidence(flow,work))


class EveningCareContractTests(unittest.TestCase):
    def test_false_strings_and_negative_native_sentinel_are_rejected(self):
        ids={item:100+i for i,item in enumerate(ITEMS)};ids['shampoo']=-1
        with self.assertRaises(ContractError):EveningCareWorkflow(ids)
        f=fresh();f.begin_work('WashFace','basin')
        with self.assertRaises(ContractError):
            f.complete_work(replace(evidence(f,'WashFace'),bent_basin_pose_verified='False'))
        self.assertNotIn('WashFace',f.completed)

    def test_resident_tools_work_without_adjacent_transport(self):
        f=fresh();self.assertIn('WashFace',f.ready_works());self.assertIn('ShampooHair',f.ready_works())
        with self.assertRaisesRegex(ContractError,'Already at'):
            f.begin_transport('robot','SUPPLY_ITEM','face_cleanser')
        self.assertFalse(f.claims);complete(f,'WashFace')

    def test_multiple_useful_preparations_and_human_self_supply(self):
        f=fresh();self.assertEqual(set(f.helpful_transports()),
            {('SUPPLY_ITEM','face_towel'),('SUPPLY_ITEM','night_clothes_bundle')})
        supply(f,'face_towel','human');supply(f,'night_clothes_bundle','robot')
        self.assertFalse(f.claims);self.assertIsNone(f.hands['human'])

    def test_no_tool_stealing_during_current_work(self):
        f=fresh();f.begin_work('WashFace','basin')
        with self.assertRaisesRegex(ContractError,'claimed'):
            f.begin_transport('robot','RETURN_ITEM','face_cleanser')
        with self.assertRaisesRegex(ContractError,'interrupt'):
            f.begin_transport('human','SUPPLY_ITEM','face_towel')

    def test_false_id_grasp_does_not_move_or_release_claim(self):
        f=fresh();f.begin_transport('robot','SUPPLY_ITEM','face_towel')
        with self.assertRaisesRegex(ContractError,'same-ID'):
            f.acknowledge_grasp('robot','face_towel',999,actual_grasp_id=999,grip_motion_verified=True)
        self.assertEqual(f.support['face_towel'],'linen_storage');self.assertIsNone(f.hands['robot'])

    def test_release_pose_repair_is_not_actual_transport(self):
        f=fresh();target=f.begin_transport('robot','SUPPLY_ITEM','face_towel');n=f.native_ids['face_towel']
        f.acknowledge_grasp('robot','face_towel',n,actual_grasp_id=n,grip_motion_verified=True)
        with self.assertRaisesRegex(ContractError,'pose repair'):
            f.acknowledge_release('robot','face_towel',n,target,empty_native_hand=True,
                current_support_verified=True,actual_carry_release_verified=True,corrected_pose_after_release=True)
        self.assertEqual(f.hands['robot'],'face_towel');self.assertIsNone(f.support['face_towel'])

    def test_face_and_hair_need_actual_bent_pose(self):
        for work in ('WashFace','ShampooHair'):
            f=fresh();f.begin_work(work,'basin')
            with self.assertRaisesRegex(ContractError,'bent-basin'):
                f.complete_work(replace(evidence(f,work),bent_basin_pose_verified=False))
            self.assertNotIn(work,f.completed)

    def test_drying_waits_for_all_basin_washing(self):
        f=fresh();supply(f,'face_towel');complete(f,'WashFace');complete(f,'ShampooHair')
        self.assertNotIn('TowelDry',f.ready_works());complete(f,'BrushTeeth')
        self.assertIn('TowelDry',f.ready_works())

    def test_no_timer_or_wrong_phase_order_success(self):
        f=fresh();f.begin_work('BrushTeeth','basin');e=evidence(f,'BrushTeeth')
        for bad in (replace(e,elapsed_native_seconds=0),replace(e,measured_motion_verified=False),
                    replace(e,phases=tuple(reversed(PHASES['BrushTeeth'])))):
            with self.assertRaises(ContractError):f.complete_work(bad)
        self.assertNotIn('BrushTeeth',f.completed)

    def test_used_towel_cannot_reenter_clean_supply(self):
        f=fresh();supply(f,'face_towel')
        for w in WORKS[:4]:complete(f,w)
        supply(f,'face_towel','human','RETURN_ITEM')
        with self.assertRaisesRegex(ContractError,'Used towel'):
            f.begin_transport('robot','SUPPLY_ITEM','face_towel')

    def test_hair_dryer_axis_is_part_of_work_evidence(self):
        f=fresh();supply(f,'face_towel')
        for w in WORKS[:4]:complete(f,w)
        f.begin_work('BlowDryHair','vanity')
        with self.assertRaisesRegex(ContractError,'nozzle'):
            f.complete_work(replace(evidence(f,'BlowDryHair'),dryer_air_axis_verified=False))

    def test_change_needs_visible_transition_after_release(self):
        f=fresh();supply(f,'face_towel');supply(f,'night_clothes_bundle')
        for w in WORKS[:6]:complete(f,w)
        f.begin_work('ChangeClothes','bedroom_change')
        with self.assertRaisesRegex(ContractError,'Visible'):
            f.complete_work(replace(evidence(f,'ChangeClothes'),visual_clothing_transition_verified=False))
        self.assertFalse(f.worn_representation_verified);self.assertNotIn('Sleep',f.ready_works())

    def test_terminal_uses_current_support_bed_visual_and_space(self):
        f=fresh();supply(f,'face_towel');supply(f,'night_clothes_bundle')
        for w in WORKS:complete(f,w)
        self.assertFalse(f.terminal(spatial_idle=True,all_native_grippers_empty=True,
            current_support_checks={i:True for i in ITEMS},current_worn_visual_verified=True,current_bed_rest_verified=True))
        supply(f,'face_towel','robot','RETURN_ITEM')
        args=dict(spatial_idle=True,all_native_grippers_empty=True,current_support_checks={i:True for i in ITEMS},
                  current_worn_visual_verified=True,current_bed_rest_verified=True)
        self.assertTrue(f.terminal(**args))
        for key in ('spatial_idle','current_worn_visual_verified','current_bed_rest_verified'):
            bad=dict(args);bad[key]=False;self.assertFalse(f.terminal(**bad))
        bad=dict(args);bad['current_support_checks']={i:i!='shampoo' for i in ITEMS};self.assertFalse(f.terminal(**bad))


if __name__=='__main__':unittest.main()
