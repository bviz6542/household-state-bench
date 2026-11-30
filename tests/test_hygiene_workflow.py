import json
import unittest
from household_state_bench.hygiene_workflow import HygieneWorkflow, ContractError, ITEMS, MAP
from household_state_bench.hygiene_protocol import parse_action, prompt, public_catalog, SUPPORT_CATALOG, export_inputs


def measurement(flow, actor, item, **fields):
    return dict(measurement_source='native_adapter', actor=actor, native_id=flow.ids[item],
                same_id_verified=True, **fields)


def transport(flow, item, action='SUPPLY_ITEM', actor='robot'):
    target=flow.begin_transport(actor,action,item)
    flow.ack_grasp(actor,item,measurement(flow,actor,item,grasp_verified=True))
    flow.ack_release(actor,item,target,measurement(flow,actor,item,released=True,hand_empty=True,
                                                support_verified=True,support_id=target))


def phase(flow, name, item=None):
    evidence=dict(measurement_source='native_adapter',actor='human',phase=name,samples=12,
                  hand_path_length_m=.2,max_target_error_m=.01,declared_tolerance_m=.025,
                  work_pose_valid=True,trajectory_complete=True)
    if item:evidence['native_id']=flow.ids[item]
    flow.commit_phase(name,evidence)


def held_use(flow,item,name,target=None):
    flow.claim_use(item)
    flow.ack_grasp('human',item,measurement(flow,'human',item,grasp_verified=True))
    phase(flow,name,item)
    target=target or MAP[item][1]
    flow.ack_release('human',item,target,measurement(flow,'human',item,released=True,hand_empty=True,
                                                  support_verified=True,support_id=target))
    if item!='face_towel':flow.finish_use(item)


class HygieneTests(unittest.TestCase):
    def setUp(self):self.f=HygieneWorkflow(dict(zip(ITEMS,range(100,106))))
    def supply_all(self):
        for item in ITEMS:transport(self.f,item)
    def test_duplicate_native_identity_rejected(self):
        with self.assertRaises(ContractError):HygieneWorkflow(dict.fromkeys(ITEMS,12))
    def test_brush_robot_direct_rest_and_human_fallback(self):
        transport(self.f,'toothbrush',actor='human')
        self.assertEqual(self.f.support['toothbrush'],'brush_rest_home')
        self.assertEqual(self.f.releases['toothbrush']['actor'],'human')
        self.assertIsNone(self.f.hands['human'])
    def test_source_brush_cannot_dispense_or_start_oral_work(self):
        transport(self.f,'toothpaste');transport(self.f,'rinse_cup')
        with self.assertRaises(ContractError):self.f.begin_work('BrushTeeth')
    def test_supported_brush_reservation_not_second_grasp(self):
        self.supply_all();self.f.begin_work('BrushTeeth');self.f.claim_use('toothpaste')
        self.f.ack_grasp('human','toothpaste',measurement(self.f,'human','toothpaste',grasp_verified=True))
        self.assertEqual(self.f.support['toothbrush'],'brush_rest_home')
        with self.assertRaises(ContractError):self.f.claim_use('toothbrush')
        with self.assertRaises(ContractError):self.f.begin_transport('robot','RETURN_ITEM','toothbrush')
    def test_wrong_native_id_cannot_commit_transport(self):
        self.f.begin_transport('robot','SUPPLY_ITEM','toothbrush')
        e=measurement(self.f,'robot','toothbrush',grasp_verified=True);e['native_id']=999
        with self.assertRaises(ContractError):self.f.ack_grasp('robot','toothbrush',e)
        self.assertIsNone(self.f.hands['robot'])
        zero=HygieneWorkflow(dict(zip(ITEMS,range(6))))
        zero.begin_transport('robot','SUPPLY_ITEM','toothbrush')
        e=measurement(zero,'robot','toothbrush',grasp_verified=True);e['native_id']=False
        with self.assertRaises(ContractError):zero.ack_grasp('robot','toothbrush',e)
    def test_wrong_support_release_does_not_move_item(self):
        self.f.begin_transport('robot','SUPPLY_ITEM','toothbrush')
        self.f.ack_grasp('robot','toothbrush',measurement(self.f,'robot','toothbrush',grasp_verified=True))
        with self.assertRaises(ContractError):self.f.ack_release('robot','toothbrush','oral_prep_stage',
          measurement(self.f,'robot','toothbrush',released=True,hand_empty=True,support_verified=True,support_id='oral_prep_stage'))
        self.assertEqual(self.f.hands['robot'],'toothbrush')
    def test_unused_towel_returns_linen_without_marking_used(self):
        transport(self.f,'face_towel');transport(self.f,'face_towel','RETURN_ITEM')
        self.assertEqual(self.f.support['face_towel'],'bedroom_linen_home')
        self.assertNotIn('face_towel',self.f.used);self.assertFalse(self.f.terminal())
    def test_face_order_and_timer_only_rejected(self):
        self.supply_all()
        with self.assertRaises(ContractError):self.f.begin_work('DryFace')
        self.f.begin_work('WashFace');self.f.claim_use('face_cleanser')
        with self.assertRaises(ContractError):self.f.commit_phase('cleanser_dispense',dict(elapsed_seconds=10))
        self.assertNotIn('cleanser_dispense',self.f.phases)
    def test_adaptive_policy_uses_other_available_work(self):
        transport(self.f,'face_cleanser')
        self.assertEqual(self.f.ready_work('oral_first_if_available'),'WashFace')
        help_set=self.f.private_helpful_actions()
        self.assertIn(('SUPPLY_ITEM','face_towel'),help_set)
        self.assertIn(('SUPPLY_ITEM','moisturizer'),help_set)
    def test_full_phase_ack_contract_and_current_terminal(self):
        self.supply_all();f=self.f
        f.begin_work('BrushTeeth')
        held_use(f,'toothpaste','toothpaste_dispense');held_use(f,'toothbrush','brush_strokes');held_use(f,'rinse_cup','rinse')
        f.commit_work('BrushTeeth')
        f.begin_work('WashFace');f.claim_use('face_cleanser');phase(f,'cleanser_dispense','face_cleanser');f.finish_use('face_cleanser')
        phase(f,'face_rub');f.commit_work('WashFace')
        f.begin_work('DryFace');f.claim_use('face_towel')
        with self.assertRaises(ContractError):f.begin_transport('robot','RETURN_ITEM','face_towel')
        held_use(f,'face_towel','towel_dry','used_towel_stage');f.commit_work('DryFace')
        self.assertEqual(f.return_target('face_towel'),'used_towel_receiver')
        f.begin_work('Moisturize');f.claim_use('moisturizer');phase(f,'moisturizer_dispense','moisturizer');f.finish_use('moisturizer')
        transport(f,'moisturizer','RETURN_ITEM')  # Early return during actual hand application is legal.
        phase(f,'lotion_rub');f.commit_work('Moisturize')
        for item in ITEMS:
            if f.support[item]!=MAP[item][3]:transport(f,item,'RETURN_ITEM')
        self.assertTrue(f.terminal());self.assertFalse(f.claims)
    def test_public_prompt_static_full_map_without_private_variant(self):
        text=prompt()
        for item in ITEMS:
            self.assertIn(item,text)
            for location in MAP[item]:self.assertIn(location,text)
        for forbidden in ('oral_first_if_available','face_chain_preferred','completed_count','GT','selected_policy'):
            self.assertNotIn(forbidden,text)
        self.assertEqual(len(public_catalog()),6)
        for region in SUPPORT_CATALOG:self.assertIn(region,text)
    def test_hygiene_membership_cannot_leak_through_generic_caption_whitelist(self):
        with self.assertRaisesRegex(ValueError,'membership'):
            export_inputs('not_created',{},dict(current_objects=[dict(id='face_towel',inside='private_goal')]))
    def test_static_parser_no_repair_or_private_mask(self):
        self.assertEqual(parse_action('RETURN_ITEM face_towel'),('RETURN_ITEM','face_towel'))
        for bad in ('SUPPLY_ITEM unknown','WAIT\nSUPPLY_ITEM toothpaste','think: WAIT','SUPPLY_ITEM toothpaste extra'):
            with self.assertRaises(ValueError):parse_action(bad)


if __name__=='__main__':unittest.main()
