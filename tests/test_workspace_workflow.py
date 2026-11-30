from copy import deepcopy
import unittest

from household_state_bench.workspace_workflow import WorkspaceWorkflow, ITEMS, WORK_ITEM, DESTINATIONS, parse_action


def initial(flow):
    flow.bind(dict(zip(ITEMS,range(10,14))))
    return dict(supports=dict.fromkeys(ITEMS,'old_desk'),held_by=dict.fromkeys(ITEMS,None),
                stable=dict.fromkeys(ITEMS,True),native_ids=dict(flow.native_ids),human_hands_free=True,
                both_hands_free=True,human_reach_valid=True)


def work(flow,obs,kind):
    flow.start_work(kind,obs);flow.advance(flow.durations[kind],obs);flow.commit_work(obs,motion_ack(flow))


def motion_ack(flow):
    item=flow.work['item']
    return dict(measurement_source='native_adapter',actor='human',item=item,native_id=flow.native_ids[item],
                samples=5,max_joint_component_change=.02,max_native_link_rotation_change=.03)


def move(flow,obs,item,actor='robot'):
    flow.claim(actor,item,obs);flow.ack_grasp(actor,item,flow.native_ids[item],True)
    obs['supports'][item]=DESTINATIONS[item]
    flow.ack_release(actor,item,flow.native_ids[item],obs)


class WorkspaceContractTests(unittest.TestCase):
    def setUp(self):self.flow=WorkspaceWorkflow();self.obs=initial(self.flow)

    def test_multiple_initial_help_choices_and_not_oracle_unique(self):
        self.assertEqual(set(self.flow.help_set(self.obs)),{('MOVE','keyboard','new_desk'),('MOVE','mouse','new_desk')})

    def test_preparation_is_a_real_causal_transport_gate(self):
        with self.assertRaises(ValueError):self.flow.claim('robot','laptop',self.obs)
        work(self.flow,self.obs,'prepare_laptop');self.flow.claim('robot','laptop',self.obs)

    def test_timer_cannot_commit_and_native_ack_cannot_skip_duration(self):
        self.flow.start_work('prepare_laptop',self.obs)
        with self.assertRaises(ValueError):self.flow.commit_work(self.obs,True)
        self.flow.advance(6,self.obs);self.assertNotIn('prepare_laptop',self.flow.completed_work)
        with self.assertRaises(ValueError):self.flow.commit_work(self.obs,False)
        self.flow.commit_work(self.obs,motion_ack(self.flow))

    def test_static_native_pose_or_bool_ACK_cannot_commit_after_timer_due(self):
        self.flow.start_work('prepare_laptop',self.obs);self.flow.advance(6,self.obs)
        with self.assertRaises(ValueError):self.flow.commit_work(self.obs,True)
        for field in ('max_joint_component_change','max_native_link_rotation_change'):
            ack=motion_ack(self.flow);ack[field]=0.
            with self.assertRaises(ValueError):self.flow.commit_work(self.obs,ack)
        ack=motion_ack(self.flow);ack['native_id']=True
        with self.assertRaises(ValueError):self.flow.commit_work(self.obs,ack)
        self.assertEqual(self.flow.completed_work,set())
        self.assertIsNotNone(self.flow.work)
        self.flow.commit_work(self.obs,motion_ack(self.flow))

    def test_invalid_reach_cancels_without_success(self):
        self.flow.start_work('prepare_laptop',self.obs);self.obs['human_reach_valid']=False
        self.assertFalse(self.flow.advance(6,self.obs));self.assertIsNone(self.flow.work)
        self.assertEqual(self.flow.completed_work,set())

    def test_working_item_lease_and_other_actor_parallel_transport(self):
        self.flow.start_work('prepare_laptop',self.obs)
        self.flow.claim('robot','keyboard',self.obs)
        with self.assertRaises(ValueError):self.flow.claim('human','mouse',self.obs)

    def test_conflicting_claim_is_not_replaced(self):
        self.flow.claim('robot','keyboard',self.obs);before=deepcopy(self.flow.claims)
        with self.assertRaises(ValueError):self.flow.claim('human','keyboard',self.obs)
        self.assertEqual(self.flow.claims,before)

    def test_wrong_id_or_failed_grasp_keeps_claim_uncommitted(self):
        self.flow.claim('robot','keyboard',self.obs)
        for native,actual in [(999,True),(11,False)]:
            with self.assertRaises(ValueError):self.flow.ack_grasp('robot','keyboard',native,actual)
        self.assertFalse(self.flow.claims['keyboard']['grasped'])

    def test_release_requires_grasp_released_support_and_same_id(self):
        self.flow.claim('robot','keyboard',self.obs)
        with self.assertRaises(ValueError):self.flow.ack_release('robot','keyboard',11,self.obs)
        self.flow.ack_grasp('robot','keyboard',11,True)
        with self.assertRaises(ValueError):self.flow.ack_release('robot','keyboard',11,self.obs)
        self.assertIn('keyboard',self.flow.claims)
        self.obs['supports']['keyboard']='new_desk';self.flow.ack_release('robot','keyboard',11,self.obs)

    def test_same_native_id_entire_run_no_variant_shortcut(self):
        self.obs['native_ids']['laptop']=99
        with self.assertRaises(ValueError):self.flow.validate(self.obs)

    def test_installs_need_actual_arrival_and_preparation(self):
        with self.assertRaises(ValueError):self.flow.start_work('install_keyboard',self.obs)
        work(self.flow,self.obs,'prepare_laptop')
        with self.assertRaises(ValueError):self.flow.start_work('install_keyboard',self.obs)
        move(self.flow,self.obs,'keyboard');work(self.flow,self.obs,'install_keyboard')

    def test_private_priority_uses_available_arrival_not_hidden_next_item(self):
        f=WorkspaceWorkflow('available_peripheral');o=initial(f);work(f,o,'prepare_laptop');move(f,o,'mouse')
        self.assertEqual(f.human_choice(o)['work_kind'],'install_mouse')
        self.assertNotIn('policy',f.human_choice(o))

    def test_cleanup_not_available_before_actual_work_verification(self):
        with self.assertRaises(ValueError):self.flow.claim('robot','usb_cable',self.obs)

    def test_full_current_terminal_requires_physical_cleanup_and_no_held(self):
        work(self.flow,self.obs,'prepare_laptop')
        for item in ('keyboard','mouse','laptop'):move(self.flow,self.obs,item)
        for kind in ('install_keyboard','install_mouse','configure_laptop','typing'):work(self.flow,self.obs,kind)
        self.assertFalse(self.flow.complete(self.obs))
        move(self.flow,self.obs,'usb_cable');self.assertTrue(self.flow.complete(self.obs))
        self.obs['supports']['mouse']='old_desk';self.assertFalse(self.flow.complete(self.obs))

    def test_malformed_observations_and_nonfinite_time_do_not_mutate(self):
        for bad in (True,0,-1,float('nan')):
            with self.assertRaises(ValueError):self.flow.advance(bad,self.obs)
        self.assertEqual(self.flow.time,0)
        o=deepcopy(self.obs);o['held_by']['laptop']='human'
        with self.assertRaises(ValueError):self.flow.validate(o)

    def test_static_grammar_never_filters_not_ready_choices(self):
        self.assertEqual(parse_action('MOVE laptop new_desk'),('MOVE','laptop','new_desk'))
        self.assertEqual(parse_action('WAIT'),('WAIT',))
        for text in ('MOVE laptop old_desk','MOVE usb_cable new_desk','WAIT\nMOVE laptop new_desk','PACK laptop'):
            with self.assertRaises(ValueError):parse_action(text)


if __name__=='__main__':unittest.main()
