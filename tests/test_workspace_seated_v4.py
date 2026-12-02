import unittest
from household_state_bench.workspace_seated_flow_v4 import SeatedWorkspaceWorkflow,ITEMS,DESTINATIONS


def state():
    return dict(supports=dict.fromkeys(ITEMS,'old_desk'),held_by=dict.fromkeys(ITEMS,None),
        stable=dict.fromkeys(ITEMS,True),native_ids={k:i for i,k in enumerate(ITEMS)},human_hands_free=True,both_hands_free=True,human_reach_valid=True)


class SeatedWorkflowBoundaries(unittest.TestCase):
    def setUp(self):
        self.obs=state();self.flow=SeatedWorkspaceWorkflow();self.flow.bind(self.obs['native_ids'])

    def transport(self,actor,item):
        f,o=self.flow,self.obs;f.claim(actor,item,o);f.ack_grasp(actor,item,o['native_ids'][item],True)
        o['supports'][item]=DESTINATIONS[item];f.ack_release(actor,item,o['native_ids'][item],o)

    def work(self,kind):
        f,o=self.flow,self.obs;f.start_work(kind,o);f.advance(f.durations[kind],o)
        f.commit_work(o,dict(measurement_source='native_adapter',actor='human',item=f.work['item'],native_id=f.work['native_id'],samples=20,max_joint_component_change=.02,max_native_link_rotation_change=.02))

    def test_cable_can_be_cleared_before_saving_for_either_actor(self):
        self.transport('robot','usb_cable')
        self.assertFalse(self.flow.completed_work)
        f=SeatedWorkspaceWorkflow();o=state();f.bind(o['native_ids']);f.claim('human','usb_cable',o)
        self.assertEqual(f.claims['usb_cable']['actor'],'human')
        with self.assertRaises(ValueError):f.claim('robot','usb_cable',o)

    def test_dock_and_peripherals_have_multiple_valid_help_actions(self):
        options=self.flow.help_set(self.obs)
        for item in('keyboard','mouse','usb_dock','usb_cable'):self.assertIn(('MOVE',item,DESTINATIONS[item]),options)
        self.assertNotIn(('MOVE','laptop','new_desk'),options)

    def test_connection_and_seated_resume_require_actual_arrived_devices(self):
        self.work('save_session');self.transport('human','laptop')
        self.assertFalse(self.flow.work_enabled('connect_dock',self.obs))
        self.transport('robot','usb_dock');self.work('connect_dock')
        self.assertFalse(self.flow.work_enabled('resume_work',self.obs))
        self.transport('robot','keyboard');self.transport('human','mouse')
        self.work('resume_work');self.assertFalse(self.flow.complete(self.obs))
        self.transport('robot','usb_cable');self.assertTrue(self.flow.complete(self.obs))
        self.obs['held_by']['mouse']='robot';self.obs['supports']['mouse']=None;self.obs['both_hands_free']=False
        self.assertFalse(self.flow.complete(self.obs))

    def test_timer_and_static_touch_do_not_acknowledge_human_work(self):
        self.flow.start_work('save_session',self.obs);self.flow.advance(3.,self.obs)
        with self.assertRaises(ValueError):self.flow.commit_work(self.obs,True)
        with self.assertRaises(ValueError):self.flow.commit_work(self.obs,dict(measurement_source='native_adapter',actor='human',item='laptop',native_id=self.obs['native_ids']['laptop'],samples=30,max_joint_component_change=0.,max_native_link_rotation_change=0.))

    def test_versioned_snapshot_accepts_v4_and_rejects_unknown_fields(self):
        from household_state_bench.workspace_seated_state_v4 import flow_digest
        from household_state_bench.workspace_workflow import WorkspaceWorkflow
        self.assertEqual(flow_digest(self.flow),flow_digest(self.flow))
        with self.assertRaises(RuntimeError):flow_digest(WorkspaceWorkflow())
        self.flow.undeclared_mutable=[]
        with self.assertRaises(RuntimeError):flow_digest(self.flow)

    def test_swapped_allocations_have_same_ultimate_goal_in_cpu_contract(self):
        # This checks ACK semantics/capability, not native reach feasibility.
        for swapped in(False,True):
            self.setUp();self.work('save_session')
            for item in('laptop','usb_dock','keyboard','mouse','usb_cable'):
                actor=('robot'if item=='laptop'else'human')if swapped else('human'if item=='laptop'else'robot')
                self.transport(actor,item)
            self.work('connect_dock');self.work('resume_work')
            self.assertTrue(self.flow.complete(self.obs))


if __name__=='__main__':unittest.main()
