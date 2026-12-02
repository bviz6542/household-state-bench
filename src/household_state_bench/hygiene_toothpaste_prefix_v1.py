"""One declared literal toothpaste delivery prefix; not a full task reference."""
from household_state_bench.hygiene_task_driver import HygieneTaskDriver

class ToothpasteReleasePrefix(HygieneTaskDriver):
    def choose_robot(self):
        if not getattr(self,'literal_issued',False):
            self.literal_issued=True
            self.start_robot('SUPPLY_ITEM toothpaste')
        else:
            self.actions[0]='WAIT literal prefix already issued'

    def run(self):
        if self.w.plan['mode']!='reference' or self.client is not None:
            raise RuntimeError('Literal prefix is model-free, not a Qwen response')
        if self.w.plan.get('execution_scope')!='ONE_LITERAL_TOOTHPASTE_RELEASE_PREFIX':
            raise RuntimeError('Explicit incomplete-task prefix scope required')
        while self.w.tick<self.budget:
            self.schedule()
            for uid in (0,1):
                if uid not in self.jobs:
                    self.actions[uid]='WAIT';continue
                try:next(self.jobs[uid])
                except StopIteration:
                    del self.jobs[uid];self.actions[uid]='WAIT';self.access[uid]=None
                    if uid==0 and self.robot_job:
                        raise RuntimeError('Robot command ended without captured delivery checkpoint')
            self.sync_held();self.w.step();self.sync_held()
            self.w.capture_frame(self.actions[0],self.phase or self.actions[1])
            ack=[e for e in self.w.events if e['kind']=='native_transport_ack' and e.get('actor')=='robot' and e.get('item')=='toothpaste']
            if not ack:continue
            if len(ack)!=1:raise RuntimeError('Exactly one literal delivery ACK required')
            native_id=int(self.w.items['toothpaste'].object_id)
            grasps=[e for e in self.w.events if e['kind']=='native_grasp_ack' and e.get('actor')=='robot' and e.get('item')=='toothpaste']
            releases=[e for e in self.w.events if e['kind']=='native_release_ack' and e.get('actor')=='robot' and e.get('item')=='toothpaste']
            slots=[dict(uid=u,index=i,held_id=int(g.snap_idx) if g.is_grasped else None) for u,i,g in self.all_grasps()]
            current=self.flow.support['toothpaste']=='oral_prep_stage' and self.w.supported('toothpaste','oral_prep_stage')
            robot_free=all(x['held_id'] is None for x in slots if x['uid']==0)
            passed=(len(grasps)==len(releases)==1 and grasps[0]['native_id']==releases[0]['native_id']==native_id
                    and ack[0]['native_id']==native_id and current and robot_free
                    and self.flow.claims.get('toothpaste') is None and self.flow.hands['robot'] is None)
            result=dict(status='TOOTHPASTE_RELEASE_PREFIX_PASS' if passed else 'PREFIX_FAILED',
                probe_success=bool(passed),tick=self.w.tick,native_time_seconds=float(self.w.sim.get_world_time()),
                literal='SUPPLY_ITEM toothpaste',literal_commands=1,model_calls=0,
                native_id=native_id,grasp_ACKs=grasps,release_ACKs=releases,transport_ACKs=ack,
                current_support_verified=bool(current),robot_all_slots_empty=robot_free,actual_slots=slots,
                pending_jobs=list(self.jobs),claims=dict(self.flow.claims),
                full_task_terminal=False,full_command_postrelease_park_completed=False,
                scope='Stop at first current supported release checkpoint, before next human schedule; normal internal robot park/human future are outside this prefix')
            self.w.current_terminal_verified=False
            self.w.write('toothpaste_prefix_terminal.json',result)
            if not passed:raise RuntimeError('Current same-ID release prefix failed')
            return result
        raise RuntimeError('Literal toothpaste release prefix budget exhausted')
