"""One literal robot delivery and one naturally selected human supply handoff."""
from .hygiene_task_driver import HygieneTaskDriver


class HygieneAccessPrefix(HygieneTaskDriver):
    def choose_robot(self):
        if not getattr(self,'literal_issued',False):
            self.literal_issued=True;self.start_robot('SUPPLY_ITEM toothpaste')
        else:self.actions[0]='WAIT one literal already issued'

    def run(self):
        if self.w.plan['mode']!='reference' or self.client is not None or self.w.plan.get('execution_scope')!='ACCESS_TRANSFER_AND_HANDOFF_PREFIX':
            raise RuntimeError('One explicit model-free access handoff prefix required')
        while self.w.tick<self.budget:
            self.schedule();self.spatial.step_jobs()
            self.sync_held();self.w.step();self.sync_held();self.spatial.record_step()
            self.w.capture_frame(self.actions[0],self.phase or self.actions[1])
            robot=[x for x in self.spatial.completed if x['uid']==0 and x['operation']=='SUPPLY_ITEM' and x['item']=='toothpaste']
            human=[x for x in self.spatial.completed if x['uid']==1 and x['operation']=='SUPPLY_ITEM']
            if not robot or not human or self.jobs or not self.spatial.idle():continue
            delivered=human[0]['item']
            releases=[e for e in self.w.events if e['kind']=='native_release_ack']
            robot_release=[e for e in releases if e['actor']=='robot' and e['item']=='toothpaste']
            human_release=[e for e in releases if e['actor']=='human' and e['item']==delivered]
            yields=[e for e in self.w.events if e['kind']=='spatial_clear_ack' and e['purpose']=='idle_occupant_yield' and e['uid']==1]
            from .hygiene_workflow import MAP
            current=self.flow.support['toothpaste']=='oral_prep_stage' and self.w.supported('toothpaste','oral_prep_stage')
            current_human=self.flow.support[delivered]==MAP[delivered][1] and self.w.supported(delivered,MAP[delivered][1])
            slots=[dict(uid=u,index=i,held_id=int(g.snap_idx) if g.is_grasped else None) for u,i,g in self.all_grasps()]
            passed=(len(robot)==1 and len(robot_release)==1 and len(human_release)>=1 and bool(yields)
                    and any(y['end_tick']>y['start_tick'] for y in yields) and current and current_human
                    and all(x['held_id'] is None for x in slots) and not self.flow.claims and self.spatial.idle())
            result=dict(status='ACCESS_TRANSFER_HANDOFF_PREFIX_PASS' if passed else 'PREFIX_FAILED',
                probe_success=bool(passed),tick=self.w.tick,native_time_seconds=float(self.w.sim.get_world_time()),
                literal='SUPPLY_ITEM toothpaste',literal_commands=1,model_calls=0,
                toothpaste_native_id=int(self.w.items['toothpaste'].object_id),
                naturally_selected_human_supply=delivered,human_native_id=int(self.w.items[delivered].object_id),
                robot_release_ACKs=robot_release,human_release_ACKs=human_release,idle_human_yield_ACKs=yields,
                current_toothpaste_support=bool(current),current_human_supplied_support=bool(current_human),
                actual_slots=slots,spatial_idle=self.spatial.idle(),pending_jobs=list(self.jobs),
                claims=dict(self.flow.claims),full_task_terminal=False,
                scope='Only current tool transfer, actual park/standby and spatial handoff; no forced human tool order or full hygiene task success')
            self.w.current_terminal_verified=False;self.w.write('access_prefix_terminal.json',result)
            if not passed:raise RuntimeError('Current access transfer/handoff prefix failed')
            return result
        raise RuntimeError('Access transfer/handoff prefix budget exhausted')
