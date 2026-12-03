"""Current-space clearance couples preparation to seated work; no oracle input."""
import math
from .workspace_seated_flow_v4 import SeatedWorkspaceWorkflow, ITEMS, DESTINATIONS


class InterdependentWorkspaceWorkflow(SeatedWorkspaceWorkflow):
    def __init__(self, private_policy='prepare_first', durations=None):
        super().__init__(private_policy)
        self.durations = dict(save_session=18., resume_work=10.) if durations is None else dict(durations)
        if set(self.durations) != {'save_session','resume_work'} or any(
                type(x) not in (int,float) or not math.isfinite(x) or x <= 0 for x in self.durations.values()):
            raise ValueError('Two finite actual work durations required')

    def validate(self, obs):
        super().validate(obs)
        if type(obs.get('keyboard_slot_clear')) is not bool:
            raise ValueError('Actual current work-slot geometry required')
        return obs

    def help_set(self, obs):
        self.validate(obs)
        result=[]
        for key in ITEMS:
            source = obs['supports'][key] in ('old_desk','new_desk') if key=='usb_cable' else obs['supports'][key]=='old_desk'
            if (source and self.ready(key) and key not in self.claims and obs['held_by'][key]is None
                    and obs['stable'][key] and not(self.work and self.work['item']==key)
                    and (key!='keyboard' or obs['keyboard_slot_clear'])):
                result.append(('MOVE',key,DESTINATIONS[key]))
        return result or [('WAIT',)]

    def claim(self, actor, item, obs):
        self.validate(obs)
        if item=='keyboard' and not obs['keyboard_slot_clear']:
            raise ValueError('Work area occupied: clear the keyboard footprint before delivery')
        if item=='usb_cable' and obs['supports'][item]=='new_desk':
            if actor not in ('human','robot') or item in self.claims or any(c['actor']==actor for c in self.claims.values()):
                raise ValueError('Actor/item already owned or unknown')
            if actor in obs['held_by'].values() or obs['held_by'][item]is not None or not obs['stable'][item]:
                raise ValueError('Actual released stable cable required')
            if actor=='human'and(self.work or not obs['human_hands_free']):raise ValueError('Human busy')
            self.claims[item]=dict(actor=actor,native_id=self.native_ids[item],grasped=False)
            self.emit('transport_claim',actor=actor,item=item,actual_source='new_desk_work_area')
            return
        return super().claim(actor,item,obs)

    def work_enabled(self, kind, obs, require_reach=True):
        if kind=='connect_dock':return False
        if kind=='resume_work':
            self.validate(obs)
            if not obs['keyboard_slot_clear']:return False
            # V6 combines setup and starting work in one sustained seated task.
            # Do not inject a fabricated dock ACK into the historical V4 set.
            if kind in self.completed_work or 'save_session'not in self.completed_work:return False
            return (obs['human_hands_free'] and (not require_reach or obs['human_reach_valid'])
                and all(obs['supports'][key]=='new_desk'and obs['stable'][key]
                    and obs['held_by'][key]is None and key not in self.claims
                    for key in ('laptop','keyboard','mouse','usb_dock')))
        return super().work_enabled(kind,obs,require_reach)

    def complete(self, obs):
        self.validate(obs)
        return (not self.work and not self.claims and obs['both_hands_free']
            and self.completed_work=={'save_session','resume_work'} and obs['keyboard_slot_clear']
            and all(obs['supports'][k]==DESTINATIONS[k]and obs['stable'][k]
                    and obs['held_by'][k]is None for k in ITEMS))
