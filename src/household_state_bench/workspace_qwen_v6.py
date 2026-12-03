"""Opt-in original-Qwen27B controller on the interdependent V6 reference world.

No model is created here. The existing parent-owned client must be attached by
an admitted evaluation group. This adapter is not an executed model result.
"""
import json
from .workspace_qwen_v5 import QwenWorkspaceV5World
from .workspace_interdependent_v6 import InterdependentWorkspaceWorld


class QwenWorkspaceV6World(QwenWorkspaceV5World, InterdependentWorkspaceWorld):
    VIEWER_TITLE='Workspace clearance and handoff V6 | QWEN27B MODEL EVALUATION'
    INPUT_SCHEMA='workspace_interdependent_v6_qwen_input_v1'
    WAIT_NATIVE_SECONDS=1.
    REJECTED_PRECONDITIONS=QwenWorkspaceV5World.REJECTED_PRECONDITIONS|{
        'Work area occupied: clear the keyboard footprint before delivery'}
    INVALID_WAIT_DETAIL='Literal output rejected; 60 actual V6 control intervals (nominal 1 native second), no repair'
    WAIT_DETAIL='60 actual V6 control intervals (nominal 1 native second); measured native time retained'

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.wait_intervals=round(self.WAIT_NATIVE_SECONDS/self.dt)
        assert self.wait_intervals>0 and abs(self.wait_intervals*self.dt-self.WAIT_NATIVE_SECONDS)<1e-8
        config=json.loads((self.out/'run_config.json').read_text())
        config.update(model_adapter='workspace_qwen_v6',training=False,
            wait_intervals=self.wait_intervals,nominal_wait_native_seconds=self.WAIT_NATIVE_SECONDS)
        self.write('run_config.json',config)
