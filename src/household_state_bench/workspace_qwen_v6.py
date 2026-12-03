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

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        config=json.loads((self.out/'run_config.json').read_text())
        config.update(model_adapter='workspace_qwen_v6',training=False)
        self.write('run_config.json',config)
