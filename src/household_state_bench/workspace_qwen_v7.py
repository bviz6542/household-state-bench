"""Same original Qwen controller and public inputs on the V7 dock-route repair."""
import json
from .workspace_qwen_v6 import QwenWorkspaceV6World
from .workspace_dock_route_v7 import DockRouteWorkspaceWorld


class QwenWorkspaceV7World(QwenWorkspaceV6World, DockRouteWorkspaceWorld):
    VIEWER_TITLE = 'Workspace dock approach V7b | QWEN27B MODEL EVALUATION'
    INPUT_SCHEMA = 'workspace_dock_route_v7b_qwen_input_v1'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        config = json.loads((self.out / 'run_config.json').read_text())
        config['model_adapter'] = 'workspace_qwen_v7b'
        self.write('run_config.json', config)
