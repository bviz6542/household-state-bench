"""Hygiene-owned fail-closed wrapper over the shared measured-frame gate.

The superseded all-node-equality prototype is preserved in the canonical build
snapshot. A unique bounds match alone never supplies hygiene motion anchors.
"""
from .native_mesh_frames import bound_anchor, is_live_frame_binding, measure_native_mesh_frame, native_rows, rigid_inverse


class FrameBindingError(ValueError):
    def __init__(self,message,diagnostics):
        super().__init__(message);self.diagnostics=diagnostics


def measure_native_frame(obj,mesh_bytes,anchors=None,template_attributes=None,descriptor_binding=None):
    result=measure_native_mesh_frame(obj,mesh_bytes,anchors=anchors,
        template_attributes=template_attributes,descriptor_binding=descriptor_binding)
    if not is_live_frame_binding(result) or result.get('status')!='FRAME_BOUND' or result.get('FRAME_BOUND') is not True:
        raise FrameBindingError(result.get('failure',result['status']),result)
    if any(point is not None for point in (anchors or {}).values()) and result.get('anchor_ready') is not True:
        raise FrameBindingError('; '.join(result.get('anchor_errors',[])) or 'Actual validated anchors required',result)
    return result
