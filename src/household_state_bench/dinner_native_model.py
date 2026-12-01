"""Paused native decision bridge; no simulator construction or oracle choice.

The native runner supplies actual clock, raw cameras and current macro guards.
No workflow snapshot, human policy, progress count or availability list is read.
"""
from copy import deepcopy
import json
import math
from pathlib import Path

from .dinner_model_input import CAMERA_FIELDS


def narrow_camera(record):
    """Explicitly select public camera geometry from a rich operator record."""
    return {key: deepcopy(value) for key, value in record.items() if key in CAMERA_FIELDS}


class DinnerNativeModelLoop:
    def __init__(self, output, *, port, model_root, region_anchors, native_clock,
                 max_decisions=64, model=None, protocol=None, exporter=None, protocol_version='v2'):
        if type(max_decisions) is not int or not 1 <= max_decisions <= 64:
            raise ValueError('Public Dinner decision budget must be in 1..64')
        from .dinner_qwen_policy import LocalDinnerQwen, load_inference_protocol
        if protocol_version not in ('v2', 'v3'):
            raise ValueError('Explicit native Dinner v2/v3 protocol required')
        selected_protocol = protocol if protocol is not None else load_inference_protocol(protocol_version)
        if selected_protocol.get('public_protocol_version') != protocol_version:
            raise ValueError('Injected native protocol differs from the bound version')
        if exporter is None:
            if protocol_version == 'v3':
                from .dinner_native_crop_input import export_dinner_native_crop_input
                exporter = export_dinner_native_crop_input
            else:
                from .dinner_composite_input import export_dinner_composite_input
                exporter = export_dinner_composite_input
        if protocol_version == 'v3' and getattr(exporter, 'public_protocol_version', None) != 'v3':
            raise ValueError('Native v3 requires an explicitly versioned native-v3 exporter')
        self.output = Path(output)
        self.samples = self.output/'model_inputs'
        self.samples.mkdir(exist_ok=False)
        self.clock, self.max_decisions = native_clock, max_decisions
        self.regions = {key: [float(v) for v in point] for key, point in region_anchors.items()}
        self.protocol = selected_protocol
        self.model = model if model is not None else LocalDinnerQwen(port, model_root=model_root)
        self.exporter, self.decisions = exporter, []

    @property
    def exhausted(self):
        return len(self.decisions) >= self.max_decisions

    def choose(self, *, tick, recorder, dispatcher, event_prefix_length, dispatch_kwargs):
        if self.exhausted or dispatcher.pending is not None:
            raise RuntimeError('No new decision during a pending choice or after the public budget')
        if type(tick) is not int or tick < 0 or type(event_prefix_length) is not int or event_prefix_length < 0:
            raise ValueError('Actual nonnegative native tick and pre-capture event prefix required')
        # Freeze the FULL completed own-ACK prefix before any camera call.
        own_prefix = dispatcher.feedback
        before = float(self.clock())
        if not math.isfinite(before) or before < 0:
            raise RuntimeError('Invalid actual native capture clock')
        packet = recorder.capture_for_model(tick=tick)
        if (float(self.clock()) != before or packet['tick'] != tick
                or packet['native_time_seconds'] != before):
            raise RuntimeError('Model capture changed the native clock or declared another instant')
        stove = packet['operator_stove_closeup']
        if stove is None:
            raise RuntimeError('Declared four-source condition has no selected fixed stove camera')
        capture = dict(frames=packet['frames'],
            cameras={view:narrow_camera(camera) for view,camera in packet['cameras'].items()},
            identity_positions=packet['identity_positions'])
        stove_capture = dict(frame=stove['image'], camera=narrow_camera(stove['camera']),
            tick=stove['tick'], native_time_seconds=stove['native_time_seconds'], frame_id=stove['frame_id'])
        info = dict(tick=tick, native_time_seconds=before, frame_id=packet['frame_id'],
            ack_id=event_prefix_length, same_simulation_tick=True, simulation_advanced=False,
            view_ticks={view:tick for view in ('bird','human','robot')},
            view_native_times={view:before for view in ('bird','human','robot')})
        index = len(self.decisions)
        sample = self.samples/('decision_%04d' % index)
        self.exporter(sample,capture,info,region_anchors=self.regions,
            own_ack_prefix=own_prefix,stove_capture=stove_capture,
            provenance=dict(source_run_id=self.output.name,ack_record_path=str(self.output/'robot_feedback.json')))
        record = self.model.choose(sample,own_prefix,self.protocol)
        if float(self.clock()) != before:
            raise RuntimeError('Inference advanced native time; preserve response as infrastructure error')
        if (record.get('status') != 'RESPONSE_RECEIVED' or record.get('model_request_sent') is not True
                or record.get('image_groups') != 3):
            raise RuntimeError('Unverified model response cannot drive a native action')
        result = dispatcher.dispatch(record['raw_text'],tick=tick,native_time_seconds=before,**dispatch_kwargs)
        decision = dict(index=index, sample=str(sample.relative_to(self.output)),tick=tick,
            native_time_seconds=before,raw_text=record['raw_text'],parse_error=record.get('parse_error'),
            image_groups=3,model_request_sent=True,inference_advanced_native_time=False,
            dispatch=deepcopy(result),wall_seconds=record.get('wall_seconds'))
        self.decisions.append(decision)
        self.save(dispatcher)
        return result

    def save(self, dispatcher):
        for filename,value in [('model_decisions.json',self.decisions),('robot_feedback.json',dispatcher.feedback)]:
            (self.output/filename).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')

