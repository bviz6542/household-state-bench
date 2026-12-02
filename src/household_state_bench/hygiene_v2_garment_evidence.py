"""Validate saved native garment pixels; importing creates no renderer or Env.

The native owner supplies paused-state metadata and RGB/object-ID ``.npy``
captures from one actual camera render. This helper checks those saved payloads,
not their renderer origin. It never accepts rays, file hashes alone, GT labels or
an old success flag as visibility evidence. Native sensor/remapping/capture is a
separate, explicitly reviewed adapter responsibility.
"""
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path

PARTS = ('torso', 'left_upper_arm', 'right_upper_arm', 'left_thigh',
         'right_thigh', 'left_shin', 'right_shin')


class GarmentEvidenceBlocked(RuntimeError):
    pass


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _array(value, shape=None):
    import numpy as np
    a = np.asarray(value)
    if a.dtype.kind not in 'iuf' or not np.isfinite(a).all() or (shape and a.shape != shape):
        raise GarmentEvidenceBlocked('Actual finite numeric pose/camera data required')
    return a.astype(float)


def _rigid(value):
    import numpy as np
    a = _array(value, (4, 4))
    if (not np.allclose(a[3], [0,0,0,1], atol=1e-5, rtol=0)
            or not np.allclose(a[:3,:3].T @ a[:3,:3], np.eye(3), atol=1e-5, rtol=0)
            or not math.isclose(float(np.linalg.det(a[:3,:3])), 1., abs_tol=1e-5)):
        raise GarmentEvidenceBlocked('Actual rigid world/bone transforms required')
    return a


def _state(value):
    if not isinstance(value, dict) or not {'tick','native_time_seconds','human_native_id','human_world','human_joints'} <= set(value):
        raise GarmentEvidenceBlocked('Actual complete current-state readback required')
    if (type(value.get('tick')) is not int or value['tick'] < 0
            or not _number(value.get('native_time_seconds')) or value['native_time_seconds'] < 0
            or type(value.get('human_native_id')) is not int or value['human_native_id'] < 0):
        raise GarmentEvidenceBlocked('Actual current tick/time/human ID required')
    body = _rigid(value['human_world'])
    joints = _array(value['human_joints'])
    if joints.ndim != 1 or not joints.size:
        raise GarmentEvidenceBlocked('Actual current human joint readback required')
    return dict(tick=value['tick'], native_time_seconds=value['native_time_seconds'],
                human_native_id=value['human_native_id'], human_world=body.tolist(),
                human_joints=joints.tolist())


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _same_pose(a, b):
    import numpy as np
    return (a['human_native_id'] == b['human_native_id']
            and np.allclose(a['human_world'], b['human_world'], atol=1e-5, rtol=0)
            and len(a['human_joints']) == len(b['human_joints'])
            and np.allclose(a['human_joints'], b['human_joints'], atol=1e-5, rtol=0))


def _view(value):
    import numpy as np
    if not isinstance(value, dict) or not {'state','camera','rgb_npy','object_ids_npy'} <= set(value):
        raise GarmentEvidenceBlocked('Actual saved RGB/object-ID capture and metadata missing')
    if (value.get('measurement_source') != 'native_render_object_id'
            or value.get('id_encoding') != 'native_object_id'
            or not isinstance(value.get('sensor_uuid'), str) or not value['sensor_uuid']):
        raise GarmentEvidenceBlocked('Actual native RGB/object-ID capture required; rays and hashes are insufficient')
    state = _state(value['state'])
    before, after = value.get('capture_time_before'), value.get('capture_time_after')
    if not _number(before) or not _number(after) or before != after or before != state['native_time_seconds']:
        raise GarmentEvidenceBlocked('RGB and object-ID captures must share one paused native state')
    if not isinstance(value['camera'], dict) or not {'world','projection'} <= set(value['camera']):
        raise GarmentEvidenceBlocked('Actual camera world/projection readback required')
    camera = dict(world=_rigid(value['camera']['world']).tolist(),
                  projection=_array(value['camera']['projection'], (4, 4)).tolist())
    files = {}
    arrays = {}
    for kind in ('rgb', 'object_ids'):
        path = Path(value[kind + '_npy']).resolve()
        if not path.is_file():
            raise GarmentEvidenceBlocked('Actual saved raw render array missing: ' + kind)
        raw = path.read_bytes()
        try:
            arrays[kind] = np.load(io.BytesIO(raw), allow_pickle=False)
        except Exception as error:
            raise GarmentEvidenceBlocked('Actual nonpickle raw render array required') from error
        files[kind] = dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest())
    rgb, ids = arrays['rgb'], arrays['object_ids']
    if (not isinstance(rgb, np.ndarray) or not isinstance(ids, np.ndarray)
            or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3
            or ids.dtype.kind not in 'iu' or ids.dtype.kind == 'b' or ids.ndim != 2
            or ids.shape != rgb.shape[:2] or min(ids.shape) == 0 or (ids < -1).any()):
        raise GarmentEvidenceBlocked('Matching HxWx3 uint8 RGB and HxW integer native-ID arrays required')
    return dict(rgb=rgb, ids=ids, state=state, camera=camera,
                sensor_uuid=value['sensor_uuid'], files=files)


def _bindings(value):
    import numpy as np
    if not isinstance(value, dict) or not {'state','parts'} <= set(value) or not isinstance(value['parts'], dict):
        raise GarmentEvidenceBlocked('Actual complete measured garment bindings missing')
    state = _state(value['state']); parts = value['parts']
    if set(parts) != set(PARTS):
        raise GarmentEvidenceBlocked('Seven actual garment-part bindings required')
    ids = []
    for key, row in parts.items():
        if not isinstance(row, dict) or not {'bone_from_visual','bone_world','actual_world'} <= set(row):
            raise GarmentEvidenceBlocked('Actual part/bone transform readback missing: ' + key)
        i = row.get('native_id'); bone = row.get('bone_native_id'); digest = row.get('mesh_sha256')
        if (type(i) is not int or i < 0 or type(bone) is not int or bone < 0
                or not isinstance(row.get('bone'), str) or not row['bone']
                or not isinstance(digest, str) or len(digest) != 64
                or any(c not in '0123456789abcdef' for c in digest)):
            raise GarmentEvidenceBlocked('Actual part/object/bone identity and mesh provenance required: ' + key)
        local = _rigid(row['bone_from_visual']); bone_world = _rigid(row['bone_world'])
        actual = _rigid(row['actual_world'])
        if not np.allclose(actual, bone_world @ local, atol=1e-5, rtol=0):
            raise GarmentEvidenceBlocked('Actual garment transform differs from measured bone binding: ' + key)
        ids.append(i)
    if len(set(ids)) != len(PARTS) or state['human_native_id'] in ids:
        raise GarmentEvidenceBlocked('Seven unique garment IDs separate from the human required')
    return state, parts


@dataclass(frozen=True)
class GarmentEvidence:
    state: dict
    rows: dict
    receipt: dict


def _evidence(value):
    if not isinstance(value, GarmentEvidence):
        raise GarmentEvidenceBlocked('Measured garment pixel evidence required')
    receipt = value.receipt
    if (receipt.get('sha256') != _digest({k:v for k,v in receipt.items() if k != 'sha256'})
            or receipt.get('rows') != list(value.rows.values())
            or _state(receipt.get('after_state', receipt.get('state', {}))) != value.state
            or len(value.rows) != len(PARTS)
            or {r.get('part') for r in value.rows.values()} != set(PARTS)
            or any(r.get('visible') is not True or r.get('hit_native_id') != i for i,r in value.rows.items())):
        raise GarmentEvidenceBlocked('Measured garment evidence was altered or incomplete')
    return value


def _threshold(value):
    if type(value) is not int or value < 1:
        raise ValueError('Explicit positive visible-pixel threshold required')
    return value


def measure_activation(paired_views, bindings, *, minimum_visible_pixels=4):
    """Check same-pose/camera appearance of all seven previously hidden parts.

Each pair contains ``before`` and ``after`` capture dictionaries. Multiple fixed
QA cameras may cover different parts; all views at each side share one state.
These QA captures must not be substituted for the three public model images.
"""
    import numpy as np
    threshold = _threshold(minimum_visible_pixels); state, parts = _bindings(bindings)
    if not paired_views:
        raise GarmentEvidenceBlocked('Actual before/after RGB/object-ID pairs required')
    pairs = [(_view(p['before']), _view(p['after'])) for p in paired_views]
    before_state = pairs[0][0]['state']; samples = []
    for before, after in pairs:
        if (before['state'] != before_state or after['state'] != state or not _same_pose(before['state'], after['state'])
                or before['sensor_uuid'] != after['sensor_uuid'] or before['camera'] != after['camera']
                or before['rgb'].shape != after['rgb'].shape or after['state']['tick'] < before['state']['tick']
                or after['state']['native_time_seconds'] < before['state']['native_time_seconds']):
            raise GarmentEvidenceBlocked('Actual before/after body pose, camera or paused-state identity differs')
        samples.append(dict(before=before['files'], after=after['files'], sensor_uuid=after['sensor_uuid']))
    rows = {}
    for part, binding in parts.items():
        native_id = binding['native_id']; candidates = []
        for index, (before, after) in enumerate(pairs):
            if np.any(before['ids'] == native_id):
                raise GarmentEvidenceBlocked('Garment already rendered before its representation transition: ' + part)
            mask = after['ids'] == native_id
            changed = np.max(np.abs(after['rgb'].astype(np.int16) - before['rgb'].astype(np.int16)), axis=2) > 2
            pixels = int(mask.sum()); changed_pixels = int((mask & changed).sum())
            if pixels >= threshold and changed_pixels >= threshold:
                candidates.append(dict(view_index=index, visible_pixel_count=pixels,
                                       changed_visible_pixel_count=changed_pixels))
        if not candidates:
            raise GarmentEvidenceBlocked('Actual new visible RGB/object-ID pixels missing for part: ' + part)
        rows[native_id] = dict(measurement_source='native_render_object_id', visible=True,
                              hit_native_id=native_id, part=part, bone=binding['bone'],
                              bone_native_id=binding['bone_native_id'], mesh_sha256=binding['mesh_sha256'],
                              evidence_kind='ACTIVATION_PIXEL_COMPARISON', views=candidates)
    receipt = dict(kind='GARMENT_ACTIVATION_RENDER_EVIDENCE', measurement_source='native_render_object_id',
                   minimum_visible_pixels=threshold, before_state=before_state, after_state=state,
                   captured_files=samples, binding_sha256=_digest(bindings),
                   rows=list(rows.values()), physical_cloth=False, native_origin_independently_replayed=False)
    receipt['sha256'] = _digest(receipt)
    return GarmentEvidence(deepcopy(state), deepcopy(rows), receipt)


def measure_current(views, bindings, activation_evidence, *, minimum_visible_pixels=4):
    """Current pose may differ from dressing, but all parts need fresh raw pixels."""
    threshold = _threshold(minimum_visible_pixels); state, parts = _bindings(bindings)
    _evidence(activation_evidence)
    if activation_evidence.receipt.get('kind') != 'GARMENT_ACTIVATION_RENDER_EVIDENCE':
        raise GarmentEvidenceBlocked('Actual initial same-pose activation comparison required')
    if state['human_native_id'] != activation_evidence.state['human_native_id'] or set(parts[k]['native_id'] for k in PARTS) != set(activation_evidence.rows):
        raise GarmentEvidenceBlocked('Current garment/human identity differs from activation')
    if state['tick'] < activation_evidence.state['tick'] or state['native_time_seconds'] < activation_evidence.state['native_time_seconds']:
        raise GarmentEvidenceBlocked('Current capture precedes garment activation')
    if not views:
        raise GarmentEvidenceBlocked('Actual current raw visibility capture missing')
    captures = [_view(v) for v in views]
    if any(v['state'] != state for v in captures):
        raise GarmentEvidenceBlocked('Current render and measured binding states differ')
    rows = {}
    for part, binding in parts.items():
        native_id = binding['native_id']
        initial = activation_evidence.rows[native_id]
        if any(initial[k] != binding[k] for k in ('bone', 'bone_native_id', 'mesh_sha256')) or initial['part'] != part:
            raise GarmentEvidenceBlocked('Current actual part/bone/mesh binding differs from activation')
        candidates = [dict(view_index=i, visible_pixel_count=int((v['ids'] == native_id).sum()))
                      for i,v in enumerate(captures) if int((v['ids'] == native_id).sum()) >= threshold]
        if not candidates:
            raise GarmentEvidenceBlocked('Current rendered pixels missing for part: ' + part)
        rows[native_id] = dict(measurement_source='native_render_object_id', visible=True, hit_native_id=native_id,
                              part=part, bone=binding['bone'], bone_native_id=binding['bone_native_id'],
                              mesh_sha256=binding['mesh_sha256'], evidence_kind='CURRENT_RENDER_PIXELS', views=candidates)
    receipt = dict(kind='GARMENT_CURRENT_RENDER_EVIDENCE', state=state,
                   activation_sha256=activation_evidence.receipt['sha256'], binding_sha256=_digest(bindings),
                   captured_files=[v['files'] for v in captures], minimum_visible_pixels=threshold,
                   rows=list(rows.values()), physical_cloth=False)
    receipt['sha256'] = _digest(receipt)
    return GarmentEvidence(deepcopy(state), deepcopy(rows), receipt)


def make_visibility_probe(evidence_provider, current_state_provider, current_bindings_provider):
    """Adapt measured evidence to NativeGarmentRepresentation.visibility().

The owner supplies current raw evidence and current native readback. A previous
tick/pose cannot silently reuse a cached True row. The helper never renders.
"""
    if not all(callable(x) for x in (evidence_provider, current_state_provider, current_bindings_provider)):
        raise ValueError('Explicit measured-evidence, current-state and current-binding providers required')
    def visibility_probe(native_object):
        evidence = _evidence(evidence_provider()); current = _state(current_state_provider())
        bindings = current_bindings_provider(); binding_state, unused = _bindings(bindings)
        if evidence.state != current or binding_state != current or _digest(bindings) != evidence.receipt['binding_sha256']:
            raise GarmentEvidenceBlocked('Current actual render evidence missing or stale')
        native_id = getattr(native_object, 'object_id', None)
        if type(native_id) is not int or native_id not in evidence.rows:
            raise GarmentEvidenceBlocked('Actual queried garment ID absent from measured part bindings')
        return dict(deepcopy(evidence.rows[native_id]), evidence_sha256=evidence.receipt['sha256'])
    return visibility_probe
