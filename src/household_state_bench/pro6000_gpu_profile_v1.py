"""Explicit temporary Exercise GPU2 routing; no device/runtime imports.

Absent profile retains the historical GPU0 route. Only the user's explicit
GPU2 override enables the separate lock/owner and single-UUID CUDA visibility.
CUDA logical zero is not an assertion about EGL's physical device selection.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import uuid


GPU2_PROFILE = 'pro6000_exercise_gpu2_v1'
GPU2_UUID = 'GPU-74dbc330-da69-2693-0d8c-f9776046f6d8'
PROFILE_ENV = 'HSB_PRO6000_GPU_PROFILE'
MAPPING_PATH_ENV = 'HSB_GPU2_MAPPING_PROOF'
MAPPING_SHA_ENV = 'HSB_GPU2_MAPPING_SHA256'
MAPPING_STATUS = 'GPU2_UUID_LOGICAL0_EGL0_MAPPING_PASS_NO_CONTEXT'
BASE = '/home/users/junwoojung/household-state-bench'


def selected_profile(name=None):
    if name is None:
        return None  # Caller executes its unchanged historical GPU0 branch.
    if name != GPU2_PROFILE:
        raise ValueError('Only the explicitly authorized Exercise GPU2 profile is supported')
    return dict(name=GPU2_PROFILE, physical_gpu=2, gpu_uuid=GPU2_UUID,
                cuda_visible_devices=GPU2_UUID, torch_logical_device=0,
                lock=BASE+'/outputs/operator_records/pro6000_gpu2.lock',
                owner=BASE+'/outputs/operator_records/gpu2_current_owner.json',
                authorization='USER_DIRECT_GPU2_UNTIL_REVOKED')


def profile_from_environment(environ=None):
    environ = os.environ if environ is None else environ
    route = selected_profile(environ.get(PROFILE_ENV))
    if route is not None and environ.get('CUDA_VISIBLE_DEVICES') != route['gpu_uuid']:
        raise ValueError('GPU2 opt-in requires its exact single visible UUID')
    return route


def normalized_uuid(value):
    """Accept exact UUID text or its explicit16 bytes, never search a repr."""
    raw = value if isinstance(value, (bytes, bytearray)) else getattr(value, 'bytes', None)
    if raw is not None:
        # PyTorch2.10's _CUuuid.bytes is a list of16 uint8, not Python bytes.
        if isinstance(raw, (list, tuple)) and len(raw) == 16 and all(
                type(v) is int and 0 <= v <= 255 for v in raw):
            raw = bytes(raw)
        if not isinstance(raw, (bytes, bytearray)) or len(raw) != 16:
            raise RuntimeError('Device UUID byte representation must contain exactly16 bytes')
        return 'GPU-'+str(uuid.UUID(bytes=bytes(raw)))
    text = str(value)
    if text.startswith('GPU-'):
        text = text[4:]
    if not re.fullmatch(r'[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}', text):
        raise RuntimeError('Device does not expose an exact verifiable UUID')
    return 'GPU-'+str(uuid.UUID(text))


def verified_mapping_proof(path, expected_sha256):
    """Read the separately reviewed no-context driver mapping proof; no query."""
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise RuntimeError('GPU2 driver mapping proof changed')
    proof = json.loads(raw)
    required = dict(status=MAPPING_STATUS, physical_gpu=2, gpu_uuid=GPU2_UUID,
                    cuda_visible_devices=GPU2_UUID, torch_logical_device=0,
                    habitat_gpu_device_id=0, egl_cuda_device_nv=0,
                    egl_matched_physical_gpu2=True, context_or_simulator_created=False)
    if any(type(proof.get(k)) is not type(v) or proof.get(k) != v for k, v in required.items()):
        raise RuntimeError('GPU2 CUDA/EGL mapping is not explicitly qualified')
    return dict(path=str(path), sha256=expected_sha256, **required,
                scope='Driver identity mapping only; not a native scene or model result')


def torch_visible_uuid(torch, route):
    """Read the actual CUDA logical-zero UUID; never infer it from the env."""
    if route is None:
        raise ValueError('Actual UUID attestation is scoped to explicit GPU2')
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('GPU2 requires exactly one available CUDA device')
    properties = torch.cuda.get_device_properties(0)
    actual = normalized_uuid(getattr(properties, 'uuid', None))
    if actual.lower() != route['gpu_uuid'].lower():
        raise RuntimeError('CUDA logical zero is not the pinned physical GPU2 UUID')
    return dict(physical_gpu=2, gpu_uuid=route['gpu_uuid'], torch_logical_device=0,
                torch_properties_uuid=actual, cuda_visible_devices=route['gpu_uuid'])
