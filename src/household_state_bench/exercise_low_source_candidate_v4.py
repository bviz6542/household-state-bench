"""CPU candidate ONLY; not wired/deployed to a native worker or model pilot.

Reuse the R28 TowelWipe reach body offsets, with the original source primitive's
hand targets left untouched. No new asset, source position, grip or threshold.
"""
import math
from .exercise_face_source_v3 import audited_fit


def existing_low_reach_body_offsets(fraction,forward):
    alpha=float(fraction);f=[float(x)for x in forward]
    if (len(f)!=3 or not all(math.isfinite(x)for x in [alpha,*f]) or not 0<=alpha<=1
            or abs(f[1])>1e-8 or abs(math.hypot(f[0],f[2])-1.)>1e-6):
        raise ValueError('Existing source fraction and actual unit horizontal forward required')
    u=alpha*alpha*(3.-2.*alpha)
    # Exact .30/.12 constants and smoothstep body profile already used by R28's
    # TowelWipe reach. This is a new connection, not a new success observation.
    return dict(pelvis_drop=.30*u,head_offset=[.12*u*f[0],-.30*u,.12*u*f[2]])


def candidate_source_fit(original_fit,write_audit,unchanged_hand_targets,*,fraction,forward,strict=True):
    offsets=existing_low_reach_body_offsets(fraction,forward)
    return audited_fit(original_fit,write_audit,unchanged_hand_targets,strict=strict,**offsets)
