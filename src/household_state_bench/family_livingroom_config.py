"""R9 staging/placement timing contract; no simulator or execution side effects."""
PROFILE = "family_livingroom_v3_r9_staged_bags"
PACK_SECONDS = 5.0
PACK_VISIBLE_HOLD_SECONDS = 4.2
PACK_LOWER_SECONDS = 0.8
FINISH_SECONDS = 2.0
TRANSPORT_PUTDOWN_SECONDS = 0.6
FACE_SECONDS = 0.4
HUMAN_PUTDOWN_RETRACT_SECONDS = 0.4
TIME_EPSILON_SECONDS = 1e-9


def timing_config():
    """A fresh record for prospective plans, runtime logs and public mechanics."""
    return {"profile": PROFILE, "pack_seconds": PACK_SECONDS,
            "pack_visible_hold_seconds": PACK_VISIBLE_HOLD_SECONDS,
            "pack_lower_seconds": PACK_LOWER_SECONDS,
            "finish_seconds": FINISH_SECONDS,
            "transport_putdown_seconds": TRANSPORT_PUTDOWN_SECONDS,
            "human_table_face_seconds": FACE_SECONDS,
            "human_table_retract_seconds": HUMAN_PUTDOWN_RETRACT_SECONDS}


def pack_visual_phase(verified_visible_seconds):
    """Choose the next interval from prior visible credit, never its end clock.

    Native sampling may overshoot4.2s or0.8s. Record that actual time; do not
    assume a physics interval lands exactly on a nominal phase boundary.
    """
    import math
    if (not isinstance(verified_visible_seconds, (int, float)) or isinstance(verified_visible_seconds, bool)
            or not math.isfinite(verified_visible_seconds) or verified_visible_seconds < 0):
        raise ValueError("Finite nonnegative measured packing elapsed time required")
    return "LOWERING" if verified_visible_seconds + TIME_EPSILON_SECONDS >= PACK_VISIBLE_HOLD_SECONDS else "VISIBLE_HOLD"
