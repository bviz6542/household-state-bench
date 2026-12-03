"""Opt-in physical table layout correction; no policy, task or size changes."""
import math

ORIGINAL = 'original_v9'
INSET = 'inset_columns_v11'
PROFILES = (ORIGINAL, INSET)
COLUMN_X_M = .21
LEFT = ('plate_1', 'spoon_1', 'napkin_1')
RIGHT = ('plate_2', 'spoon_2', 'napkin_2')


def dining_offset(name, original, profile=ORIGINAL):
    """Keep the seven settings, moving each side column 2cm inward in V11.

    This is a prospective scene-layout condition, not a repair of an already
    released object. The unchanged transport executes the new target; the
    existing conservative bowl envelopes, margins and native release guards
    remain authoritative. Storage/source positions must not use this helper.
    """
    if profile not in PROFILES:
        raise ValueError('Explicit known dining layout profile required')
    if (not isinstance(original, (list, tuple)) or len(original) != 2
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in original)):
        raise ValueError('Finite two-coordinate original dining offset required')
    x, z = original
    if profile == INSET:
        if name in LEFT:
            x = -COLUMN_X_M
        elif name in RIGHT:
            x = COLUMN_X_M
    return x, z
