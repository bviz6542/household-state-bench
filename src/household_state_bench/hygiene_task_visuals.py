"""Current native head/hand framing and viewer-only identity decluttering."""
import math
from copy import deepcopy

VIEWER_NAMES={
 'toothbrush':'toothbrush','toothpaste':'toothpaste','rinse_cup':'rinse cup',
 'face_cleanser':'cleanser','face_towel':'face towel','moisturizer':'moisturizer',
 'human':'human','robot':'Spot','basin_fixture':'basin',
 'used_towel_receiver':'towel receiver','bedroom_linen_home':'towel home',
 'bedroom_care_home':'care home',
}

def current_head_hand_camera(head,hands):
    points=[list(head)]+[list(p) for p in hands]
    if len(points)!=3 or any(len(p)!=3 for p in points) or not all(math.isfinite(float(v)) for p in points for v in p):
        raise ValueError('Actual finite head and two native hand positions required')
    center=[.5*points[0][i]+.25*(points[1][i]+points[2][i]) for i in range(3)]
    # The shared work-camera adds .25m above its anchor. Declare that offset
    # explicitly so the intended head/hand midpoint is the final vertical aim.
    anchor=list(center);anchor[1]-=.25
    return dict(actual_head_world=points[0],actual_hands_world=points[1:],
                desired_head_hand_center_world=center,shared_camera_anchor_world=anchor,
                shared_vertical_aim_offset_m=.25,current_geometry_only=True)

def viewer_views(views):
    result=dict(views)
    result['projected_labels']=[dict(deepcopy(row),label=VIEWER_NAMES[row['key']])
        for row in views.get('projected_labels',[]) if row.get('key') in VIEWER_NAMES]
    return result
