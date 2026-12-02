"""V2 coordinate binding only; original V1 bridge bytes remain unchanged.

Native station arrays contain NumPy real scalars. Convert their supplied values
to builtin finite floats at the public export boundary, as the older Dinner
loop did. This never modifies a simulator point, layout, target or camera.
"""
import math
from numbers import Real

from .dinner_v9_qwen import DinnerV9ModelLoop as _V1Loop, REGIONS
from .family_qwen_policy import write_new


def normalize_public_regions(regions):
    if not isinstance(regions,dict)or set(regions)!=set(REGIONS):
        raise ValueError('Exactly the declared current public region anchors required')
    result={}
    for key,value in regions.items():
        if isinstance(value,(str,bytes)):raise ValueError('Three numeric coordinates required')
        try:values=list(value)
        except TypeError:raise ValueError('Three numeric coordinates required')
        if len(values)!=3 or any(isinstance(v,bool)or not isinstance(v,Real)for v in values):
            raise ValueError('Three real native coordinates required')
        point=[float(v)for v in values]
        if not all(math.isfinite(v)for v in point):raise ValueError('Finite native coordinates required')
        result[key]=point
    return result


class DinnerV9ModelLoop(_V1Loop):
    def __init__(self,output,*,region_anchors,**kwargs):
        normalized=normalize_public_regions(region_anchors)
        super().__init__(output,region_anchors=normalized,**kwargs)
        write_new(self.output/'public_coordinate_binding_v2.json',dict(
            binding_version=2,input_scalar_types={k:[type(v).__module__+'.'+type(v).__name__ for v in values]
                for k,values in region_anchors.items()},public_anchors=normalized,
            builtin_float_conversion_only=True,shared_strict_point_validator_changed=False,
            simulator_geometry_modified=False,model_request_sent_by_binding=False))
