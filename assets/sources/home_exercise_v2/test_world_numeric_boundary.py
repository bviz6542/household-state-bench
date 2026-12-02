"""Numeric pose and return-zone boundaries from exact World AST, no SDK import."""
import ast
import copy
from pathlib import Path
import types
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
PATH=ROOT/'src/household_state_bench/exercise_session_world_v2.py'
TREE=ast.parse(PATH.read_text(encoding='utf-8'))
BOTTOM=next(x for x in TREE.body if isinstance(x,ast.FunctionDef)and x.name=='bottom_centre_source_translation')
WORLD=next(x for x in TREE.body if isinstance(x,ast.ClassDef)and x.name=='ExerciseSessionWorldV2')
BODY=next(x for x in WORLD.body if isinstance(x,ast.FunctionDef)and x.name=='body_pose_for_bottom')
BIND=next(x for x in WORLD.body if isinstance(x,ast.FunctionDef)and x.name=='_bind_session_layout')
NAMESPACE={'copy':copy}
exec(compile(ast.Module(body=[BOTTOM,BODY,BIND],type_ignores=[]),str(PATH),'exec'),NAMESPACE)


def rotation(q):
    x,y,z,w=q
    return np.asarray([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                       [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                       [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def pose_matrix(position,q):
    matrix=np.eye(4);matrix[:3,:3]=rotation(q);matrix[:3,3]=position;return matrix


def transformed_anchor(bounds,matrix):
    low,high=bounds
    points=np.asarray([[x,y,z,1]for x in(low[0],high[0])for y in(low[1],high[1])for z in(low[2],high[2])])
    points=(points@matrix.T)[:,:3];lo,hi=points.min(0),points.max(0)
    return np.asarray([(lo[0]+hi[0])/2,lo[1],(lo[2]+hi[2])/2])


class WorldNumericBoundaries(unittest.TestCase):
    def test_asymmetric_source_rotated_bottom_uses_support_not_original_origin(self):
        bounds=[[-.12,-.13,-.04],[.21,.08,.16]]
        q=[0,np.sin(.37),0,np.cos(.37)];r=rotation(q);desired=np.asarray([-5.78,.4602,-1.4])
        t=NAMESPACE['bottom_centre_source_translation'](bounds,r,desired)
        actual=transformed_anchor(bounds,pose_matrix(t,q))
        np.testing.assert_allclose(actual,desired,atol=1e-12,rtol=0)
        self.assertGreater(abs(t[1]-desired[1]),.12)
        with self.assertRaises(ValueError):NAMESPACE['bottom_centre_source_translation'](bounds,np.diag([1,1,-1]),desired)

    def test_body_mapping_preserves_target_with_rotated_COM_offset(self):
        bounds=[[-.13,0,-.063],[.128,.114,.063]]
        q=[np.sin(.19),0,0,np.cos(.19)];desired=np.asarray([-6.225,.3002,-2.95])
        # Independent declared fake adapter: B maps source mesh points into a
        # native body with a rotated + translated COM. This is not SDK evidence.
        b=pose_matrix([.17,-.23,.08],[0,np.sin(.41),0,np.cos(.41)])
        class Quaternion:
            def __init__(self,v,w):self.q=[*v,w]
            def to_matrix(self):return rotation(self.q)
        def bind(key,source_pose):return pose_matrix(source_pose['position'],source_pose['rotation_xyzw'])@np.linalg.inv(b)
        fake=types.SimpleNamespace(np=np,canonical_source_bounds={'tool':bounds},
            mn=types.SimpleNamespace(Vector3=lambda v:np.asarray(v),Quaternion=Quaternion),source_pose_to_body=bind)
        actual_body=NAMESPACE['body_pose_for_bottom'](fake,'tool',dict(position=desired.tolist(),rotation_xyzw=q))
        anchor=transformed_anchor(bounds,actual_body@b)
        np.testing.assert_allclose(anchor,desired,atol=1e-12,rtol=0)
        self.assertGreater(abs(actual_body[1,3]-desired[1]),.10)

    def test_all_return_zones_include_unused_towel_and_keep_foot_floor_separate(self):
        layout=__import__('json').loads((ROOT/'benchmark/scenarios/home_exercise_v2/layout_candidate.json').read_text(encoding='utf-8'))
        keys=list(layout['objects'])+list(layout['fixtures'])
        items={k:types.SimpleNamespace(object_id=400+i,translation=[0,0,0],
            rotation=types.SimpleNamespace(vector=[0,0,0],scalar=1.))for i,k in enumerate(keys)}
        fake=types.SimpleNamespace(layout={},session_candidate=layout,
            scaffold_layout={'support_ids':{'next_station':[92]}},items=items,stage_id=0,
            floor_y=layout['floor_y_reference'],floor_heights={},logical_keys=tuple(layout['objects']),
            body_pose_for_bottom=lambda key,pose:dict(position=pose['position'],rotation_xyzw=pose['rotation_xyzw']))
        NAMESPACE['_bind_session_layout'](fake,layout)
        # These are independent workflow targets: an unused towel returns to
        # clean linen, while the used towel has a distinct final basket.
        for zone,key in [('barbell_storage','barbell'),('dumbbell_storage','dumbbell'),
                         ('kettlebell_storage','kettlebell'),('clean_towel_home','hand_towel'),
                         ('used_towel_home','hand_towel'),('bottle_home','water_bottle')]:
            self.assertIn(key,fake.layout['destinations'][zone])
        self.assertGreater(fake.support_plane_heights['barbell_storage']-fake.work_floor_heights['DeadliftSet'],.13)
        self.assertGreater(fake.support_plane_heights['dumbbell_storage']-fake.work_floor_heights['ArmCurl'],.25)


if __name__=='__main__':unittest.main()
