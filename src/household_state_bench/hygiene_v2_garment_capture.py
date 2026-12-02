"""Opt-in fixed RGB/OBJECT_ID QA captures from an already owned native world.

No import creates an Env, camera, model or native object. ROOT must supply the
actual seven spawned/calibrated garment bindings and freeze both QA cameras.
This uses the pinned installed DebugVisualizer's owned-agent registration
pattern, with two coincident sensors. It never changes an actor/tool pose,
semantic ID, public camera, or the SDK source, and never advances native time.
"""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

from .hygiene_v2_garment_evidence import (PARTS, GarmentEvidenceBlocked,
    measure_activation, measure_current, make_visibility_probe, _state, _digest)

DEBUG_VISUALIZER_SHA256 = 'aafacb5adac044ba1c7dcf589bf291df84af33aedfdee0490bfda8915fe60053'
SENSOR_DOCUMENT_SHA256 = '2b2b6ef3c9e3e658ed3cfb96b58a54d09801efe50ee6b92e4eda9e0ddeff294d'


def _require(ok, text):
    if not ok:
        raise GarmentEvidenceBlocked(text)


def _rows(matrix):
    matrix = matrix() if callable(matrix) else matrix
    return [[float(matrix[c][r]) for c in range(4)] for r in range(4)]


def _pin_documents(path):
    raw = Path(path).read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == SENSOR_DOCUMENT_SHA256,
             'Exact installed sensor source-only documents required')
    return json.loads(raw)


def configure_object_id_spec(spec):
    """Use the actual installed property enum; no guessed export location."""
    enum = type(spec.semantic_target)
    _require(enum.__module__ == 'habitat_sim._ext.habitat_sim_bindings'
             and enum.__name__ == 'SemanticSensorTarget' and hasattr(enum, 'OBJECT_ID'),
             'Installed OBJECT_ID semantic target API unavailable')
    spec.semantic_target = enum.OBJECT_ID
    _require(spec.semantic_target == enum.OBJECT_ID,
             'Actual sensor OBJECT_ID setter/readback differs')
    return str(spec.semantic_target)


def read_owned_object_id_witness(bindings):
    """Read owning-object IDs from actual SDK-owned visual nodes.

    This is identity mapping only. A semantic/drawable target, missing readback,
    collision or mismatch blocks; no inferred semantic-to-native map is used.
    """
    _require(set(bindings) == set(PARTS), 'Seven actual preloaded garment bindings required')
    result = []; seen = set()
    for part, binding in bindings.items():
        obj = binding.get('native_object'); native_id = getattr(obj, 'object_id', None)
        _require(type(native_id) is int and native_id >= 0 and native_id not in seen,
                 'Missing/colliding actual garment native IDs')
        nodes = list(getattr(obj, 'visual_scene_nodes', ()))
        _require(bool(nodes), 'Actual owned garment visual-node readback missing')
        values = [getattr(node, 'object_semantic_id', None) for node in nodes]
        _require(all(type(i) is int and i == native_id for i in values),
                 'Renderer owning-object IDs do not equal the actual garment ID; remapping unsupported')
        result.append(dict(part=part, native_id=native_id, handle=str(obj.handle),
                           visual_node_object_semantic_ids=values, mapping='IDENTITY_ACTUAL_NODE_READBACK'))
        seen.add(native_id)
    return result


def resolve_bone_native_id(link_object_ids, link_index, declared_native_id=None):
    """Read the unique link-index -> native-object-ID relation; never equate them."""
    _require(isinstance(link_object_ids,dict) and bool(link_object_ids)
             and type(link_index) is int and link_index>=0,
             'Actual humanoid link/native-object mapping required')
    _require(all(type(k) is int and k>=0 and type(v) is int and v>=-1 for k,v in link_object_ids.items()),
             'Actual link-object mapping contains invalid IDs')
    matches=[native_id for native_id,index in link_object_ids.items() if index==link_index]
    _require(len(matches)==1,'Missing or ambiguous actual native object ID for this bone link')
    native_id=matches[0]
    if declared_native_id is not None:
        _require(type(declared_native_id) is int and declared_native_id==native_id,
                 'Prepared bone native-object ID differs from current actual mapping')
    return native_id


class _OwnedPairCamera:
    def __init__(self, world, name, declaration):
        self.w=world; self.name=name; self.agent=None; self.sensors={}; self.agent_id=None
        h, mn = world.hs, world.mn
        resolution = declaration['resolution_hw']
        _require(isinstance(resolution, (tuple,list)) and len(resolution)==2
                 and all(type(v) is int and v>0 for v in resolution), 'Frozen positive camera resolution required')
        config=h.agent.AgentConfiguration(); specs=[]
        for kind, sensor_type in (('rgb',h.SensorType.COLOR),('object_ids',h.SensorType.SEMANTIC)):
            spec=h.CameraSensorSpec(); spec.sensor_type=sensor_type
            spec.position=[0.,0.,0.]; spec.resolution=list(resolution)
            spec.uuid='hygiene_v2_garment_'+name+'_'+kind
            if kind=='object_ids':configure_object_id_spec(spec)
            specs.append(spec)
        config.sensor_specifications=specs
        self.agent=h.Agent(world.sim.get_active_scene_graph().get_root_node().create_child(),config)
        world.sim.agents.append(self.agent);self.agent_id=len(world.sim.agents)-1
        world.sim._Simulator__sensors.append({})
        try:
            for kind,spec in zip(('rgb','object_ids'),specs):
                world.sim._update_simulator_sensors(spec.uuid,self.agent_id)
                self.sensors[kind]=world.sim._Simulator__sensors[self.agent_id][spec.uuid]
            eye=mn.Vector3(declaration['eye']);target=mn.Vector3(declaration['target']);up=mn.Vector3(declaration['up'])
            self.agent.scene_node.rotation=mn.Quaternion.from_matrix(mn.Matrix4.look_at(eye,target,up).rotation())
            self.agent.scene_node.translation=eye
            self.declaration=deepcopy(declaration)
        except BaseException:
            self.close();raise

    def _camera(self, wrapper):
        values=[getattr(wrapper,k,None) for k in ('_sensor','_sensor_object')]
        values=[x for x in values if x is not None]
        _require(bool(values) and all(x is values[0] for x in values), 'Actual sensor wrapper binding unavailable/ambiguous')
        return values[0].render_camera

    def render(self):
        np=self.w.np; raw={}; matrices={}; specs={}
        for kind,wrapper in self.sensors.items():
            spec=wrapper._spec
            if kind=='object_ids':
                _require(spec.sensor_type==self.w.hs.SensorType.SEMANTIC
                         and spec.semantic_target==type(spec.semantic_target).OBJECT_ID,
                         'Actual live semantic sensor target changed; no remapping fallback')
            else:_require(spec.sensor_type==self.w.hs.SensorType.COLOR,'Actual RGB sensor type changed')
            _require(list(spec.resolution)==self.declaration['resolution_hw'], 'Actual camera resolution changed')
            _require(math.isclose(float(spec.hfov),float(self.declaration['hfov_degrees']),abs_tol=1e-6),
                     'Actual sensor FOV differs from the frozen declared default')
            wrapper.draw_observation();raw[kind]=np.asarray(wrapper.get_observation()).copy()
            camera=self._camera(wrapper)
            matrices[kind]=dict(view=_rows(camera.camera_matrix),projection=_rows(camera.projection_matrix))
            specs[kind]=dict(uuid=spec.uuid,sensor_type=str(spec.sensor_type),resolution=list(spec.resolution),
                             hfov_degrees=float(spec.hfov),semantic_target=str(spec.semantic_target))
        _require(all(np.allclose(matrices['rgb'][k],matrices['object_ids'][k],atol=1e-6,rtol=0)
                     for k in ('view','projection')), 'RGB and object-ID camera matrices differ')
        rgb=raw['rgb'];ids=raw['object_ids'];height,width=self.declaration['resolution_hw']
        _require(rgb.dtype==np.uint8 and rgb.shape in ((height,width,3),(height,width,4))
                 and ids.dtype.kind in 'iu' and ids.shape==(height,width), 'Actual RGB/object-ID payload shape/type differs')
        view=np.asarray(matrices['rgb']['view'],dtype=float)
        camera_world=np.linalg.inv(view)
        _require(np.allclose(camera_world,_rows(self.agent.scene_node.absolute_transformation),atol=1e-5,rtol=0),
                 'Actual camera world/readback differs from its owned agent')
        return dict(rgb=rgb[:,:,:3].copy(),raw_rgb=rgb,object_ids=ids,
                    camera=dict(world=camera_world.tolist(),projection=matrices['rgb']['projection']),specs=specs)

    def close(self):
        if self.agent is None:return
        sim=self.w.sim
        _require(self.agent_id==len(sim.agents)-1 and sim.agents[-1] is self.agent,
                 'Owned QA camera is no longer the simulator tail; refusing unrelated agent removal')
        self.agent.close();del sim._Simulator__sensors[self.agent_id];del sim.agents[self.agent_id]
        self.agent=None


class NativeGarmentCapture:
    """Provide frozen evidence callbacks, not garment spawning or bone fitting."""
    def __init__(self, world, bindings, *, out, fixed_cameras, sensor_documents):
        _pin_documents(sensor_documents)
        # Lazy actual import only at explicitly owned native use, never on import.
        from habitat.sims.habitat_simulator import debug_visualizer
        _require(hashlib.sha256(Path(debug_visualizer.__file__).read_bytes()).hexdigest()==DEBUG_VISUALIZER_SHA256,
                 'Installed owned-camera registration source differs')
        _require(set(fixed_cameras)=={'front','oblique'}, 'Exactly two frozen garment QA cameras required')
        self.w=world;self.bindings=bindings;self.out=Path(out).resolve();self.cameras=[]
        self.activation=None;self.before=None;self.cached=None;self.sequence=0
        _require(self.out.is_relative_to(Path(world.out).resolve()) and not self.out.exists(), 'Fresh owned garment QA output required')
        read_owned_object_id_witness(bindings)
        self.out.mkdir(parents=True,exist_ok=False)
        before=self._noncamera_state()
        try:
            for name in ('front','oblique'):self.cameras.append(_OwnedPairCamera(world,name,fixed_cameras[name]))
            _require(before==self._noncamera_state(), 'Camera construction modified native clock/actor/tool state')
        except BaseException:
            self.close();raise
        self.visibility_probe=make_visibility_probe(self._evidence,self.current_state,self.current_bindings)

    def current_state(self):
        human=self.w.actor(1)
        return _state(dict(tick=self.w.tick,native_time_seconds=float(self.w.sim.get_world_time()),
            human_native_id=int(human.sim_obj.object_id),human_world=_rows(human.sim_obj.transformation),
            human_joints=[float(x) for x in human.sim_obj.joint_positions]))

    def current_bindings(self):
        from .native_family_pose import _named_links,_world_transform
        human=self.w.actor(1);names=_named_links(human);parts={}
        for part,b in self.bindings.items():
            _require(b['bone'] in names,'Actual garment bone is unavailable')
            index=names[b['bone']];node=human.sim_obj.get_link_scene_node(index)
            native_bone=resolve_bone_native_id(human.sim_obj.link_object_ids,index,b.get('bone_native_id'))
            parts[part]=dict(native_id=int(b['native_object'].object_id),bone=b['bone'],bone_native_id=native_bone,bone_link_id=index,
                mesh_sha256=b['mesh_sha256'],bone_from_visual=deepcopy(b['bone_from_visual']),
                bone_world=_rows(_world_transform(node)),actual_world=_rows(b['native_object'].transformation))
        return dict(state=self.current_state(),parts=parts)

    def _noncamera_state(self):
        actors={str(i):dict(world=_rows(self.w.actor(i).sim_obj.transformation),
                           joints=[float(x) for x in self.w.actor(i).sim_obj.joint_positions]) for i in (0,1)}
        objects=list(self.w.items.values())+[b['native_object'] for b in self.bindings.values()]
        return dict(state=self.current_state(),actors=actors,
                    objects={str(o.object_id):_rows(o.transformation) for o in objects})

    def capture(self, role):
        before=self._noncamera_state();witness=read_owned_object_id_witness(self.bindings)
        folder=self.out/('%06d'%self.sequence);self.sequence+=1;folder.mkdir(exist_ok=False)
        views=[];records=[]
        for camera in self.cameras:
            rendered=camera.render();paths={};receipts={}
            for key in ('rgb','raw_rgb','object_ids'):
                path=folder/(camera.name+'_'+key+'.npy')
                with path.open('xb') as stream:self.w.np.save(stream,rendered[key],allow_pickle=False)
                paths[key+'_npy']=str(path);receipts[key]=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            views.append(dict(measurement_source='native_render_object_id',id_encoding='native_object_id',
                sensor_uuid=rendered['specs']['object_ids']['uuid'],state=deepcopy(before['state']),
                capture_time_before=before['state']['native_time_seconds'],capture_time_after=float(self.w.sim.get_world_time()),
                camera=rendered['camera'],rgb_npy=paths['rgb_npy'],object_ids_npy=paths['object_ids_npy']))
            records.append(dict(camera=camera.name,actual_specs=rendered['specs'],raw_files=receipts,
                                actual_camera=rendered['camera'],id_remapping_applied=False))
        _require(before==self._noncamera_state(), 'QA rendering changed native clock/actor/tool state')
        _require(witness==read_owned_object_id_witness(self.bindings), 'Actual renderer/native ID binding changed during capture')
        bindings=self.current_bindings()
        metadata=dict(role=role,state=before['state'],views=records,actual_native_owner_ID_readback=witness,
            measured_part_bindings=bindings,
            semantic_sensor_target='OBJECT_ID',id_remapping_applied=False,
            viewer_QA_only_not_model_input=True,simulation_steps=0,actor_tool_pose_assignments=0)
        with (folder/'metadata.json').open('x',encoding='utf-8') as stream:json.dump(metadata,stream,indent=2,allow_nan=False)
        return dict(views=views,bindings=bindings,metadata_path=str(folder/'metadata.json'))

    def before_activation(self):
        _require(self.before is None and self.activation is None, 'Only one actual garment activation allowed')
        self.before=self.capture('BEFORE_ACTUAL_GARMENT_ACTIVATION')

    def install_into(self, representation):
        """Return an explicit wrapper; do not patch any frozen class or source."""
        return CaptureBoundGarment(representation,self)

    def _evidence(self):
        _require(self.before is not None, 'Actual pre-activation QA capture is missing')
        current=self.current_bindings()
        if self.cached is not None and self.cached.state==current['state'] and self.cached.receipt['binding_sha256']==_digest(current):
            return self.cached  # Raw evidence remains current only while every readback is unchanged.
        after=self.capture('AFTER_ACTIVATION' if self.activation is None else 'CURRENT_GARMENT_VISIBILITY')
        if self.activation is None:
            pairs=[dict(before=a,after=b) for a,b in zip(self.before['views'],after['views'])]
            self.activation=measure_activation(pairs,after['bindings']);self.cached=self.activation
        else:self.cached=measure_current(after['views'],after['bindings'],self.activation)
        with (Path(after['metadata_path']).parent/'visibility_receipt.json').open('x',encoding='utf-8') as stream:
            json.dump(self.cached.receipt,stream,indent=2,allow_nan=False)
        return self.cached

    def close(self):
        while self.cameras:
            self.cameras[-1].close();self.cameras.pop()


class CaptureBoundGarment:
    """Duck-typed representation wrapper with a paused pre-activation hook.

    Pass this to EveningCareNativeDriver. The underlying prepared representation
    and all seven bindings remain ROOT-owned; no object/bone fitting occurs here.
    """
    def __init__(self, representation, capture):
        _require(representation.bindings is capture.bindings, 'Capture and representation need the same actual bindings')
        self.representation=representation;self.capture=capture
        representation.visibility_probe=capture.visibility_probe

    def __getattr__(self, name):return getattr(self.representation,name)

    def activate(self,*args,**kwargs):
        self.capture.before_activation()
        return self.representation.activate(*args,**kwargs)
