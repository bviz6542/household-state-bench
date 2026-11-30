"""Bounded static-GLB/native visual-frame measurement, with no native imports.

Only installed SDK0.3.3 descriptor evidence plus live, SDK-owned drawable/root
observations can promote a unique bounds candidate to FRAME_BOUND. Structural
nodes are retained; no index, expected rotation or minimum-error tie break is
used. This is visual-frame/AABB evidence, not physical contact/collision proof.
"""
import hashlib
import inspect
import json
import math
from pathlib import Path
import struct
import sys

from .geometry_inspection import bounds, identity, inspect_mesh, multiply, transform, trs_matrix

FIELDS=('mesh_bb','cumulative_bb','parent','type','absolute_transformation')
MODULES=('habitat_sim','habitat_sim.scene','habitat_sim._ext.habitat_sim_bindings')
PROBE_SOURCE='252127bb288df09bcf41b817a4df9045f338c3d150eafb1ef76e9e35ec60e111'
PROBE_REVIEW='bf976f3739f0767510491b5c61f17ce09cf38d52a466d6f99cde6fcd6334731f'
MATRIX_TOLERANCE=1e-6
BOUNDS_TOLERANCE_M=.002


def _sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def validate_descriptor_documents(metadata,launch):
    """Check actual parent exit linkage, never an intended child returncode alone.

    The caller separately pins both raw JSON files in its reviewed execution
    plan before native imports. These parsed documents are not a live-node proof.
    """
    if metadata.get('status')!='NATIVE39_DESCRIPTOR_METADATA_COLLECTED' or metadata.get('module_version')!='0.3.3':
        raise ValueError('Reviewed installed SDK0.3.3 descriptor metadata required')
    if metadata.get('source_sha256')!=PROBE_SOURCE or launch.get('source_sha256')!=PROBE_SOURCE:
        raise ValueError('Descriptor probe source link differs')
    if launch.get('review_sha256')!=PROBE_REVIEW:raise ValueError('Exact descriptor probe independent review link required')
    if launch.get('kind')!='one_cpu_native39_descriptor_metadata_launch' or type(launch.get('actual_returncode')) is not int or launch['actual_returncode']!=0 or launch.get('owned_pid_absent') is not True:
        raise ValueError('Actual parent returncode0 and owned exit proof required')
    if type(metadata.get('pid')) is not int or metadata['pid']<=0 or launch.get('pid')!=metadata['pid']:
        raise ValueError('Descriptor metadata and actual parent PID differ')
    if metadata.get('CUDA_VISIBLE_DEVICES')!='' or launch.get('CUDA_VISIBLE_DEVICES')!='':
        raise ValueError('Descriptor preflight must have CUDA explicitly disabled')
    if metadata.get('PYTHONPATH') or metadata.get('PYTHONHOME') or not str(metadata.get('python','')).startswith('3.9.'):
        raise ValueError('Descriptor preflight native3.9 environment differs')
    ld=metadata.get('LD_LIBRARY_PATH')
    if not isinstance(ld,str) or ld!=launch.get('LD_string') or hashlib.sha256(ld.encode()).hexdigest()!=launch.get('LD_string_sha256'):
        raise ValueError('Descriptor preflight native LD link differs')
    if metadata.get('executable')!=launch.get('native_executable'):
        raise ValueError('Descriptor preflight interpreter link differs')
    for name in FIELDS:
        row=metadata.get('descriptor_availability',{}).get(name,{})
        if row.get('available') is not True:raise ValueError('Required installed descriptor missing: '+name)
    expected_docs={'mesh_bb':'mesh drawables attached to this node','cumulative_bb':'sub-tree rooted at this node'}
    for name,text in expected_docs.items():
        if text not in metadata['descriptor_availability'][name].get('docstring',''):
            raise ValueError('Unsupported installed bounds descriptor semantics: '+name)
    if metadata.get('scene_node_class_module')!=MODULES[2]:raise ValueError('Unexpected SceneNode binding module')
    if set(metadata.get('module_files',{}))!=set(MODULES):raise ValueError('Exact small SDK module inventory required')
    for name in MODULES:
        row=metadata['module_files'][name]
        if row.get('available') is not True or not isinstance(row.get('path'),str) or len(row.get('sha256',''))!=64:
            raise ValueError('SDK file identity unavailable: '+name)
    if metadata.get('FRAME_BOUND') is not False or metadata.get('anchor_ready') is not False:
        raise ValueError('Descriptor metadata cannot claim live frame binding')
    return True


class _VerifiedDescriptorBinding:
    def __init__(self,records,class_module,proof_links=None):
        self.records=records;self.class_module=class_module;self.proof_links=proof_links or {}


def verify_loaded_descriptor_binding(metadata,launch,*,module_cache=None,runtime_version=None):
    """Hash the exact three current SDK files once, after imports but before Env.

    Optional module/version injection is for CPU doubles only. Production callers
    use the actual sys.modules and interpreter. No SDK/model import is performed.
    """
    validate_descriptor_documents(metadata,launch)
    if tuple(sys.version_info[:2] if runtime_version is None else runtime_version)!=(3,9):
        raise ValueError('Live SDK check requires the native3.9 interpreter')
    cache=sys.modules if module_cache is None else module_cache;records={}
    for name in MODULES:
        if name not in cache:raise ValueError('Expected SDK module is not actually loaded: '+name)
        actual=inspect.getattr_static(cache[name],'__file__',None);expected=metadata['module_files'][name]
        if not isinstance(actual,str) or Path(actual).resolve()!=Path(expected['path']).resolve():
            raise ValueError('Loaded SDK module path changed: '+name)
        digest=_sha(actual)
        if digest!=expected['sha256']:raise ValueError('Loaded SDK module bytes changed: '+name)
        records[name]=dict(path=str(Path(actual).resolve()),sha256=digest,bytes=Path(actual).stat().st_size)
    if inspect.getattr_static(cache['habitat_sim'],'__version__',None)!=metadata['module_version']:
        raise ValueError('Loaded SDK version changed')
    return _VerifiedDescriptorBinding(records,metadata['scene_node_class_module'],dict(
        preflight_pid=metadata['pid'],source_sha256=metadata['source_sha256'],review_sha256=launch['review_sha256'],
        actual_parent_returncode=launch['actual_returncode'],owned_pid_absent=launch['owned_pid_absent']))


def native_rows(matrix):
    """Magnum matrix[col][row] to explicit mathematical rows."""
    return [[float(matrix[c][r]) for c in range(4)] for r in range(4)]


def rigid_inverse(matrix):
    if len(matrix)!=4 or any(len(row)!=4 for row in matrix) or not all(type(v) in (int,float) and math.isfinite(v) for row in matrix for v in row):
        raise ValueError('Finite4x4 rigid transform required')
    if max(abs(matrix[3][i]-(1. if i==3 else 0.)) for i in range(4))>MATRIX_TOLERANCE:raise ValueError('Invalid homogeneous row')
    rot=[row[:3] for row in matrix[:3]]
    for i in range(3):
        for j in range(3):
            if abs(sum(rot[k][i]*rot[k][j] for k in range(3))-(1. if i==j else 0.))>1e-5:
                raise ValueError('Scale/shear is not a rigid authored/body mapping')
    a,b,c=rot;det=a[0]*(b[1]*c[2]-b[2]*c[1])-a[1]*(b[0]*c[2]-b[2]*c[0])+a[2]*(b[0]*c[1]-b[1]*c[0])
    if abs(det-1.)>1e-5:raise ValueError('Reflected/nonproper native mapping')
    out=identity()
    for i in range(3):
        for j in range(3):out[i][j]=rot[j][i]
        out[i][3]=-sum(rot[k][i]*matrix[k][3] for k in range(3))
    return out


def _difference(a,b):return max(abs(a[r][c]-b[r][c]) for r in range(4) for c in range(4))


def _json_safe(value):
    if isinstance(value,float) and not math.isfinite(value):return repr(value)
    if isinstance(value,dict):return {str(k):_json_safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [_json_safe(v) for v in value]
    return value


def _read_range(value):
    """Read native Range3D min/max and explicit empty state; never infer a role.

    An empty range with contradictory ordered bounds, a missing empty getter or
    a degenerate point range stays unsupported instead of becoming structural.
    """
    out=dict(available=False,classification='UNSUPPORTED')
    try:
        low=getattr(value,'min');high=getattr(value,'max')
        low=low() if callable(low) else low;high=high() if callable(high) else high
        low=[float(x) for x in low];high=[float(x) for x in high]
        out.update(min=low,max=high)
        empty=getattr(value,'is_empty');empty=empty() if callable(empty) else empty
        if type(empty) is not bool:raise ValueError('Native range empty state is not a bool')
        out['is_empty']=empty
        if len(low)!=3 or len(high)!=3:raise ValueError('Native range is not xyz')
        finite=all(math.isfinite(x) for x in low+high);ordered=all(low[i]<=high[i] for i in range(3))
        if empty:
            if ordered or any(math.isnan(x) for x in low+high):raise ValueError('Ambiguous or contradictory empty range')
            out.update(available=True,classification='STRUCTURAL_EMPTY')
        else:
            if not finite or not ordered or not any(high[i]>low[i] for i in range(3)):
                raise ValueError('Nonempty range must be finite, ordered and nondegenerate')
            out.update(available=True,classification='GEOMETRY_BEARING')
    except (AttributeError,TypeError,ValueError,RuntimeError) as error:out['error']=repr(error)
    return _json_safe(out)


def _absolute(node):
    value=node.absolute_transformation
    return native_rows(value() if callable(value) else value)


def _node_metadata(node,root):
    row=dict(python_identity=id(node),python_type=type(node).__module__+'.'+type(node).__qualname__)
    try:
        parent=node.parent;row['parent']=dict(available=True,python_identity=id(parent) if parent is not None else None,
            python_type=type(parent).__module__+'.'+type(parent).__qualname__ if parent is not None else None)
    except (AttributeError,TypeError,ValueError,RuntimeError) as error:row['parent']=dict(available=False,error=repr(error))
    for key in ('id','type'):
        try:
            value=getattr(node,key);row[key]=dict(available=True,value=int(value) if isinstance(value,int) else str(value))
        except (AttributeError,TypeError,ValueError,RuntimeError) as error:row[key]=dict(available=False,error=repr(error))
    for key in ('mesh_bb','cumulative_bb'):
        try:row[key]=_read_range(getattr(node,key))
        except (AttributeError,TypeError,ValueError,RuntimeError) as error:row[key]=dict(available=False,error=repr(error))
    try:row['world_rows']=_absolute(node)
    except (AttributeError,TypeError,ValueError,RuntimeError) as error:row['world_error']=repr(error)
    # Python wrapper identity is deliberately required. Native IDs/repr strings
    # are recorded for diagnosis, never substituted as an ownership shortcut.
    chain=[];seen=set();current=node
    try:
        for unused in range(128):
            if current is root:row['parent_chain_reaches_object_root']=True;break
            if id(current) in seen:raise ValueError('Cyclic native parent chain')
            seen.add(id(current));parent=current.parent
            chain.append(dict(python_identity=id(current),parent_python_identity=id(parent) if parent is not None else None))
            if parent is None:raise ValueError('Native visual node is not below object root')
            current=parent
        else:raise ValueError('Native parent chain exceeds bounded128 observations')
    except (AttributeError,TypeError,ValueError,RuntimeError) as error:
        row['parent_chain_reaches_object_root']=False;row['parent_error']=repr(error)
    row['parent_chain']=chain
    return row


def collect_native_mesh_observation(obj):
    """Only read one live object's SDK-owned node list; no pose writes or steps."""
    d=dict(node_ownership_source='obj.visual_scene_nodes',root_source='obj.root_scene_node',nodes=[],collection_errors=[])
    try:
        if type(obj.object_id) is not int:raise ValueError('Actual native integer object ID required')
        d['native_object_id']=obj.object_id;d['object_python_type']=type(obj).__module__+'.'+type(obj).__qualname__
        d['body_world_rows']=native_rows(obj.transformation)
        root=obj.root_scene_node;d['root']=_node_metadata(root,root)
        nodes=list(obj.visual_scene_nodes);d['native_visual_node_count']=len(nodes)
        for i,node in enumerate(nodes):
            row=_node_metadata(node,root);row['index']=i;d['nodes'].append(row)
    except (AttributeError,TypeError,ValueError,RuntimeError) as error:d['collection_errors'].append(repr(error))
    return _json_safe(d)


def _source_geometry(raw):
    # The general CPU decoder validates chunk/accessor bounds. This mapper
    # intentionally supports only identity-node, unanimated prepared GLBs.
    source=inspect_mesh(raw,'.glb',include_points=True)
    n=struct.unpack_from('<I',raw,12)[0];doc=json.loads(raw[20:20+n]);frames=[]
    if source['animation_count'] or doc.get('skins'):raise ValueError('Only prepared unanimated rigid GLBs supported')
    for mesh in doc.get('meshes',[]):
        if mesh.get('weights') or any(p.get('targets') for p in mesh.get('primitives',[])):
            raise ValueError('Morph geometry is outside prepared static scope')
    for i,node in enumerate(doc.get('nodes',[])):
        if node.get('weights'):raise ValueError('Morph node outside prepared static scope')
        if 'matrix' in node:
            values=node['matrix']
            if len(values)!=16:raise ValueError('Invalid source node matrix')
            m=[[float(values[c*4+r]) for c in range(4)] for r in range(4)]
        else:m=trs_matrix(node.get('translation',(0,0,0)),node.get('rotation',(0,0,0,1)),node.get('scale',(1,1,1)))
        frames.append(dict(index=i,name=node.get('name'),matrix_rows=m))
        if _difference(m,identity())>1e-7 or any(not math.isfinite(v) for row in m for v in row):
            raise ValueError('Nonidentity source-node hierarchy needs a separately reviewed mapper')
    return source,frames


def _corners(box):return [[box['max' if i&(1<<a) else 'min'][a] for a in range(3)] for i in range(8)]


def _bounds_error(actual,expected):
    return max(abs(actual[k][i]-expected[n][i]) for k,n in (('bounds_min','min'),('bounds_max','max')) for i in range(3))


def evaluate_native_mesh_observation(observation,mesh_bytes,*,anchors=None,template_attributes=None,descriptor_binding=None):
    """Retain all candidates; a unique AABB match alone remains non-actionable."""
    d=dict(status='RAW_ONLY',FRAME_BOUND=False,anchor_ready=False,observation=observation,
           source_mesh_sha256=hashlib.sha256(mesh_bytes).hexdigest(),template_attributes=template_attributes or {},
           candidates=[],rejected_candidates=[],physical_contact_validated=False,anchors={},
           matrix_tolerance=MATRIX_TOLERANCE,bounds_tolerance_m=BOUNDS_TOLERANCE_M)
    try:
        source,frames=_source_geometry(mesh_bytes);d['source_node_local_frames']=frames
        d['authored_mesh_bounds']={k:source[k] for k in ('bounds_min','bounds_max','decoded_position_instances')}
        d['authored_primitive_bounds']=[{k:v for k,v in row.items() if k!='points'} for row in source['primitive_bounds']]
        scale=(template_attributes or {}).get('scale')
        if not isinstance(scale,(list,tuple)) or len(scale)!=3 or any(type(x) not in (int,float) or not math.isfinite(x) or abs(x-1.)>1e-7 for x in scale):
            raise ValueError('Actual template scale1 metadata required; no config-axis/COM inference')
        if observation.get('collection_errors') or not observation.get('nodes'):raise ValueError('Incomplete live native node observations')
        body=observation['body_world_rows'];inv_body=rigid_inverse(body);root=observation['root']
        root_world=root['world_rows'];rigid_inverse(root_world)
        body_from_root=multiply(inv_body,root_world);root_from_body=rigid_inverse(body_from_root)
        d['body_from_root_rows']=body_from_root;d['root_from_body_rows']=root_from_body
        root_box=root['cumulative_bb']
        if root_box.get('classification')!='GEOMETRY_BEARING':raise ValueError('Actual finite nonempty root-local cumulative bounds required')
        points=[p for row in source['primitive_bounds'] for p in row['points']]
        for node in observation['nodes']:
            try:
                m=multiply(inv_body,node['world_rows']);rigid_inverse(m)
            except (KeyError,TypeError,ValueError) as error:
                d['rejected_candidates'].append(dict(node_index=node['index'],reason=repr(error),world_rows=node.get('world_rows')));continue
            node['body_from_node_rows']=m
            equal=next((r for r in d['candidates'] if _difference(r['body_from_authored_mesh_rows'],m)<=MATRIX_TOLERANCE),None)
            if equal is not None:equal['node_indices'].append(node['index']);continue
            mapped=bounds(transform(p,multiply(root_from_body,m)) for p in points);error=_bounds_error(mapped,root_box)
            d['candidates'].append(dict(body_from_authored_mesh_rows=m,node_indices=[node['index']],
                mapped_root_bounds=mapped,bounds_max_error_m=error,bounds_consistent=error<=BOUNDS_TOLERANCE_M))
        matches=[r for r in d['candidates'] if r['bounds_consistent']];d['bounds_consistent_candidate_count']=len(matches)
        if not d['candidates']:raise ValueError('No proper rigid measured candidate permits a valid comparison')
        # Missing live role/ownership data must never be mislabeled a geometric
        # zero-match. Preserve the comparisons above but stop at the API grade.
        if observation.get('node_ownership_source')!='obj.visual_scene_nodes' or observation.get('root_source')!='obj.root_scene_node':
            raise ValueError('Native ownership must come from the actual SDK object node/root properties')
        if d['rejected_candidates']:raise ValueError('Unsupported native visual transforms cannot be ignored')
        if root.get('mesh_bb',{}).get('classification') not in ('GEOMETRY_BEARING','STRUCTURAL_EMPTY'):
            raise ValueError('Object root own mesh_bb classification unavailable')
        if root.get('parent',{}).get('available') is not True:raise ValueError('Actual object root parent metadata unavailable')
        for row in observation['nodes']:
            if not row.get('parent_chain_reaches_object_root') or row.get('parent',{}).get('available') is not True or row.get('type',{}).get('available') is not True:
                raise ValueError('Actual node parent/type ownership metadata unavailable')
            if row.get('mesh_bb',{}).get('classification') not in ('GEOMETRY_BEARING','STRUCTURAL_EMPTY'):
                raise ValueError('Actual own mesh_bb role is missing or ambiguous')
        if not matches:d['status']='NO_BOUNDS_CONSISTENT_M';return _json_safe(d)
        if len(matches)>1:d['status']='AMBIGUOUS_NATIVE_M';return _json_safe(d)
        d['status']='UNIQUE_BOUNDS_CONSISTENT_CANDIDATE';chosen=matches[0]['body_from_authored_mesh_rows']
        d['candidate_body_from_authored_mesh_rows']=chosen
        if descriptor_binding is None:
            d['frame_gate_failure']='API_METADATA_UNSUPPORTED';d['failure']='No actual current SDK/parent-exit binding proof';return _json_safe(d)
        if not isinstance(descriptor_binding,_VerifiedDescriptorBinding):raise ValueError('Verified current SDK descriptor binding required')
        d['selected_sdk_module_files']=descriptor_binding.records
        d['actual_descriptor_parent_link']=descriptor_binding.proof_links
        if not root.get('python_type','').startswith(descriptor_binding.class_module+'.') or root.get('type',{}).get('available') is not True:
            raise ValueError('Actual object root type differs from the verified SDK SceneNode binding')
        rows=observation['nodes'];render=[]
        for row in rows:
            if not row.get('python_type','').startswith(descriptor_binding.class_module+'.'):
                raise ValueError('Live node class differs from verified installed SceneNode module')
            role=row.get('mesh_bb',{}).get('classification')
            if role=='GEOMETRY_BEARING':render.append(row)
            elif role!='STRUCTURAL_EMPTY':raise ValueError('Actual own mesh_bb role is missing or ambiguous')
        if root['mesh_bb']['classification']=='GEOMETRY_BEARING' and root['python_identity'] not in [r['python_identity'] for r in rows]:
            raise ValueError('Geometry-bearing object root missing from SDK-owned visual list')
        if not render:raise ValueError('No confirmed geometry-bearing SDK-owned node')
        d['geometry_node_indices']=[r['index'] for r in render];d['structural_node_indices']=[r['index'] for r in rows if r['mesh_bb']['classification']=='STRUCTURAL_EMPTY']
        if any(_difference(r['body_from_node_rows'],chosen)>MATRIX_TOLERANCE for r in render):
            d['status']='UNSUPPORTED_DRAWABLE_FRAME_BINDING';d['failure']='Confirmed drawable-node frames contradict the unique candidate';return _json_safe(d)
        aggregate=bounds(transform(p,multiply(root_from_body,r['body_from_node_rows'])) for r in render for p in _corners(r['mesh_bb']))
        d['aggregate_own_mesh_bounds_in_root']=aggregate;d['aggregate_vs_root_max_error_m']=_bounds_error(aggregate,root_box)
        if d['aggregate_vs_root_max_error_m']>BOUNDS_TOLERANCE_M:
            d['status']='UNSUPPORTED_DRAWABLE_FRAME_BINDING';d['failure']='Actual own-drawable aggregate bounds contradict actual root bounds';return _json_safe(d)
        d.update(status='FRAME_BOUND',FRAME_BOUND=True,body_from_authored_mesh_rows=chosen,
            scope='Unique measured rigid map + actual SDK-owned drawable/root AABB consistency, not contact or collision-buffer proof')
        anchor_errors=[]
        for name,point in (anchors or {}).items():
            if point is None:continue
            row=dict(authored_mesh_point_m=point,inside_native_visual_aabb=False);d['anchors'][name]=row
            if not isinstance(point,(list,tuple)) or len(point)!=3 or any(type(x) not in (int,float) or not math.isfinite(x) for x in point):
                anchor_errors.append('Finite authored xyz anchor required: '+name);continue
            q=transform(point,chosen);qroot=transform(q,root_from_body)
            row.update(measured_body_point_m=q,measured_root_point_m=qroot,inside_native_visual_aabb=all(root_box['min'][i]-BOUNDS_TOLERANCE_M<=qroot[i]<=root_box['max'][i]+BOUNDS_TOLERANCE_M for i in range(3)))
            if not row['inside_native_visual_aabb']:anchor_errors.append('Authored anchor outside actual native visual AABB: '+name)
        d['anchor_errors']=anchor_errors;d['anchor_ready']=bool(d['anchors']) and not anchor_errors
        return _json_safe(d)
    except (AttributeError,KeyError,TypeError,ValueError,RuntimeError,IndexError,struct.error) as error:
        d.update(status='API_METADATA_UNSUPPORTED',FRAME_BOUND=False,anchor_ready=False,failure=repr(error));return _json_safe(d)


def measure_native_mesh_frame(obj,mesh_bytes,*,anchors=None,template_attributes=None,descriptor_binding=None):
    return evaluate_native_mesh_observation(collect_native_mesh_observation(obj),mesh_bytes,anchors=anchors,
        template_attributes=template_attributes,descriptor_binding=descriptor_binding)


def bound_anchor(binding,name):
    if binding.get('status')!='FRAME_BOUND' or binding.get('FRAME_BOUND') is not True or binding.get('anchor_ready') is not True:
        raise ValueError('Actual FRAME_BOUND and validated anchors required before tool motion')
    row=binding['anchors'][name]
    if row.get('inside_native_visual_aabb') is not True:raise ValueError('Anchor is outside accepted native visual bounds')
    return list(row['measured_body_point_m'])
