"""Separate initial-authoring diagnostic. No frame/anchor/action authority.

The seven-file repository Python closure is CPU-import safe. A measured bounds
candidate is used only for one declared INITIAL pose per object. No old hygiene
world, strict frame evaluator, bound_anchor, work FSM or controller is called.
"""
import gzip
import hashlib
import importlib
import itertools
import json
import math
from pathlib import Path
import shutil
import sys

from .geometry_inspection import bounds, multiply, transform, trs_matrix
from .native_mesh_frames import (_source_geometry, collect_native_mesh_observation,
                                native_rows, rigid_inverse, verify_loaded_descriptor_binding)
from .native_visual_candidate_v1 import _range, evaluate_provisional_visual_candidate

FIXTURES = ('basin_fixture', 'faucet_fixture', 'mirror_fixture', 'brush_rest', 'towel_receiver_fixture')
TOOLS = ('toothbrush', 'toothpaste', 'rinse_cup', 'face_cleanser', 'face_towel', 'moisturizer')
ORDER = FIXTURES + TOOLS
INITIAL = dict(toothbrush='care_storage_oral_shelf', toothpaste='care_storage_oral_shelf',
               rinse_cup='basin_cup_home', face_cleanser='care_storage_face_shelf',
               face_towel='bedroom_linen_home', moisturizer='bedroom_care_home')
PYTHON_CLOSURE = {
    'scripts/probe_hygiene_provisional_layout_v1.py',
    'src/household_state_bench/hygiene_provisional_layout.py',
    'src/household_state_bench/__init__.py',
    'src/household_state_bench/native_runtime_adapter.py',
    'src/household_state_bench/native_mesh_frames.py',
    'src/household_state_bench/native_visual_candidate_v1.py',
    'src/household_state_bench/geometry_inspection.py',
}
DATA_FILES = {'assets/after_work_hygiene_v1.json', 'benchmark/definitions/private_tasks.json',
              'benchmark/scenarios/after_work_hygiene_v1/definition.json',
              'benchmark/scenarios/after_work_hygiene_v1/layout_candidate_v2.json',
              'benchmark/scenarios/after_work_hygiene_v1/layout_candidate_v2_geometry_sanity.json'}
META_SHA = '2df58b6957c9fe7f1a2670cd39256ab25900b781ef54ae0f3c2fb45b070c5f61'
LAUNCH_SHA = '7c1c84f7081027e29d07d3739b789b0856c7c224fb361b89fb296571f9e99a21'
LAYOUT_REVIEW_SHA = 'f2446dcad96d94effecfd47f402f3279694b21cc450d7ede94d6ccb76c7b336a'
PREDICATE_SHA = '698d6d1878e36168096481ac8d8ce087ac33899ab1b71e97f92469dc554ea791'
MODE = 'INITIAL_PROVISIONAL_LAYOUT_RAW_ONLY'
GPU_UUID = 'GPU-87736b57-143b-db07-62c0-3ab60b4165d8'


class Unsupported(ValueError):
    """A normal measured inability, distinct from import/API/init errors."""


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    def safe(v):
        if isinstance(v, float) and not math.isfinite(v):
            return 'NaN' if math.isnan(v) else '+Infinity' if v > 0 else '-Infinity'
        if isinstance(v, dict): return {k:safe(x) for k,x in v.items()}
        if isinstance(v, (list, tuple)): return [safe(x) for x in v]
        return v
    Path(path).write_text(json.dumps(safe(value), indent=2, allow_nan=False) + '\n', encoding='utf-8')


def source_pose(points, rotation_xyzw, envelope_center_bottom):
    """Author source geometry in world axes, independently of a native origin."""
    rotation = trs_matrix(rotation_xyzw=rotation_xyzw)
    box = bounds(transform(p, rotation) for p in points)
    low, high = box['bounds_min'], box['bounds_max']
    position = [envelope_center_bottom[0]-(low[0]+high[0])/2,
                envelope_center_bottom[1]-low[1], envelope_center_bottom[2]-(low[2]+high[2])/2]
    return trs_matrix(position, rotation_xyzw)


def initial_body_pose(candidate, authored_source):
    if candidate.get('status') != 'PROVISIONAL_BOUNDS_CONSISTENT_CANDIDATE':
        raise Unsupported('No single measured provisional candidate')
    for flag in ('FRAME_BOUND', 'anchor_ready', 'native_authority', 'action_authority',
                 'native_ready', 'semantic_anchor_validated'):
        if candidate.get(flag) is not False:
            raise ValueError('Candidate authority boundary changed: '+flag)
    return multiply(authored_source, rigid_inverse(candidate['provisional_body_from_source_rows']))


def parent_origin(parent_id, furniture_positions, authored_sources):
    if parent_id in authored_sources:
        # An imported body origin can differ by M; it is not a fixture region.
        return [authored_sources[parent_id][i][3] for i in range(3)]
    return list(furniture_positions[parent_id])


def positive_world_boxes(observation):
    if (observation.get('collection_errors') or not isinstance(observation.get('nodes'), list)
            or observation.get('native_visual_node_count') != len(observation['nodes'])):
        raise Unsupported('Incomplete post-authoring native positive-bound observation')
    boxes, unresolved = [], []
    for row in observation['nodes']:
        box = _range(row['mesh_bb'])
        if box['classification'] != 'POSITIVE_EXTENT_NUMERIC_BOUND':
            unresolved.append(row['index'])
            continue
        xyz = [transform(p, row['world_rows']) for p in itertools.product(
            *[(box['min'][i], box['max'][i]) for i in range(3)])]
        bb = bounds(xyz)
        boxes.append(dict(node_index=row['index'], min=bb['bounds_min'], max=bb['bounds_max']))
    if not boxes:
        raise Unsupported('No reported positive native own bounds after authoring')
    return dict(boxes=boxes, unresolved_node_indices=unresolved,
                min=[min(b['min'][i] for b in boxes) for i in range(3)],
                max=[max(b['max'][i] for b in boxes) for i in range(3)],
                live_drawable_membership_verified=False)


def overlap_rows(objects):
    result = []
    for ia, a in enumerate(objects):
        for b in list(objects)[ia+1:]:
            hits = []
            for aa in objects[a]['boxes']:
                for bb in objects[b]['boxes']:
                    depth = [min(aa['max'][k], bb['max'][k])-max(aa['min'][k], bb['min'][k]) for k in range(3)]
                    if all(x > 0 for x in depth):
                        hits.append(dict(a_node=aa['node_index'], b_node=bb['node_index'], depth_xyz_m=depth,
                                         exceeds_existing_1mm_each_axis=all(x > .001 for x in depth)))
            if hits:
                result.append(dict(objects=[a, b], reported_positive_box_intersections=hits))
    return result


def validate_source_review(report, pins):
    if (report.get('status') != 'PASS' or report.get('scope') != 'hygiene_provisional_layout_source_and_input_gates'
            or report.get('source_sha256') != {k:pins[k] for k in PYTHON_CLOSURE}
            or report.get('selected_data_sha256') != {k:pins[k] for k in DATA_FILES}):
        raise ValueError('Exact independent source and selected-data review missing')


def floor_snap_record(point, snap):
    return dict(requested=list(point), snapped=list(snap))


def preflight(repo, plan_path, expected):
    """Exact CPU file gates only. A draft with seed/runtime/output None cannot run."""
    repo = Path(repo).resolve()
    if sha(plan_path) != expected:
        raise ValueError('Exact ROOT prospective plan hash required')
    p = read(plan_path)
    if (p.get('kind') != 'hygiene_provisional_initial_layout_v1' or p.get('mode') != MODE
            or p.get('status') != 'FROZEN_PROSPECTIVE' or type(p.get('seed')) is not int or p['seed'] < 0
            or p.get('source_episode_id') != '9502' or type(p.get('physical_gpu')) is not int
            or p['physical_gpu'] != 0 or p.get('gpu_uuid') != GPU_UUID):
        raise ValueError('Only a fresh explicitly frozen initial-layout diagnostic is allowed')
    control = Path(p['gpu_control_root']).resolve()
    if str(control) != '/home/users/junwoojung/household-state-bench' or repo != control/'task_worktrees/hygiene-provisional-layout-v1':
        raise ValueError('Exact shared-control and isolated task root required')
    out = Path(p['output']).resolve()
    if out != repo/'outputs/hygiene_provisional_layout_v1' or out.exists():
        raise ValueError('Fresh task-owned output required')
    pins = p['source_sha256']
    if set(pins) != PYTHON_CLOSURE | DATA_FILES:
        raise ValueError('Exact seven Python plus five data-file closure required')
    for rel, digest in pins.items():
        file = (repo/rel).resolve()
        if not file.is_relative_to(repo) or sha(file) != digest:
            raise ValueError('Pinned task source/data differs: '+rel)
    for field in ('source_review', 'layout_review', 'visual_candidate_review'):
        row = p[field]
        if sha(row['path']) != row['sha256']:
            raise ValueError('Review raw bytes differ: '+field)
        report = read(row['path'])
        if field == 'source_review':
            validate_source_review(report, pins)
        elif field == 'layout_review':
            if (row['sha256'] != LAYOUT_REVIEW_SHA or report.get('status') != 'PASS_DESIGN_ONLY'
                    or report.get('schema') != 'hygiene_layout_candidate_v2_independent_design_review'
                    or any(report['inputs'][key]['sha256'] != pins[path] for key,path in (
                        ('candidate','benchmark/scenarios/after_work_hygiene_v1/layout_candidate_v2.json'),
                        ('geometry_sanity','benchmark/scenarios/after_work_hygiene_v1/layout_candidate_v2_geometry_sanity.json')))):
                raise ValueError('Exact design-only layout peer does not bind this candidate')
        elif (report.get('status') != 'PASS' or report.get('schema') != 'native_visual_candidate_independent_source_review_v2'
                or any(pins.get(rel) != digest for rel,digest in report['source_sha256'].items())):
            raise ValueError('Exact nonauthoritative visual-candidate peer source map required')
    layout = read(repo/'benchmark/scenarios/after_work_hygiene_v1/layout_candidate_v2.json')
    if (layout.get('stage') != 'CPU_REVIEW_REQUIRED_CANDIDATE' or layout.get('native_validated') is not False
            or tuple(layout['fixtures']) != FIXTURES or len(layout['regions']) != 13):
        raise ValueError('Expected immutable CPU candidate layout only')
    definition = read(repo/'benchmark/scenarios/after_work_hygiene_v1/definition.json')
    if {x['id']: x['initial_support'] for x in definition['logical_objects']} != INITIAL:
        raise ValueError('Original personal-care source map changed')
    manifest = read(repo/'assets/after_work_hygiene_v1.json')
    rows = {r['id']: r for r in manifest['assets']}
    if set(rows) != set(ORDER) or len(rows) != len(manifest['assets']):
        raise ValueError('Exactly original11 templates required')
    if sha(p['runtime']['path']) != p['runtime']['sha256']:
        raise ValueError('Runtime bytes differ')
    runtime = read(p['runtime']['path'])
    external = p['external_files']
    if len(external) != 4 or {x['role'] for x in external} != {'dataset', 'humanoid_urdf', 'humanoid_motion', 'scene_config'}:
        raise ValueError('Exact four original runtime data roles required')
    ext = {}
    for row in external:
        file = Path(row['path']).resolve()
        if sha(file) != row['sha256']:
            raise ValueError('External bytes differ: '+row['role'])
        ext[row['role']] = str(file)
    for key in ('dataset', 'humanoid_urdf', 'humanoid_motion'):
        if str(Path(runtime[key]).resolve()) != ext[key]:
            raise ValueError('Runtime external target differs')
    with gzip.open(runtime['dataset'], 'rt', encoding='utf-8') as stream:
        source = json.load(stream)
    episode = [e for e in source['episodes'] if str(e.get('episode_id')) == '9502']
    if len(episode) != 1 or str((Path(runtime['scenes_dir'])/Path(episode[0]['scene_dataset_config']).name).resolve()) != ext['scene_config']:
        raise ValueError('Original source house scene binding differs')
    predicate = p['predicate_source']
    if (Path(predicate['path']).resolve() != (Path(runtime['partnr_root'])/'habitat_llm/agent/env/evaluation/predicate_wrappers.py').resolve()
            or predicate['sha256'] != PREDICATE_SHA or sha(predicate['path']) != predicate['sha256']):
        raise ValueError('Existing support predicate source pin required')
    for row in rows.values():
        root = repo if row['root'] == 'repository' else Path(runtime['upstream_handoff_root']).resolve()
        cfg = (root/row['object_config']).resolve()
        if sha(cfg) != row['config_sha256']:
            raise ValueError('Original config differs: '+row['id'])
        config = read(cfg)
        for field, name, digest in (('render_asset', 'mesh', 'mesh_sha256'), ('collision_asset', 'collision_mesh', 'collision_sha256')):
            name = name if name in row else 'mesh'
            digest = digest if digest in row else 'mesh_sha256'
            target = (root/row[name]).resolve()
            if (cfg.parent/config[field]).resolve() != target or sha(target) != row[digest]:
                raise ValueError('Config-resolved original payload differs: '+row['id'])
    for key, digest in (('metadata', META_SHA), ('parent_launch', LAUNCH_SHA)):
        row = p['descriptor_proof'][key]
        if row['sha256'] != digest or sha(row['path']) != digest:
            raise ValueError('Exact prior SDK descriptor raw-file proof required')
    inventory = p['seed_inventory']
    if sha(inventory['path']) != inventory['sha256']:
        raise ValueError('Seed inventory raw differs')
    inv = read(inventory['path'])
    if (inv.get('kind') != 'household_state_bench.seed_inventory' or inv.get('status') != 'UNUSED_SEED_CONFIRMED'
            or inv.get('candidate_seed') != p['seed'] or type(inv.get('candidate_seed')) is not int
            or inv.get('remote_inventory_completed') is not True
            or inv.get('inventory_scope') != 'local_and_remote_owned_project_records'):
        raise ValueError('Fresh owned-project local+remote seed inventory required')
    for key in ('consumed_seeds', 'protected_seeds'):
        values = inv.get(key)
        if not isinstance(values, list) or any(type(x) is not int for x in values) or p['seed'] in values:
            raise ValueError('Consumed/protected seed')
    if set(inv.get('evidence', {})) != {'local', 'remote'}:
        raise ValueError('Both raw inventory scopes required')
    for row in inv['evidence'].values():
        path = (repo/row['path']).resolve()
        if not path.is_relative_to(repo) or sha(path) != row['sha256']:
            raise ValueError('Raw seed evidence differs')
    return p, runtime, source, rows, layout, out, control


def run_layout(repo, p, runtime, source, rows, layout, out, report):
    """Only called by an explicitly frozen manual CLI under the shared GPU lock."""
    report['stage'] = 'PRE_ENV_SDK_DESCRIPTOR_BINDING'
    write(out/'result.partial.json', report)
    import habitat_sim as hs
    import habitat_sim.scene
    import magnum as mn
    from .native_runtime_adapter import build_scene_survey_dataset, write_survey_dataset, initialize_native_scene
    binding = verify_loaded_descriptor_binding(read(p['descriptor_proof']['metadata']['path']),
                                               read(p['descriptor_proof']['parent_launch']['path']))
    report['descriptor_input_binding'] = dict(records=binding.records, authority='SDK_READS_ONLY_NOT_ASSET_FRAME_BINDING')
    episode = 'survey_hygiene_provisional_layout_'+str(p['seed'])
    scaffold = out/'empty_scene.json.gz'
    write_survey_dataset(scaffold, build_scene_survey_dataset(source, '9502', episode))
    runtime = dict(runtime, output=str(out), object_template_dirs=[])
    write(out/'runtime.json', runtime)
    env = None
    def save(): write(out/'result.partial.json', report)
    try:
        report['stage'] = 'ENV_INITIALIZATION'; save()
        env, _, _ = initialize_native_scene(runtime, scaffold, episode, p['seed'], out,
                                           initialization_audit=report['initialization'])
        sim, rom = env.sim, env.sim.get_rigid_object_manager()
        initial_time = float(sim.get_world_time()); report['world_time_before_authoring'] = initial_time
        def actor_state():
            return {str(uid): dict(joints=[float(v) for v in sim.agents_mgr[uid].articulated_agent.sim_obj.joint_positions],
                body=native_rows(sim.agents_mgr[uid].articulated_agent.sim_obj.transformation),
                grasped=bool(sim.agents_mgr[uid].grasp_mgr.is_grasped),
                held_id=int(sim.agents_mgr[uid].grasp_mgr.snap_idx) if sim.agents_mgr[uid].grasp_mgr.is_grasped else None) for uid in (0, 1)}
        actors_before = actor_state(); report['actors_before'] = actors_before
        task = next(x for x in read(repo/'benchmark/definitions/private_tasks.json') if x['case_id'] == '9502')
        locations = {x['id']: x for x in task['locations']}
        furniture = {k: rom.get_object_by_handle(locations[k]['handles'][0]) for k in ('table_37', 'bench_48', 'table_22')}
        if any(o is None for o in furniture.values()): raise Unsupported('Declared original furniture missing')
        report['furniture'] = {k: dict(native_id=int(o.object_id), handle=o.handle, body=native_rows(o.transformation)) for k, o in furniture.items()}
        positions = {k: list(o.translation) for k, o in furniture.items()}
        objects, authored, world_boxes, parents, support_heights = {}, {}, {}, {}, {}
        def surface(parent, xyz, label):
            ray = hs.geo.Ray(mn.Vector3(float(xyz[0]), 3., float(xyz[2])), mn.Vector3(0, -1, 0))
            hits = sim.cast_ray(ray).hits
            raw = [dict(native_id=int(h.object_id), point=list(h.point), normal=list(h.normal)) for h in hits]
            matches = [h for h in raw if h['native_id'] == int(parent.object_id) and h['normal'][1] > .8]
            report['support_rays'][label] = dict(parent_native_id=int(parent.object_id), requested_xz=[xyz[0], xyz[2]], hits=raw)
            save()
            if not matches: raise Unsupported('No declared-parent support ray: '+label)
            return matches[0]['point'][1]
        def place(key, target, rotation, parent, support_height):
            row, record = rows[key], report['templates'][key]
            record['status'] = 'IMPORTING'; save()
            root = repo if row['root'] == 'repository' else Path(runtime['upstream_handoff_root'])
            manager = sim.get_object_template_manager(); ids = manager.load_configs(str(root/row['object_config']))
            if len(ids) != 1: raise RuntimeError('Exactly one original template required: '+key)
            attr = manager.get_template_by_id(ids[0])
            record['original_template_policy'] = dict(com=list(attr.com), compute_COM_from_shape=bool(attr.compute_COM_from_shape), margin=float(attr.margin), scale=list(attr.scale), mass=float(attr.mass))
            # Same explicitly frozen attribute policy as existing hygiene, not a search.
            attr.compute_COM_from_shape=False; attr.com=mn.Vector3(0,0,0); attr.margin=.001
            record['effective_template_policy'] = dict(com=list(attr.com), compute_COM_from_shape=bool(attr.compute_COM_from_shape),
                margin=float(attr.margin), mass=float(attr.mass), scale=list(attr.scale))
            template = manager.register_template(attr, 'hygiene_provisional_initial_'+key)
            report['attempted_templates'].append(key)
            record['native_import_calls'] = 1; save()
            obj = rom.add_object_by_template_id(template)
            if obj is None: raise RuntimeError('Original template import returned no object')
            record['native_id'] = int(obj.object_id)
            if int(obj.object_id) in {int(o.object_id) for o in list(objects.values())+list(furniture.values())}:
                raise RuntimeError('New native template ID collides with an existing declared object')
            objects[key] = obj
            obj.motion_type = hs.physics.MotionType.KINEMATIC
            record.update(status='OBSERVING_ORIGINAL_IMPORT', native_id=int(obj.object_id),
                actual_native_class=dict(module=type(obj).__module__, name=type(obj).__qualname__, mro=[c.__module__+'.'+c.__qualname__ for c in type(obj).__mro__]))
            save()
            observation = collect_native_mesh_observation(obj, descriptor_binding=binding)
            record['origin_observation'] = observation
            raw = (root/row['mesh']).read_bytes()
            candidate = evaluate_provisional_visual_candidate(observation, raw, template_attributes={'scale':list(attr.scale)})
            record['candidate'] = candidate; save()
            source_geometry, _ = _source_geometry(raw)
            points = [point for primitive in source_geometry['primitive_bounds'] for point in primitive['points']]
            A = source_pose(points, rotation, target)
            body = initial_body_pose(candidate, A)
            record.update(status='AUTHORING_INITIAL_POSE_ONCE', authored_source_world_rows=A,
                requested_body_world_rows=body, source_grip=row.get('grip_local_m'), source_tip=row.get('tip_local_m'),
                markers_scope='SOURCE_PROVENANCE_ONLY_OPERATION_NOT_ATTEMPTED')
            save()
            # Magnum iterables are columns. Conversion is explicit, then read back.
            record['initial_authoring_pose_calls'] = 1
            report['initial_authoring_pose_calls'] += 1; save()
            obj.transformation = mn.Matrix4([[body[r][c] for r in range(4)] for c in range(4)])
            actual = native_rows(obj.transformation)
            record['actual_body_world_rows'] = actual
            record['initial_pose_readback_max_error'] = max(abs(body[i][j]-actual[i][j]) for i in range(4) for j in range(4))
            if record['initial_pose_readback_max_error'] > 1e-5: raise RuntimeError('Initial body pose setter readback differs')
            record['initial_pose_readback_verified'] = True
            report['initial_authoring_readbacks_verified'] += 1
            if key in FIXTURES: obj.motion_type = hs.physics.MotionType.STATIC
            authored[key], parents[key], support_heights[key] = A, parent, support_height
            record['post_authoring_observation'] = collect_native_mesh_observation(obj, descriptor_binding=binding)
            save()
            if record['post_authoring_observation'].get('native_object_id') != record['native_id']:
                raise RuntimeError('Native ID changed during initial authoring')
            world_boxes[key] = positive_world_boxes(record['post_authoring_observation'])
            record.update(status='INITIAL_AUTHORED_RAW_RECORDED', reported_positive_bounds=world_boxes[key],
                authored_bottom_target_y=target[1], actual_declared_support_height=support_height,
                support_height_source='EXISTING_NAVMESH_FLOOR_SNAP' if parent is None else 'DECLARED_PARENT_NATIVE_RAY',
                signed_visual_bottom_gap_to_declared_support_m=world_boxes[key]['min'][1]-support_height,
                authored_source_mount_point_world=(transform(layout['fixtures'][key]['mount_intent']['source_stem_floor_center_m'], A)
                    if key == 'faucet_fixture' else None))
            save()
        report['stage'] = 'FIXED_FIVE_FIXTURES'
        for key in FIXTURES:
            row = layout['fixtures'][key]; parent = furniture[row['parent']]
            point = [positions[row['parent']][i]+row['offset_m'][i] for i in range(3)]
            if row['height_mode'] == 'surface':
                support_point = list(point)
                if key == 'faucet_fixture':
                    mount = row['mount_intent']['desired_stem_world_offset_from_parent_surface_m']
                    support_point = [positions[row['parent']][i]+mount[i] for i in range(3)]
                height = surface(parent, support_point, 'fixture_'+key)
                point[1] = height+row['offset_m'][1]
            elif row['height_mode'] == 'floor':
                snap = list(sim.pathfinder.snap_point(mn.Vector3(point)))
                report['floor_snap'] = floor_snap_record(point, snap); save()
                if not all(math.isfinite(v) for v in snap): raise Unsupported('Declared floor point has nonfinite snap')
                if math.hypot(snap[0]-point[0],snap[2]-point[2]) > .04: raise Unsupported('Declared floor point off navmesh; no search')
                height = snap[1]; point[1] = height+row['offset_m'][1]
                parent = None  # Table37 anchors XZ; it is not the floor receiver's support.
            else: raise ValueError('Unknown frozen height mode')
            place(key, point, row['source_rotation_xyzw'], parent, height)
        report['stage'] = 'THIRTEEN_FIXED_REGION_RAYS'
        regions = {}
        for key, row in layout['regions'].items():
            parent = objects.get(row['parent']) or furniture.get(row['parent'])
            origin = parent_origin(row['parent'], positions, authored)
            anchor = [origin[i]+row['offset_m'][i] for i in range(3)]
            height = surface(parent, anchor, 'region_'+key); anchor[1] = height+.002
            regions[key] = dict(anchor=anchor, parent=parent, measured_support_height=height)
            report['regions'][key] = dict(anchor=anchor, parent_native_id=int(parent.object_id),
                origin=origin, origin_scope='AUTHORED_SOURCE_FRAME' if row['parent'] in authored else 'ACTUAL_FURNITURE_TRANSLATION',
                future_grip_use='NOT_ATTEMPTED_NO_SEMANTIC_ANCHOR_AUTHORITY')
        report['stage'] = 'SIX_SOURCE_LOCATION_TOOLS'
        for key in TOOLS:
            region = INITIAL[key]; point = list(regions[region]['anchor'])
            extra = layout.get('source_item_offsets_m', {}).get(key, [0,0,0])
            point = [point[i]+extra[i] for i in range(3)]
            # The actual ray must be at the item-offset point, not just zone center.
            height = surface(regions[region]['parent'], point, 'tool_'+key)
            point[1] = height+.002
            place(key, point, [0,0,0,1], regions[region]['parent'], height)
            report['templates'][key]['initial_region'] = region
        predicate_module = importlib.import_module('habitat_llm.agent.env.evaluation.predicate_wrappers')
        if Path(predicate_module.__file__).resolve() != Path(p['predicate_source']['path']).resolve() or sha(predicate_module.__file__) != p['predicate_source']['sha256']:
            raise RuntimeError('Actual loaded existing support predicate binding differs')
        for key, obj in objects.items():
            record = report['templates'][key]
            try:
                if parents[key] is None:
                    proposition = predicate_module.SimBasedPredicates.is_on_floor(sim, [obj.handle])
                    call = dict(function='SimBasedPredicates.is_on_floor', object_handles=[obj.handle],
                                source_semantics='Existing wrapper delegates to on_floor with largest indoor island; not contact-force support.')
                else:
                    proposition = predicate_module.SimBasedPredicates.is_on_top(sim, [obj.handle], [parents[key].handle])
                    call = dict(function='SimBasedPredicates.is_on_top', object_handles=[obj.handle], receptacle_handles=[parents[key].handle],
                                source_semantics='Existing wrapper compares above(sim,obj) returned object handles, with original defaults; unchanged.')
                if type(proposition.is_satisfied) is not bool: raise TypeError('PropositionResult.is_satisfied must be bool')
                record['existing_predicate_result'] = dict(status='MEASURED', call=call,
                    is_satisfied=proposition.is_satisfied, info=proposition.info, source_sha256=PREDICATE_SHA)
            except (AttributeError, KeyError, TypeError, ValueError, RuntimeError) as error:
                record['existing_predicate_result'] = dict(status='NOT_MEASURED', error=repr(error), source_sha256=PREDICATE_SHA)
            record['support_semantics'] = 'Existing predicate unchanged, distinct from numeric bottom-gap and positive bounds; not task success.'
        report['positive_box_overlaps'] = overlap_rows(world_boxes)
        measured = all(report['templates'][k]['existing_predicate_result']['status'] == 'MEASURED' for k in ORDER)
        report['measured_support_negatives'] = [k for k in ORDER if report['templates'][k]['existing_predicate_result'].get('is_satisfied') is False]
        report['status'] = ('UNSUPPORTED_REQUIRED_SUPPORT_MEASUREMENT' if not measured else
            'COMPLETE_RAW_WITH_SUPPORT_OR_OVERLAP_CONCERNS' if report['measured_support_negatives'] or report['positive_box_overlaps']
            else 'COMPLETE_RAW_INITIAL_LAYOUT_PENDING_INTERPRETATION')
        report['prerequisite_pass'] = False
        report['regions_complete'] = len(regions) == 13
    except Unsupported as error:
        report.update(status='UNSUPPORTED_INITIAL_LAYOUT', failure=repr(error))
    except BaseException as error:
        report.update(status='DIAGNOSTIC_ERROR', failure=repr(error))
        raise
    finally:
        if env is not None:
            try:
                report['world_time_after_authoring'] = float(env.sim.get_world_time())
                report['actors_after'] = actor_state()
                report['actors_unchanged'] = report.get('actors_before') == report['actors_after']
                report['native_time_unchanged'] = report.get('world_time_before_authoring') == report['world_time_after_authoring']
                if not report['actors_unchanged'] or not report['native_time_unchanged']:
                    report.update(status='DIAGNOSTIC_ERROR', invariant_failure='Actor state or native clock changed')
            except BaseException as error:
                report.update(status='DIAGNOSTIC_ERROR', final_observation_error=repr(error))
                raise
            finally:
                try:
                    env.env.close(); report['owned_environment_closed'] = True
                except BaseException as error:
                    report.update(status='DIAGNOSTIC_ERROR', cleanup_error=repr(error)); raise
        save()
