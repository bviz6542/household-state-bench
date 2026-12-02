"""Dinner's three simultaneous native cameras and separate viewer recording.

Reuse common camera geometry and layout without changing the family protocol.
These progress overlays are viewer-only and are never model input images.
"""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path


PUBLIC_DINNER_STATIONS = ('fridge', 'input_counter', 'sink', 'chopping_board', 'stove', 'cupboard', 'dining_table')
RAW_VIEW_ORDER = ('bird', 'human', 'robot')


def public_station_camera_plan(stations):
    """Freeze a station-only candidate PLAN; do not select/render it here.

    A 90-degree horizontal FOV/4:3 aspect is only a planning assumption. Actual
    projection, hood rays, complete dining-surface bounds and readable contents
    must be checked in a new native run before replacing the current bird. This
    intentionally isolates raw pre/post capture from an unverified camera change.
    """
    if set(stations) != set(PUBLIC_DINNER_STATIONS):
        raise ValueError('Exact public static dinner-station anchors required')
    fixed = {}
    for key in PUBLIC_DINNER_STATIONS:
        point = tuple(float(v) for v in stations[key])
        if len(point) != 3 or not all(math.isfinite(v) for v in point):
            raise ValueError('Three finite coordinates required per public station')
        fixed[key] = point
    lower = [min(p[i] for p in fixed.values()) for i in range(3)]
    upper = [max(p[i] for p in fixed.values()) for i in range(3)]
    center = [(lower[i] + upper[i]) / 2 for i in range(3)]
    margin = .9
    height = max((upper[0] - lower[0] + 2 * margin) / 2,
                 (upper[2] - lower[2] + 2 * margin) / 1.5) * 1.15
    return dict(status='UNVALIDATED_CANDIDATE_PLAN_NOT_APPLIED', selected_at_setup=False,
        source='PUBLIC_FIXED_STATION_ANCHORS_ONLY', public_station_anchors={k:list(v) for k,v in fixed.items()},
        candidate=dict(eye=[center[0], upper[1] + height, center[2]],
                       target=[center[0], center[1], center[2] + .01]),
        assumed_horizontal_fov_degrees=90, assumed_aspect_ratio=4/3,
        anchor_padding_m=margin, full_dining_surface_bounds_supplied=False,
        native_occlusion_tested=False, pot_contents_readability='UNVALIDATED',
        implementation_scope='Current bird remains unchanged; apply only after actual full-surface projection and hood/content-ray review.')


def audit_public_station_projection(stations, camera):
    """Audit actual saved projection; anchors in frame do not prove visibility."""
    from .family_visualization import project_world
    if not {'view', 'projection', 'width', 'height'} <= set(camera):
        return dict(status='UNVALIDATED_MISSING_ACTUAL_CAMERA_MATRICES', all_station_anchors_in_frame=None,
                    full_dining_surface_in_frame=None, native_occlusion_tested=False,
                    pot_contents_readability='UNVALIDATED')
    projected = {key:project_world(point, camera) for key,point in stations.items()}
    return dict(status='ACTUAL_ANCHOR_PROJECTION_ONLY_NOT_READABILITY_PASS', station_anchors=projected,
                all_station_anchors_in_frame=all(p['on_screen'] for p in projected.values()),
                full_dining_surface_in_frame=None, native_occlusion_tested=False,
                pot_contents_readability='UNVALIDATED_NO_CONTENTS_RAY_OR_PIXEL_TEST')


class DinnerRecorder:
    def __init__(self, sim, objects, jobs, workflow, out, repo, *, ingredients, settings, containers,
                 public_static_stations=None, fixed_bird_geometry=None, stove_closeup_geometry=None,
                 robot_controller='scripted_reference',scenario_id='dinner_preparation_v4',stir_pose_active=None,work_detail=None,visual_observation=None):
        if robot_controller not in ('scripted_reference','frozen_qwen27b','scripted_teacher','frozen_mlp_head'):
            raise ValueError('Explicit supported Dinner robot controller required')
        self.robot_controller=robot_controller
        self.scenario_id=scenario_id
        self.stir_pose_active=(lambda:False)if stir_pose_active is None else stir_pose_active
        self.work_detail=work_detail
        self.visual_observation=visual_observation
        self._last_v7_sample=None
        self._v8_filled_sample_count=0
        self._handoff_sampled=False
        self._detail_saved_ticks=set()
        self._detail_kinds=set()
        self.sim, self.objects, self.jobs, self.flow = sim, objects, jobs, workflow
        self.out, self.repo = Path(out), Path(repo)
        self.ingredients, self.settings, self.containers = ingredients, settings, containers
        self.visualizers, self.records, self.frame_id = {}, [], 0
        self.metadata = (self.out / 'frame_metadata.jsonl').open('x', encoding='utf-8')
        self.samples = set()
        self.overhead = dict(eye=[-8.8, 13.3, -4.6], target=[-8.8, .3, -4.59])
        self.public_stations = {} if public_static_stations is None else deepcopy(public_static_stations)
        self.camera_plan = None if not self.public_stations else public_station_camera_plan(self.public_stations)
        if self.camera_plan:
            self.camera_plan['actual_fixed_bird'] = deepcopy(self.overhead)
            if fixed_bird_geometry is not None:
                self.camera_plan['actual_fixed_bird_scope']='LEGACY_INITIAL_CAMERA_BEFORE_OPTIONAL_FIXED_SELECTOR'
                self.camera_plan['authoritative_optional_selection_audit']='dinner_fixed_bird_selection.json'
            with (self.out / 'dinner_bird_camera_plan.json').open('x', encoding='utf-8') as stream:
                json.dump(self.camera_plan, stream, indent=2, allow_nan=False)
        self._previous_recorded_raw = None
        self._ready_transition_recorded = False
        self._fixed_bird_geometry = deepcopy(fixed_bird_geometry)
        self._fixed_bird_done = False
        self._frozen_bird_camera = None
        self._stove_geometry=deepcopy(stove_closeup_geometry)
        self._stove_setup_done=False
        self._stove_visualizer=None
        self._stove_camera=None
        self._frozen_stove_camera=None

    def _render_stove(self,camera):
        import magnum as mn
        from .family_visualization import _render
        return _render(self._stove_visualizer,camera,mn.Vector3)

    def _stove_ray_hits(self,eye,target):
        import habitat_sim as hs
        import magnum as mn
        delta=[target[i]-eye[i]for i in range(3)];length=math.sqrt(sum(v*v for v in delta))
        ray=hs.geo.Ray(mn.Vector3(eye),mn.Vector3([v/length for v in delta]))
        return [dict(object_id=int(hit.object_id),ray_distance=float(hit.ray_distance))
                for hit in self.sim.cast_ray(ray,max_distance=length).hits]

    def _ensure_stove_visualizer(self):
        if self._stove_visualizer is None:
            from habitat.sims.habitat_simulator.debug_visualizer import DebugVisualizer
            self._stove_visualizer=DebugVisualizer(self.sim,resolution=(600,600))
        # Existing owned cleanup loop closes this dedicated visualizer too.
        self.visualizers['operator_stove_closeup']=self._stove_visualizer

    def _record_stove_candidate(self,camera,image,metadata):
        """Keep every actual candidate pixel image, including rejected views."""
        directory=self.out/'operator_stove_candidates';directory.mkdir(exist_ok=True)
        path=directory/('candidate_%02d.png'%camera['candidate'])
        with path.open('xb')as stream:
            image.save(stream,format='PNG')
        return dict(path=str(path.relative_to(self.out)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    bytes=path.stat().st_size,operator_only=True,model_input=False,
                    image_is_geometry_pass_evidence=False)

    def capture_operator_stove(self,capture, *, tick,native_time_seconds,frame_id):
        """Capture separate source at THIS instant, never modify original3 keys."""
        if self._stove_geometry is None:
            return
        self._ensure_stove_visualizer()
        if not self._stove_setup_done:
            from .dinner_stove_camera import select_stove_closeup
            selected=select_stove_closeup(self._stove_geometry,render_candidate=self._render_stove,
                ray_hits=self._stove_ray_hits,candidate_image_sink=self._record_stove_candidate)
            if float(self.sim.get_world_time())!=native_time_seconds:
                raise RuntimeError('Stove setup selection advanced native time')
            with (self.out/'dinner_stove_closeup_selection.json').open('x',encoding='utf-8')as stream:
                json.dump(selected['audit'],stream,indent=2,allow_nan=False)
            self._stove_camera=deepcopy(selected['camera']);self._frozen_stove_camera=deepcopy(self._stove_camera)
            self._stove_setup_done=True
        if self._stove_camera is None:
            return  # Honest NOT_SELECTED audit, no substitute source/PNG.
        if self._stove_camera!=self._frozen_stove_camera:
            raise RuntimeError('Fixed stove source footprint changed after setup')
        image,camera=self._render_stove(deepcopy(self._stove_camera))
        if float(self.sim.get_world_time())!=native_time_seconds:
            raise RuntimeError('Stove source rendering advanced native time')
        if camera.get('eye')!=self._stove_camera['eye']or camera.get('target')!=self._stove_camera['target']:
            raise RuntimeError('Stove raw source actual matrix camera binding changed')
        if (image.width,image.height)!=(600,600)or(camera.get('width'),camera.get('height'))!=(600,600):
            raise RuntimeError('Dedicated stove source must remain600x600')
        capture['operator_stove_closeup']=dict(image=image,camera=deepcopy(camera),tick=int(tick),
            native_time_seconds=float(native_time_seconds),frame_id=int(frame_id),operator_only=True,model_input=False)

    def _save_operator_stove(self,directory,packet, *, tick,native_time_seconds,frame_id):
        if (packet['tick'],packet['native_time_seconds'],packet['frame_id'])!=(int(tick),float(native_time_seconds),int(frame_id)):
            raise RuntimeError('Stove source must match the original triplet instant; never render retrospective pre-state')
        image_path=directory/'operator_stove_closeup.png';packet['image'].save(image_path)
        metadata=dict(tick=int(tick),native_time_seconds=float(native_time_seconds),frame_id=int(frame_id),
            camera=packet['camera'],image_file=image_path.name,image_sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(),
            source_resolution=[600,600],native_source_view_count=4,original_triplet_image_count=3,
            operator_only=True,model_input=False,model_request_sent=False,viewer_overlay=False,composite_created=False,
            native_readability_status='UNVALIDATED',same_native_instant_as_triplet=True,
            original_triplet_metadata_sha256=hashlib.sha256((directory/'metadata.json').read_bytes()).hexdigest())
        with (directory/'operator_stove_closeup_metadata.json').open('x',encoding='utf-8')as stream:
            json.dump(metadata,stream,indent=2,allow_nan=False)

    def _setup_fixed_bird(self, capture, labels, native_time):
        """Optional setup-only selection, before the first recorded frame."""
        if self._fixed_bird_geometry is None or self._fixed_bird_done:
            return
        import habitat_sim as hs
        import magnum as mn
        from .family_visualization import _render
        from .dinner_fixed_bird_camera import select_fixed_bird_camera
        def render(camera):
            return _render(self.visualizers['bird'], camera, mn.Vector3)
        def ray_hits(eye,target):
            delta=[target[i]-eye[i] for i in range(3)]
            length=math.sqrt(sum(v*v for v in delta))
            ray=hs.geo.Ray(mn.Vector3(eye),mn.Vector3([v/length for v in delta]))
            return [dict(object_id=int(hit.object_id),ray_distance=float(hit.ray_distance))
                    for hit in self.sim.cast_ray(ray,max_distance=length).hits]
        selection=select_fixed_bird_camera(self._fixed_bird_geometry,render_candidate=render,
            ray_hits=ray_hits,fallback_camera=self.overhead)
        if float(self.sim.get_world_time()) != native_time:
            raise RuntimeError('Fixed dinner camera selection advanced native time')
        self._accept_fixed_bird_selection(capture,labels,selection)

    def _accept_fixed_bird_selection(self,capture,labels,selection):
        """Bind actual selected pixels/matrices and rebuild every bird ID anchor."""
        from .family_visualization import project_world
        self.overhead=deepcopy(selection['camera'])
        if selection['image'] is not None:
            capture['frames']['bird']=selection['image']
            capture['cameras']['bird']=selection['metadata']
            capture['cameras']['bird']['view_kind']='native_fixed_public_task_bird'
            capture['projected_labels']=[dict(label,**project_world(label['world_point'],selection['metadata']))for label in labels]
            selection['image'].save(self.out/'fixed_bird_selected_setup.png')
        with (self.out/'dinner_fixed_bird_selection.json').open('x',encoding='utf-8')as stream:
            json.dump(selection['audit'],stream,indent=2,allow_nan=False)
        self._frozen_bird_camera=deepcopy(self.overhead)
        self._fixed_bird_done=True

    def save_raw_triplet(self, name, raw_capture, *, tick, native_time_seconds, frame_id, qa_only=False):
        """Write exactly three uncomposited images; phase names are operator QA."""
        if name in self.samples:
            raise ValueError('Dinner raw sample already preserved: ' + name)
        if set(raw_capture['frames']) != set(RAW_VIEW_ORDER) or set(raw_capture['cameras']) != set(RAW_VIEW_ORDER):
            raise ValueError('Exactly three same-tick native views required')
        directory = self.out / 'raw_view_samples' / name
        directory.mkdir(parents=True, exist_ok=False)
        hashes = {}
        for view in RAW_VIEW_ORDER:
            path = directory / (view + '.png')
            raw_capture['frames'][view].save(path)
            hashes[view] = hashlib.sha256(path.read_bytes()).hexdigest()
        metadata = dict(tick=int(tick), native_time_seconds=float(native_time_seconds), frame_id=int(frame_id),
            cameras=raw_capture['cameras'], sha256=hashes, model_request_sent=False, viewer_overlay=False,
            operator_phase_sampling_only=bool(qa_only), phase_names_are_model_input=False,
            native_readability_status='UNVALIDATED',
            current_object_center_projections=deepcopy(raw_capture.get('projected_labels', [])),
            object_projection_scope='Current center projection only; not object extent, native occlusion or readable content proof.',
            fixed_public_station_projection=audit_public_station_projection(self.public_stations, raw_capture['cameras']['bird'])
                if self.public_stations else None)
        with (directory / 'metadata.json').open('x', encoding='utf-8') as stream:
            json.dump(metadata, stream, indent=2, allow_nan=False)
        if raw_capture.get('operator_stove_closeup') is not None:
            self._save_operator_stove(directory,raw_capture['operator_stove_closeup'],tick=tick,
                                      native_time_seconds=native_time_seconds,frame_id=frame_id)
        self.samples.add(name)
        return dict(directory=str(directory.relative_to(self.out)), tick=int(tick),
                    native_time_seconds=float(native_time_seconds), frame_id=int(frame_id), sha256=hashes)

    def observe_ready_boundary(self, capture, *, tick, native_time_seconds, frame_id, ready,
                               record, final_hold):
        """Retain last actual pre-ready frame, then first actual post-ready frame.

        Readiness only triggers operator sampling. It never enters camera
        eye/target choice, raw pixels, public captions or a model request.
        Stills/final holds cannot replace the prior recorded simulation frame.
        """
        if not record or final_hold:
            return
        previous = self._previous_recorded_raw
        if ready and not self._ready_transition_recorded:
            before = None
            if previous is not None and previous['ready'] is False:
                before = self.save_raw_triplet('before_meal_ready', previous['capture'],
                    tick=previous['tick'], native_time_seconds=previous['time'], frame_id=previous['frame_id'], qa_only=True)
            after = self.save_raw_triplet('after_meal_ready', capture, tick=tick,
                native_time_seconds=native_time_seconds, frame_id=frame_id, qa_only=True)
            receipt = dict(status='CAPTURED_NOT_READABILITY_VALIDATED' if before else 'MISSING_PRE_READY_RECORDED_FRAME',
                operator_only=True, model_input=False, readiness_used_for_camera_selection=False,
                sampling_boundary='last recorded non-ready frame / first recorded ready frame; not sub-tick event images',
                before=before, after=after, native_readability_status='UNVALIDATED',
                public_camera_plan_applied=False)
            with (self.out / 'meal_ready_triplet_qa.json').open('x', encoding='utf-8') as stream:
                json.dump(receipt, stream, indent=2, allow_nan=False)
            self._ready_transition_recorded = True
        self._previous_recorded_raw = dict(
            capture=dict(frames={key:capture['frames'][key].copy() for key in RAW_VIEW_ORDER},
                         cameras=deepcopy(capture['cameras']), projected_labels=deepcopy(capture.get('projected_labels', []))),
            tick=int(tick), time=float(native_time_seconds),
            frame_id=int(frame_id), ready=bool(ready))
        if capture.get('operator_stove_closeup') is not None:
            packet=capture['operator_stove_closeup']
            self._previous_recorded_raw['capture']['operator_stove_closeup']={
                **{key:deepcopy(value)for key,value in packet.items()if key!='image'},'image':packet['image'].copy()}

    def actor(self, uid):
        actor = self.sim.agents_mgr[uid].articulated_agent
        yaw = float(actor.base_rot)
        return dict(position=list(actor.base_pos), forward=[math.cos(yaw), 0, -math.sin(yaw)],
                    body_height=1.3 if uid else .85)

    def clear(self, eye, target, actor_name):
        import numpy as np
        import habitat_sim as hs
        import magnum as mn
        uid = 0 if actor_name == 'robot' else 1
        actor = self.sim.agents_mgr[uid].articulated_agent.sim_obj
        excluded = {int(actor.object_id)} | {int(x) for x in actor.link_object_ids}
        grasp = self.sim.agents_mgr[uid].grasp_mgr
        if grasp.is_grasped:
            excluded.add(int(grasp.snap_idx))
        eye, target = np.asarray(eye), np.asarray(target)
        for offset in ((0, 0, 0), (.08, .06, 0), (-.08, .06, 0)):
            direction = target + np.asarray(offset) - eye
            distance = float(np.linalg.norm(direction))
            hits = self.sim.cast_ray(hs.geo.Ray(mn.Vector3(eye), mn.Vector3(direction / distance)),
                                     max_distance=distance).hits
            if any(int(h.object_id) not in excluded and float(h.ray_distance) < distance - .22 for h in hits):
                return False
        return True

    def action(self, uid):
        if uid==1 and self.stir_pose_active():
            if self.scenario_id=='dinner_preparation_v6'and self.flow.stirring_object:
                return 'STIR after adding '+self.flow.stirring_object+' | right-hand ladle'
            return 'STIR soup | right-hand ladle in pot'
        if uid == 1 and self.flow.washing_object:
            return 'WASH ' + self.flow.washing_object
        if uid == 1 and self.flow.chopping_object:
            return 'CHOP ' + self.flow.chopping_object
        job = self.jobs.get(uid)
        if job:
            e = job['event']
            return '{} {} -> {}'.format(job['phase'], e['object_id'], e['destination'])
        return 'WAIT | current idle state'

    def frame_current_work(self, capture, object_id):
        """Read-only dinner camera: keep actual hands, food and head in frame.

        The inherited close packing camera cropped chopping hands in run01.
        These candidates use current native FK only, never a future task target.
        """
        import numpy as np
        import magnum as mn
        import habitat_sim as hs
        from .family_visualization import _render, project_world
        human = self.sim.agents_mgr[1].articulated_agent
        hands = [np.asarray(human.ee_transform(h).translation, dtype=float) for h in (0, 1)]
        heads = [link for link in human.sim_obj.get_link_ids()
                 if human.sim_obj.get_link_name(link).lower() == 'head']
        if len(heads) != 1:
            capture['cameras']['human'].update(work_framing_verified=False, work_framing_failure='native_head_not_unique')
            return
        transform = human.sim_obj.get_link_scene_node(heads[0]).absolute_transformation
        transform = transform() if callable(transform) else transform
        head = np.asarray(transform.translation, dtype=float)
        food = np.asarray(self.objects[object_id].translation, dtype=float)
        points = hands + [food, head]
        center = np.mean(points, axis=0)
        forward = np.asarray(self.actor(1)['forward']); side = np.asarray([-forward[2], 0, forward[0]])
        attempts = []
        for distance in (1.4, 1.8, 2.2):
            for sign in (1., -1.):
                # A person facing this kitchen's sink/board faces a wall. View
                # the actual work from the open room side and above the hands.
                eye = center - forward * distance * .15 + side * sign * distance + np.asarray([0, 1.4, 0])
                clear = self.clear(eye, center, 'human')
                attempts.append(dict(distance=distance, side=sign, clear=clear))
                if not clear:
                    continue
                # The center ray deliberately excludes the photographed actor.
                # Separately reject torso/head occlusion of hands or food using
                # actual scene rays without excluding that actor. The final
                # 12cm permits the target prop/hand surface before its FK origin.
                visible = True
                for point in hands + [food]:
                    direction = point - eye; length = float(np.linalg.norm(direction))
                    hits = self.sim.cast_ray(hs.geo.Ray(mn.Vector3(eye), mn.Vector3(direction / length)),
                                             max_distance=length).hits
                    if any(float(hit.ray_distance) < length - .12 for hit in hits):
                        visible = False; break
                attempts[-1]['work_points_ray_clear'] = visible
                if not visible:
                    continue
                camera = dict(eye=eye.tolist(), target=center.tolist(), up=[0., 1., 0.],
                              mode='current_work_hands_head_food_v4', visibility_tested=True, clear=True)
                raw, metadata = _render(self.visualizers['human'], camera, mn.Vector3)
                projected = [project_world(p, metadata) for p in points]
                framed = all(p['on_screen'] and .08 * raw.width <= p['x'] <= .92 * raw.width
                             and .08 * raw.height <= p['y'] <= .92 * raw.height for p in projected)
                attempts[-1]['framed'] = framed
                if framed:
                    metadata.update(work_framing_verified=True, work_points_ray_clear=True, measured_work_points=[p.tolist() for p in points],
                                    work_point_order=['left_hand', 'right_hand', 'food', 'native_head'],work_camera_attempts=attempts)
                    capture['frames']['human'], capture['cameras']['human'] = raw, metadata
                    return
        capture['cameras']['human'].update(work_framing_verified=False, work_framing_failure='no_clear_framed_candidate',
                                         work_camera_attempts=attempts)

    def _capture_raw(self, *, tick):
        """Current native pixels only; no progress/ready/future-state reads."""
        from .family_visualization import capture_native_views
        before = float(self.sim.get_world_time())
        if self._frozen_bird_camera is not None and self.overhead!=self._frozen_bird_camera:
            raise RuntimeError('Fixed dinner bird camera changed after setup selection')
        labels = [dict(key=k, label=k, world_point=list(o.translation))
                  for k, o in self.objects.items() if float(o.translation[1]) > -20]
        working = self.flow.washing_object or self.flow.chopping_object
        if not working and getattr(self,'scenario_id',None)=='dinner_preparation_v8':
            working=self.flow.portioning_bowl
        if self.stir_pose_active():working='meal_pot'
        capture = capture_native_views(self.sim, robot=self.actor(0), human=self.actor(1),
            overhead=self.overhead, labels=labels,
            human_work_target=list(self.objects[working].translation) if working else None,
            visualizers=self.visualizers, occlusion_test=self.clear)
        self.visualizers = capture['visualizers']
        self._setup_fixed_bird(capture,labels,before)
        if working:
            self.frame_current_work(capture, working)
        self.capture_operator_stove(capture,tick=tick,native_time_seconds=before,frame_id=self.frame_id)
        if self.work_detail is not None:
            kind='chop'if self.flow.chopping_object else'stir'if self.stir_pose_active()else None
            if kind:
                props={'food':self.objects[self.flow.chopping_object]}if kind=='chop'else{}
                detail=self.work_detail.capture(kind,tick=tick,native_time=before,object_positions=props)
                capture['operator_work_detail']=detail
                if detail['image']is not None and(kind,tick)not in self._detail_saved_ticks and(tick%10==0 or kind not in self._detail_kinds):
                    path=self.out/'work_detail'/('work_detail_%s_tick%06d.png'%(kind,tick))
                    with path.open('xb')as stream:detail['image'].save(stream,format='PNG')
                    self._detail_saved_ticks.add((kind,tick));self._detail_kinds.add(kind)
        if float(self.sim.get_world_time()) != before:
            raise RuntimeError('Dinner cameras advanced the native world')
        if self.visual_observation is not None:
            camera=deepcopy(capture['cameras']['bird'])
            camera.update(capture_tick=tick,capture_native_time_seconds=before)
            observation=self.visual_observation.capture(tick=tick,native_time=before,
                global_bird_image=capture['frames']['bird'],global_bird_camera=camera)
            if observation['image']is None:
                raise RuntimeError('V7 fixed kitchen view not selected; preserve failure instead of substituting a raw image')
            capture['v7_visual_observation']=observation
        return capture,before,labels

    def capture_for_model(self,tick):
        """Read current source images without viewer composition or sampling.

        ``frame_id`` is the current recorder slot, not a claim that this model-
        only capture was encoded. It does not increment the encoded counter.
        The optional fourth-source packet is deliberately separate and remains
        operator-only until the caller's explicit strict exporter maps it.
        Rich actual camera metadata is retained for provenance; no captions,
        workflow progress, human future order or evaluator flags are returned.
        """
        if type(tick)is not int or tick<0:
            raise ValueError('Actual nonnegative integer simulation tick required')
        capture,before,labels=self._capture_raw(tick=tick)
        if set(capture['frames'])!=set(RAW_VIEW_ORDER)or set(capture['cameras'])!=set(RAW_VIEW_ORDER):
            raise RuntimeError('Exactly three raw main views required for the model handoff')
        stove=capture.get('operator_stove_closeup')
        packet=None if stove is None else dict(
            image=stove['image'].copy(),camera=deepcopy(stove['camera']),tick=stove['tick'],
            native_time_seconds=stove['native_time_seconds'],frame_id=stove['frame_id'],
            operator_only=True,model_input=False)
        if packet is not None and(packet['tick'],packet['native_time_seconds'],packet['frame_id'])!=(tick,before,self.frame_id):
            raise RuntimeError('Fourth native source must bind the same current handoff instant')
        result=dict(frames={key:capture['frames'][key].copy()for key in RAW_VIEW_ORDER},
            cameras={key:deepcopy(capture['cameras'][key])for key in RAW_VIEW_ORDER},
            identity_positions=[dict(key=row['key'],world_point=list(row['world_point']))for row in labels],
            operator_stove_closeup=packet,tick=tick,native_time_seconds=before,frame_id=self.frame_id)
        if capture.get('v7_visual_observation')is not None:
            kitchen=capture['v7_visual_observation']
            result['fixed_kitchen_observation']=dict(image=kitchen['raw_kitchen'].copy(),tick=tick,
                native_time_seconds=before,camera=deepcopy(kitchen['metadata']['source_cameras']['kitchen']))
        return result

    def capture(self, *, tick, final_hold=False, record=True):
        from PIL import ImageDraw
        from .family_visualization import compose_frame, frame_layout, _font
        capture,before,_=self._capture_raw(tick=tick)
        if self.scenario_id in('dinner_preparation_v7','dinner_preparation_v8'):
            return self._capture_public_v7(capture,tick=tick,before=before,final_hold=final_hold,record=record)
        self.observe_ready_boundary(capture, tick=tick, native_time_seconds=before, frame_id=self.frame_id,
                                    ready=self.flow.meal_ready, record=record, final_hold=final_hold)
        qwen=self.robot_controller=='frozen_qwen27b'
        teacher=self.robot_controller=='scripted_teacher'
        head=self.robot_controller=='frozen_mlp_head'
        current = dict(tick=int(tick), native_time_seconds=before, frame_id=self.frame_id,
            final_hold=bool(final_hold), robot_action=self.action(0), human_action=self.action(1),
            captions=['Right-hand knife grip; stir after each add.'if self.scenario_id=='dinner_preparation_v6'else
                      'Raised right-hand chop and human ladle stirring; semantic cooking.'if self.scenario_id=='dinner_preparation_v5'else'Static wash/chop, semantic preparation and cooking.',
                      'Frozen Qwen27B robot choices; kinematic transport; no training.' if qwen else
                      'Frozen Qwen backbone + supervised action head; no text generation or online training.' if head else
                      'Scripted current-GT teacher; zero model requests; labels are not policy inputs.' if teacher else
                      'Both partners carry items; scripted reference.'if self.scenario_id=='dinner_preparation_v6'else
                      'Kinematic native transport; no VLM or RL result.'])
        image = compose_frame(capture, current, title='Dinner preparation | FROZEN QWEN27B' if qwen else
                            'Dinner preparation | FROZEN BACKBONE + SFT HEAD' if head else
                            'Dinner preparation | SCRIPTED TEACHER (NO MODEL)' if teacher else
                            'Dinner preparation v6 | SCRIPTED REFERENCE'if self.scenario_id=='dinner_preparation_v6'else
                            'Dinner preparation v5 | SCRIPTED REFERENCE'if self.scenario_id=='dinner_preparation_v5'else'Dinner preparation | SCRIPTED REFERENCE')
        draw = ImageDraw.Draw(image)
        x, y, width, height = frame_layout()['status']
        y += 445 if self.scenario_id=='dinner_preparation_v6'else 380
        text = [
            'VIEWER PROGRESS / NOT MODEL INPUT',
            'Washed: {}/{} | chopped: {}/{}'.format(len(self.flow.washed),len(self.ingredients),len(self.flow.chopped),len(self.ingredients)),
            'In pot: {}/{}'.format(sum(self.flow.locations[k] == 'pot' for k in self.ingredients),len(self.ingredients)),
            'Settings: {}/{}'.format(sum(self.flow.locations[k] == 'dining_table' for k in self.settings),len(self.settings)),
            'Cooked: {} | pot delivered: {}'.format(self.flow.meal_ready, self.flow.meal_served),
            'One current native world; complete recording',
        ]
        if self.scenario_id=='dinner_preparation_v6':
            text=[text[0],
                'Washed {}/{} | chopped {}/{} | added {}/{}'.format(len(self.flow.washed),len(self.ingredients),len(self.flow.chopped),len(self.ingredients),len(self.flow.added),len(self.ingredients)),
                'Settings {}/{} | stirred {}/{}'.format(sum(self.flow.locations[k]=='dining_table'for k in self.settings),len(self.settings),len(self.flow.stirred_after_add),len(self.ingredients)),
                text[-2],text[-1]]
            detail=capture.get('operator_work_detail')
            if detail is not None and detail['image']is not None:
                from PIL import Image
                inset=detail['image'].resize((390,260),Image.Resampling.LANCZOS)
                image.paste(inset,(x+59,260))
                draw.text((x+59,235),'HANDS | '+detail['audit']['kind']+' | operator view',font=_font(16),fill='#c6d9df')
        for line in text:
            if y + 27 > frame_layout()['status'][1] + height:
                break
            draw.text((x + 12, y), line, font=_font(18), fill='#eac68b')
            y += 28
        # Raw synchronized frames remain independent of all viewer annotations.
        sample = 'initial' if tick == 0 else ('wash' if self.flow.washing_object else
                 'chop' if self.flow.chopping_object else 'cooking' if self.flow.cooking else None)
        if self.scenario_id=='dinner_preparation_v6'and self.stir_pose_active()and self.flow.stirring_object:
            sample='stir_after_'+self.flow.stirring_object
        if sample and sample not in self.samples:
            self.save_raw_triplet(sample, capture, tick=tick, native_time_seconds=before, frame_id=self.frame_id)
        metadata = dict(current, cameras=capture['cameras'], contains_demo_overlay=True, model_input=False)
        if qwen:
            metadata.update(robot_controller='frozen_qwen27b',mode='frozen_qwen27b_robot_native_skills')
        elif teacher:
            metadata.update(robot_controller='scripted_teacher',mode='scripted_current_gt_teacher_no_model')
        elif head:
            metadata.update(robot_controller='frozen_mlp_head',mode='frozen_backbone_supervised_head_native_skills',generated_tokens=0)
        if record:
            self.metadata.write(json.dumps(metadata) + '\n'); self.metadata.flush()
            self.records.append({k: current[k] for k in ('tick', 'native_time_seconds', 'frame_id', 'final_hold')})
            self.frame_id += 1
        return image

    def _capture_public_v7(self,capture,*,tick,before,final_hold,record):
        from PIL import Image,ImageDraw
        from .family_visualization import compose_frame,frame_layout,_font
        import textwrap
        mission='Prepare dinner for two with the person and tidy the work area. Place the meal and tableware on the dining table.'
        soups=self.scenario_id=='dinner_preparation_v8'
        if soups:mission='Prepare dinner for two and tidy the work area. Put two bowls of soup and the tableware on the dining table.'
        observation=capture['v7_visual_observation']
        frames=dict(bird=observation['image'],human=capture['frames']['human'],robot=capture['frames']['robot'])
        current=dict(tick=int(tick),native_time_seconds=before,frame_id=self.frame_id,
            final_hold=bool(final_hold),robot_action='',human_action='',captions=[mission])
        qwen=self.robot_controller=='frozen_qwen27b'
        if qwen:
            current.update(robot_action=self.action(0),human_action=self.action(1))
        image=compose_frame(frames,current,title=('Dinner preparation v8'if soups else'Dinner preparation v7')+
            (' | QWEN27B MODEL EVALUATION'if qwen else' | SCRIPTED REFERENCE'))
        draw=ImageDraw.Draw(image);x,y,w,h=frame_layout()['status']
        draw.rectangle((x+1,y+1,x+w-1,y+h-1),fill='#192e37')
        draw.text((x+14,y+12),'MISSION',font=_font(22),fill='#61d7db')
        for i,line in enumerate(textwrap.wrap(mission,width=47)):
            draw.text((x+14,y+44+i*24),line,font=_font(17),fill='#e4edf1')
        draw.text((x+14,221),'KITCHEN | fixed visual source',font=_font(16),fill='#c6d9df')
        image.paste(observation['raw_kitchen'].resize((480,480),Image.Resampling.LANCZOS),(x+14,245))
        draw.rectangle((0,1095,image.width,image.height),fill='#101c21')
        draw.text((16,1120),'One continuous simulation | same-time visual observations',font=_font(19),fill='#bbd0d8')
        draw.rectangle((0,47,image.width,90),fill='#101c21')
        draw.text((16,56),'GLOBAL + FIXED KITCHEN | human and robot views',font=_font(19),fill='#bbd0d8')
        def save_sample(name,packet):
            destination=self.out/'public_input_samples'/name
            destination.mkdir(parents=True,exist_ok=False)
            for key,frame in packet['frames'].items():frame.save(destination/(key+'.png'))
            packet['raw_global'].save(destination/'source_global_bird.png')
            packet['raw_kitchen'].save(destination/'source_kitchen.png')
            actions=['SUPPLY_INGREDIENT '+k for k in self.ingredients]+['PLACE_SETTING '+k for k in self.settings]
            actions+=['DELIVER_FILLED_BOWL '+k for k in('soup_bowl_1','soup_bowl_2')]+['CLEAR_USED_TOOL '+k for k in('kitchen_knife','cutting_board')]+['WAIT'] if soups else['SERVE_POT','WAIT']
            metadata=dict(schema='dinner_v8_visual_only_input_sample_v1'if soups else'dinner_v7_visual_only_input_sample_v1',tick=packet['tick'],
                native_time_seconds=packet['time'],frame_id=packet['frame_id'],
                public_goal=mission,action_candidates=actions,
                selected_image_order=['bird','human','robot'],native_policy_source_views=4,
                dynamic_text=[],task_status_text_provided=False,contains_demo_overlay=False,
                model_queries=0,observation=packet['observation'])
            if qwen:
                metadata.pop('model_queries')
                metadata.update(model_queries_not_recorded_here=True,model_call_authority='model_decisions.json')
            with(destination/'metadata.json').open('x',encoding='utf-8')as stream:
                json.dump(metadata,stream,indent=2,allow_nan=False)
        if record and not final_hold:
            packet=dict(frames={k:v.copy()for k,v in frames.items()},raw_global=observation['raw_global_bird'].copy(),
                raw_kitchen=observation['raw_kitchen'].copy(),observation=deepcopy(observation['metadata']),
                tick=tick,time=before,frame_id=self.frame_id)
            if tick==0:save_sample('initial',packet)
            if soups and len(self.flow.filled_bowls)>self._v8_filled_sample_count:
                count=len(self.flow.filled_bowls)
                if self._last_v7_sample is not None:save_sample('before_portion_'+str(count),self._last_v7_sample)
                save_sample('after_portion_'+str(count),packet);self._v8_filled_sample_count=count
            elif not soups and self.flow.handoff_complete and not self._handoff_sampled:
                if self._last_v7_sample is not None:save_sample('before_handoff',self._last_v7_sample)
                save_sample('after_handoff',packet);self._handoff_sampled=True
            self._last_v7_sample=packet
        metadata=dict(current,cameras=capture['cameras'],contains_demo_overlay=True,
            task_status_text_provided=False,model_input=False,model_queries=0,
            mode='frozen_qwen27b_visual_only_evaluation'if qwen else'scripted_visual_only_reference',
            robot_controller=self.robot_controller,observation=observation['metadata'])
        if qwen:
            metadata.pop('model_queries')
            metadata.update(model_queries_not_recorded_here=True,model_call_authority='model_decisions.json')
        if record:
            self.metadata.write(json.dumps(metadata)+'\n');self.metadata.flush()
            self.records.append({k:current[k]for k in('tick','native_time_seconds','frame_id','final_hold')})
            self.frame_id+=1
        return image

    def close(self):
        self.metadata.close()
        if self.work_detail is not None:self.work_detail.close()
        if self.visual_observation is not None:self.visual_observation.close()
        for visualizer in self.visualizers.values():
            try:
                visualizer.remove_dbv_agent()
            except AttributeError:
                pass
