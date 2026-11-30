"""Dinner's three simultaneous native cameras and separate viewer recording.

Reuse common camera geometry and layout without changing the family protocol.
These progress overlays are viewer-only and are never model input images.
"""
import hashlib
import json
import math
from pathlib import Path


class DinnerRecorder:
    def __init__(self, sim, objects, jobs, workflow, out, repo, *, ingredients, settings, containers):
        self.sim, self.objects, self.jobs, self.flow = sim, objects, jobs, workflow
        self.out, self.repo = Path(out), Path(repo)
        self.ingredients, self.settings, self.containers = ingredients, settings, containers
        self.visualizers, self.records, self.frame_id = {}, [], 0
        self.metadata = (self.out / 'frame_metadata.jsonl').open('x', encoding='utf-8')
        self.samples = set()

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

    def capture(self, *, tick, final_hold=False, record=True):
        from PIL import ImageDraw
        from .family_visualization import capture_native_views, compose_frame, frame_layout, _font
        before = float(self.sim.get_world_time())
        labels = [dict(key=k, label=k, world_point=list(o.translation))
                  for k, o in self.objects.items() if float(o.translation[1]) > -20]
        working = self.flow.washing_object or self.flow.chopping_object
        capture = capture_native_views(self.sim, robot=self.actor(0), human=self.actor(1),
            overhead=dict(eye=[-8.8, 13.3, -4.6], target=[-8.8, .3, -4.59]), labels=labels,
            human_work_target=list(self.objects[working].translation) if working else None,
            visualizers=self.visualizers, occlusion_test=self.clear)
        self.visualizers = capture['visualizers']
        if working:
            self.frame_current_work(capture, working)
        if float(self.sim.get_world_time()) != before:
            raise RuntimeError('Dinner cameras advanced the native world')
        current = dict(tick=int(tick), native_time_seconds=before, frame_id=self.frame_id,
            final_hold=bool(final_hold), robot_action=self.action(0), human_action=self.action(1),
            captions=['Static wash/chop, semantic preparation and cooking.',
                      'Kinematic native transport; no VLM or RL result.'])
        image = compose_frame(capture, current, title='Dinner preparation | SCRIPTED REFERENCE')
        draw = ImageDraw.Draw(image)
        x, y, width, height = frame_layout()['status']
        y += 380
        text = [
            'VIEWER PROGRESS / NOT MODEL INPUT',
            'Washed: {}/3 | chopped: {}/3'.format(len(self.flow.washed), len(self.flow.chopped)),
            'In pot: {}/3'.format(sum(self.flow.locations[k] == 'pot' for k in self.ingredients)),
            'Settings: {}/7'.format(sum(self.flow.locations[k] == 'dining_table' for k in self.settings)),
            'Cooked: {} | pot delivered: {}'.format(self.flow.meal_ready, self.flow.meal_served),
            'One current native world; complete recording',
        ]
        for line in text:
            if y + 27 > frame_layout()['status'][1] + height:
                break
            draw.text((x + 12, y), line, font=_font(18), fill='#eac68b')
            y += 28
        # Raw synchronized frames remain independent of all viewer annotations.
        sample = 'initial' if tick == 0 else ('wash' if self.flow.washing_object else
                 'chop' if self.flow.chopping_object else 'cooking' if self.flow.cooking else None)
        if sample and sample not in self.samples:
            directory = self.out / 'raw_view_samples' / sample
            directory.mkdir(parents=True, exist_ok=False)
            hashes = {}
            for name, raw in capture['frames'].items():
                p = directory / (name + '.png'); raw.save(p)
                hashes[name] = hashlib.sha256(p.read_bytes()).hexdigest()
            (directory / 'metadata.json').write_text(json.dumps(dict(
                tick=tick, native_time_seconds=before, cameras=capture['cameras'],
                sha256=hashes, model_request_sent=False, viewer_overlay=False), indent=2), encoding='utf-8')
            self.samples.add(sample)
        metadata = dict(current, cameras=capture['cameras'], contains_demo_overlay=True, model_input=False)
        if record:
            self.metadata.write(json.dumps(metadata) + '\n'); self.metadata.flush()
            self.records.append({k: current[k] for k in ('tick', 'native_time_seconds', 'frame_id', 'final_hold')})
            self.frame_id += 1
        return image

    def close(self):
        self.metadata.close()
        for visualizer in self.visualizers.values():
            try:
                visualizer.remove_dbv_agent()
            except AttributeError:
                pass
