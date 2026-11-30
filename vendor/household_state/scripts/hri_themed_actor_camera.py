"""Record close third-person Habitat RGB of the two real articulated agents."""
import math

import habitat_sim
from habitat_sim.simulator import Sensor
import magnum as mn
import numpy as np


class TrackedActorCamera:
    def __init__(self, sim, uid):
        self.sim = sim
        self.uid = uid
        spec = habitat_sim.CameraSensorSpec()
        spec.uuid = f"review_actor_{uid}"
        spec.sensor_type = habitat_sim.SensorType.COLOR
        spec.sensor_subtype = habitat_sim.SensorSubType.ORTHOGRAPHIC
        spec.resolution = mn.Vector2i(288, 384)
        spec.ortho_scale = 1.0 / (2.65 if uid == 0 else 2.9)
        spec.near, spec.far = 0.01, 20
        config = habitat_sim.AgentConfiguration()
        config.sensor_specifications = [spec]
        self.observer = habitat_sim.agent.Agent(sim.get_active_scene_graph().get_root_node().create_child(), config)
        self.sensor = Sensor(sim, self.observer, spec.uuid)
        self.native = self.observer._sensors[spec.uuid]
        self.direction = 0

    def clearance(self, aim, delta, ignore):
        length = delta.length()
        ray = habitat_sim.geo.Ray(aim, delta / length)
        hit = self.sim.cast_ray(ray, max_distance=length)
        return min([length] + [h.ray_distance for h in hit.hits if h.object_id not in ignore])

    def capture(self):
        data = self.sim.agents_mgr[self.uid]
        actor = data.articulated_agent
        pos = mn.Vector3(actor.base_pos)
        aim = pos + mn.Vector3(0, 0.47 if self.uid == 0 else 0.84, 0)
        body = actor.sim_obj
        ignore = set(body.link_object_ids) | {body.object_id, data.grasp_mgr.snap_idx}
        best = None
        # Reuse the current side while unobstructed so small heading changes do not
        # spin the view. Reposition only when the camera would look through furniture.
        for i in range(8):
            angle_index = (self.direction + i) % 8
            angle = math.pi * (angle_index / 4 + 0.25)
            delta = mn.Vector3(2.1 * math.cos(angle), 0.75, 2.1 * math.sin(angle))
            lateral = mn.Vector3(-math.sin(angle), 0, math.cos(angle)) * 0.24
            clearance = min(self.clearance(aim + offset, delta, ignore)
                            for offset in (lateral, -lateral, mn.Vector3(0, 0.26, 0)))
            if best is None or clearance > best[0]:
                best = clearance, angle_index, delta
            if clearance >= delta.length() - 0.03:
                break
        free, self.direction, delta = best
        # A short line of sight keeps the actor in front of the clipping plane;
        # orthographic scale remains constant as the camera moves inside narrow rooms.
        distance = max(0.46, min(delta.length(), free - 0.14))
        eye = aim + delta.normalized() * distance
        self.native.node.transformation = mn.Matrix4.look_at(eye, aim, mn.Vector3(0, 1, 0))
        self.sensor.draw_observation()
        return np.ascontiguousarray(self.sensor.get_observation()[:, :, :3])

    def close(self):
        self.sensor.close()
        self.observer.close()


class ActorPair:
    def __init__(self, sim):
        self.cameras = [TrackedActorCamera(sim, uid) for uid in (0, 1)]

    def capture(self):
        return np.concatenate([camera.capture() for camera in self.cameras], axis=1)

    def close(self):
        for camera in self.cameras:
            camera.close()
