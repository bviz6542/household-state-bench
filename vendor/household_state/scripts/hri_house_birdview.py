"""Render the native HSSD house with a fixed roof-clipped orthographic observer.

Run with the Habitat environment's Python. The camera is independent of both task
agents. Its render target is sampled only when capture() is called.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import habitat_sim
from habitat_sim.simulator import Sensor
import magnum as mn
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "data/hri/data/hssd-partnr-ci"
OUTPUT = ROOT / "scenarios/household-hard/birdview"
SCENE = "102817140"
CENTER = (-10.15, 2.15, -2.26)
WORLD_WIDTH = 22.0


def pixel_matrix(width, height):
    scale = width / WORLD_WIDTH
    return [[scale, 0.0, (width-1)/2-scale*CENTER[0]],
            [0.0, scale, (height-1)/2-scale*CENTER[2]]]


class HouseCamera:
    def __init__(self, sim, width=1200):
        self.width = width
        self.height = round(width*0.84)
        spec = habitat_sim.CameraSensorSpec()
        spec.uuid = "fixed_whole_house_rgb"
        spec.sensor_type = habitat_sim.SensorType.COLOR
        spec.sensor_subtype = habitat_sim.SensorSubType.ORTHOGRAPHIC
        spec.position = mn.Vector3(0, 0, 0)
        spec.resolution = mn.Vector2i(self.height, width)
        spec.ortho_scale = 1.0/WORLD_WIDTH
        spec.near, spec.far = 0.01, 30
        config = habitat_sim.AgentConfiguration()
        config.sensor_specifications = [spec]
        self.observer = habitat_sim.agent.Agent(sim.get_active_scene_graph().get_root_node().create_child(), config)
        self.sensor = Sensor(sim, self.observer, spec.uuid)
        self.native = self.observer._sensors[spec.uuid]
        self.native.node.transformation = mn.Matrix4.look_at(mn.Vector3(*CENTER),
            mn.Vector3(CENTER[0], CENTER[1]-1, CENTER[2]), mn.Vector3(0, 0, -1))

    def capture(self):
        self.sensor.draw_observation()
        return np.ascontiguousarray(self.sensor.get_observation()[:, :, :3])

    def close(self):
        self.sensor.close()
        self.observer.close()


def room_geometry():
    from PIL import ImageDraw
    from scipy.ndimage import distance_transform_edt
    m = pixel_matrix(1200, 1008)
    rooms = json.loads((ASSETS/"semantics/scenes"/(SCENE+".semantic_config.json")).read_text())["region_annotations"]
    counts = Counter()
    result = []
    for room in rooms:
        label = room["label"].split("/")[0].split(".")[0].replace(" ", "_")
        counts[label] += 1
        polygon = [[v[0],v[2]] for v in room["poly_loop"]]
        pix = [(x*m[0][0]+m[0][2], z*m[1][1]+m[1][2]) for x,z in polygon]
        mask = Image.new("L", (1200,1008))
        ImageDraw.Draw(mask).polygon(pix,fill=1)
        # Widest inscribed point stays inside concave/subdivided rooms.
        cy,cx = np.unravel_index(np.argmax(distance_transform_edt(np.asarray(mask))), (1008,1200))
        result.append(dict(native_name=room["name"],graph_name=f"{label}_{counts[label]}",
                           polygon_xz=polygon,anchor_xz=[(cx-m[0][2])/m[0][0], (cy-m[1][2])/m[1][1]]))
    return result


def render_base(out):
    out.mkdir(parents=True,exist_ok=True)
    cfg = habitat_sim.SimulatorConfiguration()
    cfg.scene_dataset_config_file = str(ASSETS/"hssd-hab-partnr.scene_dataset_config.json")
    cfg.scene_id = SCENE
    cfg.enable_physics = True
    cfg.create_renderer = True
    # Habitat-Sim requests a renderer when at least one ordinary sensor is present.
    tiny = habitat_sim.CameraSensorSpec()
    tiny.resolution = mn.Vector2i(4,4)
    agent = habitat_sim.AgentConfiguration()
    agent.sensor_specifications = [tiny]
    with habitat_sim.Simulator(habitat_sim.Configuration(cfg,[agent])) as sim:
        camera = HouseCamera(sim)
        frame = camera.capture()
        if frame.std() < 5:
            raise ValueError("Native camera returned a blank image")
        base = out/"house.png"
        Image.fromarray(frame).save(base,optimize=True)
        # Check the exported affine transform against Magnum's actual world/view/projection.
        points = [(CENTER[0],0,CENTER[2]),(-19,0,-8),(-1,0,4)]
        m = pixel_matrix(camera.width,camera.height)
        native = camera.native.render_camera
        checks = []
        for x,y,z in points:
            ndc = native.projection_matrix.transform_point(native.camera_matrix.transform_point(mn.Vector3(x,y,z)))
            rendered = [(1+ndc.x)*camera.width/2-0.5,(1-ndc.y)*camera.height/2-0.5]
            formula = [m[0][0]*x+m[0][2],m[1][1]*z+m[1][2]]
            if np.max(np.abs(np.array(rendered)-formula)) > 0.001:
                raise ValueError(f"World-to-image mismatch at {(x,y,z)}: {rendered} vs {formula}")
            checks.append(dict(world_xyz=[x,y,z],native_pixel_xy=rendered))
        metadata = dict(scene_id=SCENE, base_image=base.name, width=camera.width,height=camera.height,
            world_xz_to_pixel=m, units="meters",pixel_coordinates="zero-based pixel centers",
            world_bounds_image_edges=dict(x=[CENTER[0]-11,CENTER[0]+11],
                                         z=[CENTER[2]-9.24,CENTER[2]+9.24]),
            native_camera=dict(type="orthographic",eye_xyz=CENTER,up_xyz=[0,0,-1],look_xyz=[0,-1,0],
                               world_width_m=WORLD_WIDTH,near_m=0.01,far_m=30),
            objects=dict(scene_rigid=len(sim.get_rigid_object_manager().get_object_handles()),
                         scene_articulated=len(sim.get_articulated_object_manager().get_object_handles()),
                         episode_movables=0,task_avatars=0),
            rooms=room_geometry(),native_projection_checks=checks,sha256=hashlib.sha256(base.read_bytes()).hexdigest())
        (out/"projection.json").write_text(json.dumps(metadata,indent=2)+"\n")
        camera.close()


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUTPUT)
    render_base(parser.parse_args().out)
