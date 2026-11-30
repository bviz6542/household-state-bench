"""Quiet, low steam for the dinner visual demonstration.

API-compatible replacement for v1 PotMealVisual. Soup/food use the existing
helper, while steam uses two sparse tapered ribbons rather than beads, rings or
cones. MTL opacity is requested but not assumed to work in Habitat's Phong path;
the geometry stays below 4.5mm wide and roughly 10cm high even when opaque.
All native imports are lazy. This is a visual cue, never cooking/physics state.
"""
from __future__ import annotations

import math
from pathlib import Path

from partnr_bridge.dinner_visuals import PotMealVisual as _PotMealVisualV1
from partnr_bridge.dinner_visuals import _visual_object


def _write_wisp(path, seed=0, *, height=.066, width=.0024, segments=22):
    """Write an open, tapered, irregular ribbon with no spherical sections."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    material = path.with_suffix(".mtl")
    # Modest opacity is a request. Do not enable global renderer blending, which
    # could alter every household material or depth-ordering behavior.
    material.write_text(
        "newmtl steam_soft\nKa .72 .74 .75\nKd .80 .82 .83\n"
        "Ks 0 0 0\nNs 1\nd .08\nillum 1\n", encoding="utf-8")
    vertices = []
    for index in range(segments + 1):
        t = index / segments
        envelope = math.sin(math.pi*t) ** .9
        # Two gentle frequencies avoid a repeated sinusoidal coil silhouette.
        cx = .0038*math.sin(t*4.3 + seed*.9)*envelope + .003*t*t
        cz = .0016*math.sin(t*7.1 + seed*1.7)*envelope
        half = width*.5*envelope*(.78+.22*math.sin(t*9.7 + seed*.8))
        vertices += [(cx-half, height*t, cz), (cx+half, height*t, cz)]
    lines = ["mtllib " + material.name, "usemtl steam_soft"]
    lines += ["v %.8f %.8f %.8f" % vertex for vertex in vertices]
    lines += ["vn 0 0 1", "vn 0 0 -1"]
    for index in range(segments):
        a, b, c, d = index*2+1, index*2+2, index*2+3, index*2+4
        # Explicit reverse faces make the slender sheet visible from both sides.
        lines += [f"f {a}//1 {b}//1 {d}//1", f"f {a}//1 {d}//1 {c}//1",
                  f"f {d}//2 {b}//2 {a}//2", f"f {c}//2 {d}//2 {a}//2"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path.resolve()


def _wisp_motion(tick, index, *, tick_hz=10.):
    """Deterministic, low-density upward drift; pure CPU and renderer-free."""
    seconds = float(tick) / tick_hz
    period = (4.6, 5.7)[index % 2]
    phase = (seconds/period + (.06, .57)[index % 2]) % 1.
    start, end = .12, .76
    active = start < phase < end
    if not active:
        return dict(active=False, phase=phase)
    life = (phase-start)/(end-start)
    # Fade by shrinking the already thin ribbon, so opacity fallback remains
    # unobtrusive. No abrupt full-size disappearance or rising string of balls.
    strength = math.sin(math.pi*life) ** .8
    return dict(active=True, phase=phase,
                x=.006*math.sin(seconds*.61+index*2.1) + .005*life,
                z=.004*math.sin(seconds*.47+index*1.6),
                y=.012+.025*life,
                yaw=.7+index*1.8+.16*math.sin(seconds*.39+index),
                width_scale=.18+.72*strength,
                height_scale=.64+.32*strength)


class PotMealVisual(_PotMealVisualV1):
    """Existing soup API with sparse, low, irregular steam wisps.

    ``tick`` is the runner's 10Hz simulation step by default. Pass tick_hz for a
    different clock. set_filled(..., hot=False) hides steam immediately. Because
    opacity is not trusted, conservative ribbon geometry is always retained.
    """

    def __init__(self, env, pot_handle, asset_dir, *, radius=.105,
                 surface_y=.08, steam=True, tick_hz=10.):
        if not math.isfinite(tick_hz) or tick_hz <= 0:
            raise ValueError("tick_hz must be finite and positive")
        self._tick_hz = float(tick_hz)
        self._steam_enabled = bool(steam)
        self._steam_state = []
        self._last_tick = 0.
        # v1 __init__ calls self.update; steam_props already exists there and the
        # overridden method tolerates this pre-wisp initialization.
        super().__init__(env, pot_handle, asset_dir, radius=radius,
                         surface_y=surface_y, steam=False)
        if steam:
            for index in range(2):
                mesh = _write_wisp(Path(asset_dir) / f"steam_wisp_v3_{index}.obj",
                                   index, height=(.061, .073)[index],
                                   width=(.0045, .0038)[index])
                self.steam_props.append(_visual_object(
                    self.sim, mesh, f"dinner_visual_soft_steam_v3_{index}"))
        self.update(0)

    def set_filled(self, filled=True, *, hot=None):
        self.filled = bool(filled)
        if hot is not None:
            self.hot = bool(hot)
        self.update(self._last_tick)

    def set_stage(self, stage):
        """Optional presentation shorthand; it never updates the workflow."""
        states = {"empty": (False, False), "filled": (True, False),
                  "cold": (True, False), "cooking": (True, True),
                  "simmering": (True, True), "ready": (True, True),
                  "served": (True, True)}
        if stage not in states:
            raise ValueError("Unknown visual meal stage: " + str(stage))
        filled, hot = states[stage]
        self.set_filled(filled, hot=hot)

    def update(self, tick=0):
        import magnum as mn

        self._last_tick = float(tick)
        transform = self.pot.transformation
        for obj, offset in self.props:
            obj.transformation = transform @ mn.Matrix4.translation(
                mn.Vector3(offset if self.filled else (0, -1000, 0)))
        states = []
        for index, obj in enumerate(self.steam_props):
            motion = _wisp_motion(tick, index, tick_hz=self._tick_hz)
            visible = bool(self._steam_enabled and self.filled and self.hot and motion["active"])
            states.append(dict(index=index, visible=visible, phase=motion["phase"]))
            if not visible:
                obj.translation = mn.Vector3(0, -1000, 0)
                continue
            # Anchor to the soup but rise along world-up, even if a carried
            # serving container is tilted. This remains a scripted visual cue.
            anchor = transform.transform_point(mn.Vector3(
                motion["x"] + (-.022 if index == 0 else .023),
                self.surface_y, motion["z"] + (.012 if index == 0 else -.014)))
            anchor += mn.Vector3(0, motion["y"], 0)
            obj.transformation = (
                mn.Matrix4.translation(anchor)
                @ mn.Matrix4.rotation_y(mn.Rad(motion["yaw"]))
                @ mn.Matrix4.scaling(mn.Vector3(
                    motion["width_scale"], motion["height_scale"],
                    motion["width_scale"]))
            )
        self._steam_state = states

    def audit(self):
        result = super().audit()
        result["steam"] = dict(
            version="v3_sparse_tapered_wisps", visual_only=True,
            spherical_particles=False, rings_or_cones=False,
            max_wisps=2, nominal_max_width_m=.0045,
            maximum_height_above_liquid_m=.11,
            motion="slow_irregular_world_up_drift_with_width_fade",
            opacity_requested=.08, native_alpha_blending_verified=False,
            opacity_fallback="very_thin_low_sparse_geometry",
            tick_hz=self._tick_hz, state=self._steam_state,
        )
        return result
