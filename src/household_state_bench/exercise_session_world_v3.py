"""Preserve current house furniture geometry before new-session floor gates.

The failed layout02 stance hit an existing house object, not one of the five
authored fixtures. Save the current native inventory for exact diagnosis and
future layout review. This does not move furniture, step, or relabel a ray hit.
"""
import math

from .exercise_session_world_v2 import ExerciseSessionWorldV2


def managed_world_bounds(obj, mn, np):
    """Eight actual root-cumulative corners in the actual world transform."""
    node = obj.root_scene_node
    lo, hi = ([float(x) for x in value] for value in (node.cumulative_bb.min, node.cumulative_bb.max))
    if len(lo) != 3 or len(hi) != 3 or not all(math.isfinite(v) for v in lo+hi) or any(a > b for a, b in zip(lo, hi)):
        raise ValueError("Current native object has nonfinite/inverted bounds")
    raw = node.absolute_transformation
    world = raw() if callable(raw) else raw
    points = np.asarray([world.transform_point(mn.Vector3(x, y, z))
        for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], dtype=float)
    if points.shape != (8, 3) or not np.isfinite(points).all():
        raise ValueError("Current native object world corners are unavailable")
    return dict(min_world=points.min(0).tolist(), max_world=points.max(0).tolist(),
        raw_root_cumulative_min=lo, raw_root_cumulative_max=hi,
        raw_world_transform_rows=np.asarray(world, dtype=float).tolist())


class ExerciseSessionWorldV3(ExerciseSessionWorldV2):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        before = float(self.sim.get_world_time())
        own = {int(obj.object_id): key for key, obj in self.items.items()}
        rows = []
        for handle in sorted(self.rom.get_object_handles()):
            obj = self.rom.get_object_by_handle(handle)
            row = dict(native_id=int(obj.object_id), actual_handle=str(handle),
                motion_type=str(obj.motion_type), session_item_id=own.get(int(obj.object_id)))
            try:
                row.update(managed_world_bounds(obj, self.mn, self.np), bounds_available=True)
            except (ValueError, TypeError, AttributeError) as error:
                row.update(bounds_available=False, error=repr(error))
            rows.append(row)
        if len({row["native_id"] for row in rows}) != len(rows):
            raise RuntimeError("Current native inventory repeats a rigid object ID")
        if self.tick != 0 or abs(float(self.sim.get_world_time())-before) > 1e-8:
            raise RuntimeError("Furniture inventory unexpectedly advanced native time")
        self.current_scene_inventory = rows
        self.write("session_current_house_geometry.json", dict(
            status="CURRENT_NATIVE_ROM_VISUAL_BOUNDS_CAPTURED", tick=self.tick,
            native_seconds=before, objects=rows, native_stage_id=int(self.stage_id),
            source_layout_has_all_house_collisions_validated=False,
            scope="Actual paused native rigid-object IDs/handles/eight-corner visual AABBs; not collider or continuous-contact proof",
            furniture_moved=False, simulator_stepped=False, policy_input=False))

    def validate_session_setup(self):
        try:
            return super().validate_session_setup()
        finally:
            path = self.out/"session_work_floor_gate.json"
            if path.exists():
                import json
                record = json.loads(path.read_text(encoding="utf-8"))
                by_id = {row["native_id"]: row for row in self.current_scene_inventory}
                for row in record.get("floors", {}).values():
                    row["actual_hit_native_inventory"] = by_id.get(row["native_id"])
                self.write("session_work_floor_gate_with_house_identity.json", record)
