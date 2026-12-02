"""Three current native views with a separate scripted-reference compositor.

CPU-import safe; Pillow and native dependencies are loaded only when called.
Camera/projection and local-label geometry are adapted from the existing
workspace helper pinned below; closer fixed human-work candidates are added.
No function
constructs Env, advances a simulator, sets actor/object poses, or calls a model.
"""
from copy import deepcopy
import math
from pathlib import Path

CAMERA_SOURCE_SHA256 = "8f5dd2b2821720c2d9ead13973334af165f8cc68627bf9d83fccce9ac82d6c83"
TITLE = "Family trip | SCRIPTED REFERENCE"
COLORS = {"background": "#101c22", "panel": "#182b33", "edge": "#36515b",
          "text": "#edf4f6", "muted": "#afc5ce", "accent": "#69d1d1"}

def _point(value, name="point"):
    result = tuple(float(x) for x in value)
    if len(result) != 3 or not all(math.isfinite(x) for x in result):
        raise ValueError(name + " must be three finite world coordinates")
    return result


def _plus(a, b, scale=1.0):
    return tuple(a[i] + scale * b[i] for i in range(3))


def _horizontal(value):
    x, _, z = _point(value, "forward")
    norm = math.hypot(x, z)
    if norm < 1e-8:
        raise ValueError("Actor forward must have a nonzero horizontal component")
    return (x / norm, 0.0, z / norm)


def camera_candidates(actor, *, kind, work_target=None):
    """Pure current-transform camera candidates; positions are world-space.

    Input position denotes the actor's floor/base position. Forward is the
    actual actor +X direction, supplied by the native wrapper. No pose is set.
    """
    if kind not in ("robot", "human"):
        raise ValueError("Unknown actor camera")
    base = _point(actor["position"], "actor position")
    forward = _horizontal(actor["forward"])
    right = (-forward[2], 0.0, forward[0])
    height = float(actor.get("body_height", .85 if kind == "robot" else 1.75))
    if not math.isfinite(height) or height <= 0:
        raise ValueError("Invalid body height")
    working = kind == "human" and work_target is not None
    if working:
        work = _point(work_target, "work target")
        # Include face, both hands, and the current desk. Camera faces the human
        # from the working side rather than sitting inside its arm/base frame.
        target = tuple(.55 * base[i] + .45 * work[i] for i in range(3))
        target = (target[0], max(base[1] + .53 * height, work[1] + .25), target[2])
        distances, eye_height = (1.2, 1.6, 2.0, 2.4, 3.2, .9), 1.05 * height
        side_choices = (1.0, -1.0, 0.0)
        forward_sign = 1.0
    else:
        # Slightly forward of the torso, not the gripper. Full-body framing is
        # retained when the actor turns while carrying an object.
        target = _plus(base, forward, .20)
        target = (target[0], base[1] + .48 * height, target[2])
        distances = (1.8, 2.3, 2.65) if kind == "robot" else (1.8, 2.3, 3.45)
        eye_height = 1.65 if kind == "robot" else 1.90
        side_choices = (1.0, -1.0, 0.0)
        forward_sign = -1.0
    result = []
    for distance in distances:
        for side in side_choices:
            eye = _plus(base, forward, forward_sign * distance)
            eye = _plus(eye, right, side * distance * .56)
            eye = (eye[0], base[1] + eye_height, eye[2])
            result.append({"eye": list(eye), "target": list(target), "up": [0., 1., 0.],
                           "candidate": len(result), "distance_m": distance,
                           "mode": "work_face_hands_desk" if working else "tracking_full_body"})
    # Last resort in narrow rooms. It is eligible only when native rays test it
    # clear; the horizontal offset avoids a singular vertical Y-up look-at.
    result.append({"eye": [base[0] + .12, base[1] + 2.2, base[2] - .12],
                   "target": [base[0], base[1] + .8, base[2]], "up": [0., 1., 0.],
                   "candidate": len(result), "mode": "actor_overhead_fallback",
                   "requires_clear_test": True})
    return result


def select_camera(candidates, *, actor, occlusion_test=None):
    """Choose first clear fixed candidate, retaining honest fallback metadata.

    Optional callback ``occlusion_test(eye, target, actor) -> bool`` must use
    read-only current native rays and exclude the target actor's own body.
    False means obstructed. Without a callback visibility is not asserted.
    """
    if not candidates:
        raise ValueError("At least one actual camera candidate is required")
    attempts = []
    for candidate in candidates:
        if candidate.get("requires_clear_test") and occlusion_test is None:
            attempts.append({"candidate": candidate["candidate"], "clear": None,
                             "eligible": False, "reason": "native_clear_test_required"})
            continue
        clear = None if occlusion_test is None else bool(occlusion_test(candidate["eye"], candidate["target"], actor))
        attempts.append({"candidate": candidate["candidate"], "clear": clear})
        if clear is not False:
            selected = dict(candidate, visibility_tested=occlusion_test is not None,
                            clear=clear, visibility_attempts=attempts)
            if candidate.get("requires_clear_test"):
                selected["fallback"] = "ray_clear_actor_overhead"
            return selected
    if occlusion_test is None:
        raise ValueError("No eligible camera without its required native clear test")
    return dict(candidates[0], visibility_tested=True, clear=False,
                visibility_attempts=attempts, fallback="all_fixed_candidates_obstructed")


def project_world(world_point, camera):
    """Project row-major P/V matrices with homogeneous clip-W division."""
    point = list(_point(world_point)) + [1.0]
    for matrix_name in ("view", "projection"):
        matrix = camera[matrix_name]
        if len(matrix) != 4 or any(len(row) != 4 for row in matrix):
            raise ValueError("Camera matrices must be row-major 4x4")
        point = [sum(float(matrix[row][col]) * point[col] for col in range(4)) for row in range(4)]
    w = point[3]
    if not all(math.isfinite(x) for x in point) or w <= 1e-8:
        return {"on_screen": False, "clip_w": w, "x": None, "y": None, "ndc": None}
    ndc = [point[i] / w for i in range(3)]
    return {"x": (ndc[0] + 1.) * camera["width"] / 2.,
            "y": (1. - ndc[1]) * camera["height"] / 2.,
            "ndc": ndc, "clip_w": w,
            "on_screen": all(-1. <= value <= 1. for value in ndc),
            "occlusion_tested": False}


def _matrix_rows(matrix):
    # Magnum matrix indexing is [column][row].
    return [[float(matrix[col][row]) for col in range(4)] for row in range(4)]


def _render(visualizer, camera, vector_factory):
    image = visualizer.get_observation(vector_factory(camera["target"]),
                                       vector_factory(camera["eye"])).get_image().convert("RGB")
    wrapper = visualizer.sensor
    sensor = getattr(wrapper, "_sensor", None) or getattr(wrapper, "_sensor_object", None)
    if sensor is None:
        raise RuntimeError("Actual DebugVisualizer camera is unavailable")
    native_camera = sensor.render_camera
    metadata = dict(camera, projection=_matrix_rows(native_camera.projection_matrix),
                    view=_matrix_rows(native_camera.camera_matrix),
                    width=image.width, height=image.height,
                    matrix_layout="row_major_rows_from_magnum_column_indexing",
                    view_kind="native_third_person")
    return image, metadata


def capture_native_views(sim, *, robot, human, overhead, labels=(),
                         human_work_target=None, visualizers=None,
                         occlusion_test=None, visualizer_factory=None,
                         vector_factory=None, resolutions=None, camera_candidate_factory=None):
    """Capture three real native views and their exact current projections.

    Reuse returned ``visualizers`` on every tick, or pass an empty dict once.
    ``overhead`` is {eye,target}; current labels are {key,label,world_point,
    optional current_state}. Native matrices/raw frames remain separate from
    the CPU composition. Optional factories support CPU contract tests.
    """
    if visualizers is None:
        visualizers = {}
    if visualizer_factory is None:
        from habitat.sims.habitat_simulator.debug_visualizer import DebugVisualizer
        visualizer_factory = DebugVisualizer
    if vector_factory is None:
        from magnum import Vector3
        vector_factory = Vector3
    resolutions = resolutions or {"bird": (900, 1200), "robot": (400, 776), "human": (400, 776)}
    candidates = camera_candidate_factory or camera_candidates
    cameras = {
        "bird": {"eye": list(_point(overhead["eye"])), "target": list(_point(overhead["target"])),
                 "up": [0., 1., 0.], "mode": "current_world_overview", "visibility_tested": False},
        "robot": select_camera(candidates(robot, kind="robot"), actor="robot", occlusion_test=occlusion_test),
        "human": select_camera(candidates(human, kind="human", work_target=human_work_target),
                               actor="human", occlusion_test=occlusion_test),
    }
    # A precisely vertical look direction is singular for a Y-up look-at.
    direction = tuple(cameras["bird"]["target"][i] - cameras["bird"]["eye"][i] for i in range(3))
    if math.hypot(direction[0], direction[2]) < 1e-6:
        raise ValueError("Overhead target needs a small horizontal offset for a nonsingular Y-up camera")
    frames, metadata = {}, {}
    for name in ("bird", "robot", "human"):
        if name not in visualizers:
            visualizers[name] = visualizer_factory(sim, resolution=tuple(resolutions[name]))
        frames[name], metadata[name] = _render(visualizers[name], cameras[name], vector_factory)
        if name == "bird":
            metadata[name]["view_kind"] = "native_overhead"
    projected = []
    for label in labels:
        if not set(label).issubset({"key", "label", "world_point", "current_state"}):
            raise ValueError("Labels may only contain identity, position and current state")
        projection = project_world(label["world_point"], metadata["bird"])
        projected.append(dict(label, **projection))
    return {"frames": frames, "cameras": metadata, "projected_labels": projected,
            "visualizers": visualizers, "simulation_advanced": False,
            "actor_or_object_pose_modified": False, "world_count": 1}


def _font(size, font_path=None):
    from PIL import ImageFont
    candidates = [font_path, "C:/Windows/Fonts/malgun.ttf", "C:/Windows/Fonts/arial.ttf",
                  "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                  "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default()


def _fit(image, rect):
    from PIL import ImageOps
    fitted = ImageOps.contain(image.convert("RGB"), (rect[2], rect[3]))
    x = rect[0] + (rect[2] - fitted.width) // 2
    y = rect[1] + (rect[3] - fitted.height) // 2
    return fitted, (x, y, fitted.width, fitted.height)


def _elide(draw, text, font, width):
    text = str(text)
    if draw.textlength(text, font=font) <= width:
        return text
    while text and draw.textlength(text + "…", font=font) > width:
        text = text[:-1]
    return text + "…"


def frame_layout(size=(1600, 1200)):
    """Non-overlapping panels; the overview keeps a near-4:3 map footprint."""
    width, height = (int(x) for x in size)
    if width < 1200 or height < 900 or width % 2 or height % 2:
        raise ValueError("Video composition needs even dimensions of at least 1200x900")
    scale = width / 1600.
    margin, gap = round(16 * scale), round(12 * scale)
    header, footer = round(92 * scale), round(96 * scale)
    actor_h = round(344 * height / 1200.)
    upper_h = height - header - footer - gap - actor_h - margin
    status_w = round(508 * scale)
    bird_w = width - margin * 2 - gap - status_w
    actor_w = (width - margin * 2 - gap) // 2
    actor_y = header + upper_h + gap
    return {"header": (margin, 0, width - margin * 2, header),
            "bird": (margin, header, bird_w, upper_h),
            "status": (margin + bird_w + gap, header, status_w, upper_h),
            "robot": (margin, actor_y, actor_w, actor_h),
            "human": (margin + actor_w + gap, actor_y, actor_w, actor_h),
            "footer": (margin, height - footer, width - margin * 2, footer)}


def _wrap(draw, text, font, width):
    """Break current state strings, including Korean/no-space identifiers."""
    lines, current = [], ""
    for char in str(text):
        if char == "\n" or (current and draw.textlength(current + char, font=font) > width):
            lines.append(current)
            current = "" if char == "\n" else char
        else:
            current += char
    if current or not lines:
        lines.append(current)
    return lines


def place_local_label(anchor, size, bounds, occupied=(), *, max_leader=110.):
    """Deterministic nearby caption placement; never wrap to the map's top.

    Minimize existing-label overlap before short leader distance. If captions
    crowd a corner, local overlap is preferable to a misleading full-map leader.
    The leader terminates at the closest point on the caption rectangle.
    """
    px, py = (float(value) for value in anchor)
    w, h = (float(value) for value in size)
    bx, by, bw, bh = (float(value) for value in bounds)
    if min(w, h, bw, bh, max_leader) <= 0 or w > bw or h > bh:
        raise ValueError("Caption size must fit within positive map bounds")
    gap = 9.
    nearby = [(px + gap, py - h - gap), (px + gap, py + gap),
              (px - w - gap, py - h - gap), (px - w - gap, py + gap),
              (px + gap, py - h / 2), (px - w - gap, py - h / 2),
              (px - w / 2, py - h - gap), (px - w / 2, py + gap)]
    candidates, seen = [], set()
    for offset in (0., -(h + 4), h + 4, -2 * (h + 4), 2 * (h + 4)):
        for x, y in nearby:
            x = max(bx, min(x, bx + bw - w))
            y = max(by, min(y + offset, by + bh - h))
            rect = (x, y, x + w, y + h)
            if rect in seen:
                continue
            seen.add(rect)
            endpoint = (max(x, min(px, x + w)), max(y, min(py, y + h)))
            length = math.hypot(endpoint[0] - px, endpoint[1] - py)
            if length > max_leader:
                continue
            overlap = sum(max(0., min(rect[2], other[2]) - max(rect[0], other[0])) *
                          max(0., min(rect[3], other[3]) - max(rect[1], other[1])) for other in occupied)
            anchor_inside = x <= px <= x + w and y <= py <= y + h
            candidates.append(((overlap, anchor_inside, length, len(candidates)), rect, endpoint))
    if not candidates:
        raise ValueError("Anchor is too far outside the map for a local label")
    _, rectangle, endpoint = min(candidates, key=lambda value: value[0])
    return {"rect": rectangle, "leader_end": endpoint,
            "leader_length": math.hypot(endpoint[0] - px, endpoint[1] - py)}


PUBLIC_FIELDS = {"tick", "native_time_seconds", "frame_id", "ack_id", "robot_action",
                 "human_action", "captions", "current_objects", "final_hold"}
OBJECT_FIELDS = {"id", "name", "position", "support", "inside", "held_by", "current_action"}


def _frames(views):
    """Accept a capture result or the bare three-Pillow-image dictionary."""
    frames = views.get("frames", views)
    if any(name not in frames for name in ("bird", "robot", "human")):
        raise ValueError("All three current frames are required")
    for name in ("bird", "robot", "human"):
        if not hasattr(frames[name], "convert") or frames[name].width <= 0 or frames[name].height <= 0:
            raise ValueError("Views must be actual nonempty Pillow images")
    return {name: frames[name] for name in ("bird", "robot", "human")}


def _public(current):
    if not isinstance(current, dict) or set(current) - PUBLIC_FIELDS:
        raise ValueError("Only declared current factual fields are accepted; keep private plans and evaluator/demo progress separate")
    tick = current.get("tick")
    seconds = current.get("native_time_seconds")
    if isinstance(tick, bool) or not isinstance(tick, int) or tick < 0:
        raise ValueError("tick must be the actual nonnegative control tick")
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 0:
        raise ValueError("native_time_seconds must be measured, not inferred from video FPS")
    if not isinstance(current.get("captions", []), (list, tuple)) or any(not isinstance(x, str) for x in current.get("captions", [])):
        raise ValueError("captions must be current-fact strings")
    objects = current.get("current_objects", [])
    if not isinstance(objects, (list, tuple)):
        raise ValueError("current_objects must contain factual object rows")
    for obj in objects:
        if not isinstance(obj, dict) or set(obj) - OBJECT_FIELDS or "id" not in obj:
            raise ValueError("Object rows may contain identity/current physical facts only")
        if not isinstance(obj["id"], str) or not obj["id"]:
            raise ValueError("Object IDs must be nonempty strings")
        if "position" in obj:
            _point(obj["position"], "object position")
        for field in ("name", "support", "inside", "held_by", "current_action"):
            value = obj.get(field)
            if value is not None and (isinstance(value, bool) or not isinstance(value, (str, int))):
                raise ValueError("Current object facts must be scalar IDs/text, never private nested records")
    for field in ("frame_id", "ack_id"):
        value = current.get(field)
        if value is not None and (isinstance(value, bool) or not isinstance(value, (str, int))):
            raise ValueError("Frame/ACK references must be scalar identifiers")
    for name in ("robot_action", "human_action"):
        if name in current and not isinstance(current[name], str):
            raise ValueError("Current action captions must be text")
    if "final_hold" in current and not isinstance(current["final_hold"], bool):
        raise ValueError("final_hold must be an explicit Boolean")
    return deepcopy(current)


def make_model_inputs(views, public_current):
    """Return uncomposited current views and whitelisted facts, never demo GT.

    This validates structure, not the truth of free-text captions. The caller
    must derive captions only from current observable facts and actual ACKs.
    Human future order/variant IDs and evaluator membership/success flags must
    never be encoded into a permitted text field or original camera pixels.
    """
    current = _public(public_current)
    current.pop("final_hold", None)
    return {"views": _frames(views), "public_current": current,
            "contains_demo_overlay": False, "contains_private_future_plan": False}


def compose_frame(views, public_current, demo_progress=None, *, size=(1600, 1200),
                  font_path=None, title=TITLE, mode="scripted_reference"):
    """Compose one current world for viewers; NEVER pass its result to a VLM.

    ``views`` is ``{bird,robot,human}`` PIL images or capture_native_views' result.
    public_current requires actual ``tick`` and ``native_time_seconds``. Its
    optional current actions/captions are public; demo_progress is display-only:
    ``{bags:[{id,label,packed_count,required_count,ready,released_at_entrance}],
    both_hands_free:bool, pending_transport:bool}``. Missing values display ?.
    A capture result's projected_labels are identity/current-position markers.
    """
    from PIL import Image, ImageDraw
    current = _public(public_current)
    frames = _frames(views)
    layout = frame_layout(size)
    width, height = (int(v) for v in size)
    scale = width / 1600.
    image = Image.new("RGB", (width, height), COLORS["background"])
    draw = ImageDraw.Draw(image)
    font = _font(max(17, round(23 * scale)), font_path)
    small = _font(max(15, round(19 * scale)), font_path)
    heading = _font(max(22, round(29 * scale)), font_path)
    margin = round(16 * scale)
    clock = "Native tick {:06d} | {:.3f} s".format(current["tick"], current["native_time_seconds"])
    clock_width = draw.textlength(clock, font=font)
    safe_title = str(title)
    if mode not in ("scripted_reference", "model_evaluation"):
        raise ValueError("Unknown viewer artifact mode")
    if mode == "model_evaluation":
        safe_title = safe_title.replace("SCRIPTED REFERENCE", "MODEL EVALUATION")
        if "MODEL EVALUATION" not in safe_title:
            safe_title += " | MODEL EVALUATION"
    elif "SCRIPTED REFERENCE" not in safe_title:
        safe_title += " | SCRIPTED REFERENCE"
    draw.text((margin, 10 * scale), _elide(draw, safe_title, heading, width - clock_width - 3 * margin),
              font=heading, fill=COLORS["text"])
    draw.text((width - margin - clock_width, 16 * scale), clock, font=font, fill=COLORS["accent"])
    draw.text((margin, 52 * scale), "ONE CURRENT WORLD | external native cameras | viewer overlay is NOT MODEL INPUT",
              font=small, fill=COLORS["muted"])
    fitted_rects = {}
    pane_names = {"bird": "BIRD | current whole-house view", "robot": "SPOT | current tracking view",
                  "human": "HUMAN | current work / tracking view"}
    for name in ("bird", "robot", "human"):
        x, y, w, h = layout[name]
        draw.rounded_rectangle((x, y, x + w, y + h), radius=6, fill=COLORS["panel"], outline=COLORS["edge"])
        band = round(32 * scale)
        draw.text((x + 9, y + 3), pane_names[name], font=small, fill=COLORS["muted"])
        fitted, placed = _fit(frames[name], (x + 2, y + band, w - 4, h - band - 2))
        image.paste(fitted, placed[:2])
        fitted_rects[name] = placed
    # Label anchors use the exact source bird projection, scaled to the actual
    # letterboxed image rectangle. Never use a guessed floor-plan coordinate.
    bx, by, bw, bh = fitted_rects["bird"]
    occupied = []
    for label in views.get("projected_labels", []):
        if not label.get("on_screen"):
            continue
        px = bx + float(label["x"]) * bw / frames["bird"].width
        py = by + float(label["y"]) * bh / frames["bird"].height
        text = str(label.get("label", label.get("key", "")))
        if label.get("current_state"):
            text += " | " + str(label["current_state"])
        text = _elide(draw, text, small, bw * .31)
        tw, th = draw.textlength(text, font=small) + 14, round(30 * scale)
        placement = place_local_label((px, py), (tw, th), (bx, by, bw, bh), occupied, max_leader=110 * scale)
        lx, ly, rx, ry = placement["rect"]
        occupied.append(placement["rect"])
        color = "#f2bd70" if str(label.get("key", "")).lower() == "human" else COLORS["accent"]
        draw.line((px, py, *placement["leader_end"]), fill=color, width=2)
        draw.ellipse((px - 4, py - 4, px + 4, py + 4), outline=color, width=2)
        draw.rounded_rectangle((lx, ly, rx, ry), radius=4, fill=COLORS["background"], outline=COLORS["edge"])
        draw.text((lx + 7, ly + 2), text, font=small, fill=color)
    sx, sy, sw, sh = layout["status"]
    draw.rounded_rectangle((sx, sy, sx + sw, sy + sh), radius=6, fill=COLORS["panel"], outline=COLORS["edge"])
    cursor = sy + 12
    line_h = round(29 * scale)

    def put(text, *, color=None, use_small=False, max_lines=2):
        nonlocal cursor
        face = small if use_small else font
        for line in _wrap(draw, text, face, sw - 28)[:max_lines]:
            if cursor + line_h > sy + sh - 8:
                return False
            draw.text((sx + 14, cursor), line, font=face, fill=color or COLORS["text"])
            cursor += line_h
        return True

    put("CURRENT FACTS", color=COLORS["accent"])
    captions = current.get("captions", [])
    for caption in captions[:4]:
        put(caption, use_small=True, max_lines=2)
    if not captions:
        put("No supplied factual captions", use_small=True, color=COLORS["muted"])
    cursor += round(10 * scale)
    if demo_progress is not None:
        if not isinstance(demo_progress, dict):
            raise ValueError("demo_progress must be a separate display-only dictionary")
        put("DEMO PROGRESS", color="#eac68b")
        put("VIEWER ONLY / NOT MODEL INPUT", color="#eac68b", use_small=True)
        for bag in demo_progress.get("bags", [])[:4]:
            if not isinstance(bag, dict):
                raise ValueError("Demo bag progress rows must be dictionaries")
            label = bag.get("label", bag.get("id", "bag"))
            count, total = bag.get("packed_count", "?"), bag.get("required_count", "?")
            state = "entrance" if bag.get("released_at_entrance") is True else "ready" if bag.get("ready") is True else "in progress"
            put("{}  {}/{} | {}".format(label, count, total, state), use_small=True, max_lines=2)
        if "both_hands_free" in demo_progress:
            value = demo_progress["both_hands_free"]
            put("Both hands free: " + ("yes" if value is True else "no" if value is False else "?"), use_small=True)
    footer_y = layout["footer"][1] + 2
    for offset, name in ((0, "robot"), (round(29 * scale), "human")):
        action = current.get(name + "_action", "not supplied")
        draw.text((margin, footer_y + offset), _elide(draw, name.upper() + ": " + action, font, width - 2 * margin),
                  font=font, fill=COLORS["text"])
    hold = "FINAL HOLD | last actual native state repeated; no additional work" if current.get("final_hold") else "UNCUT CONTROL-TICK RECORDING | actual native time and ACK links retained outside this overlay"
    draw.text((margin, footer_y + round(61 * scale)), _elide(draw, hold, small, width - 2 * margin),
              font=small, fill="#eac68b" if current.get("final_hold") else COLORS["muted"])
    return image


def audit_frame_sequence(records):
    """Check recorded control-frame continuity and explicitly trailing holds.

    Input records are ``{tick,native_time_seconds,final_hold,ack_id?,frame_id?}``.
    This validates supplied metadata only, not actual simulator/ACK truth or
    video decoding. Raw captures, camera matrices and ACK/source hashes remain
    separate evidence and must be checked by the runner.
    """
    if not records:
        raise ValueError("No captured frame records")
    actual, holds, hold_started = [], [], False
    for row in records:
        current = _public(row)
        if current.get("final_hold"):
            if not actual:
                raise ValueError("A hold cannot precede actual captured frames")
            hold_started = True
            if (current["tick"], current["native_time_seconds"]) != (actual[-1]["tick"], actual[-1]["native_time_seconds"]):
                raise ValueError("Final holds must repeat the last actual native state")
            holds.append(current)
        else:
            if hold_started:
                raise ValueError("New work cannot follow a final hold")
            if actual and (current["tick"] != actual[-1]["tick"] + 1 or current["native_time_seconds"] <= actual[-1]["native_time_seconds"]):
                raise ValueError("Dropped/reordered control tick or non-increasing native time")
            actual.append(current)
    if actual[0]["tick"] not in (0, 1):
        raise ValueError("Capture must start at the initial state or first actual control tick")
    return {"status": "METADATA_CONTINUITY_PASS", "actual_frames": len(actual), "final_hold_frames": len(holds),
            "first_tick": actual[0]["tick"], "last_tick": actual[-1]["tick"],
            "native_start_seconds": actual[0]["native_time_seconds"], "native_stop_seconds": actual[-1]["native_time_seconds"],
            "raw_capture_and_ACK_truth_verified": False}


def _inference_protocol_path(version="v1"):
    names={"v1":"inference_protocol.json","v2":"inference_protocol_v2.json","v3":"inference_protocol_v3.json","v4":"inference_protocol_v4.json","v5":"inference_protocol_v5.json"}
    if version not in names:
        raise ValueError("Unknown public inference protocol version")
    return Path(__file__).parent / "data/scenarios/family_travel_packing_v2" / names[version]


def load_inference_protocol(version="v1"):
    """Load the packaged, public static input proposal; no model adapter."""
    import json
    path = _inference_protocol_path(version)
    return json.loads(path.read_text(encoding="utf-8"))


def caption_bird_identities(views, *, object_ids, font_path=None, public_region_ids=()):
    """Copy bird and add only known IDs at their actual projected positions.

    Requires capture metadata. This is identity assistance, not the viewer's
    progress overlay. It does not establish native occlusion visibility, which
    remains explicitly untested unless the source projection records it.
    """
    from PIL import ImageDraw
    frames = _frames(views)
    if "projected_labels" not in views:
        raise ValueError("Identity captions require actual current projected labels")
    image = frames["bird"].convert("RGB").copy()
    draw = ImageDraw.Draw(image)
    font = _font(max(13, round(16 * image.width / 1200)), font_path)
    if public_region_ids and set(public_region_ids)!={"pack_station","ready_station","entrance"}:
        raise ValueError("Only the three fixed public region IDs are permitted")
    permitted = set(object_ids) | {"robot", "human"} | set(public_region_ids)
    occupied, rendered = [], []
    for row in views["projected_labels"]:
        key = row.get("key")
        if key not in permitted or not row.get("on_screen"):
            continue
        x, y = float(row["x"]), float(row["y"])
        if not all(math.isfinite(v) for v in (x, y)) or not (0 <= x <= image.width and 0 <= y <= image.height):
            raise ValueError("Invalid projected identity coordinate")
        # Render the known ID itself, never a supplied free-text label/state.
        width = draw.textlength(key, font=font) + 10
        height = max(21, round(25 * image.width / 1200))
        placement = place_local_label((x, y), (width, height), (0, 0, image.width, image.height),
                                      occupied, max_leader=110 * image.width / 1200)
        rect = placement["rect"]
        occupied.append(rect)
        draw.line((x, y, *placement["leader_end"]), fill="#9de4e4", width=1)
        draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill="#9de4e4")
        draw.rounded_rectangle(rect, radius=3, fill="#10262e", outline="#417580")
        draw.text((rect[0] + 5, rect[1] + 1), key, font=font, fill="#dbf4f4")
        rendered.append({"id": key, "source_pixel": [x, y],
                         "occlusion_tested": bool(row.get("occlusion_tested", False))})
    return image, rendered


def export_model_input_sample(output_dir, views, public_current, *, condition="identity_captioned",
                              frame_provenance=None, font_path=None, protocol_version="v1"):
    """Save a reviewable three-view input SAMPLE, never send a model request.

    Always save bird.png/human.png/robot.png unchanged in content. Default and
    current_caption also save model_bird.png with current known IDs only. The
    exact selected three model images and prompt hashes are in metadata.json.
    Existing output directories are rejected. No private plan/GT is accepted.
    """
    import hashlib
    import json
    protocol = load_inference_protocol(protocol_version)
    if condition == "vision_minimal":
        condition = "raw_vision"
    if protocol_version=="v4" and condition!="identity_captioned":
        raise ValueError("V4 public-mechanics control requires identity_captioned without native state assistance")
    if protocol_version=="v5" and condition!="native_state_diagnostic":
        raise ValueError("V5 joint control requires the explicitly privileged native_state_diagnostic condition")
    if condition not in protocol["conditions"]:
        raise ValueError("Unknown inference sample condition")
    current = _public(public_current)
    frames = _frames(views)
    allowed_provenance = {"source_run_id", "source_frame_id", "source_snapshot_sha256",
                          "camera_metadata", "ack_record_path"}
    if frame_provenance is not None and (not isinstance(frame_provenance, dict)
                                       or set(frame_provenance) - allowed_provenance):
        raise ValueError("Provenance accepts current camera/source/ACK references only")
    identity_image, rendered = None, []
    if protocol["conditions"][condition]["bird_identity_captions"]:
        identity_image, rendered = caption_bird_identities(views, object_ids=protocol["object_ids"],
                                                         font_path=font_path,
                                                         public_region_ids=protocol.get("public_region_ids",()))
        if protocol_version in ("v2","v3","v4","v5"):
            counts={key:sum(row["id"]==key for row in rendered)for key in protocol["public_region_ids"]}
            if any(count!=1 for count in counts.values()):
                raise ValueError("V2/V3/V4/V5 captioned inputs require all three actual projected public regions exactly once")
    prompt = protocol["neutral_prompt"]
    if identity_image is not None:
        if protocol_version in ("v2","v3","v4","v5"):
            prompt += "\n\nIMAGE CONDITION\nThe bird image adds current object/actor IDs and the three fixed public region IDs at projected native positions. Region names identify locations, not bag readiness, a preferred action, or future human order."
        else:
            prompt += "\n\nIMAGE CONDITION\nThe bird image adds only current object/actor ID labels at projected native positions. These labels give identity, not a preferred action or future human order."
    else:
        prompt += "\n\nIMAGE CONDITION\nThree raw views. No dynamic text captions or identity overlays are supplied."
    caption_facts = None
    if condition in ("current_caption","native_state_diagnostic"):
        caption_facts = ({key: deepcopy(current[key]) for key in ("robot_action", "human_action", "captions") if key in current}
                         if condition=="current_caption" else {})
        # Closed-bag semantic membership is an evaluator/workflow state, not an
        # observable geometric-inside caption for these closed rigid models.
        fields = set(protocol["conditions"][condition]["object_fields"])
        caption_facts["current_objects"] = [{k: v for k, v in row.items() if k in fields}
                                            for row in current.get("current_objects", [])]
        if condition=="native_state_diagnostic":
            prompt += ("\n\nPRIVILEGED NATIVE CURRENT STATE (NOT VISION-DERIVED)\n"
                       "This diagnostic supplies current native object positions, actual held-by ownership and tagged support relations, including potentially occluded objects. "
                       "It supplies no future human order, semantic bag contents, packed counts, readiness flags or recommended actions.\n"
                       + json.dumps(caption_facts,ensure_ascii=False,sort_keys=True))
        else:
            prompt += "\n\nCURRENT OBSERVABLE FACTS\n" + json.dumps(caption_facts, ensure_ascii=False, sort_keys=True)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    raw_rows = []
    for name in protocol["image_order"]:
        path = out / (name + ".png")
        frames[name].save(path, format="PNG")
        raw_rows.append({"view": name, "path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "width": frames[name].width, "height": frames[name].height})
    model_rows = deepcopy(raw_rows)
    if identity_image is not None:
        path = out / "model_bird.png"
        identity_image.save(path, format="PNG")
        model_rows[0].update(path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    prompt_path = out / "prompt.txt"
    prompt_path.write_text(prompt + "\n", encoding="utf-8")
    metadata = {"schema": "family_raw_model_input_sample_v1", "status": "INPUT_SAMPLE_ONLY_NOT_REQUEST_SENT",
                "condition": condition, "tick": current["tick"], "native_time_seconds": current["native_time_seconds"],
                "frame_id": current.get("frame_id"), "ack_id": current.get("ack_id"),
                "raw_image_order": protocol["image_order"], "raw_images": raw_rows,
                "model_image_order": protocol["image_order"], "model_images": model_rows,
                "identity_captions": rendered, "current_caption_facts": caption_facts,
                "prompt": {"path": prompt_path.name, "sha256": hashlib.sha256(prompt_path.read_bytes()).hexdigest()},
                "protocol_sha256": hashlib.sha256(_inference_protocol_path(protocol_version).read_bytes()).hexdigest(),
                "protocol_sha256_kind": "packaged_file_bytes",
                "current_source_provenance": deepcopy(frame_provenance),
                "viewer_progress_in_model_inputs": False, "model_request_sent": False,
                "model_response_present": False, "future_human_plan_included": False,
                "native_capture_truth_verified_by_exporter": False,
                "free_text_caption_truth_verified_by_exporter": False}
    if protocol_version in ("v2","v3","v4","v5"):
        metadata["protocol_version"]=protocol_version
        metadata["public_region_captions"]=[row for row in rendered if row["id"]in protocol["public_region_ids"]]
    if protocol_version in ("v3","v5"):
        metadata["privileged_current_state"]=condition=="native_state_diagnostic"
        if condition=="native_state_diagnostic":
            metadata["native_state_diagnostic_facts"]=caption_facts
            metadata["current_caption_facts"]=None
    if protocol_version=="v4":
        metadata["privileged_current_state"]=False
        metadata["public_mechanics_control"]=True
    if protocol_version=="v5":
        metadata["public_mechanics_control"]=True
    (out / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"output": str(out), "condition": condition, "image_count": 3,
            "metadata": str(out / "metadata.json"), "model_request_sent": False}


