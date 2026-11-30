"""Three real Habitat views with current factual state captions.

Only the explicit allowlist in factual_state() reaches the model. Goal truth,
future human actions, oracle recommendations and scores are never read here.
"""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
PROJECTION = ROOT / "scenarios/household-hard/birdview/projection.json"
WIDTH, HEIGHT = 1440, 1444
BIRD_X, BIRD_Y, BIRD_W, BIRD_H = 0, 56, 960, 806
ACTOR_X, ACTOR_Y, ACTOR_W, ACTOR_H = 0, 904, 1440, 540
BG, PANEL, INK, MUTED = "#111d23", "#192c31", "#f5f7ef", "#bdd0d0"
BLUE, ORANGE, GREEN = "#75deef", "#ffc284", "#b9edb6"
FONTS = [Path("/home1/irteam/humangaze/assets/fonts/pagen_noto_kr/NotoSansKR-Regular.otf"),
         Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")]


@lru_cache(maxsize=20)
def font(size):
    return ImageFont.truetype(str(next(p for p in FONTS if p.is_file())), size)


def _registry(task):
    result = {}
    for key in ("objects", "containers", "destinations", "locations"):
        value = task.get(key, [])
        entries = [dict(v, id=k) if isinstance(v, dict) else dict(id=k, name_en=v)
                   for k, v in value.items()] if isinstance(value, dict) else value
        for row in entries:
            identifier = str(row["id"])
            result[identifier] = dict(result.get(identifier, {}), **row)
    return result


def name(identifier, registry):
    row = registry.get(str(identifier), {})
    return row.get("name_en", row.get("object_en", row.get("label_en", str(identifier))))


def factual_state(snapshot, task):
    """Copy current physical facts only; deliberately ignore all task goals."""
    registry = _registry(task)
    objects = []
    for original in snapshot.get("objects", []):
        identifier = str(original["id"])
        objects.append(dict(id=identifier,
            name=name(identifier, registry) if identifier in registry else original.get("name_en", identifier),
            position=original.get("position"),
            support_ids=list(original.get("support_ids") or []),
            container_id=original.get("container_id"), held_by=original.get("held_by")))
    agents = [dict(uid=int(a["uid"]), position=a.get("base_position", a.get("position")),
                   held_object_id=a.get("held_object_id"), action=a.get("action"),
                   room_id=a.get("room_id")) for a in snapshot.get("agents", [])]
    containers = [dict(id=str(c["id"]), contents=sorted(map(str, c.get("contents") or [])),
                       support_ids=list(c.get("support_ids") or []))
                  for c in snapshot.get("containers", [])]
    destinations = [dict(id=str(d["id"]), position=d["position"])
                    for d in snapshot.get("destinations", []) if d.get("position") is not None]
    return dict(tick=int(snapshot.get("tick", snapshot.get("t", 0))),
                objects=objects, agents=agents, containers=containers, destinations=destinations)


def factual_caption_lines(snapshot, task):
    state = factual_state(snapshot, task)
    lines = []
    for row in state["objects"]:
        if row["held_by"] is not None:
            location = "held by " + ("robot" if int(row["held_by"]) == 0 else "human")
        elif row["container_id"]:
            location = "inside " + str(row["container_id"])
        elif row["support_ids"]:
            location = "on " + ", ".join(row["support_ids"])
        else:
            location = "no support detected"
        lines.append(f'{row["id"]} ({row["name"]}): {location}')
    for container in state["containers"]:
        lines.append(container["id"] + " contents: " + (", ".join(container["contents"]) or "empty"))
    for agent in state["agents"]:
        actor = "Robot" if agent["uid"] == 0 else "Human"
        lines.append(actor + ": " + ("holding " + str(agent["held_object_id"])
                                     if agent["held_object_id"] else "empty hands"))
    return lines


def _text(draw, xy, message, size=22, color=INK, width=None):
    while width and size > 14 and font(size).getlength(message) > width:
        size -= 1
    draw.text(xy, message, font=font(size), fill=color, anchor="lt")


def _wrap(message, size, width):
    lines, current = [], ""
    for word in message.split():
        candidate = (current + " " + word).strip()
        if current and font(size).getlength(candidate) > width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def _project(position, projection):
    a, b = projection["world_xz_to_pixel"]
    x, z = float(position[0]), float(position[2])
    return (round((a[0] * x + a[1] * z + a[2] + .5) * BIRD_W / projection["width"]),
            BIRD_Y + round((b[0] * x + b[1] * z + b[2] + .5) * BIRD_H / projection["height"]))


def compose(overhead_rgb, actors_rgb, snapshot, task, projection=None):
    """Return uint8 RGB, 1440×1444, with native bird RGB preserved at 960×806."""
    home, pair = np.asarray(overhead_rgb, dtype=np.uint8), np.asarray(actors_rgb, dtype=np.uint8)
    if home.shape != (806, 960, 3) or pair.shape != (288, 768, 3):
        raise ValueError(f"Expected real bird806×960 and actor288×768 RGB, got {home.shape}, {pair.shape}")
    state = factual_state(snapshot, task)
    projection = projection or json.loads(PROJECTION.read_text())
    canvas = Image.new("RGB", (WIDTH, HEIGHT), BG)
    canvas.paste(Image.fromarray(home), (BIRD_X, BIRD_Y))
    canvas.paste(Image.fromarray(pair).resize((ACTOR_W, ACTOR_H), Image.Resampling.LANCZOS), (ACTOR_X, ACTOR_Y))
    draw = ImageDraw.Draw(canvas)
    _text(draw, (18, 14), "GLOBAL VIEW  |  current physical state", 26)
    _text(draw, (1050, 16), "tick " + str(state["tick"]), 23, MUTED)
    draw.rectangle([960, 56, WIDTH, BIRD_Y + BIRD_H], fill=PANEL)
    _text(draw, (978, 71), "OBJECTS / CURRENT LOCATIONS", 22, GREEN)

    # Physical object IDs are annotations, never indicators of the right action.
    occupied = []
    for destination in state["destinations"]:
        px, py = _project(destination["position"], projection)
        if not (0 <= px < BIRD_W and BIRD_Y <= py < BIRD_Y + BIRD_H):
            continue
        width = round(font(14).getlength(destination["id"])) + 8
        tx, ty = min(max(px-width//2, 1), BIRD_W-width-1), min(max(py+8, BIRD_Y+1), BIRD_Y+BIRD_H-19)
        while any(abs(ty-oy) < 18 and tx < ox+ow and tx+width > ox for ox, oy, ow in occupied):
            ty += 18
        ty = min(ty, BIRD_Y+BIRD_H-19)
        occupied.append((tx, ty, width))
        draw.line((px, py, tx+width//2, ty+8), fill=MUTED, width=1)
        draw.rounded_rectangle([tx, ty, tx+width, ty+18], radius=3, fill="#24343b")
        _text(draw, (tx+4, ty+1), destination["id"], 14, MUTED)
    for row in state["objects"]:
        if row["position"] is None or row["container_id"]:
            continue
        px, py = _project(row["position"], projection)
        if not (0 <= px < BIRD_W and BIRD_Y <= py < BIRD_Y + BIRD_H):
            continue
        label = row["id"]
        width = round(font(15).getlength(label)) + 8
        tx, ty = min(max(px - width // 2, 1), BIRD_W - width - 1), py - 19
        while any(abs(ty - oy) < 18 and tx < ox + ow and tx + width > ox for ox, oy, ow in occupied):
            ty += 18
        ty = min(max(ty, BIRD_Y + 1), BIRD_Y + BIRD_H - 20)
        occupied.append((tx, ty, width))
        draw.line((px, py, tx + width // 2, ty + 9), fill=GREEN, width=1)
        draw.rounded_rectangle([tx, ty, tx + width, ty + 19], radius=3, fill="#102321")
        _text(draw, (tx + 4, ty + 1), label, 15, GREEN)

    lines = factual_caption_lines(snapshot, task)
    # One complete wrapped fact per item: never silently omit an object.
    size = 21
    wrapped = [(line, _wrap(line, size, 438)) for line in lines]
    while sum(len(parts) for _, parts in wrapped) * (size + 4) + len(lines) * 3 > 724 and size > 15:
        size -= 1
        wrapped = [(line, _wrap(line, size, 438)) for line in lines]
    if sum(len(parts) for _, parts in wrapped) * (size + 4) + len(lines) * 3 > 724:
        raise ValueError("Too many factual caption lines for legible view; expand compositor layout")
    y = 108
    for original, parts in wrapped:
        color = BLUE if original.startswith("Robot:") else ORANGE if original.startswith("Human:") else INK
        for part in parts:
            _text(draw, (978, y), part, size, color)
            y += size + 4
        y += 3

    for agent in state["agents"]:
        uid = agent["uid"]
        if uid not in (0, 1):
            continue
        label, color = ("ROBOT VIEW", BLUE) if uid == 0 else ("HUMAN VIEW", ORANGE)
        held = "holding " + str(agent["held_object_id"]) if agent["held_object_id"] else "empty hands"
        _text(draw, (18 + uid * 720, 871), label + "  |  " + held, 24, color, 684)
        if agent["position"] is not None:
            x, y = _project(agent["position"], projection)
            draw.ellipse([x - 10, y - 10, x + 10, y + 10], outline=color, width=3)
            _text(draw, (max(1, min(x + 13, BIRD_W - 80)), y - 8), "ROBOT" if uid == 0 else "HUMAN", 16, color)
    draw.line([720, ACTOR_Y, 720, HEIGHT], fill=BG, width=3)
    return np.ascontiguousarray(np.asarray(canvas))


def compose_observation(home_path, actor_pair_path, snapshot, task, output_path):
    """Write the actual model input and a reproducible source/fact receipt."""
    home_path, actor_pair_path, output_path = map(Path, (home_path, actor_pair_path, output_path))
    if isinstance(snapshot, (str, Path)):
        snapshot = json.loads(Path(snapshot).read_text())
    if isinstance(task, (str, Path)):
        task = json.loads(Path(task).read_text())
    with Image.open(home_path) as image:
        home = np.asarray(image.convert("RGB"))
    with Image.open(actor_pair_path) as image:
        pair = np.asarray(image.convert("RGB"))
    rgb = compose(home, pair, snapshot, task)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(output_path, quality=95, subsampling=0)
    digest = lambda p: sha256(Path(p).read_bytes()).hexdigest()
    return dict(image=str(output_path), sha256=digest(output_path), width=WIDTH, height=HEIGHT,
                source_home=dict(path=str(home_path), sha256=digest(home_path)),
                source_actors=dict(path=str(actor_pair_path), sha256=digest(actor_pair_path)),
                facts=factual_state(snapshot, task), captions=factual_caption_lines(snapshot, task),
                annotation_policy="Current physical location, holding and container membership only; no goals, scores, future plan or oracle")
