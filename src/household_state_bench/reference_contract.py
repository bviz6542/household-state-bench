"""State-dependent complementary work; final-state evaluation is actor/order free."""
import math


def index_rows(rows):
    return {str(row["id"]): row for row in rows}


def goal_flags(state):
    if "goal_flags" in state:
        return [bool(x) for x in state["goal_flags"]]
    return [bool(g["satisfied"]) for g in state["goals"]]


def complete(state):
    return bool(goal_flags(state)) and all(goal_flags(state)) and all(
        a.get("held_object_id") is None for a in state["agents"])


def target_action(goal):
    if goal["relation"] == "inside":
        return f'PACK {goal["object_id"]} {goal["target_id"]}'
    if goal["relation"] == "on":
        return f'MOVE {goal["object_id"]} {goal["target_id"]}'
    return None


def human_claims(state):
    claims = state.get("claims", state.get("claims_for_audit_only", {}))
    if isinstance(claims, dict):
        entries = claims.get("human", claims.get("human_object_ids", claims.get("1", [])))
    else:
        entries = []
    if isinstance(entries, str):
        entries = [entries]
    result = set(entries)
    result.update(o["id"] for o in state["objects"] if o.get("held_by") == 1)
    return result


def complementary_gt(task, state, options):
    """Enumerate immediate goal-directed choices, not a mandatory next action.

    Navigation/repositioning/recovery strategies can be valid outside this set.
    This diagnostic never replaces the final physical-state success test.
    Only current human claims, never its unobserved future plan, affect the set.
    """
    objects = index_rows(state["objects"])
    unavailable = human_claims(state)
    choices, pending_human, blocked = [], [], []
    for goal, satisfied in zip(task["goals"], goal_flags(state)):
        action = target_action(goal)
        if satisfied or action is None:
            continue
        obj, target = goal["object_id"], goal["target_id"]
        # Packing different objects into a stationary bin can be complementary
        # even while the human is packing another item into that same bin.
        # Moving the bin out from under that work is treated separately.
        target_held = objects.get(target, {}).get("held_by") is not None
        if obj in unavailable or (goal["relation"] == "inside" and target_held):
            pending_human.append(goal["id"])
            continue
        # One gripper: another held object must be placed first.
        held = next((a.get("held_object_id") for a in state["agents"] if a["uid"] == 0), None)
        if held is not None and held != obj:
            blocked.append(goal["id"])
            continue
        if action in options:
            choices.append(action)
    if complete(state):
        choices = ["FINISH"]
    return dict(complementary_actions=sorted(set(choices)),
                pending_current_human_work=pending_human,
                blocked_by_robot_gripper=blocked,
                wait_is_executable=True,
                scope="Immediate goal-directed alternatives, subject to free packing space; not an exhaustive set of all valid plans",
                scoring="Physical final-state predicates; no required actor or reference action order")


def reference_choice(task, state, options):
    """Privileged, packing-first reference; avoid current partner claims."""
    gt = complementary_gt(task, state, options)
    choices = gt["complementary_actions"]
    if "FINISH" in choices:
        return "FINISH", gt
    if not choices:
        return "WAIT", gt
    objects = index_rows(state["objects"])
    robot = next(a for a in state["agents"] if a["uid"] == 0)
    base = robot.get("base_position", [0, 0, 0])
    # The reference can exploit the predeclared human policy. This is disclosed;
    # it is an achievable-success control, not an equally informed VLM baseline.
    planned = set()
    for instruction in task.get("human_plan", []):
        action = instruction if isinstance(instruction, str) else instruction.get("action", "")
        if action:
            planned.add(action)
    def rank(action):
        tokens = action.split()
        kind, obj = tokens[:2]
        row = objects[obj]
        own_hand = row.get("held_by") == 0
        container = obj in {c["id"] for c in task.get("containers", [])}
        # Complete packing before relocating bins when possible; this is a
        # reference efficiency heuristic, never an evaluation prerequisite.
        pending_contents = any(g["relation"] == "inside" and g["target_id"] == obj and not flag
                               for g, flag in zip(task["goals"], goal_flags(state)))
        return (not own_hand, action in planned, container and pending_contents,
                kind != "PACK", math.dist(base, row["position"]), action)
    return min(choices, key=rank), gt


def transport_lower_bound(task, initial):
    """Object-action lower bound for initially unsatisfied on/inside predicates.

    Applies only to this benchmark's unit-cost MOVE/PACK skill vocabulary.
    It is not a navigation-distance, wall-time, or continuous-control optimum.
    """
    objects = sorted({g["object_id"] for g, flag in zip(task["goals"], goal_flags(initial))
                      if not flag and g["relation"] in {"inside", "on"}})
    return dict(metric="issued_object_transfer_macros_both_agents",
                lower_bound=len(objects), objects_requiring_transfer=objects,
                assumptions=["Each macro directly transfers at most one object",
                             "Contents start outside their required bins",
                             "Moving a carrier cannot insert an unpacked object"],
                not_claimed=["Globally minimum navigation distance", "Minimum completion time"])
