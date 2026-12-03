"""Pure adaptive dinner v4 workflow; native evidence is supplied by an adapter.

No native imports, object movement, animation or model calls occur here. Evidence
booleans are required adapter attestations, not independent geometry checks.
Timings alone never complete a wash/chop, and logical locations never establish
terminal physical success. Historical source under vendor/ remains unchanged.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass
import math


PRIVATE_POLICIES = {
    "private_dinner_priority_01": (("ADD_PREPARED", "CHOP_WASHED", "WASH_AVAILABLE", "TRANSPORT_UNCLAIMED_SETTING"),
                                  ("tomato_a", "tomato_b", "potato")),
    "private_dinner_priority_02": (("ADD_PREPARED", "WASH_AVAILABLE", "CHOP_WASHED", "TRANSPORT_UNCLAIMED_SETTING"),
                                  ("potato", "tomato_b", "tomato_a")),
    "private_dinner_priority_03": (("ADD_PREPARED", "BALANCED", "CHOP_WASHED", "WASH_AVAILABLE"),
                                  ("tomato_b", "potato", "tomato_a")),
}
SETTINGS = ("plate_1", "plate_2", "spoon_1", "spoon_2", "napkin_1", "napkin_2", "bread_side")
STIR_EVIDENCE_FIELDS = ("human_at_stove", "ladle_grasped", "ladle_in_pot", "stir_motion_valid")
CLEANUP_TOOLS = ("kitchen_knife", "cutting_board")
SERVING_BOWLS = ("soup_bowl_1", "soup_bowl_2")


class WorkflowError(ValueError):
    pass


def _need(condition, message):
    if not condition:
        raise WorkflowError(message)


def _seconds(value, zero=False):
    _need(isinstance(value, (int, float)) and not isinstance(value, bool)
          and math.isfinite(value) and (value >= 0 if zero else value > 0), "Finite nonnegative/positive seconds required")
    return float(value)


def _proof(value, expected, true_fields=()):
    _need(isinstance(value, dict), "Native evidence dictionary required")
    _need(all(value.get(k) == v for k, v in expected.items()), "Native evidence identity/actor/station mismatch")
    _need(all(value.get(k) is True for k in true_fields), "Required native evidence missing or false")


@dataclass(frozen=True)
class DinnerConfig:
    ingredients: tuple = ("tomato_a", "tomato_b", "potato")
    table_settings: tuple = SETTINGS
    meal_container: str = "meal_pot"
    wash_seconds: float = 5.0
    chop_seconds: float = 4.0
    cook_seconds: float = 8.0
    require_human_stir: bool = False
    stir_after_each_add_seconds: float = 0.0
    human_can_supply_ingredients: bool = False
    chop_uses_tool_grasp: bool = False
    require_serving_handoff: bool = False
    require_postcook_cleanup: bool = False
    serve_in_bowls: bool = False
    shared_postcook_tasks: bool = False
    portion_seconds: float = 4.0
    retain_qualified_work_for_release: bool = False

    def __post_init__(self):
        _need(type(self.retain_qualified_work_for_release)is bool,'Release-latch setting must be boolean')
        keys = (*self.ingredients, *self.table_settings, self.meal_container)
        _need(bool(self.ingredients) and all(isinstance(k, str) and k for k in keys), "Nonempty object IDs required")
        _need(len(keys) == len(set(keys)), "Unique object IDs required")
        for duration in (self.wash_seconds, self.chop_seconds, self.cook_seconds):
            _seconds(duration)
        _seconds(self.stir_after_each_add_seconds, zero=True)
        _need(type(self.require_human_stir) is bool, "require_human_stir must be boolean")
        _need(type(self.human_can_supply_ingredients) is bool, "human_can_supply_ingredients must be boolean")
        _need(type(self.chop_uses_tool_grasp) is bool, "chop_uses_tool_grasp must be boolean")
        _need(type(self.require_serving_handoff) is bool, "require_serving_handoff must be boolean")
        _need(type(self.require_postcook_cleanup) is bool, "require_postcook_cleanup must be boolean")
        _need(type(self.serve_in_bowls) is bool and type(self.shared_postcook_tasks) is bool, "Bowl/shared postcook flags must be boolean")
        _seconds(self.portion_seconds)
        _need(not self.serve_in_bowls or not self.require_serving_handoff, "Bowl serving keeps the pot on the stove, without pot handoff")
        if self.require_postcook_cleanup:
            _need(not set(CLEANUP_TOOLS).intersection(keys), "Cleanup tool names must be separate from task object IDs")
        if self.serve_in_bowls:
            _need(not set(SERVING_BOWLS).intersection(keys), "Serving bowl names must be separate from task object IDs")


@dataclass(frozen=True)
class Transport:
    transport_id: str
    actor: str
    object_id: str
    source: str
    destination: str


class DinnerWorkflow:
    """Existing transport/event API plus explicit native work/terminal gates.

    ``tick(0)`` schedules eligible human work without advancing time. Positive
    ticks consume one fresh ``observe_work``/``observe_cooking`` packet. A work
    reaching its duration remains active until ``finish_work`` confirms release
    and support at the same station. All snapshot/choice data are runner-only.
    """
    def __init__(self, config=None, *, initial_locations=None, on_event=None,
                 private_policy="private_dinner_priority_01", auto_human=True):
        self.config = config or DinnerConfig()
        _need(private_policy in PRIVATE_POLICIES, "Unknown private dinner policy")
        self._policy, self._auto_human = private_policy, bool(auto_human)
        self.locations = {k: "fridge" for k in self.config.ingredients}
        self.locations.update({k: "storage" for k in self.config.table_settings})
        self.locations[self.config.meal_container] = "pot"
        if initial_locations:
            self._check_locations(initial_locations)
            self.locations.update(initial_locations)
        self.time_seconds = 0.0
        self.washed, self.chopped, self.added = set(), set(), set()
        self.washing_object = self.chopping_object = None
        self.wash_elapsed_seconds = self.chop_elapsed_seconds = 0.0
        self.cook_elapsed_seconds, self.cooking = 0.0, False
        self.stirring_object, self.stir_elapsed_seconds = None, 0.0
        self.stirred_after_add = set()
        self.meal_ready = self.meal_served = False
        self.handoff_complete = False
        self.cleanup_done = set()
        self._cleanup_ids, self._cleanup_destination = {}, "sink"
        self._bowl_ids, self._portion_ladle_id = {}, None
        self.filled_bowls = set()
        self.portioning_bowl, self.portion_elapsed_seconds = None, 0.0
        self._portion_observation, self._portion_ready_emitted = None, False
        self.pending_transports = {}
        self._claims = {k: None for k in self.locations}
        self._held = {k: None for k in self.locations}
        self._containers = {}
        self._native_ids = None
        self._chopping_tool_id, self._chop_tool_held = None, False
        self._next_transport, self._revision = 1, 0
        self._events, self._on_event = [], on_event
        self._work_observation = self._cook_observation = self._terminal = None
        self._stir_observation = None
        self._ready_emitted = False
        self._last_human_kind = None
        self._last_choice = None

    def _change(self):
        self._revision += 1
        self._terminal = None

    def _emit(self, event_type, **fields):
        event = dict(type=event_type, time_seconds=self.time_seconds, **deepcopy(fields))
        self._events.append(event)
        if self._on_event:
            self._on_event(dict(event))

    def drain_events(self):
        result, self._events = self._events, []
        return result

    def bind_native_ids(self, mapping):
        _need(self._native_ids is None and not self.pending_transports, "Bind immutable native IDs once before execution")
        _need(isinstance(mapping, dict) and set(mapping) == set(self.locations), "Exact task native-ID mapping required")
        _need(all(type(v) is int and v >= 0 for v in mapping.values()) and len(set(mapping.values())) == len(mapping),
              "Native instance IDs must be distinct nonnegative integers")
        self._native_ids = dict(mapping)

    def _native(self, key, evidence):
        _need(self._native_ids is not None, "Bind actual native task instance IDs first")
        native_id = self._native_ids.get(key, self._cleanup_ids.get(key, self._bowl_ids.get(key)))
        _need(native_id is not None, "Unknown task or cleanup native object ID")
        _proof(evidence, {"object_id": key, "native_object_id": native_id}, ("same_id_verified",))

    def bind_cleanup_tools(self, mapping, *, destination="sink"):
        """Bind existing used tools separately from the unchanged task goal IDs."""
        _need(self.config.require_postcook_cleanup and self._native_ids is not None,
              "Enable postcook cleanup and bind task IDs first")
        _need(not self._cleanup_ids and not self.pending_transports and self._active_work() is None and self.time_seconds == 0,
              "Bind immutable cleanup tool IDs once before execution")
        _need(isinstance(mapping, dict) and set(mapping) == set(CLEANUP_TOOLS)
              and all(type(v) is int and v >= 0 and v not in self._native_ids.values()
                      and v not in self._bowl_ids.values() and v != self._portion_ladle_id for v in mapping.values())
              and len(set(mapping.values())) == len(CLEANUP_TOOLS), "Two distinct native cleanup tool IDs required")
        _need(self._chopping_tool_id is None or mapping["kitchen_knife"] == self._chopping_tool_id,
              "Cleanup knife must be the actual bound chopping knife")
        _need(destination in ("sink", "serving_counter"), "Cleanup destination must be sink or serving_counter")
        self._cleanup_ids, self._cleanup_destination = dict(mapping), destination
        for key in CLEANUP_TOOLS:
            self.locations[key], self._claims[key], self._held[key] = "chopping_board", None, None

    def bind_serving_bowls(self, mapping, *, ladle_native_id, initial_locations=None):
        """Bind two actual empty bowls/ladle outside the unchanged task ID map."""
        _need(self.config.serve_in_bowls and self._native_ids is not None and not self._bowl_ids
              and self.time_seconds == 0 and not self.pending_transports and self._active_work() is None,
              "Bind serving bowls once before execution")
        reserved = set(self._native_ids.values()) | set(self._cleanup_ids.values())
        if self._chopping_tool_id is not None:
            reserved.add(self._chopping_tool_id)
        _need(isinstance(mapping, dict) and set(mapping) == set(SERVING_BOWLS)
              and all(type(v) is int and v >= 0 and v not in reserved for v in mapping.values())
              and len(set(mapping.values())) == 2, "Two distinct actual serving bowl IDs required")
        _need(type(ladle_native_id) is int and ladle_native_id >= 0 and ladle_native_id not in reserved
              and ladle_native_id not in mapping.values(), "Separate actual portion ladle ID required")
        _need(initial_locations is None or isinstance(initial_locations, dict), "Bowl initial locations must be an exact dictionary")
        positions = dict.fromkeys(SERVING_BOWLS, "storage") if initial_locations is None else dict(initial_locations)
        _need(set(positions) == set(SERVING_BOWLS) and all(v in ("storage", "serving_counter") for v in positions.values()),
              "Exact empty bowl storage/counter initial locations required")
        self._bowl_ids, self._portion_ladle_id = dict(mapping), ladle_native_id
        for key in SERVING_BOWLS:
            self.locations[key], self._claims[key], self._held[key] = positions[key], None, None

    def bind_chopping_tool(self, native_id):
        """Bind one actual knife outside the task-object/native goal ID set."""
        _need(self.config.chop_uses_tool_grasp and self._native_ids is not None,
              "Enable tool-grasp chopping and bind task IDs first")
        _need(self._chopping_tool_id is None and not self.pending_transports and self._active_work() is None,
              "Bind immutable chopping tool once before execution")
        _need(type(native_id) is int and native_id >= 0 and native_id not in self._native_ids.values(),
              "Distinct nonnegative native chopping-tool ID required")
        _need(native_id not in self._bowl_ids.values() and native_id != self._portion_ladle_id,
              "Knife must not alias a serving bowl or portion ladle")
        _need(not self._cleanup_ids or self._cleanup_ids["kitchen_knife"] == native_id,
              "Chopping knife must match the bound cleanup knife")
        self._chopping_tool_id = native_id

    def _check_locations(self, values):
        _need(all(k in self.locations and (v is None or isinstance(v, str) and v) for k, v in values.items()),
              "Known object and nonempty station/None required")

    def update_locations(self, values):
        """Report actual native station observations; never acknowledge a move."""
        self._check_locations(values)
        for key, value in values.items():
            if self.locations[key] != value:
                self.locations[key] = value
                if value != "pot":
                    self.added.discard(key)
                    self.stirred_after_add.discard(key)
                if key in self._cleanup_ids and value != self._cleanup_destination:
                    self.cleanup_done.discard(key)
                self._change()
        self._validate_active_work()

    def _busy_object(self, key):
        return self._claims[key] is not None

    def _busy_actor(self, actor):
        return any(t.actor == actor for t in self.pending_transports.values()) or (
            actor == "human" and (self.washing_object is not None or self.chopping_object is not None
                                   or self.portioning_bowl is not None
                                   or self.stirring_object is not None or self._chop_tool_held
                                   or self.config.require_human_stir and self.cooking))

    def start_transport(self, actor, object_id, destination):
        _need(actor in ("robot", "human") and object_id in self.locations, "Known actor/object required")
        _need(isinstance(destination, str) and destination, "Nonempty destination required")
        _need(not self._busy_actor(actor) and not self._busy_object(object_id), "Actor/object already reserved or working")
        _need(self._held[object_id] in (None, actor) and not any(v == actor and k != object_id for k, v in self._held.items()),
              "Actor may only continue its own held object; the other actor's object is unavailable")
        _need(self.locations[object_id] is not None, "Missing object cannot be transported")
        _need(self.locations[object_id] != destination or self._held[object_id] == actor,
              "Object is already at that destination")
        if object_id in self.config.ingredients:
            _need(object_id not in self.added, "Consumed ingredient is not a fresh transport candidate")
            _need((actor == "robot" and destination == "input_counter") or
                  (actor == "human" and destination in ("sink", "chopping_board", "pot")) or
                  (actor == "human" and self.config.human_can_supply_ingredients and destination == "input_counter"
                   and self.locations[object_id] in ("fridge", "held_human")), "Ingredient transport role/destination differs")
            if destination in ("chopping_board", "pot"):
                _need(object_id in self.washed, "Wash before board/add")
            if destination == "pot":
                _need(object_id in self.chopped, "Chop before add")
        elif object_id == self.config.meal_container:
            _need(not self.config.serve_in_bowls, "Bowl-serving meal pot must stay on the stove")
            human_handoff = (self.config.require_serving_handoff and actor == "human" and destination == "serving_counter"
                             and self.meal_ready and not self.handoff_complete
                             and self.locations[object_id] in ("pot", "held_human"))
            robot_delivery = (actor == "robot" and destination == "dining_table" and self.meal_ready
                              and (not self.config.require_serving_handoff or self.handoff_complete
                                   and self.locations[object_id] in ("serving_counter", "held_robot")))
            _need(human_handoff or robot_delivery, "Cooked pot needs human handoff when configured, then robot dining delivery")
        elif object_id in self._cleanup_ids:
            _need((actor == "human" or self.config.shared_postcook_tasks) and destination == self._cleanup_destination and self.cleanup_stage_ready()
                  and (not self.config.require_serving_handoff or self.handoff_complete)
                  and object_id not in self.cleanup_done, "Human cleanup follows cooked-pot handoff")
        elif object_id in self._bowl_ids:
            empty_supply = object_id not in self.filled_bowls and destination == "serving_counter" and self.locations[object_id] in ("storage", "held_"+actor)
            filled_delivery = (object_id in self.filled_bowls and destination == "dining_table"
                               and self.locations[object_id] in ("serving_counter", "held_"+actor))
            _need(empty_supply or filled_delivery, "Supply empty bowl to counter or deliver a filled bowl to dining")
        else:
            _need(destination == "dining_table" and self.locations[object_id] != "dining_table", "Setting already placed or wrong destination")
        transfer = Transport("transport_" + str(self._next_transport), actor, object_id,
                             self.locations[object_id], destination)
        self._next_transport += 1
        self.pending_transports[transfer.transport_id] = transfer
        self._claims[object_id] = {"actor": actor, "kind": "transport", "transport_id": transfer.transport_id}
        self._change()
        self._emit("transport_requested", **asdict(transfer))
        if object_id == self.config.meal_container and actor == "human":
            self._emit("meal_handoff_started", actor=actor, object_id=object_id,
                       transport_id=transfer.transport_id, destination=destination)
        elif object_id in self._cleanup_ids:
            self._emit("cleanup_started", actor=actor, object_id=object_id,
                       transport_id=transfer.transport_id, destination=destination)
        return transfer

    def ack_grasp(self, object_id, actor, native_evidence):
        _need(object_id in self._claims and self._claims[object_id] is not None
              and self._claims[object_id]["actor"] == actor and self._held[object_id] is None, "Exclusive matching claim before grasp")
        self._native(object_id, native_evidence)
        _proof(native_evidence, {"actor": actor}, ("grasp_verified",))
        claim = self._claims[object_id]
        if claim["kind"] == "transport":
            source = self.pending_transports[claim["transport_id"]].source
            if source in ("fridge", "storage", "cupboard"):
                _proof(native_evidence, {}, ("source_container_open_at_pick",))
        self._held[object_id] = actor
        self._change()
        self._emit("grasp_acknowledged", actor=actor, object_id=object_id,
                   native_object_id=self._native_ids.get(object_id, self._cleanup_ids.get(object_id, self._bowl_ids.get(object_id))))

    def finish_transport(self, transport_id, succeeded=True, *, actual_location=None,
                         native_evidence=None, evidence=None):
        e = native_evidence if native_evidence is not None else evidence
        transfer = self.pending_transports[transport_id]
        key, actor = transfer.object_id, transfer.actor
        self._native(key, e)
        _proof(e, {"actor": actor}, ("observed",))
        if not succeeded:
            _need(actual_location is None or isinstance(actual_location, str) and actual_location, "Observed failed location required")
            _need("held_by" in e and e["held_by"] in (None, actor), "Failure holder must be explicitly observed")
            self._held[key] = e.get("held_by")
            self.locations[key] = actual_location if actual_location is not None else ("held_" + actor if self._held[key] else None)
        else:
            _need(actual_location in (None, transfer.destination), "ACK destination disagrees with current location")
            _need(self._held[key] == actor, "Native grasp ACK required before successful transport")
            _proof(e, {"destination": transfer.destination}, ("arrived",))
            if transfer.source in ("fridge", "storage", "cupboard"):
                _proof(e, {}, ("source_container_closed",))
            retained_work_grasp = (actor == "human" and transfer.destination in ("sink", "chopping_board")
                                   and e.get("human_holds") is True)
            if retained_work_grasp:
                _proof(e, {}, ("work_location_verified",))
            else:
                _proof(e, {}, ("released", "supported"))
            if transfer.destination == "pot":
                _proof(e, {"pot_id": self.config.meal_container,
                           "pot_native_object_id": self._native_ids[self.config.meal_container]}, ("added_to_pot_verified",))
            if key in self._bowl_ids and transfer.destination == "dining_table":
                _proof(e, {}, ("native_fill_observed",))
            if not retained_work_grasp:
                self._held[key] = None
            if transfer.destination == "pot":
                self.added.add(key)
            self.locations[key] = transfer.destination
            if key == self.config.meal_container and actor == "robot" and transfer.destination == "dining_table":
                self.meal_served = True
            elif key == self.config.meal_container and actor == "human" and transfer.destination == "serving_counter":
                self.handoff_complete = True
            elif key in self._cleanup_ids:
                self.cleanup_done.add(key)
            if actor == "human" and key in self.config.table_settings:
                self._last_human_kind = "TRANSPORT_UNCLAIMED_SETTING"
            elif actor == "human" and transfer.destination == "pot":
                self._last_human_kind = "ADD_PREPARED"
            elif actor == "human" and key in self.config.ingredients and transfer.destination == "input_counter":
                self._last_human_kind = "SUPPLY_INGREDIENT"
        del self.pending_transports[transport_id]
        self._claims[key] = None
        self._change()
        self._emit("transport_finished", **asdict(transfer), succeeded=bool(succeeded), actual_location=self.locations[key])
        if succeeded and key == self.config.meal_container and actor == "human":
            self._emit("meal_handoff_finished", actor=actor, object_id=key, transport_id=transfer.transport_id,
                       native_object_id=self._native_ids[key], destination=transfer.destination)
        elif succeeded and key in self._cleanup_ids:
            self._emit("cleanup_finished", actor=actor, object_id=key, transport_id=transfer.transport_id,
                       native_object_id=self._cleanup_ids[key], destination=transfer.destination)
        self._validate_active_work()
        if succeeded and key in self.config.ingredients and transfer.destination == "pot" and self.config.stir_after_each_add_seconds > 0:
            self._start_stir(key)

    def claim_container(self, container, actor):
        _need(container in ("fridge", "storage", "cupboard") and actor in ("robot", "human"), "Known source container/actor required")
        container = "storage" if container == "cupboard" else container
        if container in self._containers:
            return False
        self._containers[container] = actor
        self._change()
        return True

    def release_container(self, container, actor, native_evidence):
        key = "storage" if container == "cupboard" else container
        _need(self._containers.get(key) == actor, "Matching source-container claim required")
        _proof(native_evidence, {"container": container, "actor": actor}, ("closed_verified",))
        del self._containers[key]
        self._change()

    def cleanup_stage_ready(self):
        """Legacy cleanup stage; versioned opt-ins override this one gate."""
        return self.meal_ready

    def _pot_complete(self):
        return all(k in self.washed and k in self.chopped and k in self.added
                   and self.locations[k] == "pot" and not self._busy_object(k) for k in self.config.ingredients)

    def enabled_human_actions(self):
        """Runner-only feasible work, never an oracle model action menu."""
        if self._busy_actor("human"):
            return []
        held = next((k for k, owner in self._held.items() if owner == "human"), None)
        actions = []
        for key in self.config.ingredients:
            if self._busy_object(key) or self._held[key] not in (None, "human") or held not in (None, key) or key in self.added:
                continue
            location = self.locations[key]
            if location == "fridge" and self.config.human_can_supply_ingredients:
                if self._containers.get("fridge") in (None, "human"):
                    actions.append(dict(kind="SUPPLY_INGREDIENT", object_id=key, destination="input_counter"))
                continue
            if location is None or location == "fridge":
                continue
            if key in self.washed and key in self.chopped:
                kind, destination = "ADD_PREPARED", "pot"
            elif key in self.washed:
                kind, destination = "CHOP_WASHED", "chopping_board"
            else:
                kind, destination = "WASH_AVAILABLE", "sink"
            if location in ("input_counter", "sink", "chopping_board", "held_human"):
                actions.append(dict(kind=kind, object_id=key, destination=destination))
        for key in self.config.table_settings:
            if (not self._busy_object(key) and self.locations[key] not in (None, "dining_table")
                    and self._held[key] in (None, "human") and held in (None, key)):
                actions.append(dict(kind="TRANSPORT_UNCLAIMED_SETTING", object_id=key, destination="dining_table"))
        key = self.config.meal_container
        if (self.config.require_serving_handoff and self.meal_ready and not self.handoff_complete
                and self.locations[key] in ("pot", "held_human") and not self._busy_object(key)
                and self._held[key] in (None, "human") and held in (None, key)):
            actions.append(dict(kind="HANDOFF_POT", object_id=key, destination="serving_counter"))
        for key in self._bowl_ids:
            if self._busy_object(key) or self._held[key] not in (None, "human") or held not in (None, key):
                continue
            if key not in self.filled_bowls:
                if self.locations[key] == "storage" or self._held[key] == "human":
                    actions.append(dict(kind="SUPPLY_EMPTY_BOWL", object_id=key, destination="serving_counter"))
                elif self.meal_ready and self.locations[key] == "serving_counter" and held is None:
                    actions.append(dict(kind="PORTION_MEAL", object_id=key, destination="serving_counter"))
            elif self.locations[key] == "serving_counter" or self._held[key] == "human":
                actions.append(dict(kind="DELIVER_FILLED_BOWL", object_id=key, destination="dining_table"))
        if (self.config.require_postcook_cleanup and self.cleanup_stage_ready()
                and (not self.config.require_serving_handoff or self.handoff_complete)):
            _need(bool(self._cleanup_ids), "Bind actual cleanup tools before postcook work")
            for key, kind in zip(CLEANUP_TOOLS, ("CLEAR_USED_KNIFE", "CLEAR_USED_BOARD")):
                if (key not in self.cleanup_done and self.locations[key] is not None and not self._busy_object(key)
                        and self._held[key] in (None, "human") and held in (None, key)):
                    actions.append(dict(kind=kind, object_id=key, destination=self._cleanup_destination))
        return actions

    def private_next_step(self):
        """Pure private priority selection; no reservation, work or log effect."""
        actions = self.enabled_human_actions()
        if not actions:
            return {"kind": "Wait", "reason": "human_busy" if self._busy_actor("human") else "no_available_useful_work"}
        for kind in ("HANDOFF_POT", "PORTION_MEAL", "DELIVER_FILLED_BOWL", "CLEAR_USED_KNIFE", "CLEAR_USED_BOARD"):
            special = next((a for a in actions if a["kind"] == kind), None)
            if special is not None:
                return dict(special)
        priority, ingredients = PRIVATE_POLICIES[self._policy]
        priority = list(priority)
        if self._policy == "private_dinner_priority_03":
            setting = "TRANSPORT_UNCLAIMED_SETTING"
            middle = ["CHOP_WASHED", "WASH_AVAILABLE", setting] if self._last_human_kind == setting else [setting, "CHOP_WASHED", "WASH_AVAILABLE"]
            priority = ["ADD_PREPARED"] + middle
        if self.config.human_can_supply_ingredients:
            # Preserve policy03's processing/setting alternation whenever work
            # has arrived. If no food can be processed, fetch a missing food
            # before spending the entire gap carrying table settings.
            processing = any(a["kind"] in ("ADD_PREPARED", "CHOP_WASHED", "WASH_AVAILABLE") for a in actions)
            if self._policy != "private_dinner_priority_03" or not processing:
                priority.insert(priority.index("TRANSPORT_UNCLAIMED_SETTING"), "SUPPLY_INGREDIENT")
            else:
                priority.append("SUPPLY_INGREDIENT")
        if self.config.serve_in_bowls:
            priority.append("SUPPLY_EMPTY_BOWL")
        ingredients = list(ingredients) + [k for k in self.config.ingredients if k not in ingredients]
        settings = list(self.config.table_settings)
        if self._policy == "private_dinner_priority_03":
            preferred = ["spoon_1", "plate_2", "bread_side", "napkin_1", "plate_1", "spoon_2", "napkin_2"]
            settings = [k for k in preferred if k in settings] + [k for k in settings if k not in preferred]
        order = ingredients + settings + list(self._bowl_ids)
        return dict(min(actions, key=lambda a: (priority.index(a["kind"]), order.index(a["object_id"]))))

    def _start_work(self, kind, key):
        station = "sink" if kind == "wash" else "chopping_board"
        _need(self.locations[key] == station and self._held[key] in (None, "human") and not self._busy_object(key), "Work item unavailable at its station")
        if kind == "chop" and self.config.chop_uses_tool_grasp:
            _need(self._chopping_tool_id is not None, "Bind chopping tool before v6 chopping")
        self._claims[key] = {"actor": "human", "kind": kind}
        if kind == "wash":
            self.washing_object, self.wash_elapsed_seconds = key, 0.0
        else:
            self.chopping_object, self.chop_elapsed_seconds = key, 0.0
        self._work_observation, self._ready_emitted = None, False
        self._change()
        self._emit(kind + "_started", actor="human", object_id=key,
                   duration_seconds=self.config.wash_seconds if kind == "wash" else self.config.chop_seconds,
                   visual="two_hand_sink_work_pose" if kind == "wash" else "left_food_right_knife_static_pose")

    def ack_chop_tool_grasp(self, native_evidence):
        """Confirm food release onto the board and actual ownership of the knife."""
        key = self.chopping_object
        _need(self.config.chop_uses_tool_grasp and key is not None and self._chopping_tool_id is not None,
              "No active tool-grasp chopping work")
        _need(not self._chop_tool_held and self._held[key] == "human", "Matching held food before tool-grasp transition required")
        self._native(key, native_evidence)
        _proof(native_evidence, {"actor": "human", "station": "chopping_board", "tool_native_object_id": self._chopping_tool_id},
               ("food_released", "food_supported", "at_station", "tool_grasp_verified", "human_holds_tool"))
        self._held[key], self._chop_tool_held = None, True
        self._work_observation = None
        self._change()
        self._emit("chop_tool_grasp_acknowledged", actor="human", object_id=key,
                   native_object_id=self._native_ids[key], tool_native_object_id=self._chopping_tool_id)

    def _start_stir(self, key):
        _need(self.stirring_object is None and not self._busy_actor("human") and key in self.added
              and self.locations[key] == "pot", "Released prepared ingredient required before per-add stirring")
        self.stirring_object, self.stir_elapsed_seconds = key, 0.0
        self.stirred_after_add.discard(key)
        self._stir_observation = None
        self._change()
        self._emit("stir_started", actor="human", object_id=key, pot_id=self.config.meal_container,
                   duration_seconds=self.config.stir_after_each_add_seconds, visual="right_hand_ladle_stir_pose")

    def observe_stir(self, native_evidence):
        """One fresh native packet for the short stir immediately after an add.

        ``ingredients_retained`` attests all currently added ingredients, not
        recipe ingredients that have yet to enter the pot. Native geometry and
        grasp measurements remain the adapter's responsibility.
        """
        key = self.stirring_object
        _need(key is not None, "No active per-add stir")
        self._native(key, native_evidence)
        _proof(native_evidence, {"pot_id": self.config.meal_container,
                               "pot_native_object_id": self._native_ids[self.config.meal_container]})
        self._stir_observation = deepcopy(native_evidence)

    def _per_add_stirs_complete(self):
        return (self.config.stir_after_each_add_seconds == 0 or
                self.stirring_object is None and all(k in self.stirred_after_add for k in self.config.ingredients))

    def _settle(self):
        self._validate_active_work()
        if (not self.meal_ready and not self.cooking and self._pot_complete() and self._per_add_stirs_complete()
                and self.locations[self.config.meal_container] == "pot"):
            self.cooking, self.cook_elapsed_seconds = True, 0.0
            self._change()
            fields = dict(duration_seconds=self.config.cook_seconds)
            if self.config.require_human_stir:
                fields.update(actor="human", visual="right_hand_ladle_stir_pose")
            self._emit("cooking_started", **fields)
        if not self._auto_human or self._busy_actor("human"):
            return
        choice = self.private_next_step()
        if choice["kind"] == "Wait":
            return
        key, destination = choice["object_id"], choice["destination"]
        self._last_choice = choice["kind"]
        if choice["kind"] == "PORTION_MEAL":
            self.start_portion(key)
        elif choice["kind"] in ("WASH_AVAILABLE", "CHOP_WASHED") and self.locations[key] == destination:
            self._start_work("wash" if choice["kind"] == "WASH_AVAILABLE" else "chop", key)
        else:
            self.start_transport("human", key, destination)

    def start_portion(self, object_id):
        _need(self.config.serve_in_bowls and object_id in self._bowl_ids and self.meal_ready
              and self.locations[self.config.meal_container] == "pot", "Cooked same pot and bound bowl required")
        _need(not self._busy_actor("human") and not self._busy_object(object_id) and self._held[object_id] is None
              and not any(owner == "human" for owner in self._held.values())
              and self.locations[object_id] == "serving_counter" and object_id not in self.filled_bowls,
              "Released empty bowl at the serving counter required")
        self._claims[object_id] = dict(actor="human", kind="portion")
        self.portioning_bowl, self.portion_elapsed_seconds = object_id, 0.0
        self._portion_observation, self._portion_ready_emitted = None, False
        self._change()
        self._emit("portion_started", actor="human", object_id=object_id, station="serving_counter",
                   duration_seconds=self.config.portion_seconds, visual="native_ladle_dip_lift_pour_return")

    def _portion_identity(self, native_evidence):
        _need(self.portioning_bowl is not None, "No active human portion work")
        self._native(self.portioning_bowl, native_evidence)
        _proof(native_evidence, dict(actor="human", station="serving_counter", pot_id=self.config.meal_container,
               pot_native_object_id=self._native_ids[self.config.meal_container], ladle_native_object_id=self._portion_ladle_id))

    def observe_portion(self, native_evidence):
        self._portion_identity(native_evidence)
        self._portion_observation = deepcopy(native_evidence)

    @property
    def portion_ready(self):
        if self.portioning_bowl is None or self.portion_elapsed_seconds + 1e-9 < self.config.portion_seconds:
            return None
        return dict(kind="portion", object_id=self.portioning_bowl, station="serving_counter",
                    elapsed_seconds=self.portion_elapsed_seconds, duration_seconds=self.config.portion_seconds)

    def finish_portion(self, native_evidence):
        _need(self.portion_ready is not None, "Qualified native portion duration not reached")
        self._portion_identity(native_evidence)
        _proof(native_evidence, {}, ("pot_on_stove", "ingredients_retained", "bowl_supported", "bowl_released", "at_station",
               "portion_motion_verified", "native_fill_observed", "ladle_released", "hands_free"))
        _need(all(type(native_evidence.get(k)) is int and native_evidence[k] >= 2 for k in ("native_dip_count", "native_pour_count")),
              "At least two actual geometric dips and pours required")
        key = self.portioning_bowl
        _need(self._held[key] is None and self._claims[key] == dict(actor="human", kind="portion"),
              "Portion bowl must remain released under the same exclusive work claim")
        self.filled_bowls.add(key); self._claims[key] = None
        self.portioning_bowl, self.portion_elapsed_seconds = None, 0.0
        self._portion_observation, self._portion_ready_emitted = None, False
        self._change()
        self._emit("portion_finished", actor="human", object_id=key, native_object_id=self._bowl_ids[key],
                   native_dip_count=native_evidence["native_dip_count"], native_pour_count=native_evidence["native_pour_count"])

    def _active_work(self):
        if self.washing_object is not None:
            return "wash", self.washing_object, "sink", self.wash_elapsed_seconds, self.config.wash_seconds
        if self.chopping_object is not None:
            return "chop", self.chopping_object, "chopping_board", self.chop_elapsed_seconds, self.config.chop_seconds
        return None

    def observe_work(self, native_evidence):
        work = self._active_work()
        _need(work is not None, "No active human work to observe")
        self._native(work[1], native_evidence)
        _proof(native_evidence, {"actor": "human", "station": work[2]})
        if work[0] == "chop" and self.config.chop_uses_tool_grasp:
            _proof(native_evidence, {"tool_native_object_id": self._chopping_tool_id})
        self._work_observation = deepcopy(native_evidence)

    def observe_cooking(self, native_evidence):
        """Report this tick's pot evidence and, when configured, actual stir evidence.

        The adapter owns hand/tool geometry checks. Missing or false stirring
        facts block qualified cooking time instead of implying work from a timer.
        """
        _need(self.cooking, "No active cooking process")
        _need(self._native_ids is not None, "Bind actual native IDs first")
        _proof(native_evidence, {"pot_id": self.config.meal_container,
                               "native_object_id": self._native_ids[self.config.meal_container]})
        self._cook_observation = deepcopy(native_evidence)

    @property
    def work_ready(self):
        work = self._active_work()
        if work is None or work[3] + 1e-9 < work[4]:
            return None
        return dict(kind=work[0], object_id=work[1], station=work[2], elapsed_seconds=work[3], duration_seconds=work[4])

    def finish_work(self, native_evidence):
        work = self._active_work()
        _need(self.work_ready is not None, "Observed work duration not reached")
        kind, key, station, _, _ = work
        self._native(key, native_evidence)
        tool_chop = kind == "chop" and self.config.chop_uses_tool_grasp
        if tool_chop:
            _proof(native_evidence, {"kind": kind, "actor": "human", "station": station,
                                   "tool_native_object_id": self._chopping_tool_id},
                   ("pose_valid", "work_motion_verified", "food_released", "food_supported", "at_station", "tool_released", "hands_free"))
            _need(self._held[key] is None and self._chop_tool_held, "Acknowledged food-to-knife transition required")
        else:
            _proof(native_evidence, {"kind": kind, "actor": "human", "station": station},
                   ("pose_valid", "work_motion_verified", "human_released", "supported", "at_station"))
            _need(self._held[key] == "human", "Human grasp evidence required for completed work")
        if kind == "wash":
            _proof(native_evidence, {}, ("native_clean_state",))
            self.washed.add(key)
            self.washing_object, self.wash_elapsed_seconds = None, 0.0
        else:
            self.chopped.add(key)
            self.chopping_object, self.chop_elapsed_seconds = None, 0.0
            self._chop_tool_held = False
        self._held[key], self._claims[key] = None, None
        self._work_observation, self._ready_emitted = None, False
        self._last_human_kind = "WASH_AVAILABLE" if kind == "wash" else "CHOP_WASHED"
        self._change()
        self._emit(kind + "_finished", actor="human", object_id=key)

    def _validate_active_work(self):
        work = self._active_work()
        if work and self.locations[work[1]] != work[2]:
            kind, key = work[:2]
            self._claims[key] = None
            self.washing_object = self.chopping_object = None
            self.wash_elapsed_seconds = self.chop_elapsed_seconds = 0.0
            self._work_observation, self._ready_emitted = None, False
            self._chop_tool_held = False
            self._change()
            self._emit(kind + "_cancelled", actor="human", object_id=key, reason="work_station_changed")
        key = self.stirring_object
        if key is not None and (key not in self.added or self.locations[key] != "pot"
                                or self.locations[self.config.meal_container] != "pot"):
            self.stirring_object, self.stir_elapsed_seconds = None, 0.0
            self._stir_observation = None
            self._change()
            self._emit("stir_cancelled", actor="human", object_id=key, pot_id=self.config.meal_container,
                       reason="added_ingredient_or_pot_membership_changed")
        if (self.cooking or self.meal_ready) and not self._pot_complete():
            self.cooking = self.meal_ready = self.meal_served = False
            self.cook_elapsed_seconds = 0.0
            self._cook_observation = None
            self.handoff_complete = False
            self._change()
            self._emit("cooking_cancelled", reason="prepared_ingredient_membership_changed")
        key = self.portioning_bowl
        if key is not None and (self.locations[key] != "serving_counter" or not self.meal_ready
                                or self.locations[self.config.meal_container] != "pot"):
            self._claims[key] = None
            self.portioning_bowl, self.portion_elapsed_seconds = None, 0.0
            self._portion_observation, self._portion_ready_emitted = None, False
            self._change(); self._emit("portion_cancelled", actor="human", object_id=key, reason="bowl_or_cooked_pot_station_changed")
        if self.config.serve_in_bowls:
            self.meal_served = self._bowls_complete()

    def tick(self, dt_seconds, evidence=None):
        dt = _seconds(dt_seconds, zero=True)
        self._settle()
        if evidence is not None:
            _need(isinstance(evidence, dict) and set(evidence) <= {"work", "cooking", "stir", "portion"}, "tick evidence uses work/cooking/stir/portion packets")
            if "work" in evidence:
                self.observe_work(evidence["work"])
            if "cooking" in evidence:
                self.observe_cooking(evidence["cooking"])
            if "stir" in evidence:
                self.observe_stir(evidence["stir"])
            if "portion" in evidence:
                self.observe_portion(evidence["portion"])
        if dt == 0:
            return
        self.time_seconds += dt
        self._change()
        if self.portioning_bowl is not None:
            e = self._portion_observation
            valid = (isinstance(e, dict) and self._held[self.portioning_bowl] is None and all(e.get(k) is True for k in ("pot_on_stove", "ingredients_retained", "bowl_supported",
                     "bowl_released", "human_at_station", "ladle_grasped", "portion_motion_valid", "same_id_verified")))
            if valid:
                self.portion_elapsed_seconds = min(self.config.portion_seconds, self.portion_elapsed_seconds + dt)
            else:
                if not(self.config.retain_qualified_work_for_release and self.portion_ready is not None):
                    self.portion_elapsed_seconds = 0.0; self._portion_ready_emitted = False
                self._emit("portion_blocked", actor="human", object_id=self.portioning_bowl, reason="fresh_native_portion_evidence_missing_or_invalid")
            self._portion_observation = None
            if self.portion_ready and not self._portion_ready_emitted:
                self._portion_ready_emitted = True; self._emit("portion_ready", actor="human", object_id=self.portioning_bowl)
        work = self._active_work()
        if work:
            e = self._work_observation
            if work[0] == "chop" and self.config.chop_uses_tool_grasp:
                valid = (isinstance(e, dict) and self._held[work[1]] is None and self._chop_tool_held
                         and all(e.get(k) is True for k in ("pose_valid", "at_station", "food_released", "food_supported",
                                                           "tool_grasp_verified", "human_holds_tool", "same_id_verified")))
            else:
                valid = (isinstance(e, dict) and self._held[work[1]] == "human"
                         and all(e.get(k) is True for k in ("pose_valid", "at_station", "human_holds", "same_id_verified")))
            if valid:
                if work[0] == "wash":
                    self.wash_elapsed_seconds = min(work[4], work[3] + dt)
                else:
                    self.chop_elapsed_seconds = min(work[4], work[3] + dt)
            elif not(self.config.retain_qualified_work_for_release and self.work_ready is not None):
                if work[0] == "wash":
                    self.wash_elapsed_seconds = 0.0
                else:
                    self.chop_elapsed_seconds = 0.0
                self._ready_emitted = False
                self._emit("work_blocked", kind=work[0], object_id=work[1], reason="fresh_native_work_pose_or_ownership_evidence_missing_or_invalid")
            self._work_observation = None
            if self.work_ready and not self._ready_emitted:
                self._ready_emitted = True
                self._emit(work[0] + "_ready", actor="human", object_id=work[1])
        if self.stirring_object is not None:
            e = self._stir_observation
            valid = (isinstance(e, dict) and all(e.get(k) is True for k in
                     ("on_stove", "ingredients_retained", *STIR_EVIDENCE_FIELDS)))
            if valid:
                self.stir_elapsed_seconds = min(self.config.stir_after_each_add_seconds, self.stir_elapsed_seconds + dt)
                if self.stir_elapsed_seconds + 1e-9 >= self.config.stir_after_each_add_seconds:
                    key = self.stirring_object
                    self.stirred_after_add.add(key)
                    self.stirring_object = None
                    self._change()
                    self._emit("stir_finished", actor="human", object_id=key, pot_id=self.config.meal_container,
                               elapsed_seconds=self.stir_elapsed_seconds)
            else:
                self.stir_elapsed_seconds = 0.0
                self._emit("stir_blocked", actor="human", object_id=self.stirring_object,
                           reason="fresh_native_pot_membership_or_human_stir_evidence_missing_or_invalid")
            self._stir_observation = None
        if self.cooking:
            e = self._cook_observation
            valid = (e and all(e.get(k) is True for k in ("on_stove", "ingredients_retained"))
                     and self._pot_complete())
            if self.config.require_human_stir:
                valid = valid and all(e.get(k) is True for k in STIR_EVIDENCE_FIELDS)
            if valid:
                self.cook_elapsed_seconds = min(self.config.cook_seconds, self.cook_elapsed_seconds + dt)
                if self.cook_elapsed_seconds + 1e-9 >= self.config.cook_seconds:
                    self.cooking, self.meal_ready = False, True
                    self._emit("meal_ready", object_id=self.config.meal_container, ingredients=list(self.config.ingredients))
            else:
                self.cook_elapsed_seconds = 0.0
                reason = ("fresh_native_pot_stove_contents_or_human_stir_evidence_missing_or_invalid"
                          if self.config.require_human_stir else
                          "fresh_native_pot_stove_or_contents_evidence_missing_or_invalid")
                self._emit("cooking_blocked", reason=reason)
            self._cook_observation = None

    def robot_tasks(self):
        """Runner-only current opportunities, not a masked model action menu."""
        if self._busy_actor("robot"):
            return []
        held = next((k for k, owner in self._held.items() if owner == "robot"), None)
        result = []
        for key in self.config.ingredients:
            if not self._busy_object(key) and key not in self.added and held in (None, key) and self._held[key] in (None, "robot"):
                if self.locations[key] == "fridge" or self._held[key] == "robot":
                    result.append(dict(verb="transport", actor="robot", object_id=key, destination="input_counter"))
        for key in self.config.table_settings:
            if not self._busy_object(key) and self.locations[key] not in (None, "dining_table") and held in (None, key) and self._held[key] in (None, "robot"):
                result.append(dict(verb="transport", actor="robot", object_id=key, destination="dining_table"))
        key = self.config.meal_container
        available_handoff = (not self.config.require_serving_handoff or self.handoff_complete
                             and self.locations[key] in ("serving_counter", "held_robot"))
        if not self.config.serve_in_bowls and self.meal_ready and not self.meal_served and available_handoff and not self._busy_object(key) and held in (None, key) and self._held[key] in (None, "robot"):
            result.append(dict(verb="transport", actor="robot", object_id=key, destination="dining_table"))
        for key in self._bowl_ids:
            if self._busy_object(key) or held not in (None, key) or self._held[key] not in (None, "robot"):
                continue
            if key not in self.filled_bowls and (self.locations[key] == "storage" or self._held[key] == "robot"):
                result.append(dict(verb="transport", actor="robot", object_id=key, destination="serving_counter"))
            elif key in self.filled_bowls and (self.locations[key] == "serving_counter" or self._held[key] == "robot"):
                result.append(dict(verb="transport", actor="robot", object_id=key, destination="dining_table"))
        if self.config.shared_postcook_tasks and self.cleanup_stage_ready():
            for key in self._cleanup_ids:
                if key not in self.cleanup_done and self.locations[key] is not None and not self._busy_object(key) and held in (None, key) and self._held[key] in (None, "robot"):
                    result.append(dict(verb="transport", actor="robot", object_id=key, destination=self._cleanup_destination))
        return result

    @property
    def semantic_complete(self):
        return (self._pot_complete() and self._per_add_stirs_complete() and self.meal_ready and self.meal_served
                and (not self.config.require_serving_handoff or self.handoff_complete) and self._cleanup_complete()
                and all(self.locations[k] == "dining_table" for k in self.config.table_settings)
                and (self._bowls_complete() and self.locations[self.config.meal_container] == "pot" if self.config.serve_in_bowls
                     else self.locations[self.config.meal_container] == "dining_table")
                and not self.pending_transports and self._active_work() is None
                and not any(self._claims.values()) and not any(self._held.values()) and not self._containers and not self._chop_tool_held)

    def _cleanup_complete(self):
        return (not self.config.require_postcook_cleanup or bool(self._cleanup_ids)
                and all(k in self.cleanup_done and self.locations[k] == self._cleanup_destination for k in CLEANUP_TOOLS))

    def _bowls_complete(self):
        return bool(self._bowl_ids and all(k in self.filled_bowls and self.locations[k] == "dining_table"
                    and self._held[k] is None and not self._busy_object(k) for k in SERVING_BOWLS))

    def observe_terminal(self, native_evidence):
        """Accept a current adapter audit; returns false for unmet native goals."""
        _need(isinstance(native_evidence, dict) and self._native_ids is not None, "Current native terminal audit required")
        e = deepcopy(native_evidence)
        targets = set((*self.config.table_settings, *(self._bowl_ids if self.config.serve_in_bowls else (self.config.meal_container,))))
        supports, unheld = e.get("dining_support", {}), e.get("dining_unheld", {})
        native_ids, closed, hands = e.get("native_object_ids"), e.get("containers_closed"), e.get("hands_free")
        exact_ingredients = lambda values: isinstance(values, (list, tuple)) and len(values) == len(set(values)) == len(self.config.ingredients) and set(values) == set(self.config.ingredients)
        valid = (e.get("observed") is True and isinstance(native_ids, dict)
                 and native_ids == self._native_ids and all(type(v) is int for v in native_ids.values())
                 and isinstance(supports, dict) and set(supports) == targets and all(v is True for v in supports.values())
                 and isinstance(unheld, dict) and set(unheld) == targets and all(v is True for v in unheld.values())
                 and exact_ingredients(e.get("washed_ids")) and exact_ingredients(e.get("added_ids"))
                 and isinstance(closed, dict) and set(closed) == {"fridge", "storage"} and all(v is True for v in closed.values())
                 and isinstance(hands, dict) and set(hands) == {"robot", "human"} and all(v is True for v in hands.values())
                 and all(e.get(k) is True for k in ("same_pot_id_verified", "native_jobs_empty", "container_claims_empty"))
                 and (self.config.serve_in_bowls or e.get("pot_carried_by_robot") is True))
        if self.config.serve_in_bowls:
            valid = (valid and bool(self._bowl_ids) and e.get("bowl_native_object_ids") == self._bowl_ids
                     and isinstance(e.get("filled_bowl_ids"), list) and len(e["filled_bowl_ids"]) == 2 and set(e["filled_bowl_ids"]) == set(SERVING_BOWLS)
                     and e.get("pot_on_stove_verified") is True and e.get("pot_native_object_id") == self._native_ids[self.config.meal_container])
        if self.config.require_serving_handoff:
            valid = (valid and e.get("serving_handoff_verified") is True
                     and e.get("serving_handoff_pot_native_id") == self._native_ids[self.config.meal_container])
        if self.config.require_postcook_cleanup:
            cleanup_support, cleanup_unheld = e.get("cleanup_support"), e.get("cleanup_unheld")
            valid = (valid and bool(self._cleanup_ids) and e.get("cleanup_native_object_ids") == self._cleanup_ids
                     and isinstance(cleanup_support, dict) and set(cleanup_support) == set(CLEANUP_TOOLS)
                     and all(v is True for v in cleanup_support.values())
                     and isinstance(cleanup_unheld, dict) and set(cleanup_unheld) == set(CLEANUP_TOOLS)
                     and all(v is True for v in cleanup_unheld.values()))
        self._terminal = {"revision": self._revision, "valid": bool(valid), "evidence": e}
        return self.success

    @property
    def success(self):
        return bool(self.semantic_complete and self._terminal and self._terminal["revision"] == self._revision and self._terminal["valid"])

    def observe_wait(self, dt_seconds, reason, native_evidence):
        dt = _seconds(dt_seconds)
        _proof(native_evidence, {"actor": "human"}, ("idle_observed",))
        self._emit("human_wait_observed", duration_seconds=dt, reason=str(reason))

    def snapshot(self):
        result = dict(runner_only=True, time_seconds=self.time_seconds, locations=dict(self.locations),
            washed=sorted(self.washed), chopped=sorted(self.chopped), added=sorted(self.added),
            washing_object=self.washing_object, wash_elapsed_seconds=self.wash_elapsed_seconds,
            chopping_object=self.chopping_object, chop_elapsed_seconds=self.chop_elapsed_seconds,
            cooking=self.cooking, cook_elapsed_seconds=self.cook_elapsed_seconds, meal_ready=self.meal_ready,
            meal_served=self.meal_served, pending_transports=[asdict(t) for t in self.pending_transports.values()],
            robot_tasks=self.robot_tasks(), work_ready=self.work_ready, semantic_complete=self.semantic_complete, success=self.success)
        if self.config.stir_after_each_add_seconds > 0:
            result.update(stirring_object=self.stirring_object, stir_elapsed_seconds=self.stir_elapsed_seconds,
                          stirred_after_add=sorted(self.stirred_after_add))
        if self.config.chop_uses_tool_grasp:
            result.update(chopping_tool_native_id=self._chopping_tool_id, chopping_tool_held=self._chop_tool_held)
        if self.config.require_serving_handoff:
            result.update(handoff_complete=self.handoff_complete)
        if self.config.require_postcook_cleanup:
            result.update(cleanup_done=sorted(self.cleanup_done), cleanup_native_object_ids=dict(self._cleanup_ids),
                          cleanup_destination=self._cleanup_destination)
        if self.config.serve_in_bowls:
            result.update(bowl_native_object_ids=dict(self._bowl_ids), filled_bowls=sorted(self.filled_bowls),
                          portioning_bowl=self.portioning_bowl, portion_elapsed_seconds=self.portion_elapsed_seconds, portion_ready=self.portion_ready)
        return result

    def private_audit_log(self):
        return dict(selected_private_policy=self._policy, events=deepcopy(self._events),
                    claims=deepcopy(self._claims), held_by=dict(self._held), terminal=deepcopy(self._terminal))
