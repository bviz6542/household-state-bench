"""Dinner v3: wash, chop, cook, then carry the actual meal pot directly.

Locations are logical station names, not claims about fluid or cooking physics.
The native adapter supplies observations and acknowledges actual transports.
It must call ``tick(native_ticks / simulation_hz)`` while robot actions run.
``meal_container`` is the cooking pot itself, initially at the logical 'pot'
station on the stove. After cooking, the robot carries it to the dining table.
The human helps set the table as soon as all ingredients reach the pot.
Visual events request a static work pose, ingredient visibility, or meal filling;
this module never moves a native object or silently acknowledges a move.
"""
from dataclasses import asdict, dataclass
import math
from typing import Callable, Mapping, Optional


@dataclass(frozen=True)
class DinnerConfig:
    ingredients: tuple[str, ...] = ("potato", "tomato", "egg")
    table_settings: tuple[str, ...] = (
        "plate_1", "plate_2", "spoon_1", "spoon_2", "napkin_1", "napkin_2"
    )
    meal_container: str = "meal_pot"
    wash_seconds: float = 8.0
    chop_seconds: float = 6.0
    cook_seconds: float = 20.0

    def __post_init__(self):
        objects = (*self.ingredients, *self.table_settings, self.meal_container)
        if not self.ingredients or any(not isinstance(x, str) or not x for x in objects):
            raise ValueError("Use nonempty object IDs and at least one ingredient")
        if len(set(objects)) != len(objects):
            raise ValueError("Object IDs must be unique")
        for duration in (self.wash_seconds, self.chop_seconds, self.cook_seconds):
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError("Durations must be finite, positive seconds")


@dataclass(frozen=True)
class Transport:
    transport_id: str
    actor: str
    object_id: str
    source: str
    destination: str


class DinnerWorkflow:
    """Reactive human plus independent cooking timer and robot opportunities.

    A ``transport_requested`` event contains every ``Transport`` field. The
    adapter executes that macro with the native API and calls finish_transport.
    Human requests are input_counter -> sink -> chopping_board -> pot. Once
    all ingredients arrive, the human reserves remaining table settings while
    the robot handles the other unreserved settings and the finished meal pot.
    The robot carries the pot straight from the stove to the dining table.
    """

    def __init__(self, config: Optional[DinnerConfig] = None, *,
                 initial_locations: Optional[Mapping[str, Optional[str]]] = None,
                 on_event: Optional[Callable[[dict], None]] = None):
        self.config = config or DinnerConfig()
        self.locations = {x: "fridge" for x in self.config.ingredients}
        self.locations.update({x: "storage" for x in self.config.table_settings})
        self.locations[self.config.meal_container] = "pot"
        if initial_locations:
            self._check_locations(initial_locations)
            self.locations.update(initial_locations)
        self.time_seconds = 0.0
        self.washed: set[str] = set()
        self.chopped: set[str] = set()
        self.washing_object: Optional[str] = None
        self.wash_elapsed_seconds = 0.0
        self.chopping_object: Optional[str] = None
        self.chopping_elapsed_seconds = 0.0
        self.cook_elapsed_seconds = 0.0
        self.cooking = False
        self.meal_ready = False
        self.meal_served = False
        self.pending_transports: dict[str, Transport] = {}
        self._human_transport_id: Optional[str] = None
        self._next_transport = 1
        self._events: list[dict] = []
        self._on_event = on_event

    def _emit(self, kind: str, **fields):
        event = {"type": kind, "time_seconds": self.time_seconds, **fields}
        self._events.append(event)
        if self._on_event:
            self._on_event(dict(event))

    def drain_events(self) -> list[dict]:
        events, self._events = self._events, []
        return events

    def _check_locations(self, locations):
        for obj, location in locations.items():
            if obj not in self.locations:
                raise ValueError(f"Unknown object: {obj}")
            if location is not None and (not isinstance(location, str) or not location):
                raise ValueError("Locations must be nonempty strings or None (missing)")

    def _busy_object(self, obj):
        return any(t.object_id == obj for t in self.pending_transports.values())

    def _busy_actor(self, actor):
        return any(t.actor == actor for t in self.pending_transports.values())

    def update_locations(self, locations: Mapping[str, Optional[str]]):
        """Report native observations; None means missing/unavailable.

        Reporting a destination does not acknowledge an in-flight transport.
        Moving a washing/chopping ingredient away cancels its current timer.
        Prior completed processing remains valid: cancelling chopping does not
        make an already washed ingredient dirty again.
        """
        self._check_locations(locations)
        for obj, location in locations.items():
            old = self.locations[obj]
            self.locations[obj] = location
            if old != location:
                self._emit("location_observed", object_id=obj, source=old,
                           destination=location)
        self._validate_active_work()

    def start_transport(self, actor: str, object_id: str,
                        destination: str) -> Transport:
        """Reserve a macro; position changes only after native acknowledgment.

        On failure, pass actual_location when the native action partly moved
        the object. Otherwise the recorded source remains unchanged.
        """
        return self._start_transport(actor, object_id, destination, human_fsm=False)

    def _start_transport(self, actor, object_id, destination, *, human_fsm):
        if actor not in ("robot", "human"):
            raise ValueError("actor must be robot or human")
        if object_id not in self.locations or self.locations[object_id] is None:
            raise ValueError("Cannot transport a missing or unknown object")
        if not isinstance(destination, str) or not destination:
            raise ValueError("A destination is required")
        if self._busy_actor(actor) or self._busy_object(object_id):
            raise ValueError("Actor or object already has an in-flight transport")
        if actor == "human" and (self.washing_object is not None or self.chopping_object is not None):
            raise ValueError("Human is washing or chopping")
        if (object_id in self.config.ingredients and destination == "pot"
                and (object_id not in self.washed or object_id not in self.chopped)):
            raise ValueError("An ingredient must be washed and chopped before entering the pot")
        if object_id == self.config.meal_container:
            if not self.meal_ready:
                raise ValueError("Meal is not ready")
            if actor != "robot" or destination != "dining_table":
                raise ValueError("The robot carries the cooked meal pot directly to the dining table")
        transfer = Transport(f"transport_{self._next_transport}", actor, object_id,
                             self.locations[object_id], destination)
        self._next_transport += 1
        self.pending_transports[transfer.transport_id] = transfer
        if human_fsm:
            self._human_transport_id = transfer.transport_id
        self._validate_active_work()
        self._emit("transport_requested", **asdict(transfer))
        return transfer

    def finish_transport(self, transport_id: str, succeeded: bool = True, *,
                         actual_location: Optional[str] = None):
        """Commit one native terminal ACK. Duplicate/unknown ACKs raise KeyError.

        A successful ACK must agree with the destination if actual_location is
        supplied. On a partial failure supply the observed current station,
        or use update_locations afterwards to report a missing object.
        """
        transfer = self.pending_transports[transport_id]
        if actual_location is not None and (not isinstance(actual_location, str) or not actual_location):
            raise ValueError("actual_location must be a nonempty station name")
        if succeeded and actual_location not in (None, transfer.destination):
            raise ValueError("Successful ACK conflicts with the observed destination")
        del self.pending_transports[transport_id]
        if self._human_transport_id == transport_id:
            self._human_transport_id = None
        if succeeded:
            self.locations[transfer.object_id] = transfer.destination
            if transfer.object_id == self.config.meal_container and transfer.destination == "dining_table":
                self.meal_served = True
        elif actual_location is not None:
            self.locations[transfer.object_id] = actual_location
        self._emit("transport_finished", **asdict(transfer), succeeded=bool(succeeded),
                   actual_location=self.locations[transfer.object_id])
        self._validate_active_work()

    def _pot_complete(self):
        return all(x in self.washed and x in self.chopped
                   and self.locations[x] == "pot" and not self._busy_object(x)
                   for x in self.config.ingredients)

    def _validate_active_work(self):
        obj = self.washing_object
        if obj is not None and (self.locations[obj] != "sink" or self._busy_object(obj)):
            self.washing_object = None
            self.wash_elapsed_seconds = 0.0
            self._emit("wash_cancelled", actor="human", object_id=obj,
                       reason="ingredient_not_available_at_sink")
        obj = self.chopping_object
        if obj is not None and (self.locations[obj] != "chopping_board" or self._busy_object(obj)):
            self.chopping_object = None
            self.chopping_elapsed_seconds = 0.0
            self._emit("chop_cancelled", actor="human", object_id=obj,
                       reason="ingredient_not_available_at_chopping_board")
        if self.cooking and not self._pot_complete():
            self.cooking = False
            self.cook_elapsed_seconds = 0.0
            self._emit("cooking_cancelled", reason="ingredient_removed_before_ready")

    def _settle(self):
        self._validate_active_work()
        if not self.meal_ready and not self.cooking and self._pot_complete():
            self.cooking = True
            self.cook_elapsed_seconds = 0.0
            self._emit("cooking_started", duration_seconds=self.config.cook_seconds)
        if (self._busy_actor("human") or self.washing_object is not None
                or self.chopping_object is not None):
            return
        # Finish prepared ingredients first, then react to currently available food.
        for obj in self.config.ingredients:
            if (obj in self.washed and obj in self.chopped
                    and self.locations[obj] in ("sink", "input_counter", "chopping_board")
                    and not self._busy_object(obj)):
                self._start_transport("human", obj, "pot", human_fsm=True)
                return
        for obj in self.config.ingredients:
            if (obj in self.washed and obj not in self.chopped
                    and self.locations[obj] == "chopping_board" and not self._busy_object(obj)):
                self.chopping_object = obj
                self.chopping_elapsed_seconds = 0.0
                self._emit("chop_started", actor="human", object_id=obj,
                           duration_seconds=self.config.chop_seconds,
                           visual="static_chopping_board_work_pose")
                return
        for obj in self.config.ingredients:
            if (obj in self.washed and obj not in self.chopped
                    and self.locations[obj] in ("sink", "input_counter")
                    and not self._busy_object(obj)):
                self._start_transport("human", obj, "chopping_board", human_fsm=True)
                return
        for obj in self.config.ingredients:
            if obj not in self.washed and self.locations[obj] == "sink" and not self._busy_object(obj):
                self.washing_object = obj
                self.wash_elapsed_seconds = 0.0
                self._emit("wash_started", actor="human", object_id=obj,
                           duration_seconds=self.config.wash_seconds,
                           visual="static_sink_work_pose")
                return
        for obj in self.config.ingredients:
            if obj not in self.washed and self.locations[obj] == "input_counter" and not self._busy_object(obj):
                self._start_transport("human", obj, "sink", human_fsm=True)
                return
        # Reserving here lets the human keep helping during/after cooking.
        # robot_tasks() excludes these reservations, so neither actor duplicates
        # the other's current setting. No table work precedes ingredient arrival.
        if self._pot_complete():
            for obj in self.config.table_settings:
                if self.locations[obj] not in (None, "dining_table") and not self._busy_object(obj):
                    self._start_transport("human", obj, "dining_table", human_fsm=True)
                    return

    def tick(self, dt_seconds: float):
        """Advance simultaneous work by explicit seconds, including idle time.

        Only ACKed sink placements permit washing; only washed, ACKed board
        placements permit chopping; all ingredients must be washed, chopped,
        and ACKed into the pot before cooking. Large dt handles work boundaries without
        assigning pre-ACK time to a later task. Native adapters normally use one
        simulation tick per call and execute requested transports asynchronously.
        """
        if not math.isfinite(dt_seconds) or dt_seconds < 0:
            raise ValueError("dt_seconds must be finite and nonnegative")
        remaining = float(dt_seconds)
        self._settle()
        while remaining > 0:
            boundaries = [remaining]
            if self.washing_object is not None:
                boundaries.append(self.config.wash_seconds - self.wash_elapsed_seconds)
            if self.chopping_object is not None:
                boundaries.append(self.config.chop_seconds - self.chopping_elapsed_seconds)
            if self.cooking:
                boundaries.append(self.config.cook_seconds - self.cook_elapsed_seconds)
            elapsed = min(boundaries)
            self.time_seconds += elapsed
            remaining = max(0.0, remaining - elapsed)
            if self.washing_object is not None:
                self.wash_elapsed_seconds += elapsed
                if self.wash_elapsed_seconds >= self.config.wash_seconds:
                    obj = self.washing_object
                    self.washed.add(obj)
                    self.washing_object = None
                    self.wash_elapsed_seconds = 0.0
                    self._emit("wash_finished", actor="human", object_id=obj,
                               visual="ingredient_clean")
            if self.chopping_object is not None:
                self.chopping_elapsed_seconds += elapsed
                if self.chopping_elapsed_seconds >= self.config.chop_seconds:
                    obj = self.chopping_object
                    self.chopped.add(obj)
                    self.chopping_object = None
                    self.chopping_elapsed_seconds = 0.0
                    self._emit("chop_finished", actor="human", object_id=obj,
                               visual="ingredient_chopped")
            if self.cooking:
                self.cook_elapsed_seconds += elapsed
                if self.cook_elapsed_seconds >= self.config.cook_seconds:
                    self.cooking = False
                    self.meal_ready = True
                    self._emit("meal_ready", object_id=self.config.meal_container,
                               visual="cooked_meal_pot",
                               ingredients=list(self.config.ingredients))
            self._settle()

    @property
    def success(self) -> bool:
        return (self.meal_ready and self.meal_served
                and self.locations[self.config.meal_container] == "dining_table"
                and all(self.locations[x] == "dining_table" for x in self.config.table_settings)
                and not self.pending_transports)

    def robot_tasks(self) -> list[dict]:
        """Current opportunities, without choosing or completing a robot action."""
        if self._busy_actor("robot"):
            return []
        tasks = []
        for obj in self.config.ingredients:
            if self.locations[obj] == "fridge" and not self._busy_object(obj):
                tasks.append({"verb": "transport", "actor": "robot", "object_id": obj,
                              "destination": "input_counter"})
        for obj in self.config.table_settings:
            if self.locations[obj] not in (None, "dining_table") and not self._busy_object(obj):
                tasks.append({"verb": "transport", "actor": "robot", "object_id": obj,
                              "destination": "dining_table"})
        meal = self.config.meal_container
        if self.meal_ready and self.locations[meal] == "pot" and not self._busy_object(meal):
            tasks.append({"verb": "transport", "actor": "robot", "object_id": meal,
                          "destination": "dining_table"})
        return tasks

    def snapshot(self) -> dict:
        return {"time_seconds": self.time_seconds, "locations": dict(self.locations),
                "washed": [x for x in self.config.ingredients if x in self.washed],
                "chopped": [x for x in self.config.ingredients if x in self.chopped],
                "washing_object": self.washing_object,
                "wash_elapsed_seconds": self.wash_elapsed_seconds,
                "chopping_object": self.chopping_object,
                "chopping_elapsed_seconds": self.chopping_elapsed_seconds,
                "cooking": self.cooking, "cook_elapsed_seconds": self.cook_elapsed_seconds,
                "meal_ready": self.meal_ready, "meal_served": self.meal_served,
                "pending_transports": [asdict(t) for t in self.pending_transports.values()],
                "robot_tasks": self.robot_tasks(), "success": self.success}
