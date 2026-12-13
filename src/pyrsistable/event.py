"""The events of a timeline, and how they are stored. See events for Timelined, the objects they belong to.

An event is not stored as other objects are, with a table for its class and a column for each field. Every event of
every class goes into one table of events in each store, as rows: a first row for the event itself, then one for each
value it sets or removes. A database can then work out a state from them, by keeping the last row of each value.

Each row names the timeline its event belongs to, by three things (see Timeline): the class of the object, e.g.
"Calendar", the object's name, e.g. "XLON", and the state, e.g. "CalendarState". Nothing else is stored of a timeline or
of its object: they are known only by their events. A store may keep the events of each class apart, so that reading
those of one class does not touch the rest.
"""

import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, fields
from functools import reduce
from typing import Any, ClassVar, NamedTuple, Self

from pydantic_core import to_json

from .persistable import Persistable, _check_id_type
from .type_registry import TypeRegistry
from .typed_cache import type_adapter

# A state (or part of one) in JSON form, so every key is a string
type Json = dict[str, Any]
# The keys leading to a value inside a state, e.g. ("holidays", "2022-09-19")
type Path = tuple[str, ...]
# One thing an event does to a state: "set" or "remove", the path it does it at, and the value it sets
type Effect = tuple[str, Path, Any]

# The columns of a store's table of events. A row is a dict of these
COLUMNS = (
    "event_id",
    "timeline_type",
    "timeline_name",
    "state_type",
    "number",
    "row",
    "kind",
    "action",
    "path",
    "parent",
    "value",
    "target",
    "provisional",
    "fields",
    "_effective_time",
    "_entry_time",
    "_host",
    "_user",
)


def path_key(path: Path) -> str:
    """A path as a row holds it: each step followed by "/", so ("legs", "1") is "legs/1/". One path is then at or
    beneath another exactly when its key starts with the other's."""
    return "".join(step.replace("~", "~0").replace("/", "~1") + "/" for step in path)


def key_path(key: str) -> Path:
    return tuple(
        step.replace("~1", "/").replace("~0", "~") for step in key.split("/")[:-1]
    )


def _leaves(state: Any, at: Path = ()) -> Iterator[tuple[Path, Any]]:
    # The path and value of everything in a state that is not itself a (non-empty) dict
    if isinstance(state, dict) and state:
        for name, value in state.items():
            yield from _leaves(value, (*at, name))
    elif at:
        yield at, state


def _without(state: Json, path: Path) -> Json:
    # The state with the value at `path` removed. If there is nothing at `path`, the state is returned unchanged
    name, *rest = path
    if not rest:
        return {k: v for k, v in state.items() if k != name}
    held = state.get(name)
    return (
        {**state, name: _without(held, tuple(rest))}
        if isinstance(held, dict)
        else state
    )


def _with(state: Json, path: Path, value: Any) -> Json:
    # The state with `value` at `path`, in place of whatever was there. Anything on the way that is not a dict is
    # replaced by one
    name, *rest = path
    if not rest:
        return {**state, name: value}
    held = state.get(name)
    return {
        **state,
        name: _with(held if isinstance(held, dict) else {}, tuple(rest), value),
    }


def _holds(state: Any, path: Path) -> bool:
    # Whether the state has a value at `path`
    return not path or (
        isinstance(state, dict)
        and path[0] in state
        and _holds(state[path[0]], path[1:])
    )


class Timeline(NamedTuple):
    """Identifies one state of one object, e.g. the PositionState of a particular deal. Every event names one.

    It is not stored. A timeline is known only by its events, each row of which holds these three as timeline_type,
    timeline_name and state_type.
    """

    type: str
    """The registered name of the object's class, e.g. Deal"""
    name: str
    """The object's name"""
    state: str
    """The name of the state's TypedDict"""


# The timeline of an event which has not been written yet
_NO_TIMELINE = Timeline("", "", "")


@dataclass(frozen=True, kw_only=True)
class Event(Persistable):
    """Base class of the events in a timeline. Events are written by the methods of StoredTimeline, not directly:
    those the library has by create, amend and so on, and one of a class of your own by add.

    It is a kind of Persistable of its own, beside Identifiable and Unique. Like a Unique, an event is identified by
    everything it holds. Unlike either, it is stored as rows in its store's table of events (see this module).

    A subclass says what it does to the state in one or both of two ways:

    - effects: the values it sets and removes. These are stored as rows, and folded by the database
    - apply: a step in Python, for what cannot be said as values set and removed because it depends on the state
      before it, e.g. "increase the quantity by a tenth". The state up to such an event is read from the store, and
      the step is then run in Python

    An event holds no time of its own. Like any stored object it has an effective time and an entry time, which you
    can read from its object_effective_time and object_entry_time.
    """

    timeline: Timeline = _NO_TIMELINE
    number: int = 0
    """Its position in the timeline: one more than the highest number the writer could see, in any store of the
    union.

    You give neither this nor the timeline when you make an event of your own. Both are worked out when the event
    is written, and until then the number is 0."""
    provisional: bool = False
    """Only matters in a UnionStore. Normally our event wins over events in the stores behind ours. A provisional
    event instead gives way: it is ignored once a store behind gets an event that we had not seen and that changes
    any of the same values."""
    seen: tuple[str, ...] = ()
    """Only set in a UnionStore: for each store behind ours, the object_id of the last event the writer saw there.
    This is how we tell which of their events were written without our writer knowing about them."""

    # The fields which are not stored with the event's first row, as its other rows say what they hold
    _IN_ROWS: ClassVar[tuple[str, ...]] = ()
    # What the event's first row is marked as, which tells the database what to do with the event
    _ACTION: ClassVar[str] = "event"
    # The user and the host which wrote it, of an event read from a store
    _written_by: ClassVar[tuple[str, str]] = ("", "")

    def __init_subclass__(cls, **kwargs: Any):
        super().__init_subclass__(**kwargs)
        _check_id_type(cls)

    @classmethod
    def id_type(cls) -> type[Self]:
        return cls

    @property
    def timeline_type(self) -> str:
        """The registered name of the class of object its timeline belongs to, e.g. "Calendar". A store may keep the
        events of each apart"""
        return self.timeline.type

    def effects(self) -> Iterable[Effect]:
        """The values this event sets and removes, in order. A value set replaces whatever is at its path, and
        removing the empty path removes the whole state.

        The default is none, which suits events that do not touch the state (Deleted, Cancelled).
        """
        return ()

    def apply(self, state: Json) -> Json:
        """Returns the state after this event, given the state once its effects have been made.

        Override this only for what effects cannot say. An event that overrides it is run in Python each time the
        state is worked out.
        """
        return state

    def affects(self) -> Iterable[Path]:
        """The paths of the values this event sets or removes. The empty path means the whole state."""
        return (path for _, path, _ in self.effects())

    def overlaps(self, other: "Event") -> bool:
        """Whether the two events touch any of the same values.

        They do if a path of one equals, or leads into, a path of the other: ("holidays",) overlaps
        ("holidays", "2022-09-19").
        """
        return any(
            p[:n] == q[:n]
            for p in self.affects()
            for q in other.affects()
            for n in (min(len(p), len(q)),)
        )

    def _target(self) -> str | None:
        """The object_id of the event this one withdraws, if it does"""
        return None

    def _rows(self) -> list[dict[str, Any]]:
        """The event as its rows in a table of events, without the times and the writer, which the store adds"""
        if not self.number:
            raise ValueError(
                f"{type(self).__name__} is not in a timeline: write it with StoredTimeline.add"
            )
        replayed = type(self).apply is not Event.apply
        own = {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if f.name not in ("timeline", *self._IN_ROWS)
        }
        common = {
            "event_id": str(self.object_id),
            "timeline_type": self.timeline.type,
            "timeline_name": self.timeline.name,
            "state_type": self.timeline.state,
            "number": self.number,
            "kind": TypeRegistry[Persistable]().registered_name(type(self)),
            "provisional": self.provisional,
        }
        rows = [
            {
                "action": "replay" if replayed else self._ACTION,
                "target": self._target(),
                "fields": to_json(own).decode(),
            }
        ]
        for action, path, value in self.effects():
            rows.append(
                {
                    "action": action,
                    "path": path_key(path),
                    # The dict which held what is removed: see fold
                    "parent": path_key(path[:-1])
                    if action == "remove" and path
                    else None,
                    "value": to_json(value).decode() if action == "set" else None,
                }
            )
        return [
            {**dict.fromkeys(COLUMNS), **common, "row": i, **row}
            for i, row in enumerate(rows)
        ]

    @staticmethod
    def _from_rows(timeline: Timeline, rows: Sequence[Mapping[str, Any]]) -> "Event":
        """The event which a store holds as rows: those of one event, in order"""
        first = rows[0]
        cls = TypeRegistry[Persistable]().get_type(first["kind"])
        given: dict[str, Any] = {"timeline": timeline, **json.loads(first["fields"])}
        if "state" in getattr(cls, "_IN_ROWS", ()):
            given["state"] = reduce(
                lambda state, row: _with(
                    state, key_path(row["path"]), json.loads(row["value"])
                ),
                (row for row in rows[1:] if row["action"] == "set"),
                {},
            )
        event = type_adapter(cls).validate_python(given)
        event._set_object_entry_time(first["_entry_time"])
        event._set_object_effective_time(first["_effective_time"])
        # Who wrote it, which a viewer shows
        object.__setattr__(event, "_written_by", (first["_user"], first["_host"]))
        return event


@dataclass(frozen=True, kw_only=True)
class Created(Event):
    """Sets the whole state, replacing whatever was there before."""

    state: Json
    """The state, in JSON form"""

    _IN_ROWS = ("state",)

    def effects(self) -> Iterable[Effect]:
        yield "remove", (), None
        yield from (("set", path, value) for path, value in _leaves(self.state))


@dataclass(frozen=True, kw_only=True)
class Amended(Event):
    """Changes part of the state."""

    state: Json
    """Only the keys being changed, in JSON form"""
    overlay: bool = True
    """If True, nested dicts are merged into the existing ones. An empty dict then changes nothing, so it is left
    out of the event. If False, each top-level key given replaces the existing value outright."""

    _IN_ROWS = ("state",)

    def effects(self) -> Iterable[Effect]:
        for name, value in self.state.items():
            if not self.overlay:
                yield "remove", (name,), None
            yield from (("set", path, v) for path, v in _leaves({name: value}))


@dataclass(frozen=True, kw_only=True)
class Removed(Event):
    """Removes values from the state."""

    paths: tuple[tuple[str, ...], ...]
    """The path to each value removed. Keys are in their JSON form, e.g. a date is "2022-09-19"."""

    def effects(self) -> Iterable[Effect]:
        return (("remove", path, None) for path in self.paths)


@dataclass(frozen=True, kw_only=True)
class Deleted(Event):
    """Undoes another event, as if it had never been written. A Deleted event can itself be deleted."""

    deletes: str
    """The object_id of the event being deleted.

    Held as text rather than a Reference because the event may live in a store behind ours.
    """

    _ACTION = "withdraw"

    def _target(self) -> str | None:
        return self.deletes


@dataclass(frozen=True, kw_only=True)
class Cancelled(Event):
    """Marks the timeline as cancelled. The state is left as it was."""

    _ACTION = "cancel"


CORE = (Created, Amended, Removed, Deleted, Cancelled)
for _typ in CORE:
    TypeRegistry().register(f"Event{_typ.__name__}", _typ)


def applied(state: Json, event: Event) -> Json:
    """The state after an event, given the state before it: its effects, then its own step"""
    for action, path, value in event.effects():
        if action == "set":
            state = _with(state, path, value)
        else:
            state = _without(state, path) if path else {}
    return event.apply(state)
