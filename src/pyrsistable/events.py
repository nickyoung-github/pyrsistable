"""Event-sourced objects: objects whose state is built up from a history of events. Start at Timelined.

The events themselves, and how they are stored, are in event. A state is worked out from them by the stores: see
fold."""

import datetime as dt
import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, make_dataclass, replace
from functools import cache, partial, reduce
from itertools import batched, chain, groupby
from types import get_original_bases
from typing import (
    Annotated,
    Any,
    Self,
    cast,
    get_args,
    get_origin,
    is_typeddict,
    overload,
)
from uuid import UUID

from pydantic import BeforeValidator, ConfigDict
from pydantic_core import to_json

from . import fold
from .event import (
    COLUMNS,
    Amended,
    Cancelled,
    Created,
    Deleted,
    Event,
    Json,
    Removed,
    Timeline,
    _holds,
    applied,
)
from .persistable import Referent
from .persistable_id import PersistableId
from .persistable_store import PersistableStore
from .persistable_store_base import PersistableStoreBase
from .type_registry import TypeRegistry
from .typed_cache import type_adapter
from .union_store import UnionStore

__all__ = (
    "Amended",
    "Cancelled",
    "Created",
    "Deleted",
    "Event",
    "Removed",
    "StoredTimeline",
    "Timeline",
    "Timelined",
)


def _given(value: Any) -> Any:
    """Removes every None from a state, at any depth.

    A key that is None is not stored, so setting a key to None is the same as leaving it out.
    """
    if isinstance(value, Mapping):
        return {k: _given(v) for k, v in value.items() if v is not None}
    if isinstance(value, list | tuple):
        return [_given(v) for v in value]
    return value


@cache
def _checked(of: Any) -> Any:
    # A class holding one state of the TypedDict `of`, to check states with. A TypedDict cannot be told to reject
    # keys it does not declare, but a class holding one can
    return make_dataclass(
        of.__name__,
        [("value", Annotated[of, BeforeValidator(_given)])],
        frozen=True,
        namespace={"__pydantic_config__": ConfigDict(extra="forbid")},
    )


def _id(event: Event) -> str:
    return str(event.object_id)


def _state(events: Iterable[Event]) -> Json:
    """The state you get by applying the events in order, starting from an empty state"""
    return reduce(applied, events, {})


def _without_empty_dicts(state: Json) -> Json:
    """The state without its empty dicts, at any depth, including those left empty by removing the ones they held.

    Merging an empty dict into a state changes nothing, so an amendment that is merged does not hold any.
    """
    kept = {
        key: _without_empty_dicts(value) if isinstance(value, dict) else value
        for key, value in state.items()
    }
    return {key: value for key, value in kept.items() if value != {}}


def _deleted(layers: list[list[Event]]) -> set[str]:
    """The object_ids of the events that have been deleted.

    Works from the newest event back. A Deleted event is always newer than the event it deletes, so by the time we
    reach one we already know whether it has itself been deleted, in which case it deletes nothing.
    """
    deleted: set[str] = set()
    for event in sorted(chain.from_iterable(layers), key=lambda e: -e.number):
        if isinstance(event, Deleted) and _id(event) not in deleted:
            deleted.add(event.deletes)
    return deleted


def _as_of(
    layers: list[list[Event]], effective_time: dt.datetime, entry_time: dt.datetime
) -> list[list[Event]]:
    """The events of each store as of the two times: without those that take effect after effective_time or were
    written after entry_time. As in the stores, datetime.max means no limit."""

    def by(time: dt.datetime | None, limit: dt.datetime) -> bool:
        return limit == dt.datetime.max or (time is not None and time <= limit)

    return [
        [
            e
            for e in layer
            if by(e.object_effective_time, effective_time)
            and by(e.object_entry_time, entry_time)
        ]
        for layer in layers
    ]


def _unseen(event: Event, behind: list[list[Event]]) -> Iterator[Event]:
    """The events in the stores behind that the writer of `event` had not seen: those after the last one it saw"""
    for layer in behind:
        last = max((e.number for e in layer if _id(e) in event.seen), default=0)
        yield from (e for e in layer if e.number > last)


def _active(
    layers: list[list[Event]], known: list[list[Event]] | None = None
) -> list[Event]:
    """The events that count towards the state, in the order they are applied.

    `layers` holds the events of each store, back store first. Each store's events are applied after those of the
    stores behind it, so ours win. Left out are deleted events, the Deleted events themselves, and provisional
    events that have given way (see Event.provisional).

    known: every event of each store, if `layers` holds only those as of a time. We need them all to work out what
    the writer of a provisional event had seen, because the last event it saw may not be among those in `layers`.
    """
    known = layers if known is None else known
    deleted = _deleted(layers)
    active: list[Event] = []
    for i, layer in enumerate(layers):
        behind = set(map(_id, active))
        active += (
            e
            for e in layer
            if _id(e) not in deleted
            and not isinstance(e, Deleted)
            and not (
                e.provisional
                and any(
                    _id(o) in behind and e.overlaps(o) for o in _unseen(e, known[:i])
                )
            )
        )
    return active


def _layers(store: PersistableStore) -> Iterator[PersistableStoreBase]:
    # The individual stores of a store, front first: a UnionStore's layers (flattened), or just the store itself
    if isinstance(store, UnionStore):
        for layer in store.layers:
            yield from _layers(layer)
    else:
        yield cast(PersistableStoreBase, store)


def _together(timelines: Iterable[Timeline]) -> Iterator[fold.Timelines]:
    """The timelines, as those which one statement reads: of one class of object and one state, by the names of
    their objects, and only so many, as a database takes only so many values"""
    names: dict[tuple[str, str], list[str]] = {}
    for timeline in timelines:
        names.setdefault((timeline.type, timeline.state), []).append(timeline.name)
    for of, named in names.items():
        yield from ((*of, some) for some in batched(named, 10_000))


def _read(
    store: PersistableStore, timelines: Iterable[Timeline]
) -> dict[Timeline, list[list[Event]]]:
    """The events of each of the timelines, read together. For each, they are those of each store, back store first,
    each store's in the order written"""
    layers = list(reversed(list(_layers(store))))
    events: dict[Timeline, list[list[Event]]] = {
        timeline: [[] for _ in layers] for timeline in timelines
    }
    for some in _together(events):
        timeline_type, state_type, _ = some
        for at, layer in enumerate(layers):
            rows: Iterator[dict[str, Any]] = (
                dict(zip(COLUMNS, row, strict=True))
                for row in layer._events(
                    lambda table, some=some: fold.every(table, some), timeline_type
                )
            )
            for (name, _), of_event in groupby(
                rows, key=lambda row: (row["timeline_name"], row["event_id"])
            ):
                timeline = Timeline(timeline_type, name, state_type)
                events[timeline][at].append(Event._from_rows(timeline, list(of_event)))
    return events


def _folded(
    store: PersistableStore,
    timelines: Iterable[Timeline],
    effective_time: dt.datetime = dt.datetime.max,
    entry_time: dt.datetime = dt.datetime.max,
) -> dict[Timeline, tuple[Json, bool]]:
    """The state of each of the timelines as of the times, and whether it is cancelled.

    Each store of a union works out the state its own events make, and those are put together here. Only three kinds
    of event are read into Python: those that delete another or cancel their timeline (which decide what counts),
    those with a step of their own (see Event.apply), and all of a timeline that has a provisional event, which is
    then worked out here as it always was.
    """
    layers = list(reversed(list(_layers(store))))
    times = effective_time, entry_time
    found: dict[Timeline, tuple[Json, bool]] = {}
    # The events of the timelines that have events with a step of their own, by object_id, read when first needed
    replayed: dict[Timeline, dict[str, Event]] = {}

    for some in _together(timelines):
        timeline_type, state_type, names = some

        def replay(
            name: str,
            state: Json,
            event_id: str,
            timeline_type: str = timeline_type,
            state_type: str = state_type,
        ) -> Json:
            timeline = Timeline(timeline_type, name, state_type)
            if timeline not in replayed:
                read = _read(store, [timeline])[timeline]
                replayed[timeline] = {_id(e): e for e in chain.from_iterable(read)}
            return replayed[timeline][event_id].apply(state)

        heads = [
            head
            for layer in layers
            for head in layer._events(
                lambda table, some=some: fold.heads(table, some, *times), timeline_type
            )
        ]
        provisional = {name for name, *_, given in heads if given}
        if provisional:
            for timeline, known in _read(
                store,
                [Timeline(timeline_type, name, state_type) for name in provisional],
            ).items():
                active = _active(_as_of(known, *times), known)
                cancelled = any(isinstance(e, Cancelled) for e in active)
                found[timeline] = _state(active), cancelled

        # As _deleted has it, of the events which delete another alone
        withdrawn: set[str] = set()
        for _, event_id, _, action, target, _ in sorted(
            heads, key=lambda head: -head[2]
        ):
            if action == "withdraw" and event_id not in withdrawn:
                withdrawn.add(target)
        cancelled_ = {
            name
            for name, event_id, _, action, *_ in heads
            if action == "cancel" and event_id not in withdrawn
        }
        if plain := [name for name in names if name not in provisional]:
            gone = sorted(withdrawn)
            rest: fold.Timelines = (timeline_type, state_type, plain)
            states = fold.states(
                [
                    layer._events(
                        lambda table, rest=rest, gone=gone: fold.fold(
                            table, rest, gone, *times
                        ),
                        timeline_type,
                    )
                    for layer in layers
                ],
                replay,
            )
            for name in plain:
                found[Timeline(timeline_type, name, state_type)] = (
                    states.get(name, {}),
                    name in cancelled_,
                )
    return found


def _named(
    store: PersistableStore,
    typ: "type[Timelined]",
    names: Sequence[str] | None = None,
    effective_time: dt.datetime = dt.datetime.max,
    entry_time: dt.datetime = dt.datetime.max,
) -> dict[str, tuple[dt.datetime, dt.datetime, str, str]]:
    """The objects of a class which have an event as of the times, by name: each with the entry time and the
    effective time of the event last written of it, and the user and the host which wrote that. An object is not
    stored, so this is how it is known to be.

    names: those of the objects wanted, or None for every object of the class
    """
    timeline_type = TypeRegistry().registered_name(typ)
    found: dict[str, tuple[dt.datetime, dt.datetime, str, str]] = {}
    for layer in _layers(store):
        for name, *written in layer._events(
            lambda table: fold.latest(
                table, timeline_type, names, effective_time, entry_time
            ),
            timeline_type,
        ):
            if name not in found or written[0] > found[name][0]:
                found[name] = cast(Any, tuple(written))
    return found


def _text(key: Any) -> str:
    # A key as it appears in JSON, e.g. date(2022, 9, 19) -> "2022-09-19"
    return next(iter(json.loads(to_json({key: None}))))


@dataclass(frozen=True)
class StoredTimeline[T: Mapping[str, Any]]:
    """One state of one object, as held in a particular store. Get one from subject.timeline(store).

    The state is never stored directly. It is worked out from the timeline's events, which are only ever added,
    using these methods:

    - create: set the whole state
    - amend: change part of it
    - remove: remove values from it
    - delete: undo an earlier event, as if it had never happened
    - cancel: mark the timeline as cancelled
    - add: write an event of a class of your own

    Each method checks the change is allowed, writes one event and returns it. With a UnionStore the event goes to
    the front store, and the events of every store in the union are read.
    """

    subject: "Timelined"
    of: type[T]
    store: PersistableStore

    def __str__(self) -> str:
        return f"{self.of.__name__} of {self.subject}"

    @property
    def timeline(self) -> Timeline:
        registered = TypeRegistry().registered_name(type(self.subject))
        return Timeline(registered, str(self.subject.name), self.of.__name__)

    def _read(self) -> list[list[Event]]:
        # The events of each store, back store first, each in the order written
        timeline = self.timeline
        return _read(self.store, [timeline])[timeline]

    def _json(self, state: T) -> Json:
        # Checks a state, or part of one, and turns it into JSON form, in which events hold it
        adapter = type_adapter(_checked(self.of))
        checked = adapter.validate_python({"value": state})
        return adapter.dump_python(checked, mode="json")["value"]

    def events(
        self,
        effective_time: dt.datetime = dt.datetime.max,
        entry_time: dt.datetime = dt.datetime.max,
    ) -> list[Event]:
        """Every event, including deleted ones: the back store's first, each store's in the order written.

        The two times read the timeline as of the past, and mean the same as when reading any object from a store.
        The other read methods take them too.

        effective_time: leave out events that take effect after this time.
        entry_time: leave out events written after this time, to see the timeline as we knew it then.
        """
        return list(
            chain.from_iterable(_as_of(self._read(), effective_time, entry_time))
        )

    def active(
        self,
        effective_time: dt.datetime = dt.datetime.max,
        entry_time: dt.datetime = dt.datetime.max,
    ) -> list[Event]:
        """The events that count towards the state, in the order they are applied"""
        known = self._read()
        return _active(_as_of(known, effective_time, entry_time), known)

    def state(
        self,
        effective_time: dt.datetime = dt.datetime.max,
        entry_time: dt.datetime = dt.datetime.max,
    ) -> T:
        """The current state. Empty if nothing has been created.

        It is worked out by the store, from the rows it holds for the events, so the events themselves are not read.
        """
        timeline = self.timeline
        found = _folded(self.store, [timeline], effective_time, entry_time)
        return type_adapter(self.of).validate_python(found[timeline][0])

    def cancelled(
        self,
        effective_time: dt.datetime = dt.datetime.max,
        entry_time: dt.datetime = dt.datetime.max,
    ) -> bool:
        """Whether the timeline has been cancelled (and the cancellation not deleted)"""
        timeline = self.timeline
        return _folded(self.store, [timeline], effective_time, entry_time)[timeline][1]

    def create(
        self,
        state: T,
        *,
        restate: bool = False,
        provisional: bool = False,
        effective_time: dt.datetime = dt.datetime.max,
    ) -> Created:
        """Sets the whole state.

        restate: pass True to replace the state of a timeline that already exists. Without it that is an error.
        provisional: see Event.provisional.
        effective_time: when the event takes effect, if not now. Reading the timeline as of an earlier effective time
        leaves the event out. It does not change the order events are applied in, which is always the order they
        were written in. The other methods that write an event take it too.
        """
        created = Created(state=dict(state), provisional=provisional)
        return self._write(created, effective_time, restate)

    def amend(
        self,
        state: T,
        *,
        overlay: bool = True,
        provisional: bool = False,
        effective_time: dt.datetime = dt.datetime.max,
    ) -> Amended:
        """Changes part of the state. `state` holds only the keys being changed.

        overlay: see Amended.overlay.
        """
        amended = Amended(state=dict(state), overlay=overlay, provisional=provisional)
        return self._write(amended, effective_time)

    def remove(
        self,
        *paths: tuple[Any, ...],
        provisional: bool = False,
        effective_time: dt.datetime = dt.datetime.max,
    ) -> Removed:
        """Removes values from the state. Each path is the keys leading to one value, e.g.
        ("holidays", date(2022, 9, 19))"""
        if not (paths and all(paths)):
            raise ValueError("Nothing to remove")
        removed = Removed(
            paths=tuple(tuple(map(_text, p)) for p in paths), provisional=provisional
        )
        return self._write(removed, effective_time)

    def delete(
        self, event: Event, *, effective_time: dt.datetime = dt.datetime.max
    ) -> Deleted:
        """Undoes an event, so the state is as if it had never been written.

        Prefer this to amending back when a change was a mistake: the history then shows what really happened.
        """
        return self._write(Deleted(deletes=_id(event)), effective_time)

    def cancel(self, *, effective_time: dt.datetime = dt.datetime.max) -> Cancelled:
        """Marks the timeline as cancelled. After this, the only change allowed is deleting the cancellation."""
        return self._write(Cancelled(), effective_time)

    def add[E: Event](
        self, event: E, *, effective_time: dt.datetime = dt.datetime.max
    ) -> E:
        """Writes an event of a class of your own: a subclass of Event, or of one of the events above. Register
        the class with the TypeRegistry first, as for any class that is stored.

        event: the event, made with its own fields alone, e.g. add(Upsized(by=0.1)). A field named state is
        checked as a state is, as for create and amend.

        Returns the event as it was written, which now has its timeline and its number.
        """
        return self._write(event, effective_time)

    def _write[E: Event](
        self, event: E, effective_time: dt.datetime, restate: bool = False
    ) -> E:
        # Checks that the event is allowed, then writes it with its timeline and its number filled in
        if event.number:
            raise ValueError(
                f"The event has already been written, as number {event.number}"
            )
        layers = self._read()
        known, active = list(chain.from_iterable(layers)), _active(layers)
        before = _state(active)
        created = any(isinstance(e, Created) for e in active)
        cancel = next((_id(e) for e in active if isinstance(e, Cancelled)), None)

        if cancel and not (isinstance(event, Deleted) and event.deletes == cancel):
            raise ValueError(f"{self} is cancelled")
        if isinstance(event, Created):
            if created and not restate:
                raise ValueError(
                    f"{self} has already been created: pass restate=True to replace it"
                )
        elif not isinstance(event, Deleted) and not created:
            raise ValueError(f"{self} has not been created")
        if isinstance(event, Deleted) and event.deletes not in (
            set(map(_id, known)) - _deleted(layers)
        ):
            raise ValueError(
                f"The event is not part of {self}, or has already been deleted"
            )
        if isinstance(event, Removed) and (
            missing := [p for p in event.paths if not _holds(before, p)]
        ):
            raise ValueError(f"{self} has no {', '.join('.'.join(p) for p in missing)}")

        placed: dict[str, Any] = {
            "timeline": self.timeline,
            "number": max((e.number for e in known), default=0) + 1,
            "seen": tuple(_id(layer[-1]) for layer in layers[:-1] if layer),
        }
        if (state := getattr(event, "state", None)) is not None:
            # Checked, and put in JSON form, in which events hold it
            state = self._json(state)
            if isinstance(event, Amended) and event.overlay:
                state = _without_empty_dicts(state)
            placed["state"] = state
        event = replace(event, **placed)
        # Check that the state is still valid with this event added, e.g. it has not lost a required key
        type_adapter(self.of).validate_python(
            _state(_active([*layers[:-1], [*layers[-1], event]]))
        )

        # A store refuses a second event of a number in a timeline, which is what stops two writers adding events
        # at the same time: the second raises a WriteConflictError
        self.store.write([event], effective_time)
        return event


@dataclass(frozen=True)
class _Timelines[S: Mapping[str, Any]]:
    """What subject.timeline returns. Call it with a store for the timeline of the subject's first state, or index
    it with a state type first for another: subject.timeline[PositionState](store)."""

    subject: "Timelined[S, *tuple[Any, ...]]"

    def __getitem__[T: Mapping[str, Any]](
        self, of: type[T]
    ) -> partial[StoredTimeline[T]]:
        if of not in self.subject.states():
            raise TypeError(f"{type(self.subject).__name__} has no {of.__name__}")
        return partial(StoredTimeline, self.subject, of)

    def __call__(self, store: PersistableStore) -> StoredTimeline[S]:
        return self[self.subject.states()[0]](store)


class _Timeline:
    # The descriptor behind Timelined.timeline. Being a descriptor lets it know which object it was read from,
    # and lets type checkers work out the state type from that object's class

    @overload
    def __get__(self, subject: None, owner: type) -> "_Timeline": ...
    @overload
    def __get__[S: Mapping[str, Any]](
        self, subject: "Timelined[S, *tuple[Any, ...]]", owner: type
    ) -> _Timelines[S]: ...
    def __get__(self, subject: Any, owner: type) -> Any:
        return self if subject is None else _Timelines(subject)


@dataclass(frozen=True)
class Timelined[S: Mapping[str, Any], *More](Referent):
    """Base class for an object whose state is built up from events. The object itself is only a name, which its
    events are found by. It is not stored, and is not a Persistable: everything known of it is in its events.

    Declare each kind of state as a TypedDict and list them in the class definition. Use total=False, so that a
    change to part of the state can be written as the same type:

    class CalendarState(TypedDict, total=False):
        holidays: dict[dt.date, str]

    class Calendar(Timelined[CalendarState]): ...

    xlon = Calendar("XLON")
    holidays = xlon.timeline(store)
    holidays.create({"holidays": {dt.date(2022, 12, 26): "Boxing Day"}})
    holidays.state()

    An object with several states has a timeline for each: timeline(store) is the first one's, and
    timeline[PositionState](store) picks another.

    class Deal(Timelined[DealState, PositionState]): ...

    It is a Referent, so another object may hold a Reference to one. What is stored of the reference is the object's
    id, e.g. Calendar/XLON, and the object is made again from it.
    """

    name: str | UUID
    """What the object is known by, among those of its class. A subclass may declare it as one or the other, e.g.
    name: UUID, and an object made again from an id then has a name of that type"""

    def __post_init__(self):
        if "/" in str(self.name):
            # An id is its class's registered name, a "/" and the name, and is read back by its last "/"
            raise ValueError(f'{self.name!r} has a "/", which a name cannot')

    @property
    def object_id(self) -> PersistableId:
        """Its class's registered name and its name: the name as it is, not a hash of it, as a Persistable's is"""
        return PersistableId(str(self.name), typ=type(self))

    @classmethod
    def _of_id(cls, object_id: PersistableId) -> Self:
        # The object which has an id
        return type_adapter(cls).validate_python({"name": object_id.name})

    timeline = _Timeline()

    @classmethod
    def states(cls) -> tuple[type, ...]:
        """The state types listed in the class definition"""
        for klass in cls.__mro__:
            for base in get_original_bases(klass):
                if get_origin(base) is Timelined:
                    if not all(map(is_typeddict, states := get_args(base))):
                        raise TypeError(
                            f"The states of {cls.__name__} are not TypedDicts"
                        )
                    return states
        raise TypeError(f"{cls.__name__} is not declared with its states")
