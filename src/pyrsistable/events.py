"""Event-sourced objects: objects whose state is built up from a history of events. Start at Timelined.

The events themselves, and how they are stored, are in event. A state is worked out from them by the stores: see
fold."""

import datetime as dt
import json
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, make_dataclass, replace
from functools import cache, partial, reduce
from itertools import batched, chain, groupby
from types import get_original_bases
from typing import Annotated, Any, cast, get_args, get_origin, is_typeddict, overload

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
from .persistable import Identifiable, Persistable
from .persistable_store import PersistableStore
from .persistable_store_base import PersistableStoreBase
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

# Stands in for the entry time of a timeline that has never been written: see StoredTimeline._write
_NEVER = dt.datetime.min.replace(tzinfo=dt.UTC)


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


def _merging(over: Json, base: Any) -> Json:
    # `over` without the empty dicts that would be merged into a dict `base` already has: they change nothing
    held = base if isinstance(base, dict) else {}
    return {
        k: _merging(v, held.get(k)) if isinstance(v, dict) and v else v
        for k, v in over.items()
        if v != {} or not isinstance(held.get(k), dict)
    }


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


def _together(timelines: Iterable[Timeline]) -> Iterator[tuple[str, tuple[str, ...]]]:
    """The object_ids of the timelines, as those which one statement reads: of one class of subject, as a store may
    keep each class's events apart, and only so many, as a database takes only so many values"""
    by_type: dict[str, list[str]] = {}
    for timeline in timelines:
        by_type.setdefault(timeline.subject_type, []).append(str(timeline.object_id))
    for timeline_type, ids in by_type.items():
        yield from ((timeline_type, some) for some in batched(ids, 10_000))


def _read(
    store: PersistableStore, timelines: Iterable[Timeline]
) -> dict[Timeline, list[list[Event]]]:
    """The events of each of the timelines, read together. For each, they are those of each store, back store first,
    each store's in the order written"""
    layers = list(reversed(list(_layers(store))))
    by_id = {str(timeline.object_id): timeline for timeline in timelines}
    events: dict[Timeline, list[list[Event]]] = {
        timeline: [[] for _ in layers] for timeline in by_id.values()
    }
    for timeline_type, some in _together(by_id.values()):
        for at, layer in enumerate(layers):
            rows: Iterator[dict[str, Any]] = (
                dict(zip(COLUMNS, row, strict=True))
                for row in layer._events(
                    lambda table, some=some: fold.every(table, some), timeline_type
                )
            )
            for (timeline, _), of_event in groupby(
                rows, key=lambda row: (row["timeline"], row["event_id"])
            ):
                event = Event._from_rows(by_id[timeline], list(of_event))
                events[by_id[timeline]][at].append(event)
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
    by_id = {str(timeline.object_id): timeline for timeline in timelines}
    times = effective_time, entry_time
    found: dict[Timeline, tuple[Json, bool]] = {}
    # The events of the timelines that have events with a step of their own, by object_id, read when first needed
    replayed: dict[str, dict[str, Event]] = {}

    def replay(timeline: str, state: Json, event_id: str) -> Json:
        if timeline not in replayed:
            read = _read(store, [by_id[timeline]])[by_id[timeline]]
            replayed[timeline] = {_id(e): e for e in chain.from_iterable(read)}
        return replayed[timeline][event_id].apply(state)

    for timeline_type, some in _together(by_id.values()):
        heads = [
            head
            for layer in layers
            for head in layer._events(
                lambda table, some=some: fold.heads(table, some, *times), timeline_type
            )
        ]
        provisional = {timeline for timeline, *_, given in heads if given}
        if provisional:
            for timeline, known in _read(
                store, [by_id[t] for t in provisional]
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
            timeline
            for timeline, event_id, _, action, *_ in heads
            if action == "cancel" and event_id not in withdrawn
        }
        if plain := [timeline for timeline in some if timeline not in provisional]:
            gone = sorted(withdrawn)
            states = fold.states(
                [
                    layer._events(
                        lambda table, plain=plain, gone=gone: fold.fold(
                            table, plain, gone, *times
                        ),
                        timeline_type,
                    )
                    for layer in layers
                ],
                replay,
            )
            for timeline in plain:
                found[by_id[timeline]] = (
                    states.get(timeline, {}),
                    timeline in cancelled_,
                )
    return found


def _text(key: Any) -> str:
    # A key as it appears in JSON, e.g. date(2022, 9, 19) -> "2022-09-19"
    return next(iter(json.loads(to_json({key: None}))))


@dataclass(frozen=True)
class StoredTimeline[T: Mapping[str, Any]]:
    """One state of one subject, as held in a particular store. Get one from subject.timeline(store).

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

    subject: Persistable
    of: type[T]
    store: PersistableStore

    def __str__(self) -> str:
        return f"{self.of.__name__} of {self.subject}"

    @property
    def timeline(self) -> Timeline:
        return Timeline(str(self.subject.object_id), self.of.__name__)

    def _read(self) -> list[list[Event]]:
        # The events of each store, back store first, each in the order written
        timeline = self.timeline
        return _read(self.store, [timeline])[timeline]

    def _valid(self, state: Json) -> T:
        # Turns a state in JSON form back into the TypedDict, checking it on the way
        return type_adapter(self.of).validate_json(to_json(state))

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
        return self._valid(found[timeline][0])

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
        """Sets the whole state. Also writes the subject, if the store does not have it yet.

        restate: pass True to replace the state of a timeline that already exists. Without it that is an error.
        provisional: see Event.provisional.
        effective_time: when the event takes effect, if not now. Reading the timeline as of an earlier effective time
        leaves the event out. It does not change the order events are applied in, which is always the order they
        were written in. The other methods that write an event take it too.
        """
        said = {"state": state, "provisional": provisional}
        return self._write(Created, effective_time, restate, **said)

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
        said = {"state": state, "overlay": overlay, "provisional": provisional}
        return self._write(Amended, effective_time, **said)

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
        said = {
            "paths": tuple(tuple(map(_text, p)) for p in paths),
            "provisional": provisional,
        }
        return self._write(Removed, effective_time, **said)

    def delete(
        self, event: Event, *, effective_time: dt.datetime = dt.datetime.max
    ) -> Deleted:
        """Undoes an event, so the state is as if it had never been written.

        Prefer this to amending back when a change was a mistake: the history then shows what really happened.
        """
        return self._write(Deleted, effective_time, deletes=_id(event))

    def cancel(self, *, effective_time: dt.datetime = dt.datetime.max) -> Cancelled:
        """Marks the timeline as cancelled. After this, the only change allowed is deleting the cancellation."""
        return self._write(Cancelled, effective_time)

    def add[E: Event](
        self,
        kind: type[E],
        *,
        effective_time: dt.datetime = dt.datetime.max,
        **said: Any,
    ) -> E:
        """Writes an event of a class of your own: a subclass of Event, or of one of the events above. Register
        the class with the TypeRegistry first, as for any class that is stored.

        said: the event's own fields. A field named state is checked as a state is, as for create and amend.
        """
        return self._write(kind, effective_time, **said)

    def _write[E: Event](
        self,
        kind: type[E],
        effective_time: dt.datetime,
        restate: bool = False,
        **said: Any,
    ) -> E:
        # Checks that an event of this kind is allowed, then writes it. `said` holds the event's own fields
        layers = self._read()
        known, active = list(chain.from_iterable(layers)), _active(layers)
        before = _state(active)
        created = any(isinstance(e, Created) for e in active)
        cancel = next((_id(e) for e in active if isinstance(e, Cancelled)), None)

        if cancel and said.get("deletes") != cancel:
            raise ValueError(f"{self} is cancelled")
        if issubclass(kind, Created):
            if created and not restate:
                raise ValueError(
                    f"{self} has already been created: pass restate=True to replace it"
                )
        elif not issubclass(kind, Deleted) and not created:
            raise ValueError(f"{self} has not been created")
        if issubclass(kind, Deleted) and said["deletes"] not in (
            set(map(_id, known)) - _deleted(layers)
        ):
            raise ValueError(
                f"The event is not part of {self}, or has already been deleted"
            )
        if issubclass(kind, Removed) and (
            missing := [p for p in said["paths"] if not _holds(before, p)]
        ):
            raise ValueError(f"{self} has no {', '.join('.'.join(p) for p in missing)}")
        if "state" in said:
            said["state"] = self._json(said["state"])
            if issubclass(kind, Amended) and said.get("overlay", True):
                said["state"] = _merging(said["state"], before)

        event = kind(
            timeline=self.timeline,
            number=max((e.number for e in known), default=0) + 1,
            seen=tuple(_id(layer[-1]) for layer in layers[:-1] if layer),
            **said,
        )
        # Check that the state is still valid with this event added, e.g. it has not lost a required key
        self._valid(_state(_active([*layers[:-1], [*layers[-1], event]])))

        # The timeline is rewritten along with the event. We give it the entry time of the version we read (or
        # _NEVER if there was none), so the store refuses the write if someone else has added an event since
        front = next(_layers(self.store))
        timeline = replace(self.timeline, last=_id(event))
        read = front.read([timeline.object_id]).get(timeline.object_id)
        timeline._set_object_entry_time((read and read.object_entry_time) or _NEVER)
        written = replace(event, timeline=timeline)

        # With the subject, if this creates it: in one write, so that neither is persisted without the other
        new = issubclass(kind, Created) and not self.store.read(
            [self.subject.object_id]
        )
        self.store.write([*([self.subject] if new else []), written], effective_time)
        return cast(E, written)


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


class Timelined[S: Mapping[str, Any], *More](Identifiable, abstract=True):
    """Base class for a persistable object whose state is built up from events. It is an Identifiable, so give it
    id fields.

    Declare each kind of state as a TypedDict and list them in the class definition. Use total=False, so that a
    change to part of the state can be written as the same type:

    class CalendarState(TypedDict, total=False):
        holidays: dict[dt.date, str]

    @dataclass(frozen=True)
    class Calendar(Timelined[CalendarState]):
        name: IdField[str]

    xlon = Calendar(name="XLON")
    holidays = xlon.timeline(store)
    holidays.create({"holidays": {dt.date(2022, 12, 26): "Boxing Day"}})
    holidays.state()

    The object itself only identifies what the events belong to. An object with several states has a timeline for
    each: timeline(store) is the first one's, and timeline[PositionState](store) picks another.

    class Deal(Timelined[DealState, PositionState]):
        deal_id: IdField[str]
    """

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
