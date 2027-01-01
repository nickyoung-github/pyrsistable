"""Event-sourced objects: objects whose state is built up from a history of events. Start at Timelined.

The events themselves, and how they are stored, are in event. A state is worked out from them by the stores: see
fold."""

import datetime as dt
import json
import warnings
from base64 import b64decode, b64encode
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, make_dataclass, replace
from functools import cache, partial, reduce
from hashlib import sha256
from itertools import batched, chain, groupby
from types import get_original_bases
from typing import (
    Annotated,
    Any,
    NamedTuple,
    Self,
    cast,
    get_args,
    get_origin,
    is_typeddict,
    overload,
)
from uuid import UUID
from weakref import WeakKeyDictionary

import pyarrow as pa
from pydantic import BeforeValidator, ConfigDict
from pydantic_core import to_json

from . import fold
from .arrow import ArrowConverter, UnsupportedTypeError, _differences, typed_dict_fields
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
from .persistable import Persistable, Referent
from .persistable_id import PersistableId
from .persistable_store import IncompatibleSchemaError, PersistableStore
from .persistable_store_base import PersistableStoreBase, _lost
from .reference import (
    COLLECTOR,
    RESOLVER,
    ReferenceCollector,
    ReferenceResolver,
    reference_arrow_type,
)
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


class _Wanted(ReferenceResolver):
    """Resolves no reference, but notes the ids of the objects referenced, so that they can be read"""

    def __init__(self):
        super().__init__(resolve=False)
        self.ids: set[PersistableId] = set()

    def get(self, object_id: PersistableId) -> PersistableId:
        if issubclass(object_id.typ, Persistable):
            self.ids.add(object_id)
        return object_id


def _resolved(
    store: PersistableStore,
    of: Any,
    state: Any,
    effective_time: dt.datetime,
    entry_time: dt.datetime,
) -> Any:
    """A state as its TypedDict, of, or anything else in JSON form as its type. Its References are held as ids, so the objects they reference are read, as of
    the same times as the state. A deleted object is still found, as when any object referencing it is read"""
    adapter = type_adapter(of)
    wanted = _Wanted()
    adapter.validate_python(state, context={RESOLVER: wanted})
    resolver = ReferenceResolver()
    records = store.read_records(wanted.ids, effective_time, entry_time)
    resolver.resolved.update((i, record._data) for i, record in records.items())
    return adapter.validate_python(state, context={RESOLVER: resolver})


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


# Where an event not yet written goes among those written: last
_UNWRITTEN = dt.datetime.max.replace(tzinfo=dt.UTC)


def _in_order(layers: list[list[Event]]) -> list[Event]:
    """The events of every store, in the order they are applied: that of their entry times (see Event), then of
    their stores, the store furthest back first, then of their numbers"""
    placed = [(at, e) for at, layer in enumerate(layers) for e in layer]
    placed.sort(key=lambda p: (p[1].object_entry_time or _UNWRITTEN, p[0], p[1].number))
    return [e for _, e in placed]


def _deleted(layers: list[list[Event]]) -> set[str]:
    """The object_ids of the events that have been deleted.

    Works from the newest event back. A Deleted event is always newer than the event it deletes, so by the time we
    reach one we already know whether it has itself been deleted, in which case it deletes nothing.
    """
    deleted: set[str] = set()
    for event in reversed(_in_order(layers)):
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


def _active(layers: list[list[Event]]) -> list[Event]:
    """The events that count towards the state, in the order they are applied.

    `layers` holds the events of each store, back store first. Left out are deleted events and the Deleted events
    themselves.
    """
    deleted = _deleted(layers)
    return [
        e
        for e in _in_order(layers)
        if _id(e) not in deleted and not isinstance(e, Deleted)
    ]


def _layers(store: PersistableStore) -> Iterator[PersistableStoreBase]:
    # The individual stores of a store, front first: a UnionStore's layers (flattened), or just the store itself
    if isinstance(store, UnionStore):
        for layer in store.layers:
            yield from _layers(layer)
    else:
        yield cast(PersistableStoreBase, store)


# Arrow types for the schemas of states. One for every store, so the schemas of the stores of a union compare
_STATE_TYPES = ArrowConverter()
_STATE_TYPES.add_handler(reference_arrow_type)


@cache
def _state_schema(of: Any) -> tuple[str, pa.Schema]:
    """The Arrow schema of a state's TypedDict, as recorded (see event), with its hash. A key of a type which Arrow has
    no type for is recorded as one naming its Python type, so that changing it is still a change"""
    fields = []
    for name, hint in (typed_dict_fields(of) or {}).items():
        try:
            arrow_type = _STATE_TYPES.arrow_type(hint)
        except UnsupportedTypeError:
            arrow_type = pa.opaque(pa.null(), str(hint), "python")
        fields.append(pa.field(name, arrow_type))
    schema = pa.schema(fields)
    return _schema_hash(_recorded_form(schema)), schema


def _recorded_form(schema: pa.Schema) -> str:
    return b64encode(schema.serialize().to_pybytes()).decode()


def _schema_hash(recorded: str) -> str:
    return sha256(recorded.encode()).hexdigest()[:16]


# The schemas of states, by their hashes, which each store is known to hold
_known_schemas: WeakKeyDictionary[PersistableStoreBase, set[tuple[str, str, str]]] = (
    WeakKeyDictionary()
)


def _check_schema(
    store: PersistableStore, timeline: Timeline, of: Any
) -> tuple[str, str | None]:
    """The hash of the schema of a state, and the schema if the store written to is yet to record it.

    A version of the state recorded in any store, whether the latest or an earlier one, may write. A new one is
    checked against the latest recorded in any store of a union, as a new version of an ordinary type is: it may add
    keys, which must not be required, but not remove any or change their types.
    """
    hashed, schema = _state_schema(of)
    layers = list(_layers(store))
    if (timeline.type, timeline.state, hashed) in _known_schemas.get(layers[0], ()):
        return hashed, None
    recorded = [
        {
            _schema_hash(value): (entry_time, value)
            for value, entry_time in layer._events(
                lambda table: fold.schemas(table, timeline.type, timeline.state),
                timeline.type,
            )
        }
        for layer in layers
    ]
    every = {h: held for of_layer in recorded for h, held in of_layer.items()}
    if every and hashed not in every:
        latest = pa.ipc.read_schema(pa.BufferReader(b64decode(max(every.values())[1])))
        problems = [
            f"{'.'.join(path)} {'has been removed' if change is None else f'is {change}'}"
            for path, change in _differences(pa.struct(schema), pa.struct(latest))
        ] + [
            f"{k} is new, so it must be NotRequired"
            for k in of.__required_keys__
            if k not in latest.names
        ]
        if problems:
            raise IncompatibleSchemaError(f"{of.__qualname__}: {'; '.join(problems)}")
    return hashed, None if hashed in recorded[0] else _recorded_form(schema)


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


class _Heads(NamedTuple):
    """What the heads of some timelines say, in every store of a union (see fold.heads)"""

    cancelled: set[str]
    """The names of the timelines cancelled"""
    replayed: set[str]
    """The names of the timelines with an event which has a step of its own (see Event.apply)"""
    gone: list[fold.Withdrawn]
    """For each store, the store furthest back first, which events it is to leave out (see fold.Withdrawn)"""


def _heads(
    layers: Sequence[PersistableStoreBase],
    timelines: fold.Timelines,
    times: tuple[dt.datetime, dt.datetime],
) -> _Heads:
    timeline_type = timelines[0]
    # Each as its store's place in the union, then as fold.heads has it
    heads = sorted(
        (
            (at, *head)
            for at, layer in enumerate(layers)
            for head in layer._events(
                lambda table: fold.heads(table, timelines, *times), timeline_type
            )
        ),
        # In the order applied, as _in_order has it
        key=lambda head: (head[4], head[0], head[3]),
    )
    # As _deleted has it, of the events which delete another alone
    withdrawn: set[str] = set()
    for _, _, event_id, _, _, action, target in reversed(heads):
        if action == "withdraw" and event_id not in withdrawn:
            withdrawn.add(target)
    # Each store finds the events its own withdrawals target. It is told which of those count after all, and which
    # events the other stores withdrew
    targets = {target for *_, action, target in heads if action == "withdraw"}
    restored = sorted(targets - withdrawn)
    return _Heads(
        cancelled={
            name
            for _, name, event_id, _, _, action, _ in heads
            if action == "cancel" and event_id not in withdrawn
        },
        replayed={name for _, name, *_, action, _ in heads if action == "replay"},
        gone=[
            fold.Withdrawn(
                restored,
                sorted(
                    {
                        target
                        for of, *_, action, target in heads
                        if action == "withdraw" and of != at
                    }
                    & withdrawn
                ),
            )
            for at in range(len(layers))
        ],
    )


def _folded(
    store: PersistableStore,
    timelines: Iterable[Timeline],
    effective_time: dt.datetime = dt.datetime.max,
    entry_time: dt.datetime = dt.datetime.max,
) -> dict[Timeline, tuple[Json, bool]]:
    """The state of each of the timelines as of the times, and whether it is cancelled.

    A store works out the state its own events make. In a union, each store leaves out the rows of its events which
    cannot count, and the rest are folded together (see fold). Only two kinds of event are read into Python: those
    that delete another or cancel their timeline (which decide what counts), and those with a step of their own (see
    Event.apply). In a union, a timeline with a step of its own is read whole and its state worked out here, as the
    step needs the state just before it, which may take the events of any store.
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

        heads = _heads(layers, some, times)
        whole = heads.replayed if len(layers) > 1 else set()
        if whole:
            for timeline, known in _read(
                store, [Timeline(timeline_type, name, state_type) for name in whole]
            ).items():
                active = _active(_as_of(known, *times))
                cancelled = any(isinstance(e, Cancelled) for e in active)
                found[timeline] = _state(active), cancelled

        if plain := [name for name in names or () if name not in whole]:
            rest: fold.Timelines = (timeline_type, state_type, plain)
            gone = heads.gone

            def run(
                query: Callable[..., Any],
                at: int,
                rest: fold.Timelines = rest,
                gone: list[fold.Withdrawn] = gone,
            ) -> list:
                return layers[at]._events(
                    lambda table: query(table, rest, gone[at], *times), rest[0]
                )

            steps = (
                [run(fold.fold, 0)]
                if len(layers) == 1
                else [
                    fold.merged(
                        [run(fold.reduced, at) for at in range(len(layers))], rest
                    )
                ]
            )
            states = fold.states(steps, replay)
            for name in plain:
                found[Timeline(timeline_type, name, state_type)] = (
                    states.get(name, {}),
                    name in heads.cancelled,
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

    def _json(self, state: T, collector: ReferenceCollector) -> Json:
        # Checks a state, or part of one, and turns it into JSON form, in which events hold it. A Reference is held as
        # the id of the object, which is added to collector, to be written with the event
        adapter = type_adapter(_checked(self.of))
        checked = adapter.validate_python({"value": state})
        return adapter.dump_python(
            checked, mode="json", context={COLLECTOR: collector}
        )["value"]

    def events(
        self,
        effective_time: dt.datetime = dt.datetime.max,
        entry_time: dt.datetime = dt.datetime.max,
    ) -> list[Event]:
        """Every event, including deleted ones, of every store of a union, in the order they are applied (see Event).

        The two times read the timeline as of the past, and mean the same as when reading any object from a store.
        The other read methods take them too.

        effective_time: leave out events that take effect after this time.
        entry_time: leave out events written after this time, to see the timeline as we knew it then.
        """
        return _in_order(_as_of(self._read(), effective_time, entry_time))

    def active(
        self,
        effective_time: dt.datetime = dt.datetime.max,
        entry_time: dt.datetime = dt.datetime.max,
    ) -> list[Event]:
        """The events that count towards the state, in the order they are applied"""
        return _active(_as_of(self._read(), effective_time, entry_time))

    def state(
        self,
        effective_time: dt.datetime = dt.datetime.max,
        entry_time: dt.datetime = dt.datetime.max,
    ) -> T:
        """The current state. Empty if nothing has been created.

        It is worked out by the store, from the rows it holds for the events, so the events themselves are not read.
        """
        timeline = self.timeline
        found = _folded(self.store, [timeline], effective_time, entry_time)[timeline][0]
        state = _resolved(self.store, self.of, found, effective_time, entry_time)
        # E.g. as written by a later version of the TypedDict. Dumped with its References as ids, as found holds them
        dumped = type_adapter(self.of).dump_python(
            state, mode="json", context={COLLECTOR: ReferenceCollector()}
        )
        if lost := list(dict.fromkeys(_lost(found, dumped))):
            warnings.warn(
                f"Ignoring {', '.join(lost)}, which {self.of.__qualname__} lacks",
                stacklevel=2,
            )
        return state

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
        effective_time: dt.datetime = dt.datetime.max,
    ) -> Created:
        """Sets the whole state.

        restate: pass True to replace the state of a timeline that already exists. Without it that is an error.
        effective_time: when the event takes effect, if not now. Reading the timeline as of an earlier effective time
        leaves the event out. It does not change the order events are applied in, which is always the order they
        were written in. The other methods that write an event take it too.
        """
        created = Created(state=dict(state))
        return self._write(created, effective_time, restate)

    def amend(
        self,
        state: T,
        *,
        overlay: bool = True,
        effective_time: dt.datetime = dt.datetime.max,
    ) -> Amended:
        """Changes part of the state. `state` holds only the keys being changed.

        overlay: see Amended.overlay.
        """
        amended = Amended(state=dict(state), overlay=overlay)
        return self._write(amended, effective_time)

    def remove(
        self,
        *paths: tuple[Any, ...],
        effective_time: dt.datetime = dt.datetime.max,
    ) -> Removed:
        """Removes values from the state. Each path is the keys leading to one value, e.g.
        ("holidays", date(2022, 9, 19))"""
        if not (paths and all(paths)):
            raise ValueError("Nothing to remove")
        removed = Removed(paths=tuple(tuple(map(_text, p)) for p in paths))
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
            "number": max((e.number for e in layers[-1]), default=0) + 1,
        }
        collector = ReferenceCollector()
        if (state := getattr(event, "state", None)) is not None:
            # Checked, and put in JSON form, in which events hold it
            state = self._json(state, collector)
            if isinstance(event, Amended) and event.overlay:
                state = _without_empty_dicts(state)
            placed["state"] = state
        event = replace(event, **placed)
        # Check that the state is still valid with this event added, e.g. it has not lost a required key
        type_adapter(self.of).validate_python(
            _state(_active([*layers[:-1], [*layers[-1], event]])),
            context={RESOLVER: ReferenceResolver(resolve=False)},
        )

        # Applied after every event read, as its entry time is to be later than theirs
        object.__setattr__(
            event,
            "_after",
            max(filter(None, (e.object_entry_time for e in known)), default=None),
        )
        state_schema, schema = _check_schema(self.store, self.timeline, self.of)
        object.__setattr__(event, "_state_schema", state_schema)
        object.__setattr__(event, "_schema", schema)
        # A store refuses a second event of a number in a timeline, which is what stops two writers adding events
        # to it at the same time: the second raises a WriteConflictError. What the state references is written with
        # it, as any object's references are
        referenced = [objs[0] for objs in collector.instances.values()]
        self.store.write([event, *referenced], effective_time)
        _known_schemas.setdefault(next(_layers(self.store)), set()).add(
            (self.timeline.type, self.timeline.state, state_schema)
        )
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
