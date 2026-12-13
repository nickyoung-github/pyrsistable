"""StoreExplorer answers a viewer's requests (see explorer_model) by reading a store.

It reads through the store's own methods, so the classes of the objects must be registered in the process it runs
in. That is what lets it work with every kind of store, with a UnionStore, and with Timelined objects.

For now it reads every object of a type to answer each request for a page, then filters, sorts and pages them here.
That is fine for thousands of objects, and too slow for millions. It does not yet ask the store to sort and page,
as a query's order_by, limit and offset now can, because a UnionStore cannot do so.
"""

import datetime as dt
import operator
from collections.abc import Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from decimal import Decimal, InvalidOperation
from enum import Enum
from itertools import chain
from types import NoneType, UnionType
from typing import Annotated, Any, Literal, Union, cast, get_args, get_origin
from uuid import UUID

from pydantic import JsonValue

from . import explorer_model
from .events import (
    Amended,
    Cancelled,
    Created,
    Deleted,
    Event,
    Removed,
    StoredTimeline,
    Timelined,
    _active,
    _as_of,
    _folded,
    _id,
    _named,
    _state,
)
from .explorer_model import LATEST, AsOf, Column, Kind, Op, ValueType
from .persistable import _ID_ONLY, Persistable, Referent, _IdFieldIndicator
from .persistable_id import PersistableId
from .persistable_store import PersistableStore
from .query import _held, _hints, _registered, _unwrapped, select
from .type_registry import TypeRegistry, UnregisteredTypeError
from .typed_cache import type_adapter

type _Values = dict[str, JsonValue]

# The kind of each simple type. The order matters: a bool is an int, and a datetime is a date
_KINDS: tuple[tuple[type, Kind], ...] = (
    (bool, Kind.BOOLEAN),
    (int, Kind.INTEGER),
    (float, Kind.NUMBER),
    (Decimal, Kind.DECIMAL),
    (str, Kind.TEXT),
    (UUID, Kind.TEXT),
    (dt.datetime, Kind.DATETIME),
    (dt.date, Kind.DATE),
    (dt.time, Kind.TIME),
    (bytes, Kind.BYTES),
)
_COMPARISONS = {
    Op.EQUALS: operator.eq,
    Op.NOT_EQUALS: operator.ne,
    Op.LESS: operator.lt,
    Op.LESS_OR_EQUAL: operator.le,
    Op.GREATER: operator.gt,
    Op.GREATER_OR_EQUAL: operator.ge,
}
# The library's own types. A viewer reaches them through an object's timelines, not as tables of their own
_INTERNAL = (Event,)


def _value_type(hint: Any) -> ValueType:
    """The type of a field, from its type hint"""
    outer = hint
    while get_origin(outer) is Annotated:
        outer = get_args(outer)[0]
    optional = get_origin(outer) in (Union, UnionType) and NoneType in get_args(outer)

    def made(kind: Kind, **more: Any) -> ValueType:
        return ValueType(kind=kind, optional=optional, **more)

    def simple(typ: Any) -> ValueType:
        kinds = (k for t, k in _KINDS if isinstance(typ, type) and issubclass(typ, t))
        return made(next(kinds, Kind.OTHER))

    held = _held(hint)
    if held.reference:
        return made(Kind.REFERENCE, refers_to=tuple(_registered(held.types)))
    if held.types and held.tags is None:
        return made(Kind.STRUCT, fields=_columns(held.types[0]))

    inner, _ = _unwrapped(hint)
    origin, args = get_origin(inner) or inner, get_args(inner)
    if origin is Literal:
        return simple(type(args[0]))
    if isinstance(origin, type):
        if issubclass(origin, Enum):
            return simple(type(next(iter(origin)).value))
        if issubclass(origin, Mapping) and len(args) == 2:
            return made(Kind.MAP, keys=_value_type(args[0]), items=_value_type(args[1]))
        # Of items of one type: which a tuple of given items is not
        uniform = origin is not tuple or args[1:] == (Ellipsis,)
        if issubclass(origin, Sequence | AbstractSet) and args and uniform:
            return made(Kind.LIST, items=_value_type(args[0]))
    return simple(origin)


def _columns(typ: type) -> tuple[Column, ...]:
    """A column for each field of a class, or for each key of a TypedDict"""
    return tuple(
        Column(
            name=name,
            type=_value_type(hint),
            # A Timelined object is known by its name, which is its only field
            identifies=_IdFieldIndicator in _unwrapped(hint)[1]
            or issubclass(typ, Timelined),
        )
        for name, hint in _hints(typ).items()
    )


def _states(typ: type) -> tuple[type, ...]:
    return typ.states() if issubclass(typ, Timelined) else ()


def _times(as_of: AsOf) -> tuple[dt.datetime, dt.datetime]:
    # As the stores take them, where datetime.max means no limit
    return as_of.effective_time or dt.datetime.max, as_of.entry_time or dt.datetime.max


def _json(obj: Referent) -> _Values:
    """An object's fields in JSON form. Each object it refers to is given as its object id"""
    return type_adapter(type(obj)).dump_python(
        obj, mode="json", context={_ID_ONLY: obj}
    )


def _event_kind(event: Event) -> explorer_model.EventKind:
    # That of the library's event which the event is, or is made from
    for kind in (Created, Amended, Removed, Deleted, Cancelled):
        if isinstance(event, kind):
            return explorer_model.EventKind(kind.__name__.lower())
    return explorer_model.EventKind.CUSTOM


def _version(record: Any) -> explorer_model.Version:
    return explorer_model.Version(
        entry_time=record._entry_time,
        effective_time=record._effective_time,
        user=record._user,
        host=record._host,
        deleted=not record._active,
    )


def _at(values: JsonValue, path: tuple[str, ...]) -> JsonValue:
    # The value at a path within a row, or None if there is nothing there
    for key in path:
        values = values.get(key) if isinstance(values, dict) else None
    return values


def _kind(columns: tuple[Column, ...], path: tuple[str, ...]) -> Kind:
    # The kind of the value at a path, as far as the columns say
    typ = ValueType(kind=Kind.STRUCT, fields=columns)
    for key in path:
        fields = {c.name: c.type for c in typ.fields}
        typ = fields.get(key) or typ.items or ValueType(kind=Kind.OTHER)
    return typ.kind


def _comparable(value: JsonValue, kind: Kind) -> Any:
    """A value in a form that compares correctly with others of its kind. Most JSON values already do, e.g. dates,
    which are ISO text. A Decimal is text and does not ("10" sorts before "9"), nor does anything nested."""
    if kind is Kind.DECIMAL and value is not None:
        return Decimal(str(value))
    return str(value) if isinstance(value, dict | list) else value


def _meets(value: JsonValue, condition: explorer_model.Filter, kind: Kind) -> bool:
    given = condition.value
    if condition.op is Op.IS_NULL:
        return value is None
    if value is None and condition.op is not Op.ONE_OF:
        return condition.op is Op.NOT_EQUALS
    if condition.op is Op.CONTAINS:
        if isinstance(value, str):
            return str(given).lower() in value.lower()
        return isinstance(value, dict | list) and given in value
    try:
        if condition.op is Op.ONE_OF:
            return isinstance(given, list) and _comparable(value, kind) in [
                _comparable(g, kind) for g in given
            ]
        return _COMPARISONS[condition.op](
            _comparable(value, kind), _comparable(given, kind)
        )
    except (TypeError, InvalidOperation):
        # Not comparable, e.g. text with a number, or text which is no number with a Decimal
        return False


def _sort_key(sort: explorer_model.Sort, columns: tuple[Column, ...]):
    # What to sort rows by for one Sort
    kind = _kind(columns, sort.path)

    def key(row: tuple[Referent, _Values]) -> tuple[bool, Any]:
        value = _comparable(_at(row[1], sort.path), kind)
        return (value is None) != sort.descending, value

    return key


class StoreExplorer(explorer_model.Explorer):
    """Answers a viewer's requests by reading a store. See explorer_model.Explorer for what each method gives."""

    def __init__(self, store: PersistableStore):
        self.store = store

    @staticmethod
    def _type(type_name: str) -> type[Persistable] | type[Timelined]:
        try:
            return TypeRegistry().get_type(type_name)
        except UnregisteredTypeError:
            raise LookupError(f"No type is registered as {type_name}") from None

    def _timelined(
        self, typ: type[Timelined], names: Sequence[str] | None, as_of: AsOf
    ) -> dict[str, tuple[Timelined, explorer_model.Version]]:
        # The objects of a Timelined class which have events as of the times, by object id: all of them, or those
        # of the names. Such an object is not stored, so its version is when and by whom its last event was written
        return {
            str(obj.object_id): (obj, version)
            for obj, version in (
                (
                    type_adapter(typ).validate_python({"name": name}),
                    explorer_model.Version(
                        entry_time=entry_time,
                        effective_time=effective_time,
                        user=user,
                        host=host,
                    ),
                )
                for name, (entry_time, effective_time, user, host) in _named(
                    self.store, typ, names, *_times(as_of)
                ).items()
            )
        }

    def _object(
        self, object_id: str, as_of: AsOf = LATEST
    ) -> tuple[Persistable | Timelined, explorer_model.Version]:
        # An object and its version
        try:
            parsed = PersistableId.parse(object_id)
            typ = self._type(parsed.registered_name)
            if issubclass(typ, Timelined):
                name = str(typ._of_id(parsed).name)
                return self._timelined(typ, [name], as_of)[object_id]
        except (LookupError, ValueError):
            raise LookupError(f"There is no object {object_id}") from None
        # See PersistableStore.read_records
        if (
            record := self.store.read_records([parsed], *_times(as_of)).get(parsed)
        ) is None:
            raise LookupError(f"There is no object {object_id}")
        return record._data, _version(record)

    def _worked_out(
        self, wanted: Sequence[tuple[Timelined, type]], as_of: AsOf
    ) -> Iterator[JsonValue]:
        # A state of each Timelined object, worked out by the store from its events, for them all together
        timelines = [StoredTimeline(obj, state, self.store).timeline for obj, state in wanted]  # fmt: skip
        states = _folded(self.store, timelines, *_times(as_of))
        for timeline in timelines:
            yield states[timeline][0]

    def types(self) -> tuple[explorer_model.TypeSummary, ...]:
        """Every registered type, whether or not the store has objects of it. The library's own are left out."""
        types = (
            (name, TypeRegistry().get_type(name)) for name in TypeRegistry().names()
        )
        return tuple(
            explorer_model.TypeSummary(
                name=name, states=tuple(s.__name__ for s in _states(t))
            )
            for name, t in types
            if issubclass(t, Persistable | Timelined) and not issubclass(t, _INTERNAL)
        )

    def schema(self, type_name: str) -> explorer_model.TypeSchema:
        typ = self._type(type_name)
        states = _states(typ)
        return explorer_model.TypeSchema(
            name=type_name,
            states=tuple(s.__name__ for s in states),
            columns=(
                *_columns(typ),
                *(
                    Column(
                        name=s.__name__,
                        type=ValueType(kind=Kind.STRUCT, fields=_columns(s)),
                        state=True,
                    )
                    for s in states
                ),
            ),
        )

    def objects(
        self, type_name: str, query: explorer_model.Query = explorer_model.Query()
    ) -> explorer_model.Page:
        if query.deleted:
            raise NotImplementedError("Deleted objects cannot be listed yet")
        typ, columns = self._type(type_name), self.schema(type_name).columns
        # Fix the entry time, so that further pages are of the same objects whatever is written meanwhile
        entry_time = query.as_of.entry_time or dt.datetime.now(dt.UTC)
        as_of = AsOf(effective_time=query.as_of.effective_time, entry_time=entry_time)
        states = {s.__name__: s for s in _states(typ)}

        def with_states(rows: list[tuple[Referent, _Values]], names: set[str]):
            lacking = [
                (cast(Timelined, obj), values, name)
                for obj, values in rows
                for name in names - values.keys()
            ]
            found = self._worked_out(
                [(obj, states[name]) for obj, _, name in lacking], as_of
            )
            for (_, values, name), state in zip(lacking, found, strict=True):
                values[name] = state

        versions: dict[str, explorer_model.Version] = {}
        if issubclass(typ, Timelined):
            # Not stored: those which have events
            timelined = self._timelined(typ, None, as_of)
            found = [obj for obj, _ in timelined.values()]
            versions = {i: version for i, (_, version) in timelined.items()}
        else:
            found = self.store.exec(select(typ), *_times(as_of))
        rows: list[tuple[Referent, _Values]] = [(o, _json(o)) for o in found]
        # A state is only worked out for every object if the query filters or sorts on it. Otherwise it is worked
        # out just for the objects in the page, below
        with_states(
            rows,
            states.keys()
            & {c.path[0] for c in (*query.filters, *query.sort) if c.path},
        )
        rows = [
            (obj, values)
            for obj, values in rows
            if all(
                _meets(_at(values, f.path), f, _kind(columns, f.path))
                for f in query.filters
            )
        ]
        # Sorted first by the fields which identify them, so that the order is always the same and is one a person
        # would expect. Then by each sort, the last first, as each sort keeps the order of the objects it finds
        # equal. Nulls are put last
        identity = [c.name for c in columns if c.identifies]
        rows.sort(
            key=lambda row: (
                [str(row[1][name]) for name in identity],
                str(row[0].object_id),
            )
        )
        for sort in reversed(query.sort):
            rows.sort(key=_sort_key(sort, columns), reverse=sort.descending)

        page = rows[query.offset : query.offset + query.limit]
        with_states(page, set(states))
        if not issubclass(typ, Timelined):
            records = self.store.read_records(
                [o.object_id for o, _ in page], *_times(as_of)
            )
            versions = {str(i): _version(record) for i, record in records.items()}
        return explorer_model.Page(
            rows=tuple(
                explorer_model.Row(
                    object_id=str(obj.object_id),
                    version=versions[str(obj.object_id)],
                    values=values,
                )
                for obj, values in page
            ),
            total=len(rows),
            as_of=as_of,
        )

    def read(self, object_id: str, as_of: AsOf = LATEST) -> explorer_model.StoredObject:
        obj, version = self._object(object_id, as_of)
        states = _states(type(obj))
        return explorer_model.StoredObject(
            object_id=object_id,
            version=version,
            values={
                **_json(obj),
                **dict(
                    zip(
                        (s.__name__ for s in states),
                        self._worked_out(
                            [(cast(Timelined, obj), s) for s in states], as_of
                        ),
                        strict=True,
                    )
                ),
            },
            type_name=TypeRegistry().registered_name(type(obj)),
            timelines=tuple(s.__name__ for s in states),
        )

    def history(self, object_id: str) -> tuple[explorer_model.Change, ...]:
        obj, version = self._object(object_id)
        if isinstance(obj, Timelined):
            # Not stored, so it has no versions of its own: what has changed is in its timelines
            return (
                explorer_model.Change(
                    object_id=object_id, version=version, values=_json(obj)
                ),
            )
        parsed = obj.object_id
        records = self.store.read_versions([parsed])[parsed]
        versions = [(r, _json(r._data)) for r in records]
        return tuple(
            explorer_model.Change(
                object_id=object_id,
                version=_version(record),
                values=values,
                changed=tuple(k for k in values if values[k] != before.get(k))
                if before is not None
                else (),
            )
            for (record, values), before in zip(
                versions, [*(v for _, v in versions[1:]), None], strict=True
            )
        )

    def timeline(
        self, object_id: str, of: str, as_of: AsOf = LATEST
    ) -> explorer_model.Timeline:
        subject = self._object(object_id)[0]
        state = next((s for s in _states(type(subject)) if s.__name__ == of), None)
        if state is None or not isinstance(subject, Timelined):
            raise LookupError(f"{object_id} has no {of}")
        # Read once, for both the events as of the times and those of them which count
        layers = StoredTimeline(subject, state, self.store)._read()
        as_of_times = _as_of(layers, *_times(as_of))
        events, active = list(chain.from_iterable(as_of_times)), _active(as_of_times, layers)  # fmt: skip
        counted = set(map(_id, active))
        return explorer_model.Timeline(
            object_id=object_id,
            of=of,
            state=_state(active),
            cancelled=any(isinstance(e, Cancelled) for e in active),
            events=tuple(
                explorer_model.TimelineEvent(
                    object_id=_id(e),
                    number=e.number,
                    kind=_event_kind(e),
                    version=explorer_model.Version(
                        entry_time=cast(dt.datetime, e.object_entry_time),
                        effective_time=cast(dt.datetime, e.object_effective_time),
                        user=e._written_by[0],
                        host=e._written_by[1],
                    ),
                    provisional=e.provisional,
                    active=_id(e) in counted,
                    state=e.state if isinstance(e, Created | Amended) else None,
                    paths=e.paths if isinstance(e, Removed) else (),
                    deletes=e.deletes if isinstance(e, Deleted) else None,
                )
                for e in events
            ),
        )
