import datetime as dt
import getpass
import math
import socket
import warnings
from collections.abc import (
    Callable,
    Collection,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, make_dataclass
from functools import cache
from graphlib import CycleError, TopologicalSorter
from typing import TYPE_CHECKING, Any, cast

from pydantic import ConfigDict
from pydantic.json_schema import GenerateJsonSchema, JsonSchemaValue
from pydantic_core import CoreSchema

from .arrow import UnsupportedTypeError
from .event import Event
from .persistable import Persistable
from .persistable_id import PersistableId
from .persistable_store import (
    IncompatibleSchemaError,
    PersistableStore,
    WriteConflictError,
)
from .reference import (
    COLLECTOR,
    RESOLVER,
    ReferenceCollector,
    ReferenceResolver,
    shared,
)
from .typed_cache import type_adapter

if TYPE_CHECKING:
    from sqlalchemy import Executable, FromClause

    from .query import Select


@dataclass(kw_only=True)
class ObjectRecord:
    """
    A persisted version of an object. Stores derive the record type of each Persistable type, holding its data.
    Fields are prefixed with _, so that stores may hold them alongside the object's own fields
    """

    _object_id: str
    _effective_time: dt.datetime
    _entry_time: dt.datetime
    _host: str
    _user: str
    # False once deleted. Records persisted before it was added are active
    _active: bool = True
    # The ids of the objects which this one references: so that they are read before it is validated
    _references: tuple[str, ...] = ()


@dataclass(kw_only=True)
class _DataRecord(ObjectRecord):
    """A record holding its object whole: see PersistableStoreBase.record_type"""

    _data: Any


def _aware(**times: dt.datetime):
    """Raises a TypeError unless each time has a time zone. Without one, a time means a different moment to each
    store, and to each machine: so none is taken. datetime.max, which stands for no limit, has none and needs none"""
    for name, time in times.items():
        if time != dt.datetime.max and time.utcoffset() is None:
            raise TypeError(
                f"{name} {time!r} has no time zone: give it one, e.g. tzinfo=datetime.UTC"
            )


def _user() -> str:
    try:
        return getpass.getuser()
    except OSError:  # E.g. in a container, running as a uid with no name
        return "unknown"


class _LenientJsonSchema(GenerateJsonSchema):
    def handle_invalid_for_json_schema(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, schema: CoreSchema, error_info: str
    ) -> JsonSchemaValue:
        # A type with no JSON schema, e.g. an arbitrary class: noted, so that changing it changes the schema
        return {"description": error_info}


class PersistableStoreBase(PersistableStore):
    """Implements PersistableStore over the records which subclasses store, by implementing _read and _write"""

    def __init__(self, require_load_of_existing: bool = False):
        """require_load_of_existing: whether writing over a persisted object requires having read (or written) it"""
        self.__require_load_of_existing = require_load_of_existing

    def _read(
        self,
        by_type: dict[type[Persistable], set[PersistableId]],
        effective_time: dt.datetime,
        entry_time: dt.datetime,
        every: bool = False,
    ) -> dict[type[Persistable], list[Any]]:  # pyright: ignore[reportReturnType]
        """The latest records for the requested ids, as of the times, as _validate accepts them. All of their records
        as of the times, if every: in any order"""

    def _write(
        self,
        batches: Sequence[tuple[type[Persistable], list[dict[str, Any]]]],
        entry_time: dt.datetime,
        expected: Mapping[PersistableId, dt.datetime | None],
        events: Sequence[dict[str, Any]] = (),
    ):
        """Stores the records, as _serialise returns them, in batches of one type.

        Records reference only objects in their own or earlier batches, or stored already: a store which does not write
        atomically should write the batches in order, so that no reader finds a reference to an object not yet written.

        expected: the version (entry time) of each object which the write checked for conflicts, None if not persisted,
        or {} if forcing an overwrite. A store able to should raise WriteConflictError, writing nothing, if any has
        since changed, i.e. been written concurrently

        events: rows for the store's table of events (see event.COLUMNS), to be stored with the records. A timeline
        has one event of each number: a store able to should raise WriteConflictError, writing nothing, if it already
        has one of a number given, i.e. two writers have added an event at the same time
        """

    def _events(
        self, query: "Callable[[FromClause], Executable]", timeline_type: str
    ) -> list[tuple]:
        """The rows which a statement finds in the store's table of events: none if it has no such table yet.

        query: makes the statement, given the table, whose columns are event.COLUMNS

        timeline_type: the class of subject whose events the statement reads (see Event.timeline_type). A store which
        keeps each class's events apart then reads only those
        """
        raise NotImplementedError(f"{self!r} does not store events")

    def _ids(self, result: Any) -> tuple[str, Iterable[str]]:
        """The id of the object of a result of _read, and those of the objects it references: its _object_id and
        _references"""
        return result["_object_id"], result["_references"] or ()

    def _query(
        self, statement: "Select", effective_time: dt.datetime, entry_time: dt.datetime
    ) -> list[str]:
        """The ids of the objects which statement selects, as of the times, in its order: see query.build"""
        raise NotImplementedError(f"{self!r} does not support queries")

    def _check_types(self, types: set[type[Persistable]]):
        """Called by write before reading or writing any objects of types, e.g. to check that they can be"""

    def _unknown(
        self, typ: type[Persistable], result: Any, record: _DataRecord
    ) -> Iterable[str]:
        """The fields which a result of _read holds and typ lacks, e.g. as added since by a later version of typ, given
        the record it was validated as. Writing over it is refused, as it would lose them"""
        return ()

    @classmethod
    @cache
    def record_type(cls, typ: type[Persistable]) -> type[_DataRecord]:
        if (path := shared(typ)) is not None:
            raise UnsupportedTypeError(
                f"{typ.__qualname__}.{path} is Shared, which only a Reference is persisted as: use Reference[...], of "
                "a class which is Unique if its objects have no ids"
            )
        return make_dataclass(
            f"{typ.__qualname__}Record",
            [("_data", typ)],
            bases=(_DataRecord,),
            kw_only=True,
            # base64 in JSON, as bytes need not be valid UTF-8 (pydantic's default)
            namespace={
                "__pydantic_config__": ConfigDict(
                    ser_json_bytes="base64", val_json_bytes="base64"
                )
            },
        )

    @classmethod
    @cache
    def _json_schema(cls, typ: type[Persistable]) -> dict[str, Any]:
        """The JSON schema of typ's records"""
        return type_adapter(cls.record_type(typ)).json_schema(
            schema_generator=_LenientJsonSchema
        )

    def _serialise(
        self, record: _DataRecord, context: dict[str, Any]
    ) -> dict[str, Any]:
        """A record, as _write stores it and as _read returns it"""
        return type_adapter(type(record)).dump_python(record, context=context)

    def _validate(
        self, typ: type[Persistable], result: Any, resolver: ReferenceResolver
    ) -> _DataRecord:
        """A result of _read, validated as a record of typ"""
        # By name too: records are dumped by field name, also for fields with aliases, which pydantic validates by
        return type_adapter(self.record_type(typ)).validate_python(
            result, context={RESOLVER: resolver}, by_name=True
        )

    def _referenced(self, obj: Persistable) -> Mapping[str, Any] | None:
        """If the records of an object's class are made of its objects as they are, not serialised: the objects which
        this one references, by field and as the field holds them, alone or in tuples and mappings. Else None.

        Its record is then as _serialise would return it, but for its _data, which is the object, and _referenced:
        the ids of those objects, by field and as the fields hold them"""
        return None

    def _validate_all(
        self,
        typ: type[Persistable],
        results: Sequence[Any],
        resolver: ReferenceResolver,
    ) -> Sequence[_DataRecord]:
        """Results of _read, validated as records of typ: none of which references another of them"""
        return [self._validate(typ, result, resolver) for result in results]

    def read(
        self,
        object_ids: Iterable[PersistableId],
        effective_time: dt.datetime = dt.datetime.max,
        entry_time: dt.datetime = dt.datetime.max,
    ) -> dict[PersistableId, Persistable]:
        """The latest versions of the objects, as of the times, except those deleted"""
        ids = {str(i): i for i in object_ids}
        records = self.__read(ids, effective_time, entry_time, ReferenceResolver())
        return {ids[i]: r._data for i, r in records.items() if r._active}

    def read_records(
        self,
        object_ids: Iterable[PersistableId],
        effective_time: dt.datetime = dt.datetime.max,
        entry_time: dt.datetime = dt.datetime.max,
    ) -> dict[PersistableId, _DataRecord]:
        ids = {str(i): i for i in object_ids}
        records = self.__read(ids, effective_time, entry_time, ReferenceResolver())
        return {ids[i]: r for i, r in records.items()}

    def read_versions(
        self,
        object_ids: Iterable[PersistableId],
        effective_time: dt.datetime = dt.datetime.max,
        entry_time: dt.datetime = dt.datetime.max,
    ) -> dict[PersistableId, list[_DataRecord]]:
        _aware(effective_time=effective_time, entry_time=entry_time)
        ids = {str(i): i for i in object_ids}
        by_type: dict[type[Persistable], set[PersistableId]] = {}
        for object_id in ids.values():
            by_type.setdefault(object_id.typ, set()).add(object_id)
        results = self._read(by_type, effective_time, entry_time, every=True)

        # What any version references, read once for them all
        referenced = {
            text: PersistableId.parse(text)
            for found in results.values()
            for result in found
            for text in self._ids(result)[1]
        }
        resolver = ReferenceResolver()
        self.__read(referenced, effective_time, entry_time, resolver)

        versions: dict[PersistableId, list[_DataRecord]] = {}
        for typ, found in results.items():
            records = self._validate_all(typ, found, resolver)
            for result, record in zip(found, records, strict=True):
                record._data._set_object_entry_time(record._entry_time)
                record._data._set_object_effective_time(record._effective_time)
                versions.setdefault(ids[self._ids(result)[0]], []).append(record)
        for records in versions.values():
            records.sort(key=lambda record: record._entry_time, reverse=True)
        return versions

    def exec[T: Persistable](
        self,
        statement: "Select[T]",
        effective_time: dt.datetime = dt.datetime.max,
        entry_time: dt.datetime = dt.datetime.max,
    ) -> list[T]:
        """The objects whose latest versions, as of the times, meet statement's conditions, as do those of the objects
        they reference: in statement's order and within its limit, else in no order. Not those deleted, though the
        objects referenced may be"""
        _aware(effective_time=effective_time, entry_time=entry_time)
        ids = [
            PersistableId.parse(i)
            for i in self._query(statement, effective_time, entry_time)
        ]
        objects = self.read(ids, effective_time, entry_time)
        return [cast(T, objects[i]) for i in ids if i in objects]

    def __read(
        self,
        requested: Mapping[str, PersistableId],
        effective_time: dt.datetime,
        entry_time: dt.datetime,
        resolver: ReferenceResolver,
        given: Collection[str] = (),
        results: dict[str, tuple[type[Persistable], Any]] | None = None,
    ) -> dict[str, _DataRecord]:
        # What was read of each object, and the objects it references: which its record holds the ids of. Added to
        # results, if given. Ids are as their text, as that is hashed and compared without calling Python: which
        # each of them is, many times over. given is those of the objects which the resolver has
        _aware(effective_time=effective_time, entry_time=entry_time)
        ids = dict(requested)
        results = {} if results is None else results
        graph: dict[str, list[str]] = {}
        to_fetch = set(ids)
        # A level of references at a time, as of the same times. They resolve to their latest versions, even if deleted
        while to_fetch:
            by_type: dict[type[Persistable], set[PersistableId]] = {}
            for text in to_fetch:
                if (object_id := ids.get(text)) is None:
                    object_id = ids[text] = PersistableId.parse(text)
                by_type.setdefault(object_id.typ, set()).add(object_id)

            to_fetch = set()
            for typ, found in self._read(by_type, effective_time, entry_time).items():
                for result in found:
                    text, references = self._ids(result)
                    results[text] = (typ, result)
                    # But for those the resolver was given
                    graph[text] = referenced = [r for r in references if r not in given]
                    to_fetch.update(referenced)

            # Not those found, but again any not: a concurrent write may have written them since
            to_fetch -= results.keys()

        references = {i for referenced in graph.values() for i in referenced}
        if missing := references - results.keys():
            raise RuntimeError(f"Failed to load references {missing!r}")

        # Each validated once, after those it references, which it then holds: those which may be together, by type
        ret: dict[str, _DataRecord] = {}
        for level in _levels(graph):
            together: dict[type[Persistable], list[str]] = {}
            for text in level:
                together.setdefault(results[text][0], []).append(text)
            for typ, of_type in together.items():
                found = [results[text][1] for text in of_type]
                records = self._validate_all(typ, found, resolver)
                for text, record in zip(of_type, records, strict=True):
                    ret[text] = record
                    record._data._set_object_entry_time(record._entry_time)
                    record._data._set_object_effective_time(record._effective_time)
                    resolver.resolved.setdefault(ids[text], record._data)

        return {text: ret[text] for text in requested if text in ret}

    def __current(
        self, ids: Mapping[str, PersistableId], given: Mapping[str, Persistable]
    ) -> tuple[dict[str, _DataRecord], Callable[[str], str | None]]:
        # The latest records, including deleted ones, by the text of their ids. Each holds those of given which it
        # references, whatever their versions, as comparing records needs only their ids: so the rest of what it
        # references is read, but in a write that is only what an object referenced and no longer does. And why
        # writing over one would lose what it holds, if it would
        resolver = ReferenceResolver()
        resolver.resolved.update((ids[i], obj) for i, obj in given.items())
        results = {}
        current = self.__read(
            ids, dt.datetime.max, dt.datetime.max, resolver, given, results
        )

        def loses(object_id: str) -> str | None:
            typ, result = results[object_id]
            if unknown := list(self._unknown(typ, result, current[object_id])):
                return f"{object_id} holds {', '.join(unknown)}, which {typ.__qualname__} lacks"
            return None

        return current, loses

    @staticmethod
    def __metadata(
        effective_time: dt.datetime, after: Iterable[dt.datetime | None] = ()
    ) -> dict[str, Any]:
        """The ObjectRecord fields, other than _object_id and _active, of the records of a write.

        after: entry times which the write's must be later than, even if the clock says otherwise
        """
        _aware(effective_time=effective_time)
        entry_time = max(
            [dt.datetime.now(dt.UTC)]
            + [time + dt.timedelta(microseconds=1) for time in after if time]
        )
        return {
            "_effective_time": effective_time
            if effective_time != dt.datetime.max
            else entry_time,
            "_entry_time": entry_time,
            "_host": socket.gethostname(),
            "_user": _user(),
        }

    def __dump(
        self,
        object_id: str,
        obj: Persistable,
        metadata: dict[str, Any],
        context: dict[str, Any],
        active: bool = True,
    ) -> dict[str, Any]:
        if (referenced := self._referenced(obj)) is not None:
            # As it is: what it references is collected as serialising it would, or is of the ids it has
            collector: ReferenceCollector | None = context.get(COLLECTOR)
            add = collector.add if collector else (lambda held: str(held.object_id))
            return {
                "_object_id": object_id,
                "_active": active,
                "_references": (),
                **metadata,
                "_data": obj,
                "_referenced": {
                    name: _ids(held, add) for name, held in referenced.items()
                },
            }
        record = self.record_type(type(obj))(
            _object_id=object_id, _data=obj, _active=active, **metadata
        )
        return self._serialise(record, context)

    def __conflict(
        self,
        object_id: str,
        instances: Iterable[Persistable],
        stored: ObjectRecord,
    ) -> str | None:
        # Why writing the object over the persisted version, stored, would be a conflict, if it would. Its instances are
        # equal, so if any is of that version, none overwrites changes not seen
        latest = stored._entry_time
        versions = {v for obj in instances if (v := obj.object_entry_time) is not None}
        if not versions:
            # A deleted object may be restored without having been read
            if stored._active and self.__require_load_of_existing:
                return f"{object_id}, written at {latest}, was not read before being written"
        elif latest not in versions:
            return f"{object_id} was written at {latest}, since the version written at {max(versions)}"
        return None

    @staticmethod
    def __raise_conflicts(conflicts: list[str], force_overwrite: bool):
        if conflicts:
            if not force_overwrite:
                raise WriteConflictError("; ".join(conflicts))
            warnings.warn(f"Overwriting: {'; '.join(conflicts)}", stacklevel=3)

    def write(
        self,
        objects: Iterable[Persistable],
        effective_time: dt.datetime = dt.datetime.max,
        force_overwrite: bool = False,
    ):
        # An event is stored as rows in the table of events, and nothing else is stored for it
        objects = list(objects)
        events = [obj for obj in objects if isinstance(obj, Event)]
        metadata = self.__metadata(effective_time, (e._after for e in events))
        entry_time: dt.datetime = metadata["_entry_time"]
        stamp = {k: metadata[k] for k in ("_effective_time", "_entry_time", "_host", "_user")}  # fmt: skip
        rows = [{**row, **stamp} for event in events for row in event._rows()]

        # Serialise the objects and those they reference, collected as each is serialised
        collector = ReferenceCollector()
        for obj in objects:
            if not isinstance(obj, Persistable):
                raise TypeError(f"{type(obj).__qualname__} is not a Persistable")
            if not isinstance(obj, Event):
                collector.add(obj)

        context: dict[str, Any] = {COLLECTOR: collector}

        records: dict[str, dict[str, Any]] = {}
        while new := collector.take():
            for object_id, obj in new.items():
                collector.referrer = object_id
                record = self.__dump(object_id, obj, metadata, context)
                # Those collected as it was serialised: with it, so that a read finds them without validating it
                record["_references"] = sorted(collector.graph.get(object_id, ()))
                records[object_id] = record

        if collector.conflicts:
            raise ValueError(
                f"Different objects with the same id: {', '.join(collector.conflicts)}"
            )

        try:
            _levels(collector.graph)
        except CycleError as e:
            # Could not be read: each object must be constructed before those referencing it
            raise ValueError(f"Reference cycle: {' -> '.join(e.args[1])}") from None

        # Before reading their current versions, which may fail if they cannot be
        instances, ids = collector.instances, collector.ids
        types = {i: type(objs[0]) for i, objs in instances.items()}
        self._check_types(set(types.values()))

        # Versions of the objects written or found unchanged: their entry and effective times
        versions: dict[str, tuple[dt.datetime, dt.datetime]] = {}
        conflicts: list[str] = []
        # The ids already worked out, of the objects the current versions are given
        collector.referrer = None

        current, loses = self.__current(
            {i: ids[i] for i in records}, {i: objs[0] for i, objs in instances.items()}
        )
        lost: list[str] = []
        for i, stored in current.items():
            # Compare serialised data, in which references are ids: a change to a referenced object is not a change.
            # A deleted object is written even if unchanged, restoring it
            if (
                stored._active
                # Else, e.g. if referenced by an object of an earlier effective time, not found by reads as of it
                and stored._effective_time <= metadata["_effective_time"]
                and _same(self.__dump(i, stored._data, metadata, context), records[i])
            ):
                del records[i]
                versions[i] = stored._entry_time, stored._effective_time
            else:
                if conflict := self.__conflict(i, instances[i], stored):
                    conflicts.append(conflict)
                if loss := loses(i):
                    lost.append(loss)

        self.__raise_conflicts(conflicts, force_overwrite)
        if lost:
            raise IncompatibleSchemaError("; ".join(lost))

        if records or rows:
            expected = {
                ids[i]: s._entry_time if (s := current.get(i)) else None
                for i in records
            }
            self._write(
                _batches(records, collector.graph, types),
                entry_time,
                {} if force_overwrite else expected,
                rows,
            )

        written = entry_time, metadata["_effective_time"]
        for event in events:
            event._set_object_entry_time(entry_time)
            event._set_object_effective_time(metadata["_effective_time"])
        versions.update(dict.fromkeys(records, written))
        for object_id, (entered, effective) in versions.items():
            for obj in instances[object_id]:
                obj._set_object_entry_time(entered)
                obj._set_object_effective_time(effective)

    def delete(
        self,
        objects: Iterable[Persistable],
        effective_time: dt.datetime = dt.datetime.max,
        force_overwrite: bool = False,
    ):
        """Marks the objects deleted, as of effective_time, so that read no longer finds them until they are written again.

        Their persisted data is kept: reads as of earlier times find them. Objects not persisted, or already deleted, are
        ignored. Raises WriteConflictError, unless force_overwrite, as write does.
        """
        instances: dict[str, list[Persistable]] = {}
        ids: dict[str, PersistableId] = {}
        for obj in objects:
            if isinstance(obj, Event):
                raise TypeError(
                    f"{type(obj).__qualname__} is an event, which a store keeps: delete it from its timeline"
                )
            object_id = obj.object_id
            ids[text := str(object_id)] = object_id
            instances.setdefault(text, []).append(obj)
        self._check_types({type(objs[0]) for objs in instances.values()})
        # With what they reference, read: as persisted, which the objects given may no longer be
        current, loses = self.__current(ids, {})
        current = {i: r for i, r in current.items() if r._active}
        self.__raise_conflicts(
            [
                c
                for i, r in current.items()
                if (c := self.__conflict(i, instances[i], r))
            ],
            force_overwrite,
        )
        if lost := [loss for i in current if (loss := loses(i))]:
            raise IncompatibleSchemaError("; ".join(lost))

        # The persisted data, not the objects', which may have been changed
        metadata = self.__metadata(effective_time)
        entry_time: dt.datetime = metadata["_entry_time"]
        by_type: dict[type[Persistable], list[dict[str, Any]]] = {}
        # So that what they reference is written as ids
        context = {COLLECTOR: ReferenceCollector()}
        for object_id, stored in current.items():
            record = self.__dump(
                object_id, stored._data, metadata, context, active=False
            )
            record["_references"] = list(stored._references)
            by_type.setdefault(ids[object_id].typ, []).append(record)

        if by_type:
            expected = {ids[i]: r._entry_time for i, r in current.items()}
            self._write(
                list(by_type.items()),
                entry_time,
                {} if force_overwrite else expected,
            )
            for object_id in current:
                for obj in instances[object_id]:
                    obj._set_object_entry_time(entry_time)
                    obj._set_object_effective_time(metadata["_effective_time"])


def _batches(
    records: Mapping[str, dict[str, Any]],
    graph: Mapping[str, Collection[str]],
    types: Mapping[str, type[Persistable]],
) -> list[tuple[type[Persistable], list[dict[str, Any]]]]:
    """The records, in few batches of one type, each after the batches of the objects it references: given, by id,
    what each references and the type of each"""
    batches: list[tuple[type[Persistable], list[dict[str, Any]]]] = []
    positions: dict[str, int] = {}
    # Referenced objects first. Those unchanged are not written
    levels = _levels({i: graph.get(i, ()) for i in records})
    for i in (i for level in levels for i in level):
        typ = types[i]
        # In or after the batches of the objects it references: after, if of another type
        after = max(
            (
                positions[r] + (types[r] is not typ)
                for r in graph.get(i, ())
                if r in positions
            ),
            default=0,
        )
        positions[i] = next(
            (p for p in range(after, len(batches)) if batches[p][0] is typ),
            len(batches),
        )
        if positions[i] == len(batches):
            batches.append((typ, []))
        batches[positions[i]][1].append(records[i])
    return batches


def _levels[K](graph: Mapping[K, Collection[K]]) -> list[list[K]]:
    """The nodes of a graph, which is of each to those it references, in levels: each after all those it references.
    What is referenced but is not a node of the graph is of no level. Raises graphlib's CycleError if any references
    itself, directly or through others"""
    # How many of each node's references are yet to be of a level, and what references each
    waiting: dict[K, int] = {}
    referrers: dict[K, list[K]] = {}
    for node, referenced in graph.items():
        within = 0
        for r in referenced:
            if r in graph:
                within += 1
                referrers.setdefault(r, []).append(node)
        waiting[node] = within

    levels: list[list[K]] = []
    level = [node for node, within in waiting.items() if not within]
    found = 0
    while level:
        levels.append(level)
        found += len(level)
        following = []
        for node in level:
            for referrer in referrers.get(node, ()):
                waiting[referrer] -= 1
                if not waiting[referrer]:
                    following.append(referrer)
        level = following
    if found < len(graph):
        # Says which do
        TopologicalSorter(graph).prepare()
    return levels


def _lost(persisted: Any, read: Any, path: tuple[str, ...] = ()) -> Iterator[str]:
    """The fields of a record as persisted, in JSON, which are not of what was read of it, serialised again: so which
    its type lacks"""
    if isinstance(persisted, Mapping) and isinstance(read, Mapping):
        for name, value in persisted.items():
            if name not in read:
                yield ".".join((*path, name))
            else:
                yield from _lost(value, read[name], (*path, name))
    elif isinstance(persisted, list) and isinstance(read, list):
        for values in zip(persisted, read, strict=False):
            yield from _lost(*values, path)


def _ids(held: Any, of: Callable[[Persistable], str]) -> Any:
    """The ids of the objects which a field holds, alone or in tuples and mappings: as it holds them"""
    if held is None:
        return None
    if isinstance(held, tuple):
        return [_ids(h, of) for h in held]
    if isinstance(held, Mapping):
        return {k: _ids(h, of) for k, h in held.items()}
    return of(held)


def _same(stored: Mapping[str, Any], record: Mapping[str, Any]) -> bool:
    """Whether the records of two versions of an object hold the same: one which holds its object, also the ids of
    what that references, as the objects of those ids may be equal"""
    return stored["_data"] == record["_data"] and stored.get(
        "_referenced"
    ) == record.get("_referenced")


def _check_json(record: Mapping[str, Any]):
    """Raises ValueError if a record, as python mode serialisation returns it, holds what JSON cannot represent: NaN or
    an infinity, which pydantic would write as null, or a composite dict key, e.g. a tuple, which it would write as its
    items joined by commas"""

    def invalid(value: Any) -> str | None:
        if isinstance(value, dict):
            if any(isinstance(k, tuple | frozenset) for k in value):
                return "a composite dict key"
            value = [*value.values()]
        if isinstance(value, list | tuple | set | frozenset):
            return next(filter(None, map(invalid, value)), None)
        if isinstance(value, float) and not math.isfinite(value):
            return "NaN or an infinity"
        return None

    if reason := invalid(record["_data"]):
        raise ValueError(
            f"{record['_object_id']} holds {reason}, which JSON cannot represent"
        )
