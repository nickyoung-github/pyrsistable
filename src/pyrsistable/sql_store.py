"""A store in a SQL database, using SQLAlchemy and Alembic: install pyrsistable[sql]"""

import datetime as dt
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import fields
from decimal import Decimal
from hashlib import sha256
from itertools import batched
from typing import Any

import pyarrow as pa
from alembic.migration import MigrationContext
from alembic.operations import Operations
from orjson import Fragment, dumps, loads
from pydantic import ValidationError
from pydantic_core import to_jsonable_python
from sqlalchemy import (
    JSON,
    REAL,
    BigInteger,
    Boolean,
    Column,
    Connection,
    Date,
    DateTime,
    Double,
    Engine,
    Executable,
    FromClause,
    Integer,
    Interval,
    LargeBinary,
    MetaData,
    Numeric,
    RowMapping,
    Select,
    SmallInteger,
    String,
    Table,
    Text,
    Time,
    event,
    func,
    insert,
    inspect,
    null,
    select,
    tuple_,
    type_coerce,
    update,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.exc import IntegrityError
from sqlalchemy.sql.expression import ColumnElement, cast, column, quoted_name
from sqlalchemy.types import TypeDecorator, TypeEngine

from .arrow import ArrowConverter, UnsupportedTypeError
from .event import COLUMNS as EVENT_COLUMNS
from .fs_store import persistable_arrow_converter
from .persistable import Persistable
from .persistable_id import PersistableId
from .persistable_store import IncompatibleSchemaError, WriteConflictError
from .persistable_store_base import (
    ObjectRecord,
    PersistableStoreBase,
    _check_json,
    _DataRecord,
    _lost,
)
from .query import Member, as_json_holds, build
from .query import Select as Query
from .reference import COLLECTOR, RESOLVER, ReferenceCollector, ReferenceResolver
from .type_registry import TypeRegistry
from .typed_cache import type_adapter

_RECORD_FIELDS = frozenset(f.name for f in fields(ObjectRecord))
# The data fields of a row which are None, so that its other NULLs are fields absent when it was written, e.g. added
# since: they read as their defaults
_NULLS = "_nulls"
# Of a record as read: the fields its row holds which its type lacks
_UNKNOWN = "_unknown"
_JSON = JSON(none_as_null=True).with_variant(JSONB(none_as_null=True), "postgresql")
# An object id, as a key: of bounded length, as some databases require
_KEY = String(255)
# The longest name a type may be registered under, for its objects' ids to fit: each is the name, a slash and a
# hash of 128 characters
_LONGEST_NAME = 126
# The most ids given to a statement, each as a parameter or two: of which SQLite takes 32,766 and PostgreSQL 65,535
_MOST_IDS = 10_000


class _UTCDateTime(TypeDecorator):
    """A time zone aware datetime, stored as UTC: databases, e.g. SQLite, may not store time zones"""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: Any, dialect: Any) -> Any:
        return value if value is None else value.astimezone(dt.UTC)

    def process_result_value(self, value: Any, dialect: Any) -> Any:
        if value is not None and value.tzinfo is None:
            value = value.replace(tzinfo=dt.UTC)
        return value


# The collation by which SQLite compares Decimals, which it holds as text
_DECIMALS = "pyrsistable_decimals"


def _compare_decimals(first: str, second: str) -> int:
    a, b = Decimal(first), Decimal(second)
    return (a > b) - (a < b)


def _collate_decimals(connection: Any, *_: Any):
    # Each time one is taken from the pool, as it may have been made before the store was
    connection.create_collation(_DECIMALS, _compare_decimals)


class _DecimalText(TypeDecorator):
    """A Decimal, as text: SQLite stores numerics as floats, losing precision. So it is compared as text, but in a
    query, which compares it by _DECIMALS"""

    impl = String
    cache_ok = True

    def process_bind_param(self, value: Any, dialect: Any) -> Any:
        return value if value is None else str(value)


def _sql_type(arrow_type: pa.DataType | None) -> TypeEngine:
    """None: a type with no arrow type, as JSON"""
    t = arrow_type
    if t is None:
        return _JSON
    if pa.types.is_boolean(t):
        return Boolean()
    if pa.types.is_integer(t):
        return {8: SmallInteger(), 16: SmallInteger(), 32: Integer()}.get(
            t.bit_width, BigInteger()
        )
    if pa.types.is_floating(t):
        return Double() if t.bit_width == 64 else REAL()
    if pa.types.is_string(t) or pa.types.is_large_string(t):
        return Text()
    if pa.types.is_binary(t) or pa.types.is_large_binary(t):
        return LargeBinary()
    if pa.types.is_decimal(t):
        return Numeric(t.precision, t.scale).with_variant(_DecimalText(), "sqlite")
    if pa.types.is_date(t):
        return Date()
    if pa.types.is_time(t):
        return Time()
    if pa.types.is_timestamp(t):
        return _UTCDateTime() if t.tz is not None else DateTime()
    if pa.types.is_duration(t):
        return Interval()
    return _JSON  # Structs, lists and maps: nested objects, collections and DiscriminatedUnions


def _is_json(column: ColumnElement) -> bool:
    return isinstance(column.type, JSON)


class SQLStore(PersistableStoreBase):
    """
    A table per type, named by its registered name, of its records: a column per ObjectRecord field and per field of
    the type, typed by its arrow type, or JSON if nested, and _nulls, the fields which are None. A _latest_versions
    table holds each object's latest version, so that concurrent writes conflict, and so that a query can look it up
    """

    def __init__(
        self,
        engine: Engine,
        schema: str | None = None,
        arrow_converter: ArrowConverter | None = None,
        require_load_of_existing: bool = False,
    ):
        """
        engine: e.g. from sqlalchemy.create_engine(url). Its owner disposes of it
        schema: the database schema of the tables, if not the default
        arrow_converter: determines column types: defaults to persistable_arrow_converter()
        """
        super().__init__(require_load_of_existing)
        self.__engine = engine
        if self.__sqlite and not event.contains(engine, "checkout", _collate_decimals):
            event.listen(engine, "checkout", _collate_decimals)
        self.__schema = schema
        self.__arrow = arrow_converter or persistable_arrow_converter()
        self.__latest = Table(
            "_latest_versions",
            MetaData(schema=schema),
            Column("_object_id", _KEY, primary_key=True),
            Column("_entry_time", _UTCDateTime(), nullable=False),
        )
        # The schemas each type has been written with, by its table
        self.__schemas = Table(
            "_schemas",
            MetaData(schema=schema),
            Column("_type", _KEY, primary_key=True),
            Column("_recorded", _UTCDateTime(), primary_key=True),
            Column("_schema", _JSON, nullable=False),
        )
        # Every event, of every timeline, as rows: see event. Its key refuses a second event of the same number
        text = {
            **dict.fromkeys(("timeline_name", "event_id", "target"), _KEY),
            # Shorter, so that the key is within what a database allows of one
            **dict.fromkeys(("timeline_type", "state_type"), String(_LONGEST_NAME)),
        }
        kinds = {
            "number": BigInteger(),
            "row": Integer(),
            "provisional": Boolean(),
            "_effective_time": _UTCDateTime(),
            "_entry_time": _UTCDateTime(),
        }
        self.__events = Table(
            "_events",
            MetaData(schema=schema),
            *(
                Column(
                    name,
                    text.get(name) or kinds.get(name) or Text(),
                    primary_key=name
                    in (
                        "timeline_type",
                        "state_type",
                        "timeline_name",
                        "number",
                        "row",
                    ),
                )
                for name in EVENT_COLUMNS
            ),
        )
        self.__has_events = False
        self.__tables: dict[type[Persistable], Table] = {}
        # Of the tables known to exist. A redefined type is checked again, as for FSStore
        self.__columns: dict[type[Persistable], Mapping[str, TypeEngine]] = {}
        self.__checked: set[type[Persistable]] = set()
        # Those of them which are earlier versions of themselves: of a schema recorded, but not the latest
        self.__earlier: set[type[Persistable]] = set()

    def __repr__(self) -> str:
        # Its password, if any, hidden
        return f"SQLStore({self.__engine.url.render_as_string()!r})"

    def _ids(self, result: Any) -> tuple[str, Iterable[str]]:
        return super()._ids(loads(result))

    def __table(self, typ: type[Persistable]) -> Table:
        if (table := self.__tables.get(typ)) is None:
            record = {f.name: f.type for f in self.__arrow.arrow_schema(ObjectRecord)}
            if (hints := self.__arrow.struct_fields(typ)) is None:
                raise UnsupportedTypeError(f"Not a struct-like type: {typ}")
            data = {name: self.__arrow_type(hint) for name, hint in hints.items()}
            if clashes := (_RECORD_FIELDS | {_NULLS}).intersection(data):
                raise ValueError(
                    f"{typ.__qualname__}: fields {', '.join(sorted(clashes))} clash with SQLStore's columns"
                )

            # Shortened, deterministically, if too long for the database, which may otherwise truncate it
            name = TypeRegistry[Persistable]().registered_name(typ)
            if len(name) > _LONGEST_NAME:
                raise ValueError(
                    f"{name}: a type registered under a name of more than {_LONGEST_NAME} characters cannot be "
                    "stored in an SQLStore, as its objects' ids would be too long to be keys"
                )
            limit = self.__engine.dialect.max_identifier_length
            if len(encoded := name.encode()) > limit:
                hashed = sha256(encoded).hexdigest()[:8]
                name = f"{encoded[: limit - 9].decode(errors='ignore')}_{hashed}"

            columns = (
                Column(
                    name,
                    _KEY if name == "_object_id" else _sql_type(arrow_type),
                    primary_key=name in ("_object_id", "_entry_time"),
                    info={"arrow_type": arrow_type},
                    # As a field may be named with a word of the database's which sqlalchemy does not know to quote
                    quote=True,
                )
                for name, arrow_type in {**record, **data}.items()
            )
            table = self.__tables[typ] = Table(
                name, MetaData(schema=self.__schema), *columns, Column(_NULLS, _JSON)
            )
        return table

    @property
    def __sqlite(self) -> bool:
        return self.__engine.dialect.name == "sqlite"

    def __arrow_type(self, hint: Any) -> pa.DataType | None:
        """hint's arrow type, else None, e.g. for a union of other than T | None: stored as JSON"""
        try:
            return self.__arrow.arrow_type(hint)
        except UnsupportedTypeError:
            return None

    def __persisted(
        self, conn: Connection, typ: type[Persistable]
    ) -> Mapping[str, TypeEngine] | None:
        """The types of the columns of typ's table, None if it does not exist"""
        if (columns := self.__columns.get(typ)) is None:
            name, inspector = self.__table(typ).name, inspect(conn)
            if not inspector.has_table(name, schema=self.__schema):
                return None
            columns = self.__columns[typ] = {
                c["name"]: c["type"]
                for c in inspector.get_columns(name, schema=self.__schema)
            }
        return columns

    def __records(
        self,
        conn: Connection,
        typ: type[Persistable],
        query: Callable[[Table, Sequence[ColumnElement]], Select],
    ) -> list[bytes]:
        """The records of typ which query, given the table and the columns to select, selects, as JSON"""
        if (persisted := self.__persisted(conn, typ)) is None:
            return []

        # Those persisted, e.g. not added since: absent, they read as their defaults. JSON as text, embedded as is
        table = self.__table(typ)
        columns = [
            cast(c, Text).label(c.name) if _is_json(c) and c.name != _NULLS else c
            for c in table.columns
            if c.name in persisted
        ]
        if typ in self.__earlier:
            # And those a later version of the type has added: which its records are told to hold
            columns += [
                column(quoted_name(c, True)) for c in persisted if c not in table.c
            ]
        return [
            self.__json(table, row._mapping)
            for row in conn.execute(query(table, columns))
        ]

    @staticmethod
    def __json(table: Table, row: RowMapping) -> bytes:
        nulls = set(row.get(_NULLS) or ())
        record: dict[str, Any] = {}
        data: dict[str, Any] = {}
        for name, value in row.items():
            if name == _NULLS:
                continue
            # A str, not SQLAlchemy's subclass of it, which orjson rejects as a key
            name = str(name)
            if name not in table.c:
                # Of a later version of the type: not read, but said to be held
                if value is not None or name in nulls:
                    record.setdefault(_UNKNOWN, []).append(name)
                continue
            target = record if name in _RECORD_FIELDS else data
            if value is not None:
                target[name] = (
                    Fragment(value)
                    if _is_json(table.c[name])
                    else to_jsonable_python(value, bytes_mode="base64")
                )
            elif name in nulls:
                target[name] = None
        return dumps({**record, "_data": data})

    def __row(self, table: Table, record: dict[str, Any]) -> dict[str, Any]:
        data = record["_data"]
        row = dict.fromkeys(table.columns.keys())
        row.update((k, v) for k, v in record.items() if k != "_data")
        row[_NULLS] = [k for k, v in data.items() if v is None] or None
        for c in table.columns:
            if c.name not in _RECORD_FIELDS and (value := data.get(c.name)) is not None:
                row[c.name] = (
                    as_json_holds(value)
                    if _is_json(c)
                    else self.__arrow.arrow_value(value, c.info["arrow_type"])
                )
        return row

    def _serialise(
        self, record: _DataRecord, context: dict[str, Any]
    ) -> dict[str, Any]:
        # Read as JSON (see __json), so NaN and infinities would be lost, as would NaN by SQLite, which stores it as NULL
        serialised = super()._serialise(record, context)
        _check_json(serialised)
        return serialised

    def _validate(
        self, typ: type[Persistable], result: Any, resolver: ReferenceResolver
    ) -> _DataRecord:
        return type_adapter(self.record_type(typ)).validate_json(
            result, context={RESOLVER: resolver}, by_name=True
        )

    def _read(
        self,
        by_type: dict[type[Persistable], set[PersistableId]],
        effective_time: dt.datetime,
        entry_time: dt.datetime,
        every: bool = False,
    ) -> dict[type[Persistable], list[bytes]]:
        def latest(ids: Iterable[PersistableId]):
            def query(table: Table, columns: Sequence[ColumnElement]) -> Select:
                where: list[ColumnElement[bool]] = [
                    table.c._object_id.in_([str(i) for i in ids])
                ]
                # Unbounded if max, which, naive, is not comparable with the times persisted
                if effective_time != dt.datetime.max:
                    where.append(table.c._effective_time <= effective_time)
                if entry_time != dt.datetime.max:
                    where.append(table.c._entry_time <= entry_time)
                if every:
                    return select(*columns).where(*where)
                rank = func.row_number().over(
                    partition_by=table.c._object_id,
                    order_by=table.c._entry_time.desc(),
                )
                ranked = select(*columns, rank.label("_rank")).where(*where).subquery()
                return select(*(ranked.c[c.name] for c in columns)).where(
                    ranked.c._rank == 1
                )

            return query

        # A connection per read, as reads may run concurrently (see ReadBatch)
        with self.__engine.connect() as conn:
            return {
                typ: [
                    record
                    for some in batched(ids, _MOST_IDS)
                    for record in self.__records(conn, typ, latest(some))
                ]
                for typ, ids in by_type.items()
            }

    def _query(
        self, statement: Query, effective_time: dt.datetime, entry_time: dt.datetime
    ) -> list[str]:
        with self.__engine.connect() as conn:

            def records(typ: type[Persistable]) -> FromClause | None:
                if (persisted := self.__persisted(conn, typ)) is None:
                    return None
                # Those persisted, e.g. not added since
                columns = self.__table(typ).columns
                return select(*(c for c in columns if c.name in persisted)).subquery()

            query = build(
                statement,
                records,
                self.__field,
                self.__arrow,
                effective_time,
                entry_time,
                self.__latest,
            )
            return [] if query is None else [*conn.scalars(query)]

    def _events(
        self, query: Callable[[FromClause], Executable], timeline_type: str
    ) -> list[tuple]:
        # The events are not kept apart by timeline_type: a timeline's are found by the table's key
        with self.__engine.connect() as conn:
            if not self.__has_events:
                if not inspect(conn).has_table("_events", schema=self.__schema):
                    return []
                self.__has_events = True
            return [tuple(row) for row in conn.execute(query(self.__events))]

    def __field(
        self, records: FromClause, _: type, path: tuple[str, ...], hint: Any
    ) -> ColumnElement:
        if (column := records.c.get(path[0])) is None:
            return null()  # Added since any was written
        if len(path) == 1:
            arrow_type = self.__arrow_type(hint)
            if self.__sqlite and arrow_type and pa.types.is_decimal(arrow_type):
                # As the numbers they are: as text, 10 is before 9, and 2.50 is not 2.5
                return type_coerce(column, _DecimalText()).collate(_DECIMALS)
            return column

        # Of an embedded object, held as JSON, in which only these are as they are compared. That of a member of a
        # DiscriminatedUnion is its value, whichever it is of
        for name in path[1:]:
            column = column["v" if isinstance(name, Member) else name]
        arrow_type = self.__arrow_type(hint)
        for is_type, as_type in (
            (pa.types.is_string, "as_string"),
            (pa.types.is_integer, "as_integer"),
            (pa.types.is_floating, "as_float"),
            (pa.types.is_boolean, "as_boolean"),
            (pa.types.is_struct, "as_string"),  # To compare with None
        ):
            if arrow_type is not None and is_type(arrow_type):
                return getattr(column, as_type)()
        raise UnsupportedTypeError(
            f"{self!r} cannot query {'.'.join(path)}, a field of an embedded object: it is of type {arrow_type}"
        )

    def _check_types(self, types: set[type[Persistable]]):
        for typ in types - self.__checked:
            with self.__engine.begin() as conn:
                self.__latest.create(conn, checkfirst=True)
                self.__schemas.create(conn, checkfirst=True)
                self.__check_schema(conn, typ)
            self.__checked.add(typ)

    def __check_schema(self, conn: Connection, typ: type[Persistable]):
        """
        On this store's first write of typ: creates its table, else, unless typ is of the latest schema recorded for
        it, or of one recorded earlier (an earlier version of itself, which may write, but not over what a later one
        has), checks that it holds every field persisted and can read the objects persisted, adds the columns of
        fields added since they were written, and records its schema
        """
        table, schemas = self.__table(typ), self.__schemas
        self.__columns.pop(typ, None)  # As now, e.g. if since changed by another store
        schema = self._json_schema(typ)
        if (persisted := self.__persisted(conn, typ)) is None:
            table.create(conn)
        else:
            recorded = conn.scalars(
                select(schemas.c._schema)
                .where(schemas.c._type == table.name)
                .order_by(schemas.c._recorded.desc())
            ).all()
            if recorded[:1] == [schema]:
                return
            if schema in recorded:
                self.__earlier.add(typ)
                return

            dialect = conn.dialect
            problems = [
                f"{c.name} is {ours}, but {theirs} when persisted"
                for c in table.columns
                if c.name in persisted
                and (ours := c.type.compile(dialect))
                != (theirs := persisted[c.name].compile(dialect))
            ] + [f"{c} has been removed" for c in persisted if c not in table.c]
            if problems:
                raise IncompatibleSchemaError(
                    f"{typ.__qualname__}: {'; '.join(problems)}"
                )

            def latest(table: Table, columns: Sequence[ColumnElement]) -> Select:
                return select(*columns).order_by(table.c._entry_time.desc()).limit(1)

            for result in self.__records(conn, typ, latest):
                try:
                    record = self._validate(
                        typ, result, ReferenceResolver(resolve=False)
                    )
                except ValidationError as e:
                    raise IncompatibleSchemaError(
                        f"{typ.__qualname__} cannot read its latest object: {e}"
                    ) from None
                # Within JSON columns, which have no schema to compare: only this object's fields
                if removed := self.__lost(result, record):
                    raise IncompatibleSchemaError(
                        f"{typ.__qualname__}: {'; '.join(f'{r} has been removed' for r in removed)}"
                    )

            operations = Operations(MigrationContext.configure(conn))
            for c in table.columns:
                if c.name not in persisted:
                    operations.add_column(
                        table.name, Column(c.name, c.type), schema=self.__schema
                    )
            self.__columns.pop(typ)

        conn.execute(
            insert(schemas),
            {
                "_type": table.name,
                "_recorded": dt.datetime.now(dt.UTC),
                "_schema": schema,
            },
        )

    @staticmethod
    def __lost(result: bytes, record: _DataRecord) -> list[str]:
        """The fields of a result which are not of the record it was validated as, or which its row holds besides"""
        persisted = loads(result)
        unknown = persisted.pop(_UNKNOWN, ())
        # As JSON, as persisted is, with what it references as ids
        read = type_adapter(type(record)).dump_python(
            record, mode="json", context={COLLECTOR: ReferenceCollector()}
        )
        return [*unknown, *dict.fromkeys(_lost(persisted, read))]

    def _unknown(
        self, typ: type[Persistable], result: Any, record: _DataRecord
    ) -> Iterable[str]:
        # Only an earlier version of a type can lack what is persisted
        return self.__lost(result, record) if typ in self.__earlier else ()

    def _write(
        self,
        batches: Sequence[tuple[type[Persistable], list[dict[str, Any]]]],
        entry_time: dt.datetime,
        expected: Mapping[PersistableId, dt.datetime | None],
        events: Sequence[dict[str, Any]] = (),
    ):
        try:
            # Atomic: all the records are written, or, e.g. if any conflict, none. So the batches' order is immaterial
            with self.__engine.begin() as conn:
                if events:
                    if not self.__has_events:
                        self.__events.create(conn, checkfirst=True)
                    conn.execute(insert(self.__events), list(events))
                ids = [r["_object_id"] for _, rs in batches for r in rs]
                self.__set_latest(
                    conn, ids, entry_time, {str(i): v for i, v in expected.items()}
                )
                for typ, records in batches:
                    table = self.__table(typ)
                    conn.execute(insert(table), [self.__row(table, r) for r in records])
            self.__has_events = self.__has_events or bool(events)
        except IntegrityError as e:
            # A key already present, e.g. an object first written concurrently
            raise WriteConflictError(f"Written concurrently: {e.orig}") from None

    def __set_latest(
        self,
        conn: Connection,
        ids: list[str],
        entry_time: dt.datetime,
        expected: Mapping[str, dt.datetime | None],
    ):
        """
        Sets the objects' latest versions, if those expected: a compare-and-set, atomic in any database. Also if not
        expected (i.e. forcing an overwrite), only if earlier than entry_time: a version written since this write
        began would otherwise remain the latest
        """
        latest = self.__latest
        key, version = latest.c._object_id, latest.c._entry_time

        replaced = {i: v for i, v in expected.items() if v is not None}
        unchecked = [i for i in ids if i not in expected]
        # A statement for each so many ids, as a database takes only so many parameters
        existing = {
            i
            for some in batched(unchecked, _MOST_IDS)
            for i in conn.scalars(select(key).where(key.in_(some)))
        }
        matching = [
            *(key.in_(some) for some in batched(existing, _MOST_IDS)),
            *(
                tuple_(key, version).in_(some)
                for some in batched(replaced.items(), _MOST_IDS)
            ),
        ]
        updated = sum(
            conn.execute(
                update(latest)
                .where(match, version < entry_time)
                .values(_entry_time=entry_time)
            ).rowcount
            for match in matching
        )
        if updated != len(existing) + len(replaced):
            current = (
                row
                for some in batched([*replaced, *existing], _MOST_IDS)
                for row in conn.execute(
                    select(key, version).where(key.in_(some), version != entry_time)
                )
            )
            raise WriteConflictError(
                "; ".join(
                    f"{i} was written at {t}, during this write" for i, t in current
                )
            )

        if new := [i for i in ids if expected.get(i) is None and i not in existing]:
            # Raises IntegrityError if any has since been written
            conn.execute(
                insert(latest),
                [{"_object_id": i, "_entry_time": entry_time} for i in new],
            )
