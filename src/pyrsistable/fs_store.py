import datetime as dt
import os
import warnings
from base64 import b64decode
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from enum import Enum, auto
from functools import wraps
from itertools import pairwise
from pathlib import PurePosixPath
from types import NoneType, UnionType
from typing import TYPE_CHECKING, Any, Union, get_args, get_origin
from urllib.parse import quote
from uuid import uuid4

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
from fsspec import url_to_fs
from fsspec.implementations.local import LocalFileSystem
from orjson import dumps, loads
from pydantic import ValidationError
from pydantic_addons import AS_STRUCT, DiscriminatedMarker, tag

from . import sharepoint
from .arrow import (
    ArrowConverter,
    UnsupportedTypeError,
    holds_tuples,
    python_value,
    python_values,
)
from .event import COLUMNS as EVENT_COLUMNS
from .held_in_arrow import Held, held
from .persistable import Persistable
from .persistable_id import PersistableId
from .persistable_store import IncompatibleSchemaError, WriteConflictError
from .persistable_store_base import (
    PersistableStoreBase,
    _check_json,
    _DataRecord,
    _lost,
)
from .reference import (
    COLLECTOR,
    RESOLVER,
    ReferenceCollector,
    ReferenceResolver,
    _Reference,
)
from .type_registry import TypeRegistry
from .typed_cache import type_adapter

if TYPE_CHECKING:
    import sqlalchemy as sa

    from .query import Select


def persistable_arrow_converter() -> ArrowConverter:
    """An ArrowConverter for Persistables, handling Reference and DiscriminatedUnion. Add handlers for your own types"""

    def union(_: ArrowConverter, hint: Any, __: tuple[Any, ...]) -> None:
        # Only T | None is supported (by ArrowConverter): point to the alternatives
        if (
            get_origin(hint) in (Union, UnionType)
            and len(members := set(get_args(hint)) - {NoneType}) > 1
        ):
            persistable = all(
                isinstance(m, type) and issubclass(m, Persistable) for m in members
            )
            raise UnsupportedTypeError(
                f"Unsupported union {hint}: only T | None is supported. "
                f"Use {'Reference[...] or ' if persistable else ''}DiscriminatedUnion[...] instead"
            )

    def reference(
        _: ArrowConverter, __: Any, metadata: tuple[Any, ...]
    ) -> pa.DataType | None:
        # Persisted as its object id
        return pa.string() if any(isinstance(m, _Reference) for m in metadata) else None

    def discriminated_union(
        converter: ArrowConverter, hint: Any, metadata: tuple[Any, ...]
    ) -> pa.DataType | None:
        # A struct of a nullable field per member, named by its tag: as pydantic-addons writes one, AS_STRUCT
        if (members := _members(hint, metadata)) is None:
            return None
        return pa.struct([(t, converter.arrow_type(m)) for t, m in members.items()])

    converter = ArrowConverter()
    converter.add_handler(union)  # Added first, so checked after the others
    converter.add_handler(reference)
    converter.add_handler(discriminated_union)
    return converter


_ARROW_CONVERTER = persistable_arrow_converter()
_SCHEMA_SUFFIX = ".jsonschema"
# Files of at least this many bytes are left as they are by compact: which would otherwise write all of a type's
# again, each time
_COMPACTED = 1 << 28


def _again[**P, T](read: Callable[P, T]) -> Callable[P, T]:
    """A read which is made again if a file could not be read: as of one deleted since it was listed, which compact
    does of those it has merged. Their records are then in another, which is listed anew. It is also made again,
    after a wait, while SharePoint refuses a request of it for there having been too many"""

    @wraps(read)
    def reading(*args: P.args, **kwargs: P.kwargs) -> T:
        def once() -> T:
            return read(*args, **kwargs)

        try:
            return sharepoint.patiently(once)
        except (duckdb.IOException, FileNotFoundError) as e:
            if sharepoint.refused(e):
                raise  # Having been waited for already
            return sharepoint.patiently(once)

    return reading


# The folder of a store's table of events (see event), and the types of the table's columns which are not text.
# Within it is a folder for each class of subject, so that reading one class's events lists and opens only its files
_EVENTS = "_events"
_EVENT_TYPES = {
    "number": pa.int64(),
    "row": pa.int32(),
    "_effective_time": pa.timestamp("us", "UTC"),
    "_entry_time": pa.timestamp("us", "UTC"),
}
_EVENT_SCHEMA = pa.schema(
    [(name, _EVENT_TYPES.get(name, pa.string())) for name in EVENT_COLUMNS]
)


def _event_folder(timeline_type: str) -> str:
    # Named as hive names a partition, which is how Delta names it too
    return f"timeline_type={quote(timeline_type, safe='')}"


def _filename(entry_time: dt.datetime) -> str:
    # Unique, as concurrent writers may share an entry time. Not ":", which some file systems disallow
    return f"{entry_time.isoformat().replace(':', '~')}-{uuid4().hex[:8]}"


def _entry_time(filename: str) -> dt.datetime:
    # Of a file named by _filename, with an extension
    return dt.datetime.fromisoformat(filename.rpartition("-")[0].replace("~", ":"))


# The duckdb types which read, from JSON, values of the Arrow types which Parquet holds them as
_READ_FROM_JSON = {
    pa.string(): "VARCHAR",
    pa.bool_(): "BOOLEAN",
    pa.int8(): "TINYINT",
    pa.int16(): "SMALLINT",
    pa.int32(): "INTEGER",
    pa.int64(): "BIGINT",
    pa.float32(): "FLOAT",
    pa.float64(): "DOUBLE",
    pa.date32(): "DATE",
    pa.time64("us"): "TIME",
}


def _read_from_json(arrow_type: pa.DataType, within: bool = False) -> str | None:
    """The duckdb type which reads, from JSON, a value which Parquet holds as arrow_type: within a collection, if
    within. None if JSON holds such a value as something duckdb does not read as it. That is a duration, bytes, a tuple
    of given items, and a collection of anything but plain values: whose own order could not be told"""
    if (read_as := _READ_FROM_JSON.get(arrow_type)) is not None:
        return read_as
    if pa.types.is_decimal(arrow_type):
        return f"DECIMAL({arrow_type.precision}, {arrow_type.scale})"
    if pa.types.is_timestamp(arrow_type):
        return "TIMESTAMPTZ" if arrow_type.tz else "TIMESTAMP"
    if within:
        return None
    if pa.types.is_list(arrow_type):
        item = _read_from_json(arrow_type.value_type, within=True)
        return item and f"{item}[]"
    if pa.types.is_map(arrow_type):
        key = _read_from_json(arrow_type.key_type, within=True)
        item = _read_from_json(arrow_type.item_type, within=True)
        return key and item and f"MAP({key}, {item})"
    return None


def _drop_absent(value: Any, arrow_type: pa.DataType, file_type: pa.DataType) -> Any:
    # Drops the struct fields of arrow_type absent from file_type, i.e. those added since the file was written, which
    # union_by_name and casting fill with nulls: pydantic then applies their defaults
    if value is None or arrow_type == file_type:
        return value
    if pa.types.is_struct(arrow_type):
        file_fields = {f.name: f.type for f in file_type}
        return {
            name: _drop_absent(v, arrow_type.field(name).type, file_fields[name])
            for name, v in value.items()
            if name in file_fields
        }
    if pa.types.is_map(arrow_type):
        return {
            k: _drop_absent(v, arrow_type.item_type, file_type.item_type)
            for k, v in value.items()
        }
    # A list: other types differing are incompatible, raised reading
    return [_drop_absent(v, arrow_type.value_type, file_type.value_type) for v in value]


def _differences(
    arrow_type: pa.DataType, file_type: pa.DataType, path: tuple[str, ...] = ()
) -> Iterator[tuple[tuple[str, ...], str | None]]:
    # (path, type change) of the fields removed (None), or whose types have changed. Added fields are compatible: their
    # defaults apply on reading
    if arrow_type == file_type:
        return
    if pa.types.is_struct(arrow_type) and pa.types.is_struct(file_type):
        fields = {f.name: f.type for f in arrow_type}
        for f in file_type:
            if f.name in fields:
                yield from _differences(fields[f.name], f.type, (*path, f.name))
            else:
                yield (*path, f.name), None
    elif pa.types.is_map(arrow_type) and pa.types.is_map(file_type):
        yield from _differences(arrow_type.key_type, file_type.key_type, (*path, "key"))
        yield from _differences(
            arrow_type.item_type, file_type.item_type, (*path, "value")
        )
    elif pa.types.is_list(arrow_type) and pa.types.is_list(file_type):
        yield from _differences(
            arrow_type.value_type, file_type.value_type, (*path, "item")
        )
    else:
        yield path, f"{arrow_type}, but {file_type} when persisted"


def _members(hint: Any, metadata: tuple[Any, ...]) -> dict[str, Any] | None:
    # The members of a DiscriminatedUnion, by their tags: None of any other hint, with its Annotated metadata
    if not any(isinstance(m, DiscriminatedMarker) for m in metadata):
        return None
    return {tag(member): member for member in get_args(hint)}


def _present(array: pa.Array, file_type: pa.DataType) -> pa.Array:
    # As _drop_absent, of an array: without the struct fields which its file has not, which casting filled with nulls
    if array.type == file_type:
        return array
    mask = array.is_null() if array.null_count else None
    if pa.types.is_struct(array.type):
        kept = [f for f in array.type if file_type.get_field_index(f.name) >= 0]
        arrays = [
            _present(array.field(f.name), file_type.field(f.name).type) for f in kept
        ]
        fields = [f.with_type(a.type) for f, a in zip(kept, arrays, strict=True)]
        return pa.StructArray.from_arrays(arrays, fields=fields, mask=mask)
    if pa.types.is_map(array.type):
        items = _present(array.items, file_type.item_type)
        return pa.MapArray.from_arrays(array.offsets, array.keys, items, mask=mask)
    values = _present(array.values, file_type.value_type)
    return pa.ListArray.from_arrays(array.offsets, values, mask=mask)


class _Row(dict):
    """A record read of a Parquet file, of a class which holds its own objects in Arrow tables: but for its _data,
    which is where it was read, at index of data. unknown is the fields which its file holds and its type lacks"""

    def __init__(
        self,
        record: dict[str, Any],
        data: pa.Array,
        index: int,
        file: str,
        unknown: list[str],
    ):
        super().__init__(record)
        self.data = data
        self.index = index
        self.file = file
        self.unknown = unknown


class _Holding(dict):
    """A record read of a Parquet file which holds fields its type lacks: unknown"""

    def __init__(self, record: dict[str, Any], unknown: list[str]):
        super().__init__(record)
        self.unknown = unknown


class RecordFormat(Enum):
    Json = auto()
    Parquet = auto()


class FSStore(PersistableStoreBase):
    def __init__(
        self,
        url: str,
        record_format: RecordFormat = RecordFormat.Parquet,
        arrow_converter: ArrowConverter | None = None,
        require_load_of_existing: bool = False,
    ):
        """arrow_converter: for Parquet, defaults to persistable_arrow_converter()"""
        super().__init__(require_load_of_existing)
        self.__record_format = record_format
        self._arrow = arrow_converter or _ARROW_CONVERTER
        fs: Any
        if url.startswith(f"{sharepoint.PROTOCOL}://"):
            # Read and written by DuckDB's sharepoint extension, whose connection has its credentials
            fs = sharepoint.SharepointFileSystem()
            root = fs._strip_protocol(url)
            self.__conn = sharepoint.connection()
            # Its files are kept track of, as only what changes is then asked for
            fs.remember(root)
        else:
            fs, root = url_to_fs(url)
            self.__conn = duckdb.connect()
        self._fs = fs
        # fsspec's paths are /-separated for every file system, including local ones on Windows
        self._root = PurePosixPath(root)
        # So that a time which a file holds without its time zone, as Spark writes one, is read as of UTC: not of
        # wherever this is. Of every cursor, which each have their own settings
        self.__conn.sql("SET GLOBAL TimeZone = 'UTC'")
        if not (self.__reads_sharepoint() or self.__reads_s3()):
            self.__conn.register_filesystem(self._fs)
        # Schemas of Parquet files by path, which are never rewritten
        self.__file_types: dict[str, pa.StructType] = {}
        # The fields which each Parquet file read, so compatible, holds and its type lacks
        self.__unknown: dict[tuple[type[Persistable], str], list[str]] = {}
        # Types whose schemas have been checked, on their first write. A redefined type is checked again
        self.__checked_types: set[type[Persistable]] = set()
        # Those of them which are earlier versions of themselves: of a schema recorded, but not the latest
        self.__earlier: set[type[Persistable]] = set()
        # How each class which holds its own objects in Arrow tables holds them: None of one which does not
        self.__held: dict[type[Persistable], Held | None] = {}

    @property
    def record_format(self) -> RecordFormat:
        return self.__record_format

    def __repr__(self) -> str:
        return f"FSStore({self._fs.unstrip_protocol(str(self._root))!r}, {self.record_format})"

    def __reads_s3(self) -> bool:
        """Has duckdb read S3 itself, if that is where the store is: several times faster than through fsspec, which
        asks of each file again and again. With the credentials and region which are in the environment, as s3fs
        has: not those of another endpoint, which is read through fsspec, as is any other file system"""
        protocols = self._fs.protocol
        if "s3" not in ((protocols,) if isinstance(protocols, str) else protocols):
            return False
        if getattr(self._fs, "endpoint_url", None):
            return False
        try:
            # Its extensions for S3 are installed when first used
            self.__conn.sql("CREATE SECRET (TYPE s3, PROVIDER credential_chain)")
        except duckdb.Error as e:
            warnings.warn(
                f"{self!r} is read through fsspec, which is slower, as duckdb cannot read S3 itself: {e}",
                stacklevel=3,
            )
            return False
        return True

    def __reads_sharepoint(self) -> bool:
        """Whether duckdb reads SharePoint itself, by its sharepoint extension, as the store's file system does"""
        return isinstance(self._fs, sharepoint.SharepointFileSystem)

    def _cursor(self) -> duckdb.DuckDBPyConnection:
        """A cursor to read with. What the file system remembers of its listings is forgotten, as it may be of before
        another process wrote: it would then refuse to open a file which it had not listed"""
        self._fs.invalidate_cache()
        return self.__conn.cursor()

    def _duckdb_path(self, path: str) -> str:
        # duckdb uses the registered filesystem for paths with its protocol, and its own for local paths (faster)
        return (
            path
            if isinstance(self._fs, LocalFileSystem)
            else self._fs.unstrip_protocol(path)
        )

    def __differences(
        self, typ: type[Persistable], file: str
    ) -> tuple[list[str], list[str]]:
        """Of a Parquet file of typ: the fields whose types have changed, and those which typ lacks"""
        arrow_type = pa.struct(self._arrow.arrow_schema(self.record_type(typ)))
        changed, unknown = [], []
        for path, change in _differences(arrow_type, self._file_type(file)):
            if change is None:
                unknown.append(".".join(path))
            else:
                changed.append(f"{'.'.join(path)} is {change}")
        return changed, unknown

    def _file_type(self, path: str) -> pa.StructType:
        if (file_type := self.__file_types.get(path)) is None:
            file_type = self.__file_types[path] = pa.struct(self.__noted(path)[path][0])
        return file_type

    def __noted(self, *paths: str) -> dict[str, tuple[pa.Schema, str | None]]:
        """The Arrow schema of each of some Parquet files, and the note of it which pyarrow leaves in a file it
        writes: without which some types, such as a duration, are not told from what Parquet stores them as. duckdb
        reads the notes from the ends of the files alone, all in one go. A file which another writer wrote may have
        none: its schema is then as pyarrow reads the file"""
        named = {self._duckdb_path(p): p for p in paths}
        notes = self.__ask(
            "SELECT file_name, value FROM parquet_kv_metadata(?) WHERE key = 'ARROW:schema'",
            list(named),
        )
        # By the name duckdb gives a file back by, which is the name it was given: but one file needs no telling
        noted = {name: note.decode() for name, note in notes}
        if len(named) == 1 and notes:
            noted = {next(iter(named)): notes[0][1].decode()}
        return {
            path: (
                pa.ipc.read_schema(pa.BufferReader(b64decode(noted[name]))),
                noted[name],
            )
            if name in noted
            else (pq.read_schema(path, filesystem=self._fs), None)
            for name, path in named.items()
        }

    def __ask(self, statement: str, *params: Any) -> list[tuple]:
        """What duckdb answers one statement with. It is asked again, after a wait, while SharePoint refuses a
        request it makes for there having been too many"""

        def ask() -> list[tuple]:
            with self.__conn.cursor() as conn:
                return conn.execute(statement, list(params)).fetchall()

        return sharepoint.patiently(ask)

    def __target(self, path: str) -> str:
        """A file for duckdb to write, as it is named in a COPY statement"""
        return "'" + self._duckdb_path(path).replace("'", "''") + "'"

    @property
    def __whole(self) -> str:
        """The option by which duckdb writes a local file under another name until it is whole, which no read
        lists. Elsewhere a file is not there until it has all been sent"""
        return ", USE_TMP_FILE true" if isinstance(self._fs, LocalFileSystem) else ""

    def _put(self, path: str, data: bytes):
        """Writes a file. Elsewhere than on a local disk, by duckdb: as it reads them, so by the same route and with
        the same credentials"""
        if isinstance(self._fs, LocalFileSystem):
            # Straight to the disk, which is quicker than by duckdb. By another name until it is whole, which no
            # read lists
            partial = f"{path}.tmp"
            with open(partial, "wb") as file:
                file.write(data)
            os.replace(partial, path)
            return
        self.__ask(
            f"COPY (SELECT ?::BLOB) TO {self.__target(path)} (FORMAT blob)", data
        )

    def _get(self, path: str) -> bytes:
        """Reads a file whole, by duckdb"""
        return self.__ask("SELECT content FROM read_blob(?)", self._duckdb_path(path))[
            0
        ][0]

    def _list(self, pattern: str) -> list[str]:
        """The files which match a pattern, as duckdb names them"""
        if self.__reads_sharepoint():
            # Its sharepoint extension lists every folder from the top of the drive down to find what a glob
            # matches, where the store's file system keeps a list of the store's files
            return [self._duckdb_path(f) for f in self._fs.glob(pattern)]
        with self._cursor() as conn:
            found = conn.execute(
                "SELECT file FROM glob(?)", [self._duckdb_path(pattern)]
            ).fetchall()
        return sorted(f for (f,) in found)

    def _directory(self, typ: type[Persistable]) -> PurePosixPath:
        # Store root / TypeRegistry root / registered name
        registry = TypeRegistry[Persistable]()
        return self._root / registry.root(typ) / registry.registered_name(typ)

    def _source(self, typ: type[Persistable]) -> str | list[str]:
        """What duckdb reads of typ: a glob of its files, or the files, of which there may be none"""
        extension = "parquet" if self.record_format is RecordFormat.Parquet else "json"
        files = f"{self._directory(typ)!s}/**/*.{extension}"
        if self.__reads_sharepoint():
            # Given to duckdb by name: see _list
            return self._list(files)
        return self._duckdb_path(files)

    def _event_source(self, timeline_type: str) -> str | list[str]:
        """What duckdb reads of the events of one class of subject: a glob of their files, or the files, of which
        there may be none"""
        extension = "parquet" if self.record_format is RecordFormat.Parquet else "json"
        files = f"{self._root}/{_EVENTS}/{_event_folder(timeline_type)}/*.{extension}"
        if self.__reads_sharepoint():
            return self._list(files)
        return self._duckdb_path(files)

    def _put_events(self, events: Sequence[dict[str, Any]], entry_time: dt.datetime):
        """Stores rows of events: those of each class of subject as a file of their own, as the records of a type
        are"""
        by_type: dict[str, list[dict[str, Any]]] = {}
        for row in events:
            by_type.setdefault(row["timeline_type"], []).append(row)
        for timeline_type, rows in by_type.items():
            directory = self._root / _EVENTS / _event_folder(timeline_type)
            self._fs.makedirs(directory, exist_ok=True)
            path = directory / _filename(entry_time)
            if self.record_format is RecordFormat.Parquet:
                written = pa.BufferOutputStream()
                pq.write_table(pa.Table.from_pylist(rows, _EVENT_SCHEMA), written)
                self._put(f"{path}.parquet", written.getvalue().to_pybytes())
            else:
                self._put(f"{path}.json", dumps(rows))

    def _check_events(self, events: Sequence[dict[str, Any]]):
        """Raises WriteConflictError if a timeline already has an event of the number of one of these, i.e. another
        writer has added an event to it since this one read it"""
        from . import fold  # Lazily: it needs sqlalchemy

        numbers: dict[tuple[str, str], set[tuple[str, int]]] = {}
        for row in events:
            if row["row"] == 0:
                of = row["timeline_type"], row["state_type"]
                numbers.setdefault(of, set()).add((row["timeline_name"], row["number"]))
        for (timeline_type, state_type), wanted in numbers.items():
            names, of_events = (sorted(set(each)) for each in zip(*wanted, strict=True))
            timelines = timeline_type, state_type, names
            found = self._events(
                lambda table, timelines=timelines, of_events=of_events: fold.numbered(
                    table, timelines, of_events
                ),
                timeline_type,
            )
            if clashes := sorted(wanted & set(found)):
                raise WriteConflictError(
                    "Written concurrently: "
                    + "; ".join(
                        f"{state_type} of {timeline_type}/{name} already has an event numbered {number}"
                        for name, number in clashes
                    )
                )

    def _events(
        self, query: "Callable[[sa.FromClause], sa.Executable]", timeline_type: str
    ) -> list[tuple]:
        # Lazily, as for queries
        import sqlalchemy as sa

        from .query import duckdb_sql

        if not (source := self._event_source(timeline_type)):
            return []
        kinds = {
            pa.int64(): sa.BigInteger(),
            pa.int32(): sa.Integer(),
            pa.bool_(): sa.Boolean(),
            pa.string(): sa.Text(),
        }
        columns = [
            sa.column(f.name, kinds.get(f.type, sa.TIMESTAMP(timezone=True)))
            for f in _EVENT_SCHEMA
        ]
        if self.record_format is RecordFormat.Parquet:
            read = sa.func.read_parquet(source)
        else:
            # As the types Parquet holds them as
            as_duckdb = {pa.int64(): "BIGINT", pa.int32(): "INTEGER", pa.bool_(): "BOOLEAN", pa.string(): "VARCHAR"}  # fmt: skip
            types = ", ".join(
                f"'{f.name}': '{as_duckdb.get(f.type, 'TIMESTAMPTZ')}'"
                for f in _EVENT_SCHEMA
            )
            read = sa.func.read_json(
                source, sa.text("format = 'array'"), sa.text(f"columns = {{{types}}}")
            )
        held = read.table_valued(*columns)
        # Times with their zone, as UTC: in a file written by Spark (e.g. by Databricks) they have none, and duckdb
        # then reads every file's times without one
        events = sa.select(
            *(
                sa.cast(c, c.type).label(c.name)
                if isinstance(c.type, sa.TIMESTAMP)
                else c
                for c in held.columns
            )
        ).subquery("events")
        sql, params = duckdb_sql(query(events))  # pyright: ignore[reportArgumentType]
        try:
            with self._cursor() as conn:
                found = conn.sql(sql, params=params).to_arrow_table()
        except duckdb.IOException:
            # No events have been written, unless there are files which cannot be read
            if not isinstance(source, str) or self._list(source):
                raise
            return []
        return list(zip(*(column.to_pylist() for column in found.columns), strict=True))

    def _files(self, typ: type[Persistable]) -> list[str]:
        """The Parquet files of typ"""
        return self._list(f"{self._directory(typ)}/**/*.parquet")

    def _queried(
        self, column: "sa.ColumnElement", path: tuple[str, ...], hint: Any
    ) -> "sa.ColumnElement":
        """column, of the field at path, whose type hint is hint, as a query compares it"""
        return column

    def __holds(self, typ: type[Persistable]) -> Held | None:
        """How typ holds its own objects in Arrow tables, if it does and they are stored as Parquet"""
        if self.record_format is not RecordFormat.Parquet:
            return None
        try:
            return self.__held[typ]
        except KeyError:
            found = self.__held[typ] = held(typ, self._arrow)
            return found

    def _referenced(self, obj: Persistable) -> Mapping[str, Any] | None:
        holds = self.__holds(type(obj))
        return holds and holds.referenced(obj)

    def _table(self, typ: type[Persistable], records: list[dict[str, Any]]) -> pa.Table:
        """The records of typ, as _serialise returns them, as Parquet holds them"""
        schema = self._arrow.arrow_schema(self.record_type(typ))

        def column(f: pa.Field) -> pa.Array:
            # A column at a time, each of values of one type: converted as that needs, and not as a record does
            values = [r[f.name] for r in records]
            return pa.array(self._arrow.arrow_value(values, pa.list_(f.type)), f.type)

        if (holds := self.__holds(typ)) is None:
            return pa.table([column(f) for f in schema], schema=schema)
        # Each holds its object, which the class makes the data of: the rest is as of any record
        data = holds.data(
            [r["_data"] for r in records], [r["_referenced"] for r in records]
        )
        columns = [data if f.name == "_data" else column(f) for f in schema]
        return pa.table(columns, schema=schema)

    @_again
    def __query(
        self,
        conn: duckdb.DuckDBPyConnection,
        typ: type[Persistable],
        where: str,
        params: list[Any],
    ) -> list[dict[str, Any]] | list[str]:
        """Records of typ, as _read returns them, meeting where, a condition on {object_id}, {effective_time} and
        {entry_time}"""
        parquet = self.record_format is RecordFormat.Parquet
        if not (files := self._source(typ)):
            return []
        if parquet:
            select, source = (
                "*",
                "read_parquet(?, union_by_name = true, filename = true)",
            )
            columns = {
                f: f"_{f}" for f in ("object_id", "effective_time", "entry_time")
            }
        else:
            # Raw JSON: pydantic validates it, rather than duckdb inferring (and merging) a schema across records
            select, source = "json", "read_json_objects(?, format = 'array')"
            columns = {"object_id": "json->>'$._object_id'"} | {
                f: f"(json->>'$._{f}')::TIMESTAMPTZ"
                for f in ("effective_time", "entry_time")
            }

        try:
            relation = conn.sql(
                f"SELECT {select} FROM {source} WHERE {where.format(**columns)}",
                params=[files, *params],
            )
        except duckdb.IOException:
            if not isinstance(files, str) or self._list(files):
                raise  # Not because nothing of this type has been persisted, e.g. a file could not be opened
            return []

        if not parquet:
            return [row for (row,) in relation.fetchall()]

        # Cast to the schema written: duckdb returns e.g. durations as integers and timestamps in its own time zone
        schema = self._arrow.arrow_schema(self.record_type(typ))
        table = relation.to_arrow_table()
        # Columns in no file, i.e. added to ObjectRecord since they were written, as nulls: dropped by _drop_absent
        columns = {
            f.name: table[f.name]
            if f.name in table.column_names
            else pa.nulls(len(table), f.type)
            for f in schema
        }
        filenames = table["filename"].to_pylist()
        # Before casting, which would convert values whose types have changed
        # By the type as well as the file: a type which has been redefined is compared with the file afresh
        for f in {f for f in filenames if (typ, f) not in self.__unknown}:
            changed, unknown = self.__differences(typ, f)
            if changed:
                raise IncompatibleSchemaError(
                    f"{typ.__qualname__} cannot read {f}: {'; '.join(changed)}"
                )
            self.__unknown[typ, f] = unknown
            if unknown:
                # E.g. added by a later version of the type
                warnings.warn(
                    f"Ignoring {', '.join(unknown)}, which {typ.__qualname__} lacks",
                    stacklevel=2,
                )

        read = pa.table(columns).cast(schema)
        # Of a class which holds its own objects in Arrow tables, the data is left as read: for it to make them of
        data = None
        if self.__holds(typ) is not None:
            data = read.column("_data").combine_chunks()
            read = read.drop_columns(["_data"])
        records: list[Any] = python_values(read)

        record_type = pa.struct(read.schema)
        # Of the fields read: so that a file which has them all is told to at once
        file_types = {
            f: pa.struct(
                [of for of in self._file_type(f) if of.name in read.schema.names]
            )
            for f in set(filenames)
        }
        records = [
            _drop_absent(r, record_type, file_types[f])
            for r, f in zip(records, filenames, strict=True)
        ]
        if holds_tuples(record_type):
            records = [python_value(r, record_type) for r in records]
        if data is not None:
            return [
                _Row(r, data, index, f, self.__unknown[typ, f])
                for index, (r, f) in enumerate(zip(records, filenames, strict=True))
            ]
        if any(self.__unknown[typ, f] for f in set(filenames)):
            records = [
                _Holding(r, unknown) if (unknown := self.__unknown[typ, f]) else r
                for r, f in zip(records, filenames, strict=True)
            ]
        return records

    def _read(
        self,
        by_type: dict[type[Persistable], set[PersistableId]],
        effective_time: dt.datetime,
        entry_time: dt.datetime,
        every: bool = False,
    ) -> dict[type[Persistable], list[dict[str, Any]] | list[str]]:
        """Raw JSON strings for RecordFormat.Json, else python objects"""
        latest = "{object_id} IN (SELECT unnest(?)) AND {effective_time} <= ? AND {entry_time} <= ?"
        if not every:
            latest += " QUALIFY row_number() OVER (PARTITION BY {object_id} ORDER BY {entry_time} DESC) = 1"
        # A cursor per read, as reads may run concurrently (see ReadBatch), which a connection does not support
        with self._cursor() as conn:
            return {
                typ: self.__query(
                    conn,
                    typ,
                    latest,
                    [[str(i) for i in ids], effective_time, entry_time],
                )
                for typ, ids in by_type.items()
            }

    @_again
    def _query(
        self, statement: "Select", effective_time: dt.datetime, entry_time: dt.datetime
    ) -> list[str]:
        # Lazily: queries need sqlalchemy, which FSStore otherwise does not
        import sqlalchemy as sa

        from .query import (
            ComparedAsJson,
            Member,
            _held,
            _unwrapped,
            build,
            duckdb_sql,
        )

        parquet = self.record_format is RecordFormat.Parquet
        # Whether to ask, before the query, what is persisted of each type it is of: see below
        ask = False
        # Of the _data of each type's records, if asked and Parquet: the fields persisted, in any file
        data_types: dict[type, pa.StructType] = {}

        with self._cursor() as conn:

            def run(query: "sa.Select") -> duckdb.DuckDBPyRelation:
                sql, params = duckdb_sql(query)
                return conn.sql(sql, params=params)

            def records(typ: type[Persistable]) -> "sa.FromClause | None":
                if not (source := self._source(typ)):
                    return None

                def of_parquet(*more: str) -> "sa.FromClause":
                    read = sa.func.read_parquet(source, sa.text("union_by_name = true"))
                    return read.table_valued(
                        "_object_id", "_effective_time", "_entry_time", "_data", *more
                    )

                if parquet:
                    persisted = of_parquet("_active")
                else:
                    # Each record as the JSON it is, of which duckdb reads only what a query asks of it: see field
                    (json,) = (
                        sa.func.read_json_objects(source, sa.text("format = 'array'"))
                        .table_valued("json")
                        .c
                    )
                    persisted = sa.select(
                        sa.func.json_extract_string(json, "$._object_id").label(
                            "_object_id"
                        ),
                        *(
                            sa.cast(
                                sa.func.json_extract_string(json, f"$.{name}"),
                                sa.TIMESTAMP(timezone=True),
                            ).label(name)
                            for name in ("_effective_time", "_entry_time")
                        ),
                        sa.func.json_extract(json, "$._data").label("_data"),
                        # Null if written before records had it
                        sa.cast(
                            sa.func.json_extract(json, "$._active"), sa.Boolean
                        ).label("_active"),
                    ).subquery()
                if not ask:
                    return persisted
                try:
                    every = sa.select(sa.literal_column("*")).select_from(persisted)
                    schema = run(every.limit(0)).to_arrow_table().schema
                except duckdb.IOException:
                    if not isinstance(source, str) or self._list(source):
                        raise
                    return None
                data_types[typ] = schema.field("_data").type
                if "_active" not in schema.names:
                    # Every file was written before records had it
                    return of_parquet()
                return persisted

            def field(
                latest: "sa.FromClause", typ: type, path: tuple[str, ...], hint: Any
            ) -> "sa.ColumnElement":
                column = latest.c._data
                if not parquet:
                    # Read from the JSON as the type Parquet would hold. Of a member of a DiscriminatedUnion, it is
                    # within its value, whichever it is of
                    names = ("v" if isinstance(name, Member) else name for name in path)
                    held = _held(hint)
                    extracted = sa.func.json_extract(
                        column,
                        sa.literal(
                            "$." + ".".join(f'"{name}"' for name in names),
                            literal_execute=True,
                        ),
                    )
                    # JSON holds a set as its items happened to be written. They are put in order, as those of what
                    # it is compared with are
                    is_set = get_origin(_unwrapped(hint)[0]) in (
                        set,
                        frozenset,
                        AbstractSet,
                    )
                    try:
                        arrow_type = self._arrow.arrow_type(hint)
                    except UnsupportedTypeError:
                        # Which Parquet could not hold: compared as the JSON it is, but for None, which is null
                        whole = sa.func.json(extracted)
                        if is_set:
                            # Each item as its JSON, by which they are ordered: see query.as_json_holds
                            items = sa.func.json_transform(
                                extracted, sa.literal('["JSON"]', literal_execute=True)
                            )
                            whole = sa.func.to_json(sa.func.list_sort(items))
                        null = sa.literal("null", literal_execute=True)
                        return sa.type_coerce(
                            sa.func.nullif(whole, null), ComparedAsJson()
                        )
                    if held.types and not held.reference:
                        read_as = "VARCHAR"  # An object: compared only with None
                    elif (read_as := _read_from_json(arrow_type)) is None:
                        raise UnsupportedTypeError(
                            f"{self!r} cannot query {'.'.join(path)}: it is of type {arrow_type}, which JSON "
                            "holds otherwise"
                        )
                    read = sa.func.json_transform(
                        extracted, sa.literal(f'"{read_as}"', literal_execute=True)
                    )
                    # In the order Parquet holds them in, and so that of what they are compared with: a map by its
                    # keys, and a set by its items
                    if pa.types.is_map(arrow_type):
                        entries = sa.func.list_sort(sa.func.map_entries(read))
                        return sa.func.map_from_entries(entries)
                    return sa.func.list_sort(read) if is_set else read
                data_type = data_types.get(typ)
                for name in path:
                    if data_type is not None:
                        if data_type.get_field_index(name) < 0:
                            return sa.null()  # Added since any was written
                        data_type = data_type.field(name).type
                    column = sa.func.struct_extract(column, name)
                return self._queried(column, path, hint)

            # First as if objects of every type are persisted, each with every field compared: as is usual, and is
            # one statement. If duckdb refuses that, what is persisted is asked first, with a statement for each type
            while True:
                try:
                    query = build(
                        statement,
                        records,
                        field,
                        self._arrow,
                        effective_time,
                        entry_time,
                    )
                    return (
                        [] if query is None else [i for (i,) in run(query).fetchall()]
                    )
                except (duckdb.BinderException, duckdb.IOException):
                    if ask:
                        raise
                    ask = True

    def _serialise(
        self, record: _DataRecord, context: dict[str, Any]
    ) -> dict[str, Any]:
        parquet = self.record_format is RecordFormat.Parquet
        adapter = type_adapter(type(record))
        if not parquet:
            # Checked in python mode, as JSON mode has already written them as null
            _check_json(adapter.dump_python(record, context=context))
        return adapter.dump_python(
            record,
            mode="python" if parquet else "json",
            context={**context, AS_STRUCT: parquet},
        )

    def _validate_all(
        self,
        typ: type[Persistable],
        results: Sequence[Any],
        resolver: ReferenceResolver,
    ) -> Sequence[_DataRecord]:
        holds = self.__holds(typ)
        if (
            holds is None
            or not resolver.resolve
            or not all(isinstance(r, _Row) for r in results)
        ):
            return super()._validate_all(typ, results, resolver)

        # Those read together, of one file, are made together: of its fields, so that the rest take their defaults
        together: dict[tuple[int, str], list[int]] = {}
        for at, row in enumerate(results):
            together.setdefault((id(row.data), row.file), []).append(at)
        record_type = self.record_type(typ)
        records: list[Any] = [None] * len(results)
        for (_, file), found in together.items():
            rows: list[_Row] = [results[at] for at in found]
            data = rows[0].data.take(pa.array([row.index for row in rows], pa.int64()))
            data = _present(data, self._file_type(file).field("_data").type)
            objects = holds.objects(data, resolver.get)
            for at, row, obj in zip(found, rows, objects, strict=True):
                records[at] = record_type(**row, _data=obj)
        return records

    def __plain(self, typ: type[Persistable], row: _Row) -> dict[str, Any]:
        """A record whose data is left as read, as any other is read: for pydantic to validate"""
        data_type = pa.struct(self._arrow.arrow_schema(typ))
        (data,) = python_values(row.data.slice(row.index, 1))
        data = _drop_absent(
            data, data_type, self._file_type(row.file).field("_data").type
        )
        if holds_tuples(data_type):
            data = python_value(data, data_type)
        return {**row, "_data": data}

    def _validate(
        self, typ: type[Persistable], result: Any, resolver: ReferenceResolver
    ) -> _DataRecord:
        if isinstance(result, _Row):
            result = self.__plain(typ, result)
        if self.record_format is RecordFormat.Parquet:
            return super()._validate(typ, result, resolver)
        return type_adapter(self.record_type(typ)).validate_json(
            result, context={RESOLVER: resolver}, by_name=True
        )

    def _ids(self, result: Any) -> tuple[str, Iterable[str]]:
        if self.record_format is RecordFormat.Parquet:
            return super()._ids(result)
        return super()._ids(loads(result))

    def _check_types(self, types: set[type[Persistable]]):
        for typ in types - self.__checked_types:
            self.__check_schema(typ)
            self.__checked_types.add(typ)

    def __check_schema(self, typ: type[Persistable]):
        """On this store's first write of typ, unless of the latest schema recorded for it (in a file in its directory).
        Of a schema recorded earlier, it is an earlier version of itself, which may write, but not over what a later one
        has. Else it is a new one: which must hold every field persisted, as it is checked to, and its schema recorded
        """
        directory = self._directory(typ)
        schema = self._json_schema(typ)
        versions = self._list(f"{directory}/*{_SCHEMA_SUFFIX}")
        recorded = (loads(self._get(v)) for v in reversed(versions))
        if next(recorded, None) == schema:
            return
        if schema in recorded:
            self.__earlier.add(typ)
            return

        parquet = self.record_format is RecordFormat.Parquet
        files = self._files(typ) if parquet else ()
        if problems := {
            p
            for f in files
            for changed, unknown in [self.__differences(typ, f)]
            for p in (*changed, *(f"{u} has been removed" for u in unknown))
        }:
            raise IncompatibleSchemaError(
                f"{typ.__qualname__}: {'; '.join(sorted(problems))}"
            )

        # The latest object written under each schema (or before the first recorded): if any is, which the files of
        # Parquet have said already, as listing them again is slow where they are far away
        starts = [_entry_time(PurePosixPath(v).name) for v in versions]
        latest = (
            "{entry_time} >= ? AND {entry_time} < ? ORDER BY {entry_time} DESC LIMIT 1"
        )
        with self._cursor() as conn:
            for start, end in pairwise(
                [dt.datetime.min, *starts, dt.datetime.max]
                if files or not parquet
                else []
            ):
                for result in self.__query(conn, typ, latest, [start, end]):
                    try:
                        record = self._validate(
                            typ, result, ReferenceResolver(resolve=False)
                        )
                    except ValidationError as e:
                        raise IncompatibleSchemaError(
                            f"{typ.__qualname__} cannot read its latest object written before {end}: {e}"
                        ) from None
                    # JSON has no schema to compare: only this object's fields
                    if not parquet and (removed := self.__lost(result, record)):
                        raise IncompatibleSchemaError(
                            f"{typ.__qualname__}: {'; '.join(f'{r} has been removed' for r in removed)}"
                        )

        self._fs.makedirs(directory, exist_ok=True)
        filename = _filename(dt.datetime.now(dt.UTC))
        self._put(f"{directory / filename}{_SCHEMA_SUFFIX}", dumps(schema))

    def __lost(self, result: Any, record: _DataRecord) -> list[str]:
        """The fields of a JSON result which are not of the record it was validated as"""
        # What it references as ids, as persisted
        read = self._serialise(record, {COLLECTOR: ReferenceCollector()})
        return list(dict.fromkeys(_lost(loads(result), read)))

    def _unknown(
        self, typ: type[Persistable], result: Any, record: _DataRecord
    ) -> Iterable[str]:
        if self.record_format is RecordFormat.Parquet:
            # As of its file's schema
            return getattr(result, "unknown", ())
        # Only an earlier version of a type can lack what is persisted
        return self.__lost(result, record) if typ in self.__earlier else ()

    def compact(self):
        """Merges the files of each type into one, which is faster to read: of Parquet, those of each schema, so that what
        a file lacks is still told from what it holds as null. Files of 256 MB or more are left as they are. Those
        merged are then deleted: a read which had listed one is made again, of the file they were merged into. For when
        nothing is being written, as a file is not read until it is whole"""
        parquet = self.record_format is RecordFormat.Parquet
        extension = "parquet" if parquet else "json"
        found = self._fs.glob(f"{self._root}/**/*.{extension}", detail=True)
        small: dict[PurePosixPath, list[str]] = {}
        for path, info in found.items():
            if info["size"] < _COMPACTED:
                small.setdefault(PurePosixPath(path).parent, []).append(path)

        for directory, files in small.items():
            # The schemas of them all at once, which is far quicker where they are far away
            if parquet and (unread := [f for f in files if f not in self.__file_types]):
                for f, (schema, _) in self.__noted(*unread).items():
                    self.__file_types[f] = pa.struct(schema)
            alike: dict[pa.StructType | None, list[str]] = {}
            for f in files:
                alike.setdefault(self._file_type(f) if parquet else None, []).append(f)

            for same in alike.values():
                if len(same) == 1:
                    continue
                merged = directory / f"{_filename(dt.datetime.now(dt.UTC))}.{extension}"
                self.__merge(same, str(merged))
                # Once the file they were merged into is there: so that each record is always in one or the other
                self._fs.rm(same)
                for f in same:
                    self.__file_types.pop(f, None)
                for key in [key for key in self.__unknown if key[1] in same]:
                    del self.__unknown[key]

    def __merge(self, files: list[str], merged: str):
        """Has duckdb write the records of files, which are of one schema, as one file: reading them as it goes, so
        without their all being held at once"""
        sources = [self._duckdb_path(f) for f in files]
        if self.record_format is RecordFormat.Parquet:
            select, fmt = "SELECT * FROM read_parquet(?)", "parquet"
            if PurePosixPath(merged).parent.parent.name == _EVENTS:
                # A timeline's events together, so that reading one skips the rest of the file
                select += " ORDER BY state_type, timeline_name, number, row"
            # pyarrow's note of the schema, without which duckdb would write e.g. a duration as a plain integer
            if note := self.__noted(files[0])[files[0]][1]:
                fmt += f", KV_METADATA {{'ARROW:schema': '{note}'}}"
        else:
            # Each record as it was written, not as duckdb would write it again
            select = "SELECT encode('[' || string_agg(json, ',') || ']') FROM read_json_objects(?, format = 'array')"
            fmt = "blob"
        self.__ask(
            f"COPY ({select}) TO {self.__target(merged)} (FORMAT {fmt}{self.__whole})",
            sources,
        )

    def _write(
        self,
        batches: Sequence[tuple[type[Persistable], list[dict[str, Any]]]],
        entry_time: dt.datetime,
        expected: Mapping[PersistableId, dt.datetime | None],
        events: Sequence[dict[str, Any]] = (),
    ):
        # Files are only added, so writes cannot be checked for concurrent changes: expected is ignored, and an event
        # of a number its timeline already has is refused only if that one had been written by now. A file per
        # batch, in order, so that a reader, or a write failing part way, leaves no reference to an object not written
        self._check_events(events)
        for typ, records in batches:
            directory = self._directory(typ)
            self._fs.makedirs(directory, exist_ok=True)
            path = directory / _filename(entry_time)

            if self.record_format is RecordFormat.Parquet:
                # Made by pyarrow, so that a file is as it has always been: and written by duckdb
                written = pa.BufferOutputStream()
                pq.write_table(self._table(typ, records), written)
                self._put(f"{path}.parquet", written.getvalue().to_pybytes())
            else:
                self._put(f"{path}.json", dumps(records))
        if events:
            self._put_events(events, entry_time)
